// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Run-to-run (R2R) determinism harness for SYCL kernels.
//!
//! Covers the bug class discovered in PR #846 and PR #875: reading
//! uninitialized/unspecified state (stale EU register residue via
//! `shift_group_left` out-of-range lanes; uninitialized private-array tails)
//! whose value varies run-to-run, causing nondeterministic output across
//! identical-input launches.
//!
//! Fixed kernels assert bit-exact across R2R_RUNS runs.
//! Still-buggy kernels are `#[ignore]`d as known-fail reproducers.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test gpu_r2r_determinism_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;

const R2R_RUNS: usize = 3;
// Chunked (WY) qwen4moe GDN core1 K1 (LAIATH_Q4M_GDN1_CHUNK=1) vs the row-loop chain (= the AR chain): |d| <= atol +
// rtol |ref| per value (contract 3.2: tolerance, not bit-equal; f32 state, same order as the AR chain vs an f64 oracle).
const GDN_CHUNK_OUT_ATOL: f32 = 5e-5;
const GDN_CHUNK_STATE_ATOL: f32 = 1e-5;
const GDN_CHUNK_RTOL: f32 = 2e-3;
/// K2R (LAIATH_Q4M_GDN1_K2RW=3|4, default 3): core1_rows out vs core_rows (AR K2 sum order) within atol + rtol |ref|.
/// atol = the chunk-form out atol (measured max|d| 1.5e-5 .. 1.7e-5 over m 2..8: cancellation in 4096-term sums, e.g.
/// -4.070e-3 vs -4.081e-3; rel-to-max of the out rows ~1e-5).
const GDN_K2R_OUT_ATOL: f32 = GDN_CHUNK_OUT_ATOL;
const GDN_K2R_OUT_RTOL: f32 = 1e-5;
/// Whether the GDN core1 K2 runs the K2R form (mirrors k2_rw_mode in esimd_qwen4moe_gdn_core1_rows.cpp: default 3).
/// The kernel reads the env only when diagnostics are enabled (laiath_diag_getenv), so without the feature the default holds.
fn gdn_k2r_on() -> bool {
    if !laiath_diag::ENABLED {
        return GDN_K2RW_DEFAULT_K2R;
    }
    match std::env::var("LAIATH_Q4M_GDN1_K2RW") {
        Ok(v) => matches!(v.as_bytes().first(), Some(b'3') | Some(b'4')),
        Err(_) => GDN_K2RW_DEFAULT_K2R,
    }
}
/// Default of LAIATH_Q4M_GDN1_K2RW when unset (true = K2R).
const GDN_K2RW_DEFAULT_K2R: bool = true;
const Q4K_QK_K: usize = 256;

// ---------------------------------------------------------------------------
// laiath_matvec_f32 — PR #846 fixed; must pass bit-exact across all runs.
//
// Stressor: ncols NOT a multiple of 16 (WARP_SIZE=16) to exercise the
// sub-group reduction boundary that previously held out-of-range-lane residue.
// Interleave 2 unrelated dispatches between target launches to perturb EU
// register occupancy.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_matvec_f32_non_multiple_ncols() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // ncols values that are NOT multiples of 16 to stress the reduction boundary.
    for &ncols in &[2049usize, 255, 17] {
        let nrows = 32usize;
        let n_out = nrows;

        // Deterministic pseudo-random input.
        let weight: Vec<f32> = (0..nrows * ncols)
            .map(|i| ((i as f32 * 0.000_137).sin()))
            .collect();
        let input: Vec<f32> = (0..ncols)
            .map(|i| ((i as f32 * 0.000_073).cos()))
            .collect();

        let d_weight = gpu.alloc::<f32>(nrows * ncols).expect("alloc weight");
        let d_input = gpu.alloc::<f32>(ncols).expect("alloc input");
        // Output buffer allocated ONCE; NOT zeroed — preserves residue for R2R.
        let d_output = gpu.alloc::<f32>(n_out).expect("alloc output");
        // Interleave buffer: unrelated dispatch to perturb EU register state.
        let d_interleave_in = gpu.alloc::<f32>(64).expect("alloc interleave in");
        let d_interleave_out = gpu.alloc::<f32>(64).expect("alloc interleave out");

        d_weight.copy_from_host(&weight).expect("h2d weight");
        d_input.copy_from_host(&input).expect("h2d input");
        let interleave_data: Vec<f32> = (0..64).map(|i| i as f32).collect();
        d_interleave_in.copy_from_host(&interleave_data).expect("h2d interleave");

        println!("  matvec_f32 ncols={ncols} nrows={nrows}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            // Interleave 2 unrelated dispatches before the target launch.
            unsafe {
                elementwise::laiath_matvec_f32(
                    d_interleave_in.as_ptr(),
                    d_interleave_in.as_ptr(),
                    d_interleave_out.as_mut_ptr(),
                    1,
                    64,
                );
                elementwise::laiath_matvec_f32(
                    d_interleave_in.as_ptr(),
                    d_interleave_in.as_ptr(),
                    d_interleave_out.as_mut_ptr(),
                    1,
                    64,
                );
                // Target launch.
                let rc = elementwise::laiath_matvec_f32(
                    d_weight.as_ptr(),
                    d_input.as_ptr(),
                    d_output.as_mut_ptr(),
                    nrows as i32,
                    ncols as i32,
                );
                assert_eq!(rc, 0, "laiath_matvec_f32 returned rc={rc}");
            }
            // Copy output as raw bytes for bit-exact comparison.
            let mut h_out = vec![0f32; n_out];
            d_output.copy_to_host(&mut h_out).expect("d2h output");
            // SAFETY: f32 slice to u8 slice is safe for byte-compare purposes.
            let bytes: Vec<u8> = h_out.iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            bytes
        });

        println!("  matvec_f32 ncols={ncols}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_matvec_f32 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_logprobs_topk_rows — PR #875 fixed; must pass bit-exact across all runs.
//
// Vary k∈{1,5,10,19} (MAX_K=20, so k=19 exercises the tail slot nearest the
// boundary). Use a non-multiple-of-WG vocab (1000) and a realistic large one
// (248320, Qwen3.6 vocab).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_logprobs_topk_rows_varied_k_and_vocab() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // (vocab_n, k) pairs to stress: non-multiple-of-WG vocab + near MAX_K boundary.
    let cases: &[(usize, usize)] = &[
        (1000, 1),
        (1000, 5),
        (1000, 10),
        (1000, 19),
        (248320, 1),
        (248320, 5),
        (248320, 10),
        (248320, 19),
    ];

    for &(n, k) in cases {
        let logits: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.000_091).sin() * 3.0))
            .collect();

        let d_logits = gpu.alloc::<f32>(n).expect("alloc logits");
        // Output buffers allocated ONCE; NOT zeroed — preserves residue.
        let d_lse = gpu.alloc::<f32>(1).expect("alloc lse");
        let d_ids = gpu.alloc::<i32>(k).expect("alloc ids");
        let d_top = gpu.alloc::<f32>(k).expect("alloc top");

        d_logits.copy_from_host(&logits).expect("h2d logits");

        println!("  logprobs_topk vocab={n} k={k}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_logprobs_topk_rows(
                    d_logits.as_ptr(),
                    n as i32,
                    /* eos_id */ 0,
                    /* mask_eos */ 0,
                    k as i32,
                    d_lse.as_mut_ptr(),
                    d_ids.as_mut_ptr(),
                    d_top.as_mut_ptr(),
                    /* m */ 1,
                )
            };
            assert_eq!(rc, 0, "laiath_logprobs_topk_rows returned rc={rc}");

            // Collect all output fields as raw bytes.
            let mut h_lse = [0f32; 1];
            let mut h_ids = vec![0i32; k];
            let mut h_top = vec![0f32; k];
            d_lse.copy_to_host(&mut h_lse).expect("d2h lse");
            d_ids.copy_to_host(&mut h_ids).expect("d2h ids");
            d_top.copy_to_host(&mut h_top).expect("d2h top");

            let mut bytes = Vec::with_capacity((1 + k + k) * 4);
            bytes.extend_from_slice(&h_lse[0].to_bits().to_le_bytes());
            for &id in &h_ids {
                bytes.extend_from_slice(&(id as u32).to_le_bytes());
            }
            for &v in &h_top {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        });

        println!("  logprobs_topk vocab={n} k={k}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_logprobs_topk_rows R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_sample_rows — full-vocabulary sampled draw (sycl/sample_rows.cpp):
// tokens, edited logits and the edited rows bit-exact across runs, for a
// non-multiple-of-WG vocab and the Qwen3.6 vocab, with and without top-k/top-p
// and edits. Output buffers are allocated once and not cleared between runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_sample_rows() {
    let gpu = GpuDevice::init().expect("GPU init");
    const M: usize = 8;
    for &n in &[1000usize, 248_320] {
        let rows: Vec<f32> = (0..M * n).map(|i| ((i as f32 * 0.000_37).sin() * 4.0 + (i % 13) as f32 * 0.01)).collect();
        let d_rows = gpu.alloc::<f32>(M * n).expect("alloc rows");
        let d_work = gpu.alloc::<f32>(M * n).expect("alloc work");
        let d_out = gpu.alloc::<u32>(2 * M).expect("alloc out");
        // Scratch allocated once and not cleared: the kernel must not depend on its content.
        let d_scr = gpu.alloc::<u8>(elementwise::laiath_sample_rows_scratch_bytes(n as i32, M as i32)).expect("alloc scratch");
        d_rows.copy_from_host(&rows).expect("h2d rows");
        let rand: Vec<f32> = (0..M).map(|i| (i as f32 * 0.123 + 0.05).fract()).collect();
        let edits: Vec<Vec<(u32, f32)>> = (0..M)
            .map(|i| if i % 2 == 0 { Vec::new() } else { vec![(3, f32::INFINITY), (17, 0.75), ((n - 1) as u32, -0.5)] })
            .collect();
        let words = elementwise::sample_rows_params(&rand, &edits);
        let d_params = gpu.alloc::<u32>(words.len()).expect("alloc params");
        d_params.copy_from_host(&words).expect("h2d params");
        for &(t, top_p, top_k) in &[(0.7f32, 1.0f32, 0i32), (1.0, 0.95, 20), (1.2, 0.8, 0)] {
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe {
                    elementwise::laiath_sample_rows(
                        d_rows.as_ptr(), d_work.as_mut_ptr(), n as i32, M as i32, d_params.as_ptr(),
                        1.0 / t, top_p, top_k, d_out.as_mut_ptr(), d_scr.as_mut_ptr(),
                    )
                };
                assert_eq!(rc, 0, "laiath_sample_rows rc={rc}");
                let mut out = vec![0u32; 2 * M];
                let mut work = vec![0f32; M * n];
                d_out.copy_to_host(&mut out).expect("d2h out");
                d_work.copy_to_host(&mut work).expect("d2h work");
                let mut bytes = Vec::with_capacity((2 * M + M * n) * 4);
                for w in &out {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                for v in &work {
                    bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                }
                bytes
            });
            println!("  sample_rows n={n} t={t} top_p={top_p} top_k={top_k}: PASS (bit-exact across {R2R_RUNS} runs)");
        }
    }
    println!("*** PASS (laiath_sample_rows R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_dot_sigmoid — KNOWN FAIL: shift_group_left UB at
// element_wise.cpp:1703 — un-ignore after the butterfly fix (issue #899).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "KNOWN FAIL: shift_group_left UB at element_wise.cpp:1703 / element_wise_int4.cpp:1802 — un-ignore after the butterfly fix (issue #899)."]
fn r2r_dot_sigmoid_known_fail_reproducer() {
    let gpu = GpuDevice::init().expect("GPU init");

    let n: usize = 2049; // non-multiple of 16 to trigger boundary residue
    let weight: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.000_137).sin())).collect();
    let input: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.000_073).cos())).collect();

    let d_weight = gpu.alloc::<f32>(n).expect("alloc weight");
    let d_input = gpu.alloc::<f32>(n).expect("alloc input");
    // Output: dot_sigmoid produces a scalar (1 element).
    let d_output = gpu.alloc::<f32>(1).expect("alloc output");

    d_weight.copy_from_host(&weight).expect("h2d weight");
    d_input.copy_from_host(&input).expect("h2d input");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_dot_sigmoid(
                d_weight.as_ptr(),
                d_input.as_ptr(),
                d_output.as_mut_ptr(),
                n as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_dot_sigmoid returned rc={rc}");

        let mut h_out = [0f32; 1];
        d_output.copy_to_host(&mut h_out).expect("d2h");
        h_out[0].to_bits().to_le_bytes().to_vec()
    });
}

// ---------------------------------------------------------------------------
// laiath_top_k_softmax_batched @ n=192 — 192-expert pruned-Qwen3.6 MoE router
// top-k(8)+softmax fused kernel (qwen36-pruned-v2 enablement). Exercises the
// n=192 shape of the merged laiath_top_k_softmax_batched kernel (formerly the
// standalone laiath_top_k_softmax_batched_192, now folded into n in {192,256}).
//
// R2R risk: the kernel does a cross-lane top-k merge over 192 logits into an
// 8-slot private array per row; an unwritten private-array tail or an
// out-of-range-lane residue read in the merge would surface as run-to-run
// divergence rather than a single-run wrong answer (exactly the PR #846/#875
// bug class). The ULT (gpu_top_k_softmax_batched_192_ult.rs) checks
// correctness against a CPU reference but is tie-break-order-agnostic and
// single-run, so it cannot catch a residue-driven nondeterminism; this test
// closes that gap by asserting bit-exact output across R2R_RUNS runs.
//
// Same M sweep as the ULT ({1, 8, 81}) so the two tests exercise the same
// batch shapes: m=1 (decode), m=8 (small verify batch), m=81 (odd,
// non-power-of-two prefill-ish batch that stresses the row-loop tail). Uses
// the ULT's xorshift64 gen_logits (seed 0xC0FFEE ^ m) so both tests feed the
// identical logit distribution; the logits are generated on host and uploaded
// ONCE per M, then reused unchanged across all runs (residue-preserving, per
// r2r_util's contract). The index+weight outputs are allocated once and never
// zeroed between runs.
// ---------------------------------------------------------------------------

const TOPK144_N: usize = 144;
const TOPK144_K: usize = 8;
const TOPK192_N: usize = 192;
const TOPK192_K: usize = 8;
const TOPK256_N: usize = 256;
const TOPK256_K: usize = 8;

/// Fixed-seed deterministic pseudo-random logits (xorshift64), identical to
/// gpu_top_k_softmax_batched_192_ult.rs::gen_logits so both tests share the
/// same input distribution. `n` is the router width (192 or 256).
fn topk_gen_logits(m: usize, n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..m * n)
        .map(|_| {
            let bits = next();
            ((bits % 20000) as f32 / 1000.0) - 10.0 // in [-10, 10)
        })
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_top_k_softmax_batched_192_varied_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &m in &[1usize, 8, 81] {
        let logits_host = topk_gen_logits(m, TOPK192_N, 0xC0FFEE ^ (m as u64));

        let d_logits = gpu.alloc::<f32>(m * TOPK192_N).expect("alloc logits");
        // Output buffers allocated ONCE; NOT zeroed — preserves residue.
        let d_indices = gpu.alloc::<i32>(m * TOPK192_K).expect("alloc indices");
        let d_weights = gpu.alloc::<f32>(m * TOPK192_K).expect("alloc weights");

        d_logits.copy_from_host(&logits_host).expect("h2d logits");

        // Interleave buffers: a same-kernel dispatch on a different M perturbs
        // EU register / SLM occupancy between target launches, matching the
        // matvec R2R test's residue-stressing pattern.
        let mi = 3usize;
        let interleave_host = topk_gen_logits(mi, TOPK192_N, 0xBADF00D);
        let d_il_logits = gpu.alloc::<f32>(mi * TOPK192_N).expect("alloc il logits");
        let d_il_indices = gpu.alloc::<i32>(mi * TOPK192_K).expect("alloc il indices");
        let d_il_weights = gpu.alloc::<f32>(mi * TOPK192_K).expect("alloc il weights");
        d_il_logits.copy_from_host(&interleave_host).expect("h2d il logits");

        println!("  top_k_softmax_batched(n=192) m={m}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                // Interleave one unrelated dispatch to perturb EU register state.
                elementwise::laiath_top_k_softmax_batched(
                    d_il_logits.as_ptr(),
                    d_il_indices.as_mut_ptr(),
                    d_il_weights.as_mut_ptr(),
                    mi as i32,
                    TOPK192_N as i32,
                    TOPK192_K as i32,
                );
                // Target launch.
                let rc = elementwise::laiath_top_k_softmax_batched(
                    d_logits.as_ptr(),
                    d_indices.as_mut_ptr(),
                    d_weights.as_mut_ptr(),
                    m as i32,
                    TOPK192_N as i32,
                    TOPK192_K as i32,
                );
                assert_eq!(rc, 0, "laiath_top_k_softmax_batched(n=192) returned rc={rc}");
            }

            let mut h_idx = vec![0i32; m * TOPK192_K];
            let mut h_w = vec![0f32; m * TOPK192_K];
            d_indices.copy_to_host(&mut h_idx).expect("d2h indices");
            d_weights.copy_to_host(&mut h_w).expect("d2h weights");

            let mut bytes = Vec::with_capacity(m * TOPK192_K * 8);
            for &id in &h_idx {
                bytes.extend_from_slice(&(id as u32).to_le_bytes());
            }
            for &v in &h_w {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        });

        println!("  top_k_softmax_batched(n=192) m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_top_k_softmax_batched n=192 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_top_k_softmax_batched @ n=144 — 144-expert Qwen3.6-35B-A3B-Lite-
// Pruned-v1 MoE router top-k(8)+softmax fused kernel
// (qwen36-lite-pruned-v1-144-expert-topk-enable-2026-09-07 enablement).
// Exercises the new ceil-partition + index-clamp path of
// `laiath_top_k_softmax_batched` (n in {144,192,256}): n=144 is not a
// multiple of NT=32, so `ELEM_PER_T = ceil(144/32) = 5` and 16 of the 160
// logical scan slots per work-group are clamp-then-gated padding (design doc
// Fields 4/8/9).
//
// R2R risk: same cross-lane top-k merge class as the n=192/256 tests above,
// PLUS a new padding-lane code path (lanes with a partially all-`-inf`
// local list) that did not exist before this change; a residue leak in the
// clamped-but-gated padding lanes, or a lane-16..31 SLM seed race, would
// surface as run-to-run divergence rather than a single-run wrong answer.
// m=513 additionally stresses the last work-group's padded tail read (the
// OOB-clamp site of design doc §Field 8) across repeated launches.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_top_k_softmax_batched_144_varied_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &m in &[1usize, 8, 81, 513] {
        let logits_host = topk_gen_logits(m, TOPK144_N, 0xC0FFEE ^ (m as u64) ^ 0x144);

        let d_logits = gpu.alloc::<f32>(m * TOPK144_N).expect("alloc logits");
        // Output buffers allocated ONCE; NOT zeroed — preserves residue.
        let d_indices = gpu.alloc::<i32>(m * TOPK144_K).expect("alloc indices");
        let d_weights = gpu.alloc::<f32>(m * TOPK144_K).expect("alloc weights");

        d_logits.copy_from_host(&logits_host).expect("h2d logits");

        // Interleave buffers: a same-kernel dispatch on a different M perturbs
        // EU register / SLM occupancy between target launches, matching the
        // n=192/256 tests' residue-stressing pattern.
        let mi = 3usize;
        let interleave_host = topk_gen_logits(mi, TOPK144_N, 0xBADF00D ^ 0x144);
        let d_il_logits = gpu.alloc::<f32>(mi * TOPK144_N).expect("alloc il logits");
        let d_il_indices = gpu.alloc::<i32>(mi * TOPK144_K).expect("alloc il indices");
        let d_il_weights = gpu.alloc::<f32>(mi * TOPK144_K).expect("alloc il weights");
        d_il_logits.copy_from_host(&interleave_host).expect("h2d il logits");

        println!("  top_k_softmax_batched(n=144) m={m}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                // Interleave one unrelated dispatch to perturb EU register state.
                elementwise::laiath_top_k_softmax_batched(
                    d_il_logits.as_ptr(),
                    d_il_indices.as_mut_ptr(),
                    d_il_weights.as_mut_ptr(),
                    mi as i32,
                    TOPK144_N as i32,
                    TOPK144_K as i32,
                );
                // Target launch.
                let rc = elementwise::laiath_top_k_softmax_batched(
                    d_logits.as_ptr(),
                    d_indices.as_mut_ptr(),
                    d_weights.as_mut_ptr(),
                    m as i32,
                    TOPK144_N as i32,
                    TOPK144_K as i32,
                );
                assert_eq!(rc, 0, "laiath_top_k_softmax_batched(n=144) returned rc={rc}");
            }

            let mut h_idx = vec![0i32; m * TOPK144_K];
            let mut h_w = vec![0f32; m * TOPK144_K];
            d_indices.copy_to_host(&mut h_idx).expect("d2h indices");
            d_weights.copy_to_host(&mut h_w).expect("d2h weights");

            let mut bytes = Vec::with_capacity(m * TOPK144_K * 8);
            for &id in &h_idx {
                bytes.extend_from_slice(&(id as u32).to_le_bytes());
            }
            for &v in &h_w {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        });

        println!("  top_k_softmax_batched(n=144) m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_top_k_softmax_batched n=144 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_top_k_softmax_batched @ n=256 — golden-path (non-pruned Qwen3.6) MoE
// router top-k(8)+softmax fused kernel. Guards the merge that generalized
// ELEM_PER_T from a `constexpr` (256/32=8) to a runtime `const` (n/32): the
// golden 256 shape was never directly R2R-tested before the merge, and a
// non-constant trip count is exactly the change that could perturb the
// cross-lane merge's private-array residue. Mirrors the n=192 case's structure
// and residue-stressing interleave.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_top_k_softmax_batched_256_varied_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &m in &[1usize, 8, 81] {
        let logits_host = topk_gen_logits(m, TOPK256_N, 0xC0FFEE ^ (m as u64));

        let d_logits = gpu.alloc::<f32>(m * TOPK256_N).expect("alloc logits");
        // Output buffers allocated ONCE; NOT zeroed — preserves residue.
        let d_indices = gpu.alloc::<i32>(m * TOPK256_K).expect("alloc indices");
        let d_weights = gpu.alloc::<f32>(m * TOPK256_K).expect("alloc weights");

        d_logits.copy_from_host(&logits_host).expect("h2d logits");

        // Interleave buffers: a same-kernel dispatch on a different M perturbs
        // EU register / SLM occupancy between target launches.
        let mi = 3usize;
        let interleave_host = topk_gen_logits(mi, TOPK256_N, 0xBADF00D);
        let d_il_logits = gpu.alloc::<f32>(mi * TOPK256_N).expect("alloc il logits");
        let d_il_indices = gpu.alloc::<i32>(mi * TOPK256_K).expect("alloc il indices");
        let d_il_weights = gpu.alloc::<f32>(mi * TOPK256_K).expect("alloc il weights");
        d_il_logits.copy_from_host(&interleave_host).expect("h2d il logits");

        println!("  top_k_softmax_batched(n=256) m={m}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                // Interleave one unrelated dispatch to perturb EU register state.
                elementwise::laiath_top_k_softmax_batched(
                    d_il_logits.as_ptr(),
                    d_il_indices.as_mut_ptr(),
                    d_il_weights.as_mut_ptr(),
                    mi as i32,
                    TOPK256_N as i32,
                    TOPK256_K as i32,
                );
                // Target launch.
                let rc = elementwise::laiath_top_k_softmax_batched(
                    d_logits.as_ptr(),
                    d_indices.as_mut_ptr(),
                    d_weights.as_mut_ptr(),
                    m as i32,
                    TOPK256_N as i32,
                    TOPK256_K as i32,
                );
                assert_eq!(rc, 0, "laiath_top_k_softmax_batched(n=256) returned rc={rc}");
            }

            let mut h_idx = vec![0i32; m * TOPK256_K];
            let mut h_w = vec![0f32; m * TOPK256_K];
            d_indices.copy_to_host(&mut h_idx).expect("d2h indices");
            d_weights.copy_to_host(&mut h_w).expect("d2h weights");

            let mut bytes = Vec::with_capacity(m * TOPK256_K * 8);
            for &id in &h_idx {
                bytes.extend_from_slice(&(id as u32).to_le_bytes());
            }
            for &v in &h_w {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        });

        println!("  top_k_softmax_batched(n=256) m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_top_k_softmax_batched n=256 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_top_k_softmax_batched_smoe @ n in {144,192,256} -- K=16 SMOE
// expert-SSD-offload router kernel
// (n=144 enablement: PR #1411, closes #1410).
// One work-item per row, no SLM, no barriers, no atomics -- deterministic by
// construction, so this asserts bit-exactness (not a tolerance), per design
// doc §Field 9/§10.5. `top_v`/`top_i` are written for every k in [0,16) on
// every path, so there is no uninitialized-slot residue channel of the kind
// PR #846/#875 targeted; this test empirically pins that absence across
// R2R_RUNS. All three outputs (indices, weights, raw_logits) are included in
// the digest since raw_logits is a contract output.
//
// Uses the sibling ULT's distinct-value-ladder generator (NOT topk_gen_logits)
// because this kernel collapses intra-chunk exact ties
// (element_wise_int4.cpp:1569-1575, pre-existing, out of scope) -- feeding
// the shared 20000-distinct-value generator would make this an intermittent
// flake rather than a deterministic pass/fail (design doc §10.1).
// ---------------------------------------------------------------------------

const SMOE_K: usize = 16;

/// xorshift64, matching the SMOE ULT's generator shape.
struct SmoeXorShift64(u64);
impl SmoeXorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Guaranteed-distinct-per-row logits (mirrors
/// gpu_top_k_softmax_batched_smoe_144_ult.rs::gen_logits_distinct).
fn smoe_gen_logits_distinct(m: usize, n: usize, seed: u64) -> Vec<f32> {
    let ladder: Vec<f32> = (0..n).map(|i| -10.0 + i as f32 * (20.0 / n as f32)).collect();
    let mut out = vec![0f32; m * n];
    for row in 0..m {
        let mut vals = ladder.clone();
        let mut rng = SmoeXorShift64(seed ^ (row as u64).wrapping_mul(0x9E3779B97F4A7C15) | 1);
        for i in (1..n).rev() {
            let j = (rng.next() as usize) % (i + 1);
            vals.swap(i, j);
        }
        out[row * n..(row + 1) * n].copy_from_slice(&vals);
    }
    out
}

fn r2r_smoe_case(n: usize) {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for &m in &[1usize, 8, 81, 513] {
        let logits_host = smoe_gen_logits_distinct(m, n, 0x5A0F_0E ^ (m as u64) ^ (n as u64));

        let d_logits = gpu.alloc::<f32>(m * n).expect("alloc logits");
        // Output buffers allocated ONCE; NOT zeroed -- preserves residue.
        let d_indices = gpu.alloc::<i32>(m * SMOE_K).expect("alloc indices");
        let d_weights = gpu.alloc::<f32>(m * SMOE_K).expect("alloc weights");
        let d_raw = gpu.alloc::<f32>(m * SMOE_K).expect("alloc raw_logits");

        d_logits.copy_from_host(&logits_host).expect("h2d logits");

        // Interleave buffer: a same-kernel dispatch on a different M perturbs
        // EU register state between target launches.
        let mi = 3usize;
        let interleave_host = smoe_gen_logits_distinct(mi, n, 0xBADF00D ^ (n as u64));
        let d_il_logits = gpu.alloc::<f32>(mi * n).expect("alloc il logits");
        let d_il_indices = gpu.alloc::<i32>(mi * SMOE_K).expect("alloc il indices");
        let d_il_weights = gpu.alloc::<f32>(mi * SMOE_K).expect("alloc il weights");
        let d_il_raw = gpu.alloc::<f32>(mi * SMOE_K).expect("alloc il raw_logits");
        d_il_logits.copy_from_host(&interleave_host).expect("h2d il logits");

        println!("  top_k_softmax_batched_smoe(n={n}) m={m}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                // Interleave one unrelated dispatch to perturb EU register state.
                elementwise::laiath_top_k_softmax_batched_smoe(
                    d_il_logits.as_ptr(),
                    d_il_indices.as_mut_ptr(),
                    d_il_weights.as_mut_ptr(),
                    d_il_raw.as_mut_ptr(),
                    mi as i32,
                    n as i32,
                );
                // Target launch.
                let rc = elementwise::laiath_top_k_softmax_batched_smoe(
                    d_logits.as_ptr(),
                    d_indices.as_mut_ptr(),
                    d_weights.as_mut_ptr(),
                    d_raw.as_mut_ptr(),
                    m as i32,
                    n as i32,
                );
                assert_eq!(rc, 0, "laiath_top_k_softmax_batched_smoe(n={n}) returned rc={rc}");
            }

            let mut h_idx = vec![0i32; m * SMOE_K];
            let mut h_w = vec![0f32; m * SMOE_K];
            let mut h_raw = vec![0f32; m * SMOE_K];
            d_indices.copy_to_host(&mut h_idx).expect("d2h indices");
            d_weights.copy_to_host(&mut h_w).expect("d2h weights");
            d_raw.copy_to_host(&mut h_raw).expect("d2h raw_logits");

            let mut bytes = Vec::with_capacity(m * SMOE_K * 12);
            for &id in &h_idx {
                bytes.extend_from_slice(&(id as u32).to_le_bytes());
            }
            for &v in &h_w {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for &v in &h_raw {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        });

        println!("  top_k_softmax_batched_smoe(n={n}) m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_top_k_softmax_batched_smoe n={n} R2R) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_top_k_softmax_batched_smoe_144_varied_m() {
    r2r_smoe_case(144);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_top_k_softmax_batched_smoe_192_varied_m() {
    r2r_smoe_case(192);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_top_k_softmax_batched_smoe_256_varied_m() {
    r2r_smoe_case(256);
}

// ---------------------------------------------------------------------------
// laiath_top_k_gating @ mode SIGMOID_BIAS, n=160 k=16 -- MiniCPM5 sigmoid+bias
// router (K2, task 11-24-minicpm5-15b-a25b-enable-s1-quality). One ESIMD
// work-item per row, no SLM / barrier / atomic; every output slot is written
// on every path. Asserts bit-exactness across R2R_RUNS with an interleaved
// launch on a different m.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_top_k_gating_sigmoid_bias_160_varied_m() {
    const N: usize = 160;
    const K: usize = 16;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let bias_host: Vec<f32> = topk_gen_logits(1, N, 0xB1A5).iter().map(|v| v * 0.05).collect();
    let d_bias = gpu.alloc::<f32>(N).expect("alloc bias");
    d_bias.copy_from_host(&bias_host).expect("h2d bias");
    for &m in &[1usize, 8, 81, 513] {
        let logits_host = topk_gen_logits(m, N, 0x6A71 ^ (m as u64));
        let d_logits = gpu.alloc::<f32>(m * N).expect("alloc logits");
        d_logits.copy_from_host(&logits_host).expect("h2d logits");
        // Output buffers allocated ONCE; NOT zeroed -- preserves residue.
        let d_indices = gpu.alloc::<i32>(m * K).expect("alloc indices");
        let d_weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
        let mi = 3usize;
        let d_il_logits = gpu.alloc::<f32>(mi * N).expect("alloc il logits");
        d_il_logits.copy_from_host(&topk_gen_logits(mi, N, 0xBADF00D)).expect("h2d il logits");
        let d_il_indices = gpu.alloc::<i32>(mi * K).expect("alloc il indices");
        let d_il_weights = gpu.alloc::<f32>(mi * K).expect("alloc il weights");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                elementwise::laiath_top_k_gating(
                    d_il_logits.as_ptr(), d_bias.as_ptr(), d_il_indices.as_mut_ptr(), d_il_weights.as_mut_ptr(),
                    mi as i32, N as i32, K as i32, elementwise::TOP_K_GATING_SIGMOID_BIAS, 3.66,
                );
                let rc = elementwise::laiath_top_k_gating(
                    d_logits.as_ptr(), d_bias.as_ptr(), d_indices.as_mut_ptr(), d_weights.as_mut_ptr(),
                    m as i32, N as i32, K as i32, elementwise::TOP_K_GATING_SIGMOID_BIAS, 3.66,
                );
                assert_eq!(rc, 0, "laiath_top_k_gating(sigmoid, n=160) returned rc={rc}");
            }
            let mut h_idx = vec![0i32; m * K];
            let mut h_w = vec![0f32; m * K];
            d_indices.copy_to_host(&mut h_idx).expect("d2h indices");
            d_weights.copy_to_host(&mut h_w).expect("d2h weights");
            let mut bytes = Vec::with_capacity(m * K * 8);
            for &id in &h_idx {
                bytes.extend_from_slice(&(id as u32).to_le_bytes());
            }
            for &v in &h_w {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        });
        println!("  top_k_gating(sigmoid, n=160) m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_top_k_gating sigmoid_bias n=160 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_dequant_matvec_q4_k_soa_aosparity (issue #1015) — ESIMD f32-in
// /f32-out Q4_K SOA matvec used by the `laiath_moe_fused_int4` Q4_K shexp f32
// fallback. Deterministic thread->(row,k) partition, no atomics, single
// barrier-guarded SLM reduction (design doc Field 9/12) -- must be bit-exact
// across runs. Covers the ncols ladder (K_SPLIT 1/2/4, VL 256/512) plus the
// partial-last-group (nrows%ROWS!=0) and nrows<ROWS tail edge cases.
// ---------------------------------------------------------------------------

/// Deterministic splitmix64 -> uniform f32 in [0,1), matching the differential
/// test's generator (gpu_q4k_shexp_esimd_vs_scalar_diff.rs).
struct Q4kR2rRng(u64);
impl Q4kR2rRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn byte(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_dequant_matvec_q4_k_soa_aosparity_shexp_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Shexp shapes + ladder branches + partial-last-group/tail-tiny edge
    // cases (design doc Field 10 shape table, issue #1015).
    let shapes: &[(&str, usize, usize)] = &[
        ("shexp_gate_up", 512, 2048),
        ("shexp_down", 2048, 512),
        ("ladder_ksplit4", 512, 4096),
        ("ladder_vl256", 512, 256),
        ("tail_partial", 6, 2048),
        ("tail_tiny", 2, 2048),
    ];

    for &(name, nrows, ncols) in shapes {
        assert_eq!(ncols % Q4K_QK_K, 0, "ncols must be a multiple of QK_K=256");
        let bpr = ncols / Q4K_QK_K;
        let mut rng = Q4kR2rRng(0x1015_2020 ^ (nrows as u64) ^ ((ncols as u64) << 20));

        let plane = nrows * bpr;
        let mut d = vec![0u16; plane];
        let mut dmin = vec![0u16; plane];
        for i in 0..plane {
            d[i] = half::f16::from_f32(0.003 + 0.012 * rng.unit()).to_bits();
            dmin[i] = half::f16::from_f32(0.001 + 0.006 * rng.unit()).to_bits();
        }
        let mut scales = vec![0u8; plane * 12];
        for b in &mut scales {
            *b = rng.byte();
        }
        let mut qs = vec![0u8; plane * 128];
        for b in &mut qs {
            *b = rng.byte();
        }
        let mut input = vec![0f32; ncols];
        for v in &mut input {
            *v = 2.0 * rng.unit() - 1.0;
        }

        let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
        let d_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
        let d_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
        let d_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
        d_d.copy_from_host(&d).expect("h2d d");
        d_dmin.copy_from_host(&dmin).expect("h2d dmin");
        d_sc.copy_from_host(&scales).expect("h2d scales");
        d_qs.copy_from_host(&qs).expect("h2d qs");

        let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");

        // Output buffer allocated ONCE; NOT zeroed between runs — preserves
        // residue for R2R (matches the repo's R2R harness convention).
        let d_out = gpu.alloc::<f32>(nrows).expect("alloc out");

        println!("  q4k_shexp_esimd_aosparity {name} nrows={nrows} ncols={ncols}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_q4_k_soa_aosparity(
                    d_d.as_ptr() as *const u8,
                    d_dmin.as_ptr() as *const u8,
                    d_sc.as_ptr(),
                    d_qs.as_ptr(),
                    d_in.as_ptr(),
                    d_out.as_mut_ptr(),
                    nrows as i32,
                    ncols as i32,
                )
            };
            assert_eq!(rc, 0, "[{name}] laiath_esimd_dequant_matvec_q4_k_soa_aosparity rc={rc}");

            let mut h_out = vec![0f32; nrows];
            d_out.copy_to_host(&mut h_out).expect("d2h output");
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });

        println!("  q4k_shexp_esimd_aosparity {name}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_dequant_matvec_q4_k_soa_aosparity R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_dequant_matvec_ptq1_0 — PTQ1_0 (ggml type 143) M=1 decode GEMV,
// doubleGRF LGRF satellite (esimd_dequant_matvec_ptq1_0_lgrf.cpp). Two paths:
// DPAS (nrows > 2048, ncols % 256 == 0; K split 2 + fixed-order SLM reduce,
// masked scatter on the row tail) and XVE (nrows <= 2048 or ncols % 256 != 0).
// Covers the 8 Bonsai-27B production shapes plus row-tail / XVE-fallback edges.
// Output buffer is poisoned once and never reset between runs (residue kept).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_dequant_matvec_ptq1_0_production_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let shapes: &[(&str, usize, usize)] = &[
        ("ffn_gate_up", 17408, 5120),
        ("ffn_down", 5120, 17408),
        ("p10240x5120", 10240, 5120),
        ("p5120x6144", 5120, 6144),
        ("p6144x5120", 6144, 5120),
        ("p12288x5120", 12288, 5120),
        ("p1024x5120_xve", 1024, 5120),
        ("lm_head", 248320, 5120),
        ("dpas_row_tail", 2050, 5120),
        ("dpas_big_row_tail", 6151, 5120),
        ("xve_ncols384_tail", 3001, 384),
    ];

    // Interleaved unrelated dispatch (XVE path) to perturb EU state.
    let (inr, inc) = (64usize, 1024usize);
    let il_w: Vec<u8> = {
        let mut rng = Q4kR2rRng(0x143_0001);
        (0..inr * (inc / 128) * 28).map(|_| rng.byte()).collect()
    };
    let d_il_w = gpu.alloc::<u8>(il_w.len()).expect("alloc il w");
    d_il_w.copy_from_host(&il_w).expect("h2d il w");
    let d_il_x = gpu.alloc::<f32>(inc).expect("alloc il x");
    d_il_x.copy_from_host(&vec![0.5f32; inc]).expect("h2d il x");
    let d_il_y = gpu.alloc::<f32>(inr).expect("alloc il y");

    for &(name, nrows, ncols) in shapes {
        assert_eq!(ncols % 128, 0, "ncols must be a multiple of 128");
        let nbytes = nrows * (ncols / 128) * 28;
        let mut rng = Q4kR2rRng(0x143_2026 ^ (nrows as u64) ^ ((ncols as u64) << 20));
        let mut packed = vec![0u8; nbytes];
        for blk in packed.chunks_exact_mut(28) {
            for b in &mut blk[..26] {
                *b = rng.byte();
            }
            let d = half::f16::from_f32(0.005 + 0.03 * rng.unit()).to_bits().to_le_bytes();
            blk[26] = d[0];
            blk[27] = d[1];
        }
        let input: Vec<f32> = (0..ncols).map(|_| 4.0 * rng.unit() - 2.0).collect();

        let d_w = gpu.alloc::<u8>(nbytes).expect("alloc packed");
        d_w.copy_from_host(&packed).expect("h2d packed");
        let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_out = gpu.alloc::<f32>(nrows).expect("alloc out");
        d_out.copy_from_host(&vec![f32::NAN; nrows]).expect("poison out");

        println!("  ptq1_0 {name} nrows={nrows} ncols={ncols}");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0(
                    d_il_w.as_ptr(), d_il_x.as_ptr(), d_il_y.as_mut_ptr(), inr as i32, inc as i32,
                )
            };
            assert_eq!(rc, 0, "[{name}] interleave ptq1_0 rc={rc}");
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0(
                    d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
                )
            };
            assert_eq!(rc, 0, "[{name}] laiath_esimd_dequant_matvec_ptq1_0 rc={rc}");
            let mut h_out = vec![0f32; nrows];
            d_out.copy_to_host(&mut h_out).expect("d2h output");
            if let Some(i) = h_out.iter().position(|v| !v.is_finite()) {
                panic!("[{name}] non-finite output at row {i}: {} (unwritten row or overflow)", h_out[i]);
            }
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  ptq1_0 {name}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_dequant_matvec_ptq1_0 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_dequant_matvec_ptq1_0 default (DPAS unless LAIATH_PTQ1_0_GEMV_DPAS=0)
// vs laiath_esimd_dequant_matvec_ptq1_0_xve (always the XVE fp32 path, the code the
// env opt-out routes to). Each entry is R2R bit-exact; the two agree per row within
// 5e-2 of the case's max |xve| (the DPAS path's fp16 coefficient tolerance).
// Edge-block cases on DPAS-path shapes (nrows > 2048, ncols % 256 == 0):
//   zero_block    : 128-block 0 all zero, rest normal.
//   denorm_block  : 128-block 1 denormal-only (|x| < 2^-126), rest normal.
//   all_zero      : whole input zero -> every row exactly 0 on both paths.
//   all_denorm    : whole input denormal, d = 30000 so the fp32 sums are normal
//                   (~1e-33); before the scale clamp the DPAS path gave 0 here.
//                   If the XVE path flushes denormal inputs (all-zero output) the
//                   DPAS output must also be all zero.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_dequant_matvec_ptq1_0_dpas_vs_xve_and_edge_blocks() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // (name, nrows, ncols, input kind, d override)
    #[derive(Clone, Copy)]
    enum Kind { Normal, ZeroBlock, DenormBlock, AllZero, AllDenorm }
    let cases: &[(&str, usize, usize, Kind, Option<f32>)] = &[
        ("ffn_gate_up", 17408, 5120, Kind::Normal, None),
        ("ffn_down", 5120, 17408, Kind::Normal, None),
        ("p6144x5120", 6144, 5120, Kind::Normal, None),
        ("dpas_row_tail", 2050, 5120, Kind::Normal, None),
        ("zero_block", 4096, 5120, Kind::ZeroBlock, None),
        ("denorm_block", 4096, 5120, Kind::DenormBlock, None),
        ("all_zero", 4096, 5120, Kind::AllZero, None),
        ("all_denorm", 4096, 5120, Kind::AllDenorm, Some(30000.0)),
    ];

    for &(name, nrows, ncols, kind, d_override) in cases {
        let nbytes = nrows * (ncols / 128) * 28;
        let mut rng = Q4kR2rRng(0x143_D9A5 ^ (nrows as u64) ^ ((ncols as u64) << 20));
        let mut packed = vec![0u8; nbytes];
        for blk in packed.chunks_exact_mut(28) {
            for b in &mut blk[..26] {
                *b = rng.byte();
            }
            let dv = d_override.unwrap_or_else(|| 0.005 + 0.03 * rng.unit());
            let d = half::f16::from_f32(dv).to_bits().to_le_bytes();
            blk[26] = d[0];
            blk[27] = d[1];
        }
        // Denormal value in +-[2^-136, 2^-126): bits with exponent field 0.
        let denorm =|rng: &mut Q4kR2rRng| -> f32 {
            let mant = ((rng.next_u64() >> 41) as u32 & 0x007F_FFFF) | 0x0000_2000;
            let sign = if rng.byte() & 1 == 1 { 0x8000_0000u32 } else { 0 };
            f32::from_bits(sign | mant)
        };
        let mut input: Vec<f32> = (0..ncols).map(|_| 4.0 * rng.unit() - 2.0).collect();
        match kind {
            Kind::Normal => {}
            Kind::ZeroBlock => input[..128].iter_mut().for_each(|v| *v = 0.0),
            Kind::DenormBlock => {
                for v in &mut input[128..256] {
                    *v = denorm(&mut rng);
                }
            }
            Kind::AllZero => input.iter_mut().for_each(|v| *v = 0.0),
            Kind::AllDenorm => {
                for v in &mut input {
                    *v = denorm(&mut rng);
                }
            }
        }

        let d_w = gpu.alloc::<u8>(nbytes).expect("alloc packed");
        d_w.copy_from_host(&packed).expect("h2d packed");
        let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_out = gpu.alloc::<f32>(nrows).expect("alloc out");
        let d_ref = gpu.alloc::<f32>(nrows).expect("alloc ref");
        d_out.copy_from_host(&vec![f32::NAN; nrows]).expect("poison out");
        d_ref.copy_from_host(&vec![f32::NAN; nrows]).expect("poison ref");

        println!("  ptq1_0 dpas_vs_xve {name} nrows={nrows} ncols={ncols}");
        let mut h_def = vec![0f32; nrows];
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0(
                    d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
                )
            };
            assert_eq!(rc, 0, "[{name}] laiath_esimd_dequant_matvec_ptq1_0 rc={rc}");
            d_out.copy_to_host(&mut h_def).expect("d2h output");
            h_def.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        let mut h_xve = vec![0f32; nrows];
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0_xve(
                    d_w.as_ptr(), d_in.as_ptr(), d_ref.as_mut_ptr(), nrows as i32, ncols as i32,
                )
            };
            assert_eq!(rc, 0, "[{name}] laiath_esimd_dequant_matvec_ptq1_0_xve rc={rc}");
            d_ref.copy_to_host(&mut h_xve).expect("d2h ref");
            h_xve.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });

        for (i, (&a, &b)) in h_def.iter().zip(&h_xve).enumerate() {
            assert!(a.is_finite() && b.is_finite(), "[{name}] non-finite row {i}: default={a} xve={b}");
        }
        let max_ref = h_xve.iter().fold(0f32, |m, v| m.max(v.abs()));
        match kind {
            Kind::AllZero => {
                assert!(h_def.iter().chain(&h_xve).all(|v| *v == 0.0), "[{name}] zero input gave non-zero rows");
            }
            Kind::AllDenorm if max_ref == 0.0 => {
                assert!(h_def.iter().all(|v| *v == 0.0), "[{name}] XVE flushed denormals to 0 but default path did not");
                println!("  ptq1_0 dpas_vs_xve {name}: XVE path flushes denormal inputs (all-zero); default matches");
            }
            _ => {
                assert!(max_ref > 0.0, "[{name}] reference output all zero");
                let mut max_err = 0f32;
                for (i, (&a, &b)) in h_def.iter().zip(&h_xve).enumerate() {
                    let e = (a - b).abs() / max_ref;
                    assert!(e <= 5e-2, "[{name}] row {i}: default={a} xve={b} rel_to_max={e} > 5e-2");
                    max_err = max_err.max(e);
                }
                println!("  ptq1_0 dpas_vs_xve {name}: max |default-xve|/max|xve| = {max_err:.3e}");
            }
        }
        println!("  ptq1_0 dpas_vs_xve {name}: PASS");
    }
    println!("*** PASS (laiath_esimd_dequant_matvec_ptq1_0 DPAS vs XVE + edge blocks) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_gemm_ptq1_0 — PTQ1_0 (ggml type 143) prefill GEMM (K2), LGRF
// satellite (prefill_gemm_ptq1_0_lgrf.cpp). Fused path (K >= 16384 && K > N,
// N % 16 == 0, (K/128) % 4 == 0, 64-B aligned packed/output): f32->bf16 stage of
// X into the shared pgq arena + one fused decode + bf16 DPAS kernel (WG 256x256,
// double-buffered SLM weight tile). Short-K path (K < 16384 && K < N, same
// tile/alignment rules): same X stage + the persistent split-barrier kernel
// (FFN gate/up n=17408 k=5120, and the out proj n=5120 k=6144). Every other shape -> the main-DLL oneDNN
// chain (laiath_esimd_gemm_ptq1_0_onednn). Covers the FFN-down production M
// values (1020 / 2517 / 4096), the m>64 floor (65), an M tail past a 256 tile
// (4097), a K=16384 N=4096 fused shape, an N tail past a 256 tile (N=4112),
// and two non-fused shapes.
// Path proof per shape: the public entry is compared to a direct oneDNN-chain
// call: bit-identical on non-fused shapes, bit-different but close on fused
// shapes (skipped when LAIATH_PTQ1_0_GEMM_FUSED=0 forces the oneDNN path).
// Output buffer is poisoned once and never reset between runs.
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn laiath_esimd_gemm_ptq1_0_onednn(
        packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32,
    ) -> i32;
}

fn ptq1_0_packed_fixture(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Q4kR2rRng(seed);
    let mut packed = vec![0u8; n * (k / 128) * 28];
    for blk in packed.chunks_exact_mut(28) {
        for b in &mut blk[..26] {
            *b = rng.byte();
        }
        let d = half::f16::from_f32(0.005 + 0.03 * rng.unit()).to_bits().to_le_bytes();
        blk[26] = d[0];
        blk[27] = d[1];
    }
    packed
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_gemm_ptq1_0_fused_and_fallback_shapes() {
    use laiath_kernels::onednn;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let forced_off = matches!(std::env::var("LAIATH_PTQ1_0_GEMM_FUSED").as_deref(), Ok("0") | Ok("off"));

    // Pre-grow the shared staging arena once (as the engine does at init) so no
    // free-then-bigger-malloc happens while an earlier launch is in flight.
    // oneDNN chain need at m=4097 n=5120 k=17408 ~= 233 MB.
    let rc = unsafe { onednn::laiath_pgq_scratch_reserve(256 << 20, 0) };
    assert_eq!(rc, 0, "laiath_pgq_scratch_reserve rc={rc}");

    // (name, m, n, k, fused_expected)
    let shapes: &[(&str, usize, usize, usize, bool)] = &[
        ("down_m65", 65, 5120, 17408, true),
        ("down_m1020", 1020, 5120, 17408, true),
        ("down_m2517", 2517, 5120, 17408, true),
        ("down_m4096", 4096, 5120, 17408, true),
        ("down_m4097_tail", 4097, 5120, 17408, true),
        ("k16384_n4096_m1020", 1020, 4096, 16384, true),
        ("n_tail_n4112_k16384_m130", 130, 4112, 16384, true),
        // short-K path (K < 16384 && K < N): FFN gate/up production M values, the m>64
        // floor, an M tail, a K=5120 family shape and an N tail past a 256 tile.
        ("gate_up_m65", 65, 17408, 5120, true),
        ("gate_up_m300", 300, 17408, 5120, true),
        ("gate_up_m1019", 1019, 17408, 5120, true),
        ("gate_up_m2517", 2517, 17408, 5120, true),
        ("gate_up_m4096", 4096, 17408, 5120, true),
        ("n10240_k5120_m300", 300, 10240, 5120, true),
        ("n_tail_n4112_k2048_m130", 130, 4112, 2048, true),
        // out proj N=5120 K=6144 (K > N) on the short-K persistent kernel: production M
        // values (1019 / 2517 / 4096), the m>64 floor and an M tail.
        ("outproj_m65", 65, 5120, 6144, true),
        ("outproj_m1019", 1019, 5120, 6144, true),
        ("outproj_m2517", 2517, 5120, 6144, true),
        ("outproj_m4096", 4096, 5120, 6144, true),
        ("outproj_m4097_tail", 4097, 5120, 6144, true),
        ("attn_kv_n1024_k5120_nonfused", 300, 1024, 5120, false),
    ];

    // Interleaved dispatches: one non-fused and one fused small shape.
    let il: [(usize, usize, usize); 2] = [(80, 256, 1024), (65, 256, 16384)];
    let mut il_bufs = Vec::new();
    for (i, &(m, n, k)) in il.iter().enumerate() {
        let w = ptq1_0_packed_fixture(n, k, 0x143_7000 + i as u64);
        let d_w = gpu.alloc::<u8>(w.len()).expect("alloc il w");
        d_w.copy_from_host(&w).expect("h2d il w");
        let d_x = gpu.alloc::<f32>(m * k).expect("alloc il x");
        d_x.copy_from_host(&vec![0.25f32; m * k]).expect("h2d il x");
        let d_y = gpu.alloc::<f32>(m * n).expect("alloc il y");
        il_bufs.push((m, n, k, d_w, d_x, d_y));
    }

    for &(name, m, n, k, fused_expected) in shapes {
        let packed = ptq1_0_packed_fixture(n, k, 0x143_6E6D ^ (n as u64) ^ ((k as u64) << 20));
        let mut rng = Q4kR2rRng(0x143_0A11 ^ (m as u64) ^ ((k as u64) << 24));
        let input: Vec<f32> = (0..m * k).map(|_| 4.0 * rng.unit() - 2.0).collect();

        let d_w = gpu.alloc::<u8>(packed.len()).expect("alloc packed");
        d_w.copy_from_host(&packed).expect("h2d packed");
        let d_in = gpu.alloc::<f32>(m * k).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_out = gpu.alloc::<f32>(m * n).expect("alloc out");
        d_out.copy_from_host(&vec![f32::NAN; m * n]).expect("poison out");
        assert_eq!(d_w.as_ptr() as usize % 64, 0, "[{name}] packed not 64-B aligned");
        assert_eq!(d_out.as_ptr() as usize % 64, 0, "[{name}] output not 64-B aligned");

        println!("  gemm_ptq1_0 {name} m={m} n={n} k={k} fused_expected={fused_expected}");
        let mut last: Vec<u8> = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            for (im, in_, ik, d_iw, d_ix, d_iy) in &il_bufs {
                let rc = unsafe {
                    onednn::laiath_esimd_gemm_ptq1_0(
                        d_iw.as_ptr(), d_ix.as_ptr(), d_iy.as_mut_ptr(), *im as i32, *in_ as i32, *ik as i32,
                    )
                };
                assert_eq!(rc, 0, "[{name}] interleave gemm_ptq1_0 rc={rc}");
            }
            let rc = unsafe {
                onednn::laiath_esimd_gemm_ptq1_0(
                    d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), m as i32, n as i32, k as i32,
                )
            };
            assert_eq!(rc, 0, "[{name}] laiath_esimd_gemm_ptq1_0 rc={rc}");
            let mut h_out = vec![0f32; m * n];
            d_out.copy_to_host(&mut h_out).expect("d2h output");
            if let Some(i) = h_out.iter().position(|v| !v.is_finite()) {
                panic!("[{name}] non-finite output at ({}, {}): {}", i / n, i % n, h_out[i]);
            }
            last = h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });

        // Path proof against a direct oneDNN-chain call (separate output buffer).
        let d_ref = gpu.alloc::<f32>(m * n).expect("alloc ref out");
        let rc = unsafe {
            laiath_esimd_gemm_ptq1_0_onednn(d_w.as_ptr(), d_in.as_ptr(), d_ref.as_mut_ptr(), m as i32, n as i32, k as i32)
        };
        assert_eq!(rc, 0, "[{name}] laiath_esimd_gemm_ptq1_0_onednn rc={rc}");
        let mut h_ref = vec![0f32; m * n];
        d_ref.copy_to_host(&mut h_ref).expect("d2h ref");
        let ref_bytes: Vec<u8> = h_ref.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        let h_out: Vec<f32> = last.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let max_ref = h_ref.iter().fold(0f32, |a, v| a.max(v.abs()));
        let max_abs = h_out.iter().zip(&h_ref).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        println!("    vs oneDNN chain: max_abs={max_abs:.3e} max|ref|={max_ref:.3e} bit_identical={}",
                 ref_bytes == last);
        if fused_expected && !forced_off {
            assert_ne!(ref_bytes, last, "[{name}] fused shape produced oneDNN-identical bytes (fused path not taken?)");
            assert!(max_abs <= 1e-2 * max_ref, "[{name}] fused vs oneDNN max_abs {max_abs} > 1% of max|ref| {max_ref}");
        } else {
            assert_eq!(ref_bytes, last, "[{name}] non-fused shape differs from the oneDNN chain");
        }
        println!("  gemm_ptq1_0 {name}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_gemm_ptq1_0 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_gemm_ptq1_0_ex flag bit0 (reuse the previous bf16 X stage): the
// prefill gate->up (n=17408) and qkv(n=10240)->z(n=6144) pairs at K=5120 read the
// same X. Checks per (pair, m) with m = 2560 (FFN bucket), 2509 (GDN seq_len) and
// 301 (non-multiple tail):
//  (1) bitwise: second GEMM with reuse == second GEMM without reuse, R2R across
//      runs, output poisoned (NaN) before every run (every element written);
//  (2) engagement proof: X overwritten on device after the first GEMM (a caller
//      contract violation, used only here) -> the reuse call still yields the OLD-X
//      result, i.e. the stage really was skipped;
//  (3) invalidation: another pgq arena user between the calls (oneDNN chain), or a
//      different m, forces a re-stage -> result equals a fresh NEW-X call.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_gemm_ptq1_0_x_stage_reuse_bitwise() {
    use laiath_kernels::onednn;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    if matches!(std::env::var("LAIATH_PTQ1_0_GEMM_FUSED").as_deref(), Ok("0") | Ok("off")) {
        println!("SKIP: LAIATH_PTQ1_0_GEMM_FUSED=0 (no X stage to reuse)");
        return;
    }
    let rc = unsafe { onednn::laiath_pgq_scratch_reserve(256 << 20, 0) };
    assert_eq!(rc, 0, "laiath_pgq_scratch_reserve rc={rc}");
    let k = 5120usize;
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };

    // (pair name, n_first, n_second)
    let pairs: &[(&str, usize, usize)] = &[("gate_up", 17408, 17408), ("qkv_z", 10240, 6144)];
    for &(pname, n1, n2) in pairs {
        let w1 = ptq1_0_packed_fixture(n1, k, 0x143_E001 ^ n1 as u64);
        let w2 = ptq1_0_packed_fixture(n2, k, 0x143_E002 ^ ((n2 as u64) << 8));
        let d_w1 = gpu.alloc::<u8>(w1.len()).expect("alloc w1");
        d_w1.copy_from_host(&w1).expect("h2d w1");
        let d_w2 = gpu.alloc::<u8>(w2.len()).expect("alloc w2");
        d_w2.copy_from_host(&w2).expect("h2d w2");
        for &m in &[2560usize, 2509, 301] {
            let name = format!("{pname}_m{m}");
            let mut rng = Q4kR2rRng(0x143_E0E0 ^ (m as u64) ^ ((n1 as u64) << 20));
            let xa: Vec<f32> = (0..m * k).map(|_| 4.0 * rng.unit() - 2.0).collect();
            let xb: Vec<f32> = (0..m * k).map(|_| 4.0 * rng.unit() - 2.0).collect();
            let d_x = gpu.alloc::<f32>(m * k).expect("alloc x");
            let d_y1 = gpu.alloc::<f32>(m * n1).expect("alloc y1");
            let d_y2 = gpu.alloc::<f32>(m * n2).expect("alloc y2");
            let poison2 = vec![f32::NAN; m * n2];
            let gemm = |w: &laiath_kernels::gpu::DeviceBuffer<u8>, y: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize, mm: usize, flags: i32| {
                let rc = unsafe {
                    onednn::laiath_esimd_gemm_ptq1_0_ex(w.as_ptr(), d_x.as_ptr(), y.as_mut_ptr(), mm as i32, n as i32, k as i32, flags)
                };
                assert_eq!(rc, 0, "[{name}] gemm_ptq1_0_ex rc={rc} flags={flags}");
            };
            let read2 = || -> Vec<f32> {
                let mut h = vec![0f32; m * n2];
                d_y2.copy_to_host(&mut h).expect("d2h y2");
                if let Some(i) = h.iter().position(|v| !v.is_finite()) {
                    panic!("[{name}] non-finite/unwritten output at ({}, {}): {}", i / n2, i % n2, h[i]);
                }
                h
            };

            // References without reuse, X = A and X = B.
            d_x.copy_from_host(&xa).expect("h2d xa");
            d_y2.copy_from_host(&poison2).expect("poison");
            gemm(&d_w2, &d_y2, n2, m, 0);
            let ref_a = to_bytes(&read2());
            d_x.copy_from_host(&xb).expect("h2d xb");
            d_y2.copy_from_host(&poison2).expect("poison");
            gemm(&d_w2, &d_y2, n2, m, 0);
            let ref_b = to_bytes(&read2());
            assert_ne!(ref_a, ref_b, "[{name}] fixture: X=A and X=B give the same output");

            // (1) bitwise + R2R, X = A.
            d_x.copy_from_host(&xa).expect("h2d xa");
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                d_y2.copy_from_host(&poison2).expect("poison");
                gemm(&d_w1, &d_y1, n1, m, 0);
                gemm(&d_w2, &d_y2, n2, m, 1);
                let got = to_bytes(&read2());
                assert_eq!(got, ref_a, "[{name}] reuse output differs from the non-reuse output");
                got
            });

            // (2) engagement: X overwritten (A -> B) between the calls, reuse keeps OLD X.
            d_x.copy_from_host(&xa).expect("h2d xa");
            gemm(&d_w1, &d_y1, n1, m, 0);
            gpu.sync();
            d_x.copy_from_host(&xb).expect("h2d xb");
            d_y2.copy_from_host(&poison2).expect("poison");
            gemm(&d_w2, &d_y2, n2, m, 1);
            assert_eq!(to_bytes(&read2()), ref_a, "[{name}] reuse flag did not skip the X stage");

            // (3a) another pgq arena user in between -> re-stage (NEW X).
            d_x.copy_from_host(&xa).expect("h2d xa");
            gemm(&d_w1, &d_y1, n1, m, 0);
            let rc = unsafe {
                laiath_esimd_gemm_ptq1_0_onednn(d_w1.as_ptr(), d_x.as_ptr(), d_y1.as_mut_ptr(), 80, 256, 1024)
            };
            assert_eq!(rc, 0, "[{name}] interleaved oneDNN chain rc={rc}");
            gpu.sync();
            d_x.copy_from_host(&xb).expect("h2d xb");
            d_y2.copy_from_host(&poison2).expect("poison");
            gemm(&d_w2, &d_y2, n2, m, 1);
            assert_eq!(to_bytes(&read2()), ref_b, "[{name}] stale X stage reused after an arena user");

            // (3b) different m on the first call -> re-stage (NEW X).
            d_x.copy_from_host(&xa).expect("h2d xa");
            gemm(&d_w1, &d_y1, n1, m - 1, 0);
            gpu.sync();
            d_x.copy_from_host(&xb).expect("h2d xb");
            d_y2.copy_from_host(&poison2).expect("poison");
            gemm(&d_w2, &d_y2, n2, m, 1);
            assert_eq!(to_bytes(&read2()), ref_b, "[{name}] stale X stage reused across a different m");
            println!("  gemm_ptq1_0_ex reuse {name}: PASS (bitwise, engaged, invalidated)");
        }
    }
    println!("*** PASS (laiath_esimd_gemm_ptq1_0_ex X-stage reuse) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_gdn_prep_f32 — fused GDN f32 prefill prep (conv1d k=4 + SiLU +
// Q/K/V split/expand, kernel_optimizer r7). Qwen3.6-27B / Bonsai-27B GDN shape
// C=10240 (n_qk=16, n_v=48, s_k=128), production seq values (1019 / 4096), the
// small floor (65) and a token tail (4097), with and without conv history.
//
// conv_state is read (has_state=1) and rewritten in place, so it is reset to
// the same input before every launch; q/k/v outputs are NOT reset (residue).
// Path proof: the result must be bit-identical to the in-tree chain
// transpose -> conv1d_depthwise[_with_state] -> esimd_silu ->
// qkv_split_expand_seq_v2 (+ gdn_save_conv_state when has_state=0).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_gdn_prep_f32_vs_chain() {
    use laiath_kernels::elementwise as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (n_qk, n_v, s_k, ks) = (16usize, 48usize, 128usize, 4usize);
    let (qd, vd) = (n_qk * s_k, n_v * s_k);
    let c = 2 * qd + vd;
    let pad = ks - 1;

    // Unsupported shape (seq < 3) reports 1 without launching.
    {
        let d_x = gpu.alloc::<f32>(2 * c).expect("alloc x");
        let d_w = gpu.alloc::<f32>(c * ks).expect("alloc w");
        let d_s = gpu.alloc::<f32>(c * pad).expect("alloc s");
        let d_o = gpu.alloc::<f32>(2 * vd).expect("alloc o");
        let rc = unsafe {
            ew::laiath_esimd_gdn_prep_f32(d_x.as_ptr(), d_w.as_ptr(), d_s.as_mut_ptr(), 0,
                d_o.as_mut_ptr(), d_o.as_mut_ptr(), d_o.as_mut_ptr(),
                2, c as i32, n_qk as i32, n_v as i32, s_k as i32, ks as i32)
        };
        assert_eq!(rc, 1, "seq=2 must be reported unsupported (rc={rc})");
    }

    // Interleaved unrelated dispatch (a small fused prep on its own buffers).
    let il_seq = 8usize;
    let d_il_x = gpu.alloc::<f32>(il_seq * c).expect("alloc il x");
    d_il_x.copy_from_host(&vec![0.5f32; il_seq * c]).expect("h2d il x");
    let d_il_w = gpu.alloc::<f32>(c * ks).expect("alloc il w");
    d_il_w.copy_from_host(&vec![0.25f32; c * ks]).expect("h2d il w");
    let d_il_s = gpu.alloc::<f32>(c * pad).expect("alloc il s");
    let d_il_q = gpu.alloc::<f32>(il_seq * vd).expect("alloc il q");
    let d_il_k = gpu.alloc::<f32>(il_seq * vd).expect("alloc il k");
    let d_il_v = gpu.alloc::<f32>(il_seq * vd).expect("alloc il v");

    for &(seq, has_state) in &[(65usize, 0i32), (65, 1), (1019, 0), (1019, 1),
                                (4096, 0), (4096, 1), (4097, 0), (4097, 1)] {
        let name = format!("seq{seq}_h{has_state}");
        let mut rng = Q4kR2rRng(0x6D9_0000 ^ (seq as u64) ^ ((has_state as u64) << 32));
        let qkv: Vec<f32> = (0..seq * c).map(|_| 6.0 * rng.unit() - 3.0).collect();
        let w: Vec<f32> = (0..c * ks).map(|_| 1.2 * rng.unit() - 0.6).collect();
        let st0: Vec<f32> = (0..c * pad).map(|_| 4.0 * rng.unit() - 2.0).collect();

        let d_qkv = gpu.alloc::<f32>(seq * c).expect("alloc qkv");
        d_qkv.copy_from_host(&qkv).expect("h2d qkv");
        let d_w = gpu.alloc::<f32>(c * ks).expect("alloc w");
        d_w.copy_from_host(&w).expect("h2d w");
        let d_st = gpu.alloc::<f32>(c * pad).expect("alloc state");
        let d_q = gpu.alloc::<f32>(seq * vd).expect("alloc q");
        let d_k = gpu.alloc::<f32>(seq * vd).expect("alloc k");
        let d_v = gpu.alloc::<f32>(seq * vd).expect("alloc v");
        for d in [&d_q, &d_k, &d_v] {
            d.copy_from_host(&vec![f32::NAN; seq * vd]).expect("poison out");
        }

        println!("  gdn_prep_f32 {name} C={c}");
        let read_all = |q: &laiath_kernels::gpu::DeviceBuffer<f32>, k: &laiath_kernels::gpu::DeviceBuffer<f32>,
                        v: &laiath_kernels::gpu::DeviceBuffer<f32>, s: &laiath_kernels::gpu::DeviceBuffer<f32>| -> Vec<u8> {
            let mut out = Vec::with_capacity((3 * seq * vd + c * pad) * 4);
            let mut h = vec![0f32; seq * vd];
            for d in [q, k, v] {
                d.copy_to_host(&mut h).expect("d2h out");
                if let Some(i) = h.iter().position(|x| !x.is_finite()) {
                    panic!("[{name}] non-finite output at ({}, {}): {}", i / vd, i % vd, h[i]);
                }
                out.extend(h.iter().flat_map(|x| x.to_bits().to_le_bytes()));
            }
            let mut hs = vec![0f32; c * pad];
            s.copy_to_host(&mut hs).expect("d2h state");
            out.extend(hs.iter().flat_map(|x| x.to_bits().to_le_bytes()));
            out
        };
        let mut last: Vec<u8> = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                ew::laiath_esimd_gdn_prep_f32(d_il_x.as_ptr(), d_il_w.as_ptr(), d_il_s.as_mut_ptr(), 0,
                    d_il_q.as_mut_ptr(), d_il_k.as_mut_ptr(), d_il_v.as_mut_ptr(),
                    il_seq as i32, c as i32, n_qk as i32, n_v as i32, s_k as i32, ks as i32)
            };
            assert_eq!(rc, 0, "[{name}] interleave gdn_prep rc={rc}");
            d_st.copy_from_host(&st0).expect("reset state");
            let rc = unsafe {
                ew::laiath_esimd_gdn_prep_f32(d_qkv.as_ptr(), d_w.as_ptr(), d_st.as_mut_ptr(), has_state,
                    d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                    seq as i32, c as i32, n_qk as i32, n_v as i32, s_k as i32, ks as i32)
            };
            assert_eq!(rc, 0, "[{name}] laiath_esimd_gdn_prep_f32 rc={rc}");
            last = read_all(&d_q, &d_k, &d_v, &d_st);
            last.clone()
        });

        // Path proof against the in-tree chain (separate buffers).
        let d_chf = gpu.alloc::<f32>(seq * c).expect("alloc chfirst");
        let d_conv = gpu.alloc::<f32>(seq * c).expect("alloc conv");
        let d_rst = gpu.alloc::<f32>(c * pad).expect("alloc ref state");
        d_rst.copy_from_host(&st0).expect("h2d ref state");
        let d_rq = gpu.alloc::<f32>(seq * vd).expect("alloc ref q");
        let d_rk = gpu.alloc::<f32>(seq * vd).expect("alloc ref k");
        let d_rv = gpu.alloc::<f32>(seq * vd).expect("alloc ref v");
        unsafe {
            let rc = ew::laiath_esimd_transpose_seq_chfirst_f32(d_qkv.as_ptr(), d_chf.as_mut_ptr(), seq as i32, c as i32);
            assert_eq!(rc, 0, "[{name}] chain transpose rc={rc}");
            let rc = if has_state != 0 {
                ew::laiath_conv1d_depthwise_with_state(d_chf.as_ptr(), d_w.as_ptr(), d_conv.as_mut_ptr(),
                    c as i32, seq as i32, ks as i32, d_rst.as_mut_ptr(), 1)
            } else {
                ew::laiath_conv1d_depthwise(d_chf.as_ptr(), d_w.as_ptr(), d_conv.as_mut_ptr(),
                    c as i32, seq as i32, ks as i32)
            };
            assert_eq!(rc, 0, "[{name}] chain conv rc={rc}");
            let rc = ew::laiath_esimd_silu(d_conv.as_ptr(), d_conv.as_mut_ptr(), (seq * c) as i32);
            assert_eq!(rc, 0, "[{name}] chain silu rc={rc}");
            let rc = ew::laiath_esimd_qkv_split_expand_seq_v2(d_conv.as_ptr(), d_rq.as_mut_ptr(), d_rk.as_mut_ptr(),
                d_rv.as_mut_ptr(), seq as i32, n_qk as i32, n_v as i32, s_k as i32);
            assert_eq!(rc, 0, "[{name}] chain split rc={rc}");
            if has_state == 0 {
                let rc = ew::laiath_gdn_save_conv_state(d_chf.as_ptr(), d_rst.as_mut_ptr(), c as i32, seq as i32, pad as i32);
                assert_eq!(rc, 0, "[{name}] chain save_conv_state rc={rc}");
            }
        }
        let ref_bytes = read_all(&d_rq, &d_rk, &d_rv, &d_rst);
        let n_diff = ref_bytes.chunks_exact(4).zip(last.chunks_exact(4)).filter(|(a, b)| a != b).count();
        println!("    vs chain: differing f32 words={n_diff} of {}", ref_bytes.len() / 4);
        assert_eq!(n_diff, 0, "[{name}] fused prep differs from the chain");
        println!("  gdn_prep_f32 {name}: PASS (bit-exact across {R2R_RUNS} runs, bit-identical to chain)");
    }
    println!("*** PASS (laiath_esimd_gdn_prep_f32 R2R) ***");
}

// ---------------------------------------------------------------------------
// WP-R6-Q4K: product Q4_K SoA m=1 entry (`laiath_dequant_matvec_q4_k_soa_aosparity`) at the three MiniCPM5 decode shapes served by
// the q4kk row body v2 (6144x2048, 2048x2048, 2048x6144). NaN-prefilled output before EVERY launch, >= 2 launches, to_bits equal,
// all rows written (no NaN left).
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4k_decode_shapes_r6_body_v2() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &(nrows, ncols) in &[(6144usize, 2048usize), (2048, 2048), (2048, 6144)] {
        let bpr = ncols / Q4K_QK_K;
        let plane = nrows * bpr;
        let mut rng = Q4kR2rRng(0x6A04_2020 ^ (nrows as u64) ^ ((ncols as u64) << 20));
        let d: Vec<u16> = (0..plane).map(|_| half::f16::from_f32(0.003 + 0.012 * rng.unit()).to_bits()).collect();
        let dmin: Vec<u16> = (0..plane).map(|_| half::f16::from_f32(0.001 + 0.006 * rng.unit()).to_bits()).collect();
        let scales: Vec<u8> = (0..plane * 12).map(|_| rng.byte()).collect();
        let qs: Vec<u8> = (0..plane * 128).map(|_| rng.byte()).collect();
        let input: Vec<f32> = (0..ncols).map(|_| 2.0 * rng.unit() - 1.0).collect();
        let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
        let d_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
        let d_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
        let d_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
        d_d.copy_from_host(&d).expect("h2d d");
        d_dmin.copy_from_host(&dmin).expect("h2d dmin");
        d_sc.copy_from_host(&scales).expect("h2d scales");
        d_qs.copy_from_host(&qs).expect("h2d qs");
        let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_out = gpu.alloc::<f32>(nrows).expect("alloc out");
        let nan = vec![f32::NAN; nrows];
        println!("  q4k_decode_r6_v2 {nrows}x{ncols}");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_out.copy_from_host(&nan).expect("h2d NaN prefill");
            let rc = unsafe {
                dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                    d_d.as_ptr() as *const u8,
                    d_dmin.as_ptr() as *const u8,
                    d_sc.as_ptr(),
                    d_qs.as_ptr(),
                    d_in.as_ptr(),
                    d_out.as_mut_ptr(),
                    nrows as i32,
                    ncols as i32,
                )
            };
            assert_eq!(rc, 0, "[{nrows}x{ncols}] laiath_dequant_matvec_q4_k_soa_aosparity rc={rc}");
            let mut h_out = vec![0f32; nrows];
            d_out.copy_to_host(&mut h_out).expect("d2h output");
            assert!(h_out.iter().all(|v| v.is_finite()), "[{nrows}x{ncols}] NaN/Inf left in output (row not written)");
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  q4k_decode_r6_v2 {nrows}x{ncols}: PASS (bit-exact across {R2R_RUNS} runs, NaN-prefilled)");
    }
    println!("*** PASS (q4k decode shapes r6 body v2 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16 (+ _m) — issue #1007,
// the NEW fused Q4_K shexp-down + scaled_accum kernel (pruned-v2's 20/40
// Q4_K-down MoE layers). Distinct kernel from the aosparity matvec above; it
// adds the Q4_K affine dequant inner body AND a read-modify-write into a bf16
// accumulator (prev + scalar*dot, round-to-nearest-even bf16 pack).
//
// R2R risk surface: the per-row `simd<float,32>` accumulator is init'd to 0 in
// kernel and reduced once with detail::sum — no cross-lane residue vector like
// the shift_group_left class, and no SLM/atomics (one thread per output row,
// or per (tok,row) in the _m variant), so each accum element has a single
// writer. This test asserts that (a) the dequant+reduce is bit-exact across
// runs and (b) the RMW epilogue is bit-exact.
//
// NOTE (RMW, not the usual residue convention): this kernel READS accum_bf16
// as an input (prev) and writes the updated value back. So — unlike the
// output-only kernels above that deliberately leave the output buffer un-reset
// to preserve residue — here the accumulator MUST be reset to the SAME input
// state before every launch. Without the reset, run N would read run N-1's
// output as `prev`, producing a legitimately different result that is NOT a
// nondeterminism bug. Resetting isolates the determinism question to the
// dequant/reduce/pack, which is the actual R2R surface.
// ---------------------------------------------------------------------------

fn q4k_down_fixture(nrows: usize, ncols: usize, seed: u64)
    -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<u8>) {
    let bpr = ncols / Q4K_QK_K;
    let plane = nrows * bpr;
    let mut rng = Q4kR2rRng(seed);
    let mut d = vec![0u16; plane];
    let mut dmin = vec![0u16; plane];
    for i in 0..plane {
        d[i] = half::f16::from_f32(0.003 + 0.012 * rng.unit()).to_bits();
        dmin[i] = half::f16::from_f32(0.001 + 0.006 * rng.unit()).to_bits();
    }
    let mut scales = vec![0u8; plane * 12];
    for b in &mut scales { *b = rng.byte(); }
    let mut qs = vec![0u8; plane * 128];
    for b in &mut qs { *b = rng.byte(); }
    (d, dmin, scales, qs)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_shexp_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Down-projection shexp shapes: nrows=hidden-ish, ncols=intermediate.
    // Include a partial/tail nrows to stress the one-thread-per-row grid tail.
    let shapes: &[(&str, usize, usize)] = &[
        ("shexp_down", 2048, 512),
        ("shexp_down_wide", 512, 2048),
        ("tail_partial", 6, 512),
        ("tail_tiny", 2, 256),
    ];

    for &(name, nrows, ncols) in shapes {
        assert_eq!(ncols % Q4K_QK_K, 0, "ncols must be a multiple of QK_K=256");
        let (d, dmin, scales, qs) =
            q4k_down_fixture(nrows, ncols, 0x1007_2020 ^ (nrows as u64) ^ ((ncols as u64) << 20));
        let bpr = ncols / Q4K_QK_K;
        let plane = nrows * bpr;

        let mut rng = Q4kR2rRng(0xACC0_1007 ^ (nrows as u64));
        let input: Vec<f32> = (0..ncols).map(|_| 2.0 * rng.unit() - 1.0).collect();
        // Deterministic bf16 accumulator seed (truncate f32 -> bf16).
        let accum_in: Vec<u16> = (0..nrows)
            .map(|_| ((2.0 * rng.unit() - 1.0).to_bits() >> 16) as u16)
            .collect();
        let scalar: f32 = 0.37;

        let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
        let d_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
        let d_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
        let d_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
        d_d.copy_from_host(&d).expect("h2d d");
        d_dmin.copy_from_host(&dmin).expect("h2d dmin");
        d_sc.copy_from_host(&scales).expect("h2d scales");
        d_qs.copy_from_host(&qs).expect("h2d qs");

        let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_accum = gpu.alloc::<u16>(nrows).expect("alloc accum");
        let d_s = gpu.alloc::<f32>(1).expect("alloc scalar");
        d_s.copy_from_host(&[scalar]).expect("h2d scalar");

        println!("  q4k_shexp_down_scaled_accum {name} nrows={nrows} ncols={ncols}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            // Reset the RMW accumulator to identical input state each run.
            d_accum.copy_from_host(&accum_in).expect("h2d accum reset");
            let rc = unsafe {
                dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(
                    d_d.as_ptr() as *const u8,
                    d_dmin.as_ptr() as *const u8,
                    d_sc.as_ptr(),
                    d_qs.as_ptr(),
                    d_in.as_ptr(),
                    d_accum.as_mut_ptr(),
                    d_s.as_ptr(),
                    nrows as i32,
                    ncols as i32,
                )
            };
            assert_eq!(rc, 0, "[{name}] q4_k shexp down+scaled_accum rc={rc}");

            let mut h_out = vec![0u16; nrows];
            d_accum.copy_to_host(&mut h_out).expect("d2h accum");
            h_out.iter().flat_map(|v| v.to_le_bytes()).collect()
        });

        println!("  q4k_shexp_down_scaled_accum {name}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16 R2R) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m_varied_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Multi-M (speculative/verify batch). WP-P6 weight-reuse tiles: one thread
    // owns a TR-row x TM-token tile, each (tok,row) still a unique writer into
    // accum_bf16[tok*nrows+row]. m list hits TM=2/4/6/8 (m<=8), the m%TM
    // token tail (m=5 in TM=6, m=9 in TM=8) and TR=2 (m=9/16: m>8, nrows even).
    let nrows = 512usize;
    let ncols = 512usize;
    assert_eq!(ncols % Q4K_QK_K, 0);
    let (d, dmin, scales, qs) = q4k_down_fixture(nrows, ncols, 0x1007_2021);
    let bpr = ncols / Q4K_QK_K;
    let plane = nrows * bpr;

    let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
    let d_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
    let d_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
    let d_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
    d_d.copy_from_host(&d).expect("h2d d");
    d_dmin.copy_from_host(&dmin).expect("h2d dmin");
    d_sc.copy_from_host(&scales).expect("h2d scales");
    d_qs.copy_from_host(&qs).expect("h2d qs");

    for &m in &[1usize, 2, 4, 5, 6, 9, 16] {
        let mut rng = Q4kR2rRng(0xACC0_2007 ^ (m as u64));
        let input: Vec<f32> = (0..m * ncols).map(|_| 2.0 * rng.unit() - 1.0).collect();
        let accum_in: Vec<u16> = (0..m * nrows)
            .map(|_| ((2.0 * rng.unit() - 1.0).to_bits() >> 16) as u16)
            .collect();
        let scalar: Vec<f32> = (0..m).map(|tok| 0.37 + 0.01 * tok as f32).collect();

        let d_in = gpu.alloc::<f32>(m * ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_accum = gpu.alloc::<u16>(m * nrows).expect("alloc accum");
        let d_s = gpu.alloc::<f32>(m).expect("alloc scalar");
        d_s.copy_from_host(&scalar).expect("h2d scalar");

        println!("  q4k_shexp_down_scaled_accum_m m={m} nrows={nrows} ncols={ncols}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_accum.copy_from_host(&accum_in).expect("h2d accum reset");
            let rc = unsafe {
                dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(
                    d_d.as_ptr() as *const u8,
                    d_dmin.as_ptr() as *const u8,
                    d_sc.as_ptr(),
                    d_qs.as_ptr(),
                    d_in.as_ptr(),
                    d_accum.as_mut_ptr(),
                    d_s.as_ptr(),
                    nrows as i32,
                    ncols as i32,
                    m as i32,
                )
            };
            assert_eq!(rc, 0, "[m={m}] q4_k shexp down+scaled_accum _m rc={rc}");

            let mut h_out = vec![0u16; m * nrows];
            d_accum.copy_to_host(&mut h_out).expect("d2h accum");
            h_out.iter().flat_map(|v| v.to_le_bytes()).collect()
        });

        println!("  q4k_shexp_down_scaled_accum_m m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m R2R) ***");
}

// ---------------------------------------------------------------------------
// WP-P6 weight-reuse `_m` kernels: Q4_K gate_up+SwiGLU+dot_sigmoid and Q6_K
// down+scaled_accum at the shexp production shape. m=6 -> TM=6 (full tile);
// m=16 -> gate_up TM=6 with a 4-token tail, Q6_K down TM=8 x TR=2. No SLM /
// atomics; each output element (and each per-token scalar) has one writer.
// gate_up outputs are write-only (left un-reset, file convention); the down
// accumulator is RMW and reset per launch (see the Q4_K down note above).
// ---------------------------------------------------------------------------

fn q6k_down_fixture(nrows: usize, ncols: usize, seed: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u16>) {
    let plane = nrows * (ncols / Q4K_QK_K);
    let mut rng = Q4kR2rRng(seed);
    let mut ql = vec![0u8; plane * 128];
    for b in &mut ql { *b = rng.byte(); }
    let mut qh = vec![0u8; plane * 64];
    for b in &mut qh { *b = rng.byte(); }
    let mut sc = vec![0u8; plane * 16];
    for b in &mut sc { *b = rng.byte(); }
    let d: Vec<u16> = (0..plane)
        .map(|_| half::f16::from_f32(0.001 + 0.002 * rng.unit()).to_bits())
        .collect();
    (ql, qh, sc, d)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let rows = 512usize;
    let ncols = 2048usize;
    let plane = rows * (ncols / Q4K_QK_K);
    let up_planes = |seed: u64| {
        let (d, dmin, sc, qs) = q4k_down_fixture(rows, ncols, seed);
        let b_d = gpu.alloc::<u16>(plane).expect("alloc d");
        let b_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
        let b_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
        let b_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
        b_d.copy_from_host(&d).expect("h2d d");
        b_dmin.copy_from_host(&dmin).expect("h2d dmin");
        b_sc.copy_from_host(&sc).expect("h2d scales");
        b_qs.copy_from_host(&qs).expect("h2d qs");
        (b_d, b_dmin, b_sc, b_qs)
    };
    let (g_d, g_dmin, g_sc, g_qs) = up_planes(0x6A1_2026);
    let (u_d, u_dmin, u_sc, u_qs) = up_planes(0x6B2_2026);
    let mut rng = Q4kR2rRng(0x6A1_0001);
    let router_w: Vec<f32> = (0..ncols).map(|_| 0.02 * rng.unit() - 0.01).collect();
    let d_rw = gpu.alloc::<f32>(ncols).expect("alloc router_w");
    d_rw.copy_from_host(&router_w).expect("h2d router_w");

    for &m in &[6usize, 16] {
        let input: Vec<u16> = (0..m * ncols)
            .map(|_| ((2.0 * rng.unit() - 1.0).to_bits() >> 16) as u16)
            .collect();
        let d_in = gpu.alloc::<u16>(m * ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_out = gpu.alloc::<f32>(m * rows).expect("alloc out");
        let d_s = gpu.alloc::<f32>(m).expect("alloc scalar");

        println!("  q4k_shexp_gate_up_m m={m} rows={rows} ncols={ncols}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(
                    g_d.as_ptr() as *const u8, g_dmin.as_ptr() as *const u8,
                    g_sc.as_ptr(), g_qs.as_ptr(),
                    u_d.as_ptr() as *const u8, u_dmin.as_ptr() as *const u8,
                    u_sc.as_ptr(), u_qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(),
                    d_rw.as_ptr(), d_s.as_mut_ptr(),
                    rows as i32, ncols as i32, m as i32,
                )
            };
            assert_eq!(rc, 0, "[m={m}] q4_k shexp gate_up _m rc={rc}");

            let mut h_out = vec![0f32; m * rows];
            d_out.copy_to_host(&mut h_out).expect("d2h out");
            let mut h_s = vec![0f32; m];
            d_s.copy_to_host(&mut h_s).expect("d2h scalar");
            h_out.iter().chain(h_s.iter())
                .flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });

        println!("  q4k_shexp_gate_up_m m={m}: PASS (act+scalar bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m R2R) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let nrows = 2048usize;
    let ncols = 512usize;
    let plane = nrows * (ncols / Q4K_QK_K);
    let (ql, qh, sc, d) = q6k_down_fixture(nrows, ncols, 0x6D4_2026);
    let d_ql = gpu.alloc::<u8>(plane * 128).expect("alloc ql");
    let d_qh = gpu.alloc::<u8>(plane * 64).expect("alloc qh");
    let d_sc = gpu.alloc::<u8>(plane * 16).expect("alloc scales");
    let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
    d_ql.copy_from_host(&ql).expect("h2d ql");
    d_qh.copy_from_host(&qh).expect("h2d qh");
    d_sc.copy_from_host(&sc).expect("h2d scales");
    d_d.copy_from_host(&d).expect("h2d d");

    for &m in &[6usize, 16] {
        let mut rng = Q4kR2rRng(0xACC0_6006 ^ (m as u64));
        let input: Vec<f32> = (0..m * ncols).map(|_| 2.0 * rng.unit() - 1.0).collect();
        let accum_in: Vec<u16> = (0..m * nrows)
            .map(|_| ((2.0 * rng.unit() - 1.0).to_bits() >> 16) as u16)
            .collect();
        let scalar: Vec<f32> = (0..m).map(|tok| 0.37 + 0.01 * tok as f32).collect();

        let d_in = gpu.alloc::<f32>(m * ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_accum = gpu.alloc::<u16>(m * nrows).expect("alloc accum");
        let d_s = gpu.alloc::<f32>(m).expect("alloc scalar");
        d_s.copy_from_host(&scalar).expect("h2d scalar");

        println!("  q6k_shexp_down_scaled_accum_m m={m} nrows={nrows} ncols={ncols}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_accum.copy_from_host(&accum_in).expect("h2d accum reset");
            let rc = unsafe {
                dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
                    d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(),
                    d_d.as_ptr() as *const u8,
                    d_in.as_ptr(), d_accum.as_mut_ptr(), d_s.as_ptr(),
                    nrows as i32, ncols as i32, m as i32,
                )
            };
            assert_eq!(rc, 0, "[m={m}] q6_k shexp down+scaled_accum _m rc={rc}");

            let mut h_out = vec![0u16; m * nrows];
            d_accum.copy_to_host(&mut h_out).expect("d2h accum");
            h_out.iter().flat_map(|v| v.to_le_bytes()).collect()
        });

        println!("  q6k_shexp_down_scaled_accum_m m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_vit_flash_attn_noncausal — R2R determinism at P=200, n_heads=16,
// head_dim=72 (tail/most-OOB-prone shape per docs/reports/
// vit-bf16-gate-oracle-design.md PART 2). Correctness vs PyTorch oracle is
// already covered by test_vit_flash_attn_noncausal_p96_vs_ref /
// test_vit_flash_attn_noncausal_p200_tail in pytorch_reference_test.rs; this
// test only checks that repeated identical-input GPU launches produce
// bit-identical output.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_vit_flash_attn_noncausal_p200() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const P: usize = 200;
    const N_HEADS: usize = 16;
    const HEAD_DIM: usize = 72;

    let n = N_HEADS * P * HEAD_DIM;

    // Deterministic bf16-bit-pattern (u16) Q/K/V host-side. Only R2R
    // bit-exactness across repeated runs is checked here, not correctness
    // against an oracle, so any fixed deterministic pattern suffices.
    let q: Vec<u16> = (0..n)
        .map(|i| ((i as f32 * 0.000_137).sin().to_bits() >> 16) as u16)
        .collect();
    let k: Vec<u16> = (0..n)
        .map(|i| ((i as f32 * 0.000_073).cos().to_bits() >> 16) as u16)
        .collect();
    let v: Vec<u16> = (0..n)
        .map(|i| ((i as f32 * 0.000_211).sin().to_bits() >> 16) as u16)
        .collect();

    let d_q = gpu.alloc::<u16>(n).expect("alloc q");
    let d_k = gpu.alloc::<u16>(n).expect("alloc k");
    let d_v = gpu.alloc::<u16>(n).expect("alloc v");
    // Output buffer allocated ONCE; NOT zeroed — preserves residue for R2R.
    let d_dst = gpu.alloc::<f32>(n).expect("alloc dst");

    d_q.copy_from_host(&q).expect("h2d q");
    d_k.copy_from_host(&k).expect("h2d k");
    d_v.copy_from_host(&v).expect("h2d v");

    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    println!("  vit_flash_attn_noncausal P={P} n_heads={N_HEADS} head_dim={HEAD_DIM}");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_vit_flash_attn_noncausal(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_dst.as_mut_ptr(),
                // K2: untiled full-P call — q_row_count == p (identical to the
                // pre-K2 behavior; Q/O are P-tall, K/V are P-tall).
                P as i32, P as i32, N_HEADS as i32, HEAD_DIM as i32, scale,
            )
        };
        assert_eq!(rc, 0, "laiath_vit_flash_attn_noncausal returned rc={rc}");

        let mut h_out = vec![0f32; n];
        d_dst.copy_to_host(&mut h_out).expect("d2h dst");
        h_out.iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect()
    });

    println!("  vit_flash_attn_noncausal P={P}: PASS (bit-exact across {R2R_RUNS} runs)");
    println!("*** PASS (laiath_vit_flash_attn_noncausal R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_vit_flash_attn_noncausal — K2 Q-tiled R2R determinism at P=4100.
//
// P=4100 is deliberately chosen NOT a multiple of VIT_TILE_PATCHES (4096) and
// NOT a multiple of WG_Q_ROWS (128): 4100 = 32*128 + 4, so the grid has 33 Q-
// blocks and the last block has only 4 valid Q rows (rows 4096..4099). This
// exercises the K2 partial-last-Q-tile OOB store-clamp path (outH=q_row_count-1
// drops rows >= q_row_count) plus the multi-Q-block grid — the specific kernel
// boundary K2 introduces. K/V stay full-P (4100 rows). This is a single-call
// full-Q sweep (q_row_count == p); the host-side per-VIT_TILE_PATCHES Q chunk
// loop is a separate `implement`-owned change and is covered by its own tests.
// Only R2R bit-exactness is checked here (no oracle), same as the P=200 case.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_vit_flash_attn_noncausal_p4100_qtiled() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const P: usize = 4100;
    const N_HEADS: usize = 16;
    const HEAD_DIM: usize = 72;

    let n = N_HEADS * P * HEAD_DIM;

    // Deterministic bf16-bit-pattern (u16) Q/K/V host-side (same generator as
    // the P=200 case). Only R2R bit-exactness is checked, not oracle match.
    let q: Vec<u16> = (0..n)
        .map(|i| ((i as f32 * 0.000_137).sin().to_bits() >> 16) as u16)
        .collect();
    let k: Vec<u16> = (0..n)
        .map(|i| ((i as f32 * 0.000_073).cos().to_bits() >> 16) as u16)
        .collect();
    let v: Vec<u16> = (0..n)
        .map(|i| ((i as f32 * 0.000_211).sin().to_bits() >> 16) as u16)
        .collect();

    let d_q = gpu.alloc::<u16>(n).expect("alloc q");
    let d_k = gpu.alloc::<u16>(n).expect("alloc k");
    let d_v = gpu.alloc::<u16>(n).expect("alloc v");
    // Output buffer allocated ONCE; NOT zeroed — preserves residue for R2R.
    let d_dst = gpu.alloc::<f32>(n).expect("alloc dst");

    d_q.copy_from_host(&q).expect("h2d q");
    d_k.copy_from_host(&k).expect("h2d k");
    d_v.copy_from_host(&v).expect("h2d v");

    let scale = 1.0 / (HEAD_DIM as f32).sqrt();

    println!("  vit_flash_attn_noncausal (K2 q-tiled) P={P} n_heads={N_HEADS} head_dim={HEAD_DIM}");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_vit_flash_attn_noncausal(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_dst.as_mut_ptr(),
                // K2: full-Q single call, q_row_count == p == 4100. Grid has
                // ceil(4100/128)=33 Q-blocks; last block partial (4 rows).
                P as i32, P as i32, N_HEADS as i32, HEAD_DIM as i32, scale,
            )
        };
        assert_eq!(rc, 0, "laiath_vit_flash_attn_noncausal returned rc={rc}");

        let mut h_out = vec![0f32; n];
        d_dst.copy_to_host(&mut h_out).expect("d2h dst");
        h_out.iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect()
    });

    println!("  vit_flash_attn_noncausal (K2 q-tiled) P={P}: PASS (bit-exact across {R2R_RUNS} runs)");
    println!("*** PASS (laiath_vit_flash_attn_noncausal K2 q-tiled R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf — HD=128 causal flash prefill
// (MiniCPM5 GQA 16/2). The kernel shares the HD=256 SLM protocol (MAX / S tiles
// exchanged through SLM between 32 threads behind fenced named barriers), so a
// missing fence shows up as run-to-run drift. Shape: paged chunk q=300 kv=1300
// (history 1000, scrambled block table, partial last page). Correctness vs a CPU oracle lives in
// sdp_hd128_bf16_causal_ult.rs; this test checks bit-exactness only.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_sdp_hd128_bf16_causal_paged() {
    use laiath_kernels::attention;

    const HD: usize = 128;
    const NQ: usize = 16;
    const NKV: usize = 2;
    const PAGE: usize = 64;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let pat = |n: usize, f: f32| -> Vec<u16> {
        (0..n).map(|i| ((i as f32 * f).sin().to_bits() >> 16) as u16).collect()
    };
    let alpha = vec![1.0f32; NQ * HD];
    let d_a = gpu.alloc::<f32>(alpha.len()).expect("alloc alpha");
    d_a.copy_from_host(&alpha).expect("h2d alpha");

    // Paged chunk q = 300 over kv = 1300 (scrambled block table).
    {
        let (q_len, kv_len) = (300usize, 1300usize);
        let n_logical = kv_len.div_ceil(PAGE);
        let n_phys = n_logical + 2;
        let per_page = PAGE * NKV * HD;
        let bt: Vec<i32> = (0..n_logical as i32).map(|p| (n_phys as i32 - 1) - p).collect();
        let k = pat(n_logical * per_page, 0.000_073);
        let v = pat(n_logical * per_page, 0.000_211);
        let mut kpool = vec![0u16; n_phys * per_page];
        let mut vpool = vec![0u16; n_phys * per_page];
        for p in 0..n_logical {
            let dst = bt[p] as usize * per_page;
            kpool[dst..dst + per_page].copy_from_slice(&k[p * per_page..(p + 1) * per_page]);
            vpool[dst..dst + per_page].copy_from_slice(&v[p * per_page..(p + 1) * per_page]);
        }
        let q = pat(q_len * NQ * HD, 0.000_137);
        let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
        let d_kp = gpu.alloc::<u16>(kpool.len()).expect("alloc kpool");
        let d_vp = gpu.alloc::<u16>(vpool.len()).expect("alloc vpool");
        let d_bt = gpu.alloc::<i32>(bt.len()).expect("alloc bt");
        let d_o = gpu.alloc::<u16>(q_len * NQ * HD).expect("alloc o");
        d_q.copy_from_host(&q).expect("h2d q");
        d_kp.copy_from_host(&kpool).expect("h2d kpool");
        d_vp.copy_from_host(&vpool).expect("h2d vpool");
        d_bt.copy_from_host(&bt).expect("h2d bt");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(
                    d_q.as_ptr(), d_o.as_mut_ptr(), d_a.as_ptr(),
                    q_len as i32, kv_len as i32, NQ as i32, NKV as i32, 1,
                    d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                    PAGE as i32, n_logical as i32, 0, n_phys as i32)
            };
            assert_eq!(rc, 0, "hd128 paged rc={rc}");
            let mut h = vec![0u16; q_len * NQ * HD];
            d_o.copy_to_host(&mut h).expect("d2h o");
            h.iter().flat_map(|x| x.to_le_bytes()).collect()
        });
        println!("  sdp_hd128 paged q={q_len} kv={kv_len}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (sdp_hd128_bf16_causal R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_gqa_attention_prefill_dpas_bf16_paged_hd128 — group-8 (16 q heads / 2 kv heads
// here is group 8) f32-accumulate paged prefill, direct entry (llama prefill default,
// LAIATH_LLAMA_PREFILL_G8). f32 Q, separate f32 dst, scrambled block table, page 64.
// Shapes: tiny, a chunked-prefill tail, 4096-row blocks, a short tail over a long history.
// Correctness vs a CPU oracle lives in esimd_attention_dpas_prefill_ult.rs (hd128_g8);
// this test checks bit-exactness only.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_sdp_hd128_g8_f32acc() {
    use laiath_kernels::attention;

    const HD: usize = 128;
    const NQ: usize = 16;
    const NKV: usize = 2;
    const PAGE: usize = 64;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let pat_bf16 = |n: usize, f: f32| -> Vec<u16> {
        (0..n).map(|i| (((i as f32 * f).sin() * 4.0).to_bits() >> 16) as u16).collect()
    };

    // (seq_q, seq_k, q_start_pos)
    for &(seq_q, seq_k, qsp) in &[(31usize, 31usize, 0usize), (4049, 8145, 4096), (4096, 8192, 4096), (33, 12321, 12288)] {
        let n_logical = seq_k.div_ceil(PAGE);
        let n_phys = n_logical + 2;
        let per_page = PAGE * NKV * HD;
        let bt: Vec<i32> = (0..n_logical as i32).map(|p| (n_phys as i32 - 1) - p).collect();
        let k = pat_bf16(n_logical * per_page, 0.000_073);
        let v = pat_bf16(n_logical * per_page, 0.000_211);
        let mut kpool = vec![0u16; n_phys * per_page];
        let mut vpool = vec![0u16; n_phys * per_page];
        for p in 0..n_logical {
            let dst = bt[p] as usize * per_page;
            kpool[dst..dst + per_page].copy_from_slice(&k[p * per_page..(p + 1) * per_page]);
            vpool[dst..dst + per_page].copy_from_slice(&v[p * per_page..(p + 1) * per_page]);
        }
        let n_out = seq_q * NQ * HD;
        let q: Vec<f32> = (0..n_out).map(|i| (i as f32 * 0.000_137).sin() * 4.0).collect();
        let d_q = gpu.alloc::<f32>(n_out).expect("alloc q");
        let d_kp = gpu.alloc::<u16>(kpool.len()).expect("alloc kpool");
        let d_vp = gpu.alloc::<u16>(vpool.len()).expect("alloc vpool");
        let d_bt = gpu.alloc::<i32>(bt.len()).expect("alloc bt");
        // Output allocated ONCE, NOT zeroed — preserves residue for R2R.
        let d_o = gpu.alloc::<f32>(n_out).expect("alloc o");
        d_q.copy_from_host(&q).expect("h2d q");
        d_kp.copy_from_host(&kpool).expect("h2d kpool");
        d_vp.copy_from_host(&vpool).expect("h2d vpool");
        d_bt.copy_from_host(&bt).expect("h2d bt");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(
                    d_q.as_ptr(), d_o.as_mut_ptr(),
                    seq_q as i32, seq_k as i32, NQ as i32, NKV as i32, HD as i32,
                    1.0f32 / (HD as f32).sqrt(), qsp as i32,
                    d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                    PAGE as i32, 0)
            };
            assert_eq!(rc, 0, "hd128 g8 rc={rc} (seq_q={seq_q} seq_k={seq_k})");
            let mut h = vec![0.0f32; n_out];
            d_o.copy_to_host(&mut h).expect("d2h o");
            h.iter().flat_map(|x| x.to_le_bytes()).collect()
        });
        println!("  sdp_hd128_g8 q={seq_q} kv={seq_k} qsp={qsp}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (sdp_hd128_g8_f32acc R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_rms_norm_rope_neox_per_head_mrope (f32) — fused per-head RMSNorm +
// M-RoPE (Qwen3.5/3.6-VL). Correctness vs PyTorch oracle is covered by
// test_mrope_vs_pytorch_q_and_k in pytorch_reference_test.rs; this test only
// checks repeated identical-input GPU launches produce bit-identical output.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_rms_norm_rope_neox_per_head_mrope_f32() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const N_TOKENS: usize = 31;
    const N_HEADS: usize = 16;
    const HEAD_DIM: usize = 256;
    const N_ROT: usize = 64;
    const THETA_BASE: f32 = 1.0e6;
    const EPS: f32 = 1e-6;
    // mrope_section must sum to n_rot/2 = 32.
    let mrope_section: [i32; 3] = [11, 11, 10];

    let n = N_TOKENS * N_HEADS * HEAD_DIM;

    let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.000_137).sin())).collect();
    let weight: Vec<f32> = (0..HEAD_DIM)
        .map(|i| ((i as f32 * 0.000_211).cos()))
        .collect();
    let positions: Vec<i32> = (0..(3 * N_TOKENS) as i32).collect();

    let d_x = gpu.alloc::<f32>(n).expect("alloc x");
    let d_weight = gpu.alloc::<f32>(HEAD_DIM).expect("alloc weight");
    let d_positions = gpu.alloc::<i32>(3 * N_TOKENS).expect("alloc positions");
    let d_section = gpu.alloc::<i32>(3).expect("alloc mrope_section");
    // Output buffer allocated ONCE; NOT zeroed — preserves residue for R2R.
    let d_dst = gpu.alloc::<f32>(n).expect("alloc dst");

    d_x.copy_from_host(&x).expect("h2d x");
    d_weight.copy_from_host(&weight).expect("h2d weight");
    d_positions.copy_from_host(&positions).expect("h2d positions");
    d_section.copy_from_host(&mrope_section).expect("h2d mrope_section");

    println!(
        "  rms_norm_rope_neox_per_head_mrope_f32 n_tokens={N_TOKENS} n_heads={N_HEADS} head_dim={HEAD_DIM} n_rot={N_ROT}"
    );

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
                d_x.as_ptr(),
                d_weight.as_ptr(),
                d_positions.as_ptr(),
                d_section.as_ptr(),
                d_dst.as_mut_ptr(),
                N_TOKENS as i32,
                N_HEADS as i32,
                HEAD_DIM as i32,
                N_ROT as i32,
                THETA_BASE,
                EPS,
            )
        };
        assert_eq!(rc, 0, "laiath_rms_norm_rope_neox_per_head_mrope returned rc={rc}");

        let mut h_out = vec![0f32; n];
        d_dst.copy_to_host(&mut h_out).expect("d2h dst");
        h_out.iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect()
    });

    println!("  rms_norm_rope_neox_per_head_mrope_f32: PASS (bit-exact across {R2R_RUNS} runs)");
    println!("*** PASS (laiath_rms_norm_rope_neox_per_head_mrope f32 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_rms_norm_rope_neox_per_head_mrope_bf16 — bf16 I/O variant of the
// above fused kernel. weight/positions/mrope_section stay f32/i32; x/dst are
// bf16 bit patterns (u16).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_rms_norm_rope_neox_per_head_mrope_bf16() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const N_TOKENS: usize = 31;
    const N_HEADS: usize = 16;
    const HEAD_DIM: usize = 256;
    const N_ROT: usize = 64;
    const THETA_BASE: f32 = 1.0e6;
    const EPS: f32 = 1e-6;
    // mrope_section must sum to n_rot/2 = 32.
    let mrope_section: [i32; 3] = [11, 11, 10];

    let n = N_TOKENS * N_HEADS * HEAD_DIM;

    let x_bf16: Vec<u16> = (0..n)
        .map(|i| ((i as f32 * 0.000_137).sin().to_bits() >> 16) as u16)
        .collect();
    let weight: Vec<f32> = (0..HEAD_DIM)
        .map(|i| ((i as f32 * 0.000_211).cos()))
        .collect();
    let positions: Vec<i32> = (0..(3 * N_TOKENS) as i32).collect();

    let d_x = gpu.alloc::<u16>(n).expect("alloc x bf16");
    let d_weight = gpu.alloc::<f32>(HEAD_DIM).expect("alloc weight");
    let d_positions = gpu.alloc::<i32>(3 * N_TOKENS).expect("alloc positions");
    let d_section = gpu.alloc::<i32>(3).expect("alloc mrope_section");
    // Output buffer allocated ONCE; NOT zeroed — preserves residue for R2R.
    let d_dst = gpu.alloc::<u16>(n).expect("alloc dst bf16");

    d_x.copy_from_host(&x_bf16).expect("h2d x bf16");
    d_weight.copy_from_host(&weight).expect("h2d weight");
    d_positions.copy_from_host(&positions).expect("h2d positions");
    d_section.copy_from_host(&mrope_section).expect("h2d mrope_section");

    println!(
        "  rms_norm_rope_neox_per_head_mrope_bf16 n_tokens={N_TOKENS} n_heads={N_HEADS} head_dim={HEAD_DIM} n_rot={N_ROT}"
    );

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_rms_norm_rope_neox_per_head_mrope_bf16(
                d_x.as_ptr(),
                d_weight.as_ptr(),
                d_positions.as_ptr(),
                d_section.as_ptr(),
                d_dst.as_mut_ptr(),
                N_TOKENS as i32,
                N_HEADS as i32,
                HEAD_DIM as i32,
                N_ROT as i32,
                THETA_BASE,
                EPS,
            )
        };
        assert_eq!(rc, 0, "laiath_rms_norm_rope_neox_per_head_mrope_bf16 returned rc={rc}");

        let mut h_out = vec![0u16; n];
        d_dst.copy_to_host(&mut h_out).expect("d2h dst bf16");
        h_out.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    });

    println!("  rms_norm_rope_neox_per_head_mrope_bf16: PASS (bit-exact across {R2R_RUNS} runs)");
    println!("*** PASS (laiath_rms_norm_rope_neox_per_head_mrope_bf16 R2R) ***");
}

// ---------------------------------------------------------------------------
// Launch-shape invariance of the fused per-head RMSNorm + NeoX RoPE kernels
// (f32 / bf16, single-axis / M-RoPE). V12 chunk parity (task
// 11-10-qwen38-flash-next-iq2xs-s1-perf, kernel-debug-handoff.json): the same
// input row must give the same output bits whatever n_tokens the launch has
// (layer-major prefill tiles m=112 vs one m=315/653 launch). Rows of one
// reference launch over T=653 tokens are compared word-for-word with the same
// rows computed by tile launches (112,112,91 / 5x112,93 / 315 / 63 / 2 ...),
// at n_heads 24 (FA Q) and 2 (FA K).
// ---------------------------------------------------------------------------

const RS_T: usize = 653;
const RS_HD: usize = 256;

/// Tile plans: each is a list of (r0, m) launches covering a prefix of RS_T.
fn rs_plans() -> Vec<(&'static str, Vec<(usize, usize)>)> {
    vec![
        ("315=112+112+91", vec![(0, 112), (112, 112), (224, 91)]),
        ("315=one", vec![(0, 315)]),
        ("653=5x112+93", vec![(0, 112), (112, 112), (224, 112), (336, 112), (448, 112), (560, 93)]),
        ("63=one", vec![(0, 63)]),
        ("2=one", vec![(0, 2)]),
        ("200=64+64+1+71", vec![(0, 64), (64, 64), (128, 1), (129, 71)]),
    ]
}

fn rs_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// Positions for tokens [r0, r0+m) of a text prompt, axis-major [3 * m]
/// (all three M-RoPE axes = token index; the first m entries double as the
/// single-axis positions array).
fn rs_positions(r0: usize, m: usize) -> Vec<i32> {
    let mut p = Vec::with_capacity(3 * m);
    for _ in 0..3 {
        p.extend((r0..r0 + m).map(|t| t as i32));
    }
    p
}

/// Returns the number of differing 4-byte words over all plans.
fn rs_check<T: Copy + Default>(
    gpu: &GpuDevice,
    name: &str,
    n_heads: usize,
    x_host: &[T],
    launch: &dyn Fn(*const T, *const i32, *mut T, i32) -> i32,
) -> usize {
    let row = n_heads * RS_HD; // elements per token
    let n = RS_T * row;
    assert_eq!(x_host.len(), n);
    let d_x = gpu.alloc::<T>(n).expect("alloc x");
    let d_ref = gpu.alloc::<T>(n).expect("alloc ref");
    let d_out = gpu.alloc::<T>(n).expect("alloc out");
    d_x.copy_from_host(x_host).expect("h2d x");

    // Reference: one launch over all RS_T tokens, twice (R2R control).
    let d_pos_full = gpu.alloc::<i32>(3 * RS_T).expect("alloc pos");
    d_pos_full.copy_from_host(&rs_positions(0, RS_T)).expect("h2d pos");
    let mut h_ref = vec![T::default(); n];
    let mut h_ref2 = vec![T::default(); n];
    assert_eq!(launch(d_x.as_ptr(), d_pos_full.as_ptr(), d_ref.as_mut_ptr(), RS_T as i32), 0);
    d_ref.copy_to_host(&mut h_ref).expect("d2h ref");
    assert_eq!(launch(d_x.as_ptr(), d_pos_full.as_ptr(), d_ref.as_mut_ptr(), RS_T as i32), 0);
    d_ref.copy_to_host(&mut h_ref2).expect("d2h ref2");
    assert!(rs_bytes(&h_ref) == rs_bytes(&h_ref2), "{name} n_heads={n_heads}: reference launch not R2R bit-exact");

    let mut total_diff = 0usize;
    for (plan, tiles) in rs_plans() {
        let mut pos_bufs = Vec::new();
        for &(r0, m) in &tiles {
            let d_pos = gpu.alloc::<i32>(3 * m).expect("alloc tile pos");
            d_pos.copy_from_host(&rs_positions(r0, m)).expect("h2d tile pos");
            let rc = unsafe {
                launch(d_x.as_ptr().add(r0 * row), d_pos.as_ptr(), d_out.as_mut_ptr().add(r0 * row), m as i32)
            };
            assert_eq!(rc, 0, "{name} launch rc={rc}");
            pos_bufs.push(d_pos);
        }
        let mut h_out = vec![T::default(); n];
        d_out.copy_to_host(&mut h_out).expect("d2h out");
        drop(pos_bufs);
        for &(r0, m) in &tiles {
            let a = &rs_bytes(&h_ref)[r0 * row * std::mem::size_of::<T>()..(r0 + m) * row * std::mem::size_of::<T>()];
            let b = &rs_bytes(&h_out)[r0 * row * std::mem::size_of::<T>()..(r0 + m) * row * std::mem::size_of::<T>()];
            let diff = a.chunks(4).zip(b.chunks(4)).filter(|(p, q)| p != q).count();
            println!("ROPE-SHAPE kernel={name} n_heads={n_heads} plan={plan} r0={r0} m={m} total={} diff_words={diff}", m * n_heads);
            total_diff += diff;
        }
    }
    total_diff
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rope_per_head_rows_launch_shape_invariant() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const N_ROT: i32 = 64;
    const THETA: f32 = 1.0e7;
    const EPS: f32 = 1e-6;
    let mrope_section: [i32; 3] = [11, 11, 10];
    let d_sec = gpu.alloc::<i32>(3).expect("alloc section");
    d_sec.copy_from_host(&mrope_section).expect("h2d section");
    let weight: Vec<f32> = (0..RS_HD).map(|i| 0.5 + ((i as f32) * 0.013).sin().abs()).collect();
    let d_w = gpu.alloc::<f32>(RS_HD).expect("alloc w");
    d_w.copy_from_host(&weight).expect("h2d w");
    let (wp, sp) = (d_w.as_ptr(), d_sec.as_ptr());

    let mut total = 0usize;
    for &nh in &[24usize, 2] {
        let n = RS_T * nh * RS_HD;
        let mut s: u32 = 0x1234_5678 ^ nh as u32;
        let xf: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32) * 4.0 - 2.0
            })
            .collect();
        let xb: Vec<u16> = xf.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let h = nh as i32;
        total += rs_check(&gpu, "mrope_f32", nh, &xf, &|x, p, d, m| unsafe {
            elementwise::laiath_rms_norm_rope_neox_per_head_mrope(x, wp, p, sp, d, m, h, RS_HD as i32, N_ROT, THETA, EPS)
        });
        total += rs_check(&gpu, "mrope_bf16", nh, &xb, &|x, p, d, m| unsafe {
            elementwise::laiath_rms_norm_rope_neox_per_head_mrope_bf16(x, wp, p, sp, d, m, h, RS_HD as i32, N_ROT, THETA, EPS)
        });
    }
    println!("ROPE-SHAPE-TOTAL diff_words={total}");
    assert_eq!(total, 0, "fused per-head RMSNorm+RoPE output depends on launch shape ({total} words differ)");
    println!("*** PASS (fused per-head RMSNorm+RoPE launch-shape invariant) ***");
}

// ---------------------------------------------------------------------------
// laiath_rope_neox_mrope (f32) — standalone M-RoPE. head_dim=256, n_rot=64
// means pass_dims = head_dim - n_rot = 192 > 0, exercising the kernel's
// second "pass-through" dispatch for non-rotated dims.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_rope_neox_mrope_f32() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const N_TOKENS: usize = 31;
    const N_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const N_ROT: usize = 64;
    const THETA_BASE: f32 = 1.0e6;
    // mrope_section must sum to n_rot/2 = 32.
    let mrope_section: [i32; 3] = [11, 11, 10];

    let n = N_TOKENS * N_HEADS * HEAD_DIM;

    let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.000_137).sin())).collect();
    let positions: Vec<i32> = (0..(3 * N_TOKENS) as i32).collect();

    let d_x = gpu.alloc::<f32>(n).expect("alloc x");
    let d_positions = gpu.alloc::<i32>(3 * N_TOKENS).expect("alloc positions");
    let d_section = gpu.alloc::<i32>(3).expect("alloc mrope_section");
    // Output buffer allocated ONCE; NOT zeroed — preserves residue for R2R.
    let d_dst = gpu.alloc::<f32>(n).expect("alloc dst");

    d_x.copy_from_host(&x).expect("h2d x");
    d_positions.copy_from_host(&positions).expect("h2d positions");
    d_section.copy_from_host(&mrope_section).expect("h2d mrope_section");

    println!(
        "  rope_neox_mrope_f32 n_tokens={N_TOKENS} n_heads={N_HEADS} head_dim={HEAD_DIM} n_rot={N_ROT}"
    );

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_rope_neox_mrope(
                d_x.as_ptr(),
                d_dst.as_mut_ptr(),
                d_positions.as_ptr(),
                d_section.as_ptr(),
                N_TOKENS as i32,
                N_HEADS as i32,
                HEAD_DIM as i32,
                N_ROT as i32,
                THETA_BASE,
            )
        };
        assert_eq!(rc, 0, "laiath_rope_neox_mrope returned rc={rc}");

        let mut h_out = vec![0f32; n];
        d_dst.copy_to_host(&mut h_out).expect("d2h dst");
        h_out.iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect()
    });

    println!("  rope_neox_mrope_f32: PASS (bit-exact across {R2R_RUNS} runs)");
    println!("*** PASS (laiath_rope_neox_mrope f32 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_qkv_split_expand_seq_bf16 (v2) — ADR-007 Phase 3 T3 SLM-tiled
// transpose generalization for the GDN split/expand seq family. Covers both
// the incumbent ratio-2 geometry (n_qk=16, n_v=32) and the new dense-model
// ratio-3 geometry (n_qk=16, n_v=48), per design doc
// 2026-08-17-adr007-phase3-gdn-nx-expand-kernel-design §10.4. Correctness
// (tiling self-consistency, CPU-reference bitwise agreement, v1<->v2
// agreement) is covered by gpu_gdn_split_expand_nx_test.rs; this test only
// checks that repeated identical-input GPU launches of the v2 kernel produce
// bit-identical q_exp/k_exp/v_out across runs, at both ratios, matching the
// PR #846/#875 residue-driven-nondeterminism bug class this harness guards.
//
// seq=65 (non-multiple of common WG/tile sizes, e.g. 16/32/64) chosen to
// stress the SLM-tiled transpose's boundary/tail path, mirroring this
// harness's existing convention of picking non-multiple-of-WG shapes to
// stress reduction/tiling boundaries (see r2r_matvec_f32_non_multiple_ncols
// and r2r_logprobs_topk_rows_varied_k_and_vocab above).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gdn_split_expand_seq_bf16_v2_both_ratios() {
    use laiath_kernels::elementwise as ew;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const S_K: usize = 128;
    const SEQ: usize = 65;

    // (n_qk, n_v): incumbent ratio-2 geometry, new dense-model ratio-3 geometry.
    for &(n_qk, n_v) in &[(16usize, 32usize), (16usize, 48usize)] {
        let qkv_dim = 2 * n_qk * S_K + n_v * S_K;
        let dst_size = SEQ * n_v * S_K;

        let src: Vec<u16> = (0..qkv_dim * SEQ)
            .map(|i| ((i as f32 * 0.000_137).sin().to_bits() >> 16) as u16)
            .collect();
        let d_src = gpu.alloc::<u16>(qkv_dim * SEQ).expect("alloc src bf16");
        d_src.copy_from_host(&src).expect("h2d src bf16");

        // Output buffers allocated ONCE; NOT zeroed — preserves residue for R2R.
        let d_q = gpu.alloc::<u16>(dst_size).expect("alloc q bf16");
        let d_k = gpu.alloc::<u16>(dst_size).expect("alloc k bf16");
        let d_v = gpu.alloc::<u16>(dst_size).expect("alloc v bf16");

        // Interleave buffer: unrelated dispatch (small seq) to perturb EU
        // register / SLM occupancy between target launches, matching the
        // matvec/top_k R2R tests' residue-stressing pattern.
        let il_seq = 3usize;
        let il_dst_size = il_seq * n_v * S_K;
        let il_src: Vec<u16> = (0..qkv_dim * il_seq)
            .map(|i| ((i as f32 * 0.000_211).cos().to_bits() >> 16) as u16)
            .collect();
        let d_il_src = gpu.alloc::<u16>(qkv_dim * il_seq).expect("alloc il src bf16");
        d_il_src.copy_from_host(&il_src).expect("h2d il src bf16");
        let d_il_q = gpu.alloc::<u16>(il_dst_size).expect("alloc il q bf16");
        let d_il_k = gpu.alloc::<u16>(il_dst_size).expect("alloc il k bf16");
        let d_il_v = gpu.alloc::<u16>(il_dst_size).expect("alloc il v bf16");

        println!("  gdn_split_expand_seq_bf16_v2 n_qk={n_qk} n_v={n_v} s_k={S_K} seq={SEQ}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                // Interleave one unrelated dispatch to perturb EU register state.
                ew::laiath_esimd_qkv_split_expand_seq_bf16(
                    d_il_src.as_ptr(),
                    d_il_q.as_mut_ptr(),
                    d_il_k.as_mut_ptr(),
                    d_il_v.as_mut_ptr(),
                    il_seq as i32,
                    n_qk as i32,
                    n_v as i32,
                    S_K as i32,
                );
                // Target launch.
                let rc = ew::laiath_esimd_qkv_split_expand_seq_bf16(
                    d_src.as_ptr(),
                    d_q.as_mut_ptr(),
                    d_k.as_mut_ptr(),
                    d_v.as_mut_ptr(),
                    SEQ as i32,
                    n_qk as i32,
                    n_v as i32,
                    S_K as i32,
                );
                assert_eq!(rc, 0, "laiath_esimd_qkv_split_expand_seq_bf16 returned rc={rc}");
            }

            let mut h_q = vec![0u16; dst_size];
            let mut h_k = vec![0u16; dst_size];
            let mut h_v = vec![0u16; dst_size];
            d_q.copy_to_host(&mut h_q).expect("d2h q");
            d_k.copy_to_host(&mut h_k).expect("d2h k");
            d_v.copy_to_host(&mut h_v).expect("d2h v");

            let mut bytes = Vec::with_capacity(dst_size * 3 * 2);
            bytes.extend(h_q.iter().flat_map(|v| v.to_le_bytes()));
            bytes.extend(h_k.iter().flat_map(|v| v.to_le_bytes()));
            bytes.extend(h_v.iter().flat_map(|v| v.to_le_bytes()));
            bytes
        });

        println!("  gdn_split_expand_seq_bf16_v2 n_qk={n_qk} n_v={n_v}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_qkv_split_expand_seq_bf16 v2 R2R, both ratios) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_qkv_split_expand_seq_v2 (f32) — the f32 twin of the bf16 v2
// kernel covered above. Same SLM-tiled transpose generalization, same
// residue-driven-nondeterminism bug class, so it gets the same R2R coverage
// rather than relying on the bf16 variant as a proxy.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gdn_split_expand_seq_f32_v2_both_ratios() {
    use laiath_kernels::elementwise as ew;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const S_K: usize = 128;
    const SEQ: usize = 65;

    for &(n_qk, n_v) in &[(16usize, 32usize), (16usize, 48usize)] {
        let qkv_dim = 2 * n_qk * S_K + n_v * S_K;
        let dst_size = SEQ * n_v * S_K;

        let src: Vec<f32> = (0..qkv_dim * SEQ).map(|i| (i as f32 * 0.000_137).sin()).collect();
        let d_src = gpu.alloc::<f32>(qkv_dim * SEQ).expect("alloc src f32");
        d_src.copy_from_host(&src).expect("h2d src f32");

        // Output buffers allocated ONCE; NOT zeroed — preserves residue for R2R.
        let d_q = gpu.alloc::<f32>(dst_size).expect("alloc q f32");
        let d_k = gpu.alloc::<f32>(dst_size).expect("alloc k f32");
        let d_v = gpu.alloc::<f32>(dst_size).expect("alloc v f32");

        let il_seq = 3usize;
        let il_dst_size = il_seq * n_v * S_K;
        let il_src: Vec<f32> = (0..qkv_dim * il_seq).map(|i| (i as f32 * 0.000_211).cos()).collect();
        let d_il_src = gpu.alloc::<f32>(qkv_dim * il_seq).expect("alloc il src f32");
        d_il_src.copy_from_host(&il_src).expect("h2d il src f32");
        let d_il_q = gpu.alloc::<f32>(il_dst_size).expect("alloc il q f32");
        let d_il_k = gpu.alloc::<f32>(il_dst_size).expect("alloc il k f32");
        let d_il_v = gpu.alloc::<f32>(il_dst_size).expect("alloc il v f32");

        println!("  gdn_split_expand_seq_f32_v2 n_qk={n_qk} n_v={n_v} s_k={S_K} seq={SEQ}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                // Interleave one unrelated dispatch to perturb EU register state.
                ew::laiath_esimd_qkv_split_expand_seq_v2(
                    d_il_src.as_ptr(),
                    d_il_q.as_mut_ptr(),
                    d_il_k.as_mut_ptr(),
                    d_il_v.as_mut_ptr(),
                    il_seq as i32,
                    n_qk as i32,
                    n_v as i32,
                    S_K as i32,
                );
                // Target launch.
                let rc = ew::laiath_esimd_qkv_split_expand_seq_v2(
                    d_src.as_ptr(),
                    d_q.as_mut_ptr(),
                    d_k.as_mut_ptr(),
                    d_v.as_mut_ptr(),
                    SEQ as i32,
                    n_qk as i32,
                    n_v as i32,
                    S_K as i32,
                );
                assert_eq!(rc, 0, "laiath_esimd_qkv_split_expand_seq_v2 returned rc={rc}");
            }

            let mut h_q = vec![0.0f32; dst_size];
            let mut h_k = vec![0.0f32; dst_size];
            let mut h_v = vec![0.0f32; dst_size];
            d_q.copy_to_host(&mut h_q).expect("d2h q");
            d_k.copy_to_host(&mut h_k).expect("d2h k");
            d_v.copy_to_host(&mut h_v).expect("d2h v");

            let mut bytes = Vec::with_capacity(dst_size * 3 * 4);
            bytes.extend(h_q.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            bytes.extend(h_k.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            bytes.extend(h_v.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            bytes
        });

        println!("  gdn_split_expand_seq_f32_v2 n_qk={n_qk} n_v={n_v}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_qkv_split_expand_seq_v2 f32 R2R, both ratios) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged — NEW GQA
// ratio-6 fast path (Qwen3.8-27B FA decode: n_q_heads=24, n_kv_heads=4,
// head_dim=256). Registers this shape in the R2R harness per
// 2026-08-19-qwen38-fa-decode-gqa6-esimd-fastpath-design
// §10 V4 / §12. Correctness (cossim vs oracle, seq_q bit-exact parity) is
// covered separately in gpu_fa_decode_gqa6_parity.rs; this test only proves
// run-to-run determinism (no stale EU-register/SLM residue leaking into the
// output across identical-input launches).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gqa6_fa_decode_multiq_v2_lgrf_paged() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const HEAD_DIM: usize = 256;
    const N_Q_HEADS: usize = 24;
    const N_KV_HEADS: usize = 4;
    const PAGE_SIZE: usize = 64;
    const SEQ_Q: usize = 4; // MTP verify-shape M=4, qhpt=4 — production dispatch entry.
    const QHPT: i32 = 4;
    const CS: i32 = 256; // attend_len=8192 falls in the incumbent <=8192 -> cs=256 bucket.
    const POS_START: i32 = 8188;
    const SEQ_K: usize = (POS_START as usize) + SEQ_Q; // 8192

    let n_blocks = SEQ_K.div_ceil(PAGE_SIZE);
    let pool_pos = n_blocks * PAGE_SIZE;
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let total = pool_pos * per_pos;

    let k_host: Vec<u16> = (0..total)
        .map(|i| half::bf16::from_f32((i as f32 * 0.000_091).sin() * 0.25).to_bits())
        .collect();
    let v_host: Vec<u16> = (0..total)
        .map(|i| half::bf16::from_f32((i as f32 * 0.000_067).cos() * 0.25).to_bits())
        .collect();
    let block_table: Vec<i32> = (0..n_blocks as i32).collect();

    let q_sz = SEQ_Q * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|i| (i as f32 * 0.000_137).sin()).collect();

    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let attend_len = POS_START + SEQ_Q as i32;
    let chunk_num = ((attend_len + CS - 1) / CS) as usize;
    assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 dispatch limit");

    let d_q = gpu.alloc::<f32>(q_sz).expect("alloc q");
    d_q.copy_from_host(&q_host).expect("h2d q");
    let d_k = gpu.alloc::<u16>(total).expect("alloc k");
    d_k.copy_from_host(&k_host).expect("h2d k");
    let d_v = gpu.alloc::<u16>(total).expect("alloc v");
    d_v.copy_from_host(&v_host).expect("h2d v");
    let d_bt = gpu.alloc::<i32>(block_table.len()).expect("alloc bt");
    d_bt.copy_from_host(&block_table).expect("h2d bt");

    // Output + phase1 scratch buffers allocated ONCE and NOT zeroed between
    // R2R runs — the point is to catch stale-residue nondeterminism (see
    // r2r_util.rs doc comment: zeroing between runs would scrub the residue
    // the R2R bug class depends on, producing a false-negative pass).
    let d_dst = gpu.alloc::<f32>(q_sz).expect("alloc dst");
    let part_out_sz = chunk_num * SEQ_Q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * SEQ_Q * N_Q_HEADS;
    let d_part_out = gpu.alloc::<f32>(part_out_sz).expect("alloc part_out");
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).expect("alloc part_max");
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).expect("alloc part_lse");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(),
                d_dst.as_mut_ptr(),
                d_part_out.as_mut_ptr(),
                d_part_max.as_mut_ptr(),
                d_part_lse.as_mut_ptr(),
                SEQ_Q as i32,
                SEQ_K as i32,
                N_Q_HEADS as i32,
                N_KV_HEADS as i32,
                HEAD_DIM as i32,
                scale,
                POS_START,
                QHPT,
                CS,
                CS,
                d_k.as_ptr(),
                d_v.as_ptr(),
                d_bt.as_ptr(),
                PAGE_SIZE as i32,
                0,
                0,
            )
        };
        assert_eq!(rc, 0, "GQA-6 v2 LGRF decode rc={rc}");
        let mut h_out = vec![0f32; q_sz];
        d_dst.copy_to_host(&mut h_out).expect("d2h dst");
        h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
    });

    println!(
        "*** PASS (GQA-6 FA decode v2 LGRF R2R, seq_q={SEQ_Q} qhpt={QHPT} cs={CS} across {R2R_RUNS} runs) ***"
    );
}

// ---------------------------------------------------------------------------
// MiniCPM5 FA decode (32 Q / 2 KV / HD=128, GQA ratio 16) — R2R determinism
// of the ratio-16 v2 LGRF ladder (sdp_decode_multiq_v2_lgrf.cpp, HEADQ=32
// rows). Covers the bottom cs bucket at both entry widths and the cs=4096
// top tier at the chunk_num=64 guard edge (attend_len 262100). Race/residue
// gate only; correctness lives in gpu_fa_decode_minicpm5_parity.rs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_minicpm5_fa_decode_multiq_v2_lgrf_paged() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const HEAD_DIM: usize = 128;
    const N_Q_HEADS: usize = 32;
    const N_KV_HEADS: usize = 2;
    const PAGE_SIZE: usize = 64;
    // (seq_q, qhpt, cs, pos_start)
    let cases: [(usize, i32, i32, i32); 4] = [
        (1, 2, 128, 4000),
        (4, 4, 128, 4000),
        (1, 2, 4096, 262099),
        (4, 4, 4096, 262096),
    ];

    for &(seq_q, qhpt, cs, pos_start) in &cases {
        let seq_k = pos_start as usize + seq_q;
        let n_blocks = seq_k.div_ceil(PAGE_SIZE);
        let pool_pos = n_blocks * PAGE_SIZE;
        let total = pool_pos * N_KV_HEADS * HEAD_DIM;
        let k_host: Vec<u16> = (0..total)
            .map(|i| half::bf16::from_f32((i as f32 * 0.000_091).sin() * 0.25).to_bits())
            .collect();
        let v_host: Vec<u16> = (0..total)
            .map(|i| half::bf16::from_f32((i as f32 * 0.000_067).cos() * 0.25).to_bits())
            .collect();
        let block_table: Vec<i32> = (0..n_blocks as i32).collect();
        let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
        let q_host: Vec<f32> = (0..q_sz).map(|i| (i as f32 * 0.000_137).sin()).collect();
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let chunk_num = ((seq_k as i32 + cs - 1) / cs) as usize;
        assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 dispatch limit");

        let d_q = gpu.alloc::<f32>(q_sz).expect("alloc q");
        d_q.copy_from_host(&q_host).expect("h2d q");
        let d_k = gpu.alloc::<u16>(total).expect("alloc k");
        d_k.copy_from_host(&k_host).expect("h2d k");
        let d_v = gpu.alloc::<u16>(total).expect("alloc v");
        d_v.copy_from_host(&v_host).expect("h2d v");
        let d_bt = gpu.alloc::<i32>(block_table.len()).expect("alloc bt");
        d_bt.copy_from_host(&block_table).expect("h2d bt");
        // Allocated once, never zeroed between runs (stale-residue gate).
        let d_dst = gpu.alloc::<f32>(q_sz).expect("alloc dst");
        let d_part_out = gpu.alloc::<f32>(chunk_num * seq_q * N_Q_HEADS * HEAD_DIM).expect("alloc po");
        let d_part_max = gpu.alloc::<f32>(chunk_num * seq_q * N_Q_HEADS).expect("alloc pm");
        let d_part_lse = gpu.alloc::<f32>(chunk_num * seq_q * N_Q_HEADS).expect("alloc pl");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                    d_q.as_ptr(), d_dst.as_mut_ptr(),
                    d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                    seq_q as i32, seq_k as i32,
                    N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                    scale, pos_start, qhpt, cs, cs,
                    d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE_SIZE as i32, 0, 0,
                )
            };
            gpu.sync();
            assert_eq!(rc, 0, "MiniCPM5 v2 LGRF decode rc={rc} (seq_q={seq_q} cs={cs})");
            let mut h_out = vec![0f32; q_sz];
            d_dst.copy_to_host(&mut h_out).expect("d2h dst");
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!(
            "  minicpm5 v2_lgrf seq_q={seq_q} qhpt={qhpt} cs={cs} attend_len={seq_k}: bit-exact x{R2R_RUNS}"
        );
    }
    println!("*** PASS (MiniCPM5 FA decode v2 LGRF R2R across {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged — HD=128
// rows (MiniCPM5 llama FA decode: n_q_heads=16, n_kv_heads=2, head_dim=128,
// seq_q=1, qhpt=2; task 11-25-minicpm5-2b-enable-s1-quality K2). Two configs:
// a mid bucket (attend_len=8192, cs=256) and the context_length ceiling
// (attend_len=131072, cs=2048, chunk_num=64). Correctness is in
// gpu_fa_decode_hd128_parity.rs; this proves run-to-run bit-exactness.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_hd128_fa_decode_multiq_v2_lgrf_paged() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const HEAD_DIM: usize = 128;
    const N_Q_HEADS: usize = 16;
    const N_KV_HEADS: usize = 2;
    const PAGE_SIZE: usize = 64;
    const QHPT: i32 = 2;

    for &(attend_len, cs) in &[(8192usize, 256i32), (131_072usize, 2048i32)] {
        let n_blocks = attend_len.div_ceil(PAGE_SIZE);
        let pool_pos = n_blocks * PAGE_SIZE;
        let total = pool_pos * N_KV_HEADS * HEAD_DIM;
        let k_host: Vec<u16> = (0..total)
            .map(|i| half::bf16::from_f32((i as f32 * 0.000_091).sin() * 0.25).to_bits())
            .collect();
        let v_host: Vec<u16> = (0..total)
            .map(|i| half::bf16::from_f32((i as f32 * 0.000_067).cos() * 0.25).to_bits())
            .collect();
        // Reversed (non-identity) block table.
        let block_table: Vec<i32> = (0..n_blocks as i32).rev().collect();
        let q_sz = N_Q_HEADS * HEAD_DIM;
        let q_host: Vec<f32> = (0..q_sz).map(|i| (i as f32 * 0.000_137).sin()).collect();
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let chunk_num = (attend_len as i32 + cs - 1) / cs;
        assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 dispatch limit");

        let d_q = gpu.alloc::<f32>(q_sz).expect("alloc q");
        d_q.copy_from_host(&q_host).expect("h2d q");
        let d_k = gpu.alloc::<u16>(total).expect("alloc k");
        d_k.copy_from_host(&k_host).expect("h2d k");
        let d_v = gpu.alloc::<u16>(total).expect("alloc v");
        d_v.copy_from_host(&v_host).expect("h2d v");
        let d_bt = gpu.alloc::<i32>(block_table.len()).expect("alloc bt");
        d_bt.copy_from_host(&block_table).expect("h2d bt");
        // Not zeroed between runs (stale-residue class, see r2r_util.rs).
        let d_dst = gpu.alloc::<f32>(q_sz).expect("alloc dst");
        let part_slots = chunk_num as usize * N_Q_HEADS;
        let d_part_out = gpu.alloc::<f32>(part_slots * HEAD_DIM).expect("alloc part_out");
        let d_part_max = gpu.alloc::<f32>(part_slots).expect("alloc part_max");
        let d_part_lse = gpu.alloc::<f32>(part_slots).expect("alloc part_lse");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                    d_q.as_ptr(), d_dst.as_mut_ptr(),
                    d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                    1, pool_pos as i32,
                    N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                    scale, attend_len as i32 - 1,
                    QHPT, cs, cs,
                    d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE_SIZE as i32, 0, 0,
                )
            };
            assert_eq!(rc, 0, "HD=128 v2 LGRF decode rc={rc} attend_len={attend_len} cs={cs}");
            let mut h_out = vec![0f32; q_sz];
            d_dst.copy_to_host(&mut h_out).expect("d2h dst");
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  hd128 attend_len={attend_len} cs={cs}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (HD=128 FA decode v2 LGRF R2R across {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// GQA-6 FA decode, NEW cs=4096 top tier (#1359) — R2R determinism.
//
// The kernel's `chunk_num > 64` launch guard
// (sdp_decode_multiq_v2_lgrf.cpp:948), combined with the ladder's old cs=2048
// top tier, capped attend_len at 64*2048 = 131072. #1359 added a cs=4096 tier
// for THIS shape only (n_q_heads=24, n_kv_heads=4, head_dim=256 — the
// `cs_max` shape gate at attention_qwen.rs:1691), doubling the reachable
// ceiling to 64*4096 = 262144 without touching the guard. The tier was
// validated by an on-hardware perf A/B but shipped with ZERO automated
// kernel-level coverage; this test is that coverage. The test above stays on
// the incumbent cs=256 bucket, so the two do not overlap.
//
// attend_len values are pinned to the two EDGES of the new tier, since the
// tier is selected by `attend_len > 131072` (attention_qwen.rs:1696-1697):
//   * 131100 — just above the OLD ceiling: the tier's LOWEST chunk_num
//     (ceil(131100/4096) = 33), i.e. its lowest-occupancy point.
//   * 262100 — just under the NEW ceiling: chunk_num = 64, exactly at the
//     guard boundary. This is the safety-critical case: it drives the
//     `pi = (chunk_idx * QLEN + qi) * HEADQ + q_head_idx` part_* index
//     (cpp:931) all the way to the last slot the guard admits.
// Both run at the two production entry widths — (seq_q=1, qhpt=2) AR decode
// and (seq_q=4, qhpt=4) MTP verify — matching the qhpt mapping of the new
// dispatch rows at cpp:1348-1351.
//
// SPB == CS (4096, 4096): the new rows are no-SLM rows (cpp:1334-1337, and
// the macro at cpp:959 matches BOTH sp_blk_size and chunk_size). Any other
// sp_blk_size would miss the dispatch table entirely and return rc=1, so the
// `rc == 0` assert below is also what proves the new tier is really entered
// rather than something else silently serving the call.
//
// Like the test above this is a race/residue gate only, not a correctness
// gate: it proves no stale EU-register/SLM residue leaks across
// identical-input launches at the doubled chunk size.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gqa6_fa_decode_multiq_v2_lgrf_paged_cs4096() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const HEAD_DIM: usize = 256;
    const N_Q_HEADS: usize = 24;
    const N_KV_HEADS: usize = 4;
    const PAGE_SIZE: usize = 64;
    const CS: i32 = 4096; // SPB == CS — the new no-SLM dispatch rows.
    // chunk_num = 65 > 64: must be DECLINED by the cpp:948 guard.
    const GUARD_ATTEND_LEN: i32 = 65 * CS; // 266240
    const MAX_CHUNK_NUM: usize = 65;
    const MAX_SEQ_Q: usize = 4;

    // ONE shared KV pool, sized for the largest case (the guard case) and
    // reused by every case via pos_start — the pool is ~520 MiB per tensor
    // (266240 pos x 4 kv heads x 256 hd x 2 B), so allocating one per case
    // would cost ~1 GiB and a full host regeneration each time.
    // Deliberately sized to COVER the guard case: if the guard ever
    // regressed, the kernel would launch a 65-chunk grid against real,
    // in-bounds memory and fail the rc assert cleanly, instead of
    // page-faulting the device (a TDR is a far worse regression signal).
    let pool_blocks = (GUARD_ATTEND_LEN as usize).div_ceil(PAGE_SIZE);
    let pool_pos = pool_blocks * PAGE_SIZE;
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let total = pool_pos * per_pos;

    let d_k = gpu.alloc::<u16>(total).expect("alloc k (needs ~520 MiB device mem)");
    let d_v = gpu.alloc::<u16>(total).expect("alloc v (needs ~520 MiB device mem)");
    {
        // Fill K, then rewrite the SAME host buffer for V — halves host peak
        // from ~1 GiB to ~520 MiB. Same deterministic sin/cos patterns as the
        // cs=256 test above (R2R needs reproducible input, not random input).
        let mut host: Vec<u16> = (0..total)
            .map(|i| half::bf16::from_f32((i as f32 * 0.000_091).sin() * 0.25).to_bits())
            .collect();
        d_k.copy_from_host(&host).expect("h2d k");
        for (i, slot) in host.iter_mut().enumerate() {
            *slot = half::bf16::from_f32((i as f32 * 0.000_067).cos() * 0.25).to_bits();
        }
        d_v.copy_from_host(&host).expect("h2d v");
    }
    let block_table: Vec<i32> = (0..pool_blocks as i32).collect();
    let d_bt = gpu.alloc::<i32>(block_table.len()).expect("alloc bt");
    d_bt.copy_from_host(&block_table).expect("h2d bt");

    // part_* scratch sized for the worst case across ALL cases below
    // (chunk_num=65 x seq_q=4). Allocated ONCE and NEVER zeroed — carrying
    // residue across runs AND across cases is exactly what the R2R harness
    // depends on (r2r_util.rs doc comment).
    let d_part_out = gpu
        .alloc::<f32>(MAX_CHUNK_NUM * MAX_SEQ_Q * N_Q_HEADS * HEAD_DIM)
        .expect("alloc part_out");
    let d_part_max = gpu
        .alloc::<f32>(MAX_CHUNK_NUM * MAX_SEQ_Q * N_Q_HEADS)
        .expect("alloc part_max");
    let d_part_lse = gpu
        .alloc::<f32>(MAX_CHUNK_NUM * MAX_SEQ_Q * N_Q_HEADS)
        .expect("alloc part_lse");

    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // (seq_q, qhpt) per the cs=4096 dispatch rows (cpp:1348-1351): 1->2, 4->4.
    for &(seq_q, qhpt) in &[(1usize, 2i32), (4usize, 4i32)] {
        for &attend_len in &[131_100i32, 262_100i32] {
            let pos_start = attend_len - seq_q as i32;
            let chunk_num = ((attend_len + CS - 1) / CS) as usize;
            assert!(
                attend_len > 131_072,
                "attend_len={attend_len} must exceed the old 131072 ceiling or the \
                 engine ladder would not have selected cs=4096"
            );
            assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 dispatch limit");

            let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
            let q_host: Vec<f32> = (0..q_sz).map(|i| (i as f32 * 0.000_137).sin()).collect();
            let d_q = gpu.alloc::<f32>(q_sz).expect("alloc q");
            d_q.copy_from_host(&q_host).expect("h2d q");
            // Output buffer allocated ONCE per case; NOT zeroed (residue).
            let d_dst = gpu.alloc::<f32>(q_sz).expect("alloc dst");

            println!(
                "  gqa6 cs=4096 seq_q={seq_q} qhpt={qhpt} attend_len={attend_len} \
                 pos_start={pos_start} chunk_num={chunk_num}"
            );

            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe {
                    attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                        d_q.as_ptr(),
                        d_dst.as_mut_ptr(),
                        d_part_out.as_mut_ptr(),
                        d_part_max.as_mut_ptr(),
                        d_part_lse.as_mut_ptr(),
                        seq_q as i32,
                        pool_pos as i32,
                        N_Q_HEADS as i32,
                        N_KV_HEADS as i32,
                        HEAD_DIM as i32,
                        scale,
                        pos_start,
                        qhpt,
                        CS, // sp_blk_size == chunk_size (no-SLM row)
                        CS,
                        d_k.as_ptr(),
                        d_v.as_ptr(),
                        d_bt.as_ptr(),
                        PAGE_SIZE as i32,
                        0,
                        0, // window_len=0: Qwen3.8-27B FA layers are causal-only
                    )
                };
                assert_eq!(
                    rc, 0,
                    "GQA-6 v2 LGRF cs=4096 decode rc={rc} (seq_q={seq_q} qhpt={qhpt} \
                     attend_len={attend_len}); rc=1 here means the cs=4096 dispatch \
                     row was NOT entered — the test would not be covering the new tier"
                );
                let mut h_out = vec![0f32; q_sz];
                d_dst.copy_to_host(&mut h_out).expect("d2h dst");
                h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
            });

            println!("    PASS (bit-exact across {R2R_RUNS} runs)");
        }
    }

    // Guard boundary: one step PAST the new ceiling. chunk_num=65 must still
    // be DECLINED with rc=1 (sdp_decode_multiq_v2_lgrf.cpp:948) — the guard is
    // a part_* capacity bound on caller-supplied pools (cpp:927-947), so a
    // silent launch here would corrupt callers that size their pools for 64
    // chunks. Not run under assert_r2r_bitexact: nothing is computed, the
    // contract is the return code.
    {
        let seq_q = 4usize;
        let pos_start = GUARD_ATTEND_LEN - seq_q as i32;
        let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
        let q_host: Vec<f32> = (0..q_sz).map(|i| (i as f32 * 0.000_137).sin()).collect();
        let d_q = gpu.alloc::<f32>(q_sz).expect("alloc q guard");
        d_q.copy_from_host(&q_host).expect("h2d q guard");
        let d_dst = gpu.alloc::<f32>(q_sz).expect("alloc dst guard");

        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(),
                d_dst.as_mut_ptr(),
                d_part_out.as_mut_ptr(),
                d_part_max.as_mut_ptr(),
                d_part_lse.as_mut_ptr(),
                seq_q as i32,
                pool_pos as i32,
                N_Q_HEADS as i32,
                N_KV_HEADS as i32,
                HEAD_DIM as i32,
                scale,
                pos_start,
                4, // qhpt for seq_q=4
                CS,
                CS,
                d_k.as_ptr(),
                d_v.as_ptr(),
                d_bt.as_ptr(),
                PAGE_SIZE as i32,
                0,
                0,
            )
        };
        assert_eq!(
            rc, 1,
            "attend_len={GUARD_ATTEND_LEN} at cs={CS} is chunk_num=65 and MUST be \
             declined by the chunk_num>64 guard, got rc={rc}"
        );
        println!("  gqa6 cs=4096 guard: attend_len={GUARD_ATTEND_LEN} chunk_num=65 -> rc=1 (declined) PASS");
    }

    println!("*** PASS (GQA-6 FA decode v2 LGRF cs=4096 tier R2R + chunk_num guard) ***");
}

// ---------------------------------------------------------------------------
// GQA-6 cascade/batched decode R2R determinism (design doc
// 2026-08-20-qwen38-gqa6-cascade-batch-decode-kernel-design
// §6.5 T3). The tail_nsess kernel's only cross-thread coupling is the
// part_* write (design §7 R-1): a wrong `pi` under the new `MTILE`
// parameterization produces two threads writing one slot, which shows up as
// run-to-run divergence rather than a single-run wrong answer — hence this
// is a race gate, not a correctness gate (correctness/tolerance parity is
// covered separately in gqa6_cascade_batch_parity_test.rs). Deterministic
// (non-random) sin/cos patterns + identity block tables, matching this
// file's own convention (see r2r_gqa6_fa_decode_multiq_v2_lgrf_paged above) —
// R2R bit-exactness across runs is the only thing checked here, not
// correctness vs an oracle.
// ---------------------------------------------------------------------------

const GQA6_HEAD_DIM: usize = 256;
const GQA6_N_Q_HEADS: usize = 24;
const GQA6_N_KV_HEADS: usize = 4;
const GQA6_PAGE_SIZE: usize = 64;
const GQA6_MAX_CHUNK_TOTAL: usize = 256;

fn gqa6_r2r_bf16_pattern(n: usize, freq: f32, phase: f32) -> Vec<u16> {
    (0..n)
        .map(|i| half::bf16::from_f32(((i as f32 * freq) + phase).sin() * 0.25).to_bits())
        .collect()
}

fn gqa6_r2r_f32_pattern(n: usize, freq: f32, phase: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * freq) + phase).cos()).collect()
}

/// Builds one deterministic session KV pool of `attend_len` logical
/// positions (identity block table — R2R only needs a deterministic,
/// reproducible input, not a scrambled one).
fn gqa6_r2r_session_kv(gpu: &GpuDevice, attend_len: usize, seed_offset: f32) -> (laiath_kernels::gpu::DeviceBuffer<u16>, laiath_kernels::gpu::DeviceBuffer<u16>, laiath_kernels::gpu::DeviceBuffer<i32>, usize) {
    let n_blocks = attend_len.div_ceil(GQA6_PAGE_SIZE);
    let pool_pos = n_blocks * GQA6_PAGE_SIZE;
    let per_pos = GQA6_N_KV_HEADS * GQA6_HEAD_DIM;
    let total = pool_pos * per_pos;
    let k_host = gqa6_r2r_bf16_pattern(total, 0.000_091, seed_offset);
    let v_host = gqa6_r2r_bf16_pattern(total, 0.000_067, seed_offset + 1.0);
    let block_table: Vec<i32> = (0..n_blocks as i32).collect();

    let d_k = gpu.alloc::<u16>(total).expect("alloc k");
    d_k.copy_from_host(&k_host).expect("h2d k");
    let d_v = gpu.alloc::<u16>(total).expect("alloc v");
    d_v.copy_from_host(&v_host).expect("h2d v");
    let d_bt = gpu.alloc::<i32>(block_table.len()).expect("alloc bt");
    d_bt.copy_from_host(&block_table).expect("h2d bt");
    (d_k, d_v, d_bt, pool_pos)
}

// ---------------------------------------------------------------------------
// Case T3-1: QLEN=1, N=16, no shared prefix (pure tail_nsess + merge).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gqa6_cascade_tail_nsess_qlen1_n16_no_shared_prefix() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const SEQ_Q: usize = 1;
    const N_SESSIONS: usize = 16;

    // Divergent attend_lens across sessions (mix of %16==0 and !=0).
    let attend_lens: Vec<i32> = (0..N_SESSIONS as i32).map(|i| 512 + i * 13).collect();
    let scale = 1.0f32 / (GQA6_HEAD_DIM as f32).sqrt();

    let q_sz_per_session = SEQ_Q * GQA6_N_Q_HEADS * GQA6_HEAD_DIM;
    let q_sz_total = N_SESSIONS * q_sz_per_session;
    let mut q_pooled = Vec::with_capacity(q_sz_total);
    for i in 0..N_SESSIONS {
        q_pooled.extend(gqa6_r2r_f32_pattern(q_sz_per_session, 0.000_137, i as f32 * 0.3));
    }
    let d_q = gpu.alloc::<f32>(q_sz_total).expect("alloc q");
    d_q.copy_from_host(&q_pooled).expect("h2d q");

    // Per-session KV pools + device pointer arrays (kept alive for the
    // duration of the test — leaked into raw pointers via std::mem::forget,
    // matching the parity harness's convention for nsess FFI calls).
    let mut k_ptrs = Vec::with_capacity(N_SESSIONS);
    let mut v_ptrs = Vec::with_capacity(N_SESSIONS);
    let mut bt_ptrs = Vec::with_capacity(N_SESSIONS);
    for i in 0..N_SESSIONS {
        let (d_k, d_v, d_bt, _pool_pos) =
            gqa6_r2r_session_kv(&gpu, attend_lens[i] as usize, i as f32);
        k_ptrs.push(d_k.as_ptr() as u64);
        v_ptrs.push(d_v.as_ptr() as u64);
        bt_ptrs.push(d_bt.as_ptr() as u64);
        std::mem::forget(d_k);
        std::mem::forget(d_v);
        std::mem::forget(d_bt);
    }
    let d_k_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc k_ptrs");
    d_k_ptrs.copy_from_host(&k_ptrs).expect("h2d k_ptrs");
    let d_v_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc v_ptrs");
    d_v_ptrs.copy_from_host(&v_ptrs).expect("h2d v_ptrs");
    let d_bt_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc bt_ptrs");
    d_bt_ptrs.copy_from_host(&bt_ptrs).expect("h2d bt_ptrs");
    let d_attend_lens = gpu.alloc::<i32>(N_SESSIONS).expect("alloc attend_lens");
    d_attend_lens.copy_from_host(&attend_lens).expect("h2d attend_lens");

    let tail_cs = 256i32; // GQA-6 tail dispatch table entry.
    let chunk_num_tail: Vec<i32> = attend_lens.iter().map(|&a| (a + tail_cs - 1) / tail_cs).collect();
    let max_chunk_num_tail = *chunk_num_tail.iter().max().unwrap();
    let d_chunk_nums = gpu.alloc::<i32>(N_SESSIONS).expect("alloc chunk_nums");
    d_chunk_nums.copy_from_host(&chunk_num_tail).expect("h2d chunk_nums");

    let part_session_stride = (GQA6_MAX_CHUNK_TOTAL * SEQ_Q * GQA6_N_Q_HEADS) as i32;
    let part_rows_total = N_SESSIONS * part_session_stride as usize;
    // Output/part_* buffers allocated ONCE and NOT zeroed between R2R runs —
    // preserves EU-register/SLM residue per r2r_util.rs's contract.
    let d_part_out = gpu.alloc::<f32>(part_rows_total * GQA6_HEAD_DIM).expect("alloc part_out");
    let d_part_max = gpu.alloc::<f32>(part_rows_total).expect("alloc part_max");
    let d_part_lse = gpu.alloc::<f32>(part_rows_total).expect("alloc part_lse");
    let d_dsts: Vec<_> = (0..N_SESSIONS)
        .map(|_| gpu.alloc::<f32>(q_sz_per_session).expect("alloc dst"))
        .collect();

    println!("  gqa6_cascade_tail_nsess QLEN={SEQ_Q} N={N_SESSIONS} (no shared prefix)");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
                d_q.as_ptr(),
                d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                part_session_stride,
                N_SESSIONS as i32, SEQ_Q as i32,
                GQA6_N_Q_HEADS as i32, GQA6_N_KV_HEADS as i32, GQA6_HEAD_DIM as i32,
                scale,
                0, // kv_start
                0, // chunk_base
                tail_cs,
                max_chunk_num_tail,
                0, // attend_len_single (unused at N>1)
                d_k_ptrs.as_ptr() as *const *const u16,
                d_v_ptrs.as_ptr() as *const *const u16,
                d_bt_ptrs.as_ptr() as *const *const i32,
                d_attend_lens.as_ptr(),
                d_chunk_nums.as_ptr(),
                GQA6_PAGE_SIZE as i32,
            )
        };
        assert_eq!(rc, 0, "tail_phase1_nsess (no shared prefix) rc={rc}");
        gpu.sync();

        let mut bytes = Vec::with_capacity(q_sz_total * 4);
        for i in 0..N_SESSIONS {
            let part_out_i = unsafe { d_part_out.as_ptr().add(i * part_session_stride as usize * GQA6_HEAD_DIM) };
            let part_max_i = unsafe { d_part_max.as_ptr().add(i * part_session_stride as usize) };
            let part_lse_i = unsafe { d_part_lse.as_ptr().add(i * part_session_stride as usize) };
            let rc = unsafe {
                attention::laiath_esimd_cascade_phase2_merge_lgrf(
                    part_out_i, part_max_i, part_lse_i,
                    d_dsts[i].as_mut_ptr(),
                    SEQ_Q as i32, GQA6_N_Q_HEADS as i32, GQA6_HEAD_DIM as i32,
                    chunk_num_tail[i],
                )
            };
            assert_eq!(rc, 0, "phase2_merge session={i} rc={rc}");
        }
        gpu.sync();
        for d_dst in &d_dsts {
            let mut h_out = vec![0f32; q_sz_per_session];
            d_dst.copy_to_host(&mut h_out).expect("d2h dst");
            bytes.extend(h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        }
        bytes
    });

    println!("*** PASS (GQA-6 cascade tail_nsess QLEN=1 N=16 no-shared-prefix R2R, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// Case T3-2: QLEN=4, N=8, divergent attend_lens, shared prefix present
// (full pipeline: shared_prefix_sdp -> tail_nsess -> phase2_merge per
// session).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gqa6_cascade_shared_prefix_qlen4_n8() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const SEQ_Q: usize = 4;
    const N_SESSIONS: usize = 8;
    const SHARED_LEN: i32 = 3072; // page-aligned (48*64), multiple of shared_cs.
    const SHARED_CS: i32 = 1536; // only CS instantiated for GQA-6 cascade phase1.
    const TAIL_CS: i32 = 256;

    let scale = 1.0f32 / (GQA6_HEAD_DIM as f32).sqrt();
    // Divergent tails across sessions (mix of %16==0 and !=0).
    let tail_lens: Vec<i32> = (0..N_SESSIONS as i32).map(|i| 256 + i * 13).collect();
    let attend_lens: Vec<i32> = tail_lens.iter().map(|&t| SHARED_LEN + t).collect();

    let q_sz_per_session = SEQ_Q * GQA6_N_Q_HEADS * GQA6_HEAD_DIM;
    let q_sz_total = N_SESSIONS * q_sz_per_session;
    let mut q_pooled = Vec::with_capacity(q_sz_total);
    for i in 0..N_SESSIONS {
        q_pooled.extend(gqa6_r2r_f32_pattern(q_sz_per_session, 0.000_149, i as f32 * 0.4));
    }
    let d_q = gpu.alloc::<f32>(q_sz_total).expect("alloc q");
    d_q.copy_from_host(&q_pooled).expect("h2d q");

    // Shared prefix pool — identical for every session (radix-dedup semantics).
    let shared_n_blocks = (SHARED_LEN as usize).div_ceil(GQA6_PAGE_SIZE);
    let shared_pool_pos = shared_n_blocks * GQA6_PAGE_SIZE;
    let per_pos = GQA6_N_KV_HEADS * GQA6_HEAD_DIM;
    let shared_total = shared_pool_pos * per_pos;
    let shared_k_host = gqa6_r2r_bf16_pattern(shared_total, 0.000_083, 0.0);
    let shared_v_host = gqa6_r2r_bf16_pattern(shared_total, 0.000_071, 1.0);
    let shared_bt: Vec<i32> = (0..shared_n_blocks as i32).collect();
    let d_shared_k = gpu.alloc::<u16>(shared_total).expect("alloc shared k");
    d_shared_k.copy_from_host(&shared_k_host).expect("h2d shared k");
    let d_shared_v = gpu.alloc::<u16>(shared_total).expect("alloc shared v");
    d_shared_v.copy_from_host(&shared_v_host).expect("h2d shared v");
    let d_shared_bt = gpu.alloc::<i32>(shared_bt.len()).expect("alloc shared bt");
    d_shared_bt.copy_from_host(&shared_bt).expect("h2d shared bt");

    // Per-session divergent-tail pools + device pointer arrays.
    let mut k_ptrs = Vec::with_capacity(N_SESSIONS);
    let mut v_ptrs = Vec::with_capacity(N_SESSIONS);
    let mut bt_ptrs = Vec::with_capacity(N_SESSIONS);
    for i in 0..N_SESSIONS {
        // Per-session pools must cover the FULL [0..attend_len) range (not just
        // the tail): the tail kernel indexes the per-session block table at an
        // ABSOLUTE page number (kv_start + chunk_idx*CS)/page_size, which is
        // >= shared_n_blocks here — a tail_len-sized table/pool would be OOB
        // (mirrors gqa6_cascade_batch_parity_test.rs::build_sessions_and_oracle).
        let (d_k, d_v, d_bt, _pool_pos) =
            gqa6_r2r_session_kv(&gpu, attend_lens[i] as usize, 10.0 + i as f32);
        k_ptrs.push(d_k.as_ptr() as u64);
        v_ptrs.push(d_v.as_ptr() as u64);
        bt_ptrs.push(d_bt.as_ptr() as u64);
        std::mem::forget(d_k);
        std::mem::forget(d_v);
        std::mem::forget(d_bt);
    }
    let d_k_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc k_ptrs");
    d_k_ptrs.copy_from_host(&k_ptrs).expect("h2d k_ptrs");
    let d_v_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc v_ptrs");
    d_v_ptrs.copy_from_host(&v_ptrs).expect("h2d v_ptrs");
    let d_bt_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc bt_ptrs");
    d_bt_ptrs.copy_from_host(&bt_ptrs).expect("h2d bt_ptrs");
    let d_attend_lens = gpu.alloc::<i32>(N_SESSIONS).expect("alloc attend_lens");
    d_attend_lens.copy_from_host(&attend_lens).expect("h2d attend_lens");

    let chunk_num_shared = (SHARED_LEN + SHARED_CS - 1) / SHARED_CS;
    let chunk_num_tail: Vec<i32> = tail_lens.iter().map(|&t| (t + TAIL_CS - 1) / TAIL_CS).collect();
    let max_chunk_num_tail = *chunk_num_tail.iter().max().unwrap();
    let d_chunk_nums = gpu.alloc::<i32>(N_SESSIONS).expect("alloc chunk_nums");
    d_chunk_nums.copy_from_host(&chunk_num_tail).expect("h2d chunk_nums");

    let part_session_stride = (GQA6_MAX_CHUNK_TOTAL * SEQ_Q * GQA6_N_Q_HEADS) as i32;
    let part_rows_total = N_SESSIONS * part_session_stride as usize;
    // Output/part_* buffers allocated ONCE and NOT zeroed between R2R runs.
    let d_part_out = gpu.alloc::<f32>(part_rows_total * GQA6_HEAD_DIM).expect("alloc part_out");
    let d_part_max = gpu.alloc::<f32>(part_rows_total).expect("alloc part_max");
    let d_part_lse = gpu.alloc::<f32>(part_rows_total).expect("alloc part_lse");
    let d_dsts: Vec<_> = (0..N_SESSIONS)
        .map(|_| gpu.alloc::<f32>(q_sz_per_session).expect("alloc dst"))
        .collect();

    println!("  gqa6_cascade_shared_prefix QLEN={SEQ_Q} N={N_SESSIONS} shared_len={SHARED_LEN}");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_cascade_shared_prefix_sdp_lgrf(
                d_q.as_ptr(),
                d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                part_session_stride,
                N_SESSIONS as i32, SEQ_Q as i32, SHARED_LEN,
                GQA6_N_Q_HEADS as i32, GQA6_N_KV_HEADS as i32, GQA6_HEAD_DIM as i32,
                scale, SHARED_CS,
                d_shared_k.as_ptr(), d_shared_v.as_ptr(), d_shared_bt.as_ptr(),
                GQA6_PAGE_SIZE as i32,
                0, // fa_layer_rank
            )
        };
        assert_eq!(rc, 0, "shared_prefix_sdp rc={rc}");

        let rc = unsafe {
            attention::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
                d_q.as_ptr(),
                d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                part_session_stride,
                N_SESSIONS as i32, SEQ_Q as i32,
                GQA6_N_Q_HEADS as i32, GQA6_N_KV_HEADS as i32, GQA6_HEAD_DIM as i32,
                scale,
                SHARED_LEN,       // kv_start
                chunk_num_shared, // chunk_base
                TAIL_CS,
                max_chunk_num_tail,
                0, // attend_len_single (unused at N>1)
                d_k_ptrs.as_ptr() as *const *const u16,
                d_v_ptrs.as_ptr() as *const *const u16,
                d_bt_ptrs.as_ptr() as *const *const i32,
                d_attend_lens.as_ptr(),
                d_chunk_nums.as_ptr(),
                GQA6_PAGE_SIZE as i32,
            )
        };
        assert_eq!(rc, 0, "tail_phase1_nsess (shared prefix) rc={rc}");
        gpu.sync();

        let mut bytes = Vec::with_capacity(q_sz_total * 4);
        for i in 0..N_SESSIONS {
            let chunk_num_i = chunk_num_shared + chunk_num_tail[i];
            let part_out_i = unsafe { d_part_out.as_ptr().add(i * part_session_stride as usize * GQA6_HEAD_DIM) };
            let part_max_i = unsafe { d_part_max.as_ptr().add(i * part_session_stride as usize) };
            let part_lse_i = unsafe { d_part_lse.as_ptr().add(i * part_session_stride as usize) };
            let rc = unsafe {
                attention::laiath_esimd_cascade_phase2_merge_lgrf(
                    part_out_i, part_max_i, part_lse_i,
                    d_dsts[i].as_mut_ptr(),
                    SEQ_Q as i32, GQA6_N_Q_HEADS as i32, GQA6_HEAD_DIM as i32,
                    chunk_num_i,
                )
            };
            assert_eq!(rc, 0, "phase2_merge session={i} rc={rc}");
        }
        gpu.sync();
        for d_dst in &d_dsts {
            let mut h_out = vec![0f32; q_sz_per_session];
            d_dst.copy_to_host(&mut h_out).expect("d2h dst");
            bytes.extend(h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        }
        bytes
    });

    println!("*** PASS (GQA-6 cascade shared-prefix QLEN=4 N=8 R2R, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// Case T3-3: QLEN=8, N=8, divergent attend_lens, no shared prefix.
//
// Covers the DFlash2 MxN seq_q ceiling raise (4 -> 8) on
// `laiath_esimd_cascade_tail_phase1_nsess_lgrf` + `..._phase2_merge_lgrf`.
// Raising QLEN raises MT = POOL_AXIS/MTILE = QLEN, i.e. the grid's z-extent
// (HEADKV*MT) — so it doubles the number of concurrently resident DPAS threads
// per (session, chunk) vs the QLEN=4 case above. That is exactly the axis an
// nbarrier/SLM-residue or register-aliasing defect would show up on, so the
// widened shape needs its own R2R case rather than inheriting T3-1/T3-2's.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gqa6_cascade_tail_nsess_qlen8_n8_no_shared_prefix() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const SEQ_Q: usize = 8;
    const N_SESSIONS: usize = 8;

    // Divergent attend_lens (mix of %16==0 and !=0); each > SEQ_Q.
    let attend_lens: Vec<i32> = (0..N_SESSIONS as i32).map(|i| 512 + i * 13).collect();
    let scale = 1.0f32 / (GQA6_HEAD_DIM as f32).sqrt();

    let q_sz_per_session = SEQ_Q * GQA6_N_Q_HEADS * GQA6_HEAD_DIM;
    let q_sz_total = N_SESSIONS * q_sz_per_session;
    let mut q_pooled = Vec::with_capacity(q_sz_total);
    for i in 0..N_SESSIONS {
        q_pooled.extend(gqa6_r2r_f32_pattern(q_sz_per_session, 0.000_137, i as f32 * 0.3));
    }
    let d_q = gpu.alloc::<f32>(q_sz_total).expect("alloc q");
    d_q.copy_from_host(&q_pooled).expect("h2d q");

    let mut k_ptrs = Vec::with_capacity(N_SESSIONS);
    let mut v_ptrs = Vec::with_capacity(N_SESSIONS);
    let mut bt_ptrs = Vec::with_capacity(N_SESSIONS);
    for i in 0..N_SESSIONS {
        let (d_k, d_v, d_bt, _pool_pos) =
            gqa6_r2r_session_kv(&gpu, attend_lens[i] as usize, i as f32);
        k_ptrs.push(d_k.as_ptr() as u64);
        v_ptrs.push(d_v.as_ptr() as u64);
        bt_ptrs.push(d_bt.as_ptr() as u64);
        std::mem::forget(d_k);
        std::mem::forget(d_v);
        std::mem::forget(d_bt);
    }
    let d_k_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc k_ptrs");
    d_k_ptrs.copy_from_host(&k_ptrs).expect("h2d k_ptrs");
    let d_v_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc v_ptrs");
    d_v_ptrs.copy_from_host(&v_ptrs).expect("h2d v_ptrs");
    let d_bt_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc bt_ptrs");
    d_bt_ptrs.copy_from_host(&bt_ptrs).expect("h2d bt_ptrs");
    let d_attend_lens = gpu.alloc::<i32>(N_SESSIONS).expect("alloc attend_lens");
    d_attend_lens.copy_from_host(&attend_lens).expect("h2d attend_lens");

    let tail_cs = 256i32; // GQA-6 tail dispatch table entry.
    let chunk_num_tail: Vec<i32> = attend_lens.iter().map(|&a| (a + tail_cs - 1) / tail_cs).collect();
    let max_chunk_num_tail = *chunk_num_tail.iter().max().unwrap();
    let d_chunk_nums = gpu.alloc::<i32>(N_SESSIONS).expect("alloc chunk_nums");
    d_chunk_nums.copy_from_host(&chunk_num_tail).expect("h2d chunk_nums");

    let part_session_stride = (GQA6_MAX_CHUNK_TOTAL * SEQ_Q * GQA6_N_Q_HEADS) as i32;
    let part_rows_total = N_SESSIONS * part_session_stride as usize;
    // Allocated ONCE and deliberately NOT zeroed between runs (r2r_util.rs
    // residue-preservation contract).
    let d_part_out = gpu.alloc::<f32>(part_rows_total * GQA6_HEAD_DIM).expect("alloc part_out");
    let d_part_max = gpu.alloc::<f32>(part_rows_total).expect("alloc part_max");
    let d_part_lse = gpu.alloc::<f32>(part_rows_total).expect("alloc part_lse");
    let d_dsts: Vec<_> = (0..N_SESSIONS)
        .map(|_| gpu.alloc::<f32>(q_sz_per_session).expect("alloc dst"))
        .collect();

    println!("  gqa6_cascade_tail_nsess QLEN={SEQ_Q} N={N_SESSIONS} (no shared prefix)");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
                d_q.as_ptr(),
                d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                part_session_stride,
                N_SESSIONS as i32, SEQ_Q as i32,
                GQA6_N_Q_HEADS as i32, GQA6_N_KV_HEADS as i32, GQA6_HEAD_DIM as i32,
                scale,
                0, // kv_start
                0, // chunk_base
                tail_cs,
                max_chunk_num_tail,
                0, // attend_len_single (unused at N>1)
                d_k_ptrs.as_ptr() as *const *const u16,
                d_v_ptrs.as_ptr() as *const *const u16,
                d_bt_ptrs.as_ptr() as *const *const i32,
                d_attend_lens.as_ptr(),
                d_chunk_nums.as_ptr(),
                GQA6_PAGE_SIZE as i32,
            )
        };
        assert_eq!(rc, 0, "tail_phase1_nsess QLEN=8 rc={rc}");
        gpu.sync();

        let mut bytes = Vec::with_capacity(q_sz_total * 4);
        for i in 0..N_SESSIONS {
            let part_out_i = unsafe { d_part_out.as_ptr().add(i * part_session_stride as usize * GQA6_HEAD_DIM) };
            let part_max_i = unsafe { d_part_max.as_ptr().add(i * part_session_stride as usize) };
            let part_lse_i = unsafe { d_part_lse.as_ptr().add(i * part_session_stride as usize) };
            let rc = unsafe {
                attention::laiath_esimd_cascade_phase2_merge_lgrf(
                    part_out_i, part_max_i, part_lse_i,
                    d_dsts[i].as_mut_ptr(),
                    SEQ_Q as i32, GQA6_N_Q_HEADS as i32, GQA6_HEAD_DIM as i32,
                    chunk_num_tail[i],
                )
            };
            assert_eq!(rc, 0, "phase2_merge QLEN=8 session={i} rc={rc}");
        }
        gpu.sync();
        for d_dst in &d_dsts {
            let mut h_out = vec![0f32; q_sz_per_session];
            d_dst.copy_to_host(&mut h_out).expect("d2h dst");
            bytes.extend(h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        }
        bytes
    });

    println!("*** PASS (GQA-6 cascade tail_nsess QLEN=8 N=8 no-shared-prefix R2R, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// Case T3-4: DFlash2 N-session NON-CAUSAL GQA draft attention
// (`laiath_esimd_gqa_noncausal_nsess_lgrf`, new in
// sycl/sdp_gqa_noncausal_nsess_lgrf.cpp).
//
// DPAS + doubleGRF, so it is in the kernel class this repo requires an R2R gate
// for. `kv_len_win` is deliberately NOT a multiple of 16 for most sessions so
// every run exercises the partial-final-tile path (row-index clamp + the
// S boundary mask + zero_vnni_pad_rows_nc), which is where a residue-dependent
// read would surface.
// ---------------------------------------------------------------------------

const DF2NC_HEAD_DIM: usize = 128;
const DF2NC_N_Q_HEADS: usize = 32;
const DF2NC_N_KV_HEADS: usize = 8;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_dflash2_gqa_noncausal_nsess_seqq8_n4() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const SEQ_Q: usize = 8;
    const N_SESSIONS: usize = 4;

    // Divergent per-session window lengths; 13 is coprime to 16 so 3 of the 4
    // sessions have kv_len_win % 16 != 0 (partial final DPAS tile).
    let kv_lens: Vec<i32> = (0..N_SESSIONS as i32).map(|i| 2048 + i * 13).collect();
    let scale = 1.0f32 / (DF2NC_HEAD_DIM as f32).sqrt();

    let q_sz_per_session = DF2NC_N_Q_HEADS * SEQ_Q * DF2NC_HEAD_DIM;
    let q_sz_total = N_SESSIONS * q_sz_per_session;
    let mut q_pooled: Vec<u16> = Vec::with_capacity(q_sz_total);
    for i in 0..N_SESSIONS {
        q_pooled.extend(gqa6_r2r_bf16_pattern(q_sz_per_session, 0.000_137, i as f32 * 0.3));
    }
    let d_q = gpu.alloc::<u16>(q_sz_total).expect("alloc q");
    d_q.copy_from_host(&q_pooled).expect("h2d q");

    // Per-session GQA-EXPANDED K/V: [n_q_heads, kv_len_win, head_dim] bf16,
    // packed at exactly kv_len_win rows per head (the `round.k_exp` layout).
    let mut k_ptrs = Vec::with_capacity(N_SESSIONS);
    let mut v_ptrs = Vec::with_capacity(N_SESSIONS);
    for i in 0..N_SESSIONS {
        let n = DF2NC_N_Q_HEADS * kv_lens[i] as usize * DF2NC_HEAD_DIM;
        let k_host = gqa6_r2r_bf16_pattern(n, 0.000_091, i as f32);
        let v_host = gqa6_r2r_bf16_pattern(n, 0.000_067, i as f32 + 1.0);
        let d_k = gpu.alloc::<u16>(n).expect("alloc k_exp");
        d_k.copy_from_host(&k_host).expect("h2d k_exp");
        let d_v = gpu.alloc::<u16>(n).expect("alloc v_exp");
        d_v.copy_from_host(&v_host).expect("h2d v_exp");
        k_ptrs.push(d_k.as_ptr() as u64);
        v_ptrs.push(d_v.as_ptr() as u64);
        std::mem::forget(d_k);
        std::mem::forget(d_v);
    }
    let d_k_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc k_ptrs");
    d_k_ptrs.copy_from_host(&k_ptrs).expect("h2d k_ptrs");
    let d_v_ptrs = gpu.alloc::<u64>(N_SESSIONS).expect("alloc v_ptrs");
    d_v_ptrs.copy_from_host(&v_ptrs).expect("h2d v_ptrs");
    let d_kv_lens = gpu.alloc::<i32>(N_SESSIONS).expect("alloc kv_lens");
    d_kv_lens.copy_from_host(&kv_lens).expect("h2d kv_lens");

    // Allocated ONCE, deliberately NOT zeroed between runs.
    let d_out = gpu.alloc::<f32>(q_sz_total).expect("alloc out");

    println!("  dflash2_gqa_noncausal_nsess seq_q={SEQ_Q} N={N_SESSIONS} kv_lens={kv_lens:?}");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_gqa_noncausal_nsess_lgrf(
                d_q.as_ptr(),
                d_out.as_mut_ptr(),
                N_SESSIONS as i32, SEQ_Q as i32,
                DF2NC_N_Q_HEADS as i32, DF2NC_N_KV_HEADS as i32, DF2NC_HEAD_DIM as i32,
                scale,
                d_k_ptrs.as_ptr() as *const *const u16,
                d_v_ptrs.as_ptr() as *const *const u16,
                d_kv_lens.as_ptr(),
                0, // kv_len_win_single (unused at N>1)
            )
        };
        assert_eq!(rc, 0, "gqa_noncausal_nsess rc={rc}");
        gpu.sync();
        let mut h_out = vec![0f32; q_sz_total];
        d_out.copy_to_host(&mut h_out).expect("d2h out");
        h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
    });

    println!("*** PASS (DFlash2 GQA noncausal nsess seq_q=8 N=4 R2R, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_dpas_ggemv_q{4_k,5_k}_m_fp16_lgrf — the FLAT wide-m DPAS GEMV
// kernels added for DFlash2 real-MxN continuous batching
// (sycl/esimd_dpas_ggemv_q4_k_m_lgrf.cpp, sycl/esimd_dpas_ggemv_q5_k_m_lgrf.cpp).
//
// R2R risk surface, stated explicitly so the test targets it:
//   * `simd<float, N_TILE*M_TILE> acc[M_SUBS]` is explicitly initialised to
//     0.0f before the K loop — but at m<M_TILE*M_SUBS the TAIL lanes of each
//     acc are still accumulated into (rows >= m are clamped to input row 0 and
//     go through DPAS like any other lane); they are simply never stored. If
//     any of those lanes were instead left uninitialised, or if the gather
//     offset vector `m_row_off` had an unwritten element, the tail would carry
//     stale EU register residue whose value varies run to run. m values that
//     are NOT a multiple of M_TILE=16 are therefore the stressor.
//   * There is no SLM, no nbarrier and no cross-thread dependency: one thread
//     owns N_TILE=8 output rows exclusively, so there is no scatter/atomic
//     race surface. This test's job is to CONFIRM that (a silent introduction
//     of one would show up here), not to reproduce a known bug.
//
// Per the harness convention the output buffer is allocated ONCE and NOT
// zeroed between runs, so any residue-dependent lane is preserved and visible.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_dpas_ggemv_q4k_q5k_m_fp16_wide_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // m sweep chosen for the padding-lane surface: 16 = M_SUBS=1 exactly full
    // (no tail); 17 = M_SUBS=2 with 15 padding lanes in sub-tile 1 (the worst
    // case); 24 = M_SUBS=2 half-full; 31 = M_SUBS=2 with 1 padding lane;
    // 32 = M_SUBS=2 exactly full. Plus m=9 for the M_SUBS=1 tail.
    const M_LIST: [usize; 6] = [9, 16, 17, 24, 31, 32];
    // nrows % 8 == 0, ncols % 256 == 0.
    let shapes: &[(usize, usize)] = &[(1024, 2048), (2048, 5120)];

    for &(nrows, ncols) in shapes {
        let bpr = ncols / Q4K_QK_K;
        let plane = nrows * bpr;
        let mut rng = Q4kR2rRng(0xD9A5_0001 ^ (nrows as u64) ^ ((ncols as u64) << 20));

        let mut d = vec![0u16; plane];
        let mut dmin = vec![0u16; plane];
        for i in 0..plane {
            d[i] = half::f16::from_f32(0.003 + 0.012 * rng.unit()).to_bits();
            dmin[i] = half::f16::from_f32(0.001 + 0.006 * rng.unit()).to_bits();
        }
        let mut scales = vec![0u8; plane * 12];
        for b in &mut scales { *b = rng.byte(); }
        let mut qh = vec![0u8; plane * 32];
        for b in &mut qh { *b = rng.byte(); }
        let mut qs = vec![0u8; plane * 128];
        for b in &mut qs { *b = rng.byte(); }

        let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
        let d_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
        let d_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
        let d_qh = gpu.alloc::<u8>(plane * 32).expect("alloc qh");
        let d_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
        d_d.copy_from_host(&d).expect("h2d d");
        d_dmin.copy_from_host(&dmin).expect("h2d dmin");
        d_sc.copy_from_host(&scales).expect("h2d scales");
        d_qh.copy_from_host(&qh).expect("h2d qh");
        d_qs.copy_from_host(&qs).expect("h2d qs");

        let m_max = *M_LIST.iter().max().unwrap();
        let mut input = vec![0u16; m_max * ncols];
        for v in &mut input {
            *v = half::bf16::from_f32(2.0 * rng.unit() - 1.0).to_bits();
        }
        let d_in = gpu.alloc::<u16>(m_max * ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");

        // Allocated ONCE, deliberately NOT zeroed between runs.
        let d_out = gpu.alloc::<f32>(m_max * nrows).expect("alloc out");

        for &m in M_LIST.iter() {
            println!("  q4k_dpas_m nrows={nrows} ncols={ncols} m={m}");
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe {
                    dequant::laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
                        d_d.as_ptr() as *const u8,
                        d_dmin.as_ptr() as *const u8,
                        d_sc.as_ptr(),
                        d_qs.as_ptr(),
                        d_in.as_ptr(),
                        d_out.as_mut_ptr(),
                        nrows as i32,
                        ncols as i32,
                        m as i32,
                    )
                };
                assert_eq!(rc, 0, "q4_k dpas _m rc={rc} (m={m})");
                gpu.sync();
                let mut h_out = vec![0f32; m * nrows];
                d_out.copy_to_host(&mut h_out).expect("d2h out");
                h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
            });

            println!("  q5k_dpas_m nrows={nrows} ncols={ncols} m={m}");
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe {
                    dequant::laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf(
                        d_d.as_ptr() as *const u8,
                        d_dmin.as_ptr() as *const u8,
                        d_sc.as_ptr(),
                        d_qh.as_ptr(),
                        d_qs.as_ptr(),
                        d_in.as_ptr(),
                        d_out.as_mut_ptr(),
                        nrows as i32,
                        ncols as i32,
                        m as i32,
                    )
                };
                assert_eq!(rc, 0, "q5_k dpas _m rc={rc} (m={m})");
                gpu.sync();
                let mut h_out = vec![0f32; m * nrows];
                d_out.copy_to_host(&mut h_out).expect("d2h out");
                h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
            });
        }
    }
    println!("*** PASS (Q4_K/Q5_K wide-m DPAS GGEMV R2R, {R2R_RUNS} runs each) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta — seq=1 Q4_K SOA
// bf16in candidate with batched metadata block_loads (kernel_optimizer run
// laiath_q4k_gemv_m1_n17408_k5120_b70_v2). No atomics, single barrier-guarded
// SLM K-split reduction: must be bit-exact across runs. Covers the production
// shape, all four ncols bands, and partial-last-group / nrows<ROWS tails. An
// unrelated baseline launch is interleaved between runs to perturb EU state.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let shapes: &[(&str, usize, usize)] = &[
        ("prod_ffn_gate_up", 17408, 5120),
        ("prod_ffn_down", 5120, 17408),
        ("band_512_4", 512, 8192),
        ("band_512_1", 514, 1536),
        ("band_256_1", 514, 768),
        ("tail_partial", 6, 5120),
        ("tail_tiny", 2, 5120),
    ];

    for &(name, nrows, ncols) in shapes {
        assert_eq!(ncols % Q4K_QK_K, 0, "ncols must be a multiple of QK_K=256");
        let plane = nrows * (ncols / Q4K_QK_K);
        let mut rng = Q4kR2rRng(0xB70B_7A11 ^ (nrows as u64) ^ ((ncols as u64) << 20));

        let mut d = vec![0u16; plane];
        let mut dmin = vec![0u16; plane];
        for i in 0..plane {
            d[i] = half::f16::from_f32(0.001 + 0.002 * rng.unit()).to_bits();
            dmin[i] = half::f16::from_f32(0.0005 + 0.001 * rng.unit()).to_bits();
        }
        let mut scales = vec![0u8; plane * 12];
        for b in &mut scales { *b = rng.byte(); }
        let mut qs = vec![0u8; plane * 128];
        for b in &mut qs { *b = rng.byte(); }
        let input: Vec<u16> = (0..ncols)
            .map(|_| half::bf16::from_f32(2.0 * rng.unit() - 1.0).to_bits())
            .collect();

        let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
        let d_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
        let d_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
        let d_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
        d_d.copy_from_host(&d).expect("h2d d");
        d_dmin.copy_from_host(&dmin).expect("h2d dmin");
        d_sc.copy_from_host(&scales).expect("h2d scales");
        d_qs.copy_from_host(&qs).expect("h2d qs");
        let d_in = gpu.alloc::<u16>(ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");

        // Output allocated ONCE, NOT zeroed between runs (residue preservation).
        let d_out = gpu.alloc::<f32>(nrows).expect("alloc out");
        let d_interleave = gpu.alloc::<f32>(nrows).expect("alloc interleave out");

        println!("  q4k_bf16in_batched_meta {name} nrows={nrows} ncols={ncols}");

        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                    d_d.as_ptr() as *const u8, d_dmin.as_ptr() as *const u8,
                    d_sc.as_ptr(), d_qs.as_ptr(), d_in.as_ptr(),
                    d_interleave.as_mut_ptr(), nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "[{name}] interleave baseline rc={rc}");
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta(
                    d_d.as_ptr() as *const u8, d_dmin.as_ptr() as *const u8,
                    d_sc.as_ptr(), d_qs.as_ptr(), d_in.as_ptr(),
                    d_out.as_mut_ptr(), nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "[{name}] batched_meta rc={rc}");

            let mut h_out = vec![0f32; nrows];
            d_out.copy_to_host(&mut h_out).expect("d2h output");
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });

        println!("  q4k_bf16in_batched_meta {name}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_dequant_matvec_q4_k_soa_bf16{in,io}_m — dense Q4_K multi-M SOA
// GEMV (spec-decode verify / chunked prefill), chunk-pair activation issue
// (WP-P11). No atomics; race surface = the barrier-guarded per-(row, m)
// K_SPLIT SLM reduction; OOB surface = the clamped inert m rows of an M_SUB
// slot (m < M_SUB, and the n_subs > 1 grid split at m=9/15) and the ragged
// last row-group. Covers the DSpark K=5 verify (m=6) production shapes and
// all four ncols bands, with the seq=1 kernel interleaved between runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_dequant_matvec_q4_k_soa_bf16in_m_dense() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let shapes: &[(&str, usize, usize)] = &[
        ("prod_attn_qkv", 8192, 2048),
        ("prod_attn_gate", 4096, 2048),
        ("prod_ssm_out", 2048, 4096),
        ("band_512_2_ragged", 515, 5120),
        ("band_512_1", 514, 1536),
        ("band_256_1", 514, 768),
    ];
    let ms: [usize; 5] = [2, 5, 6, 9, 15];

    for &(name, nrows, ncols) in shapes {
        let plane = nrows * (ncols / Q4K_QK_K);
        let mut rng = Q4kR2rRng(0xD5E1_1E57 ^ (nrows as u64) ^ ((ncols as u64) << 20));
        let mut d = vec![0u16; plane];
        let mut dmin = vec![0u16; plane];
        for i in 0..plane {
            d[i] = half::f16::from_f32(0.001 + 0.002 * rng.unit()).to_bits();
            dmin[i] = half::f16::from_f32(0.0005 + 0.001 * rng.unit()).to_bits();
        }
        let mut scales = vec![0u8; plane * 12];
        for b in &mut scales { *b = rng.byte(); }
        let mut qs = vec![0u8; plane * 128];
        for b in &mut qs { *b = rng.byte(); }
        let max_m = *ms.iter().max().unwrap();
        let input: Vec<u16> = (0..max_m * ncols)
            .map(|_| half::bf16::from_f32(2.0 * rng.unit() - 1.0).to_bits())
            .collect();

        let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
        let d_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
        let d_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
        let d_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
        d_d.copy_from_host(&d).expect("h2d d");
        d_dmin.copy_from_host(&dmin).expect("h2d dmin");
        d_sc.copy_from_host(&scales).expect("h2d scales");
        d_qs.copy_from_host(&qs).expect("h2d qs");
        let d_in = gpu.alloc::<u16>(max_m * ncols).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        // Outputs allocated ONCE, NOT zeroed between runs (residue preservation).
        let d_out = gpu.alloc::<f32>(max_m * nrows).expect("alloc out");
        let d_out16 = gpu.alloc::<u16>(max_m * nrows).expect("alloc out16");
        let d_interleave = gpu.alloc::<f32>(nrows).expect("alloc interleave out");

        for &m in &ms {
            println!("  q4k_bf16in_m {name} nrows={nrows} ncols={ncols} m={m}");
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                        d_d.as_ptr() as *const u8, d_dmin.as_ptr() as *const u8,
                        d_sc.as_ptr(), d_qs.as_ptr(), d_in.as_ptr(),
                        d_interleave.as_mut_ptr(), nrows as i32, ncols as i32)
                };
                assert_eq!(rc, 0, "[{name}] interleave baseline rc={rc}");
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                        d_d.as_ptr() as *const u8, d_dmin.as_ptr() as *const u8,
                        d_sc.as_ptr(), d_qs.as_ptr(), d_in.as_ptr(),
                        d_out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
                };
                assert_eq!(rc, 0, "[{name}] bf16in_m rc={rc} m={m}");
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(
                        d_d.as_ptr() as *const u8, d_dmin.as_ptr() as *const u8,
                        d_sc.as_ptr(), d_qs.as_ptr(), d_in.as_ptr(),
                        d_out16.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
                };
                assert_eq!(rc, 0, "[{name}] bf16io_m rc={rc} m={m}");
                let mut h_out = vec![0f32; m * nrows];
                d_out.copy_to_host(&mut h_out).expect("d2h output");
                let mut h16 = vec![0u16; max_m * nrows];
                d_out16.copy_to_host(&mut h16).expect("d2h output16");
                let mut bytes: Vec<u8> = h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
                bytes.extend(h16[..m * nrows].iter().flat_map(|v| v.to_le_bytes()));
                bytes
            });
        }
        println!("  q4k_bf16in_m {name}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_dequant_matvec_q4_k_soa_bf16{{in,io}}_m R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_markov_pruned_argmax (WP-P16b) — race surface: K1/K3 SLM merges and
// the K2 top-20/threshold broadcast; OOB surface: the vocab tail (vocab not a
// multiple of 32/128/1024). Output = out_id + scratch header (L, ||h||, eps,
// dense, |C|) for a random row, a mass-tie row (base = C - bias) and the
// forced-dense path, with an unrelated matvec interleaved before each launch.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_markov_pruned_argmax_ties_tail() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const RANK: usize = 256;
    let vocab: usize = 65536 + 77;
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut unit = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let bf = |x: f32| (x.to_bits() >> 16) as u16;
    let mut w2 = vec![0u16; vocab * RANK];
    let mut bound = vec![0f32; vocab];
    for v in 0..vocab {
        let sc = 0.01 + 0.2 * unit().abs();
        let mut ss = 0f64;
        for j in 0..RANK {
            let b = bf(unit() * sc);
            let x = f32::from_bits((b as u32) << 16) as f64;
            ss += x * x;
            w2[v * RANK + j] = b;
        }
        bound[v] = ss.sqrt() as f32;
    }
    let h: Vec<u16> = (0..RANK).map(|_| bf(unit())).collect();
    let base_rand: Vec<f32> = (0..vocab).map(|_| unit() * 6.0).collect();

    let d_w2 = gpu.alloc::<u16>(w2.len()).expect("alloc w2");
    let d_bound = gpu.alloc::<f32>(vocab).expect("alloc bound");
    let d_h = gpu.alloc::<u16>(RANK).expect("alloc h");
    let d_bias = gpu.alloc::<f32>(vocab).expect("alloc bias");
    d_w2.copy_from_host(&w2).expect("h2d w2");
    d_bound.copy_from_host(&bound).expect("h2d bound");
    d_h.copy_from_host(&h).expect("h2d h");
    let rc = unsafe {
        elementwise::laiath_esimd_matvec_bf16(d_w2.as_ptr(), d_h.as_ptr(), d_bias.as_mut_ptr(), vocab as i32, RANK as i32)
    };
    assert_eq!(rc, 0);
    let mut bias = vec![0f32; vocab];
    d_bias.copy_to_host(&mut bias).expect("d2h bias");
    let base_ties: Vec<f32> = bias.iter().enumerate()
        .map(|(v, b)| if v % 3 == 0 { 4.0 - b } else { -50.0 }).collect();

    let d_rand = gpu.alloc::<f32>(vocab).expect("alloc base");
    let d_ties = gpu.alloc::<f32>(vocab).expect("alloc base");
    d_rand.copy_from_host(&base_rand).expect("h2d base");
    d_ties.copy_from_host(&base_ties).expect("h2d base");
    let sb = elementwise::laiath_markov_pruned_scratch_bytes(vocab as i32, 16384);
    // Output + scratch allocated ONCE, never zeroed (residue preservation).
    let d_out = gpu.alloc::<i32>(4).expect("alloc out");
    let d_scratch = gpu.alloc::<u8>(sb).expect("alloc scratch");
    let d_il = gpu.alloc::<f32>(1024).expect("alloc interleave");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let mut bytes = Vec::new();
        for (base, cap) in [(&d_rand, 16384), (&d_ties, 16384), (&d_ties, 0)] {
            unsafe {
                elementwise::laiath_esimd_matvec_bf16(
                    d_w2.as_ptr(), d_h.as_ptr(), d_il.as_mut_ptr(), 1024, RANK as i32);
                let rc = elementwise::laiath_markov_pruned_argmax(
                    base.as_ptr(), d_w2.as_ptr(), d_bound.as_ptr(), d_h.as_ptr(),
                    vocab as i32, RANK as i32, 0, cap, d_out.as_mut_ptr(), d_scratch.as_mut_ptr());
                assert_eq!(rc, 0, "laiath_markov_pruned_argmax rc={rc}");
            }
            let mut o = [0i32; 4];
            d_out.copy_to_host(&mut o).expect("d2h out");
            let mut hdr = vec![0u8; sb];
            d_scratch.copy_to_host(&mut hdr).expect("d2h scratch");
            bytes.extend_from_slice(&o[0].to_le_bytes());
            bytes.extend_from_slice(&hdr[..20]);
        }
        bytes
    });
    println!("*** PASS (laiath_markov_pruned_argmax R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_gated_delta_net_bf16_verify_f32state_io (WP-P5a) — no-snapshot
// mode (state_per_tok = null) out of place (state_in != state_out) and the
// in-place partial-accept replay (n_tokens = c+1, state_in == state_out).
// Production shape: 32 heads x 128x128 f32 state, M=6. Outputs (state_out,
// dst) allocated once and never zeroed (residue preservation); an unrelated
// legacy snapshot-on launch at M=3 is interleaved before each target launch.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gdn_verify_f32state_io_nosnap_and_replay() {
    use laiath_kernels::gated_delta_net as gdn;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const NH: usize = 32;
    const NQK: usize = 16;
    const S: usize = 128;
    const M: usize = 6;
    const C: usize = 2; // replay n_tokens = C+1
    let scale = 1.0 / (S as f32).sqrt();
    let state_sz = NH * S * S;
    let bf = |x: f32| ((x.to_bits().wrapping_add(0x7FFF + ((x.to_bits() >> 16) & 1))) >> 16) as u16;

    let q: Vec<u16> = (0..M * NH * S).map(|i| bf(((i as f32) * 0.0101).sin() * 0.1)).collect();
    let k: Vec<u16> = (0..M * NH * S).map(|i| bf(((i as f32) * 0.0131).cos() * 0.1)).collect();
    let v: Vec<u16> = (0..M * NH * S).map(|i| bf(((i as f32) * 0.0071).sin())).collect();
    let g: Vec<u16> = (0..M * NH).map(|i| bf(-0.1 - i as f32 * 0.0007)).collect();
    let beta: Vec<u16> = (0..M * NH).map(|i| bf(0.5 + i as f32 * 0.0011)).collect();
    let init: Vec<f32> = (0..state_sz).map(|i| ((i as f32) * 0.001).sin() * 0.01).collect();

    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    let d_k = gpu.alloc::<u16>(k.len()).expect("alloc k");
    let d_v = gpu.alloc::<u16>(v.len()).expect("alloc v");
    let d_g = gpu.alloc::<u16>(g.len()).expect("alloc g");
    let d_b = gpu.alloc::<u16>(beta.len()).expect("alloc beta");
    d_q.copy_from_host(&q).unwrap();
    d_k.copy_from_host(&k).unwrap();
    d_v.copy_from_host(&v).unwrap();
    d_g.copy_from_host(&g).unwrap();
    d_b.copy_from_host(&beta).unwrap();
    let d_in = gpu.alloc::<f32>(state_sz).expect("alloc state_in");
    d_in.copy_from_host(&init).unwrap();
    let d_out = gpu.alloc::<f32>(state_sz).expect("alloc state_out");
    let d_dst = gpu.alloc::<u16>(M * NH * S).expect("alloc dst");
    let d_rs = gpu.alloc::<f32>(state_sz).expect("alloc replay state");
    let d_rdst = gpu.alloc::<u16>(M * NH * S).expect("alloc replay dst");
    // Interleave buffers (legacy snapshot-on, M=3).
    let d_il_s = gpu.alloc::<f32>(state_sz).expect("alloc il state");
    let d_il_p = gpu.alloc::<f32>(3 * state_sz).expect("alloc il pertok");
    let d_il_d = gpu.alloc::<u16>(3 * NH * S).expect("alloc il dst");

    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        d_rs.copy_from_host(&init).unwrap();
        unsafe {
            gdn::laiath_esimd_gated_delta_net_bf16_verify_f32state(
                d_k.as_ptr(), d_q.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_b.as_ptr(),
                d_il_s.as_mut_ptr(), d_il_p.as_mut_ptr(), d_il_d.as_mut_ptr(),
                3, NH as i32, NQK as i32, S as i32, S as i32, scale);
            let rc = gdn::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_b.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(), std::ptr::null_mut(), d_dst.as_mut_ptr(),
                M as i32, NH as i32, NQK as i32, S as i32, S as i32, scale);
            assert_eq!(rc, 0, "verify_f32state_io no-snap rc={rc}");
            let rc = gdn::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_b.as_ptr(),
                d_rs.as_ptr(), d_rs.as_mut_ptr(), std::ptr::null_mut(), d_rdst.as_mut_ptr(),
                (C + 1) as i32, NH as i32, NQK as i32, S as i32, S as i32, scale);
            assert_eq!(rc, 0, "verify_f32state_io replay rc={rc}");
        }
        let mut s_out = vec![0f32; state_sz];
        let mut s_rs = vec![0f32; state_sz];
        let mut h_dst = vec![0u16; M * NH * S];
        let mut h_rdst = vec![0u16; M * NH * S];
        d_out.copy_to_host(&mut s_out).unwrap();
        d_rs.copy_to_host(&mut s_rs).unwrap();
        d_dst.copy_to_host(&mut h_dst).unwrap();
        d_rdst.copy_to_host(&mut h_rdst).unwrap();
        let mut bytes = Vec::with_capacity((2 * state_sz) * 4 + (C + 1 + M) * NH * S * 2);
        bytes.extend(s_out.iter().flat_map(|x| x.to_bits().to_le_bytes()));
        bytes.extend(s_rs.iter().flat_map(|x| x.to_bits().to_le_bytes()));
        bytes.extend(h_dst.iter().flat_map(|x| x.to_le_bytes()));
        // Replay dst rows beyond C are never written; hash only rows 0..=C.
        bytes.extend(h_rdst[..(C + 1) * NH * S].iter().flat_map(|x| x.to_le_bytes()));
        bytes
    });
    println!("*** PASS (laiath_esimd_gated_delta_net_bf16_verify_f32state_io R2R) ***");
}

// ---------------------------------------------------------------------------
// DSpark GQA-NATIVE split-KV non-causal flash attention
// (`laiath_esimd_gqa_nc_native`, sycl/sdp_gqa_noncausal_native_lgrf.cpp).
//
// DPAS + doubleGRF + SLM publish ring + persistent file-static scratch (phase-1
// partials, phase-2 fixed-order merge). Production layout: n_kv=2, n_q=8,
// head_dim=256, K/V head h at `+ h*kv_head_stride` (9703424 = 37904 rows), the
// window base pointer offset by `ws` rows. Cases cover seq_k % 16 != 0 tails,
// tiny seq_k (1, 30), the window ending EXACTLY at the allocation end on kv
// head 1, seq_q 15/16 (rows 60/64 -> SLM path) and 8/1 (rows 32/4 -> non-SLM
// path). Between runs a different-shape call dirties the shared scratch so a
// stale-partial read would diverge.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_gqa_nc_native_dspark_shapes() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const HD: usize = 256;
    const N_KV: usize = 2;
    const N_Q: usize = 8;
    const ROWS: usize = 37904;
    const KVS: usize = ROWS * HD; // 9703424
    const MAX_SEQ_Q: usize = 16;

    let kv_n = N_KV * KVS;
    let k_host: Vec<u16> = gqa6_r2r_bf16_pattern(kv_n, 0.000_091, 0.0);
    let v_host: Vec<u16> = gqa6_r2r_bf16_pattern(kv_n, 0.000_067, 1.0);
    let q_n = N_Q * MAX_SEQ_Q * HD;
    let q_host: Vec<u16> = gqa6_r2r_bf16_pattern(q_n, 0.000_137, 0.5);
    let d_k = gpu.alloc::<u16>(kv_n).expect("alloc k"); // exact size: no slack past head 1
    let d_v = gpu.alloc::<u16>(kv_n).expect("alloc v");
    let d_q = gpu.alloc::<u16>(q_n).expect("alloc q");
    d_k.copy_from_host(&k_host).expect("h2d k");
    d_v.copy_from_host(&v_host).expect("h2d v");
    d_q.copy_from_host(&q_host).expect("h2d q");
    // Allocated ONCE, deliberately NOT zeroed between runs.
    let d_out = gpu.alloc::<f32>(q_n).expect("alloc out");
    let d_perturb = gpu.alloc::<f32>(q_n).expect("alloc perturb");
    let scale = 1.0f32 / (HD as f32).sqrt();

    // (seq_q, seq_k, window start row ws)
    let cases: [(usize, usize, usize); 9] = [
        (15, 20622, ROWS - 20622), // prod 16k-class window, ends at allocation end
        (15, 20622, 1234),
        (15, 30, ROWS - 30),
        (15, 1000, 5),
        (15, 4097, ROWS - 4097),   // odd tail
        (15, 1, ROWS - 1),
        (16, 4097, ROWS - 4097),   // rows = 64
        (8, 4097, 77),             // rows = 32 -> non-SLM path
        (1, 30, 0),                // rows = 4  -> non-SLM path, 1 thread
    ];
    for &(seq_q, seq_k, ws) in cases.iter() {
        assert!(ws + seq_k <= ROWS);
        let off = ws * HD;
        let n_out = N_Q * seq_q * HD;
        let mut first: Option<u64> = None;
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_gqa_nc_native(
                    d_q.as_ptr(), d_k.as_ptr().add(off), d_v.as_ptr().add(off), d_out.as_mut_ptr(),
                    seq_q as i32, seq_k as i32, N_Q as i32, N_KV as i32, HD as i32,
                    scale, KVS as i64,
                )
            };
            assert_eq!(rc, 0, "gqa_nc_native rc={rc} seq_q={seq_q} seq_k={seq_k}");
            gpu.sync();
            let mut h = vec![0f32; n_out];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|x| x.is_finite()), "non-finite output seq_q={seq_q} seq_k={seq_k}");
            // Dirty the shared phase-1 scratch with a different shape before the next run.
            let rc = unsafe {
                attention::laiath_esimd_gqa_nc_native(
                    d_q.as_ptr(), d_v.as_ptr(), d_k.as_ptr(), d_perturb.as_mut_ptr(),
                    16, 777, N_Q as i32, N_KV as i32, HD as i32, scale * 3.0, KVS as i64,
                )
            };
            assert_eq!(rc, 0, "perturb rc={rc}");
            let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            if first.is_none() {
                let mut fnv = 0xcbf29ce484222325u64;
                for b in &bytes { fnv = (fnv ^ *b as u64).wrapping_mul(0x100000001b3); }
                first = Some(fnv);
            }
            bytes
        });
        println!(
            "  gqa_nc_native seq_q={seq_q} seq_k={seq_k} ws={ws}: bit-exact x{R2R_RUNS} fnv1a={:016x}",
            first.unwrap()
        );
    }
    println!("*** PASS (laiath_esimd_gqa_nc_native DSpark shapes R2R, {R2R_RUNS} runs/case) ***");
}

// ---------------------------------------------------------------------------
// DropKV KD1 laiath_dropkv_score_paged_bf16 + KD2 laiath_kv_move_tokens_paged_bf16
// (task 10-20-dropkv-ar-27b). Race surface: none by design (no SLM, no
// barriers, no atomics; each output written by one thread) -- this pins it.
// Residue/OOB surface: the S1/S3 key-chunk tails (kv_len 4133 is not a
// multiple of 16/64), the partial last page, the padding lanes of the 64-row
// state (w=5 -> R=30 rows), the clamped tail-key loads, and the scratch
// partials (allocated once, never zeroed). KD2 re-uploads the pool each run
// (it is in place) and hashes both whole pools.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_dropkv_score_and_move_tails() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const NH: usize = 24;
    const NKV: usize = 4;
    const HD: usize = 256;
    const PAGE: usize = 64;
    let kv_len: usize = 4133;
    let n_blk = kv_len.div_ceil(PAGE);
    let n_pool = n_blk + 3;
    let mut s: u64 = 0x0dd0_c0de_1639_0001;
    let mut unit = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let bf = |x: f32| (x.to_bits() >> 16) as u16;
    let bt: Vec<i32> = (0..n_blk as i32).map(|i| (i * 7 + 3) % n_pool as i32).collect();
    let n = n_pool * PAGE * NKV * HD;
    let k: Vec<u16> = (0..n).map(|_| bf(unit() * 2.0)).collect();
    let v: Vec<u16> = (0..n).map(|_| bf(unit() * 2.0)).collect();
    let q: Vec<f32> = (0..8 * NH * HD).map(|_| unit() * 2.0).collect();
    let a: Vec<f32> = (0..8 * NH * HD).map(|_| unit() * 0.5).collect();

    let d_k = gpu.alloc::<u16>(n).expect("alloc k");
    let d_v = gpu.alloc::<u16>(n).expect("alloc v");
    let d_bt = gpu.alloc::<i32>(n_blk).expect("alloc bt");
    let d_q = gpu.alloc::<f32>(q.len()).expect("alloc q");
    let d_a = gpu.alloc::<f32>(a.len()).expect("alloc a");
    d_k.copy_from_host(&k).expect("h2d k");
    d_v.copy_from_host(&v).expect("h2d v");
    d_bt.copy_from_host(&bt).expect("h2d bt");
    d_q.copy_from_host(&q).expect("h2d q");
    d_a.copy_from_host(&a).expect("h2d a");
    // Outputs + scratch allocated ONCE, never zeroed (residue preservation).
    let sb = elementwise::laiath_dropkv_score_scratch_bytes(kv_len as i32, NKV as i32);
    let d_scr = gpu.alloc::<f32>(sb / 4).expect("alloc scratch");
    let d_sc = gpu.alloc::<f32>(NKV * kv_len).expect("alloc scores");
    let d_il_in = gpu.alloc::<f32>(64).expect("alloc il");
    let d_il_out = gpu.alloc::<f32>(64).expect("alloc il");
    d_il_in.copy_from_host(&(0..64).map(|i| i as f32).collect::<Vec<_>>()).expect("h2d il");

    for &w in &[8usize, 5] {
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                elementwise::laiath_matvec_f32(d_il_in.as_ptr(), d_il_in.as_ptr(), d_il_out.as_mut_ptr(), 1, 64);
                let rc = elementwise::laiath_dropkv_score_paged_bf16(
                    d_q.as_ptr(), d_a.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(),
                    PAGE as i32, n_pool as i32, kv_len as i32, w as i32, NH as i32, NKV as i32,
                    HD as i32, 1.0 / 16.0, d_sc.as_mut_ptr(), d_scr.as_mut_ptr());
                assert_eq!(rc, 0, "laiath_dropkv_score_paged_bf16 rc={rc}");
            }
            let mut h = vec![0f32; NKV * kv_len];
            d_sc.copy_to_host(&mut h).expect("d2h scores");
            h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
        });
        println!("  dropkv_score kv_len={kv_len} w={w}: PASS (bit-exact x{R2R_RUNS})");
    }

    // KD2: per-head move sets, src in [new_len, kv_len), dst in [8, new_len).
    let new_len = 1500usize;
    let mut moves: Vec<i32> = Vec::new();
    for g in 0..NKV {
        for i in 0..(300 + 17 * g) {
            moves.extend_from_slice(&[g as i32, (new_len + i * 2 + g) as i32, (8 + i * 4 + g) as i32]);
        }
    }
    let d_m = gpu.alloc::<i32>(moves.len()).expect("alloc moves");
    d_m.copy_from_host(&moves).expect("h2d moves");
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        d_k.copy_from_host(&k).expect("h2d k");
        d_v.copy_from_host(&v).expect("h2d v");
        unsafe {
            elementwise::laiath_matvec_f32(d_il_in.as_ptr(), d_il_in.as_ptr(), d_il_out.as_mut_ptr(), 1, 64);
            let rc = elementwise::laiath_kv_move_tokens_paged_bf16(
                d_k.as_mut_ptr(), d_v.as_mut_ptr(), d_bt.as_ptr(), PAGE as i32, n_pool as i32,
                d_m.as_ptr(), (moves.len() / 3) as i32, NKV as i32, HD as i32);
            assert_eq!(rc, 0, "laiath_kv_move_tokens_paged_bf16 rc={rc}");
        }
        let mut hk = vec![0u16; n];
        let mut hv = vec![0u16; n];
        d_k.copy_to_host(&mut hk).expect("d2h k");
        d_v.copy_to_host(&mut hv).expect("d2h v");
        // Hash on host (two ~37 MB pools): FNV-1a over u16 words keeps the
        // compared Vec small.
        let mut fnv = 0xcbf29ce484222325u64;
        for x in hk.iter().chain(hv.iter()) {
            fnv = (fnv ^ *x as u64).wrapping_mul(0x100000001b3);
        }
        fnv.to_le_bytes().to_vec()
    });
    println!("  kv_move_tokens n_moves={}: PASS (bit-exact x{R2R_RUNS})", moves.len() / 3);
    println!("*** PASS (laiath_dropkv_score_paged_bf16 + laiath_kv_move_tokens_paged_bf16 R2R) ***");
}

// ---------------------------------------------------------------------------
// static dequant_q4k_to_bf16 (prefill_gemm_quant.cpp, one super-block per
// work-item, range = N * K/QK_K) — reached through its exported callers
// laiath_onednn_prefill_dense_q4_k (f32 out) and ..._q4_k_bf16out. The bf16
// weight lives only in the internal pgq scratch, so the input is the M=K bf16
// IDENTITY: out[m][n] = 1.0 * W[n][m] + exact zeros, i.e. the dequantized
// weight read back exactly through the GEMM. Race surface: none (one writer
// per super-block, no SLM). An even super-block total and odd totals, bit-exact
// across runs, plus a host scalar fp32 reference (fp32 affine, RNE to bf16; the
// fused and unfused mul/sub roundings are both accepted). The odd totals are
// kept as shape-generic coverage; they only exercised a tail branch in a
// removed two-super-blocks-per-item rewrite.
// ---------------------------------------------------------------------------

fn q4k_dense_dequant_ref(d: &[u16], dmin: &[u16], scales: &[u8], qs: &[u8], nblocks: usize)
    -> (Vec<u16>, Vec<u16>) {
    let mut unfused = vec![0u16; nblocks * Q4K_QK_K];
    let mut fused = vec![0u16; nblocks * Q4K_QK_K];
    for g in 0..nblocks {
        let df = half::f16::from_bits(d[g]).to_f32();
        let dmf = half::f16::from_bits(dmin[g]).to_f32();
        let s = &scales[g * 12..g * 12 + 12];
        let mut dsc = [0f32; 8];
        let mut dmn = [0f32; 8];
        for j in 0..8 {
            let (sc, mn) = if j < 4 {
                (s[j] & 0x3F, s[j + 4] & 0x3F)
            } else {
                ((s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
            };
            dsc[j] = df * sc as f32;
            dmn[j] = dmf * mn as f32;
        }
        for c in 0..4 {
            for i in 0..32 {
                let byte = qs[g * 128 + c * 32 + i];
                for (half_idx, q) in [(2 * c, byte & 0x0F), (2 * c + 1, byte >> 4)] {
                    let idx = g * Q4K_QK_K + half_idx * 32 + i;
                    let qf = q as f32;
                    unfused[idx] = half::bf16::from_f32(qf * dsc[half_idx] - dmn[half_idx]).to_bits();
                    fused[idx] = half::bf16::from_f32(qf.mul_add(dsc[half_idx], -dmn[half_idx])).to_bits();
                }
            }
        }
    }
    (unfused, fused)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_onednn_prefill_dense_q4_k_dequant_bf16_even_odd_total() {
    use laiath_kernels::onednn;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // (name, N, K); total super-blocks = N * K/256.
    let shapes: &[(&str, usize, usize)] = &[
        ("n2048_k5120_even", 2048, 5120),  // total 40960 (even), production K
        ("n4097_k1280_odd", 4097, 1280),   // total 20485 (odd) -> tail item
        ("n33_k768_odd", 33, 768),         // total 99 (odd), < one WG of items
        ("n17_k256_odd", 17, 256),         // total 17 (odd), one block per row
    ];

    let interleave_in: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let d_il_in = gpu.alloc::<f32>(64).expect("alloc interleave in");
    let d_il_out = gpu.alloc::<f32>(64).expect("alloc interleave out");
    d_il_in.copy_from_host(&interleave_in).expect("h2d interleave");

    for &(name, n, k) in shapes {
        let total = n * (k / Q4K_QK_K);
        let m = k; // identity input
        let (d, dmin, scales, qs) =
            q4k_down_fixture(n, k, 0x0D0E_4B16 ^ (n as u64) ^ ((k as u64) << 24));
        let (ref_unfused, ref_fused) = q4k_dense_dequant_ref(&d, &dmin, &scales, &qs, total);

        let mut ident = vec![0u16; m * k];
        for i in 0..m { ident[i * k + i] = half::bf16::from_f32(1.0).to_bits(); }

        let d_d = gpu.alloc::<u16>(total).expect("alloc d");
        let d_dmin = gpu.alloc::<u16>(total).expect("alloc dmin");
        let d_sc = gpu.alloc::<u8>(total * 12).expect("alloc scales");
        let d_qs = gpu.alloc::<u8>(total * 128).expect("alloc qs");
        let d_in = gpu.alloc::<u16>(m * k).expect("alloc input");
        d_d.copy_from_host(&d).expect("h2d d");
        d_dmin.copy_from_host(&dmin).expect("h2d dmin");
        d_sc.copy_from_host(&scales).expect("h2d scales");
        d_qs.copy_from_host(&qs).expect("h2d qs");
        d_in.copy_from_host(&ident).expect("h2d input");
        // Outputs allocated ONCE, NOT zeroed between runs (residue preservation).
        let d_out = gpu.alloc::<f32>(m * n).expect("alloc out f32");
        let d_out16 = gpu.alloc::<u16>(m * n).expect("alloc out bf16");

        println!("  q4k_dense_dequant {name} N={n} K={k} total_sb={total} (odd={})", total % 2 == 1);
        let mut last_f32: Vec<f32> = Vec::new();
        let mut last_bf16: Vec<u16> = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                let rc = elementwise::laiath_matvec_f32(
                    d_il_in.as_ptr(), d_il_in.as_ptr(), d_il_out.as_mut_ptr(), 1, 64);
                assert_eq!(rc, 0, "interleave rc={rc}");
                let rc = onednn::laiath_onednn_prefill_dense_q4_k(
                    d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(), m as i32, n as i32, k as i32);
                assert_eq!(rc, 0, "[{name}] prefill_dense_q4_k rc={rc}");
                let rc = onednn::laiath_onednn_prefill_dense_q4_k_bf16out(
                    d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                    d_in.as_ptr(), d_out16.as_mut_ptr(), m as i32, n as i32, k as i32);
                assert_eq!(rc, 0, "[{name}] prefill_dense_q4_k_bf16out rc={rc}");
            }
            let mut h = vec![0f32; m * n];
            d_out.copy_to_host(&mut h).expect("d2h out");
            let mut h16 = vec![0u16; m * n];
            d_out16.copy_to_host(&mut h16).expect("d2h out16");
            let mut bytes: Vec<u8> = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            bytes.extend(h16.iter().flat_map(|v| v.to_le_bytes()));
            last_f32 = h;
            last_bf16 = h16;
            bytes
        });

        // Host scalar reference: out[mi][ni] == W[ni][mi].
        let mut bad = 0usize;
        let mut first_bad: Option<String> = None;
        for ni in 0..n {
            for mi in 0..m {
                let o = last_f32[mi * n + ni];
                let ob = last_bf16[mi * n + ni];
                let w_idx = ni * k + mi;
                let (ru, rf) = (ref_unfused[w_idx], ref_fused[w_idx]);
                let as_bf16 = (o.to_bits() >> 16) as u16;
                let exact_bf16 = (o.to_bits() & 0xFFFF) == 0;
                let v = |b: u16| half::bf16::from_bits(b).to_f32();
                let ok = exact_bf16
                    && (o == v(ru) || o == v(rf))
                    && v(ob) == o;
                if !ok {
                    bad += 1;
                    if first_bad.is_none() {
                        first_bad = Some(format!(
                            "n={ni} k={mi}: f32out=0x{:08x} bf16out=0x{ob:04x} ref_unfused=0x{ru:04x} ref_fused=0x{rf:04x} (as_bf16=0x{as_bf16:04x})",
                            o.to_bits()));
                    }
                }
            }
        }
        assert_eq!(bad, 0, "[{name}] {bad}/{} elements differ from host scalar ref; first: {:?}",
            n * k, first_bad);
        println!("  q4k_dense_dequant {name}: PASS (bit-exact across {R2R_RUNS} runs; {} elems == host scalar ref)", n * k);
    }
    println!("*** PASS (dequant_q4k_to_bf16 via laiath_onednn_prefill_dense_q4_k{{,_bf16out}} R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_gqa_attention_noncausal_ct — DSpine block-causal draft attention
// (task 11-09-dspine-qwen38-27b-s2 KA). Draft dims: 32 q heads (K/V
// pre-expanded), head_dim 128, block 16, ctx 9000 (past the 8192 window, the
// longest K/V the host can pass). Both tails: causal_tail = 16 (block-causal)
// and 0 (the DFlash2 sentinel). Correctness vs an f64 masked reference is
// `dspine_attn_block_causal_parity` (laiath-core); this checks bit-exactness
// across repeated identical launches. Output buffer allocated once, never
// zeroed, so stale residue would surface as a diff.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gqa_attention_noncausal_ct_dspine_block16_ctx9000() {
    use laiath_kernels::attention;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const NH: usize = 32;
    const NKV: usize = 8;
    const HD: usize = 128;
    const T: usize = 16;
    const CTX: usize = 9000;
    const SEQ_K: usize = CTX + T;

    let nq = NH * T * HD;
    let nkv = NH * SEQ_K * HD;
    let q: Vec<u16> = (0..nq).map(|i| ((i as f32 * 0.000_137).sin().to_bits() >> 16) as u16).collect();
    let k: Vec<u16> = (0..nkv).map(|i| ((i as f32 * 0.000_073).cos().to_bits() >> 16) as u16).collect();
    let v: Vec<u16> = (0..nkv).map(|i| ((i as f32 * 0.000_211).sin().to_bits() >> 16) as u16).collect();

    let d_q = gpu.alloc::<u16>(nq).expect("alloc q");
    let d_k = gpu.alloc::<u16>(nkv).expect("alloc k");
    let d_v = gpu.alloc::<u16>(nkv).expect("alloc v");
    let d_dst = gpu.alloc::<f32>(nq).expect("alloc dst");
    d_q.copy_from_host(&q).expect("h2d q");
    d_k.copy_from_host(&k).expect("h2d k");
    d_v.copy_from_host(&v).expect("h2d v");
    let scale = 1.0 / (HD as f32).sqrt();

    for tail in [T as i32, 0] {
        println!("  gqa_attention_noncausal_ct seq_q={T} seq_k={SEQ_K} heads={NH}/{NKV} hd={HD} causal_tail={tail}");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_gqa_attention_noncausal_ct(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_dst.as_mut_ptr(),
                    T as i32, SEQ_K as i32, NH as i32, NKV as i32, HD as i32, scale, tail,
                )
            };
            assert_eq!(rc, 0, "laiath_gqa_attention_noncausal_ct returned rc={rc}");
            let mut h_out = vec![0f32; nq];
            d_dst.copy_to_host(&mut h_out).expect("d2h dst");
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  causal_tail={tail}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_gqa_attention_noncausal_ct R2R) ***");
}

// ---------------------------------------------------------------------------
// DSpine KB (sycl/dspine_bridge.cpp; task 11-09-dspine-qwen38-27b-s2): bridge
// write, TG/TSV build (3 chunks, the last partial) and the refinement scorer,
// synthetic but well-formed inputs (BF16 weights, Q6_K SOA head, Q4_K AOS
// codebook). Correctness vs C-REF is the laiath-core V20 binary; this checks
// bit-exactness across repeated identical launches. Outputs are never zeroed
// between runs, so stale residue would surface as a diff.
// ---------------------------------------------------------------------------

mod dspine_r2r {
    pub const H: usize = 5120;
    pub const C: usize = 1024;
    pub const R: usize = 512;
    pub const T: usize = 16;
    pub const VS: usize = 20_000;
    pub const CHUNK: usize = 8192;

    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Uniform in [-a, a).
        pub fn f(&mut self, a: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
        }
        pub fn bf16(&mut self, a: f32) -> u16 {
            (self.f(a).to_bits() >> 16) as u16
        }
    }
    /// fp16 bits of a small positive scale (2^-10 .. 2^-9 range).
    pub fn fp16_small(r: &mut Rng) -> u16 {
        0x1400 | (r.next() as u16 & 0x03FF)
    }
    pub fn bytes_f32(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    }
    pub fn bytes_u16(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_dspine_bridge_write() {
    use dspine_r2r::*;
    use laiath_kernels::dspine as kd;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng(0x00D5_917E);
    let read: Vec<u16> = (0..C * H).map(|_| rng.bf16(0.03)).collect();
    let write: Vec<u16> = (0..H * R).map(|_| rng.bf16(0.03)).collect();
    let packed: Vec<u16> = (0..3 * R * C).map(|_| rng.bf16(0.05)).collect();
    let gate_b: Vec<f32> = (0..R).map(|_| rng.f(0.5)).collect();
    let norm: Vec<f32> = (0..H).map(|_| 1.0 + rng.f(0.2)).collect();
    let cb: Vec<u16> = (0..64 * C).map(|_| rng.bf16(0.05)).collect();
    let x: Vec<f32> = (0..T * H).map(|_| rng.f(3.0)).collect();
    let up16 = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };
    let up32 = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };
    let (d_read, d_write, d_packed, d_cb) = (up16(&read), up16(&write), up16(&packed), up16(&cb));
    let (d_gb, d_norm, d_x) = (up32(&gate_b), up32(&norm), up32(&x));
    let d_anchor = gpu.alloc::<u16>(C).unwrap();
    let d_raw = gpu.alloc::<f32>(T * H).unwrap();
    let d_rms = gpu.alloc::<f32>(T).unwrap();
    let d_pk = gpu.alloc::<f32>(T * 3 * R).unwrap();
    let d_out = gpu.alloc::<f32>(T * H).unwrap();
    let d_nrm = gpu.alloc::<u16>(T * H).unwrap();
    let sb = kd::laiath_dspine_bridge_scratch_bytes(T as i32, H as i32, C as i32, R as i32);
    let d_s = gpu.alloc::<u8>(sb).unwrap();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            kd::laiath_dspine_codebook_rows_bf16(d_cb.as_ptr() as *const u8, kd::DSPINE_CODEBOOK_BF16, 5, 1, C as i32, 32.0, d_anchor.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        let rc = unsafe {
            kd::laiath_dspine_bridge_write(
                d_x.as_ptr(), d_read.as_ptr(), d_anchor.as_ptr(), d_packed.as_ptr(), d_gb.as_ptr(),
                d_write.as_ptr(), d_norm.as_ptr(), 1e-6, 1e-6, T as i32, H as i32, C as i32, R as i32,
                d_raw.as_mut_ptr(), d_rms.as_mut_ptr(), d_pk.as_mut_ptr(), d_out.as_mut_ptr(),
                d_nrm.as_mut_ptr(), d_s.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "laiath_dspine_bridge_write rc={rc}");
        gpu.sync();
        let mut o = Vec::new();
        let mut f = vec![0f32; T * H];
        d_raw.copy_to_host(&mut f).unwrap();
        o.extend(bytes_f32(&f));
        d_out.copy_to_host(&mut f).unwrap();
        o.extend(bytes_f32(&f));
        let mut r = vec![0f32; T];
        d_rms.copy_to_host(&mut r).unwrap();
        o.extend(bytes_f32(&r));
        let mut p = vec![0f32; T * 3 * R];
        d_pk.copy_to_host(&mut p).unwrap();
        o.extend(bytes_f32(&p));
        let mut n = vec![0u16; T * H];
        d_nrm.copy_to_host(&mut n).unwrap();
        o.extend(bytes_u16(&n));
        o
    });
    println!("*** PASS (laiath_dspine_bridge_write R2R, {R2R_RUNS} runs) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_dspine_build_tables_and_refine() {
    use dspine_r2r::*;
    use laiath_kernels::dspine as kd;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng(0x7AB1_E5ED);
    let bpr = H / 256;
    let nblk = VS * bpr;
    // Q6_K SOA head [VS, H].
    let ql: Vec<u8> = (0..nblk * 128).map(|_| rng.next() as u8).collect();
    let qh: Vec<u8> = (0..nblk * 64).map(|_| rng.next() as u8).collect();
    let sc: Vec<u8> = (0..nblk * 16).map(|_| ((rng.next() % 64) as i8 - 32) as u8).collect();
    let dd: Vec<u16> = (0..nblk).map(|_| fp16_small(&mut rng)).collect();
    // Q4_K AOS codebook [VS, C].
    let mut cb: Vec<u8> = Vec::with_capacity(VS * C / 256 * 144);
    for _ in 0..VS * C / 256 {
        cb.extend(fp16_small(&mut rng).to_le_bytes());
        cb.extend(fp16_small(&mut rng).to_le_bytes());
        cb.extend((0..140).map(|_| rng.next() as u8));
    }
    let norm: Vec<f32> = (0..H).map(|_| 1.0 + rng.f(0.2)).collect();
    let write: Vec<u16> = (0..H * R).map(|_| rng.bf16(0.03)).collect();
    let pv: Vec<u16> = (0..2 * R * C).map(|_| rng.bf16(0.05)).collect();
    let gate_b: Vec<f32> = (0..R).map(|_| rng.f(0.5)).collect();
    let raw: Vec<f32> = (0..T * H).map(|_| rng.f(2.0)).collect();
    let rms: Vec<f32> = (0..T).map(|_| 1.0 + rng.f(0.5)).collect();
    let packed: Vec<f32> = (0..T * 3 * R).map(|_| rng.f(1.0)).collect();
    let mut cand: Vec<i32> = Vec::with_capacity((T - 1) * 16);
    for _ in 0..T - 1 {
        let mut ids: Vec<i32> = Vec::new();
        while ids.len() < 16 {
            let id = (rng.next() % VS as u64) as i32;
            if !ids.contains(&id) { ids.push(id); }
        }
        ids.sort_unstable();
        cand.extend(ids);
    }
    macro_rules! up { ($t:ty, $v:expr) => {{ let d = gpu.alloc::<$t>($v.len()).unwrap(); d.copy_from_host(&$v).unwrap(); d }}; }
    let (d_ql, d_qh, d_sc, d_d, d_cb) = (up!(u8, ql), up!(u8, qh), up!(u8, sc), up!(u16, dd), up!(u8, cb));
    let (d_norm, d_write, d_pv, d_gb) = (up!(f32, norm), up!(u16, write), up!(u16, pv), up!(f32, gate_b));
    let (d_raw, d_rms, d_pk, d_cand) = (up!(f32, raw), up!(f32, rms), up!(f32, packed), up!(i32, cand));
    let d_tg = gpu.alloc::<u16>(VS * R).unwrap();
    let d_tsv = gpu.alloc::<u16>(VS * 2 * R).unwrap();
    let sb = kd::laiath_dspine_tables_scratch_bytes(CHUNK as i32, H as i32, C as i32, R as i32);
    let d_s = gpu.alloc::<u8>(sb).unwrap();
    let d_idx = gpu.alloc::<i32>((T - 1) * 16).unwrap();
    let d_score = gpu.alloc::<f32>((T - 1) * 256).unwrap();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            kd::laiath_dspine_build_tables(
                d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr() as *const i8, d_d.as_ptr(), d_norm.as_ptr(),
                d_write.as_ptr(), d_pv.as_ptr(), d_cb.as_ptr(), kd::DSPINE_CODEBOOK_Q4K,
                VS as i32, H as i32, C as i32, R as i32, CHUNK as i32,
                d_tg.as_mut_ptr(), d_tsv.as_mut_ptr(), d_s.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "laiath_dspine_build_tables rc={rc}");
        let rc = unsafe {
            kd::laiath_dspine_refine_idx(
                d_raw.as_ptr(), d_rms.as_ptr(), d_pk.as_ptr(), T as i32, d_cand.as_ptr(), 17,
                d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr() as *const i8, d_d.as_ptr(), d_norm.as_ptr(),
                d_tg.as_ptr(), d_tsv.as_ptr(), d_gb.as_ptr(), H as i32, R as i32, VS as i32,
                d_idx.as_mut_ptr(), d_score.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "laiath_dspine_refine_idx rc={rc}");
        gpu.sync();
        let mut o = Vec::new();
        let mut tg = vec![0u16; VS * R];
        d_tg.copy_to_host(&mut tg).unwrap();
        o.extend(bytes_u16(&tg));
        let mut tsv = vec![0u16; VS * 2 * R];
        d_tsv.copy_to_host(&mut tsv).unwrap();
        o.extend(bytes_u16(&tsv));
        let mut idx = vec![0i32; (T - 1) * 16];
        d_idx.copy_to_host(&mut idx).unwrap();
        o.extend(idx.iter().flat_map(|v| v.to_le_bytes()));
        let mut sc = vec![0f32; (T - 1) * 256];
        d_score.copy_to_host(&mut sc).unwrap();
        o.extend(bytes_f32(&sc));
        o
    });
    println!("*** PASS (laiath_dspine_build_tables + laiath_dspine_refine_idx R2R, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// DSpine S3 KE: N-session block-causal draft attention
// (`laiath_esimd_dspine_attn_nsess_lgrf`, sycl/sdp_gqa_noncausal_nsess_lgrf.cpp;
// task 11-09-dspine-qwen38-27b-s3-quality). DPAS + doubleGRF. Ragged windows
// (ctx rows 40 / 300 / 2100 / 8191, three not a multiple of 16) so every run
// exercises the partial-tile clamp + mask + pad-row zeroing, one rebased cache
// (cache_base 700 < win_start 809), and the causal block tile. Output buffer
// allocated once and never zeroed between runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_dspine_attn_nsess_block16_n4() {
    use laiath_kernels::attention;
    const NH: usize = 32;
    const NKV: usize = 8;
    const HD: usize = 128;
    const T: usize = 16;
    const SLACK: usize = 32;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (HD as f32).sqrt();
    // (ctx_len, win_start, cache_base)
    let sess: [(usize, usize, usize); 4] = [(40, 0, 0), (300, 0, 0), (2100, 0, 0), (9000, 809, 700)];
    let n = sess.len();
    let nt = n * T;

    let q = gqa6_r2r_bf16_pattern(NH * nt * HD, 0.000_137, 0.1);
    let kb = gqa6_r2r_bf16_pattern(NKV * nt * HD, 0.000_091, 0.7);
    let vb = gqa6_r2r_bf16_pattern(NKV * nt * HD, 0.000_067, 1.3);
    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    let d_kb = gpu.alloc::<u16>(kb.len()).expect("alloc k_blk");
    let d_vb = gpu.alloc::<u16>(vb.len()).expect("alloc v_blk");
    d_q.copy_from_host(&q).expect("h2d q");
    d_kb.copy_from_host(&kb).expect("h2d k_blk");
    d_vb.copy_from_host(&vb).expect("h2d v_blk");

    let mut caches = Vec::with_capacity(n);
    let mut params: Vec<i32> = Vec::with_capacity(4 * n);
    for (i, &(ctx, ws, cb)) in sess.iter().enumerate() {
        let cap = ctx - cb + SLACK;
        let k = gqa6_r2r_bf16_pattern(NKV * cap * HD, 0.000_053, i as f32);
        let v = gqa6_r2r_bf16_pattern(NKV * cap * HD, 0.000_041, i as f32 + 0.5);
        let d_k = gpu.alloc::<u16>(k.len()).expect("alloc k cache");
        let d_v = gpu.alloc::<u16>(v.len()).expect("alloc v cache");
        d_k.copy_from_host(&k).expect("h2d k cache");
        d_v.copy_from_host(&v).expect("h2d v cache");
        params.extend([ctx as i32, ws as i32, cb as i32, (cap * HD) as i32]);
        caches.push((d_k, d_v));
    }
    let kp: Vec<u64> = caches.iter().map(|c| c.0.as_ptr() as u64).collect();
    let vp: Vec<u64> = caches.iter().map(|c| c.1.as_ptr() as u64).collect();
    let d_kp = gpu.alloc::<u64>(n).expect("alloc k ptrs");
    let d_vp = gpu.alloc::<u64>(n).expect("alloc v ptrs");
    let d_par = gpu.alloc::<i32>(4 * n).expect("alloc params");
    d_kp.copy_from_host(&kp).expect("h2d k ptrs");
    d_vp.copy_from_host(&vp).expect("h2d v ptrs");
    d_par.copy_from_host(&params).expect("h2d params");
    let d_out = gpu.alloc::<f32>(NH * nt * HD).expect("alloc out");

    println!("  dspine_attn_nsess n={n} T={T} sessions={sess:?}");
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_dspine_attn_nsess_lgrf(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                n as i32, T as i32, NH as i32, NKV as i32, HD as i32, scale,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_par.as_ptr(), 0, 0, 0, 0,
            )
        };
        assert_eq!(rc, 0, "dspine_attn_nsess rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; NH * nt * HD];
        d_out.copy_to_host(&mut h).expect("d2h out");
        assert!(h.iter().all(|x| x.is_finite()), "non-finite output");
        h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
    });
    drop(caches);
    println!("*** PASS (laiath_esimd_dspine_attn_nsess_lgrf n=4 R2R, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// Task 12-11 DFlash2 K1: the same entry at the Qwen4-35B-A3B drafter shape
// (16 q / 2 kv heads, hd 128, block 8, per-row 2048 sliding window). n = 3
// ragged sessions (ctx 37; 2100 with the exact win_start 53 over a rebased
// cache_base 50; 2100 with a loose win_start 0, so whole ctx tiles are
// hidden per row) and an n = 1 call on the 2100 session. Output never zeroed.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_df2_attn_nsess_h16_kv2_q8() {
    use laiath_kernels::attention;
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 128;
    const T: usize = 8;
    const SLACK: usize = 32;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (HD as f32).sqrt();
    // (ctx_len, win_start, cache_base)
    let sess: [(usize, usize, usize); 3] = [(37, 0, 0), (2100, 53, 50), (2100, 0, 0)];
    let n = sess.len();
    let nt = n * T;

    let q = gqa6_r2r_bf16_pattern(NH * nt * HD, 0.000_137, 0.1);
    let kb = gqa6_r2r_bf16_pattern(NKV * nt * HD, 0.000_091, 0.7);
    let vb = gqa6_r2r_bf16_pattern(NKV * nt * HD, 0.000_067, 1.3);
    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    let d_kb = gpu.alloc::<u16>(kb.len()).expect("alloc k_blk");
    let d_vb = gpu.alloc::<u16>(vb.len()).expect("alloc v_blk");
    d_q.copy_from_host(&q).expect("h2d q");
    d_kb.copy_from_host(&kb).expect("h2d k_blk");
    d_vb.copy_from_host(&vb).expect("h2d v_blk");

    let mut caches = Vec::with_capacity(n);
    let mut params: Vec<i32> = Vec::with_capacity(4 * n);
    for (i, &(ctx, ws, cb)) in sess.iter().enumerate() {
        let cap = ctx - cb + SLACK;
        let k = gqa6_r2r_bf16_pattern(NKV * cap * HD, 0.000_053, i as f32);
        let v = gqa6_r2r_bf16_pattern(NKV * cap * HD, 0.000_041, i as f32 + 0.5);
        let d_k = gpu.alloc::<u16>(k.len()).expect("alloc k cache");
        let d_v = gpu.alloc::<u16>(v.len()).expect("alloc v cache");
        d_k.copy_from_host(&k).expect("h2d k cache");
        d_v.copy_from_host(&v).expect("h2d v cache");
        params.extend([ctx as i32, ws as i32, cb as i32, (cap * HD) as i32]);
        caches.push((d_k, d_v));
    }
    let kp: Vec<u64> = caches.iter().map(|c| c.0.as_ptr() as u64).collect();
    let vp: Vec<u64> = caches.iter().map(|c| c.1.as_ptr() as u64).collect();
    let d_kp = gpu.alloc::<u64>(n).expect("alloc k ptrs");
    let d_vp = gpu.alloc::<u64>(n).expect("alloc v ptrs");
    let d_par = gpu.alloc::<i32>(4 * n).expect("alloc params");
    d_kp.copy_from_host(&kp).expect("h2d k ptrs");
    d_vp.copy_from_host(&vp).expect("h2d v ptrs");
    d_par.copy_from_host(&params).expect("h2d params");
    let d_out = gpu.alloc::<f32>(NH * nt * HD).expect("alloc out");

    println!("  df2_attn_nsess n={n} T={T} sessions={sess:?}");
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_dspine_attn_nsess_lgrf(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                n as i32, T as i32, NH as i32, NKV as i32, HD as i32, scale,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_par.as_ptr(), 0, 0, 0, 0,
            )
        };
        assert_eq!(rc, 0, "df2_attn_nsess n=3 rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; NH * nt * HD];
        d_out.copy_to_host(&mut h).expect("d2h out");
        assert!(h.iter().all(|x| x.is_finite()), "non-finite output");
        h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
    });

    // n = 1 on session 1 via the host scalars (session 1's q / block rows).
    let (ctx, ws, cb) = sess[1];
    let cap = ctx - cb + SLACK;
    let q1: Vec<u16> = (0..NH).flat_map(|h| q[(h * nt + T) * HD..(h * nt + 2 * T) * HD].to_vec()).collect();
    let k1: Vec<u16> = (0..NKV).flat_map(|h| kb[(h * nt + T) * HD..(h * nt + 2 * T) * HD].to_vec()).collect();
    let v1: Vec<u16> = (0..NKV).flat_map(|h| vb[(h * nt + T) * HD..(h * nt + 2 * T) * HD].to_vec()).collect();
    let d_q1 = gpu.alloc::<u16>(q1.len()).expect("alloc q1");
    let d_k1 = gpu.alloc::<u16>(k1.len()).expect("alloc k1");
    let d_v1 = gpu.alloc::<u16>(v1.len()).expect("alloc v1");
    d_q1.copy_from_host(&q1).expect("h2d");
    d_k1.copy_from_host(&k1).expect("h2d");
    d_v1.copy_from_host(&v1).expect("h2d");
    let d_kp1 = gpu.alloc::<u64>(1).expect("alloc");
    let d_vp1 = gpu.alloc::<u64>(1).expect("alloc");
    d_kp1.copy_from_host(&kp[1..2]).expect("h2d");
    d_vp1.copy_from_host(&vp[1..2]).expect("h2d");
    let d_out1 = gpu.alloc::<f32>(NH * T * HD).expect("alloc out1");
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_dspine_attn_nsess_lgrf(
                d_q1.as_ptr(), d_out1.as_mut_ptr(), d_k1.as_ptr(), d_v1.as_ptr(),
                1, T as i32, NH as i32, NKV as i32, HD as i32, scale,
                d_kp1.as_ptr() as *const *const u16, d_vp1.as_ptr() as *const *const u16,
                std::ptr::null(), ctx as i32, ws as i32, cb as i32, (cap * HD) as i32,
            )
        };
        assert_eq!(rc, 0, "df2_attn_nsess n=1 rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; NH * T * HD];
        d_out1.copy_to_host(&mut h).expect("d2h out1");
        assert!(h.iter().all(|x| x.is_finite()), "non-finite output");
        h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
    });
    drop(caches);
    println!("*** PASS (laiath_esimd_dspine_attn_nsess_lgrf DFlash2 16/2/8 R2R n=3 + n=1, {R2R_RUNS} runs) ***");
}

// Task 12-11 DFlash2 K2: strided f32 -> bf16 cast with the 4-stream mean
// (capture layout, row stride 4*2048) and a plain strided cast. Output never
// zeroed between runs.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_f32_to_bf16_strided() {
    const W: usize = 2048;
    const ROWS: usize = 9;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let src = gqa6_r2r_f32_pattern(ROWS * 4 * W, 0.000_731, 0.3);
    let d_src = gpu.alloc::<f32>(src.len()).expect("alloc src");
    d_src.copy_from_host(&src).expect("h2d src");
    let d_mean = gpu.alloc::<u16>(ROWS * W).expect("alloc mean");
    let d_s0 = gpu.alloc::<u16>(ROWS * W).expect("alloc s0");
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc_m = unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16_strided(
                d_src.as_ptr(), (4 * W) as i32, d_mean.as_mut_ptr(), 0, W as i32, ROWS as i32, 4,
            )
        };
        let rc_s = unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16_strided(
                d_src.as_ptr(), (4 * W) as i32, d_s0.as_mut_ptr(), W as i32, W as i32, ROWS as i32, 1,
            )
        };
        assert_eq!((rc_m, rc_s), (0, 0), "f32_to_bf16_strided rc");
        gpu.sync();
        let mut a = vec![0u16; ROWS * W];
        let mut b = vec![0u16; ROWS * W];
        d_mean.copy_to_host(&mut a).expect("d2h mean");
        d_s0.copy_to_host(&mut b).expect("d2h s0");
        a.iter().chain(b.iter()).flat_map(|v| v.to_le_bytes()).collect()
    });
    println!("*** PASS (laiath_f32_to_bf16_strided R2R, {R2R_RUNS} runs) ***");
}

// Task 12-11 DFlash2 K5: Q5_K device row gather (hidden 2048) on a synthetic
// table, last row through the device index. Output never zeroed.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_dequant_gather_row_q5_k() {
    const HIDDEN: usize = 2048;
    const ROWS: usize = 5;
    const BLK: usize = 176;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut table = vec![0u8; ROWS * (HIDDEN / 256) * BLK];
    for (bi, blk) in table.chunks_mut(BLK).enumerate() {
        blk[0..2].copy_from_slice(&half::f16::from_f32(1.0e-3 + bi as f32 * 1.0e-5).to_le_bytes());
        blk[2..4].copy_from_slice(&half::f16::from_f32(5.0e-4).to_le_bytes());
        for (j, b) in blk[4..].iter_mut().enumerate() {
            *b = ((bi * 131 + j * 29 + 7) % 256) as u8;
        }
    }
    let d_tab = gpu.alloc::<u8>(table.len()).expect("alloc table");
    d_tab.copy_from_host(&table).expect("h2d table");
    let d_idx = gpu.alloc::<i32>(1).expect("alloc idx");
    d_idx.copy_from_host(&[(ROWS - 1) as i32]).expect("h2d idx");
    let d_out = gpu.alloc::<f32>(HIDDEN).expect("alloc out");
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_dequant_gather_row_q5_k(
                d_tab.as_ptr(), d_idx.as_ptr(), d_out.as_mut_ptr(), HIDDEN as i32,
            )
        };
        assert_eq!(rc, 0, "dequant_gather_row_q5_k rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; HIDDEN];
        d_out.copy_to_host(&mut h).expect("d2h out");
        assert!(h.iter().all(|x| x.is_finite()), "non-finite output");
        h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
    });
    println!("*** PASS (laiath_dequant_gather_row_q5_k R2R, {R2R_RUNS} runs) ***");
}

// DSpine S3 KF (batch path): codebook gather + bridge write over n = 4
// co-batched sessions + refinement over n*(T-1) rows, synthetic inputs (the
// KB r2r fixtures' shapes). Outputs are never zeroed between runs.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_dspine_bridge_write_n_and_refine_n() {
    use dspine_r2r::*;
    use laiath_kernels::dspine as kd;
    const N: usize = 4;
    const VC: usize = 64; // codebook / table rows
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng(0x00CB_4F17);
    let rows = N * T;
    let np = T - 1;
    let read: Vec<u16> = (0..C * H).map(|_| rng.bf16(0.03)).collect();
    let write: Vec<u16> = (0..H * R).map(|_| rng.bf16(0.03)).collect();
    let packed: Vec<u16> = (0..3 * R * C).map(|_| rng.bf16(0.05)).collect();
    let gate_b: Vec<f32> = (0..R).map(|_| rng.f(0.5)).collect();
    let norm: Vec<f32> = (0..H).map(|_| 1.0 + rng.f(0.2)).collect();
    let cb: Vec<u16> = (0..VC * C).map(|_| rng.bf16(0.05)).collect();
    let x: Vec<f32> = (0..rows * H).map(|_| rng.f(3.0)).collect();
    // Q6_K SOA head [VC, H] and bf16 tables [VC, R] / [VC, 2R].
    let bpr = H / 256;
    let nblk = VC * bpr;
    let ql: Vec<u8> = (0..nblk * 128).map(|_| rng.next() as u8).collect();
    let qh: Vec<u8> = (0..nblk * 64).map(|_| rng.next() as u8).collect();
    let sc: Vec<u8> = (0..nblk * 16).map(|_| ((rng.next() % 64) as i8 - 32) as u8).collect();
    let dd: Vec<u16> = (0..nblk).map(|_| fp16_small(&mut rng)).collect();
    let tg: Vec<u16> = (0..VC * R).map(|_| rng.bf16(0.5)).collect();
    let tsv: Vec<u16> = (0..VC * 2 * R).map(|_| rng.bf16(0.5)).collect();
    let anchors: Vec<i32> = vec![5, 17, 5, 63];
    let mut cand: Vec<i32> = Vec::with_capacity(N * np * 16);
    for _ in 0..N * np {
        let mut ids: Vec<i32> = Vec::new();
        while ids.len() < 16 {
            let id = (rng.next() % VC as u64) as i32;
            if !ids.contains(&id) { ids.push(id); }
        }
        ids.sort_unstable();
        cand.extend(ids);
    }
    macro_rules! up { ($t:ty, $v:expr) => {{ let d = gpu.alloc::<$t>($v.len()).unwrap(); d.copy_from_host(&$v).unwrap(); d }}; }
    let (d_read, d_write, d_packed, d_cb) = (up!(u16, read), up!(u16, write), up!(u16, packed), up!(u16, cb));
    let (d_gb, d_norm, d_x) = (up!(f32, gate_b), up!(f32, norm), up!(f32, x));
    let (d_ql, d_qh, d_sc, d_d) = (up!(u8, ql), up!(u8, qh), up!(u8, sc), up!(u16, dd));
    let (d_tg, d_tsv, d_anchor_ids, d_cand) = (up!(u16, tg), up!(u16, tsv), up!(i32, anchors), up!(i32, cand));
    let d_codes = gpu.alloc::<u16>(N * C).unwrap();
    let d_raw = gpu.alloc::<f32>(rows * H).unwrap();
    let d_rms = gpu.alloc::<f32>(rows).unwrap();
    let d_pk = gpu.alloc::<f32>(rows * 3 * R).unwrap();
    let d_out = gpu.alloc::<f32>(rows * H).unwrap();
    let d_nrm = gpu.alloc::<u16>(rows * H).unwrap();
    let sb = kd::laiath_dspine_bridge_scratch_bytes(rows as i32, H as i32, C as i32, R as i32);
    let d_s = gpu.alloc::<u8>(sb).unwrap();
    let d_idx = gpu.alloc::<i32>(N * np * 16).unwrap();
    let d_score = gpu.alloc::<f32>(N * np * 256).unwrap();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            kd::laiath_dspine_codebook_gather_bf16(
                d_cb.as_ptr() as *const u8, kd::DSPINE_CODEBOOK_BF16, d_anchor_ids.as_ptr(), N as i32,
                VC as i32, C as i32, 32.0, d_codes.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "laiath_dspine_codebook_gather_bf16 rc={rc}");
        let rc = unsafe {
            kd::laiath_dspine_bridge_write_n(
                d_x.as_ptr(), d_read.as_ptr(), d_codes.as_ptr(), d_packed.as_ptr(), d_gb.as_ptr(),
                d_write.as_ptr(), d_norm.as_ptr(), 1e-6, 1e-6, N as i32, T as i32, H as i32, C as i32, R as i32,
                d_raw.as_mut_ptr(), d_rms.as_mut_ptr(), d_pk.as_mut_ptr(), d_out.as_mut_ptr(),
                d_nrm.as_mut_ptr(), d_s.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "laiath_dspine_bridge_write_n rc={rc}");
        let rc = unsafe {
            kd::laiath_dspine_refine_idx_n(
                d_raw.as_ptr(), d_rms.as_ptr(), d_pk.as_ptr(), N as i32, T as i32, d_cand.as_ptr(),
                d_anchor_ids.as_ptr(), d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr() as *const i8, d_d.as_ptr(),
                d_norm.as_ptr(), d_tg.as_ptr(), d_tsv.as_ptr(), d_gb.as_ptr(), H as i32, R as i32, VC as i32,
                d_idx.as_mut_ptr(), d_score.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "laiath_dspine_refine_idx_n rc={rc}");
        gpu.sync();
        let mut o = Vec::new();
        let mut f = vec![0f32; rows * H];
        d_raw.copy_to_host(&mut f).unwrap();
        o.extend(bytes_f32(&f));
        d_out.copy_to_host(&mut f).unwrap();
        o.extend(bytes_f32(&f));
        let mut r = vec![0f32; rows];
        d_rms.copy_to_host(&mut r).unwrap();
        o.extend(bytes_f32(&r));
        let mut p = vec![0f32; rows * 3 * R];
        d_pk.copy_to_host(&mut p).unwrap();
        o.extend(bytes_f32(&p));
        let mut nb = vec![0u16; rows * H];
        d_nrm.copy_to_host(&mut nb).unwrap();
        o.extend(bytes_u16(&nb));
        let mut cd = vec![0u16; N * C];
        d_codes.copy_to_host(&mut cd).unwrap();
        o.extend(bytes_u16(&cd));
        let mut idx = vec![0i32; N * np * 16];
        d_idx.copy_to_host(&mut idx).unwrap();
        o.extend(idx.iter().flat_map(|v| v.to_le_bytes()));
        let mut s = vec![0f32; N * np * 256];
        d_score.copy_to_host(&mut s).unwrap();
        o.extend(bytes_f32(&s));
        o
    });
    println!("*** PASS (laiath_dspine_bridge_write_n + laiath_dspine_refine_idx_n R2R, n={N}, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// S3 KD fused N x M verify kernels (DSpine, Qwen3.8-27B): the Q5_K grid-split
// multi-M GEMV at m=64, the runtime-QLEN (24,4) tail phase1 at seq_q=16 + the
// N-session phase2 merge, the N-session paged K+V write, the per-session-masked
// argmax and the N-array f32->bf16 copy. Each must be bit-exact across runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_kd_fused_verify_nsess_kernels() {
    use laiath_kernels::attention;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x5EED_u64;
    let mut nxt = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as u32 };
    let bf = |x: f32| half::bf16::from_f32(x).to_bits();
    let unit = |u: u32| (u % 2001) as f32 / 1000.0 - 1.0;
    let bytes_f32 = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let bytes_u16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    // (1) Q5_K SOA bf16in_m at m=64 (one grid-split launch), 1024 x 6144.
    let (nr, nc, m) = (1024usize, 6144usize, 64usize);
    let nb = nr * nc / 256;
    let d: Vec<u16> = (0..nb).map(|_| half::f16::from_f32(0.01 + (nxt() % 100) as f32 * 1e-4).to_bits()).collect();
    let dmin: Vec<u16> = (0..nb).map(|_| half::f16::from_f32((nxt() % 100) as f32 * 1e-4).to_bits()).collect();
    let sc: Vec<u8> = (0..nb * 12).map(|_| nxt() as u8).collect();
    let qh: Vec<u8> = (0..nb * 32).map(|_| nxt() as u8).collect();
    let qs: Vec<u8> = (0..nb * 128).map(|_| nxt() as u8).collect();
    let act: Vec<u16> = (0..m * nc).map(|_| bf(unit(nxt()))).collect();
    let up8 = |v: &[u8]| { let b = gpu.alloc::<u8>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let up16 = |v: &[u16]| { let b = gpu.alloc::<u16>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let (dd, dm, dsc, dqh, dqs) = (up16(&d), up16(&dmin), up8(&sc), up8(&qh), up8(&qs));
    let dact = up16(&act);
    let dout = gpu.alloc::<f32>(m * nr).unwrap();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                dd.as_ptr() as *const u8, dm.as_ptr() as *const u8, dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(),
                dact.as_ptr(), dout.as_mut_ptr(), nr as i32, nc as i32, m as i32)
        };
        assert_eq!(rc, 0);
        gpu.sync();
        let mut h = vec![0f32; m * nr];
        dout.copy_to_host(&mut h).unwrap();
        bytes_f32(&h)
    });
    println!("  q5_k bf16in_m m={m}: PASS (bit-exact across {R2R_RUNS} runs)");

    // (2) tail phase1 nsess at seq_q=16 (24,4) + nsess phase2 merge, 3 sessions.
    const HD: usize = 256;
    const NQ: usize = 24;
    const NKV: usize = 4;
    const PAGE: usize = 64;
    let qlen = 16usize;
    let attends = [40usize, 700, 1500];
    let n = attends.len();
    let stride = (256 * 4 * NQ) as i32;
    let cs = 128usize;
    let mut kb = Vec::new();
    let mut vb = Vec::new();
    let mut bts = Vec::new();
    for &a in &attends {
        let blocks = a.div_ceil(PAGE) + 1;
        let k: Vec<u16> = (0..blocks * PAGE * NKV * HD).map(|_| bf(unit(nxt()))).collect();
        let v: Vec<u16> = (0..blocks * PAGE * NKV * HD).map(|_| bf(unit(nxt()))).collect();
        let bt: Vec<i32> = (0..blocks as i32).rev().collect();
        kb.push(up16(&k));
        vb.push(up16(&v));
        let b = gpu.alloc::<i32>(bt.len()).unwrap();
        b.copy_from_host(&bt).unwrap();
        bts.push(b);
    }
    let upu64 = |v: &[u64]| { let b = gpu.alloc::<u64>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let upi32 = |v: &[i32]| { let b = gpu.alloc::<i32>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let kp = upu64(&kb.iter().map(|b| b.as_ptr() as u64).collect::<Vec<_>>());
    let vp = upu64(&vb.iter().map(|b| b.as_ptr() as u64).collect::<Vec<_>>());
    let bp = upu64(&bts.iter().map(|b| b.as_ptr() as u64).collect::<Vec<_>>());
    let att: Vec<i32> = attends.iter().map(|&a| a as i32).collect();
    let chn: Vec<i32> = attends.iter().map(|&a| a.div_ceil(cs) as i32).collect();
    let (dat, dch) = (upi32(&att), upi32(&chn));
    let q: Vec<f32> = (0..n * qlen * NQ * HD).map(|_| unit(nxt())).collect();
    let dq = gpu.alloc::<f32>(q.len()).unwrap();
    dq.copy_from_host(&q).unwrap();
    let po = gpu.alloc::<f32>(n * stride as usize * HD).unwrap();
    let pm = gpu.alloc::<f32>(n * stride as usize).unwrap();
    let pl = gpu.alloc::<f32>(n * stride as usize).unwrap();
    let o = gpu.alloc::<f32>(n * qlen * NQ * HD).unwrap();
    let max_chunk = *chn.iter().max().unwrap();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            attention::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
                dq.as_ptr(), po.as_mut_ptr(), pm.as_mut_ptr(), pl.as_mut_ptr(), stride,
                n as i32, qlen as i32, NQ as i32, NKV as i32, HD as i32, 1.0 / 16.0,
                0, 0, cs as i32, max_chunk, 0,
                kp.as_ptr() as *const *const u16, vp.as_ptr() as *const *const u16,
                bp.as_ptr() as *const *const i32, dat.as_ptr(), dch.as_ptr(), PAGE as i32)
        };
        assert_eq!(rc, 0, "tail_phase1_nsess seq_q=16");
        let rc = unsafe {
            attention::laiath_esimd_cascade_phase2_merge_nsess_lgrf(
                po.as_ptr(), pm.as_ptr(), pl.as_ptr(), stride, o.as_mut_ptr(),
                n as i32, qlen as i32, NQ as i32, HD as i32, 0, dch.as_ptr())
        };
        assert_eq!(rc, 0, "phase2_merge_nsess");
        gpu.sync();
        let mut h = vec![0f32; n * qlen * NQ * HD];
        o.copy_to_host(&mut h).unwrap();
        bytes_f32(&h)
    });
    println!("  tail_phase1_nsess seq_q=16 + phase2_merge_nsess: PASS (bit-exact across {R2R_RUNS} runs)");

    // (3) N-session paged K+V write, (4) per-session-masked argmax, (5) N-array copy.
    let kvs = NKV * HD;
    let src_k: Vec<f32> = (0..n * qlen * kvs).map(|_| unit(nxt()) * 4.0).collect();
    let src_v: Vec<f32> = (0..n * qlen * kvs).map(|_| unit(nxt()) * 4.0).collect();
    let (dsk, dsv) = {
        let a = gpu.alloc::<f32>(src_k.len()).unwrap(); a.copy_from_host(&src_k).unwrap();
        let b = gpu.alloc::<f32>(src_v.len()).unwrap(); b.copy_from_host(&src_v).unwrap();
        (a, b)
    };
    let pos: Vec<u64> = attends.iter().map(|&a| (a - qlen) as u64).collect();
    let nblk: Vec<u64> = attends.iter().map(|&a| (a.div_ceil(PAGE) + 1) as u64).collect();
    let (dpos, dnb) = (upu64(&pos), upu64(&nblk));
    let vocab = 248_320usize;
    let lg: Vec<f32> = (0..n * qlen * vocab).map(|_| unit(nxt())).collect();
    let dlg = gpu.alloc::<f32>(lg.len()).unwrap();
    dlg.copy_from_host(&lg).unwrap();
    let dam = gpu.alloc::<i32>(n * qlen).unwrap();
    let ne = 786_432 + 37;
    let srcs: Vec<_> = (0..n).map(|_| { let v: Vec<f32> = (0..ne).map(|_| unit(nxt())).collect(); let b = gpu.alloc::<f32>(ne).unwrap(); b.copy_from_host(&v).unwrap(); b }).collect();
    let dsts: Vec<_> = (0..n).map(|_| gpu.alloc::<u16>(ne).unwrap()).collect();
    let sp = upu64(&srcs.iter().map(|b| b.as_ptr() as u64).collect::<Vec<_>>());
    let dp = upu64(&dsts.iter().map(|b| b.as_ptr() as u64).collect::<Vec<_>>());
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let mut out = Vec::new();
        unsafe {
            assert_eq!(elementwise::laiath_kv_write_pos_bf16_paged_m_nsess(kp.as_ptr(), vp.as_ptr(), bp.as_ptr(),
                dpos.as_ptr(), dnb.as_ptr(), n as i32, PAGE as i32, kvs as i32, qlen as i32, dsk.as_ptr(), dsv.as_ptr()), 0);
            assert_eq!(elementwise::laiath_argmax_f32_m_sessmask(dlg.as_ptr(), vocab as i32, 248_046, 0b101,
                qlen as i32, dam.as_mut_ptr(), (n * qlen) as i32), 0);
            assert_eq!(elementwise::laiath_esimd_f32_to_bf16_copy_nptr(sp.as_ptr(), dp.as_ptr(), n as i32, ne as i32), 0);
        }
        gpu.sync();
        for b in &kb {
            let mut h = vec![0u16; b.len()];
            b.copy_to_host(&mut h).unwrap();
            out.extend(bytes_u16(&h));
        }
        let mut a = vec![0i32; n * qlen];
        dam.copy_to_host(&mut a).unwrap();
        out.extend(a.iter().flat_map(|x| x.to_le_bytes()));
        for b in &dsts {
            let mut h = vec![0u16; ne];
            b.copy_to_host(&mut h).unwrap();
            out.extend(bytes_u16(&h));
        }
        out
    });
    println!("*** PASS (KD fused-verify nsess kernels R2R, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// qwen4moe KD1 (kd/KD1-design.md field 10 / Part C): E1 and E3 R2R. Each prints an
// `R2R-HASH <fn> ...` line (FNV-1a of the output bytes) so two process runs can be compared.
// ---------------------------------------------------------------------------

fn kd1_fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

// `GpuDevice` drop calls `laiath_gpu_shutdown()` unconditionally (process-global queue, no
// refcount): under the default parallel runner the first KD1 test to finish tears the queue
// down under the other (seen as `AllocFailed`). Serialize the KD1 R2R tests; the guard is
// taken before `GpuDevice::init` so the device drops first.
static KD1_GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_moe_iq4xs_rows_f32() {
    const NE: usize = 256;
    const N: usize = 512;
    const KD: usize = 2048;
    const STRIDE: usize = N * (KD / 256) * 136;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Q4kR2rRng(0xE1_2026);
    let make_experts = |rng: &mut Q4kR2rRng| {
        let mut w: Vec<u8> = (0..NE * STRIDE).map(|_| rng.byte()).collect();
        for blk in w.chunks_mut(136) {
            // d: positive normal fp16 in [2^-10, 2^-7].
            let e = 5 + (rng.next_u64() % 4) as u16;
            let d = (e << 10) | (rng.next_u64() & 0x3FF) as u16;
            blk[..2].copy_from_slice(&d.to_le_bytes());
        }
        w
    };
    let (gh, uh) = (make_experts(&mut rng), make_experts(&mut rng));
    let d_gate = gpu.alloc::<u8>(gh.len()).expect("alloc gate");
    let d_up = gpu.alloc::<u8>(uh.len()).expect("alloc up");
    d_gate.copy_from_host(&gh).expect("h2d gate");
    d_up.copy_from_host(&uh).expect("h2d up");

    for &m in &[1usize, 4] {
        let k = 8usize;
        let rows = m * k;
        let x: Vec<f32> = (0..m * KD).map(|_| 2.0 * rng.unit() - 1.0).collect();
        let ids: Vec<i32> = (0..rows).map(|_| (rng.next_u64() % NE as u64) as i32).collect();
        let d_x = gpu.alloc::<f32>(m * KD).expect("alloc x");
        let d_ids = gpu.alloc::<i32>(rows).expect("alloc ids");
        d_x.copy_from_host(&x).expect("h2d x");
        d_ids.copy_from_host(&ids).expect("h2d ids");
        // Output allocated ONCE; NOT zeroed — preserves residue for R2R.
        let d_act = gpu.alloc::<f32>(rows * N).expect("alloc act");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                laiath_kernels::qwen4moe::laiath_moe_iq4xs_gate_up_swiglu_rows_f32(
                    d_gate.as_ptr(), d_up.as_ptr(), STRIDE as i64, d_x.as_ptr(), d_ids.as_ptr(), d_act.as_mut_ptr(),
                    rows as i32, N as i32, KD as i32, k as i32, NE as i32)
            };
            assert_eq!(rc, 0, "[m={m}] moe_iq4xs_rows_f32 rc={rc}");
            let mut h = vec![0f32; rows * N];
            d_act.copy_to_host(&mut h).expect("d2h act");
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_moe_iq4xs_rows_f32 m={m} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (laiath_moe_iq4xs_gate_up_swiglu_rows_f32 R2R) ***");
}

// IQ3_XXS (ggml 18, sycl/dequant_matvec_iq.cpp): decode matvec, m-row matvec (m = 3), bf16 staging and
// row gather with out-of-range ids. nrows = 1003 leaves a partial last work-group (row guard); outputs are
// allocated once and not zeroed, so a missed write shows as residue divergence.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_iq3_xxs_dequant() {
    use laiath_kernels::dequant_iq::{
        laiath_dequant_iq_rows_f32, laiath_dequant_iq_to_bf16, laiath_dequant_matvec_iq3_xxs, laiath_dequant_matvec_iq_m,
    };
    const NROWS: usize = 1003;
    const NCOLS: usize = 2048;
    const BB: usize = 98;
    const M: usize = 3;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Q4kR2rRng(0x18_2026);
    let mut w: Vec<u8> = (0..NROWS * NCOLS / 256 * BB).map(|_| rng.byte()).collect();
    for blk in w.chunks_mut(BB) {
        let e = 5 + (rng.next_u64() % 4) as u16;
        let d = (e << 10) | (rng.next_u64() & 0x3FF) as u16;
        blk[..2].copy_from_slice(&d.to_le_bytes());
    }
    let x: Vec<f32> = (0..M * NCOLS).map(|_| 2.0 * rng.unit() - 1.0).collect();
    let ids: Vec<i32> = vec![5, 0, NROWS as i32 - 1, NROWS as i32 + 3, -2, 777];
    let d_w = gpu.alloc::<u8>(w.len()).expect("alloc w");
    let d_x = gpu.alloc::<f32>(x.len()).expect("alloc x");
    let d_ids = gpu.alloc::<i32>(ids.len()).expect("alloc ids");
    d_w.copy_from_host(&w).expect("h2d w");
    d_x.copy_from_host(&x).expect("h2d x");
    d_ids.copy_from_host(&ids).expect("h2d ids");
    let d_y = gpu.alloc::<f32>(M * NROWS).expect("alloc y");
    let d_b = gpu.alloc::<u16>(NROWS * NCOLS).expect("alloc bf16");
    let d_f = gpu.alloc::<f32>(ids.len() * NCOLS).expect("alloc rows");
    let mut last = Vec::new();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let mut out = Vec::new();
        let rc = unsafe { laiath_dequant_matvec_iq3_xxs(d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), NROWS as i32, NCOLS as i32) };
        assert_eq!(rc, 0, "iq3_xxs matvec rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; NROWS];
        d_y.copy_to_host(&mut h).expect("d2h y");
        out.extend(h.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        let rc = unsafe {
            laiath_dequant_matvec_iq_m(18, d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), M as i32, NROWS as i32, NCOLS as i32)
        };
        assert_eq!(rc, 0, "iq_m(18) rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; M * NROWS];
        d_y.copy_to_host(&mut h).expect("d2h y m");
        out.extend(h.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        let rc = unsafe { laiath_dequant_iq_to_bf16(18, d_w.as_ptr(), d_b.as_mut_ptr(), NROWS as i32, NCOLS as i32) };
        assert_eq!(rc, 0, "iq_to_bf16(18) rc={rc}");
        gpu.sync();
        let mut hb = vec![0u16; NROWS * NCOLS];
        d_b.copy_to_host(&mut hb).expect("d2h bf16");
        out.extend(hb.iter().flat_map(|v| v.to_le_bytes()));
        let rc = unsafe {
            laiath_dequant_iq_rows_f32(18, d_w.as_ptr(), d_ids.as_ptr(), d_f.as_mut_ptr(), ids.len() as i32, NROWS as i32, NCOLS as i32)
        };
        assert_eq!(rc, 0, "iq_rows_f32(18) rc={rc}");
        gpu.sync();
        let mut hf = vec![0f32; ids.len() * NCOLS];
        d_f.copy_to_host(&mut hf).expect("d2h rows");
        assert!(hf[3 * NCOLS..5 * NCOLS].iter().all(|v| v.to_bits() == 0), "out-of-range ids must give zero rows");
        out.extend(hf.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        last = out.clone();
        out
    });
    println!("R2R-HASH r2r_iq3_xxs_dequant {:016x}", kd1_fnv(&last));
    println!("*** PASS (IQ3_XXS dequant / matvec R2R) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_sparse_fa_16x2() {
    use laiath_kernels::qwen4exp_indexer::{sel_stride, sparse_fa_scratch_floats};
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 256;
    const KVS: usize = NKV * HD;
    const PAGE: usize = 64;
    const TOP_G: usize = 512;
    const CTX: usize = 2100;
    const FA_RANK: usize = 1;
    let nb = CTX.div_ceil(PAGE) + 3;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Q4kR2rRng(0xE3_2026);
    let bt: Vec<i32> = (0..nb).map(|i| ((i * 37 + 11) % nb) as i32).collect();
    let bf16 = |v: f32| ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
    let pool_rows = 2 * nb * PAGE;
    let mut kp = vec![0u16; pool_rows * KVS];
    let mut vp = vec![0u16; pool_rows * KVS];
    for pos in 0..CTX {
        let r = (FA_RANK * nb + bt[pos / PAGE] as usize) * PAGE + pos % PAGE;
        for i in 0..KVS {
            kp[r * KVS + i] = bf16(2.0 * rng.unit() - 1.0);
            vp[r * KVS + i] = bf16(2.0 * rng.unit() - 1.0);
        }
    }
    let d_bt = gpu.alloc::<i32>(nb).expect("alloc bt");
    let d_k = gpu.alloc::<u16>(kp.len()).expect("alloc k");
    let d_v = gpu.alloc::<u16>(vp.len()).expect("alloc v");
    d_bt.copy_from_host(&bt).expect("h2d bt");
    d_k.copy_from_host(&kp).expect("h2d k");
    d_v.copy_from_host(&vp).expect("h2d v");
    let ld_sel = sel_stride(TOP_G);
    let scale = 1.0 / (HD as f32).sqrt();

    for &(p0, m) in &[(2000usize, 1usize), (0, 37)] {
        // Selected cells: all visible groups (n_vis <= 500 < top_g at these positions) + tail cells.
        let mut sel = vec![-1i32; m * ld_sel];
        for t in 0..m {
            let pos = p0 + t;
            let n_vis = ((pos + 1) / 4).min(TOP_G);
            let mut s: Vec<i32> = (0..n_vis * 4).map(|c| c as i32).collect();
            for i in 0..(pos + 1) % 4 { s.push(((pos + 1) / 4 * 4 + i) as i32); }
            sel[t * ld_sel..t * ld_sel + s.len()].copy_from_slice(&s);
        }
        let q: Vec<f32> = (0..m * NH * HD).map(|_| 4.0 * (2.0 * rng.unit() - 1.0)).collect();
        let d_q = gpu.alloc::<f32>(q.len()).expect("alloc q");
        let d_sel = gpu.alloc::<i32>(sel.len()).expect("alloc sel");
        d_q.copy_from_host(&q).expect("h2d q");
        d_sel.copy_from_host(&sel).expect("h2d sel");
        let (na, nm) = sparse_fa_scratch_floats(m, NH, TOP_G);
        let d_pa = gpu.alloc::<f32>(na).expect("alloc part_acc");
        let d_pm = gpu.alloc::<f32>(nm).expect("alloc part_ml");
        // Output allocated ONCE; NOT zeroed — preserves residue for R2R.
        let d_out = gpu.alloc::<f32>(m * NH * HD).expect("alloc out");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                laiath_kernels::qwen4moe::laiath_qwen4moe_sparse_fa_m(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), FA_RANK as i32, nb as i32, PAGE as i32,
                    KVS as i32, d_sel.as_ptr(), ld_sel as i32, p0 as i32, m as i32, TOP_G as i32, NH as i32,
                    NKV as i32, scale, d_out.as_mut_ptr(), d_pa.as_mut_ptr(), d_pm.as_mut_ptr())
            };
            assert_eq!(rc, 0, "[p0={p0} m={m}] qwen4moe_sparse_fa_m rc={rc}");
            let mut h = vec![0f32; m * NH * HD];
            d_out.copy_to_host(&mut h).expect("d2h out");
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_sparse_fa_16x2 p0={p0} m={m} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (laiath_qwen4moe_sparse_fa_m 16x2 R2R) ***");
}

// The two laiath_esimd_gqa_nc_native_hd128 R2R tests below share the GPU queue and the kernel's
// static scratch; a filtered run selecting both runs them on parallel threads, so they serialize here.
static GQA_NC_HD128_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// ---------------------------------------------------------------------------
// laiath_esimd_gqa_nc_native_hd128 at the Inkling DSpark draft shape (24 q / 8 kv, hd 128,
// seq_q 7, SWA-sized window at a pointer offset, NaN outside the window).
// Output buffer allocated once and never zeroed between runs (residue preserved);
// R2R_RUNS runs must be bit-equal.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dflash2,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gqa_nc_native_hd128_24_8() {
    const NQ: usize = 24;
    const NKV: usize = 8;
    const HD: usize = 128;
    const ROWS: usize = 2200;
    const KVS: usize = ROWS * HD;
    const SEQ_Q: usize = 7;
    const SEQ_K: usize = 1032;
    const WS: usize = ROWS - SEQ_K;
    let _guard = GQA_NC_HD128_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let bf = |x: f32| half::bf16::from_f32(x).to_bits();
    let nan = 0x7FC0u16;
    let mut s = 0x2408_u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let mut k = vec![nan; NKV * KVS];
    let mut v = vec![nan; NKV * KVS];
    for h in 0..NKV {
        for j in WS..ROWS {
            for d in 0..HD {
                k[h * KVS + j * HD + d] = bf(rnd());
                v[h * KVS + j * HD + d] = bf(rnd());
            }
        }
    }
    let q: Vec<u16> = (0..NQ * SEQ_Q * HD).map(|_| bf(rnd() * 2.0)).collect();
    let d_k = gpu.alloc::<u16>(k.len()).expect("alloc k");
    let d_v = gpu.alloc::<u16>(v.len()).expect("alloc v");
    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    d_k.copy_from_host(&k).expect("h2d k");
    d_v.copy_from_host(&v).expect("h2d v");
    d_q.copy_from_host(&q).expect("h2d q");
    let n_out = NQ * SEQ_Q * HD;
    let d_out = gpu.alloc::<f32>(n_out).expect("alloc out"); // NOT zeroed
    let scale = 1.0f32 / (HD as f32).sqrt();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            laiath_kernels::attention::laiath_esimd_gqa_nc_native_hd128(
                d_q.as_ptr(), d_k.as_ptr().add(WS * HD), d_v.as_ptr().add(WS * HD), d_out.as_mut_ptr(),
                SEQ_Q as i32, SEQ_K as i32, NQ as i32, NKV as i32, HD as i32, scale, KVS as i64,
            )
        };
        assert_eq!(rc, 0, "native 24/8 rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; n_out];
        d_out.copy_to_host(&mut h).expect("d2h");
        h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    });
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

// ---------------------------------------------------------------------------
// Decode small-kernel fusions (MiniCPM5 perf round 5): fused MoE weighted
// sum (+ bf16 mirror), fused Q/K mrope, fused sigmoid*mul. Output buffers are
// allocated once and never zeroed between runs (residue preservation).
// ---------------------------------------------------------------------------

fn r2r_lcg_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_moe_weighted_sum_f32_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(m, k, n) in &[(1usize, 16usize, 2048usize), (32, 16, 2048), (3, 8, 1001)] {
        let src = r2r_lcg_vec(m * k * n, 11);
        let w: Vec<f32> = r2r_lcg_vec(m * k, 12).iter().map(|v| v.abs() / k as f32).collect();
        let add = r2r_lcg_vec(m * n, 13);
        let d_src = gpu.alloc::<f32>(src.len()).unwrap(); d_src.copy_from_host(&src).unwrap();
        let d_w = gpu.alloc::<f32>(w.len()).unwrap(); d_w.copy_from_host(&w).unwrap();
        let d_add = gpu.alloc::<f32>(add.len()).unwrap(); d_add.copy_from_host(&add).unwrap();
        let d_out = gpu.alloc::<f32>(m * n).unwrap();
        let d_bf = gpu.alloc::<u16>(m * n).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { elementwise::laiath_moe_weighted_sum_f32_m(
                d_src.as_ptr(), d_w.as_ptr(), d_add.as_ptr(), d_out.as_mut_ptr(), d_bf.as_mut_ptr(),
                m as i32, k as i32, n as i32) };
            assert_eq!(rc, 0);
            let mut h = vec![0f32; m * n];
            let mut hb = vec![0u16; m * n];
            d_out.copy_to_host(&mut h).unwrap();
            d_bf.copy_to_host(&mut hb).unwrap();
            let mut b: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
            b.extend(hb.iter().flat_map(|v| v.to_le_bytes()));
            b
        });
        println!("r2r_moe_weighted_sum m={m} k={k} n={n}: {R2R_RUNS} runs bit-exact");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_rope_neox_mrope_qk() {
    let gpu = GpuDevice::init().expect("GPU init");
    // nt > 64 covers the per-(token, slot) prefill path.
    for &(nt, nq, nk) in &[(1usize, 32usize, 2usize), (7, 32, 2), (918, 32, 2)] {
        let hd = 128usize;
        let q0 = r2r_lcg_vec(nt * nq * hd, 21);
        let k0 = r2r_lcg_vec(nt * nk * hd, 22);
        let pos: Vec<i32> = (0..3 * nt).map(|i| 4000 + (i % nt) as i32).collect();
        let sec = [64i32, 0, 0];
        let d_pos = gpu.alloc::<i32>(pos.len()).unwrap(); d_pos.copy_from_host(&pos).unwrap();
        let d_sec = gpu.alloc::<i32>(3).unwrap(); d_sec.copy_from_host(&sec).unwrap();
        let d_q = gpu.alloc::<f32>(q0.len()).unwrap();
        let d_k = gpu.alloc::<f32>(k0.len()).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            // In place: re-upload the input each run (input, not output residue).
            d_q.copy_from_host(&q0).unwrap();
            d_k.copy_from_host(&k0).unwrap();
            let rc = unsafe { elementwise::laiath_rope_neox_mrope_qk(
                d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                nt as i32, nq as i32, nk as i32, hd as i32, hd as i32, 1.0e6) };
            assert_eq!(rc, 0);
            let mut hq = vec![0f32; q0.len()];
            let mut hk = vec![0f32; k0.len()];
            d_q.copy_to_host(&mut hq).unwrap();
            d_k.copy_to_host(&mut hk).unwrap();
            hq.iter().chain(hk.iter()).flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_rope_qk nt={nt}: {R2R_RUNS} runs bit-exact");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_sigmoid_mul() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &n in &[4096usize, 4099] {
        let g = r2r_lcg_vec(n, 31);
        let x = r2r_lcg_vec(n, 32);
        let d_g = gpu.alloc::<f32>(n).unwrap(); d_g.copy_from_host(&g).unwrap();
        let d_x = gpu.alloc::<f32>(n).unwrap(); d_x.copy_from_host(&x).unwrap();
        let d_out = gpu.alloc::<f32>(n).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { elementwise::laiath_esimd_sigmoid_mul(d_g.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), n as i32) };
            assert_eq!(rc, 0);
            let mut h = vec![0f32; n];
            d_out.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_sigmoid_mul n={n}: {R2R_RUNS} runs bit-exact");
    }
}

// laiath_inkling2_message_gate_combine_f32 (S4 perf r2 K1, esimd_elementwise.cpp): one EPT chunk per
// thread, no SLM. Full-chunk n (512*2304) and a tail n (4096+5); inputs read only, output never zeroed.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_message_gate_combine() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &n in &[512usize * 2304, 4101] {
        let up = |seed: u64| {
            let v: Vec<f32> = r2r_lcg_vec(n, seed).iter().map(|x| x * 8.0).collect();
            let d = gpu.alloc::<f32>(n).unwrap();
            d.copy_from_host(&v).unwrap();
            d
        };
        let (d_f, d_g, d_h, d_m) = (up(41), up(42), up(43), up(44));
        let d_out = gpu.alloc::<f32>(n).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_inkling2_message_gate_combine_f32(
                    d_f.as_ptr(), d_g.as_ptr(), d_h.as_ptr(), d_m.as_ptr(), d_out.as_mut_ptr(), n as i32)
            };
            assert_eq!(rc, 0);
            let mut h = vec![0f32; n];
            d_out.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_inkling2_message_gate_combine n={n}: {R2R_RUNS} runs bit-exact");
    }
}

// S4 perf r4 (inkling2 prefill glue): laiath_softmax_cols_scaled (F1, element_wise.cpp, one sub-group per row,
// xor butterfly), laiath_esimd_rms_norm_mt_pair_ld (F2, SLM partials per work-group, both halves and the
// x0-null hoist form), laiath_esimd_sigmoid_mul_bf16in (F3) and laiath_inkling2_l2clip_scale_f32_bf16out (F4).
// Outputs are allocated once with a NaN pattern and never re-zeroed between runs.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_r4_prefill_glue() {
    use laiath_kernels::elementwise as ew;
    use laiath_kernels::elementwise_q4_0 as ew0;
    const H: usize = 2304;
    let gpu = GpuDevice::init().expect("GPU init");
    let up = |v: &[f32]| {
        let d = gpu.alloc::<f32>(v.len()).unwrap();
        d.copy_from_host(v).unwrap();
        d
    };
    let rd = |d: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize| -> Vec<u8> {
        gpu.sync();
        let mut h = vec![0f32; n];
        d.copy_to_host(&mut h).unwrap();
        h.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    // F1: m 512 x ns 1..=5 and m 13 x ns 5.
    for &(m, ns) in &[(512usize, 1usize), (512, 2), (512, 3), (512, 4), (512, 5), (13, 5)] {
        let src = up(&r2r_lcg_vec(m * ns, 0x51 + ns as u64).iter().map(|x| x * 30.0).collect::<Vec<_>>());
        let dst = up(&vec![f32::from_bits(0x7fc0_0001); m * ns]);
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { ew::laiath_softmax_cols_scaled(src.as_ptr(), dst.as_mut_ptr(), m as i32, ns as i32, 1.0 / (H as f32).sqrt()) };
            assert_eq!(rc, 0);
            rd(&dst, m * ns)
        });
        println!("r2r_inkling2_r4 softmax_cols_scaled m={m} ns={ns}: {R2R_RUNS} runs bit-exact");
    }
    // F2 / F2b: m in {13, 512}, both halves, then x0 only.
    for &m in &[13usize, 512] {
        let x0 = up(&r2r_lcg_vec(m * H, 0x61).iter().map(|x| x * 6.0).collect::<Vec<_>>());
        let x1 = up(&r2r_lcg_vec(m * H, 0x62).iter().map(|x| x * 300.0).collect::<Vec<_>>());
        let w = up(&vec![1.0f32; H]);
        let dst = up(&vec![f32::from_bits(0x7fc0_0001); m * 2 * H]);
        for (name, p0, p1) in [("both", x0.as_ptr(), x1.as_ptr()), ("x0", x0.as_ptr(), std::ptr::null()), ("x1", std::ptr::null(), x1.as_ptr())] {
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe { ew::laiath_esimd_rms_norm_mt_pair_ld(p0, p1, w.as_ptr(), dst.as_mut_ptr(), m as i32, H as i32, 1e-6, (2 * H) as i32) };
                assert_eq!(rc, 0);
                rd(&dst, m * 2 * H)
            });
            println!("r2r_inkling2_r4 rms_norm_mt_pair_ld m={m} {name}: {R2R_RUNS} runs bit-exact");
        }
    }
    // F3: n = 512*3072 (full chunks) and a tail n.
    for &n in &[512usize * 3072, 4101] {
        let g = up(&r2r_lcg_vec(n, 0x71).iter().map(|x| x * 12.0).collect::<Vec<_>>());
        let xb: Vec<u16> = r2r_lcg_vec(n, 0x72).iter().map(|x| ((x * 3.0).to_bits() >> 16) as u16).collect();
        let dxb = gpu.alloc::<u16>(n).unwrap();
        dxb.copy_from_host(&xb).unwrap();
        let dst = up(&vec![f32::from_bits(0x7fc0_0001); n]);
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { ew0::laiath_esimd_sigmoid_mul_bf16in(g.as_ptr(), dxb.as_ptr(), dst.as_mut_ptr(), n as i32) };
            assert_eq!(rc, 0);
            rd(&dst, n)
        });
        println!("r2r_inkling2_r4 sigmoid_mul_bf16in n={n}: {R2R_RUNS} runs bit-exact");
    }
    // F4: q shape 512 x 24 x 128 with scale + tau, rel-like 37 x 24 x 16.
    for &(t, nh, dim) in &[(512usize, 24usize, 128usize), (37, 24, 16)] {
        let n = t * nh * dim;
        let x = up(&r2r_lcg_vec(n, 0x81 ^ dim as u64).iter().enumerate().map(|(i, x)| x * if (i / dim) % 2 == 1 { 40.0 } else { 0.5 }).collect::<Vec<_>>());
        let sc = up(&r2r_lcg_vec(nh * dim, 0x82).iter().map(|x| 0.75 + 0.5 * x.abs()).collect::<Vec<_>>());
        let tau = up(&vec![1.05f32; t]);
        let out = gpu.alloc::<u16>(n).unwrap();
        out.copy_from_host(&vec![0x7fc1u16; n]).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                ew::laiath_inkling2_l2clip_scale_f32_bf16out(x.as_ptr(), out.as_mut_ptr(), sc.as_ptr(), tau.as_ptr(), 22.627, t as i32, nh as i32, dim as i32)
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut h = vec![0u16; n];
            out.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_inkling2_r4 l2clip_bf16out t={t} h={nh} dim={dim}: {R2R_RUNS} runs bit-exact");
    }
    println!("*** PASS *** r2r_inkling2_r4_prefill_glue");
}

// S4 perf r8 (inkling2 prefill glue): laiath_mix_wsum_f32_mq_rows (M1, element_wise.cpp, one work-item per
// (row, column), nq queries over the same states) and laiath_esimd_gated_act_bf16io_pk (R1, esimd_elementwise.cpp,
// packed u32 words, scalar tail). Outputs are allocated once with a NaN pattern and never re-zeroed between runs.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_r8_prefill_glue() {
    use laiath_kernels::elementwise_q4_0 as ew0;
    const H: usize = 2304;
    let gpu = GpuDevice::init().expect("GPU init");
    // M1: m 512 x ns 2..=5 x nq 3, and m 7 x ns 5 x nq 4.
    for &(m, ns, nq) in &[(512usize, 2usize, 3usize), (512, 3, 3), (512, 4, 3), (512, 5, 3), (7, 5, 4)] {
        let src_h: Vec<f32> = r2r_lcg_vec(ns * m * H, 0x91 + ns as u64).iter().map(|x| x * 8.0).collect();
        let src = gpu.alloc::<f32>(src_h.len()).unwrap();
        src.copy_from_host(&src_h).unwrap();
        let idx_h: Vec<i32> = (0..m * ns).map(|e| ((e % ns) * m + e / ns) as i32).collect();
        let idx = gpu.alloc::<i32>(idx_h.len()).unwrap();
        idx.copy_from_host(&idx_h).unwrap();
        let w_h: Vec<f32> = r2r_lcg_vec(nq * m * ns, 0x92).iter().map(|x| x.abs()).collect();
        let w = gpu.alloc::<f32>(w_h.len()).unwrap();
        w.copy_from_host(&w_h).unwrap();
        let out = gpu.alloc::<f32>(4 * m * H).unwrap();
        out.copy_from_host(&vec![f32::from_bits(0x7fc0_0001); 4 * m * H]).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let o = out.as_mut_ptr();
            let rc = unsafe {
                ew0::laiath_mix_wsum_f32_mq_rows(src.as_ptr(), idx.as_ptr(), w.as_ptr(), (m * ns) as i32,
                    o, o.add(m * H), o.add(2 * m * H), o.add(3 * m * H), nq as i32, m as i32, ns as i32, H as i32)
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut h = vec![0f32; 4 * m * H];
            out.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_inkling2_r8 mix_wsum_mq m={m} ns={ns} nq={nq}: {R2R_RUNS} runs bit-exact");
    }
    // R1: rows 4096 and 13, inter 1152 (no tail) and 1160 (tail), SITU.
    for &(rows, inter) in &[(4096usize, 1152usize), (13, 1160)] {
        let gu_h: Vec<u16> = r2r_lcg_vec(rows * 2 * inter, 0xa1).iter().map(|x| ((x * 20.0).to_bits() >> 16) as u16).collect();
        let gu = gpu.alloc::<u16>(gu_h.len()).unwrap();
        gu.copy_from_host(&gu_h).unwrap();
        let out = gpu.alloc::<u16>(rows * inter).unwrap();
        out.copy_from_host(&vec![0x7fc1u16; rows * inter]).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                ew0::laiath_esimd_gated_act_bf16io_pk(gu.as_ptr(), gu.as_ptr().add(inter), out.as_mut_ptr(), rows as i32, inter as i32,
                    (2 * inter) as i32, ew0::GATED_ACT_SITU, 4.0, 25.0)
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut h = vec![0u16; rows * inter];
            out.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_inkling2_r8 gated_act_bf16io_pk rows={rows} inter={inter}: {R2R_RUNS} runs bit-exact");
    }
    println!("*** PASS *** r2r_inkling2_r8_prefill_glue");
}

// laiath_matvec_f32 ESIMD K-split fast path (ncols % 64 == 0; MiniCPM5 round 6
// router 160 x 2048). Output allocated once, never zeroed between runs.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_matvec_f32_ksplit() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(nrows, ncols) in &[(160usize, 2048usize), (32, 2048), (256, 2048), (128, 4096), (1, 2048), (7, 1088),
                                  (2304, 64), (13, 64), (1, 64)] {   // ncols == 64: rows-in-lanes path (S2 perf r1)
        let w = r2r_lcg_vec(nrows * ncols, 41 ^ nrows as u64);
        let x = r2r_lcg_vec(ncols, 42 ^ ncols as u64);
        let d_w = gpu.alloc::<f32>(w.len()).unwrap(); d_w.copy_from_host(&w).unwrap();
        let d_x = gpu.alloc::<f32>(ncols).unwrap(); d_x.copy_from_host(&x).unwrap();
        let d_out = gpu.alloc::<f32>(nrows).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { elementwise::laiath_matvec_f32(d_w.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32) };
            assert_eq!(rc, 0);
            let mut h = vec![0f32; nrows];
            d_out.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_matvec_f32_ksplit {nrows}x{ncols}: {R2R_RUNS} runs bit-exact");
    }
}

// Small decode GEMV K-split fast path (MiniCPM5 perf round 7): Q6_K SOA
// 2048x512 / 256x2048 (submit_q6k_soa_m1_ksplit). Random bytes for the quant
// planes, f16 scales drawn from a normal-number range. Output allocated once,
// never zeroed between runs.
fn r2r_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n).map(|_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u8
    }).collect()
}

fn r2r_f16_plane(nblk: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..nblk).flat_map(|_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let h = (((7 + (s >> 40) % 5) << 10) | ((s >> 20) & 0x3FF)) as u16;
        h.to_le_bytes()
    }).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q6k_small_ksplit() {
    r2r_q6k_ksplit_shapes("r2r_q6k_small_ksplit", &[(2048usize, 512usize, 0i32), (256, 2048, 0)]);
}

// WP-R5-G6 (S1 perf r5): the one shape the Q6K ksplit gate gained is down 2048x6144 (KS4). The lm_head-sized 130560x2048 and
// the tail rows (2053x6144, 4099x2048) are not gated: they run the fallback and serve as controls.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q6k_g6_ksplit_down_and_lm_head() {   // 130560x2048 + the lm_head caller flag is the WP-R6-LM <8,1> config since r6; kept here too
    r2r_q6k_ksplit_shapes("r2r_q6k_g6_ksplit", &[(2048usize, 6144usize, 0i32), (130560, 2048, dequant::Q6K_M1_FLAG_LM_HEAD),
                                                 (2053, 6144, 0), (4099, 2048, 0)]);
}

// WP-R6-LM (S1 perf r6): the Q6K lm_head config (<8,1>, taken only with the llama-arch lm_head caller flag) at 130560x2048 and at a
// tail shape (130561), plus fallback controls without the flag: 130560 (the same shape, unflagged), 130561, 248320 and 65535 at
// ncols 2048 (run-to-run bit equality). Output allocated once; every run to_bits-equal.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q6k_r6_lm_head_ksplit() {
    let lm = dequant::Q6K_M1_FLAG_LM_HEAD;
    r2r_q6k_ksplit_shapes("r2r_q6k_r6_lm_head_ksplit", &[(130560usize, 2048usize, lm), (130561, 2048, lm), (130560, 2048, 0),
                                                          (130561, 2048, 0), (248320, 2048, 0), (65535, 2048, 0)]);
}

// WP-R5-G4 (S1 perf r5): Q4_K SoA m=1 q4kk K-split configs at the three MiniCPM5 decode shapes (6144x2048 KS2, 2048x2048 KS2,
// 2048x6144 KS4). Output allocated once and NaN-prefilled; every run must match to_bits.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4k_g4_ksplit_decode_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(nrows, ncols) in &[(6144usize, 2048usize), (2048, 2048), (2048, 6144)] {
        let nblk = nrows * ncols / Q4K_QK_K;
        let up = |h: &[u8]| { let d = gpu.alloc::<u8>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
        let (dd, dm) = (up(&r2r_f16_plane(nblk, 71)), up(&r2r_f16_plane(nblk, 72)));
        let (ds, dq) = (up(&r2r_bytes(nblk * 12, 73)), up(&r2r_bytes(nblk * 128, 74)));
        let x = r2r_lcg_vec(ncols, 75 ^ nrows as u64);
        let d_x = gpu.alloc::<f32>(ncols).unwrap(); d_x.copy_from_host(&x).unwrap();
        let d_out = gpu.alloc::<f32>(nrows).unwrap();
        d_out.copy_from_host(&vec![f32::NAN; nrows]).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                dd.as_ptr(), dm.as_ptr(), ds.as_ptr(), dq.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32) };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut h = vec![0f32; nrows];
            d_out.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_q4k_g4_ksplit {nrows}x{ncols}: {R2R_RUNS} runs bit-exact");
    }
}

/// `flags`: caller-role word of the `_ex` entry (0 = the role-free entry).
fn r2r_q6k_ksplit_shapes(tag: &str, shapes: &[(usize, usize, i32)]) {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(nrows, ncols, flags) in shapes {
        let nblk = nrows * ncols / Q4K_QK_K;
        let up = |h: &[u8]| { let d = gpu.alloc::<u8>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
        let (dl, dh) = (up(&r2r_bytes(nblk * 128, 81)), up(&r2r_bytes(nblk * 64, 82)));
        let (ds, dd) = (up(&r2r_bytes(nblk * 16, 83)), up(&r2r_f16_plane(nblk, 84)));
        let x = r2r_lcg_vec(ncols, 85 ^ nrows as u64);
        let d_x = gpu.alloc::<f32>(ncols).unwrap(); d_x.copy_from_host(&x).unwrap();
        let d_out = gpu.alloc::<f32>(nrows).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(
                dl.as_ptr(), dh.as_ptr(), ds.as_ptr(), dd.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32, flags) };
            assert_eq!(rc, 0);
            let mut h = vec![0f32; nrows];
            d_out.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("{tag} {nrows}x{ncols} flags={flags}: {R2R_RUNS} runs bit-exact");
    }
}

// MiniCPM5 FA decode (32/2/128, paged) with the chunk-parallel phase-2
// reducer (submit_multiq_phase2_split_lgrf, perf round 7). seq_q 1 and 4,
// attend_len 8192 at cs 256 (32 chunks) and 1000 at cs 128 (8 chunks < NT:
// threads with no chunk). part_* and dst allocated once, never zeroed.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_minicpm5_fa_decode_phase2_split() {
    use laiath_kernels::attention;
    const HQ: usize = 32;
    const HKV: usize = 2;
    const HD: usize = 128;
    const PAGE: usize = 64;
    let gpu = GpuDevice::init().expect("GPU init");
    for &(attend_len, cs, seq_q, qhpt) in &[(8192usize, 256i32, 1usize, 2i32), (8192, 256, 4, 4), (1000, 128, 1, 2)] {
        let n_pages = attend_len.div_ceil(PAGE);
        let pool = n_pages * PAGE * HKV * HD;
        // bf16 bits of values in about [-0.25, 0.25): sign | exponent 0x7C..0x7D | mantissa.
        let kv_bits = |seed: u64| -> Vec<u16> {
            r2r_bytes(pool * 2, seed).chunks(2)
                .map(|b| ((b[0] as u16 & 0x80) << 8) | (0x3E00 + ((b[1] as u16) & 0x7F) + ((b[0] as u16 & 1) << 7)))
                .collect()
        };
        let up16 = |h: &[u16]| { let d = gpu.alloc::<u16>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
        let (d_k, d_v) = (up16(&kv_bits(91)), up16(&kv_bits(92)));
        let bt: Vec<i32> = (0..n_pages as i32).rev().collect();
        let d_bt = gpu.alloc::<i32>(bt.len()).unwrap(); d_bt.copy_from_host(&bt).unwrap();
        let q = r2r_lcg_vec(seq_q * HQ * HD, 93 ^ attend_len as u64);
        let d_q = gpu.alloc::<f32>(q.len()).unwrap(); d_q.copy_from_host(&q).unwrap();
        let chunk_num = attend_len.div_ceil(cs as usize);
        let d_po = gpu.alloc::<f32>(chunk_num * seq_q * HQ * HD).unwrap();
        let d_pm = gpu.alloc::<f32>(chunk_num * seq_q * HQ).unwrap();
        let d_pl = gpu.alloc::<f32>(chunk_num * seq_q * HQ).unwrap();
        let d_out = gpu.alloc::<f32>(seq_q * HQ * HD).unwrap();
        let pos_start = (attend_len - seq_q) as i32;
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                seq_q as i32, (n_pages * PAGE) as i32, HQ as i32, HKV as i32, HD as i32,
                1.0 / (HD as f32).sqrt(), pos_start, qhpt, cs, cs,
                d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE as i32, 0, 0) };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut h = vec![0f32; seq_q * HQ * HD];
            d_out.copy_to_host(&mut h).unwrap();
            assert!(h.iter().all(|v| v.is_finite()));
            h.iter().flat_map(|v| v.to_le_bytes()).collect()
        });
        println!("r2r_minicpm5_fa_decode_phase2_split L={attend_len} cs={cs} seq_q={seq_q}: {R2R_RUNS} runs bit-exact");
    }
}

// ---------------------------------------------------------------------------
// laiath_esimd_gqa_nc_native_hd128 (MiniCPM5 DSpark draft, n_q 32 / n_kv 2 /
// hd 128): split-KV phase 1 + fixed-order phase-2 merge, no atomics. Strided
// production layout (kv_head_stride = 12296*128), dst NOT re-zeroed between runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gqa_nc_native_hd128_dspark_draft() {
    use laiath_kernels::attention;
    let _guard = GQA_NC_HD128_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    const HD: usize = 128;
    const NQ: usize = 32;
    const NKV: usize = 2;
    const ROWS: usize = 12296;
    const KVS: usize = ROWS * HD;
    let kv_n = NKV * KVS;
    let k: Vec<u16> = (0..kv_n).map(|i| ((i as f32 * 0.000_073).cos().to_bits() >> 16) as u16).collect();
    let v: Vec<u16> = (0..kv_n).map(|i| ((i as f32 * 0.000_211).sin().to_bits() >> 16) as u16).collect();
    let d_k = gpu.alloc::<u16>(kv_n).expect("alloc k");
    let d_v = gpu.alloc::<u16>(kv_n).expect("alloc v");
    d_k.copy_from_host(&k).expect("h2d k");
    d_v.copy_from_host(&v).expect("h2d v");
    let scale = 1.0 / (HD as f32).sqrt();
    for &(seq_q, seq_k, ws) in &[(7usize, 6045usize, ROWS - 6045), (7, 3482, 100), (8, 37, 5), (1, 129, 0)] {
        let n = NQ * seq_q * HD;
        let q: Vec<u16> = (0..n).map(|i| ((i as f32 * 0.000_137).sin().to_bits() >> 16) as u16).collect();
        let d_q = gpu.alloc::<u16>(n).expect("alloc q");
        d_q.copy_from_host(&q).expect("h2d q");
        let d_dst = gpu.alloc::<f32>(n).expect("alloc dst");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_gqa_nc_native_hd128(
                    d_q.as_ptr(), d_k.as_ptr().add(ws * HD), d_v.as_ptr().add(ws * HD), d_dst.as_mut_ptr(),
                    seq_q as i32, seq_k as i32, NQ as i32, NKV as i32, HD as i32, scale, KVS as i64,
                )
            };
            assert_eq!(rc, 0, "laiath_esimd_gqa_nc_native_hd128 rc={rc}");
            gpu.sync();
            let mut h = vec![0f32; n];
            d_dst.copy_to_host(&mut h).expect("d2h dst");
            assert!(h.iter().all(|x| x.is_finite()));
            h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
        });
        println!("r2r_gqa_nc_native_hd128 seq_q={seq_q} seq_k={seq_k}: {R2R_RUNS} runs bit-exact");
    }
}

// ---------------------------------------------------------------------------
// Router matvec (the KD-13 tile was dropped, d-q4e-kd13-drop): main's laiath_matvec_f32 (m = 1),
// laiath_matvec_f32_batched and laiath_matvec_f32_batched_dual at the served qwen4exp shapes
// (decode 513 x 2560 m = 1, prefill 512 x 2560 m = 2048) plus m = 7 / dual and a 2561-col tail
// shape. Output buffers allocated once and never zeroed; 2 unrelated dispatches between runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_kd13_router_matvec() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mk = |n: usize, a: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32 * a).sin())).collect() };
    let d_il_in = gpu.alloc::<f32>(64).expect("alloc interleave in");
    let d_il_out = gpu.alloc::<f32>(64).expect("alloc interleave out");
    d_il_in.copy_from_host(&(0..64).map(|i| i as f32).collect::<Vec<_>>()).expect("h2d interleave");
    // (entry, m, nrows, ncols)
    for &(entry, m, nrows, ncols) in &[
        ("m1", 1usize, 513usize, 2560usize),
        ("m1", 1, 513, 2561),
        ("batched", 2048, 512, 2560),
        ("batched", 7, 512, 2561),
        ("dual", 7, 512, 2560),
    ] {
        let d_w0 = gpu.alloc::<f32>(nrows * ncols).expect("alloc w0");
        let d_w1 = gpu.alloc::<f32>(nrows * ncols).expect("alloc w1");
        let d_x = gpu.alloc::<f32>(m * ncols).expect("alloc x");
        d_w0.copy_from_host(&mk(nrows * ncols, 0.000_137)).expect("h2d w0");
        d_w1.copy_from_host(&mk(nrows * ncols, 0.000_291)).expect("h2d w1");
        d_x.copy_from_host(&mk(m * ncols, 0.000_073)).expect("h2d x");
        let halves = if entry == "dual" { 2 } else { 1 };
        // Output allocated ONCE; NOT zeroed (residue preserved).
        let d_out = gpu.alloc::<f32>(halves * m * nrows).expect("alloc out");
        println!("  kd13 {entry} m={m} nrows={nrows} ncols={ncols}");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                elementwise::laiath_matvec_f32(d_il_in.as_ptr(), d_il_in.as_ptr(), d_il_out.as_mut_ptr(), 1, 64);
                elementwise::laiath_matvec_f32(d_il_in.as_ptr(), d_il_in.as_ptr(), d_il_out.as_mut_ptr(), 1, 64);
                let rc = match entry {
                    "m1" => elementwise::laiath_matvec_f32(d_w0.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32),
                    "batched" => elementwise::laiath_matvec_f32_batched(d_w0.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), m as i32, nrows as i32, ncols as i32),
                    _ => elementwise::laiath_matvec_f32_batched_dual(
                        d_w0.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), d_out.as_mut_ptr().add(m * nrows),
                        m as i32, nrows as i32, ncols as i32),
                };
                assert_eq!(rc, 0, "kd13 {entry} rc={rc}");
            }
            gpu.sync();
            let mut h = vec![0f32; halves * m * nrows];
            d_out.copy_to_host(&mut h).expect("d2h out");
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  kd13 {entry} m={m}: PASS (bit-exact x{R2R_RUNS})");
    }
    println!("*** PASS (KD-13 router matvec R2R) ***");
}

// ---------------------------------------------------------------------------
// KD-12b MoE decode (kd/KD-12b-design.md): K2 `laiath_esimd_moe_gate_up_swiglu_iq_grouped`
// (default path, gate dtypes 22 / 16 / 29) then K1 `laiath_esimd_dequant_matvec_q2_0_scattered_m`
// on K2's output, at the served qwen4exp decode shape (640 x 2560, k = 10, chunks {i, 0, i, 1}),
// C-A2 slot records (gate | up | down) at the served stride 1511424 in a 16-slot table, with the
// table in VRAM, in host USM, and mixed (2 of the 10 slots in host USM). Bit-exact across R2R_RUNS runs
// and across the three placements; outputs never zeroed between runs. Prints a hash per dtype
// (KD12B-HASH) for the base-vs-head binary comparison.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_kd12b_moe_decode() {
    use laiath_kernels::dequant_iq2::laiath_esimd_moe_gate_up_swiglu_iq_grouped;
    use laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0_scattered_m;
    use laiath_kernels::gpu::{DeviceBuffer, HostBuffer};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const SLOT: usize = 1_511_424;
    const N_SLOTS: usize = 16;
    const N_FF: usize = 640;
    const HID: usize = 2560;
    const K: usize = 10;
    let used: [usize; K] = [15, 0, 3, 7, 9, 11, 12, 13, 14, 2];
    let host_in_mixed = [3usize, 12];
    let mut st = 0x12B_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    // Random bytes with every block scale a finite normal fp16 (|d| in 2^-7..2^-3).
    let mut gen_w = |n: usize, bb: usize, iq1m: bool| -> Vec<u8> {
        let mut w: Vec<u8> = (0..n).map(|_| next() as u8).collect();
        for blk in w.chunks_mut(bb) {
            if iq1m {
                blk[55] = (blk[55] & 0x8F) | 0x20;
            } else {
                blk[1] = (blk[1] & 0x83) | 0x20;
            }
        }
        w
    };
    let fnv = |b: &[u8]| -> u64 { b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3)) };
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    let chunks: Vec<i32> = (0..K as i32).flat_map(|i| [i, 0, i, 1]).collect();
    let dc = gpu.alloc::<i32>(chunks.len()).unwrap();
    dc.copy_from_host(&chunks).unwrap();
    let x: Vec<f32> = (0..HID).map(|i| ((i as f32 * 0.000_731).sin())).collect();
    let dx = gpu.alloc::<f32>(HID).unwrap();
    dx.copy_from_host(&x).unwrap();
    let gu = gpu.alloc::<f32>(K * N_FF).unwrap(); // never zeroed
    let dn = gpu.alloc::<f32>(K * HID).unwrap(); // never zeroed
    let vtab = gpu.alloc::<u8>(N_SLOTS * SLOT).unwrap();
    let htab = HostBuffer::new(N_SLOTS * SLOT).expect("malloc_host");
    let q2_bytes = HID * N_FF / 64 * 18;
    for &(dtype, name, bb) in &[(22u32, "IQ2_S", 82usize), (16, "IQ2_XXS", 66), (29, "IQ1_M", 56)] {
        let iq_bytes = N_FF * HID / 256 * bb;
        for s in 0..N_SLOTS {
            let mut r = gen_w(2 * iq_bytes, bb, dtype == 29);
            r.extend_from_slice(&gen_w(q2_bytes, 18, false));
            let d: DeviceBuffer<u8> = DeviceBuffer::borrow_bytes(&vtab, s * SLOT, r.len());
            d.copy_from_host(&r).unwrap();
            unsafe { htab.write(s * SLOT, &r); }
        }
        let (vb, hb) = (vtab.as_ptr() as u64, htab.as_ptr() as u64);
        let mut outs: Vec<(&str, Vec<u8>)> = Vec::new();
        for place in ["vram", "host", "mixed"] {
            let base: Vec<u64> = used.iter().map(|&s| {
                let host = place == "host" || (place == "mixed" && host_in_mixed.contains(&s));
                (if host { hb } else { vb }) + (s * SLOT) as u64
            }).collect();
            let mk = |off: usize| -> DeviceBuffer<u64> {
                let v: Vec<u64> = base.iter().map(|&p| p + off as u64).collect();
                let d = gpu.alloc::<u64>(K).unwrap();
                d.copy_from_host(&v).unwrap();
                d
            };
            let (dg, du, dd) = (mk(0), mk(iq_bytes), mk(2 * iq_bytes));
            let mut launch = || -> Vec<u8> {
                unsafe {
                    let rc = laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype as i32, dg.as_ptr() as *const *const u8,
                        du.as_ptr() as *const *const u8, dc.as_ptr(), K as i32, dx.as_ptr(), gu.as_mut_ptr(),
                        N_FF as i32, HID as i32);
                    assert_eq!(rc, 0, "{name} {place} k2 rc");
                    let rc = laiath_esimd_dequant_matvec_q2_0_scattered_m(dd.as_ptr() as *const *const u8, gu.as_ptr(),
                        dn.as_mut_ptr(), HID as i32, N_FF as i32, K as i32, 1);
                    assert_eq!(rc, 0, "{name} {place} k1 rc");
                }
                gpu.sync();
                let mut a = vec![0f32; K * N_FF];
                let mut b = vec![0f32; K * HID];
                gu.copy_to_host(&mut a).unwrap();
                dn.copy_to_host(&mut b).unwrap();
                assert!(a.iter().chain(b.iter()).all(|v| v.is_finite()), "{name} {place}: non-finite output");
                let mut o = to_bytes(&a);
                o.extend_from_slice(&to_bytes(&b));
                o
            };
            r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
            outs.push((place, launch()));
        }
        assert_eq!(outs[0].1, outs[1].1, "{name}: vram vs host outputs differ");
        assert_eq!(outs[0].1, outs[2].1, "{name}: vram vs mixed outputs differ");
        let split = K * N_FF * 4;
        println!("KD12B-HASH dtype={name} gate_up={:016x} down={:016x}", fnv(&outs[0].1[..split]), fnv(&outs[0].1[split..]));
        println!("  kd12b {name}: PASS (bit-exact x{R2R_RUNS}, vram == host == mixed)");
    }
    println!("*** PASS (KD-12b MoE decode R2R) ***");
}

// ---------------------------------------------------------------------------
// GV2 (task 12-11-qwen38-flash-iq2-mtp perf round): m-row verify gate/up entry
// `laiath_esimd_moe_gate_up_swiglu_iq_rows` (cross-row expert dedup in the kernel), m = 3 rows x
// k = 10 at the served qwen4exp shape (640 x 2560) and slot stride 1511424, rows 1 and 2 sharing 4
// of row 0's experts, slot table in VRAM, host USM and mixed. Bit-exact across R2R_RUNS runs (output never
// zeroed between runs), vram == host == mixed, and every row == the decode entry over that row.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_gv2_moe_gate_up_rows() {
    use laiath_kernels::dequant_iq2::{laiath_esimd_moe_gate_up_swiglu_iq_grouped, laiath_esimd_moe_gate_up_swiglu_iq_rows};
    use laiath_kernels::gpu::{DeviceBuffer, HostBuffer};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const SLOT: usize = 1_511_424;
    const N_SLOTS: usize = 16;
    const N_FF: usize = 640;
    const HID: usize = 2560;
    const K: usize = 10;
    const M: usize = 3;
    let sel: [[usize; K]; M] = [
        [15, 0, 3, 7, 9, 11, 12, 13, 14, 2],
        [1, 3, 4, 5, 0, 6, 12, 8, 10, 15],
        [9, 8, 13, 6, 4, 1, 5, 10, 12, 2],
    ];
    let host_in_mixed = [3usize, 12, 4];
    let mut st = 0x6202_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut gen_w = |n: usize, bb: usize, iq1m: bool| -> Vec<u8> {
        let mut w: Vec<u8> = (0..n).map(|_| next() as u8).collect();
        for blk in w.chunks_mut(bb) {
            if iq1m { blk[55] = (blk[55] & 0x8F) | 0x20; } else { blk[1] = (blk[1] & 0x83) | 0x20; }
        }
        w
    };
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    let vch: Vec<i32> = (0..(M * K) as i32).flat_map(|p| [p, p / K as i32, p, 1]).collect();
    let dch = gpu.alloc::<i32>(vch.len()).unwrap();
    let dec: Vec<i32> = (0..K as i32).flat_map(|i| [i, 0, i, 1]).collect();
    let ddec = gpu.alloc::<i32>(dec.len()).unwrap();
    dch.copy_from_host(&vch).unwrap();
    ddec.copy_from_host(&dec).unwrap();
    let x: Vec<f32> = (0..M * HID).map(|i| ((i as f32 * 0.000_731).sin())).collect();
    let dx = gpu.alloc::<f32>(M * HID).unwrap();
    dx.copy_from_host(&x).unwrap();
    let gu = gpu.alloc::<f32>(M * K * N_FF).unwrap(); // never zeroed
    let gd = gpu.alloc::<f32>(K * N_FF).unwrap();
    let vtab = gpu.alloc::<u8>(N_SLOTS * SLOT).unwrap();
    let htab = HostBuffer::new(N_SLOTS * SLOT).expect("malloc_host");
    for &(dtype, name, bb) in &[(22u32, "IQ2_S", 82usize), (16, "IQ2_XXS", 66), (29, "IQ1_M", 56)] {
        let iq_bytes = N_FF * HID / 256 * bb;
        for s in 0..N_SLOTS {
            let r = gen_w(2 * iq_bytes, bb, dtype == 29);
            let d: DeviceBuffer<u8> = DeviceBuffer::borrow_bytes(&vtab, s * SLOT, r.len());
            d.copy_from_host(&r).unwrap();
            unsafe { htab.write(s * SLOT, &r); }
        }
        let (vb, hb) = (vtab.as_ptr() as u64, htab.as_ptr() as u64);
        let mut outs: Vec<(&str, Vec<u8>)> = Vec::new();
        for place in ["vram", "host", "mixed"] {
            let base: Vec<u64> = sel.iter().flatten().map(|&s| {
                let host = place == "host" || (place == "mixed" && host_in_mixed.contains(&s));
                (if host { hb } else { vb }) + (s * SLOT) as u64
            }).collect();
            let up: Vec<u64> = base.iter().map(|&p| p + iq_bytes as u64).collect();
            let (dg, du) = (gpu.alloc::<u64>(M * K).unwrap(), gpu.alloc::<u64>(M * K).unwrap());
            dg.copy_from_host(&base).unwrap();
            du.copy_from_host(&up).unwrap();
            let mut launch = || -> Vec<u8> {
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_rows(dtype as i32, dg.as_ptr() as *const *const u8,
                        du.as_ptr() as *const *const u8, dch.as_ptr(), M as i32, K as i32, dx.as_ptr(), gu.as_mut_ptr(),
                        N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0, "{name} {place} rows rc");
                gpu.sync();
                let mut a = vec![0f32; M * K * N_FF];
                gu.copy_to_host(&mut a).unwrap();
                assert!(a.iter().all(|v| v.is_finite()), "{name} {place}: non-finite output");
                to_bytes(&a)
            };
            r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
            let o = launch();
            // Every row == the decode entry over that row's slots (the AR path).
            for r in 0..M {
                let rc = unsafe {
                    laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype as i32,
                        (dg.as_ptr() as *const u64).add(r * K) as *const *const u8,
                        (du.as_ptr() as *const u64).add(r * K) as *const *const u8, ddec.as_ptr(), K as i32,
                        dx.as_ptr().add(r * HID), gd.as_mut_ptr(), N_FF as i32, HID as i32)
                };
                assert_eq!(rc, 0, "{name} {place} decode rc");
                gpu.sync();
                let mut b = vec![0f32; K * N_FF];
                gd.copy_to_host(&mut b).unwrap();
                assert_eq!(to_bytes(&b)[..], o[r * K * N_FF * 4..(r + 1) * K * N_FF * 4], "{name} {place} row {r}: rows != decode");
            }
            outs.push((place, o));
        }
        assert_eq!(outs[0].1, outs[1].1, "{name}: vram vs host outputs differ");
        assert_eq!(outs[0].1, outs[2].1, "{name}: vram vs mixed outputs differ");
        println!("  gv2 rows {name}: PASS (bit-exact x{R2R_RUNS}, vram == host == mixed, rows == decode)");
    }
    println!("*** PASS (GV2 rows gate/up R2R) ***");
}

// ---------------------------------------------------------------------------
// QD2 + RT2 (task 12-11-qwen38-flash-iq2-mtp perf round): MoE down (Q2_0 2560 x 640) over m = 3
// verify rows x k = 10 slots with 4 experts shared across rows (cross-slot dedup in
// `laiath_esimd_dequant_matvec_q2_0_scattered_m`), slot table in VRAM, host USM and mixed; the
// RT2 router (`laiath_matvec_f32_batched_rt2`, 513 x 2560, M = 3) and the m-row top-k
// (`laiath_top_k_softmax_rows`, n = 512, k = 10, stride 513). Bit-exact across R2R_RUNS runs (outputs
// never zeroed between runs), vram == host == mixed, every down row == the decode call over that
// row, router == `laiath_matvec_f32_batched`, top-k rows == per-row `laiath_top_k_softmax`.
// QD2 is default OFF (KD-12 serves): the test sets `LAIATH_QD2=1` itself (Linux; BLOCKED on Windows).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qd2_down_rows_rt2_router() {
    use laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0_scattered_m as scattered;
    use laiath_kernels::elementwise::{laiath_matvec_f32_batched_rt2, laiath_top_k_softmax, laiath_top_k_softmax_rows};
    use laiath_kernels::gpu::{DeviceBuffer, HostBuffer};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    // MED-2 (review 67c00b086): QD2 is default OFF, so this test opts it in for its own duration
    // (restored on drop; single-threaded run). Windows: set_var does not reach the kernel DLL getenv.
    struct Qd2On(Option<String>);
    impl Drop for Qd2On {
        #[allow(unused_unsafe)]
        fn drop(&mut self) {
            // SAFETY: --test-threads=1; the kernel entry reads LAIATH_QD2 per call.
            unsafe {
                match &self.0 {
                    Some(v) => std::env::set_var("LAIATH_QD2", v),
                    None => std::env::remove_var("LAIATH_QD2"),
                }
            }
        }
    }
    let _qd2 = Qd2On(std::env::var("LAIATH_QD2").ok());
    #[allow(unused_unsafe)]
    // SAFETY: as above.
    unsafe { std::env::set_var("LAIATH_QD2", "1") };
    if cfg!(windows) {
        println!("QD2 BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv (KD-12 ran)");
    }
    const SLOT: usize = 1_511_424;
    const N_SLOTS: usize = 16;
    const HID: usize = 2560;
    const FF: usize = 640;
    const EXP_B: usize = HID * FF / 64 * 18;
    const K: usize = 10;
    const M: usize = 3;
    let sel: [[usize; K]; M] = [
        [15, 0, 3, 7, 9, 11, 12, 13, 14, 2],
        [1, 3, 4, 5, 0, 6, 12, 8, 10, 15],
        [9, 8, 13, 6, 4, 1, 5, 10, 12, 2],
    ];
    let host_in_mixed = [3usize, 12, 4];
    let mut st = 0x0D2_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    let vtab = gpu.alloc::<u8>(N_SLOTS * SLOT).unwrap();
    let htab = HostBuffer::new(N_SLOTS * SLOT).expect("malloc_host");
    for s in 0..N_SLOTS {
        let mut w: Vec<u8> = (0..EXP_B).map(|_| next() as u8).collect();
        for blk in w.chunks_mut(18) { blk[1] = (blk[1] & 0x83) | 0x20; } // finite normal fp16 d
        let d: DeviceBuffer<u8> = DeviceBuffer::borrow_bytes(&vtab, s * SLOT, w.len());
        d.copy_from_host(&w).unwrap();
        unsafe { htab.write(s * SLOT, &w); }
    }
    let x: Vec<f32> = (0..M * K * FF).map(|i| (i as f32 * 0.000_731).sin()).collect();
    let dx = gpu.alloc::<f32>(M * K * FF).unwrap();
    dx.copy_from_host(&x).unwrap();
    let dout = gpu.alloc::<f32>(M * K * HID).unwrap(); // never zeroed
    let dref = gpu.alloc::<f32>(K * HID).unwrap();
    let (vb, hb) = (vtab.as_ptr() as u64, htab.as_ptr() as u64);
    let mut outs: Vec<Vec<u8>> = Vec::new();
    for place in ["vram", "host", "mixed"] {
        let p: Vec<u64> = sel.iter().flatten().map(|&s| {
            let host = place == "host" || (place == "mixed" && host_in_mixed.contains(&s));
            (if host { hb } else { vb }) + (s * SLOT) as u64
        }).collect();
        let dp = gpu.alloc::<u64>(M * K).unwrap();
        dp.copy_from_host(&p).unwrap();
        let mut launch = || -> Vec<u8> {
            let rc = unsafe {
                scattered(dp.as_ptr() as *const *const u8, dx.as_ptr(), dout.as_mut_ptr(), HID as i32, FF as i32, 1, (M * K) as i32)
            };
            assert_eq!(rc, 0, "{place} rows rc");
            gpu.sync();
            let mut a = vec![0f32; M * K * HID];
            dout.copy_to_host(&mut a).unwrap();
            assert!(a.iter().all(|v| v.is_finite()), "{place}: non-finite output");
            to_bytes(&a)
        };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
        let o = launch();
        for r in 0..M {
            let rc = unsafe {
                scattered((dp.as_ptr() as *const u64).add(r * K) as *const *const u8, dx.as_ptr().add(r * K * FF), dref.as_mut_ptr(),
                    HID as i32, FF as i32, K as i32, 1)
            };
            assert_eq!(rc, 0, "{place} decode rc");
            gpu.sync();
            let mut b = vec![0f32; K * HID];
            dref.copy_to_host(&mut b).unwrap();
            assert_eq!(to_bytes(&b)[..], o[r * K * HID * 4..(r + 1) * K * HID * 4], "{place} row {r}: rows != decode");
        }
        outs.push(o);
    }
    assert_eq!(outs[0], outs[1], "down: vram vs host outputs differ");
    assert_eq!(outs[0], outs[2], "down: vram vs mixed outputs differ");
    println!("  qd2 down rows: PASS (bit-exact x{R2R_RUNS}, vram == host == mixed, rows == decode)");

    // RT2 router M = 3 and top-k rows.
    const NR: usize = 513;
    let w: Vec<f32> = (0..NR * HID).map(|i| ((i as f32) * 0.000_173).cos() * 0.05).collect();
    let xr: Vec<f32> = (0..M * HID).map(|i| ((i as f32) * 0.000_911).sin()).collect();
    let (dw, dxr) = (gpu.alloc::<f32>(NR * HID).unwrap(), gpu.alloc::<f32>(M * HID).unwrap());
    dw.copy_from_host(&w).unwrap();
    dxr.copy_from_host(&xr).unwrap();
    let dlg = gpu.alloc::<f32>(M * NR).unwrap(); // never zeroed
    let mut launch_r = || -> Vec<u8> {
        let rc = unsafe { laiath_matvec_f32_batched_rt2(dw.as_ptr(), dxr.as_ptr(), dlg.as_mut_ptr(), M as i32, NR as i32, HID as i32) };
        assert_eq!(rc, 0, "rt2 rc");
        gpu.sync();
        let mut a = vec![0f32; M * NR];
        dlg.copy_to_host(&mut a).unwrap();
        to_bytes(&a)
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch_r);
    let rt = launch_r();
    let dlg_old = gpu.alloc::<f32>(M * NR).unwrap();
    assert_eq!(unsafe { elementwise::laiath_matvec_f32_batched(dw.as_ptr(), dxr.as_ptr(), dlg_old.as_mut_ptr(), M as i32, NR as i32, HID as i32) }, 0);
    gpu.sync();
    let mut old = vec![0f32; M * NR];
    dlg_old.copy_to_host(&mut old).unwrap();
    assert_eq!(to_bytes(&old), rt, "rt2 router != laiath_matvec_f32_batched");
    let (di, dwt) = (gpu.alloc::<i32>(M * K).unwrap(), gpu.alloc::<f32>(M * K).unwrap()); // never zeroed
    let mut launch_t = || -> Vec<u8> {
        let rc = unsafe { laiath_top_k_softmax_rows(dlg.as_ptr(), NR as i32, di.as_mut_ptr(), dwt.as_mut_ptr(), 512, K as i32, M as i32) };
        assert_eq!(rc, 0, "top-k rows rc");
        gpu.sync();
        let mut i = vec![0i32; M * K];
        let mut v = vec![0f32; M * K];
        di.copy_to_host(&mut i).unwrap();
        dwt.copy_to_host(&mut v).unwrap();
        let mut b: Vec<u8> = i.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.extend(to_bytes(&v));
        b
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch_t);
    let tk = launch_t();
    let (ri, rw) = (gpu.alloc::<i32>(M * K).unwrap(), gpu.alloc::<f32>(M * K).unwrap());
    for r in 0..M {
        let rc = unsafe { laiath_top_k_softmax(dlg.as_ptr().add(r * NR), ri.as_mut_ptr().add(r * K), rw.as_mut_ptr().add(r * K), 512, K as i32) };
        assert_eq!(rc, 0);
    }
    gpu.sync();
    let mut i = vec![0i32; M * K];
    let mut v = vec![0f32; M * K];
    ri.copy_to_host(&mut i).unwrap();
    rw.copy_to_host(&mut v).unwrap();
    let mut b: Vec<u8> = i.iter().flat_map(|x| x.to_le_bytes()).collect();
    b.extend(to_bytes(&v));
    assert_eq!(b, tk, "top-k rows != per-row laiath_top_k_softmax");
    println!("  rt2 router + top-k rows: PASS (bit-exact x{R2R_RUNS}, == decode kernels)");
    println!("*** PASS (QD2 down rows + RT2 router R2R) ***");
}

// ---------------------------------------------------------------------------
// KD1 (task 12-11-qwen38-flash-iq2-mtp, scope/kd1-head-moe.md): qwen4exp MTP head MoE, Q2_0
// experts in the Strata fused layout (gate_up [E, 1280, 2560], down [E, 2560, 640]): gate/up via
// `laiath_esimd_moe_gate_up_swiglu_iq_grouped(dtype = 42)` then down via
// `laiath_esimd_dequant_matvec_q2_0_scattered_m`, rows m = 1..5 (chunks {i, t, t*k + i, 1}),
// k = 10 of a 16-expert table. Bit-exact across R2R_RUNS launches into never-zeroed outputs.
// Timing line (information): Q2_0 gate/up vs the IQ2_S K2 default at the same shape.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_kd1_q2_0_head_moe_rows() {
    use laiath_kernels::dequant_iq2::laiath_esimd_moe_gate_up_swiglu_iq_grouped as grouped;
    use laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0_scattered_m;
    use laiath_kernels::gpu::DeviceBuffer;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const FF: usize = 640;
    const HID: usize = 2560;
    const K: usize = 10;
    const E_TAB: usize = 16;
    const GU_EXP: usize = 2 * FF * (HID / 64) * 18; // 921600
    const DN_EXP: usize = HID * (FF / 64) * 18; // 460800
    let used: [usize; K] = [15, 0, 3, 7, 9, 11, 12, 13, 14, 2];
    let mut st = 0x0D1_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut gen_q2 = |n: usize| -> Vec<u8> {
        let mut w: Vec<u8> = (0..n).map(|_| next() as u8).collect();
        for blk in w.chunks_mut(18) {
            blk[1] = (blk[1] & 0x83) | 0x20; // finite normal fp16 d, |d| in 2^-7..2^-3
        }
        w
    };
    let d_gu = gpu.alloc::<u8>(E_TAB * GU_EXP).unwrap();
    let d_dn = gpu.alloc::<u8>(E_TAB * DN_EXP).unwrap();
    d_gu.copy_from_host(&gen_q2(E_TAB * GU_EXP)).unwrap();
    d_dn.copy_from_host(&gen_q2(E_TAB * DN_EXP)).unwrap();
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    let (gb, db) = (d_gu.as_ptr() as u64, d_dn.as_ptr() as u64);
    let tab = |m: usize, base: u64, stride: usize, off: usize| -> DeviceBuffer<u64> {
        let v: Vec<u64> = (0..m).flat_map(|_| used.iter().map(move |&e| base + (e * stride + off) as u64)).collect();
        let d = gpu.alloc::<u64>(m * K).unwrap();
        d.copy_from_host(&v).unwrap();
        d
    };
    for m in 1..=5usize {
        let (dg, du, dd) = (tab(m, gb, GU_EXP, 0), tab(m, gb, GU_EXP, GU_EXP / 2), tab(m, db, DN_EXP, 0));
        let chunks: Vec<i32> = (0..m).flat_map(|t| (0..K).flat_map(move |i| [i as i32, t as i32, (t * K + i) as i32, 1])).collect();
        let dc = gpu.alloc::<i32>(chunks.len()).unwrap();
        dc.copy_from_host(&chunks).unwrap();
        let x: Vec<f32> = (0..m * HID).map(|i| (i as f32 * 0.000_731).sin()).collect();
        let dx = gpu.alloc::<f32>(m * HID).unwrap();
        dx.copy_from_host(&x).unwrap();
        let gu = gpu.alloc::<f32>(m * K * FF).unwrap(); // never zeroed
        let dn = gpu.alloc::<f32>(m * K * HID).unwrap(); // never zeroed
        let mut launch = || -> Vec<u8> {
            unsafe {
                // Gate/up ptr tables hold one entry per expert i (slot = chunk's i); down uses m*K slots.
                let rc = grouped(42, dg.as_ptr() as *const *const u8, du.as_ptr() as *const *const u8, dc.as_ptr(),
                    (m * K) as i32, dx.as_ptr(), gu.as_mut_ptr(), FF as i32, HID as i32);
                assert_eq!(rc, 0, "kd1 gate/up rc m={m}");
                let rc = laiath_esimd_dequant_matvec_q2_0_scattered_m(dd.as_ptr() as *const *const u8, gu.as_ptr(),
                    dn.as_mut_ptr(), HID as i32, FF as i32, K as i32, m as i32);
                assert_eq!(rc, 0, "kd1 down rc m={m}");
            }
            gpu.sync();
            let mut a = vec![0f32; m * K * FF];
            let mut b = vec![0f32; m * K * HID];
            gu.copy_to_host(&mut a).unwrap();
            dn.copy_to_host(&mut b).unwrap();
            assert!(a.iter().chain(b.iter()).all(|v| v.is_finite()), "kd1 m={m}: non-finite output");
            let mut o = to_bytes(&a);
            o.extend_from_slice(&to_bytes(&b));
            o
        };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
        println!("  kd1 q2_0 head moe m={m}: PASS (bit-exact x{R2R_RUNS})");
    }

    println!("*** PASS (KD1 Q2_0 head MoE R2R) ***");
}

// ---------------------------------------------------------------------------
// KD-5d IQ4_XS decode GEMV R2R (task 11-10-qwen38-flash-next-iq2xs-s1-perf,
// kd/KD-5d-design.md U3): the 7 served shapes plus a tail, every path of the
// LAIATH_IQ4XS_GEMV tunable (base | r1 | r2 | auto), bit-exact across R2R_RUNS
// launches into a never-zeroed output, and every path bit-equal to base.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[allow(unused_unsafe)]
fn r2r_kd5d_iq4xs_gemv() {
    use laiath_kernels::dequant_iq::laiath_dequant_matvec_iq4_xs;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const BB: usize = 136;
    let mut st = 0x5D5D_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let shapes: [(usize, usize); 8] =
        [(10240, 2560), (2560, 6144), (6144, 2560), (12288, 2560), (248320, 2560), (640, 2560), (512, 2560), (8191, 2560)];
    for &(n, k) in &shapes {
        let mut wh: Vec<u8> = (0..n * k / 256 * BB).map(|_| next() as u8).collect();
        for blk in wh.chunks_mut(BB) {
            // d: finite normal fp16, |d| in 2^-7..2^-3
            let e = 8 + (next() % 5) as u16;
            let d = (((next() & 1) as u16) << 15) | (e << 10) | (next() & 0x3FF) as u16;
            blk[..2].copy_from_slice(&d.to_le_bytes());
        }
        let xh: Vec<f32> = (0..k).map(|i| ((i as f32 * 0.000_731).sin())).collect();
        let w = gpu.alloc::<u8>(wh.len()).unwrap();
        w.copy_from_host(&wh).unwrap();
        let x = gpu.alloc::<f32>(k).unwrap();
        x.copy_from_host(&xh).unwrap();
        let y = gpu.alloc::<f32>(n).unwrap(); // never zeroed
        let mut outs: Vec<(&str, Vec<u8>)> = Vec::new();
        for path in ["base", "r1", "r2", "auto"] {
            // SAFETY: single-threaded test (--test-threads=1); the kernel reads the tunable per call.
            unsafe { std::env::set_var("LAIATH_IQ4XS_GEMV", path) };
            let mut launch = || {
                let rc = unsafe { laiath_dequant_matvec_iq4_xs(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), n as i32, k as i32) };
                assert_eq!(rc, 0);
                gpu.sync();
                let mut h = vec![0f32; n];
                y.copy_to_host(&mut h).unwrap();
                h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>()
            };
            r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
            outs.push((path, launch()));
        }
        unsafe { std::env::set_var("LAIATH_IQ4XS_GEMV", "auto") };
        for (path, o) in &outs[1..] {
            assert_eq!(&outs[0].1, o, "{n}x{k}: path {path} differs bitwise from base");
        }
        let h = outs[0].1.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
        println!("KD5D-HASH {n}x{k} y={h:016x}");
        println!("  kd5d iq4_xs gemv {n}x{k}: PASS (bit-exact x{R2R_RUNS}, base == r1 == r2 == auto)");
    }
    println!("*** PASS (KD-5d IQ4_XS GEMV R2R) ***");
}

// ---------------------------------------------------------------------------
// KD2 IQ4_XS m-row GEMV R2R (task 12-11-qwen38-flash-iq2-mtp, perf round,
// `IqXsGemvMKernel`): the verify trunk shapes plus a tail, m = 2..5, bit-exact
// across R2R_RUNS launches into a never-zeroed output, and row t bit-equal to
// the decode GEMV on input row t.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[allow(unused_unsafe)]
fn r2r_kd2_iq4xs_gemv_mrow() {
    use laiath_kernels::dequant_iq::{laiath_dequant_matvec_iq4_xs, laiath_dequant_matvec_iq_m};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const BB: usize = 136;
    let mut st = 0x2D2D_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    // t207: + (4100, 2560) R = 4 tail and (248320, 2560) lm_head (R = 4 under auto).
    let shapes: [(usize, usize); 8] = [(10240, 2560), (6144, 2560), (2560, 6144), (12288, 2560), (512, 2560), (8191, 2560), (4100, 2560), (248320, 2560)];
    for &(n, k) in &shapes {
        let mut wh: Vec<u8> = (0..n * k / 256 * BB).map(|_| next() as u8).collect();
        for blk in wh.chunks_mut(BB) {
            let e = 8 + (next() % 5) as u16;
            let d = (((next() & 1) as u16) << 15) | (e << 10) | (next() & 0x3FF) as u16;
            blk[..2].copy_from_slice(&d.to_le_bytes());
        }
        let xh: Vec<f32> = (0..5 * k).map(|i| ((i as f32 * 0.000_731).sin())).collect();
        let w = gpu.alloc::<u8>(wh.len()).unwrap();
        w.copy_from_host(&wh).unwrap();
        let x = gpu.alloc::<f32>(5 * k).unwrap();
        x.copy_from_host(&xh).unwrap();
        let y = gpu.alloc::<f32>(5 * n).unwrap(); // never zeroed
        let y1 = gpu.alloc::<f32>(n).unwrap();
        let mut dec = vec![0f32; 5 * n];
        for t in 0..5 {
            let rc = unsafe { laiath_dequant_matvec_iq4_xs(w.as_ptr(), x.as_ptr().add(t * k), y1.as_mut_ptr(), n as i32, k as i32) };
            assert_eq!(rc, 0);
            gpu.sync();
            y1.copy_to_host(&mut dec[t * n..(t + 1) * n]).unwrap();
        }
        // t207: LAIATH_IQ4XS_MROW is read per call; every mode must give the same (decode) bits.
        // Windows: set_var does not reach the kernel DLL getenv, so only the default mode is real.
        let modes: &[&str] = if cfg!(windows) { &["auto"] } else { &["auto", "r1", "r2", "r4"] };
        if cfg!(windows) {
            println!("IQ4XS-MROW-AB BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv (default mode only)");
        }
        for &mode in modes {
        // SAFETY: single-threaded test (--test-threads=1); the kernel reads LAIATH_IQ4XS_MROW per call.
        unsafe { std::env::set_var("LAIATH_IQ4XS_MROW", mode) };
        for m in 2..=5usize {
            let mut launch = || {
                let rc = unsafe { laiath_dequant_matvec_iq_m(23, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32) };
                assert_eq!(rc, 0);
                gpu.sync();
                let mut h = vec![0f32; 5 * n];
                y.copy_to_host(&mut h).unwrap();
                h.truncate(m * n);
                h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>()
            };
            r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
            let o = launch();
            let want: Vec<u8> = dec[..m * n].iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            assert_eq!(o, want, "{n}x{k} m={m}: m-row rows differ bitwise from the decode GEMV");
            println!("  kd2 iq4_xs gemv m-row {n}x{k} m={m} mode={mode}: PASS (bit-exact x{R2R_RUNS}, rows == decode)");
        }
        }
        unsafe { std::env::remove_var("LAIATH_IQ4XS_MROW") };
    }
    println!("*** PASS (KD2 IQ4_XS m-row GEMV R2R) ***");
}

// ---------------------------------------------------------------------------
// t207 bf16w_mvr (task 12-11-qwen38-flash-iq2-mtp perf round): BF16-weight GEMV m = 1..5 on the qwen4exp
// shapes (hc down G=16, hc up G=1, ple key, ssm_alpha, idx q) plus an odd-row tail, bit-exact across R2R_RUNS
// launches into a never-zeroed output; row t equals the m = 1 call on row t, and the default body equals
// LAIATH_BF16W_MV=old (pre-t207) bit for bit.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[allow(unused_unsafe)]
fn r2r_t207_bf16w_mvr() {
    use laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut st = 0x7207_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let shapes: [(usize, usize); 6] = [(320, 10240), (10240, 320), (10240, 2560), (48, 2560), (512, 2560), (333, 640)];
    for &(n, k) in &shapes {
        let wh: Vec<u16> = (0..n * k).map(|_| { let v = ((next() % 20001) as f32 - 10000.0) * 5e-6; (v.to_bits() >> 16) as u16 }).collect();
        let xh: Vec<f32> = (0..5 * k).map(|i| (i as f32 * 0.000_731).sin()).collect();
        let w = gpu.alloc::<u16>(wh.len()).unwrap();
        w.copy_from_host(&wh).unwrap();
        let x = gpu.alloc::<f32>(5 * k).unwrap();
        x.copy_from_host(&xh).unwrap();
        let y = gpu.alloc::<f32>(5 * n).unwrap(); // never zeroed
        let y1 = gpu.alloc::<f32>(n).unwrap();
        let dec_rows = |mode: &str| -> Vec<f32> {
            // SAFETY: single-threaded test (--test-threads=1); the launcher reads LAIATH_BF16W_MV per call.
            unsafe { std::env::set_var("LAIATH_BF16W_MV", mode) };
            let mut dec = vec![0f32; 5 * n];
            for t in 0..5 {
                assert_eq!(unsafe { laiath_bf16w_matvec_f32io_m(w.as_ptr(), x.as_ptr().add(t * k), y1.as_mut_ptr(), 1, n as i32, k as i32) }, 0);
                gpu.sync();
                y1.copy_to_host(&mut dec[t * n..(t + 1) * n]).unwrap();
            }
            dec
        };
        // Windows: set_var does not reach the kernel DLL getenv, so the old-body A/B would compare the
        // default with itself; only the default mode runs there (the A/B is proven on Linux).
        let windows = cfg!(windows);
        if windows {
            println!("BF16W-MV-AB BLOCKED platform=windows reason=in-process set_var does not reach the kernel DLL getenv (default mode only)");
        }
        let dec_old = if windows { None } else { Some(dec_rows("old")) };
        let dec = dec_rows("auto");
        if let Some(dec_old) = &dec_old {
            assert!(dec.iter().zip(dec_old).all(|(a, b)| a.to_bits() == b.to_bits()), "{n}x{k}: m=1 auto differs from old (AR changed)");
        }
        let modes: &[&str] = if windows { &["auto"] } else { &["auto", "old"] };
        for &mode in modes {
            unsafe { std::env::set_var("LAIATH_BF16W_MV", mode) };
            for m in 1..=5usize {
                let mut launch = || {
                    assert_eq!(unsafe { laiath_bf16w_matvec_f32io_m(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32) }, 0);
                    gpu.sync();
                    let mut h = vec![0f32; 5 * n];
                    y.copy_to_host(&mut h).unwrap();
                    h.truncate(m * n);
                    h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>()
                };
                r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
                let o = launch();
                let want: Vec<u8> = dec[..m * n].iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
                assert_eq!(o, want, "{n}x{k} m={m} mode={mode}: rows differ bitwise from the decode GEMV");
                println!("  t207 bf16w {n}x{k} m={m} mode={mode}: PASS (bit-exact x{R2R_RUNS}, rows == decode == old)");
            }
        }
        unsafe { std::env::remove_var("LAIATH_BF16W_MV") };
    }
    println!("*** PASS (t207 bf16w_mvr R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_hc_bcde_decode — qwen4moe decode hc steps B-E fused (two launches,
// SLM fixed-order K reduce in phase0). Must be bit-exact across R2R_RUNS launches with
// unrelated dispatches between them; the scratch and output are never zeroed.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_hc_bcde() {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_hc_bcde_decode;
    let gpu = GpuDevice::init().expect("GPU init");
    let (hc, hidden, low_rank) = (4usize, 2048usize, 256usize);
    let wide = hc * hidden;
    let to_bf16 = |v: f32| -> u16 { let u = v.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
    let xn_h: Vec<f32> = (0..wide).map(|i| (i as f32 * 0.000_731).sin() * 1.7).collect();
    let wd_h: Vec<u16> = (0..low_rank * wide).map(|i| to_bf16((i as f32 * 0.000_013_7).cos() * 0.04)).collect();
    let wu_h: Vec<u16> = (0..wide * low_rank).map(|i| to_bf16((i as f32 * 0.000_029_3).sin() * 0.2)).collect();
    let xn = gpu.alloc::<f32>(wide).unwrap();
    xn.copy_from_host(&xn_h).unwrap();
    let wd = gpu.alloc::<u16>(low_rank * wide).unwrap();
    wd.copy_from_host(&wd_h).unwrap();
    let wu = gpu.alloc::<u16>(wide * low_rank).unwrap();
    wu.copy_from_host(&wu_h).unwrap();
    let lo = gpu.alloc::<f32>(low_rank).unwrap();
    let out = gpu.alloc::<f32>(hidden).unwrap();
    // Unrelated perturbation dispatch between target launches.
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();
    let mut launch = || {
        unsafe {
            elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
            let rc = laiath_qwen4moe_hc_bcde_decode(xn.as_ptr(), wd.as_ptr(), wu.as_ptr(), lo.as_mut_ptr(),
                out.as_mut_ptr(), hc as i32, hidden as i32, low_rank as i32);
            assert_eq!(rc, 0);
        }
        gpu.sync();
        let mut h = vec![0f32; hidden];
        out.copy_to_host(&mut h).unwrap();
        assert!(h.iter().all(|v| v.is_finite()));
        h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>()
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
    println!("*** PASS (qwen4moe hc_bcde R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_gdn_inproj_decode — qwen4moe decode GDN 4 input projections fused (one
// launch, SLM fixed-order K-split reduce). Must be bit-exact across R2R_RUNS launches with
// unrelated dispatches between them; the outputs are never zeroed between launches.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_gdn_inproj() {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_inproj_decode;
    let gpu = GpuDevice::init().expect("GPU init");
    let (n_qkv, n_ab, n_gate, k) = (8192usize, 32usize, 4096usize, 2048usize);
    let nb = k / 32;
    let x_h: Vec<f32> = (0..k).map(|i| (i as f32 * 0.000_731).sin() * 1.7).collect();
    let x = gpu.alloc::<f32>(k).unwrap();
    x.copy_from_host(&x_h).unwrap();
    // fp16 scales in [2^-8, 2^-5) with a sign pattern; int8 values from a fixed sequence.
    let mk = |rows: usize, salt: usize| {
        let sc_h: Vec<u16> = (0..rows * nb)
            .map(|i| {
                let j = i.wrapping_mul(2_654_435_761).wrapping_add(salt);
                (((j >> 7) & 1) as u16) << 15 | ((7 + (j >> 3) % 3) as u16) << 10 | (j as u16 & 0x3FF)
            })
            .collect();
        let va_h: Vec<i8> = (0..rows * k)
            .map(|i| ((i.wrapping_mul(40_503).wrapping_add(salt * 977) >> 5) & 0xFF) as u8 as i8)
            .collect();
        let sc = gpu.alloc::<u16>(rows * nb).unwrap();
        sc.copy_from_host(&sc_h).unwrap();
        let va = gpu.alloc::<i8>(rows * k).unwrap();
        va.copy_from_host(&va_h).unwrap();
        (sc, va)
    };
    let (qs, qv) = mk(n_qkv, 1);
    let (as_, av) = mk(n_ab, 2);
    let (bs, bv) = mk(n_ab, 3);
    let (gs, gv) = mk(n_gate, 4);
    let oq = gpu.alloc::<f32>(n_qkv).unwrap();
    let oa = gpu.alloc::<f32>(n_ab).unwrap();
    let ob = gpu.alloc::<f32>(n_ab).unwrap();
    let og = gpu.alloc::<f32>(n_gate).unwrap();
    // Unrelated perturbation dispatch between target launches.
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();
    let mut launch = || {
        unsafe {
            elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
            let rc = laiath_qwen4moe_gdn_inproj_decode(x.as_ptr(),
                qs.as_ptr(), qv.as_ptr(), as_.as_ptr(), av.as_ptr(),
                bs.as_ptr(), bv.as_ptr(), gs.as_ptr(), gv.as_ptr(),
                oq.as_mut_ptr(), oa.as_mut_ptr(), ob.as_mut_ptr(), og.as_mut_ptr(),
                n_qkv as i32, n_ab as i32, n_gate as i32, k as i32);
            assert_eq!(rc, 0);
        }
        gpu.sync();
        let mut bytes = Vec::with_capacity(4 * (n_qkv + 2 * n_ab + n_gate));
        for (buf, n) in [(&oq, n_qkv), (&oa, n_ab), (&ob, n_ab), (&og, n_gate)] {
            let mut h = vec![0f32; n];
            buf.copy_to_host(&mut h).unwrap();
            assert!(h.iter().all(|v| v.is_finite()));
            bytes.extend(h.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        }
        bytes
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
    println!("*** PASS (qwen4moe gdn_inproj R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_sparse_fa_gqa8_decode — qwen4moe decode sparse FA (GQA 8) + split-K combine in
// one launch (last-arriving WG per kv head combines in fixed chunk order, integer ticket only).
// Must be bit-exact across R2R_RUNS launches with unrelated dispatches between them; the output
// and the partial scratch are never zeroed between launches.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_attn_decode() {
    use laiath_kernels::qwen4exp_indexer::sel_stride;
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_sparse_fa_gqa8_decode, sparse_fa_gqa8_decode_scratch};
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 256;
    const KVS: usize = NKV * HD;
    const PAGE: usize = 64;
    const TOP_G: usize = 512;
    const CTX: usize = 2752;
    let nb = CTX.div_ceil(PAGE) + 3;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0xA7_2026);
    let bt: Vec<i32> = (0..nb).map(|i| ((i * 37 + 11) % nb) as i32).collect();
    let bf16 = |v: f32| ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
    let pool_rows = nb * PAGE;
    let kp: Vec<u16> = (0..pool_rows * KVS).map(|_| bf16(2.0 * rng.unit() - 1.0)).collect();
    let vp: Vec<u16> = (0..pool_rows * KVS).map(|_| bf16(2.0 * rng.unit() - 1.0)).collect();
    let d_bt = gpu.alloc::<i32>(nb).expect("alloc bt");
    let d_k = gpu.alloc::<u16>(kp.len()).expect("alloc k");
    let d_v = gpu.alloc::<u16>(vp.len()).expect("alloc v");
    d_bt.copy_from_host(&bt).expect("h2d bt");
    d_k.copy_from_host(&kp).expect("h2d k");
    d_v.copy_from_host(&vp).expect("h2d v");
    let ld_sel = sel_stride(TOP_G);
    let scale = 1.0 / (HD as f32).sqrt();
    let (na, nm, nc) = sparse_fa_gqa8_decode_scratch(NH, NKV);
    let d_pa = gpu.alloc::<f32>(na).expect("alloc part_acc");
    let d_pm = gpu.alloc::<f32>(nm).expect("alloc part_ml");
    let d_ctr = gpu.alloc::<u32>(nc).expect("alloc ctr");
    d_ctr.copy_from_host(&vec![0u32; nc]).expect("h2d ctr");
    // Unrelated perturbation dispatch between target launches.
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();

    // pos 2751: top 512 of 688 groups (every 4th group skipped as a fixed pattern), no tail;
    // pos 2754: same groups + 3 tail cells.
    for &pos in &[2751usize, 2754] {
        let n_vis = (pos + 1) / 4;
        let mut s: Vec<i32> = (0..n_vis).filter(|g| g % 4 != 1 || *g >= 4 * (n_vis - TOP_G))
            .take(TOP_G).flat_map(|g| (0..4).map(move |i| (4 * g + i) as i32)).collect();
        assert_eq!(s.len(), 4 * TOP_G);
        for i in 0..(pos + 1) % 4 { s.push((4 * n_vis + i) as i32); }
        let mut sel = vec![-1i32; ld_sel];
        sel[..s.len()].copy_from_slice(&s);
        let q: Vec<f32> = (0..NH * HD).map(|_| 6.0 * (2.0 * rng.unit() - 1.0)).collect();
        let d_q = gpu.alloc::<f32>(q.len()).expect("alloc q");
        let d_sel = gpu.alloc::<i32>(sel.len()).expect("alloc sel");
        d_q.copy_from_host(&q).expect("h2d q");
        d_sel.copy_from_host(&sel).expect("h2d sel");
        let d_out = gpu.alloc::<f32>(NH * HD).expect("alloc out");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_sparse_fa_gqa8_decode(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32,
                    KVS as i32, d_sel.as_ptr(), pos as i32, TOP_G as i32, NH as i32, NKV as i32, scale,
                    d_out.as_mut_ptr(), d_pa.as_mut_ptr(), d_pm.as_mut_ptr(), d_ctr.as_mut_ptr())
            };
            assert_eq!(rc, 0, "[pos={pos}] qwen4moe_sparse_fa_gqa8_decode rc={rc}");
            let mut h = vec![0f32; NH * HD];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()));
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_attn_decode pos={pos} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe attn_decode R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_moe_iq4xs_decode — qwen4moe decode MoE block of an IQ4_XS layer in three launches
// (router + shexp front, top-8 + routed IQ4_XS gate/up, Q5_K down + fixed-order combine + shexp down).
// Must be bit-exact across R2R_RUNS launches with unrelated dispatches between them; output and
// scratch are never zeroed between launches. Synthetic weights (all 256 experts), two inputs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_moe_decode() {
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_moe_iq4xs_decode, MOE_IQ4XS_DECODE_SHAPE};
    let (hidden, ffn, nexp, k) = MOE_IQ4XS_DECODE_SHAPE;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0xB8_2026);
    // Positive normal fp16 in [2^-10, 2^-6).
    fn f16_small(r: &mut Q4kR2rRng) -> [u8; 2] {
        let e = 5 + (r.next_u64() % 4) as u16;
        ((e << 10) | (r.next_u64() & 0x3FF) as u16).to_le_bytes()
    }
    fn bytes(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> {
        let mut w = vec![0u8; n];
        for c in w.chunks_mut(8) {
            let v = r.next_u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        w
    }
    fn f16_plane(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> { (0..n).flat_map(|_| f16_small(r)).collect() }
    // IQ4_XS gate / up: [nexp][ffn][hidden/256 blocks of 136 B], fp16 d in bytes 0..2.
    let iq4 = |r: &mut Q4kR2rRng| {
        let mut w = bytes(r, nexp * ffn * (hidden / 256) * 136);
        for blk in w.chunks_mut(136) { blk[..2].copy_from_slice(&f16_small(r)); }
        w
    };
    let gate = iq4(&mut rng);
    let up = iq4(&mut rng);
    // Q5_K SOA planes: n_blk = nexp * hidden * ffn/256 blocks.
    let n_blk = nexp * hidden * (ffn / 256);
    let down_d = f16_plane(&mut rng, n_blk);
    let down_dmin = f16_plane(&mut rng, n_blk);
    let down_scales = bytes(&mut rng, n_blk * 12);
    let down_qh = bytes(&mut rng, n_blk * 32);
    let down_qs = bytes(&mut rng, n_blk * 128);
    // Q8_0 SOA shared expert: scales fp16 [rows * cols/32], values int8 [rows * cols].
    let shg_s = f16_plane(&mut rng, ffn * hidden / 32);
    let shg_v = bytes(&mut rng, ffn * hidden);
    let shu_s = f16_plane(&mut rng, ffn * hidden / 32);
    let shu_v = bytes(&mut rng, ffn * hidden);
    let shd_s = f16_plane(&mut rng, hidden * ffn / 32);
    let shd_v = bytes(&mut rng, hidden * ffn);
    let router: Vec<f32> = (0..nexp * hidden).map(|_| 0.05 * (2.0 * rng.unit() - 1.0)).collect();
    let gis: Vec<f32> = (0..hidden).map(|_| 0.05 * (2.0 * rng.unit() - 1.0)).collect();
    let up8 = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_gate, d_up) = (up8(&gate), up8(&up));
    let (d_dd, d_dm, d_ds, d_dqh, d_dqs) = (up8(&down_d), up8(&down_dmin), up8(&down_scales), up8(&down_qh), up8(&down_qs));
    let (d_gs, d_gv, d_us, d_uv, d_ss, d_sv) = (up8(&shg_s), up8(&shg_v), up8(&shu_s), up8(&shu_v), up8(&shd_s), up8(&shd_v));
    let (d_router, d_gis) = (upf(&router), upf(&gis));
    let d_logits = gpu.alloc::<f32>(nexp).expect("alloc logits");
    let d_idx = gpu.alloc::<i32>(k).expect("alloc idx");
    let d_wgt = gpu.alloc::<f32>(k).expect("alloc wgt");
    let d_act = gpu.alloc::<f32>(k * ffn).expect("alloc act");
    let d_sha = gpu.alloc::<f32>(ffn).expect("alloc sha");
    let d_ssc = gpu.alloc::<f32>(1).expect("alloc ssc");
    let d_out = gpu.alloc::<f32>(hidden).expect("alloc out");
    let d_x = gpu.alloc::<f32>(hidden).expect("alloc x");
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    for input in 0..2 {
        let x: Vec<f32> = (0..hidden).map(|_| 4.0 * (2.0 * rng.unit() - 1.0)).collect();
        d_x.copy_from_host(&x).expect("h2d x");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_moe_iq4xs_decode(
                    d_x.as_ptr(), d_router.as_ptr(), d_gate.as_ptr(), d_up.as_ptr(),
                    d_dd.as_ptr() as *const u16, d_dm.as_ptr() as *const u16, d_ds.as_ptr(), d_dqh.as_ptr(), d_dqs.as_ptr(),
                    d_gs.as_ptr() as *const u16, d_gv.as_ptr() as *const i8, d_us.as_ptr() as *const u16,
                    d_uv.as_ptr() as *const i8, d_ss.as_ptr() as *const u16, d_sv.as_ptr() as *const i8, d_gis.as_ptr(),
                    d_out.as_mut_ptr(), d_logits.as_mut_ptr(), d_idx.as_mut_ptr(), d_wgt.as_mut_ptr(),
                    d_act.as_mut_ptr(), d_sha.as_mut_ptr(), d_ssc.as_mut_ptr(),
                    hidden as i32, ffn as i32, nexp as i32, k as i32)
            };
            assert_eq!(rc, 0, "[input={input}] qwen4moe_moe_iq4xs_decode rc={rc}");
            let mut h = vec![0f32; hidden];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()));
            assert!(h.iter().any(|v| *v != 0.0));
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_moe_decode input={input} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe moe_decode R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_moe_q4k_decode — qwen4moe decode MoE block of a Q4_K gate/up, Q5_K down, Q8_0 shexp
// layer in three launches (bf16 router + shexp front, top-8 + routed Q4_K SOA gate/up, Q5_K down +
// fixed-order combine + shexp down). Must be bit-exact across R2R_RUNS launches with unrelated dispatches
// between them; output and scratch are never zeroed between launches. Synthetic weights (all 256
// experts), two inputs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_moe_kq_decode() {
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_moe_q4k_decode, MOE_Q4K_DECODE_SHAPE};
    let (hidden, ffn, nexp, k) = MOE_Q4K_DECODE_SHAPE;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0xB9_2026);
    // Positive normal fp16 in [2^-10, 2^-6).
    fn f16_small(r: &mut Q4kR2rRng) -> [u8; 2] {
        let e = 5 + (r.next_u64() % 4) as u16;
        ((e << 10) | (r.next_u64() & 0x3FF) as u16).to_le_bytes()
    }
    fn bytes(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> {
        let mut w = vec![0u8; n];
        for c in w.chunks_mut(8) {
            let v = r.next_u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        w
    }
    fn f16_plane(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> { (0..n).flat_map(|_| f16_small(r)).collect() }
    // Q4_K SOA gate / up planes: n_gu = nexp * ffn * hidden/256 blocks.
    let n_gu = nexp * ffn * (hidden / 256);
    let q4k = |r: &mut Q4kR2rRng| [f16_plane(r, n_gu), f16_plane(r, n_gu), bytes(r, n_gu * 12), bytes(r, n_gu * 128)];
    let gate = q4k(&mut rng);
    let up = q4k(&mut rng);
    // Q5_K SOA planes: n_blk = nexp * hidden * ffn/256 blocks.
    let n_blk = nexp * hidden * (ffn / 256);
    let down_d = f16_plane(&mut rng, n_blk);
    let down_dmin = f16_plane(&mut rng, n_blk);
    let down_scales = bytes(&mut rng, n_blk * 12);
    let down_qh = bytes(&mut rng, n_blk * 32);
    let down_qs = bytes(&mut rng, n_blk * 128);
    // Q8_0 SOA shared expert: scales fp16 [rows * cols/32], values int8 [rows * cols].
    let shg_s = f16_plane(&mut rng, ffn * hidden / 32);
    let shg_v = bytes(&mut rng, ffn * hidden);
    let shu_s = f16_plane(&mut rng, ffn * hidden / 32);
    let shu_v = bytes(&mut rng, ffn * hidden);
    let shd_s = f16_plane(&mut rng, hidden * ffn / 32);
    let shd_v = bytes(&mut rng, hidden * ffn);
    // bf16 router bits (truncated small f32).
    let router: Vec<u16> = (0..nexp * hidden).map(|_| ((0.05 * (2.0 * rng.unit() - 1.0)) as f32).to_bits().wrapping_shr(16) as u16).collect();
    let gis: Vec<f32> = (0..hidden).map(|_| 0.05 * (2.0 * rng.unit() - 1.0)).collect();
    let up8 = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let d_gate: Vec<_> = gate.iter().map(|p| up8(p)).collect();
    let d_up: Vec<_> = up.iter().map(|p| up8(p)).collect();
    let (d_dd, d_dm, d_ds, d_dqh, d_dqs) = (up8(&down_d), up8(&down_dmin), up8(&down_scales), up8(&down_qh), up8(&down_qs));
    let (d_gs, d_gv, d_us, d_uv, d_ss, d_sv) = (up8(&shg_s), up8(&shg_v), up8(&shu_s), up8(&shu_v), up8(&shd_s), up8(&shd_v));
    let d_router = gpu.alloc::<u16>(router.len()).expect("alloc router");
    d_router.copy_from_host(&router).expect("h2d router");
    let d_gis = upf(&gis);
    let d_logits = gpu.alloc::<f32>(nexp).expect("alloc logits");
    let d_idx = gpu.alloc::<i32>(k).expect("alloc idx");
    let d_wgt = gpu.alloc::<f32>(k).expect("alloc wgt");
    let d_act = gpu.alloc::<f32>(k * ffn).expect("alloc act");
    let d_sha = gpu.alloc::<f32>(ffn).expect("alloc sha");
    let d_ssc = gpu.alloc::<f32>(1).expect("alloc ssc");
    let d_xr = gpu.alloc::<f32>(hidden).expect("alloc xr");
    let d_out = gpu.alloc::<f32>(hidden).expect("alloc out");
    let d_x = gpu.alloc::<f32>(hidden).expect("alloc x");
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let h16 = |b: &laiath_kernels::gpu::DeviceBuffer<u8>| b.as_ptr() as *const u16;

    for input in 0..2 {
        let x: Vec<f32> = (0..hidden).map(|_| 4.0 * (2.0 * rng.unit() - 1.0)).collect();
        d_x.copy_from_host(&x).expect("h2d x");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_moe_q4k_decode(
                    d_x.as_ptr(), d_router.as_ptr(),
                    h16(&d_gate[0]), h16(&d_gate[1]), d_gate[2].as_ptr(), d_gate[3].as_ptr(),
                    h16(&d_up[0]), h16(&d_up[1]), d_up[2].as_ptr(), d_up[3].as_ptr(),
                    h16(&d_dd), h16(&d_dm), d_ds.as_ptr(), d_dqh.as_ptr(), d_dqs.as_ptr(),
                    h16(&d_gs), d_gv.as_ptr() as *const i8, h16(&d_us), d_uv.as_ptr() as *const i8,
                    h16(&d_ss), d_sv.as_ptr() as *const i8, d_gis.as_ptr(),
                    d_out.as_mut_ptr(), d_logits.as_mut_ptr(), d_idx.as_mut_ptr(), d_wgt.as_mut_ptr(),
                    d_act.as_mut_ptr(), d_sha.as_mut_ptr(), d_ssc.as_mut_ptr(), d_xr.as_mut_ptr(),
                    hidden as i32, ffn as i32, nexp as i32, k as i32)
            };
            assert_eq!(rc, 0, "[input={input}] qwen4moe_moe_q4k_decode rc={rc}");
            let mut h = vec![0f32; hidden];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()));
            assert!(h.iter().any(|v| *v != 0.0));
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_moe_kq_decode input={input} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe moe_kq_decode R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_gdn_core_decode — qwen4moe decode GDN core (conv1d+SiLU, gates, f32 gated delta net in
// place, RMSNorm * sigmoid(gate), Q8_0 ssm_out) in two launches. Must be bit-exact across R2R_RUNS launches
// with unrelated dispatches between them; every run restarts from the same state and conv state (the
// state is updated in place), outputs and scratch are never zeroed between launches. Out, state and conv
// state are all compared. Synthetic weights, two inputs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_gdn_core_decode() {
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_gdn_core_decode, GDN_CORE_DECODE_SCRATCH, GDN_CORE_DECODE_SHAPE};
    let (n_qk, n_v, s_k, hidden) = GDN_CORE_DECODE_SHAPE;
    let (qkv_dim, v_dim) = (2 * n_qk * s_k + n_v * s_k, n_v * s_k);
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0xC4_2026u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut sym = |s: f32| -> f32 { s * (2.0 * unit() - 1.0) };
    let conv_w: Vec<f32> = (0..qkv_dim * 4).map(|_| sym(0.5)).collect();
    let ssm_a: Vec<f32> = (0..n_v).map(|_| -0.1 - sym(1.0).abs() * 4.0).collect();
    let dt_bias: Vec<f32> = (0..n_v).map(|_| sym(1.0)).collect();
    let ssm_norm: Vec<f32> = (0..s_k).map(|_| 1.0 + sym(0.2)).collect();
    // Q8_0 SOA ssm_out: positive normal fp16 scales in [2^-10, 2^-6), int8 values.
    let nsc = hidden * v_dim / 32;
    let mut out_sc: Vec<u16> = Vec::with_capacity(nsc);
    for _ in 0..nsc {
        let e = 5 + ((sym(1.0) + 1.0) * 2.0) as u16;
        out_sc.push((e << 10) | ((sym(1.0) + 1.0) * 511.0) as u16);
    }
    let out_va: Vec<i8> = (0..hidden * v_dim).map(|_| (sym(127.0)) as i8).collect();
    let state0: Vec<f32> = (0..n_v * s_k * s_k).map(|_| sym(0.05)).collect();
    let cs0: Vec<f32> = (0..qkv_dim * 3).map(|_| sym(1.0)).collect();
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_cw, d_sa, d_dt, d_sn) = (upf(&conv_w), upf(&ssm_a), upf(&dt_bias), upf(&ssm_norm));
    let d_sc = gpu.alloc::<u16>(nsc).expect("alloc sc");
    d_sc.copy_from_host(&out_sc).expect("h2d sc");
    let d_va = gpu.alloc::<i8>(hidden * v_dim).expect("alloc va");
    d_va.copy_from_host(&out_va).expect("h2d va");
    let d_qkv = gpu.alloc::<f32>(qkv_dim).unwrap();
    let d_alpha = gpu.alloc::<f32>(n_v).unwrap();
    let d_beta = gpu.alloc::<f32>(n_v).unwrap();
    let d_gate = gpu.alloc::<f32>(v_dim).unwrap();
    let d_state = gpu.alloc::<f32>(state0.len()).unwrap();
    let d_cs = upf(&cs0);
    let d_csn = gpu.alloc::<f32>(cs0.len()).unwrap();
    let d_out = gpu.alloc::<f32>(hidden).unwrap();
    let d_o = gpu.alloc::<f32>(GDN_CORE_DECODE_SCRATCH.0).unwrap();
    let d_part = gpu.alloc::<f32>(GDN_CORE_DECODE_SCRATCH.1).unwrap();
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    for input in 0..2 {
        let qkv: Vec<f32> = (0..qkv_dim).map(|_| sym(2.0)).collect();
        let ab: Vec<f32> = (0..2 * n_v).map(|_| sym(3.0)).collect();
        let gate: Vec<f32> = (0..v_dim).map(|_| sym(3.0)).collect();
        d_qkv.copy_from_host(&qkv).expect("h2d qkv");
        d_alpha.copy_from_host(&ab[..n_v]).expect("h2d alpha");
        d_beta.copy_from_host(&ab[n_v..]).expect("h2d beta");
        d_gate.copy_from_host(&gate).expect("h2d gate");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_state.copy_from_host(&state0).expect("h2d state");
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_gdn_core_decode(
                    d_qkv.as_ptr(), d_alpha.as_ptr(), d_beta.as_ptr(), d_gate.as_ptr(), d_cs.as_ptr(),
                    d_state.as_mut_ptr(), d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(),
                    d_sc.as_ptr(), d_va.as_ptr(), d_out.as_mut_ptr(), d_csn.as_mut_ptr(),
                    d_o.as_mut_ptr(), d_part.as_mut_ptr(), n_qk as i32, n_v as i32, s_k as i32, hidden as i32)
            };
            assert_eq!(rc, 0, "[input={input}] qwen4moe_gdn_core_decode rc={rc}");
            let mut h = vec![0f32; hidden];
            d_out.copy_to_host(&mut h).expect("d2h out");
            let mut st = vec![0f32; state0.len()];
            d_state.copy_to_host(&mut st).expect("d2h state");
            let mut cn = vec![0f32; cs0.len()];
            d_csn.copy_to_host(&mut cn).expect("d2h conv state");
            assert!(h.iter().chain(&st).all(|v| v.is_finite()));
            assert!(h.iter().any(|v| *v != 0.0));
            assert!(st.iter().zip(&state0).any(|(a, b)| a != b), "state not updated");
            last = h.iter().chain(&st).chain(&cn).flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_gdn_core_decode input={input} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe gdn_core_decode R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_hc_mix_decode — qwen4moe decode hc mix steps A-E (residual combine + grouped RMSNorm +
// inject, down, act, up, collapse) in two launches, res updated in place. Must be bit-exact across R2R_RUNS
// launches with unrelated dispatches between them, in every mode the decode uses (INIT + inject, COMBINE +
// inject, NORM_ONLY + inject, COMBINE without inject); every run restarts from the same res, the scratch,
// mixed and inj_out are never zeroed. mixed, res and inj_out are all compared. Synthetic weights.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_hc_mix_decode() {
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_hc_mix_decode, HC_MIX_DECODE_SCRATCH, HC_MIX_DECODE_SHAPE};
    let (hc, hidden, low_rank) = HC_MIX_DECODE_SHAPE;
    let wide = hc * hidden;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x4C_2026_1207u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut sym = |s: f32| -> f32 { s * (2.0 * unit() - 1.0) };
    let to_bf16 = |v: f32| -> u16 { let u = v.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
    let res0: Vec<f32> = (0..wide).map(|_| sym(3.0)).collect();
    let bo: Vec<f32> = (0..hidden).map(|_| sym(1.0)).collect();
    let inj_prev: Vec<f32> = (0..hc).map(|_| sym(3.0)).collect();
    let gamma: Vec<f32> = (0..wide).map(|_| 1.0 + sym(0.5)).collect();
    let wi: Vec<u16> = (0..hc * wide).map(|_| to_bf16(sym(0.05))).collect();
    let wd: Vec<u16> = (0..low_rank * wide).map(|_| to_bf16(sym(0.05))).collect();
    let wu: Vec<u16> = (0..wide * low_rank).map(|_| to_bf16(sym(0.2))).collect();
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upu = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_bo, d_ip, d_g) = (upf(&bo), upf(&inj_prev), upf(&gamma));
    let (d_wi, d_wd, d_wu) = (upu(&wi), upu(&wd), upu(&wu));
    let d_res = gpu.alloc::<f32>(wide).unwrap();
    let d_sc = gpu.alloc::<f32>(HC_MIX_DECODE_SCRATCH).unwrap();
    let d_mixed = gpu.alloc::<f32>(hidden).unwrap();
    let d_io = gpu.alloc::<f32>(hc).unwrap();
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    // (name, mode, inject): mode 2 INIT, 1 COMBINE, 0 NORM_ONLY.
    let cases = [("init+inj", 2, true), ("combine+inj", 1, true), ("norm_only+inj", 0, true), ("combine-head", 1, false)];
    for (name, mode, inject) in cases {
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_res.copy_from_host(&res0).expect("h2d res");
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_hc_mix_decode(
                    mode, d_res.as_mut_ptr(), d_bo.as_ptr(), d_ip.as_ptr(), d_g.as_ptr(),
                    if inject { d_wi.as_ptr() } else { std::ptr::null() }, d_wd.as_ptr(), d_wu.as_ptr(),
                    d_sc.as_mut_ptr(), d_mixed.as_mut_ptr(),
                    if inject { d_io.as_mut_ptr() } else { std::ptr::null_mut() },
                    hc as i32, hidden as i32, low_rank as i32, 1e-6)
            };
            assert_eq!(rc, 0, "[{name}] qwen4moe_hc_mix_decode rc={rc}");
            let mut m = vec![0f32; hidden];
            d_mixed.copy_to_host(&mut m).expect("d2h mixed");
            let mut r = vec![0f32; wide];
            d_res.copy_to_host(&mut r).expect("d2h res");
            let mut io = vec![0f32; hc];
            if inject {
                d_io.copy_to_host(&mut io).expect("d2h inj_out");
            }
            assert!(m.iter().chain(&r).chain(&io).all(|v| v.is_finite()));
            assert!(m.iter().any(|v| *v != 0.0));
            last = m.iter().chain(&r).chain(&io).flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_hc_mix_decode mode={name} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe hc_mix_decode R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_hc_mix_decode_q8 — the Q8_0 SOA weight variant of the kernel above (fp16 scales [rows, n_in / 32]
// + int8 values [rows, n_in] per weight). Same R2R protocol and modes as r2r_qwen4moe_hc_mix_decode: bit-exact
// across R2R_RUNS launches with unrelated dispatches between them; mixed, res and inj_out compared. Synthetic weights.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_hc_mix_decode_q8() {
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_hc_mix_decode_q8_m as laiath_qwen4moe_hc_mix_decode_q8, HC_MIX_DECODE_SCRATCH, HC_MIX_DECODE_SHAPE,
    };
    let (hc, hidden, low_rank) = HC_MIX_DECODE_SHAPE;
    let wide = hc * hidden;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x4C_2026_1208u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let res0: Vec<f32> = (0..wide).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let bo: Vec<f32> = (0..hidden).map(|_| 2.0 * unit() - 1.0).collect();
    let inj_prev: Vec<f32> = (0..hc).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let gamma: Vec<f32> = (0..wide).map(|_| 1.0 + 0.5 * (2.0 * unit() - 1.0)).collect();
    // Q8_0 SOA weights: |w| <= amax, scale d = amax / 127 * (0.5 .. 1.0), values uniform in [-127, 127].
    let mut q8 = |rows: usize, n_in: usize, amax: f32| -> (Vec<u16>, Vec<i8>) {
        let d: Vec<u16> = (0..rows * n_in / 32).map(|_| half::f16::from_f32(amax / 127.0 * (0.5 + 0.5 * unit())).to_bits()).collect();
        let q: Vec<i8> = (0..rows * n_in).map(|_| ((unit() * 255.0) as i32 - 127).clamp(-127, 127) as i8).collect();
        (d, q)
    };
    let (wi_d, wi_q) = q8(hc, wide, 0.05);
    let (wd_d, wd_q) = q8(low_rank, wide, 0.05);
    let (wu_d, wu_q) = q8(wide, low_rank, 0.2);
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upu = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upi = |v: &[i8]| { let d = gpu.alloc::<i8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_bo, d_ip, d_g) = (upf(&bo), upf(&inj_prev), upf(&gamma));
    let (d_wid, d_wiq) = (upu(&wi_d), upi(&wi_q));
    let (d_wdd, d_wdq) = (upu(&wd_d), upi(&wd_q));
    let (d_wud, d_wuq) = (upu(&wu_d), upi(&wu_q));
    let d_res = gpu.alloc::<f32>(wide).unwrap();
    let d_sc = gpu.alloc::<f32>(HC_MIX_DECODE_SCRATCH).unwrap();
    // mixed + 4 floats of slack: the `fallback` cases pass mixed at an 8 B (not 16 B) offset, which takes the
    // two-launch phase0 + phase1 path instead of the fused grid-barrier launch.
    let d_mixed_buf = gpu.alloc::<f32>(hidden + 4).unwrap();
    assert_eq!(d_mixed_buf.as_ptr() as usize % 16, 0, "device alloc not 16 B aligned");
    let d_io = gpu.alloc::<f32>(hc).unwrap();
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    // (name, mode, inject, fallback): mode 2 INIT, 1 COMBINE, 0 NORM_ONLY.
    let cases = [("init+inj", 2, true, false), ("combine+inj", 1, true, false), ("norm_only+inj", 0, true, false),
        ("combine-head", 1, false, false), ("combine+inj fallback", 1, true, true), ("combine-head fallback", 1, false, true)];
    let mut hashes = Vec::new();
    for (name, mode, inject, fallback) in cases {
        let moff = if fallback { 2 } else { 0 };
        let d_mixed_ptr = unsafe { d_mixed_buf.as_mut_ptr().add(moff) };
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_res.copy_from_host(&res0).expect("h2d res");
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_hc_mix_decode_q8(
                    mode, d_res.as_mut_ptr(), d_bo.as_ptr(), d_ip.as_ptr(), d_g.as_ptr(),
                    if inject { d_wid.as_ptr() } else { std::ptr::null() },
                    if inject { d_wiq.as_ptr() } else { std::ptr::null() },
                    d_wdd.as_ptr(), d_wdq.as_ptr(), d_wud.as_ptr(), d_wuq.as_ptr(),
                    d_sc.as_mut_ptr(), d_mixed_ptr,
                    if inject { d_io.as_mut_ptr() } else { std::ptr::null_mut() },
                    1, hc as i32, hidden as i32, low_rank as i32, 1e-6)
            };
            assert_eq!(rc, 0, "[{name}] qwen4moe_hc_mix_decode_q8 rc={rc}");
            let mut mall = vec![0f32; hidden + 4];
            d_mixed_buf.copy_to_host(&mut mall).expect("d2h mixed");
            let m = mall[moff..moff + hidden].to_vec();
            let mut r = vec![0f32; wide];
            d_res.copy_to_host(&mut r).expect("d2h res");
            let mut io = vec![0f32; hc];
            if inject {
                d_io.copy_to_host(&mut io).expect("d2h inj_out");
            }
            assert!(m.iter().chain(&r).chain(&io).all(|v| v.is_finite()));
            assert!(m.iter().any(|v| *v != 0.0));
            last = m.iter().chain(&r).chain(&io).flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_hc_mix_decode_q8 mode={name} {:016x}", kd1_fnv(&last));
        hashes.push(kd1_fnv(&last));
    }
    // The two-launch fallback must give the same bits as the fused launch on the same inputs.
    assert_eq!(hashes[4], hashes[1], "combine+inj: fallback differs from fused");
    assert_eq!(hashes[5], hashes[3], "combine-head: fallback differs from fused");
    println!("*** PASS (qwen4moe hc_mix_decode_q8 R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_hc_mix_decode_q8 with m = 2..5 rows (task item K-M5, the qwen4moe verify rows): the M-row
// two-launch pass that reads the Q8_0 weights once for all rows. Bit-exact across R2R_RUNS launches with an
// unrelated dispatch between them (mixed, res, inj_out of every row), and every row bit-identical to an m = 1
// call on that row's slices (same res / block_out / inj_prev). Synthetic weights.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_hc_mix_decode_q8_mrow() {
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_hc_mix_decode_q8_m as laiath_qwen4moe_hc_mix_decode_q8, HC_MIX_DECODE_Q8_M_MAX, HC_MIX_DECODE_SCRATCH,
        HC_MIX_DECODE_SHAPE,
    };
    let (hc, hidden, low_rank) = HC_MIX_DECODE_SHAPE;
    let wide = hc * hidden;
    let mmax = HC_MIX_DECODE_Q8_M_MAX.min(5); // row range of the original entry (the cap is now 80)
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x4D_2026_1208u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let res0: Vec<f32> = (0..mmax * wide).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let bo: Vec<f32> = (0..mmax * hidden).map(|_| 2.0 * unit() - 1.0).collect();
    let inj_prev: Vec<f32> = (0..mmax * hc).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let gamma: Vec<f32> = (0..wide).map(|_| 1.0 + 0.5 * (2.0 * unit() - 1.0)).collect();
    let mut q8 = |rows: usize, n_in: usize, amax: f32| -> (Vec<u16>, Vec<i8>) {
        let d: Vec<u16> = (0..rows * n_in / 32).map(|_| half::f16::from_f32(amax / 127.0 * (0.5 + 0.5 * unit())).to_bits()).collect();
        let q: Vec<i8> = (0..rows * n_in).map(|_| ((unit() * 255.0) as i32 - 127).clamp(-127, 127) as i8).collect();
        (d, q)
    };
    let (wi_d, wi_q) = q8(hc, wide, 0.05);
    let (wd_d, wd_q) = q8(low_rank, wide, 0.05);
    let (wu_d, wu_q) = q8(wide, low_rank, 0.2);
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upu = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upi = |v: &[i8]| { let d = gpu.alloc::<i8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_bo, d_ip, d_g) = (upf(&bo), upf(&inj_prev), upf(&gamma));
    let (d_wid, d_wiq) = (upu(&wi_d), upi(&wi_q));
    let (d_wdd, d_wdq) = (upu(&wd_d), upi(&wd_q));
    let (d_wud, d_wuq) = (upu(&wu_d), upi(&wu_q));
    let d_res = gpu.alloc::<f32>(mmax * wide).unwrap();
    let d_sc = gpu.alloc::<f32>(mmax * HC_MIX_DECODE_SCRATCH).unwrap();
    let d_mixed = gpu.alloc::<f32>(mmax * hidden).unwrap();
    let d_io = gpu.alloc::<f32>(mmax * hc).unwrap();
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    // One call over rows [r0, r0 + m); returns (mixed, res, inj_out) of those rows.
    let run = |mode: i32, inject: bool, r0: usize, m: usize| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        d_res.copy_from_host(&res0).expect("h2d res");
        let rc = unsafe {
            elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
            laiath_qwen4moe_hc_mix_decode_q8(
                mode, d_res.as_mut_ptr().add(r0 * wide), d_bo.as_ptr().add(r0 * hidden), d_ip.as_ptr().add(r0 * hc),
                d_g.as_ptr(),
                if inject { d_wid.as_ptr() } else { std::ptr::null() },
                if inject { d_wiq.as_ptr() } else { std::ptr::null() },
                d_wdd.as_ptr(), d_wdq.as_ptr(), d_wud.as_ptr(), d_wuq.as_ptr(),
                d_sc.as_mut_ptr().add(r0 * HC_MIX_DECODE_SCRATCH), d_mixed.as_mut_ptr().add(r0 * hidden),
                if inject { d_io.as_mut_ptr().add(r0 * hc) } else { std::ptr::null_mut() },
                m as i32, hc as i32, hidden as i32, low_rank as i32, 1e-6)
        };
        assert_eq!(rc, 0, "qwen4moe_hc_mix_decode_q8 m={m} rc={rc}");
        let mut mx = vec![0f32; mmax * hidden];
        d_mixed.copy_to_host(&mut mx).expect("d2h mixed");
        let mut r = vec![0f32; mmax * wide];
        d_res.copy_to_host(&mut r).expect("d2h res");
        let mut io = vec![0f32; mmax * hc];
        if inject {
            d_io.copy_to_host(&mut io).expect("d2h inj_out");
        }
        (mx[r0 * hidden..(r0 + m) * hidden].to_vec(), r[r0 * wide..(r0 + m) * wide].to_vec(),
            if inject { io[r0 * hc..(r0 + m) * hc].to_vec() } else { Vec::new() })
    };
    let bitsv = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };

    // (name, mode, inject): mode 2 INIT, 1 COMBINE, 0 NORM_ONLY.
    let cases = [("init+inj", 2, true), ("combine+inj", 1, true), ("norm_only+inj", 0, true), ("combine-head", 1, false)];
    for (name, mode, inject) in cases {
        // m = 1 reference per row.
        let refs: Vec<_> = (0..mmax).map(|r| run(mode, inject, r, 1)).collect();
        for m in [2usize, 3, 5] {
            let mut last = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let (mx, r, io) = run(mode, inject, 0, m);
                assert!(mx.iter().chain(&r).chain(&io).all(|v| v.is_finite()));
                assert!(mx.iter().any(|v| *v != 0.0));
                last = mx.iter().chain(&r).chain(&io).flat_map(|v| v.to_bits().to_le_bytes()).collect();
                last.clone()
            });
            let (mx, r, io) = run(mode, inject, 0, m);
            for row in 0..m {
                let (rm, rr, ri) = &refs[row];
                assert_eq!(bitsv(&mx[row * hidden..(row + 1) * hidden]), bitsv(rm), "[{name}] m={m} row {row}: mixed != m=1");
                assert_eq!(bitsv(&r[row * wide..(row + 1) * wide]), bitsv(rr), "[{name}] m={m} row {row}: res != m=1");
                if inject {
                    assert_eq!(bitsv(&io[row * hc..(row + 1) * hc]), bitsv(ri), "[{name}] m={m} row {row}: inj_out != m=1");
                }
            }
            println!("R2R-HASH r2r_qwen4moe_hc_mix_decode_q8_mrow mode={name} m={m} {:016x} rows==m1", kd1_fnv(&last));
        }
    }
    println!("*** PASS (qwen4moe hc_mix_decode_q8 M-row R2R, bit-exact x{R2R_RUNS}, rows == m=1) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_moe_q5k_decode — qwen4moe decode MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shexp
// layer in three launches (bf16 router + top-8 ticket + shexp front, routed Q5_K SOA gate/up, Q6_K down +
// fixed-order combine + shexp down). Must be bit-exact across R2R_RUNS launches with unrelated dispatches
// between them; output and scratch are never zeroed between launches (the arrival ticket is zeroed once).
// Synthetic weights (all 256 experts), two inputs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_moe_q5k_decode() {
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_moe_q5k_decode, MOE_Q5K_DECODE_SHAPE};
    let (hidden, ffn, nexp, k) = MOE_Q5K_DECODE_SHAPE;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0xC5_2026);
    // Positive normal fp16 in [2^-10, 2^-6).
    fn f16_small(r: &mut Q4kR2rRng) -> [u8; 2] {
        let e = 5 + (r.next_u64() % 4) as u16;
        ((e << 10) | (r.next_u64() & 0x3FF) as u16).to_le_bytes()
    }
    fn bytes(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> {
        let mut w = vec![0u8; n];
        for c in w.chunks_mut(8) {
            let v = r.next_u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        w
    }
    fn f16_plane(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> { (0..n).flat_map(|_| f16_small(r)).collect() }
    // Q5_K SOA gate / up planes (d, dmin, scales, qh, qs): n_gu = nexp * ffn * hidden/256 blocks.
    let n_gu = nexp * ffn * (hidden / 256);
    let q5k = |r: &mut Q4kR2rRng| [f16_plane(r, n_gu), f16_plane(r, n_gu), bytes(r, n_gu * 12), bytes(r, n_gu * 32), bytes(r, n_gu * 128)];
    let gate = q5k(&mut rng);
    let up = q5k(&mut rng);
    // Q6_K SOA down planes (ql, qh, int8 scales, d): n_blk = nexp * hidden * ffn/256 blocks.
    let n_blk = nexp * hidden * (ffn / 256);
    let down_ql = bytes(&mut rng, n_blk * 128);
    let down_qh = bytes(&mut rng, n_blk * 64);
    let down_sc = bytes(&mut rng, n_blk * 16);
    let down_d = f16_plane(&mut rng, n_blk);
    // Q8_0 SOA shared expert: scales fp16 [rows * cols/32], values int8 [rows * cols].
    let shg_s = f16_plane(&mut rng, ffn * hidden / 32);
    let shg_v = bytes(&mut rng, ffn * hidden);
    let shu_s = f16_plane(&mut rng, ffn * hidden / 32);
    let shu_v = bytes(&mut rng, ffn * hidden);
    let shd_s = f16_plane(&mut rng, hidden * ffn / 32);
    let shd_v = bytes(&mut rng, hidden * ffn);
    // bf16 router bits (truncated small f32).
    let router: Vec<u16> = (0..nexp * hidden).map(|_| ((0.05 * (2.0 * rng.unit() - 1.0)) as f32).to_bits().wrapping_shr(16) as u16).collect();
    let gis: Vec<f32> = (0..hidden).map(|_| 0.05 * (2.0 * rng.unit() - 1.0)).collect();
    let up8 = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let d_gate: Vec<_> = gate.iter().map(|p| up8(p)).collect();
    let d_up: Vec<_> = up.iter().map(|p| up8(p)).collect();
    let (d_dql, d_dqh, d_dsc, d_dd) = (up8(&down_ql), up8(&down_qh), up8(&down_sc), up8(&down_d));
    let (d_gs, d_gv, d_us, d_uv, d_ss, d_sv) = (up8(&shg_s), up8(&shg_v), up8(&shu_s), up8(&shu_v), up8(&shd_s), up8(&shd_v));
    let d_router = gpu.alloc::<u16>(router.len()).expect("alloc router");
    d_router.copy_from_host(&router).expect("h2d router");
    let d_gis = upf(&gis);
    let d_logits = gpu.alloc::<f32>(nexp).expect("alloc logits");
    let d_idx = gpu.alloc::<i32>(k).expect("alloc idx");
    let d_wgt = gpu.alloc::<f32>(k).expect("alloc wgt");
    let d_act = gpu.alloc::<f32>(k * ffn).expect("alloc act");
    let d_sha = gpu.alloc::<f32>(ffn).expect("alloc sha");
    let d_ssc = gpu.alloc::<f32>(1).expect("alloc ssc");
    let d_xr = gpu.alloc::<f32>(hidden).expect("alloc xr");
    let d_xs = gpu.alloc::<f32>(hidden / 32).expect("alloc xs");
    let d_ctr = gpu.alloc::<u32>(16).expect("alloc ctr");
    d_ctr.copy_from_host(&[0u32; 16]).expect("h2d ctr");
    let d_out = gpu.alloc::<f32>(hidden).expect("alloc out");
    let d_x = gpu.alloc::<f32>(hidden).expect("alloc x");
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let h16 = |b: &laiath_kernels::gpu::DeviceBuffer<u8>| b.as_ptr() as *const u16;

    for input in 0..2 {
        let x: Vec<f32> = (0..hidden).map(|_| 4.0 * (2.0 * rng.unit() - 1.0)).collect();
        d_x.copy_from_host(&x).expect("h2d x");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_moe_q5k_decode(
                    d_x.as_ptr(), d_router.as_ptr(),
                    h16(&d_gate[0]), h16(&d_gate[1]), d_gate[2].as_ptr(), d_gate[3].as_ptr(), d_gate[4].as_ptr(),
                    h16(&d_up[0]), h16(&d_up[1]), d_up[2].as_ptr(), d_up[3].as_ptr(), d_up[4].as_ptr(),
                    d_dql.as_ptr(), d_dqh.as_ptr(), d_dsc.as_ptr() as *const i8, h16(&d_dd),
                    h16(&d_gs), d_gv.as_ptr() as *const i8, h16(&d_us), d_uv.as_ptr() as *const i8,
                    h16(&d_ss), d_sv.as_ptr() as *const i8, d_gis.as_ptr(),
                    d_out.as_mut_ptr(), d_logits.as_mut_ptr(), d_idx.as_mut_ptr(), d_wgt.as_mut_ptr(),
                    d_act.as_mut_ptr(), d_sha.as_mut_ptr(), d_ssc.as_mut_ptr(), d_xr.as_mut_ptr(),
                    d_xs.as_mut_ptr(), d_ctr.as_mut_ptr(), hidden as i32, ffn as i32, nexp as i32, k as i32)
            };
            assert_eq!(rc, 0, "[input={input}] qwen4moe_moe_q5k_decode rc={rc}");
            let mut h = vec![0f32; hidden];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()));
            assert!(h.iter().any(|v| *v != 0.0));
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_moe_q5k_decode input={input} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe moe_q5k_decode R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_idx_attn_decode — qwen4moe decode FA-layer indexer group (bf16 q/k matvecs + q_prep +
// kwrite / pooled key, scores, exact-rank select) + sparse FA GQA 8 + combine in four launches (integer
// arrival tickets only). Must be bit-exact across R2R_RUNS launches with unrelated dispatches between them
// (fa_out and the written index-pool row); the call is idempotent on its own pool row, scratch is never
// zeroed between launches (the tickets are zeroed once). Synthetic weights, pos 2751 (pooled key, top 512 of
// 688 groups, exact-rank select), 2754 (3 tail cells) and 16390 (4097 groups: the radix select with its SLM
// integer histograms, plus 3 tail cells).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_idx_attn_decode() {
    use laiath_kernels::qwen4moe::{idx_attn_decode_scratch, laiath_qwen4moe_idx_attn_decode};
    const HIDDEN: usize = 2048;
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 256;
    const KVS: usize = NKV * HD;
    const PAGE: usize = 64;
    const TOP_G: usize = 512;
    const IDX_ROW: usize = 256;
    const CTX: usize = 16448;
    let nb = CTX / PAGE + 3;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0x1D_2026);
    let bt: Vec<i32> = (0..nb).map(|i| ((i * 37 + 11) % nb) as i32).collect();
    let bf16 = |v: f32| ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
    let rows = nb * PAGE;
    let up16 = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let mut sym = |n: usize, a: f32| -> Vec<f32> { (0..n).map(|_| a * (2.0 * rng.unit() - 1.0)).collect() };
    let iq: Vec<u16> = sym(512 * HIDDEN, 0.05).into_iter().map(bf16).collect();
    let ik: Vec<u16> = sym(128 * HIDDEN, 0.05).into_iter().map(bf16).collect();
    let qn: Vec<f32> = sym(128, 0.25).into_iter().map(|v| 1.0 + v).collect();
    let kn: Vec<f32> = sym(128, 0.25).into_iter().map(|v| 1.0 + v).collect();
    let ip: Vec<u16> = sym(rows * IDX_ROW, 1.0).into_iter().map(bf16).collect();
    let kp: Vec<u16> = sym(rows * KVS, 1.0).into_iter().map(bf16).collect();
    let vp: Vec<u16> = sym(rows * KVS, 1.0).into_iter().map(bf16).collect();
    let (d_iq, d_ik, d_qn, d_kn) = (up16(&iq), up16(&ik), upf(&qn), upf(&kn));
    let (d_ip, d_k, d_v) = (up16(&ip), up16(&kp), up16(&vp));
    let d_bt = gpu.alloc::<i32>(nb).expect("alloc bt");
    d_bt.copy_from_host(&bt).expect("h2d bt");
    let (ns, nc) = idx_attn_decode_scratch(nb * PAGE);
    let d_scr = gpu.alloc::<f32>(ns).expect("alloc scratch");
    let d_ctr = gpu.alloc::<u32>(nc).expect("alloc ctr");
    d_ctr.copy_from_host(&vec![0u32; nc]).expect("h2d ctr");
    let d_out = gpu.alloc::<f32>(NH * HD).expect("alloc out");
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let scale = 1.0 / (HD as f32).sqrt();

    for &pos in &[2751usize, 2754, 16390] {
        let d_x = upf(&sym(HIDDEN, 2.0));
        let d_q = upf(&sym(NH * HD, 6.0));
        let r = (bt[pos / PAGE] as usize) * PAGE + pos % PAGE;
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_idx_attn_decode(
                    d_x.as_ptr(), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(), d_ip.as_mut_ptr(),
                    d_bt.as_ptr(), 0, nb as i32, PAGE as i32, d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), KVS as i32,
                    rows as i32, pos as i32, TOP_G as i32, NH as i32, NKV as i32, HIDDEN as i32, 64, 1.0e7, 1e-6,
                    scale, d_out.as_mut_ptr(), d_scr.as_mut_ptr(), d_ctr.as_mut_ptr())
            };
            assert_eq!(rc, 0, "[pos={pos}] qwen4moe_idx_attn_decode rc={rc}");
            let mut h = vec![0f32; NH * HD];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()));
            let mut pool = vec![0u16; rows * IDX_ROW];
            d_ip.copy_to_host(&mut pool).expect("d2h pool");
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.extend(pool[r * IDX_ROW..(r + 1) * IDX_ROW].iter().flat_map(|v| v.to_le_bytes()));
            last.clone()
        });
        let mut ctr = vec![0u32; nc];
        d_ctr.copy_to_host(&mut ctr).expect("d2h ctr");
        assert!(ctr.iter().all(|&c| c == 0), "[pos={pos}] tickets not reset: {ctr:?}");
        println!("R2R-HASH r2r_qwen4moe_idx_attn_decode pos={pos} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe idx_attn_decode R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_q4m_idx_attn_rows (KD-1b) — fused R-row indexer group + sparse FA (four launches for all rows; per-row
// integer tickets, R disjoint scratch sets). Must be bit-exact across R2R_RUNS launches with unrelated dispatches
// between them (out of every row and every written index-pool row); the call is idempotent on its pool rows,
// scratch is never zeroed between launches (tickets zeroed once). R = 4: the RT-103 mixed-path table (pos 2
// n_vis 0, 1023 identity, 4099 rank, 20003 radix: 32-thread L3) and the r4 table (identity / rank only: 16-thread
// L3). Synthetic data of q4m_ia_common.
// ---------------------------------------------------------------------------
#[path = "q4m_ia_common.rs"]
mod q4m_ia_common;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4m_idx_attn_rows() {
    use laiath_kernels::qwen4moe::{laiath_q4m_idx_attn_rows, q4m_idx_attn_rows_scratch};
    use q4m_ia_common as ia;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let up16 = |v: &[u16]| { let b = gpu.alloc::<u16>(v.len()).expect("alloc"); b.copy_from_host(v).expect("h2d"); b };
    let upf = |v: &[f32]| { let b = gpu.alloc::<f32>(v.len()).expect("alloc"); b.copy_from_host(v).expect("h2d"); b };
    let (d_iq, d_ik, d_qn, d_kn) = (up16(&d.iq), up16(&d.ik), upf(&d.qn), upf(&d.kn));
    let (d_k, d_v) = (up16(&d.k), up16(&d.v));
    let bts: Vec<_> = d.bt.iter().map(|b| { let x = gpu.alloc::<i32>(b.len()).expect("alloc"); x.copy_from_host(b).expect("h2d"); x }).collect();
    let sbt: Vec<u64> = bts.iter().map(|b| b.as_ptr() as u64).collect();
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let tables = ia::ia_tables();
    for name in ["mixed", "r4"] {
        let ti = tables.iter().position(|t| t.0 == name).unwrap();
        let pos = &tables[ti].1;
        let rows = pos.len();
        let (x, fq) = ia::ia_rows(ti, rows);
        let (d_x, d_fq) = (upf(&x), upf(&fq));
        let d_pool = up16(&d.idx);
        let spos: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
        let (stride, ns, nc) = q4m_idx_attn_rows_scratch(rows, pos.iter().max().unwrap() + 1);
        let d_scr = gpu.alloc::<f32>(ns).expect("alloc scratch");
        let d_ctr = gpu.alloc::<u32>(nc).expect("alloc ctr");
        d_ctr.copy_from_host(&vec![0u32; nc]).expect("h2d ctr");
        let d_out = gpu.alloc::<f32>(rows * ia::NH * ia::HD).expect("alloc out");
        let wr: Vec<usize> = (0..rows).map(|t| ia::ia_row(&d, t, pos[t])).collect();
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_q4m_idx_attn_rows(
                    d_x.as_ptr(), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(), d_pool.as_mut_ptr(),
                    &sbt[..rows], &spos, 1, 0, rows as i32, ia::NB as i32, ia::PAGE as i32, d_fq.as_ptr(), d_k.as_ptr(),
                    d_v.as_ptr(), ia::KVS as i32, ia::POOL_ROWS as i32, ia::TOP_G as i32, ia::NH as i32,
                    ia::NKV as i32, ia::HIDDEN as i32, ia::NROT, ia::FREQ, ia::EPS, ia::SCALE, d_out.as_mut_ptr(),
                    d_scr.as_mut_ptr(), stride as i32, d_ctr.as_mut_ptr())
            };
            assert_eq!(rc, 0, "[{name}] q4m_idx_attn_rows rc={rc}");
            let mut h = vec![0f32; rows * ia::NH * ia::HD];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()));
            let mut pool = vec![0u16; ia::POOL_ROWS * ia::IDX_ROW];
            d_pool.copy_to_host(&mut pool).expect("d2h pool");
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            for &r in &wr {
                last.extend(pool[r * ia::IDX_ROW..(r + 1) * ia::IDX_ROW].iter().flat_map(|v| v.to_le_bytes()));
            }
            last.clone()
        });
        let mut ctr = vec![0u32; nc];
        d_ctr.copy_to_host(&mut ctr).expect("d2h ctr");
        assert!(ctr.iter().all(|&c| c == 0), "[{name}] tickets not reset: {ctr:?}");
        println!("R2R-HASH r2r_q4m_idx_attn_rows table={name} pos={pos:?} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (q4m idx_attn_rows R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_q4m_idx_attn_rows at m > 1 (KD-IA-M) — N sessions x m rows, the pooled keys of the groups the call
// completes formed in L2 from the L1 raw keys. Must be bit-exact across R2R_RUNS launches with unrelated
// dispatches between them (out of every row and the whole index pool, restored before each run). Cases: N 4 x
// m 5 in one call (n_vis 0 rows, groups completed at t = 0 / 3 / 4, radix and identity -> rank rows) and N 2 x
// m 3 in ranges of 2 rows (a range starts inside a session). Synthetic data of q4m_ia_common.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4m_idx_attn_m() {
    use laiath_kernels::qwen4moe::{laiath_q4m_idx_attn_rows, q4m_idx_attn_rows_scratch};
    use q4m_ia_common as ia;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let up16 = |v: &[u16]| { let b = gpu.alloc::<u16>(v.len()).expect("alloc"); b.copy_from_host(v).expect("h2d"); b };
    let upf = |v: &[f32]| { let b = gpu.alloc::<f32>(v.len()).expect("alloc"); b.copy_from_host(v).expect("h2d"); b };
    let (d_iq, d_ik, d_qn, d_kn) = (up16(&d.iq), up16(&d.ik), upf(&d.qn), upf(&d.kn));
    let (d_k, d_v) = (up16(&d.k), up16(&d.v));
    let bts: Vec<_> = d.bt.iter().map(|b| { let x = gpu.alloc::<i32>(b.len()).expect("alloc"); x.copy_from_host(b).expect("h2d"); x }).collect();
    let sbt: Vec<u64> = bts.iter().map(|b| b.as_ptr() as u64).collect();
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    for (name, spos, m, cap) in [("n4m5", vec![0usize, 515, 20000, 2048], 5usize, 20usize), ("n2m3-cap2", vec![37, 4097], 3, 2)] {
        let total = spos.len() * m;
        let (x, fq) = ia::ia_rows(300 + m, total);
        let (d_x, d_fq) = (upf(&x), upf(&fq));
        let d_pool = up16(&d.idx);
        let sp: Vec<i32> = spos.iter().map(|&p| p as i32).collect();
        let (stride, ns, nc) = q4m_idx_attn_rows_scratch(cap.min(total), spos.iter().max().unwrap() + m);
        let d_scr = gpu.alloc::<f32>(ns).expect("alloc scratch");
        let d_ctr = gpu.alloc::<u32>(nc).expect("alloc ctr");
        d_ctr.copy_from_host(&vec![0u32; nc]).expect("h2d ctr");
        let d_out = gpu.alloc::<f32>(total * ia::NH * ia::HD).expect("alloc out");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_pool.copy_from_host(&d.idx).expect("h2d pool");
            for r0 in (0..total).step_by(cap) {
                let rows = cap.min(total - r0);
                let rc = unsafe {
                    elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                    laiath_q4m_idx_attn_rows(
                        d_x.as_ptr().add(r0 * ia::HIDDEN), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(),
                        d_pool.as_mut_ptr(), &sbt[..spos.len()], &sp, m as i32, r0 as i32, rows as i32, ia::NB as i32,
                        ia::PAGE as i32, d_fq.as_ptr().add(r0 * ia::NH * ia::HD), d_k.as_ptr(), d_v.as_ptr(),
                        ia::KVS as i32, ia::POOL_ROWS as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32,
                        ia::HIDDEN as i32, ia::NROT, ia::FREQ, ia::EPS, ia::SCALE,
                        d_out.as_mut_ptr().add(r0 * ia::NH * ia::HD), d_scr.as_mut_ptr(), stride as i32,
                        d_ctr.as_mut_ptr())
                };
                assert_eq!(rc, 0, "[{name}] q4m_idx_attn_rows m={m} r0={r0} rc={rc}");
            }
            let mut h = vec![0f32; total * ia::NH * ia::HD];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()));
            let mut pool = vec![0u16; ia::POOL_ROWS * ia::IDX_ROW];
            d_pool.copy_to_host(&mut pool).expect("d2h pool");
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.extend(pool.iter().flat_map(|v| v.to_le_bytes()));
            last.clone()
        });
        let mut ctr = vec![0u32; nc];
        d_ctr.copy_to_host(&mut ctr).expect("d2h ctr");
        assert!(ctr.iter().all(|&c| c == 0), "[{name}] tickets not reset");
        println!("R2R-HASH r2r_q4m_idx_attn_m case={name} spos={spos:?} m={m} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (q4m idx_attn_rows m > 1 R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_moe_iq4_prefill — qwen4moe PREFILL routed MoE of an IQ4_XS layer in six launches (f32 router,
// top-8 + per-chunk counts, deterministic expert-sorted pair list + tile table, grouped XMX IQ4_XS gate/up SwiGLU,
// grouped XMX Q5_K down, slot-order combine). Must be bit-exact across R2R_RUNS launches with unrelated dispatches
// between them; output and scratch are never zeroed between launches. Synthetic weights (all 256 experts); inputs:
// m = 500 independent rows, and m = 2048 rows in 16 repeated 128-row blocks (skewed expert load, 16 rows per
// distinct token). Also checks the rows of the m = 500 call equal the first 500 rows of an m = 2048 call on the
// same leading rows (row independence: the result does not depend on the tile split).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_moe_iq4_prefill() {
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_moe_iq4_prefill, moe_iq4_prefill_scratch_bytes, MOE_IQ4_PREFILL_SHAPE};
    let (hidden, ffn, nexp, k) = MOE_IQ4_PREFILL_SHAPE;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0xF1_2026);
    // Positive normal fp16 in [2^-10, 2^-6).
    fn f16_small(r: &mut Q4kR2rRng) -> [u8; 2] {
        let e = 5 + (r.next_u64() % 4) as u16;
        ((e << 10) | (r.next_u64() & 0x3FF) as u16).to_le_bytes()
    }
    fn bytes(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> {
        let mut w = vec![0u8; n];
        for c in w.chunks_mut(8) {
            let v = r.next_u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        w
    }
    fn f16_plane(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> { (0..n).flat_map(|_| f16_small(r)).collect() }
    let iq4 = |r: &mut Q4kR2rRng| {
        let mut w = bytes(r, nexp * ffn * (hidden / 256) * 136);
        for blk in w.chunks_mut(136) { blk[..2].copy_from_slice(&f16_small(r)); }
        w
    };
    let (gate, up) = (iq4(&mut rng), iq4(&mut rng));
    let n_blk = nexp * hidden * (ffn / 256);
    let down_d = f16_plane(&mut rng, n_blk);
    let down_dmin = f16_plane(&mut rng, n_blk);
    let down_scales = bytes(&mut rng, n_blk * 12);
    let down_qh = bytes(&mut rng, n_blk * 32);
    let down_qs = bytes(&mut rng, n_blk * 128);
    let router: Vec<f32> = (0..nexp * hidden).map(|_| 0.05 * (2.0 * rng.unit() - 1.0)).collect();
    let up8 = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_gate, d_up) = (up8(&gate), up8(&up));
    let (d_dd, d_dm, d_ds, d_dqh, d_dqs) = (up8(&down_d), up8(&down_dmin), up8(&down_scales), up8(&down_qh), up8(&down_qs));
    let d_router = upf(&router);
    const M_MAX: usize = 2048;
    let sb = moe_iq4_prefill_scratch_bytes(M_MAX);
    let d_scr = gpu.alloc::<u8>(sb).expect("alloc scratch");
    let d_out = gpu.alloc::<f32>(M_MAX * hidden).expect("alloc out");
    let d_x = gpu.alloc::<f32>(M_MAX * hidden).expect("alloc x");
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    let base: Vec<f32> = (0..M_MAX * hidden).map(|_| 2.0 * (2.0 * rng.unit() - 1.0)).collect();
    let skew: Vec<f32> = (0..M_MAX).flat_map(|t| base[(t % 128) * hidden..(t % 128 + 1) * hidden].to_vec()).collect();
    let run = |m: usize, x: &[f32], tag: &str| -> Vec<u8> {
        d_x.copy_from_host(&x[..m * hidden]).expect("h2d x");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_moe_iq4_prefill(
                    d_x.as_ptr(), d_router.as_ptr(), d_gate.as_ptr(), d_up.as_ptr(),
                    d_dd.as_ptr() as *const u16, d_dm.as_ptr() as *const u16, d_ds.as_ptr(), d_dqh.as_ptr(), d_dqs.as_ptr(),
                    d_out.as_mut_ptr(), d_scr.as_mut_ptr(), sb as i64, m as i32, hidden as i32, ffn as i32, nexp as i32, k as i32)
            };
            assert_eq!(rc, 0, "[{tag}] qwen4moe_moe_iq4_prefill rc={rc}");
            let mut h = vec![0f32; m * hidden];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()), "[{tag}] non-finite output");
            assert!(h.iter().any(|v| *v != 0.0), "[{tag}] all-zero output");
            last = h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_moe_iq4_prefill {tag} {:016x}", kd1_fnv(&last));
        last
    };
    let o500 = run(500, &base, "m=500");
    let o2048 = run(M_MAX, &base, "m=2048");
    assert_eq!(o500[..], o2048[..500 * hidden * 4], "m=500 rows differ from the first 500 rows of the m=2048 call");
    let os = run(M_MAX, &skew, "m=2048-skewed");
    let row = hidden * 4;
    for t in 128..M_MAX {
        assert_eq!(os[t * row..(t + 1) * row], os[(t % 128) * row..(t % 128 + 1) * row], "skewed: row {t} != row {}", t % 128);
    }
    println!("*** PASS (qwen4moe moe_iq4_prefill R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_moe_kq_prefill — qwen4moe PREFILL routed MoE of a Q4_K layer in six launches (bf16 router + x
// sub-block sums, top-8 + per-chunk counts, deterministic expert-sorted pair list + tile table, grouped XMX Q4_K
// gate/up SwiGLU, grouped XMX Q5_K down, slot-order combine). Must be bit-exact across R2R_RUNS launches with
// unrelated dispatches between them; output and scratch are never zeroed between launches. Synthetic weights (all
// 256 experts); inputs: m = 500 independent rows, and m = 2048 rows in 16 repeated 128-row blocks (skewed expert
// load, 16 rows per distinct token). Also checks the rows of the m = 500 call equal the first 500 rows of an
// m = 2048 call on the same leading rows (row independence: the result does not depend on the tile split).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_moe_kq_prefill() {
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_moe_kq_prefill, moe_kq_prefill_scratch_bytes, MOE_KQ_PREFILL_SHAPE};
    let (hidden, ffn, nexp, k) = MOE_KQ_PREFILL_SHAPE;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0xF2_2027);
    // Positive normal fp16 in [2^-10, 2^-6).
    fn f16_small(r: &mut Q4kR2rRng) -> [u8; 2] {
        let e = 5 + (r.next_u64() % 4) as u16;
        ((e << 10) | (r.next_u64() & 0x3FF) as u16).to_le_bytes()
    }
    fn bytes(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> {
        let mut w = vec![0u8; n];
        for c in w.chunks_mut(8) {
            let v = r.next_u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        w
    }
    fn f16_plane(r: &mut Q4kR2rRng, n: usize) -> Vec<u8> { (0..n).flat_map(|_| f16_small(r)).collect() }
    let up8 = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    // Q4_K SOA gate / up planes: d, dmin, scales 12 B, qs 128 B per block (block (e * ffn + r) * hidden/256 + b).
    let q4_blk = nexp * ffn * (hidden / 256);
    let q4 = |r: &mut Q4kR2rRng| {
        [f16_plane(r, q4_blk), f16_plane(r, q4_blk), bytes(r, q4_blk * 12), bytes(r, q4_blk * 128)].map(|p| up8(&p))
    };
    let gate = q4(&mut rng);
    let up = q4(&mut rng);
    let n_blk = nexp * hidden * (ffn / 256);
    let down_d = f16_plane(&mut rng, n_blk);
    let down_dmin = f16_plane(&mut rng, n_blk);
    let down_scales = bytes(&mut rng, n_blk * 12);
    let down_qh = bytes(&mut rng, n_blk * 32);
    let down_qs = bytes(&mut rng, n_blk * 128);
    // bf16 router rows (truncated f32 bits of small uniform values).
    let router: Vec<u16> = (0..nexp * hidden).map(|_| ((0.05 * (2.0 * rng.unit() - 1.0)).to_bits() >> 16) as u16).collect();
    let (d_dd, d_dm, d_ds, d_dqh, d_dqs) = (up8(&down_d), up8(&down_dmin), up8(&down_scales), up8(&down_qh), up8(&down_qs));
    let d_router = gpu.alloc::<u16>(router.len()).expect("alloc");
    d_router.copy_from_host(&router).expect("h2d");
    const M_MAX: usize = 2048;
    let sb = moe_kq_prefill_scratch_bytes(M_MAX);
    let d_scr = gpu.alloc::<u8>(sb).expect("alloc scratch");
    let d_out = gpu.alloc::<f32>(M_MAX * hidden).expect("alloc out");
    let d_x = gpu.alloc::<f32>(M_MAX * hidden).expect("alloc x");
    // Unrelated perturbation dispatch between target launches.
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    let base: Vec<f32> = (0..M_MAX * hidden).map(|_| 2.0 * (2.0 * rng.unit() - 1.0)).collect();
    let skew: Vec<f32> = (0..M_MAX).flat_map(|t| base[(t % 128) * hidden..(t % 128 + 1) * hidden].to_vec()).collect();
    let h = |b: &laiath_kernels::gpu::DeviceBuffer<u8>| b.as_ptr() as *const u16;
    let run = |m: usize, x: &[f32], tag: &str| -> Vec<u8> {
        d_x.copy_from_host(&x[..m * hidden]).expect("h2d x");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_moe_kq_prefill(
                    d_x.as_ptr(), d_router.as_ptr(),
                    h(&gate[0]), h(&gate[1]), gate[2].as_ptr(), gate[3].as_ptr(),
                    h(&up[0]), h(&up[1]), up[2].as_ptr(), up[3].as_ptr(),
                    d_dd.as_ptr() as *const u16, d_dm.as_ptr() as *const u16, d_ds.as_ptr(), d_dqh.as_ptr(), d_dqs.as_ptr(),
                    d_out.as_mut_ptr(), d_scr.as_mut_ptr(), sb as i64, m as i32, hidden as i32, ffn as i32, nexp as i32, k as i32)
            };
            assert_eq!(rc, 0, "[{tag}] qwen4moe_moe_kq_prefill rc={rc}");
            let mut hv = vec![0f32; m * hidden];
            d_out.copy_to_host(&mut hv).expect("d2h out");
            assert!(hv.iter().all(|v| v.is_finite()), "[{tag}] non-finite output");
            assert!(hv.iter().any(|v| *v != 0.0), "[{tag}] all-zero output");
            last = hv.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_moe_kq_prefill {tag} {:016x}", kd1_fnv(&last));
        last
    };
    let o500 = run(500, &base, "m=500");
    let o2048 = run(M_MAX, &base, "m=2048");
    assert_eq!(o500[..], o2048[..500 * hidden * 4], "m=500 rows differ from the first 500 rows of the m=2048 call");
    let os = run(M_MAX, &skew, "m=2048-skewed");
    let row = hidden * 4;
    for t in 128..M_MAX {
        assert_eq!(os[t * row..(t + 1) * row], os[(t % 128) * row..(t % 128 + 1) * row], "skewed: row {t} != row {}", t % 128);
    }
    println!("*** PASS (qwen4moe moe_kq_prefill R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_fa_decode_glue — qwen4moe FA decode glue in one launch (split, RMSNorm + M-RoPE of
// Q and K, bf16 K/V row(pos), indexer raw key), followed at pos % 4 == 3 by the group pooling
// laiath_qwen4exp_idx_pool_m. Must be bit-exact across R2R_RUNS launches with an unrelated dispatch
// between them; q / gate / pools are never zeroed between launches (k is in place, re-uploaded).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_fa_decode_glue() {
    use laiath_kernels::qwen4exp_indexer::laiath_qwen4exp_idx_pool_m;
    use laiath_kernels::qwen4moe::laiath_qwen4moe_fa_decode_glue;
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 256;
    const KVS: usize = NKV * HD;
    const PAGE: usize = 64;
    const IDX_ROW: usize = 256;
    let nb = 8usize;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0xFA_2026);
    let bt: Vec<i32> = vec![5, 2, 7, 0, 3, 6, 1, 4];
    let bf16 = |v: f32| ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
    let rows = nb * PAGE;
    let mut uni = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| s * (2.0 * rng.unit() - 1.0)).collect() };
    let qg = uni(NH * 2 * HD, 3.0);
    let k = uni(NKV * HD, 3.0);
    let v = uni(NKV * HD, 3.0);
    let q_norm: Vec<f32> = uni(HD, 0.25).iter().map(|x| 1.0 + x).collect();
    let k_norm: Vec<f32> = uni(HD, 0.25).iter().map(|x| 1.0 + x).collect();
    let idx_k_raw = uni(128, 2.0);
    let idx_k_norm: Vec<f32> = uni(128, 0.25).iter().map(|x| 1.0 + x).collect();
    let kp: Vec<u16> = uni(rows * KVS, 1.0).into_iter().map(bf16).collect();
    let vp: Vec<u16> = uni(rows * KVS, 1.0).into_iter().map(bf16).collect();
    let ip: Vec<u16> = uni(rows * IDX_ROW, 1.0).into_iter().map(bf16).collect();
    let up_f = |h: &[f32]| { let d = gpu.alloc::<f32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_i = |h: &[i32]| { let d = gpu.alloc::<i32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_u = |h: &[u16]| { let d = gpu.alloc::<u16>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let (d_qg, d_k, d_v) = (up_f(&qg), up_f(&k), up_f(&v));
    let (d_qn, d_kn, d_ikr, d_ikn) = (up_f(&q_norm), up_f(&k_norm), up_f(&idx_k_raw), up_f(&idx_k_norm));
    let (d_kp, d_vp, d_ip) = (up_u(&kp), up_u(&vp), up_u(&ip));
    let d_bt = up_i(&bt);
    let d_sec = up_i(&[11, 11, 10]);
    let d_q = gpu.alloc::<f32>(NH * HD).unwrap();
    let d_gate = gpu.alloc::<f32>(NH * HD).unwrap();
    // Unrelated perturbation dispatch between target launches.
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();

    for &pos in &[326usize, 327] {
        let d_pos = up_i(&[pos as i32; 3]);
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_k.copy_from_host(&k).expect("h2d k");
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_fa_decode_glue(
                    d_qg.as_ptr(), d_q.as_mut_ptr(), d_gate.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_ptr(),
                    d_qn.as_ptr(), d_kn.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                    d_kp.as_mut_ptr(), d_vp.as_mut_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32, pos as i32,
                    d_ikr.as_ptr(), d_ip.as_mut_ptr(), NH as i32, NKV as i32, HD as i32, 64, 1.0e7, 1e-6)
            };
            assert_eq!(rc, 0, "[pos={pos}] qwen4moe_fa_decode_glue rc={rc}");
            if pos % 4 == 3 {
                let rc = unsafe {
                    laiath_qwen4exp_idx_pool_m(
                        d_ip.as_mut_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32, pos as i32, 1, d_ikn.as_ptr(),
                        64, 1.0e7, 1e-6)
                };
                assert_eq!(rc, 0, "[pos={pos}] qwen4exp_idx_pool_m rc={rc}");
            }
            let mut out: Vec<u8> = Vec::new();
            for b in [&d_q, &d_gate] {
                let mut h = vec![0f32; NH * HD];
                b.copy_to_host(&mut h).expect("d2h");
                assert!(h.iter().all(|x| x.is_finite()));
                out.extend(h.iter().flat_map(|x| x.to_bits().to_le_bytes()));
            }
            let mut hk = vec![0f32; NKV * HD];
            d_k.copy_to_host(&mut hk).expect("d2h k");
            out.extend(hk.iter().flat_map(|x| x.to_bits().to_le_bytes()));
            for (b, n) in [(&d_kp, rows * KVS), (&d_vp, rows * KVS), (&d_ip, rows * IDX_ROW)] {
                let mut h = vec![0u16; n];
                b.copy_to_host(&mut h).expect("d2h pool");
                out.extend(h.iter().flat_map(|x| x.to_le_bytes()));
            }
            last = out.clone();
            out
        });
        println!("R2R-HASH r2r_qwen4moe_fa_decode_glue pos={pos} {:016x}", kd1_fnv(&last));
    }
    // Null-idx mode (the qwen4moe decode call, idx_attn_decode owns the indexer): no idx-key work-item,
    // idx_pool must stay byte-identical; q / gate / k / K/V pools bit-exact across runs.
    {
        let pos = 330usize;
        let d_pos = up_i(&[pos as i32; 3]);
        let mut ip_before = vec![0u16; rows * IDX_ROW];
        d_ip.copy_to_host(&mut ip_before).expect("d2h idx");
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_k.copy_from_host(&k).expect("h2d k");
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_fa_decode_glue(
                    d_qg.as_ptr(), d_q.as_mut_ptr(), d_gate.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_ptr(),
                    d_qn.as_ptr(), d_kn.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                    d_kp.as_mut_ptr(), d_vp.as_mut_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32, pos as i32,
                    std::ptr::null(), std::ptr::null_mut(), NH as i32, NKV as i32, HD as i32, 64, 1.0e7, 1e-6)
            };
            assert_eq!(rc, 0, "[pos={pos} no-idx] qwen4moe_fa_decode_glue rc={rc}");
            let mut out: Vec<u8> = Vec::new();
            for b in [&d_q, &d_gate] {
                let mut h = vec![0f32; NH * HD];
                b.copy_to_host(&mut h).expect("d2h");
                assert!(h.iter().all(|x| x.is_finite()));
                out.extend(h.iter().flat_map(|x| x.to_bits().to_le_bytes()));
            }
            let mut hk = vec![0f32; NKV * HD];
            d_k.copy_to_host(&mut hk).expect("d2h k");
            out.extend(hk.iter().flat_map(|x| x.to_bits().to_le_bytes()));
            for b in [&d_kp, &d_vp] {
                let mut h = vec![0u16; rows * KVS];
                b.copy_to_host(&mut h).expect("d2h pool");
                out.extend(h.iter().flat_map(|x| x.to_le_bytes()));
            }
            let mut ip_now = vec![0u16; rows * IDX_ROW];
            d_ip.copy_to_host(&mut ip_now).expect("d2h idx");
            assert!(ip_now == ip_before, "[pos={pos} no-idx] idx_pool was written");
            last = out.clone();
            out
        });
        println!("R2R-HASH r2r_qwen4moe_fa_decode_glue no-idx pos={pos} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe fa_decode_glue R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_hc_q8_widen_bf16 — qwen4moe hc Q8_0 SOA -> BF16 widen (task item K1b). Elementwise, one writer per
// element; must be bit-exact across R2R_RUNS launches with unrelated dispatches between them, the output never
// re-zeroed. Shapes: W_down [256, 8192] (256-element path only), W_up [8192, 256], and [3, 160] (256-element path +
// 32-element tail). Synthetic Q8_0 SOA weights.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_hc_q8_widen() {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_hc_q8_widen_bf16;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x1B_2026_1208u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    // Unrelated perturbation dispatch between target launches.
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();
    for &(rows, n_in) in &[(256usize, 8192usize), (8192, 256), (3, 160)] {
        let n = rows * n_in;
        let d: Vec<u16> = (0..n / 32).map(|_| half::f16::from_f32(0.05 / 127.0 * (0.5 + 0.5 * unit())).to_bits()).collect();
        let q: Vec<i8> = (0..n).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
        let dd = gpu.alloc::<u16>(d.len()).unwrap();
        dd.copy_from_host(&d).unwrap();
        let dq = gpu.alloc::<i8>(q.len()).unwrap();
        dq.copy_from_host(&q).unwrap();
        let out = gpu.alloc::<u16>(n).unwrap();
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_hc_q8_widen_bf16(dd.as_ptr(), dq.as_ptr(), out.as_mut_ptr(), rows as i32, n_in as i32)
            };
            assert_eq!(rc, 0, "[{rows}x{n_in}] qwen4moe_hc_q8_widen_bf16 rc={rc}");
            gpu.sync();
            let mut h = vec![0u16; n];
            out.copy_to_host(&mut h).expect("d2h");
            assert!(h.iter().any(|&v| v != 0));
            let b: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
            last = b.clone();
            b
        });
        println!("R2R-HASH r2r_qwen4moe_hc_q8_widen {rows}x{n_in} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe hc_q8_widen R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_hc_mix_mrow_q8 — m-row (2..20) hc mix of the MTP verify chunk, one persistent launch (S2 perf r3,
// hc track). Bit-exact across R2R_RUNS launches with unrelated dispatches between them (mixed, res, inj_out of all
// rows), and every row bit-identical to laiath_qwen4moe_hc_mix_decode_q8 on that row (the AR decode mix).
// Synthetic Q8_0 SOA weights, distinct inputs per row.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_hc_mix_mrow_q8() {
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_hc_mix_decode_q8, laiath_qwen4moe_hc_mix_mrow_q8, HC_MIX_DECODE_SCRATCH, HC_MIX_DECODE_SHAPE,
        HC_MIX_MROW_ROWS_MAX,
    };
    let (hc, hidden, low_rank) = HC_MIX_DECODE_SHAPE;
    let wide = hc * hidden;
    let mm = HC_MIX_MROW_ROWS_MAX.min(5); // row range of the original entry (the cap is now 80)
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x4D_2026_1209u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let res0: Vec<f32> = (0..mm * wide).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let bo: Vec<f32> = (0..mm * hidden).map(|_| 2.0 * unit() - 1.0).collect();
    let inj_prev: Vec<f32> = (0..mm * hc).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let gamma: Vec<f32> = (0..wide).map(|_| 1.0 + 0.5 * (2.0 * unit() - 1.0)).collect();
    let mut q8 = |rows: usize, n_in: usize, amax: f32| -> (Vec<u16>, Vec<i8>) {
        let d: Vec<u16> = (0..rows * n_in / 32).map(|_| half::f16::from_f32(amax / 127.0 * (0.5 + 0.5 * unit())).to_bits()).collect();
        let q: Vec<i8> = (0..rows * n_in).map(|_| ((unit() * 255.0) as i32 - 127).clamp(-127, 127) as i8).collect();
        (d, q)
    };
    let (wi_d, wi_q) = q8(hc, wide, 0.05);
    let (wd_d, wd_q) = q8(low_rank, wide, 0.05);
    let (wu_d, wu_q) = q8(wide, low_rank, 0.2);
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upu = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upi = |v: &[i8]| { let d = gpu.alloc::<i8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_bo, d_ip, d_g) = (upf(&bo), upf(&inj_prev), upf(&gamma));
    let (d_wid, d_wiq) = (upu(&wi_d), upi(&wi_q));
    let (d_wdd, d_wdq) = (upu(&wd_d), upi(&wd_q));
    let (d_wud, d_wuq) = (upu(&wu_d), upi(&wu_q));
    let d_res = gpu.alloc::<f32>(mm * wide).unwrap();
    let d_sc = gpu.alloc::<f32>(mm * low_rank).unwrap();
    let d_mixed = gpu.alloc::<f32>(mm * hidden).unwrap();
    let d_io = gpu.alloc::<f32>(mm * hc).unwrap();
    let d_sc1 = gpu.alloc::<f32>(HC_MIX_DECODE_SCRATCH).unwrap();
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    let read = |n: usize, inject: bool| -> Vec<u8> {
        let mut m = vec![0f32; n * hidden];
        d_mixed.copy_to_host(&mut m).expect("d2h mixed");
        let mut r = vec![0f32; mm * wide];
        d_res.copy_to_host(&mut r).expect("d2h res");
        let mut io = vec![0f32; mm * hc];
        if inject {
            d_io.copy_to_host(&mut io).expect("d2h inj_out");
        }
        assert!(m.iter().chain(&r[..n * wide]).chain(&io[..n * hc]).all(|v| v.is_finite()));
        assert!(m.iter().any(|v| *v != 0.0));
        m.iter().chain(&r[..n * wide]).chain(&io[..n * hc]).flat_map(|v| v.to_bits().to_le_bytes()).collect()
    };
    // (name, mode, inject): mode 2 INIT, 1 COMBINE, 0 NORM_ONLY.
    let cases = [("init+inj", 2, true), ("combine+inj", 1, true), ("norm_only+inj", 0, true), ("combine-head", 1, false)];
    let mut skipped = Vec::new();
    for n in 2..=mm {
        // rc -5 is the kernel's documented device verdict (esimd_qwen4moe_hc_mix_mrow.cpp header): the 64-WG grid
        // cannot be co-resident on this device, nothing is launched and the engine runs m single-row mixes
        // (qwen4moe_prefill.rs). Probe once per m (the verdict is per m and per device, decided before any launch).
        d_res.copy_from_host(&res0).expect("h2d res");
        let probe = unsafe {
            laiath_qwen4moe_hc_mix_mrow_q8(
                2, n as i32, d_res.as_mut_ptr(), d_bo.as_ptr(), d_ip.as_ptr(), d_g.as_ptr(), d_wid.as_ptr(), d_wiq.as_ptr(),
                d_wdd.as_ptr(), d_wdq.as_ptr(), d_wud.as_ptr(), d_wuq.as_ptr(), d_sc.as_mut_ptr(),
                d_mixed.as_mut_ptr(), d_io.as_mut_ptr(), hc as i32, hidden as i32, low_rank as i32, 1e-6)
        };
        if probe == -5 {
            println!("SKIP: r2r_qwen4moe_hc_mix_mrow_q8 m={n}: rc=-5, the m-row grid is not co-resident on this device (engine falls back to per-row mixes)");
            skipped.push(n);
            continue;
        }
        assert_eq!(probe, 0, "[m={n} probe] qwen4moe_hc_mix_mrow_q8 rc={probe}");
        for (name, mode, inject) in cases {
            let bo_p = if mode == 0 { std::ptr::null() } else { d_bo.as_ptr() };
            let (wid, wiq, io) = if inject {
                (d_wid.as_ptr(), d_wiq.as_ptr(), d_io.as_mut_ptr())
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
            };
            let mut last = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                d_res.copy_from_host(&res0).expect("h2d res");
                let rc = unsafe {
                    elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                    laiath_qwen4moe_hc_mix_mrow_q8(
                        mode, n as i32, d_res.as_mut_ptr(), bo_p, d_ip.as_ptr(), d_g.as_ptr(), wid, wiq,
                        d_wdd.as_ptr(), d_wdq.as_ptr(), d_wud.as_ptr(), d_wuq.as_ptr(), d_sc.as_mut_ptr(),
                        d_mixed.as_mut_ptr(), io, hc as i32, hidden as i32, low_rank as i32, 1e-6)
                };
                assert_eq!(rc, 0, "[m={n} {name}] qwen4moe_hc_mix_mrow_q8 rc={rc}");
                last = read(n, inject);
                last.clone()
            });
            // Reference: the AR decode mix on each row.
            d_res.copy_from_host(&res0).expect("h2d res");
            for t in 0..n {
                let rc = unsafe {
                    laiath_qwen4moe_hc_mix_decode_q8(
                        mode, d_res.as_mut_ptr().add(t * wide), if mode == 0 { std::ptr::null() } else { d_bo.as_ptr().add(t * hidden) },
                        d_ip.as_ptr().add(t * hc), d_g.as_ptr(), wid, wiq, d_wdd.as_ptr(), d_wdq.as_ptr(), d_wud.as_ptr(),
                        d_wuq.as_ptr(), d_sc1.as_mut_ptr(), d_mixed.as_mut_ptr().add(t * hidden),
                        if inject { d_io.as_mut_ptr().add(t * hc) } else { std::ptr::null_mut() },
                        hc as i32, hidden as i32, low_rank as i32, 1e-6)
                };
                assert_eq!(rc, 0, "[m={n} {name}] reference row {t} rc={rc}");
            }
            let reference = read(n, inject);
            let nd = last.chunks(4).zip(reference.chunks(4)).filter(|(a, b)| a != b).count();
            assert_eq!(nd, 0, "[m={n} {name}] m-row launch differs from the per-row AR mix in {nd} values");
            println!("R2R-HASH r2r_qwen4moe_hc_mix_mrow_q8 m={n} mode={name} {:016x} (= per-row AR)", kd1_fnv(&last));
        }
    }
    println!("*** PASS (qwen4moe hc_mix_mrow_q8 R2R, bit-exact x{R2R_RUNS}, rows = AR mix; skipped m={skipped:?}) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_idx_attn_mrow — m-row (2..5) indexer group + sparse FA of the MTP verify chunk (S2 perf r3,
// attention track). Bit-exact across R2R_RUNS calls with unrelated dispatches between them (out of all rows and the
// whole index pool, restored before each call), and every row bit-identical to laiath_qwen4moe_idx_attn_decode at
// pos + t (the AR decode indexer, calls in row order). Synthetic bf16 weights / pools, 8192-position context,
// positions straddling a pooled-group boundary and the top_g identity -> rank select switch.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_idx_attn_mrow() {
    use laiath_kernels::qwen4moe::{
        idx_attn_decode_scratch, idx_attn_mrow_ld_s, idx_attn_mrow_scratch, laiath_qwen4moe_idx_attn_decode,
        laiath_qwen4moe_idx_attn_mrow, IDX_ATTN_MROW_MAX,
    };
    const CTX: usize = 8192;
    const PAGE: usize = 64;
    const NB: usize = CTX / PAGE;
    const HIDDEN: usize = 2048;
    const OUT_ROW: usize = 16 * 256;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x1DA7_2026_1209u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let bf = |v: f32| -> u16 { ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16 };
    let mm = IDX_ATTN_MROW_MAX;
    let up16 = |v: &[u16]| { let b = gpu.alloc::<u16>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let upf = |v: &[f32]| { let b = gpu.alloc::<f32>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let iq: Vec<u16> = (0..512 * HIDDEN).map(|_| bf(0.05 * (2.0 * unit() - 1.0))).collect();
    let ik: Vec<u16> = (0..128 * HIDDEN).map(|_| bf(0.05 * (2.0 * unit() - 1.0))).collect();
    let qn: Vec<f32> = (0..128).map(|_| 0.5 + unit()).collect();
    let kn: Vec<f32> = (0..128).map(|_| 0.5 + unit()).collect();
    let pool0: Vec<u16> = (0..CTX * 256).map(|_| bf(2.0 * unit() - 1.0)).collect();
    let kv: Vec<u16> = (0..CTX * 512).map(|_| bf(2.0 * unit() - 1.0)).collect();
    let vv: Vec<u16> = (0..CTX * 512).map(|_| bf(2.0 * unit() - 1.0)).collect();
    let x: Vec<f32> = (0..mm * HIDDEN).map(|_| 2.0 * unit() - 1.0).collect();
    let fq: Vec<f32> = (0..mm * OUT_ROW).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let bt: Vec<i32> = (0..NB as i32).rev().collect();
    let (d_iq, d_ik, d_qn, d_kn) = (up16(&iq), up16(&ik), upf(&qn), upf(&kn));
    let (d_pool, d_k, d_v, d_x, d_fq) = (up16(&pool0), up16(&kv), up16(&vv), upf(&x), upf(&fq));
    let d_bt = { let b = gpu.alloc::<i32>(NB).unwrap(); b.copy_from_host(&bt).unwrap(); b };
    let d_out = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let (mf, mu) = idx_attn_mrow_scratch(CTX);
    let ld_s = idx_attn_mrow_ld_s(CTX) as i32;
    let d_scr = gpu.alloc::<f32>(mf).unwrap();
    let d_ctr = { let b = gpu.alloc::<u32>(mu).unwrap(); b.copy_from_host(&vec![0u32; mu]).unwrap(); b };
    let (af, au) = idx_attn_decode_scratch(CTX);
    let d_scr1 = gpu.alloc::<f32>(af).unwrap();
    let d_ctr1 = { let b = gpu.alloc::<u32>(au).unwrap(); b.copy_from_host(&vec![0u32; au]).unwrap(); b };
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let read = |n: usize| -> Vec<u8> {
        let mut o = vec![0f32; n * OUT_ROW];
        d_out.copy_to_host(&mut o).expect("d2h out");
        let mut p = vec![0u16; CTX * 256];
        d_pool.copy_to_host(&mut p).expect("d2h pool");
        assert!(o.iter().all(|v| v.is_finite()) && o.iter().any(|v| *v != 0.0));
        o.iter().flat_map(|v| v.to_bits().to_le_bytes()).chain(p.iter().flat_map(|v| v.to_le_bytes())).collect()
    };
    let scale = 1.0f32 / 16.0;
    for (pos, n) in [(2046usize, 3usize), (2048, 5), (4093, 3), (8190, 2)] {
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_pool.copy_from_host(&pool0).expect("h2d pool");
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_idx_attn_mrow(
                    n as i32, d_x.as_ptr(), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(),
                    d_pool.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, d_fq.as_ptr(), d_k.as_ptr(),
                    d_v.as_ptr(), 512, CTX as i32, pos as i32, 512, 16, 2, HIDDEN as i32, 64, 1e7, 1e-6, scale,
                    d_out.as_mut_ptr(), d_scr.as_mut_ptr(), ld_s, d_ctr.as_mut_ptr())
            };
            assert_eq!(rc, 0, "[pos={pos} m={n}] qwen4moe_idx_attn_mrow rc={rc}");
            last = read(n);
            last.clone()
        });
        d_pool.copy_from_host(&pool0).expect("h2d pool");
        for t in 0..n {
            let rc = unsafe {
                laiath_qwen4moe_idx_attn_decode(
                    d_x.as_ptr().add(t * HIDDEN), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(),
                    d_pool.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, d_fq.as_ptr().add(t * OUT_ROW),
                    d_k.as_ptr(), d_v.as_ptr(), 512, CTX as i32, (pos + t) as i32, 512, 16, 2, HIDDEN as i32, 64, 1e7,
                    1e-6, scale, d_out.as_mut_ptr().add(t * OUT_ROW), d_scr1.as_mut_ptr(), d_ctr1.as_mut_ptr())
            };
            assert_eq!(rc, 0, "[pos={pos} m={n}] AR reference row {t} rc={rc}");
        }
        let reference = read(n);
        let nd = last.chunks(4).zip(reference.chunks(4)).filter(|(a, b)| a != b).count();
        assert_eq!(nd, 0, "[pos={pos} m={n}] m-row call differs from the per-row AR indexer in {nd} words");
        println!("R2R-HASH r2r_qwen4moe_idx_attn_mrow pos={pos} m={n} {:016x} (= per-row AR)", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe idx_attn_mrow R2R, bit-exact x{R2R_RUNS}, = per-row AR) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_q8_0_mrow — m-row (2..5) Q8_0 SOA matvec over the FA layer's Q+gate / K / V projections in one
// launch (S2 perf r3, q8 track). Bit-exact across R2R_RUNS launches with unrelated dispatches between them, and
// every output bit-identical to the per-row loop it replaces (M=1 laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd
// per row and per matrix). Synthetic Q8_0 SOA weights 8192 / 512 / 512 x 2048.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_q8_mrow() {
    use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd;
    use laiath_kernels::qwen4moe_q8_mrow::{laiath_qwen4moe_q8_0_mrow, Q8MrowMat, Q8_MROW_M_MAX, Q8_MROW_NCOLS};
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let ncols = Q8_MROW_NCOLS;
    let mm = Q8_MROW_M_MAX;
    let mut seed = 0x51_2026_1209u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let rows = [8192usize, 512, 512];
    let mut sc = Vec::new();
    let mut va = Vec::new();
    let mut out = Vec::new();
    for &n in &rows {
        let d: Vec<u16> = (0..n * ncols / 32).map(|_| half::f16::from_f32(0.02 / 127.0 * (0.5 + unit())).to_bits()).collect();
        let q: Vec<i8> = (0..n * ncols).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
        let dd = gpu.alloc::<u16>(d.len()).unwrap();
        dd.copy_from_host(&d).unwrap();
        let dq = gpu.alloc::<i8>(q.len()).unwrap();
        dq.copy_from_host(&q).unwrap();
        sc.push(dd);
        va.push(dq);
        out.push(gpu.alloc::<f32>(mm * n).unwrap());
    }
    let xh: Vec<f32> = (0..mm * ncols).map(|_| 4.0 * (2.0 * unit() - 1.0)).collect();
    let x = gpu.alloc::<f32>(xh.len()).unwrap();
    x.copy_from_host(&xh).unwrap();
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();
    let mats = |i: usize| Q8MrowMat { sc: sc[i].as_ptr(), va: va[i].as_ptr(), out: out[i].as_mut_ptr(), nrows: rows[i] as i32 };
    let read = |m: usize| -> Vec<u8> {
        let mut b = Vec::new();
        for (i, &n) in rows.iter().enumerate() {
            let mut h = vec![0f32; m * n];
            out[i].copy_to_host(&mut h).expect("d2h");
            assert!(h.iter().all(|v| v.is_finite()) && h.iter().any(|v| *v != 0.0));
            b.extend(h.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        }
        b
    };
    for m in 2..=mm {
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            for (i, &n) in rows.iter().enumerate() {
                out[i].copy_from_host(&vec![0f32; mm * n]).expect("h2d zero");
            }
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_q8_0_mrow([mats(0), mats(1), mats(2)], x.as_ptr(), ncols as i32, m as i32)
            };
            assert_eq!(rc, 0, "[m={m}] qwen4moe_q8_0_mrow rc={rc}");
            gpu.sync();
            last = read(m);
            last.clone()
        });
        // Reference: the per-row loop.
        for (i, &n) in rows.iter().enumerate() {
            for t in 0..m {
                let rc = unsafe {
                    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                        sc[i].as_ptr() as *const u8, va[i].as_ptr() as *const u8, x.as_ptr().add(t * ncols),
                        out[i].as_mut_ptr().add(t * n), n as i32, ncols as i32)
                };
                assert_eq!(rc, 0, "[m={m}] reference matrix {i} row {t} rc={rc}");
            }
        }
        gpu.sync();
        let reference = read(m);
        let nd = last.chunks(4).zip(reference.chunks(4)).filter(|(a, b)| a != b).count();
        assert_eq!(nd, 0, "[m={m}] m-row launch differs from the per-row loop in {nd} values");
        println!("R2R-HASH r2r_qwen4moe_q8_mrow m={m} {:016x} (= per-row loop)", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe q8_0_mrow R2R, bit-exact x{R2R_RUNS}, = per-row loop) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_q5k_mrow + MTP glue rows (cat rows, row broadcast, router + gate): the qwen4moe MTP block's
// batched row kernels (S2 perf r3, mtp track). Bit-exact across R2R_RUNS launches with unrelated dispatches between
// them, and the Q5_K m-row output bit-identical to the per-row loop it replaces (laiath_dequant_matvec_q5_k_soa_aosparity
// per row and per matrix). Synthetic Q5_K SOA weights 2048 x 4096 (eh_proj) and 512 / 512 x 2048 (shexp gate + up).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_mtp_rows() {
    use laiath_kernels::dequant::laiath_dequant_matvec_q5_k_soa_aosparity;
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe_mtp_rows::{
        laiath_qwen4moe_mtp_cat_rows, laiath_qwen4moe_q5k_mrow, laiath_qwen4moe_router_gate_rows, laiath_qwen4moe_rows_bcast_f32,
        Q5kMrowMat, Q5K_MROW_M_MAX,
    };
    struct Q5 {
        d: DeviceBuffer<u16>,
        dm: DeviceBuffer<u16>,
        sc: DeviceBuffer<u8>,
        qh: DeviceBuffer<u8>,
        qs: DeviceBuffer<u8>,
        out: DeviceBuffer<f32>,
        n: usize,
        k: usize,
    }
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mm = Q5K_MROW_M_MAX;
    let mut seed = 0x51_2026_1209_0040u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let shapes = [(2048usize, 4096usize), (512, 2048), (512, 2048)];
    let up8 = |v: &[u8]| {
        let b = gpu.alloc::<u8>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let up16 = |v: &[u16]| {
        let b = gpu.alloc::<u16>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let mut ws: Vec<Q5> = Vec::new();
    for &(n, k) in &shapes {
        let nb = n * k / 256;
        let d: Vec<u16> = (0..nb).map(|_| half::f16::from_f32(10f32.powf(-3.5 + 1.5 * unit())).to_bits()).collect();
        let dm: Vec<u16> = (0..nb).map(|_| half::f16::from_f32(10f32.powf(-4.0 + 1.5 * unit())).to_bits()).collect();
        let sc: Vec<u8> = (0..nb * 12).map(|_| (unit() * 256.0) as u32 as u8).collect();
        let qh: Vec<u8> = (0..nb * 32).map(|_| (unit() * 256.0) as u32 as u8).collect();
        let qs: Vec<u8> = (0..nb * 128).map(|_| (unit() * 256.0) as u32 as u8).collect();
        ws.push(Q5 {
            d: up16(&d), dm: up16(&dm), sc: up8(&sc), qh: up8(&qh), qs: up8(&qs),
            out: gpu.alloc::<f32>(mm * n).unwrap(), n, k,
        });
    }
    let mat = |w: &Q5| Q5kMrowMat {
        d: w.d.as_ptr() as *const u8, dmin: w.dm.as_ptr() as *const u8, sc: w.sc.as_ptr(), qh: w.qh.as_ptr(),
        qs: w.qs.as_ptr(), out: w.out.as_mut_ptr(), nrows: w.n as i32,
    };
    let xa_h: Vec<f32> = (0..mm * 4096).map(|_| 4.0 * (2.0 * unit() - 1.0)).collect();
    let xa = gpu.alloc::<f32>(xa_h.len()).unwrap();
    xa.copy_from_host(&xa_h).unwrap();
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();
    let read_mats = |idx: &[usize], m: usize| -> Vec<u8> {
        let mut b = Vec::new();
        for &i in idx {
            let mut h = vec![0f32; m * ws[i].n];
            ws[i].out.copy_to_host(&mut h).expect("d2h");
            assert!(h.iter().all(|v| v.is_finite()) && h.iter().any(|v| *v != 0.0));
            b.extend(h.iter().flat_map(|v| v.to_bits().to_le_bytes()));
        }
        b
    };
    for (cname, idx) in [("eh_proj", &[0usize][..]), ("gate_up", &[1usize, 2][..])] {
        let ncols = ws[idx[0]].k;
        for m in [1usize, 2, 3, 4, 8, 12] {
            let mut last = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                for &i in idx {
                    ws[i].out.copy_from_host(&vec![0f32; mm * ws[i].n]).expect("h2d zero");
                }
                let mut mats = [Q5kMrowMat::NONE; 3];
                for (j, &i) in idx.iter().enumerate() {
                    mats[j] = mat(&ws[i]);
                }
                let rc = unsafe {
                    elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                    laiath_qwen4moe_q5k_mrow(mats, xa.as_ptr(), ncols as i32, m as i32)
                };
                assert_eq!(rc, 0, "[{cname} m={m}] qwen4moe_q5k_mrow rc={rc}");
                gpu.sync();
                last = read_mats(idx, m);
                last.clone()
            });
            for &i in idx {
                let w = &ws[i];
                for t in 0..m {
                    let rc = unsafe {
                        laiath_dequant_matvec_q5_k_soa_aosparity(
                            w.d.as_ptr() as *const u8, w.dm.as_ptr() as *const u8, w.sc.as_ptr(), w.qh.as_ptr(),
                            w.qs.as_ptr(), xa.as_ptr().add(t * ncols), w.out.as_mut_ptr().add(t * w.n), w.n as i32,
                            ncols as i32)
                    };
                    assert_eq!(rc, 0);
                }
            }
            gpu.sync();
            let reference = read_mats(idx, m);
            let nd = last.chunks(4).zip(reference.chunks(4)).filter(|(a, b)| a != b).count();
            assert_eq!(nd, 0, "[{cname} m={m}] m-row launch differs from the per-row loop in {nd} values");
            println!("R2R-HASH r2r_qwen4moe_mtp_rows q5k {cname} m={m} {:016x} (= per-row loop)", kd1_fnv(&last));
        }
    }
    // Glue rows: cat rows (m = 3, hc = 4), bcast (k = 8), router + gate (256 + 1).
    let (m, hc, h) = (3usize, 4usize, 2048usize);
    let upf = |v: &[f32]| {
        let b = gpu.alloc::<f32>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let e = upf(&xa_h[..m * h]);
    let g = upf(&xa_h[m * h..m * h + h].iter().map(|v| 1.0 + 0.1 * v).collect::<Vec<_>>());
    let xn = upf(&xa_h[..m * hc * h]);
    let w0 = upf(&(0..256 * h).map(|i| xa_h[i % xa_h.len()] * 0.01).collect::<Vec<_>>());
    let w1 = upf(&xa_h[7..7 + h].iter().map(|v| v * 0.01).collect::<Vec<_>>());
    let cat = gpu.alloc::<f32>(m * hc * 2 * h).unwrap();
    let rep = gpu.alloc::<f32>(m * 8 * h).unwrap();
    let o0 = gpu.alloc::<f32>(m * 256).unwrap();
    let o1 = gpu.alloc::<f32>(m).unwrap();
    let rd = |b: &DeviceBuffer<f32>, n: usize| -> Vec<u8> {
        let mut v = vec![0f32; n];
        b.copy_to_host(&mut v).expect("d2h");
        v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    };
    let mut last = Vec::new();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
            laiath_qwen4moe_mtp_cat_rows(e.as_ptr(), g.as_ptr(), xn.as_ptr(), cat.as_mut_ptr(), m as i32, hc as i32, h as i32, 1e-6)
                | laiath_qwen4moe_rows_bcast_f32(rep.as_mut_ptr(), e.as_ptr(), (m * 8) as i32, 8, h as i32)
                | laiath_qwen4moe_router_gate_rows(
                    w0.as_ptr(), o0.as_mut_ptr(), 256, w1.as_ptr(), o1.as_mut_ptr(), 1, e.as_ptr(), m as i32, h as i32)
        };
        assert_eq!(rc, 0, "glue rows rc={rc}");
        gpu.sync();
        let mut b = rd(&cat, m * hc * 2 * h);
        b.extend(rd(&rep, m * 8 * h));
        b.extend(rd(&o0, m * 256));
        b.extend(rd(&o1, m));
        last = b.clone();
        b
    });
    println!("R2R-HASH r2r_qwen4moe_mtp_rows glue {:016x}", kd1_fnv(&last));
    println!("*** PASS (qwen4moe MTP rows R2R, bit-exact x{R2R_RUNS}, q5k m-row = per-row loop) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_gdn_core1_rows — qwen4moe MTP verify GDN core over m = 2..8 rows, one recurrence launch walking
// the rows + the m-row ssm_out (S2 perf r3, GDN2 track). Must be bit-exact across R2R_RUNS launches with
// unrelated dispatches between them (every run restarts from the same live state / conv state; slots, outputs
// and scratch are never zeroed), and bit-identical to laiath_qwen4moe_gdn_core_rows (m + 1 launches, itself
// bit-identical to the AR steps) on the same inputs (m > 5: core_rows on rows 0..4 then 4..m, K-M16). out [m, hidden], every state / conv snapshot slot, the live
// state and the conv twin are compared. Synthetic weights; the snapshot chain is the verify's (row t reads slot
// t - 1, writes slot t; the last row writes the live state / conv twin).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_gdn_core1_rows() {
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_gdn_core1_rows, laiath_qwen4moe_gdn_core_rows, GDN_CORE1_ROWS_M_MAX, GDN_CORE_DECODE_SCRATCH,
        GDN_CORE_DECODE_SHAPE, GDN_ROWS_M_MAX,
    };
    const MM: usize = GDN_CORE1_ROWS_M_MAX;
    let (n_qk, n_v, s_k, hidden) = GDN_CORE_DECODE_SHAPE;
    let (qkv_dim, v_dim) = (2 * n_qk * s_k + n_v * s_k, n_v * s_k);
    let mm = MM;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0xC1_2026u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut sym = |s: f32| -> f32 { s * (2.0 * unit() - 1.0) };
    let conv_w: Vec<f32> = (0..qkv_dim * 4).map(|_| sym(0.5)).collect();
    let ssm_a: Vec<f32> = (0..n_v).map(|_| -0.1 - sym(1.0).abs() * 4.0).collect();
    let dt_bias: Vec<f32> = (0..n_v).map(|_| sym(1.0)).collect();
    let ssm_norm: Vec<f32> = (0..s_k).map(|_| 1.0 + sym(0.2)).collect();
    let nsc = hidden * v_dim / 32;
    let mut out_sc: Vec<u16> = Vec::with_capacity(nsc);
    for _ in 0..nsc {
        let e = 5 + ((sym(1.0) + 1.0) * 2.0) as u16;
        out_sc.push((e << 10) | ((sym(1.0) + 1.0) * 511.0) as u16);
    }
    let out_va: Vec<i8> = (0..hidden * v_dim).map(|_| (sym(127.0)) as i8).collect();
    let state0: Vec<f32> = (0..n_v * s_k * s_k).map(|_| sym(0.05)).collect();
    let cs0: Vec<f32> = (0..qkv_dim * 3).map(|_| sym(1.0)).collect();
    let qkv: Vec<f32> = (0..mm * qkv_dim).map(|_| sym(2.0)).collect();
    let alpha: Vec<f32> = (0..mm * n_v).map(|_| sym(3.0)).collect();
    let beta: Vec<f32> = (0..mm * n_v).map(|_| sym(3.0)).collect();
    let gate: Vec<f32> = (0..mm * v_dim).map(|_| sym(3.0)).collect();
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_cw, d_sa, d_dt, d_sn) = (upf(&conv_w), upf(&ssm_a), upf(&dt_bias), upf(&ssm_norm));
    let d_sc = gpu.alloc::<u16>(nsc).expect("alloc sc");
    d_sc.copy_from_host(&out_sc).expect("h2d sc");
    let d_va = gpu.alloc::<i8>(hidden * v_dim).expect("alloc va");
    d_va.copy_from_host(&out_va).expect("h2d va");
    let (d_qkv, d_alpha, d_beta, d_gate) = (upf(&qkv), upf(&alpha), upf(&beta), upf(&gate));
    let d_state = gpu.alloc::<f32>(state0.len()).unwrap();
    let d_cs = upf(&cs0);
    let d_csn = gpu.alloc::<f32>(cs0.len()).unwrap();
    let st_slot: Vec<_> = (0..mm).map(|_| gpu.alloc::<f32>(state0.len()).unwrap()).collect();
    let cv_slot: Vec<_> = (0..mm).map(|_| gpu.alloc::<f32>(cs0.len()).unwrap()).collect();
    let d_out = gpu.alloc::<f32>(mm * hidden).unwrap();
    let d_o = gpu.alloc::<f32>(mm * GDN_CORE_DECODE_SCRATCH.0).unwrap();
    let d_part = gpu.alloc::<f32>(mm * GDN_CORE_DECODE_SCRATCH.1).unwrap();
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();

    for m in 2..=mm {
        let mut ci = [std::ptr::null::<f32>(); MM];
        let mut co = [std::ptr::null_mut::<f32>(); MM];
        let mut si = [std::ptr::null::<f32>(); MM];
        let mut so = [std::ptr::null_mut::<f32>(); MM];
        for t in 0..m {
            ci[t] = if t == 0 { d_cs.as_ptr() } else { cv_slot[t - 1].as_ptr() };
            co[t] = if t + 1 < m { cv_slot[t].as_mut_ptr() } else { d_csn.as_mut_ptr() };
            si[t] = if t == 0 { d_state.as_ptr() } else { st_slot[t - 1].as_ptr() };
            so[t] = if t + 1 < m { st_slot[t].as_mut_ptr() } else { d_state.as_mut_ptr() };
        }
        let read = || -> Vec<u8> {
            let mut b = Vec::new();
            let mut h = vec![0f32; m * hidden];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|v| v.is_finite()) && h.iter().any(|v| *v != 0.0));
            b.extend(h.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            let mut st = vec![0f32; state0.len()];
            d_state.copy_to_host(&mut st).expect("d2h state");
            assert!(st.iter().zip(&state0).any(|(a, b)| a != b), "state not updated");
            b.extend(st.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            let mut cn = vec![0f32; cs0.len()];
            d_csn.copy_to_host(&mut cn).expect("d2h conv");
            b.extend(cn.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            for t in 0..m - 1 {
                st_slot[t].copy_to_host(&mut st).expect("d2h slot");
                b.extend(st.iter().flat_map(|v| v.to_bits().to_le_bytes()));
                cv_slot[t].copy_to_host(&mut cn).expect("d2h conv slot");
                b.extend(cn.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            }
            b
        };
        // core_rows rows [r0, r0 + n) of the chain (inputs / outputs / scratch offset by r0 rows).
        let launch_at = |core1: bool, r0: usize, n: usize| -> i32 {
            let f = if core1 { laiath_qwen4moe_gdn_core1_rows } else { laiath_qwen4moe_gdn_core_rows };
            unsafe {
                f(d_qkv.as_ptr().add(r0 * qkv_dim), d_alpha.as_ptr().add(r0 * n_v), d_beta.as_ptr().add(r0 * n_v),
                  d_gate.as_ptr().add(r0 * v_dim), ci.as_ptr().add(r0), co.as_ptr().add(r0),
                  si.as_ptr().add(r0), so.as_ptr().add(r0), d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(),
                  d_sc.as_ptr(), d_va.as_ptr(), d_out.as_mut_ptr().add(r0 * hidden),
                  d_o.as_mut_ptr().add(r0 * GDN_CORE_DECODE_SCRATCH.0),
                  d_part.as_mut_ptr().add(r0 * GDN_CORE_DECODE_SCRATCH.1),
                  n as i32, n_qk as i32, n_v as i32, s_k as i32, hidden as i32)
            }
        };
        // Reference for m > GDN_ROWS_M_MAX (K-M16): core_rows on rows 0..4, then on rows 4..m continuing the chain
        // from slot 3 (each row is the AR core step, so the split chain equals one m-row chain).
        let launch = |core1: bool| -> i32 {
            if core1 || m <= GDN_ROWS_M_MAX {
                launch_at(core1, 0, m)
            } else {
                let rc = launch_at(false, 0, 4);
                if rc != 0 { rc } else { launch_at(false, 4, m - 4) }
            }
        };
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_state.copy_from_host(&state0).expect("h2d state");
            unsafe { elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255) };
            let rc = launch(true);
            assert_eq!(rc, 0, "[m={m}] qwen4moe_gdn_core1_rows rc={rc}");
            gpu.sync();
            last = read();
            last.clone()
        });
        d_state.copy_from_host(&state0).expect("h2d state");
        let rc = launch(false);
        assert_eq!(rc, 0, "[m={m}] reference qwen4moe_gdn_core_rows rc={rc} (split 4 + {} when m > 5)", m.saturating_sub(4));
        gpu.sync();
        let reference = read();
        if gdn_k2r_on() {
            // K2R: out rows within tolerance of core_rows (different K2 sum order), states / conv still bitwise
            // (K1 unchanged); core1_rows itself is R2R bitwise (assert_r2r_bitexact above).
            let no = m * hidden;
            let f = |c: &[u8]| f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let (got, want): (Vec<f32>, Vec<f32>) = (last.chunks(4).map(f).collect(), reference.chunks(4).map(f).collect());
            let mut mx = 0f32;
            for i in 0..no {
                let d = (got[i] - want[i]).abs();
                mx = mx.max(d);
                assert!(d <= GDN_K2R_OUT_ATOL + GDN_K2R_OUT_RTOL * want[i].abs(),
                        "[m={m}] K2R out[{i}] {:e} vs core_rows {:e}", got[i], want[i]);
            }
            let nd = got[no..].iter().zip(&want[no..]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(nd, 0, "[m={m}] K2R: core1_rows state / conv differ from core_rows in {nd} values");
            println!("R2R-HASH r2r_qwen4moe_gdn_core1_rows m={m} {:016x} (K2R: out max|d| vs core_rows {mx:.3e}, \
                      state/conv = core_rows)", kd1_fnv(&last));
        } else {
            let nd = last.chunks(4).zip(reference.chunks(4)).filter(|(a, b)| a != b).count();
            assert_eq!(nd, 0, "[m={m}] core1_rows differs from core_rows in {nd} values");
            println!("R2R-HASH r2r_qwen4moe_gdn_core1_rows m={m} {:016x} (= core_rows)", kd1_fnv(&last));
        }
    }
    println!("*** PASS (qwen4moe gdn_core1_rows R2R, bit-exact x{R2R_RUNS}, {}) ***",
             if gdn_k2r_on() { "K2R: out within tolerance of core_rows, state/conv = core_rows" } else { "= core_rows" });
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_gdn_core1_rows_lazy — K-M14 lazy GDN commit of the MTP verify (rows logged, only the state after
// the last row stored, kept rows replayed by the next launch or an m = 0 materialize). A schedule of verify rounds
// (m = 2..5, every kept-row count incl. full accept), materializes (settle / m = 1 verify / prefill), and log
// overflows (pending + m > GDN_LAZY_LOG_ROWS: replay stored into the base, log buffer flip, incl. pending + m == 8)
// runs once through the lazy kernel with the engine's bookkeeping and once through laiath_qwen4moe_gdn_core1_rows
// with per-row slots and slot -> live restores. Every round's out [m, hidden], conv twin and effective live state
// (base + pending rows, replayed into a copy) must be bit-identical, and the lazy schedule bit-exact across
// R2R_RUNS repeats with unrelated dispatches between them.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_gdn_core1_rows_lazy() {
    use laiath_kernels::qwen4moe::{
        laiath_qwen4moe_gdn_core1_rows, laiath_qwen4moe_gdn_core1_rows_lazy, GDN_CORE_DECODE_SCRATCH,
        GDN_CORE_DECODE_SHAPE, GDN_LAZY_LOG_ROW, GDN_LAZY_LOG_ROWS, GDN_CORE1_ROWS_M_MAX,
    };
    const MM: usize = GDN_CORE1_ROWS_M_MAX;
    use laiath_kernels::gpu::DeviceBuffer;
    #[derive(Clone, Copy, Debug)]
    enum Op { V(usize, usize), Mat }
    use Op::{Mat, V};
    // V(m, a): verify m rows, keep rows 0..=a (a == m - 1: full accept). Pending counts in the comments.
    let sched = [
        V(3, 0), V(3, 1), V(5, 1), V(4, 0) /* 5 + 4 > 8: flip */, V(5, 4) /* full */, V(2, 0), Mat,
        V(3, 2), V(2, 1), V(5, 3), V(5, 2) /* 4 + 5: flip */, V(2, 0), V(4, 1) /* 4 + 4 == 8 */, V(3, 0) /* flip */,
        Mat, V(4, 3), V(2, 0), V(2, 0), V(2, 0), V(2, 0), V(2, 0), V(2, 0), V(2, 0) /* 7 + 2: flip */, Mat,
        V(5, 0), V(3, 1), V(4, 2), Mat,
        // K-M16 (m = 6..8, the DFlash2 verify width): two-group K2.
        V(8, 3) /* 0 + 8 == 8 */, V(6, 0) /* 4 + 6: flip */, V(7, 6) /* 1 + 7 == 8, full */, V(8, 7) /* full */, V(6, 2), Mat,
        V(7, 1), V(2, 0), V(8, 5) /* 3 + 8: flip */, V(6, 5) /* full, 6 + 6: flip */, Mat,
    ];
    let (n_qk, n_v, s_k, hidden) = GDN_CORE_DECODE_SHAPE;
    let (qkv_dim, v_dim) = (2 * n_qk * s_k + n_v * s_k, n_v * s_k);
    let mm = MM;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0xC1_2027u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut sym = |s: f32| -> f32 { s * (2.0 * unit() - 1.0) };
    let conv_w: Vec<f32> = (0..qkv_dim * 4).map(|_| sym(0.5)).collect();
    let ssm_a: Vec<f32> = (0..n_v).map(|_| -0.1 - sym(1.0).abs() * 4.0).collect();
    let dt_bias: Vec<f32> = (0..n_v).map(|_| sym(1.0)).collect();
    let ssm_norm: Vec<f32> = (0..s_k).map(|_| 1.0 + sym(0.2)).collect();
    let nsc = hidden * v_dim / 32;
    let mut out_sc: Vec<u16> = Vec::with_capacity(nsc);
    for _ in 0..nsc {
        let e = 5 + ((sym(1.0) + 1.0) * 2.0) as u16;
        out_sc.push((e << 10) | ((sym(1.0) + 1.0) * 511.0) as u16);
    }
    let out_va: Vec<i8> = (0..hidden * v_dim).map(|_| (sym(127.0)) as i8).collect();
    let state0: Vec<f32> = (0..n_v * s_k * s_k).map(|_| sym(0.05)).collect();
    let cs0: Vec<f32> = (0..qkv_dim * 3).map(|_| sym(1.0)).collect();
    // Per-round inputs (both paths read the same ones).
    let inputs: Vec<[Vec<f32>; 4]> = sched.iter().map(|_| [
        (0..mm * qkv_dim).map(|_| sym(2.0)).collect(), (0..mm * n_v).map(|_| sym(3.0)).collect(),
        (0..mm * n_v).map(|_| sym(3.0)).collect(), (0..mm * v_dim).map(|_| sym(3.0)).collect(),
    ]).collect();
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_cw, d_sa, d_dt, d_sn) = (upf(&conv_w), upf(&ssm_a), upf(&dt_bias), upf(&ssm_norm));
    let d_sc = gpu.alloc::<u16>(nsc).expect("alloc sc");
    d_sc.copy_from_host(&out_sc).expect("h2d sc");
    let d_va = gpu.alloc::<i8>(hidden * v_dim).expect("alloc va");
    d_va.copy_from_host(&out_va).expect("h2d va");
    let d_in: Vec<_> = (0..4).map(|i| gpu.alloc::<f32>(inputs[0][i].len()).unwrap()).collect();
    let d_state = gpu.alloc::<f32>(state0.len()).unwrap();
    let lb = [gpu.alloc::<f32>(state0.len()).unwrap(), gpu.alloc::<f32>(state0.len()).unwrap()];
    let scr = gpu.alloc::<f32>(state0.len()).unwrap();
    let log = [gpu.alloc::<f32>(GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS).unwrap(),
               gpu.alloc::<f32>(GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS).unwrap()];
    let d_cs = gpu.alloc::<f32>(cs0.len()).unwrap();
    let d_csn = gpu.alloc::<f32>(cs0.len()).unwrap();
    let st_slot: Vec<_> = (0..mm).map(|_| gpu.alloc::<f32>(state0.len()).unwrap()).collect();
    let cv_slot: Vec<_> = (0..mm).map(|_| gpu.alloc::<f32>(cs0.len()).unwrap()).collect();
    let d_out = gpu.alloc::<f32>(mm * hidden).unwrap();
    let d_o = gpu.alloc::<f32>(mm * GDN_CORE_DECODE_SCRATCH.0).unwrap();
    let d_part = gpu.alloc::<f32>(mm * GDN_CORE_DECODE_SCRATCH.1).unwrap();
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let bytes = |b: &DeviceBuffer<f32>, n: usize| -> Vec<u8> {
        let mut v = vec![0f32; n];
        b.copy_to_host(&mut v).expect("d2h");
        v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    };
    let copy = |dst: &DeviceBuffer<f32>, src: &DeviceBuffer<f32>| {
        let mut v = vec![0f32; src.len()];
        src.copy_to_host(&mut v).expect("d2h copy");
        dst.copy_from_host(&v).expect("h2d copy");
    };
    let nul = std::ptr::null::<f32>();
    // m = 0 replay of `n` rows of `lg` into `base` (the engine's materialize launch).
    let replay = |base: &DeviceBuffer<f32>, lg: &DeviceBuffer<f32>, n: usize| {
        let rc = unsafe {
            laiath_qwen4moe_gdn_core1_rows_lazy(
                nul, nul, nul, nul, std::ptr::null(), std::ptr::null(), base.as_mut_ptr(), std::ptr::null_mut(),
                lg.as_ptr(), std::ptr::null_mut(), n as i32, 0, 1, nul, nul, nul, nul, std::ptr::null(),
                std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0, n_qk as i32,
                n_v as i32, s_k as i32, hidden as i32)
        };
        assert_eq!(rc, 0, "lazy materialize n={n} rc={rc}");
    };
    let load_inputs = |r: usize| {
        for i in 0..4 {
            d_in[i].copy_from_host(&inputs[r][i]).expect("h2d inputs");
        }
    };
    let chain = |m: usize| {
        let mut ci = [std::ptr::null::<f32>(); MM];
        let mut co = [std::ptr::null_mut::<f32>(); MM];
        for t in 0..m {
            ci[t] = if t == 0 { d_cs.as_ptr() } else { cv_slot[t - 1].as_ptr() };
            co[t] = if t + 1 < m { cv_slot[t].as_mut_ptr() } else { d_csn.as_mut_ptr() };
        }
        (ci, co)
    };
    // Per round: out rows, conv twin, effective live state; per Mat: the live state.
    let lazy_run = || -> Vec<u8> {
        lb[0].copy_from_host(&state0).expect("h2d state");
        d_cs.copy_from_host(&cs0).expect("h2d conv");
        let (mut bi, mut pending, mut cur) = (0usize, 0usize, 0usize);
        let mut b = Vec::new();
        for (r, op) in sched.iter().enumerate() {
            unsafe { elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255) };
            match *op {
                Mat => {
                    if pending > 0 {
                        replay(&lb[bi], &log[cur], pending);
                        pending = 0;
                    }
                    gpu.sync();
                    b.extend(bytes(&lb[bi], state0.len()));
                }
                V(m, a) => {
                    load_inputs(r);
                    let (ci, co) = chain(m);
                    let flip = pending + m > GDN_LAZY_LOG_ROWS;
                    let (wcur, off) = if flip { (cur ^ 1, 0) } else { (cur, pending) };
                    let rc = unsafe {
                        laiath_qwen4moe_gdn_core1_rows_lazy(
                            d_in[0].as_ptr(), d_in[1].as_ptr(), d_in[2].as_ptr(), d_in[3].as_ptr(), ci.as_ptr(),
                            co.as_ptr(), lb[bi].as_mut_ptr(), lb[bi ^ 1].as_mut_ptr(), log[cur].as_ptr(),
                            log[wcur].as_mut_ptr(), pending as i32, off as i32, flip as i32, d_cw.as_ptr(),
                            d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(),
                            d_out.as_mut_ptr(), d_o.as_mut_ptr(), d_part.as_mut_ptr(), m as i32, n_qk as i32,
                            n_v as i32, s_k as i32, hidden as i32)
                    };
                    assert_eq!(rc, 0, "[round {r} {op:?}] lazy rc={rc}");
                    cur = wcur;
                    gpu.sync();
                    b.extend(bytes(&d_out, m * hidden));
                    b.extend(bytes(&d_csn, cs0.len()));
                    if a + 1 < m {
                        pending = off + a + 1;
                        copy(&d_cs, &cv_slot[a]);
                    } else {
                        pending = 0;
                        bi ^= 1;
                        copy(&d_cs, &d_csn);
                    }
                    // Effective live state: base + pending rows replayed into a copy (the lazy state untouched).
                    if pending > 0 {
                        copy(&scr, &lb[bi]);
                        replay(&scr, &log[cur], pending);
                        gpu.sync();
                        b.extend(bytes(&scr, state0.len()));
                    } else {
                        b.extend(bytes(&lb[bi], state0.len()));
                    }
                }
            }
        }
        b
    };
    // Reference: core1_rows with per-row slots, slot -> live copy on a reject.
    d_state.copy_from_host(&state0).expect("h2d state");
    d_cs.copy_from_host(&cs0).expect("h2d conv");
    let mut reference = Vec::new();
    let mut marks = Vec::new();
    for (r, op) in sched.iter().enumerate() {
        marks.push(reference.len());
        match *op {
            Mat => reference.extend(bytes(&d_state, state0.len())),
            V(m, a) => {
                load_inputs(r);
                let (ci, co) = chain(m);
                let mut si = [std::ptr::null::<f32>(); MM];
                let mut so = [std::ptr::null_mut::<f32>(); MM];
                for t in 0..m {
                    si[t] = if t == 0 { d_state.as_ptr() } else { st_slot[t - 1].as_ptr() };
                    so[t] = if t + 1 < m { st_slot[t].as_mut_ptr() } else { d_state.as_mut_ptr() };
                }
                let rc = unsafe {
                    laiath_qwen4moe_gdn_core1_rows(
                        d_in[0].as_ptr(), d_in[1].as_ptr(), d_in[2].as_ptr(), d_in[3].as_ptr(), ci.as_ptr(),
                        co.as_ptr(), si.as_ptr(), so.as_ptr(), d_cw.as_ptr(), d_sa.as_ptr(), d_dt.as_ptr(),
                        d_sn.as_ptr(), d_sc.as_ptr(), d_va.as_ptr(), d_out.as_mut_ptr(), d_o.as_mut_ptr(),
                        d_part.as_mut_ptr(), m as i32, n_qk as i32, n_v as i32, s_k as i32, hidden as i32)
                };
                assert_eq!(rc, 0, "[round {r} {op:?}] reference rc={rc}");
                gpu.sync();
                reference.extend(bytes(&d_out, m * hidden));
                reference.extend(bytes(&d_csn, cs0.len()));
                if a + 1 < m {
                    copy(&d_state, &st_slot[a]);
                    copy(&d_cs, &cv_slot[a]);
                } else {
                    copy(&d_cs, &d_csn);
                }
                reference.extend(bytes(&d_state, state0.len()));
            }
        }
    }
    marks.push(reference.len());
    // Lazy schedule under both K1 forms (test hook, process-wide; restored at the end): the default row-loop K1 must
    // be bit-identical to core1_rows + slot restore; the chunked K1 (LAIATH_Q4M_GDN1_CHUNK=1) is R2R bit-exact against
    // itself, conv twins bit-identical, outs / states within tolerance of core1_rows (= the AR chain).
    struct ChunkRestore(i32); // restores the start-up K1 form also when an assertion below panics
    impl Drop for ChunkRestore {
        fn drop(&mut self) { laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_core1_chunk(self.0); }
    }
    let _restore = ChunkRestore(laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_core1_chunk(-1));
    let f = |c: &[u8]| f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    for chunk in [0, 1] {
        laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_core1_chunk(chunk);
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            last = lazy_run();
            last.clone()
        });
        assert_eq!(last.len(), reference.len(), "[chunk={chunk}] lazy / reference byte counts");
        let (mut out_abs, mut out_rel, mut st_abs, mut st_rel) = (0f32, 0f32, 0f32, 0f32);
        for (r, op) in sched.iter().enumerate() {
            let (s, e) = (marks[r], marks[r + 1]);
            if chunk == 0 {
                let (mut nd, mut first, mut maxd) = (0usize, usize::MAX, 0f32);
                for (i, (a, b)) in last[s..e].chunks(4).zip(reference[s..e].chunks(4)).enumerate() {
                    if a != b {
                        nd += 1;
                        first = first.min(i);
                        maxd = maxd.max((f(a) - f(b)).abs());
                    }
                }
                assert_eq!(nd, 0, "[round {r} {op:?}] lazy differs from core1_rows + slot restore in {nd} values \
                                   (first at float {first} of the round's record, max |diff| {maxd:e})");
                println!("R2R-HASH r2r_qwen4moe_gdn_core1_rows_lazy round {r} {op:?} {:016x} (= core1_rows)",
                         kd1_fnv(&last[s..e]));
                continue;
            }
            // chunk = 1: sections of the round's record (V: out rows | conv twin | live state; Mat: live state).
            let (no, nc) = match *op { V(m, _) => (m * hidden, cs0.len()), Mat => (0, 0) };
            let fl = |x: &[u8]| -> Vec<f32> { x.chunks(4).map(f).collect() };
            let (got, want) = (fl(&last[s..e]), fl(&reference[s..e]));
            assert_eq!(got.len(), no + nc + state0.len(), "[round {r}] record layout");
            assert!(got[no..no + nc].iter().zip(&want[no..no + nc]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "[chunk=1 round {r} {op:?}] conv twin not bit-identical to core1_rows");
            let tol = |lo: usize, hi: usize, atol: f32, rtol: f32, ab: &mut f32, rl: &mut f32, what: &str| {
                for i in lo..hi {
                    let (a, b) = (got[i], want[i]);
                    assert!(a.is_finite(), "[chunk=1 round {r} {op:?}] {what}[{}] = {a}", i - lo);
                    let d = (a - b).abs();
                    *ab = ab.max(d);
                    *rl = rl.max(d / b.abs().max(1e-3));
                    assert!(d <= atol + rtol * b.abs(), "[chunk=1 round {r} {op:?}] {what}[{}]: {a:e} vs core1_rows \
                            {b:e} (|d| {d:e} > {atol:e} + {rtol:e} |ref|)", i - lo);
                }
            };
            tol(0, no, GDN_CHUNK_OUT_ATOL, GDN_CHUNK_RTOL, &mut out_abs, &mut out_rel, "out");
            tol(no + nc, got.len(), GDN_CHUNK_STATE_ATOL, GDN_CHUNK_RTOL, &mut st_abs, &mut st_rel, "state");
            println!("R2R-HASH r2r_qwen4moe_gdn_core1_rows_lazy chunk=1 round {r} {op:?} {:016x}", kd1_fnv(&last[s..e]));
        }
        if chunk == 1 {
            println!("CHUNK-TOL r2r_qwen4moe_gdn_core1_rows_lazy vs core1_rows: out max_abs {out_abs:.3e} max_rel \
                      {out_rel:.3e} | live state max_abs {st_abs:.3e} max_rel {st_rel:.3e}");
        }
    }
    println!("*** PASS (qwen4moe gdn_core1_rows_lazy R2R, bit-exact x{R2R_RUNS}, {} rounds: row-loop K1 = core1_rows, \
              chunked K1 R2R + tolerance) ***",
             sched.len());
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_fa_verify_glue — qwen4moe MTP verify FA glue over m rows in one launch (S2 perf r3, GDN2
// track). Must be bit-exact across R2R_RUNS launches with unrelated dispatches between them and bit-identical
// to the five-launch chain it replaces (laiath_interleaved_split, laiath_rms_norm_rope_neox_per_head_mrope Q
// and K, two laiath_kv_write_pos_bf16_paged_m), for m = 1..5 at positions that cross a page boundary. q, gate,
// roped k (f32) and both bf16 pools are compared. Also the verify gate apply: laiath_esimd_sigmoid_mul_bf16out
// must equal laiath_esimd_sigmoid + laiath_esimd_mul + laiath_esimd_f32_to_bf16_copy on m * 4096 elements.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_fa_verify_glue() {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_fa_verify_glue;
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 256;
    const KVS: usize = NKV * HD;
    const PAGE: usize = 64;
    const MM: usize = 5;
    let nb = 8usize;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Q4kR2rRng(0xFA_5EED);
    let bt: Vec<i32> = vec![5, 2, 7, 0, 3, 6, 1, 4];
    let bf16 = |v: f32| ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
    let rows = nb * PAGE;
    let mut uni = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| s * (2.0 * rng.unit() - 1.0)).collect() };
    let qg = uni(MM * NH * 2 * HD, 3.0);
    let k = uni(MM * NKV * HD, 3.0);
    let v = uni(MM * NKV * HD, 3.0);
    let q_norm: Vec<f32> = uni(HD, 0.25).iter().map(|x| 1.0 + x).collect();
    let k_norm: Vec<f32> = uni(HD, 0.25).iter().map(|x| 1.0 + x).collect();
    let kp: Vec<u16> = uni(rows * KVS, 1.0).into_iter().map(bf16).collect();
    let vp: Vec<u16> = uni(rows * KVS, 1.0).into_iter().map(bf16).collect();
    let gin = uni(MM * NH * HD, 4.0);
    let xin = uni(MM * NH * HD, 4.0);
    let up_f = |h: &[f32]| { let d = gpu.alloc::<f32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_i = |h: &[i32]| { let d = gpu.alloc::<i32>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let up_u = |h: &[u16]| { let d = gpu.alloc::<u16>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let (d_qg, d_k, d_v) = (up_f(&qg), up_f(&k), up_f(&v));
    let (d_qn, d_kn) = (up_f(&q_norm), up_f(&k_norm));
    let (d_kp, d_vp) = (up_u(&kp), up_u(&vp));
    let d_bt = up_i(&bt);
    let d_sec = up_i(&[11, 11, 10]);
    let d_q = gpu.alloc::<f32>(MM * NH * HD).unwrap();
    let d_gate = gpu.alloc::<f32>(MM * NH * HD).unwrap();
    let pw = up_f(&vec![0.5f32; 32 * 255]);
    let px = up_f(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let read = |m: usize| -> Vec<u8> {
        let mut b = Vec::new();
        let mut f = vec![0f32; m * NH * HD];
        d_q.copy_to_host(&mut f).unwrap();
        b.extend(f.iter().flat_map(|x| x.to_bits().to_le_bytes()));
        d_gate.copy_to_host(&mut f).unwrap();
        b.extend(f.iter().flat_map(|x| x.to_bits().to_le_bytes()));
        let mut kf = vec![0f32; m * KVS];
        d_k.copy_to_host(&mut kf).unwrap();
        b.extend(kf.iter().flat_map(|x| x.to_bits().to_le_bytes()));
        let mut u = vec![0u16; rows * KVS];
        d_kp.copy_to_host(&mut u).unwrap();
        b.extend(u.iter().flat_map(|x| x.to_le_bytes()));
        d_vp.copy_to_host(&mut u).unwrap();
        b.extend(u.iter().flat_map(|x| x.to_le_bytes()));
        b
    };
    let reset = || {
        d_k.copy_from_host(&k).unwrap();
        d_kp.copy_from_host(&kp).unwrap();
        d_vp.copy_from_host(&vp).unwrap();
        d_q.copy_from_host(&vec![0f32; MM * NH * HD]).unwrap();
        d_gate.copy_from_host(&vec![0f32; MM * NH * HD]).unwrap();
    };

    for m in 1..=MM {
        for &pos0 in &[62usize, 325] {
            // positions [3 * m]: (T, H, W) section-major as the verify lays them out.
            let mut pos = Vec::with_capacity(3 * m);
            for a in 0..3 {
                for t in 0..m {
                    pos.push((pos0 + t) as i32 + a as i32);
                }
            }
            let d_pos = up_i(&pos);
            let mut last = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                reset();
                let rc = unsafe {
                    elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                    laiath_qwen4moe_fa_verify_glue(
                        m as i32, d_qg.as_ptr(), d_q.as_mut_ptr(), d_gate.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_ptr(),
                        d_qn.as_ptr(), d_kn.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(), d_kp.as_mut_ptr(),
                        d_vp.as_mut_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32, pos0 as i32, NH as i32,
                        NKV as i32, HD as i32, 64, 1.0e7, 1e-6)
                };
                assert_eq!(rc, 0, "[m={m} pos={pos0}] qwen4moe_fa_verify_glue rc={rc}");
                gpu.sync();
                last = read(m);
                last.clone()
            });
            // Reference: the five-launch chain.
            reset();
            unsafe {
                use laiath_kernels::elementwise_q4_0 as ew;
                let qg_ptr = d_qg.as_ptr();
                assert_eq!(ew::laiath_interleaved_split(qg_ptr, d_q.as_mut_ptr(), d_gate.as_mut_ptr(), (m * NH) as i32, HD as i32), 0);
                assert_eq!(ew::laiath_rms_norm_rope_neox_per_head_mrope(
                    d_q.as_ptr(), d_qn.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(), d_q.as_mut_ptr(), m as i32,
                    NH as i32, HD as i32, 64, 1.0e7, 1e-6), 0);
                assert_eq!(ew::laiath_rms_norm_rope_neox_per_head_mrope(
                    d_k.as_ptr(), d_kn.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(), d_k.as_mut_ptr(), m as i32,
                    NKV as i32, HD as i32, 64, 1.0e7, 1e-6), 0);
                assert_eq!(ew::laiath_kv_write_pos_bf16_paged_m(
                    d_kp.as_mut_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32, pos0 as i32, KVS as i32, m as i32,
                    d_k.as_ptr()), 0);
                assert_eq!(ew::laiath_kv_write_pos_bf16_paged_m(
                    d_vp.as_mut_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32, pos0 as i32, KVS as i32, m as i32,
                    d_v.as_ptr()), 0);
            }
            gpu.sync();
            let reference = read(m);
            let nd = last.chunks(2).zip(reference.chunks(2)).filter(|(a, b)| a != b).count();
            assert_eq!(nd, 0, "[m={m} pos={pos0}] fa_verify_glue differs from the five-launch chain in {nd} u16 words");
            println!("R2R-HASH r2r_qwen4moe_fa_verify_glue m={m} pos={pos0} {:016x} (= 5-launch chain)", kd1_fnv(&last));
        }
        // Gate apply: fused sigmoid*mul -> bf16 vs the three launches.
        let n = m * NH * HD;
        let (d_g, d_x) = (up_f(&gin[..n]), up_f(&xin[..n]));
        let d_fused = gpu.alloc::<u16>(n).unwrap();
        let d_ref = gpu.alloc::<u16>(n).unwrap();
        let mut lastg = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_kernels::elementwise_q4_0::laiath_esimd_sigmoid_mul_bf16out(
                    d_g.as_ptr(), d_x.as_ptr(), d_fused.as_mut_ptr(), n as i32)
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut h = vec![0u16; n];
            d_fused.copy_to_host(&mut h).unwrap();
            lastg = h.iter().flat_map(|x| x.to_le_bytes()).collect();
            lastg.clone()
        });
        unsafe {
            use laiath_kernels::elementwise_q4_0 as ew;
            let d_s = gpu.alloc::<f32>(n).unwrap();
            let d_p = gpu.alloc::<f32>(n).unwrap();
            assert_eq!(ew::laiath_esimd_sigmoid(d_g.as_ptr(), d_s.as_mut_ptr(), n as i32), 0);
            assert_eq!(ew::laiath_esimd_mul(d_s.as_ptr(), d_x.as_ptr(), d_p.as_mut_ptr(), n as i32), 0);
            assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(d_p.as_ptr(), d_ref.as_mut_ptr(), n as i32), 0);
            gpu.sync();
        }
        let mut h = vec![0u16; n];
        d_ref.copy_to_host(&mut h).unwrap();
        let refg: Vec<u8> = h.iter().flat_map(|x| x.to_le_bytes()).collect();
        let nd = lastg.chunks(2).zip(refg.chunks(2)).filter(|(a, b)| a != b).count();
        assert_eq!(nd, 0, "[m={m}] sigmoid_mul_bf16out differs from sigmoid+mul+bf16 copy in {nd} values");
        println!("R2R-HASH r2r_qwen4moe_fa_verify_gate m={m} {:016x} (= 3-launch chain)", kd1_fnv(&lastg));
    }
    println!("*** PASS (qwen4moe fa_verify_glue + gate R2R, bit-exact x{R2R_RUNS}, = unfused chains) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_lm_head_rows_q8_0 at m = 1 — the qwen4moe MTP DRAFT LM head (S2 perf r3, dlm track), over the full
// vocabulary (logits + argmax, and argmax only) plus an odd row count (tail guard). Bit-exact across
// R2R_RUNS launches with an unrelated dispatch between them; logits bit-identical to the M=1 aosparity matvec and the
// argmax equal to laiath_argmax_f32 over the same rows (duplicated rows exercise the lowest-index tie rule).
// Synthetic Q8_0 SOA weight 65536 x 2048.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_draft_lm_head() {
    use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd;
    use laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    const NR: usize = 65536;
    const NC: usize = 2048;
    let mut seed = 0xd1a_2026_1209u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut d: Vec<u16> = (0..NR * NC / 32).map(|_| half::f16::from_f32(0.02 / 127.0 * (0.5 + unit())).to_bits()).collect();
    let mut q: Vec<i8> = (0..NR * NC).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
    // Row 300 strong; copies at 301 (same work-item), 9000 and NR-1 (tail) -> ties resolved to 300.
    let src = 300usize;
    for b in 0..NC / 32 {
        d[src * NC / 32 + b] = half::f16::from_f32(0.05).to_bits();
    }
    for &r in &[301usize, 9000, NR - 1] {
        let s: Vec<u16> = d[src * NC / 32..(src + 1) * NC / 32].to_vec();
        d[r * NC / 32..(r + 1) * NC / 32].copy_from_slice(&s);
        let s: Vec<i8> = q[src * NC..(src + 1) * NC].to_vec();
        q[r * NC..(r + 1) * NC].copy_from_slice(&s);
    }
    let dd = gpu.alloc::<u16>(d.len()).unwrap();
    dd.copy_from_host(&d).unwrap();
    let dq = gpu.alloc::<i8>(q.len()).unwrap();
    dq.copy_from_host(&q).unwrap();
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();
    let logits = gpu.alloc::<f32>(NR).unwrap();
    let am = gpu.alloc::<i32>(1).unwrap();
    // x0 aligned with the strong row (argmax = tie at 300), x1 noise (argmax somewhere else).
    for (xi, aligned) in [(0usize, true), (1, false)] {
        let xh: Vec<f32> = (0..NC)
            .map(|i| if aligned { 0.5 * (q[src * NC + i] as f32).signum() + 0.05 * unit() } else { 4.0 * (2.0 * unit() - 1.0) })
            .collect();
        let x = gpu.alloc::<f32>(NC).unwrap();
        x.copy_from_host(&xh).unwrap();
        for &(nrows, with_logits) in &[(NR, true), (NR, false), (NR - 7, false)] {
            let mut last = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                logits.copy_from_host(&vec![0f32; NR]).expect("h2d zero");
                am.copy_from_host(&[-1i32]).expect("h2d am");
                let lp = if with_logits { logits.as_mut_ptr() } else { std::ptr::null_mut() };
                let rc = unsafe {
                    elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                    laiath_qwen4moe_lm_head_rows_q8_0(dd.as_ptr(), dq.as_ptr(), x.as_ptr(), lp, am.as_mut_ptr(), nrows as i32, NC as i32, 1)
                };
                assert_eq!(rc, 0, "[x{xi} n={nrows}] lm_head_rows rc={rc}");
                gpu.sync();
                let mut a = [0i32; 1];
                am.copy_to_host(&mut a).unwrap();
                let mut b: Vec<u8> = a[0].to_le_bytes().to_vec();
                if with_logits {
                    let mut h = vec![0f32; NR];
                    logits.copy_to_host(&mut h).unwrap();
                    b.extend(h.iter().flat_map(|v| v.to_bits().to_le_bytes()));
                }
                last = b;
                last.clone()
            });
            // Reference: aosparity matvec over `nrows` rows, then laiath_argmax_f32 over them.
            let ra = gpu.alloc::<i32>(1).unwrap();
            let rl = gpu.alloc::<f32>(NR).unwrap();
            let rc = unsafe {
                laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                    dd.as_ptr() as *const u8, dq.as_ptr() as *const u8, x.as_ptr(), rl.as_mut_ptr(), nrows as i32, NC as i32)
            };
            assert_eq!(rc, 0);
            let rc = unsafe { elementwise::laiath_argmax_f32(rl.as_ptr(), nrows as i32, 0, 0, ra.as_mut_ptr()) };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut a = [0i32; 1];
            ra.copy_to_host(&mut a).unwrap();
            let got = i32::from_le_bytes(last[0..4].try_into().unwrap());
            assert_eq!(got, a[0], "[x{xi} n={nrows}] argmax {got} != reference {}", a[0]);
            if aligned {
                assert_eq!(got, src as i32, "[x0 n={nrows}] tie fixture: argmax is not the lowest duplicated row");
            }
            if with_logits {
                let mut h = vec![0f32; nrows];
                rl.copy_to_host(&mut h).unwrap();
                let nd = last[4..].chunks(4).zip(h.iter()).filter(|(a, b)| a != &b.to_bits().to_le_bytes()).count();
                assert_eq!(nd, 0, "[x{xi} n={nrows}] logits differ from the aosparity matvec in {nd} values");
            }
            println!("R2R-HASH r2r_qwen4moe_draft_lm_head x{xi} n={nrows} logits={with_logits} argmax={got} {:016x} (= aosparity+argmax)", kd1_fnv(&last));
        }
    }
    println!("*** PASS (qwen4moe draft lm_head R2R, bit-exact x{R2R_RUNS}, = aosparity + argmax) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_idx_attn_mrow2 — schedule variant 2 of laiath_qwen4moe_idx_attn_mrow (S2 perf r4, fagdn track:
// L1 rows per thread rpt in {2, 4, 8}, split-K combine fused or a separate launch). For every schedule: bit-exact
// across R2R_RUNS calls with unrelated dispatches between them (out of all rows and the whole index pool, restored
// before each call), and bit-identical to laiath_qwen4moe_idx_attn_mrow (out + pool) and so to the AR decode rows.
// Same synthetic fixture as r2r_qwen4moe_idx_attn_mrow.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_idx_attn_mrow2() {
    use laiath_kernels::qwen4moe::{idx_attn_mrow_ld_s, idx_attn_mrow_scratch, laiath_qwen4moe_idx_attn_mrow, IDX_ATTN_MROW_MAX};
    use laiath_kernels::qwen4moe_idx_attn_mrow2::laiath_qwen4moe_idx_attn_mrow2;
    const CTX: usize = 8192;
    const PAGE: usize = 64;
    const NB: usize = CTX / PAGE;
    const HIDDEN: usize = 2048;
    const OUT_ROW: usize = 16 * 256;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x1DA7_2026_1209u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let bf = |v: f32| -> u16 { ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16 };
    let mm = IDX_ATTN_MROW_MAX;
    let up16 = |v: &[u16]| { let b = gpu.alloc::<u16>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let upf = |v: &[f32]| { let b = gpu.alloc::<f32>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let iq: Vec<u16> = (0..512 * HIDDEN).map(|_| bf(0.05 * (2.0 * unit() - 1.0))).collect();
    let ik: Vec<u16> = (0..128 * HIDDEN).map(|_| bf(0.05 * (2.0 * unit() - 1.0))).collect();
    let qn: Vec<f32> = (0..128).map(|_| 0.5 + unit()).collect();
    let kn: Vec<f32> = (0..128).map(|_| 0.5 + unit()).collect();
    let pool0: Vec<u16> = (0..CTX * 256).map(|_| bf(2.0 * unit() - 1.0)).collect();
    let kv: Vec<u16> = (0..CTX * 512).map(|_| bf(2.0 * unit() - 1.0)).collect();
    let vv: Vec<u16> = (0..CTX * 512).map(|_| bf(2.0 * unit() - 1.0)).collect();
    let x: Vec<f32> = (0..mm * HIDDEN).map(|_| 2.0 * unit() - 1.0).collect();
    let fq: Vec<f32> = (0..mm * OUT_ROW).map(|_| 3.0 * (2.0 * unit() - 1.0)).collect();
    let bt: Vec<i32> = (0..NB as i32).rev().collect();
    let (d_iq, d_ik, d_qn, d_kn) = (up16(&iq), up16(&ik), upf(&qn), upf(&kn));
    let (d_pool, d_k, d_v, d_x, d_fq) = (up16(&pool0), up16(&kv), up16(&vv), upf(&x), upf(&fq));
    let d_bt = { let b = gpu.alloc::<i32>(NB).unwrap(); b.copy_from_host(&bt).unwrap(); b };
    let d_out = gpu.alloc::<f32>(mm * OUT_ROW).unwrap();
    let (mf, mu) = idx_attn_mrow_scratch(CTX);
    let ld_s = idx_attn_mrow_ld_s(CTX) as i32;
    let d_scr = gpu.alloc::<f32>(mf).unwrap();
    let d_ctr = { let b = gpu.alloc::<u32>(mu).unwrap(); b.copy_from_host(&vec![0u32; mu]).unwrap(); b };
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let read = |n: usize| -> Vec<u8> {
        let mut o = vec![0f32; n * OUT_ROW];
        d_out.copy_to_host(&mut o).expect("d2h out");
        let mut p = vec![0u16; CTX * 256];
        d_pool.copy_to_host(&mut p).expect("d2h pool");
        assert!(o.iter().all(|v| v.is_finite()) && o.iter().any(|v| *v != 0.0));
        o.iter().flat_map(|v| v.to_bits().to_le_bytes()).chain(p.iter().flat_map(|v| v.to_le_bytes())).collect()
    };
    let scale = 1.0f32 / 16.0;
    for (pos, n) in [(2046usize, 3usize), (2048, 5), (4093, 3), (8190, 2)] {
        // Reference: the shipped m-row kernel.
        d_pool.copy_from_host(&pool0).expect("h2d pool");
        let rc = unsafe {
            laiath_qwen4moe_idx_attn_mrow(
                n as i32, d_x.as_ptr(), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(),
                d_pool.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, d_fq.as_ptr(), d_k.as_ptr(),
                d_v.as_ptr(), 512, CTX as i32, pos as i32, 512, 16, 2, HIDDEN as i32, 64, 1e7, 1e-6, scale,
                d_out.as_mut_ptr(), d_scr.as_mut_ptr(), ld_s, d_ctr.as_mut_ptr())
        };
        assert_eq!(rc, 0, "[pos={pos} m={n}] reference mrow rc={rc}");
        let reference = read(n);
        for (rpt, split) in [(2i32, 0i32), (2, 1), (4, 0), (4, 1), (8, 0), (8, 1)] {
            let mut last = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                d_pool.copy_from_host(&pool0).expect("h2d pool");
                let rc = unsafe {
                    elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                    laiath_qwen4moe_idx_attn_mrow2(
                        n as i32, d_x.as_ptr(), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(),
                        d_pool.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, d_fq.as_ptr(), d_k.as_ptr(),
                        d_v.as_ptr(), 512, CTX as i32, pos as i32, 512, 16, 2, HIDDEN as i32, 64, 1e7, 1e-6, scale,
                        d_out.as_mut_ptr(), d_scr.as_mut_ptr(), ld_s, d_ctr.as_mut_ptr(), rpt, split)
                };
                assert_eq!(rc, 0, "[pos={pos} m={n} rpt={rpt} split={split}] idx_attn_mrow2 rc={rc}");
                last = read(n);
                last.clone()
            });
            let nd = last.chunks(4).zip(reference.chunks(4)).filter(|(a, b)| a != b).count();
            assert_eq!(nd, 0, "[pos={pos} m={n} rpt={rpt} split={split}] mrow2 differs from mrow in {nd} words");
            let mut c = vec![0u32; mu];
            d_ctr.copy_to_host(&mut c).unwrap();
            assert!(c.iter().all(|&v| v == 0), "[pos={pos} m={n} rpt={rpt} split={split}] tickets not reset");
            println!("R2R-HASH r2r_qwen4moe_idx_attn_mrow2 pos={pos} m={n} rpt={rpt} split={split} {:016x} (= mrow)",
                     kd1_fnv(&last));
        }
    }
    // -4 schedule contract.
    let bad = |rpt: i32, split: i32| unsafe {
        laiath_qwen4moe_idx_attn_mrow2(
            3, d_x.as_ptr(), d_iq.as_ptr(), d_ik.as_ptr(), d_qn.as_ptr(), d_kn.as_ptr(), d_pool.as_mut_ptr(),
            d_bt.as_ptr(), 0, NB as i32, PAGE as i32, d_fq.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), 512, CTX as i32, 100,
            512, 16, 2, HIDDEN as i32, 64, 1e7, 1e-6, scale, d_out.as_mut_ptr(), d_scr.as_mut_ptr(), ld_s,
            d_ctr.as_mut_ptr(), rpt, split)
    };
    assert_eq!(bad(3, 0), -4);
    assert_eq!(bad(16, 0), -4);
    assert_eq!(bad(2, 2), -4);
    println!("*** PASS (qwen4moe idx_attn_mrow2 R2R, bit-exact x{R2R_RUNS}, 6 schedules = mrow) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_multi_copy_f32 — the MTP verify conv / PLE state commit in one launch (S2 perf r4, fagdn track).
// Bit-exact copy of 31 arrays (30 x 24576 f32 + 1 x 73728 f32, the qwen4moe conv / PLE conv shapes, plus odd
// lengths for the scalar tail) across R2R_RUNS launches with unrelated dispatches between them, dst == src bytes
// (NaN payloads, -0.0, denormals included), bytes past each dst untouched; -4 for overlap, misalignment, n <= 0,
// cnt 0 / > MULTI_COPY_MAX.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_multi_copy_f32() {
    use laiath_kernels::qwen4moe_verify_commit::{laiath_qwen4moe_multi_copy_f32, MULTI_COPY_MAX};
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0xC0B7_2026_1209u64;
    let mut word = move || -> u32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 32) as u32
    };
    let pw = { let b = gpu.alloc::<f32>(32 * 255).unwrap(); b.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap(); b };
    let px = { let b = gpu.alloc::<f32>(255).unwrap(); b.copy_from_host(&vec![0.25f32; 255]).unwrap(); b };
    let py = gpu.alloc::<f32>(32).unwrap();
    for lens in [
        { let mut v = vec![24576usize; 30]; v.push(73728); v },
        vec![4, 260, 255 * 4, 1024 + 12, 64],
    ] {
        const GUARD: usize = 64;
        let srcs: Vec<Vec<f32>> = lens.iter().map(|&n| {
            let mut v: Vec<f32> = (0..n).map(|_| f32::from_bits(word())).collect();
            v[0] = -0.0;
            if n > 2 { v[1] = f32::from_bits(0x7FC0_1234); v[2] = f32::from_bits(0x0000_0001); }
            v
        }).collect();
        let d_src: Vec<_> = srcs.iter().map(|v| { let b = gpu.alloc::<f32>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b }).collect();
        let fill = vec![f32::from_bits(0xDEAD_BEEF); lens.iter().max().unwrap() + GUARD];
        let d_dst: Vec<_> = lens.iter().map(|&n| gpu.alloc::<f32>(n + GUARD).unwrap()).collect();
        let sp: Vec<*const f32> = d_src.iter().map(|b| b.as_ptr()).collect();
        let dp: Vec<*mut f32> = d_dst.iter().map(|b| b.as_mut_ptr()).collect();
        let nn: Vec<i32> = lens.iter().map(|&n| n as i32).collect();
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            for (b, &n) in d_dst.iter().zip(&lens) { b.copy_from_host(&fill[..n + GUARD]).unwrap(); }
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_multi_copy_f32(&sp, &dp, &nn)
            };
            assert_eq!(rc, 0, "multi_copy rc={rc}");
            gpu.sync();
            let mut out = Vec::new();
            for (i, (b, &n)) in d_dst.iter().zip(&lens).enumerate() {
                let mut h = vec![0f32; n + GUARD];
                b.copy_to_host(&mut h).unwrap();
                let nd = h[..n].iter().zip(&srcs[i]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(nd, 0, "array {i} (n={n}): {nd} words differ from src");
                assert!(h[n..].iter().all(|v| v.to_bits() == 0xDEAD_BEEF), "array {i} (n={n}): wrote past n");
                out.extend(h.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            }
            last = out;
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_multi_copy_f32 arrays={} {:016x} (= src)", lens.len(), kd1_fnv(&last));
        // -4 contract (nothing launched).
        let (s0, d0) = (sp[0], dp[0]);
        unsafe {
            assert_eq!(laiath_qwen4moe_multi_copy_f32(&[], &[], &[]), -4);
            assert_eq!(laiath_qwen4moe_multi_copy_f32(&[s0], &[d0], &[0]), -4);
            assert_eq!(laiath_qwen4moe_multi_copy_f32(&[s0], &[d0.add(1)], &[4]), -4);
            assert_eq!(laiath_qwen4moe_multi_copy_f32(&[s0], &[s0 as *mut f32], &[4]), -4);
            assert_eq!(laiath_qwen4moe_multi_copy_f32(&[s0, s0], &[d0, d0.add(4)], &[8, 8]), -4);
            assert_eq!(laiath_qwen4moe_multi_copy_f32(&[s0, d0 as *const f32], &[d0, dp[1]], &[8, 8]), -4);
            let many_s = vec![s0; MULTI_COPY_MAX + 1];
            let many_d = vec![d0; MULTI_COPY_MAX + 1];
            assert_eq!(laiath_qwen4moe_multi_copy_f32(&many_s, &many_d, &vec![4; MULTI_COPY_MAX + 1]), -4);
        }
    }
    println!("*** PASS (qwen4moe multi_copy_f32 R2R, bit-exact x{R2R_RUNS}, dst = src, -4 contract) ***");
}

// ---------------------------------------------------------------------------
// LAIATH_Q4M_VERIFY_FA_TAIL bit contract (S2 perf r4, fagdn track): laiath_esimd_sigmoid_mul_bf16out(gate, x) ==
// laiath_esimd_sigmoid(gate -> gate) + laiath_esimd_mul(gate, x -> x) + laiath_esimd_f32_to_bf16_copy(x) byte for
// byte at the verify FA shapes n = m * 4096 (m = 2..5) plus a tail length, with gate / x spanning normal values,
// large magnitudes (exp overflow / underflow), denormals and +-0; R2R_RUNS bit-exact repeats.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_fa_tail_sigmoid_mul_bf16out() {
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0xFA7A_2026_1209u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    for n in [8192usize, 12288, 16384, 20480, 12288 + 37] {
        let g: Vec<f32> = (0..n).map(|i| match i % 16 {
            0 => 120.0 * (2.0 * unit() - 1.0),
            1 => 1e-40,
            2 => -0.0,
            3 => -95.0,
            _ => 8.0 * (2.0 * unit() - 1.0),
        }).collect();
        let x: Vec<f32> = (0..n).map(|i| match i % 13 {
            0 => 3e38 * (2.0 * unit() - 1.0),
            1 => 2e-39,
            _ => 4.0 * (2.0 * unit() - 1.0),
        }).collect();
        let upf = |v: &[f32]| { let b = gpu.alloc::<f32>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
        let (dg, dx) = (upf(&g), upf(&x));
        let fused = gpu.alloc::<u16>(n).unwrap();
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { elementwise::laiath_esimd_sigmoid_mul_bf16out(dg.as_ptr(), dx.as_ptr(), fused.as_mut_ptr(), n as i32) };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut h = vec![0u16; n];
            fused.copy_to_host(&mut h).unwrap();
            last = h.iter().flat_map(|v| v.to_le_bytes()).collect();
            last.clone()
        });
        // Reference: the three launches of fa_apply_gate_and_out_qwen's bf16-in arm.
        let (rg, rx) = (upf(&g), upf(&x));
        let rb = gpu.alloc::<u16>(n).unwrap();
        unsafe {
            assert_eq!(elementwise::laiath_esimd_sigmoid(rg.as_ptr(), rg.as_mut_ptr(), n as i32), 0);
            assert_eq!(elementwise::laiath_esimd_mul(rg.as_ptr(), rx.as_ptr(), rx.as_mut_ptr(), n as i32), 0);
            assert_eq!(elementwise::laiath_esimd_f32_to_bf16_copy(rx.as_ptr(), rb.as_mut_ptr(), n as i32), 0);
        }
        gpu.sync();
        let mut h = vec![0u16; n];
        rb.copy_to_host(&mut h).unwrap();
        let reference: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nd = last.chunks(2).zip(reference.chunks(2)).filter(|(a, b)| a != b).count();
        assert_eq!(nd, 0, "[n={n}] sigmoid_mul_bf16out differs from sigmoid+mul+f32_to_bf16 in {nd} values");
        println!("R2R-HASH r2r_qwen4moe_fa_tail_sigmoid_mul_bf16out n={n} {:016x} (= 3-launch)", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe FA tail sigmoid_mul_bf16out R2R, bit-exact x{R2R_RUNS}, = sigmoid+mul+cvt) ***");
}

// ---------------------------------------------------------------------------
// LAIATH_Q4M_MTP_MOE3 (S2 perf r3 round 5, mtp track): laiath_qwen4moe_mtp_moe_q5k (MTP block all-Q5_K MoE in three
// launches, arrival-ticket top-k) R2R_RUNS bit-exact repeats at m = 1, 2, 5, 8 on random block-40 shaped weights
// (two router rows equal: an exact logit tie). Equality to the 13-launch route: tests/gpu_qwen4moe_mtp_moe_test.rs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_mtp_moe_q5k() {
    use laiath_kernels::qwen4moe_mtp_moe::{laiath_qwen4moe_mtp_moe_q5k, MtpMoeScratch, Q5View};
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let (h, f, e, k) = (2048usize, 512usize, 256usize, 8usize);
    let mut seed = 0x4D0E_2026_1209u64;
    let mut next = move || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let unit = |n: &mut dyn FnMut() -> u64| (n() >> 40) as f32 / (1u64 << 24) as f32;
    let upb = |v: &[u8]| { let b = gpu.alloc::<u8>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let upf = |v: &[f32]| { let b = gpu.alloc::<f32>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    let mut w5 = |rows: usize, cols: usize| -> Vec<laiath_kernels::gpu::DeviceBuffer<u8>> {
        let nb = rows * cols / 256;
        let mut f16 = |lo: f32| -> Vec<u8> {
            (0..nb).flat_map(|_| half::f16::from_f32(10f32.powf(lo + unit(&mut next))).to_bits().to_le_bytes()).collect()
        };
        let (d, dm) = (f16(-3.0), f16(-3.5));
        let mut bytes = |n: usize| -> Vec<u8> { (0..n.div_ceil(8)).flat_map(|_| next().to_le_bytes()).take(n).collect() };
        vec![upb(&d), upb(&dm), upb(&bytes(nb * 12)), upb(&bytes(nb * 32)), upb(&bytes(nb * 128))]
    };
    let view = |w: &[laiath_kernels::gpu::DeviceBuffer<u8>]| Q5View { d: w[0].as_ptr(), dmin: w[1].as_ptr(), sc: w[2].as_ptr(), qh: w[3].as_ptr(), qs: w[4].as_ptr() };
    let (rg, ru, rd) = (w5(e * f, h), w5(e * f, h), w5(e * h, f));
    let (sg, su, sd) = (w5(f, h), w5(f, h), w5(h, f));
    let mut s2 = 0x77u64;
    let mut u2 = move || { s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s2 >> 40) as f32 / (1u64 << 24) as f32 };
    let mut router: Vec<f32> = (0..e * h).map(|_| (u2() - 0.5) * 0.05).collect();
    let row5 = router[5 * h..6 * h].to_vec();
    router[9 * h..10 * h].copy_from_slice(&row5);
    let sgate: Vec<f32> = (0..h).map(|_| (u2() - 0.5) * 0.05).collect();
    let x: Vec<f32> = (0..8 * h).map(|i| if i / h == 7 { row5[i % h] * 40.0 } else { u2() - 0.5 }).collect();
    let (drouter, dsgate, dx) = (upf(&router), upf(&sgate), upf(&x));
    let a = |n: usize| gpu.alloc::<f32>(n).unwrap();
    let (logits, wgt, shg, shu, sha, shs, act, out) = (a(8 * e), a(8 * k), a(8 * f), a(8 * f), a(8 * f), a(8), a(8 * k * f), a(8 * h));
    let idx = gpu.alloc::<i32>(8 * k).unwrap();
    let ctr = gpu.alloc::<u32>(16).unwrap();
    ctr.copy_from_host(&[0u32; 16]).unwrap();
    for m in [1usize, 2, 5, 8] {
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let scr = MtpMoeScratch {
                logits: logits.as_mut_ptr(), idx: idx.as_mut_ptr(), wgt: wgt.as_mut_ptr(), sh_gate: shg.as_mut_ptr(),
                sh_up: shu.as_mut_ptr(), sh_act: sha.as_mut_ptr(), sh_scalar: shs.as_mut_ptr(), act: act.as_mut_ptr(),
                ctr: ctr.as_mut_ptr(),
            };
            let rc = unsafe {
                laiath_qwen4moe_mtp_moe_q5k([view(&rg), view(&ru), view(&rd)], [view(&sg), view(&su), view(&sd)],
                    drouter.as_ptr(), dsgate.as_ptr(), dx.as_ptr(), out.as_mut_ptr(), m as i32, scr, h as i32, f as i32,
                    e as i32, k as i32)
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut o = vec![0f32; m * h];
            out.copy_to_host(&mut o).unwrap();
            let mut ix = vec![0i32; m * k];
            idx.copy_to_host(&mut ix).unwrap();
            let mut c = [0u32; 1];
            ctr.copy_to_host(&mut c).unwrap();
            assert_eq!(c[0], 0, "ticket not reset");
            assert!(o.iter().all(|v| v.is_finite()));
            last = o.iter().flat_map(|v| v.to_le_bytes()).chain(ix.iter().flat_map(|v| v.to_le_bytes())).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4moe_mtp_moe_q5k m={m} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4moe MTP MoE q5k R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// laiath_q4m_hc_mix_rows_q8 (KD-HC) — R-row hc mix, Q8_0 SOA, m == 1: the U1 interleaved sequence (R = 4, 1, 3, 2,
// 4, 1, 2, 3 with an m = 1 laiath_qwen4moe_hc_mix_decode_q8 call between consecutive pairs; the R = 4 calls take the
// mixed set), on the fused and the two-launch path, two passes each: every row bit-exact vs m = 1 in each pass, the
// two passes byte-equal, fused = two-launch. Worker thread with a 120 s guard (a barrier hang fails the test).
// Synthetic data of q4m_hc_common.
// ---------------------------------------------------------------------------
#[path = "q4m_hc_common.rs"]
mod q4m_hc_common;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4m_hc_mix_rows() {
    use q4m_hc_common as hcc;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (fused, hs) = hcc::with_guard(120, "hc rows interleaved", || {
        let gpu = GpuDevice::init().expect("GPU init");
        let w = hcc::hc_weights(&gpu);
        let m1b = hcc::m1_bufs(&gpu);
        // selector 1 takes the fused grid only where the launcher's residency verdict admits it (hcc::fused_fits)
        let fused = hcc::fused_fits(&gpu, &w, "r2r_q4m_hc_mix_rows");
        let mut hs = vec![];
        for path in [1, 0] {
            for pass in 0..2 {
                let (h, p) = hcc::interleaved(&gpu, &w, &m1b, path, 1);
                println!("R2R-HASH r2r_q4m_hc_mix_rows path={} pass={pass} {h:016x}", if p == 1 { "fused" } else { "two" });
                hs.push((h, p));
            }
        }
        (fused, hs)
    });
    assert_eq!((hs[0].1, hs[2].1), (if fused { 1 } else { 2 }, 2), "paths taken");
    assert_eq!(hs[0].0, hs[1].0, "fused: pass 2 differs from pass 1");
    assert_eq!(hs[2].0, hs[3].0, "two-launch: pass 2 differs from pass 1");
    assert_eq!(hs[0].0, hs[2].0, "fused and two-launch bytes differ");
    println!("*** PASS (q4m hc_mix_rows R2R, interleaved R, both paths, bit-exact x2) ***");
}

// ---------------------------------------------------------------------------
// laiath_q4m_bf16w_matvec_rows_f32io (KD-MV U2) — R-row BF16 matvec of the qwen4moe batched PLE key / value
// projections: R in {1, 2, 4, 5, 12, 20} on both PLE shapes, R2R_RUNS runs from the same inputs with an m = 1
// laiath_bf16w_matvec_f32io_m dispatch between runs; outputs byte-equal. Prints one R2R-HASH per (site, R)
// for a cross-process comparison. Synthetic seeded data.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4m_ple_mv_rows() {
    use laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m;
    use laiath_kernels::qwen4moe::laiath_q4m_bf16w_matvec_rows_f32io;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x4D56_0002u64;
    let mut next = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    for (site, n, k) in [("ple_key", 8192usize, 2048usize), ("ple_value", 2048, 2048)] {
        let w: Vec<u16> = (0..n * k).map(|_| {
            let v = ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1;
            (v.to_bits() >> 16) as u16
        }).collect();
        let x: Vec<f32> = (0..20 * k).map(|_| (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).collect();
        let dw = gpu.alloc::<u16>(w.len()).unwrap();
        dw.copy_from_host(&w).unwrap();
        let dx = gpu.alloc::<f32>(x.len()).unwrap();
        dx.copy_from_host(&x).unwrap();
        let dy = gpu.alloc::<f32>(20 * n).unwrap();
        let dz = gpu.alloc::<f32>(n).unwrap();
        for r in [1usize, 2, 4, 5, 12, 20] {
            let mut last = vec![];
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe { laiath_q4m_bf16w_matvec_rows_f32io(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), r as i32, n as i32, k as i32) };
                assert_eq!(rc, 0, "{site} R={r} rc");
                let rc = unsafe { laiath_bf16w_matvec_f32io_m(dw.as_ptr(), dx.as_ptr(), dz.as_mut_ptr(), 1, n as i32, k as i32) };
                assert_eq!(rc, 0, "interleaved m = 1 rc");
                let mut h = vec![0f32; r * n];
                dy.copy_to_host(&mut h).unwrap();
                assert!(h.iter().all(|v| v.is_finite()));
                last = h.iter().flat_map(|v| v.to_le_bytes()).collect();
                last.clone()
            });
            println!("R2R-HASH r2r_q4m_ple_mv_rows site={site} r={r} {:016x}", kd1_fnv(&last));
        }
    }
    println!("*** PASS (q4m PLE bf16w matvec rows R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// KD-FA U2: laiath_qwen4moe_fa_verify_glue null-pool (no K / V write) mode, the U1 sequence (R in {1, 4, 8,
// 12, 20}, 4 sessions; q4m_fa_glue_common::LAYOUTS) R2R_RUNS times with an unrelated dispatch between the runs:
// q, gate and roped k byte-equal. q / gate buffers are allocated once and never reset (residue preserved);
// only the in-place k input is re-uploaded.
// ---------------------------------------------------------------------------
#[path = "q4m_common/q4m_fa_glue_common.rs"]
mod q4m_fa_glue_common;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4m_fa_glue_nowrite() {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_fa_verify_glue;
    use q4m_fa_glue_common as fgc;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let w = fgc::weights(&gpu);
    let ins: Vec<fgc::FaIn> = fgc::LAYOUTS.iter().enumerate()
        .map(|(li, lay)| fgc::fa_in(0xFA_1000 + li as u64, &fgc::layout_positions(lay))).collect();
    let dev: Vec<_> = ins.iter().map(|x| (fgc::up(&gpu, &x.qg), gpu.alloc::<f32>(x.k.len()).unwrap(),
        fgc::up(&gpu, &x.v), fgc::up(&gpu, &x.pos))).collect();
    let d_q = gpu.alloc::<f32>(fgc::RBUF * fgc::Q_ROW).unwrap();
    let d_g = gpu.alloc::<f32>(fgc::RBUF * fgc::Q_ROW).unwrap();
    let pw = fgc::up(&gpu, &vec![0.5f32; 32 * 255]);
    let px = fgc::up(&gpu, &vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let mut last = Vec::new();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let mut b = Vec::new();
        for (x, (dqg, dk, dv, dpos)) in ins.iter().zip(&dev) {
            dk.copy_from_host(&x.k).unwrap();
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4moe_fa_verify_glue(
                    x.m as i32, dqg.as_ptr(), d_q.as_mut_ptr(), d_g.as_mut_ptr(), dk.as_mut_ptr(), dv.as_ptr(),
                    w.qn.as_ptr(), w.kn.as_ptr(), dpos.as_ptr(), w.sec.as_ptr(), std::ptr::null_mut(),
                    std::ptr::null_mut(), std::ptr::null(), 0, 0, 0, 0, fgc::NH as i32, fgc::NKV as i32,
                    fgc::HD as i32, 64, 1.0e7, 1e-6)
            };
            assert_eq!(rc, 0, "[R={}] no-write rc={rc}", x.m);
            gpu.sync();
            let q = fgc::dn(&d_q, x.m * fgc::Q_ROW);
            let g = fgc::dn(&d_g, x.m * fgc::Q_ROW);
            let k = fgc::dn(dk, x.k.len());
            for v in q.iter().chain(&g).chain(&k) {
                b.extend(v.to_bits().to_le_bytes());
            }
        }
        last = b.clone();
        b
    });
    // The same bytes as the U1 sequence helper (fresh buffers, sentinel-filled), so U1 and U2 see one sequence.
    let mut h = fgc::FNV0;
    h = fgc::fnv_bytes(h, &last);
    assert_eq!(h, fgc::nowrite_sequence(&gpu, &w), "R2R sequence != q4m_fa_glue_common::nowrite_sequence");
    println!("R2R-HASH r2r_q4m_fa_glue_nowrite {h:016x}");
    println!("*** PASS (qwen4moe fa_verify_glue no-write R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// KD-MOE U2: the PR 297 MoE rows symbols (Q4_K / Q5_K / IQ4_XS) and the block-40 MTP MoE at the row cap 20
// (row-group grid): the U1 call sequence of q4m_moe_common (m in {2, 5, 6, 12, 20} x 4 overlap cases, then the
// m = 20 four-group RT-173 case) twice per family, with an unrelated dispatch between the passes: every call's
// rows hash byte-equal across the passes; the tickets end at 0.
// ---------------------------------------------------------------------------
#[path = "q4m_common/q4m_moe_common.rs"]
mod q4m_moe_common;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4m_moe_cap20() {
    use q4m_moe_common as mc;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let pw = mc::up(&gpu, &vec![0.5f32; 32 * 255]);
    let px = mc::up(&gpu, &vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let mut all = 0u64;
    for fam in mc::Fam::ALL {
        let w = mc::MoeW::new(&gpu, fam, 0x4D0E_0001);
        let s = mc::Scr::new(&gpu, mc::ROWS);
        let a = mc::u1_sequence(&gpu, &w, &s);
        unsafe { elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255) };
        gpu.sync();
        let b = mc::u1_sequence(&gpu, &w, &s);
        assert_eq!(a, b, "{}: U1 sequence differs between the two passes", fam.name());
        let c = s.ctr();
        assert!(c[..laiath_kernels::qwen4moe::Q4M_MOE_CTR_WORDS].iter().all(|&v| v == 0), "{}: tickets not 0", fam.name());
        assert_eq!(c[laiath_kernels::qwen4moe::Q4M_MOE_CTR_WORDS], mc::CTR_GUARD, "{}: ticket guard word written", fam.name());
        let h = a.iter().fold(0u64, |h, &v| h.rotate_left(7) ^ v);
        println!("R2R-HASH r2r_q4m_moe_cap20 fam={} calls={} {h:016x}", fam.name(), a.len());
        all = all.rotate_left(13) ^ h;
    }
    println!("R2R-HASH r2r_q4m_moe_cap20 {all:016x}");
    println!("*** PASS (qwen4moe MoE rows cap 20 R2R, U1 sequence x2 byte-equal) ***");
}

// ---------------------------------------------------------------------------
// KD-GDNIN U2: the GDN in-proj rows, LM head rows, block-40 Q5_K m-row matvec and batched hc rows at the row cap 20
// (row-group grid): the U1 call sequence of q4m_cap20_common (per kernel the U1 row counts; hc on both device paths)
// twice per kernel, with an unrelated dispatch between the passes: every call's rows hash byte-equal across passes.
// ---------------------------------------------------------------------------
#[path = "q4m_common/q4m_cap20_common.rs"]
mod q4m_cap20_common;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4m_cap20_misc() {
    use q4m_cap20_common as cc;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let pw = cc::up(&gpu, &vec![0.5f32; 32 * 255]);
    let px = cc::up(&gpu, &vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let mut all = 0u64;
    for k in cc::Kern::ALL {
        let mut f = cc::Fix::new(&gpu, k, 0xCA20);
        let a = cc::u1_sequence(&gpu, &mut f);
        unsafe { elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255) };
        gpu.sync();
        let b = cc::u1_sequence(&gpu, &mut f);
        assert_eq!(a, b, "{}: U1 sequence differs between the two passes", k.name());
        let h = a.iter().fold(0u64, |h, &v| h.rotate_left(7) ^ v);
        println!("R2R-HASH r2r_q4m_cap20_misc kern={} calls={} {h:016x}", k.name(), a.len());
        all = all.rotate_left(13) ^ h;
    }
    println!("R2R-HASH r2r_q4m_cap20_misc {all:016x}");
    println!("*** PASS (qwen4moe cap-20 misc rows R2R, U1 sequence x2 byte-equal) ***");
}

// ---------------------------------------------------------------------------
// KD-2 U2: GDN per-token snapshots (laiath_q4m_gdn_core_rows tables), PLE conv snapshots
// (laiath_q4m_ple_mix_rows_snap_f32) over N {1, 2, 4} x m {2, 3, 5} and the BF16 hc rows (laiath_q4m_hc_mix_rows_bf16,
// 6 modes x R {1, 5, 12, 20}): the q4m_snap_common::snap_sequence twice with an unrelated dispatch between the
// passes; every call's output hash (live state, every slot, rows outputs) byte-equal across the passes.
// ---------------------------------------------------------------------------
#[path = "q4m_common/q4m_snap_common.rs"]
mod q4m_snap_common;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q4m_gdn_snap() {
    use q4m_snap_common as snc;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let pw = snc::up(&gpu, &vec![0.5f32; 32 * 255]);
    let px = snc::up(&gpu, &vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let a = snc::snap_sequence(&gpu);
    unsafe { elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255) };
    gpu.sync();
    let b = snc::snap_sequence(&gpu);
    assert_eq!(a, b, "KD-2 snapshot sequence differs between the two passes");
    let h = a.iter().fold(0u64, |h, &v| h.rotate_left(7) ^ v);
    println!("R2R-HASH r2r_q4m_gdn_snap calls={} {h:016x}", a.len());
    println!("*** PASS (qwen4moe KD-2 snapshots + hc bf16 rows R2R, sequence x2 byte-equal) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_draft_head_subset_q8_0 — the qwen4moe MTP DRAFT LM head over the vocabulary subset
// [0, n_lo) U [hi_lo, nrows) (S1 perf, K-M11). Bit-exact argmax across R2R_RUNS launches with an unrelated dispatch
// between them, and equal to laiath_argmax_f32 over the full-head logits with the gap rows set to -inf.
// Synthetic Q8_0 SOA weight 65536 x 2048; subsets (16384, 65000), (16381, 65533) and (65536, 65536).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_draft_head_subset() {
    use laiath_kernels::qwen4moe_lm_head::{laiath_qwen4moe_draft_head_subset_q8_0, laiath_qwen4moe_lm_head_rows_q8_0};
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    const NR: usize = 65536;
    const NC: usize = 2048;
    let mut seed = 0x6b6d_3131_2026u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut d: Vec<u16> = (0..NR * NC / 32).map(|_| half::f16::from_f32(0.02 / 127.0 * (0.5 + unit())).to_bits()).collect();
    let mut q: Vec<i8> = (0..NR * NC).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
    // Strong row 20000 (in the gap of the first two subsets); copies at 16380 (low range of the second subset
    // only), 65100 (tail) and 65535.
    let src = 20000usize;
    for b in 0..NC / 32 {
        d[src * NC / 32 + b] = half::f16::from_f32(0.05).to_bits();
    }
    for &r in &[16380usize, 65100, NR - 1] {
        let s: Vec<u16> = d[src * NC / 32..(src + 1) * NC / 32].to_vec();
        d[r * NC / 32..(r + 1) * NC / 32].copy_from_slice(&s);
        let s: Vec<i8> = q[src * NC..(src + 1) * NC].to_vec();
        q[r * NC..(r + 1) * NC].copy_from_slice(&s);
    }
    let dd = gpu.alloc::<u16>(d.len()).unwrap();
    dd.copy_from_host(&d).unwrap();
    let dq = gpu.alloc::<i8>(q.len()).unwrap();
    dq.copy_from_host(&q).unwrap();
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();
    let logits = gpu.alloc::<f32>(NR).unwrap();
    let am = gpu.alloc::<i32>(1).unwrap();
    let ra = gpu.alloc::<i32>(1).unwrap();
    for (xi, aligned) in [(0usize, true), (1, false)] {
        let xh: Vec<f32> = (0..NC)
            .map(|i| if aligned { 0.5 * (q[src * NC + i] as f32).signum() + 0.05 * unit() } else { 4.0 * (2.0 * unit() - 1.0) })
            .collect();
        let x = gpu.alloc::<f32>(NC).unwrap();
        x.copy_from_host(&xh).unwrap();
        // Full-head logits (bit-identical to the subset rows' values by construction of the kernel).
        let rc = unsafe {
            laiath_qwen4moe_lm_head_rows_q8_0(dd.as_ptr(), dq.as_ptr(), x.as_ptr(), logits.as_mut_ptr(), ra.as_mut_ptr(), NR as i32, NC as i32, 1)
        };
        assert_eq!(rc, 0);
        gpu.sync();
        let mut full = vec![0f32; NR];
        logits.copy_to_host(&mut full).unwrap();
        for &(n_lo, hi_lo, exp_tie) in &[(16384usize, 65000usize, 16380i32), (16380, 65000, 65100), (16381, 65533, 16380),
                                         (NR, NR, 16380)] {
            let mut last = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                am.copy_from_host(&[-1i32]).expect("h2d am");
                let rc = unsafe {
                    elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                    laiath_qwen4moe_draft_head_subset_q8_0(dd.as_ptr(), dq.as_ptr(), x.as_ptr(), am.as_mut_ptr(),
                        NR as i32, NC as i32, n_lo as i32, hi_lo as i32)
                };
                assert_eq!(rc, 0, "[x{xi} {n_lo},{hi_lo}] draft_head_subset rc={rc}");
                gpu.sync();
                let mut a = [0i32; 1];
                am.copy_to_host(&mut a).unwrap();
                last = a[0].to_le_bytes().to_vec();
                last.clone()
            });
            // Reference: laiath_argmax_f32 over the full logits with the gap rows set to -inf.
            let mut masked = full.clone();
            for v in masked[n_lo..hi_lo].iter_mut() {
                *v = f32::NEG_INFINITY;
            }
            let ml = gpu.alloc::<f32>(NR).unwrap();
            ml.copy_from_host(&masked).unwrap();
            let rc = unsafe { elementwise::laiath_argmax_f32(ml.as_ptr(), NR as i32, 0, 0, ra.as_mut_ptr()) };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut a = [0i32; 1];
            ra.copy_to_host(&mut a).unwrap();
            let got = i32::from_le_bytes(last[0..4].try_into().unwrap());
            assert_eq!(got, a[0], "[x{xi} {n_lo},{hi_lo}] subset argmax {got} != masked reference {}", a[0]);
            if aligned {
                assert_eq!(got, exp_tie, "[x0 {n_lo},{hi_lo}] tie/gap fixture");
            }
            println!("R2R-HASH r2r_qwen4moe_draft_head_subset x{xi} n_lo={n_lo} hi_lo={hi_lo} argmax={got} {:016x} (= masked argmax)", kd1_fnv(&last));
        }
    }
    println!("*** PASS (qwen4moe draft head subset R2R, bit-exact x{R2R_RUNS}, = masked full-head argmax) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_draft_head_subset_q4r_q8_0 — the subset draft head with the 4-bit pre-pass (S1 perf, K-M18).
// Bit-exact argmax across R2R_RUNS launches with an unrelated dispatch between them, at tau = 2 (shipped) and
// tau = inf; at tau = inf equal to laiath_qwen4moe_draft_head_subset_q8_0. Same synthetic weight and subsets as
// r2r_qwen4moe_draft_head_subset (65536 x 2048).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_draft_head_subset_q4r() {
    use laiath_kernels::qwen4moe_lm_head::{
        draft_subset_q4_len, laiath_qwen4moe_draft_head_subset_q4r_q8_0, laiath_qwen4moe_draft_head_subset_q8_0,
        laiath_qwen4moe_draft_subset_q4_build,
    };
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    const NR: usize = 65536;
    const NC: usize = 2048;
    let mut seed = 0x6b6d_3131_2026u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut d: Vec<u16> = (0..NR * NC / 32).map(|_| half::f16::from_f32(0.02 / 127.0 * (0.5 + unit())).to_bits()).collect();
    let mut q: Vec<i8> = (0..NR * NC).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
    let src = 20000usize;
    for b in 0..NC / 32 {
        d[src * NC / 32 + b] = half::f16::from_f32(0.05).to_bits();
    }
    for &r in &[16380usize, 65100, NR - 1] {
        let s: Vec<u16> = d[src * NC / 32..(src + 1) * NC / 32].to_vec();
        d[r * NC / 32..(r + 1) * NC / 32].copy_from_slice(&s);
        let s: Vec<i8> = q[src * NC..(src + 1) * NC].to_vec();
        q[r * NC..(r + 1) * NC].copy_from_slice(&s);
    }
    let dd = gpu.alloc::<u16>(d.len()).unwrap();
    dd.copy_from_host(&d).unwrap();
    let dq = gpu.alloc::<i8>(q.len()).unwrap();
    dq.copy_from_host(&q).unwrap();
    let pw = gpu.alloc::<f32>(32 * 255).unwrap();
    pw.copy_from_host(&vec![0.5f32; 32 * 255]).unwrap();
    let px = gpu.alloc::<f32>(255).unwrap();
    px.copy_from_host(&vec![0.25f32; 255]).unwrap();
    let py = gpu.alloc::<f32>(32).unwrap();
    let am = gpu.alloc::<i32>(1).unwrap();
    let ra = gpu.alloc::<i32>(1).unwrap();
    for (xi, aligned) in [(0usize, true), (1, false)] {
        let xh: Vec<f32> = (0..NC)
            .map(|i| if aligned { 0.5 * (q[src * NC + i] as f32).signum() + 0.05 * unit() } else { 4.0 * (2.0 * unit() - 1.0) })
            .collect();
        let x = gpu.alloc::<f32>(NC).unwrap();
        x.copy_from_host(&xh).unwrap();
        for &(n_lo, hi_lo, exp_tie) in &[(16384usize, 65000usize, 16380i32), (16380, 65000, 65100), (16381, 65533, 16380),
                                         (NR, NR, 16380)] {
            let (n4, nd) = draft_subset_q4_len(n_lo + NR - hi_lo, NC);
            let q4 = gpu.alloc::<u8>(n4).unwrap();
            let d4 = gpu.alloc::<u16>(nd).unwrap();
            let rc = unsafe {
                laiath_qwen4moe_draft_subset_q4_build(dd.as_ptr(), dq.as_ptr(), q4.as_mut_ptr(), d4.as_mut_ptr(),
                    NR as i32, NC as i32, n_lo as i32, hi_lo as i32)
            };
            assert_eq!(rc, 0);
            let rc = unsafe {
                laiath_qwen4moe_draft_head_subset_q8_0(dd.as_ptr(), dq.as_ptr(), x.as_ptr(), ra.as_mut_ptr(),
                    NR as i32, NC as i32, n_lo as i32, hi_lo as i32)
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut want = [0i32; 1];
            ra.copy_to_host(&mut want).unwrap();
            for tau in [2.0f32, f32::INFINITY] {
                let mut last = Vec::new();
                r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                    am.copy_from_host(&[-1i32]).expect("h2d am");
                    let rc = unsafe {
                        elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                        laiath_qwen4moe_draft_head_subset_q4r_q8_0(dd.as_ptr(), dq.as_ptr(), q4.as_ptr(), d4.as_ptr(),
                            x.as_ptr(), am.as_mut_ptr(), NR as i32, NC as i32, n_lo as i32, hi_lo as i32, tau)
                    };
                    assert_eq!(rc, 0, "[x{xi} {n_lo},{hi_lo} tau={tau}] draft_head_subset_q4r rc={rc}");
                    gpu.sync();
                    let mut a = [0i32; 1];
                    am.copy_to_host(&mut a).unwrap();
                    last = a[0].to_le_bytes().to_vec();
                    last.clone()
                });
                let got = i32::from_le_bytes(last[0..4].try_into().unwrap());
                if tau.is_infinite() || aligned {
                    assert_eq!(got, want[0], "[x{xi} {n_lo},{hi_lo} tau={tau}] q4r {got} != q8 subset {}", want[0]);
                }
                if aligned {
                    assert_eq!(got, exp_tie, "[x0 {n_lo},{hi_lo} tau={tau}] tie/gap fixture");
                }
                println!("R2R-HASH r2r_qwen4moe_draft_head_subset_q4r x{xi} n_lo={n_lo} hi_lo={hi_lo} tau={tau} argmax={got} {:016x} (q8 subset {})", kd1_fnv(&last), want[0]);
            }
        }
    }
    println!("*** PASS (qwen4moe draft head subset q4r R2R, bit-exact x{R2R_RUNS}, = q8 subset at tau=inf) ***");
}

// ---------------------------------------------------------------------------
// K-M20 (LAIATH_Q4M_VERIFY_FA_DUAL): the verify FA-DO layer's two launch pairs as one launch each.
// (a) laiath_esimd_f32_bf16_round_dual == laiath_esimd_f32_to_bf16_copy + laiath_esimd_bf16_to_f32_copy (both
//     buffers), n in {6144 (m=3 x 2048), 10240, 2048, 1000 (tail), 7}, inputs with RNE ties, +-0, subnormals, inf.
// (b) laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m == ..._bf16io_decode_order_m +
//     laiath_esimd_bf16_to_f32_copy, shapes (2048 x 4096, the qwen4moe o_proj) and (403 x 1024), m in {1,2,3,5,17}.
// Each R2R_RUNS bit-exact repeats, then byte-equal to the two-launch reference.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_fa_dual_copies() {
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x4b4d_3230_2026u64;
    let mut next = move || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // (a) rounding pair
    for &n in &[6144usize, 10240, 2048, 1000, 7] {
        let x: Vec<f32> = (0..n)
            .map(|i| match i % 11 {
                0 => f32::from_bits(0x3F80_8000), // RNE tie, even -> down
                1 => f32::from_bits(0x3F81_8000), // RNE tie, odd -> up
                2 => -0.0,
                3 => f32::from_bits(0x0000_1234), // subnormal
                4 => f32::INFINITY,
                _ => f32::from_bits((next() as u32) & 0xBFFF_FFFF), // finite, any sign
            })
            .collect();
        let dx = gpu.alloc::<f32>(n).unwrap();
        let d16 = gpu.alloc::<u16>(n).unwrap();
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            dx.copy_from_host(&x).unwrap();
            d16.copy_from_host(&vec![0x7FC0u16; n]).unwrap();
            let rc = unsafe { elementwise::laiath_esimd_f32_bf16_round_dual(dx.as_mut_ptr(), d16.as_mut_ptr(), n as i32) };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut a = vec![0f32; n];
            dx.copy_to_host(&mut a).unwrap();
            let mut b = vec![0u16; n];
            d16.copy_to_host(&mut b).unwrap();
            last = a.iter().flat_map(|v| v.to_le_bytes()).chain(b.iter().flat_map(|v| v.to_le_bytes())).collect();
            last.clone()
        });
        let rx = gpu.alloc::<f32>(n).unwrap();
        rx.copy_from_host(&x).unwrap();
        let r16 = gpu.alloc::<u16>(n).unwrap();
        r16.copy_from_host(&vec![0x7FC0u16; n]).unwrap();
        assert_eq!(unsafe { elementwise::laiath_esimd_f32_to_bf16_copy(rx.as_ptr(), r16.as_mut_ptr(), n as i32) }, 0);
        assert_eq!(unsafe { elementwise::laiath_esimd_bf16_to_f32_copy(r16.as_ptr(), rx.as_mut_ptr(), n as i32) }, 0);
        gpu.sync();
        let mut a = vec![0f32; n];
        rx.copy_to_host(&mut a).unwrap();
        let mut b = vec![0u16; n];
        r16.copy_to_host(&mut b).unwrap();
        let reference: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).chain(b.iter().flat_map(|v| v.to_le_bytes())).collect();
        assert_eq!(last, reference, "[n={n}] round_dual differs from f32_to_bf16 + bf16_to_f32");
        println!("R2R-HASH r2r_qwen4moe_fa_dual_copies round n={n} {:016x} (= 2-launch)", kd1_fnv(&last));
    }
    // (b) o_proj + propagate
    for &(nrows, ncols) in &[(2048usize, 4096usize), (403, 1024)] {
        let nb = nrows * ncols / 32;
        let sc: Vec<u16> = (0..nb).map(|_| half::f16::from_f32(0.002 + 0.01 * ((next() >> 40) as f32 / (1u64 << 24) as f32)).to_bits()).collect();
        let va: Vec<u8> = (0..nb * 32).map(|_| next() as u8).collect();
        let dsc = gpu.alloc::<u16>(nb).unwrap();
        dsc.copy_from_host(&sc).unwrap();
        let dva = gpu.alloc::<u8>(nb * 32).unwrap();
        dva.copy_from_host(&va).unwrap();
        for &m in &[1usize, 2, 3, 5, 17] {
            let inp: Vec<u16> = (0..m * ncols)
                .map(|_| half::bf16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5).to_bits())
                .collect();
            let din = gpu.alloc::<u16>(m * ncols).unwrap();
            din.copy_from_host(&inp).unwrap();
            let o16 = gpu.alloc::<u16>(m * nrows).unwrap();
            let o32 = gpu.alloc::<f32>(m * nrows).unwrap();
            let mut last = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                o16.copy_from_host(&vec![0x7FC0u16; m * nrows]).unwrap();
                o32.copy_from_host(&vec![f32::NAN; m * nrows]).unwrap();
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
                        dsc.as_ptr() as *const u8, dva.as_ptr(), din.as_ptr(), o16.as_mut_ptr(), o32.as_mut_ptr(),
                        nrows as i32, ncols as i32, m as i32)
                };
                assert_eq!(rc, 0);
                gpu.sync();
                let mut a = vec![0f32; m * nrows];
                o32.copy_to_host(&mut a).unwrap();
                let mut b = vec![0u16; m * nrows];
                o16.copy_to_host(&mut b).unwrap();
                assert!(a.iter().all(|v| v.is_finite()), "unwritten f32 output");
                last = a.iter().flat_map(|v| v.to_le_bytes()).chain(b.iter().flat_map(|v| v.to_le_bytes())).collect();
                last.clone()
            });
            let r16 = gpu.alloc::<u16>(m * nrows).unwrap();
            r16.copy_from_host(&vec![0x7FC0u16; m * nrows]).unwrap();
            let r32 = gpu.alloc::<f32>(m * nrows).unwrap();
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
                    dsc.as_ptr() as *const u8, dva.as_ptr(), din.as_ptr(), r16.as_mut_ptr(), nrows as i32, ncols as i32,
                    m as i32)
            };
            assert_eq!(rc, 0);
            assert_eq!(unsafe { elementwise::laiath_esimd_bf16_to_f32_copy(r16.as_ptr(), r32.as_mut_ptr(), (m * nrows) as i32) }, 0);
            gpu.sync();
            let mut a = vec![0f32; m * nrows];
            r32.copy_to_host(&mut a).unwrap();
            let mut b = vec![0u16; m * nrows];
            r16.copy_to_host(&mut b).unwrap();
            let reference: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).chain(b.iter().flat_map(|v| v.to_le_bytes())).collect();
            assert_eq!(last, reference, "[{nrows}x{ncols} m={m}] o_proj dual differs from bf16io + bf16_to_f32");
            println!("R2R-HASH r2r_qwen4moe_fa_dual_copies oproj {nrows}x{ncols} m={m} {:016x} (= 2-launch)", kd1_fnv(&last));
        }
    }
    println!("*** PASS (qwen4moe FA-DO dual copies R2R, bit-exact x{R2R_RUNS}, = 2-launch pairs) ***");
}

// laiath_esimd_hadamard_rotate_oop — K3 out-of-place form (task 12-05 S1 perf,
// t68) that replaces `rotate_into_scratch`'s d2d copy + in-place rotate.
//
// (1) Bit-identity: for every shape, old = d2d copy src -> rot_old then the
//     in-place `laiath_esimd_hadamard_rotate(rot_old)`; new = oop src -> rot_new.
//     rot_new must equal rot_old byte-for-byte, and src must be untouched.
// (2) R2R: the oop launch is bit-exact across R2R_RUNS runs; rot_new is
//     poisoned once (NaN) and never reset; an unrelated in-place rotate is
//     interleaved before each target launch.
// (3) Entry guards: partial src/dst overlap and misalignment return -4.
// Shapes: ffn_down 17408 at every prefill M of the S1 sweep (incl. 4097 tail),
// gate/up + lm-head 5120, inverse 5120, and the gdn_v_grouped ssm_out 6144
// permute (hd 128, nk 16, rep 3).
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn laiath_esimd_hadamard_rotate(
        x: *mut f32, signs: *const f32, n_rows: i32, width: i32, block: i32, inverse: i32,
        perm_hd: i32, perm_nk: i32, perm_rep: i32,
    ) -> i32;
    fn laiath_esimd_hadamard_rotate_oop(
        src: *const f32, dst: *mut f32, signs: *const f32, n_rows: i32, width: i32, block: i32,
        inverse: i32, perm_hd: i32, perm_nk: i32, perm_rep: i32,
    ) -> i32;
}

/// `kind` 0: uniform [-2, 2); 1: activation-like heavy tail (signed exp of a
/// wide uniform, ~1e-6 .. ~1e3, with exact zeros and tiny values mixed in).
fn had_r2r_fixture(n: usize, seed: u64, kind: u32) -> Vec<f32> {
    let mut rng = Q4kR2rRng(seed);
    (0..n)
        .map(|_| {
            let u = rng.unit();
            if kind == 0 {
                4.0 * u - 2.0
            } else {
                let sgn = if rng.byte() & 1 == 0 { 1.0f32 } else { -1.0 };
                match rng.byte() {
                    0..=3 => 0.0,
                    4..=7 => sgn * 1e-30 * (1.0 + u),
                    _ => sgn * (22.0 * u - 14.0).exp(),
                }
            }
        })
        .collect()
}

fn had_bits(d: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize) -> Vec<u8> {
    let mut h = vec![0f32; n];
    d.copy_to_host(&mut h).expect("d2h");
    h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_hadamard_rotate_oop_bitexact_vs_copy_inplace() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // (name, rows, width, inverse, (hd, nk, rep))
    let mut shapes: Vec<(String, usize, usize, i32, (i32, i32, i32))> = Vec::new();
    for m in [65usize, 1019, 1024, 2517, 4096, 4097] {
        shapes.push((format!("down_m{m}"), m, 17408, 0, (0, 0, 0)));
    }
    for m in [1usize, 65, 1019, 4097] {
        shapes.push((format!("gate_up_m{m}"), m, 5120, 0, (0, 0, 0)));
    }
    shapes.push(("inverse_5120_m65".into(), 65, 5120, 1, (0, 0, 0)));
    for m in [1usize, 65, 1019, 2517] {
        shapes.push((format!("ssm_out_perm_m{m}"), m, 6144, 0, (128, 16, 3)));
    }

    // Interleaved unrelated in-place rotate (perturbs EU state between launches).
    let il_n = 3 * 17408;
    let il_signs: Vec<f32> = (0..17408).map(|i| if (i * 7) % 3 == 0 { -1.0 } else { 1.0 }).collect();
    let d_il_s = gpu.alloc::<f32>(17408).expect("alloc il signs");
    d_il_s.copy_from_host(&il_signs).expect("h2d il signs");
    let d_il = gpu.alloc::<f32>(il_n).expect("alloc il x");
    d_il.copy_from_host(&had_r2r_fixture(il_n, 0x7AD_0001, 0)).expect("h2d il x");

    for (name, rows, width, inverse, (hd, nk, rep)) in &shapes {
        let (rows, width, inverse, hd, nk, rep) = (*rows, *width, *inverse, *hd, *nk, *rep);
        let n = rows * width;
        let mut srng = Q4kR2rRng(0x7AD_5160 ^ width as u64);
        let signs: Vec<f32> = (0..width).map(|_| if srng.byte() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let d_s = gpu.alloc::<f32>(width).expect("alloc signs");
        d_s.copy_from_host(&signs).expect("h2d signs");
        let d_src = gpu.alloc::<f32>(n).expect("alloc src");
        let d_old = gpu.alloc::<f32>(n).expect("alloc old");
        let d_new = gpu.alloc::<f32>(n).expect("alloc new");
        d_new.copy_from_host(&vec![f32::NAN; n]).expect("poison new");
        for p in [d_src.as_ptr() as usize, d_old.as_ptr() as usize, d_new.as_ptr() as usize] {
            assert_eq!(p % 16, 0, "[{name}] device buffer not 16-B aligned");
        }

        for kind in [0u32, 1] {
            let input = had_r2r_fixture(n, 0x7AD_0A11 ^ (rows as u64) ^ ((width as u64) << 20) ^ ((kind as u64) << 40), kind);
            d_src.copy_from_host(&input).expect("h2d src");
            let src_bits: Vec<u8> = input.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            drop(input);

            // old path: d2d copy + in-place rotate
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    d_old.as_mut_ptr() as *mut u8, d_src.as_ptr() as *const u8, (n * 4) as i64)
            };
            assert_eq!(rc, 0, "[{name}] d2d rc={rc}");
            let rc = unsafe {
                laiath_esimd_hadamard_rotate(d_old.as_mut_ptr(), d_s.as_ptr(), rows as i32, width as i32,
                                             1024, inverse, hd, nk, rep)
            };
            assert_eq!(rc, 0, "[{name}] in-place rotate rc={rc}");
            let old_bits = had_bits(&d_old, n);

            let mut last: Vec<u8> = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe {
                    laiath_esimd_hadamard_rotate(d_il.as_mut_ptr(), d_il_s.as_ptr(), 3, 17408, 1024, 0, 0, 0, 0)
                };
                assert_eq!(rc, 0, "[{name}] interleave rotate rc={rc}");
                let rc = unsafe {
                    laiath_esimd_hadamard_rotate_oop(d_src.as_ptr(), d_new.as_mut_ptr(), d_s.as_ptr(),
                                                     rows as i32, width as i32, 1024, inverse, hd, nk, rep)
                };
                assert_eq!(rc, 0, "[{name}] oop rotate rc={rc}");
                last = had_bits(&d_new, n);
                last.clone()
            });
            if let Some(i) = old_bits.iter().zip(&last).position(|(a, b)| a != b) {
                panic!("[{name} kind={kind}] oop differs from copy+in-place at f32 index {} (row {}, col {})",
                       i / 4, i / 4 / width, (i / 4) % width);
            }
            assert!(had_bits(&d_src, n) == src_bits, "[{name} kind={kind}] oop modified src");
            println!("  hadamard_oop {name} kind={kind} rows={rows} width={width} inv={inverse} rep={rep}: \
                      PASS (== copy+in-place byte-for-byte; bit-exact across {R2R_RUNS} runs)");
        }

        if rows >= 2 {
            // Partial overlap (dst = src + 1024 floats) is rejected; misaligned dst is rejected.
            let rc = unsafe {
                laiath_esimd_hadamard_rotate_oop(d_src.as_ptr(), d_src.as_mut_ptr().add(1024), d_s.as_ptr(),
                                                 (rows - 1) as i32, width as i32, 1024, inverse, hd, nk, rep)
            };
            assert_eq!(rc, -4, "[{name}] partial overlap must be rejected");
            let rc = unsafe {
                laiath_esimd_hadamard_rotate_oop(d_src.as_ptr(), d_new.as_mut_ptr().add(1), d_s.as_ptr(),
                                                 1, width as i32, 1024, inverse, hd, nk, rep)
            };
            assert_eq!(rc, -4, "[{name}] misaligned dst must be rejected");
        }
    }
    println!("*** PASS (laiath_esimd_hadamard_rotate_oop R2R + bit-identity) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_swiglu_hadamard_rotate — fused SwiGLU + forward K3 rotate
// (task 12-05 S1 perf round 8, kernel_optimizer run
// laiath_swiglu_hadamard_fuse_s1perf_prefill_r8) that replaces the dense
// FFN-down input chain `laiath_esimd_swiglu` -> `laiath_esimd_hadamard_rotate_oop`.
//
// (1) Bit-identity: old = swiglu(gate, up) -> act, then oop rotate act -> rot_old;
//     new = fused(gate, up) -> rot_new. rot_new == rot_old byte-for-byte, and
//     gate / up are untouched.
// (2) R2R: the fused launch is bit-exact across R2R_RUNS runs; rot_new is
//     poisoned once (NaN) and never reset; an unrelated in-place rotate is
//     interleaved before each target launch.
// (3) Entry guards: dst overlapping gate or up, misalignment, width not a
//     multiple of 1024 and block != 1024 return -4.
// Shapes: W=17408 at m 1, 65, 1024, 4096, 4097, plus W=5120 m 65.
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn laiath_esimd_swiglu_hadamard_rotate(
        gate: *const f32, up: *const f32, dst: *mut f32, signs: *const f32,
        n_rows: i32, width: i32, block: i32,
    ) -> i32;
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_swiglu_hadamard_rotate_bitexact_vs_chain() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let mut shapes: Vec<(usize, usize)> = [1usize, 65, 1024, 4096, 4097].iter().map(|&m| (m, 17408)).collect();
    shapes.push((65, 5120));

    let il_n = 3 * 17408;
    let il_signs: Vec<f32> = (0..17408).map(|i| if (i * 7) % 3 == 0 { -1.0 } else { 1.0 }).collect();
    let d_il_s = gpu.alloc::<f32>(17408).expect("alloc il signs");
    d_il_s.copy_from_host(&il_signs).expect("h2d il signs");
    let d_il = gpu.alloc::<f32>(il_n).expect("alloc il x");
    d_il.copy_from_host(&had_r2r_fixture(il_n, 0x5A1_0001, 0)).expect("h2d il x");

    for &(rows, width) in &shapes {
        let name = format!("swiglu_had_m{rows}_w{width}");
        let n = rows * width;
        let mut srng = Q4kR2rRng(0x5A1_5160 ^ width as u64);
        let signs: Vec<f32> = (0..width).map(|_| if srng.byte() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        let d_s = gpu.alloc::<f32>(width).expect("alloc signs");
        d_s.copy_from_host(&signs).expect("h2d signs");
        let d_g = gpu.alloc::<f32>(n).expect("alloc gate");
        let d_u = gpu.alloc::<f32>(n).expect("alloc up");
        let d_act = gpu.alloc::<f32>(n).expect("alloc act");
        let d_old = gpu.alloc::<f32>(n).expect("alloc old");
        let d_new = gpu.alloc::<f32>(n).expect("alloc new");
        d_new.copy_from_host(&vec![f32::NAN; n]).expect("poison new");
        for p in [d_g.as_ptr() as usize, d_u.as_ptr() as usize, d_old.as_ptr() as usize, d_new.as_ptr() as usize] {
            assert_eq!(p % 16, 0, "[{name}] device buffer not 16-B aligned");
        }

        for kind in [0u32, 1] {
            let seed = 0x5A1_0A11 ^ (rows as u64) ^ ((width as u64) << 20) ^ ((kind as u64) << 40);
            let g = had_r2r_fixture(n, seed, kind);
            let u = had_r2r_fixture(n, seed ^ 0xABCD_0000_0000, kind);
            d_g.copy_from_host(&g).expect("h2d gate");
            d_u.copy_from_host(&u).expect("h2d up");
            let g_bits: Vec<u8> = g.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            let u_bits: Vec<u8> = u.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            drop((g, u));

            // old path: swiglu -> act, oop rotate act -> old
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_esimd_swiglu(d_g.as_ptr(), d_u.as_ptr(), d_act.as_mut_ptr(), n as i32)
            };
            assert_eq!(rc, 0, "[{name}] swiglu rc={rc}");
            let rc = unsafe {
                laiath_esimd_hadamard_rotate_oop(d_act.as_ptr(), d_old.as_mut_ptr(), d_s.as_ptr(),
                                                 rows as i32, width as i32, 1024, 0, 0, 0, 0)
            };
            assert_eq!(rc, 0, "[{name}] oop rotate rc={rc}");
            let old_bits = had_bits(&d_old, n);

            let mut last: Vec<u8> = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe {
                    laiath_esimd_hadamard_rotate(d_il.as_mut_ptr(), d_il_s.as_ptr(), 3, 17408, 1024, 0, 0, 0, 0)
                };
                assert_eq!(rc, 0, "[{name}] interleave rotate rc={rc}");
                let rc = unsafe {
                    laiath_esimd_swiglu_hadamard_rotate(d_g.as_ptr(), d_u.as_ptr(), d_new.as_mut_ptr(), d_s.as_ptr(),
                                                        rows as i32, width as i32, 1024)
                };
                assert_eq!(rc, 0, "[{name}] fused rc={rc}");
                last = had_bits(&d_new, n);
                last.clone()
            });
            let ndiff = old_bits.chunks(4).zip(last.chunks(4)).filter(|(a, b)| a != b).count();
            if let Some(i) = old_bits.chunks(4).zip(last.chunks(4)).position(|(a, b)| a != b) {
                panic!("[{name} kind={kind}] fused differs from swiglu+oop rotate at f32 index {i} (row {}, col {}); \
                        {ndiff}/{n} elements differ", i / width, i % width);
            }
            assert!(had_bits(&d_g, n) == g_bits, "[{name} kind={kind}] fused modified gate");
            assert!(had_bits(&d_u, n) == u_bits, "[{name} kind={kind}] fused modified up");
            println!("  swiglu_had {name} kind={kind}: PASS (== swiglu+rotate_oop byte-for-byte, {n}/{n} exact; \
                      bit-exact across {R2R_RUNS} runs)");
        }

        // Entry guards.
        let fused = |gp: *const f32, up: *const f32, dp: *mut f32, r: usize, w: i32, b: i32| unsafe {
            laiath_esimd_swiglu_hadamard_rotate(gp, up, dp, d_s.as_ptr(), r as i32, w, b)
        };
        assert_eq!(fused(d_g.as_ptr(), d_u.as_ptr(), d_g.as_mut_ptr(), rows, width as i32, 1024), -4,
                   "[{name}] dst == gate must be rejected");
        assert_eq!(fused(d_g.as_ptr(), d_u.as_ptr(), d_u.as_mut_ptr(), rows, width as i32, 1024), -4,
                   "[{name}] dst == up must be rejected");
        assert_eq!(fused(d_g.as_ptr(), d_u.as_ptr(), unsafe { d_new.as_mut_ptr().add(1) }, 1, width as i32, 1024), -4,
                   "[{name}] misaligned dst must be rejected");
        assert_eq!(fused(d_g.as_ptr(), d_u.as_ptr(), d_new.as_mut_ptr(), 1, 1000, 1024), -4,
                   "[{name}] width % 1024 != 0 must be rejected");
        assert_eq!(fused(d_g.as_ptr(), d_u.as_ptr(), d_new.as_mut_ptr(), 1, width as i32, 512), -4,
                   "[{name}] block != 1024 must be rejected");
    }
    println!("*** PASS (laiath_esimd_swiglu_hadamard_rotate R2R + bit-identity vs chain) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_add_rms_norm_hadamard — fused prefill residual add + RMSNorm +
// bf16 cast + forward K3 rotate (task 12-10 S1 perf item B) that replaces the
// prefill chain laiath_esimd_add -> laiath_esimd_rms_norm ->
// laiath_esimd_f32_to_bf16_copy -> laiath_esimd_hadamard_rotate_oop.
//
// (1) Bit-identity vs the chain for hidden (after the add), normed (all
//     rot_rows rows; rows >= nrows are untouched), normed_bf16 and rot.
// (2) R2R: the fused launch is bit-exact across R2R_RUNS runs (hidden is
//     re-uploaded before each run since the add is in place); normed rows
//     < nrows, normed_bf16 and rot are NaN-poisoned once and never reset, so
//     an element left unwritten fails (1).
// (3) Entry guards: rot overlapping normed, misalignment, rot_rows < nrows,
//     width % 1024 != 0 return -4.
// Shapes (W = 5120, Bonsai 27B hidden): nrows 2509 / 2560 / 301, rot_rows =
// nrows and the dense-FFN m bucket (2560 / 320); delta null and non-null;
// normed_bf16 null and non-null.
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn laiath_esimd_add_rms_norm_hadamard(
        hidden: *mut f32, delta: *const f32, weight: *const f32, normed: *mut f32,
        normed_bf16: *mut u16, rot: *mut f32, signs: *const f32, nrows: i32, rot_rows: i32,
        width: i32, eps: f32,
    ) -> i32;
}

fn fnr_bits_u16(d: &laiath_kernels::gpu::DeviceBuffer<u16>, n: usize) -> Vec<u8> {
    let mut h = vec![0u16; n];
    d.copy_to_host(&mut h).expect("d2h");
    h.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn fnr_first_diff(name: &str, what: &str, a: &[u8], b: &[u8], esize: usize, width: usize) {
    let ndiff = a.chunks(esize).zip(b.chunks(esize)).filter(|(x, y)| x != y).count();
    if let Some(i) = a.chunks(esize).zip(b.chunks(esize)).position(|(x, y)| x != y) {
        panic!("[{name}] fused {what} differs from the chain at index {i} (row {}, col {}); {ndiff} elements differ",
               i / width, i % width);
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_add_rms_norm_hadamard_bitexact_vs_chain() {
    use laiath_kernels::elementwise_q4_0 as ew;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let width = 5120usize;
    let eps = 1e-6f32;
    // (nrows, rot_rows)
    let shapes = [(2509usize, 2509usize), (2509, 2560), (2560, 2560), (301, 301), (301, 320)];

    let mut srng = Q4kR2rRng(0xF2A_5160);
    let signs: Vec<f32> = (0..width).map(|_| if srng.byte() & 1 == 0 { 1.0 } else { -1.0 }).collect();
    let d_s = gpu.alloc::<f32>(width).expect("alloc signs");
    d_s.copy_from_host(&signs).expect("h2d signs");
    let wv: Vec<f32> = had_r2r_fixture(width, 0xF2A_0EE1, 0).iter().map(|v| 1.0 + 0.25 * v).collect();
    let d_w = gpu.alloc::<f32>(width).expect("alloc weight");
    d_w.copy_from_host(&wv).expect("h2d weight");

    // Interleaved unrelated in-place rotate (perturbs EU state between launches).
    let il_n = 3 * 17408;
    let il_signs: Vec<f32> = (0..17408).map(|i| if (i * 7) % 3 == 0 { -1.0 } else { 1.0 }).collect();
    let d_il_s = gpu.alloc::<f32>(17408).expect("alloc il signs");
    d_il_s.copy_from_host(&il_signs).expect("h2d il signs");
    let d_il = gpu.alloc::<f32>(il_n).expect("alloc il x");
    d_il.copy_from_host(&had_r2r_fixture(il_n, 0xF2A_0001, 0)).expect("h2d il x");

    for &(nrows, rot_rows) in &shapes {
        let n = nrows * width;
        let nr = rot_rows * width;
        let d_d = gpu.alloc::<f32>(n).expect("alloc delta");
        let d_h_old = gpu.alloc::<f32>(n).expect("alloc h old");
        let d_h_new = gpu.alloc::<f32>(n).expect("alloc h new");
        let d_n_old = gpu.alloc::<f32>(nr).expect("alloc normed old");
        let d_n_new = gpu.alloc::<f32>(nr).expect("alloc normed new");
        let d_b_old = gpu.alloc::<u16>(n).expect("alloc bf16 old");
        let d_b_new = gpu.alloc::<u16>(n).expect("alloc bf16 new");
        let d_r_old = gpu.alloc::<f32>(nr).expect("alloc rot old");
        let d_r_new = gpu.alloc::<f32>(nr).expect("alloc rot new");
        for p in [d_d.as_ptr() as usize, d_h_old.as_ptr() as usize, d_h_new.as_ptr() as usize,
                  d_n_old.as_ptr() as usize, d_n_new.as_ptr() as usize, d_b_new.as_ptr() as usize,
                  d_r_old.as_ptr() as usize, d_r_new.as_ptr() as usize] {
            assert_eq!(p % 16, 0, "device buffer not 16-B aligned");
        }

        for kind in [0u32, 1] {
            for (with_delta, with_bf16) in [(true, true), (false, true), (true, false)] {
                let name = format!("fnr_m{nrows}_rot{rot_rows}_k{kind}_d{}_b{}", with_delta as u8, with_bf16 as u8);
                let seed = 0xF2A_0A11 ^ (nrows as u64) ^ ((rot_rows as u64) << 16) ^ ((kind as u64) << 40);
                let h0 = had_r2r_fixture(n, seed, kind);
                let d0 = had_r2r_fixture(n, seed ^ 0xABCD_0000_0000, kind);
                // normed rows >= nrows: defined data the bucketed rotate reads (same on both paths).
                let mut ninit = vec![f32::NAN; nr];
                ninit[n..].copy_from_slice(&had_r2r_fixture(nr - n, seed ^ 0x5555_0000_0000, 0));
                d_d.copy_from_host(&d0).expect("h2d delta");
                d_h_old.copy_from_host(&h0).expect("h2d h old");
                d_n_old.copy_from_host(&ninit).expect("h2d n old");
                d_n_new.copy_from_host(&ninit).expect("poison n new");
                d_b_new.copy_from_host(&vec![0x7FC1u16; n]).expect("poison bf16 new");
                d_r_new.copy_from_host(&vec![f32::NAN; nr]).expect("poison rot new");
                let d_bits: Vec<u8> = d0.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
                drop(d0);

                // Chain.
                unsafe {
                    if with_delta {
                        assert_eq!(ew::laiath_esimd_add(d_h_old.as_ptr(), d_d.as_ptr(), d_h_old.as_mut_ptr(), n as i32), 0);
                    }
                    assert_eq!(ew::laiath_esimd_rms_norm(d_h_old.as_ptr(), d_w.as_ptr(), d_n_old.as_mut_ptr(),
                                                         nrows as i32, width as i32, eps), 0);
                    if with_bf16 {
                        assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(d_n_old.as_ptr(), d_b_old.as_mut_ptr(), n as i32), 0);
                    }
                    assert_eq!(laiath_esimd_hadamard_rotate_oop(d_n_old.as_ptr(), d_r_old.as_mut_ptr(), d_s.as_ptr(),
                                                                rot_rows as i32, width as i32, 1024, 0, 0, 0, 0), 0);
                }
                let h_old = had_bits(&d_h_old, n);
                let n_old = had_bits(&d_n_old, nr);
                let r_old = had_bits(&d_r_old, nr);
                let b_old = if with_bf16 { fnr_bits_u16(&d_b_old, n) } else { Vec::new() };

                let mut last: Vec<u8> = Vec::new();
                r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                    d_h_new.copy_from_host(&h0).expect("h2d h new");
                    let rc = unsafe {
                        laiath_esimd_hadamard_rotate(d_il.as_mut_ptr(), d_il_s.as_ptr(), 3, 17408, 1024, 0, 0, 0, 0)
                    };
                    assert_eq!(rc, 0, "[{name}] interleave rotate rc={rc}");
                    let rc = unsafe {
                        laiath_esimd_add_rms_norm_hadamard(
                            d_h_new.as_mut_ptr(),
                            if with_delta { d_d.as_ptr() } else { std::ptr::null() },
                            d_w.as_ptr(), d_n_new.as_mut_ptr(),
                            if with_bf16 { d_b_new.as_mut_ptr() } else { std::ptr::null_mut() },
                            d_r_new.as_mut_ptr(), d_s.as_ptr(), nrows as i32, rot_rows as i32, width as i32, eps)
                    };
                    assert_eq!(rc, 0, "[{name}] fused rc={rc}");
                    let mut v = had_bits(&d_h_new, n);
                    v.extend(had_bits(&d_n_new, nr));
                    v.extend(had_bits(&d_r_new, nr));
                    if with_bf16 { v.extend(fnr_bits_u16(&d_b_new, n)); }
                    last = v.clone();
                    v
                });
                let (h_new, rest) = last.split_at(n * 4);
                let (n_new, rest) = rest.split_at(nr * 4);
                let (r_new, b_new) = rest.split_at(nr * 4);
                fnr_first_diff(&name, "hidden", &h_old, h_new, 4, width);
                fnr_first_diff(&name, "normed", &n_old, n_new, 4, width);
                fnr_first_diff(&name, "rot", &r_old, r_new, 4, width);
                if with_bf16 {
                    fnr_first_diff(&name, "normed_bf16", &b_old, b_new, 2, width);
                } else {
                    assert!(fnr_bits_u16(&d_b_new, n).iter().zip([0xC1u8, 0x7F].iter().cycle()).all(|(a, b)| a == b),
                            "[{name}] null normed_bf16 must leave the bf16 buffer untouched");
                }
                assert!(had_bits(&d_d, n) == d_bits, "[{name}] fused modified delta");
                println!("  add_rms_norm_had {name}: PASS (== add+rms_norm+bf16+rotate_oop byte-for-byte; \
                          bit-exact across {R2R_RUNS} runs)");
            }
        }

        // Entry guards.
        let fused = |hp: *mut f32, np: *mut f32, rp: *mut f32, rows: i32, rr: i32, w: i32| unsafe {
            laiath_esimd_add_rms_norm_hadamard(hp, d_d.as_ptr(), d_w.as_ptr(), np, std::ptr::null_mut(), rp,
                                               d_s.as_ptr(), rows, rr, w, eps)
        };
        assert_eq!(fused(d_h_new.as_mut_ptr(), d_n_new.as_mut_ptr(), d_n_new.as_mut_ptr(), 1, 1, width as i32), -4,
                   "rot == normed must be rejected");
        assert_eq!(fused(d_h_new.as_mut_ptr(), d_n_new.as_mut_ptr(), unsafe { d_r_new.as_mut_ptr().add(1) }, 1, 1, width as i32), -4,
                   "misaligned rot must be rejected");
        assert_eq!(fused(d_h_new.as_mut_ptr(), d_n_new.as_mut_ptr(), d_r_new.as_mut_ptr(), 2, 1, width as i32), -4,
                   "rot_rows < nrows must be rejected");
        assert_eq!(fused(d_h_new.as_mut_ptr(), d_n_new.as_mut_ptr(), d_r_new.as_mut_ptr(), 1, 1, 1000), -4,
                   "width % 1024 != 0 must be rejected");
    }
    println!("*** PASS (laiath_esimd_add_rms_norm_hadamard R2R + bit-identity vs chain) ***");
}

// ---------------------------------------------------------------------------
// 12-10 S1 item C: bf16 X-stage fold. laiath_esimd_add_rms_norm_hadamard_stage /
// laiath_esimd_swiglu_hadamard_rotate_stage also write the bf16 copy of the rotated
// output (stage_x_bf16 layout, row-major [rows][width] u16), and
// laiath_esimd_gemm_ptq1_0_seed_x hands it to the next PTQ1_0 GEMM (flags bit0).
//
// (1) Bit-identity: every output of the _stage export == the non-stage export;
//     stage == host bf16 RNE of the rot bits. Outputs and stage NaN-poisoned once
//     and never reset (every element written); R2R_RUNS runs bit-exact.
// (2) Seed path (arena block + generation, as the engine does): GEMM _ex flags=1
//     after seed_x == GEMM flags=0 on the same X, bitwise; engagement: X (rot) is
//     overwritten on device after the seed and the reuse call still gives the
//     OLD-X result, i.e. the GEMM consumed the producer's stage.
// (3) Entry guards: null / misaligned stage, stage overlapping rot or dst: -4.
// Shapes: add_rms_norm W=5120 (nrows, rot_rows) 2509/2509, 2509/2560, 2560/2560,
// 301/320 (tail), consumer N=10240; swiglu W=17408 rows 2509 / 2560 / 301,
// consumer N=5120.
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn laiath_esimd_add_rms_norm_hadamard_stage(
        hidden: *mut f32, delta: *const f32, weight: *const f32, normed: *mut f32,
        normed_bf16: *mut u16, rot: *mut f32, stage: *mut u16, signs: *const f32, nrows: i32,
        rot_rows: i32, width: i32, eps: f32,
    ) -> i32;
    fn laiath_esimd_swiglu_hadamard_rotate_stage(
        gate: *const f32, up: *const f32, dst: *mut f32, stage: *mut u16, signs: *const f32,
        n_rows: i32, width: i32, block: i32,
    ) -> i32;
}

/// Host bf16 round-to-nearest-even of f32 bit patterns (finite inputs).
fn xst_host_bf16(f32_bytes: &[u8]) -> Vec<u8> {
    f32_bytes.chunks(4).flat_map(|c| {
        let b = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16;
        r.to_le_bytes()
    }).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_hadamard_stage_x_fold_bitexact() {
    use laiath_kernels::onednn;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let gemm_fused = !matches!(std::env::var("LAIATH_PTQ1_0_GEMM_FUSED").as_deref(), Ok("0") | Ok("off"));
    let rc = unsafe { onednn::laiath_pgq_scratch_reserve(256 << 20, 0) };
    assert_eq!(rc, 0, "laiath_pgq_scratch_reserve rc={rc}");
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };

    let il_n = 3 * 17408;
    let il_signs: Vec<f32> = (0..17408).map(|i| if (i * 7) % 3 == 0 { -1.0 } else { 1.0 }).collect();
    let d_il_s = gpu.alloc::<f32>(17408).expect("alloc il signs");
    d_il_s.copy_from_host(&il_signs).expect("h2d il signs");
    let d_il = gpu.alloc::<f32>(il_n).expect("alloc il x");
    d_il.copy_from_host(&had_r2r_fixture(il_n, 0xC57_0001, 0)).expect("h2d il x");
    let interleave = || {
        let rc = unsafe { laiath_esimd_hadamard_rotate(d_il.as_mut_ptr(), d_il_s.as_ptr(), 3, 17408, 1024, 0, 0, 0, 0) };
        assert_eq!(rc, 0, "interleave rotate rc={rc}");
    };

    // (2) seed path helper: `produce(stage_ptr)` writes X (= `d_x`, m x k) + its bf16
    // stage; the consumer GEMM (n x k weights) with flags=1 after seed_x must equal
    // flags=0, and must still give the OLD-X result after X is overwritten.
    let seed_check = |name: &str, produce: &dyn Fn(*mut u16) -> i32, d_x: &laiath_kernels::gpu::DeviceBuffer<f32>,
                      m: usize, k: usize, n: usize| {
        if !gemm_fused {
            println!("  [{name}] seed path SKIP: LAIATH_PTQ1_0_GEMM_FUSED=0");
            return;
        }
        assert_eq!(unsafe { onednn::laiath_esimd_gemm_ptq1_0_lgrf_shape(m as i32, n as i32, k as i32) }, 1,
                   "[{name}] consumer shape m={m} n={n} k={k} is not an LGRF stage shape");
        let w = ptq1_0_packed_fixture(n, k, 0xC57_E001 ^ ((n as u64) << 8) ^ k as u64);
        let d_w = gpu.alloc::<u8>(w.len()).expect("alloc w");
        d_w.copy_from_host(&w).expect("h2d w");
        let d_y = gpu.alloc::<f32>(m * n).expect("alloc y");
        let poison = vec![f32::NAN; m * n];
        let read = || -> Vec<u8> {
            let mut h = vec![0f32; m * n];
            d_y.copy_to_host(&mut h).expect("d2h y");
            if let Some(i) = h.iter().position(|v| !v.is_finite()) {
                panic!("[{name}] non-finite/unwritten GEMM output at ({}, {}): {}", i / n, i % n, h[i]);
            }
            to_bytes(&h)
        };
        let gemm = |flags: i32| {
            let rc = unsafe { onednn::laiath_esimd_gemm_ptq1_0_ex(d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(),
                                                                  m as i32, n as i32, k as i32, flags) };
            assert_eq!(rc, 0, "[{name}] gemm_ptq1_0_ex rc={rc} flags={flags}");
        };
        // Producer then GEMM without reuse: reference on X.
        assert_eq!(produce(std::ptr::null_mut()), 0, "[{name}] producer (no stage) failed");
        d_y.copy_from_host(&poison).expect("poison y");
        gemm(0);
        let refx = read();
        let mut xh = vec![0f32; m * k];
        d_x.copy_to_host(&mut xh).expect("d2h x");
        let other: Vec<f32> = xh.iter().map(|v| -0.5 * v + 0.125).collect();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let xb = unsafe { onednn::laiath_pgq_staging_scratch(m * k * 2 + 64) };
            assert!(!xb.is_null() && (xb as usize) % 64 == 0, "[{name}] arena block null/misaligned");
            let arena_gen = unsafe { onednn::laiath_pgq_staging_generation() };
            assert_eq!(produce(xb as *mut u16), 0, "[{name}] producer (stage) failed");
            unsafe { onednn::laiath_esimd_gemm_ptq1_0_seed_x(d_x.as_ptr(), m as i32, k as i32, xb, arena_gen) };
            gpu.sync();
            // Engagement: overwrite X; a reuse call must still see the producer's stage.
            d_x.copy_from_host(&other).expect("h2d other x");
            d_y.copy_from_host(&poison).expect("poison y");
            gemm(1);
            let got = read();
            assert_eq!(got, refx, "[{name}] seeded GEMM differs from the non-reuse GEMM (stage not consumed or wrong)");
            got
        });
        // A stale seed (arena touched after seed_x) must not be reused: re-stage from the NEW X.
        let xb = unsafe { onednn::laiath_pgq_staging_scratch(m * k * 2 + 64) };
        let arena_gen = unsafe { onednn::laiath_pgq_staging_generation() };
        assert_eq!(produce(xb as *mut u16), 0, "[{name}] producer (stage) failed");
        unsafe { onednn::laiath_esimd_gemm_ptq1_0_seed_x(d_x.as_ptr(), m as i32, k as i32, xb, arena_gen) };
        let _ = unsafe { onednn::laiath_pgq_staging_scratch(64) };
        gpu.sync();
        d_x.copy_from_host(&other).expect("h2d other x");
        d_y.copy_from_host(&poison).expect("poison y");
        gemm(1);
        assert_ne!(read(), refx, "[{name}] stale seed reused after an arena user");
        println!("  [{name}] seed path m={m} n={n} k={k}: PASS (flags=1 == flags=0 bitwise, engaged, stale rejected, \
                  bit-exact across {R2R_RUNS} runs)");
    };

    // ---- add_rms_norm_hadamard_stage (W = 5120, consumer qkv N = 10240) ----
    let width = 5120usize;
    let eps = 1e-6f32;
    let mut srng = Q4kR2rRng(0xC57_5160);
    let signs: Vec<f32> = (0..width).map(|_| if srng.byte() & 1 == 0 { 1.0 } else { -1.0 }).collect();
    let d_s = gpu.alloc::<f32>(width).expect("alloc signs");
    d_s.copy_from_host(&signs).expect("h2d signs");
    let wv: Vec<f32> = had_r2r_fixture(width, 0xC57_0EE1, 0).iter().map(|v| 1.0 + 0.25 * v).collect();
    let d_w = gpu.alloc::<f32>(width).expect("alloc weight");
    d_w.copy_from_host(&wv).expect("h2d weight");
    for &(nrows, rot_rows) in &[(2509usize, 2509usize), (2509, 2560), (2560, 2560), (301, 320)] {
        let name = format!("fnr_stage_m{nrows}_rot{rot_rows}");
        let n = nrows * width;
        let nr = rot_rows * width;
        let seed = 0xC57_0A11 ^ (nrows as u64) ^ ((rot_rows as u64) << 16);
        let h0 = had_r2r_fixture(n, seed, 0);
        let d0 = had_r2r_fixture(n, seed ^ 0xABCD_0000_0000, 0);
        let mut ninit = vec![f32::NAN; nr];
        ninit[n..].copy_from_slice(&had_r2r_fixture(nr - n, seed ^ 0x5555_0000_0000, 0));
        let d_d = gpu.alloc::<f32>(n).expect("alloc delta");
        d_d.copy_from_host(&d0).expect("h2d delta");
        drop(d0);
        let d_h = gpu.alloc::<f32>(n).expect("alloc h");
        let d_n = gpu.alloc::<f32>(nr).expect("alloc normed");
        let d_b = gpu.alloc::<u16>(n).expect("alloc bf16");
        let d_r = gpu.alloc::<f32>(nr).expect("alloc rot");
        let d_st = gpu.alloc::<u16>(nr).expect("alloc stage");
        // Reference: non-stage export.
        d_h.copy_from_host(&h0).expect("h2d h");
        d_n.copy_from_host(&ninit).expect("h2d n");
        let rc = unsafe {
            laiath_esimd_add_rms_norm_hadamard(d_h.as_mut_ptr(), d_d.as_ptr(), d_w.as_ptr(), d_n.as_mut_ptr(),
                                               d_b.as_mut_ptr(), d_r.as_mut_ptr(), d_s.as_ptr(), nrows as i32,
                                               rot_rows as i32, width as i32, eps)
        };
        assert_eq!(rc, 0, "[{name}] non-stage rc={rc}");
        let (h_ref, n_ref, b_ref, r_ref) = (had_bits(&d_h, n), had_bits(&d_n, nr), fnr_bits_u16(&d_b, n), had_bits(&d_r, nr));
        // Poison once.
        d_n.copy_from_host(&ninit).expect("poison n");
        d_b.copy_from_host(&vec![0x7FC1u16; n]).expect("poison b");
        d_r.copy_from_host(&vec![f32::NAN; nr]).expect("poison r");
        d_st.copy_from_host(&vec![0x7FC1u16; nr]).expect("poison stage");
        let run = |stage: *mut u16| -> i32 {
            d_h.copy_from_host(&h0).expect("h2d h");
            unsafe {
                laiath_esimd_add_rms_norm_hadamard_stage(d_h.as_mut_ptr(), d_d.as_ptr(), d_w.as_ptr(), d_n.as_mut_ptr(),
                                                         d_b.as_mut_ptr(), d_r.as_mut_ptr(), stage, d_s.as_ptr(),
                                                         nrows as i32, rot_rows as i32, width as i32, eps)
            }
        };
        let mut last: Vec<u8> = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            interleave();
            assert_eq!(run(d_st.as_mut_ptr()), 0, "[{name}] stage rc");
            let mut v = had_bits(&d_h, n);
            v.extend(had_bits(&d_n, nr));
            v.extend(fnr_bits_u16(&d_b, n));
            v.extend(had_bits(&d_r, nr));
            v.extend(fnr_bits_u16(&d_st, nr));
            last = v.clone();
            v
        });
        let (h_new, rest) = last.split_at(n * 4);
        let (n_new, rest) = rest.split_at(nr * 4);
        let (b_new, rest) = rest.split_at(n * 2);
        let (r_new, st_new) = rest.split_at(nr * 4);
        fnr_first_diff(&name, "hidden", &h_ref, h_new, 4, width);
        fnr_first_diff(&name, "normed", &n_ref, n_new, 4, width);
        fnr_first_diff(&name, "normed_bf16", &b_ref, b_new, 2, width);
        fnr_first_diff(&name, "rot", &r_ref, r_new, 4, width);
        fnr_first_diff(&name, "stage (vs host bf16 RNE of rot)", &xst_host_bf16(&r_ref), st_new, 2, width);
        println!("  {name}: PASS (outputs == non-stage export, stage == bf16(rot), bit-exact across {R2R_RUNS} runs)");

        // (3) guards.
        assert_eq!(run(std::ptr::null_mut()), -4, "[{name}] null stage must be rejected");
        assert_eq!(run(unsafe { d_st.as_mut_ptr().add(1) }), -4, "[{name}] misaligned stage must be rejected");
        assert_eq!(run(d_r.as_mut_ptr() as *mut u16), -4, "[{name}] stage overlapping rot must be rejected");

        // (2) seed path: X = rot (rot_rows x 5120), consumer N = 10240.
        seed_check(&name, &|st: *mut u16| -> i32 {
            d_h.copy_from_host(&h0).expect("h2d h");
            unsafe {
                if st.is_null() {
                    laiath_esimd_add_rms_norm_hadamard(d_h.as_mut_ptr(), d_d.as_ptr(), d_w.as_ptr(), d_n.as_mut_ptr(),
                                                       d_b.as_mut_ptr(), d_r.as_mut_ptr(), d_s.as_ptr(), nrows as i32,
                                                       rot_rows as i32, width as i32, eps)
                } else {
                    laiath_esimd_add_rms_norm_hadamard_stage(d_h.as_mut_ptr(), d_d.as_ptr(), d_w.as_ptr(), d_n.as_mut_ptr(),
                                                             d_b.as_mut_ptr(), d_r.as_mut_ptr(), st, d_s.as_ptr(),
                                                             nrows as i32, rot_rows as i32, width as i32, eps)
                }
            }
        }, &d_r, rot_rows, width, 10240);
    }

    // ---- swiglu_hadamard_rotate_stage (W = 17408, consumer down N = 5120) ----
    let width = 17408usize;
    let mut srng = Q4kR2rRng(0xC57_5161);
    let signs: Vec<f32> = (0..width).map(|_| if srng.byte() & 1 == 0 { 1.0 } else { -1.0 }).collect();
    let d_s = gpu.alloc::<f32>(width).expect("alloc signs");
    d_s.copy_from_host(&signs).expect("h2d signs");
    for &rows in &[2509usize, 2560, 301] {
        let name = format!("swiglu_stage_m{rows}");
        let n = rows * width;
        let seed = 0xC57_0B11 ^ (rows as u64);
        let d_g = gpu.alloc::<f32>(n).expect("alloc gate");
        let d_u = gpu.alloc::<f32>(n).expect("alloc up");
        d_g.copy_from_host(&had_r2r_fixture(n, seed, 0)).expect("h2d gate");
        d_u.copy_from_host(&had_r2r_fixture(n, seed ^ 0xABCD_0000_0000, 0)).expect("h2d up");
        let d_dst = gpu.alloc::<f32>(n).expect("alloc dst");
        let d_st = gpu.alloc::<u16>(n).expect("alloc stage");
        let rc = unsafe {
            laiath_esimd_swiglu_hadamard_rotate(d_g.as_ptr(), d_u.as_ptr(), d_dst.as_mut_ptr(), d_s.as_ptr(),
                                                rows as i32, width as i32, 1024)
        };
        assert_eq!(rc, 0, "[{name}] non-stage rc={rc}");
        let dst_ref = had_bits(&d_dst, n);
        d_dst.copy_from_host(&vec![f32::NAN; n]).expect("poison dst");
        d_st.copy_from_host(&vec![0x7FC1u16; n]).expect("poison stage");
        let run = |stage: *mut u16| -> i32 {
            unsafe {
                laiath_esimd_swiglu_hadamard_rotate_stage(d_g.as_ptr(), d_u.as_ptr(), d_dst.as_mut_ptr(), stage,
                                                          d_s.as_ptr(), rows as i32, width as i32, 1024)
            }
        };
        let mut last: Vec<u8> = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            interleave();
            assert_eq!(run(d_st.as_mut_ptr()), 0, "[{name}] stage rc");
            let mut v = had_bits(&d_dst, n);
            v.extend(fnr_bits_u16(&d_st, n));
            last = v.clone();
            v
        });
        let (dst_new, st_new) = last.split_at(n * 4);
        fnr_first_diff(&name, "dst", &dst_ref, dst_new, 4, width);
        fnr_first_diff(&name, "stage (vs host bf16 RNE of dst)", &xst_host_bf16(&dst_ref), st_new, 2, width);
        println!("  {name}: PASS (dst == non-stage export, stage == bf16(dst), bit-exact across {R2R_RUNS} runs)");

        assert_eq!(run(std::ptr::null_mut()), -4, "[{name}] null stage must be rejected");
        assert_eq!(run(unsafe { d_st.as_mut_ptr().add(1) }), -4, "[{name}] misaligned stage must be rejected");
        assert_eq!(run(d_dst.as_mut_ptr() as *mut u16), -4, "[{name}] stage overlapping dst must be rejected");
        assert_eq!(run(d_g.as_ptr() as *mut u16), -4, "[{name}] stage overlapping gate must be rejected");

        seed_check(&name, &|st: *mut u16| -> i32 {
            unsafe {
                if st.is_null() {
                    laiath_esimd_swiglu_hadamard_rotate(d_g.as_ptr(), d_u.as_ptr(), d_dst.as_mut_ptr(), d_s.as_ptr(),
                                                        rows as i32, width as i32, 1024)
                } else {
                    laiath_esimd_swiglu_hadamard_rotate_stage(d_g.as_ptr(), d_u.as_ptr(), d_dst.as_mut_ptr(), st,
                                                              d_s.as_ptr(), rows as i32, width as i32, 1024)
                }
            }
        }, &d_dst, rows, width, 5120);
    }
    println!("*** PASS (hadamard producers: bf16 X-stage fold, seed path) ***");
}

// ---------------------------------------------------------------------------
// 12-10 S1 item D: output-side folds into the K3 rotate (+ bf16 X stage).
//   D2 laiath_esimd_fa_gate_hadamard_stage == bf16_to_f32_copy -> esimd_sigmoid ->
//      esimd_mul -> hadamard_rotate_oop (FA o_proj input, width 6144, no perm).
//   D1 laiath_esimd_gdn_norm_swiglu_hadamard_stage == rms_norm_swiglu_f32_gdn ->
//      hadamard_rotate_oop perm (128, 16, 3) (GDN ssm_out input, width 6144).
// Per shape (m = 2509, 2560, 301): rot bitwise == chain (max |delta| printed first),
// stage == host bf16 RNE of rot, NaN-poisoned tail rows untouched, bit-exact across
// R2R_RUNS runs, entry guards -4, and the item-C seed path on the o_proj / ssm_out
// consumer (N 5120, K 6144).
// ---------------------------------------------------------------------------
unsafe extern "C" {
    fn laiath_esimd_fa_gate_hadamard_stage(
        o_bf16: *const u16, gate: *const f32, rot: *mut f32, stage: *mut u16, signs: *const f32,
        n_rows: i32, width: i32,
    ) -> i32;
    fn laiath_esimd_gdn_norm_swiglu_hadamard_stage(
        x: *const f32, weight: *const f32, gate: *const f32, rot: *mut f32, stage: *mut u16,
        signs: *const f32, n_rows: i32, width: i32, perm_hd: i32, perm_nk: i32, perm_rep: i32,
        eps: f32,
    ) -> i32;
}

/// Max |a - b| over two f32 byte images and the number of differing elements.
fn fold_max_delta(a: &[u8], b: &[u8]) -> (f32, usize) {
    let mut md = 0f32;
    let mut nd = 0usize;
    for (x, y) in a.chunks(4).zip(b.chunks(4)) {
        if x != y {
            nd += 1;
            let fx = f32::from_le_bytes([x[0], x[1], x[2], x[3]]);
            let fy = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
            let d = (fx - fy).abs();
            if d > md || d.is_nan() { md = d; }
        }
    }
    (md, nd)
}

/// Item-C seed path on a producer whose output `d_x` (m x k) feeds a ptq1_0 GEMM (n x k):
/// flags=1 after seed_x == flags=0, the stage is consumed (X overwritten after seeding),
/// and a stale seed (arena touched after seed_x) is rejected.
fn fold_seed_check(gpu: &GpuDevice, name: &str, produce: &dyn Fn(*mut u16) -> i32,
                   d_x: &laiath_kernels::gpu::DeviceBuffer<f32>, m: usize, k: usize, n: usize) {
    use laiath_kernels::onednn;
    if matches!(std::env::var("LAIATH_PTQ1_0_GEMM_FUSED").as_deref(), Ok("0") | Ok("off")) {
        println!("  [{name}] seed path SKIP: LAIATH_PTQ1_0_GEMM_FUSED=0");
        return;
    }
    assert_eq!(unsafe { onednn::laiath_esimd_gemm_ptq1_0_lgrf_shape(m as i32, n as i32, k as i32) }, 1,
               "[{name}] consumer shape m={m} n={n} k={k} is not an LGRF stage shape");
    let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
    let w = ptq1_0_packed_fixture(n, k, 0xC57_D001 ^ ((n as u64) << 8) ^ k as u64);
    let d_w = gpu.alloc::<u8>(w.len()).expect("alloc w");
    d_w.copy_from_host(&w).expect("h2d w");
    let d_y = gpu.alloc::<f32>(m * n).expect("alloc y");
    let poison = vec![f32::NAN; m * n];
    let read = || -> Vec<u8> {
        let mut h = vec![0f32; m * n];
        d_y.copy_to_host(&mut h).expect("d2h y");
        if let Some(i) = h.iter().position(|v| !v.is_finite()) {
            panic!("[{name}] non-finite/unwritten GEMM output at ({}, {}): {}", i / n, i % n, h[i]);
        }
        to_bytes(&h)
    };
    let gemm = |flags: i32| {
        let rc = unsafe { onednn::laiath_esimd_gemm_ptq1_0_ex(d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(),
                                                              m as i32, n as i32, k as i32, flags) };
        assert_eq!(rc, 0, "[{name}] gemm_ptq1_0_ex rc={rc} flags={flags}");
    };
    assert_eq!(produce(std::ptr::null_mut()), 0, "[{name}] producer (no stage) failed");
    d_y.copy_from_host(&poison).expect("poison y");
    gemm(0);
    let refx = read();
    let mut xh = vec![0f32; m * k];
    d_x.copy_to_host(&mut xh).expect("d2h x");
    let other: Vec<f32> = xh.iter().map(|v| -0.5 * v + 0.125).collect();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let xb = unsafe { onednn::laiath_pgq_staging_scratch(m * k * 2 + 64) };
        assert!(!xb.is_null() && (xb as usize) % 64 == 0, "[{name}] arena block null/misaligned");
        let arena_gen = unsafe { onednn::laiath_pgq_staging_generation() };
        assert_eq!(produce(xb as *mut u16), 0, "[{name}] producer (stage) failed");
        unsafe { onednn::laiath_esimd_gemm_ptq1_0_seed_x(d_x.as_ptr(), m as i32, k as i32, xb, arena_gen) };
        gpu.sync();
        d_x.copy_from_host(&other).expect("h2d other x");
        d_y.copy_from_host(&poison).expect("poison y");
        gemm(1);
        let got = read();
        assert_eq!(got, refx, "[{name}] seeded GEMM differs from the non-reuse GEMM (stage not consumed or wrong)");
        got
    });
    let xb = unsafe { onednn::laiath_pgq_staging_scratch(m * k * 2 + 64) };
    let arena_gen = unsafe { onednn::laiath_pgq_staging_generation() };
    assert_eq!(produce(xb as *mut u16), 0, "[{name}] producer (stage) failed");
    unsafe { onednn::laiath_esimd_gemm_ptq1_0_seed_x(d_x.as_ptr(), m as i32, k as i32, xb, arena_gen) };
    let _ = unsafe { onednn::laiath_pgq_staging_scratch(64) };
    gpu.sync();
    d_x.copy_from_host(&other).expect("h2d other x");
    d_y.copy_from_host(&poison).expect("poison y");
    gemm(1);
    assert_ne!(read(), refx, "[{name}] stale seed reused after an arena user");
    println!("  [{name}] seed path m={m} n={n} k={k}: PASS (flags=1 == flags=0 bitwise, engaged, stale rejected)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_esimd_output_side_hadamard_folds_bitexact_vs_chain() {
    use laiath_kernels::onednn;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let rc = unsafe { onednn::laiath_pgq_scratch_reserve(256 << 20, 0) };
    assert_eq!(rc, 0, "laiath_pgq_scratch_reserve rc={rc}");
    const TAIL: usize = 3; // NaN-poisoned rows past n_rows that must stay untouched
    let width = 6144usize;
    let mut srng = Q4kR2rRng(0xC57_D160);
    let signs: Vec<f32> = (0..width).map(|_| if srng.byte() & 1 == 0 { 1.0 } else { -1.0 }).collect();
    let d_s = gpu.alloc::<f32>(width).expect("alloc signs");
    d_s.copy_from_host(&signs).expect("h2d signs");
    let check_tail = |name: &str, rot: &[u8], st: &[u8], n: usize| {
        assert!(rot[n * 4..].chunks(4).all(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == f32::NAN.to_bits()),
                "[{name}] rot tail rows past n_rows were written");
        assert!(st[n * 2..].chunks(2).all(|c| u16::from_le_bytes([c[0], c[1]]) == 0x7FC1),
                "[{name}] stage tail rows past n_rows were written");
    };

    for &rows in &[2509usize, 2560, 301] {
        let n = rows * width;
        let nt = (rows + TAIL) * width;
        let seed = 0xC57_D2A0 ^ (rows as u64);

        // ---------------- D2: FA gate fold ----------------
        {
            let name = format!("fa_gate_had_m{rows}");
            let of = had_r2r_fixture(n, seed, 1);
            let ob: Vec<u16> = of.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            let gate = had_r2r_fixture(n, seed ^ 0xABCD_0000_0000, 0).iter().map(|v| 4.0 * v).collect::<Vec<f32>>();
            let d_o = gpu.alloc::<u16>(n).expect("alloc o");
            d_o.copy_from_host(&ob).expect("h2d o");
            let d_g = gpu.alloc::<f32>(n).expect("alloc gate");
            d_g.copy_from_host(&gate).expect("h2d gate");
            // Chain: fa_out = f32(o); gs = sigmoid(gate); fa_out = gs * fa_out; rot = rotate(fa_out).
            let d_fo = gpu.alloc::<f32>(n).expect("alloc fa_out");
            let d_gs = gpu.alloc::<f32>(n).expect("alloc gs");
            let d_rc = gpu.alloc::<f32>(n).expect("alloc rot chain");
            unsafe {
                assert_eq!(elementwise::laiath_bf16_to_f32_copy(d_o.as_ptr(), d_fo.as_mut_ptr(), n as i32), 0);
                assert_eq!(elementwise::laiath_esimd_sigmoid(d_g.as_ptr(), d_gs.as_mut_ptr(), n as i32), 0);
                assert_eq!(elementwise::laiath_esimd_mul(d_gs.as_ptr(), d_fo.as_ptr(), d_fo.as_mut_ptr(), n as i32), 0);
                assert_eq!(laiath_esimd_hadamard_rotate_oop(d_fo.as_ptr(), d_rc.as_mut_ptr(), d_s.as_ptr(), rows as i32,
                                                            width as i32, 1024, 0, 0, 0, 0), 0);
            }
            gpu.sync();
            let r_ref = had_bits(&d_rc, n);
            drop((d_fo, d_gs, d_rc));
            let d_r = gpu.alloc::<f32>(nt).expect("alloc rot");
            let d_st = gpu.alloc::<u16>(nt).expect("alloc stage");
            d_r.copy_from_host(&vec![f32::NAN; nt]).expect("poison rot");
            d_st.copy_from_host(&vec![0x7FC1u16; nt]).expect("poison stage");
            let run = |rot: *mut f32, st: *mut u16| -> i32 {
                unsafe { laiath_esimd_fa_gate_hadamard_stage(d_o.as_ptr(), d_g.as_ptr(), rot, st, d_s.as_ptr(),
                                                             rows as i32, width as i32) }
            };
            let mut last: Vec<u8> = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                assert_eq!(run(d_r.as_mut_ptr(), d_st.as_mut_ptr()), 0, "[{name}] stage rc");
                gpu.sync();
                let mut v = had_bits(&d_r, nt);
                v.extend(fnr_bits_u16(&d_st, nt));
                last = v.clone();
                v
            });
            let (r_new, st_new) = last.split_at(nt * 4);
            let (md, nd) = fold_max_delta(&r_ref, &r_new[..n * 4]);
            println!("  {name}: rot vs chain max|delta| = {md:e}, {nd} of {n} elements differ");
            fnr_first_diff(&name, "rot", &r_ref, &r_new[..n * 4], 4, width);
            fnr_first_diff(&name, "stage (vs host bf16 RNE of rot)", &xst_host_bf16(&r_ref), &st_new[..n * 2], 2, width);
            check_tail(&name, r_new, st_new, n);
            // No-stage variant writes the same rot.
            d_r.copy_from_host(&vec![f32::NAN; nt]).expect("poison rot");
            assert_eq!(run(d_r.as_mut_ptr(), std::ptr::null_mut()), 0, "[{name}] no-stage rc");
            fnr_first_diff(&name, "rot (no stage)", &r_ref, &had_bits(&d_r, nt)[..n * 4], 4, width);
            println!("  {name}: PASS (rot == chain bitwise, stage == bf16(rot), NaN tail untouched, \
                      bit-exact across {R2R_RUNS} runs)");
            // Guards.
            assert_eq!(run(unsafe { d_r.as_mut_ptr().add(1) }, d_st.as_mut_ptr()), -4, "[{name}] misaligned rot");
            assert_eq!(run(d_r.as_mut_ptr(), unsafe { d_st.as_mut_ptr().add(1) }), -4, "[{name}] misaligned stage");
            assert_eq!(run(d_r.as_mut_ptr(), d_r.as_mut_ptr() as *mut u16), -4, "[{name}] stage overlapping rot");
            assert_eq!(run(d_g.as_ptr() as *mut f32, d_st.as_mut_ptr()), -4, "[{name}] rot overlapping gate");
            assert_eq!(unsafe { laiath_esimd_fa_gate_hadamard_stage(d_o.as_ptr(), d_g.as_ptr(), d_r.as_mut_ptr(),
                                                                    d_st.as_mut_ptr(), d_s.as_ptr(), rows as i32, 6000) },
                       -4, "[{name}] width % 1024 != 0");
            // Seed path: X = rot (rows x 6144) -> o_proj (N 5120).
            fold_seed_check(&gpu, &name, &|st: *mut u16| run(d_r.as_mut_ptr(), st), &d_r, rows, width, 5120);
        }

        // ---------------- D1: GDN norm+swiglu fold ----------------
        {
            let name = format!("gdn_norm_had_m{rows}");
            let (hd, nk, rep) = (128usize, 16usize, 3usize);
            let eps = 1e-6f32;
            let x = had_r2r_fixture(n, seed ^ 0x1111_0000_0000, 1);
            let gate: Vec<f32> = had_r2r_fixture(n, seed ^ 0x2222_0000_0000, 0).iter().map(|v| 4.0 * v).collect();
            let wv: Vec<f32> = had_r2r_fixture(hd, 0xC57_D0EE, 0).iter().map(|v| 1.0 + 0.25 * v).collect();
            let d_x = gpu.alloc::<f32>(n).expect("alloc x");
            d_x.copy_from_host(&x).expect("h2d x");
            let d_g = gpu.alloc::<f32>(n).expect("alloc gate");
            d_g.copy_from_host(&gate).expect("h2d gate");
            let d_w = gpu.alloc::<f32>(hd).expect("alloc w");
            d_w.copy_from_host(&wv).expect("h2d w");
            let d_t = gpu.alloc::<f32>(n).expect("alloc gdn_out");
            let d_rc = gpu.alloc::<f32>(n).expect("alloc rot chain");
            unsafe {
                assert_eq!(elementwise::laiath_rms_norm_swiglu_f32_gdn(d_x.as_ptr(), d_w.as_ptr(), d_g.as_ptr(),
                                                                       d_t.as_mut_ptr(), (n / hd) as i32, hd as i32, eps), 0);
                assert_eq!(laiath_esimd_hadamard_rotate_oop(d_t.as_ptr(), d_rc.as_mut_ptr(), d_s.as_ptr(), rows as i32,
                                                            width as i32, 1024, 0, hd as i32, nk as i32, rep as i32), 0);
            }
            gpu.sync();
            let r_ref = had_bits(&d_rc, n);
            drop((d_t, d_rc));
            let d_r = gpu.alloc::<f32>(nt).expect("alloc rot");
            let d_st = gpu.alloc::<u16>(nt).expect("alloc stage");
            d_r.copy_from_host(&vec![f32::NAN; nt]).expect("poison rot");
            d_st.copy_from_host(&vec![0x7FC1u16; nt]).expect("poison stage");
            let runp = |rot: *mut f32, st: *mut u16, phd: i32, pnk: i32, prep: i32| -> i32 {
                unsafe { laiath_esimd_gdn_norm_swiglu_hadamard_stage(d_x.as_ptr(), d_w.as_ptr(), d_g.as_ptr(), rot, st,
                                                                     d_s.as_ptr(), rows as i32, width as i32,
                                                                     phd, pnk, prep, eps) }
            };
            let run = |rot: *mut f32, st: *mut u16| runp(rot, st, hd as i32, nk as i32, rep as i32);
            let mut last: Vec<u8> = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                assert_eq!(run(d_r.as_mut_ptr(), d_st.as_mut_ptr()), 0, "[{name}] stage rc");
                gpu.sync();
                let mut v = had_bits(&d_r, nt);
                v.extend(fnr_bits_u16(&d_st, nt));
                last = v.clone();
                v
            });
            let (r_new, st_new) = last.split_at(nt * 4);
            let (md, nd) = fold_max_delta(&r_ref, &r_new[..n * 4]);
            println!("  {name}: rot vs chain max|delta| = {md:e}, {nd} of {n} elements differ");
            fnr_first_diff(&name, "rot", &r_ref, &r_new[..n * 4], 4, width);
            fnr_first_diff(&name, "stage (vs host bf16 RNE of rot)", &xst_host_bf16(&r_ref), &st_new[..n * 2], 2, width);
            check_tail(&name, r_new, st_new, n);
            d_r.copy_from_host(&vec![f32::NAN; nt]).expect("poison rot");
            assert_eq!(run(d_r.as_mut_ptr(), std::ptr::null_mut()), 0, "[{name}] no-stage rc");
            fnr_first_diff(&name, "rot (no stage)", &r_ref, &had_bits(&d_r, nt)[..n * 4], 4, width);
            println!("  {name}: PASS (rot == chain bitwise, stage == bf16(rot), NaN tail untouched, \
                      bit-exact across {R2R_RUNS} runs)");
            assert_eq!(run(unsafe { d_r.as_mut_ptr().add(1) }, d_st.as_mut_ptr()), -4, "[{name}] misaligned rot");
            assert_eq!(run(d_r.as_mut_ptr(), unsafe { d_st.as_mut_ptr().add(1) }), -4, "[{name}] misaligned stage");
            assert_eq!(run(d_r.as_mut_ptr(), d_r.as_mut_ptr() as *mut u16), -4, "[{name}] stage overlapping rot");
            assert_eq!(run(d_x.as_ptr() as *mut f32, d_st.as_mut_ptr()), -4, "[{name}] rot overlapping x");
            assert_eq!(runp(d_r.as_mut_ptr(), d_st.as_mut_ptr(), 64, 32, 3), -4, "[{name}] perm_hd != 128");
            assert_eq!(runp(d_r.as_mut_ptr(), d_st.as_mut_ptr(), 128, 16, 2), -4, "[{name}] hd*nk*rep != width");
            fold_seed_check(&gpu, &name, &|st: *mut u16| run(d_r.as_mut_ptr(), st), &d_r, rows, width, 5120);
        }
    }
    println!("*** PASS (output-side folds D2 fa_gate / D1 gdn_norm_swiglu into K3 rotate + stage) ***");
}

// ---------------------------------------------------------------------------
// WP-S1qK3 (C-GDNV): laiath_esimd_gated_delta_net_verify_f32.
//
// Bonsai 27B GDN shape: n_v_heads=48 (q/k already expanded to 48 heads),
// n_qk_heads=16 (unused by the kernel), s_k=s_v=128, scale=1/sqrt(128).
// Oracle: n_tokens=1 calls of the unchanged `laiath_esimd_gated_delta_net`
// in sequence; dst[t] and the state after each call must be bit-identical
// to the verify kernel's dst[t] and state_per_tok[t]. Outputs and snapshot
// buffers are poisoned with NaN so a missing store is detected.
// ---------------------------------------------------------------------------

const GDNV_NV: usize = 48;
const GDNV_NQK: usize = 16;
const GDNV_D: usize = 128;

struct GdnvInputs { q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, g: Vec<f32>, beta: Vec<f32>, st0: Vec<f32> }

fn gdnv_inputs(n: usize, seed: u64) -> GdnvInputs {
    let mut rng = Q4kR2rRng(0x6D4E_5600 ^ seed);
    let row = n * GDNV_NV * GDNV_D;
    GdnvInputs {
        q: (0..row).map(|_| 2.0 * rng.unit() - 1.0).collect(),
        k: (0..row).map(|_| 2.0 * rng.unit() - 1.0).collect(),
        v: (0..row).map(|_| 4.0 * rng.unit() - 2.0).collect(),
        // log-gate g <= 0 (decay in (0,1]), beta = sigmoid output in (0,1).
        g: (0..n * GDNV_NV).map(|_| -2.0 * rng.unit()).collect(),
        beta: (0..n * GDNV_NV).map(|_| 0.05 + 0.9 * rng.unit()).collect(),
        st0: (0..GDNV_NV * GDNV_D * GDNV_D).map(|_| 0.2 * rng.unit() - 0.1).collect(),
    }
}

fn gdnv_bits(d: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize) -> Vec<u32> {
    let mut h = vec![0f32; n];
    d.copy_to_host(&mut h).expect("d2h");
    h.iter().map(|x| x.to_bits()).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_verify_f32_matches_step_loop() {
    use laiath_kernels::gated_delta_net as gdn;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (nv, d) = (GDNV_NV, GDNV_D);
    let tok = nv * d;            // one token of q/k/v/dst
    let st = nv * d * d;         // one full state
    let scale = 1.0f32 / (d as f32).sqrt();

    // Entry guards (no launch).
    {
        let b = gpu.alloc::<f32>(st).expect("alloc guard");
        let rc = unsafe { gdn::laiath_esimd_gated_delta_net_verify_f32(b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(),
            b.as_mut_ptr(), b.as_mut_ptr(), b.as_mut_ptr(), 1, nv as i32, GDNV_NQK as i32, 64, 128, scale) };
        assert_eq!(rc, -1, "s_k=64 must be rejected");
        let rc = unsafe { gdn::laiath_esimd_gated_delta_net_verify_f32(b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(),
            b.as_mut_ptr(), std::ptr::null_mut(), b.as_mut_ptr(), 1, nv as i32, GDNV_NQK as i32, 128, 128, scale) };
        assert_eq!(rc, -1, "null state_per_tok must be rejected");
    }

    for n in 1..=8usize {
        let inp = gdnv_inputs(n, n as u64);
        let d_q = gpu.alloc::<f32>(n * tok).expect("alloc q");
        let d_k = gpu.alloc::<f32>(n * tok).expect("alloc k");
        let d_v = gpu.alloc::<f32>(n * tok).expect("alloc v");
        let d_g = gpu.alloc::<f32>(n * nv).expect("alloc g");
        let d_b = gpu.alloc::<f32>(n * nv).expect("alloc beta");
        d_q.copy_from_host(&inp.q).expect("h2d q");
        d_k.copy_from_host(&inp.k).expect("h2d k");
        d_v.copy_from_host(&inp.v).expect("h2d v");
        d_g.copy_from_host(&inp.g).expect("h2d g");
        d_b.copy_from_host(&inp.beta).expect("h2d beta");

        // Oracle: n_tokens=1 loop of the unchanged entry.
        let d_st_ref = gpu.alloc::<f32>(st).expect("alloc st ref");
        d_st_ref.copy_from_host(&inp.st0).expect("h2d st ref");
        let d_dst_ref = gpu.alloc::<f32>(n * tok).expect("alloc dst ref");
        d_dst_ref.copy_from_host(&vec![f32::NAN; n * tok]).expect("poison dst ref");
        let mut snap_ref: Vec<Vec<u32>> = Vec::with_capacity(n);
        for t in 0..n {
            let rc = unsafe { gdn::laiath_esimd_gated_delta_net(
                d_q.as_ptr().add(t * tok), d_k.as_ptr().add(t * tok), d_v.as_ptr().add(t * tok),
                d_g.as_ptr().add(t * nv), d_b.as_ptr().add(t * nv),
                d_st_ref.as_mut_ptr(), d_dst_ref.as_mut_ptr().add(t * tok),
                1, nv as i32, GDNV_NQK as i32, d as i32, d as i32, scale) };
            assert_eq!(rc, 0, "[n={n} t={t}] step rc={rc}");
            gpu.sync();
            snap_ref.push(gdnv_bits(&d_st_ref, st));
        }
        let dst_ref = gdnv_bits(&d_dst_ref, n * tok);
        assert!(dst_ref.iter().all(|&b| f32::from_bits(b).is_finite()), "[n={n}] oracle dst non-finite");

        // Verify kernel: one launch.
        let d_st = gpu.alloc::<f32>(st).expect("alloc st");
        d_st.copy_from_host(&inp.st0).expect("h2d st");
        let d_snap = gpu.alloc::<f32>(n * st).expect("alloc snap");
        d_snap.copy_from_host(&vec![f32::NAN; n * st]).expect("poison snap");
        let d_dst = gpu.alloc::<f32>(n * tok).expect("alloc dst");
        d_dst.copy_from_host(&vec![f32::NAN; n * tok]).expect("poison dst");
        let rc = unsafe { gdn::laiath_esimd_gated_delta_net_verify_f32(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_b.as_ptr(),
            d_st.as_mut_ptr(), d_snap.as_mut_ptr(), d_dst.as_mut_ptr(),
            n as i32, nv as i32, GDNV_NQK as i32, d as i32, d as i32, scale) };
        assert_eq!(rc, 0, "[n={n}] verify rc={rc}");
        gpu.sync();
        let dst = gdnv_bits(&d_dst, n * tok);
        let snap = gdnv_bits(&d_snap, n * st);
        let fin = gdnv_bits(&d_st, st);

        if let Some(i) = dst.iter().zip(&dst_ref).position(|(a, b)| a != b) {
            panic!("[n={n}] dst differs at token {} head {} v {}: {} vs {}", i / tok, (i % tok) / d, i % d,
                   f32::from_bits(dst[i]), f32::from_bits(dst_ref[i]));
        }
        for t in 0..n {
            let s = &snap[t * st..(t + 1) * st];
            if let Some(i) = s.iter().zip(&snap_ref[t]).position(|(a, b)| a != b) {
                panic!("[n={n}] state_per_tok[{t}] differs at head {} row {} col {}: {} vs {}", i / (d * d), (i / d) % d, i % d,
                       f32::from_bits(s[i]), f32::from_bits(snap_ref[t][i]));
            }
        }
        assert!(fin == snap_ref[n - 1], "[n={n}] final state != oracle final state");
        assert!(fin[..] == snap[(n - 1) * st..], "[n={n}] final state != state_per_tok[n-1]");
        println!("GDNV n={n} bitwise=1");
    }
    println!("*** PASS (laiath_esimd_gated_delta_net_verify_f32 == n_tokens=1 step loop, n=1..=8) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_verify_f32_r2r() {
    use laiath_kernels::gated_delta_net as gdn;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (nv, d) = (GDNV_NV, GDNV_D);
    let tok = nv * d;
    let st = nv * d * d;
    let scale = 1.0f32 / (d as f32).sqrt();

    // Interleave: an unrelated plain GDN launch on its own buffers.
    let il = gdnv_inputs(2, 0xABCD);
    let d_il_q = gpu.alloc::<f32>(2 * tok).expect("alloc il q");
    d_il_q.copy_from_host(&il.q).expect("h2d il q");
    let d_il_g = gpu.alloc::<f32>(2 * nv).expect("alloc il g");
    d_il_g.copy_from_host(&il.g).expect("h2d il g");
    let d_il_b = gpu.alloc::<f32>(2 * nv).expect("alloc il b");
    d_il_b.copy_from_host(&il.beta).expect("h2d il b");
    let d_il_st = gpu.alloc::<f32>(st).expect("alloc il st");
    d_il_st.copy_from_host(&il.st0).expect("h2d il st");
    let d_il_dst = gpu.alloc::<f32>(2 * tok).expect("alloc il dst");

    for &n in &[3usize, 8] {
        let inp = gdnv_inputs(n, 0x5200 + n as u64);
        let d_q = gpu.alloc::<f32>(n * tok).expect("alloc q");
        let d_k = gpu.alloc::<f32>(n * tok).expect("alloc k");
        let d_v = gpu.alloc::<f32>(n * tok).expect("alloc v");
        let d_g = gpu.alloc::<f32>(n * nv).expect("alloc g");
        let d_b = gpu.alloc::<f32>(n * nv).expect("alloc beta");
        d_q.copy_from_host(&inp.q).expect("h2d q");
        d_k.copy_from_host(&inp.k).expect("h2d k");
        d_v.copy_from_host(&inp.v).expect("h2d v");
        d_g.copy_from_host(&inp.g).expect("h2d g");
        d_b.copy_from_host(&inp.beta).expect("h2d beta");
        let d_st = gpu.alloc::<f32>(st).expect("alloc st");
        // snap / dst allocated once, NOT reset between runs (residue kept).
        let d_snap = gpu.alloc::<f32>(n * st).expect("alloc snap");
        let d_dst = gpu.alloc::<f32>(n * tok).expect("alloc dst");

        println!("  gdn_verify_f32 n={n} n_v_heads={nv}");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { gdn::laiath_esimd_gated_delta_net(
                d_il_q.as_ptr(), d_il_q.as_ptr(), d_il_q.as_ptr(), d_il_g.as_ptr(), d_il_b.as_ptr(),
                d_il_st.as_mut_ptr(), d_il_dst.as_mut_ptr(), 2, nv as i32, GDNV_NQK as i32, d as i32, d as i32, scale) };
            assert_eq!(rc, 0, "interleave rc={rc}");
            // state is in/out: reset to the same input before every launch.
            d_st.copy_from_host(&inp.st0).expect("h2d st");
            let rc = unsafe { gdn::laiath_esimd_gated_delta_net_verify_f32(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_b.as_ptr(),
                d_st.as_mut_ptr(), d_snap.as_mut_ptr(), d_dst.as_mut_ptr(),
                n as i32, nv as i32, GDNV_NQK as i32, d as i32, d as i32, scale) };
            assert_eq!(rc, 0, "[n={n}] verify rc={rc}");
            gpu.sync();
            let mut out = Vec::with_capacity((n * tok + n * st + st) * 4);
            for (buf, len) in [(&d_dst, n * tok), (&d_snap, n * st), (&d_st, st)] {
                let b = gdnv_bits(buf, len);
                if let Some(i) = b.iter().position(|x| !f32::from_bits(*x).is_finite()) {
                    panic!("[n={n}] non-finite output at index {i}");
                }
                out.extend(b.iter().flat_map(|x| x.to_le_bytes()));
            }
            out
        });
        println!("  gdn_verify_f32 n={n}: PASS (dst + state_per_tok + state bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_gated_delta_net_verify_f32 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_embed_gather_ptq1_0 — PTQ1_0 (type 143) embedding row gather, C-K143G
// (task 12-10-bonsai27b-mtp-enable WP-S1qK2, esimd_embed_gather_ptq1_0.cpp). The device
// row must be BIT-identical to the host dequant of the same row before rotation
// (laiath-engine-base/src/model/ptq1_0.rs dequant_block, the 143 arm of utils.rs
// embed_lookup_rot before rotate_cpu); `ptq1_0_host_row` below mirrors that function
// line for line (laiath-kernels cannot depend on laiath-engine-base).
// Fixture scales are random finite f16 bit patterns (negative, subnormal, +-0 included).
// ---------------------------------------------------------------------------

fn ptq1_0_host_row(row: &[u8], out: &mut [f32]) {
    const POW3: [u32; 6] = [1, 3, 9, 27, 81, 243];
    let trit = |byte: u8, n: usize| -> f32 {
        let q = (byte as u32 * POW3[n]) & 0xFF;
        let xi = (q * 3) >> 8;
        xi as f32 - 1.0
    };
    for (block, y) in row.chunks_exact(28).zip(out.chunks_exact_mut(128)) {
        let d = half::f16::from_bits(u16::from_le_bytes([block[26], block[27]])).to_f32();
        for n in 0..5 {
            for m in 0..16 {
                y[n * 16 + m] = trit(block[m], n) * d;
            }
            for m in 0..8 {
                y[80 + n * 8 + m] = trit(block[16 + m], n) * d;
            }
        }
        for n in 0..4 {
            for h in 0..2 {
                y[120 + n * 2 + h] = trit(block[24 + h], n) * d;
            }
        }
    }
}

fn ptq1_0_embed_table(vocab: usize, ncols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Q4kR2rRng(seed);
    let mut t = vec![0u8; vocab * (ncols / 128) * 28];
    for blk in t.chunks_exact_mut(28) {
        let a = rng.next_u64().to_le_bytes();
        let b = rng.next_u64().to_le_bytes();
        let c = rng.next_u64().to_le_bytes();
        blk[..8].copy_from_slice(&a);
        blk[8..16].copy_from_slice(&b);
        blk[16..24].copy_from_slice(&c);
        let e = rng.next_u64();
        blk[24] = e as u8;
        blk[25] = (e >> 8) as u8;
        let mut d = (e >> 16) as u16;
        if (d >> 10) & 0x1F == 0x1F {
            d &= !(1 << 10); // finite scales only (inf/NaN never occur in a valid table)
        }
        blk[26..28].copy_from_slice(&d.to_le_bytes());
    }
    t
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn embed_gather_ptq1_0_matches_host() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    // (name, vocab, ncols): Bonsai 27B token_embd (G=4 path), a G=1 path (3 blocks/row), 1 block/row.
    let shapes: &[(&str, usize, usize)] = &[
        ("bonsai27b_token_embd", 248320, 5120),
        ("g1_ncols384", 4099, 384),
        ("g1_ncols128", 37, 128),
    ];
    for &(name, vocab, ncols) in shapes {
        let table = ptq1_0_embed_table(vocab, ncols, 0x143_6000 ^ vocab as u64);
        let mut rng = Q4kR2rRng(0x143_6100 ^ ncols as u64);
        let mut ids: Vec<u32> = vec![0, 1, (vocab - 1) as u32];
        ids.extend((0..32).map(|_| (rng.next_u64() % vocab as u64) as u32));
        let n = ids.len();
        let row_bytes = ncols / 128 * 28;

        let mut want = vec![0f32; n * ncols];
        for (r, &id) in ids.iter().enumerate() {
            let o = id as usize * row_bytes;
            ptq1_0_host_row(&table[o..o + row_bytes], &mut want[r * ncols..(r + 1) * ncols]);
        }

        let d_t = gpu.alloc::<u8>(table.len()).expect("alloc table");
        d_t.copy_from_host(&table).expect("h2d table");
        let d_ids = gpu.alloc::<u32>(n).expect("alloc ids");
        d_ids.copy_from_host(&ids).expect("h2d ids");
        let d_out = gpu.alloc::<f32>(n * ncols).expect("alloc out");
        d_out.copy_from_host(&vec![f32::NAN; n * ncols]).expect("poison out");

        let rc = unsafe {
            dequant::laiath_esimd_embed_gather_ptq1_0(d_t.as_ptr(), d_ids.as_ptr(), n as i32, ncols as i32, d_out.as_mut_ptr())
        };
        assert_eq!(rc, 0, "[{name}] laiath_esimd_embed_gather_ptq1_0 rc={rc}");
        let mut got = vec![0f32; n * ncols];
        d_out.copy_to_host(&mut got).expect("d2h out");
        let mismatch = got.iter().zip(&want).position(|(g, w)| g.to_bits() != w.to_bits());
        if let Some(i) = mismatch {
            panic!(
                "[{name}] row {} (id {}) col {}: device {:e} (0x{:08x}) vs host {:e} (0x{:08x})",
                i / ncols, ids[i / ncols], i % ncols, got[i], got[i].to_bits(), want[i], want[i].to_bits()
            );
        }
        println!("  {name} vocab={vocab} ncols={ncols}");
        println!("K3 n_ids={n} bitwise=1");
    }

    // Argument checks: bad shape / misalignment are rejected without a launch.
    let d_t = gpu.alloc::<u8>(28 * 4).expect("alloc");
    let d_ids = gpu.alloc::<u32>(2).expect("alloc");
    let d_out = gpu.alloc::<f32>(256 + 4).expect("alloc");
    let call = |p: *const u8, i: *const u32, n: i32, c: i32, o: *mut f32| unsafe {
        dequant::laiath_esimd_embed_gather_ptq1_0(p, i, n, c, o)
    };
    assert_eq!(call(d_t.as_ptr(), d_ids.as_ptr(), 1, 100, d_out.as_mut_ptr()), -1, "ncols % 128");
    assert_eq!(call(d_t.as_ptr(), d_ids.as_ptr(), -1, 128, d_out.as_mut_ptr()), -1, "n_ids < 0");
    assert_eq!(call(d_t.as_ptr(), d_ids.as_ptr(), 0, 128, d_out.as_mut_ptr()), 0, "n_ids == 0 no-op");
    assert_eq!(call(unsafe { d_t.as_ptr().add(2) }, d_ids.as_ptr(), 1, 128, d_out.as_mut_ptr()), -2, "packed align");
    assert_eq!(call(d_t.as_ptr(), d_ids.as_ptr(), 1, 128, unsafe { d_out.as_mut_ptr().add(1) }), -2, "out align");
    assert_eq!(call(std::ptr::null(), d_ids.as_ptr(), 1, 128, d_out.as_mut_ptr()), -2, "null packed");
    println!("*** PASS (laiath_esimd_embed_gather_ptq1_0 vs host dequant, bitwise) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn embed_gather_ptq1_0_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    // Interleaved unrelated dispatch: a G=1 gather on another table.
    let (ivocab, incols) = (64usize, 384usize);
    let it = ptq1_0_embed_table(ivocab, incols, 0x143_6201);
    let d_it = gpu.alloc::<u8>(it.len()).expect("alloc il table");
    d_it.copy_from_host(&it).expect("h2d il table");
    let iids: Vec<u32> = (0..16).map(|i| (i * 5 % ivocab) as u32).collect();
    let d_iids = gpu.alloc::<u32>(iids.len()).expect("alloc il ids");
    d_iids.copy_from_host(&iids).expect("h2d il ids");
    let d_iout = gpu.alloc::<f32>(iids.len() * incols).expect("alloc il out");

    for &(name, vocab, ncols) in &[("bonsai27b_token_embd", 248320usize, 5120usize), ("g1_ncols384", 4099, 384)] {
        let table = ptq1_0_embed_table(vocab, ncols, 0x143_6300 ^ vocab as u64);
        let mut rng = Q4kR2rRng(0x143_6400 ^ ncols as u64);
        // The same ids twice in one call (duplicate rows) plus the table ends.
        let mut ids: Vec<u32> = vec![0, 1, (vocab - 1) as u32];
        ids.extend((0..16).map(|_| (rng.next_u64() % vocab as u64) as u32));
        let dup = ids.clone();
        ids.extend(dup);
        let n = ids.len();
        let d_t = gpu.alloc::<u8>(table.len()).expect("alloc table");
        d_t.copy_from_host(&table).expect("h2d table");
        let d_ids = gpu.alloc::<u32>(n).expect("alloc ids");
        d_ids.copy_from_host(&ids).expect("h2d ids");
        let d_out = gpu.alloc::<f32>(n * ncols).expect("alloc out");
        d_out.copy_from_host(&vec![f32::NAN; n * ncols]).expect("poison out");

        println!("  embed_gather_ptq1_0 {name} n_ids={n} ncols={ncols}");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                dequant::laiath_esimd_embed_gather_ptq1_0(
                    d_it.as_ptr(), d_iids.as_ptr(), iids.len() as i32, incols as i32, d_iout.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0, "[{name}] interleave rc={rc}");
            let rc = unsafe {
                dequant::laiath_esimd_embed_gather_ptq1_0(d_t.as_ptr(), d_ids.as_ptr(), n as i32, ncols as i32, d_out.as_mut_ptr())
            };
            assert_eq!(rc, 0, "[{name}] laiath_esimd_embed_gather_ptq1_0 rc={rc}");
            let mut h = vec![0f32; n * ncols];
            d_out.copy_to_host(&mut h).expect("d2h out");
            let half_len = n / 2 * ncols;
            assert!(
                h[..half_len].iter().zip(&h[half_len..]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "[{name}] duplicate ids produced different rows"
            );
            if let Some(i) = h.iter().position(|v| v.is_nan()) {
                panic!("[{name}] unwritten (NaN) output at {i}");
            }
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  embed_gather_ptq1_0 {name}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
    println!("*** PASS (laiath_esimd_embed_gather_ptq1_0 R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_esimd_dequant_matvec_ptq1_0_m — K1m, PTQ1_0 (ggml type 143) multi-row
// matvec (WP-S1qK1, plan.md C-K143M). For every m in PTQ1_0_M_SWEEP, output row r must be
// bitwise equal to K1 (laiath_esimd_dequant_matvec_ptq1_0) on input row r, on both
// arms (DPAS when the knob is on, nrows > 2048 and ncols % 256 == 0; XVE otherwise).
// Shape table = every distinct (nrows, ncols) of the 402 type-143 tensors of the
// served GGUF (ne0 = ncols), listed once with
//   python .laiath/tmp/k1m/shapes.py "$LAIATH_MODEL_DIR/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
// (a full-tensor-table GGUF parser; `inspect_gguf` prints only blk.0 / blk.3 / globals).
// Output rows >= m are a poisoned sentinel that must stay untouched (OOB write check);
// rows < m are re-poisoned before every call (a missed write cannot pass on stale data).
// ---------------------------------------------------------------------------

/// (nrows, ncols, tensor count, example tensor).
const PTQ1_0_M_SHAPES: &[(usize, usize, usize, &str)] = &[
    (1024, 5120, 32, "attn_k"),
    (5120, 6144, 64, "ssm_out"),
    (5120, 17408, 64, "ffn_down"),
    (6144, 5120, 48, "attn_gate"),
    (10240, 5120, 48, "attn_qkv"),
    (12288, 5120, 16, "attn_q"),
    (17408, 5120, 128, "ffn_gate/up"),
    (248320, 5120, 2, "output/token_embd"),
];
const PTQ1_0_M_MAX: usize = 64;
/// Row counts of the K1m vs K1 comparison: m = 1, both sides of each small power of two, and the max.
/// 4 / 5 and 16 / 17 are also the arm boundaries of the kernel (fused m <= 4, wide 5..=16, tiled above).
const PTQ1_0_M_SWEEP: [usize; 16] = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64];
const PTQ1_0_M_POISON: u32 = 0x7FC0_DEAD;

fn ptq1_0_m_knob_dpas() -> bool {
    !matches!(std::env::var("LAIATH_PTQ1_0_GEMV_DPAS").as_deref(), Ok("0") | Ok("off"))
}

fn ptq1_0_m_arm(knob_dpas: bool, nrows: usize, ncols: usize) -> &'static str {
    if knob_dpas && nrows > 2048 && ncols % 256 == 0 { "dpas" } else { "xve" }
}

/// K1m vs the K1 loop on every table shape, m in PTQ1_0_M_SWEEP. Returns the shape count.
fn ptq1_0_m_vs_k1_all_shapes(tag: &str) -> usize {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let knob_dpas = ptq1_0_m_knob_dpas();
    for (si, &(nrows, ncols, count, example)) in PTQ1_0_M_SHAPES.iter().enumerate() {
        let packed = ptq1_0_packed_fixture(nrows, ncols, 0x1430_0000 + si as u64);
        let mut rng = Q4kR2rRng(0x1431_0000 + si as u64);
        let input: Vec<f32> = (0..PTQ1_0_M_MAX * ncols).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let d_w = gpu.alloc::<u8>(packed.len()).expect("alloc packed");
        d_w.copy_from_host(&packed).expect("h2d packed");
        let d_in = gpu.alloc::<f32>(input.len()).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_row = gpu.alloc::<f32>(nrows).expect("alloc k1 row");
        let d_out = gpu.alloc::<f32>(PTQ1_0_M_MAX * nrows).expect("alloc k1m out");

        // K1 reference, one call per input row.
        let mut refs = vec![0u32; PTQ1_0_M_MAX * nrows];
        let mut h_row = vec![0f32; nrows];
        for r in 0..PTQ1_0_M_MAX {
            d_row.copy_from_host(&vec![f32::from_bits(PTQ1_0_M_POISON); nrows]).expect("poison row");
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0(
                    d_w.as_ptr(), d_in.as_ptr().add(r * ncols), d_row.as_mut_ptr(), nrows as i32, ncols as i32,
                )
            };
            assert_eq!(rc, 0, "K1 rc={rc} shape={nrows}x{ncols} row={r}");
            d_row.copy_to_host(&mut h_row).expect("d2h k1 row");
            for (i, v) in h_row.iter().enumerate() {
                assert!(v.is_finite(), "K1 non-finite shape={nrows}x{ncols} row={r} col={i}: {v}");
                refs[r * nrows + i] = v.to_bits();
            }
        }

        let poison = vec![f32::from_bits(PTQ1_0_M_POISON); PTQ1_0_M_MAX * nrows];
        d_out.copy_from_host(&poison).expect("poison out");
        let mut h_out = vec![0f32; PTQ1_0_M_MAX * nrows];
        for m in PTQ1_0_M_SWEEP {
            let rc = unsafe {
                dequant::laiath_esimd_dequant_matvec_ptq1_0_m(
                    d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), m as i32, nrows as i32, ncols as i32,
                )
            };
            assert_eq!(rc, 0, "K1m rc={rc} shape={nrows}x{ncols} m={m}");
            let rows_back = (m + 1).min(PTQ1_0_M_MAX);
            d_out.copy_to_host(&mut h_out[..rows_back * nrows]).expect("d2h k1m out");
            for r in 0..m {
                for i in 0..nrows {
                    let got = h_out[r * nrows + i].to_bits();
                    let want = refs[r * nrows + i];
                    assert_eq!(
                        got, want,
                        "K1M mismatch shape={nrows}x{ncols} m={m} row={r} col={i}: k1m={:e} ({got:#010x}) k1={:e} ({want:#010x})",
                        f32::from_bits(got), f32::from_bits(want)
                    );
                }
            }
            if m < PTQ1_0_M_MAX {
                for i in 0..nrows {
                    let got = h_out[m * nrows + i].to_bits();
                    assert_eq!(got, PTQ1_0_M_POISON, "K1m wrote row {m} >= m shape={nrows}x{ncols} m={m} col={i}");
                }
            }
            d_out.copy_from_host(&poison[..m * nrows]).expect("re-poison out");
        }
        let arm = ptq1_0_m_arm(knob_dpas, nrows, ncols);
        if tag == "xve" {
            println!("K1M knob=xve shape={nrows}x{ncols} arm={arm} bitwise=1  ({count} tensors, e.g. {example})");
        } else {
            println!("K1M shape={nrows}x{ncols} arm={arm} m={PTQ1_0_M_SWEEP:?} bitwise=1  ({count} tensors, e.g. {example})");
        }
    }
    PTQ1_0_M_SHAPES.len()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ptq1_0_m_matches_k1_rows() {
    let n = ptq1_0_m_vs_k1_all_shapes("default");
    println!("K1M shapes={n} all_bitwise=1");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ptq1_0_m_matches_k1_rows_xve() {
    // Run with LAIATH_PTQ1_0_GEMV_DPAS=0 (U1b): K1 and K1m both read the knob before
    // the shape rule, so every shape takes the XVE arm in both. Without the knob (the
    // default env of a suite run) it prints a SKIP line and returns; U1b counts a SKIP
    // line as a fail and needs the `K1M knob=xve` line, so the row stays non-vacuous.
    if ptq1_0_m_knob_dpas() {
        println!("SKIP: ptq1_0_m_matches_k1_rows_xve needs LAIATH_PTQ1_0_GEMV_DPAS=0 in the environment");
        return;
    }
    for &(nrows, ncols, _, _) in PTQ1_0_M_SHAPES {
        assert_eq!(ptq1_0_m_arm(false, nrows, ncols), "xve");
    }
    let n = ptq1_0_m_vs_k1_all_shapes("xve");
    println!("K1M knob=xve shapes={n} all_bitwise=1");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ptq1_0_m_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for (si, &(nrows, ncols, _, _)) in PTQ1_0_M_SHAPES.iter().enumerate() {
        let packed = ptq1_0_packed_fixture(nrows, ncols, 0x1432_0000 + si as u64);
        let mut rng = Q4kR2rRng(0x1433_0000 + si as u64);
        let input: Vec<f32> = (0..PTQ1_0_M_MAX * ncols).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let d_w = gpu.alloc::<u8>(packed.len()).expect("alloc packed");
        d_w.copy_from_host(&packed).expect("h2d packed");
        let d_in = gpu.alloc::<f32>(input.len()).expect("alloc input");
        d_in.copy_from_host(&input).expect("h2d input");
        let d_out = gpu.alloc::<f32>(PTQ1_0_M_MAX * nrows).expect("alloc out");
        // Poisoned once, never reset between runs.
        d_out.copy_from_host(&vec![f32::NAN; PTQ1_0_M_MAX * nrows]).expect("poison out");
        for &m in &[1usize, 2, 3, 5, 8, 9, 16, 33, 64] {
            let mut h = vec![0f32; m * nrows];
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_ptq1_0_m(
                        d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), m as i32, nrows as i32, ncols as i32,
                    )
                };
                assert_eq!(rc, 0, "K1m rc={rc} shape={nrows}x{ncols} m={m}");
                d_out.copy_to_host(&mut h).expect("d2h out");
                assert!(h.iter().all(|v| v.is_finite()), "K1m non-finite shape={nrows}x{ncols} m={m}");
                h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
            });
        }
        println!("  ptq1_0_m r2r shape={nrows}x{ncols} m=1,2,3,5,8,9,16,33,64: PASS (bit-exact x{R2R_RUNS})");
    }
    println!("*** PASS (laiath_esimd_dequant_matvec_ptq1_0_m R2R) ***");
}

// WP-R5-S1: MiniCPM5-2B decode SDP (16 q / 2 kv / HD 128, seq_q 1, cs 128) on the new
// `submit_mq_fast_phase1<128,16,2,1,QHPT=4,NSPLIT=8,CS=128,TB=4>` row (skip-self SLM reduce over 8 token
// splits, AG = 2). dst and part_* are NaN-prefilled ONCE and never re-filled between launches (a missed write
// or stale SLM residue shows as NaN or run-to-run divergence). Cases (attend_len): 1140 and 4096 (chunk_num
// 9 / 32 > 1, every split populated), 129 (chunk 1 holds one token: splits 1..7 of that WG empty), 17 (one
// chunk, splits 2..7 empty), 1 and 16 (splits 1..7 empty).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_minicpm5_2b_sdp_decode_16_2_128_cs128_fast_row() {
    use laiath_kernels::attention;
    const HQ: usize = 16;
    const HKV: usize = 2;
    const HD: usize = 128;
    const PAGE: usize = 64;
    const CS: i32 = 128;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &attend_len in &[1140usize, 4096, 129, 17, 16, 1] {
        let n_pages = attend_len.div_ceil(PAGE);
        let pool = n_pages * PAGE * HKV * HD;
        let kv_bits = |seed: u64| -> Vec<u16> {
            r2r_bytes(pool * 2, seed).chunks(2)
                .map(|b| ((b[0] as u16 & 0x80) << 8) | (0x3E00 + ((b[1] as u16) & 0x7F) + ((b[0] as u16 & 1) << 7)))
                .collect()
        };
        let up16 = |h: &[u16]| { let d = gpu.alloc::<u16>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
        let (d_k, d_v) = (up16(&kv_bits(101 ^ attend_len as u64)), up16(&kv_bits(102 ^ attend_len as u64)));
        let bt: Vec<i32> = (0..n_pages as i32).rev().collect();
        let d_bt = gpu.alloc::<i32>(bt.len()).unwrap(); d_bt.copy_from_host(&bt).unwrap();
        let q = r2r_lcg_vec(HQ * HD, 103 ^ attend_len as u64);
        let d_q = gpu.alloc::<f32>(q.len()).unwrap(); d_q.copy_from_host(&q).unwrap();
        let chunk_num = attend_len.div_ceil(CS as usize);
        let nan = |n: usize| { let d = gpu.alloc::<f32>(n).unwrap(); d.copy_from_host(&vec![f32::NAN; n]).unwrap(); d };
        let d_po = nan(chunk_num * HQ * HD);
        let d_pm = nan(chunk_num * HQ);
        let d_pl = nan(chunk_num * HQ);
        let d_out = nan(HQ * HD);
        let pos_start = (attend_len - 1) as i32;
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe { attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                1, (n_pages * PAGE) as i32, HQ as i32, HKV as i32, HD as i32,
                1.0 / (HD as f32).sqrt(), pos_start, 2, CS, CS,
                d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE as i32, 0, 0) };
            gpu.sync();
            assert_eq!(rc, 0, "16/2/128 cs128 decode rc={rc} attend_len={attend_len}");
            let mut h = vec![0f32; HQ * HD];
            d_out.copy_to_host(&mut h).unwrap();
            assert!(h.iter().all(|v| v.is_finite()), "NaN/Inf in dst (attend_len={attend_len})");
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("R2R_CASE sdp_16_2_128_cs128_fast attend_len={attend_len} chunk_num={chunk_num} {R2R_RUNS} runs to_bits-equal, NaN-prefilled");
    }
    println!("*** PASS (MiniCPM5-2B SDP 16/2/128 cs128 fast row R2R) ***");
}

// ---------------------------------------------------------------------------
// Inkling-2 (task 12-08-inkling-2-mini-enable-s1-quality) KD1-KD5 R2R
// registrations (decision d-s1q-r2r-all-kd). Every test name starts with
// `r2r_inkling2_`. Output buffers are allocated once and never re-zeroed
// (residue preservation, r2r_util.rs); fixed seeds.
// ---------------------------------------------------------------------------

const I2_DT_NVFP4: i32 = 40;
const I2_DT_Q8_0: i32 = 8;
const I2_DT_Q5_K: i32 = 13;
const I2_N_EXPERTS: usize = 4;
const I2_N_USED: usize = 8;

fn i2_lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn i2_unit(s: &mut u64) -> f32 { ((i2_lcg(s) >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0 }
fn i2_f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}
fn i2_f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }
fn i2_u16_bytes(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

fn i2_h2d<T: Copy>(gpu: &GpuDevice, h: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).expect("alloc");
    d.copy_from_host(h).expect("h2d");
    d
}

/// Expert weights `[I2_N_EXPERTS, nrows, ncols]` in GGUF layout with sane block scales.
fn i2_moe_weights(dt: i32, nrows: usize, ncols: usize, seed: u64) -> Vec<u8> {
    let (qk, bb) = match dt { I2_DT_NVFP4 => (64usize, 36usize), I2_DT_Q5_K => (256, 176), _ => (32, 34) };
    let n_blk = I2_N_EXPERTS * nrows * (ncols / qk);
    let mut s = seed;
    let mut out = Vec::with_capacity(n_blk * bb);
    for _ in 0..n_blk {
        let start = out.len();
        for _ in 0..bb { out.push((i2_lcg(&mut s) >> 33) as u8); }
        if dt == I2_DT_NVFP4 {
            for g in 0..4 { out[start + g] = 0x28 + out[start + g] % 0x18; }
        } else {
            let r = i2_lcg(&mut s) >> 33;
            let f16: u16 = ((4 + (r % 7) as u16) << 10) | ((r >> 8) & 0x3ff) as u16;
            out[start..start + 2].copy_from_slice(&f16.to_le_bytes());
            if dt == I2_DT_Q5_K { out[start + 2..start + 4].copy_from_slice(&f16.to_le_bytes()); }
        }
    }
    out
}

type I2Decode = unsafe fn(*const u8, *const i32, i64, i32, *const f32, *const f32, i32, *mut f32, i32, i32, i32, i32) -> i32;
type I2Prefill = unsafe fn(*const i32, i32, *const u8, i64, i32, *const f32, *const u16, *mut u16, i32, i32, i32) -> i32;

fn i2_row_bytes(dt: i32, ncols: usize) -> usize {
    match dt { I2_DT_NVFP4 => ncols / 64 * 36, I2_DT_Q5_K => ncols / 256 * 176, _ => ncols / 32 * 34 }
}

/// Decode by-id R2R: nt tokens x 8 pairs, one bad id, scale non-null.
fn i2_decode_r2r(name: &str, f: I2Decode, dt: i32, nrows: usize, ncols: usize, in_div: usize, seed: u64) {
    let gpu = GpuDevice::init().expect("GPU init");
    let nt = 4usize;
    let n_pairs = nt * I2_N_USED;
    let w = i2_moe_weights(dt, nrows, ncols, seed);
    let mut s = seed ^ 0x5eed;
    let input: Vec<f32> = (0..n_pairs / in_div * ncols).map(|_| i2_unit(&mut s)).collect();
    let mut ids: Vec<i32> = (0..n_pairs).map(|p| ((p * 3 + p / I2_N_USED) % I2_N_EXPERTS) as i32).collect();
    ids[1] = I2_N_EXPERTS as i32;
    let scales: Vec<f32> = (0..I2_N_EXPERTS).map(|e| 0.37 + 0.11 * e as f32).collect();
    let stride = (nrows * i2_row_bytes(dt, ncols)) as i64;
    let (d_w, d_ids, d_in, d_sc) = (i2_h2d(&gpu, &w), i2_h2d(&gpu, &ids), i2_h2d(&gpu, &input), i2_h2d(&gpu, &scales));
    let n_out = n_pairs * nrows;
    let d_out = i2_h2d(&gpu, &vec![f32::from_bits(0x7fc0_0001); n_out]); // never re-zeroed
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            f(d_w.as_ptr(), d_ids.as_ptr(), stride, I2_N_EXPERTS as i32, d_sc.as_ptr(), d_in.as_ptr(),
              in_div as i32, d_out.as_mut_ptr(), nrows as i32, ncols as i32, n_pairs as i32, dt)
        };
        assert_eq!(rc, 0, "{name}: rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; n_out];
        d_out.copy_to_host(&mut h).expect("d2h");
        i2_f32_bytes(&h)
    });
    println!("  {name}: PASS (bit-exact across {R2R_RUNS} runs)");
}

/// Prefill grouped-GEMM R2R: nt = 37 rows over two chunks on different experts.
fn i2_prefill_r2r(name: &str, f: I2Prefill, dt: i32, nrows: usize, ncols: usize, seed: u64) {
    let gpu = GpuDevice::init().expect("GPU init");
    let nt = 37usize;
    let w = i2_moe_weights(dt, nrows, ncols, seed);
    let mut s = seed ^ 0x5eed;
    let input: Vec<u16> = (0..nt * ncols).map(|_| i2_f32_to_bf16(i2_unit(&mut s))).collect();
    let chunks = [1i32, 0, 20, 3, 20, 17];
    let scales = [1.0f32, 0.5, 2.0, 0.25];
    let stride = (nrows * i2_row_bytes(dt, ncols)) as i64;
    let (d_w, d_in, d_ch, d_sc) = (i2_h2d(&gpu, &w), i2_h2d(&gpu, &input), i2_h2d(&gpu, &chunks), i2_h2d(&gpu, &scales));
    let n_out = nt * nrows;
    let d_out = i2_h2d(&gpu, &vec![0xFFFFu16; n_out]); // never re-zeroed
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            f(d_ch.as_ptr(), 2, d_w.as_ptr(), stride, I2_N_EXPERTS as i32, d_sc.as_ptr(), d_in.as_ptr(),
              d_out.as_mut_ptr(), nrows as i32, ncols as i32, dt)
        };
        assert_eq!(rc, 0, "{name}: rc={rc}");
        gpu.sync();
        let mut h = vec![0u16; n_out];
        d_out.copy_to_host(&mut h).expect("d2h");
        i2_u16_bytes(&h)
    });
    println!("  {name}: PASS (bit-exact across {R2R_RUNS} runs)");
}

/// Prefill grouped-GEMM R2R of `f` plus byte equality against the reference entry `fref` on the
/// same inputs. 187 routed rows (not a multiple of 4 m-tiles) over chunks that hit every m-tile
/// ladder step (64+32+4 tokens, 45 and 33 tokens = a 4-tile pass with clamped lanes, 6 tokens),
/// a slot id >= n_experts (zero rows), a negative slot id (zero rows) and an nt = 0 chunk.
/// Some block scales are UE4M3 specials (subnormal, 0x7F, 0xFF, sign bit set). Two guard rows
/// after the routed rows must stay 0xFFFF (no write past t0 + nt); every routed row is written.
fn i2_prefill_r2r_vs_ref(name: &str, f: I2Prefill, fref: I2Prefill, nrows: usize, ncols: usize, seed: u64) {
    let gpu = GpuDevice::init().expect("GPU init");
    let dt = I2_DT_NVFP4;
    let chunks = [1i32, 0, 100, 3, 100, 45, 2, 145, 33, 9, 178, 2, -1, 180, 1, 0, 181, 6, 2, 187, 0];
    let num_chunks = (chunks.len() / 3) as i32;
    let nt = 187usize;
    let guard = 2usize;
    let mut w = i2_moe_weights(dt, nrows, ncols, seed);
    const SPECIAL: [u8; 8] = [0x00, 0x01, 0x07, 0x7F, 0xFF, 0x80, 0x87, 0x08];
    for (i, blk) in w.chunks_mut(36).enumerate() {
        if i % 7 == 3 { blk[i % 4] = SPECIAL[(i / 7) % SPECIAL.len()]; }
    }
    let mut s = seed ^ 0x5eed;
    let input: Vec<u16> = (0..nt * ncols).map(|_| i2_f32_to_bf16(i2_unit(&mut s))).collect();
    let scales = [1.0f32, 0.5, 2.0, 0.25];
    let stride = (nrows * i2_row_bytes(dt, ncols)) as i64;
    let (d_w, d_in, d_ch, d_sc) = (i2_h2d(&gpu, &w), i2_h2d(&gpu, &input), i2_h2d(&gpu, &chunks), i2_h2d(&gpu, &scales));
    let n_out = (nt + guard) * nrows;
    let run = |g: I2Prefill, d_out: &laiath_kernels::gpu::DeviceBuffer<u16>, tag: &str| -> Vec<u16> {
        let rc = unsafe {
            g(d_ch.as_ptr(), num_chunks, d_w.as_ptr(), stride, I2_N_EXPERTS as i32, d_sc.as_ptr(), d_in.as_ptr(),
              d_out.as_mut_ptr(), nrows as i32, ncols as i32, dt)
        };
        assert_eq!(rc, 0, "{tag}: rc={rc}");
        gpu.sync();
        let mut h = vec![0u16; n_out];
        d_out.copy_to_host(&mut h).expect("d2h");
        h
    };
    let d_out = i2_h2d(&gpu, &vec![0xFFFFu16; n_out]); // never re-zeroed
    let mut last = Vec::new();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        last = run(f, &d_out, name);
        i2_u16_bytes(&last)
    });
    assert!(last[nt * nrows..].iter().all(|&v| v == 0xFFFF), "{name}: write past the routed rows");
    assert!(last[..nt * nrows].iter().all(|&v| v != 0xFFFF), "{name}: routed row left unwritten");
    assert!(last[178 * nrows..181 * nrows].iter().all(|&v| v == 0), "{name}: bad slot id rows not zero");
    let d_ref = i2_h2d(&gpu, &vec![0xFFFFu16; n_out]);
    let want = run(fref, &d_ref, "reference");
    let diff = last.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
    assert_eq!(diff, 0, "{name}: {diff} of {n_out} bf16 values differ from the reference entry");
    println!("  {name}: PASS (bit-exact across {R2R_RUNS} runs, byte-identical to reference, {nrows}x{ncols})");
}

// KD1: NVFP4 by-id decode (gate_up shape: 2304 x 2304, in_div 8).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd1_fp4_matvec_byid() {
    i2_decode_r2r("laiath_esimd_moe_fp4_matvec_byid", dequant::laiath_esimd_moe_fp4_matvec_byid,
                  I2_DT_NVFP4, 2304, 2304, I2_N_USED, 0x1D01);
}

// KD1: NVFP4 by-id decode, down shape (2304 x 1152, in_div 1): 18 blocks per row, so the
// entry takes the short-K config (NB 9, R 1, WG 8), which the gate_up case never reaches.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd1_fp4_matvec_byid_down() {
    i2_decode_r2r("laiath_esimd_moe_fp4_matvec_byid (down)", dequant::laiath_esimd_moe_fp4_matvec_byid,
                  I2_DT_NVFP4, 2304, 1152, 1, 0x1D11);
}

// KD1: NVFP4 chunked prefill (gate_up shape).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd1_fp4_chunked_bf16io() {
    i2_prefill_r2r("laiath_esimd_moe_fp4_chunked_bf16io", dequant::laiath_esimd_moe_fp4_chunked_bf16io,
                   I2_DT_NVFP4, 2304, 2304, 0x1D02);
}

// Prefill NVFP4 chunked GEMM, dequant once per token pass (s1p_prefill4k_moe_fp4_chunked_r7):
// model gate_up (4608 x 2304) and down (2304 x 1152) shapes, R2R and byte equality vs the
// reference entry laiath_esimd_moe_fp4_chunked_bf16io.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_fp4_chunked_prefill_bf16io() {
    i2_prefill_r2r_vs_ref("laiath_moe_fp4_chunked_prefill_bf16io (gate_up)",
        dequant::laiath_moe_fp4_chunked_prefill_bf16io, dequant::laiath_esimd_moe_fp4_chunked_bf16io,
        4608, 2304, 0x1D07);
    i2_prefill_r2r_vs_ref("laiath_moe_fp4_chunked_prefill_bf16io (down)",
        dequant::laiath_moe_fp4_chunked_prefill_bf16io, dequant::laiath_esimd_moe_fp4_chunked_bf16io,
        2304, 1152, 0x1D08);
}

/// One case of the LGRF decode-entry suite: chunk spec (slot id, nt) laid out back to back from
/// row 0, the `in_rows` launch hint, scale non-null or null, number of runs (>= 2 = R2R).
struct I2LgrfCase { tag: String, spec: Vec<(i32, usize)>, in_rows: i32, scale: bool, runs: usize }

/// LGRF decode entry `laiath_moe_fp4_chunked_decode_bf16io_lgrf` on one weight shape: per case R2R
/// (when runs >= 2), guard rows after the routed rows stay 0xFFFF, every routed row is written,
/// rows of slot ids outside [0, n_experts) are zero, and the output is byte-identical to the
/// reference entry `laiath_esimd_moe_fp4_chunked_bf16io`; the route fn
/// `laiath_moe_fp4_chunked_bf16io_route` (LGRF or main-DLL prefill entry by `in_rows`) too.
/// Block scales include UE4M3 specials (subnormal, 0x7F, 0xFF, sign bit set).
fn i2_fp4_lgrf_suite(name: &str, nrows: usize, ncols: usize, seed: u64, cases: &[I2LgrfCase]) {
    let gpu = GpuDevice::init().expect("GPU init");
    let dt = I2_DT_NVFP4;
    let guard = 2usize;
    let mut w = i2_moe_weights(dt, nrows, ncols, seed);
    const SPECIAL: [u8; 8] = [0x00, 0x01, 0x07, 0x7F, 0xFF, 0x80, 0x87, 0x08];
    for (i, blk) in w.chunks_mut(36).enumerate() {
        if i % 7 == 3 { blk[i % 4] = SPECIAL[(i / 7) % SPECIAL.len()]; }
    }
    let max_rows = cases.iter().map(|c| c.spec.iter().map(|&(_, nt)| nt).sum::<usize>()).max().unwrap_or(0);
    let mut s = seed ^ 0x5eed;
    let input: Vec<u16> = (0..max_rows.max(1) * ncols).map(|_| i2_f32_to_bf16(i2_unit(&mut s))).collect();
    let scales = [1.0f32, 0.5, 2.0, 0.25];
    let stride = (nrows * i2_row_bytes(dt, ncols)) as i64;
    let (d_w, d_in, d_sc) = (i2_h2d(&gpu, &w), i2_h2d(&gpu, &input), i2_h2d(&gpu, &scales));
    for c in cases {
        let mut chunks = Vec::new();
        let mut bad_rows = Vec::new();
        let mut t = 0usize;
        for &(e, nt) in &c.spec {
            chunks.extend_from_slice(&[e, t as i32, nt as i32]);
            if e < 0 || e >= I2_N_EXPERTS as i32 { bad_rows.push((t, t + nt)); }
            t += nt;
        }
        let rows = t;
        let num_chunks = c.spec.len() as i32;
        let d_ch = i2_h2d(&gpu, &chunks);
        let sc = if c.scale { d_sc.as_ptr() } else { std::ptr::null() };
        let n_out = (rows + guard) * nrows;
        let tag = format!("{name} {}", c.tag);
        let run = |which: u8, d_out: &laiath_kernels::gpu::DeviceBuffer<u16>| -> Vec<u16> {
            let rc = unsafe {
                match which {
                    0 => dequant::laiath_moe_fp4_chunked_decode_bf16io_lgrf(d_ch.as_ptr(), num_chunks, d_w.as_ptr(),
                        stride, I2_N_EXPERTS as i32, sc, d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
                        dt, c.in_rows),
                    1 => dequant::laiath_moe_fp4_chunked_bf16io_route(d_ch.as_ptr(), num_chunks, d_w.as_ptr(),
                        stride, I2_N_EXPERTS as i32, sc, d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
                        dt, c.in_rows),
                    _ => dequant::laiath_esimd_moe_fp4_chunked_bf16io(d_ch.as_ptr(), num_chunks, d_w.as_ptr(),
                        stride, I2_N_EXPERTS as i32, sc, d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
                        dt),
                }
            };
            assert_eq!(rc, 0, "{tag} (entry {which}): rc={rc}");
            gpu.sync();
            let mut h = vec![0u16; n_out];
            d_out.copy_to_host(&mut h).expect("d2h");
            h
        };
        let d_out = i2_h2d(&gpu, &vec![0xFFFFu16; n_out]); // never re-zeroed
        let mut last = Vec::new();
        if c.runs >= 2 {
            r2r_util::assert_r2r_bitexact(c.runs, || { last = run(0, &d_out); i2_u16_bytes(&last) });
        } else {
            last = run(0, &d_out);
        }
        assert!(last[rows * nrows..].iter().all(|&v| v == 0xFFFF), "{tag}: write past the routed rows");
        assert!(last[..rows * nrows].iter().all(|&v| v != 0xFFFF), "{tag}: routed row left unwritten");
        for &(a, b) in &bad_rows {
            assert!(last[a * nrows..b * nrows].iter().all(|&v| v == 0), "{tag}: bad slot id rows not zero");
        }
        let want = run(2, &i2_h2d(&gpu, &vec![0xFFFFu16; n_out]));
        let diff = last.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "{tag}: {diff} of {n_out} bf16 values differ from the reference entry");
        let routed = run(1, &i2_h2d(&gpu, &vec![0xFFFFu16; n_out]));
        let rdiff = routed.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(rdiff, 0, "{tag}: route fn: {rdiff} of {n_out} bf16 values differ from the reference entry");
        println!("  {tag}: PASS (rows {rows}, in_rows {}, runs {}, byte-identical to reference, {nrows}x{ncols})",
                 c.in_rows, c.runs);
    }
}

/// The LGRF decode entry's case list for one shape:
/// - decode / verify class (merged 256-GRF launch: in_rows <= 8 * num_chunks): nt 1..8 on every
///   slot, a slot id >= n_experts, a negative slot id, an nt = 0 chunk, and nt = 9 / 17 chunks that
///   the merged launch hands to its node-0 threads (fb_multi); scale non-null and null; R2R;
/// - prefill class (in_rows > 8 * num_chunks: the 128-GRF node-0 grid of the doubleGRF image):
///   nt 1, 7, 8, 9, 64, 100, 255, 512, bad slot, nt = 0; R2R; the same chunks with in_rows 0 run the
///   merged launch (nt > 8 through fb_multi), R2R;
/// - nt sweep 1..=17 and the m-tile ladder edges up to 512, single chunk plus a bad-slot chunk,
///   once through the merged launch (in_rows 0) and once through the node-0 grid (in_rows i32::MAX).
fn i2_fp4_lgrf_cases() -> Vec<I2LgrfCase> {
    let dec: Vec<(i32, usize)> = vec![(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (1, 6), (2, 7), (3, 8),
        (4, 2), (-1, 1), (2, 0), (1, 9), (3, 17)];
    let pf: Vec<(i32, usize)> = vec![(0, 1), (1, 7), (2, 8), (3, 9), (0, 64), (1, 100), (9, 3), (2, 255),
        (3, 0), (0, 512)];
    let dec_rows: usize = dec.iter().map(|&(_, n)| n).sum();
    let pf_rows: usize = pf.iter().map(|&(_, n)| n).sum();
    let mut v = vec![
        I2LgrfCase { tag: "decode merged scale".into(), spec: dec.clone(), in_rows: dec_rows as i32, scale: true, runs: R2R_RUNS },
        I2LgrfCase { tag: "decode merged null-scale".into(), spec: dec, in_rows: dec_rows as i32, scale: false, runs: R2R_RUNS },
        I2LgrfCase { tag: "prefill grid128".into(), spec: pf.clone(), in_rows: pf_rows as i32, scale: true, runs: R2R_RUNS },
        I2LgrfCase { tag: "prefill-chunks merged".into(), spec: pf, in_rows: 0, scale: true, runs: R2R_RUNS },
    ];
    let mut nts: Vec<usize> = (1..=17).collect();
    nts.extend_from_slice(&[31, 32, 33, 47, 48, 49, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 511, 512]);
    for nt in nts {
        for (path, in_rows) in [("merged", 0i32), ("grid128", i32::MAX)] {
            v.push(I2LgrfCase { tag: format!("sweep nt={nt} {path}"), spec: vec![(2, nt), (4, 2)], in_rows,
                                scale: true, runs: 1 });
        }
    }
    v
}

// LGRF decode / verify NVFP4 chunked GEMM (s3p_r8_decode4k_moe_fp4_chunked_g6 node 9): model
// gate_up (4608 x 2304) and down (2304 x 1152) shapes plus a 520 x 128 shape (nrows % 16 != 0:
// node-0 grid only), R2R and byte equality vs the reference entry; return codes of the guards.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_fp4_chunked_decode_lgrf() {
    let cases = i2_fp4_lgrf_cases();
    i2_fp4_lgrf_suite("laiath_moe_fp4_chunked_decode_bf16io_lgrf (gate_up)", 4608, 2304, 0x1D17, &cases);
    i2_fp4_lgrf_suite("laiath_moe_fp4_chunked_decode_bf16io_lgrf (down)", 2304, 1152, 0x1D18, &cases);
    i2_fp4_lgrf_suite("laiath_moe_fp4_chunked_decode_bf16io_lgrf (520x128)", 520, 128, 0x1D19, &cases[..4]);
    // guards: -4 with nothing launched on dtype / ncols % 64 / nrows % 8; 0 on empty calls.
    let gpu = GpuDevice::init().expect("GPU init");
    let chunks = [0i32, 0, 1];
    let d_ch = i2_h2d(&gpu, &chunks);
    let d_out = i2_h2d(&gpu, &vec![0xFFFFu16; 64]);
    let call = |nc: i32, nr: i32, ncl: i32, dt: i32| unsafe {
        dequant::laiath_moe_fp4_chunked_decode_bf16io_lgrf(d_ch.as_ptr(), nc, std::ptr::null(), 0, 1,
            std::ptr::null(), std::ptr::null(), d_out.as_mut_ptr(), nr, ncl, dt, 1)
    };
    assert_eq!(call(1, 16, 64, I2_DT_Q8_0), -4, "dtype != 40");
    assert_eq!(call(1, 16, 100, I2_DT_NVFP4), -4, "ncols % 64");
    assert_eq!(call(1, 12, 64, I2_DT_NVFP4), -4, "nrows % 8");
    assert_eq!(call(0, 16, 64, I2_DT_NVFP4), 0, "num_chunks 0");
    assert_eq!(call(1, 0, 64, I2_DT_NVFP4), 0, "nrows 0");
    gpu.sync();
    let mut h = vec![0u16; 64];
    d_out.copy_to_host(&mut h).expect("d2h");
    assert!(h.iter().all(|&v| v == 0xFFFF), "guard returns wrote output");
    println!("  laiath_moe_fp4_chunked_decode_bf16io_lgrf guards: PASS");
}

// KD5: Q5_K gate_up by-id decode (2304 x 2304, in_div 8) and Q8_0 down (2304 x 1152).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd5_q5k_q80_matvec_byid() {
    i2_decode_r2r("laiath_esimd_moe_q5k_q80_matvec_byid (Q5_K gate_up)", dequant::laiath_esimd_moe_q5k_q80_matvec_byid,
                  I2_DT_Q5_K, 2304, 2304, I2_N_USED, 0x1D05);
    i2_decode_r2r("laiath_esimd_moe_q5k_q80_matvec_byid (Q8_0 down)", dequant::laiath_esimd_moe_q5k_q80_matvec_byid,
                  I2_DT_Q8_0, 2304, 1152, 1, 0x1D06);
}

// KD5: Q5_K gate_up and Q8_0 down chunked prefill.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd5_q5k_q80_chunked_bf16io() {
    i2_prefill_r2r("laiath_esimd_moe_q5k_q80_chunked_bf16io (Q5_K gate_up)", dequant::laiath_esimd_moe_q5k_q80_chunked_bf16io,
                   I2_DT_Q5_K, 2304, 2304, 0x1D07);
    i2_prefill_r2r("laiath_esimd_moe_q5k_q80_chunked_bf16io (Q8_0 down)", dequant::laiath_esimd_moe_q5k_q80_chunked_bf16io,
                   I2_DT_Q8_0, 2304, 1152, 0x1D08);
}

// KD2: HD=128 relbias + sink paged flash attention, SWA window 1024, modulo block
// table (ring = window - 1 + q_len = 1039 rows rounded to 16 = 1040), q_len 16, kv_len 1100.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd2_sdp_relbias_sink_paged() {
    const HD: usize = 128;
    const NQ: usize = 24;
    const NKV: usize = 8;
    const REL: usize = 16;
    const PAGE: usize = 16;
    const WIN: usize = 1024;
    const Q_LEN: usize = 16;
    const KV_LEN: usize = 1100;
    const RING: usize = 1040;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut s = 0x1D02u64;
    let mut bf = |n: usize, amp: f32| -> Vec<u16> { (0..n).map(|_| i2_f32_to_bf16(i2_unit(&mut s) * amp)).collect() };
    let q = bf(Q_LEN * NQ * HD, 1.2);
    let kpool = bf(RING * NKV * HD, 1.2);
    let vpool = bf(RING * NKV * HD, 1.0);
    let mut s2 = 0xB1A5u64;
    let rs: Vec<f32> = (0..Q_LEN * NQ * REL).map(|_| i2_unit(&mut s2) * 0.6).collect();
    let proj: Vec<f32> = (0..WIN * REL).map(|_| i2_unit(&mut s2) * 0.3 + 0.3).collect();
    let sink: Vec<f32> = (0..Q_LEN * NQ).map(|_| i2_unit(&mut s2) * 1.5 + 7.5).collect();
    let n_logical = KV_LEN.div_ceil(PAGE);
    let ring_blocks = RING / PAGE;
    let bt: Vec<i32> = (0..n_logical).map(|i| (i % ring_blocks) as i32).collect();
    let (d_q, d_k, d_v, d_bt) = (i2_h2d(&gpu, &q), i2_h2d(&gpu, &kpool), i2_h2d(&gpu, &vpool), i2_h2d(&gpu, &bt));
    let (d_rs, d_pj, d_sk) = (i2_h2d(&gpu, &rs), i2_h2d(&gpu, &proj), i2_h2d(&gpu, &sink));
    let d_alpha = i2_h2d(&gpu, &vec![1.0f32; NQ * HD]);
    let n_out = Q_LEN * NQ * HD;
    let d_o = i2_h2d(&gpu, &vec![0xFFFFu16; n_out]); // never re-zeroed
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(
                d_q.as_ptr(), d_o.as_mut_ptr(), d_alpha.as_ptr(), Q_LEN as i32, KV_LEN as i32,
                NQ as i32, NKV as i32, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE as i32,
                n_logical as i32, ring_blocks as i32, d_rs.as_ptr(), d_pj.as_ptr(), WIN as i32,
                d_sk.as_ptr(), WIN as i32)
        };
        assert_eq!(rc, 0, "relbias_sink_paged_lgrf rc={rc}");
        gpu.sync();
        let mut h = vec![0u16; n_out];
        d_o.copy_to_host(&mut h).expect("d2h");
        i2_u16_bytes(&h)
    });
    println!("  laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf SWA: PASS (bit-exact across {R2R_RUNS} runs)");
}

// KD2 decode (q_len 1): the split-KV two-phase path of the same entry
// (sdp_hd128_relbias_sink_decode.h). kv_len 4317, SWA window 1024 on a modulo ring
// (window - 1 + 1 = 1024 rows) and global (window 0) on an identity table, rel_extent
// 1024, sink on. Each run issues global then SWA back to back, so the SWA call
// (33 splits) reuses the persistent scratch the global call (45 splits of 96 tokens,
// long-context plan for kv_len >= 2048) just wrote.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd2_sdp_relbias_sink_paged_decode() {
    const HD: usize = 128;
    const NQ: usize = 24;
    const NKV: usize = 8;
    const REL: usize = 16;
    const PAGE: usize = 16;
    const WIN: usize = 1024;
    const EXT: usize = 1024;
    const KV_LEN: usize = 4317;
    const RING: usize = 1024;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let n_logical = KV_LEN.div_ceil(PAGE);
    let glob_rows = n_logical * PAGE;
    let ring_blocks = RING / PAGE;
    let mut s = 0x1D21u64;
    let mut bf = |n: usize, amp: f32| -> Vec<u16> { (0..n).map(|_| i2_f32_to_bf16(i2_unit(&mut s) * amp)).collect() };
    let q = bf(NQ * HD, 1.2);
    let k_ring = bf(RING * NKV * HD, 1.2);
    let v_ring = bf(RING * NKV * HD, 1.0);
    let k_glob = bf(glob_rows * NKV * HD, 1.2);
    let v_glob = bf(glob_rows * NKV * HD, 1.0);
    let mut s2 = 0xB1A6u64;
    let rs: Vec<f32> = (0..NQ * REL).map(|_| i2_unit(&mut s2) * 0.6).collect();
    let proj: Vec<f32> = (0..EXT * REL).map(|_| i2_unit(&mut s2) * 0.3 + 0.3).collect();
    let sink: Vec<f32> = (0..NQ).map(|_| i2_unit(&mut s2) * 1.5 + 7.5).collect();
    let bt_ring: Vec<i32> = (0..n_logical).map(|i| (i % ring_blocks) as i32).collect();
    let bt_glob: Vec<i32> = (0..n_logical).map(|i| i as i32).collect();
    let (d_q, d_kr, d_vr, d_kg, d_vg) =
        (i2_h2d(&gpu, &q), i2_h2d(&gpu, &k_ring), i2_h2d(&gpu, &v_ring), i2_h2d(&gpu, &k_glob), i2_h2d(&gpu, &v_glob));
    let (d_btr, d_btg) = (i2_h2d(&gpu, &bt_ring), i2_h2d(&gpu, &bt_glob));
    let (d_rs, d_pj, d_sk) = (i2_h2d(&gpu, &rs), i2_h2d(&gpu, &proj), i2_h2d(&gpu, &sink));
    let d_alpha = i2_h2d(&gpu, &vec![1.0f32; NQ * HD]);
    let n_out = NQ * HD;
    let d_og = i2_h2d(&gpu, &vec![0xFFFFu16; n_out]); // never re-zeroed
    let d_os = i2_h2d(&gpu, &vec![0xFFFFu16; n_out]);
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let call = |o: *mut u16, k: *const u16, v: *const u16, bt: *const i32, pool_blocks: usize, win: usize| unsafe {
            laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(
                d_q.as_ptr(), o, d_alpha.as_ptr(), 1, KV_LEN as i32, NQ as i32, NKV as i32,
                k, v, bt, PAGE as i32, n_logical as i32, pool_blocks as i32,
                d_rs.as_ptr(), d_pj.as_ptr(), EXT as i32, d_sk.as_ptr(), win as i32)
        };
        let rc_g = call(d_og.as_mut_ptr(), d_kg.as_ptr(), d_vg.as_ptr(), d_btg.as_ptr(), n_logical, 0);
        assert_eq!(rc_g, 0, "relbias_sink_paged_lgrf decode global rc={rc_g}");
        let rc_s = call(d_os.as_mut_ptr(), d_kr.as_ptr(), d_vr.as_ptr(), d_btr.as_ptr(), ring_blocks, WIN);
        assert_eq!(rc_s, 0, "relbias_sink_paged_lgrf decode SWA rc={rc_s}");
        gpu.sync();
        let mut hg = vec![0u16; n_out];
        let mut hs = vec![0u16; n_out];
        d_og.copy_to_host(&mut hg).expect("d2h");
        d_os.copy_to_host(&mut hs).expect("d2h");
        assert!(hg.iter().chain(hs.iter()).all(|&b| (b & 0x7F80) != 0x7F80), "non-finite bf16 in decode output");
        let mut bytes = i2_u16_bytes(&hg);
        bytes.extend(i2_u16_bytes(&hs));
        bytes
    });
    println!("  laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf decode q_len=1 global+SWA kv={KV_LEN}: PASS (bit-exact across {R2R_RUNS} runs)");
}

// KR1: Inkling2 global-attention cascade (laiath_sdp_cascade_relbias_sink_paged_hd128,
// sdp_cascade_shared_lgrf.cpp). Four co-batched decode rows (kv 2100 / 2150 / 2200 / 2111,
// long-context plan spc 4) share 32 leading 64-token pages and own distinct tail pages. The
// shared SLM stage (cross-thread SLM, one barrier per sub-page) is where a race would show
// as run-to-run divergence; the run also asserts the stage engaged (shared splits > 0).
// Output never re-zeroed.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_cascade_sdp_hd128() {
    const HD: usize = 128;
    const NQ: usize = 24;
    const NKV: usize = 8;
    const REL: usize = 16;
    const PAGE: usize = 64;
    const EXT: usize = 1024;
    const NBS: usize = 136;
    const PREFIX: usize = 32;
    let kvs: [i32; 4] = [2100, 2150, 2200, 2111];
    let n = kvs.len();
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let tails: Vec<usize> = kvs.iter().map(|&k| (k as usize).div_ceil(PAGE) - PREFIX).collect();
    let pool_blocks = PREFIX + tails.iter().sum::<usize>();
    let mut tables: Vec<Vec<i32>> = Vec::new();
    let mut next = PREFIX;
    for t in &tails {
        // Prefix ids reversed (non-identity), tails appended per row.
        let mut bt: Vec<i32> = (0..PREFIX as i32).rev().collect();
        bt.extend((next..next + t).map(|b| b as i32));
        bt.resize(NBS, 0);
        next += t;
        tables.push(bt);
    }
    let mut s = 0xCA5Cu64;
    let mut bf = |len: usize, amp: f32| -> Vec<u16> { (0..len).map(|_| i2_f32_to_bf16(i2_unit(&mut s) * amp)).collect() };
    let q = bf(n * NQ * HD, 1.2);
    let kp = bf(pool_blocks * PAGE * NKV * HD, 1.2);
    let vp = bf(pool_blocks * PAGE * NKV * HD, 1.0);
    let mut s2 = 0xB1A7u64;
    let rs: Vec<f32> = (0..n * NQ * REL).map(|_| i2_unit(&mut s2) * 0.6).collect();
    let proj: Vec<f32> = (0..EXT * REL).map(|_| i2_unit(&mut s2) * 0.3 + 0.3).collect();
    let sink: Vec<f32> = (0..n * NQ).map(|_| i2_unit(&mut s2) * 1.5 + 7.5).collect();
    let (d_q, d_k, d_v) = (i2_h2d(&gpu, &q), i2_h2d(&gpu, &kp), i2_h2d(&gpu, &vp));
    let (d_rs, d_pj, d_sk) = (i2_h2d(&gpu, &rs), i2_h2d(&gpu, &proj), i2_h2d(&gpu, &sink));
    let d_alpha = i2_h2d(&gpu, &vec![1.0f32; NQ * HD]);
    let d_bts: Vec<_> = tables.iter().map(|t| i2_h2d(&gpu, t)).collect();
    let bt_ptrs: Vec<*const i32> = d_bts.iter().map(|d| d.as_ptr()).collect();
    let n_out = n * NQ * HD;
    let d_o = i2_h2d(&gpu, &vec![0xFFFFu16; n_out]); // never re-zeroed
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let mut shared = 0i32;
        let rc = unsafe {
            laiath_kernels::attention::laiath_sdp_cascade_relbias_sink_paged_hd128(
                d_q.as_ptr(), d_o.as_mut_ptr(), d_alpha.as_ptr(), n as i32, kvs.as_ptr(), NQ as i32, NKV as i32,
                d_k.as_ptr(), d_v.as_ptr(), bt_ptrs.as_ptr(), PAGE as i32, NBS as i32, PREFIX as i32,
                d_rs.as_ptr(), d_pj.as_ptr(), EXT as i32, d_sk.as_ptr(), 0, &mut shared)
        };
        assert_eq!(rc, 0, "cascade_relbias_sink_paged_hd128 rc={rc}");
        assert!(shared > 0, "shared SLM stage did not engage (shared splits {shared})");
        gpu.sync();
        let mut h = vec![0u16; n_out];
        d_o.copy_to_host(&mut h).expect("d2h");
        assert!(h.iter().all(|&b| (b & 0x7F80) != 0x7F80), "non-finite bf16 in cascade output");
        i2_u16_bytes(&h)
    });
    println!("  laiath_sdp_cascade_relbias_sink_paged_hd128 n={n} prefix_pages={PREFIX}: PASS (bit-exact across {R2R_RUNS} runs)");
}

// KD3: Inkling2 stateful short conv, static C=1024 and dynamic C=1024 H=8, n=9, K=4.
// The state is an in/out buffer: it is re-uploaded each run (input), the output buffer
// is allocated once and never re-zeroed; the compared bytes are output + final state.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd3_short_conv_f32() {
    const K: usize = 4;
    const C: usize = 1024;
    const N: usize = 9;
    let gpu = GpuDevice::init().expect("GPU init");
    for &(heads, name) in &[(0usize, "static C=1024"), (8usize, "dynamic C=1024 H=8")] {
        let mut s = 0x1D03u64 ^ heads as u64;
        let x: Vec<f32> = (0..N * C).map(|_| i2_unit(&mut s)).collect();
        let w: Vec<f32> = (0..C * K).map(|_| i2_unit(&mut s) * 0.5).collect();
        let dyn_taps: Vec<f32> = (0..N * heads.max(1) * K).map(|_| i2_unit(&mut s) * 0.5).collect();
        let state0: Vec<f32> = (0..(K - 1) * C).map(|_| i2_unit(&mut s)).collect();
        let (d_x, d_w, d_dyn, d_state) = (i2_h2d(&gpu, &x), i2_h2d(&gpu, &w), i2_h2d(&gpu, &dyn_taps), i2_h2d(&gpu, &state0));
        let d_o = i2_h2d(&gpu, &vec![f32::from_bits(0x7fc0_0001); N * C]); // never re-zeroed
        let dptr = if heads == 0 { std::ptr::null() } else { d_dyn.as_ptr() };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_state.copy_from_host(&state0).expect("h2d state");
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_inkling2_short_conv_f32(
                    d_x.as_ptr(), d_w.as_ptr(), dptr, d_state.as_mut_ptr(), C as i32,
                    d_o.as_mut_ptr(), N as i32, C as i32, heads as i32, K as i32)
            };
            assert_eq!(rc, 0, "short_conv rc={rc}");
            gpu.sync();
            let mut h = vec![0f32; N * C];
            d_o.copy_to_host(&mut h).expect("d2h out");
            let mut st = vec![0f32; (K - 1) * C];
            d_state.copy_to_host(&mut st).expect("d2h state");
            let mut bytes = i2_f32_bytes(&h);
            bytes.extend(i2_f32_bytes(&st));
            bytes
        });
        println!("  laiath_inkling2_short_conv_f32 {name} n={N}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
}

// KD4: SITU gated activation (rows 8, inter 1152, fused gate_up in_stride 2304).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd4_gated_act_situ() {
    const ROWS: usize = 8;
    const INTER: usize = 1152;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x1D04u64;
    let gu: Vec<f32> = (0..ROWS * 2 * INTER).map(|_| i2_unit(&mut s) * 30.0).collect();
    let d_gu = i2_h2d(&gpu, &gu);
    let d_dst = i2_h2d(&gpu, &vec![f32::from_bits(0x7fc0_0001); ROWS * INTER]); // never re-zeroed
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_esimd_gated_act(
                d_gu.as_ptr(), d_gu.as_ptr().add(INTER), d_dst.as_mut_ptr(), ROWS as i32, INTER as i32,
                (2 * INTER) as i32, elementwise::GATED_ACT_SITU, 4.0, 25.0)
        };
        assert_eq!(rc, 0, "gated_act SITU rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; ROWS * INTER];
        d_dst.copy_to_host(&mut h).expect("d2h");
        i2_f32_bytes(&h)
    });
    println!("  laiath_esimd_gated_act SITU rows={ROWS} inter={INTER}: PASS (bit-exact across {R2R_RUNS} runs)");
}

// KD6: Inkling2 per-head L2 clip, q shape (24x128, scale + tau) and rel_states shape
// (24x16, scale, no tau), n_tokens 37, rows above and below the threshold.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_l2clip() {
    const N: usize = 37;
    const NH: usize = 24;
    let gpu = GpuDevice::init().expect("GPU init");
    for &(dim, thr, with_tau, name) in &[(128usize, 22.627f32, true, "q 24x128 scale+tau"), (16, 8.0, false, "rel 24x16 scale")] {
        let mut s = 0x1D06u64 ^ dim as u64;
        // Odd rows x40 so that both clipped and unclipped rows are present.
        let x: Vec<f32> = (0..N * NH * dim)
            .map(|i| i2_unit(&mut s) * if (i / dim) % 2 == 1 { 40.0 } else { 0.5 }).collect();
        let scale: Vec<f32> = (0..NH * dim).map(|_| 0.75 + 0.5 * i2_unit(&mut s).abs()).collect();
        let tau: Vec<f32> = (0..N).map(|t| 1.0 + 0.1 * ((t * 997 + 8190) as f32 / 8192.0).max(1.0).ln()).collect();
        let (d_x, d_sc, d_tau) = (i2_h2d(&gpu, &x), i2_h2d(&gpu, &scale), i2_h2d(&gpu, &tau));
        let d_o = i2_h2d(&gpu, &vec![f32::from_bits(0x7fc0_0001); N * NH * dim]); // never re-zeroed
        let tptr = if with_tau { d_tau.as_ptr() } else { std::ptr::null() };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_inkling2_l2clip_scale_f32(
                    d_x.as_ptr(), d_o.as_mut_ptr(), d_sc.as_ptr(), tptr, thr, N as i32, NH as i32, dim as i32)
            };
            assert_eq!(rc, 0, "l2clip rc={rc}");
            gpu.sync();
            let mut h = vec![0f32; N * NH * dim];
            d_o.copy_to_host(&mut h).expect("d2h");
            i2_f32_bytes(&h)
        });
        println!("  laiath_inkling2_l2clip_scale_f32 {name} n={N}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
}

// KD4: top_k_gating SIGMOID_BIAS, n=128 k=8.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_inkling2_kd4_top_k_gating_sigmoid_bias_128() {
    const N: usize = 128;
    const K: usize = 8;
    let gpu = GpuDevice::init().expect("GPU init");
    let bias_host: Vec<f32> = topk_gen_logits(1, N, 0x1D0B).iter().map(|v| v * 0.05).collect();
    let d_bias = i2_h2d(&gpu, &bias_host);
    for &m in &[1usize, 8, 37] {
        let d_logits = i2_h2d(&gpu, &topk_gen_logits(m, N, 0x1D0C ^ (m as u64)));
        let d_indices = gpu.alloc::<i32>(m * K).expect("alloc indices"); // never zeroed
        let d_weights = gpu.alloc::<f32>(m * K).expect("alloc weights");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_top_k_gating(
                    d_logits.as_ptr(), d_bias.as_ptr(), d_indices.as_mut_ptr(), d_weights.as_mut_ptr(),
                    m as i32, N as i32, K as i32, elementwise::TOP_K_GATING_SIGMOID_BIAS, 3.66)
            };
            assert_eq!(rc, 0, "top_k_gating(sigmoid, n=128) rc={rc}");
            gpu.sync();
            let mut h_idx = vec![0i32; m * K];
            let mut h_w = vec![0f32; m * K];
            d_indices.copy_to_host(&mut h_idx).expect("d2h indices");
            d_weights.copy_to_host(&mut h_w).expect("d2h weights");
            let mut bytes: Vec<u8> = h_idx.iter().flat_map(|i| (*i as u32).to_le_bytes()).collect();
            bytes.extend(i2_f32_bytes(&h_w));
            bytes
        });
        println!("  top_k_gating(sigmoid_bias, n=128 k=8) m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
}

// ---------------------------------------------------------------------------
// laiath_esimd_rms_norm_mt (f32) — T=8 SLM tree-reduce RMSNorm; the Inkling-2
// loop routes every `rms_rows` call (decode 1 x 2304, KV norm 8 x 128, prefill
// m x 2304) through it. Checks repeated identical-input launches are bit-exact
// (fixed round-robin chunk order, fixed thread-0 SLM reduce).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_rms_norm_mt_f32_inkling_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const EPS: f32 = 1e-6;
    for &(nrows, ncols) in &[(1usize, 2304usize), (8, 128), (64, 2304), (1, 2820)] {
        let n = nrows * ncols;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.000_137).sin() * 7.0).collect();
        let w: Vec<f32> = (0..ncols).map(|i| 1.0 + (i as f32 * 0.000_211).cos()).collect();
        let d_x = gpu.alloc::<f32>(n).expect("alloc x");
        let d_w = gpu.alloc::<f32>(ncols).expect("alloc w");
        // Output allocated ONCE, NOT zeroed — preserves residue for R2R.
        let d_dst = gpu.alloc::<f32>(n).expect("alloc dst");
        d_x.copy_from_host(&x).expect("h2d x");
        d_w.copy_from_host(&w).expect("h2d w");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm_mt(d_x.as_ptr(), d_w.as_ptr(), d_dst.as_mut_ptr(), nrows as i32, ncols as i32, EPS)
            };
            assert_eq!(rc, 0, "laiath_esimd_rms_norm_mt returned rc={rc}");
            let mut h_out = vec![0f32; n];
            d_dst.copy_to_host(&mut h_out).expect("d2h dst");
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  rms_norm_mt_f32 nrows={nrows} ncols={ncols}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
}

// ---------------------------------------------------------------------------
// laiath_q8_0_matvec_decode_m1_soa — Inkling-2 decode m=1 Q8_0 SOA matvec (S1 perf round 6, K-split +
// rows-per-thread, kernel_optimizer run s1p_decode4k_q8_matvec_r6). Covers the four routed shapes
// (1024/384/3072 x 2304, 2304 x 3072: small config KS 4 and large config KS 1), row tails (nrows < RPT
// takes the RPT 1 instantiation; nrows % RPT != 0; partial last work-group of the large config) and a
// fallback ncols (4096 -> aosparity, must be bit-equal to it). Per shape: bit-exact across R2R_RUNS
// launches with an unrelated dispatch between them; output words past nrows untouched (sentinel);
// every row within a reordering bound of the aosparity matvec and of a host f64 dot over the full K:
// |y - ref| <= 1e-4 * sum_k |s_b * q_k * x_k| (the reduction is reordered, not approximated).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q8_0_matvec_decode_m1_soa_inkling2_shapes() {
    use laiath_kernels::dequant::{laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd, laiath_q8_0_matvec_decode_m1_soa};
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const PAD: usize = 16;
    const SENT: u32 = 0x7fc0_dead;
    const REL_BOUND: f64 = 1e-4;
    let shapes: &[(&str, usize, usize)] = &[
        ("attn_q_gate", 1024, 2304),
        ("attn_kv", 384, 2304),
        ("attn_rel", 3072, 2304),
        ("attn_output", 2304, 3072),
        ("tail_rpt1", 1, 2304),
        ("tail_rpt1_3", 3, 3072),
        ("tail_small_mod4", 1023, 2304),
        ("tail_small_5", 5, 3072),
        ("tail_large_wg", 1537, 3072),
        ("tail_large_mod4", 2305, 2304),
        ("fallback_4096", 64, 4096),
    ];
    for &(name, nrows, ncols) in shapes {
        let nb = ncols / 32;
        let mut seed = 0x51e6_2026_1212u64 ^ ((nrows as u64) << 1) ^ ((ncols as u64) << 24);
        let mut unit = move || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let d: Vec<u16> = (0..nrows * nb).map(|_| half::f16::from_f32(0.02 / 127.0 * (0.25 + unit())).to_bits()).collect();
        let q: Vec<i8> = (0..nrows * ncols).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
        let xh: Vec<f32> = (0..ncols).map(|_| 4.0 * (2.0 * unit() - 1.0)).collect();
        let dd = gpu.alloc::<u16>(d.len()).expect("alloc scales");
        dd.copy_from_host(&d).expect("h2d scales");
        let dq = gpu.alloc::<i8>(q.len()).expect("alloc values");
        dq.copy_from_host(&q).expect("h2d values");
        let x = gpu.alloc::<f32>(ncols).expect("alloc x");
        x.copy_from_host(&xh).expect("h2d x");
        // Output allocated ONCE, NOT zeroed between runs (residue preserved); PAD sentinel words past nrows.
        let out = gpu.alloc::<f32>(nrows + PAD).expect("alloc out");
        out.copy_from_host(&vec![f32::from_bits(SENT); nrows + PAD]).expect("h2d sentinel");
        let refo = gpu.alloc::<f32>(nrows).expect("alloc ref");
        let mut last: Vec<f32> = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                laiath_q8_0_matvec_decode_m1_soa(dd.as_ptr() as *const u8, dq.as_ptr() as *const u8, x.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "[{name}] laiath_q8_0_matvec_decode_m1_soa rc={rc}");
            // Unrelated dispatch between target launches (perturbs EU/SLM residue).
            let rc = unsafe {
                laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(dd.as_ptr() as *const u8, dq.as_ptr() as *const u8, x.as_ptr(), refo.as_mut_ptr(), nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "[{name}] aosparity rc={rc}");
            gpu.sync();
            let mut h = vec![0f32; nrows + PAD];
            out.copy_to_host(&mut h).expect("d2h out");
            last = h.clone();
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        let bad_sent = last[nrows..].iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(bad_sent, 0, "[{name}] {bad_sent} output words past nrows were written");
        let mut r = vec![0f32; nrows];
        refo.copy_to_host(&mut r).expect("d2h ref");
        let (mut worst_ao, mut worst_ex, mut n_ne) = (0f64, 0f64, 0usize);
        for row in 0..nrows {
            let (mut exact, mut mag) = (0f64, 0f64);
            for k in 0..ncols {
                let s = half::f16::from_bits(d[row * nb + k / 32]).to_f32() as f64;
                let t = s * q[row * ncols + k] as f64 * xh[k] as f64;
                exact += t;
                mag += t.abs();
            }
            let y = last[row] as f64;
            assert!(y.is_finite(), "[{name}] row {row} not finite: {y}");
            let e_ao = (y - r[row] as f64).abs() / mag;
            let e_ex = (y - exact).abs() / mag;
            worst_ao = worst_ao.max(e_ao);
            worst_ex = worst_ex.max(e_ex);
            if last[row].to_bits() != r[row].to_bits() {
                n_ne += 1;
            }
            assert!(e_ao <= REL_BOUND, "[{name}] row {row}: |y-aosparity|/sum|t| = {e_ao:e} > {REL_BOUND:e} (y={y} ref={})", r[row]);
            assert!(e_ex <= REL_BOUND, "[{name}] row {row}: |y-exact|/sum|t| = {e_ex:e} > {REL_BOUND:e} (y={y} exact={exact})");
        }
        if ncols != 2304 && ncols != 3072 {
            assert_eq!(n_ne, 0, "[{name}] fallback ncols must be bit-equal to aosparity ({n_ne} rows differ)");
        }
        println!(
            "  q8_0_decode_m1_soa {name} nrows={nrows} ncols={ncols}: PASS (bit-exact x{R2R_RUNS}, sentinel ok, \
             max err/sum|t| vs aosparity {worst_ao:.3e}, vs f64 exact {worst_ex:.3e}, rows != aosparity {n_ne})"
        );
    }
    println!("*** PASS (laiath_q8_0_matvec_decode_m1_soa R2R + tolerance) ***");
}

// ---------------------------------------------------------------------------
// laiath_q8_0_matvec_decode_m_soa — Inkling-2 lockstep m-row Q8_0 SOA matvec (S4 perf round 3; m-row case of
// laiath_q8_0_matvec_decode_m1_soa in the same .cpp). Covers the four routed shapes plus row tails, at m 2, 3, 4,
// 5, 8, 16 (MJ 2 and MJ 4 kernels, full and partial m chunks). Per (shape, m): bit-exact across R2R_RUNS launches
// with an unrelated dispatch between them, output words past m*nrows untouched (sentinel), and every row
// bit-equal to the m1 kernel on that row.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_q8_0_matvec_decode_m_soa_inkling2_shapes() {
    use laiath_kernels::dequant::{laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd, laiath_q8_0_matvec_decode_m1_soa, laiath_q8_0_matvec_decode_m_soa};
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const PAD: usize = 64;
    const SENT: u32 = 0x7fc0_dead;
    const MMAX: usize = 16;
    let shapes: &[(&str, usize, usize)] = &[
        ("attn_q_gate", 3072, 2304),
        ("attn_kv", 1024, 2304),
        ("attn_rel", 384, 2304),
        ("attn_output", 2304, 3072),
        ("tail_rpt1", 1, 2304),
        ("tail_small_mod4", 1023, 2304),
        ("tail_large_wg", 1537, 3072),
    ];
    for &(name, nrows, ncols) in shapes {
        let nb = ncols / 32;
        let mut seed = 0x51e6_2026_1222u64 ^ ((nrows as u64) << 1) ^ ((ncols as u64) << 24);
        let mut unit = move || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let d: Vec<u16> = (0..nrows * nb).map(|_| half::f16::from_f32(0.02 / 127.0 * (0.25 + unit())).to_bits()).collect();
        let q: Vec<i8> = (0..nrows * ncols).map(|_| ((unit() * 256.0) as i32 - 128).clamp(-128, 127) as i8).collect();
        let xh: Vec<f32> = (0..MMAX * ncols).map(|_| 4.0 * (2.0 * unit() - 1.0)).collect();
        let dd = gpu.alloc::<u16>(d.len()).expect("alloc scales");
        dd.copy_from_host(&d).expect("h2d scales");
        let dq = gpu.alloc::<i8>(q.len()).expect("alloc values");
        dq.copy_from_host(&q).expect("h2d values");
        let (sp, vp) = (dd.as_ptr() as *const u8, dq.as_ptr() as *const u8);
        let x = gpu.alloc::<f32>(MMAX * ncols).expect("alloc x");
        x.copy_from_host(&xh).expect("h2d x");
        let r1 = gpu.alloc::<f32>(MMAX * nrows).expect("alloc m1 ref");
        for j in 0..MMAX {
            let rc = unsafe { laiath_q8_0_matvec_decode_m1_soa(sp, vp, x.as_ptr().add(j * ncols), r1.as_mut_ptr().add(j * nrows), nrows as i32, ncols as i32) };
            assert_eq!(rc, 0, "[{name}] m1 rc={rc}");
        }
        gpu.sync();
        let mut refh = vec![0f32; MMAX * nrows];
        r1.copy_to_host(&mut refh).expect("d2h m1 ref");
        let junk = gpu.alloc::<f32>(nrows).expect("alloc junk");
        for &m in &[2usize, 3, 4, 5, 8, 16] {
            // Output allocated once per m, NOT zeroed between runs; PAD sentinel words past m*nrows.
            let out = gpu.alloc::<f32>(m * nrows + PAD).expect("alloc out");
            out.copy_from_host(&vec![f32::from_bits(SENT); m * nrows + PAD]).expect("h2d sentinel");
            let mut last: Vec<f32> = Vec::new();
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let rc = unsafe { laiath_q8_0_matvec_decode_m_soa(sp, vp, x.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32) };
                assert_eq!(rc, 0, "[{name}] m={m} laiath_q8_0_matvec_decode_m_soa rc={rc}");
                // Unrelated dispatch between target launches (perturbs EU/SLM residue).
                let rc = unsafe { laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(sp, vp, x.as_ptr(), junk.as_mut_ptr(), nrows as i32, ncols as i32) };
                assert_eq!(rc, 0, "[{name}] aosparity rc={rc}");
                gpu.sync();
                let mut h = vec![0f32; m * nrows + PAD];
                out.copy_to_host(&mut h).expect("d2h out");
                last = h.clone();
                h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
            });
            let bad_sent = last[m * nrows..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(bad_sent, 0, "[{name}] m={m}: {bad_sent} output words past m*nrows were written");
            let nd = last[..m * nrows].iter().zip(&refh[..m * nrows]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(nd, 0, "[{name}] m={m}: {nd} outputs differ from the m1 kernel per row");
            println!("  q8_0_decode_m_soa {name} nrows={nrows} ncols={ncols} m={m}: PASS (bit-exact x{R2R_RUNS}, sentinel ok, == m1 per row)");
        }
    }
    println!("*** PASS (laiath_q8_0_matvec_decode_m_soa R2R + bitwise vs m1) ***");
}

// ---------------------------------------------------------------------------
// S1/perf t267: DFlash2 draft attention with the output-column split
// (`laiath_esimd_df2_draft_attn_split`, nsplit 2/4/8) — n = 3 ragged sessions
// (same set as r2r_df2_attn_nsess_h16_kv2_q8) and n = 1 via host scalars.
// Output never zeroed between runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_df2_draft_attn_split() {
    use laiath_kernels::attention;
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 128;
    const T: usize = 8;
    const SLACK: usize = 32;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (HD as f32).sqrt();
    let sess: [(usize, usize, usize); 3] = [(37, 0, 0), (2100, 53, 50), (2100, 0, 0)];
    let n = sess.len();
    let nt = n * T;
    let q = gqa6_r2r_bf16_pattern(NH * nt * HD, 0.000_137, 0.1);
    let kb = gqa6_r2r_bf16_pattern(NKV * nt * HD, 0.000_091, 0.7);
    let vb = gqa6_r2r_bf16_pattern(NKV * nt * HD, 0.000_067, 1.3);
    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    let d_kb = gpu.alloc::<u16>(kb.len()).expect("alloc k_blk");
    let d_vb = gpu.alloc::<u16>(vb.len()).expect("alloc v_blk");
    d_q.copy_from_host(&q).expect("h2d q");
    d_kb.copy_from_host(&kb).expect("h2d k_blk");
    d_vb.copy_from_host(&vb).expect("h2d v_blk");
    let mut caches = Vec::with_capacity(n);
    let mut params: Vec<i32> = Vec::with_capacity(4 * n);
    for (i, &(ctx, ws, cb)) in sess.iter().enumerate() {
        let cap = ctx - cb + SLACK;
        let k = gqa6_r2r_bf16_pattern(NKV * cap * HD, 0.000_053, i as f32);
        let v = gqa6_r2r_bf16_pattern(NKV * cap * HD, 0.000_041, i as f32 + 0.5);
        let d_k = gpu.alloc::<u16>(k.len()).expect("alloc k cache");
        let d_v = gpu.alloc::<u16>(v.len()).expect("alloc v cache");
        d_k.copy_from_host(&k).expect("h2d k cache");
        d_v.copy_from_host(&v).expect("h2d v cache");
        params.extend([ctx as i32, ws as i32, cb as i32, (cap * HD) as i32]);
        caches.push((d_k, d_v));
    }
    let kp: Vec<u64> = caches.iter().map(|c| c.0.as_ptr() as u64).collect();
    let vp: Vec<u64> = caches.iter().map(|c| c.1.as_ptr() as u64).collect();
    let d_kp = gpu.alloc::<u64>(n).expect("alloc k ptrs");
    let d_vp = gpu.alloc::<u64>(n).expect("alloc v ptrs");
    let d_par = gpu.alloc::<i32>(4 * n).expect("alloc params");
    d_kp.copy_from_host(&kp).expect("h2d k ptrs");
    d_vp.copy_from_host(&vp).expect("h2d v ptrs");
    d_par.copy_from_host(&params).expect("h2d params");
    let d_out = gpu.alloc::<f32>(NH * nt * HD).expect("alloc out");
    let (ctx1, ws1, cb1) = sess[1];
    let cap1 = ctx1 - cb1 + SLACK;
    let d_out1 = gpu.alloc::<f32>(NH * nt * HD).expect("alloc out1");
    for ns in [2i32, 4, 8] {
        println!("  df2_draft_attn_split nsplit={ns} n={n} sessions={sess:?}");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_df2_draft_attn_split(
                    d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                    n as i32, T as i32, NH as i32, NKV as i32, HD as i32, scale,
                    d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                    d_par.as_ptr(), 0, 0, 0, 0, ns,
                )
            };
            assert_eq!(rc, 0, "df2_draft_attn_split n=3 nsplit={ns} rc={rc}");
            gpu.sync();
            let mut h = vec![0f32; NH * nt * HD];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|x| x.is_finite()), "non-finite output");
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        // n = 1 on the 2100/53/50 cache (pointer entry 1 of the arrays, i.e. a
        // non-zero offset into a device pointer table, as the engine passes it).
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_df2_draft_attn_split(
                    d_q.as_ptr(), d_out1.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                    1, T as i32, NH as i32, NKV as i32, HD as i32, scale,
                    (d_kp.as_ptr() as *const *const u16).add(1), (d_vp.as_ptr() as *const *const u16).add(1),
                    std::ptr::null(), ctx1 as i32, ws1 as i32, cb1 as i32, (cap1 * HD) as i32, ns,
                )
            };
            assert_eq!(rc, 0, "df2_draft_attn_split n=1 nsplit={ns} rc={rc}");
            gpu.sync();
            let mut h = vec![0f32; NH * T * HD];
            d_out1.copy_to_host(&mut h).expect("d2h out1");
            assert!(h.iter().all(|x| x.is_finite()), "non-finite output");
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
    }
    drop(caches);
    println!("*** PASS (laiath_esimd_df2_draft_attn_split nsplit 2/4/8 R2R n=3 + n=1, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// S1/perf t276: split-KV DFlash2 draft attention
// (`laiath_esimd_df2_draft_attn_splitkv`, two launches: per-chunk partials in a
// shared scratch + merge) — same session set as r2r_df2_draft_attn_split
// (n = 3 ragged, incl. a loose win_start with fully window-hidden chunks) and
// n = 1 via host scalars, per (nsplit, kv_chunk_tiles). Output never zeroed
// between runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_df2_draft_attn_splitkv() {
    use laiath_kernels::attention;
    const NH: usize = 16;
    const NKV: usize = 2;
    const HD: usize = 128;
    const T: usize = 8;
    const SLACK: usize = 32;

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (HD as f32).sqrt();
    let sess: [(usize, usize, usize); 3] = [(37, 0, 0), (2100, 53, 50), (2100, 0, 0)];
    let n = sess.len();
    let nt = n * T;
    let q = gqa6_r2r_bf16_pattern(NH * nt * HD, 0.000_137, 0.1);
    let kb = gqa6_r2r_bf16_pattern(NKV * nt * HD, 0.000_091, 0.7);
    let vb = gqa6_r2r_bf16_pattern(NKV * nt * HD, 0.000_067, 1.3);
    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    let d_kb = gpu.alloc::<u16>(kb.len()).expect("alloc k_blk");
    let d_vb = gpu.alloc::<u16>(vb.len()).expect("alloc v_blk");
    d_q.copy_from_host(&q).expect("h2d q");
    d_kb.copy_from_host(&kb).expect("h2d k_blk");
    d_vb.copy_from_host(&vb).expect("h2d v_blk");
    let mut caches = Vec::with_capacity(n);
    let mut params: Vec<i32> = Vec::with_capacity(4 * n);
    for (i, &(ctx, ws, cb)) in sess.iter().enumerate() {
        let cap = ctx - cb + SLACK;
        let k = gqa6_r2r_bf16_pattern(NKV * cap * HD, 0.000_053, i as f32);
        let v = gqa6_r2r_bf16_pattern(NKV * cap * HD, 0.000_041, i as f32 + 0.5);
        let d_k = gpu.alloc::<u16>(k.len()).expect("alloc k cache");
        let d_v = gpu.alloc::<u16>(v.len()).expect("alloc v cache");
        d_k.copy_from_host(&k).expect("h2d k cache");
        d_v.copy_from_host(&v).expect("h2d v cache");
        params.extend([ctx as i32, ws as i32, cb as i32, (cap * HD) as i32]);
        caches.push((d_k, d_v));
    }
    let kp: Vec<u64> = caches.iter().map(|c| c.0.as_ptr() as u64).collect();
    let vp: Vec<u64> = caches.iter().map(|c| c.1.as_ptr() as u64).collect();
    let d_kp = gpu.alloc::<u64>(n).expect("alloc k ptrs");
    let d_vp = gpu.alloc::<u64>(n).expect("alloc v ptrs");
    let d_par = gpu.alloc::<i32>(4 * n).expect("alloc params");
    d_kp.copy_from_host(&kp).expect("h2d k ptrs");
    d_vp.copy_from_host(&vp).expect("h2d v ptrs");
    d_par.copy_from_host(&params).expect("h2d params");
    let d_out = gpu.alloc::<f32>(NH * nt * HD).expect("alloc out");
    let (ctx1, ws1, cb1) = sess[1];
    let cap1 = ctx1 - cb1 + SLACK;
    let d_out1 = gpu.alloc::<f32>(NH * nt * HD).expect("alloc out1");
    for (ns, tpc) in [(1i32, 4i32), (2, 4), (1, 1), (1, 8)] {
        println!("  df2_draft_attn_splitkv nsplit={ns} kv_chunk_tiles={tpc} n={n} sessions={sess:?}");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_df2_draft_attn_splitkv(
                    d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                    n as i32, T as i32, NH as i32, NKV as i32, HD as i32, scale,
                    d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                    d_par.as_ptr(), 0, 0, 0, 0, ns, tpc,
                )
            };
            assert_eq!(rc, 0, "df2_draft_attn_splitkv n=3 {ns}/{tpc} rc={rc}");
            gpu.sync();
            let mut h = vec![0f32; NH * nt * HD];
            d_out.copy_to_host(&mut h).expect("d2h out");
            assert!(h.iter().all(|x| x.is_finite()), "non-finite output");
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_df2_draft_attn_splitkv(
                    d_q.as_ptr(), d_out1.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                    1, T as i32, NH as i32, NKV as i32, HD as i32, scale,
                    (d_kp.as_ptr() as *const *const u16).add(1), (d_vp.as_ptr() as *const *const u16).add(1),
                    std::ptr::null(), ctx1 as i32, ws1 as i32, cb1 as i32, (cap1 * HD) as i32, ns, tpc,
                )
            };
            assert_eq!(rc, 0, "df2_draft_attn_splitkv n=1 {ns}/{tpc} rc={rc}");
            gpu.sync();
            let mut h = vec![0f32; NH * T * HD];
            d_out1.copy_to_host(&mut h).expect("d2h out1");
            assert!(h.iter().all(|x| x.is_finite()), "non-finite output");
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
    }
    drop(caches);
    println!("*** PASS (laiath_esimd_df2_draft_attn_splitkv R2R n=3 + n=1, {R2R_RUNS} runs) ***");
}

// ---------------------------------------------------------------------------
// S1/perf t267: laiath_topk_rows_k16 (DFlash2 draft selector top-16), m = 7
// rows at vocab 248320 with heavy ties (quantized values) and one row with
// NaN / -inf entries. Output buffers never zeroed between runs.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_topk_rows_k16() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const N: usize = 248320;
    const M: usize = 7;
    const K: usize = 16;
    let mut logits: Vec<f32> = (0..N * M)
        .map(|i| (((i as f32) * 0.000_091).sin() * 3.0 * 4.0).round() / 4.0)
        .collect();
    for i in (6 * N..7 * N).step_by(13) { logits[i] = f32::NAN; }
    for i in (6 * N + 5..7 * N).step_by(17) { logits[i] = f32::NEG_INFINITY; }
    let d_logits = gpu.alloc::<f32>(N * M).expect("alloc logits");
    d_logits.copy_from_host(&logits).expect("h2d logits");
    let d_ids = gpu.alloc::<i32>(M * K).expect("alloc ids");
    let d_val = gpu.alloc::<f32>(M * K).expect("alloc vals");
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_topk_rows_k16(d_logits.as_ptr(), N as i32, K as i32, d_ids.as_mut_ptr(), d_val.as_mut_ptr(), M as i32)
        };
        assert_eq!(rc, 0, "laiath_topk_rows_k16 rc={rc}");
        let mut ids = vec![0i32; M * K];
        let mut val = vec![0f32; M * K];
        d_ids.copy_to_host(&mut ids).expect("d2h ids");
        d_val.copy_to_host(&mut val).expect("d2h vals");
        let mut bytes = Vec::with_capacity(M * K * 8);
        for &id in &ids { bytes.extend_from_slice(&(id as u32).to_le_bytes()); }
        for &v in &val { bytes.extend_from_slice(&v.to_bits().to_le_bytes()); }
        bytes
    });
    println!("*** PASS (laiath_topk_rows_k16 R2R, {R2R_RUNS} runs) ***");
}

// --------------------------------------------------------------------------
// KB1 + KB2 (task 12-12-bonsai27b-batch-decode): N-session x M-row f32 GDN
// (`laiath_esimd_gated_delta_net_verify_f32_batch_n`) and f32 conv1d+SiLU
// (`laiath_conv1d_decode_silu_batch_n`) of the batched rotated route, Bonsai
// 27B shape (48 v-heads x 128 x 128, conv C = 10240), ragged seq_q with M = 1
// and M = 8 sessions, per-token snapshots on (one null entry per kernel).
// Each run resets the live states only; dst / out and the snapshot pools keep
// the previous run's residue. Bytes = dst | snapshots | states | out | rows |
// windows, bit-exact across R2R_RUNS interleaved launches.
// --------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rot_batch_n_gdn_conv_f32_r2r() {
    use laiath_kernels::gated_delta_net as gdn;
    let gpu = GpuDevice::init().expect("GPU init");
    const NV: usize = 48;
    const NQK: usize = 16;
    const D: usize = 128;
    const C: usize = 10240;
    let seq: [usize; 5] = [1, 8, 3, 1, 5];
    let n = seq.len();
    let rows: usize = seq.iter().sum();
    let m_cap = 8usize;
    let tok = NV * D;
    let st = tok * D;
    let cs = C * 3;
    let mut cum = vec![0i32; n + 1];
    for b in 0..n {
        cum[b + 1] = cum[b] + seq[b] as i32;
    }
    let seq_i: Vec<i32> = seq.iter().map(|&m| m as i32).collect();

    let mut s = 0x5EED_4B42u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let up = |h: &[f32]| {
        let d = gpu.alloc::<f32>(h.len()).expect("alloc");
        d.copy_from_host(h).expect("h2d");
        d
    };
    let q: Vec<f32> = (0..rows * tok).map(|_| 2.0 * rnd() - 1.0).collect();
    let k: Vec<f32> = (0..rows * tok).map(|_| 2.0 * rnd() - 1.0).collect();
    let v: Vec<f32> = (0..rows * tok).map(|_| 4.0 * rnd() - 2.0).collect();
    let g: Vec<f32> = (0..rows * NV).map(|_| -2.0 * rnd()).collect();
    let beta: Vec<f32> = (0..rows * NV).map(|_| 0.05 + 0.9 * rnd()).collect();
    let gdn_st0: Vec<f32> = (0..n * st).map(|_| 0.2 * rnd() - 0.1).collect();
    let x: Vec<f32> = (0..rows * C).map(|_| 4.0 * rnd() - 2.0).collect();
    let w: Vec<f32> = (0..C * 4).map(|_| rnd() - 0.5).collect();
    let conv_st0: Vec<f32> = (0..n * cs).map(|_| 4.0 * rnd() - 2.0).collect();
    let (d_q, d_k, d_v, d_g, d_b) = (up(&q), up(&k), up(&v), up(&g), up(&beta));
    let (d_x, d_w) = (up(&x), up(&w));
    let d_gst = up(&gdn_st0);
    let d_cst = up(&conv_st0);
    let d_snap = up(&vec![f32::NAN; n * m_cap * st]);
    let d_rows = up(&vec![f32::NAN; n * m_cap * cs]);
    let d_dst = up(&vec![f32::NAN; rows * tok]);
    let d_out = up(&vec![f32::NAN; rows * C]);
    let ptrs = |v: Vec<u64>| {
        let d = gpu.alloc::<u64>(v.len()).expect("alloc");
        d.copy_from_host(&v).expect("h2d");
        d
    };
    // Session b -> slot n-1-b; session 3 has no snapshot (GDN), session 2 no rows (conv).
    let gst_p = ptrs((0..n).map(|b| unsafe { d_gst.as_mut_ptr().add((n - 1 - b) * st) } as u64).collect());
    let snap_p = ptrs((0..n).map(|b| if b == 3 { 0 } else { (unsafe { d_snap.as_mut_ptr().add((n - 1 - b) * m_cap * st) }) as u64 }).collect());
    let cst_p = ptrs((0..n).map(|b| unsafe { d_cst.as_mut_ptr().add((n - 1 - b) * cs) } as u64).collect());
    let rows_p = ptrs((0..n).map(|b| if b == 2 { 0 } else { (unsafe { d_rows.as_mut_ptr().add((n - 1 - b) * m_cap * cs) }) as u64 }).collect());
    let d_seq = gpu.alloc::<i32>(n).expect("alloc");
    d_seq.copy_from_host(&seq_i).expect("h2d");
    let d_cum = gpu.alloc::<i32>(n + 1).expect("alloc");
    d_cum.copy_from_host(&cum).expect("h2d");

    let bytes_of = |d: &laiath_kernels::gpu::DeviceBuffer<f32>, out: &mut Vec<u8>| {
        let mut h = vec![0f32; d.len()];
        d.copy_to_host(&mut h).expect("d2h");
        out.extend(h.iter().flat_map(|f| f.to_bits().to_le_bytes()));
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        d_gst.copy_from_host(&gdn_st0).expect("reset gdn state");
        d_cst.copy_from_host(&conv_st0).expect("reset conv state");
        let rc = unsafe {
            elementwise::laiath_conv1d_decode_silu_batch_n(
                cst_p.as_ptr() as *const *mut f32, rows_p.as_ptr() as *const *mut f32, d_x.as_ptr(), d_w.as_ptr(),
                d_out.as_mut_ptr(), d_seq.as_ptr(), d_cum.as_ptr(), n as i32, C as i32)
        };
        assert_eq!(rc, 0, "conv batch_n rc={rc}");
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_b.as_ptr(),
                gst_p.as_ptr() as *const *mut f32, snap_p.as_ptr() as *const *mut f32, d_dst.as_mut_ptr(),
                d_seq.as_ptr(), d_cum.as_ptr(), n as i32, NV as i32, NQK as i32, D as i32, D as i32,
                1.0f32 / (D as f32).sqrt())
        };
        assert_eq!(rc, 0, "gdn batch_n rc={rc}");
        gpu.sync();
        let mut out = Vec::new();
        bytes_of(&d_dst, &mut out);
        bytes_of(&d_snap, &mut out);
        bytes_of(&d_gst, &mut out);
        bytes_of(&d_out, &mut out);
        bytes_of(&d_rows, &mut out);
        bytes_of(&d_cst, &mut out);
        out
    });
    println!("  rot batch_n GDN+conv f32 seq={seq:?}: PASS (bit-exact across {R2R_RUNS} runs)");
}

// --------------------------------------------------------------------------
// t269 (task 12-12-bonsai27b-batch-decode): zero-copy live row,
// `laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal` with
// state_ptrs[b] ALIASED onto snapshot row c_b of session b's own pool slot
// (Bonsai 27B GDN shape, N = 4 verify-like seq_q, one session with a null
// snapshot entry keeping its own state slot). Each run re-seeds the live rows
// and the null session's state only; dst and the other pool rows keep the
// previous run's residue. Bytes = dst | pool | state, bit-exact across runs.
// --------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rot_batch_n_gdn_skipfinal_alias_r2r() {
    use laiath_kernels::gated_delta_net as gdn;
    let gpu = GpuDevice::init().expect("GPU init");
    const NV: usize = 48;
    const NQK: usize = 16;
    const D: usize = 128;
    let seq: [usize; 4] = [3, 2, 3, 1];
    let alias: [usize; 4] = [1, 2, 0, 0]; // live row per session (row 2 >= m for session 1)
    let n = seq.len();
    let rows: usize = seq.iter().sum();
    let m_cap = 3usize;
    let tok = NV * D;
    let st = tok * D;
    let mut cum = vec![0i32; n + 1];
    for b in 0..n {
        cum[b + 1] = cum[b] + seq[b] as i32;
    }
    let seq_i: Vec<i32> = seq.iter().map(|&m| m as i32).collect();
    let mut s = 0x5EED_4B69u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let up = |h: &[f32]| {
        let d = gpu.alloc::<f32>(h.len()).expect("alloc");
        d.copy_from_host(h).expect("h2d");
        d
    };
    let q: Vec<f32> = (0..rows * tok).map(|_| 2.0 * rnd() - 1.0).collect();
    let k: Vec<f32> = (0..rows * tok).map(|_| 2.0 * rnd() - 1.0).collect();
    let v: Vec<f32> = (0..rows * tok).map(|_| 4.0 * rnd() - 2.0).collect();
    let g: Vec<f32> = (0..rows * NV).map(|_| -2.0 * rnd()).collect();
    let beta: Vec<f32> = (0..rows * NV).map(|_| 0.05 + 0.9 * rnd()).collect();
    let st0: Vec<f32> = (0..n * st).map(|_| 0.2 * rnd() - 0.1).collect();
    let (d_q, d_k, d_v, d_g, d_b) = (up(&q), up(&k), up(&v), up(&g), up(&beta));
    let d_pool = up(&vec![f32::NAN; n * m_cap * st]);
    let d_gst = up(&vec![f32::NAN; n * st]);
    let d_dst = up(&vec![f32::NAN; rows * tok]);
    let ptrs = |v: Vec<u64>| {
        let d = gpu.alloc::<u64>(v.len()).expect("alloc");
        d.copy_from_host(&v).expect("h2d");
        d
    };
    // Session b -> slot n-1-b; session 3 has no snapshot (keeps its state slot, final store on).
    let live = |b: usize| ((n - 1 - b) * m_cap + alias[b]) * st;
    let gst_p = ptrs((0..n).map(|b| unsafe {
        if b == 3 { d_gst.as_mut_ptr().add((n - 1 - b) * st) } else { d_pool.as_mut_ptr().add(live(b)) }
    } as u64).collect());
    let snap_p = ptrs((0..n).map(|b| if b == 3 { 0 } else { (unsafe { d_pool.as_mut_ptr().add((n - 1 - b) * m_cap * st) }) as u64 }).collect());
    let d_seq = gpu.alloc::<i32>(n).expect("alloc");
    d_seq.copy_from_host(&seq_i).expect("h2d");
    let d_cum = gpu.alloc::<i32>(n + 1).expect("alloc");
    d_cum.copy_from_host(&cum).expect("h2d");
    let bytes_of = |d: &laiath_kernels::gpu::DeviceBuffer<f32>, out: &mut Vec<u8>| {
        let mut h = vec![0f32; d.len()];
        d.copy_to_host(&mut h).expect("d2h");
        out.extend(h.iter().flat_map(|f| f.to_bits().to_le_bytes()));
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        // Re-seed each live row (pool-resident) and the null session's state slot.
        let mut hp = vec![0f32; n * m_cap * st];
        d_pool.copy_to_host(&mut hp).expect("d2h pool");
        let mut hs = vec![f32::NAN; n * st];
        for b in 0..n {
            if b == 3 {
                hs[(n - 1 - b) * st..(n - b) * st].copy_from_slice(&st0[b * st..(b + 1) * st]);
            } else {
                hp[live(b)..live(b) + st].copy_from_slice(&st0[b * st..(b + 1) * st]);
            }
        }
        d_pool.copy_from_host(&hp).expect("seed live rows");
        d_gst.copy_from_host(&hs).expect("seed state");
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_b.as_ptr(),
                gst_p.as_ptr() as *const *mut f32, snap_p.as_ptr() as *const *mut f32, d_dst.as_mut_ptr(),
                d_seq.as_ptr(), d_cum.as_ptr(), n as i32, NV as i32, NQK as i32, D as i32, D as i32,
                1.0f32 / (D as f32).sqrt())
        };
        assert_eq!(rc, 0, "gdn skipfinal rc={rc}");
        gpu.sync();
        let mut out = Vec::new();
        bytes_of(&d_dst, &mut out);
        bytes_of(&d_pool, &mut out);
        bytes_of(&d_gst, &mut out);
        out
    });
    println!("  rot batch_n GDN skipfinal aliased seq={seq:?} alias={alias:?}: PASS (bit-exact across {R2R_RUNS} runs)");
}

// --------------------------------------------------------------------------
// t309 (kernel-design/gdn-deferred-replay.md 6): deferred-replay GDN entry
// `laiath_esimd_gated_delta_net_verify_f32_batch_n_replay`. One run = 8 verify
// rounds over 4 sessions (alternating pend parity, seeded random accepts) then
// one materialize. States are re-seeded per run; dst and both pend buffers keep
// the previous run's residue. Bytes = per-round dst | final states | pend[0..2].
// --------------------------------------------------------------------------
#[allow(dead_code)]
mod gdn_replay_fx {
    include!("fixtures/gdn_replay_fixture.rs");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rot_batch_n_gdn_replay_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    let setup = gdn_replay_fx::R2rSetup::new(&gpu, 0x3092);
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || setup.run(&gpu));
    println!("*** PASS rot_batch_n_gdn_replay_r2r ({R2R_RUNS} runs bit-exact) ***");
}

// --------------------------------------------------------------------------
// KB4 + KB5 (task 12-12-bonsai27b-batch-decode, t37): multi-row f32
// `laiath_qkv_split_expand_m` and `laiath_matvec_f32_m` (Bonsai alpha/beta
// [48 x 5120] K-split path, plus a scalar-path [37 x 255] shape), m = 17 rows,
// one launch each per run. Outputs are NOT reset between runs; bytes =
// q | k | v | alpha | scalar-out, bit-exact across R2R_RUNS interleaved runs.
// --------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rot_batch_qkv_split_matvec_f32_m_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    const NV: usize = 48;
    const NQK: usize = 16;
    const D: usize = 128;
    const H: usize = 5120;
    let m = 17usize;
    let qkv_dim = 2 * NQK * D + NV * D;
    let o = NV * D;
    let (sr, sc) = (37usize, 255usize);
    let mut s = 0x5EED_4B45u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let up = |h: &[f32]| {
        let d = gpu.alloc::<f32>(h.len()).expect("alloc");
        d.copy_from_host(h).expect("h2d");
        d
    };
    let qkv: Vec<f32> = (0..m * qkv_dim).map(|_| 4.0 * rnd() - 2.0).collect();
    let w: Vec<f32> = (0..NV * H).map(|_| rnd() - 0.5).collect();
    let x: Vec<f32> = (0..m * H).map(|_| 4.0 * rnd() - 2.0).collect();
    let w2: Vec<f32> = (0..sr * sc).map(|_| rnd() - 0.5).collect();
    let x2: Vec<f32> = (0..m * sc).map(|_| 4.0 * rnd() - 2.0).collect();
    let (d_qkv, d_w, d_x, d_w2, d_x2) = (up(&qkv), up(&w), up(&x), up(&w2), up(&x2));
    let (d_q, d_k, d_v) = (up(&vec![f32::NAN; m * o]), up(&vec![f32::NAN; m * o]), up(&vec![f32::NAN; m * o]));
    let d_a = up(&vec![f32::NAN; m * NV]);
    let d_y2 = up(&vec![f32::NAN; m * sr]);
    let bytes_of = |d: &laiath_kernels::gpu::DeviceBuffer<f32>, out: &mut Vec<u8>| {
        let mut h = vec![0f32; d.len()];
        d.copy_to_host(&mut h).expect("d2h");
        out.extend(h.iter().flat_map(|f| f.to_bits().to_le_bytes()));
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_qkv_split_expand_m(d_qkv.as_ptr(), d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(),
                NQK as i32, NV as i32, D as i32, m as i32)
        };
        assert_eq!(rc, 0, "qkv_split_expand_m rc={rc}");
        let rc = unsafe { elementwise::laiath_matvec_f32_m(d_w.as_ptr(), d_x.as_ptr(), d_a.as_mut_ptr(), m as i32, NV as i32, H as i32) };
        assert_eq!(rc, 0, "matvec_f32_m ksplit rc={rc}");
        let rc = unsafe { elementwise::laiath_matvec_f32_m(d_w2.as_ptr(), d_x2.as_ptr(), d_y2.as_mut_ptr(), m as i32, sr as i32, sc as i32) };
        assert_eq!(rc, 0, "matvec_f32_m scalar rc={rc}");
        gpu.sync();
        let mut out = Vec::new();
        bytes_of(&d_q, &mut out);
        bytes_of(&d_k, &mut out);
        bytes_of(&d_v, &mut out);
        bytes_of(&d_a, &mut out);
        bytes_of(&d_y2, &mut out);
        out
    });
    println!("  KB4/KB5 qkv_split_expand_m + matvec_f32_m m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
}

// --------------------------------------------------------------------------
// S4 perf round 7 (C2 guard): `laiath_matvec_f32_m` at ncols == 64 (m-row t2d body,
// inkling2 MessageGate forget/gain 2304 x 64) with m = 4 and m = 8, plus a
// partial-thread 259 x 64 shape (tokens >= 1 take the scalar store), aligned
// output. Outputs are not reset between runs; bit-exact across R2R_RUNS runs.
// --------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rot_batch_matvec_f32_m_ncols64_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    const NC: usize = 64;
    let mut s = 0x5EED_0764u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let up = |h: &[f32]| {
        let d = gpu.alloc::<f32>(h.len()).expect("alloc");
        d.copy_from_host(h).expect("h2d");
        d
    };
    let cases: Vec<(usize, usize)> = vec![(2304, 4), (2304, 8), (259, 8)];
    let bufs: Vec<_> = cases
        .iter()
        .map(|&(nrows, m)| {
            let w: Vec<f32> = (0..nrows * NC).map(|_| rnd() - 0.5).collect();
            let x: Vec<f32> = (0..m * NC).map(|_| 4.0 * rnd() - 2.0).collect();
            (up(&w), up(&x), up(&vec![f32::NAN; m * nrows]))
        })
        .collect();
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let mut out = Vec::new();
        for (&(nrows, m), (d_w, d_x, d_y)) in cases.iter().zip(&bufs) {
            let rc = unsafe { elementwise::laiath_matvec_f32_m(d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), m as i32, nrows as i32, NC as i32) };
            assert_eq!(rc, 0, "matvec_f32_m ncols64 rc={rc}");
        }
        gpu.sync();
        for (_, _, d_y) in &bufs {
            let mut h = vec![0f32; d_y.len()];
            d_y.copy_to_host(&mut h).expect("d2h");
            out.extend(h.iter().flat_map(|f| f.to_bits().to_le_bytes()));
        }
        out
    });
    println!("  R7 C2 matvec_f32_m ncols64 {cases:?}: PASS (bit-exact across {R2R_RUNS} runs)");
}

// --------------------------------------------------------------------------
// t265 glue Stages 2 + 3 (task 12-12-bonsai27b-batch-decode): `laiath_matvec_f32_m2`
// (GDN alpha + beta [48 x 5120] in one launch, K-split path, plus a scalar-fallback
// [37 x 255] shape) and the fused add+RMSNorm+rotate entries
// `laiath_fused_add_rms_norm_bf16_f32out_rot` / `..._f32add_bf16_f32out_rot`
// (hidden 5120, rows 12 and 64). Outputs are poisoned ONCE and never reset; the
// in-place hidden is re-uploaded from the same host copy before each run so every
// run sees the same input. Bytes = every output, bit-exact across R2R_RUNS runs.
// --------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rot_batch_glue_m2_add_norm_rot_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    const NV: usize = 48;
    const H: usize = 5120;
    let mut s = 0x5EED_7265u64;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let up = |h: &[f32]| {
        let d = gpu.alloc::<f32>(h.len()).expect("alloc");
        d.copy_from_host(h).expect("h2d");
        d
    };
    let up16 = |h: &[u16]| {
        let d = gpu.alloc::<u16>(h.len()).expect("alloc u16");
        d.copy_from_host(h).expect("h2d u16");
        d
    };
    let bytes_of = |d: &laiath_kernels::gpu::DeviceBuffer<f32>, out: &mut Vec<u8>| {
        let mut h = vec![0f32; d.len()];
        d.copy_to_host(&mut h).expect("d2h");
        out.extend(h.iter().flat_map(|f| f.to_bits().to_le_bytes()));
    };
    let bytes16 = |d: &laiath_kernels::gpu::DeviceBuffer<u16>, out: &mut Vec<u8>| {
        let mut h = vec![0u16; d.len()];
        d.copy_to_host(&mut h).expect("d2h u16");
        out.extend(h.iter().flat_map(|v| v.to_le_bytes()));
    };

    // Stage 3: matvec_f32_m2.
    let m = 12usize;
    let (sr, sc) = (37usize, 255usize);
    let wa: Vec<f32> = (0..NV * H).map(|_| rnd() - 0.5).collect();
    let wb: Vec<f32> = (0..NV * H).map(|_| rnd() - 0.5).collect();
    let x: Vec<f32> = (0..m * H).map(|_| 4.0 * rnd() - 2.0).collect();
    let wa2: Vec<f32> = (0..sr * sc).map(|_| rnd() - 0.5).collect();
    let wb2: Vec<f32> = (0..sr * sc).map(|_| rnd() - 0.5).collect();
    let x2: Vec<f32> = (0..m * sc).map(|_| 4.0 * rnd() - 2.0).collect();
    let (d_wa, d_wb, d_x, d_wa2, d_wb2, d_x2) = (up(&wa), up(&wb), up(&x), up(&wa2), up(&wb2), up(&x2));
    let (d_ya, d_yb) = (up(&vec![f32::NAN; m * NV]), up(&vec![f32::NAN; m * NV]));
    let (d_ya2, d_yb2) = (up(&vec![f32::NAN; m * sr]), up(&vec![f32::NAN; m * sr]));
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe {
            elementwise::laiath_matvec_f32_m2(d_wa.as_ptr(), d_wb.as_ptr(), d_x.as_ptr(), d_ya.as_mut_ptr(), d_yb.as_mut_ptr(),
                m as i32, NV as i32, H as i32)
        };
        assert_eq!(rc, 0, "matvec_f32_m2 ksplit rc={rc}");
        let rc = unsafe {
            elementwise::laiath_matvec_f32_m2(d_wa2.as_ptr(), d_wb2.as_ptr(), d_x2.as_ptr(), d_ya2.as_mut_ptr(), d_yb2.as_mut_ptr(),
                m as i32, sr as i32, sc as i32)
        };
        assert_eq!(rc, 0, "matvec_f32_m2 scalar rc={rc}");
        gpu.sync();
        let mut out = Vec::new();
        for d in [&d_ya, &d_yb, &d_ya2, &d_yb2] {
            bytes_of(d, &mut out);
        }
        out
    });
    println!("  t265 matvec_f32_m2 m={m}: PASS (bit-exact across {R2R_RUNS} runs)");

    // Stage 2: fused add+RMSNorm+rotate, both entries.
    let bf = |v: f32| (v.to_bits() >> 16) as u16;
    let w: Vec<f32> = (0..H).map(|_| 0.5 + rnd()).collect();
    let signs: Vec<f32> = (0..H).map(|_| if rnd() < 0.5 { 1.0 } else { -1.0 }).collect();
    let (d_w, d_s) = (up(&w), up(&signs));
    for rows in [12usize, 64] {
        let n = rows * H;
        let h0: Vec<u16> = (0..n).map(|_| bf(8.0 * rnd() - 4.0)).collect();
        let a16: Vec<u16> = (0..n).map(|_| bf(2.0 * rnd() - 1.0)).collect();
        let af: Vec<f32> = (0..n).map(|_| 2.0 * rnd() - 1.0).collect();
        let (d_h, d_a16, d_af) = (up16(&h0), up16(&a16), up(&af));
        let (d_out, d_ab) = (up16(&vec![0x7FC1u16; n]), up16(&vec![0x7FC1u16; n]));
        let (d_f, d_rot) = (up(&vec![f32::NAN; n]), up(&vec![f32::NAN; n]));
        for f32add in [false, true] {
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                d_h.copy_from_host(&h0).expect("reset hidden");
                let rc = unsafe {
                    if f32add {
                        elementwise::laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(d_h.as_mut_ptr(), d_af.as_ptr(), d_w.as_ptr(),
                            d_out.as_mut_ptr(), d_f.as_mut_ptr(), d_ab.as_mut_ptr(), d_rot.as_mut_ptr(), d_s.as_ptr(), rows as i32, H as i32, 1e-6)
                    } else {
                        elementwise::laiath_fused_add_rms_norm_bf16_f32out_rot(d_h.as_mut_ptr(), d_a16.as_ptr(), d_w.as_ptr(),
                            d_out.as_mut_ptr(), d_f.as_mut_ptr(), d_rot.as_mut_ptr(), d_s.as_ptr(), rows as i32, H as i32, 1e-6)
                    }
                };
                assert_eq!(rc, 0, "add_norm_rot f32add={f32add} rows={rows} rc={rc}");
                gpu.sync();
                let mut out = Vec::new();
                bytes16(&d_h, &mut out);
                bytes16(&d_out, &mut out);
                if f32add {
                    bytes16(&d_ab, &mut out);
                }
                bytes_of(&d_f, &mut out);
                bytes_of(&d_rot, &mut out);
                out
            });
            println!("  t265 add_norm_rot f32add={f32add} rows={rows}: PASS (bit-exact across {R2R_RUNS} runs)");
        }
    }
}

// t253: grouped-rows nsess decode SDP (`..._v2_lgrf_paged_nsess_rows`), fused verify layout
// (4 sessions x R rows, attend pos_i + j + 1, shared pool / table / cs per session) at
// 8K-class ctx (pos 8180 cs 256 and 8190 straddling 8192 with cs 512) plus short ctx
// (pos 126 straddling 128, pos 2100). dst and part_* are NaN-prefilled ONCE and never reset.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_sdp_nsess_rows_verify_layout() {
    use laiath_kernels::attention;
    const NQ: usize = 24;
    const NKV: usize = 4;
    const HD: usize = 256;
    const PAGE: usize = 64;
    const POOL_PAGES: usize = 256;
    const TABLE_PAGES: usize = 160;
    const STRIDE: usize = 64 * NQ;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let pos: [i32; 4] = [8180, 8190, 126, 2100];
    let mut s = 0x2533_0001u64;
    let mut f = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((s >> 40) as f32) / 16_777_216.0 - 0.5) * 0.5
    };
    let pool = POOL_PAGES * PAGE * NKV * HD;
    let hk: Vec<u16> = (0..pool).map(|_| half::bf16::from_f32(f()).to_bits()).collect();
    let hv: Vec<u16> = (0..pool).map(|_| half::bf16::from_f32(f()).to_bits()).collect();
    let d_k = gpu.alloc::<u16>(pool).unwrap();
    d_k.copy_from_host(&hk).unwrap();
    let d_v = gpu.alloc::<u16>(pool).unwrap();
    d_v.copy_from_host(&hv).unwrap();
    let d_tables: Vec<_> = (0..pos.len())
        .map(|i| {
            let t: Vec<i32> = (0..TABLE_PAGES).map(|p| ((p * 37 + i * 11) % POOL_PAGES) as i32).collect();
            let d = gpu.alloc::<i32>(TABLE_PAGES).unwrap();
            d.copy_from_host(&t).unwrap();
            d
        })
        .collect();
    let v2_cs = |a: i32| if a <= 4096 { 128 } else if a <= 8192 { 256 } else { 512 };
    for m in 1..=4usize {
        let n_p = pos.len() * m;
        let (mut att, mut cs, mut bt) = (vec![], vec![], vec![]);
        for (i, &p) in pos.iter().enumerate() {
            for j in 0..m {
                att.push(p + j as i32 + 1);
                cs.push(v2_cs(p + m as i32));
                bt.push(d_tables[i].as_ptr() as u64);
            }
        }
        let max_chunk = (0..n_p).map(|p| (att[p] + cs[p] - 1) / cs[p]).max().unwrap();
        let q: Vec<f32> = (0..n_p * NQ * HD).map(|_| f()).collect();
        let d_q = gpu.alloc::<f32>(q.len()).unwrap();
        d_q.copy_from_host(&q).unwrap();
        let d_kp = gpu.alloc::<u64>(n_p).unwrap();
        d_kp.copy_from_host(&vec![d_k.as_ptr() as u64; n_p]).unwrap();
        let d_vp = gpu.alloc::<u64>(n_p).unwrap();
        d_vp.copy_from_host(&vec![d_v.as_ptr() as u64; n_p]).unwrap();
        let d_bt = gpu.alloc::<u64>(n_p).unwrap();
        d_bt.copy_from_host(&bt).unwrap();
        let d_att = gpu.alloc::<i32>(n_p).unwrap();
        d_att.copy_from_host(&att).unwrap();
        let d_cs = gpu.alloc::<i32>(n_p).unwrap();
        d_cs.copy_from_host(&cs).unwrap();
        let d_o = gpu.alloc::<f32>(n_p * NQ * HD).unwrap();
        d_o.copy_from_host(&vec![f32::NAN; n_p * NQ * HD]).unwrap();
        let d_po = gpu.alloc::<f32>(n_p * STRIDE * HD).unwrap();
        d_po.copy_from_host(&vec![f32::NAN; n_p * STRIDE * HD]).unwrap();
        let d_pm = gpu.alloc::<f32>(n_p * STRIDE).unwrap();
        d_pm.copy_from_host(&vec![f32::NAN; n_p * STRIDE]).unwrap();
        let d_pl = gpu.alloc::<f32>(n_p * STRIDE).unwrap();
        d_pl.copy_from_host(&vec![f32::NAN; n_p * STRIDE]).unwrap();
        let mut h = vec![0f32; n_p * NQ * HD];
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows(
                    d_q.as_ptr(), d_o.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                    STRIDE as i32, n_p as i32, NQ as i32, NKV as i32, HD as i32, 0.0625, m as i32, max_chunk,
                    d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                    d_bt.as_ptr() as *const *const i32, d_att.as_ptr(), d_cs.as_ptr(), PAGE as i32,
                )
            };
            assert_eq!(rc, 0, "nsess_rows rc={rc} R={m}");
            gpu.sync();
            d_o.copy_to_host(&mut h).expect("d2h");
            assert!(h.iter().all(|v| v.is_finite()), "nsess_rows non-finite R={m}");
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  nsess_rows R={m} rows={n_p} max_chunk={max_chunk}: PASS (bit-exact x{R2R_RUNS})");
    }
    println!("*** PASS (laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows R2R) ***");
}

// ---------------------------------------------------------------------------
// laiath_matvec_f32_batched_tiled — S2 perf round 2 bodies (commit 4a0bc9a1a):
// ncols64 (ncols == 64, 2D-block transposed weight tile, full and partial row
// tiles) and lanepartial (ncols % 16 == 0, ncols >= 1024; RT=8 and RT=1, KB=4
// main loop + KB=1 tail, row clamp). Repeated identical-input launches must be
// bit-exact; the output is NOT zeroed between runs, and an unrelated dispatch
// runs before every target launch to perturb EU state.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_matvec_f32_batched_tiled_r2_bodies() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    // (body, nrows, ncols, m)
    let cases: &[(&str, usize, usize, usize)] = &[
        ("ncols64", 2304, 64, 259),
        ("ncols64", 2304, 64, 512),
        ("ncols64_partial", 2292, 64, 259),
        ("lp_rt8", 160, 2048, 290),
        ("lp_rt1", 1, 2304, 259),
        ("lp_rt8", 64, 4608, 512),
        ("lp_rt8_tail_clamp", 157, 2320, 13),
    ];
    let d_il_in = gpu.alloc::<f32>(64).expect("alloc interleave in");
    let d_il_out = gpu.alloc::<f32>(64).expect("alloc interleave out");
    d_il_in.copy_from_host(&(0..64).map(|i| i as f32).collect::<Vec<f32>>()).expect("h2d interleave");
    for &(body, nrows, ncols, m) in cases {
        let w: Vec<f32> = (0..nrows * ncols).map(|i| (i as f32 * 0.000_137).sin()).collect();
        let x: Vec<f32> = (0..m * ncols).map(|i| (i as f32 * 0.000_073).cos()).collect();
        let d_w = gpu.alloc::<f32>(nrows * ncols).expect("alloc w");
        let d_x = gpu.alloc::<f32>(m * ncols).expect("alloc x");
        // Output allocated ONCE, NOT zeroed — preserves residue for R2R.
        let d_out = gpu.alloc::<f32>(m * nrows).expect("alloc out");
        d_w.copy_from_host(&w).expect("h2d w");
        d_x.copy_from_host(&x).expect("h2d x");
        println!("  matvec_f32_batched_tiled body={body} nrows={nrows} ncols={ncols} m={m}: start");
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            unsafe {
                elementwise::laiath_matvec_f32(d_il_in.as_ptr(), d_il_in.as_ptr(), d_il_out.as_mut_ptr(), 1, 64);
                let rc = elementwise::laiath_matvec_f32_batched_tiled(
                    d_w.as_ptr(), d_x.as_ptr(), d_out.as_mut_ptr(), m as i32, nrows as i32, ncols as i32);
                assert_eq!(rc, 0, "laiath_matvec_f32_batched_tiled returned rc={rc}");
            }
            let mut h_out = vec![0f32; m * nrows];
            d_out.copy_to_host(&mut h_out).expect("d2h out");
            h_out.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        });
        println!("  matvec_f32_batched_tiled body={body} nrows={nrows} ncols={ncols} m={m}: PASS (bit-exact across {R2R_RUNS} runs)");
    }
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_moe_q4k_rrow_dgpu (sycl/dgpu_esimd_qwen4moe_moe_kq_rrow.cpp) after the S2/perf round-4 port (KO
// node 7): L1 one router ticket over GRR * ceil(R / 8) work-groups (reset by L2 WG 0 every call), L2 persistent item
// loop with SLM partials double-buffered by parity, L3 T3 = 2 / 4 tiles. Inputs in sessions of 8, 8, 6 and 7 close rows
// (experts held by up to 8 rows: several L2 pair passes, checked per R). For R in {6, 8, 9, 17, 20, 32} the outputs
// (out, act, idx) must be bit-exact across R2R_RUNS launches; before every target launch the same entry runs at a
// different R on its own scratch (another router WG count reuses the ticket word), outputs are never zeroed.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_moe_q4k_rrow_varied_r() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe_moe_rrow as rr;
    const H: usize = 2048;
    const F: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const RM: usize = rr::MOE_RROW_R_MAX;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut bytes = |n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        for c in v.chunks_mut(8) { let w = next().to_le_bytes(); c.copy_from_slice(&w[..c.len()]); }
        v
    };
    let unit = |b: u8| b as f32 / 255.0;
    let up = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let halfs = |b: &[u8], lo: f32| -> Vec<u16> { b.iter().map(|&x| half::f16::from_f32(10f32.powf(lo + unit(x))).to_bits()).collect() };
    let up16 = |v: Vec<u16>| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(&v).expect("h2d"); d };
    let upf = |v: Vec<f32>| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(&v).expect("h2d"); d };
    let (nbg, nbd) = (E * F * (H / 256), E * H * (F / 256));
    let mut xh: Vec<f32> = bytes(RM * H).iter().map(|&b| (unit(b) * 2.0 - 1.0) * 1.7).collect();
    rrow_sessions(&mut xh, H);
    let x = upf(xh);
    let router = up16(bytes(E * H).iter().map(|&b| (((unit(b) * 2.0 - 1.0) * 0.035f32).to_bits() >> 16) as u16).collect());
    let gis = upf(bytes(H).iter().map(|&b| (unit(b) * 2.0 - 1.0) * 0.03).collect());
    let (gd, gdm) = (up16(halfs(&bytes(nbg), -3.0)), up16(halfs(&bytes(nbg), -3.5)));
    let (gsc, gqs) = (up(&bytes(nbg * 12)), up(&bytes(nbg * 128)));
    let (ud, udm) = (up16(halfs(&bytes(nbg), -3.0)), up16(halfs(&bytes(nbg), -3.5)));
    let (usc, uqs) = (up(&bytes(nbg * 12)), up(&bytes(nbg * 128)));
    let (dd, ddm) = (up16(halfs(&bytes(nbd), -3.0)), up16(halfs(&bytes(nbd), -3.5)));
    let (dsc, dqh, dqs) = (up(&bytes(nbd * 12)), up(&bytes(nbd * 32)), up(&bytes(nbd * 128)));
    let (sgs, sus, sds) = (up16(halfs(&bytes(F * H / 32), -3.0)), up16(halfs(&bytes(F * H / 32), -3.0)),
                           up16(halfs(&bytes(H * F / 32), -3.0)));
    let (sgv, suv, sdv) = (up(&bytes(F * H)), up(&bytes(F * H)), up(&bytes(H * F)));
    struct Scr { out: DeviceBuffer<f32>, logits: DeviceBuffer<f32>, idx: DeviceBuffer<i32>, wgt: DeviceBuffer<f32>,
                 act: DeviceBuffer<f32>, sha: DeviceBuffer<f32>, ssc: DeviceBuffer<f32>, xr: DeviceBuffer<f32> }
    let scr = || Scr {
        out: gpu.alloc::<f32>(RM * H).unwrap(), logits: gpu.alloc::<f32>(RM * E).unwrap(),
        idx: gpu.alloc::<i32>(RM * K).unwrap(), wgt: gpu.alloc::<f32>(RM * K).unwrap(),
        act: gpu.alloc::<f32>(RM * K * F).unwrap(), sha: gpu.alloc::<f32>(RM * F).unwrap(),
        ssc: gpu.alloc::<f32>(RM * 16).unwrap(), xr: gpu.alloc::<f32>(RM * H).unwrap(),
    };
    let (st, sp) = (scr(), scr());   // target / perturbation scratch, never zeroed
    let run = |c: &Scr, m: usize| unsafe {
        rr::laiath_qwen4moe_moe_q4k_rrow_dgpu(x.as_ptr(), router.as_ptr(), gd.as_ptr(), gdm.as_ptr(), gsc.as_ptr(),
            gqs.as_ptr(), ud.as_ptr(), udm.as_ptr(), usc.as_ptr(), uqs.as_ptr(), dd.as_ptr(), ddm.as_ptr(),
            dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr() as *const i8, sus.as_ptr(),
            suv.as_ptr() as *const i8, sds.as_ptr(), sdv.as_ptr() as *const i8, gis.as_ptr(), c.out.as_mut_ptr(),
            c.logits.as_mut_ptr(), c.idx.as_mut_ptr(), c.wgt.as_mut_ptr(), c.act.as_mut_ptr(), c.sha.as_mut_ptr(),
            c.ssc.as_mut_ptr(), c.xr.as_mut_ptr(), H as i32, F as i32, E as i32, K as i32, m as i32)
    };
    for &(r, rp) in &[(6usize, 27usize), (8, 13), (9, 32), (17, 7), (20, 11), (32, 20)] {
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            assert_eq!(run(&sp, rp), 0, "perturbation R={rp}");
            assert_eq!(run(&st, r), 0, "target R={r}");
            gpu.sync();
            let mut o = vec![0f32; r * H];
            st.out.copy_to_host(&mut o[..]).expect("d2h out");
            let mut a = vec![0f32; RM * K * F];
            st.act.copy_to_host(&mut a).expect("d2h act");
            let mut ix = vec![0i32; RM * K];
            st.idx.copy_to_host(&mut ix).expect("d2h idx");
            assert!(o.iter().all(|v| v.is_finite()), "R={r}: non-finite out");
            let mut b: Vec<u8> = o.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            b.extend(a[..r * K * F].iter().flat_map(|v| v.to_bits().to_le_bytes()));
            b.extend(ix[..r * K].iter().flat_map(|v| v.to_le_bytes()));
            b
        });
        let mut ix = vec![0i32; RM * K];
        st.idx.copy_to_host(&mut ix).expect("d2h idx");
        let mh = rrow_max_holders(&ix, r);
        assert!(mh > 5, "R={r}: no expert held by more than 5 rows (max {mh})");
        println!("  q4k rrow R={r} (perturbation R={rp}, max rows per expert {mh}): PASS (bit-exact x{R2R_RUNS})");
    }
    println!("*** PASS (laiath_qwen4moe_moe_q4k_rrow_dgpu R2R, varied R) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_moe_q5k_rrow_dgpu (sycl/dgpu_esimd_qwen4moe_moe_q5k_rrow.cpp) after the S2/perf round-5 port (KO
// node 7): L1 one router ticket over 4 * ceil(R / 4) work-groups whose last one builds the owner list in the file's
// device buffer, L2 persistent item loop over that list, L3 unchanged. Inputs in sessions of 8, 8, 6 and 7 close rows
// (experts held by up to 8 rows: a second CH = 5 covered-row chunk in L2, checked per R). For R in
// {6, 11, 12, 17, 20, 21, 32} the outputs (out, act, idx) must be bit-exact across R2R_RUNS launches; before every
// target launch the same entry runs at a different R on its own output scratch and the SAME ctr words (another router
// WG count reuses the ticket word, another expert union rewrites the owner list), outputs are never zeroed; the ticket
// words are zero after each R.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_moe_q5k_rrow_varied_r() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe_moe_rrow as rr;
    const H: usize = 2048;
    const F: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const RM: usize = rr::MOE_RROW_R_MAX;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x5DEE_CE66_D1CE_4E5Bu64;
    let mut next = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut bytes = |n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        for c in v.chunks_mut(8) { let w = next().to_le_bytes(); c.copy_from_slice(&w[..c.len()]); }
        v
    };
    let unit = |b: u8| b as f32 / 255.0;
    let up = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let halfs = |b: &[u8], lo: f32| -> Vec<u16> { b.iter().map(|&x| half::f16::from_f32(10f32.powf(lo + unit(x))).to_bits()).collect() };
    let up16 = |v: Vec<u16>| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(&v).expect("h2d"); d };
    let upf = |v: Vec<f32>| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(&v).expect("h2d"); d };
    let (nbg, nbd) = (E * F * (H / 256), E * H * (F / 256));
    let mut xh: Vec<f32> = bytes(RM * H).iter().map(|&b| (unit(b) * 2.0 - 1.0) * 1.7).collect();
    rrow_sessions(&mut xh, H);
    let x = upf(xh);
    let router = up16(bytes(E * H).iter().map(|&b| (((unit(b) * 2.0 - 1.0) * 0.035f32).to_bits() >> 16) as u16).collect());
    let gis = upf(bytes(H).iter().map(|&b| (unit(b) * 2.0 - 1.0) * 0.03).collect());
    let (gd, gdm) = (up16(halfs(&bytes(nbg), -3.0)), up16(halfs(&bytes(nbg), -3.5)));
    let (gsc, gqh, gqs) = (up(&bytes(nbg * 12)), up(&bytes(nbg * 32)), up(&bytes(nbg * 128)));
    let (ud, udm) = (up16(halfs(&bytes(nbg), -3.0)), up16(halfs(&bytes(nbg), -3.5)));
    let (usc, uqh, uqs) = (up(&bytes(nbg * 12)), up(&bytes(nbg * 32)), up(&bytes(nbg * 128)));
    let (dql, dqh, dsc) = (up(&bytes(nbd * 128)), up(&bytes(nbd * 64)), up(&bytes(nbd * 16)));
    let dd = up16(halfs(&bytes(nbd), -3.0));
    let (sgs, sus, sds) = (up16(halfs(&bytes(F * H / 32), -3.0)), up16(halfs(&bytes(F * H / 32), -3.0)),
                           up16(halfs(&bytes(H * F / 32), -3.0)));
    let (sgv, suv, sdv) = (up(&bytes(F * H)), up(&bytes(F * H)), up(&bytes(H * F)));
    struct Scr { out: DeviceBuffer<f32>, logits: DeviceBuffer<f32>, idx: DeviceBuffer<i32>, wgt: DeviceBuffer<f32>,
                 act: DeviceBuffer<f32>, sha: DeviceBuffer<f32>, ssc: DeviceBuffer<f32>, xr: DeviceBuffer<f32>,
                 xs: DeviceBuffer<f32> }
    // One ticket array for both scratches: the perturbation call and the target call reuse the same ctr words.
    let ctr = gpu.alloc::<u32>(2 * RM).unwrap();
    ctr.copy_from_host(&vec![0u32; 2 * RM]).expect("h2d ctr");
    let scr = || {
        Scr {
            out: gpu.alloc::<f32>(RM * H).unwrap(), logits: gpu.alloc::<f32>(RM * E).unwrap(),
            idx: gpu.alloc::<i32>(RM * K).unwrap(), wgt: gpu.alloc::<f32>(RM * K).unwrap(),
            act: gpu.alloc::<f32>(RM * K * F).unwrap(), sha: gpu.alloc::<f32>(RM * F).unwrap(),
            ssc: gpu.alloc::<f32>(RM * 16).unwrap(), xr: gpu.alloc::<f32>(RM * H).unwrap(),
            xs: gpu.alloc::<f32>(RM * H / 32).unwrap(),
        }
    };
    let (st, sp) = (scr(), scr());   // target / perturbation scratch, never zeroed
    let run = |c: &Scr, m: usize| unsafe {
        rr::laiath_qwen4moe_moe_q5k_rrow_dgpu(x.as_ptr(), router.as_ptr(), gd.as_ptr(), gdm.as_ptr(), gsc.as_ptr(),
            gqh.as_ptr(), gqs.as_ptr(), ud.as_ptr(), udm.as_ptr(), usc.as_ptr(), uqh.as_ptr(), uqs.as_ptr(),
            dql.as_ptr(), dqh.as_ptr(), dsc.as_ptr() as *const i8, dd.as_ptr(), sgs.as_ptr(), sgv.as_ptr() as *const i8,
            sus.as_ptr(), suv.as_ptr() as *const i8, sds.as_ptr(), sdv.as_ptr() as *const i8, gis.as_ptr(),
            c.out.as_mut_ptr(), c.logits.as_mut_ptr(), c.idx.as_mut_ptr(), c.wgt.as_mut_ptr(), c.act.as_mut_ptr(),
            c.sha.as_mut_ptr(), c.ssc.as_mut_ptr(), c.xr.as_mut_ptr(), c.xs.as_mut_ptr(), ctr.as_mut_ptr(),
            H as i32, F as i32, E as i32, K as i32, m as i32)
    };
    for &(r, rp) in &[(6usize, 27usize), (11, 32), (12, 5), (17, 11), (20, 24), (21, 13), (32, 20)] {
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            assert_eq!(run(&sp, rp), 0, "perturbation R={rp}");
            assert_eq!(run(&st, r), 0, "target R={r}");
            gpu.sync();
            let mut o = vec![0f32; r * H];
            st.out.copy_to_host(&mut o[..]).expect("d2h out");
            let mut a = vec![0f32; RM * K * F];
            st.act.copy_to_host(&mut a).expect("d2h act");
            let mut ix = vec![0i32; RM * K];
            st.idx.copy_to_host(&mut ix).expect("d2h idx");
            assert!(o.iter().all(|v| v.is_finite()), "R={r}: non-finite out");
            let mut b: Vec<u8> = o.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            b.extend(a[..r * K * F].iter().flat_map(|v| v.to_bits().to_le_bytes()));
            b.extend(ix[..r * K].iter().flat_map(|v| v.to_le_bytes()));
            b
        });
        let mut ix = vec![0i32; RM * K];
        st.idx.copy_to_host(&mut ix).expect("d2h idx");
        let mh = rrow_max_holders(&ix, r);
        assert!(mh > 5, "R={r}: no expert held by more than 5 rows (max {mh}): second L2 chunk not reached");
        let mut cz = vec![0u32; 2 * RM];
        ctr.copy_to_host(&mut cz).expect("d2h ctr");
        assert!(cz.iter().all(|&v| v == 0), "R={r}: ticket words not zero");
        println!("  q5k rrow R={r} (perturbation R={rp}, max rows per expert {mh}): PASS (bit-exact x{R2R_RUNS})");
    }
    println!("*** PASS (laiath_qwen4moe_moe_q5k_rrow_dgpu R2R, varied R) ***");
}

// ---------------------------------------------------------------------------
// laiath_qwen4moe_moe_iq4xs_rrow_dgpu (sycl/dgpu_esimd_qwen4moe_moe_iq4_rrow.cpp) after the S2/perf round-6 port (KO
// node 4): multi-row L1 in chunks of 4 rows, a top-8 launch that builds the owner list in the file's device buffer
// (one per context / device, shared by every call), L2 persistent loop over (owner, ffn tile) items, L3 Q5_K decode
// diet. Inputs in sessions of 8, 8, 6 and 7 close rows (experts held by up to 8 rows: a second CH = 5 covered-row
// chunk in L2, checked per R). For R in {4, 6, 8, 9, 17, 20, 32} the outputs (out, act, idx) must be bit-exact across
// R2R_RUNS launches; before every target launch the same entry runs at a different R (including the delegated R = 3)
// on its own output scratch, so the shared owner list is rewritten for another expert union and L1 chunk count;
// outputs are never zeroed.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4moe_moe_iq4xs_rrow_varied_r() {
    use laiath_kernels::gpu::DeviceBuffer;
    use laiath_kernels::qwen4moe_moe_rrow as rr;
    const H: usize = 2048;
    const F: usize = 512;
    const E: usize = 256;
    const K: usize = 8;
    const RM: usize = rr::MOE_RROW_R_MAX;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut s = 0x1A4E_5C0D_D1CE_6B21u64;
    let mut next = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut bytes = |n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        for c in v.chunks_mut(8) { let w = next().to_le_bytes(); c.copy_from_slice(&w[..c.len()]); }
        v
    };
    let unit = |b: u8| b as f32 / 255.0;
    let up = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let halfs = |b: &[u8], lo: f32| -> Vec<u16> { b.iter().map(|&x| half::f16::from_f32(10f32.powf(lo + unit(x))).to_bits()).collect() };
    let up16 = |v: Vec<u16>| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(&v).expect("h2d"); d };
    let upf = |v: Vec<f32>| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(&v).expect("h2d"); d };
    let (nbg, nbd) = (E * F * (H / 256), E * H * (F / 256));
    let mut xh: Vec<f32> = bytes(RM * H).iter().map(|&b| (unit(b) * 2.0 - 1.0) * 1.7).collect();
    rrow_sessions(&mut xh, H);
    let x = upf(xh);
    let router = upf(bytes(E * H).iter().map(|&b| (unit(b) * 2.0 - 1.0) * 0.035).collect());
    let gis = upf(bytes(H).iter().map(|&b| (unit(b) * 2.0 - 1.0) * 0.03).collect());
    // IQ4_XS gate/up: 136 B blocks with the f16 d in bytes 0..2 (finite scales), the rest random.
    let mut iq4 = || {
        let mut b = bytes(nbg * 136);
        let d = halfs(&bytes(nbg), -3.0);
        for (k, dv) in d.iter().enumerate() {
            b[k * 136..k * 136 + 2].copy_from_slice(&dv.to_le_bytes());
        }
        up(&b)
    };
    let (gx, ux) = (iq4(), iq4());
    let (dd, ddm) = (up16(halfs(&bytes(nbd), -3.0)), up16(halfs(&bytes(nbd), -3.5)));
    let (dsc, dqh, dqs) = (up(&bytes(nbd * 12)), up(&bytes(nbd * 32)), up(&bytes(nbd * 128)));
    let (sgs, sus, sds) = (up16(halfs(&bytes(F * H / 32), -3.0)), up16(halfs(&bytes(F * H / 32), -3.0)),
                           up16(halfs(&bytes(H * F / 32), -3.0)));
    let (sgv, suv, sdv) = (up(&bytes(F * H)), up(&bytes(F * H)), up(&bytes(H * F)));
    struct Scr { out: DeviceBuffer<f32>, logits: DeviceBuffer<f32>, idx: DeviceBuffer<i32>, wgt: DeviceBuffer<f32>,
                 act: DeviceBuffer<f32>, sha: DeviceBuffer<f32>, ssc: DeviceBuffer<f32> }
    let scr = || {
        Scr {
            out: gpu.alloc::<f32>(RM * H).unwrap(), logits: gpu.alloc::<f32>(RM * E).unwrap(),
            idx: gpu.alloc::<i32>(RM * K).unwrap(), wgt: gpu.alloc::<f32>(RM * K).unwrap(),
            act: gpu.alloc::<f32>(RM * K * F).unwrap(), sha: gpu.alloc::<f32>(RM * F).unwrap(),
            ssc: gpu.alloc::<f32>(RM * 16).unwrap(),
        }
    };
    let (st, sp) = (scr(), scr());   // target / perturbation scratch, never zeroed
    let run = |c: &Scr, m: usize| unsafe {
        rr::laiath_qwen4moe_moe_iq4xs_rrow_dgpu(x.as_ptr(), router.as_ptr(), gx.as_ptr(), ux.as_ptr(), dd.as_ptr(),
            ddm.as_ptr(), dsc.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), sgs.as_ptr(), sgv.as_ptr() as *const i8,
            sus.as_ptr(), suv.as_ptr() as *const i8, sds.as_ptr(), sdv.as_ptr() as *const i8, gis.as_ptr(),
            c.out.as_mut_ptr(), c.logits.as_mut_ptr(), c.idx.as_mut_ptr(), c.wgt.as_mut_ptr(), c.act.as_mut_ptr(),
            c.sha.as_mut_ptr(), c.ssc.as_mut_ptr(), H as i32, F as i32, E as i32, K as i32, m as i32)
    };
    for &(r, rp) in &[(4usize, 29usize), (6, 27), (8, 3), (9, 32), (17, 11), (20, 24), (32, 5)] {
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            assert_eq!(run(&sp, rp), 0, "perturbation R={rp}");
            assert_eq!(run(&st, r), 0, "target R={r}");
            gpu.sync();
            let mut o = vec![0f32; r * H];
            st.out.copy_to_host(&mut o[..]).expect("d2h out");
            let mut a = vec![0f32; RM * K * F];
            st.act.copy_to_host(&mut a).expect("d2h act");
            let mut ix = vec![0i32; RM * K];
            st.idx.copy_to_host(&mut ix).expect("d2h idx");
            assert!(o.iter().all(|v| v.is_finite()), "R={r}: non-finite out");
            let mut b: Vec<u8> = o.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            b.extend(a[..r * K * F].iter().flat_map(|v| v.to_bits().to_le_bytes()));
            b.extend(ix[..r * K].iter().flat_map(|v| v.to_le_bytes()));
            b
        });
        let mut ix = vec![0i32; RM * K];
        st.idx.copy_to_host(&mut ix).expect("d2h idx");
        let mh = rrow_max_holders(&ix, r);
        if r >= 6 {
            assert!(mh > 5, "R={r}: no expert held by more than 5 rows (max {mh}): second L2 chunk not reached");
        }
        println!("  iq4xs rrow R={r} (perturbation R={rp}, max rows per expert {mh}): PASS (bit-exact x{R2R_RUNS})");
    }
    println!("*** PASS (laiath_qwen4moe_moe_iq4xs_rrow_dgpu R2R, varied R) ***");
}

/// Rows of `x` ([rows][h]) grouped into DFlash2-like sessions of 8, 8, 6 and 7 near-identical rows (row r0 of a session
/// copied to the next w - 1 rows with a small offset), so a shared expert is held by up to 8 rows (more than the q5k
/// rrow L2 chunk CH = 5, several q4k pair passes); the rows after the sessions stay independent.
fn rrow_sessions(x: &mut [f32], h: usize) {
    let mut r0 = 0;
    for &w in &[8usize, 8, 6, 7] {
        for t in 1..w {
            for i in 0..h {
                let d = (((r0 + t) * 7919 + i * 104_729) % 2001) as f32 / 1000.0 - 1.0;   // in [-1, 1]
                x[(r0 + t) * h + i] = x[r0 * h + i] + 0.02 * d;
            }
        }
        r0 += w;
    }
}

/// Largest number of distinct rows of `idx[..r * 8]` holding one expert (the L2 covered-row count of that expert).
fn rrow_max_holders(idx: &[i32], r: usize) -> usize {
    let mut cnt = std::collections::BTreeMap::<i32, usize>::new();
    for row in idx[..r * 8].chunks(8) {
        let mut v = row.to_vec();
        v.sort();
        v.dedup();
        for e in v {
            *cnt.entry(e).or_insert(0) += 1;
        }
    }
    cnt.values().copied().max().unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Perf K2 (task 12-11-qwen38-flash-iq2-mtp): the qwen4exp verify FA rows run the K6 chain (index write + pool,
// q prep, score, select, sparse FA) ONCE for all m rows. Bit-exact across R2R_RUNS full-chain launches (never
// zeroed outputs, index rows [p, p + m) zeroed before each run and compared) at a dense (ctx ~300) and a sparse (ctx ~2100, top 512 of
// ~525 groups) context, and every row bit-equal to the decode chain run once per row in row order.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[allow(unused_unsafe)]
fn r2r_k2_qwen4exp_fa_k6_mrow_chain() {
    use laiath_kernels::qwen4exp_indexer::*;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const PG: usize = 64;
    const NH: usize = 24;
    const HD: usize = 256;
    const KVS: usize = 512;
    const TOPG: usize = 512;
    let mut st = 0x4B32_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut unit = move || ((next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32;
    let bf = |v: f32| { let u = v.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
    for ctx in [300usize, 2100] {
        let p = (ctx / 4) * 4 + 2;
        for m in [3usize, 5] {
            let nb = (p + m).div_ceil(PG) + 2;
            let bt_h: Vec<i32> = (0..nb).map(|i| ((i * 37 + 11) % nb) as i32).collect();
            let rows = nb * PG;
            let up_f = |v: &[f32]| { let b = gpu.alloc::<f32>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
            let up_u = |v: &[u16]| { let b = gpu.alloc::<u16>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
            let bt = gpu.alloc::<i32>(nb).unwrap();
            bt.copy_from_host(&bt_h).unwrap();
            let kp = up_u(&(0..rows * KVS).map(|_| bf(unit())).collect::<Vec<u16>>());
            let vp = up_u(&(0..rows * KVS).map(|_| bf(unit())).collect::<Vec<u16>>());
            let ip = up_u(&vec![0u16; rows * 256]);
            let knorm = up_f(&(0..128).map(|_| 1.0 + 0.25 * unit()).collect::<Vec<f32>>());
            let qnorm = up_f(&(0..128).map(|_| 1.0 + 0.25 * unit()).collect::<Vec<f32>>());
            let pk = up_f(&(0..p * 128).map(|_| unit()).collect::<Vec<f32>>());
            let ik = up_f(&(0..m * 128).map(|_| unit()).collect::<Vec<f32>>());
            let iq_raw: Vec<f32> = (0..m * 512).map(|_| unit()).collect();
            let iq = up_f(&iq_raw);
            let fq = up_f(&(0..m * NH * HD).map(|_| 2.0 * unit()).collect::<Vec<f32>>());
            let rc = unsafe { laiath_qwen4exp_idx_kwrite_pool_m(ip.as_mut_ptr(), bt.as_ptr(), 0, nb as i32, PG as i32, 0, p as i32, pk.as_ptr(), knorm.as_ptr(), 64, 1.0e7, 1e-6) };
            assert_eq!(rc, 0);
            let ld_s = (p + m) / 4 + 8;
            let ld_sel = sel_stride(TOPG);
            let (na, nm) = sparse_fa_scratch_floats(m, NH, TOPG);
            let scores = gpu.alloc::<f32>(m * ld_s).unwrap(); // never zeroed
            let sel = gpu.alloc::<i32>(m * ld_sel).unwrap();
            let pa = gpu.alloc::<f32>(na).unwrap();
            let pm = gpu.alloc::<f32>(nm).unwrap();
            let out = gpu.alloc::<f32>(m * NH * HD).unwrap();
            // Rows [r0, r0 + n) of the chain (n = 1: the decode form).
            let chain = |r0: usize, n: usize| unsafe {
                let (p0, ni, nbi, pgi) = ((p + r0) as i32, n as i32, nb as i32, PG as i32);
                assert_eq!(laiath_qwen4exp_idx_kwrite_pool_m(ip.as_mut_ptr(), bt.as_ptr(), 0, nbi, pgi, p0, ni, ik.as_ptr().add(r0 * 128), knorm.as_ptr(), 64, 1.0e7, 1e-6), 0);
                assert_eq!(laiath_qwen4exp_idx_q_prep_m(iq.as_mut_ptr().add(r0 * 512), qnorm.as_ptr(), p0, ni, 64, 1.0e7, 1e-6), 0);
                assert_eq!(laiath_qwen4exp_idx_score_m(iq.as_ptr().add(r0 * 512), ip.as_ptr(), bt.as_ptr(), 0, nbi, pgi, p0, ni, scores.as_mut_ptr().add(r0 * ld_s), ld_s as i32), 0);
                assert_eq!(laiath_qwen4exp_idx_select_m(scores.as_ptr().add(r0 * ld_s), ld_s as i32, p0, ni, TOPG as i32, sel.as_mut_ptr().add(r0 * ld_sel), ld_sel as i32), 0);
                assert_eq!(laiath_qwen4exp_sparse_fa_m(fq.as_ptr().add(r0 * NH * HD), kp.as_ptr(), vp.as_ptr(), bt.as_ptr(), 0, nbi, pgi, KVS as i32,
                    sel.as_ptr().add(r0 * ld_sel), ld_sel as i32, p0, ni, TOPG as i32, NH as i32, 2, 1.0 / 16.0,
                    out.as_mut_ptr().add(r0 * NH * HD), pa.as_mut_ptr(), pm.as_mut_ptr()), 0);
            };
            let read = || {
                gpu.sync();
                let mut o = vec![0f32; m * NH * HD];
                out.copy_to_host(&mut o).unwrap();
                let mut s = vec![0i32; m * ld_sel];
                sel.copy_to_host(&mut s).unwrap();
                let mut b: Vec<u8> = o.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
                for t in 0..m {
                    b.extend(s[t * ld_sel..t * ld_sel + n_sel(p + t, TOPG)].iter().flat_map(|v| v.to_le_bytes()));
                }
                b
            };
            // Index rows [p, p + m) as bytes (part of every compared result), and their zeroing before each m-row
            // run (a zero pooled key scores 0, so a chain that scores before writing / pooling them fails).
            let row_of = |pos: usize| bt_h[pos / PG] as usize * PG + pos % PG;
            let idx_rows = || {
                gpu.sync();
                let mut v = vec![0u16; m * 256];
                for t in 0..m {
                    unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(v.as_mut_ptr().add(t * 256) as *mut u8, ip.as_ptr().add(row_of(p + t) * 256) as *const u8, 512) };
                }
                v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()
            };
            let zero_rows = || {
                gpu.sync();
                let z = vec![0u16; 256];
                for t in 0..m {
                    unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(ip.as_mut_ptr().add(row_of(p + t) * 256) as *mut u8, z.as_ptr() as *const u8, 512) };
                }
            };
            // Decode reference (per row, in row order).
            iq.copy_from_host(&iq_raw).unwrap();
            for r in 0..m {
                chain(r, 1);
            }
            let mut want = read();
            want.extend(idx_rows());
            let mut launch = || {
                zero_rows();
                iq.copy_from_host(&iq_raw).unwrap();
                chain(0, m);
                let mut b = read();
                b.extend(idx_rows());
                b
            };
            r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
            assert_eq!(launch(), want, "ctx={p} m={m}: m-row K6 chain differs bitwise from the per-row decode chain");
            println!("  k2 fa k6 m-row chain ctx={p} m={m} sparse={}: PASS (bit-exact x{R2R_RUNS}, rows == decode)", ((p + m) / 4 > TOPG) as u8);
        }
    }
    println!("*** PASS (K2 qwen4exp FA K6 m-row chain R2R) ***");
}

// ---------------------------------------------------------------------------
// task 12-11 F4: `laiath_esimd_hc_bcde_fused` (qwen4exp hc steps B-E in two launches, phase0 SLM fixed-order
// reduction over 16 K slices). R2R_RUNS launches per m = 1..8 into never-zeroed lo / mixed outputs must be
// bit-exact, and equal to the four-launch chain (bf16w down, lowrank_act, bf16w up, hc_pre) of the same rows.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_hc_bcde_fused_qwen4exp_rows() {
    use laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m;
    use laiath_kernels::hc_mix as k5;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const H: usize = 2560;
    const W: usize = 4 * H;
    const LR: usize = 320;
    const MM: usize = 8;
    let mut st = 0x4C_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 };
    let bf = |v: f32| -> u16 { let u = v.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
    let xn: Vec<f32> = (0..MM * W).map(|_| next()).collect();
    let wd: Vec<u16> = (0..LR * W).map(|_| bf(next() * 0.05)).collect();
    let wu: Vec<u16> = (0..W * LR).map(|_| bf(next() * 0.05)).collect();
    let up_f = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };
    let up_u = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };
    let (dx, dwd, dwu) = (up_f(&xn), up_u(&wd), up_u(&wu));
    let (dlo, dmix) = (up_f(&vec![f32::NAN; MM * LR]), up_f(&vec![f32::NAN; MM * H]));
    let (clo, cgate, cmix) = (up_f(&vec![0.0; MM * LR]), up_f(&vec![0.0; MM * W]), up_f(&vec![0.0; MM * H]));
    let bits = |d: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize| -> Vec<u32> {
        gpu.sync();
        let mut v = vec![0f32; d.len()];
        d.copy_to_host(&mut v).unwrap();
        v[..n].iter().map(|x| x.to_bits()).collect()
    };
    for m in 1..=MM {
        let mi = m as i32;
        unsafe {
            assert_eq!(laiath_bf16w_matvec_f32io_m(dwd.as_ptr() as *const _, dx.as_ptr(), clo.as_mut_ptr(), mi, LR as i32, W as i32), 0);
            assert_eq!(k5::laiath_esimd_hc_lowrank_act(clo.as_mut_ptr(), std::ptr::null_mut(), mi * LR as i32, 4), 0);
            assert_eq!(laiath_bf16w_matvec_f32io_m(dwu.as_ptr() as *const _, clo.as_ptr(), cgate.as_mut_ptr(), mi, W as i32, LR as i32), 0);
            assert_eq!(k5::laiath_esimd_hc_pre(dx.as_ptr(), cgate.as_ptr(), cmix.as_mut_ptr(), std::ptr::null_mut(), mi, 4, H as i32), 0);
        }
        let (want_lo, want_mix) = (bits(&clo, m * LR), bits(&cmix, m * H));
        for run in 0..R2R_RUNS {
            let rc = unsafe {
                k5::laiath_esimd_hc_bcde_fused(dx.as_ptr(), dwd.as_ptr(), dwu.as_ptr(), dlo.as_mut_ptr(), dmix.as_mut_ptr(), mi, 4, H as i32, LR as i32)
            };
            assert_eq!(rc, 0);
            let (lo, mix) = (bits(&dlo, m * LR), bits(&dmix, m * H));
            let nd = lo.iter().zip(&want_lo).filter(|(a, b)| a != b).count() + mix.iter().zip(&want_mix).filter(|(a, b)| a != b).count();
            assert_eq!(nd, 0, "hc_bcde_fused m={m} run={run}: {nd} floats differ from the 4-launch chain");
        }
        println!("R2R hc_bcde_fused m={m}: {R2R_RUNS}/{R2R_RUNS} bit-exact, == chain");
    }
}

// ---------------------------------------------------------------------------
// laiath_qwen4exp_gdn_core_rows — qwen4exp GDN decode core (alpha/beta bf16 matvec, conv1d+SiLU, gates, f32
// gated delta net in place, RMSNorm * sigmoid(gate)) over m rows in ONE launch, m = 5 with the 4 checkpoint
// slots on, and m = 1. Must be bit-exact across R2R_RUNS launches with unrelated dispatches between them; every
// run restarts from the same state, outputs / conv tail / slots are never zeroed. Out, state, conv tail and all
// slots are compared. Synthetic weights, two inputs. Also laiath_esimd_sigmoid (wide tail, n = 48).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_qwen4exp_gdn_core_rows() {
    use laiath_kernels::qwen4exp_gdn::{laiath_qwen4exp_gdn_core_rows, GDN_CORE_ROWS_SHAPE};
    let (n_qk, n_v, s_k, hidden) = GDN_CORE_ROWS_SHAPE;
    let (qkv_dim, v_dim, st_n) = (2 * n_qk * s_k + n_v * s_k, n_v * s_k, n_v * s_k * s_k);
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut seed = 0x4E_2026u64;
    let mut unit = move || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut sym = |s: f32| -> f32 { s * (2.0 * unit() - 1.0) };
    let bf = |v: f32| -> u16 { let u = v.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
    let wa: Vec<u16> = (0..n_v * hidden).map(|_| bf(sym(0.05))).collect();
    let wb: Vec<u16> = (0..n_v * hidden).map(|_| bf(sym(0.05))).collect();
    let conv_w: Vec<f32> = (0..qkv_dim * 4).map(|_| sym(0.5)).collect();
    let ssm_a: Vec<f32> = (0..n_v).map(|_| -0.1 - sym(1.0).abs() * 4.0).collect();
    let dt_bias: Vec<f32> = (0..n_v).map(|_| sym(1.0)).collect();
    let ssm_norm: Vec<f32> = (0..s_k).map(|_| 1.0 + sym(0.2)).collect();
    let state0: Vec<f32> = (0..st_n).map(|_| sym(0.05)).collect();
    let cs0: Vec<f32> = (0..qkv_dim * 3).map(|_| sym(1.0)).collect();
    let xs: Vec<Vec<f32>> = (0..2).map(|_| (0..5 * hidden).map(|_| sym(2.0)).collect()).collect();
    let qs: Vec<Vec<f32>> = (0..2).map(|_| (0..5 * qkv_dim).map(|_| sym(2.0)).collect()).collect();
    let gs: Vec<Vec<f32>> = (0..2).map(|_| (0..5 * v_dim).map(|_| sym(3.0)).collect()).collect();
    let upf = |v: &[f32]| { let d = gpu.alloc::<f32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upu = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (d_wa, d_wb) = (upu(&wa), upu(&wb));
    let (d_cw, d_sa, d_dt, d_sn) = (upf(&conv_w), upf(&ssm_a), upf(&dt_bias), upf(&ssm_norm));
    let d_cs = upf(&cs0);
    let d_csn = gpu.alloc::<f32>(cs0.len()).unwrap();
    let d_state = gpu.alloc::<f32>(st_n).unwrap();
    let d_out = gpu.alloc::<f32>(5 * v_dim).unwrap();
    let d_sig = gpu.alloc::<f32>(n_v).unwrap();
    let slot_st: Vec<_> = (0..4).map(|_| gpu.alloc::<f32>(st_n).unwrap()).collect();
    let slot_cs: Vec<_> = (0..4).map(|_| gpu.alloc::<f32>(qkv_dim * 3).unwrap()).collect();
    let ps: Vec<*mut f32> = slot_st.iter().map(|b| b.as_mut_ptr()).collect();
    let pc: Vec<*mut f32> = slot_cs.iter().map(|b| b.as_mut_ptr()).collect();
    let pw = upf(&vec![0.5f32; 32 * 255]);
    let px = upf(&vec![0.25f32; 255]);
    let py = gpu.alloc::<f32>(32).unwrap();
    let rd = |b: &laiath_kernels::gpu::DeviceBuffer<f32>| { let mut h = vec![0f32; b.len()]; b.copy_to_host(&mut h).expect("d2h"); h };

    for (input, m) in [(0usize, 5usize), (1, 1)] {
        let (d_x, d_qkv, d_gate) = (upf(&xs[input]), upf(&qs[input]), upf(&gs[input]));
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            d_state.copy_from_host(&state0).expect("h2d state");
            let rc = unsafe {
                elementwise::laiath_matvec_f32(pw.as_ptr(), px.as_ptr(), py.as_mut_ptr(), 32, 255);
                laiath_qwen4exp_gdn_core_rows(
                    d_x.as_ptr(), d_wa.as_ptr(), d_wb.as_ptr(), d_qkv.as_ptr(), d_gate.as_ptr(), d_cw.as_ptr(),
                    d_sa.as_ptr(), d_dt.as_ptr(), d_sn.as_ptr(), d_cs.as_ptr(), d_csn.as_mut_ptr(), d_state.as_mut_ptr(),
                    d_out.as_mut_ptr(), ps.as_ptr(), pc.as_ptr(), n_qk as i32, n_v as i32, s_k as i32, hidden as i32,
                    m as i32, 1.0 / (s_k as f32).sqrt(), 1e-6)
            };
            assert_eq!(rc, 0, "[input={input}] qwen4exp_gdn_core_rows rc={rc}");
            let rc = unsafe { laiath_kernels::elementwise::laiath_esimd_sigmoid(d_gate.as_ptr(), d_sig.as_mut_ptr(), n_v as i32) };
            assert_eq!(rc, 0, "esimd_sigmoid rc");
            let (o, st, cn, sg) = (rd(&d_out), rd(&d_state), rd(&d_csn), rd(&d_sig));
            assert!(o[..m * v_dim].iter().chain(&st).all(|v| v.is_finite()));
            assert!(o[..m * v_dim].iter().any(|v| *v != 0.0));
            assert!(st.iter().zip(&state0).any(|(a, b)| a != b), "state not updated");
            let mut all: Vec<f32> = o[..m * v_dim].iter().chain(&st).chain(&cn).chain(&sg).copied().collect();
            for t in 0..m.saturating_sub(1) {
                all.extend(rd(&slot_st[t]));
                all.extend(rd(&slot_cs[t]));
            }
            last = all.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
            last.clone()
        });
        println!("R2R-HASH r2r_qwen4exp_gdn_core_rows input={input} m={m} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (qwen4exp gdn_core_rows R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// KD-6 fused DPAS gate/up + SwiGLU (q4e MoE prefill, esimd_moe_gate_up_iq_dpas_lgrf.cpp; selected inside
// laiath_esimd_moe_gate_up_swiglu_iq_dpas for nrows % 128 == 0). IQ2_S / IQ2_XXS / IQ1_M at the q4e expert
// shape 640 x 2560, one multi-tile call whose tile list covers: a single 1-pair tile, a lone partial tile (17),
// a full same-slot pair (64 + 64 = 128 pairs, all 8 token groups), a run of three tiles (pair 64 + 64, then a
// lone leader of 30), a pair with a partial follower (64 + 6), and a null slot that is itself a tile pair
// (64 + 36, +0 rows). The output is sentinel-filled once and never re-zeroed; R2R bit-exact over R2R_RUNS
// launches, pair rows past the last tile keep the sentinel, null rows are +0, no live row keeps the sentinel.
// The printed R2R-HASH per dtype is a pure function of the inputs: equal hashes from two builds = equal outputs.
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_kd6_gate_up_iq_dpas_fused() {
    use laiath_kernels::dequant_iq2::laiath_esimd_moe_gate_up_swiglu_iq_dpas;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const N_FF: usize = 640;
    const HID: usize = 2560;
    const M: usize = 300;
    const SENT: u16 = 0x7FA5; // bf16 NaN payload: never produced by the kernel
    // (slot, nt) tiles in order; same-slot tiles are adjacent (the host KD6_TILE = 64 split).
    let plan: [(usize, usize); 10] = [(0, 1), (1, 17), (2, 64), (2, 64), (3, 64), (3, 64), (3, 30), (4, 64), (4, 6), (5, 64)];
    let plan_null: [(usize, usize); 1] = [(5, 36)];
    let null_slot = 5usize;
    let slots = 6usize;
    let mut tiles: Vec<i32> = Vec::new();
    let mut slot_of: Vec<usize> = Vec::new();
    let mut off = 0usize;
    for &(s, nt) in plan.iter().chain(plan_null.iter()) {
        tiles.extend_from_slice(&[s as i32, off as i32, nt as i32]);
        slot_of.extend(std::iter::repeat_n(s, nt));
        off += nt;
    }
    let n_pairs = off;
    let n_tiles = (tiles.len() / 3) as i32;
    let mut st = 0x6D_2026u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let tok_idx: Vec<i32> = (0..n_pairs).map(|_| (next() % M as u64) as i32).collect();
    let bf = |v: f32| -> u16 { let u = v.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
    let xb: Vec<u16> = (0..M * HID).map(|i| bf(((i as f32) * 0.000_917).sin())).collect();
    let up16 = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upi = |v: &[i32]| { let d = gpu.alloc::<i32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let up64 = |v: &[u64]| { let d = gpu.alloc::<u64>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upb = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (dt, dti, dx) = (upi(&tiles), upi(&tok_idx), up16(&xb));
    let rows_alloc = n_pairs + 2;
    for &(dtype, name, bb) in &[(22u32, "IQ2_S", 82usize), (16, "IQ2_XXS", 66), (29, "IQ1_M", 56)] {
        // Random bytes with every block scale a finite normal fp16 (|d| in 2^-7..2^-3).
        let mut gen_w = |n: usize| -> Vec<u8> {
            let mut w: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            for blk in w.chunks_mut(bb) {
                if dtype == 29 { blk[55] = (blk[55] & 0x8F) | 0x20; } else { blk[1] = (blk[1] & 0x83) | 0x20; }
            }
            w
        };
        let bytes = N_FF * HID / 256 * bb;
        let bufs: Vec<_> = (0..slots).map(|_| (upb(&gen_w(bytes)), upb(&gen_w(bytes)))).collect();
        let mut gp: Vec<u64> = bufs.iter().map(|(g, _)| g.as_ptr() as u64).collect();
        let up: Vec<u64> = bufs.iter().map(|(_, u)| u.as_ptr() as u64).collect();
        gp[null_slot] = 0;
        let (dgp, dup) = (up64(&gp), up64(&up));
        let dy = up16(&vec![SENT; rows_alloc * N_FF]);
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                laiath_esimd_moe_gate_up_swiglu_iq_dpas(
                    dtype as i32, dgp.as_ptr() as *const *const u8, dup.as_ptr() as *const *const u8, dt.as_ptr(),
                    n_tiles, dti.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), N_FF as i32, HID as i32)
            };
            assert_eq!(rc, 0, "{name} kd6 dpas gate/up rc");
            gpu.sync();
            let mut h = vec![0u16; rows_alloc * N_FF];
            dy.copy_to_host(&mut h).expect("d2h");
            last = h.iter().flat_map(|x| x.to_le_bytes()).collect();
            last.clone()
        });
        let h: Vec<u16> = last.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert!(h[n_pairs * N_FF..].iter().all(|&v| v == SENT), "{name}: a row past the last pair was written");
        for (i, &s) in slot_of.iter().enumerate() {
            let row = &h[i * N_FF..(i + 1) * N_FF];
            if s == null_slot {
                assert!(row.iter().all(|&v| v == 0), "{name}: null-slot pair {i} not +0");
            } else {
                assert!(row.iter().all(|&v| v != SENT), "{name}: live pair {i} (slot {s}) not fully written");
                assert!(row.iter().any(|&v| v != 0), "{name}: live pair {i} (slot {s}) all zero");
            }
        }
        println!("R2R-HASH r2r_kd6_gate_up_iq_dpas_fused {name} pairs={n_pairs} tiles={n_tiles} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (kd6 fused gate/up dpas R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// KD-6 DPAS Q2_0 MoE down (q4e MoE prefill, laiath_esimd_moe_down_q2_0_dpas): nrows % 16 == 0, ncols >= 128 and a
// 64-byte aligned input select the 16-row-tile kernel in the LGRF DLL (esimd_moe_down_q2_0_dpas_lgrf.cpp). Shapes:
// the q4e expert down 2560 x 640 and a small 32 x 128 (two 16-row threads in one work-group). One multi-tile call
// whose tile list covers: a 1-pair tile (nt 1), lone partial tiles (17, 30), full tiles (nt 64, same-slot runs), a
// tile with a 6-pair partial group, a tile past one 64-pair chunk (100 = 64 + 36), and a null slot (40 pairs, +0
// rows). Pairs scatter to a shuffled out_idx inside a larger output; the output is sentinel-filled once and never
// re-zeroed: R2R bit-exact over R2R_RUNS launches, unused output rows keep the sentinel, null rows are +0, no live
// row keeps the sentinel. The printed R2R-HASH per shape is a pure function of the inputs: equal hashes from two
// builds = equal outputs (the 97cb6ad6b build runs Q2_0DownDpasKernel<4> on the same inputs).
// ---------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_kd6_down_q2_0_dpas_16row() {
    use laiath_kernels::dequant_q2_0::laiath_esimd_moe_down_q2_0_dpas;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const SENT: u32 = 0x7F80_00A5; // f32 NaN payload: never produced by the kernel
    const EXTRA_ROWS: usize = 7;  // output rows no pair maps to
    // (slot, nt) tiles in order; same-slot tiles are adjacent.
    let plan: [(usize, usize); 10] = [(0, 1), (1, 17), (2, 64), (2, 64), (3, 64), (3, 30), (4, 40), (5, 64), (5, 6), (6, 100)];
    let null_slot = 4usize;
    let slots = 7usize;
    let mut tiles: Vec<i32> = Vec::new();
    let mut slot_of: Vec<usize> = Vec::new();
    let mut off = 0usize;
    for &(s, nt) in plan.iter() {
        tiles.extend_from_slice(&[s as i32, off as i32, nt as i32]);
        slot_of.extend(std::iter::repeat_n(s, nt));
        off += nt;
    }
    let n_pairs = off;
    let n_tiles = (tiles.len() / 3) as i32;
    let n_out = n_pairs + EXTRA_ROWS;
    let mut st = 0x6D_2047u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    // Shuffled scatter: pair i -> output row perm[i] (Fisher-Yates over all n_out rows, first n_pairs used).
    let mut perm: Vec<i32> = (0..n_out as i32).collect();
    for i in (1..n_out).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    let out_idx: Vec<i32> = perm[..n_pairs].to_vec();
    let bf = |v: f32| -> u16 { let u = v.to_bits(); ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16 };
    let up16 = |v: &[u16]| { let d = gpu.alloc::<u16>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upi = |v: &[i32]| { let d = gpu.alloc::<i32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upu = |v: &[u32]| { let d = gpu.alloc::<u32>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let up64 = |v: &[u64]| { let d = gpu.alloc::<u64>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let upb = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).expect("alloc"); d.copy_from_host(v).expect("h2d"); d };
    let (dt, doi) = (upi(&tiles), upi(&out_idx));
    for &(nrows, ncols) in &[(2560usize, 640usize), (32, 128)] {
        let xb: Vec<u16> = (0..n_pairs * ncols).map(|i| bf(((i as f32) * 0.000_731).sin())).collect();
        let dx = up16(&xb);
        // Random Q2_0 bytes with every block scale a finite normal fp16 (|d| in 2^-7..2^-3).
        let mut gen_w = |n: usize| -> Vec<u8> {
            let mut w: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            for blk in w.chunks_mut(18) { blk[1] = (blk[1] & 0x83) | 0x20; }
            w
        };
        let bytes = nrows * ncols / 64 * 18;
        let bufs: Vec<_> = (0..slots).map(|_| upb(&gen_w(bytes))).collect();
        let mut wp: Vec<u64> = bufs.iter().map(|b| b.as_ptr() as u64).collect();
        wp[null_slot] = 0;
        let dwp = up64(&wp);
        let dy = upu(&vec![SENT; n_out * nrows]);
        let mut last = Vec::new();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                laiath_esimd_moe_down_q2_0_dpas(
                    dwp.as_ptr() as *const *const u8, dt.as_ptr(), n_tiles, dx.as_ptr(), doi.as_ptr(),
                    dy.as_mut_ptr() as *mut f32, nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "{nrows}x{ncols} kd6 dpas down rc");
            gpu.sync();
            let mut h = vec![0u32; n_out * nrows];
            dy.copy_to_host(&mut h).expect("d2h");
            last = h.iter().flat_map(|x| x.to_le_bytes()).collect();
            last.clone()
        });
        let h: Vec<u32> = last.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        for &r in &perm[n_pairs..] {
            let r = r as usize;
            assert!(h[r * nrows..(r + 1) * nrows].iter().all(|&v| v == SENT), "{nrows}x{ncols}: unused output row {r} was written");
        }
        for (i, &s) in slot_of.iter().enumerate() {
            let o = out_idx[i] as usize;
            let row = &h[o * nrows..(o + 1) * nrows];
            if s == null_slot {
                assert!(row.iter().all(|&v| v == 0), "{nrows}x{ncols}: null-slot pair {i} not +0");
            } else {
                assert!(row.iter().all(|&v| v != SENT), "{nrows}x{ncols}: live pair {i} (slot {s}) not fully written");
                assert!(row.iter().any(|&v| v != 0), "{nrows}x{ncols}: live pair {i} (slot {s}) all zero");
            }
        }
        println!("R2R-HASH r2r_kd6_down_q2_0_dpas_16row {nrows}x{ncols} pairs={n_pairs} tiles={n_tiles} {:016x}", kd1_fnv(&last));
    }
    println!("*** PASS (kd6 dpas down 16-row R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// t549 (task 12-11-qwen38-flash-iq2-mtp): bf16-weight serial-K DPAS GEMM core through the
// qwen4exp-only entry `laiath_bf16w_gemm_dpas_f32io` (d-t1122-isolate). The shared
// `laiath_bf16w_gemm_f32io` (grain > 0) and `laiath_qwen4moe_bf16w_gemm_bf16in` run the
// origin/main oneDNN tiles again and are not covered here.
// Six kernel_optimizer contract shapes plus an N % 16 != 0 shape (masked-scatter store);
// output allocated once and never zeroed; two unrelated launches interleaved between
// target launches. Serial-K, no SLM / atomics: every run must be bit-exact.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_t549_bf16w_dpas_grain() {
    use laiath_kernels::bf16w::laiath_bf16w_gemm_dpas_f32io;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    // (N, K, m)
    let shapes: [(usize, usize, usize); 7] =
        [(320, 10240, 2048), (10240, 320, 2048), (48, 2560, 1152), (2560, 2560, 8192), (320, 10240, 61), (320, 10240, 4), (40, 2560, 130)];
    let mut st = 0x549_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    for (i, &(n, k, m)) in shapes.iter().enumerate() {
        let w: Vec<u16> = (0..n * k).map(|_| { let v = ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0; (v.to_bits() >> 16) as u16 }).collect();
        let x: Vec<f32> = (0..m * k).map(|j| ((j as f32) * 0.000_613 + i as f32).sin()).collect();
        let dw = gpu.alloc::<u16>(n * k).unwrap();
        let dx = gpu.alloc::<f32>(m * k).unwrap();
        dw.copy_from_host(&w).unwrap();
        dx.copy_from_host(&x).unwrap();
        let dy = gpu.alloc::<f32>(m * n).unwrap(); // never zeroed
        let mut launch = || -> Vec<u8> {
            unsafe {
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
                let rc = laiath_bf16w_gemm_dpas_f32io(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), m as i32, n as i32, k as i32);
                assert_eq!(rc, 0, "t549 dpas rc {n}x{k} m={m}");
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
            }
            let mut h = vec![0f32; m * n];
            dy.copy_to_host(&mut h).unwrap();
            h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
        };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
        let out = launch();
        println!("R2R-HASH r2r_t549_bf16w_dpas_grain {n}x{k} m={m} entry=dpas {:016x}", kd1_fnv(&out));
    }
    println!("*** PASS (t549 bf16w dpas R2R, bf16w_gemm_dpas_f32io bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer decode attention (`laiath_muse_glimmer_decode_attn_gated_lgrf`, LGRF lib; 32 q / 2 kv heads,
// head_dim 128, page 64, sigmoid gate): the kernel_optimizer contract cases (context 8101 and 4036, window 2048 and
// 0), the boundary contexts 2049, 4097, 8192 (window 2048) through the production entry, and context 1 / 65 through
// the `_span` entry (min_span 1; the production entry declines short spans). Split-K over pages with an SLM fold of
// four sub-streams and a merge kernel that folds partials across four threads through SLM: every run bit-exact.
// Part buffers and dst are allocated once and never zeroed; unrelated launches interleave the target launches.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_decode_attention_paged_gated() {
    use laiath_kernels::attention::{laiath_muse_glimmer_decode_attn_gated_lgrf, laiath_muse_glimmer_decode_attn_gated_lgrf_span};
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (hq, hkv, hd, page, pool_blocks) = (32usize, 2usize, 128usize, 64usize, 160usize);
    let mut st = 0x4d47_4441_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut unit = move || ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
    let bf = |v: f32| -> u16 { let u = v.to_bits(); ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16 };
    let q: Vec<f32> = (0..hq * hd).map(|i| 2.0 * unit() + 0.5 * ((i % hd) as f32 * 0.37).sin()).collect();
    let gate: Vec<f32> = (0..hq * hd).map(|_| 3.0 * unit()).collect();
    let rows = pool_blocks * page;
    let k: Vec<u16> = (0..rows * hkv * hd).map(|i| bf(unit() + 0.5 * ((i % hd) as f32 * 0.37).sin())).collect();
    let v: Vec<u16> = (0..rows * hkv * hd).map(|_| bf(2.0 * unit())).collect();
    // scrambled block table: 128 distinct blocks of the 160-block pool
    let bt: Vec<i32> = (0..128).map(|i| ((i * 37 + 11) % pool_blocks) as i32).collect();
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    let d_g = gpu.alloc::<f32>(gate.len()).unwrap();
    let d_k = gpu.alloc::<u16>(k.len()).unwrap();
    let d_v = gpu.alloc::<u16>(v.len()).unwrap();
    let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    d_g.copy_from_host(&gate).unwrap();
    d_k.copy_from_host(&k).unwrap();
    d_v.copy_from_host(&v).unwrap();
    d_bt.copy_from_host(&bt).unwrap();
    const SLOTS: usize = 32768;
    let d_po = gpu.alloc::<f32>(SLOTS * hd).unwrap(); // never zeroed
    let d_pm = gpu.alloc::<f32>(SLOTS).unwrap();
    let d_pl = gpu.alloc::<f32>(SLOTS).unwrap();
    let d_dst = gpu.alloc::<f32>(hq * hd).unwrap();
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let scale = 1.0f32 / (hd as f32).sqrt();
    // (context, window, production entry)
    let cases: [(usize, usize, bool); 9] = [
        (8101, 2048, true), (8101, 0, true), (4036, 2048, true), (4036, 0, true),
        (2049, 2048, true), (4097, 2048, true), (8192, 2048, true), (1, 2048, false), (65, 0, false),
    ];
    for &(ctx, win, prod) in &cases {
        let mut launch = || -> Vec<u8> {
            unsafe {
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
                let rc = if prod {
                    laiath_muse_glimmer_decode_attn_gated_lgrf(d_q.as_ptr(), d_dst.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(),
                        d_pl.as_mut_ptr(), 1, ctx as i32, 32, 2, 128, scale, ctx as i32 - 1, 2, 256, 256, d_k.as_ptr(), d_v.as_ptr(),
                        d_bt.as_ptr(), page as i32, 0, win as i32, d_g.as_ptr())
                } else {
                    laiath_muse_glimmer_decode_attn_gated_lgrf_span(d_q.as_ptr(), d_dst.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(),
                        d_pl.as_mut_ptr(), 1, ctx as i32, 32, 2, 128, scale, ctx as i32 - 1, d_k.as_ptr(), d_v.as_ptr(),
                        d_bt.as_ptr(), page as i32, win as i32, d_g.as_ptr(), 1)
                };
                assert_eq!(rc, 0, "mgda r2r ctx={ctx} win={win} prod={prod}: rc {rc}");
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
            }
            gpu.sync();
            let mut h = vec![0f32; hq * hd];
            d_dst.copy_to_host(&mut h).unwrap();
            assert!(h.iter().all(|x| x.is_finite()), "mgda r2r ctx={ctx} win={win}: non-finite output");
            h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
        };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
        let out = launch();
        println!("R2R-HASH r2r_muse_glimmer_decode_attention_paged_gated ctx={ctx} win={win} entry={} {:016x}",
            if prod { "prod" } else { "span" }, kd1_fnv(&out));
    }
    println!("*** PASS (muse-glimmer decode attention R2R, {} cases bit-exact x{R2R_RUNS}) ***", cases.len());
}

// ---------------------------------------------------------------------------
// Muse-Glimmer single-token decode attention past 8192 keys: muse_glimmer/layer.rs decode_attention calls the verify
// attention entry (`laiath_muse_glimmer_verify_attn_gated_lgrf`, LGRF lib) at m = 1 there. Contexts 16384 and 65536,
// window 0 and 2048, scrambled 1024-page block table over a 1100-block pool. Partial buffers are poisoned with NaN
// before every launch (a partial read before its write shows as a non-finite or changed output); unrelated launches
// interleave the target launches; every run byte-identical.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_decode_attention_long_verify_m1() {
    use laiath_kernels::attention::laiath_muse_glimmer_verify_attn_gated_lgrf;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (hq, hkv, hd, page, pool_blocks, npages) = (32usize, 2usize, 128usize, 64usize, 1100usize, 1024usize);
    let mut st = 0x4d47_564d_u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut unit = move || ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
    let bf = |v: f32| -> u16 { let u = v.to_bits(); ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16 };
    let q: Vec<f32> = (0..hq * hd).map(|i| 2.0 * unit() + 0.5 * ((i % hd) as f32 * 0.37).sin()).collect();
    let gate: Vec<f32> = (0..hq * hd).map(|_| 3.0 * unit()).collect();
    let rows = pool_blocks * page;
    let k: Vec<u16> = (0..rows * hkv * hd).map(|i| bf(unit() + 0.5 * ((i % hd) as f32 * 0.37).sin())).collect();
    let v: Vec<u16> = (0..rows * hkv * hd).map(|_| bf(2.0 * unit())).collect();
    // scrambled block table: 1024 distinct blocks of the 1100-block pool (37 is coprime with 1100)
    let bt: Vec<i32> = (0..npages).map(|i| ((i * 37 + 11) % pool_blocks) as i32).collect();
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    let d_g = gpu.alloc::<f32>(gate.len()).unwrap();
    let d_k = gpu.alloc::<u16>(k.len()).unwrap();
    let d_v = gpu.alloc::<u16>(v.len()).unwrap();
    let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    d_g.copy_from_host(&gate).unwrap();
    d_k.copy_from_host(&k).unwrap();
    d_v.copy_from_host(&v).unwrap();
    d_bt.copy_from_host(&bt).unwrap();
    // 4096 slots serve one row at every context (32 heads x at most 128 chunks)
    const SLOTS: usize = 4096;
    let d_po = gpu.alloc::<f32>(SLOTS * hd).unwrap();
    let d_pm = gpu.alloc::<f32>(SLOTS).unwrap();
    let d_pl = gpu.alloc::<f32>(SLOTS).unwrap();
    let d_dst = gpu.alloc::<f32>(hq * hd).unwrap();
    let (nan_po, nan_s) = (vec![f32::NAN; SLOTS * hd], vec![f32::NAN; SLOTS]);
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let cases: [(usize, usize); 4] = [(16384, 0), (16384, 2048), (65536, 0), (65536, 2048)];
    for &(ctx, win) in &cases {
        let mut launch = || -> Vec<u8> {
            d_po.copy_from_host(&nan_po).unwrap();
            d_pm.copy_from_host(&nan_s).unwrap();
            d_pl.copy_from_host(&nan_s).unwrap();
            unsafe {
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
                let rc = laiath_muse_glimmer_verify_attn_gated_lgrf(d_q.as_ptr(), d_dst.as_mut_ptr(), d_po.as_mut_ptr(),
                    d_pm.as_mut_ptr(), d_pl.as_mut_ptr(), SLOTS as i32, 1, 32, 2, 128, scale, ctx as i32 - 1,
                    d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), page as i32, win as i32, d_g.as_ptr());
                assert_eq!(rc, 0, "mgva m1 r2r ctx={ctx} win={win}: rc {rc}");
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
            }
            gpu.sync();
            let mut h = vec![0f32; hq * hd];
            d_dst.copy_to_host(&mut h).unwrap();
            assert!(h.iter().all(|x| x.is_finite()), "mgva m1 r2r ctx={ctx} win={win}: non-finite output");
            h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
        };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
        let out = launch();
        println!("R2R-HASH r2r_muse_glimmer_decode_attention_long_verify_m1 ctx={ctx} win={win} {:016x}", kd1_fnv(&out));
    }
    println!("*** PASS (muse-glimmer long decode attention via verify m=1 R2R, {} cases bit-exact x{R2R_RUNS}) ***",
        cases.len());
}

// ---------------------------------------------------------------------------
// Muse-Glimmer verify attention with the chunk K / V shared by the rows (`laiath_muse_glimmer_verify_attn_rows_gated_lgrf`,
// LGRF lib; the verify forward's attention). m = 3 (one row per WG), 8 and 16 (several rows per WG in passes) at
// contexts 16384 and 65536 (the last row attends ctx keys), window 0 and 2048, 16 distinct query / gate rows,
// scrambled 1024-page block table over a 1100-block pool. Partial buffers are poisoned with NaN before every launch;
// unrelated launches interleave the target launches; every run byte-identical.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_verify_attention_rows_shared() {
    use laiath_kernels::attention::laiath_muse_glimmer_verify_attn_rows_gated_lgrf;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (hq, hkv, hd, page, pool_blocks, npages, mmax) = (32usize, 2usize, 128usize, 64usize, 1100usize, 1024usize, 16usize);
    let mut st = 0x4d47_5652_5232_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut unit = move || ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
    let bf = |v: f32| -> u16 { let u = v.to_bits(); ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16 };
    let q: Vec<f32> = (0..mmax * hq * hd).map(|i| 2.0 * unit() + 0.5 * ((i % hd) as f32 * 0.37).sin()).collect();
    let gate: Vec<f32> = (0..mmax * hq * hd).map(|_| 3.0 * unit()).collect();
    let rows = pool_blocks * page;
    let k: Vec<u16> = (0..rows * hkv * hd).map(|i| bf(unit() + 0.5 * ((i % hd) as f32 * 0.37).sin())).collect();
    let v: Vec<u16> = (0..rows * hkv * hd).map(|_| bf(2.0 * unit())).collect();
    // scrambled block table: 1024 distinct blocks of the 1100-block pool (37 is coprime with 1100)
    let bt: Vec<i32> = (0..npages).map(|i| ((i * 37 + 11) % pool_blocks) as i32).collect();
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    let d_g = gpu.alloc::<f32>(gate.len()).unwrap();
    let d_k = gpu.alloc::<u16>(k.len()).unwrap();
    let d_v = gpu.alloc::<u16>(v.len()).unwrap();
    let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    d_g.copy_from_host(&gate).unwrap();
    d_k.copy_from_host(&k).unwrap();
    d_v.copy_from_host(&v).unwrap();
    d_bt.copy_from_host(&bt).unwrap();
    // 4096 slots per row serve every context (32 heads x at most 128 chunks)
    let slots = mmax * 4096;
    let d_po = gpu.alloc::<f32>(slots * hd).unwrap();
    let d_pm = gpu.alloc::<f32>(slots).unwrap();
    let d_pl = gpu.alloc::<f32>(slots).unwrap();
    let d_dst = gpu.alloc::<f32>(mmax * hq * hd).unwrap();
    let (nan_po, nan_s) = (vec![f32::NAN; slots * hd], vec![f32::NAN; slots]);
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut cases = 0usize;
    for &(ctx, win) in &[(16384usize, 0usize), (16384, 2048), (65536, 0), (65536, 2048)] {
        for &m in &[3usize, 8, 16] {
            let mut launch = || -> Vec<u8> {
                d_po.copy_from_host(&nan_po).unwrap();
                d_pm.copy_from_host(&nan_s).unwrap();
                d_pl.copy_from_host(&nan_s).unwrap();
                unsafe {
                    elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
                    let rc = laiath_muse_glimmer_verify_attn_rows_gated_lgrf(d_q.as_ptr(), d_dst.as_mut_ptr(),
                        d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(), slots as i32, m as i32, 32, 2, 128,
                        scale, (ctx - m) as i32, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), page as i32, win as i32,
                        d_g.as_ptr());
                    assert_eq!(rc, 0, "mgvr r2r ctx={ctx} win={win} m={m}: rc {rc}");
                    elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
                }
                gpu.sync();
                let mut h = vec![0f32; m * hq * hd];
                d_dst.copy_to_host(&mut h).unwrap();
                assert!(h.iter().all(|x| x.is_finite()), "mgvr r2r ctx={ctx} win={win} m={m}: non-finite output");
                h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
            };
            r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
            let out = launch();
            println!("R2R-HASH r2r_muse_glimmer_verify_attention_rows_shared ctx={ctx} win={win} m={m} {:016x}",
                kd1_fnv(&out));
            cases += 1;
        }
    }
    println!("*** PASS (muse-glimmer shared-K/V verify attention R2R, {cases} cases bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer prefill dense IQ3_XXS GEMM (`laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in`, LGRF lib): the four
// served shapes (19968 x 6656 gate / up, 6656 x 19968 down, 4096 x 6656 q / gate, 6656 x 4096 o) at M = 512 and 361.
// Weight decode into a 3-deep SLM ring under named barriers, one fixed ascending-k DPAS chain per output element:
// every run bit-exact. The output buffer is never cleared; unrelated launches interleave the target launches.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_prefill_iq3xxs_gemm() {
    use laiath_kernels::dequant_iq::laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let mut cases = 0usize;
    for (si, &(n, k)) in [(19968usize, 6656usize), (6656, 19968), (4096, 6656), (6656, 4096)].iter().enumerate() {
        let mut st = 0x4d47_5047_5232_0001u64 + si as u64;
        let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
        let nblk = n * k / 256;
        let mut w = vec![0u8; nblk * 98];
        for c in w.chunks_mut(8) { let v = next().to_le_bytes(); c.copy_from_slice(&v[..c.len()]); }
        for b in 0..nblk {
            let r = next();
            let d = half::f16::from_f32((1.0 + ((r >> 20) & 0xFFFF) as f32 / 65536.0) * (2f32).powi(-13 + (r % 3) as i32));
            w[b * 98..b * 98 + 2].copy_from_slice(&d.to_bits().to_le_bytes());
        }
        let m_max = 512usize;
        let x: Vec<f32> = (0..m_max * k).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
        let d_w = gpu.alloc::<u8>(w.len()).unwrap();
        let d_x = gpu.alloc::<f32>(x.len()).unwrap();
        let d_y = gpu.alloc::<f32>(m_max * n).unwrap(); // never zeroed
        d_w.copy_from_host(&w).unwrap();
        d_x.copy_from_host(&x).unwrap();
        for &m in &[512usize, 361] {
            let mut launch = || -> Vec<u8> {
                unsafe {
                    elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
                    let rc = laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in(18, d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(),
                        m as i32, n as i32, k as i32, 256);
                    assert_eq!(rc, 0, "mgpg r2r {n}x{k} m={m}: rc {rc}");
                    elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
                }
                gpu.sync();
                let mut h = vec![0f32; m * n];
                d_y.copy_to_host(&mut h).unwrap();
                assert!(h.iter().all(|x| x.is_finite()), "mgpg r2r {n}x{k} m={m}: non-finite output");
                h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
            };
            r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
            let out = launch();
            println!("R2R-HASH r2r_muse_glimmer_prefill_iq3xxs_gemm {n}x{k} m={m} {:016x}", kd1_fnv(&out));
            cases += 1;
        }
    }
    println!("*** PASS (muse-glimmer prefill IQ3_XXS GEMM R2R, {cases} cases bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer decode K/V Q8_0 matvec (`laiath_muse_glimmer_q8_0_kv_decode_m1_soa`): ncols 6656, nrows 256 (the
// production K / V shape), 257 and 1. K split 8 per row, partials summed in k order by thread 0 of the work-group
// after one SLM barrier: every run bit-exact. The output buffer is never cleared; unrelated launches interleave.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_q8_0_kv_decode_m1_soa() {
    use laiath_kernels::dequant::laiath_muse_glimmer_q8_0_kv_decode_m1_soa;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const NCOLS: usize = 6656;
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let mut cases = 0usize;
    for (si, &nrows) in [256usize, 257, 1].iter().enumerate() {
        let mut st = 0x4d47_4b56_5232_0001u64 + si as u64;
        let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
        let nb = NCOLS / 32;
        let d: Vec<u16> = (0..nrows * nb)
            .map(|_| half::f16::from_f32(8e-4 * (0.5 + (next() >> 40) as f32 / (1u64 << 24) as f32)).to_bits()).collect();
        let q: Vec<i8> = (0..nrows * NCOLS).map(|_| (next() >> 56) as u8 as i8).collect();
        let x: Vec<f32> = (0..NCOLS).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 3.0).collect();
        let d_s = gpu.alloc::<u16>(d.len()).unwrap();
        let d_v = gpu.alloc::<i8>(q.len()).unwrap();
        let d_x = gpu.alloc::<f32>(NCOLS).unwrap();
        let d_y = gpu.alloc::<f32>(nrows).unwrap(); // never zeroed
        d_s.copy_from_host(&d).unwrap();
        d_v.copy_from_host(&q).unwrap();
        d_x.copy_from_host(&x).unwrap();
        let mut launch = || -> Vec<u8> {
            unsafe {
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
                let rc = laiath_muse_glimmer_q8_0_kv_decode_m1_soa(d_s.as_ptr() as *const u8, d_v.as_ptr() as *const u8,
                    d_x.as_ptr(), d_y.as_mut_ptr(), nrows as i32, NCOLS as i32);
                assert_eq!(rc, 0, "mgkv r2r nrows={nrows}: rc {rc}");
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
            }
            gpu.sync();
            let mut h = vec![0f32; nrows];
            d_y.copy_to_host(&mut h).unwrap();
            assert!(h.iter().all(|x| x.is_finite()), "mgkv r2r nrows={nrows}: non-finite output");
            h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
        };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
        let out = launch();
        println!("R2R-HASH r2r_muse_glimmer_q8_0_kv_decode_m1_soa nrows={nrows} {:016x}", kd1_fnv(&out));
        cases += 1;
    }
    println!("*** PASS (muse-glimmer decode K/V Q8_0 matvec R2R, {cases} cases bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer Q4_K lm_head (`laiath_muse_glimmer_q4k_lm_head_m1_soa`): the production shape 202048 x 6656 (the only
// shape it serves), seeded random SoA planes. K split 2 per row, the two partials summed in k order by k-slice 0 after
// one SLM barrier: every run bit-exact. The output buffer is never cleared; unrelated launches interleave.
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_q4k_lm_head_m1_soa() {
    use laiath_kernels::dequant::laiath_muse_glimmer_q4k_lm_head_m1_soa;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const NR: usize = 202048;
    const NC: usize = 6656;
    const NBLK: usize = NR * (NC / 256);
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let mut st = 0x4d47_4c4d_5232_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let d: Vec<u16> = (0..NBLK).map(|_| half::f16::from_f32(2e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
    let dm: Vec<u16> = (0..NBLK).map(|_| half::f16::from_f32(1e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits()).collect();
    let mut sc = vec![0u8; NBLK * 12];
    let mut qs = vec![0u8; NBLK * 128];
    for c in sc.chunks_exact_mut(8).chain(qs.chunks_exact_mut(8)) { c.copy_from_slice(&next().to_le_bytes()); }
    let x: Vec<f32> = (0..NC).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    let d_d = gpu.alloc::<u16>(NBLK).unwrap();
    let d_m = gpu.alloc::<u16>(NBLK).unwrap();
    let d_s = gpu.alloc::<u8>(sc.len()).unwrap();
    let d_q = gpu.alloc::<u8>(qs.len()).unwrap();
    let d_x = gpu.alloc::<f32>(NC).unwrap();
    let d_y = gpu.alloc::<f32>(NR).unwrap(); // never zeroed
    d_d.copy_from_host(&d).unwrap();
    d_m.copy_from_host(&dm).unwrap();
    d_s.copy_from_host(&sc).unwrap();
    d_q.copy_from_host(&qs).unwrap();
    d_x.copy_from_host(&x).unwrap();
    drop((sc, qs));
    let mut launch = || -> Vec<u8> {
        unsafe {
            elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
            let rc = laiath_muse_glimmer_q4k_lm_head_m1_soa(d_d.as_ptr() as *const u8, d_m.as_ptr() as *const u8,
                d_s.as_ptr(), d_q.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), NR as i32, NC as i32);
            assert_eq!(rc, 0, "mglm r2r: rc {rc}");
            elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
        }
        gpu.sync();
        let mut h = vec![0f32; NR];
        d_y.copy_to_host(&mut h).unwrap();
        assert!(h.iter().all(|x| x.is_finite()), "mglm r2r: non-finite output");
        h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
    let out = launch();
    println!("R2R-HASH r2r_muse_glimmer_q4k_lm_head_m1_soa {NR}x{NC} {:016x}", kd1_fnv(&out));
    println!("*** PASS (muse-glimmer Q4_K lm_head R2R, bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer decode RMSNorm (`laiath_muse_glimmer_rms_norm_f32_6656`): the one shape it serves (1 x 6656), at both
// muse eps values and in place. One 16-thread work-group, fixed slice ownership, fixed in-register and 16-way SLM
// reduce order, no atomics: every run bit-exact. The output buffer is never cleared; unrelated launches interleave.
// The R2R-HASH lines are the cross-process self-check (two invocations must print the same hashes).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_rms_norm_f32_6656() {
    use laiath_kernels::elementwise_q4_0::laiath_muse_glimmer_rms_norm_f32_6656;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const NC: usize = 6656;
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let mut st = 0x4d47_524e_5232_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let mut x: Vec<f32> = (0..NC).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 3.0).collect();
    for k in 0..13 { x[k * 509 + 7] *= 100.0; }
    let w: Vec<f32> = (0..NC).map(|_| 0.5 + (next() >> 40) as f32 / (1u64 << 24) as f32).collect();
    let d_x = gpu.alloc::<f32>(NC).unwrap();
    let d_w = gpu.alloc::<f32>(NC).unwrap();
    let d_y = gpu.alloc::<f32>(NC).unwrap(); // never zeroed
    let d_ip = gpu.alloc::<f32>(NC).unwrap();
    d_x.copy_from_host(&x).unwrap();
    d_w.copy_from_host(&w).unwrap();
    let mut all = Vec::new();
    for (name, eps, in_place) in [("eps1e-5", 1e-5f32, false), ("eps1e-8", 1e-8f32, false), ("inplace_eps1e-5", 1e-5f32, true)] {
        let mut launch = || -> Vec<u8> {
            if in_place {
                d_ip.copy_from_host(&x).unwrap();
            }
            unsafe {
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
                let rc = if in_place {
                    laiath_muse_glimmer_rms_norm_f32_6656(d_ip.as_ptr(), d_w.as_ptr(), d_ip.as_mut_ptr(), 1, NC as i32, eps)
                } else {
                    laiath_muse_glimmer_rms_norm_f32_6656(d_x.as_ptr(), d_w.as_ptr(), d_y.as_mut_ptr(), 1, NC as i32, eps)
                };
                assert_eq!(rc, 0, "mgrn r2r {name}: rc {rc}");
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
            }
            gpu.sync();
            let mut h = vec![0f32; NC];
            if in_place {
                d_ip.copy_to_host(&mut h).unwrap();
            } else {
                d_y.copy_to_host(&mut h).unwrap();
            }
            assert!(h.iter().all(|x| x.is_finite()), "mgrn r2r {name}: non-finite output");
            h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
        };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
        let out = launch();
        println!("R2R-HASH r2r_muse_glimmer_rms_norm_f32_6656 {name} 1x{NC} {:016x}", kd1_fnv(&out));
        all.push(out);
    }
    assert_eq!(all[0], all[2], "mgrn r2r: in-place output differs from out-of-place at eps 1e-5");
    println!("*** PASS (muse-glimmer rms_norm 1x6656 R2R, 3 cases bit-exact x{R2R_RUNS}, in-place == out-of-place) ***");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer IQ3_XXS decode attn q + attn output gate pair GEMV (`laiath_muse_glimmer_iq3xxs_decode_m1_pair`): two
// seeded random 4096 x 6656 IQ3_XXS weights, one input. 13 threads per row, the 13 partials of a row summed in thread
// order by thread 0 after one SLM barrier, no atomics: every run bit-exact. The output buffers are never cleared;
// unrelated launches interleave. The R2R-HASH line is the cross-process self-check (two invocations must print the
// same hash).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_iq3xxs_decode_m1_pair() {
    use laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_pair;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let mut st = 0x4d47_5051_5232_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let (nr, nc) = (4096usize, 6656usize);
    let nblk = nr * (nc / 256);
    let mut gen_w = || {
        let mut w = vec![0u8; nblk * 98];
        for c in w.chunks_exact_mut(2) { c.copy_from_slice(&(next() as u16).to_le_bytes()); }
        for b in 0..nblk {
            let d = half::f16::from_f32(2e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits().to_le_bytes();
            w[b * 98] = d[0];
            w[b * 98 + 1] = d[1];
        }
        w
    };
    let w0 = gen_w();
    let w1 = gen_w();
    let mut x: Vec<f32> = (0..nc).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    for k in 0..8 { x[k * 509 + 3] *= 50.0; }
    let d_w0 = gpu.alloc::<u8>(w0.len()).unwrap();
    let d_w1 = gpu.alloc::<u8>(w1.len()).unwrap();
    let d_x = gpu.alloc::<f32>(nc).unwrap();
    let d_y0 = gpu.alloc::<f32>(nr).unwrap(); // never zeroed
    let d_y1 = gpu.alloc::<f32>(nr).unwrap(); // never zeroed
    d_w0.copy_from_host(&w0).unwrap();
    d_w1.copy_from_host(&w1).unwrap();
    d_x.copy_from_host(&x).unwrap();
    drop((w0, w1));
    let mut launch = || -> Vec<u8> {
        unsafe {
            elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
            let rc = laiath_muse_glimmer_iq3xxs_decode_m1_pair(
                d_w0.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), d_y0.as_mut_ptr(), d_y1.as_mut_ptr(), nr as i32, nc as i32);
            assert_eq!(rc, 0, "mgpair r2r: rc {rc}");
            elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
        }
        gpu.sync();
        let mut h = vec![0f32; 2 * nr];
        d_y0.copy_to_host(&mut h[..nr]).unwrap();
        d_y1.copy_to_host(&mut h[nr..]).unwrap();
        assert!(h.iter().all(|x| x.is_finite()), "mgpair r2r: non-finite output");
        h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
    let out = launch();
    println!("R2R-HASH r2r_muse_glimmer_iq3xxs_decode_m1_pair 2x{nr}x{nc} {:016x}", kd1_fnv(&out));
    println!("*** PASS (muse-glimmer IQ3_XXS decode q + gate pair GEMV R2R, both outputs bit-exact x{R2R_RUNS}) ***");
}

// Muse-Glimmer IQ3_XXS decode attn output GEMV (`laiath_muse_glimmer_iq3xxs_decode_m1_attn_out`): a seeded random
// 6656 x 4096 IQ3_XXS weight. 8 threads per row, the 8 partials of a row summed in thread order by thread 0 after one
// SLM barrier, no atomics: every run bit-exact. The output buffer is never cleared; unrelated launches interleave.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_iq3xxs_decode_m1_attn_out() {
    use laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_attn_out;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let mut st = 0x4d47_414f_5232_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let (nr, nc) = (6656usize, 4096usize);
    let nblk = nr * (nc / 256);
    let mut w = vec![0u8; nblk * 98];
    for c in w.chunks_exact_mut(2) { c.copy_from_slice(&(next() as u16).to_le_bytes()); }
    for b in 0..nblk {
        let d = half::f16::from_f32(2e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits().to_le_bytes();
        w[b * 98] = d[0];
        w[b * 98 + 1] = d[1];
    }
    let mut x: Vec<f32> = (0..nc).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    for k in 0..8 { x[k * 509 + 3] *= 50.0; }
    let d_w = gpu.alloc::<u8>(w.len()).unwrap();
    let d_x = gpu.alloc::<f32>(nc).unwrap();
    let d_y = gpu.alloc::<f32>(nr).unwrap(); // never zeroed
    d_w.copy_from_host(&w).unwrap();
    d_x.copy_from_host(&x).unwrap();
    drop(w);
    let mut launch = || -> Vec<u8> {
        unsafe {
            elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
            let rc = laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), nr as i32, nc as i32);
            assert_eq!(rc, 0, "mgao r2r: rc {rc}");
            elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
        }
        gpu.sync();
        let mut h = vec![0f32; nr];
        d_y.copy_to_host(&mut h).unwrap();
        assert!(h.iter().all(|x| x.is_finite()), "mgao r2r: non-finite output");
        h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
    let out = launch();
    println!("R2R-HASH r2r_muse_glimmer_iq3xxs_decode_m1_attn_out {nr}x{nc} {:016x}", kd1_fnv(&out));
    println!("*** PASS (muse-glimmer IQ3_XXS decode attn output GEMV R2R, bit-exact x{R2R_RUNS}) ***");
}

// Muse-Glimmer IQ3_XXS decode FFN gate + FFN up pair GEMV (`laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up`): two
// seeded random 19968 x 6656 IQ3_XXS weights, one input. Persistent work-groups of 13 threads walk 3 chunks of 104 rows;
// the 13 partials of a row are summed in thread order after one SLM barrier per chunk, no atomics: every run
// bit-exact. The output buffers are never cleared; unrelated launches interleave. The R2R-HASH line is the
// cross-process self-check (two invocations must print the same hash).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up() {
    use laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up;
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let mut st = 0x4d47_4646_5232_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let (nr, nc) = (19968usize, 6656usize);
    let nblk = nr * (nc / 256);
    let mut gen_w = || {
        let mut w = vec![0u8; nblk * 98];
        for c in w.chunks_exact_mut(2) { c.copy_from_slice(&(next() as u16).to_le_bytes()); }
        for b in 0..nblk {
            let d = half::f16::from_f32(2e-3 * (0.25 + ((next() >> 40) & 0xFFFF) as f32 / 65536.0)).to_bits().to_le_bytes();
            w[b * 98] = d[0];
            w[b * 98 + 1] = d[1];
        }
        w
    };
    let w0 = gen_w();
    let w1 = gen_w();
    let mut x: Vec<f32> = (0..nc).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    for k in 0..8 { x[k * 509 + 3] *= 50.0; }
    let d_w0 = gpu.alloc::<u8>(w0.len()).unwrap();
    let d_w1 = gpu.alloc::<u8>(w1.len()).unwrap();
    let d_x = gpu.alloc::<f32>(nc).unwrap();
    let d_y0 = gpu.alloc::<f32>(nr).unwrap(); // never zeroed
    let d_y1 = gpu.alloc::<f32>(nr).unwrap(); // never zeroed
    d_w0.copy_from_host(&w0).unwrap();
    d_w1.copy_from_host(&w1).unwrap();
    d_x.copy_from_host(&x).unwrap();
    drop((w0, w1));
    let mut launch = || -> Vec<u8> {
        unsafe {
            elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
            let rc = laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(
                d_w0.as_ptr(), d_w1.as_ptr(), d_x.as_ptr(), d_y0.as_mut_ptr(), d_y1.as_mut_ptr(), nr as i32, nc as i32);
            assert_eq!(rc, 0, "mgffn r2r: rc {rc}");
            elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
        }
        gpu.sync();
        let mut h = vec![0f32; 2 * nr];
        d_y0.copy_to_host(&mut h[..nr]).unwrap();
        d_y1.copy_to_host(&mut h[nr..]).unwrap();
        assert!(h.iter().all(|x| x.is_finite()), "mgffn r2r: non-finite output");
        h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    };
    r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
    let out = launch();
    println!("R2R-HASH r2r_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up 2x{nr}x{nc} {:016x}", kd1_fnv(&out));
    println!("*** PASS (muse-glimmer IQ3_XXS decode FFN gate + up pair GEMV R2R, both outputs bit-exact x{R2R_RUNS}) ***");
}

// ---------------------------------------------------------------------------
// Muse-Glimmer IQ3_XXS m-row verify GEMVs on DPAS (sycl/esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp, LGRF lib):
// `laiath_muse_glimmer_verify_iq3xxs_{qgate_pair,ffn_gate_up,attn_out,ffn_down}_dpas_lgrf` at the served shapes, m in
// {3, 5, 8, 13, 16} (one-tile, two-tile and two-launch forms). Fixed DPAS chain and combine orders, SLM partial buffers
// alternated per row group behind one barrier, no atomics; ffn down writes three K-slice planes into the caller's
// scratch and a combine launch sums them in a fixed order. Every run bit-exact: outputs and scratch are never cleared,
// unrelated launches interleave the target launches. Each case prints an `R2R-HASH` line (FNV-1a of the output bytes).
// ---------------------------------------------------------------------------

/// Which DPAS verify entry `r2r_mg_vfy_dpas` drives.
#[derive(Clone, Copy, PartialEq)]
enum MgVfyDp { QGate, GateUp, AttnOut, Down }

fn r2r_mg_vfy_dpas(op: MgVfyDp, name: &str) {
    use laiath_kernels::dequant::{
        laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf, laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf,
        laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf, laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf,
    };
    let _serial = KD1_GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let (nr, nc, nw, seed) = match op {
        MgVfyDp::QGate => (4096usize, 6656usize, 2usize, 0x4d47_5244_5147_0001u64),
        MgVfyDp::GateUp => (19968, 6656, 2, 0x4d47_5244_4755_0001),
        MgVfyDp::AttnOut => (6656, 4096, 1, 0x4d47_5244_414f_0001),
        MgVfyDp::Down => (6656, 19968, 1, 0x4d47_5244_444e_0001),
    };
    const MM: usize = 16;
    const SCRATCH: usize = 3 * 16 * 6656;
    let noise_n = 1 << 20;
    let d_na = gpu.alloc::<f32>(noise_n).unwrap();
    let d_nb = gpu.alloc::<f32>(noise_n).unwrap();
    d_na.copy_from_host(&vec![0.37f32; noise_n]).unwrap();
    let mut st = seed;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let d_w: Vec<_> = (0..nw).map(|_| {
        let nblk = nr * nc / 256;
        let mut w = vec![0u8; nblk * 98];
        for c in w.chunks_mut(8) { let v = next().to_le_bytes(); c.copy_from_slice(&v[..c.len()]); }
        for b in 0..nblk {
            let r = next();
            let d = half::f16::from_f32((1.0 + ((r >> 20) & 0xFFFF) as f32 / 65536.0) * (2f32).powi(-13 + (r % 8) as i32));
            w[b * 98..b * 98 + 2].copy_from_slice(&d.to_bits().to_le_bytes());
        }
        let dw = gpu.alloc::<u8>(w.len()).unwrap();
        dw.copy_from_host(&w).unwrap();
        dw
    }).collect();
    let mut x: Vec<f32> = (0..MM * nc).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).collect();
    for r in 0..MM { for k in 0..8 { x[r * nc + (k * 509 + 3 * r) % nc] *= 50.0; } }
    let d_x = gpu.alloc::<f32>(x.len()).unwrap();
    d_x.copy_from_host(&x).unwrap();
    let d_y: Vec<_> = (0..nw).map(|_| gpu.alloc::<f32>(MM * nr).unwrap()).collect(); // never zeroed
    let d_s = gpu.alloc::<f32>(SCRATCH).unwrap(); // never zeroed
    let mut cases = 0usize;
    for &m in &[3usize, 5, 8, 13, 16] {
        let mut launch = || -> Vec<u8> {
            unsafe {
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr(), 1024, 1024);
                let (w0, w1) = (d_w[0].as_ptr(), d_w[nw - 1].as_ptr());
                let (y0, y1) = (d_y[0].as_mut_ptr(), d_y[nw - 1].as_mut_ptr());
                let (mi, nri, nci) = (m as i32, nr as i32, nc as i32);
                let rc = match op {
                    MgVfyDp::QGate => laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(w0, w1, d_x.as_ptr(), y0, y1, mi, nri, nci),
                    MgVfyDp::GateUp => laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(w0, w1, d_x.as_ptr(), y0, y1, mi, nri, nci),
                    MgVfyDp::AttnOut => laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(w0, d_x.as_ptr(), y0, mi, nri, nci),
                    MgVfyDp::Down => laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(w0, d_x.as_ptr(), y0, d_s.as_mut_ptr(),
                        SCRATCH as i32, mi, nri, nci),
                };
                assert_eq!(rc, 0, "{name} m={m}: rc {rc}");
                elementwise::laiath_matvec_f32(d_na.as_ptr(), d_na.as_ptr(), d_nb.as_mut_ptr().add(2048), 1024, 1024);
            }
            gpu.sync();
            let mut out = Vec::with_capacity(nw * m * nr * 4);
            for d in &d_y {
                let mut h = vec![0f32; MM * nr];
                d.copy_to_host(&mut h).unwrap();
                assert!(h[..m * nr].iter().all(|v| v.is_finite()), "{name} m={m}: non-finite output");
                out.extend(h[..m * nr].iter().flat_map(|v| v.to_bits().to_le_bytes()));
            }
            out
        };
        r2r_util::assert_r2r_bitexact(R2R_RUNS, &mut launch);
        let out = launch();
        println!("R2R-HASH {name} {nw}x{nr}x{nc} m={m} {:016x}", kd1_fnv(&out));
        cases += 1;
    }
    println!("*** PASS ({name}: {cases} cases bit-exact x{R2R_RUNS}) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf() {
    r2r_mg_vfy_dpas(MgVfyDp::QGate, "r2r_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf() {
    r2r_mg_vfy_dpas(MgVfyDp::GateUp, "r2r_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf() {
    r2r_mg_vfy_dpas(MgVfyDp::AttnOut, "r2r_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r2r_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf() {
    r2r_mg_vfy_dpas(MgVfyDp::Down, "r2r_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf");
}
