// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR-009 §12 task 8 smoke test — DFlash2's asymmetric geometry
//! (32 attn heads / 8 kv heads / head_dim 128, `n_h*hd=4096 != hidden=5120`)
//! through `dflash_forward` after the `o_proj` K-dim fix (ADR-009 §5.5/R1).
//!
//! Not a numerical-parity test (the selector isn't wired in yet, so the
//! output won't match the reference model end-to-end) — the bar is: loads,
//! runs, correct output shape, no NaN/Inf. Uses nonzero synthetic input
//! (ADR-009 §12 task 9) so the now-wired `GroupedDynamicCausalConv` (host
//! Phase-1, `drafts/dflash.rs`) actually exercises nontrivial math instead
//! of trivially zeroing out on an all-zero input.
//!
//! Run:
//!   cargo test -p laiath-core --features sycl --test dflash2_geometry_smoke_test \
//!     -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use std::path::PathBuf;

use laiath_core::model::drafts::dflash::{dflash_forward, DFlashRoundScratch};
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_kernels::gpu::GpuDevice;

const TARGET_VOCAB_SIZE: usize = 248320;

fn gguf_path() -> PathBuf {
    std::env::var("DFLASH2_DRAFT_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path("Qwen3.8-27B-GGUF/Qwen3.8-27B-DFlash2-Q4_K_M.gguf")
        })
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash2_forward_runs_with_asymmetric_head_geometry() {
    let path = gguf_path();
    if !path.exists() {
        eprintln!("[skip] {path:?} not found");
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[test] device={}", gpu.device_name());

    let draft = DFlashWeights::load_from_gguf_dflash2(&path, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DFlash2 draft from gguf");

    assert_eq!(draft.hidden_size, 5120);
    assert_eq!(draft.n_heads, 32);
    assert_eq!(draft.n_kv_heads, 8);
    assert_eq!(draft.head_dim, 128);
    assert_ne!(draft.n_heads * draft.head_dim, draft.hidden_size, "test assumes the asymmetric case");

    let hidden = draft.hidden_size;
    let n_extract = draft.target_layer_ids.len();
    let q_len = draft.block_size; // width, ADR-009 A14
    let ctx_len = 16usize;

    // Deterministic pseudo-random nonzero fill (no `rand` dep needed) so the
    // conv's kernel_projection GEMM and the causal-conv math both see real
    // values instead of trivially zeroing out.
    let pseudo_random = |i: usize| -> f32 {
        let x = (i as u64).wrapping_mul(2654435761).wrapping_add(1);
        let x = x ^ (x >> 13);
        ((x % 2000) as f32 / 1000.0) - 1.0 // in [-1, 1)
    };
    let noise: Vec<f32> = (0..q_len * hidden).map(pseudo_random).collect();
    let thc: Vec<f32> = (0..ctx_len * n_extract * hidden).map(pseudo_random).collect();

    let noise_gpu = gpu.alloc::<f32>(noise.len()).unwrap();
    noise_gpu.copy_from_host(&noise).unwrap();
    let thc_gpu = gpu.alloc::<f32>(thc.len()).unwrap();
    thc_gpu.copy_from_host(&thc).unwrap();

    let (mut ctx, mut round) = DFlashRoundScratch::alloc(&draft, q_len, ctx_len, &gpu).expect("scratch alloc");

    let out_gpu = dflash_forward(
        &draft, &noise_gpu, &thc_gpu,
        q_len, ctx_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false,
        &mut ctx, &mut round, &gpu,
    ).expect("dflash_forward (DFlash2 geometry)");

    let mut out = vec![0f32; q_len * hidden];
    out_gpu.copy_to_host(&mut out).unwrap();

    assert_eq!(out.len(), q_len * hidden, "output shape must be [block_size, hidden_size]");
    assert!(out.iter().all(|x| x.is_finite()), "NaN/Inf found in DFlash2 forward output");
    assert!(
        out.iter().any(|&x| x != 0.0),
        "output all-zero on nonzero input — conv or forward path silently no-op'd"
    );

    eprintln!(
        "[test] dflash2 smoke OK: q_len={q_len} hidden={hidden} out_len={} all finite",
        out.len(),
    );
}

/// ADR-009 §12 task 10 — union-slice sliding-window correctness.
///
/// Runs `dflash_forward` twice at the SAME large `ctx_len` (deliberately
/// beyond `sliding_window`), identical everywhere except row 0 of
/// `target_hidden_cat`, which is set to a large-magnitude sentinel in the
/// second run. If the window truly excludes row 0 from every layer's
/// attention read (`win_start > 0`), the two outputs must be BIT-IDENTICAL
/// — row 0 only ever feeds `tfused`/the K/V cache at its own row index, so
/// nothing else touches it once attention stops reading that row. Also
/// checks the small-ctx exactness regime: at `ctx_len < sliding_window`,
/// row 0 IS inside the window, so the same perturbation MUST change the
/// output — proving the two cases aren't both trivially unaffected by row 0
/// for some unrelated reason (e.g. a shape bug that never reads any ctx row).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash2_union_slice_excludes_rows_outside_window() {
    let path = gguf_path();
    if !path.exists() {
        eprintln!("[skip] {path:?} not found");
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[test] device={}", gpu.device_name());

    let draft = DFlashWeights::load_from_gguf_dflash2(&path, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DFlash2 draft from gguf");

    let sliding_window = draft.config.sliding_window.expect("DFlash2 config must declare sliding_window");
    assert_eq!(sliding_window, 2048);

    let hidden = draft.hidden_size;
    let n_extract = draft.target_layer_ids.len();
    let q_len = draft.block_size;

    let pseudo_random = |i: usize| -> f32 {
        let x = (i as u64).wrapping_mul(2654435761).wrapping_add(1);
        let x = x ^ (x >> 13);
        ((x % 2000) as f32 / 1000.0) - 1.0
    };

    // Shared helper: run `dflash_forward` once at `ctx_len`, optionally with
    // row 0 of `target_hidden_cat` overwritten with a large sentinel value,
    // and return the [q_len, hidden] host output.
    let run = |ctx_len: usize, poison_row0: bool| -> Vec<f32> {
        let noise: Vec<f32> = (0..q_len * hidden).map(pseudo_random).collect();
        let mut thc: Vec<f32> = (0..ctx_len * n_extract * hidden).map(pseudo_random).collect();
        if poison_row0 {
            for v in &mut thc[0..n_extract * hidden] {
                *v = 1.0e4;
            }
        }

        let noise_gpu = gpu.alloc::<f32>(noise.len()).unwrap();
        noise_gpu.copy_from_host(&noise).unwrap();
        let thc_gpu = gpu.alloc::<f32>(thc.len()).unwrap();
        thc_gpu.copy_from_host(&thc).unwrap();

        let (mut ctx, mut round) = DFlashRoundScratch::alloc(&draft, q_len, ctx_len, &gpu).expect("scratch alloc");
        let out_gpu = dflash_forward(
            &draft, &noise_gpu, &thc_gpu,
            q_len, ctx_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false,
            &mut ctx, &mut round, &gpu,
        ).unwrap_or_else(|e| panic!("dflash_forward (ctx_len={ctx_len}, poison_row0={poison_row0}): {e}"));

        let mut out = vec![0f32; q_len * hidden];
        out_gpu.copy_to_host(&mut out).unwrap();
        assert!(out.iter().all(|x| x.is_finite()), "ctx_len={ctx_len} poison_row0={poison_row0}: NaN/Inf in output");
        out
    };

    // --- (a)/(b): large ctx_len, well beyond sliding_window (2048). The
    //     union slice caps kv_len at `sliding_window`, so row 0 (far below
    //     `win_start`) must be dead. `ctx_len` chosen so `win_start =
    //     ctx_len - (sliding_window-1) = 153 > 0`, i.e. row 0 is excluded. ---
    let large_ctx_len = sliding_window + 152;
    let out_large_clean = run(large_ctx_len, false);
    let out_large_poisoned = run(large_ctx_len, true);
    assert_eq!(
        out_large_clean, out_large_poisoned,
        "large ctx_len={large_ctx_len} (> sliding_window={sliding_window}): poisoning row 0 of \
         target_hidden_cat changed the output — row 0 should be outside the union-slice window \
         (win_start={}) and therefore never read by repeat_kv/attention",
        large_ctx_len - (sliding_window - 1),
    );
    eprintln!("[test] large ctx_len={large_ctx_len}: row-0 poison had NO effect (window correctly excludes it) — PASS");

    // --- (c): small ctx_len, well under sliding_window. Row 0 IS inside the
    //     window here (win_start=0 per the union-slice formula), so the same
    //     perturbation MUST change the output — this is the "exact whenever
    //     ctx_len < sliding_window" regime (ADR-009 §4.3), and it also rules
    //     out a degenerate all-cases-unaffected bug (e.g. thc never read). ---
    let small_ctx_len = 16usize;
    assert!(small_ctx_len < sliding_window);
    let out_small_clean = run(small_ctx_len, false);
    let out_small_poisoned = run(small_ctx_len, true);
    assert_ne!(
        out_small_clean, out_small_poisoned,
        "small ctx_len={small_ctx_len} (< sliding_window={sliding_window}): poisoning row 0 of \
         target_hidden_cat had NO effect — win_start should be 0 in this regime (row 0 inside the \
         window), so this row must be read and must affect the output"
    );
    eprintln!("[test] small ctx_len={small_ctx_len}: row-0 poison DID change output (row 0 correctly inside window) — PASS");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
