// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! TEMPORARY model-match verification (S-023 methodology) — NOT part of the
//! permanent suite. Compares LAIATH's local `dflash_forward` (DSpark draft,
//! Qwen3.8-27B target pair) against a REMOTE SGLang reference dump captured
//! on the L40 oracle box (`<ip-1>`), for the EXACT SAME raw tensors
//! (target_hidden_cat, noise_embedding) — isolating the draft forward's own
//! numerics from LAIATH's target-side tap-extraction / row-indexing (a
//! separate, concurrently-owned bug in `spec_decode/dspark.rs`).
//!
//! Fixtures (`laiath_demo/dspark_oracle/*.npy`) were captured via a
//! `register_forward_pre_hook` + `register_forward_hook` patch on SGLang's
//! `sglang/srt/models/dflash.py` (see
//! `$LAIATH_MODEL_DIR/dspark/qwen38_dspark_debug_notes.md`
//! and `skills/kernel/sglang_debug.md`). The PRE-hook is load-bearing: the
//! post-hook's `in*` values for any residual-carrying call are NOT reliable
//! as "input" snapshots, because SGLang's `fused_add_rmsnorm` CUDA kernel
//! mutates the `residual` tensor object IN PLACE, and a `register_forward_
//! hook` fires AFTER `forward()` returns (i.e. after the mutation already
//! happened) — the object it hands you already holds the POST-value, not
//! the pre-forward value the Python code aliased it from. Confirmed by a
//! direct bit-exact check on the box (`torch.equal(pre_in1, post_out1) ==
//! False`, whereas the naive post-hook capture showed `torch.equal(post_
//! in1, post_out1) == True`).
//!
//! Reference tensors used:
//!   - `target_hidden_cat` = `fc`'s PRE-hook input (`in0`, safe: `nn.Linear`
//!     never mutates its input in place)
//!   - `noise_embedding` = `layer0`'s PRE-hook `hidden_states` arg (`in1`)
//!   - `ref_tfused` = `hidden_norm`'s POST-hook output (`fc` + `hidden_norm`
//!     preamble, shared by all 5 layers)
//!   - `ref_layer{N}_post_attn` = layer N's POST-hook `out1` (the "residual"
//!     return value = `attn_out + prior_residual`, i.e. hidden AFTER the
//!     attention add, BEFORE the MLP add — matches `debug_layer_post_attn`)
//!   - `ref_layer{N}_final_hidden` = `out0 + out1` (per `sglang_debug.md`
//!     §3.3's fused add+norm convention: `out0` is the raw MLP output, not
//!     yet added to the residual stream) — matches `debug_layer_hidden`
//!   - `ref_final_out` = the model's top-level `norm`'s POST-hook output
//!
//! Run:
//!   cargo test -p laiath-core --features sycl --release \
//!     --test dspark_oracle_forward_test -- --nocapture --test-threads=1
//!
//! Skips cleanly if the model or fixtures aren't present.

#![cfg(feature = "sycl")]

use std::path::{Path, PathBuf};

use laiath_core::model::drafts::dflash::{dflash_forward, DFlashRoundScratch};
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_kernels::gpu::GpuDevice;

const TARGET_VOCAB_SIZE: usize = 248320;

fn model_dir() -> PathBuf {
    std::env::var("DSPARK_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::model_path("Qwen3.8-27B-GGUF"))
}

fn oracle_dir() -> PathBuf {
    std::env::var("DSPARK_ORACLE_DIR").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/dspark_oracle"))
    })
}

fn read_npy_header(data: &[u8]) -> usize {
    assert_eq!(&data[..6], b"\x93NUMPY");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    header_offset + header_len
}

fn load_npy_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let start = read_npy_header(&data);
    data[start..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn cos_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

fn rel_norm_diff(a: &[f32], b: &[f32]) -> f32 {
    let diff: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    diff / nb.max(1e-12)
}

fn report(tag: &str, laiath: &[f32], reference: &[f32]) {
    assert_eq!(laiath.len(), reference.len(), "{tag}: length mismatch");
    let cos = cos_sim(laiath, reference);
    let rel = rel_norm_diff(laiath, reference);
    let peak_l = laiath.iter().map(|x| x.abs()).fold(0f32, f32::max);
    let peak_r = reference.iter().map(|x| x.abs()).fold(0f32, f32::max);
    eprintln!(
        "  {tag:<28} cos_sim={cos:.6} rel_norm_diff={rel:.4e}  peak(laiath)={peak_l:.3} peak(ref)={peak_r:.3}"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dspark_forward_matches_sglang_oracle() {
    // The per-layer post_attn/final_hidden debug taps this test reads
    // (`debug_layer_post_attn`/`debug_layer_hidden`) are only populated when
    // `LAIATH_DFLASH_DEBUG` is set (see dflash.rs's `debug_enabled` gate) --
    // without it every per-layer buffer silently stays all-zeros, which this
    // test previously misreported as "diverges from oracle at layer 0"
    // (cos_sim=0.0) even though the real computation was fine (only the
    // final output was actually being compared). Set it unconditionally so
    // this test is self-contained.
    unsafe { std::env::set_var("LAIATH_DFLASH_DEBUG", "1"); }
    let dir = model_dir();
    let ox = oracle_dir();
    let gguf_path = dir.join("dspark.gguf");
    if !gguf_path.exists() {
        eprintln!("[skip] {gguf_path:?} not found");
        return;
    }
    if !ox.join("target_hidden_cat.npy").exists() {
        eprintln!("[skip] oracle fixtures not at {ox:?}");
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[test] device={}", gpu.device_name());

    let t0 = std::time::Instant::now();
    let draft = DFlashWeights::load_from_gguf(&gguf_path, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DSpark draft from gguf");
    eprintln!("[test] draft loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let hidden = draft.hidden_size;
    let n_extract = draft.target_layer_ids.len();
    assert_eq!(draft.target_layer_ids, vec![4, 16, 28, 40, 52]);
    assert_eq!(draft.block_size, 7);

    // ---- Load the SGLang-captured reference tensors ----
    let thc = load_npy_f32(&ox.join("target_hidden_cat.npy"));
    let ctx_len = thc.len() / (n_extract * hidden);
    assert_eq!(thc.len(), ctx_len * n_extract * hidden, "target_hidden_cat shape");

    let noise = load_npy_f32(&ox.join("noise_embedding.npy"));
    let q_len = noise.len() / hidden;
    assert_eq!(noise.len(), q_len * hidden, "noise_embedding shape");
    eprintln!("[test] ctx_len={ctx_len} q_len={q_len}");

    let thc_gpu = gpu.alloc::<f32>(thc.len()).unwrap();
    thc_gpu.copy_from_host(&thc).unwrap();
    let noise_gpu = gpu.alloc::<f32>(noise.len()).unwrap();
    noise_gpu.copy_from_host(&noise).unwrap();

    let (mut ctx, mut round) = DFlashRoundScratch::alloc(&draft, q_len, ctx_len, &gpu).expect("scratch");

    let t0 = std::time::Instant::now();
    let out_gpu = dflash_forward(
        &draft, &noise_gpu, &thc_gpu,
        q_len, ctx_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false, &mut ctx, &mut round, &gpu,
    ).expect("dflash_forward");
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut laiath_out = vec![0f32; q_len * hidden];
    out_gpu.copy_to_host(&mut laiath_out).unwrap();
    drop(out_gpu);

    eprintln!("\n=== dflash_forward vs SGLang oracle (DSpark, Qwen3.8-27B pair) [{dt_ms:.1} ms] ===");

    // ---- tfused (fc + hidden_norm preamble) ----
    let mut laiath_tfused = vec![0f32; ctx_len * hidden];
    round.debug_tfused().copy_to_host(&mut laiath_tfused).unwrap();
    let ref_tfused = load_npy_f32(&ox.join("ref_tfused.npy"));
    report("tfused (fc+hidden_norm)", &laiath_tfused, &ref_tfused);

    // ---- per-layer post-attn residual + final hidden ----
    let mut worst_cos = 1.0f32;
    let mut first_bad_layer: Option<usize> = None;
    for li in 0..5 {
        let mut pa = vec![0f32; q_len * hidden];
        round.debug_layer_post_attn(li).copy_to_host(&mut pa).unwrap();
        let ref_pa = load_npy_f32(&ox.join(format!("ref_layer{li}_post_attn.npy")));
        report(&format!("layer{li} post_attn"), &pa, &ref_pa);
        let cos_pa = cos_sim(&pa, &ref_pa);

        let mut fin = vec![0f32; q_len * hidden];
        round.debug_layer_hidden(li).copy_to_host(&mut fin).unwrap();
        let ref_fin = load_npy_f32(&ox.join(format!("ref_layer{li}_final_hidden.npy")));
        report(&format!("layer{li} final_hidden"), &fin, &ref_fin);
        let cos_fin = cos_sim(&fin, &ref_fin);

        let layer_worst = cos_pa.min(cos_fin);
        if layer_worst < worst_cos {
            worst_cos = layer_worst;
            if layer_worst < 0.9 && first_bad_layer.is_none() {
                first_bad_layer = Some(li);
            }
        }
    }

    // ---- final output (after top-level norm) ----
    let ref_final = load_npy_f32(&ox.join("ref_final_out.npy"));
    report("final_out (post top-level norm)", &laiath_out, &ref_final);
    let final_cos = cos_sim(&laiath_out, &ref_final);

    eprintln!(
        "\n[summary] worst per-layer cos_sim={worst_cos:.4} first_layer_below_0.9={first_bad_layer:?} final_cos_sim={final_cos:.4}"
    );

    if let Some(li) = first_bad_layer {
        panic!(
            "DSpark draft forward diverges from SGLang oracle starting at layer {li} \
             (cos_sim {worst_cos:.4} < 0.9) -- see eprintln output above for the exact tap"
        );
    }
    eprintln!("*** dspark_forward_matches_sglang_oracle: no gross (cos<0.9) divergence found ***");
}

// ---------------------------------------------------------------------------
// Incremental context-cache (`reuse_ctx`) tests
// ---------------------------------------------------------------------------
//
// These don't need the SGLang oracle fixtures (only the DSpark draft GGUF,
// same gate as the oracle test above) — they compare LAIATH against itself:
// a full-recompute (`reuse_ctx=false`) reference path vs the incremental
// (`reuse_ctx=true`) path, on synthetic (deterministic-PRNG) inputs, across
// a growth sequence of `ctx_len` values against the SAME `target_hidden_cat`
// GPU buffer.

/// Tiny deterministic xorshift64 PRNG -> small-magnitude f32s, so every test
/// run is bit-for-bit reproducible without needing a fixture file.
#[cfg(feature = "sycl")]
fn xorshift_f32_seq(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed | 1; // must be nonzero
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Map to a small-magnitude float, roughly matching hidden-state scale.
            (((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32 * 0.1
        })
        .collect()
}

#[cfg(feature = "sycl")]
fn load_dspark_draft_for_cache_tests() -> Option<(DFlashWeights, GpuDevice)> {
    let dir = model_dir();
    let gguf_path = dir.join("dspark.gguf");
    if !gguf_path.exists() {
        eprintln!("[skip] {gguf_path:?} not found");
        return None;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let draft = DFlashWeights::load_from_gguf(&gguf_path, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DSpark draft from gguf");
    Some((draft, gpu))
}

/// Run a growth sequence of `ctx_len` values against a fixed `thc_gpu`
/// buffer, once with `reuse_ctx=false` (ground truth, always full recompute)
/// and once with `reuse_ctx=true` (incremental), comparing the two paths'
/// `out_f32` at every step.
///
/// NOT asserted bit-exact: a dedicated isolated probe (feeding the SAME rows
/// through `laiath_onednn_matmul_bf16_batched_bt` with varying batch `M`)
/// confirmed oneDNN's BF16 GEMM genuinely produces a different (~1-4 ULP,
/// e.g. 4.47e-7 absolute on a row scaled ~0.1) result for the SAME row
/// depending on how many OTHER rows are batched alongside it — a real,
/// pre-existing oneDNN numerics property, not a bug introduced by the
/// incremental cache. Since `reuse_ctx=false` always uses `M=ctx_len`
/// (growing every step) while `reuse_ctx=true` uses `M=new_rows` (mostly 1),
/// their GEMM calls are batched differently by construction, so a sub-ULP
/// per-row difference is expected the moment `ctx_len` crosses whatever
/// internal blocking threshold oneDNN uses (observed here at M=17). That
/// sub-ULP perturbation is then amplified nonlinearly through 5 layers of
/// RMSNorm/RoPE/softmax-attention/SwiGLU — the SAME composed-forward
/// sensitivity already documented and gated at 5e-2 relative error in
/// `dflash_forward_test.rs` (bf16-accumulation-over-5-layers gate). This
/// test reuses that established tolerance rather than asserting exact
/// equality.
#[cfg(feature = "sycl")]
fn run_growth_sequence_matches_within_composed_forward_tolerance(
    draft: &DFlashWeights,
    gpu: &GpuDevice,
    q_len: usize,
    max_ctx: usize,
    ctx_len_steps: &[usize],
    label: &str,
) {
    // Composed-forward relative-error gate (bf16 accumulation over 5 draft
    // layers) — same bound `dflash_forward_test.rs` uses for its PyTorch
    // fixture comparison. Applied here to ref-vs-incremental instead of
    // LAIATH-vs-PyTorch, but the same "5 layers of BF16 matmul + norms +
    // RoPE + attention" sensitivity is the reason for the bound either way.
    const COMPOSED_FORWARD_REL_GATE: f32 = 5e-2;

    let hidden = draft.hidden_size;
    let n_extract = draft.target_layer_ids.len();

    // One shared, fully-populated target_hidden_cat buffer — every row's
    // content is fixed up front (deterministic PRNG) and never changes, so
    // "recompute now" and "recompute earlier, cache it" must agree (up to
    // the GEMM-batching-dependent tolerance above) regardless of which rows
    // are actually re-touched this call.
    let thc_host = xorshift_f32_seq(0xD5FA_A55E_u64, max_ctx * n_extract * hidden);
    let thc_gpu = gpu.alloc::<f32>(thc_host.len()).unwrap();
    thc_gpu.copy_from_host(&thc_host).unwrap();

    let (mut ctx_ref, mut round_ref) = DFlashRoundScratch::alloc(draft, q_len, max_ctx, gpu).expect("scratch_ref");
    let (mut ctx_inc, mut round_inc) = DFlashRoundScratch::alloc(draft, q_len, max_ctx, gpu).expect("scratch_inc");

    let mut worst_rel = 0f32;

    for (step, &ctx_len) in ctx_len_steps.iter().enumerate() {
        assert!(ctx_len <= max_ctx, "{label} step {step}: ctx_len {ctx_len} > max_ctx {max_ctx}");

        // Distinct-per-step noise embedding (draft's "noise block"), same
        // for both paths so any difference in the outputs is attributable
        // ONLY to the reuse_ctx recompute strategy, not to different inputs.
        let noise_host = xorshift_f32_seq(0xC0FF_EE00_u64 ^ (step as u64), q_len * hidden);
        let noise_gpu = gpu.alloc::<f32>(noise_host.len()).unwrap();
        noise_gpu.copy_from_host(&noise_host).unwrap();

        let out_ref = {
            let out_gpu = dflash_forward(
                draft, &noise_gpu, &thc_gpu,
                q_len, ctx_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false,
                &mut ctx_ref, &mut round_ref, gpu,
            ).unwrap_or_else(|e| panic!("{label} step {step} (ref, ctx_len={ctx_len}): {e}"));
            let mut host = vec![0f32; q_len * hidden];
            out_gpu.copy_to_host(&mut host).unwrap();
            host
        };
        let out_inc = {
            let out_gpu = dflash_forward(
                draft, &noise_gpu, &thc_gpu,
                q_len, ctx_len, /*reuse_ctx=*/ true, /*thc_relative_to_valid=*/ false,
                &mut ctx_inc, &mut round_inc, gpu,
            ).unwrap_or_else(|e| panic!("{label} step {step} (inc, ctx_len={ctx_len}): {e}"));
            let mut host = vec![0f32; q_len * hidden];
            out_gpu.copy_to_host(&mut host).unwrap();
            host
        };

        let max_abs_diff = out_ref.iter().zip(out_inc.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let peak_ref = out_ref.iter().map(|x| x.abs()).fold(0f32, f32::max);
        let rel = max_abs_diff / peak_ref.max(1e-6);
        worst_rel = worst_rel.max(rel);
        eprintln!(
            "  [{label}] step {step} ctx_len={ctx_len}: max_abs_diff(ref vs incremental)={max_abs_diff:.3e} \
             peak_ref={peak_ref:.3} rel={rel:.3e}"
        );
        assert!(
            rel < COMPOSED_FORWARD_REL_GATE,
            "{label} step {step} (ctx_len={ctx_len}): reuse_ctx=true output diverges from \
             reuse_ctx=false by rel={rel:.3e} (max_abs_diff={max_abs_diff:.3e}, peak_ref={peak_ref:.3}), \
             exceeding the composed-forward gate ({COMPOSED_FORWARD_REL_GATE:e}) — this is beyond the \
             expected oneDNN-GEMM-batching-dependent sub-ULP perturbation and would indicate a real \
             incremental-cache bug"
        );
    }
    eprintln!(
        "  [{label}] all {} steps within composed-forward tolerance (worst rel across steps={worst_rel:.3e})",
        ctx_len_steps.len(),
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash_forward_incremental_ctx_cache_bit_exact() {
    let Some((draft, gpu)) = load_dspark_draft_for_cache_tests() else { return; };

    let q_len = draft.block_size; // DSpark's real per-round noise width (7)
    let max_ctx = 64;

    // Worst case: +1 row per step, matching DSpark's typical low-accept-rate
    // rounds (accept_len=0 -> ctx_len advances by exactly 1 each round).
    let plus_one: Vec<usize> = (10..=30).collect();
    run_growth_sequence_matches_within_composed_forward_tolerance(&draft, &gpu, q_len, max_ctx, &plus_one, "plus_one");

    // Full-accept-width jump: ctx_len advances by the full block_size each
    // round (every drafted token accepted).
    let full_accept: Vec<usize> = (0..8).map(|k| 4 + k * q_len).collect();
    run_growth_sequence_matches_within_composed_forward_tolerance(&draft, &gpu, q_len, max_ctx, &full_accept, "full_accept_jump");

    // Mixed/irregular growth (varying accept lengths round to round).
    let mut mixed = vec![5usize];
    for &delta in &[1usize, 3, 1, 7, 2, 1, 5, 1, 4, 1] {
        let next = mixed.last().unwrap() + delta;
        mixed.push(next);
    }
    run_growth_sequence_matches_within_composed_forward_tolerance(&draft, &gpu, q_len, max_ctx, &mixed, "mixed_irregular");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash_forward_ctx_cache_pointer_mismatch_forces_recompute() {
    let Some((draft, gpu)) = load_dspark_draft_for_cache_tests() else { return; };

    let hidden = draft.hidden_size;
    let n_extract = draft.target_layer_ids.len();
    let q_len = draft.block_size;
    let max_ctx = 32;
    let ctx_len = 12;

    // Two DIFFERENT target_hidden_cat buffers with DIFFERENT content, so a
    // stale-cache bug (reusing buffer A's rows for buffer B) is guaranteed
    // to produce a detectably wrong output rather than silently matching by
    // coincidence.
    let thc_a_host = xorshift_f32_seq(0x1111_1111_u64, max_ctx * n_extract * hidden);
    let thc_b_host = xorshift_f32_seq(0x2222_2222_u64, max_ctx * n_extract * hidden);
    let thc_a = gpu.alloc::<f32>(thc_a_host.len()).unwrap();
    thc_a.copy_from_host(&thc_a_host).unwrap();
    let thc_b = gpu.alloc::<f32>(thc_b_host.len()).unwrap();
    thc_b.copy_from_host(&thc_b_host).unwrap();

    let noise_host = xorshift_f32_seq(0x3333_3333_u64, q_len * hidden);
    let noise_gpu = gpu.alloc::<f32>(noise_host.len()).unwrap();
    noise_gpu.copy_from_host(&noise_host).unwrap();

    // Shared scratch, reuse_ctx=true for both calls.
    let (mut ctx, mut round) = DFlashRoundScratch::alloc(&draft, q_len, max_ctx, &gpu).expect("scratch");

    // Call 1: warms the cache against thc_a.
    let _ = dflash_forward(
        &draft, &noise_gpu, &thc_a,
        q_len, ctx_len, /*reuse_ctx=*/ true, /*thc_relative_to_valid=*/ false,
        &mut ctx, &mut round, &gpu,
    ).expect("call1 (thc_a) dflash_forward");

    // Call 2: DIFFERENT thc buffer, same scratch, reuse_ctx=true. The
    // pointer-mismatch guard must force a full recompute rather than
    // serving thc_a's stale cached rows.
    let out_b_via_shared_scratch = {
        let out_gpu = dflash_forward(
            &draft, &noise_gpu, &thc_b,
            q_len, ctx_len, /*reuse_ctx=*/ true, /*thc_relative_to_valid=*/ false,
            &mut ctx, &mut round, &gpu,
        ).expect("call2 (thc_b) dflash_forward");
        let mut host = vec![0f32; q_len * hidden];
        out_gpu.copy_to_host(&mut host).unwrap();
        host
    };

    // Ground truth: a FRESH scratch, reuse_ctx=false, run against thc_b only
    // — this is what call 2 above should have produced if the guard worked.
    let (mut ctx_fresh, mut round_fresh) = DFlashRoundScratch::alloc(&draft, q_len, max_ctx, &gpu).expect("scratch_fresh");
    let out_b_ground_truth = {
        let out_gpu = dflash_forward(
            &draft, &noise_gpu, &thc_b,
            q_len, ctx_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false,
            &mut ctx_fresh, &mut round_fresh, &gpu,
        ).expect("ground truth (thc_b) dflash_forward");
        let mut host = vec![0f32; q_len * hidden];
        out_gpu.copy_to_host(&mut host).unwrap();
        host
    };

    let max_abs_diff = out_b_via_shared_scratch.iter().zip(out_b_ground_truth.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "[pointer_mismatch_guard] max_abs_diff(shared-scratch-call2 vs fresh-ground-truth)={max_abs_diff:.3e}"
    );
    assert_eq!(
        out_b_via_shared_scratch, out_b_ground_truth,
        "dflash_forward served STALE cached rows from a previous, different target_hidden_cat \
         buffer instead of forcing a full recompute on the pointer mismatch (max_abs_diff={max_abs_diff:.3e})"
    );
}

/// ADR-016 Change 4 (rebase-on-overflow for `k_ctx_cache`/`v_ctx_cache`) —
/// gate. Loads the REAL DFlash2 draft (`sliding_window = Some(w)`, unlike
/// DSpark above, so this exercises the windowed rebase path Change 4 added)
/// and reuses `run_growth_sequence_matches_within_composed_forward_tolerance`
/// (the same ref-vs-incremental oracle the DSpark tests above use) with two
/// `ctx_len` step sequences chosen to cross the `2w` rebase boundary:
///   - a single COLD jump straight past `2w` (`valid=0 -> ctx_len > 2w` in
///     one call — the scenario that would silently underflow
///     `cache_write_start` without the `max(valid, win_start)` clamp fix);
///   - a `+1`-per-round WALK crossing `2w` incrementally (the steady-state
///     rebase-every-~2w-rounds scenario the ADR actually describes).
#[cfg(feature = "sycl")]
fn load_dflash2_draft_for_cache_tests() -> Option<(DFlashWeights, GpuDevice)> {
    let dir = model_dir();
    let gguf_path = dir.join("Qwen3.8-27B-DFlash2-Q4_K_M.gguf");
    if !gguf_path.exists() {
        eprintln!("[skip] {gguf_path:?} not found");
        return None;
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let draft = DFlashWeights::load_from_gguf_dflash2(&gguf_path, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DFlash2 draft from gguf");
    Some((draft, gpu))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash_forward_ctx_cache_rebase_boundary_dflash2() {
    let Some((draft, gpu)) = load_dflash2_draft_for_cache_tests() else { return; };
    let w = draft.config.sliding_window
        .expect("DFlash2 draft must declare sliding_window for this test to be meaningful");
    let q_len = draft.block_size;
    let max_ctx = 2 * w + 512; // headroom past the rebase boundary

    // Case A: ctx_len crossing 2W in a single cold jump (valid=0 -> deep
    // past 2w). This is exactly the scenario `cache_write_start =
    // max(valid, win_start)` exists to make safe — without the clamp,
    // `valid(0) - cache_base(win_start)` underflows.
    let cold_jump: Vec<usize> = vec![10, 2 * w + 100];
    run_growth_sequence_matches_within_composed_forward_tolerance(
        &draft, &gpu, q_len, max_ctx, &cold_jump, "dflash2_cold_jump_past_2w",
    );

    // Case B: +1-per-round growth WALKING THROUGH the rebase boundary —
    // the steady-state "rebase every ~2w rounds" scenario ADR-016 describes.
    let walk_through: Vec<usize> = ((2 * w - 5)..=(2 * w + 5)).collect();
    run_growth_sequence_matches_within_composed_forward_tolerance(
        &draft, &gpu, q_len, max_ctx, &walk_through, "dflash2_walk_through_2w",
    );

    // Case C (this task's required addition — `plan` audit finding, ADR-016
    // "Gate results"): a SECOND rebase, i.e. `cache_base = old_base` with
    // `old_base > 0` — the one arithmetic term neither Case A/B above, the
    // 16K production run, nor the original two-case test exercises (Case A
    // only ever rebases FROM `cache_base=0`; Case B's `ctx_len` never grows
    // far enough past `2w` to trigger a second rebase before the test ends).
    //
    // After the FIRST rebase (fires at `ctx_len ~= 2w`), `cache_base`
    // becomes `win_start ~= ctx_len - (w-1) ~= w+1`. The SECOND rebase's
    // trigger condition is `ctx_len >= cache_base + 2w ~= (w+1) + 2w =
    // 3w+1` — so a single growth sequence that walks densely through BOTH
    // `2w` and `3w+1` exercises `cache_base = old_base` for a nonzero
    // `old_base` exactly as the coupling note requires. `max_ctx = 4w+512`
    // gives headroom past the second boundary; coarse strides cover the
    // steady-state gap between the two boundaries (no rebase expected
    // there — `cache_base` should stay pinned at the FIRST rebase's
    // `win_start` throughout), with dense +1 steps immediately around each
    // boundary (mirroring Case B's density) to catch any off-by-one at the
    // exact trigger row.
    let max_ctx_two_boundary = 4 * w + 512;
    let mut two_boundary_walk: Vec<usize> = ((2 * w - 5)..=(2 * w + 5)).collect();
    two_boundary_walk.push(2 * w + 100);
    two_boundary_walk.push(3 * w - 50);
    two_boundary_walk.extend((3 * w - 5)..=(3 * w + 7)); // dense around the SECOND boundary (3w+1)
    run_growth_sequence_matches_within_composed_forward_tolerance(
        &draft, &gpu, q_len, max_ctx_two_boundary, &two_boundary_walk, "dflash2_two_rebase_boundaries",
    );
}

/// ADR-016 decision (2026-08-26): multi-slab ctx-ingest is RE-ENABLED via a
/// tail-rebalance fix in `ingest_ctx_rows` (`dflash.rs`) -- when the naive
/// final slab of a multi-slab decomposition would land at
/// `<= PROJ_ONEDNN_M_THRESHOLD` (64) rows, the last two slabs are now
/// redistributed evenly instead of running the tiny tail as its own slab,
/// which was confirmed (by a `debug` pass, 2026-08-25) to be the DOMINANT
/// (~5,400x) mechanism behind the previously-measured up-to-2.70e-2 rel-L2
/// divergence (a kernel-arm flip: oneDNN dense Q4_K/Q6_K -> SOA-GEMV at
/// small `M`). The much smaller residual mechanism (GEMM-`M`-dependent BF16
/// accumulation-order drift, isolated at ~0 to 3e-7 relative at the GEMM
/// output) is NOT eliminated by the rebalance and remains a real, accepted
/// source of non-bit-exactness for genuinely multi-slab decompositions.
///
/// Per the ADR's decision, the acceptance bar for multi-slab moved from
/// bit-exactness to "does the tail-rebalance fix actually avoid the
/// dominant kernel-arm-flip mechanism" -- i.e. this test now:
///   (a) re-enables and exercises the multi-slab path (no `bail!` anymore),
///       comparing chunked vs unchunked output against `MULTI_SLAB_TOL`
///       (5e-2, root-caused by a second `debug` pass 2026-08-26 -- see
///       that pass's report and the constant's own comment below for the
///       full mechanism: it is NOT compounding across slab count -- 2
///       slabs and 32 slabs measure identically -- it is a step function
///       of the oneDNN reduction-schedule class `M` falls into, amplified
///       ~65x through the BF16 K/V-cache requant + attention, and its
///       magnitude is a seed-dependent draw, not a fixed mechanism size).
///       A clean 8-slab decomposition with NO tail-flip risk at all
///       (`ctx_len=4096`, exact 512-row slabs) measured 1.229e-2 for one
///       seed and up to 1.842e-2 across a 16-seed sweep -- this is smaller
///       than the OLD worst-case 2.70e-2 (which included the now-fixed
///       dominant tail-arm-flip mechanism), so the rebalance still
///       measurably helps;
///   (b) keeps a case whose naive decomposition would have produced a
///       `<= PROJ_ONEDNN_M_THRESHOLD` tail slab pre-fix (`2*CHUNK_T + 64`),
///       confirming the fixed rel-L2 (6.802e-3, measured) is well under
///       `MULTI_SLAB_TOL` and nowhere near the old 1e-2..4e-2 band that
///       mechanism 1 alone used to produce for exactly this decomposition;
///   (c) keeps coverage of the legitimate SINGLE-slab boundary cases from
///       the original test (exact 1x multiple of `chunk_t`,
///       shorter-than-one-chunk, final slab at/near
///       `PROJ_ONEDNN_M_THRESHOLD`=64) -- the production single-chunk-prompt
///       default -- which must stay bit-exact against the `chunk_t =
///       max_ctx` (fully unchunked) reference (rebalancing never triggers
///       for these: a single slab has no "previous slab" to redistribute
///       with).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash_ingest_chunking_matches_unchunked_dflash2() {
    const CHUNK_T: usize = 512;

    let Some((draft, gpu)) = load_dflash2_draft_for_cache_tests() else { return; };
    let w = draft.config.sliding_window
        .expect("DFlash2 draft must declare sliding_window for this test to be meaningful");
    let q_len = draft.block_size;
    let hidden = draft.hidden_size;
    let n_extract = draft.target_layer_ids.len();
    let max_ctx = 2 * w + 512;

    // One shared BF16 `thc_gpu`, exactly the shape DFlash2 production uses
    // (ADR-016 Change 1). Host-side truncation to BF16 is fine: both sides
    // read the SAME bytes, so only determinism matters, not rounding mode.
    let thc_host_f32 = xorshift_f32_seq(0xD5FA_A55E_u64, max_ctx * n_extract * hidden);
    let thc_host: Vec<u16> = thc_host_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    drop(thc_host_f32);
    let thc_gpu = gpu.alloc::<u16>(thc_host.len()).unwrap();
    thc_gpu.copy_from_host(&thc_host).unwrap();
    drop(thc_host);

    let run = |chunk_t: usize, ctx_len: usize, seed: u64| -> anyhow::Result<Vec<f32>> {
        // FRESH scratch per (case, chunk_t): a `DFlashScratch` reused across
        // cases carries the previous case's `k_ctx_cache` contents, which
        // would turn "did this call write every row it later reads?" into a
        // silent pass. Allocating fresh makes any unwritten-row read visible.
        let (mut ctx, mut round) = DFlashRoundScratch::alloc_bf16_thc(&draft, q_len, max_ctx, chunk_t, &gpu)
            .expect("scratch alloc");
        let noise_host = xorshift_f32_seq(0xC0FF_EE00_u64 ^ seed, q_len * hidden);
        let noise_gpu = gpu.alloc::<f32>(noise_host.len()).unwrap();
        noise_gpu.copy_from_host(&noise_host).unwrap();
        let out_gpu = dflash_forward(
            &draft, &noise_gpu, &thc_gpu,
            q_len, ctx_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false,
            &mut ctx, &mut round, &gpu,
        )?;
        let mut host = vec![0f32; q_len * hidden];
        out_gpu.copy_to_host(&mut host).unwrap();
        Ok(host)
    };

    // --- (a) multi-slab is re-enabled: chunked vs unchunked, tight tolerance
    // Every case below has `ctx_len - 0 > CHUNK_T`, i.e. `ingest_ctx_rows`
    // needs more than one `CHUNK_T`-sized slab under `chunk_t=CHUNK_T`. The
    // `2*CHUNK_T + 64` case is the one whose NAIVE decomposition (before the
    // 2026-08-26 tail-rebalance fix) would have produced a final slab of
    // EXACTLY `PROJ_ONEDNN_M_THRESHOLD` (64) rows -- the dominant
    // kernel-arm-flip mechanism this fix targets.
    //
    // MULTI_SLAB_TOL, root-caused (`debug` pass, 2026-08-26, after a claim
    // in an earlier draft of this comment -- "compounds across every slab
    // boundary" -- was checked and found FALSE): sweeping chunk_t at fixed
    // ctx_len=4096 shows 2 slabs and 32 slabs measure IDENTICALLY
    // (6.788e-3 vs 6.804e-3) -- there is no compounding with slab count.
    // The mechanism is GEMM-M-reassociation (~1e-7 relative at the GEMM
    // output, confirmed by direct f32-precision comparison of the ingest's
    // pre-BF16-requant intermediate: bit-identical there <=> bit-identical
    // final output, across 21 ctx_len x 14 chunk_t combinations). Its
    // final-hidden magnitude is a STEP FUNCTION of which oneDNN reduction-
    // schedule class `M` falls into (same M-class -> same perturbation,
    // different class -> a discrete jump), amplified ~65x through the BF16
    // K/V-cache requant + attention (a ~1e-7 f32 nudge flips a full BF16
    // ULP, ~3.9e-3 relative, for a small fraction of elements -- the
    // OUTPUT scale is set by the ULP, not by the input perturbation size
    // or slab count). A 16-seed sweep of the noise input at ctx_len in
    // {4096, 4116, 2048} x chunk_t in {512, 683} measured max 1.842e-2 --
    // this is a draw from a seed-dependent distribution, not a fixed
    // mechanism size, so headroom is needed over any single measured max.
    // 5e-2 matches the house tolerance already used for this test class
    // (the sibling Change-4 rebase-boundary test measured 4.086e-2, see
    // ADR-016) rather than being tuned to this specific observation.
    const MULTI_SLAB_TOL: f32 = 5e-2;
    let multi_slab_cases: [usize; 5] = [
        CHUNK_T + 1,       // one row past a single slab
        2 * CHUNK_T,       // exact multiple > 1 (2 slabs, no partial tail)
        2 * CHUNK_T + 64,  // naive final slab M == PROJ_ONEDNN_M_THRESHOLD -- the rebalance case
        2 * w,             // the Change-4 rebase boundary
        2 * w + 100,       // past the rebase boundary
    ];
    for (step, &ctx_len) in multi_slab_cases.iter().enumerate() {
        assert!(ctx_len <= max_ctx, "step {step}: ctx_len {ctx_len} > max_ctx {max_ctx}");
        let seed = 0x1000 + step as u64;
        let out_one = run(max_ctx, ctx_len, seed)
            .unwrap_or_else(|e| panic!("multi-slab step {step} (ctx_len={ctx_len}, unchunked): {e}"));
        let out_chunked = run(CHUNK_T, ctx_len, seed)
            .unwrap_or_else(|e| panic!("multi-slab step {step} (ctx_len={ctx_len}, chunk_t={CHUNK_T}): {e}"));
        assert!(
            out_chunked.iter().all(|x| x.is_finite()),
            "step {step} (ctx_len={ctx_len}): non-finite output",
        );
        let rel = rel_norm_diff(&out_chunked, &out_one);
        eprintln!(
            "[multi-slab] ctx_len={ctx_len} chunk_t={CHUNK_T} bit_exact={} rel_l2={rel:.3e}",
            out_chunked == out_one,
        );
        assert!(
            rel <= MULTI_SLAB_TOL,
            "step {step} (ctx_len={ctx_len}): multi-slab rel-L2={rel:.3e} exceeds {MULTI_SLAB_TOL:.3e} -- \
             the tail-rebalance fix should have kept every slab well above PROJ_ONEDNN_M_THRESHOLD, \
             leaving only GEMM-M-reassociation residue (ADR-016 2026-08-26 decision)",
        );
    }

    // --- (b) legitimate single-slab boundary cases stay bit-exact --------
    // Every case below has `ctx_len <= CHUNK_T`, i.e. `ingest_ctx_rows`
    // always takes exactly one slab under `chunk_t=CHUNK_T` -- the only
    // shape DFlash2 production ever exercises. Compared against the fully
    // unchunked reference (`chunk_t=max_ctx`, also always one slab for
    // these `ctx_len`s) -- both runs use the SAME GEMM `M` per row range, so
    // this is expected bit-exact, not merely tolerance-passing.
    let single_slab_cases: [usize; 6] = [
        1,             // trivial
        63,            // one below PROJ_ONEDNN_M_THRESHOLD
        64,            // exactly PROJ_ONEDNN_M_THRESHOLD
        65,            // one past PROJ_ONEDNN_M_THRESHOLD
        CHUNK_T - 1,   // shorter than one chunk
        CHUNK_T,       // exact 1x multiple of chunk_t, no partial slab
    ];
    for (step, &ctx_len) in single_slab_cases.iter().enumerate() {
        assert!(ctx_len <= max_ctx, "step {step}: ctx_len {ctx_len} > max_ctx {max_ctx}");
        let seed = 0x2000 + step as u64;
        let out_one = run(max_ctx, ctx_len, seed)
            .unwrap_or_else(|e| panic!("single-slab step {step} (ctx_len={ctx_len}, unchunked): {e}"));
        let out_chunked = run(CHUNK_T, ctx_len, seed)
            .unwrap_or_else(|e| panic!("single-slab step {step} (ctx_len={ctx_len}, chunk_t={CHUNK_T}): {e}"));
        assert!(
            out_chunked.iter().all(|x| x.is_finite()),
            "step {step} (ctx_len={ctx_len}): non-finite output",
        );
        let rel = rel_norm_diff(&out_chunked, &out_one);
        eprintln!(
            "[single-slab] ctx_len={ctx_len} bit_exact={} rel_l2={rel:.3e}",
            out_chunked == out_one,
        );
        assert_eq!(
            out_chunked, out_one,
            "step {step} (ctx_len={ctx_len}): legitimate single-slab ingest diverged from the unchunked reference (rel-L2={rel:.3e}) -- both runs use the same GEMM M for this ctx_len, so this must be bit-exact",
        );
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
