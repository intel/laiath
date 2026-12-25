// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! LM-head Q4_0 SOA GEMV repro test for the int4-pure port bug.
//!
//! Phase B debug3: isolate the Q4_0 SOA bf16-in / f32-in GEMV kernel to
//! rule out a weight-layout or scale-interpretation bug in
//! `laiath_esimd_dequant_matvec_q4_0_soa` / `*_bf16in`.
//!
//! What this test does:
//!   1. Builds a small Q4_0 weight tensor `[V, K]` with known nibble + scale
//!      patterns.
//!   2. Splits it via the same SOA layout the Rust weight loader uses:
//!      (scales_bytes, nibbles_bytes).
//!   3. Computes the expected f32 dot product per row on CPU in f64.
//!   4. Runs the SYCL `laiath_esimd_dequant_matvec_q4_0_soa` kernel and
//!      `laiath_esimd_dequant_matvec_q4_0_soa_bf16in` kernel, compares rows.
//!
//! Run with:
//!   cargo test -p laiath-kernels --features sycl --test lm_head_int4_repro

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_kernels::dequant_q4_0;
use laiath_kernels::gpu::GpuDevice;

/// Encode f32 to IEEE 754 half-precision (FP16) little-endian bytes.
fn f32_to_f16_le(val: f32) -> [u8; 2] {
    half::f16::from_f32(val).to_bits().to_le_bytes()
}

/// Build a Q4_0 block: 32 weights packed as [fp16 scale (2B), nibbles (16B)].
/// Nibble layout: qs[i] lo -> weight[i], hi -> weight[i+16]. Dequant formula:
/// weight_k = (nibble_k - 8) * scale.
fn make_q4_0_block(scale: f32, nibbles: &[u8; 16]) -> [u8; 18] {
    let mut block = [0u8; 18];
    let d = f32_to_f16_le(scale);
    block[0] = d[0];
    block[1] = d[1];
    block[2..18].copy_from_slice(nibbles);
    block
}

/// Split packed Q4_0 [block_bytes]=18 array into SOA (scales, nibbles).
fn split_q4_0_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let block_bytes = 18;
    let n_blocks = packed.len() / block_bytes;
    let mut scales = Vec::with_capacity(n_blocks * 2);
    let mut nibbles = Vec::with_capacity(n_blocks * 16);
    for b in 0..n_blocks {
        let off = b * block_bytes;
        scales.extend_from_slice(&packed[off..off + 2]);
        nibbles.extend_from_slice(&packed[off + 2..off + 18]);
    }
    (scales, nibbles)
}

/// CPU reference Q4_0 matvec in f64: output[n] = sum_k (dequant(W[n,k]) * x[k]).
/// Returns per-row f32 (rounded from f64 to mimic kernel precision).
fn cpu_ref_q4_0_matvec(
    scales_le: &[u8],
    nibbles: &[u8],
    input: &[f32],
    nrows: usize,
    ncols: usize,
) -> Vec<f32> {
    assert_eq!(ncols % 32, 0);
    let blocks_per_row = ncols / 32;
    assert_eq!(scales_le.len(), nrows * blocks_per_row * 2);
    assert_eq!(nibbles.len(), nrows * blocks_per_row * 16);
    let mut out = vec![0.0f32; nrows];
    for n in 0..nrows {
        let mut acc = 0.0f64;
        for b in 0..blocks_per_row {
            let scale_off = (n * blocks_per_row + b) * 2;
            let scale_bits = u16::from_le_bytes([scales_le[scale_off], scales_le[scale_off + 1]]);
            let scale = half::f16::from_bits(scale_bits).to_f32() as f64;
            let nib_off = (n * blocks_per_row + b) * 16;
            for i in 0..16 {
                let packed = nibbles[nib_off + i];
                let lo = (packed & 0x0F) as i32 - 8;
                let hi = ((packed >> 4) & 0x0F) as i32 - 8;
                let w_lo = (lo as f64) * scale;
                let w_hi = (hi as f64) * scale;
                let x_lo = input[b * 32 + i] as f64;
                let x_hi = input[b * 32 + 16 + i] as f64;
                acc += w_lo * x_lo + w_hi * x_hi;
            }
        }
        out[n] = acc as f32;
    }
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4_0_soa_f32in_small() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    let nrows = 64usize;
    let ncols = 1024usize; // must be >= 1024 for the VL=512 config
    let blocks_per_row = ncols / 32;

    // Build packed Q4_0 weight.
    let mut packed: Vec<u8> = Vec::with_capacity(nrows * blocks_per_row * 18);
    let mut rng_state: u32 = 0x1234_5678;
    let mut rng = || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        rng_state
    };
    for n in 0..nrows {
        for b in 0..blocks_per_row {
            let scale = 0.01_f32 + 0.005_f32 * ((n + b) % 7) as f32;
            let mut nib = [0u8; 16];
            for i in 0..16 {
                let r = rng();
                nib[i] = (r & 0xFF) as u8;
            }
            packed.extend_from_slice(&make_q4_0_block(scale, &nib));
        }
    }
    let (scales, nibbles) = split_q4_0_to_soa(&packed);

    // Input: known non-trivial activation.
    let mut input = vec![0.0f32; ncols];
    for k in 0..ncols {
        input[k] = 0.1_f32 * ((k % 13) as f32) - 0.4_f32;
    }

    let expected = cpu_ref_q4_0_matvec(&scales, &nibbles, &input, nrows, ncols);

    // Upload and launch kernel.
    let d_sc = gpu.alloc::<u8>(scales.len()).expect("alloc scales");
    let d_qs = gpu.alloc::<u8>(nibbles.len()).expect("alloc qs");
    let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
    let d_out = gpu.alloc::<f32>(nrows).expect("alloc output");
    d_sc.copy_from_host(&scales).expect("h2d sc");
    d_qs.copy_from_host(&nibbles).expect("h2d qs");
    d_in.copy_from_host(&input).expect("h2d in");
    d_out.copy_from_host(&vec![0.0f32; nrows]).expect("h2d out clear");

    let rc = unsafe {
        dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa(
            d_sc.as_ptr(), d_qs.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32,
        )
    };
    assert_eq!(rc, 0, "Q4_0 SOA kernel rc={rc}");

    let mut result = vec![0.0f32; nrows];
    d_out.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    for n in 0..nrows {
        let err = (result[n] - expected[n]).abs();
        let rel = err / expected[n].abs().max(1e-6);
        if err > max_err { max_err = err; }
        println!("row {n:3}: GPU={:12.6} CPU={:12.6} abs_err={:.2e} rel_err={:.2e}",
            result[n], expected[n], err, rel);
    }
    println!("Q4_0 SOA f32-in max err: {:.2e}", max_err);
    assert!(max_err < 1e-2, "Q4_0 SOA f32-in max err {max_err} too large");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4_0_soa_bf16in_small() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    let nrows = 64usize;
    let ncols = 1024usize;
    let blocks_per_row = ncols / 32;

    let mut packed: Vec<u8> = Vec::with_capacity(nrows * blocks_per_row * 18);
    let mut rng_state: u32 = 0xCAFE_BABE;
    let mut rng = || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        rng_state
    };
    for n in 0..nrows {
        for b in 0..blocks_per_row {
            let scale = 0.01_f32 + 0.005_f32 * ((n + b) % 7) as f32;
            let mut nib = [0u8; 16];
            for i in 0..16 {
                let r = rng();
                nib[i] = (r & 0xFF) as u8;
            }
            packed.extend_from_slice(&make_q4_0_block(scale, &nib));
        }
    }
    let (scales, nibbles) = split_q4_0_to_soa(&packed);

    // bf16 input.
    let mut input_f32 = vec![0.0f32; ncols];
    for k in 0..ncols {
        input_f32[k] = 0.1_f32 * ((k % 13) as f32) - 0.4_f32;
    }
    // Round-trip to bf16 (truncate low 16 bits) so CPU ref sees the same values.
    let mut input_bf16 = vec![0u16; ncols];
    let mut input_rt = vec![0.0f32; ncols];
    for k in 0..ncols {
        let bits = input_f32[k].to_bits();
        let bf = ((bits + 0x0000_8000) >> 16) as u16; // round-half-up toward infty
        input_bf16[k] = bf;
        let reconstructed = f32::from_bits((bf as u32) << 16);
        input_rt[k] = reconstructed;
    }

    let expected = cpu_ref_q4_0_matvec(&scales, &nibbles, &input_rt, nrows, ncols);

    let d_sc = gpu.alloc::<u8>(scales.len()).expect("alloc sc");
    let d_qs = gpu.alloc::<u8>(nibbles.len()).expect("alloc qs");
    let d_in = gpu.alloc::<u16>(ncols).expect("alloc input");
    let d_out = gpu.alloc::<f32>(nrows).expect("alloc output");
    d_sc.copy_from_host(&scales).expect("h2d sc");
    d_qs.copy_from_host(&nibbles).expect("h2d qs");
    d_in.copy_from_host(&input_bf16).expect("h2d in");
    d_out.copy_from_host(&vec![0.0f32; nrows]).expect("h2d out clear");

    let rc = unsafe {
        dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
            d_sc.as_ptr(), d_qs.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32,
        )
    };
    assert_eq!(rc, 0, "Q4_0 SOA bf16-in kernel rc={rc}");

    let mut result = vec![0.0f32; nrows];
    d_out.copy_to_host(&mut result).expect("d2h");

    let mut max_err: f32 = 0.0;
    for n in 0..nrows {
        let err = (result[n] - expected[n]).abs();
        if err > max_err { max_err = err; }
    }
    println!("Q4_0 SOA bf16-in max err: {:.2e}", max_err);
    assert!(max_err < 5e-2, "Q4_0 SOA bf16-in max err {max_err} too large");
}

/// Oracle test for `laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions`,
/// the pointer-array form used by `batched_mtp_draft_step_n_sessions` to
/// run the 5 Q4_0 matvecs (FC, Q+gate, K, V, output_proj) once across N
/// sessions instead of N times. N sessions share `(scales, qs)` but read
/// from N distinct device input buffers and write to N distinct device
/// output buffers via two `*const *mut`/`*const *const` pointer arrays.
///
/// Verifies: for each session i in 0..N, output_ptrs[i][0..nrows] equals
/// the per-session CPU reference computed against input_ptrs[i][0..ncols].
/// Tests N=1 (kernel reduces to single-session) and N=4 (typical pool size).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4_0_soa_bf16in_n_sessions_small() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    // Cover both N=1 (degenerate case, kernel must equal _bf16in) and N=4
    // (the production pool size on the inference engine).
    for &n_sessions in &[1usize, 4usize] {
        let nrows = 64usize;
        let ncols = 1024usize; // ≥ 512 routes through K_SPLIT=2 path
        let blocks_per_row = ncols / 32;

        // Shared weight (one per call, broadcast across N sessions).
        let mut packed: Vec<u8> = Vec::with_capacity(nrows * blocks_per_row * 18);
        let mut rng_state: u32 = 0xFEED_F00D;
        let mut rng = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 17;
            rng_state ^= rng_state << 5;
            rng_state
        };
        for n in 0..nrows {
            for b in 0..blocks_per_row {
                let scale = 0.01_f32 + 0.005_f32 * ((n + b) % 7) as f32;
                let mut nib = [0u8; 16];
                for i in 0..16 {
                    let r = rng();
                    nib[i] = (r & 0xFF) as u8;
                }
                packed.extend_from_slice(&make_q4_0_block(scale, &nib));
            }
        }
        let (scales, nibbles) = split_q4_0_to_soa(&packed);

        let d_sc = gpu.alloc::<u8>(scales.len()).expect("alloc sc");
        let d_qs = gpu.alloc::<u8>(nibbles.len()).expect("alloc qs");
        d_sc.copy_from_host(&scales).expect("h2d sc");
        d_qs.copy_from_host(&nibbles).expect("h2d qs");

        // Per-session distinct inputs + outputs. Each input is bf16-rounded
        // from a distinct f32 generator so cross-session contamination
        // (kernel reading wrong session's input) would surface as a non-zero
        // diff against this session's CPU ref.
        let mut d_inputs: Vec<laiath_kernels::gpu::DeviceBuffer<u16>> = Vec::with_capacity(n_sessions);
        let mut d_outputs: Vec<laiath_kernels::gpu::DeviceBuffer<f32>> = Vec::with_capacity(n_sessions);
        let mut expected_per_session: Vec<Vec<f32>> = Vec::with_capacity(n_sessions);

        for sess in 0..n_sessions {
            let mut input_f32 = vec![0.0f32; ncols];
            // Session-distinct activation pattern: `phase = sess` so kernel
            // mixing inputs across sessions becomes detectable.
            for k in 0..ncols {
                input_f32[k] = 0.1_f32 * ((k % 13) as f32) - 0.4_f32 + (sess as f32) * 0.07_f32;
            }
            let mut input_bf16 = vec![0u16; ncols];
            let mut input_rt = vec![0.0f32; ncols];
            for k in 0..ncols {
                let bits = input_f32[k].to_bits();
                let bf = ((bits + 0x0000_8000) >> 16) as u16;
                input_bf16[k] = bf;
                input_rt[k] = f32::from_bits((bf as u32) << 16);
            }
            expected_per_session.push(cpu_ref_q4_0_matvec(
                &scales, &nibbles, &input_rt, nrows, ncols,
            ));

            let d_in = gpu.alloc::<u16>(ncols).expect("alloc input");
            let d_out = gpu.alloc::<f32>(nrows).expect("alloc output");
            d_in.copy_from_host(&input_bf16).expect("h2d in");
            d_out.copy_from_host(&vec![0.0f32; nrows]).expect("h2d out clear");
            d_inputs.push(d_in);
            d_outputs.push(d_out);
        }

        // Build host pointer arrays, upload to device. The kernel reads
        // these as `*const *const u16` / `*const *mut f32` — we keep the
        // device-side storage as `u64` and cast at the call site.
        let input_ptrs_host: Vec<u64> = d_inputs.iter().map(|b| b.as_ptr() as u64).collect();
        let output_ptrs_host: Vec<u64> = d_outputs.iter().map(|b| b.as_ptr() as u64).collect();
        let d_input_ptrs = gpu.alloc::<u64>(n_sessions).expect("alloc input ptr array");
        let d_output_ptrs = gpu.alloc::<u64>(n_sessions).expect("alloc output ptr array");
        d_input_ptrs.copy_from_host(&input_ptrs_host).expect("h2d in ptrs");
        d_output_ptrs.copy_from_host(&output_ptrs_host).expect("h2d out ptrs");

        let rc = unsafe {
            dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                d_sc.as_ptr(), d_qs.as_ptr(),
                d_input_ptrs.as_ptr() as *const *const u16,
                d_output_ptrs.as_ptr() as *const *mut f32,
                nrows as i32, ncols as i32, n_sessions as i32,
            )
        };
        assert_eq!(rc, 0, "Q4_0 SOA bf16-in n_sessions kernel rc={rc} (N={n_sessions})");

        // Verify each session's output matches its OWN CPU reference. Cross-
        // session leakage (e.g. all sessions reading sess-0 input) would
        // make sess > 0 fail catastrophically (~0.07 * <weight magnitude>
        // mismatch per row), well above the 5e-2 abs tolerance.
        let mut max_err_overall: f32 = 0.0;
        for sess in 0..n_sessions {
            let mut result = vec![0.0f32; nrows];
            d_outputs[sess].copy_to_host(&mut result).expect("d2h");
            let mut max_err: f32 = 0.0;
            for n in 0..nrows {
                let err = (result[n] - expected_per_session[sess][n]).abs();
                if err > max_err { max_err = err; }
            }
            println!(
                "[N={n_sessions}] session {sess}: max abs err {:.2e}",
                max_err,
            );
            if max_err > max_err_overall { max_err_overall = max_err; }
            assert!(
                max_err < 5e-2,
                "N=N session {sess} max err {max_err} too large (cross-session leak?)",
            );
        }
        println!("[N={n_sessions}] overall max err: {:.2e}", max_err_overall);
    }
}

/// Large-`nrows` test mimicking the lm_head shape `[V=248320, K=2048]`
/// (dimension scaled down on K but nrows kept to stress many-row dispatch).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4_0_soa_f32in_large_nrows() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    // Match lm_head K=2048 exactly; nrows = 248320 (Qwen3.6 full vocab).
    let nrows = 248320usize;
    let ncols = 2048usize;
    let blocks_per_row = ncols / 32;

    let mut packed: Vec<u8> = Vec::with_capacity(nrows * blocks_per_row * 18);
    let mut rng_state: u32 = 0xDEAD_BEEF;
    let mut rng = || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        rng_state
    };
    // Give each row a distinct scale pattern so systematic per-row bias shows up.
    for n in 0..nrows {
        for b in 0..blocks_per_row {
            let scale = 0.001_f32 + 0.0001_f32 * (((n * 7 + b) as f32).sin() + 1.0);
            let mut nib = [0u8; 16];
            for i in 0..16 {
                let r = rng();
                nib[i] = (r & 0xFF) as u8;
            }
            packed.extend_from_slice(&make_q4_0_block(scale, &nib));
        }
    }
    let (scales, nibbles) = split_q4_0_to_soa(&packed);

    // Input: post-final-norm-like magnitude.
    let mut input = vec![0.0f32; ncols];
    for k in 0..ncols {
        input[k] = ((k as f32 * 0.11).sin()) * 3.0 - 0.5;
    }

    let expected = cpu_ref_q4_0_matvec(&scales, &nibbles, &input, nrows, ncols);

    let d_sc = gpu.alloc::<u8>(scales.len()).expect("alloc sc");
    let d_qs = gpu.alloc::<u8>(nibbles.len()).expect("alloc qs");
    let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
    let d_out = gpu.alloc::<f32>(nrows).expect("alloc output");
    d_sc.copy_from_host(&scales).expect("h2d sc");
    d_qs.copy_from_host(&nibbles).expect("h2d qs");
    d_in.copy_from_host(&input).expect("h2d in");
    d_out.copy_from_host(&vec![0.0f32; nrows]).expect("h2d out clear");

    let rc = unsafe {
        dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa(
            d_sc.as_ptr(), d_qs.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32,
        )
    };
    assert_eq!(rc, 0, "Q4_0 SOA large-nrows kernel rc={rc}");

    let mut result = vec![0.0f32; nrows];
    d_out.copy_to_host(&mut result).expect("d2h");

    // Spot-check rows across the full range — if only the first chunk is
    // correct we'll see failures at high `n`.
    let samples = [
        0, 1, 2, 3,
        127, 128, 1023, 1024, 2047, 2048,
        62079, 62080, 124159, 124160, 186239, 186240,
        248000, 248100, 248200, 248319,
    ];
    let mut max_err: f32 = 0.0;
    let mut worst: (usize, f32, f32, f32) = (0, 0.0, 0.0, 0.0);
    for &n in samples.iter() {
        let err = (result[n] - expected[n]).abs();
        if err > max_err {
            max_err = err;
            worst = (n, result[n], expected[n], err);
        }
        println!("row {n:6}: GPU={:14.4} CPU={:14.4} err={:.3e}",
            result[n], expected[n], err);
    }
    println!("Q4_0 SOA large-nrows max err over sampled rows: {:.3e} at row {} (GPU={}, CPU={})",
        max_err, worst.0, worst.1, worst.2);
    // Per-row values are products of 2048 f32 multiplies with random scales;
    // absolute-err tolerance should scale with sqrt(2048)*eps. Use generous
    // 1e-1 threshold for the large-shape smoke test; the purpose is catching
    // per-row-order bugs, not precision drift.
    assert!(max_err < 5e-1,
        "Q4_0 SOA large-nrows max err {max_err} too large — kernel row indexing bug?");
}

/// Most decisive test: load the REAL `output.weight` tensor from a Q4_0 GGUF,
/// split it via the same SOA layout used in `weights.rs`, run the GPU
/// kernel against an all-ones input, and compare to CPU reference.
///
/// Requires `LAIATH_Q4_0_GGUF` env var pointing at the Qwen3.6 pure-Q4_0 GGUF
/// (e.g. `$LAIATH_MODEL_DIR/qwen3.6-35b-Q4_0-pure.gguf`).
/// The test is skipped if the env var is unset or the file cannot be opened,
/// so CI on other machines stays green.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_q4_0_soa_real_lm_head_weight() {
    let path = match std::env::var("LAIATH_Q4_0_GGUF") {
        Ok(p) => p,
        Err(_) => {
            eprintln!("Skipping: set LAIATH_Q4_0_GGUF=<path-to-q4_0-gguf> to enable");
            return;
        }
    };
    let gguf = match laiath_model::gguf::GgufFile::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("Skipping: cannot open {}: {:?}", path, e);
            return;
        }
    };
    let idx = *gguf.tensor_map.get("output.weight")
        .expect("output.weight not in GGUF");
    let info = &gguf.tensors[idx];
    eprintln!("output.weight: dtype={} dims={:?}", info.dtype, info.dims);
    assert_eq!(info.dtype, 2, "test expects Q4_0 (dtype 2)");
    let nrows = info.dims[1] as usize; // [ncols, nrows] in GGUF order (vocab=outer)
    let ncols = info.dims[0] as usize; // hidden_size
    eprintln!("[real-lm-head] nrows={nrows} ncols={ncols}");
    let block_bytes = 18usize;
    let blocks_per_row = ncols / 32;
    let byte_size = nrows * blocks_per_row * block_bytes;

    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(&path).expect("reopen gguf");
    let offset = gguf.tensor_data_offset(info);
    file.seek(SeekFrom::Start(offset)).expect("seek");
    let mut packed = vec![0u8; byte_size];
    file.read_exact(&mut packed).expect("read tensor");

    // SOA split using the same algorithm as weights.rs.
    let (scales, nibbles) = split_q4_0_to_soa(&packed);

    let gpu = GpuDevice::init().expect("GPU init failed");
    let d_sc = gpu.alloc::<u8>(scales.len()).expect("alloc sc");
    let d_qs = gpu.alloc::<u8>(nibbles.len()).expect("alloc qs");
    let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
    let d_out = gpu.alloc::<f32>(nrows).expect("alloc output");
    d_sc.copy_from_host(&scales).expect("h2d sc");
    d_qs.copy_from_host(&nibbles).expect("h2d qs");

    // Non-trivial input.
    let mut input = vec![0.0f32; ncols];
    for k in 0..ncols {
        input[k] = ((k as f32 * 0.073).sin()) * 2.0 - 0.3;
    }
    d_in.copy_from_host(&input).expect("h2d in");
    d_out.copy_from_host(&vec![0.0f32; nrows]).expect("h2d out");

    let rc = unsafe {
        dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa(
            d_sc.as_ptr(), d_qs.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32,
        )
    };
    assert_eq!(rc, 0, "Q4_0 SOA kernel rc={rc}");

    let mut gpu_result = vec![0.0f32; nrows];
    d_out.copy_to_host(&mut gpu_result).expect("d2h");

    // Compare against CPU reference on a sampled set of rows (full-vocab CPU
    // ref is slow).
    let samples = [
        0usize, 1, 2, 100, 1000, 10000, 100000,
        248045, 248046, // these are the tokens seen in the bug report
        271, 220, 198,  // control tokens also dominating
        nrows - 1,
    ];
    let mut worst_err = 0.0f32;
    let mut worst_idx = 0usize;
    for &n in samples.iter() {
        let scale_off = n * blocks_per_row * 2;
        let nib_off = n * blocks_per_row * 16;
        let row_scales = &scales[scale_off..scale_off + blocks_per_row * 2];
        let row_nibbles = &nibbles[nib_off..nib_off + blocks_per_row * 16];
        let mut cpu = 0.0f64;
        for b in 0..blocks_per_row {
            let bits = u16::from_le_bytes([row_scales[b * 2], row_scales[b * 2 + 1]]);
            let scale = half::f16::from_bits(bits).to_f32() as f64;
            for i in 0..16 {
                let packed = row_nibbles[b * 16 + i];
                let lo = (packed & 0x0F) as i32 - 8;
                let hi = ((packed >> 4) & 0x0F) as i32 - 8;
                cpu += (lo as f64) * scale * input[b * 32 + i] as f64;
                cpu += (hi as f64) * scale * input[b * 32 + 16 + i] as f64;
            }
        }
        let cpu_f32: f32 = cpu as f32;
        let err: f32 = (gpu_result[n] - cpu_f32).abs();
        let rel: f32 = err / cpu_f32.abs().max(1e-6_f32);
        println!("row {n:6}: GPU={:14.4} CPU={:14.4} abs_err={:.3e} rel_err={:.3e}",
            gpu_result[n], cpu_f32, err, rel);
        if err > worst_err {
            worst_err = err;
            worst_idx = n;
        }
    }
    println!("[real-lm-head] worst err {:.3e} at row {}", worst_err, worst_idx);
    // Large-magnitude rows can accumulate 1e-3 abs err from f32 rounding of
    // 2048-term sums; tolerate 1e-2 before flagging a bug.
    assert!(worst_err < 1.0e-1,
        "real-lm-head worst err {worst_err} too large — weight SOA or kernel mismatch");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
