// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Parity ULT: `laiath_dequant_gather_row_q4_k` (device) vs the host
//! `embed_lookup` reference decode, on REAL `token_embd.weight` Q4_K data.
//!
//! Motivation: the MTP draft chain embeds draft-step-0 on the host
//! (`embed_lookup`, f64 accumulate → f32 narrow) but draft-step >= 1 on the
//! device (this kernel, f32 throughout). A decode asymmetry here would show up
//! only as a step-1 accept-rate gap, never as a hard failure.
//!
//! Run with:
//!   cargo test -p laiath-kernels --features sycl \
//!     --test gpu_gather_row_q4_k_parity -- --nocapture
//!
//! Requires a Q4_K `token_embd.weight` GGUF; override the default path with
//! `LAIATH_Q4K_EMBD_GGUF` (or the repo-wide `LAIATH_TEST_QWEN38_GGUF`).
//! Skips (passes) when the file is absent.

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: kernel-level numeric parity ULT with no
// workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::dequant_q4_0;
use laiath_kernels::gpu::GpuDevice;

const DEFAULT_GGUF: &str = "Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf";
const QK_K: usize = 256;
const BLOCK_BYTES: usize = 144;
const N_TOKENS: usize = 256;
/// PRE-REGISTERED pass criterion, applied PER ROW (not to a mean).
///
/// Not bit-exactness: the host `embed_lookup` accumulates in f64
/// (`engine-base/src/model/utils.rs:101-114`, `row_f64`) then narrows to f32,
/// while this kernel is f32 throughout — a ~1e-7 relative difference is CORRECT.
/// A genuine defect (wrong super-block scale/min, wrong sub-block index) drives
/// cosine well below 0.99 and concentrates error on 16-/32-element Q4_K group
/// boundaries, which the structure probes below report.
const COS_MIN: f64 = 0.9999;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gather_row_q4_k_matches_host_embed_lookup() {
    let path = std::env::var("LAIATH_Q4K_EMBD_GGUF")
        .or_else(|_| std::env::var("LAIATH_TEST_QWEN38_GGUF"))
        .unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF));
    if !std::path::Path::new(&path).exists() {
        eprintln!("SKIP: GGUF not found at {path}");
        return;
    }

    let gguf = laiath_model::gguf::GgufFile::open(&path).expect("open gguf");
    let info = gguf
        .tensor_info("token_embd.weight")
        .expect("token_embd.weight present")
        .clone();
    println!(
        "token_embd.weight: dtype={} ({}) dims={:?}",
        info.dtype,
        info.dtype_name(),
        info.dims
    );
    assert_eq!(info.dtype, 12, "this ULT targets Q4_K token_embd only");

    let hidden = info.dims[0] as usize;
    let vocab = info.dims[1] as usize;
    assert_eq!(hidden % QK_K, 0, "hidden {hidden} not a multiple of 256");
    let blocks_per_row = hidden / QK_K;
    let bytes_per_row = blocks_per_row * BLOCK_BYTES;
    let base = gguf.tensor_data_offset(&info);

    // Token ids: explicit low/high boundary rows first (a row-offset or index-width
    // bug only surfaces at high row indices — vocab-1 sits at byte offset
    // (vocab-1)*bytes_per_row, which must not be computed in 32-bit), then a
    // deterministic spread over the whole vocab.
    let mut ids: Vec<usize> = vec![
        0, 1, 2,
        vocab / 4, vocab / 2, 3 * vocab / 4,
        vocab - 4, vocab - 3, vocab - 2, vocab - 1,
    ];
    let mut state: u64 = 0x243F_6A88_85A3_08D3;
    while ids.len() < N_TOKENS {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ids.push((state >> 33) as usize % vocab);
    }
    // Extra density in the top 1% of the vocab, where an index-width bug lives.
    for k in 0..16 {
        ids.push(vocab - 1 - k * (vocab / 1600).max(1));
    }

    // Upload the WHOLE tensor so the kernel performs its real
    // `row * bytes_per_row` offset arithmetic on true vocab-scale row indices.
    let tensor_bytes = vocab * bytes_per_row;
    let mut f = std::fs::File::open(&path).expect("reopen gguf");
    f.seek(SeekFrom::Start(base)).expect("seek tensor base");
    let mut tensor = vec![0u8; tensor_bytes];
    f.read_exact(&mut tensor).expect("read token_embd.weight");
    println!("uploaded token_embd.weight: {} MiB", tensor_bytes / (1024 * 1024));

    // Host reference: same decode `embed_lookup` performs (f64 accumulate, f32 narrow).
    let mut host = vec![0.0f32; ids.len() * hidden];
    let mut row_f64 = vec![0.0f64; hidden];
    for (i, &id) in ids.iter().enumerate() {
        let row = &tensor[id * bytes_per_row..(id + 1) * bytes_per_row];
        for b in 0..blocks_per_row {
            laiath_model::reference::dequant::dequantize_q4_k(
                &row[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES],
                &mut row_f64[b * QK_K..(b + 1) * QK_K],
            );
        }
        for (o, &v) in host[i * hidden..(i + 1) * hidden].iter_mut().zip(row_f64.iter()) {
            *o = v as f32;
        }
    }

    let gpu = GpuDevice::init().expect("GPU init failed");
    let d_w = gpu.alloc::<u8>(tensor.len()).expect("alloc weight");
    let d_idx = gpu.alloc::<i32>(1).expect("alloc idx");
    let d_out = gpu.alloc::<f32>(hidden).expect("alloc out");
    d_w.copy_from_host(&tensor).expect("h2d weight");

    let mut worst_cos = 1.0f64;
    let mut worst_cos_tok = 0usize;
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut max_rel_tok = 0usize;
    let mut max_rel_elem = 0usize;
    // Per-32-element sub-block error accumulator: a wrong scale/min or wrong
    // sub-block index concentrates error in specific sub-blocks.
    let mut subblock_err = vec![0.0f64; 8];
    // 16-element granularity too: a half-sub-block / nibble-order defect lands here.
    let mut group16_err = vec![0.0f64; 16];
    let mut cosines: Vec<f64> = Vec::with_capacity(ids.len());
    let mut bit_exact_rows = 0usize;

    let mut dev = vec![0.0f32; hidden];
    let zeros = vec![0.0f32; hidden];
    for (i, &id) in ids.iter().enumerate() {
        d_idx.copy_from_host(&[id as i32]).expect("h2d idx");
        d_out.copy_from_host(&zeros).expect("zero out");
        let rc = unsafe {
            dequant_q4_0::laiath_dequant_gather_row_q4_k(
                d_w.as_ptr() as *const u8,
                d_idx.as_ptr(),
                d_out.as_mut_ptr(),
                hidden as i32,
            )
        };
        assert_eq!(rc, 0, "kernel returned {rc} for token {id}");
        gpu.sync();
        d_out.copy_to_host(&mut dev).expect("d2h out");

        let h = &host[i * hidden..(i + 1) * hidden];
        let (mut dot, mut nh, mut nd) = (0.0f64, 0.0f64, 0.0f64);
        let mut row_exact = true;
        for (e, (&a, &b)) in h.iter().zip(dev.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                row_exact = false;
            }
            let (a, b) = (a as f64, b as f64);
            dot += a * b;
            nh += a * a;
            nd += b * b;
            let ad = (a - b).abs();
            if ad > max_abs {
                max_abs = ad;
            }
            subblock_err[(e / 32) % 8] += ad;
            group16_err[(e / 16) % 16] += ad;
            if a.abs() > 1e-6 {
                let rel = ad / a.abs();
                if rel > max_rel {
                    max_rel = rel;
                    max_rel_tok = id;
                    max_rel_elem = e;
                }
            }
        }
        assert!(nh > 0.0 && nd > 0.0, "degenerate all-zero row for token {id} (host={nh}, dev={nd})");
        let cos = dot / (nh.sqrt() * nd.sqrt());
        cosines.push(cos);
        if row_exact {
            bit_exact_rows += 1;
        }
        // Pre-registered per-row pass criterion.
        assert!(
            cos >= COS_MIN,
            "token {id}: per-row cosine {cos} < {COS_MIN} -- Q4_K decode mismatch"
        );
        if cos < worst_cos {
            worst_cos = cos;
            worst_cos_tok = id;
        }
    }

    println!("tokens={} hidden={hidden} blocks/row={blocks_per_row}", ids.len());
    println!("max token id sampled = {}", ids.iter().max().unwrap());
    println!("max abs err    = {max_abs:.6e}");
    println!("max rel err    = {max_rel:.6e}  (token {max_rel_tok}, elem {max_rel_elem})");

    // Per-row cosine distribution (the criterion is per-row, not a mean).
    let mut sorted = cosines.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = sorted.len();
    let mean = cosines.iter().sum::<f64>() / n as f64;
    let below = |t: f64| cosines.iter().filter(|&&c| c < t).count();
    println!("per-row cosine distribution over {n} rows:");
    println!("  min    = {:.12}  (token {worst_cos_tok})", sorted[0]);
    println!("  p01    = {:.12}", sorted[n / 100]);
    println!("  p50    = {:.12}", sorted[n / 2]);
    println!("  max    = {:.12}", sorted[n - 1]);
    println!("  mean   = {mean:.12}");
    println!("  rows < 0.99   : {}", below(0.99));
    println!("  rows < 0.9999 : {}", below(COS_MIN));
    println!("  rows bit-exact: {bit_exact_rows} / {n}");

    let tot: f64 = subblock_err.iter().sum();
    println!("error by Q4_K 32-element sub-block (structure probe):");
    for (s, e) in subblock_err.iter().enumerate() {
        println!(
            "  sub-block {s}: sum|err| = {e:.6e}  ({:.2}% of total)",
            if tot > 0.0 { 100.0 * e / tot } else { 0.0 }
        );
    }
    let tot16: f64 = group16_err.iter().sum();
    println!("error by 16-element group (structure probe):");
    for (s, e) in group16_err.iter().enumerate() {
        println!(
            "  group {s:2}: sum|err| = {e:.6e}  ({:.2}% of total)",
            if tot16 > 0.0 { 100.0 * e / tot16 } else { 0.0 }
        );
    }

    assert!(max_rel < 1e-3, "max rel err {max_rel} too large -- Q4_K decode mismatch");

    // Negative control: an all-zero-error pass is only meaningful if this
    // comparison can detect a wrong row. Gather a DELIBERATELY wrong row and
    // confirm the same metric rejects it.
    {
        let (good, bad) = (ids[0], ids[1]);
        d_idx.copy_from_host(&[bad as i32]).expect("h2d idx");
        d_out.copy_from_host(&zeros).expect("zero out");
        let rc = unsafe {
            dequant_q4_0::laiath_dequant_gather_row_q4_k(
                d_w.as_ptr() as *const u8,
                d_idx.as_ptr(),
                d_out.as_mut_ptr(),
                hidden as i32,
            )
        };
        assert_eq!(rc, 0);
        gpu.sync();
        d_out.copy_to_host(&mut dev).expect("d2h out");
        let h = &host[0..hidden]; // reference for `good`
        let (mut dot, mut nh, mut nd) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in h.iter().zip(dev.iter()) {
            let (a, b) = (a as f64, b as f64);
            dot += a * b;
            nh += a * a;
            nd += b * b;
        }
        let cos = dot / (nh.sqrt() * nd.sqrt());
        println!("negative control: row {good} ref vs row {bad} gathered -> cosine {cos:.6}");
        assert!(
            cos < COS_MIN,
            "negative control FAILED: mismatched rows scored cosine {cos} >= {COS_MIN}; \
             the parity metric has no discriminating power and the PASS above is vacuous"
        );
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
