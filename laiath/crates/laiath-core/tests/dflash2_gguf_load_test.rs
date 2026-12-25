// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: load the DFlash2 draft via `DFlashWeights::
//! load_from_gguf_dflash2` (ADR-009 §5.3/§5.4/§7 stage 2), assert the
//! high-level struct is populated correctly (shapes, config fields,
//! `target_layer_ids`, `block_size`), that `DFlashWeights::load()`'s
//! architecture dispatch picks this loader, and that every one of the
//! GGUF's 81 tensors is accounted for by the loader's recognized-name list
//! (0 unrecognized).
//!
//! Run:
//!   cargo test -p laiath-core --features sycl \
//!     --test dflash2_gguf_load_test -- --nocapture --test-threads=1
//!
//! Skips cleanly if the model file isn't present. Override the default path
//! via `DFLASH2_GGUF_PATH`.

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M5-spec-decode
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::PathBuf;
use std::time::Instant;

use laiath_core::model::gguf::GgufFile;
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_kernels::gpu::GpuDevice;

// ADR-009 A3: Qwen3.8-27B target vocab (`token_embd.weight` dims=[5120,248320]).
const TARGET_VOCAB_SIZE: usize = 248320;

fn gguf_path() -> PathBuf {
    std::env::var("DFLASH2_GGUF_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path("Qwen3.8-27B-GGUF/Qwen3.8-27B-DFlash2-Q4_K_M.gguf")
        })
}

/// Recognized tensor names, reconstructed independently of the loader's own
/// `recognized` list (`weights_dflash.rs::load_from_gguf_dflash2`) so this
/// test proves 81/81 coverage rather than trusting the loader's internal
/// bookkeeping.
fn expected_recognized_names(n_layers: usize) -> Vec<String> {
    let mut names: Vec<String> = vec![
        "fc.weight".to_string(),
        "enc.output_norm.weight".to_string(),
        "output_norm.weight".to_string(),
        "selector_hidden.weight".to_string(),
        "selector_predecessor.weight".to_string(),
        "selector_successor.weight".to_string(),
    ];
    for il in 0..n_layers {
        for suffix in [
            "attn_norm.weight", "ffn_norm.weight",
            "attn_q_norm.weight", "attn_k_norm.weight",
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
            "attn_conv_base", "attn_conv_proj.weight",
            "ffn_conv_base", "ffn_conv_proj.weight",
        ] {
            names.push(format!("blk.{il}.{suffix}"));
        }
    }
    names
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn load_dflash2_gguf_draft() {
    let path = gguf_path();
    if !path.exists() {
        eprintln!(
            "[skip] {path:?} not found — set DFLASH2_GGUF_PATH or drop the model in place"
        );
        return;
    }

    // ---- 81/81 tensor coverage, independent of the loader's bookkeeping ----
    let raw = GgufFile::open(&path).expect("open dflash2 gguf for tensor audit");
    assert_eq!(raw.get_str("general.architecture").ok(), Some("dflash"));
    assert_eq!(raw.tensors.len(), 81, "expected 81 tensors in the DFlash2 GGUF");
    let expected_names = expected_recognized_names(5);
    assert_eq!(expected_names.len(), 81, "recognized-name reconstruction must total 81");
    let raw_names: std::collections::HashSet<&str> =
        raw.tensors.iter().map(|t| t.name.as_str()).collect();
    let unrecognized: Vec<&str> = raw_names.iter()
        .filter(|n| !expected_names.iter().any(|e| e == *n))
        .copied()
        .collect();
    assert!(
        unrecognized.is_empty(),
        "{} gguf tensor(s) not in the expected recognized-name set: {:?}",
        unrecognized.len(), unrecognized,
    );
    let missing: Vec<&String> = expected_names.iter()
        .filter(|e| !raw_names.contains(e.as_str()))
        .collect();
    assert!(missing.is_empty(), "expected tensor(s) missing from gguf: {:?}", missing);

    // ---- Load via the public dispatch entry point (`DFlashWeights::load`) ----
    let gpu = GpuDevice::init().expect("init GPU");
    eprintln!("[dflash2-gguf-test] device: {}", gpu.device_name());

    let t0 = Instant::now();
    let w = DFlashWeights::load(&path, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DFlash2 draft from gguf via DFlashWeights::load() dispatch");
    let load_s = t0.elapsed().as_secs_f64();

    // ---- Config fields (ADR-009 §5.2/A6/A10) ----
    assert_eq!(w.config.target_layer_ids, Some(vec![5, 19, 33, 47, 61]));
    assert_eq!(w.config.hidden_size, 5120);
    assert_eq!(w.config.n_heads, 32);
    assert_eq!(w.config.n_kv_heads, 8);
    assert_eq!(w.config.head_dim, 128);
    assert_eq!(w.config.intermediate_size, 17408);
    assert_eq!(w.config.block_size, 8);
    assert_eq!(w.config.n_hidden_layers, 5);
    assert_eq!(w.config.mask_token_id, Some(248070));
    assert_eq!(w.config.conv_kernel_size, Some(2));
    assert_eq!(w.config.conv_group_size, Some(16));
    assert_eq!(w.config.selector_rank, Some(256));
    assert_eq!(w.config.selector_top_k, Some(16));
    assert_eq!(w.config.sliding_window, Some(2048));
    assert_eq!(w.config.is_causal, Some(false));

    // ---- Top-level struct fields ----
    assert_eq!(w.target_layer_ids, vec![5, 19, 33, 47, 61]);
    assert_eq!(w.block_size, 8);
    assert_eq!(w.mask_token_id, 248070);
    assert_eq!(w.hidden_size, 5120);
    assert_eq!(w.head_dim, 128);
    assert_eq!(w.n_heads, 32);
    assert_eq!(w.n_kv_heads, 8);
    assert_eq!(w.intermediate_size, 17408);
    assert_eq!(w.layers.len(), 5);

    // DFlash1/DSpark phase-2 heads must stay unpopulated for DFlash2.
    assert!(w.markov_w1.is_none());
    assert!(w.markov_w2.is_none());
    assert!(w.confidence_proj.is_none());

    // ---- DFlash2-only tensors (ADR-009 §4.5/§5.4) ----
    assert!(w.selector_hidden_proj.is_some());
    assert_eq!(w.selector_hidden_proj.as_ref().unwrap().len(), 256 * 5120);
    let pred_cb = w.selector_pred_cb.as_ref().expect("selector_pred_cb");
    let succ_cb = w.selector_succ_cb.as_ref().expect("selector_succ_cb");
    assert_eq!(pred_cb.len(), TARGET_VOCAB_SIZE * 256);
    assert_eq!(succ_cb.len(), TARGET_VOCAB_SIZE * 256);
    assert!(pred_cb.iter().all(|x| x.is_finite()), "selector_pred_cb has non-finite values");
    assert!(succ_cb.iter().all(|x| x.is_finite()), "selector_succ_cb has non-finite values");

    // ---- Global tensor shapes ----
    // fc: HF [hidden, n_extract*hidden] = [5120, 5*5120] (ADR-009 A8/§5.4).
    let expected_fc = 5120 * 5 * 5120;
    assert_eq!(w.fc.elem_count(), expected_fc, "fc element count");
    // ADR-011 Phase B: a Q4_K fc is SOA-resident, not BF16-dequantized; a BF16
    // fc (original drafter) is BF16-resident. The file's own dtype decides.
    let fc_dtype = raw.tensor_info("fc.weight").expect("fc.weight info").dtype;
    if fc_dtype == 12 {
        assert!(w.fc.is_soa_resident(), "fc must be SOA-resident (ADR-011 Phase B)");
        assert_eq!(w.fc.quant_dtype(), Some(12), "fc dtype (Q4_K)");
    } else {
        assert_eq!(fc_dtype, 30, "fc dtype must be Q4_K (12) or BF16 (30)");
        assert!(w.fc.as_bf16().is_some(), "BF16 fc must be BF16-resident");
        assert_eq!(w.fc.quant_dtype(), None, "fc dtype (BF16)");
    }
    assert_eq!(w.hidden_norm.len(), 5120, "hidden_norm (enc.output_norm.weight) element count");
    assert_eq!(w.norm.len(), 5120, "norm (output_norm.weight) element count");

    // ---- Per-layer shape audit (ADR-009 A9: o_proj K-dim is 4096, NOT hidden) ----
    let hidden = w.hidden_size;
    let n_heads = w.n_heads;
    let n_kv = w.n_kv_heads;
    let hd = w.head_dim;
    let inter = w.intermediate_size;
    let q_out = n_heads * hd; // 4096
    let kv_out = n_kv * hd;   // 1024
    let conv_group_size = w.config.conv_group_size.unwrap();
    let conv_kernel_size = w.config.conv_kernel_size.unwrap();
    let conv_proj_out = 2 * conv_kernel_size * (hidden / conv_group_size);
    let conv_base_elems = 2 * conv_kernel_size * hidden;

    for (i, layer) in w.layers.iter().enumerate() {
        assert_eq!(layer.input_norm.len(), hidden, "layer {i} input_norm");
        assert_eq!(layer.post_attn_norm.len(), hidden, "layer {i} post_attn_norm");
        assert_eq!(layer.q_norm.len(), hd, "layer {i} q_norm");
        assert_eq!(layer.k_norm.len(), hd, "layer {i} k_norm");

        // ADR-011: every DFlash2 projection is Q4_K/Q6_K SOA-resident (not
        // BF16-resident `DeviceBuffer<u16>` any more) -- Phase A for
        // q/o/gate/up/down_proj, Phase B for k_proj/v_proj.
        // `elem_count()`/`is_soa_resident()`/`quant_dtype()` cover both
        // variants without matching here.
        assert_eq!(layer.q_proj.elem_count(), q_out * hidden, "layer {i} q_proj");
        assert!(layer.q_proj.is_soa_resident(), "layer {i} q_proj must be SOA-resident (ADR-011)");
        assert_eq!(layer.q_proj.quant_dtype(), Some(12), "layer {i} q_proj dtype (Q4_K)");

        assert_eq!(layer.k_proj.elem_count(), kv_out * hidden, "layer {i} k_proj");
        assert!(layer.k_proj.is_soa_resident(), "layer {i} k_proj must be SOA-resident (ADR-011 Phase B)");
        assert_eq!(layer.k_proj.quant_dtype(), Some(12), "layer {i} k_proj dtype (Q4_K)");

        assert_eq!(layer.v_proj.elem_count(), kv_out * hidden, "layer {i} v_proj");
        assert!(layer.v_proj.is_soa_resident(), "layer {i} v_proj must be SOA-resident (ADR-011 Phase B)");
        // attn_v is Q6_K on layers 2/4, Q4_K elsewhere (A4) -- same per-layer
        // dtype split ffn_down has below.
        let expected_v_dtype = if i == 2 || i == 4 { 14 } else { 12 };
        assert_eq!(layer.v_proj.quant_dtype(), Some(expected_v_dtype), "layer {i} v_proj dtype");

        assert_eq!(layer.o_proj.elem_count(), hidden * q_out, "layer {i} o_proj (A9: 4096, not hidden)");
        assert!(layer.o_proj.is_soa_resident(), "layer {i} o_proj must be SOA-resident (ADR-011)");
        assert_eq!(layer.o_proj.quant_dtype(), Some(12), "layer {i} o_proj dtype (Q4_K)");

        assert_eq!(layer.gate_proj.elem_count(), inter * hidden, "layer {i} gate_proj");
        assert!(layer.gate_proj.is_soa_resident(), "layer {i} gate_proj must be SOA-resident (ADR-011)");
        assert_eq!(layer.gate_proj.quant_dtype(), Some(12), "layer {i} gate_proj dtype (Q4_K)");

        assert_eq!(layer.up_proj.elem_count(), inter * hidden, "layer {i} up_proj");
        assert!(layer.up_proj.is_soa_resident(), "layer {i} up_proj must be SOA-resident (ADR-011)");
        assert_eq!(layer.up_proj.quant_dtype(), Some(12), "layer {i} up_proj dtype (Q4_K)");

        assert_eq!(layer.down_proj.elem_count(), hidden * inter, "layer {i} down_proj");
        assert!(layer.down_proj.is_soa_resident(), "layer {i} down_proj must be SOA-resident (ADR-011)");
        // down_proj (ffn_down) is Q6_K on layers 2/4, Q4_K elsewhere (A4).
        let expected_down_dtype = if i == 2 || i == 4 { 14 } else { 12 };
        assert_eq!(
            layer.down_proj.quant_dtype(), Some(expected_down_dtype),
            "layer {i} down_proj dtype",
        );

        let attn_conv_base = layer.attn_conv_base.as_ref().expect("attn_conv_base");
        assert_eq!(attn_conv_base.len(), conv_base_elems, "layer {i} attn_conv_base");
        let attn_conv_proj = layer.attn_conv_proj.as_ref().expect("attn_conv_proj");
        assert_eq!(attn_conv_proj.len(), conv_proj_out * hidden, "layer {i} attn_conv_proj");
        let ffn_conv_base = layer.ffn_conv_base.as_ref().expect("ffn_conv_base");
        assert_eq!(ffn_conv_base.len(), conv_base_elems, "layer {i} ffn_conv_base");
        let ffn_conv_proj = layer.ffn_conv_proj.as_ref().expect("ffn_conv_proj");
        assert_eq!(ffn_conv_proj.len(), conv_proj_out * hidden, "layer {i} ffn_conv_proj");
    }

    // ---- Readback sanity on a couple of dequantized buffers (not all
    // zero, not NaN/inf) -- proves the Q4_K/Q6_K -> BF16 device dequant
    // actually produced real data, not an uninitialized allocation. ----
    let mut host_norm = vec![0f32; hidden];
    w.norm.copy_to_host(&mut host_norm).expect("d2h norm.weight");
    let n_nonzero = host_norm.iter().filter(|&&x| x != 0.0).count();
    assert!(n_nonzero > hidden * 9 / 10, "norm.weight readback mostly zero ({n_nonzero}/{hidden})");
    assert!(host_norm.iter().all(|x| x.is_finite()), "norm.weight has non-finite values");

    // ADR-011 Phase B: fc and attn_v are SOA-resident, so there is no
    // dequantized BF16 buffer left to read back. The equivalent integrity
    // check is that the four Q4_K SOA planes came out at exactly the sizes
    // the GGUF's block count implies -- that only holds if the tensor bytes
    // were the right length AND `split_q4k_to_soa` walked them correctly.
    if fc_dtype == 12 {
        use laiath_engine_base::model::weights::KQuantSoa;
        use laiath_engine_base::model::weights_dflash::DFlashProjWeight;
        let DFlashProjWeight::Quant { soa: Some(KQuantSoa::Q4K { d, dmin, scales, qs }), .. } = &w.fc
        else { panic!("fc must be Q4_K SOA-resident") };
        let blocks = expected_fc / 256; // Q4_K: 256 elems per 144-byte block
        assert_eq!(d.len(), blocks * 2, "fc Q4_K `d` plane bytes");
        assert_eq!(dmin.len(), blocks * 2, "fc Q4_K `dmin` plane bytes");
        assert_eq!(scales.len(), blocks * 12, "fc Q4_K `scales` plane bytes");
        assert_eq!(qs.len(), blocks * 128, "fc Q4_K `qs` plane bytes");
    }

    eprintln!(
        "[ok] DFlash2 draft loaded in {load_s:.2} s — 81/81 tensors accounted for, \
         target_layer_ids={:?}, block_size={}",
        w.target_layer_ids, w.block_size,
    );
}

/// Read a tensor's raw bytes (`n_elements` of `dtype`) from its owning shard.
fn read_tensor_bytes(g: &GgufFile, t: &laiath_model::gguf::TensorInfo) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    let (elem_bytes_num, elem_div): (u64, u64) = match t.dtype {
        0 => (4, 1),
        1 | 30 => (2, 1),
        12 => (144, 256),
        14 => (210, 256),
        d => panic!("tensor {}: unsupported dtype {d} in host comparison", t.name),
    };
    let nbytes = (t.n_elements * elem_bytes_num / elem_div) as usize;
    let (path, off) = g.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open tensor shard");
    f.seek(SeekFrom::Start(off)).expect("seek tensor");
    let mut buf = vec![0u8; nbytes];
    f.read_exact(&mut buf).expect("read tensor bytes");
    buf
}

/// Host dequantize to f32 (F32/F16/BF16 plain; Q4_K/Q6_K via the pure-host reference decoder).
fn host_dequant(t: &laiath_model::gguf::TensorInfo, bytes: &[u8]) -> Vec<f32> {
    use laiath_model::reference::dequant::{dequantize_q4_k, dequantize_q6_k};
    let n = t.n_elements as usize;
    match t.dtype {
        0 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        30 => bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        1 => bytes
            .chunks_exact(2)
            .map(|c| {
                let h = u16::from_le_bytes([c[0], c[1]]);
                let sign = ((h >> 15) as u32) << 31;
                let exp = ((h >> 10) & 0x1f) as u32;
                let mant = (h & 0x3ff) as u32;
                if exp == 0 {
                    let v = (mant as f32) / 16_777_216.0;
                    if sign != 0 { -v } else { v }
                } else if exp == 31 {
                    f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
                } else {
                    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
                }
            })
            .collect(),
        12 | 14 => {
            let (bb, be) = if t.dtype == 12 { (144usize, 256usize) } else { (210, 256) };
            assert_eq!(n % be, 0, "tensor {} not a whole number of blocks", t.name);
            let mut out = vec![0f32; n];
            let mut tmp = [0f64; 256];
            for b in 0..n / be {
                let blk = &bytes[b * bb..(b + 1) * bb];
                if t.dtype == 12 { dequantize_q4_k(blk, &mut tmp) } else { dequantize_q6_k(blk, &mut tmp) }
                for i in 0..be {
                    out[b * be + i] = tmp[i] as f32;
                }
            }
            out
        }
        d => panic!("tensor {}: unsupported dtype {d}", t.name),
    }
}

/// U2 (R2, D3/D4): the causal top-k (SD1) Q4_K drafter loads through `DFlashWeights::load`
/// with its causal flag kept. Target vocab is derived from the drafter's own selector
/// codebook (`selector_predecessor.weight` elems / selector_rank), override with
/// `DFLASH2_TARGET_VOCAB`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn load_dflash2_causal_q4k_gguf() {
    let path = gguf_path();
    assert!(path.exists(), "{path:?} not found - set DFLASH2_GGUF_PATH");
    let raw = GgufFile::open(&path).expect("open SD1 gguf");
    assert_eq!(raw.get_str("general.architecture").ok(), Some("dflash"));
    let rank = raw
        .metadata
        .get("dflash.selector_rank")
        .and_then(|v| v.as_u32())
        .expect("dflash.selector_rank") as u64;
    let vocab: usize = match std::env::var("DFLASH2_TARGET_VOCAB") {
        Ok(v) => v.parse().expect("DFLASH2_TARGET_VOCAB"),
        Err(_) => {
            let t = raw.tensor_info("selector_predecessor.weight").expect("selector_predecessor.weight");
            (t.n_elements / rank) as usize
        }
    };
    let gpu = GpuDevice::init().expect("init GPU");
    eprintln!("[dflash2-causal-test] device: {} vocab={vocab}", gpu.device_name());
    let w = DFlashWeights::load(&path, vocab, &gpu).expect("load causal DFlash2 draft");

    assert_eq!(w.config.is_causal, Some(true), "causal flag must be kept");
    assert_eq!(w.block_size, 8);
    assert_eq!(w.layers.len(), 5);
    assert_eq!(w.target_layer_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(w.config.target_layer_ids, Some(vec![19, 23, 27, 31, 35]));
    assert!(w.selector_hidden_proj.is_some(), "selector_hidden_proj");
    assert!(w.selector_pred_cb.is_some() && w.selector_succ_cb.is_some(), "selector codebooks");
    eprintln!(
        "[ok] causal DFlash2 loaded: is_causal={:?} block_size={} target_layer_ids={:?} mask_token_id={}",
        w.config.is_causal, w.block_size, w.target_layer_ids, w.mask_token_id,
    );
}

/// U3 (RT-17, D4): provenance of the Q4_K drafter against the BF16 GGUF. Host-only: per
/// tensor present in both files with equal dims, rel RMSE = ||dq(q) - bf16|| / ||bf16||.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="no",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn dflash2_q4k_vs_bf16_dequant() {
    let q_path = gguf_path();
    let b_path = PathBuf::from(
        std::env::var("DFLASH2_BF16_GGUF_PATH").expect("set DFLASH2_BF16_GGUF_PATH"),
    );
    assert!(q_path.exists(), "{q_path:?} not found");
    assert!(b_path.exists(), "{b_path:?} not found");
    let q = GgufFile::open(&q_path).expect("open Q4_K gguf");
    let b = GgufFile::open(&b_path).expect("open BF16 gguf");

    let mut n = 0usize;
    let mut max_rel = 0f64;
    let mut worst = String::new();
    for tq in &q.tensors {
        let Some(tb) = b.tensor_info(&tq.name) else { continue };
        if tb.dims != tq.dims {
            continue;
        }
        let dq = host_dequant(tq, &read_tensor_bytes(&q, tq));
        let db = host_dequant(tb, &read_tensor_bytes(&b, tb));
        assert_eq!(dq.len(), db.len(), "{} element count", tq.name);
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in dq.iter().zip(db.iter()) {
            let d = (*x as f64) - (*y as f64);
            num += d * d;
            den += (*y as f64) * (*y as f64);
        }
        let rel = if den > 0.0 { (num / den).sqrt() } else if num == 0.0 { 0.0 } else { f64::INFINITY };
        eprintln!("[df2-qcmp] {} dtype={}/{} rel_rmse={rel:.5}", tq.name, tq.dtype, tb.dtype);
        if rel > max_rel {
            max_rel = rel;
            worst = tq.name.clone();
        }
        n += 1;
    }
    println!("DF2-QCMP tensors={n} max_rel_rmse={max_rel:.5} worst={worst}");
    assert!(n >= 40, "only {n} comparable tensors (need >= 40)");
    assert!(max_rel <= 0.1, "max rel RMSE {max_rel} on {worst} exceeds 0.1");
}

/// R22: the original BF16 drafter loads through `DFlashWeights::load`; every projection is
/// BF16-resident (`Bf16`), `fc` bits equal the file bytes, the host codebooks equal the
/// widened file bytes. Target vocab: `DFLASH2_TARGET_VOCAB`, else derived from the codebook.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn load_dflash2_bf16_gguf_draft() {
    let Ok(p) = std::env::var("DFLASH2_BF16_GGUF_PATH") else {
        eprintln!("SKIP: DFLASH2_BF16_GGUF_PATH unset");
        return;
    };
    let path = PathBuf::from(p);
    assert!(path.exists(), "{path:?} not found");
    let raw = GgufFile::open(&path).expect("open BF16 gguf");
    assert_eq!(raw.get_str("general.architecture").ok(), Some("dflash"));
    let rank = raw
        .metadata
        .get("dflash.selector_rank")
        .and_then(|v| v.as_u32())
        .expect("dflash.selector_rank") as u64;
    let vocab: usize = match std::env::var("DFLASH2_TARGET_VOCAB") {
        Ok(v) => v.parse().expect("DFLASH2_TARGET_VOCAB"),
        Err(_) => (raw.tensor_info("selector_predecessor.weight").expect("selector_predecessor.weight").n_elements / rank)
            as usize,
    };
    let gpu = GpuDevice::init().expect("init GPU");
    let w = DFlashWeights::load(&path, vocab, &gpu).expect("load BF16 DFlash2 draft");

    // every projection tensor of the file is BF16 (dtype 30) and loaded as `Bf16`
    let mut n_bf16 = 0usize;
    let mut check = |name: &str, p: &laiath_engine_base::model::weights_dflash::DFlashProjWeight| {
        let t = raw.tensor_info(name).unwrap_or_else(|| panic!("{name} missing"));
        assert_eq!(t.dtype, 30, "{name} dtype");
        assert!(p.as_bf16().is_some(), "{name} must be Bf16-resident");
        assert_eq!(p.elem_count() as u64, t.n_elements, "{name} elems");
        n_bf16 += 1;
    };
    check("fc.weight", &w.fc);
    for (i, l) in w.layers.iter().enumerate() {
        for (suffix, p) in [
            ("attn_q.weight", &l.q_proj), ("attn_k.weight", &l.k_proj), ("attn_v.weight", &l.v_proj),
            ("attn_output.weight", &l.o_proj), ("ffn_gate.weight", &l.gate_proj),
            ("ffn_up.weight", &l.up_proj), ("ffn_down.weight", &l.down_proj),
        ] {
            check(&format!("blk.{i}.{suffix}"), p);
        }
    }
    assert_eq!(n_bf16, 1 + 7 * w.layers.len());

    // fc bits equal the file bytes
    let t = raw.tensor_info("fc.weight").unwrap();
    let file_bytes = read_tensor_bytes(&raw, t);
    let file_bits: Vec<u16> = file_bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let mut dev = vec![0u16; file_bits.len()];
    w.fc.as_bf16().unwrap().copy_to_host(&mut dev).expect("d2h fc");
    assert!(dev == file_bits, "fc device bits differ from file bytes");

    // codebooks equal the widened file bytes (bitwise)
    for (name, cb) in [
        ("selector_predecessor.weight", w.selector_pred_cb.as_ref().expect("pred cb")),
        ("selector_successor.weight", w.selector_succ_cb.as_ref().expect("succ cb")),
    ] {
        let t = raw.tensor_info(name).unwrap();
        assert_eq!(t.dtype, 30, "{name} dtype");
        let want = host_dequant(t, &read_tensor_bytes(&raw, t));
        assert_eq!(cb.len(), want.len(), "{name} len");
        assert!(cb.iter().zip(want.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "{name} not equal to widened file bytes");
    }
    eprintln!("[ok] BF16 DFlash2 loaded: {n_bf16} Bf16 projections, vocab={vocab}");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
