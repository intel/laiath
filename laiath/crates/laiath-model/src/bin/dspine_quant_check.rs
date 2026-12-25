// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! D22 / C-QUANT: compare the Q4_K_M DSpine draft GGUF with the BF16 GGUF, tensor by tensor.
//!
//! Q4_K / Q6_K tensors are dequantised with `laiath_model::reference::dequant` and compared to
//! the BF16 tensor (BF16 -> f32); F32 / BF16 tensors must be equal after BF16 rounding.
//!
//! Usage:
//!   cargo run -p laiath-model --bin dspine_quant_check -- <q4km.gguf> <bf16.gguf>
//!
//! Output: `QUANT_TENSOR name=<n> dtype=<d> rel_rmse=<x>` per tensor, `QUANT_MAX q4k=<x> q6k=<x>`,
//! then `QUANT_OK tensors=<n> q4k_max=<x> q6k_max=<x> exact_f32=<n> mask_row_ok=1` or
//! `QUANT_FAIL ...` with exit 1.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use laiath_model::gguf::{GgufFile, TensorInfo};
use laiath_model::reference::dequant::{
    dequantize_q4_k, dequantize_q6_k, BLOCK_Q4_K_SIZE, BLOCK_Q6_K_SIZE, QK_K,
};

const DT_F32: u32 = 0;
const DT_Q4K: u32 = 12;
const DT_Q6K: u32 = 14;
const DT_BF16: u32 = 30;

// rel_rmse bound = 1.25 x the expected rounding error on zero-mean Gaussian weights, rounded up.
// Q4_K (x = d*sc*q - dmin*mn, q 0..15, sub-block 32): step = 2*2.0697/15, pred = step/sqrt(12) = 0.0797.
// Q6_K (x = d*scale*(q6-32), sub-block 16): step = 2.0772/32, pred = 0.01874.
// Source: plan.md C-QUANT (re-plan t81).
const Q4K_BOUND: f64 = 0.10;
const Q6K_BOUND: f64 = 0.0235;
const EXPECTED_TENSORS: usize = 73;
const MASK_ID: usize = 248070;
const CODEBOOK: &str = "dspine_codebook.weight";

fn label(dt: u32) -> &'static str {
    match dt {
        DT_F32 => "F32",
        DT_Q4K => "Q4_K",
        DT_Q6K => "Q6_K",
        DT_BF16 => "BF16",
        _ => "other",
    }
}

/// sqrt(sum (q - r)^2 / sum r^2).
fn rel_rmse(q: &[f64], r: &[f32]) -> f64 {
    assert_eq!(q.len(), r.len());
    let (mut e, mut d) = (0f64, 0f64);
    for (a, b) in q.iter().zip(r) {
        let b = *b as f64;
        e += (a - b) * (a - b);
        d += b * b;
    }
    if d == 0.0 {
        return if e == 0.0 { 0.0 } else { f64::INFINITY };
    }
    (e / d).sqrt()
}

/// f32 -> bf16 bits, round to nearest even.
fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x0040) as u16;
    }
    (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

fn within(dtype: u32, v: f64) -> bool {
    match dtype {
        DT_Q4K => v <= Q4K_BOUND,
        DT_Q6K => v <= Q6K_BOUND,
        _ => v == 0.0,
    }
}

fn read_tensor(file: &mut File, gguf: &GgufFile, info: &TensorInfo) -> Result<Vec<u8>, String> {
    let n = info.n_elements as usize;
    let size = match info.dtype {
        DT_Q4K => n / QK_K * BLOCK_Q4_K_SIZE,
        DT_Q6K => n / QK_K * BLOCK_Q6_K_SIZE,
        DT_BF16 => n * 2,
        DT_F32 => n * 4,
        d => return Err(format!("tensor {} dtype {d} unsupported", info.name)),
    };
    file.seek(SeekFrom::Start(gguf.tensor_data_offset(info)))
        .map_err(|e| format!("seek {}: {e}", info.name))?;
    let mut buf = vec![0u8; size];
    file.read_exact(&mut buf).map_err(|e| format!("read {}: {e}", info.name))?;
    Ok(buf)
}

/// Reference (BF16 / F32 file) values as f32.
fn decode_ref(info: &TensorInfo, bytes: &[u8]) -> Result<Vec<f32>, String> {
    match info.dtype {
        DT_BF16 => Ok(bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
            .collect()),
        DT_F32 => Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()),
        d => Err(format!("reference tensor {} dtype {d} is not BF16/F32", info.name)),
    }
}

struct Row {
    rel: f64,
    /// rel_rmse of the codebook mask row (codebook tensor only).
    mask_rel: Option<f64>,
    exact: bool,
}

fn compare(info: &TensorInfo, q: &[u8], r: &[f32]) -> Result<Row, String> {
    let n = info.n_elements as usize;
    if r.len() != n {
        return Err(format!("tensor {} reference has {} elements, expected {n}", info.name, r.len()));
    }
    match info.dtype {
        DT_Q4K | DT_Q6K => {
            let bsz = if info.dtype == DT_Q4K { BLOCK_Q4_K_SIZE } else { BLOCK_Q6_K_SIZE };
            let cols = info.dims[0] as usize;
            let mask = (info.name == CODEBOOK).then(|| MASK_ID * cols..(MASK_ID + 1) * cols);
            let (mut e, mut d, mut me, mut md) = (0f64, 0f64, 0f64, 0f64);
            let mut out = [0f64; QK_K];
            for (bi, blk) in q.chunks_exact(bsz).enumerate() {
                if info.dtype == DT_Q4K {
                    dequantize_q4_k(blk, &mut out);
                } else {
                    dequantize_q6_k(blk, &mut out);
                }
                for (j, v) in out.iter().enumerate() {
                    let i = bi * QK_K + j;
                    let rv = r[i] as f64;
                    let err = (v - rv) * (v - rv);
                    e += err;
                    d += rv * rv;
                    if mask.as_ref().is_some_and(|m| m.contains(&i)) {
                        me += err;
                        md += rv * rv;
                    }
                }
            }
            let frac = |e: f64, d: f64| if d == 0.0 { if e == 0.0 { 0.0 } else { f64::INFINITY } } else { (e / d).sqrt() };
            Ok(Row { rel: frac(e, d), mask_rel: mask.map(|_| frac(me, md)), exact: false })
        }
        DT_BF16 | DT_F32 => {
            let qv = decode_ref(info, q)?;
            let mism = qv.iter().zip(r).filter(|(a, b)| bf16_bits(**a) != bf16_bits(**b)).count();
            let rounded: Vec<f64> = qv.iter().map(|a| f32::from_bits((bf16_bits(*a) as u32) << 16) as f64).collect();
            let rr: Vec<f32> = r.iter().map(|b| f32::from_bits((bf16_bits(*b) as u32) << 16)).collect();
            Ok(Row { rel: rel_rmse(&rounded, &rr), mask_rel: None, exact: mism == 0 })
        }
        d => Err(format!("tensor {} dtype {d} unsupported", info.name)),
    }
}

fn run(qpath: &str, bpath: &str) -> Result<(), String> {
    let qg = GgufFile::open(qpath).map_err(|e| format!("open {qpath}: {e}"))?;
    let bg = GgufFile::open(bpath).map_err(|e| format!("open {bpath}: {e}"))?;
    let mut qf = File::open(qpath).map_err(|e| format!("open {qpath}: {e}"))?;
    let mut bf = File::open(bpath).map_err(|e| format!("open {bpath}: {e}"))?;
    let (mut q4_max, mut q6_max) = (0f64, 0f64);
    let (mut exact, mut tensors, mut fails) = (0usize, 0usize, 0usize);
    let mut mask_ok = true;
    for qi in &qg.tensors {
        let bi = bg.tensor_info(&qi.name).ok_or_else(|| format!("tensor {} missing in {bpath}", qi.name))?;
        if bi.dims != qi.dims {
            return Err(format!("tensor {} dims {:?} vs {:?}", qi.name, qi.dims, bi.dims));
        }
        let qbytes = read_tensor(&mut qf, &qg, qi)?;
        let rbytes = read_tensor(&mut bf, &bg, bi)?;
        let r = decode_ref(bi, &rbytes)?;
        let row = compare(qi, &qbytes, &r)?;
        drop((qbytes, rbytes, r));
        tensors += 1;
        println!("QUANT_TENSOR name={} dtype={} rel_rmse={:.6e}", qi.name, label(qi.dtype), row.rel);
        match qi.dtype {
            DT_Q4K => q4_max = q4_max.max(row.rel),
            DT_Q6K => q6_max = q6_max.max(row.rel),
            _ => {
                if row.exact {
                    exact += 1;
                }
            }
        }
        if !within(qi.dtype, row.rel) {
            fails += 1;
            println!("QUANT_BAD name={} dtype={} rel_rmse={:.6e}", qi.name, label(qi.dtype), row.rel);
        }
        if let Some(m) = row.mask_rel {
            mask_ok = m <= Q4K_BOUND;
            println!("QUANT_MASK_ROW id={MASK_ID} rel_rmse={m:.6e}");
        }
    }
    println!("QUANT_MAX q4k={q4_max:.6e} q6k={q6_max:.6e}");
    if tensors != EXPECTED_TENSORS {
        fails += 1;
    }
    let ok = fails == 0 && mask_ok;
    let mask_row_ok = if mask_ok { 1 } else { 0 };
    if ok {
        println!(
            "QUANT_OK tensors={tensors} q4k_max={q4_max:.6e} q6k_max={q6_max:.6e} exact_f32={exact} mask_row_ok={mask_row_ok}"
        );
        Ok(())
    } else {
        println!(
            "QUANT_FAIL tensors={tensors} bad={fails} q4k_max={q4_max:.6e} q6k_max={q6_max:.6e} exact_f32={exact} mask_row_ok={mask_row_ok}"
        );
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: dspine_quant_check <q4km.gguf> <bf16.gguf>");
        std::process::exit(2);
    }
    if let Err(e) = run(&args[1], &args[2]) {
        println!("QUANT_FAIL error={e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod quant_check_tests {
    use super::*;
    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rel_rmse_rows() {
        // Q4_K block: d=1.0, dmin=0.5 (f16), sub-blocks j<4: sc=2 mn=1; j>=4: sc=1 mn=2; qs=0x73
        // (lo nibble 3, hi nibble 7). Expected values written from the formula, not from the decoder.
        let mut q4 = vec![0u8; BLOCK_Q4_K_SIZE];
        q4[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q4[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        q4[4..8].fill(2);
        q4[8..12].fill(1);
        q4[12..16].fill(0x21);
        q4[16..].fill(0x73);
        let mut exp4 = [0f32; QK_K];
        for (j, chunk) in exp4.chunks_mut(32).enumerate() {
            let qv = if j % 2 == 0 { 3.0 } else { 7.0 };
            let (sc, mn) = if j < 4 { (2.0, 1.0) } else { (1.0, 2.0) };
            chunk.fill(sc * qv - 0.5 * mn);
        }
        // Q6_K block: ql=0x55, qh=0 -> q6 = 5 - 32 = -27 everywhere, scales 3, d=0.5.
        let mut q6 = vec![0u8; BLOCK_Q6_K_SIZE];
        q6[0..128].fill(0x55);
        q6[192..208].fill(3);
        q6[208..210].copy_from_slice(&0x3800u16.to_le_bytes());
        let exp6 = [-40.5f32; QK_K];

        let mut d4 = [0f64; QK_K];
        dequantize_q4_k(&q4, &mut d4);
        let mut d6 = [0f64; QK_K];
        dequantize_q6_k(&q6, &mut d6);
        let mut unexpected = 0;
        let mut check = |label: &str, got: f64, want_ok: bool, dt: u32| {
            let ok = within(dt, got);
            if ok != want_ok {
                unexpected += 1;
                eprintln!("QUANT_ROW {label} rel_rmse={got:e} within={ok} want {want_ok}");
            }
        };
        // Exact dequantisation: rel_rmse 0, inside both bounds.
        let e4 = rel_rmse(&d4, &exp4);
        let e6 = rel_rmse(&d6, &exp6);
        assert_eq!(e4, 0.0, "q4k decode vs formula");
        assert_eq!(e6, 0.0, "q6k decode vs formula");
        check("q4k exact", e4, true, DT_Q4K);
        check("q6k exact", e6, true, DT_Q6K);
        // Known perturbation of the reference: rel_rmse = the perturbation.
        let p = |v: &[f32], k: f32| v.iter().map(|x| x * k).collect::<Vec<f32>>();
        let r4 = rel_rmse(&d4, &p(&exp4, 1.0 / 1.04));
        let r6 = rel_rmse(&d6, &p(&exp6, 1.0 / 1.04));
        assert!((r4 - 0.04).abs() < 1e-6 && (r6 - 0.04).abs() < 1e-6, "rel_rmse value {r4} {r6}");
        check("q4k 4% inside 10%", r4, true, DT_Q4K);
        check("q6k 4% outside 2.35%", r6, false, DT_Q6K);
        check("q4k 12% outside 10%", rel_rmse(&d4, &p(&exp4, 1.0 / 1.12)), false, DT_Q4K);
        check("q4k 9% inside 10%", rel_rmse(&d4, &p(&exp4, 1.0 / 1.09)), true, DT_Q4K);
        check("q6k 2.2% inside 2.35%", rel_rmse(&d6, &p(&exp6, 1.0 / 1.022)), true, DT_Q6K);
        // BF16 rounding equality: a value below half a bf16 ulp rounds equal, 1% does not.
        check("bf16 equal after rounding", if bf16_bits(1.0000001) == bf16_bits(1.0) { 0.0 } else { 1.0 }, true, DT_BF16);
        check("bf16 1% differs", if bf16_bits(1.01) == bf16_bits(1.0) { 0.0 } else { 1.0 }, false, DT_BF16);
        assert_eq!(bf16_bits(1.0), 0x3F80);
        assert_eq!(bf16_bits(f32::from_bits(0x3F80_8000)), 0x3F80, "tie rounds to even");
        assert_eq!(bf16_bits(f32::from_bits(0x3F81_8000)), 0x3F82, "tie rounds to even (up)");
        eprintln!("QUANT_ROWS rows=9 unexpected={unexpected}");
        assert_eq!(unexpected, 0);
    }
}
