// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP4 / C-QLAYOUT: re-quantize the BF16 DFlash2 drafter GGUF to the loader's Q4_K_M layout.
//!
//! Usage: quantize_dflash2 --in <bf16.gguf> --out <q.gguf>
//!
//! Output lines: `LAYOUT ok tensors=<n> q4k=<a> q6k=<b> f32=<c>`, one
//! `QUANT_TENSOR name=<n> dtype=<Q4_K|Q6_K> rel_rmse=<x>` per quantized tensor,
//! `QUANT_OK tensors=<a+b> q4k_max=<x> q6k_max=<x> exact_f32=<c>` (or `QUANT_FAIL ...`, exit 1),
//! `QUANT-SHA sha256=<hex> out=<path>`. Sidecar `<out>.sha256`: `<sha>  <basename>` then
//! `producer=quantize_dflash2 commit=<git rev-parse HEAD or unknown>`.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};

use laiath_model::gguf::{GgufFile, TensorInfo};
use laiath_model::reference::dequant::{
    dequantize_q4_k, dequantize_q6_k, BLOCK_Q4_K_SIZE, BLOCK_Q6_K_SIZE, QK_K,
};
use laiath_model::reference::quant::{bf16_to_f32, quantize_q4_k, quantize_q6_k};

const DT_F32: u32 = 0;
const DT_Q4K: u32 = 12;
const DT_Q6K: u32 = 14;
const DT_BF16: u32 = 30;

// Borrowed from `dspine_quant_check.rs` (Gaussian rounding prediction x 1.25).
const Q4K_BOUND: f64 = 0.10;
const Q6K_BOUND: f64 = 0.0235;

const EXPECTED_TENSORS: usize = 81;
const EXPECTED_Q4K: usize = 45;
const EXPECTED_Q6K: usize = 4;
const EXPECTED_F32: usize = 32;

/// Rows of weights quantized per step (a multiple of 256) to bound memory.
const CHUNK_ELEMS: usize = QK_K * 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    Q4K,
    Q6K,
    F32,
}

impl Target {
    fn dtype(self) -> u32 {
        match self {
            Target::Q4K => DT_Q4K,
            Target::Q6K => DT_Q6K,
            Target::F32 => DT_F32,
        }
    }
}

/// C-QLAYOUT: target dtype of a tensor from its name and source dtype.
fn qlayout(name: &str, src_dtype: u32) -> Result<Target, String> {
    if src_dtype == DT_F32 {
        return Ok(Target::F32);
    }
    if src_dtype != DT_BF16 {
        return Err(format!("tensor {name}: source dtype {src_dtype} is neither BF16 nor F32"));
    }
    const GLOBAL_Q4K: [&str; 4] =
        ["fc.weight", "selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight"];
    if GLOBAL_Q4K.contains(&name) {
        return Ok(Target::Q4K);
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((idx, suffix)) = rest.split_once('.') {
            if let Ok(n) = idx.parse::<u32>() {
                match suffix {
                    "attn_v.weight" | "ffn_down.weight" => {
                        return Ok(if n == 2 || n == 4 { Target::Q6K } else { Target::Q4K });
                    }
                    "attn_q.weight" | "attn_k.weight" | "attn_output.weight" | "ffn_gate.weight"
                    | "ffn_up.weight" | "attn_conv_proj.weight" | "ffn_conv_proj.weight" => {
                        return Ok(Target::Q4K);
                    }
                    _ => {}
                }
            }
        }
    }
    Err(format!("tensor {name}: unknown BF16 tensor, no C-QLAYOUT rule"))
}

fn label(dt: u32) -> &'static str {
    match dt {
        DT_F32 => "F32",
        DT_Q4K => "Q4_K",
        DT_Q6K => "Q6_K",
        DT_BF16 => "BF16",
        _ => "other",
    }
}

fn tensor_bytes(dtype: u32, n: usize) -> Result<usize, String> {
    match dtype {
        DT_Q4K if n % QK_K == 0 => Ok(n / QK_K * BLOCK_Q4_K_SIZE),
        DT_Q6K if n % QK_K == 0 => Ok(n / QK_K * BLOCK_Q6_K_SIZE),
        DT_Q4K | DT_Q6K => Err(format!("{n} elements not a multiple of {QK_K}")),
        DT_BF16 => Ok(n * 2),
        DT_F32 => Ok(n * 4),
        d => Err(format!("dtype {d} unsupported")),
    }
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

// ---- GGUF v3 KV walk (only to find the end offset of the KV block) ----

fn rd<'a>(buf: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let end = pos.checked_add(n).filter(|e| *e <= buf.len()).ok_or("truncated GGUF header")?;
    let s = &buf[*pos..end];
    *pos = end;
    Ok(s)
}

fn rd_u32(buf: &[u8], pos: &mut usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(rd(buf, pos, 4)?.try_into().unwrap()))
}

fn rd_u64(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    Ok(u64::from_le_bytes(rd(buf, pos, 8)?.try_into().unwrap()))
}

fn skip_value(buf: &[u8], pos: &mut usize, ty: u32) -> Result<(), String> {
    let scalar = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            let len = rd_u64(buf, pos)? as usize;
            rd(buf, pos, len)?;
            return Ok(());
        }
        9 => {
            let et = rd_u32(buf, pos)?;
            let count = rd_u64(buf, pos)?;
            for _ in 0..count {
                skip_value(buf, pos, et)?;
            }
            return Ok(());
        }
        t => return Err(format!("unknown GGUF value type {t}")),
    };
    rd(buf, pos, scalar)?;
    Ok(())
}

/// End offset of the KV section of a GGUF v3 header held in `buf`.
fn kv_end(buf: &[u8]) -> Result<usize, String> {
    let mut pos = 16usize;
    let n_kv = rd_u64(buf, &mut pos)?;
    for _ in 0..n_kv {
        let klen = rd_u64(buf, &mut pos)? as usize;
        rd(buf, &mut pos, klen)?;
        let ty = rd_u32(buf, &mut pos)?;
        skip_value(buf, &mut pos, ty)?;
    }
    Ok(pos)
}

// ---- file helpers ----

fn read_at(file: &mut File, off: u64, len: usize) -> Result<Vec<u8>, String> {
    file.seek(SeekFrom::Start(off)).map_err(|e| format!("seek: {e}"))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf).map_err(|e| format!("read {len} B at {off}: {e}"))?;
    Ok(buf)
}

fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

fn rel_rmse(dec: &[f64], r: &[f32]) -> (f64, f64) {
    let (mut e, mut d) = (0f64, 0f64);
    for (a, b) in dec.iter().zip(r) {
        let b = *b as f64;
        e += (a - b) * (a - b);
        d += b * b;
    }
    (e, d)
}

fn sha256_file(path: &str) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {path}: {e}"))?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    Ok(ctx.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect())
}

fn git_commit() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_padding<W: Write>(w: &mut W, from: u64, to: u64) -> Result<(), String> {
    let pad = vec![0u8; (to - from) as usize];
    w.write_all(&pad).map_err(|e| format!("write pad: {e}"))
}

fn convert(inp: &str, tmp: &str) -> Result<(), String> {
    let src = GgufFile::open(inp).map_err(|e| format!("open {inp}: {e}"))?;
    if src.get_str("general.architecture").map_err(|e| e.to_string())? != "dflash" {
        return Err("general.architecture is not dflash".into());
    }
    if src.shards.len() > 1 {
        return Err("split GGUF input not supported".into());
    }
    let alignment = src.get_u32("general.alignment").unwrap_or(32) as u64;
    let mut sf = File::open(inp).map_err(|e| format!("open {inp}: {e}"))?;
    let head = read_at(&mut sf, 0, src.data_offset as usize)?;
    let kv_end = kv_end(&head)?;

    // Plan: target dtype and aligned offset per tensor (file order).
    let mut plan = Vec::with_capacity(src.tensors.len());
    let mut off = 0u64;
    for t in &src.tensors {
        let tgt = qlayout(&t.name, t.dtype)?;
        let size = tensor_bytes(tgt.dtype(), t.n_elements as usize)? as u64;
        if tgt != Target::F32 && t.dims.first().copied().unwrap_or(0) % QK_K as u64 != 0 {
            return Err(format!("tensor {} ne0 {:?} not a multiple of {QK_K}", t.name, t.dims.first()));
        }
        plan.push((tgt, off, size));
        off = align_up(off + size, alignment);
    }

    // Header: KV block copied, descriptors rewritten.
    let mut header = head[..kv_end].to_vec();
    for (t, (tgt, o, _)) in src.tensors.iter().zip(&plan) {
        write_string(&mut header, &t.name);
        header.extend_from_slice(&t.n_dims.to_le_bytes());
        for d in &t.dims {
            header.extend_from_slice(&(*d as i64).to_le_bytes());
        }
        header.extend_from_slice(&tgt.dtype().to_le_bytes());
        header.extend_from_slice(&o.to_le_bytes());
    }
    let data_start = align_up(header.len() as u64, alignment);

    let mut w = BufWriter::with_capacity(1 << 20, File::create(tmp).map_err(|e| format!("create {tmp}: {e}"))?);
    w.write_all(&header).map_err(|e| format!("write: {e}"))?;
    write_padding(&mut w, header.len() as u64, data_start)?;
    let mut pos = 0u64; // relative to data start
    for (t, (tgt, o, size)) in src.tensors.iter().zip(&plan) {
        if *o > pos {
            write_padding(&mut w, pos, *o)?;
        }
        let n = t.n_elements as usize;
        let base = src.tensor_data_offset(t);
        match tgt {
            Target::F32 => {
                let b = read_at(&mut sf, base, n * 4)?;
                w.write_all(&b).map_err(|e| format!("write: {e}"))?;
            }
            Target::Q4K | Target::Q6K => {
                let mut done = 0usize;
                while done < n {
                    let c = CHUNK_ELEMS.min(n - done);
                    let raw = read_at(&mut sf, base + (done * 2) as u64, c * 2)?;
                    let f = bf16_bytes_to_f32(&raw);
                    let q = if *tgt == Target::Q4K { quantize_q4_k(&f) } else { quantize_q6_k(&f) };
                    w.write_all(&q).map_err(|e| format!("write: {e}"))?;
                    done += c;
                }
            }
        }
        pos = *o + *size;
    }
    w.flush().map_err(|e| format!("flush: {e}"))?;
    Ok(())
}

/// Re-open the output and check layout and quantization error against the source.
fn self_check(inp: &str, outp: &str) -> Result<(), String> {
    let sg = GgufFile::open(inp).map_err(|e| format!("open {inp}: {e}"))?;
    let og = GgufFile::open(outp).map_err(|e| format!("open {outp}: {e}"))?;
    let (mut nq4, mut nq6, mut nf32) = (0usize, 0usize, 0usize);
    if og.tensors.len() != sg.tensors.len() {
        return Err(format!("output has {} tensors, source {}", og.tensors.len(), sg.tensors.len()));
    }
    for (s, o) in sg.tensors.iter().zip(&og.tensors) {
        let want = qlayout(&s.name, s.dtype)?;
        if o.name != s.name || o.dims != s.dims || o.dtype != want.dtype() {
            return Err(format!("tensor {} layout mismatch (dtype {} want {})", o.name, o.dtype, want.dtype()));
        }
        match want {
            Target::Q4K => nq4 += 1,
            Target::Q6K => nq6 += 1,
            Target::F32 => nf32 += 1,
        }
    }
    let n = og.tensors.len();
    if (n, nq4, nq6, nf32) != (EXPECTED_TENSORS, EXPECTED_Q4K, EXPECTED_Q6K, EXPECTED_F32) {
        return Err(format!("counts tensors={n} q4k={nq4} q6k={nq6} f32={nf32} differ from C-QLAYOUT"));
    }
    println!("LAYOUT ok tensors={n} q4k={nq4} q6k={nq6} f32={nf32}");

    let mut sf = File::open(inp).map_err(|e| format!("open {inp}: {e}"))?;
    let mut of = File::open(outp).map_err(|e| format!("open {outp}: {e}"))?;
    let (mut q4_max, mut q6_max, mut exact, mut bad) = (0f64, 0f64, 0usize, 0usize);
    for (s, o) in sg.tensors.iter().zip(&og.tensors) {
        let ne = s.n_elements as usize;
        if o.dtype == DT_F32 {
            let a = read_at(&mut sf, sg.tensor_data_offset(s), ne * 4)?;
            let b = read_at(&mut of, og.tensor_data_offset(o), ne * 4)?;
            if a == b {
                exact += 1;
            } else {
                bad += 1;
                println!("QUANT_BAD name={} dtype=F32 not byte-equal", s.name);
            }
            continue;
        }
        let (rel, ok) = quant_error(&mut sf, &sg, s, &mut of, &og, o)?;
        println!("QUANT_TENSOR name={} dtype={} rel_rmse={:.6e}", s.name, label(o.dtype), rel);
        let bound = if o.dtype == DT_Q4K { Q4K_BOUND } else { Q6K_BOUND };
        if o.dtype == DT_Q4K { q4_max = q4_max.max(rel) } else { q6_max = q6_max.max(rel) }
        if !ok || rel > bound {
            bad += 1;
            println!("QUANT_BAD name={} dtype={} rel_rmse={:.6e}", s.name, label(o.dtype), rel);
        }
    }
    if bad == 0 {
        println!("QUANT_OK tensors={} q4k_max={q4_max:.6e} q6k_max={q6_max:.6e} exact_f32={exact}", nq4 + nq6);
        Ok(())
    } else {
        println!("QUANT_FAIL tensors={} bad={bad} q4k_max={q4_max:.6e} q6k_max={q6_max:.6e} exact_f32={exact}", nq4 + nq6);
        std::process::exit(1);
    }
}

/// rel_rmse of a quantized output tensor vs its BF16 source, streamed in chunks.
fn quant_error(
    sf: &mut File,
    sg: &GgufFile,
    s: &TensorInfo,
    of: &mut File,
    og: &GgufFile,
    o: &TensorInfo,
) -> Result<(f64, bool), String> {
    let bsz = if o.dtype == DT_Q4K { BLOCK_Q4_K_SIZE } else { BLOCK_Q6_K_SIZE };
    let ne = s.n_elements as usize;
    let (sbase, obase) = (sg.tensor_data_offset(s), og.tensor_data_offset(o));
    let (mut e, mut d) = (0f64, 0f64);
    let mut buf = [0f64; QK_K];
    let mut done = 0usize;
    while done < ne {
        let c = CHUNK_ELEMS.min(ne - done);
        let r = bf16_bytes_to_f32(&read_at(sf, sbase + (done * 2) as u64, c * 2)?);
        let q = read_at(of, obase + (done / QK_K * bsz) as u64, c / QK_K * bsz)?;
        let mut dec = Vec::with_capacity(c);
        for blk in q.chunks_exact(bsz) {
            if o.dtype == DT_Q4K {
                dequantize_q4_k(blk, &mut buf);
            } else {
                dequantize_q6_k(blk, &mut buf);
            }
            dec.extend_from_slice(&buf);
        }
        let (de, dd) = rel_rmse(&dec, &r);
        e += de;
        d += dd;
        done += c;
    }
    let rel = if d == 0.0 { if e == 0.0 { 0.0 } else { f64::INFINITY } } else { (e / d).sqrt() };
    Ok((rel, rel.is_finite()))
}

fn run(inp: &str, outp: &str) -> Result<(), String> {
    let tmp = format!("{outp}.tmp");
    convert(inp, &tmp)?;
    std::fs::rename(&tmp, outp).map_err(|e| format!("rename {tmp} -> {outp}: {e}"))?;
    self_check(inp, outp)?;
    let sha = sha256_file(outp)?;
    let base = std::path::Path::new(outp).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let side = format!("{outp}.sha256");
    std::fs::write(&side, format!("{sha}  {base}\nproducer=quantize_dflash2 commit={}\n", git_commit()))
        .map_err(|e| format!("write {side}: {e}"))?;
    println!("QUANT-SHA sha256={sha} out={outp}");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned();
    let (Some(inp), Some(outp)) = (get("--in"), get("--out")) else {
        eprintln!("usage: quantize_dflash2 --in <bf16.gguf> --out <q.gguf>");
        std::process::exit(2);
    };
    if let Err(e) = run(&inp, &outp) {
        println!("QUANT_FAIL error={e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod quantize_tests {
    use super::*;
    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qlayout_table() {
        let mut names: Vec<(String, u32)> = vec![
            ("fc.weight".into(), DT_BF16),
            ("selector_hidden.weight".into(), DT_BF16),
            ("selector_predecessor.weight".into(), DT_BF16),
            ("selector_successor.weight".into(), DT_BF16),
            ("enc.output_norm.weight".into(), DT_F32),
            ("output_norm.weight".into(), DT_F32),
        ];
        for n in 0..5 {
            for s in [
                "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
                "attn_conv_proj", "ffn_conv_proj",
            ] {
                names.push((format!("blk.{n}.{s}.weight"), DT_BF16));
            }
            for s in ["attn_conv_base", "ffn_conv_base", "attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
                names.push((format!("blk.{n}.{s}.weight"), DT_F32));
            }
        }
        assert_eq!(names.len(), 81);
        let (mut q4, mut q6, mut f32c) = (0, 0, 0);
        for (n, dt) in &names {
            match qlayout(n, *dt).unwrap() {
                Target::Q4K => q4 += 1,
                Target::Q6K => q6 += 1,
                Target::F32 => f32c += 1,
            }
        }
        assert_eq!((q4, q6, f32c), (45, 4, 32));
        assert_eq!(qlayout("blk.2.attn_v.weight", DT_BF16), Ok(Target::Q6K));
        assert_eq!(qlayout("blk.3.attn_v.weight", DT_BF16), Ok(Target::Q4K));
        assert_eq!(qlayout("blk.4.ffn_down.weight", DT_BF16), Ok(Target::Q6K));
        assert!(qlayout("blk.0.mystery.weight", DT_BF16).is_err());
        assert!(qlayout("token_embd.weight", DT_BF16).is_err());
    }
}
