// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DPAS (XMX) vs SOA GEMV ACCURACY at Qwen3.8-27B-Q4_K_M's REAL production
//! shapes, on REAL weights and REAL captured DSpark verify-round activations.
//!
//! WHY: the DPAS GGEMV kernels' headers claim "NOT bit-stable with SOA,
//! ~1-2e-2 max_diff" but that number was never measured at THIS model's
//! shapes. DSpark/MTP's "spec decode is lossless at temp=0" claim rests on the
//! verify GEMVs being bit-identical to the AR path; accepting DPAS there means
//! accepting a measured, bounded error instead. This harness produces the
//! measurement.
//!
//! WHAT IS COMPARED
//!   reference : the SOA `_m` kernel — the kernel the verify path actually
//!               calls today, f32 accumulate, f32 output, proven bit-identical
//!               to m sequential seq=1 launches
//!               (`q4k/q5k_multi_m_bitexact.rs`).
//!   candidate : the corresponding DPAS kernel.
//!               * Q6_K: `laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf` — a true
//!                 drop-in for the flat `_m` signature (f32 out).
//!               * Q4_K / Q5_K: `laiath_esimd_dpas_ggemv_q{4,5}_k_chunked_lgrf`
//!                 — MoE chunk/expert-routed and **bf16 OUT**. There is no
//!                 flat `_m` DPAS kernel for these two formats. Driven here
//!                 with E=1, one chunk (0, 0, m), which is exactly the compute
//!                 a hypothetical flat wrapper would do. Because their output
//!                 dtype is bf16 we report TWO errors for them:
//!                   (a) vs SOA-f32  — what wiring them in as-is would cost;
//!                   (b) vs SOA-rounded-to-bf16 — isolates the DPAS COMPUTE
//!                       error from the unavoidable output-dtype error.
//!
//! WEIGHTS: read straight out of the production GGUF and split to SOA in this
//! file (byte layouts copied from `weights.rs::split_q{4,5,6}k_to_soa`). Not
//! synthetic — random quantized nibbles have a large DC component that
//! understates the relative error of a cancelling dot product.
//!
//! ACTIVATIONS: real per-token hidden states captured from a DSpark verify
//! round of this exact model (`laiath_dspark_dump2/verify/
//! hidden_after_layer_NN_tokM.npy`, 64 layers x 8 tokens = 512 vectors of
//! f32[5120]). Each is RMS-normalised to unit RMS (standing in for the
//! RMSNorm that precedes every projection) and cast to bf16 — the same dtype
//! the kernels take. For the ncols=17408 down-projections there is no captured
//! activation of that width, so those two shapes use unit-RMS Gaussian bf16
//! and are labelled SYNTH in the output.
//!
//! METRICS (per shape, per m; f64 internally)
//!   rel_l2      ||dpas-soa||_2 / ||soa||_2  — the single most robust number
//!   max_abs     max |dpas-soa|
//!   max_rel     max |dpas-soa|/|soa| over SIGNIFICANT elements only
//!               (|soa| > 0.25*rms(soa); dividing by near-zero outputs is
//!               meaningless and would report inf)
//!   mean/median of that same per-element relative error
//!   cos         cosine similarity
//!   argmax_flip fraction of rows whose argmax over the output dim changes.
//!               ONLY the lm_head row (Q6_K 248320x5120) is a token decision;
//!               for the intermediate projections argmax is reported for
//!               completeness but the decision-relevant quantity is rel_l2,
//!               which must be compared against the ~1e-4 logit perturbation
//!               already shown to flip near-tied argmaxes on this model.
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test dpas_vs_soa_accuracy_prod -- --nocapture --test-threads=1 --include-ignored

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;
const Q4K_BLK: usize = 144;
const Q5K_BLK: usize = 176;
const Q6K_BLK: usize = 210;

const DEFAULT_GGUF: &str = "Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf";
const DEFAULT_ACTS: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_dspark_dump2/verify");

fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(b: u16) -> f32 { half::bf16::from_bits(b).to_f32() }

// ---------------------------------------------------------------------------
// SOA splits — byte layouts copied verbatim from
// laiath-engine-base/src/model/weights.rs
// ---------------------------------------------------------------------------
fn split_q4k(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = packed.len() / Q4K_BLK;
    let (mut d, mut dm, mut sc, mut qs) = (vec![], vec![], vec![], vec![]);
    for b in 0..n {
        let s = &packed[b * Q4K_BLK..(b + 1) * Q4K_BLK];
        d.extend_from_slice(&s[0..2]);
        dm.extend_from_slice(&s[2..4]);
        sc.extend_from_slice(&s[4..16]);
        qs.extend_from_slice(&s[16..144]);
    }
    (d, dm, sc, qs)
}

fn split_q5k(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = packed.len() / Q5K_BLK;
    let (mut d, mut dm, mut sc, mut qh, mut qs) = (vec![], vec![], vec![], vec![], vec![]);
    for b in 0..n {
        let s = &packed[b * Q5K_BLK..(b + 1) * Q5K_BLK];
        d.extend_from_slice(&s[0..2]);
        dm.extend_from_slice(&s[2..4]);
        sc.extend_from_slice(&s[4..16]);
        qh.extend_from_slice(&s[16..48]);
        qs.extend_from_slice(&s[48..176]);
    }
    (d, dm, sc, qh, qs)
}

fn split_q6k(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = packed.len() / Q6K_BLK;
    let (mut ql, mut qh, mut sc, mut d) = (vec![], vec![], vec![], vec![]);
    for b in 0..n {
        let s = &packed[b * Q6K_BLK..(b + 1) * Q6K_BLK];
        ql.extend_from_slice(&s[0..128]);
        qh.extend_from_slice(&s[128..192]);
        sc.extend_from_slice(&s[192..208]);
        d.extend_from_slice(&s[208..210]);
    }
    (ql, qh, sc, d)
}

// ---------------------------------------------------------------------------
// Real activations: .npy '<f4' (1, 5120), 128-byte header.
// ---------------------------------------------------------------------------
fn load_npy_f32(path: &std::path::Path) -> Option<Vec<f32>> {
    let raw = std::fs::read(path).ok()?;
    if raw.len() < 128 || &raw[0..6] != b"\x93NUMPY" { return None; }
    let hdr = String::from_utf8_lossy(&raw[0..128]);
    if !hdr.contains("'<f4'") { return None; }
    let body = &raw[128..];
    Some(body.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Load up to `want` real hidden vectors of width `ncols`, RMS-normalised to
/// unit RMS and cast to bf16. Returns (rows, is_real).
fn load_acts(dir: &str, ncols: usize, want: usize, seed: u64) -> (Vec<Vec<u16>>, bool) {
    let mut rows: Vec<Vec<u16>> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        let mut paths: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|e| e == "npy").unwrap_or(false))
            .collect();
        paths.sort();
        for p in paths {
            if rows.len() >= want { break; }
            let Some(v) = load_npy_f32(&p) else { continue };
            if v.len() != ncols { continue; }
            let ms: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / v.len() as f64;
            let inv = 1.0 / ms.sqrt().max(1e-12);
            rows.push(v.iter().map(|&x| f32_to_bf16((x as f64 * inv) as f32)).collect());
        }
    }
    if !rows.is_empty() { return (rows, true); }

    // Fallback: unit-RMS Gaussian (sum of 12 uniforms - 6 -> ~N(0,1)).
    let mut s = seed;
    let mut lcg = move || {
        s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        ((s >> 32) as u32 as f64) / (u32::MAX as f64)
    };
    for _ in 0..want {
        let mut r = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            let mut g = -6.0f64;
            for _ in 0..12 { g += lcg(); }
            r.push(f32_to_bf16(g as f32));
        }
        rows.push(r);
    }
    (rows, false)
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------
#[derive(Default)]
struct Acc {
    n_rows: usize,
    sum_err2: f64,
    sum_ref2: f64,
    sum_dot: f64,
    sum_cand2: f64,
    max_abs: f64,
    max_rel: f64,
    rels: Vec<f32>,
    argmax_flips: usize,
}

impl Acc {
    fn add_row(&mut self, r: &[f32], c: &[f32]) {
        self.n_rows += 1;
        let rms = (r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / r.len() as f64).sqrt();
        let thresh = 0.25 * rms;
        let (mut bi_r, mut bv_r) = (0usize, f32::NEG_INFINITY);
        let (mut bi_c, mut bv_c) = (0usize, f32::NEG_INFINITY);
        for i in 0..r.len() {
            let (a, b) = (r[i] as f64, c[i] as f64);
            let e = (b - a).abs();
            self.sum_err2 += e * e;
            self.sum_ref2 += a * a;
            self.sum_cand2 += b * b;
            self.sum_dot += a * b;
            if e > self.max_abs { self.max_abs = e; }
            if a.abs() > thresh {
                let rel = e / a.abs();
                if rel > self.max_rel { self.max_rel = rel; }
                // Reservoir-free subsample: keep every element up to a cap.
                if self.rels.len() < 4_000_000 { self.rels.push(rel as f32); }
            }
            if r[i] > bv_r { bv_r = r[i]; bi_r = i; }
            if c[i] > bv_c { bv_c = c[i]; bi_c = i; }
        }
        if bi_r != bi_c { self.argmax_flips += 1; }
    }

    fn report(&mut self, label: &str) {
        let rel_l2 = (self.sum_err2 / self.sum_ref2.max(1e-300)).sqrt();
        let cos = self.sum_dot / (self.sum_ref2.sqrt() * self.sum_cand2.sqrt()).max(1e-300);
        self.rels.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = self.rels.len();
        let mean = if n > 0 { self.rels.iter().map(|&x| x as f64).sum::<f64>() / n as f64 } else { 0.0 };
        let median = if n > 0 { self.rels[n / 2] as f64 } else { 0.0 };
        let p99 = if n > 0 { self.rels[(n as f64 * 0.99) as usize % n] as f64 } else { 0.0 };
        println!(
            "    {label:<26} rel_l2={rel_l2:.3e} max_abs={:.3e} max_rel={:.3e} \
             mean_rel={mean:.3e} med_rel={median:.3e} p99_rel={p99:.3e} \
             1-cos={:.2e} argmax_flips={}/{} ({:.1}%)",
            self.max_abs, self.max_rel, 1.0 - cos,
            self.argmax_flips, self.n_rows,
            100.0 * self.argmax_flips as f64 / self.n_rows.max(1) as f64
        );
    }
}

fn read_tensor(path: &str, off: u64, len: usize) -> Vec<u8> {
    let mut f = std::fs::File::open(path).expect("open gguf");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut v = vec![0u8; len];
    f.read_exact(&mut v).expect("read tensor");
    v
}

fn time_us(gpu: &GpuDevice, iters: usize, mut f: impl FnMut()) -> f64 {
    f(); gpu.sync();                       // JIT / warm-up launch discarded
    let t0 = std::time::Instant::now();
    for _ in 0..iters { f(); gpu.sync(); }
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

const M_LIST: [usize; 5] = [2, 3, 4, 6, 8];

#[test]
#[ignore = "needs the production GGUF + captured activations; run explicitly"]
fn dpas_vs_soa_accuracy_prod_shapes() {
    let gguf_path = std::env::var("LAIATH_TEST_QWEN38_GGUF")
        .unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF));
    if !std::path::Path::new(&gguf_path).exists() {
        eprintln!("SKIP: GGUF not found at {gguf_path}");
        return;
    }
    let acts_dir = std::env::var("LAIATH_TEST_ACT_DUMP")
        .unwrap_or_else(|_| DEFAULT_ACTS.to_string());
    let n_draws: usize = std::env::var("LAIATH_DPAS_DRAWS")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(512);

    let gguf = laiath_model::gguf::GgufFile::open(&gguf_path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    println!("device: {}", gpu.device_name());

    // --- shape census: every distinct (dtype, nrows, ncols) in the model ----
    {
        use std::collections::BTreeMap;
        let mut census: BTreeMap<(u32, u64, u64), (usize, String)> = BTreeMap::new();
        for t in &gguf.tensors {
            if t.dims.len() != 2 { continue; }
            let e = census.entry((t.dtype, t.dims[1], t.dims[0]))
                .or_insert((0, t.name.clone()));
            e.0 += 1;
        }
        println!("\n=== GGUF 2-D tensor census (dtype, nrows=dims[1], ncols=dims[0]) ===");
        for ((dt, nr, nc), (cnt, ex)) in &census {
            println!("  dtype={dt:<3} nrows={nr:<7} ncols={nc:<6} count={cnt:<4} e.g. {ex}");
        }
        println!();
    }

    // Pick one representative tensor per (dtype, nrows, ncols) that DPAS could
    // serve: nrows % 8 == 0 and ncols % 256 == 0.
    let mut targets: Vec<(u32, usize, usize, String, u64, usize)> = Vec::new();
    {
        use std::collections::BTreeSet;
        let mut seen: BTreeSet<(u32, u64, u64)> = BTreeSet::new();
        for t in &gguf.tensors {
            if t.dims.len() != 2 { continue; }
            if !matches!(t.dtype, 12 | 13 | 14) { continue; }
            let (nrows, ncols) = (t.dims[1] as usize, t.dims[0] as usize);
            if nrows % 8 != 0 || ncols % QK_K != 0 { continue; }
            if !seen.insert((t.dtype, t.dims[1], t.dims[0])) { continue; }
            let blk = match t.dtype { 12 => Q4K_BLK, 13 => Q5K_BLK, _ => Q6K_BLK };
            let bytes = nrows * (ncols / QK_K) * blk;
            targets.push((t.dtype, nrows, ncols, t.name.clone(),
                          gguf.tensor_data_offset(t), bytes));
        }
    }
    // Biggest-first is worst for host RAM; go smallest-first and cap total.
    targets.sort_by_key(|t| t.5);
    let max_bytes: usize = std::env::var("LAIATH_DPAS_MAX_TENSOR_MIB")
        .ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1400) * 1024 * 1024;

    for (dtype, nrows, ncols, name, off, bytes) in targets {
        if bytes > max_bytes {
            println!("SKIP {name} ({} MiB > cap)", bytes / (1024 * 1024));
            continue;
        }
        let fmt = match dtype { 12 => "Q4_K", 13 => "Q5_K", _ => "Q6_K" };
        let (acts, real) = load_acts(&acts_dir, ncols, n_draws, 0xAC70 + ncols as u64);
        let draws = acts.len();
        println!("== {fmt} {name}  nrows={nrows} ncols={ncols}  \
                  weights={} MiB  acts={draws} ({})",
                 bytes / (1024 * 1024), if real { "REAL captured" } else { "SYNTH unit-RMS" });

        let packed = read_tensor(&gguf_path, off, bytes);

        // Upload SOA planes + run both legs.
        macro_rules! up {
            ($v:expr) => {{ let b = gpu.alloc::<u8>($v.len()).unwrap();
                            b.copy_from_host(&$v).unwrap(); b }};
        }

        let d_out_f32 = gpu.alloc::<f32>(8 * nrows).unwrap();
        let d_out_dpas_f32 = gpu.alloc::<f32>(8 * nrows).unwrap();
        let d_out_dpas_bf16 = gpu.alloc::<u16>(8 * nrows).unwrap();
        let d_in = gpu.alloc::<u16>(8 * ncols).unwrap();
        let d_chunks = gpu.alloc::<i32>(3).unwrap();

        // Format-specific buffers.
        let q4 = if dtype == 12 { Some(split_q4k(&packed)) } else { None };
        let q5 = if dtype == 13 { Some(split_q5k(&packed)) } else { None };
        let q6 = if dtype == 14 { Some(split_q6k(&packed)) } else { None };
        let b4 = q4.as_ref().map(|(a, b, c, d)| (up!(a), up!(b), up!(c), up!(d)));
        let b5 = q5.as_ref().map(|(a, b, c, d, e)| (up!(a), up!(b), up!(c), up!(d), up!(e)));
        let b6 = q6.as_ref().map(|(a, b, c, d)| (up!(a), up!(b), up!(c), up!(d)));
        drop(packed);

        for &m in M_LIST.iter() {
            if draws < m { continue; }
            let chunk_rows = draws / m;
            let mut acc_a = Acc::default();   // DPAS vs SOA-f32
            let mut acc_b = Acc::default();   // DPAS vs SOA-rounded-to-bf16
            let mut dpas_rc_bad = false;

            for ci in 0..chunk_rows {
                let mut flat: Vec<u16> = Vec::with_capacity(m * ncols);
                for j in 0..m { flat.extend_from_slice(&acts[ci * m + j]); }
                d_in.copy_from_host(&flat).unwrap();

                // ---- reference: SOA _m -------------------------------------
                let rc = unsafe { match dtype {
                    12 => { let b = b4.as_ref().unwrap();
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                            b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(),
                            d_in.as_ptr(), d_out_f32.as_mut_ptr(), nrows as i32, ncols as i32, m as i32) }
                    13 => { let b = b5.as_ref().unwrap();
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                            b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(), b.4.as_ptr(),
                            d_in.as_ptr(), d_out_f32.as_mut_ptr(), nrows as i32, ncols as i32, m as i32) }
                    _  => { let b = b6.as_ref().unwrap();
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                            b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(),
                            d_in.as_ptr(), d_out_f32.as_mut_ptr(), nrows as i32, ncols as i32, m as i32) }
                } };
                assert_eq!(rc, 0, "SOA rc {fmt} m={m}");
                let mut soa = vec![0f32; m * nrows];
                d_out_f32.copy_to_host(&mut soa).unwrap();

                // ---- candidate: DPAS ---------------------------------------
                let mut dpas = vec![0f32; m * nrows];
                if dtype == 14 {
                    let b = b6.as_ref().unwrap();
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
                            b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(),
                            d_in.as_ptr(), d_out_dpas_f32.as_mut_ptr(),
                            nrows as i32, ncols as i32, m as i32) };
                    if rc != 0 { dpas_rc_bad = true; break; }
                    d_out_dpas_f32.copy_to_host(&mut dpas).unwrap();
                } else {
                    let ch = vec![0i32, 0, m as i32];
                    d_chunks.copy_from_host(&ch).unwrap();
                    let rc = unsafe { match dtype {
                        12 => { let b = b4.as_ref().unwrap();
                            laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
                                d_chunks.as_ptr(), 1,
                                b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(),
                                d_in.as_ptr(), d_out_dpas_bf16.as_mut_ptr(),
                                nrows as i32, ncols as i32) }
                        _  => { let b = b5.as_ref().unwrap();
                            laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
                                d_chunks.as_ptr(), 1,
                                b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(), b.4.as_ptr(),
                                d_in.as_ptr(), d_out_dpas_bf16.as_mut_ptr(),
                                nrows as i32, ncols as i32) }
                    } };
                    if rc != 0 { dpas_rc_bad = true; break; }
                    let mut raw = vec![0u16; m * nrows];
                    d_out_dpas_bf16.copy_to_host(&mut raw).unwrap();
                    for (o, &b) in dpas.iter_mut().zip(raw.iter()) { *o = bf16_to_f32(b); }
                }

                for j in 0..m {
                    let r = &soa[j * nrows..(j + 1) * nrows];
                    let c = &dpas[j * nrows..(j + 1) * nrows];
                    acc_a.add_row(r, c);
                    if dtype != 14 {
                        let rb: Vec<f32> = r.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
                        acc_b.add_row(&rb, c);
                    }
                }
                if ci >= 63 { break; }   // 64 chunks is plenty; keeps runtime sane
            }
            if dpas_rc_bad {
                println!("  m={m:<2} DPAS returned nonzero rc — kernel refused this shape");
                continue;
            }

            // ---- device time -------------------------------------------------
            let iters = 5;
            let soa_us = time_us(&gpu, iters, || { unsafe { match dtype {
                12 => { let b = b4.as_ref().unwrap();
                    laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                        b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(),
                        d_in.as_ptr(), d_out_f32.as_mut_ptr(), nrows as i32, ncols as i32, m as i32); }
                13 => { let b = b5.as_ref().unwrap();
                    laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                        b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(), b.4.as_ptr(),
                        d_in.as_ptr(), d_out_f32.as_mut_ptr(), nrows as i32, ncols as i32, m as i32); }
                _  => { let b = b6.as_ref().unwrap();
                    laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                        b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(),
                        d_in.as_ptr(), d_out_f32.as_mut_ptr(), nrows as i32, ncols as i32, m as i32); }
            } } });
            let dpas_us = time_us(&gpu, iters, || { unsafe { match dtype {
                14 => { let b = b6.as_ref().unwrap();
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
                        b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(),
                        d_in.as_ptr(), d_out_dpas_f32.as_mut_ptr(),
                        nrows as i32, ncols as i32, m as i32); }
                12 => { let b = b4.as_ref().unwrap();
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
                        d_chunks.as_ptr(), 1,
                        b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(),
                        d_in.as_ptr(), d_out_dpas_bf16.as_mut_ptr(), nrows as i32, ncols as i32); }
                _  => { let b = b5.as_ref().unwrap();
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
                        d_chunks.as_ptr(), 1,
                        b.0.as_ptr(), b.1.as_ptr(), b.2.as_ptr(), b.3.as_ptr(), b.4.as_ptr(),
                        d_in.as_ptr(), d_out_dpas_bf16.as_mut_ptr(), nrows as i32, ncols as i32); }
            } } });

            println!("  m={m:<2} SOA {soa_us:>8.0} us   DPAS {dpas_us:>8.0} us   \
                      ({:+.0}%)", 100.0 * (dpas_us - soa_us) / soa_us);
            acc_a.report("DPAS vs SOA-f32");
            if dtype != 14 { acc_b.report("DPAS vs SOA-bf16(out-dtype)"); }
        }
        println!();
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
