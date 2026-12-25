// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-R5-G6 ULT (S1 perf r5, MiniCPM5-2B decode): Q6_K SoA m=1 ksplit gate for down 2048x6144 (KS4). lm_head vocab x 2048 (KS1)
//! was measured against the same bound, FAILED it (err_new 3.363e-4 > max(2 x err_fb 1.593e-4, 3e-5)) and stays on the fallback;
//! its test asserts the entry is still bit-equal to the fallback.
//! WP-R6-LM (S1 perf r6): lm_head (exact 130560 x 2048, <8,1>) is re-gated on REAL data instead: the real GGUF Q6K lm_head
//! weights x the captured real final-norm hiddens (`q6k_r6_lm_real_*` below: FALLBACK_ID_AGREE, ORACLE err_gap < 0.1 x B_gap,
//! ORACLE_TF max_abs_dlogit <= B_abs = 0.5 x B_gap). The seeded-input lm_head test below keeps the fallback bytes (E0 fixture) as
//! the comparator: selection + finite + printed ratio, no relative-metric acceptance.
//!
//! Entry under test: `laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex` (`esimd_dequant_matvec.cpp`, `q6k_soa_m1_fast_try`); flags 0 is
//! the role-free `laiath_esimd_dequant_matvec_q6_k_soa_aosparity`. The <8,1> lm_head config is keyed on the caller flag
//! `Q6K_M1_FLAG_LM_HEAD` (passed only by the llama-arch lm_head) at ncols 2048, never on the vocab size: the lm_head tests
//! pass the flag, and an unflagged 130560x2048 call must stay bit-equal to the fallback.
//! REORDER numerics (not bit-equal to the aosparity fallback): the bound comes from the MEASURED fallback error against a
//! CPU oracle, never from a bench `scaled` column (RT-64, RT-77):
//!   ROWS   shape=<> max_rel=<> max_abs_over_scale=<>   new vs fallback, |d| / (|ref| + 1e-3 * rms(ref))
//!   ORACLE shape=<> err_new=<> err_fb=<>               each vs a CPU oracle (f32 dequant, f64 accumulate), same metric
//! Pass (gated shapes): err_new <= max(2 * err_fb, 3e-5), all outputs finite, the gated output differs from the fallback bits (selection).
//! Fallback reference: the E0 fixtures (`tests/fixtures/r5_base/q6k_*.f32`, captured at the base commit) for the two E0
//! shapes; for the tail / non-vocab shapes the fallback is forced live by passing an input pointer that is not 16 B aligned
//! (the gate's alignment check declines it, the aosparity kernel runs).
//! The `_aosparity_m` mirror is NOT gated (RT-42): it returns -2 for the new shapes; callers loop the m1 entry.
//!
//! Run: cargo test --release --offline -p laiath-kernels --features sycl --test gpu_q6k_decode_shapes_r5_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

#[path = "fixtures/r5_base_reader.rs"]
mod r5_base;

use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;
const ERR_FLOOR: f64 = 3e-5;
/// The llama-arch lm_head caller flag (the only caller that may take the <8,1> lm_head config).
const LM: i32 = dequant::Q6K_M1_FLAG_LM_HEAD;

/// Run the product entry. `misalign`: the f32 input starts one float into its buffer (4 B aligned, not 16 B), which makes the
/// gate decline and the aosparity fallback kernel run.
/// `flags`: caller-role word of the `_ex` entry (0 = role-free; LM = the llama-arch lm_head).
fn run_entry(gpu: &GpuDevice, inp: &r5_base::Q6kInputs, misalign: bool, flags: i32) -> (i32, Vec<f32>) {
    let plane = inp.d.len();
    let up8 = |h: &[u8]| { let d = gpu.alloc::<u8>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let (d_ql, d_qh, d_sc) = (up8(&inp.ql), up8(&inp.qh), up8(&inp.sc));
    let d_d = gpu.alloc::<u16>(plane).unwrap();
    d_d.copy_from_host(&inp.d).unwrap();
    let mut host_in = Vec::with_capacity(inp.ncols + 1);
    host_in.push(0.0f32);
    host_in.extend_from_slice(&inp.input);
    let d_in = gpu.alloc::<f32>(inp.ncols + 1).unwrap();
    d_in.copy_from_host(&host_in).unwrap();
    let in_ptr = unsafe { d_in.as_ptr().add(if misalign { 1 } else { 0 }) };
    // The aligned arm needs a 16 B aligned pointer: skip the pad float by using a fresh, exactly sized buffer.
    let d_in_al = gpu.alloc::<f32>(inp.ncols).unwrap();
    d_in_al.copy_from_host(&inp.input).unwrap();
    let in_ptr = if misalign { in_ptr } else { d_in_al.as_ptr() };
    let d_out = gpu.alloc::<f32>(inp.nrows).unwrap();
    d_out.copy_from_host(&vec![0f32; inp.nrows]).unwrap();
    let rc = unsafe {
        dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(
            d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr() as *const u8,
            in_ptr, d_out.as_mut_ptr(), inp.nrows as i32, inp.ncols as i32, flags,
        )
    };
    gpu.sync();
    let mut out = vec![0f32; inp.nrows];
    d_out.copy_to_host(&mut out).unwrap();
    (rc, out)
}

/// CPU oracle: Q6K dequant in f32 (the kernel's `(q - 32) * (scale * d)` factorisation), f64 accumulation over the row.
fn oracle(inp: &r5_base::Q6kInputs) -> Vec<f32> {
    let bpr = inp.ncols / QK_K;
    (0..inp.nrows).map(|row| {
        let mut sum = 0f64;
        for b in 0..bpr {
            let blk = row * bpr + b;
            let d = half::f16::from_bits(inp.d[blk]).to_f32();
            let (ql, qh, sc) = (&inp.ql[blk * 128..blk * 128 + 128], &inp.qh[blk * 64..blk * 64 + 64], &inp.sc[blk * 16..blk * 16 + 16]);
            for chunk in 0..2usize {
                for l in 0..32usize {
                    let (qll, qlh, qhc) = (ql[chunk * 64 + l] as u32, ql[chunk * 64 + 32 + l] as u32, qh[chunk * 32 + l] as u32);
                    let q = [
                        ((qll & 0x0F) | ((qhc & 0x03) << 4)) as i32 - 32,
                        ((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) as i32 - 32,
                        ((qll >> 4) | (((qhc >> 4) & 0x03) << 4)) as i32 - 32,
                        ((qlh >> 4) | ((qhc >> 6) << 4)) as i32 - 32,
                    ];
                    let hh = if l < 16 { 0 } else { 1 };
                    for (j, qv) in q.iter().enumerate() {
                        let s = d * (sc[chunk * 8 + 2 * j + hh] as i8) as f32;
                        let w = *qv as f32 * s;
                        sum += w as f64 * inp.input[b * QK_K + chunk * 128 + j * 32 + l] as f64;
                    }
                }
            }
        }
        sum as f32
    }).collect()
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}

/// max over rows of |got - ref| / (|ref| + 1e-3 * rms(ref)), rms over the whole output vector.
fn err(got: &[f32], refv: &[f32]) -> f64 {
    assert_eq!(got.len(), refv.len());
    let r = rms(refv);
    got.iter().zip(refv).map(|(g, x)| (*g as f64 - *x as f64).abs() / (x.abs() as f64 + 1e-3 * r)).fold(0.0, f64::max)
}

fn finite(v: &[f32]) -> bool { v.iter().all(|x| x.is_finite()) }

/// Prints ROWS / ORACLE lines and asserts the bound. `fb` = fallback output on the same inputs.
fn judge(shape: &str, new: &[f32], fb: &[f32], orc: &[f32]) {
    assert!(finite(new) && finite(fb), "{shape}: NaN/Inf in output");
    let max_abs = new.iter().zip(fb).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max);
    println!("ROWS shape={shape} max_rel={:.3e} max_abs_over_scale={:.3e}", err(new, fb), max_abs / rms(fb));
    let (en, ef) = (err(new, orc), err(fb, orc));
    let bound = (2.0 * ef).max(ERR_FLOOR);
    println!("ORACLE shape={shape} err_new={en:.3e} err_fb={ef:.3e} bound={bound:.3e}");
    assert!(en <= bound, "{shape}: err_new {en:e} > max(2*err_fb {ef:e}, {ERR_FLOOR:e})");
}

fn bitdiff(a: &[f32], b: &[f32]) -> usize { r5_base::n_bitdiff(a, b) }

/// `informational`: gated shape whose acceptance bound lives in the real-data tests (lm_head); only selection + finiteness are asserted.
/// `flags`: the caller-role word for the gated call (`LM` for the lm_head). With `flags != 0` the same shape is also run unflagged
/// and must be bit-equal to the fallback fixture (the config is keyed on the caller role, not on the shape).
fn fixture_case(nr: usize, nc: usize, gated: bool, informational: bool, flags: i32) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let inp = r5_base::q6k_inputs(nr, nc);
    let fb_fix = r5_base::read_f32(&format!("q6k_{nr}x{nc}.f32"))
        .unwrap_or_else(|| panic!("E0 fixture q6k_{nr}x{nc}.f32 missing"));
    let (rc, new) = run_entry(&gpu, &inp, false, flags);
    assert_eq!(rc, 0);
    let (rcf, fb_live) = run_entry(&gpu, &inp, true, flags);
    assert_eq!(rcf, 0);
    if flags != 0 {
        let (rcu, unflagged) = run_entry(&gpu, &inp, false, 0);
        assert_eq!(rcu, 0);
        let nu = bitdiff(&unflagged, &fb_fix);
        println!("UNFLAGGED shape={nr}x{nc} bitdiff_vs_fallback={nu} (must be 0: no caller flag, no lm_head config)");
        assert_eq!(nu, 0, "{nr}x{nc}: an unflagged call took a non-fallback config");
    }
    // The live forced fallback must reproduce the E0 fixture bit for bit (it is the oracle baseline).
    let fix_diff = bitdiff(&fb_live, &fb_fix);
    println!("FIXTURE_EQ q6k_{nr}x{nc}_forced_fallback n_bitdiff={fix_diff}");
    assert_eq!(fix_diff, 0, "forced fallback != E0 fixture");
    let orc = oracle(&inp);
    let shape = format!("{nr}x{nc}");
    let nd = bitdiff(&new, &fb_fix);
    println!("SELECTION shape={shape} bitdiff_vs_fallback={nd}/{} (nonzero = ksplit engaged), expect_gated={gated}", new.len());
    if gated && informational {
        assert!(finite(&new) && finite(&fb_fix), "{shape}: NaN/Inf in output");
        let (en, ef) = (err(&new, &orc), err(&fb_fix, &orc));
        println!("ORACLE shape={shape} err_new={en:.3e} err_fb={ef:.3e} ratio={:.2} (seeded input, informational; the bound is the real-hidden ORACLE/ORACLE_TF)", en / ef.max(1e-30));
        assert!(nd > 0, "{shape}: output equals the fallback bits, the gate did not engage");
    } else if gated {
        judge(&shape, &new, &fb_fix, &orc);
        assert!(nd > 0, "{shape}: output equals the fallback bits, the gate did not engage");
    } else {
        // Not gated (lm_head failed its oracle bound in U2): the product entry must still be the fallback, bit for bit.
        let (en, ef) = (err(&new, &orc), err(&fb_fix, &orc));
        println!("ORACLE shape={shape} err_new={en:.3e} err_fb={ef:.3e} (ungated: new == fallback)");
        assert_eq!(nd, 0, "{shape}: unexpectedly gated");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_g6_down_2048x6144_ksplit_vs_fallback_oracle() { fixture_case(2048, 6144, true, false, 0); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_r6_lm_head_130560x2048_ksplit_vs_fallback_fixture() { fixture_case(130560, 2048, true, true, LM); }

// Tails and non-vocab nrows (RT-52 / FIX-R6-LM-1, PR 294 review: the <8,1> lm_head config is taken only with the lm_head caller flag;
// without it every shape except the three G6/round-7 shapes stays on the fallback, INCLUDING 130560x2048). Fallback forced live via
// a misaligned input.
//   unflagged, stay on fallback: down nrows % 4 != 0, ncols-2048 nrows 4099 / 300 / 17 / 1, 65535, 65536, 65537, 130560 (the
//   MiniCPM5 vocab: another model's 130560x2048 Q6_K matrix must not take the lm_head config), 130561, 248320
//   flagged, ncols 2048 tail rows (4099, 130561): take <8,1>, tail rows written; flagged at ncols 6144 (2053): the flag does not
//   apply (BPR 24 is not the <8,1> template), stays on the fallback
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_g6_tail_and_non_vocab_rows_stay_on_fallback() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    for &(nr, nc, flags, gated) in &[(2053usize, 6144usize, 0i32, false), (4099, 2048, 0, false), (300, 2048, 0, false), (17, 2048, 0, false),
                              (1, 2048, 0, false), (65535, 2048, 0, false), (65536, 2048, 0, false), (65537, 2048, 0, false),
                              (130560, 2048, 0, false), (130561, 2048, 0, false), (248320, 2048, 0, false),
                              (4099, 2048, LM, true), (130561, 2048, LM, true), (2053, 6144, LM, false)] {
        let inp = r5_base::q6k_inputs(nr, nc);
        let (rc, new) = run_entry(&gpu, &inp, false, flags);
        assert_eq!(rc, 0);
        let (rcf, fb) = run_entry(&gpu, &inp, true, flags);
        assert_eq!(rcf, 0);
        let orc = oracle(&inp);
        let nd = bitdiff(&new, &fb);
        println!("TAIL shape={nr}x{nc} flags={flags} gated={gated} bitdiff_vs_forced_fallback={nd} err_new={:.3e} err_fb={:.3e}", err(&new, &orc), err(&fb, &orc));
        assert!(finite(&new), "{nr}x{nc}: NaN/Inf");
        if gated {
            assert!(nd > 0, "{nr}x{nc}: lm_head-class shape did not engage the <8,1> gate");
            assert!(*new.last().unwrap() != 0.0 && new.iter().rev().take(16).all(|v| *v != 0.0), "{nr}x{nc}: tail rows not written");
        } else {
            assert_eq!(nd, 0, "{nr}x{nc} flags={flags}: only down 2048x6144 and the flagged lm_head at ncols 2048 are gated (R=4 divides 2048, so KS4 has no tail rows)");
            // rows beyond the last full workgroup must be written (not left at the zero init)
            assert!(new[nr - 1] != 0.0, "{nr}x{nc}: tail row not written");
        }
    }
}

// RT-42: the m-row mirror is NOT gated. It returns -2 at the new shapes (callers loop the m1 entry, m = 1..5) and keeps serving
// the old ksplit shapes. m1-loop results are repeatable to the bit.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_g6_mirror_ungated_returns_minus2_and_m1_loop_bit_equal() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    for &(nr, nc, flags) in &[(2048usize, 6144usize, 0i32), (130560, 2048, LM)] {
        let inp = r5_base::q6k_inputs(nr, nc);
        let plane = inp.d.len();
        let up8 = |h: &[u8]| { let d = gpu.alloc::<u8>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
        let (d_ql, d_qh, d_sc) = (up8(&inp.ql), up8(&inp.qh), up8(&inp.sc));
        let d_d = gpu.alloc::<u16>(plane).unwrap();
        d_d.copy_from_host(&inp.d).unwrap();
        for m in 1..=5usize {
            let xs: Vec<f32> = (0..m).flat_map(|t| inp.input.iter().map(move |v| v * (1.0 + 0.125 * t as f32))).collect();
            let d_x = gpu.alloc::<f32>(m * nc).unwrap();
            d_x.copy_from_host(&xs).unwrap();
            let d_o = gpu.alloc::<f32>(m * nr).unwrap();
            d_o.copy_from_host(&vec![0f32; m * nr]).unwrap();
            let rc = unsafe { dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(
                d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr() as *const u8,
                d_x.as_ptr(), d_o.as_mut_ptr(), nr as i32, nc as i32, m as i32) };
            gpu.sync();
            assert_eq!(rc, -2, "mirror must decline {nr}x{nc} m={m} (rc {rc})");
        }
        // m1-entry loop over 5 distinct inputs, twice: bit-equal.
        let mut runs: Vec<Vec<f32>> = Vec::new();
        for _ in 0..2 {
            let mut all = Vec::new();
            for t in 0..5usize {
                let i2 = r5_base::Q6kInputs { nrows: nr, ncols: nc, ql: inp.ql.clone(), qh: inp.qh.clone(), sc: inp.sc.clone(), d: inp.d.clone(),
                    input: inp.input.iter().map(|v| v * (1.0 + 0.125 * t as f32)).collect() };
                let (rc, o) = run_entry(&gpu, &i2, false, flags);
                assert_eq!(rc, 0);
                all.extend(o);
            }
            runs.push(all);
        }
        let nd = bitdiff(&runs[0], &runs[1]);
        println!("MIRROR shape={nr}x{nc} rc=-2 for m=1..5; M1_LOOP_EQ flags={flags} n_bitdiff={nd}");
        assert_eq!(nd, 0);
    }
    // control: the old ksplit shape (256, 2048) is still served by the mirror.
    let (nr, nc) = (256usize, 2048usize);
    let inp = r5_base::q6k_inputs(nr, nc);
    let plane = inp.d.len();
    let up8 = |h: &[u8]| { let d = gpu.alloc::<u8>(h.len()).unwrap(); d.copy_from_host(h).unwrap(); d };
    let (d_ql, d_qh, d_sc) = (up8(&inp.ql), up8(&inp.qh), up8(&inp.sc));
    let d_d = gpu.alloc::<u16>(plane).unwrap();
    d_d.copy_from_host(&inp.d).unwrap();
    let d_x = gpu.alloc::<f32>(2 * nc).unwrap();
    d_x.copy_from_host(&[inp.input.clone(), inp.input.clone()].concat()).unwrap();
    let d_o = gpu.alloc::<f32>(2 * nr).unwrap();
    d_o.copy_from_host(&vec![0f32; 2 * nr]).unwrap();
    let rc = unsafe { dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(
        d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr() as *const u8,
        d_x.as_ptr(), d_o.as_mut_ptr(), nr as i32, nc as i32, 2) };
    gpu.sync();
    println!("MIRROR_CONTROL shape=256x2048 m=2 rc={rc}");
    assert_eq!(rc, 0);
    // RT-72: repo models whose Q6_K tensors take the exact-shape (2048,6144) gate: MiniCPM5-2B (golden covered) and the
    // Qwen3.6-35B-A3B DFlash2 draft (hidden 2048, intermediate 6144, weights_dflash.rs:564-609; not golden covered).
    println!("CROSS_MODEL q6k_gate=2048x6144 models=MiniCPM5-2B(golden),Qwen3.6-35B-A3B-DFlash2-draft(no-golden) outside_golden=true");
    // PR 294 review: the lm_head config is keyed on the llama-arch lm_head caller flag (MiniCPM5-2B, golden covered); every unflagged
    // call (any other model or tensor, any vocab incl. 130560 and 248320 x 2048) stays on the fallback.
    println!("CROSS_MODEL q6k_lm_gate=caller_flag(llama lm_head) models=MiniCPM5-2B(golden) unflagged=fallback");
}

// ================================================================================================================
// WP-R6-LM: lm_head re-gate on REAL data (real GGUF Q6K weights x captured real final-norm hiddens).
//
// Env contract (R6_REAL_HIDDEN_DIR unset: each test prints `R6_REAL_SKIP` and returns; the runner asserts the log has no SKIP line):
//   R6_REAL_HIDDEN_DIR  dir of hidden_step0..N-1.f32 (2048 f32 each) + MANIFEST.sha256 (`git_sha <sha>`, `ids_file <name> sha256 <hex>`)
//   R6_BASE_IDS         the base ids json (r6-base-ids.json: tokens[i] = {tok, lp, margin, ...}); its sha256 must equal the manifest's
//   R6_LM_GGUF          the model GGUF (output.weight, else token_embd.weight, must be Q6_K 130560 x 2048)
//   R6_EXPECT_GIT_SHA   optional: prefix the manifest git_sha must have (fails loudly otherwise; RT-100)
// Lines: MANIFEST_OK, B_GAP, FALLBACK_ID_AGREE, ORACLE (per step), ORACLE_GAP, ORACLE_TF. Bounds (plan-r6-decode.md Golden rule, RT-80/98/103):
//   B_gap = min top-2 margin over the captured steps (from the ids file), err_gap < 0.1 x B_gap at every ORACLE step,
//   ORACLE_TF: top-1 agreement N/N and max_abs_dlogit <= B_abs = 0.5 x B_gap. No relaxation after seeing the number.
// ================================================================================================================

#[path = "fixtures/r6_base/r6_reader.rs"]
mod r6;

struct IdStep { tok: String, lp: f64, margin: f64 }

fn json_string(b: &[u8], mut i: usize) -> (String, usize) {
    assert_eq!(b[i], b'"');
    i += 1;
    let mut out: Vec<u16> = Vec::new();
    let mut bytes: Vec<u8> = Vec::new();
    let flush = |bytes: &mut Vec<u8>, out: &mut Vec<u16>| {
        if !bytes.is_empty() {
            out.extend(String::from_utf8_lossy(bytes).encode_utf16());
            bytes.clear();
        }
    };
    loop {
        match b[i] {
            b'"' => { flush(&mut bytes, &mut out); return (String::from_utf16_lossy(&out), i + 1); }
            b'\\' => {
                flush(&mut bytes, &mut out);
                match b[i + 1] {
                    b'n' => out.push(10), b't' => out.push(9), b'r' => out.push(13), b'b' => out.push(8), b'f' => out.push(12),
                    b'u' => { out.push(u16::from_str_radix(std::str::from_utf8(&b[i + 2..i + 6]).unwrap(), 16).unwrap()); i += 4; }
                    c => out.push(c as u16),
                }
                i += 2;
            }
            c => { bytes.push(c); i += 1; }
        }
    }
}

fn json_number_after(b: &[u8], key: &str, from: usize) -> (f64, usize) {
    let pat = format!("\"{key}\": ");
    let p = b[from..].windows(pat.len()).position(|w| w == pat.as_bytes()).unwrap_or_else(|| panic!("ids json: key {key} missing")) + from + pat.len();
    let e = p + b[p..].iter().position(|c| !(c.is_ascii_digit() || *c == b'-' || *c == b'.' || *c == b'e' || *c == b'E' || *c == b'+')).unwrap();
    (std::str::from_utf8(&b[p..e]).unwrap().parse().unwrap(), e)
}

/// Parses the `tokens` array of the ids file written by decode_golden.py (json.dump default separators, entries start `{"tok": `).
fn parse_ids(b: &[u8]) -> Vec<IdStep> {
    let pat = b"{\"tok\": ";
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(p) = b[pos..].windows(pat.len()).position(|w| w == pat) {
        let at = pos + p + pat.len();
        let (tok, e) = json_string(b, at);
        let (lp, e) = json_number_after(b, "lp", e);
        let (margin, e) = json_number_after(b, "margin", e);
        out.push(IdStep { tok, lp, margin });
        pos = e;
    }
    out
}

struct RealSet { ids: Vec<IdStep>, hid: Vec<Vec<f32>>, b_gap: f64, b_abs: f64 }

/// Loads the ids + hiddens and checks the manifest (loud failure on a different ids file or git sha). None = env unset (skip).
fn load_real_set() -> Option<RealSet> {
    let dir_env = std::env::var("R6_REAL_HIDDEN_DIR").ok().filter(|s| !s.is_empty());
    let others_set = ["R6_BASE_IDS", "R6_LM_GGUF"].iter().any(|k| std::env::var(k).ok().filter(|s| !s.is_empty()).is_some());
    assert!(dir_env.is_some() || !others_set, "R6_REAL_HIDDEN_DIR unset while R6_BASE_IDS / R6_LM_GGUF is set: partial env is an error, not a skip");
    let dir = std::path::PathBuf::from(dir_env?);
    let ids_path = std::env::var("R6_BASE_IDS").expect("R6_BASE_IDS (ids json) must be set with R6_REAL_HIDDEN_DIR");
    let ids_bytes = std::fs::read(&ids_path).unwrap_or_else(|e| panic!("read {ids_path}: {e}"));
    let man = std::fs::read_to_string(dir.join("MANIFEST.sha256")).expect("MANIFEST.sha256 missing in R6_REAL_HIDDEN_DIR");
    let git_sha = man.lines().find_map(|l| l.strip_prefix("git_sha ")).expect("manifest has no git_sha line").trim().to_string();
    let ids_line = man.lines().find(|l| l.starts_with("ids_file ")).expect("manifest has no ids_file line");
    let want_sha = ids_line.split_whitespace().skip_while(|t| *t != "sha256").nth(1).expect("ids_file line has no sha256").to_string();
    let got_sha = r6::sha256_hex(&ids_bytes);
    assert_eq!(got_sha, want_sha, "MANIFEST_MISMATCH: ids file {ids_path} sha256 {got_sha} != manifest {want_sha} (hiddens captured against another ids file)");
    if let Ok(exp) = std::env::var("R6_EXPECT_GIT_SHA") {
        assert!(!exp.is_empty() && git_sha.starts_with(&exp), "MANIFEST_MISMATCH: manifest git_sha {git_sha} does not start with R6_EXPECT_GIT_SHA {exp}");
    }
    println!("MANIFEST_OK git_sha={git_sha} ids_sha256={got_sha}");
    let ids = parse_ids(&ids_bytes);
    assert!(!ids.is_empty(), "ids file has no tokens");
    let hid: Vec<Vec<f32>> = (0..ids.len()).map(|i| {
        let b = std::fs::read(dir.join(format!("hidden_step{i}.f32"))).unwrap_or_else(|e| panic!("hidden_step{i}.f32: {e}"));
        assert_eq!(b.len(), 2048 * 4, "hidden_step{i}.f32 is not 2048 f32");
        let v = r6::bytes_f32(&b);
        assert!(v.iter().all(|x| x.is_finite()), "hidden_step{i}.f32 has NaN/Inf");
        v
    }).collect();
    // Conservative source (plan-r6-decode.md Golden rule (b), RT-80: min margin of r5-base-ids.json, 0.0053978 at index 176): the r6 base ids
    // file has min 0.0188865 at the same index, which would loosen the bound 3.5x; take the smaller of the two.
    const R5_BASE_MIN_MARGIN: f64 = 0.0053978;
    let b_gap = ids.iter().map(|s| s.margin).fold(R5_BASE_MIN_MARGIN, f64::min);
    let b_abs = 0.5 * b_gap;
    println!("B_GAP steps={} b_gap={b_gap:.6e} b_abs={b_abs:.6e} (min top-2 margin over the captured steps; logit units)", ids.len());
    Some(RealSet { ids, hid, b_gap, b_abs })
}

/// Real Q6K lm_head weights from the GGUF, uploaded once; `run` = the product entry on one hidden.
struct RealLm {
    gpu: GpuDevice,
    ql: Vec<u8>, qh: Vec<u8>, sc: Vec<u8>, d: Vec<u16>,
    d_ql: laiath_kernels::gpu::DeviceBuffer<u8>, d_qh: laiath_kernels::gpu::DeviceBuffer<u8>, d_sc: laiath_kernels::gpu::DeviceBuffer<u8>,
    d_d: laiath_kernels::gpu::DeviceBuffer<u16>, d_pad: laiath_kernels::gpu::DeviceBuffer<f32>, d_al: laiath_kernels::gpu::DeviceBuffer<f32>,
    d_out: laiath_kernels::gpu::DeviceBuffer<f32>,
    tok: laiath_model::tokenizer::Tokenizer,
}

const LM_NR: usize = 130560;
const LM_NC: usize = 2048;

impl RealLm {
    fn load() -> Self {
        use std::io::{Read, Seek, SeekFrom};
        let path = std::env::var("R6_LM_GGUF").expect("R6_LM_GGUF (model gguf) must be set with R6_REAL_HIDDEN_DIR");
        let gg = laiath_model::gguf::GgufFile::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
        let t = gg.tensor_info("output.weight").or_else(|| gg.tensor_info("token_embd.weight")).expect("no output.weight / token_embd.weight").clone();
        assert_eq!(t.dtype, 14, "{} is {} not Q6_K", t.name, t.dtype_name());
        assert_eq!(t.dims, vec![LM_NC as u64, LM_NR as u64], "{} dims {:?}", t.name, t.dims);
        let nblk = LM_NR * (LM_NC / QK_K);
        let mut raw = vec![0u8; nblk * 210];
        let mut f = std::fs::File::open(&path).unwrap();
        f.seek(SeekFrom::Start(gg.tensor_data_offset(&t))).unwrap();
        f.read_exact(&mut raw).unwrap();
        let (mut ql, mut qh, mut sc, mut d) = (Vec::with_capacity(nblk * 128), Vec::with_capacity(nblk * 64), Vec::with_capacity(nblk * 16), Vec::with_capacity(nblk));
        for b in raw.chunks_exact(210) {
            ql.extend_from_slice(&b[0..128]);
            qh.extend_from_slice(&b[128..192]);
            sc.extend_from_slice(&b[192..208]);
            d.push(u16::from_le_bytes([b[208], b[209]]));
        }
        drop(raw);
        let tok = laiath_model::tokenizer::Tokenizer::from_gguf(&gg).expect("tokenizer from gguf");
        let gpu = GpuDevice::init().expect("GPU init failed");
        let up8 = |h: &[u8]| { let b = gpu.alloc::<u8>(h.len()).unwrap(); b.copy_from_host(h).unwrap(); b };
        let (d_ql, d_qh, d_sc) = (up8(&ql), up8(&qh), up8(&sc));
        let d_d = gpu.alloc::<u16>(nblk).unwrap();
        d_d.copy_from_host(&d).unwrap();
        let d_pad = gpu.alloc::<f32>(LM_NC + 1).unwrap();
        let d_al = gpu.alloc::<f32>(LM_NC).unwrap();
        let d_out = gpu.alloc::<f32>(LM_NR).unwrap();
        println!("REAL_LM tensor={} dtype=Q6_K dims={:?} blocks={nblk}", t.name, t.dims);
        RealLm { gpu, ql, qh, sc, d, d_ql, d_qh, d_sc, d_d, d_pad, d_al, d_out, tok }
    }

    /// `misalign`: input pointer 4 B aligned only, the gate declines and the 4x1 fallback runs (the HEAD lm_head kernel).
    /// `flags`: caller-role word (`LM` = the product lm_head call).
    fn run(&self, h: &[f32], misalign: bool, flags: i32) -> Vec<f32> {
        let in_ptr = if misalign {
            let mut v = Vec::with_capacity(LM_NC + 1);
            v.push(0.0f32);
            v.extend_from_slice(h);
            self.d_pad.copy_from_host(&v).unwrap();
            unsafe { self.d_pad.as_ptr().add(1) }
        } else {
            self.d_al.copy_from_host(h).unwrap();
            self.d_al.as_ptr()
        };
        let rc = unsafe {
            dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(
                self.d_ql.as_ptr(), self.d_qh.as_ptr(), self.d_sc.as_ptr(), self.d_d.as_ptr() as *const u8,
                in_ptr, self.d_out.as_mut_ptr(), LM_NR as i32, LM_NC as i32, flags)
        };
        self.gpu.sync();
        assert_eq!(rc, 0, "lm_head rc={rc}");
        let mut out = vec![0f32; LM_NR];
        self.d_out.copy_to_host(&mut out).unwrap();
        out
    }

    /// Row-parallel CPU oracle on one hidden: f32 dequant, f64 accumulate (same factorisation as `oracle`).
    fn oracle(&self, h: &[f32]) -> Vec<f32> {
        let bpr = LM_NC / QK_K;
        let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let chunk = (LM_NR + nt - 1) / nt;
        let mut out = vec![0f32; LM_NR];
        let (wql, wqh, wsc, wd) = (&self.ql, &self.qh, &self.sc, &self.d);   // DeviceBuffer is not Sync: share only the host planes
        std::thread::scope(|s| {
            for (ci, o) in out.chunks_mut(chunk).enumerate() {
                s.spawn(move || {
                    for (ri, slot) in o.iter_mut().enumerate() {
                        let row = ci * chunk + ri;
                        let mut sum = 0f64;
                        for b in 0..bpr {
                            let blk = row * bpr + b;
                            let dd = half::f16::from_bits(wd[blk]).to_f32();
                            let (ql, qh, sc) = (&wql[blk * 128..blk * 128 + 128], &wqh[blk * 64..blk * 64 + 64], &wsc[blk * 16..blk * 16 + 16]);
                            for chunk in 0..2usize {
                                for l in 0..32usize {
                                    let (qll, qlh, qhc) = (ql[chunk * 64 + l] as u32, ql[chunk * 64 + 32 + l] as u32, qh[chunk * 32 + l] as u32);
                                    let q = [
                                        ((qll & 0x0F) | ((qhc & 0x03) << 4)) as i32 - 32,
                                        ((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) as i32 - 32,
                                        ((qll >> 4) | (((qhc >> 4) & 0x03) << 4)) as i32 - 32,
                                        ((qlh >> 4) | ((qhc >> 6) << 4)) as i32 - 32,
                                    ];
                                    let hh = if l < 16 { 0 } else { 1 };
                                    for (j, qv) in q.iter().enumerate() {
                                        let sv = dd * (sc[chunk * 8 + 2 * j + hh] as i8) as f32;
                                        sum += (*qv as f32 * sv) as f64 * h[b * QK_K + chunk * 128 + j * 32 + l] as f64;
                                    }
                                }
                            }
                        }
                        *slot = sum as f32;
                    }
                });
            }
        });
        out
    }
}

/// (top1 index, top2 index) of a logit vector (first index wins ties, like the product argmax).
fn top2(v: &[f32]) -> (usize, usize) {
    let (mut a, mut b) = (0usize, usize::MAX);
    for i in 1..v.len() {
        if v[i] > v[a] { b = a; a = i; } else if b == usize::MAX || v[i] > v[b] { b = i; }
    }
    (a, b)
}

fn lse(v: &[f32]) -> f64 {
    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    m + v.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln()
}

const REAL_ENV_HELP: &str = "R6_REAL_SKIP R6_REAL_HIDDEN_DIR unset (runner sets R6_REAL_HIDDEN_DIR, R6_BASE_IDS, R6_LM_GGUF); this is not a pass";

// FALLBACK_ID_AGREE (RT-97): HEAD lm_head (the forced 4x1 fallback kernel) + argmax on each captured hidden must give the base token
// of that step: same token text via the GGUF tokenizer, chosen logprob and top-2 margin equal to the ids file (this proves the
// hidden-to-step mapping). N/N or the captured hiddens are not a usable oracle input.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_r6_lm_real_fallback_id_agree() {
    let Some(set) = load_real_set() else { println!("{REAL_ENV_HELP}"); return };
    let lm = RealLm::load();
    let (mut agree, mut max_dmargin, mut max_dlp) = (0usize, 0f64, 0f64);
    for (i, h) in set.hid.iter().enumerate() {
        let lg = lm.run(h, true, LM);
        let (t1, t2) = top2(&lg);
        let text = lm.tok.decode(&[t1 as u32]);
        let (lp, margin) = (lg[t1] as f64 - lse(&lg), (lg[t1] - lg[t2]) as f64);
        let (dm, dl) = ((margin - set.ids[i].margin).abs(), (lp - set.ids[i].lp).abs());
        max_dmargin = max_dmargin.max(dm);
        max_dlp = max_dlp.max(dl);
        let ok = text == set.ids[i].tok && dm < 1e-3 && dl < 1e-3;
        if ok { agree += 1; } else {
            println!("FALLBACK_ID_DISAGREE step={i} id={t1} text={text:?} base_tok={:?} margin={margin:.6} base_margin={:.6} lp={lp:.6} base_lp={:.6}", set.ids[i].tok, set.ids[i].margin, set.ids[i].lp);
        }
    }
    println!("FALLBACK_ID_AGREE {agree}/{} max_abs_dmargin={max_dmargin:.3e} max_abs_dlp={max_dlp:.3e}", set.hid.len());
    assert_eq!(agree, set.hid.len(), "hidden-to-step mapping not proven: HEAD lm_head disagrees with the base ids");
}

// err_gap bound (Golden rule (a)/(b)): ORACLE per step on real weights x real hidden, steps {0,64,128,176,255} + the 4 lowest-margin
// steps of 1..N-1 (+ the lowest overall). err_gap = |gap(new) - gap(oracle)| at the ORACLE top-2 indices, must be < 0.1 x B_gap.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_r6_lm_real_oracle_gap_bound() {
    let Some(set) = load_real_set() else { println!("{REAL_ENV_HELP}"); return };
    let lm = RealLm::load();
    let n = set.hid.len();
    let mut steps: Vec<usize> = [0usize, 64, 128, 176, 255].iter().cloned().filter(|s| *s < n).collect();
    let mut low: Vec<usize> = (1..n).collect();
    low.sort_by(|a, b| set.ids[*a].margin.partial_cmp(&set.ids[*b].margin).unwrap());
    steps.extend(low.iter().take(4));
    steps.push((0..n).min_by(|a, b| set.ids[*a].margin.partial_cmp(&set.ids[*b].margin).unwrap()).unwrap());
    steps.sort();
    steps.dedup();
    let bound = 0.1 * set.b_gap;
    let mut worst = 0f64;
    let (mut engaged, mut fails) = (false, Vec::new());
    for &s in &steps {
        let h = &set.hid[s];
        let (new, fb) = (lm.run(h, false, LM), lm.run(h, true, LM));
        assert!(finite(&new) && finite(&fb), "step {s}: NaN/Inf in output");
        engaged |= r5_base::n_bitdiff(&new, &fb) > 0;
        let orc = lm.oracle(h);
        let maxabs = |a: &[f32]| a.iter().zip(&orc).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max);
        let (en, ef) = (maxabs(&new), maxabs(&fb));
        let (t1, t2) = top2(&orc);
        let gap = |a: &[f32]| (a[t1] - a[t2]) as f64;
        let (eg, egf) = ((gap(&new) - gap(&orc)).abs(), (gap(&fb) - gap(&orc)).abs());
        worst = worst.max(eg);
        println!("ORACLE shape=130560x2048 step={s} err_new_maxabs={en:.4e} err_fb_maxabs={ef:.4e} err_gap={eg:.4e} err_gap_fb={egf:.4e} ratio={:.2} base_margin={:.6} (4x err_fb_maxabs={:.4e} informational)", en / ef.max(1e-30), set.ids[s].margin, 4.0 * ef);
        if !(eg < bound) { fails.push((s, eg)); }
    }
    println!("ORACLE_GAP steps={} worst_err_gap={worst:.4e} bound=0.1*B_gap={bound:.4e} b_gap={:.6e}", steps.len(), set.b_gap);
    assert!(engaged, "output equals the fallback bits at every step: the lm_head gate did not engage (stale build?)");
    assert!(fails.is_empty(), "err_gap >= 0.1 x B_gap at steps {fails:?}");
}

// ORACLE_TF (Golden rule (c), RT-98/103): teacher forcing on the base trajectory, one lm_head call per captured hidden, new vs the
// forced fallback. Any top-1 disagreement is a stop (revert), max_abs_dlogit <= B_abs. Exact for the captured prompt only.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_r6_lm_real_oracle_tf() {
    let Some(set) = load_real_set() else { println!("{REAL_ENV_HELP}"); return };
    let lm = RealLm::load();
    let (mut agree, mut max_d, mut max_d_step, mut diff_steps, mut disagree) = (0usize, 0f64, 0usize, 0usize, Vec::new());
    for (i, h) in set.hid.iter().enumerate() {
        let (new, fb) = (lm.run(h, false, LM), lm.run(h, true, LM));
        assert!(finite(&new) && finite(&fb), "step {i}: NaN/Inf");
        // without the caller flag the real lm_head is the fallback, bit for bit
        assert_eq!(r5_base::n_bitdiff(&lm.run(h, false, 0), &fb), 0, "step {i}: unflagged lm_head call is not the fallback");
        if r5_base::n_bitdiff(&new, &fb) > 0 { diff_steps += 1; }
        let d = new.iter().zip(&fb).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max);
        if d > max_d { max_d = d; max_d_step = i; }
        let (tn, tf) = (top2(&new).0, top2(&fb).0);
        if tn == tf { agree += 1; } else { disagree.push((i, tn, tf, set.ids[i].margin)); }
    }
    println!("ORACLE_TF top1_agree={agree}/{} max_abs_dlogit={max_d:.4e} at_step={max_d_step} steps_with_bit_change={diff_steps} b_abs={:.4e} b_gap={:.4e}", set.hid.len(), set.b_abs, set.b_gap);
    assert!(diff_steps > 0, "new == fallback bits at every step: the lm_head gate did not engage (stale build?)");
    assert!(disagree.is_empty(), "TF top-1 disagreement (step, new_id, fallback_id, base_margin): {disagree:?}");
    assert!(max_d <= set.b_abs, "max_abs_dlogit {max_d:e} > B_abs {:e}", set.b_abs);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
