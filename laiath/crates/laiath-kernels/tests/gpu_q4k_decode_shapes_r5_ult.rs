// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-R5-G4 ULT (S1 perf r5, MiniCPM5-2B decode): Q4_K SoA m=1 GEMV `q4kk` K-split configs for 6144x2048 (gate/up),
//! 2048x2048 (Q/O) and 2048x6144 (down), `laiath_dequant_matvec_q4_k_soa_aosparity` (fast-try ESIMD path).
//!
//! REORDER numerics (the KS change alters the SLM partial-sum order): the bound comes from the MEASURED base error against a CPU
//! oracle, never from a bench `scaled` column:
//!   ROWS   shape=<> max_rel=<> max_abs_over_scale=<>   new vs the E0 base fixture, |d| / (|ref| + 1e-3 * rms(ref))
//!   ORACLE shape=<> err_new=<> err_base=<>             each vs a CPU oracle (f32 weights, f64 accumulate), same metric
//! Pass: err_new <= max(2 * err_base, 3e-5), all outputs finite. `err_base` is the E0 fixture
//! (`tests/fixtures/r5_base/q4k_*.f32`, captured at the base commit with the old config) against the same oracle.
//! SELECTION prints the bit difference vs the base fixture (nonzero = the new config is engaged).
//! Negative control: a perturbed copy of the output must break the bound.
//!
//! Run: cargo test --release --offline -p laiath-kernels --features sycl --test gpu_q4k_decode_shapes_r5_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

#[path = "fixtures/r5_base_reader.rs"]
mod r5_base;
#[path = "fixtures/r6_base/r6_reader.rs"]
mod r6;

use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;
const ERR_FLOOR: f64 = 3e-5;

/// CPU oracle: Q4_K SoA dequant `d*sc*q - dmin*mn` in f32, f64 accumulation over the row.
/// qs layout: 4 chunks of 32 bytes; byte j of chunk c holds element c*64+j (low nibble, sub-block 2c) and c*64+32+j (high nibble,
/// sub-block 2c+1). The 12 scale bytes are the standard Q4_K 6-bit packing.
fn oracle(inp: &r5_base::Q4kInputs) -> Vec<f32> {
    let bpr = inp.ncols / QK_K;
    (0..inp.nrows).map(|row| {
        let mut sum = 0f64;
        for b in 0..bpr {
            let blk = row * bpr + b;
            let d = half::f16::from_bits(inp.d[blk]).to_f32();
            let dmin = half::f16::from_bits(inp.dmin[blk]).to_f32();
            let s = &inp.sc[blk * 12..blk * 12 + 12];
            let mut sc = [0u32; 8];
            let mut mn = [0u32; 8];
            for j in 0..4 {
                sc[j] = (s[j] & 63) as u32;
                mn[j] = (s[4 + j] & 63) as u32;
                sc[4 + j] = ((s[8 + j] & 0x0F) as u32) | (((s[j] >> 6) as u32) << 4);
                mn[4 + j] = ((s[8 + j] >> 4) as u32) | (((s[4 + j] >> 6) as u32) << 4);
            }
            let qs = &inp.qs[blk * 128..blk * 128 + 128];
            for c in 0..4usize {
                for j in 0..32usize {
                    let by = qs[c * 32 + j];
                    let (lo, hi) = ((by & 0x0F) as f32, (by >> 4) as f32);
                    let (sl, sh) = (2 * c, 2 * c + 1);
                    let wlo = (d * sc[sl] as f32) * lo - dmin * mn[sl] as f32;
                    let whi = (d * sc[sh] as f32) * hi - dmin * mn[sh] as f32;
                    sum += wlo as f64 * inp.input[b * QK_K + c * 64 + j] as f64;
                    sum += whi as f64 * inp.input[b * QK_K + c * 64 + 32 + j] as f64;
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

fn case(nr: usize, nc: usize) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let inp = r5_base::q4k_inputs(nr, nc);
    let base = r5_base::read_f32(&format!("q4k_{nr}x{nc}.f32"))
        .unwrap_or_else(|| panic!("E0 fixture q4k_{nr}x{nc}.f32 missing"));
    let new = r5_base::run_q4k(&gpu, &inp);
    let new2 = r5_base::run_q4k(&gpu, &inp);
    assert_eq!(r5_base::n_bitdiff(&new, &new2), 0, "{nr}x{nc}: not repeatable run to run");
    assert!(finite(&new) && finite(&base), "{nr}x{nc}: NaN/Inf in output");
    let orc = oracle(&inp);
    let shape = format!("{nr}x{nc}");
    let nd = r5_base::n_bitdiff(&new, &base);
    println!("SELECTION shape={shape} bitdiff_vs_base={nd}/{} (nonzero = new config engaged)", new.len());
    assert!(nd > 0, "{shape}: new config not engaged (stale build? grep the log for FAST_DISPATCH q4k_soa_m1)");
    // Repo models whose Q4K tensors take these exact-shape configs: MiniCPM5-2B (golden covered) and the Qwen3.6-35B-A3B
    // DFlash2 draft (hidden 2048, intermediate 6144; not golden covered). Only the reduction order changes.
    static CROSS_MODEL_ONCE: std::sync::Once = std::sync::Once::new();
    CROSS_MODEL_ONCE.call_once(|| println!("CROSS_MODEL q4k_gate=6144x2048,2048x2048,2048x6144 models=MiniCPM5-2B(golden),Qwen3.6-35B-A3B-DFlash2-draft(no-golden) outside_golden=true"));
    let max_abs = new.iter().zip(&base).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max);
    println!("ROWS shape={shape} max_rel={:.3e} max_abs_over_scale={:.3e}", err(&new, &base), max_abs / rms(&base));
    let (en, eb) = (err(&new, &orc), err(&base, &orc));
    let bound = (2.0 * eb).max(ERR_FLOOR);
    println!("ORACLE shape={shape} err_new={en:.3e} err_base={eb:.3e} bound={bound:.3e}");
    assert!(en <= bound, "{shape}: err_new {en:e} > max(2*err_base {eb:e}, {ERR_FLOOR:e})");
    // The oracle itself must be a sound reference: the base kernel agrees with it far inside the floor.
    // (the fixed-point metric floor of an f32 kernel sum is ~1e-4 on cancelling rows; a wrong layout would give O(1))
    assert!(eb <= 1e-3, "{shape}: base vs oracle {eb:e} above 1e-3 (oracle layout wrong?)");
    // negative control: one element off by 1e-3 relative must break the bound
    let mut bad = new.clone();
    bad[nr / 2] *= 1.001;
    let ebad = err(&bad, &orc);
    println!("NEGCTRL shape={shape} err_perturbed={ebad:.3e} (must exceed bound {bound:.3e})");
    assert!(ebad > bound, "{shape}: negative control did not trip the bound");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_g4_gate_up_6144x2048_oracle() { case(6144, 2048); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_g4_qo_2048x2048_oracle() { case(2048, 2048); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_g4_down_2048x6144_oracle() { case(2048, 6144); }

// ---------------------------------------------------------------- WP-R6-Q4K (row body v2, EXACT)
// The v2 body only changes the load schedule (same KS/RPT/RG, same tree, same FMA order, -ffp-contract=off): the output must be
// bit-identical to the HEAD fixtures `tests/fixtures/r6_base/q4k_*.f32` (captured at f959fd58b with the v1 body).
//   FIXTURE_EQ <shape> n_bitdiff=0         product entry vs the committed HEAD bytes
//   MANIFEST_VERIFY problems=0             fixture sha256 manifest (C-R6-2)
//   SELECTION body=v2                      a child process runs the fixture tests and its stderr must carry the FAST_DISPATCH body=v2 line
//   NEG_CONTROL_FAILS=1                    one mutated byte of a fixture copy must differ from the kernel output in exactly 1 word

fn r6_fixture_eq(nr: usize, nc: usize) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    assert_eq!(r6::verify_manifest(None), 0, "MANIFEST_VERIFY failed");
    let a = r6::run_q4k_case(&gpu, nr, nc);
    let b = r6::run_q4k_case(&gpu, nr, nc);
    assert_eq!(r6::n_bitdiff(&a, &b, 4), 0, "{nr}x{nc}: not repeatable run to run");
    let n = r6::fixture_eq(&format!("q4k_{nr}x{nc}"), &format!("q4k_{nr}x{nc}.f32"), &a, 4);
    assert_eq!(n, 0, "{nr}x{nc}: FIXTURE_EQ {n} differing words against the HEAD (body v1) fixture");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_r6_fixture_eq_6144x2048() { r6_fixture_eq(6144, 2048); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_r6_fixture_eq_2048x2048() { r6_fixture_eq(2048, 2048); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_r6_fixture_eq_2048x6144() { r6_fixture_eq(2048, 6144); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_r6_fixture_eq_256x2048_untouched() { r6_fixture_eq(256, 2048); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_r6_selection_body_v2() {
    // FAST_DISPATCH is printed once per process on the first call of a shape, so run the three product-shape fixture tests in a
    // fresh child process and read its stderr. A stale binary (old body) prints no `body=v2` and fails here.
    let exe = std::env::current_exe().expect("current_exe");
    let mut err = String::new();
    for t in ["q4k_r6_fixture_eq_6144x2048", "q4k_r6_fixture_eq_2048x2048", "q4k_r6_fixture_eq_2048x6144", "q4k_r6_fixture_eq_256x2048_untouched"] {
        let out = std::process::Command::new(&exe)
            .args([t, "--exact", "--nocapture", "--test-threads=1"])
            .output()
            .expect("spawn child test");
        assert!(out.status.success(), "child {t} failed: {}", String::from_utf8_lossy(&out.stderr));
        err.push_str(&String::from_utf8_lossy(&out.stderr));
    }
    for (nr, nc) in [(6144, 2048), (2048, 2048), (2048, 6144)] {
        let want = format!("FAST_DISPATCH q4k_soa_m1 nrows={nr} ncols={nc} cfg=");
        let line = err.lines().find(|l| l.contains(&want)).unwrap_or_else(|| panic!("no `{want}` line in child stderr (stale build?)"));
        println!("{line}");
        assert!(line.ends_with("body=v2"), "{nr}x{nc}: FAST_DISPATCH line lacks body=v2: {line}");
    }
    // 256x2048 stays on the untouched row kernel: no q4kk FAST_DISPATCH line may mention it
    assert!(!err.contains("nrows=256 ncols=2048"), "256x2048 must stay on the untouched row kernel");
    // Cross-model listing (C-R6-6): the gate is the three exact shapes only
    println!("CROSS_MODEL q4k_body_v2 shapes=6144x2048,2048x2048,2048x6144 models=MiniCPM5-2B(golden),Qwen3.6-35B-A3B-DFlash2-draft(no-golden) outside_golden=true numerics=EXACT");
    println!("SELECTION body=v2 ok");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_r6_negative_control_mutated_fixture_fails() {
    struct Guard(std::path::PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
    }
    let name = "q4k_6144x2048.f32";
    let orig = r6::read_bytes(name).expect("fixture present");
    let copy = r6::fixture_dir().join(format!("{name}.negctl_q4k_{}", std::process::id()));
    let _g = Guard(copy.clone());
    let mut mutated = orig.clone();
    let i = mutated.len() / 3;
    mutated[i] ^= 1;
    std::fs::write(&copy, &mutated).unwrap();
    let on_disk = std::fs::read(&copy).unwrap();
    let gpu = GpuDevice::init().expect("GPU init failed");
    let got = r6::run_q4k_case(&gpu, 6144, 2048);
    let n = r6::n_bitdiff(&on_disk, &got, 4);
    println!("FIXTURE_EQ q4k_6144x2048_MUTATED n_bitdiff={n}");
    assert_eq!(n, 1, "mutated fixture copy must differ from the kernel output in exactly 1 word, got {n}");
    println!("NEG_CONTROL_FAILS=1 n_bitdiff={n}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
