// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-R5-E / E0 (RT-40): capture and re-check the r5 base-bytes fixtures at the base commit.
//!
//! `tests/fixtures/r5_base/*.f32` are written ONCE, at the base commit and before any S1/G4/G6 kernel edit (with env
//! `R5_CAPTURE=1` a missing file is captured from two bit-identical product runs; an existing file is never overwritten;
//! without it a missing file fails the test, so CI never baselines against the code under test).
//! REORDER-exempt Q4K / Q6K shapes are asserted within `r5_base::REORDER_VS_BASE_MAX` of the base fixture. Every later run compares the current
//! product output with the files and prints `FIXTURE_EQ <case> n_bitdiff=<n>`. The negative control mutates one bit of a
//! loaded fixture in memory and requires the reader to report the difference (and `fixture_eq`'s caller assert to fail).
//! After WP-R5-S1 the cs=128 SDP cases (attend_len <= 4096) are EXEMPT from bit-equality (the 16/2/128 seq_q=1 fast row
//! changes them by design, REORDER numerics): they still print `FIXTURE_EQ` plus `FIXTURE_EXEMPT`, and their correctness is
//! gated by `s1_16_2_128_cs128_oracle_and_selection` in gpu_fa_decode_minicpm5_parity.rs. al 16384 (cs 512) stays bitwise; after WP-R5-G4 the three Q4K decode shapes are exempt (ksplit configs, REORDER, n_bitdiff printed); after WP-R5-G6 only the Q6K down 2048x6144 shape is exempt (lm_head 130560x2048 stays bitwise; after WP-R6-LM it is exempt too: ksplit <8,1>, REORDER).
//! The S1 / G4 / G6 tests reuse `tests/fixtures/r5_base_reader.rs` (`check_sdp`, `check_q4k`, `check_q6k`).
//!
//! r6 (WP-R6-E0 / E0d, RT-83, C-R6-2): the same file also captures and verifies the HEAD f959fd58b624 fixtures under
//! `tests/fixtures/r6_base/` (`fixtures/r6_base/r6_reader.rs`). Capture happens ONLY with env `R6_CAPTURE=1` (write-once, two
//! bit-identical runs, optional real hiddens from `R6_REAL_HIDDEN_DIR`); no WP ULT command sets it. Every run verifies the sha256
//! manifest (from `git show HEAD:` once committed), then compares the current product output with the files.
//!
//! Run:
//! ```sh
//! cargo test --release --offline -p laiath-kernels --features sycl --test r5_base_fixture_capture -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]

#[path = "fixtures/r5_base_reader.rs"]
mod r5_base;
#[path = "fixtures/r6_base/r6_reader.rs"]
mod r6;

use laiath_kernels::gpu::GpuDevice;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r5_base_fixture_capture_or_compare() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let written = r5_base::capture_missing(&gpu);
    println!("FIXTURE_CAPTURE_SUMMARY written={written}");
    let mut total = 0usize;
    for &al in &r5_base::SDP_ATTEND_LENS {
        let n = r5_base::check_sdp(&gpu, al);
        if al > 4096 {
            total += n;
        } else {
            println!("FIXTURE_EXEMPT sdp_al{al} reason=WP-R5-S1 cs128 row (REORDER)");
        }
    }
    for &(nr, nc) in &r5_base::Q4K_SHAPES {
        // WP-R5-G4: all three Q4K decode shapes take the new ksplit configs (REORDER); exempt from bit-equality here, their
        // correctness is gated by gpu_q4k_decode_shapes_r5_ult.
        let got = r5_base::run_q4k(&gpu, &r5_base::q4k_inputs(nr, nc));
        let file = format!("q4k_{nr}x{nc}.f32");
        let n = r5_base::fixture_eq(&format!("q4k_{nr}x{nc}"), &file, &got);
        println!("FIXTURE_EXEMPT q4k_{nr}x{nc} reason=WP-R5-G4 ksplit config (REORDER) n_bitdiff={n}");
        r5_base::assert_reorder_close(&format!("q4k_{nr}x{nc}"), &file, &got);
    }
    for &(nr, nc) in &r5_base::Q6K_SHAPES {
        // WP-R5-G6: only down 2048x6144 takes the ksplit gate (REORDER) and is exempt from bit-equality here; its correctness
        // is gated by gpu_q6k_decode_shapes_r5_ult. lm_head (130560,2048) WITHOUT the caller flag is the fallback and must stay bitwise.
        let got = r5_base::run_q6k(&gpu, &r5_base::q6k_inputs(nr, nc));
        let file = format!("q6k_{nr}x{nc}.f32");
        let n = r5_base::fixture_eq(&format!("q6k_{nr}x{nc}"), &file, &got);
        if (nr, nc) == (2048, 6144) {
            println!("FIXTURE_EXEMPT q6k_{nr}x{nc} reason=WP-R5-G6 ksplit gate (REORDER) n_bitdiff={n}");
            r5_base::assert_reorder_close(&format!("q6k_{nr}x{nc}"), &file, &got);
        } else if (nr, nc) == (130560, 2048) {
            // The role-free entry never takes the lm_head config: bitwise equal to the base fixture (counted below).
            total += n;
            // WP-R6-LM: the flagged lm_head call takes <8,1> (REORDER); gated by the real-hidden ORACLE / ORACLE_TF in
            // gpu_q6k_decode_shapes_r5_ult.
            let got_lm = r5_base::run_q6k_flags(&gpu, &r5_base::q6k_inputs(nr, nc), laiath_kernels::dequant::Q6K_M1_FLAG_LM_HEAD);
            let n_lm = r5_base::fixture_eq(&format!("q6k_{nr}x{nc}_lm_head_flag"), &file, &got_lm);
            println!("FIXTURE_EXEMPT q6k_{nr}x{nc}_lm_head_flag reason=WP-R6-LM ksplit gate (REORDER) n_bitdiff={n_lm}");
            assert!(n_lm > 0, "q6k_{nr}x{nc}: the flagged lm_head call equals the fallback bits, the <8,1> config did not engage");
            r5_base::assert_reorder_close(&format!("q6k_{nr}x{nc}_lm_head_flag"), &file, &got_lm);
        } else {
            total += n;
        }
    }
    assert_eq!(total, 0, "FIXTURE_EQ: {total} differing f32 words against the base fixtures");
    println!("*** PASS (r5 base fixtures: all cases n_bitdiff=0) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r5_base_fixture_negative_control() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    r5_base::capture_missing(&gpu);
    // Mutate one bit of one element of a loaded fixture; the comparison must see it.
    let file = "q4k_2048x2048.f32";
    let mut mutated = r5_base::read_f32(file).expect("fixture present after capture_missing");
    let i = mutated.len() / 2;
    mutated[i] = f32::from_bits(mutated[i].to_bits() ^ 1);
    let n = r5_base::fixture_eq("q4k_2048x2048_MUTATED", file, &mutated);
    assert_eq!(n, 1, "mutated fixture must report exactly 1 differing word, got {n}");
    // And the assertion a downstream test makes (`n_bitdiff == 0`) must fail on it.
    let failed = std::panic::catch_unwind(|| assert_eq!(n, 0, "FIXTURE_EQ mutated")).is_err();
    assert!(failed, "negative control: the equality assertion did not fail on a mutated fixture");
    // The control did not touch the file on disk; after WP-R5-G4 this shape is REORDER-exempt, so only print its n_bitdiff.
    let n_prod = r5_base::check_q4k(&gpu, 2048, 2048);
    println!("FIXTURE_EXEMPT q4k_2048x2048 reason=WP-R5-G4 ksplit config (REORDER) n_bitdiff={n_prod}");
    // The REORDER closeness check must reject a zeroed output (the RV-12 "kernel writes zeros" case).
    let zeros = vec![0f32; mutated.len()];
    let ez = r5_base::reorder_err(file, &zeros);
    let bound = r5_base::REORDER_VS_BASE_MAX;
    assert!(ez > bound, "negative control: zeroed output err {ez:e} not above {bound:e}");
    println!("FIXTURE_NEG_CONTROL reorder zeros err={ez:.3e} rejected");
    println!("FIXTURE_NEG_CONTROL detected n_bitdiff=1 and the equality assert failed as required");
    println!("*** PASS (r5 base fixture negative control) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r6_base_fixture_capture_or_verify() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={} R6_CAPTURE={}", gpu.device_name(), r6::capture_enabled());
    if r6::capture_enabled() {
        let mut written: Vec<(String, Vec<u8>)> = Vec::new();
        let mut rows = r6::run_all_synthetic(&gpu);
        let again = r6::run_all_synthetic(&gpu);
        for ((f, w, a), (_, _, b)) in rows.iter().zip(again.iter()) {
            assert_eq!(r6::n_bitdiff(a, b, *w), 0, "r6 base {f} differs run-to-run; refusing to capture");
        }
        let real = r6::run_real_hidden(&gpu);
        if real.is_empty() {
            println!("FIXTURE_BLOCKED real_hidden reason=R6_REAL_HIDDEN_DIR unset or empty (no llama decode hidden dump exists in the product)");
        }
        rows.extend(real);
        for (f, _w, b) in &rows {
            if r6::fixture_dir().join(f).exists() {
                println!("FIXTURE_KEPT {f} (write-once)");
            } else {
                r6::write_once(f, b);
                println!("FIXTURE_CAPTURED {f} bytes={}", b.len());
            }
            written.push((f.clone(), std::fs::read(r6::fixture_dir().join(f)).unwrap()));
        }
        for f in r6::list_fixture_files() {
            if !written.iter().any(|(n, _)| *n == f) {
                written.push((f.clone(), std::fs::read(r6::fixture_dir().join(&f)).unwrap()));
            }
        }
        let text = r6::manifest_text(&written);
        let mp = r6::fixture_dir().join(r6::MANIFEST);
        if !mp.exists() {
            std::fs::write(&mp, text).expect("write manifest");
            println!("FIXTURE_MANIFEST_WRITTEN entries={}", written.len());
        } else {
            let old = std::fs::read_to_string(&mp).unwrap();
            if old != text {
                std::fs::write(&mp, text).expect("update manifest");
                println!("FIXTURE_MANIFEST_UPDATED entries={}", written.len());
            }
        }
    }
    assert_eq!(r6::verify_manifest(None), 0, "MANIFEST_VERIFY failed");
    let mut total = 0usize;
    for (f, w, b) in r6::run_all_synthetic(&gpu) {
        total += r6::fixture_eq(f.trim_end_matches(".f32").trim_end_matches(".u16"), &f, &b, w);
    }
    // real-hidden lm_head rows: compare when the fixtures exist (they need R6_REAL_HIDDEN_DIR at capture time)
    let steps: Vec<usize> = r6::REAL_STEPS_LM.iter().copied().filter(|s| r6::read_bytes(&format!("lm_head_real_step{s:03}.f32")).is_some()).collect();
    if steps.is_empty() {
        println!("FIXTURE_PENDING lm_head_real_* (real decode hiddens not captured; lm_head bound ULTs stay blocked)");
    } else {
        let lm = r6::LmHead::new(&gpu);
        for s in steps {
            let h = r6::bytes_f32(&r6::read_bytes(&format!("real_hidden_step{s:03}.f32")).expect("real hidden fixture"));
            total += r6::fixture_eq(&format!("lm_head_real_step{s:03}"), &format!("lm_head_real_step{s:03}.f32"), &lm.run(&gpu, &h), 4);
        }
    }
    println!("FIXTURE_EQ r6 total_n_bitdiff={total}");
    assert_eq!(total, 0, "FIXTURE_EQ: {total} differing words against the r6 HEAD fixtures");
    println!("*** PASS (r6 base fixtures: manifest verified, all cases n_bitdiff=0) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r6_base_fixture_negative_control() {
    // C-R6-2: copy a COMMITTED/captured fixture to disk, mutate ONE byte of the copy (removed by a drop guard), and require both the
    // equality helper and the manifest check to fail on it. The fixture itself is never touched.
    assert!(!r6::capture_enabled(), "negative control must run without R6_CAPTURE");
    struct Guard(std::path::PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let name = "q4k_2048x2048.f32";
    let orig = r6::read_bytes(name).expect("fixture q4k_2048x2048.f32 present (capture at HEAD first)");
    let copy = r6::fixture_dir().join(format!("{name}.negctl_{}", std::process::id()));
    let _g = Guard(copy.clone());
    let mut mutated = orig.clone();
    let i = mutated.len() / 2;
    mutated[i] ^= 1;
    std::fs::write(&copy, &mutated).unwrap();
    let on_disk = std::fs::read(&copy).unwrap();
    let n = r6::n_bitdiff(&orig, &on_disk, 4);
    println!("FIXTURE_EQ q4k_2048x2048_MUTATED n_bitdiff={n}");
    assert_eq!(n, 1, "one mutated byte must report exactly 1 differing word, got {n}");
    let eq_fails = std::panic::catch_unwind(|| assert_eq!(n, 0, "FIXTURE_EQ mutated")).is_err();
    // manifest check on the mutated bytes: sha256 differs from the manifest entry
    let text = std::fs::read_to_string(r6::fixture_dir().join(r6::MANIFEST)).expect("manifest present");
    let want = r6::parse_manifest(&text).into_iter().find(|e| e.2 == name).expect("manifest entry").0;
    let manifest_fails = r6::sha256_hex(&on_disk) != want && r6::sha256_hex(&orig) == want;
    assert!(eq_fails && manifest_fails, "negative control: eq_fails={eq_fails} manifest_fails={manifest_fails}");
    println!("NEG_CONTROL_FAILS=1 eq_fails={eq_fails} manifest_fails={manifest_fails}");
    println!("*** PASS (r6 base fixture negative control) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn r6_sha256_known_vectors() {
    assert_eq!(r6::sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert_eq!(r6::sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    println!("*** PASS (sha256 known vectors) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
