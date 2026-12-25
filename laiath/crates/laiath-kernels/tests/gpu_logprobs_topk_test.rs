// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: `laiath_logprobs_topk_rows` SYCL kernel (issue #512).
//!
//! Verifies the device kernel's per-row full-vocab log-sum-exp normalizer and
//! descending top-k `(id, logit)` against a CPU log-softmax reference at vocab
//! scale (Qwen3.6 vocab = 248320). Checks the batched M-row form too.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release --test gpu_logprobs_topk_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;

/// CPU reference: full-vocab log-sum-exp + descending top-k (logit desc, lower
/// index wins ties — matches the kernel + argmax tie-break).
fn cpu_log_softmax_topk(logits: &[f32], k: usize) -> (f32, Vec<(u32, f32)>) {
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &v in logits {
        if v != f32::NEG_INFINITY {
            sum += (v - max_val).exp();
        }
    }
    let logsumexp = max_val + sum.ln();
    let mut scored: Vec<(f32, u32)> =
        logits.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let top = scored.iter().take(k).map(|&(v, id)| (id, v)).collect();
    (logsumexp, top)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_logprobs_topk_single_row() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let n: usize = 248320; // Qwen3.6 vocab
    let k: usize = 5;

    // Deterministic pseudo-random logits with a couple of clear peaks.
    let mut logits: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.000_137).sin() * 3.0))
        .collect();
    logits[12345] = 20.0;
    logits[200_000] = 18.5;
    logits[99] = 17.0;

    let (cpu_lse, cpu_top) = cpu_log_softmax_topk(&logits, k);

    let d_logits = gpu.alloc::<f32>(n).expect("alloc");
    d_logits.copy_from_host(&logits).expect("h2d");
    let d_lse = gpu.alloc::<f32>(1).expect("alloc");
    let d_ids = gpu.alloc::<i32>(k).expect("alloc");
    let d_top = gpu.alloc::<f32>(k).expect("alloc");

    let rc = unsafe {
        elementwise::laiath_logprobs_topk_rows(
            d_logits.as_ptr(), n as i32, /* eos_id */ 0, /* mask_eos */ 0,
            k as i32, d_lse.as_mut_ptr(), d_ids.as_mut_ptr(), d_top.as_mut_ptr(),
            /* m */ 1,
        )
    };
    assert_eq!(rc, 0, "logprobs kernel failed");

    let mut lse = [0.0f32; 1];
    let mut ids = vec![0i32; k];
    let mut top = vec![0.0f32; k];
    d_lse.copy_to_host(&mut lse).expect("d2h");
    d_ids.copy_to_host(&mut ids).expect("d2h");
    d_top.copy_to_host(&mut top).expect("d2h");

    assert!(lse[0].is_finite(), "logsumexp must be finite, got {}", lse[0]);
    let lse_err = (lse[0] - cpu_lse).abs();
    println!("logsumexp: GPU={:.6} CPU={:.6} err={:.2e}", lse[0], cpu_lse, lse_err);
    assert!(lse_err < 1e-2, "logsumexp error {lse_err} exceeds threshold");

    for j in 0..k {
        println!(
            "top[{j}]: GPU id={} logit={:.4} | CPU id={} logit={:.4}",
            ids[j], top[j], cpu_top[j].0, cpu_top[j].1
        );
        assert_eq!(ids[j] as u32, cpu_top[j].0, "top[{j}] id mismatch");
        assert!((top[j] - cpu_top[j].1).abs() < 1e-3, "top[{j}] logit mismatch");
    }
    println!("*** PASS (single row) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_logprobs_topk_batched_rows() {
    let gpu = GpuDevice::init().expect("GPU init");

    let n: usize = 248320;
    let k: usize = 8;
    let m: usize = 3;

    // Distinct peaks per row so the per-row argmax differs.
    let mut logits = vec![0.0f32; m * n];
    for row in 0..m {
        for i in 0..n {
            logits[row * n + i] = ((i as f32 * 0.000_091 + row as f32).cos()) * 2.0;
        }
        logits[row * n + (1000 + row * 5000)] = 25.0 + row as f32;
        logits[row * n + (50_000 + row * 1000)] = 22.0;
    }

    let d_logits = gpu.alloc::<f32>(m * n).expect("alloc");
    d_logits.copy_from_host(&logits).expect("h2d");
    let d_lse = gpu.alloc::<f32>(m).expect("alloc");
    let d_ids = gpu.alloc::<i32>(m * k).expect("alloc");
    let d_top = gpu.alloc::<f32>(m * k).expect("alloc");

    let rc = unsafe {
        elementwise::laiath_logprobs_topk_rows(
            d_logits.as_ptr(), n as i32, 0, 0, k as i32,
            d_lse.as_mut_ptr(), d_ids.as_mut_ptr(), d_top.as_mut_ptr(), m as i32,
        )
    };
    assert_eq!(rc, 0, "batched logprobs kernel failed");

    let mut lse = vec![0.0f32; m];
    let mut ids = vec![0i32; m * k];
    let mut top = vec![0.0f32; m * k];
    d_lse.copy_to_host(&mut lse).expect("d2h");
    d_ids.copy_to_host(&mut ids).expect("d2h");
    d_top.copy_to_host(&mut top).expect("d2h");

    for row in 0..m {
        let (cpu_lse, cpu_top) = cpu_log_softmax_topk(&logits[row * n..(row + 1) * n], k);
        let lse_err = (lse[row] - cpu_lse).abs();
        println!("row {row}: logsumexp GPU={:.6} CPU={:.6} err={:.2e}", lse[row], cpu_lse, lse_err);
        assert!(lse_err < 1e-2, "row {row} logsumexp error {lse_err}");
        for j in 0..k {
            assert_eq!(ids[row * k + j] as u32, cpu_top[j].0, "row {row} top[{j}] id mismatch");
            assert!(
                (top[row * k + j] - cpu_top[j].1).abs() < 1e-3,
                "row {row} top[{j}] logit mismatch"
            );
        }
    }
    println!("*** PASS (batched {m} rows) ***");
}

/// DFlash2 decode shape (`m=7` = block_size-1 drafts, `k=16` = selector_top_k,
/// `n=248320` = Qwen3.8 vocab) with DELIBERATE exact-value ties, including one
/// straddling the k-th boundary where the lower index must win the last slot.
///
/// This shape exercises the full-workgroup tree merge: `m=7` rows, `k=16`
/// passes, ties placed both cross-lane (`idx % 256` differs, so the tie is
/// resolved by the SLM tree) and same-lane (`idx % 256` equal, resolved by the
/// per-lane insertion sort).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_logprobs_topk_dflash2_shape_with_ties() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let n: usize = 248_320; // Qwen3.8 vocab
    let k: usize = 16; // DFlash2 selector_top_k
    let m: usize = 7; // DFlash2 drafts = block_size - 1

    // (index, value) peaks, in strict (value desc, index asc) order EXCEPT the
    // 17.0 pair, which is deliberately listed high-index-first so the
    // tie-break (not the listing order) decides the k-th slot.
    //
    // Ties:
    //   20.0 @ {41110, 45221}   -> lanes 150 / 165  : CROSS-lane tie (mid list)
    //   19.0 @ {49152, 100096}  -> lane 0 / lane 0  : SAME-lane tie
    //   17.0 @ {200000, 150000} -> lanes 64 / 240   : CROSS-lane tie AT the
    //                              k-th boundary; 150000 must take j=15 and
    //                              200000 must be EXCLUDED from the top-16.
    const PEAKS: [(usize, f32); 20] = [
        (1_000, 30.0),
        (5_011, 29.0),
        (9_022, 28.0),
        (13_033, 27.0),
        (17_044, 26.0),
        (21_055, 25.0),
        (25_066, 24.0),
        (29_077, 23.0),
        (33_088, 22.0),
        (37_099, 21.0),
        (41_110, 20.0),
        (45_221, 20.0),
        (49_152, 19.0),
        (100_096, 19.0),
        (53_000, 18.0),
        (200_000, 17.0),
        (150_000, 17.0),
        (60_000, 12.0),
        (64_000, 11.0),
        (68_000, 10.0),
    ];

    // Per-row index shift is a multiple of WG(256) so every tie pair keeps its
    // lane relationship (congruent-mod-256 stays congruent) across all rows.
    let shift = |row: usize| row * 256;

    let mut logits = vec![0.0f32; m * n];
    for row in 0..m {
        for i in 0..n {
            // Base band is within [-3, 3] — strictly below every planted peak.
            logits[row * n + i] = ((i as f32 * 0.000_137 + row as f32).sin()) * 3.0;
        }
        for &(idx, v) in PEAKS.iter() {
            logits[row * n + idx + shift(row)] = v;
        }
    }

    // Expected top-16 ids per the (value desc, index asc) total order.
    let expected_unshifted: [usize; 16] = [
        1_000, 5_011, 9_022, 13_033, 17_044, 21_055, 25_066, 29_077, 33_088,
        37_099, 41_110, 45_221, 49_152, 100_096, 53_000,
        150_000, // tie-break winner at the k-th slot (< 200000)
    ];

    let d_logits = gpu.alloc::<f32>(m * n).expect("alloc");
    d_logits.copy_from_host(&logits).expect("h2d");
    let d_lse = gpu.alloc::<f32>(m).expect("alloc");
    let d_ids = gpu.alloc::<i32>(m * k).expect("alloc");
    let d_top = gpu.alloc::<f32>(m * k).expect("alloc");

    let rc = unsafe {
        elementwise::laiath_logprobs_topk_rows(
            d_logits.as_ptr(), n as i32, 0, 0, k as i32,
            d_lse.as_mut_ptr(), d_ids.as_mut_ptr(), d_top.as_mut_ptr(), m as i32,
        )
    };
    assert_eq!(rc, 0, "dflash2-shape logprobs kernel failed");

    let mut lse = vec![0.0f32; m];
    let mut ids = vec![0i32; m * k];
    let mut top = vec![0.0f32; m * k];
    d_lse.copy_to_host(&mut lse).expect("d2h");
    d_ids.copy_to_host(&mut ids).expect("d2h");
    d_top.copy_to_host(&mut top).expect("d2h");

    for row in 0..m {
        // 1) Against the independent CPU log-softmax + total-order sort.
        let (cpu_lse, cpu_top) = cpu_log_softmax_topk(&logits[row * n..(row + 1) * n], k);
        let lse_err = (lse[row] - cpu_lse).abs();
        println!("row {row}: logsumexp GPU={:.6} CPU={:.6} err={:.2e}", lse[row], cpu_lse, lse_err);
        assert!(lse_err < 1e-2, "row {row} logsumexp error {lse_err}");
        for j in 0..k {
            assert_eq!(
                ids[row * k + j] as usize, cpu_top[j].0 as usize,
                "row {row} top[{j}] id mismatch (GPU {} vs CPU {})",
                ids[row * k + j], cpu_top[j].0
            );
        }

        // 2) Against the EXACT hand-derived expected ids/order + bit-exact
        //    logit values (peaks are exactly representable in f32).
        for j in 0..k {
            let want_id = expected_unshifted[j] + shift(row);
            let want_v = PEAKS.iter().find(|&&(i, _)| i == expected_unshifted[j]).unwrap().1;
            assert_eq!(
                ids[row * k + j] as usize, want_id,
                "row {row} top[{j}]: expected id {want_id}, got {}", ids[row * k + j]
            );
            assert_eq!(
                top[row * k + j], want_v,
                "row {row} top[{j}]: expected logit {want_v}, got {}", top[row * k + j]
            );
        }

        // 3) The boundary-tie loser must NOT appear anywhere in the top-16.
        let loser = (200_000 + shift(row)) as i32;
        assert!(
            !ids[row * k..(row + 1) * k].contains(&loser),
            "row {row}: tie loser id {loser} leaked into the top-{k}"
        );
    }
    println!("*** PASS (DFlash2 shape m={m} k={k} n={n}, exact ties) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}

/// S1/perf t267: `laiath_topk_rows_k16` ids/logits are BIT-IDENTICAL to
/// `laiath_logprobs_topk_rows(mask_eos = 0, k = 16)` (DFlash2 draft selector).
/// Rows (vocab 248320, plus odd sizes): random logits; heavy ties (quantized
/// values, so equal values break by index across chunk boundaries); +0.0 / -0.0
/// ties; NaN and -inf entries (never candidates); +inf; a row with only 5
/// eligible entries (the (-1, -inf) slot and the unwritten tail must match);
/// n smaller than 16; and a top-16 concentrated in one chunk. Each call is
/// repeated (R2R bit-identical). k != 16 returns 1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_topk_rows_k16_matches_logprobs_topk() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    const K: usize = 16;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move || {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        ((seed >> 11) as f64 / (1u64 << 53) as f64) as f32
    };
    let mk = |n: usize, kind: usize, rnd: &mut dyn FnMut() -> f32| -> Vec<f32> {
        let mut v: Vec<f32> = (0..n).map(|_| rnd() * 20.0 - 10.0).collect();
        match kind {
            0 => {}
            1 => { for x in v.iter_mut() { *x = (*x * 0.5).round(); } }           // heavy ties
            2 => { for (i, x) in v.iter_mut().enumerate() { *x = if i % 3 == 0 { 0.0 } else if i % 3 == 1 { -0.0 } else { -1.0 - *x * *x }; } }
            3 => { for (i, x) in v.iter_mut().enumerate() { if i % 7 == 0 { *x = f32::NAN; } if i % 11 == 0 { *x = f32::NEG_INFINITY; } } v[n / 2] = f32::INFINITY; v[n - 1] = f32::INFINITY; }
            4 => { for x in v.iter_mut() { *x = f32::NEG_INFINITY; } for j in 0..5 { v[(j * 7919) % n] = j as f32; } v[3] = f32::NAN; }
            5 => { for x in v.iter_mut() { *x -= 100.0; } for j in 0..40 { v[1000 + j] = 50.0 + (j % 4) as f32; } }
            _ => unreachable!(),
        }
        v
    };
    // (n, kinds) — each "row set" is launched as one m-row call.
    let sets: Vec<(usize, Vec<usize>)> = vec![
        (248320, vec![0, 1, 2, 3, 4, 5, 0]),
        (151_936, vec![1, 0, 3]),
        (1000, vec![0, 1, 4]),
        (37, vec![0, 1]),
        (9, vec![0]),
    ];
    let run = |logits: &[f32], n: usize, m: usize, newk: bool| -> (Vec<i32>, Vec<u32>) {
        let d_l = gpu.alloc::<f32>(logits.len()).expect("alloc");
        d_l.copy_from_host(logits).expect("h2d");
        let d_lse = gpu.alloc::<f32>(m).expect("alloc");
        let d_ids = gpu.alloc::<i32>(m * K).expect("alloc");
        let d_val = gpu.alloc::<f32>(m * K).expect("alloc");
        // Poison so unwritten slots compare too.
        d_ids.copy_from_host(&vec![0x7EAD_BEEFi32; m * K]).expect("h2d");
        d_val.copy_from_host(&vec![f32::from_bits(0x7FC0_1234); m * K]).expect("h2d");
        let rc = unsafe {
            if newk {
                elementwise::laiath_topk_rows_k16(d_l.as_ptr(), n as i32, K as i32, d_ids.as_mut_ptr(), d_val.as_mut_ptr(), m as i32)
            } else {
                elementwise::laiath_logprobs_topk_rows(d_l.as_ptr(), n as i32, 0, 0, K as i32, d_lse.as_mut_ptr(), d_ids.as_mut_ptr(), d_val.as_mut_ptr(), m as i32)
            }
        };
        assert_eq!(rc, 0, "kernel rc (new={newk})");
        gpu.sync();
        let mut ids = vec![0i32; m * K];
        let mut val = vec![0f32; m * K];
        d_ids.copy_to_host(&mut ids).expect("d2h");
        d_val.copy_to_host(&mut val).expect("d2h");
        (ids, val.iter().map(|x| x.to_bits()).collect())
    };
    for (si, (n, kinds)) in sets.iter().enumerate() {
        let m = kinds.len();
        let mut logits = Vec::with_capacity(n * m);
        for &kd in kinds { logits.extend(mk(*n, kd, &mut rnd)); }
        let (oi, ov) = run(&logits, *n, m, false);
        let (ni, nv) = run(&logits, *n, m, true);
        let (ri, rv) = run(&logits, *n, m, true);
        println!("TOPK16 set {si} n={n} m={m}: ids equal={} vals equal={} repeat equal={}  row0 ids={:?}",
                 oi == ni, ov == nv, (ni == ri && nv == rv), &ni[..K]);
        for r in 0..m {
            assert_eq!(&ni[r * K..(r + 1) * K], &oi[r * K..(r + 1) * K], "set {si} row {r} (kind {}) ids differ", kinds[r]);
            assert_eq!(&nv[r * K..(r + 1) * K], &ov[r * K..(r + 1) * K], "set {si} row {r} (kind {}) value bits differ", kinds[r]);
        }
        assert!(ni == ri && nv == rv, "set {si}: repeat launch differs");
    }
    let d = gpu.alloc::<f32>(64).expect("alloc");
    let di = gpu.alloc::<i32>(64).expect("alloc");
    let rc = unsafe { elementwise::laiath_topk_rows_k16(d.as_ptr(), 64, 8, di.as_mut_ptr(), d.as_mut_ptr(), 1) };
    assert_eq!(rc, 1, "k != 16 must return 1");
    println!("*** PASS test_topk_rows_k16_matches_logprobs_topk ***");
}
