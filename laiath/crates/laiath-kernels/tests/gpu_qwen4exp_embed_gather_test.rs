// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KG1 UK1 (task 12-11-qwen38-flash-iq2-mtp, plan.md 34.5): `laiath_dequant_gather_rows_iq4_xs` on the REAL
//! Qwen3.8-Flash-Next IQ2_XS `token_embd.weight` (IQ4_XS, [2560, 248320]): every one of the 248320 rows,
//! gathered on the device in chunks of 16384 rows (ids permuted inside each chunk, so the gather walks
//! non-contiguous rows), must be BITWISE equal to `laiath_model::dequant_ref::dequant_row(23)`, which is
//! exactly what the host `embed_lookup` IQ4_XS arm computes (engine-base utils.rs:139-150). Also a run-to-run
//! repeat of one chunk and a timing line `KG1-TIME n=<n> ...` at n = 1, 4096, 16384.
//!
//! The synthetic contract test (subnormal d, OOB ids, bad args) is
//! `pytorch_reference_test::test_dequant_gather_rows_iq4_xs_vs_dequant_row`.
//!
//! Run (box with a GPU; LAIATH_Q4E_GGUF = trunk shard 1, which holds token_embd):
//!   LAIATH_Q4E_GGUF=<shard1.gguf> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4exp_embed_gather_test -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: kernel-level numeric parity ULT with no
// workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use laiath_kernels::dequant_q4_0::laiath_dequant_gather_rows_iq4_xs;
use laiath_kernels::gpu::GpuDevice;

const CHUNK: usize = 16384;

/// Host oracle rows for `ids`, split over threads (each row is the same `dequant_row(23)` call).
fn host_rows(tensor: &[u8], rb: usize, hidden: usize, ids: &[i32]) -> Vec<f32> {
    let mut out = vec![0f32; ids.len() * hidden];
    let nth = std::thread::available_parallelism().map_or(8, |n| n.get()).min(32);
    let per = ids.len().div_ceil(nth).max(1);
    std::thread::scope(|sc| {
        for (o, ch) in out.chunks_mut(per * hidden).zip(ids.chunks(per)) {
            sc.spawn(move || {
                for (t, &id) in ch.iter().enumerate() {
                    let id = id as usize;
                    laiath_model::dequant_ref::dequant_row(23, &tensor[id * rb..(id + 1) * rb], &mut o[t * hidden..(t + 1) * hidden])
                        .expect("dequant_row");
                }
            });
        }
    });
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "needs LAIATH_Q4E_GGUF (Qwen3.8-Flash-Next IQ2_XS shard 1) and a GPU; run via --ignored"]
fn kg1_gather_rows_iq4_xs_all_token_embd_rows_bitwise() {
    let path = std::env::var("LAIATH_Q4E_GGUF").expect("LAIATH_Q4E_GGUF unset (this test never skips)");
    let gguf = laiath_model::gguf::GgufFile::open(&path).expect("open gguf");
    let info = gguf.tensor_info("token_embd.weight").expect("token_embd.weight").clone();
    assert_eq!(info.dtype, 23, "token_embd must be IQ4_XS (23), got {}", info.dtype);
    let hidden = info.dims[0] as usize;
    let vocab = info.dims[1] as usize;
    let (be, bb) = laiath_model::dequant_ref::block_shape(23).expect("block shape");
    assert_eq!(hidden % be, 0);
    let rb = hidden / be * bb;
    let base = gguf.tensor_data_offset(&info);
    let mut tensor = vec![0u8; vocab * rb];
    let mut f = std::fs::File::open(&path).expect("reopen gguf");
    f.seek(SeekFrom::Start(base)).expect("seek");
    f.read_exact(&mut tensor).expect("read token_embd");
    println!("token_embd hidden={hidden} vocab={vocab} bytes={}", tensor.len());
    let n_sub = tensor.chunks_exact(bb).filter(|b| (u16::from_le_bytes([b[0], b[1]]) >> 10) & 0x1f == 0).count();
    println!("KG1-DATA blocks={} d_subnormal_or_zero={n_sub}", tensor.len() / bb);

    let gpu = GpuDevice::init().expect("GPU init");
    let d_w = gpu.alloc::<u8>(tensor.len()).expect("alloc weight");
    d_w.copy_from_host(&tensor).expect("h2d weight");
    let d_ids = gpu.alloc::<i32>(CHUNK).expect("alloc ids");
    let d_dst = gpu.alloc::<f32>(CHUNK * hidden).expect("alloc dst");
    let launch = |ids: &[i32]| {
        d_ids.copy_from_host(ids).expect("h2d ids");
        let rc = unsafe {
            laiath_dequant_gather_rows_iq4_xs(d_w.as_ptr(), d_ids.as_ptr(), ids.len() as i32, d_dst.as_mut_ptr(), hidden as i32, vocab as i32)
        };
        assert_eq!(rc, 0, "gather rc");
    };
    let fetch = |n: usize| -> Vec<f32> {
        gpu.sync();
        let mut v = vec![0f32; CHUNK * hidden];
        d_dst.copy_to_host(&mut v).expect("d2h");
        v.truncate(n * hidden);
        v
    };

    let mut seen = vec![false; vocab];
    let mut ndiff_total = 0usize;
    let mut first_bad: Option<(usize, usize)> = None;
    let mut start = 0usize;
    while start < vocab {
        let len = CHUNK.min(vocab - start);
        // Bijective permutation of [start, start+len): 7919 is prime and does not divide len.
        let ids: Vec<i32> = (0..len).map(|k| (start + (k * 7919) % len) as i32).collect();
        launch(&ids);
        let got = fetch(len);
        let want = host_rows(&tensor, rb, hidden, &ids);
        for (t, &id) in ids.iter().enumerate() {
            seen[id as usize] = true;
            let g = &got[t * hidden..(t + 1) * hidden];
            let w = &want[t * hidden..(t + 1) * hidden];
            let nd = g.iter().zip(w).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            if nd != 0 && first_bad.is_none() {
                first_bad = Some((id as usize, nd));
            }
            ndiff_total += nd;
        }
        if start == 0 {
            // Run-to-run: the same chunk again is bit-identical.
            launch(&ids);
            let again = fetch(len);
            assert!(again.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "chunk 0 repeat differs");
            println!("KG1-R2R chunk=0 rows={len} identical=true");
        }
        start += len;
    }
    let covered = seen.iter().filter(|s| **s).count();
    println!("KG1-ROWS rows={vocab} covered={covered} ndiff={ndiff_total} first_bad={first_bad:?}");
    assert_eq!(covered, vocab, "not every row was gathered");
    assert_eq!(ndiff_total, 0, "device rows differ from dequant_row(23): first {first_bad:?}");

    // Timing: one warm-up, median of 7 (device time incl. launch, ids already on the device).
    let mut s = 0x4B47_5449_4D45_u64;
    for &n in &[1usize, 4096, CHUNK] {
        let ids: Vec<i32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as usize % vocab) as i32
            })
            .collect();
        d_ids.copy_from_host(&ids).expect("h2d ids");
        let one = || {
            let rc = unsafe {
                laiath_dequant_gather_rows_iq4_xs(d_w.as_ptr(), d_ids.as_ptr(), n as i32, d_dst.as_mut_ptr(), hidden as i32, vocab as i32)
            };
            assert_eq!(rc, 0);
        };
        one();
        gpu.sync();
        let mut ts: Vec<f64> = (0..7)
            .map(|_| {
                let t0 = Instant::now();
                one();
                gpu.sync();
                t0.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let us = ts[3];
        let bytes = n as f64 * (hidden as f64 * 4.0 + rb as f64);
        println!("KG1-TIME n={n} hidden={hidden} median_us={us:.1} min_us={:.1} eff_GBps={:.1}", ts[0], bytes / us / 1e3);
    }
    println!("RAN kg1_all_rows rows={vocab} ndiff=0");
}
