// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT: HD=256 bf16io paged SDP with `is_causal = 0` (bidirectional prompt attention for
//! "Instant" models such as the v1.1 0.8B Instant decision model: 8 Q heads / 2 KV heads).
//! Whole-prompt shape q_len == kv_len, including prompts below the 64-row tile the causal
//! path never routed here. Asserts per-row cosine against a CPU f32 reference with NO mask, and
//! that the same inputs with `is_causal = 1` are clearly different (the flag takes effect).
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl \
//!     --test sdp_hd256_noncausal_paged_ult -- --nocapture --test-threads=1
#![cfg(feature = "sycl")]

use laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16io_causal_paged;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 256;
const N_KV: usize = 2;
const N_Q: usize = 8;

fn f32_to_bf16_round(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// CPU f32 reference: GQA SDP, every Q row attends to ALL kv rows [0, kv_len).
fn cpu_ref_noncausal(q: &[f32], k: &[f32], v: &[f32], q_len: usize, kv_len: usize) -> Vec<f32> {
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let grp = N_Q / N_KV;
    let mut out = vec![0.0f32; q_len * N_Q * HEAD_DIM];
    for i in 0..q_len {
        for hq in 0..N_Q {
            let hkv = hq / grp;
            let qoff = (i * N_Q + hq) * HEAD_DIM;
            let mut scores = vec![0.0f32; kv_len];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..kv_len {
                let koff = (j * N_KV + hkv) * HEAD_DIM;
                let s: f32 = (0..HEAD_DIM).map(|d| q[qoff + d] * k[koff + d]).sum::<f32>() * scale;
                scores[j] = s;
                mx = mx.max(s);
            }
            let mut denom = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - mx).exp();
                denom += *s;
            }
            for d in 0..HEAD_DIM {
                let acc: f32 = (0..kv_len).map(|j| scores[j] * v[(j * N_KV + hkv) * HEAD_DIM + d]).sum();
                out[qoff + d] = acc / denom;
            }
        }
    }
    out
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 { f64::NAN } else { dot / (na.sqrt() * nb.sqrt()) }
}

/// Runs the paged kernel (identity block table) and returns the bf16 output as f32.
fn run_paged(gpu: &GpuDevice, qb: &[u16], kb: &[u16], vb: &[u16], len: usize, is_causal: i32) -> Vec<f32> {
    let page_size = 64usize;
    let n_blocks = len.div_ceil(page_size);
    let per_row = N_KV * HEAD_DIM;
    let mut kpool = vec![0u16; n_blocks * page_size * per_row];
    let mut vpool = vec![0u16; n_blocks * page_size * per_row];
    kpool[..kb.len()].copy_from_slice(kb);
    vpool[..vb.len()].copy_from_slice(vb);
    // Reverse block table so a wrong page walk cannot pass by accident.
    let block_table: Vec<i32> = (0..n_blocks as i32).rev().collect();
    let mut kscat = vec![0u16; kpool.len()];
    let mut vscat = vec![0u16; vpool.len()];
    let per_page = page_size * per_row;
    for lp in 0..n_blocks {
        let pp = block_table[lp] as usize;
        kscat[pp * per_page..(pp + 1) * per_page].copy_from_slice(&kpool[lp * per_page..(lp + 1) * per_page]);
        vscat[pp * per_page..(pp + 1) * per_page].copy_from_slice(&vpool[lp * per_page..(lp + 1) * per_page]);
    }
    let d_q = gpu.alloc::<u16>(qb.len()).unwrap();
    let d_kp = gpu.alloc::<u16>(kscat.len()).unwrap();
    let d_vp = gpu.alloc::<u16>(vscat.len()).unwrap();
    let d_bt = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_q.copy_from_host(qb).unwrap();
    d_kp.copy_from_host(&kscat).unwrap();
    d_vp.copy_from_host(&vscat).unwrap();
    d_bt.copy_from_host(&block_table).unwrap();
    let alpha = vec![1.0f32; N_Q * HEAD_DIM];
    let d_alpha = gpu.alloc::<f32>(alpha.len()).unwrap();
    d_alpha.copy_from_host(&alpha).unwrap();
    let d_o = gpu.alloc::<u16>(len * N_Q * HEAD_DIM).unwrap();
    let rc = unsafe {
        laiath_esimd_sdp_hd256_bf16io_causal_paged(
            d_q.as_ptr(), d_o.as_mut_ptr(), d_alpha.as_ptr(),
            len as i32, len as i32, N_Q as i32, N_KV as i32, is_causal,
            d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
            page_size as i32, n_blocks as i32, 0,
            n_blocks as i32,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "paged kernel rc={rc} (len={len}, is_causal={is_causal})");
    let mut ob = vec![0u16; len * N_Q * HEAD_DIM];
    d_o.copy_to_host(&mut ob).unwrap();
    ob.iter().map(|&b| bf16_to_f32(b)).collect()
}

#[test]
fn sdp_hd256_paged_noncausal_matches_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    let row = N_Q * HEAD_DIM;
    for &len in &[8usize, 20, 43, 63, 64, 65, 100, 300, 1000] {
        let qb: Vec<u16> = (0..len * N_Q * HEAD_DIM).map(|i| f32_to_bf16_round(((i as f32) * 0.017).cos() * 0.5)).collect();
        let kb: Vec<u16> = (0..len * N_KV * HEAD_DIM).map(|i| f32_to_bf16_round(((i as f32) * 0.013).sin() * 0.5)).collect();
        let vb: Vec<u16> = (0..len * N_KV * HEAD_DIM).map(|i| f32_to_bf16_round(((i as f32) * 0.011).cos() * 0.5)).collect();
        let q: Vec<f32> = qb.iter().map(|&b| bf16_to_f32(b)).collect();
        let k: Vec<f32> = kb.iter().map(|&b| bf16_to_f32(b)).collect();
        let v: Vec<f32> = vb.iter().map(|&b| bf16_to_f32(b)).collect();
        let want = cpu_ref_noncausal(&q, &k, &v, len, len);

        let got = run_paged(&gpu, &qb, &kb, &vb, len, 0);
        let mut worst = 1.0f64;
        for r in 0..len {
            worst = worst.min(cos(&got[r * row..(r + 1) * row], &want[r * row..(r + 1) * row]));
        }
        println!("len={len:>5}: non-causal worst-row cos {worst:.5}, all {:.5}", cos(&got, &want));
        assert!(worst > 0.999, "non-causal kernel vs CPU ref: len={len} worst-row cos {worst}");

        // Negative control: the causal flag on the same inputs must differ from the no-mask reference.
        if len >= 20 {
            let causal = run_paged(&gpu, &qb, &kb, &vb, len, 1);
            let all = cos(&causal, &want);
            println!("          causal-vs-noncausal-ref all cos {all:.5} (must be < 0.999)");
            assert!(all < 0.999, "is_causal=1 output unexpectedly equals the no-mask reference (len={len})");
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
