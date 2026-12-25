// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT: HD=128 bf16 causal flash prefill (`sdp_hd128_bf16_causal_lgrf.cpp`), the
//! fast tier for Llama-arch MiniCPM5-2B (16 Q heads / 2 KV heads, GQA 8:1).
//!
//! Cases:
//!   * paged kernel (scrambled block table, page 64, extra pool blocks) vs a CPU f32
//!     causal oracle (bf16-rounded inputs), whole prompt and chunked
//!     (`q_len < kv_len`), worst-row cosine >= 0.9999;
//!   * non-causal mode and the causal mask;
//!   * argument rejection (rc = -1, nothing launched);
//!   * a 16384-token chunked case (long context) vs the oracle.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test sdp_hd128_bf16_causal_ult -- --nocapture --test-threads=1
#![cfg(feature = "sycl")]

use laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf;
use laiath_kernels::gpu::GpuDevice;

const HD: usize = 128;
const N_Q: usize = 16;
const N_KV: usize = 2;
const PAGE: usize = 64;
const COS_MIN: f64 = 0.9999;

fn f32_to_bf16_round(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Deterministic bf16 pattern with per-element variation (no row is constant).
fn pattern(n: usize, f1: f32, f2: f32, amp: f32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = i as f32;
            f32_to_bf16_round(((x * f1).sin() + 0.5 * (x * f2 + 1.3).cos()) * amp)
        })
        .collect()
}

/// CPU f32 oracle. Q row i is at absolute position `kv_len - q_len + i` and attends
/// KV[0 ..= that position] when `causal`. Parallel over Q rows.
fn cpu_ref(q: &[f32], k: &[f32], v: &[f32], q_len: usize, kv_len: usize, causal: bool) -> Vec<f32> {
    let scale = 1.0f32 / (HD as f32).sqrt();
    let grp = N_Q / N_KV;
    let off = kv_len - q_len;
    let row = N_Q * HD;
    let mut out = vec![0.0f32; q_len * row];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(32);
    let rows_per = q_len.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(rows_per * row).enumerate() {
            s.spawn(move || {
                let mut scores = vec![0.0f32; kv_len];
                for (li, orow) in chunk.chunks_mut(row).enumerate() {
                    let i = ci * rows_per + li;
                    let end = if causal { off + i + 1 } else { kv_len };
                    for hq in 0..N_Q {
                        let hkv = hq / grp;
                        let qo = (i * N_Q + hq) * HD;
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..end {
                            let ko = (j * N_KV + hkv) * HD;
                            let mut acc = 0.0f32;
                            for d in 0..HD {
                                acc += q[qo + d] * k[ko + d];
                            }
                            scores[j] = acc * scale;
                            mx = mx.max(scores[j]);
                        }
                        let mut denom = 0.0f32;
                        for s in scores[..end].iter_mut() {
                            *s = (*s - mx).exp();
                            denom += *s;
                        }
                        let o = &mut orow[hq * HD..(hq + 1) * HD];
                        o.iter_mut().for_each(|x| *x = 0.0);
                        for j in 0..end {
                            let vo = (j * N_KV + hkv) * HD;
                            let w = scores[j];
                            for d in 0..HD {
                                o[d] += w * v[vo + d];
                            }
                        }
                        o.iter_mut().for_each(|x| *x /= denom);
                    }
                }
            });
        }
    });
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

/// Worst per-(row, head) cosine and max |diff|; NaN anywhere fails.
fn worst_cos(got: &[f32], want: &[f32]) -> (f64, f32) {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|x| x.is_finite()), "kernel output has a non-finite value");
    let mut worst = 1.0f64;
    let mut maxd = 0.0f32;
    for (g, w) in got.chunks(HD).zip(want.chunks(HD)) {
        let c = cos(g, w);
        if c.is_nan() || c < worst { worst = c; }
        for (x, y) in g.iter().zip(w) { maxd = maxd.max((x - y).abs()); }
    }
    (worst, maxd)
}

struct Inputs { qb: Vec<u16>, kb: Vec<u16>, vb: Vec<u16>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32> }

/// `dc`: add a per-channel offset to V so the attention output does not average to
/// ~0 over long KV (a near-zero output vector makes cosine measure only rounding
/// noise). The mask-effect negative control uses `dc = false`.
fn inputs_dc(q_len: usize, kv_len: usize, dc: bool) -> Inputs {
    let qb = pattern(q_len * N_Q * HD, 0.0173, 0.0071, 1.2);
    let kb = pattern(kv_len * N_KV * HD, 0.0131, 0.0057, 1.2);
    let mut vb = pattern(kv_len * N_KV * HD, 0.0113, 0.0039, 1.0);
    if dc {
        for (i, x) in vb.iter_mut().enumerate() {
            let off = 0.25 * ((i % HD) % 7) as f32 - 0.75;
            *x = f32_to_bf16_round(bf16_to_f32(*x) * 0.5 + off);
        }
    }
    let q = qb.iter().map(|&b| bf16_to_f32(b)).collect();
    let k = kb.iter().map(|&b| bf16_to_f32(b)).collect();
    let v = vb.iter().map(|&b| bf16_to_f32(b)).collect();
    Inputs { qb, kb, vb, q, k, v }
}

fn inputs(q_len: usize, kv_len: usize) -> Inputs {
    inputs_dc(q_len, kv_len, true)
}

fn alpha_ones(gpu: &GpuDevice) -> laiath_kernels::gpu::DeviceBuffer<f32> {
    let a = vec![1.0f32; N_Q * HD];
    let d = gpu.alloc::<f32>(a.len()).unwrap();
    d.copy_from_host(&a).unwrap();
    d
}

/// Paged run: logical page p lives in physical block `perm[p]` of a pool that has
/// `extra` more blocks than needed (filled with a large finite value so a wrong page
/// walk is visible); the block table has `n_bt` entries (> logical, tail = -1).
fn run_paged(gpu: &GpuDevice, inp: &Inputs, q_len: usize, kv_len: usize, causal: i32) -> Vec<f32> {
    let per_row = N_KV * HD;
    let per_page = PAGE * per_row;
    let n_logical = kv_len.div_ceil(PAGE);
    let extra = 3usize;
    let n_phys = n_logical + extra;
    // Scrambled mapping: logical p -> physical (p * 5 + 2) mod n_phys made a permutation
    // by walking unused slots.
    let mut used = vec![false; n_phys];
    let mut perm = Vec::with_capacity(n_logical);
    for p in 0..n_logical {
        let mut b = (p * 5 + 2) % n_phys;
        while used[b] { b = (b + 1) % n_phys; }
        used[b] = true;
        perm.push(b as i32);
    }
    let n_bt = n_logical + 4;
    let mut bt = perm.clone();
    bt.resize(n_bt, -1);
    let poison = f32_to_bf16_round(37.0);
    let mut kpool = vec![poison; n_phys * per_page];
    let mut vpool = vec![poison; n_phys * per_page];
    for p in 0..n_logical {
        let dst = perm[p] as usize * per_page;
        // Zero the whole page first (engine pool is zero-initialised), then copy the
        // valid rows of this logical page.
        kpool[dst..dst + per_page].fill(0);
        vpool[dst..dst + per_page].fill(0);
        let rows = (kv_len - p * PAGE).min(PAGE);
        let src = p * per_page;
        kpool[dst..dst + rows * per_row].copy_from_slice(&inp.kb[src..src + rows * per_row]);
        vpool[dst..dst + rows * per_row].copy_from_slice(&inp.vb[src..src + rows * per_row]);
    }
    let d_q = gpu.alloc::<u16>(inp.qb.len()).unwrap();
    let d_kp = gpu.alloc::<u16>(kpool.len()).unwrap();
    let d_vp = gpu.alloc::<u16>(vpool.len()).unwrap();
    let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
    d_q.copy_from_host(&inp.qb).unwrap();
    d_kp.copy_from_host(&kpool).unwrap();
    d_vp.copy_from_host(&vpool).unwrap();
    d_bt.copy_from_host(&bt).unwrap();
    let d_a = alpha_ones(gpu);
    let d_o = gpu.alloc::<u16>(q_len * N_Q * HD).unwrap();
    let rc = unsafe {
        laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(
            d_q.as_ptr(), d_o.as_mut_ptr(), d_a.as_ptr(),
            q_len as i32, kv_len as i32, N_Q as i32, N_KV as i32, causal,
            d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
            PAGE as i32, n_bt as i32, 0, n_phys as i32)
    };
    gpu.sync();
    assert_eq!(rc, 0, "paged hd128 rc={rc} q_len={q_len} kv_len={kv_len}");
    let mut ob = vec![0u16; q_len * N_Q * HD];
    d_o.copy_to_host(&mut ob).unwrap();
    ob.iter().map(|&b| bf16_to_f32(b)).collect()
}

/// (q_len, kv_len): whole prompts (q == kv) incl. partial Q blocks / KV chunks / pages,
/// and chunked-prefill shapes (q < kv) at page- and chunk-unaligned offsets.
const SHAPES: &[(usize, usize)] = &[
    (1, 1), (7, 7), (16, 16), (63, 63), (64, 64), (100, 100), (128, 128), (129, 129),
    (255, 255), (300, 300), (1000, 1000),
    (1, 513), (64, 200), (77, 4173), (256, 1300), (512, 2048),
];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_paged_matches_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &(q_len, kv_len) in SHAPES {
        let inp = inputs(q_len, kv_len);
        let want = cpu_ref(&inp.q, &inp.k, &inp.v, q_len, kv_len, true);
        let paged = run_paged(&gpu, &inp, q_len, kv_len, 1);
        let (cp, dp) = worst_cos(&paged, &want);
        println!("q_len={q_len:>5} kv_len={kv_len:>5}: paged worst cos {cp:.6} maxd {dp:.4}");
        assert!(cp >= COS_MIN, "paged vs oracle q_len={q_len} kv_len={kv_len}: worst cos {cp}");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_noncausal_and_mask_takes_effect() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &len in &[20usize, 129, 300] {
        let inp = inputs(len, len);
        let want_nc = cpu_ref(&inp.q, &inp.k, &inp.v, len, len, false);
        let nc = run_paged(&gpu, &inp, len, len, 0);
        let (c, _) = worst_cos(&nc, &want_nc);
        println!("len={len}: non-causal worst cos {c:.6}");
        assert!(c >= COS_MIN, "non-causal len={len}: worst cos {c}");
        let inp0 = inputs_dc(len, len, false);
        let want_nc0 = cpu_ref(&inp0.q, &inp0.k, &inp0.v, len, len, false);
        let causal = run_paged(&gpu, &inp0, len, len, 1);
        let all = cos(&causal, &want_nc0);
        println!("          causal-vs-noncausal-oracle cos {all:.5} (must be < 0.9999)");
        assert!(all < COS_MIN, "is_causal=1 equals the no-mask oracle (len={len})");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_rejects_bad_arguments() {
    let gpu = GpuDevice::init().expect("GPU init");
    let d = gpu.alloc::<u16>(64 * N_Q * HD).unwrap();
    let d_a = alpha_ones(&gpu);
    let d_bt = gpu.alloc::<i32>(4).unwrap();
    d_bt.copy_from_host(&[0, 1, 2, 3]).unwrap();
    let paged = |kv_len: i32, page: i32, nbs: i32| unsafe {
        laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(
            d.as_ptr(), d.as_mut_ptr(), d_a.as_ptr(), 16, kv_len, 16, 2, 1,
            d.as_ptr(), d.as_ptr(), d_bt.as_ptr(), page, nbs, 0, 4)
    };
    assert_eq!(paged(64, 24, 4), -1, "page_size not a multiple of 16 must be rejected");
    assert_eq!(paged(300, 64, 4), -1, "kv_len past the block table must be rejected");
    assert_eq!(paged(64, 64, 0), -1, "n_blocks_per_session 0 must be rejected");
    gpu.sync();
    println!("argument rejection: PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_paged_long_context_chunk_matches_oracle() {
    // Last 128-row chunk of a 16384-token prompt (history 16256 tokens, 256 pages).
    let gpu = GpuDevice::init().expect("GPU init");
    let (q_len, kv_len) = (128usize, 16384usize);
    let inp = inputs(q_len, kv_len);
    let want = cpu_ref(&inp.q, &inp.k, &inp.v, q_len, kv_len, true);
    let got = run_paged(&gpu, &inp, q_len, kv_len, 1);
    let (c, d) = worst_cos(&got, &want);
    println!("long chunk q_len={q_len} kv_len={kv_len}: paged worst cos {c:.6} maxd {d:.4}");
    assert!(c >= COS_MIN, "long chunk worst cos {c}");
    // Diagnostic (no gate): the zero-mean V pattern averages to ~0 over 16384 rows;
    // print the oracle RMS next to the max abs diff to show the cosine there is
    // rounding noise on a near-zero vector, not a wrong attention weight.
    let inp0 = inputs_dc(q_len, kv_len, false);
    let want0 = cpu_ref(&inp0.q, &inp0.k, &inp0.v, q_len, kv_len, true);
    let got0 = run_paged(&gpu, &inp0, q_len, kv_len, 1);
    let (c0, d0) = worst_cos(&got0, &want0);
    let rms0 = (want0.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / want0.len() as f64).sqrt();
    println!("  zero-mean V diag: worst cos {c0:.4} maxd {d0:.2e} oracle rms {rms0:.2e}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
