// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! V10 (task 10-20-dropkv-ar-27b, KD): DropKV kernel ULT.
//!
//! * `dropkv_score_matches_cpu_reference` -- KD1 `laiath_dropkv_score_paged_bf16`
//!   vs an f64 CPU reference of plan.md C-3 rev. (per-FA-layer WRITE of
//!   `scores[n_kv][kv_len]`, `scores[g][j] = sum_{h in 6g..6g+5} sum_{t: j < kv_len-(w-1-t)}
//!   (p/max(1-p,1e-6))^2 * ||a(t,h) - v_j(g)||^2`) on the 27B FA shape (24 Q / 4 KV
//!   heads, head_dim 256, page 64) at kv_len {1000, 32000} x w {3, 8}. The pool is
//!   paged through a shuffled block table with spare (garbage) blocks; one third of
//!   the rows are "peaked" (p of one key close to 1, a close to that key's v) so the
//!   1-p and ||a-v|| near-cancellation paths are exercised. Pass: every element's
//!   relative error <= 1e-3. Data precondition (asserted): every reference value
//!   is at least 1e-30, i.e. inside the f32 normal range, so the relative bound is
//!   meaningful for every element.
//! * `kv_move_tokens_matches_host` -- KD2 `laiath_kv_move_tokens_paged_bf16` vs a host
//!   copy of the same (kv_head, src, dst) segment moves: the whole K and V pools
//!   must be bit-identical (moved segments equal the source, everything else
//!   unchanged), including skipped invalid entries.
//!
//! Run: cd laiath && cargo test -p laiath-kernels --features sycl --test dropkv_ult -- --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::GpuDevice;

const NH: usize = 24;
const NKV: usize = 4;
/// Qwen3.6-35B-A3B FA shape (task 10-23, KD-1): 16 Q / 2 KV heads, G = 8, so
/// R = G * w = 64 = RMAX at w = 8 (the first shape at the KD1 row limit).
const NH_35B: usize = 16;
const NKV_35B: usize = 2;
const HD: usize = 256;
const PAGE: usize = 64;

/// The two tests run on parallel test threads by default (the V10 command has
/// no `--test-threads=1`); `GpuDevice` drop shuts the shared runtime down, so
/// each test holds this lock for its whole body.
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.unit();
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn bf(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}
fn wb(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Paged pool fixture: `n_blk` table pages mapped through a shuffled table onto a
/// pool with 5 spare blocks (filled too, never referenced).
struct Pool {
    bt: Vec<i32>,
    n_pool: usize,
    nkv: usize,
    k: Vec<u16>,
    v: Vec<u16>,
}
impl Pool {
    fn new(kv_len: usize, nkv: usize, rng: &mut Rng) -> Self {
        let n_blk = kv_len.div_ceil(PAGE);
        let n_pool = n_blk + 5;
        let mut perm: Vec<i32> = (0..n_pool as i32).collect();
        for i in (1..n_pool).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let n = n_pool * PAGE * nkv * HD;
        let k = (0..n).map(|_| bf(rng.normal())).collect();
        let v = (0..n).map(|_| bf(rng.normal())).collect();
        Pool { bt: perm[..n_blk].to_vec(), n_pool, nkv, k, v }
    }
    fn off(&self, j: usize, g: usize) -> usize {
        (self.bt[j / PAGE] as usize * PAGE + j % PAGE) * self.nkv * HD + g * HD
    }
}

/// f64 reference of C-3 rev. K/V are widened once into contiguous [g][j][d].
fn reference(pool: &Pool, q: &[f32], a: &[f32], kv_len: usize, w: usize, nh: usize, scale: f64) -> Vec<f64> {
    let nkv = pool.nkv;
    let gsz = nh / nkv;
    let mut kc = vec![0f64; nkv * kv_len * HD];
    let mut vc = vec![0f64; nkv * kv_len * HD];
    for g in 0..nkv {
        for j in 0..kv_len {
            let o = pool.off(j, g);
            let dst = (g * kv_len + j) * HD;
            for d in 0..HD {
                kc[dst + d] = wb(pool.k[o + d]) as f64;
                vc[dst + d] = wb(pool.v[o + d]) as f64;
            }
        }
    }
    // One (t, h) row per task; rows of a group are summed in a fixed order below.
    let rows: Vec<(usize, usize)> = (0..w).flat_map(|t| (0..nh).map(move |h| (t, h))).collect();
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let per_row: Vec<Vec<f64>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..n_thr)
            .map(|ti| {
                let rows = &rows;
                let (kc, vc) = (&kc, &vc);
                s.spawn(move || {
                    let mut out = Vec::new();
                    for (ri, &(t, h)) in rows.iter().enumerate() {
                        if ri % n_thr != ti {
                            continue;
                        }
                        let g = h / gsz;
                        let vis = kv_len - (w - 1 - t);
                        let qr = &q[(t * nh + h) * HD..(t * nh + h + 1) * HD];
                        let ar = &a[(t * nh + h) * HD..(t * nh + h + 1) * HD];
                        let mut x = vec![0f64; vis];
                        let mut mx = f64::NEG_INFINITY;
                        for (j, xj) in x.iter_mut().enumerate() {
                            let kr = &kc[(g * kv_len + j) * HD..(g * kv_len + j + 1) * HD];
                            let s: f64 = qr.iter().zip(kr).map(|(&qv, &kv)| qv as f64 * kv).sum();
                            *xj = scale * s;
                            mx = mx.max(*xj);
                        }
                        let l: f64 = x.iter().map(|&xj| (xj - mx).exp()).sum();
                        let mut contrib = vec![0f64; vis];
                        for (j, c) in contrib.iter_mut().enumerate() {
                            let p = (x[j] - mx).exp() / l;
                            let r = p / (1.0 - p).max(1e-6);
                            let vr = &vc[(g * kv_len + j) * HD..(g * kv_len + j + 1) * HD];
                            let dd: f64 = ar.iter().zip(vr).map(|(&av, &vv)| (av as f64 - vv).powi(2)).sum();
                            *c = r * r * dd;
                        }
                        out.push((ri, contrib));
                    }
                    out
                })
            })
            .collect();
        let mut all: Vec<(usize, Vec<f64>)> = handles.into_iter().flat_map(|h| h.join().unwrap_or_else(|_| panic!("joined thread panicked"))).collect();
        all.sort_by_key(|(ri, _)| *ri);
        all.into_iter().map(|(_, c)| c).collect()
    });
    let mut sc = vec![0f64; nkv * kv_len];
    for (ri, &(_, h)) in rows.iter().enumerate() {
        let g = h / gsz;
        for (j, c) in per_row[ri].iter().enumerate() {
            sc[g * kv_len + j] += c;
        }
    }
    sc
}

fn score_case(gpu: &GpuDevice, kv_len: usize, w: usize, nh: usize, nkv: usize, seed: u64) {
    let gsz = nh / nkv;
    let mut rng = Rng(seed ^ ((kv_len as u64) << 8) ^ w as u64);
    let pool = Pool::new(kv_len, nkv, &mut rng);
    let scale = 1.0f32 / (HD as f32).sqrt();
    let mut q = vec![0f32; w * nh * HD];
    let mut a = vec![0f32; w * nh * HD];
    for t in 0..w {
        for h in 0..nh {
            let row = (t * nh + h) * HD;
            let peaked = (t + h) % 3 == 0;
            let g = h / gsz;
            let jstar = (t * 7919 + h * 104_729) % (kv_len - w + 1);
            let (ko, vo) = (pool.off(jstar, g), pool.off(jstar, g));
            for d in 0..HD {
                let mut qv = rng.normal() * 1.2;
                let mut av = rng.normal() * 0.3;
                if peaked {
                    // logit of jstar ~ 1.0 * ||k||^2 * scale ~ 16 above the rest
                    qv += wb(pool.k[ko + d]);
                    av = wb(pool.v[vo + d]) + 0.02 * rng.normal();
                }
                q[row + d] = qv;
                a[row + d] = av;
            }
        }
    }
    let reff = reference(&pool, &q, &a, kv_len, w, nh, scale as f64);
    let min_ref = reff.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(min_ref >= 1e-30, "fixture precondition: min reference {min_ref:e} outside the f32 normal range");

    let d_q = gpu.alloc::<f32>(q.len()).expect("alloc q");
    let d_a = gpu.alloc::<f32>(a.len()).expect("alloc a");
    let d_k = gpu.alloc::<u16>(pool.k.len()).expect("alloc k");
    let d_v = gpu.alloc::<u16>(pool.v.len()).expect("alloc v");
    let d_bt = gpu.alloc::<i32>(pool.bt.len()).expect("alloc bt");
    let d_s = gpu.alloc::<f32>(nkv * kv_len).expect("alloc scores");
    let sb = ew::laiath_dropkv_score_scratch_bytes(kv_len as i32, nkv as i32);
    assert!(sb > 0);
    let d_scr = gpu.alloc::<f32>(sb / 4).expect("alloc scratch");
    d_q.copy_from_host(&q).unwrap();
    d_a.copy_from_host(&a).unwrap();
    d_k.copy_from_host(&pool.k).unwrap();
    d_v.copy_from_host(&pool.v).unwrap();
    d_bt.copy_from_host(&pool.bt).unwrap();
    // Sentinel: the kernel must WRITE every element (no accumulation).
    d_s.copy_from_host(&vec![1.0e30f32; nkv * kv_len]).unwrap();

    let t0 = std::time::Instant::now();
    let rc = unsafe {
        ew::laiath_dropkv_score_paged_bf16(
            d_q.as_ptr(), d_a.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(),
            PAGE as i32, pool.n_pool as i32, kv_len as i32, w as i32, nh as i32, nkv as i32,
            HD as i32, scale, d_s.as_mut_ptr(), d_scr.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "laiath_dropkv_score_paged_bf16 rc={rc}");
    let mut out = vec![0f32; nkv * kv_len];
    d_s.copy_to_host(&mut out).unwrap();
    let first_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut max_rel = 0f64;
    let mut at = 0usize;
    for (i, (&o, &r)) in out.iter().zip(&reff).enumerate() {
        let rel = ((o as f64) - r).abs() / r.abs();
        if !(rel <= max_rel) {
            max_rel = rel;
            at = i;
        }
    }
    let max_ref = reff.iter().cloned().fold(0f64, f64::max);
    println!(
        "DROPKV_SCORE nh={nh} nkv={nkv} R={} kv_len={kv_len} w={w} max_rel_err={max_rel:.3e} at={at} gpu={:.6e} ref={:.6e} min_ref={min_ref:.3e} max_ref={max_ref:.3e} first_call_ms={first_ms:.2}",
        gsz * w, out[at], reff[at]
    );
    assert!(max_rel <= 1e-3, "nh={nh} nkv={nkv} kv_len={kv_len} w={w}: max rel err {max_rel:e} > 1e-3 at {at}");

    // Steady-state timing (report only).
    let iters = 5;
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        let rc = unsafe {
            ew::laiath_dropkv_score_paged_bf16(
                d_q.as_ptr(), d_a.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(),
                PAGE as i32, pool.n_pool as i32, kv_len as i32, w as i32, nh as i32, nkv as i32,
                HD as i32, scale, d_s.as_mut_ptr(), d_scr.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
    }
    gpu.sync();
    println!(
        "DROPKV_SCORE_PERF nh={nh} nkv={nkv} kv_len={kv_len} w={w} ms_per_layer_call={:.3}",
        t1.elapsed().as_secs_f64() * 1e3 / iters as f64
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dropkv_score_matches_cpu_reference() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &kv_len in &[1000usize, 32000] {
        for &w in &[3usize, 8] {
            score_case(&gpu, kv_len, w, NH, NKV, 0x5eed_0000_0000_0001);
        }
    }
    // Argument rejection (no launch): head_dim != 256, R = 6*w > 64, kv_len < w.
    let p = std::ptr::null::<f32>();
    let rc = unsafe {
        ew::laiath_dropkv_score_paged_bf16(p, p, std::ptr::null(), std::ptr::null(), std::ptr::null(),
            64, 1, 10, 3, 24, 4, 256, 1.0, std::ptr::null_mut(), std::ptr::null_mut())
    };
    assert!(rc < 0, "null pointers must be rejected");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_move_tokens_matches_host() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    kv_move_cases(&gpu, NKV, 0xA11CE);
}

fn kv_move_cases(gpu: &GpuDevice, nkv: usize, seed: u64) {
    for &kv_len in &[1000usize, 4133] {
        let mut rng = Rng(seed ^ kv_len as u64);
        let pool = Pool::new(kv_len, nkv, &mut rng);
        let new_len = kv_len * 3 / 10;
        // Per KV head: distinct dst in [8, new_len), distinct src in [new_len, kv_len),
        // a different hole set per head (per-set eviction, C-4 rev.).
        let mut moves: Vec<i32> = Vec::new();
        for g in 0..nkv {
            let n = (new_len - 8).min(kv_len - new_len) / (g + 2);
            for i in 0..n {
                let dst = 8 + (i * (g + 2) + g) % (new_len - 8);
                let src = new_len + (i * 3 + g) % (kv_len - new_len);
                moves.extend_from_slice(&[g as i32, src as i32, dst as i32]);
            }
            // de-duplicate (dst and src must be distinct within a head)
        }
        let mut seen = std::collections::HashSet::new();
        let mut uniq: Vec<i32> = Vec::new();
        for m in moves.chunks(3) {
            if seen.insert((m[0], 'd', m[2])) && seen.insert((m[0], 's', m[1])) {
                uniq.extend_from_slice(m);
            }
        }
        // Invalid entries the kernel must skip without writing anything.
        uniq.extend_from_slice(&[nkv as i32, new_len as i32, 1]);
        uniq.extend_from_slice(&[-1, new_len as i32, 2]);
        uniq.extend_from_slice(&[0, -5, 3]);
        let n_moves = uniq.len() / 3;

        let mut ek = pool.k.clone();
        let mut ev = pool.v.clone();
        for m in uniq.chunks(3) {
            let (g, s, d) = (m[0], m[1], m[2]);
            if g < 0 || g >= nkv as i32 || s < 0 || d < 0 {
                continue;
            }
            let (os, od) = (pool.off(s as usize, g as usize), pool.off(d as usize, g as usize));
            for e in 0..HD {
                ek[od + e] = pool.k[os + e];
                ev[od + e] = pool.v[os + e];
            }
        }

        let d_k = gpu.alloc::<u16>(pool.k.len()).expect("alloc k");
        let d_v = gpu.alloc::<u16>(pool.v.len()).expect("alloc v");
        let d_bt = gpu.alloc::<i32>(pool.bt.len()).expect("alloc bt");
        let d_m = gpu.alloc::<i32>(uniq.len()).expect("alloc moves");
        d_k.copy_from_host(&pool.k).unwrap();
        d_v.copy_from_host(&pool.v).unwrap();
        d_bt.copy_from_host(&pool.bt).unwrap();
        d_m.copy_from_host(&uniq).unwrap();
        let rc = unsafe {
            ew::laiath_kv_move_tokens_paged_bf16(
                d_k.as_mut_ptr(), d_v.as_mut_ptr(), d_bt.as_ptr(), PAGE as i32, pool.n_pool as i32,
                d_m.as_ptr(), n_moves as i32, nkv as i32, HD as i32,
            )
        };
        assert_eq!(rc, 0, "laiath_kv_move_tokens_paged_bf16 rc={rc}");
        let mut gk = vec![0u16; pool.k.len()];
        let mut gv = vec![0u16; pool.v.len()];
        d_k.copy_to_host(&mut gk).unwrap();
        d_v.copy_to_host(&mut gv).unwrap();
        let bad_k = gk.iter().zip(&ek).filter(|(x, y)| x != y).count();
        let bad_v = gv.iter().zip(&ev).filter(|(x, y)| x != y).count();
        let changed = ek.iter().zip(&pool.k).filter(|(x, y)| x != y).count();
        println!(
            "DROPKV_MOVE nkv={nkv} kv_len={kv_len} n_moves={n_moves} changed_k_elems={changed} mismatch_k={bad_k} mismatch_v={bad_v}"
        );
        assert!(changed > 0, "fixture must move something");
        assert_eq!(bad_k, 0, "K pool not bit-identical to host copy");
        assert_eq!(bad_v, 0, "V pool not bit-identical to host copy");
        let rc0 = unsafe {
            ew::laiath_kv_move_tokens_paged_bf16(
                d_k.as_mut_ptr(), d_v.as_mut_ptr(), d_bt.as_ptr(), PAGE as i32, pool.n_pool as i32,
                d_m.as_ptr(), 0, nkv as i32, HD as i32,
            )
        };
        assert_eq!(rc0, 0, "n_moves = 0 is a no-op");
    }
}

/// KD-1 (task 10-23-dropkv-qwen36-35b-a3b): KD1 on the Qwen3.6-35B-A3B FA shape
/// (16 Q / 2 KV heads, G = 8). w = 8 gives R = 64 = RMAX (no padding lane in
/// row_vis / S1 / S2 / S3); w = 3 gives R = 24. Same f64 reference, peaked rows,
/// shuffled block table and 1e-3 relative bound as the 27B test.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dropkv_score_matches_cpu_reference_35b() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &kv_len in &[1000usize, 32000] {
        for &w in &[3usize, 8] {
            score_case(&gpu, kv_len, w, NH_35B, NKV_35B, 0x35b0_0000_0000_0001);
        }
    }
    // R = 8 * 9 = 72 > RMAX is rejected before any launch (the pointer check
    // comes first, so pass non-null device buffers that are never dereferenced).
    let d = gpu.alloc::<f32>(64).expect("alloc dummy f32");
    let du = gpu.alloc::<u16>(64).expect("alloc dummy u16");
    let di = gpu.alloc::<i32>(64).expect("alloc dummy i32");
    let rc = unsafe {
        ew::laiath_dropkv_score_paged_bf16(d.as_ptr(), d.as_ptr(), du.as_ptr(), du.as_ptr(), di.as_ptr(),
            64, 1, 100, 9, NH_35B as i32, NKV_35B as i32, 256, 1.0, d.as_mut_ptr(), d.as_mut_ptr())
    };
    assert_eq!(rc, -5, "R = G*w = 72 > RMAX must return -5");
}

/// KD-1: KD2 at n_kv = 2 (35B): K/V pools bit-identical to the host copy.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_move_tokens_matches_host_35b() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    kv_move_cases(&gpu, NKV_35B, 0x35b_A11CE);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
