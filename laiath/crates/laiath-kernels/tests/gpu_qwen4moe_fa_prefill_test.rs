// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe prefill attention core (`laiath_qwen4moe_fa_prefill` + `laiath_qwen4moe_sel_group_mask_m`,
//! sycl/sdp_q4m_fa_prefill_lgrf.cpp) against the decode-shaped `laiath_qwen4moe_sparse_fa_m` it replaces
//! in `fa_indexer_prefill`, and against a host f64 reference over the same selected cells.
//!
//! Synthetic bf16 K/V in a paged pool with a permuted block table (page 64), 16 q / 2 kv heads, head dim
//! 256; the selected-cell lists come from the real `laiath_qwen4exp_idx_select_m` over random scores.
//! Cases: dense region (p <= 4*top_g+2, mask == null), dense + sparse in one chunk (the 2nd 4K chunk
//! shape), low top_g (mostly sparse), mask_row0 > 0 in one launch, m not a multiple of 128, page
//! boundaries. NaN controls: pool rows past the written length are NaN (must not leak), a NaN in one
//! q row / head stays in that (row, head) and leaves every other output bit-identical. Also the group
//! mask vs a host-built mask (exact), run-to-run bit equality and a timing of the two 4K chunk shapes.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release --test gpu_qwen4moe_fa_prefill_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::{laiath_qwen4exp_idx_select_m, n_sel, sel_stride, sparse_fa_scratch_floats, KPOOL};
use laiath_kernels::qwen4moe::{
    fa_prefill_dense_rows, fa_prefill_mask_words, laiath_qwen4moe_fa_prefill, laiath_qwen4moe_sel_group_mask_m,
    laiath_qwen4moe_sparse_fa_m,
};

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const HD: usize = 256;
const NH: usize = 16;
const NKV: usize = 2;
const KV_STRIDE: usize = NKV * HD;
const PAGE: usize = 64;
const MAX_CTX: usize = 8192;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    if !v.is_empty() { d.copy_from_host(v).expect("h2d"); }
    d
}
fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).expect("d2h");
    h
}
fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_val(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }
const BF16_NAN: u16 = 0x7FC0;

fn n_blocks() -> usize { MAX_CTX.div_ceil(PAGE) }
/// Permuted block table over a pool of n_blocks + 5 physical blocks (some never referenced).
fn block_table() -> Vec<i32> {
    let nb = n_blocks();
    let np = nb + 5;
    (0..nb).map(|i| ((i * 37 + 11) % np) as i32).collect()
}
fn pool_rows() -> usize { (n_blocks() + 5) * PAGE }
fn row_of(bt: &[i32], pos: usize) -> usize { bt[pos / PAGE] as usize * PAGE + pos % PAGE }

/// K/V pools: positions < written hold bf16 values (a function of the position only), every other row
/// (later positions, unreferenced blocks) is NaN.
fn make_pool(bt: &[i32], written: usize, seed: u64) -> (Vec<u16>, Vec<u16>) {
    let mut kp = vec![BF16_NAN; pool_rows() * KV_STRIDE];
    let mut vp = vec![BF16_NAN; pool_rows() * KV_STRIDE];
    for pos in 0..written {
        let mut rng = Rng::new(seed ^ (pos as u64).wrapping_mul(0x1234_5678_9ABC));
        let r = row_of(bt, pos) * KV_STRIDE;
        for i in 0..KV_STRIDE {
            kp[r + i] = bf16_bits(rng.unit());
            vp[r + i] = bf16_bits(rng.unit());
        }
    }
    (kp, vp)
}

struct Fix {
    bt: Vec<i32>,
    kp: Vec<u16>,
    vp: Vec<u16>,
    d_bt: DeviceBuffer<i32>,
    d_k: DeviceBuffer<u16>,
    d_v: DeviceBuffer<u16>,
}
impl Fix {
    fn new(gpu: &GpuDevice, written: usize) -> Self {
        let bt = block_table();
        let (kp, vp) = make_pool(&bt, written, 0xFA);
        let (d_bt, d_k, d_v) = (upload(gpu, &bt), upload(gpu, &kp), upload(gpu, &vp));
        Fix { bt, kp, vp, d_bt, d_k, d_v }
    }
}

/// Real selection: random scores -> laiath_qwen4exp_idx_select_m.
fn gpu_select(gpu: &GpuDevice, rng: &mut Rng, p0: usize, m: usize, top_g: usize) -> Vec<i32> {
    let ld_s = MAX_CTX / KPOOL;
    let ld_sel = sel_stride(top_g);
    let sc: Vec<f32> = (0..m * ld_s).map(|_| rng.unit()).collect();
    let d_sc = upload(gpu, &sc);
    let d_sel = upload(gpu, &vec![-1i32; m * ld_sel]);
    let rc = unsafe {
        laiath_qwen4exp_idx_select_m(d_sc.as_ptr(), ld_s as i32, p0 as i32, m as i32, top_g as i32, d_sel.as_mut_ptr(),
                                     ld_sel as i32)
    };
    assert_eq!(rc, 0, "select rc");
    d2h(&d_sel, m * ld_sel)
}

fn run_old(gpu: &GpuDevice, f: &Fix, q: &DeviceBuffer<f32>, sel: &DeviceBuffer<i32>, p0: usize, m: usize, top_g: usize)
    -> DeviceBuffer<f32> {
    let (na, nm) = sparse_fa_scratch_floats(m, NH, top_g);
    let (d_pa, d_pm) = (gpu.alloc::<f32>(na).unwrap(), gpu.alloc::<f32>(nm).unwrap());
    let d_out = gpu.alloc::<f32>(m * NH * HD).unwrap();
    let rc = unsafe {
        laiath_qwen4moe_sparse_fa_m(q.as_ptr(), f.d_k.as_ptr(), f.d_v.as_ptr(), f.d_bt.as_ptr(), 0, n_blocks() as i32,
            PAGE as i32, KV_STRIDE as i32, sel.as_ptr(), sel_stride(top_g) as i32, p0 as i32, m as i32, top_g as i32,
            NH as i32, NKV as i32, 1.0 / (HD as f32).sqrt(), d_out.as_mut_ptr(), d_pa.as_mut_ptr(), d_pm.as_mut_ptr())
    };
    assert_eq!(rc, 0, "sparse_fa_m rc");
    d_out
}

/// `fa_indexer_prefill`'s new path: dense rows unmasked, the rest through the group mask.
/// `split`: true = two launches (as the engine), false = one launch with mask_row0 = n_dense.
fn run_new(gpu: &GpuDevice, f: &Fix, q: &DeviceBuffer<f32>, sel: &DeviceBuffer<i32>, p0: usize, m: usize, top_g: usize,
           split: bool, out: &DeviceBuffer<f32>) -> Vec<u32> {
    let n_dense = fa_prefill_dense_rows(p0, m, top_g);
    let ld_mask = fa_prefill_mask_words(MAX_CTX);
    let ld_sel = sel_stride(top_g);
    let scale = 1.0 / (HD as f32).sqrt();
    let call = |q_off: usize, pp: usize, mm: usize, mask: *const u32, r0: i32| {
        let rc = unsafe {
            laiath_qwen4moe_fa_prefill(q.as_ptr().add(q_off * NH * HD), f.d_k.as_ptr(), f.d_v.as_ptr(), f.d_bt.as_ptr(),
                n_blocks() as i32, PAGE as i32, KV_STRIDE as i32, pool_rows() as i32, pp as i32, mm as i32, NH as i32,
                NKV as i32, scale, mask, ld_mask as i32, r0, out.as_mut_ptr().add(q_off * NH * HD))
        };
        assert_eq!(rc, 0, "fa_prefill rc (p0={pp} m={mm})");
    };
    let mut host_mask = Vec::new();
    if split {
        if n_dense > 0 { call(0, p0, n_dense, std::ptr::null(), 0); }
        let ms = m - n_dense;
        if ms > 0 {
            let d_mask = upload(gpu, &vec![0u32; ms * ld_mask]);
            let rc = unsafe {
                laiath_qwen4moe_sel_group_mask_m(sel.as_ptr().add(n_dense * ld_sel), ld_sel as i32, (p0 + n_dense) as i32,
                    ms as i32, top_g as i32, d_mask.as_mut_ptr(), ld_mask as i32)
            };
            assert_eq!(rc, 0, "mask rc");
            call(n_dense, p0 + n_dense, ms, d_mask.as_ptr(), 0);
            gpu.sync();
            host_mask = d2h(&d_mask, ms * ld_mask);
        }
    } else {
        // One launch over all m rows; mask rows start at n_dense.
        let ms = m - n_dense;
        let d_mask = upload(gpu, &vec![0u32; ms.max(1) * ld_mask]);
        if ms > 0 {
            let rc = unsafe {
                laiath_qwen4moe_sel_group_mask_m(sel.as_ptr().add(n_dense * ld_sel), ld_sel as i32, (p0 + n_dense) as i32,
                    ms as i32, top_g as i32, d_mask.as_mut_ptr(), ld_mask as i32)
            };
            assert_eq!(rc, 0, "mask rc");
        }
        call(0, p0, m, d_mask.as_ptr(), n_dense as i32);
        gpu.sync();
    }
    host_mask
}

/// Host mask from the cell list (the contract of laiath_qwen4moe_sel_group_mask_m).
fn host_mask_row(sel_row: &[i32], p: usize, top_g: usize, n_words: usize) -> Vec<u32> {
    let n_vis = (p + 1) / KPOOL;
    let k = n_vis.min(top_g);
    let mut w = vec![0u32; n_words];
    for g in 0..n_words * 32 {
        if g >= n_vis { w[g / 32] |= 1 << (g % 32); }
    }
    for i in 0..k {
        let g = sel_row[KPOOL * i] as usize / KPOOL;
        w[g / 32] |= 1 << (g % 32);
    }
    w
}

/// Host f64 attention of row t / head h over the selected cells.
fn host_ref(f: &Fix, q: &[f32], sel: &[i32], ld_sel: usize, p0: usize, t: usize, h: usize, top_g: usize) -> Vec<f64> {
    let ns = n_sel(p0 + t, top_g);
    let cells = &sel[t * ld_sel..t * ld_sel + ns];
    let kvh = h / (NH / NKV);
    let qh = &q[(t * NH + h) * HD..(t * NH + h + 1) * HD];
    let scale = 1.0 / (HD as f64).sqrt();
    let s: Vec<f64> = cells.iter().map(|&c| {
        let r = row_of(&f.bt, c as usize) * KV_STRIDE + kvh * HD;
        (0..HD).map(|i| qh[i] as f64 * bf16_val(f.kp[r + i]) as f64).sum::<f64>() * scale
    }).collect();
    let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let wts: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
    let l: f64 = wts.iter().sum();
    let mut o = vec![0f64; HD];
    for (j, &c) in cells.iter().enumerate() {
        let r = row_of(&f.bt, c as usize) * KV_STRIDE + kvh * HD;
        for i in 0..HD { o[i] += wts[j] / l * bf16_val(f.vp[r + i]) as f64; }
    }
    o
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) { ab += x * y; aa += x * x; bb += y * y; }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

struct Stats { cos: f64, abs: f64 }
fn vs_ref(f: &Fix, q: &[f32], sel: &[i32], out: &[f32], p0: usize, m: usize, top_g: usize, rows: &[usize]) -> Stats {
    let mut st = Stats { cos: 1.0, abs: 0.0 };
    for &t in rows {
        for h in 0..NH {
            let r = host_ref(f, q, sel, sel_stride(top_g), p0, t, h, top_g);
            let g: Vec<f64> = out[(t * NH + h) * HD..(t * NH + h + 1) * HD].iter().map(|&v| v as f64).collect();
            st.cos = st.cos.min(cosine(&g, &r));
            st.abs = st.abs.max(g.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max));
        }
    }
    let _ = m;
    st
}

fn check_rows(m: usize, n_dense: usize) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..m).step_by(37).collect();
    for r in [0, 1, 63, 64, 127, 128, n_dense.saturating_sub(1), n_dense, n_dense + 1, m - 1] {
        if r < m { rows.push(r); }
    }
    rows.sort();
    rows.dedup();
    rows
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q4m_fa_prefill_contracts() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(0xF4);
    // (label, p0, m, top_g, written length of the pool, split)
    let cases: &[(&str, usize, usize, usize, usize, bool)] = &[
        ("dense chunk-1 shape", 0, 2048, 512, 2700, true),
        ("dense+sparse chunk-2 shape, NaN tail", 2048, 652, 512, 2700, true),
        ("4K chunk-2 exact", 2048, 500, 512, 2548, true),
        ("low top_g sparse, m%128!=0, NaN tail", 100, 333, 16, 433, true),
        ("mixed one launch mask_row0>0", 0, 200, 16, 200, false),
        ("short chunk", 61, 7, 16, 68, true),
    ];
    let mut fixes: std::collections::HashMap<usize, Fix> = std::collections::HashMap::new();
    for &(label, p0, m, top_g, written, split) in cases {
        assert!(p0 + m <= written);
        let f = fixes.entry(written).or_insert_with(|| Fix::new(&gpu, written));
        let ld_sel = sel_stride(top_g);
        let n_dense = fa_prefill_dense_rows(p0, m, top_g);
        let sel = gpu_select(&gpu, &mut rng, p0, m, top_g);
        let q: Vec<f32> = (0..m * NH * HD).map(|_| rng.unit() * 4.0).collect();
        let (d_q, d_sel) = (upload(&gpu, &q), upload(&gpu, &sel));
        let old = d2h(&run_old(&gpu, f, &d_q, &d_sel, p0, m, top_g), m * NH * HD);
        let d_new = gpu.alloc::<f32>(m * NH * HD).unwrap();
        let mask = run_new(&gpu, f, &d_q, &d_sel, p0, m, top_g, split, &d_new);
        let new = d2h(&d_new, m * NH * HD);
        assert!(old.iter().all(|v| v.is_finite()), "{label}: old non-finite");
        let n_bad = new.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(n_bad, 0, "{label}: new has {n_bad} non-finite outputs");
        // group mask exact vs host
        if split && m > n_dense {
            let ld_mask = fa_prefill_mask_words(MAX_CTX);
            let nw = fa_prefill_mask_words(p0 + m);
            for t in n_dense..m {
                let hm = host_mask_row(&sel[t * ld_sel..(t + 1) * ld_sel], p0 + t, top_g, nw);
                let gm = &mask[(t - n_dense) * ld_mask..(t - n_dense) * ld_mask + nw];
                assert_eq!(gm, &hm[..], "{label}: group mask row {t}");
            }
        }
        // new vs old
        let (mut mabs, mut se, mut sr) = (0f64, 0f64, 0f64);
        for (a, b) in new.iter().zip(&old) {
            let d = (*a as f64 - *b as f64).abs();
            mabs = mabs.max(d);
            se += d * d;
            sr += (*b as f64) * (*b as f64);
        }
        let rel_rms = (se / sr.max(1e-30)).sqrt();
        // vs host f64
        let rows = check_rows(m, n_dense);
        let sn = vs_ref(f, &q, &sel, &new, p0, m, top_g, &rows);
        let so = vs_ref(f, &q, &sel, &old, p0, m, top_g, &rows);
        println!("  {label}: p0={p0} m={m} top_g={top_g} dense={n_dense} sparse={}: new-vs-old max-abs {mabs:.3e} rel-rms {rel_rms:.3e}; \
                  vs f64 ({} rows x {NH} heads) new cos {:.7} abs {:.3e} | old cos {:.7} abs {:.3e}",
                 m - n_dense, rows.len(), sn.cos, sn.abs, so.cos, so.abs);
        assert!(sn.cos >= 0.9995 && sn.abs <= 1e-2, "{label}: new vs f64 cos {} abs {}", sn.cos, sn.abs);
        assert!(rel_rms <= 1e-2, "{label}: new vs old rel-rms {rel_rms}");
        // run-to-run
        let d_new2 = gpu.alloc::<f32>(m * NH * HD).unwrap();
        run_new(&gpu, f, &d_q, &d_sel, p0, m, top_g, split, &d_new2);
        let new2 = d2h(&d_new2, m * NH * HD);
        let nd = new.iter().zip(&new2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(nd, 0, "{label}: run-to-run differs at {nd}");
    }

    // NaN control: a NaN in q of one (row, head) stays there; all other outputs bit-identical.
    {
        let (p0, m, top_g, written) = (2048usize, 652usize, 512usize, 2700usize);
        let f = &fixes[&written];
        let sel = gpu_select(&gpu, &mut rng, p0, m, top_g);
        let mut q: Vec<f32> = (0..m * NH * HD).map(|_| rng.unit() * 4.0).collect();
        let d_sel = upload(&gpu, &sel);
        let d_a = gpu.alloc::<f32>(m * NH * HD).unwrap();
        run_new(&gpu, f, &upload(&gpu, &q), &d_sel, p0, m, top_g, true, &d_a);
        let a = d2h(&d_a, m * NH * HD);
        let (t0, h0) = (300usize, 5usize);
        q[(t0 * NH + h0) * HD + 17] = f32::NAN;
        let d_b = gpu.alloc::<f32>(m * NH * HD).unwrap();
        run_new(&gpu, f, &upload(&gpu, &q), &d_sel, p0, m, top_g, true, &d_b);
        let b = d2h(&d_b, m * NH * HD);
        let mut n_other_diff = 0;
        for t in 0..m {
            for h in 0..NH {
                let s = (t * NH + h) * HD;
                if (t, h) == (t0, h0) {
                    let nn = b[s..s + HD].iter().filter(|v| v.is_nan()).count();
                    assert!(nn == HD, "NaN control: poisoned (row, head) not NaN");
                } else {
                    n_other_diff += (0..HD).filter(|&i| a[s + i].to_bits() != b[s + i].to_bits()).count();
                }
            }
        }
        assert_eq!(n_other_diff, 0, "NaN control: {n_other_diff} outputs outside the poisoned (row, head) changed");
        println!("  NaN control: q NaN at (row {t0}, head {h0}) -> that head NaN, all other {} outputs bit-identical; \
                  NaN pool rows past kv_len did not leak (cases above all finite): PASS", (m * NH - 1) * HD);
    }

    // Timing: the two 4K prefill chunk shapes (top_g 512), new vs old, 10 launches each after warm-up.
    {
        let f = &fixes[&2548];
        for &(p0, m) in &[(0usize, 2048usize), (2048, 500)] {
            let top_g = 512;
            let sel = gpu_select(&gpu, &mut rng, p0, m, top_g);
            let q: Vec<f32> = (0..m * NH * HD).map(|_| rng.unit() * 4.0).collect();
            let (d_q, d_sel) = (upload(&gpu, &q), upload(&gpu, &sel));
            let d_out = gpu.alloc::<f32>(m * NH * HD).unwrap();
            let n_dense = fa_prefill_dense_rows(p0, m, top_g);
            let ms = m - n_dense;
            let ld_mask = fa_prefill_mask_words(MAX_CTX);
            let ld_sel = sel_stride(top_g);
            let d_mask = gpu.alloc::<u32>(ms.max(1) * ld_mask).unwrap();
            let scale = 1.0 / (HD as f32).sqrt();
            let time = |fun: &dyn Fn()| -> f64 {
                fun();
                gpu.sync();
                let t = std::time::Instant::now();
                for _ in 0..20 { fun(); }
                gpu.sync();
                t.elapsed().as_secs_f64() * 1e3 / 20.0
            };
            let mask_k = || unsafe {
                if ms > 0 {
                    assert_eq!(laiath_qwen4moe_sel_group_mask_m(d_sel.as_ptr().add(n_dense * ld_sel), ld_sel as i32,
                        (p0 + n_dense) as i32, ms as i32, top_g as i32, d_mask.as_mut_ptr(), ld_mask as i32), 0);
                }
            };
            let fa_k = || unsafe {
                if n_dense > 0 {
                    assert_eq!(laiath_qwen4moe_fa_prefill(d_q.as_ptr(), f.d_k.as_ptr(), f.d_v.as_ptr(), f.d_bt.as_ptr(),
                        n_blocks() as i32, PAGE as i32, KV_STRIDE as i32, pool_rows() as i32, p0 as i32, n_dense as i32,
                        NH as i32, NKV as i32, scale, std::ptr::null(), 0, 0, d_out.as_mut_ptr()), 0);
                }
                if ms > 0 {
                    assert_eq!(laiath_qwen4moe_fa_prefill(d_q.as_ptr().add(n_dense * NH * HD), f.d_k.as_ptr(), f.d_v.as_ptr(),
                        f.d_bt.as_ptr(), n_blocks() as i32, PAGE as i32, KV_STRIDE as i32, pool_rows() as i32,
                        (p0 + n_dense) as i32, ms as i32, NH as i32, NKV as i32, scale, d_mask.as_ptr(), ld_mask as i32, 0,
                        d_out.as_mut_ptr().add(n_dense * NH * HD)), 0);
                }
            };
            let t_mask = time(&mask_k);
            let t_new = time(&fa_k);
            let t_old = time(&|| { let _ = run_old(&gpu, f, &d_q, &d_sel, p0, m, top_g); });
            let flops = (0..m).map(|t| (n_sel(p0 + t, top_g) * NH * HD * 4) as f64).sum::<f64>();
            println!("  timing p0={p0} m={m}: fa_prefill {t_new:.3} ms ({:.1} TFLOP/s on selected cells) + mask {t_mask:.3} ms; \
                      old sparse_fa_m {t_old:.3} ms (wall, incl. scratch alloc)", flops / t_new / 1e9);
        }
    }
    println!("*** PASS (qwen4moe fa_prefill) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
