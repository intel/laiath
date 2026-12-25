// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp prefill attention core (`laiath_qwen4moe_fa_prefill2` + `laiath_qwen4moe_sel_group_mask_m`) at the
//! qwen4exp shape (24 q heads / 2 kv heads, head dim 256, KV stride 512, page 64, top_g 512) against a host f64
//! reference over the selected cells and against `laiath_qwen4exp_sparse_fa_m` (the route it replaces).
//!
//!   q4e_fa_prefill_accuracy        group mask exact, new vs f64, new vs sparse_fa_m, NaN pool tail
//!   q4e_fa_prefill_split_invariance  byte-equal rows across the launch forms (engine form, chunk splits,
//!                                    one launch, masked sub-batches of 2564 rows at a second ld_mask)
//!   q4e_fa_prefill_bench           speed vs sparse_fa_m (old scratch allocated once outside the timed region)
//!
//! Engine call order (plan.md 33.3): a dense launch over d0 = n_dense / 128 * 128 rows (mask null), then masked
//! launches (<= sub rows each, mask rebuilt per launch) from row d0 with mask_row0 = n_dense - d0 on the first.
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl --test gpu_qwen4exp_fa_prefill_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::{
    laiath_qwen4exp_idx_select_m, laiath_qwen4exp_sparse_fa_m, n_sel, sel_stride, sparse_fa_scratch_floats, KPOOL,
};
use laiath_kernels::qwen4moe::{
    fa_prefill_dense_rows, fa_prefill_mask_words, laiath_qwen4moe_fa_prefill2, laiath_qwen4moe_sel_group_mask_m,
};

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const HD: usize = 256;
const NH: usize = 24;
const NKV: usize = 2;
const KV_STRIDE: usize = NKV * HD;
const PAGE: usize = 64;
const TOP_G: usize = 512;
/// Largest context of U3 (16384 + one page); U1 uses it too.
const MAX_CTX: usize = 16448;
/// `idx_prefill_rows(17408)` (plan.md 33.9 (e)): rows of one masked launch.
const SUB_NEW: usize = 2564;
/// Rows of one `sparse_fa_m` launch today (plan.md 33.2 (c)).
const SUB_OLD: usize = 76;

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

/// K/V pools with a permuted block table over `n_blocks + 5` physical blocks (some never referenced);
/// positions < written hold bf16 values (a function of the position only), every other row is NaN.
struct Fix {
    max_ctx: usize,
    nb: usize,
    pr: usize,
    bt: Vec<i32>,
    kp: Vec<u16>,
    vp: Vec<u16>,
    d_bt: DeviceBuffer<i32>,
    d_k: DeviceBuffer<u16>,
    d_v: DeviceBuffer<u16>,
}
impl Fix {
    fn new(gpu: &GpuDevice, max_ctx: usize, written: usize) -> Self {
        assert!(written <= max_ctx);
        let nb = max_ctx.div_ceil(PAGE);
        let np = nb + 5;
        let pr = np * PAGE;
        let bt: Vec<i32> = (0..nb).map(|i| ((i * 37 + 11) % np) as i32).collect();
        let mut kp = vec![BF16_NAN; pr * KV_STRIDE];
        let mut vp = vec![BF16_NAN; pr * KV_STRIDE];
        for pos in 0..written {
            let mut rng = Rng::new(0xFA ^ (pos as u64).wrapping_mul(0x1234_5678_9ABC));
            let r = (bt[pos / PAGE] as usize * PAGE + pos % PAGE) * KV_STRIDE;
            for i in 0..KV_STRIDE {
                kp[r + i] = bf16_bits(rng.unit());
                vp[r + i] = bf16_bits(rng.unit());
            }
        }
        let (d_bt, d_k, d_v) = (upload(gpu, &bt), upload(gpu, &kp), upload(gpu, &vp));
        Fix { max_ctx, nb, pr, bt, kp, vp, d_bt, d_k, d_v }
    }
    fn row_of(&self, pos: usize) -> usize { self.bt[pos / PAGE] as usize * PAGE + pos % PAGE }
    fn ld_mask(&self) -> usize { fa_prefill_mask_words(self.max_ctx) }
}

/// Real selection: random scores -> laiath_qwen4exp_idx_select_m.
fn gpu_select(gpu: &GpuDevice, f: &Fix, rng: &mut Rng, p0: usize, m: usize) -> Vec<i32> {
    let ld_s = f.max_ctx / KPOOL;
    let ld_sel = sel_stride(TOP_G);
    let sc: Vec<f32> = (0..m * ld_s).map(|_| rng.unit()).collect();
    let d_sc = upload(gpu, &sc);
    let d_sel = upload(gpu, &vec![-1i32; m * ld_sel]);
    let rc = unsafe {
        laiath_qwen4exp_idx_select_m(d_sc.as_ptr(), ld_s as i32, p0 as i32, m as i32, TOP_G as i32, d_sel.as_mut_ptr(),
                                     ld_sel as i32)
    };
    assert_eq!(rc, 0, "select rc");
    d2h(&d_sel, m * ld_sel)
}

fn scale() -> f32 { 1.0 / (HD as f32).sqrt() }

/// One `fa_prefill2` launch over rows `[row, row + mm)` of q/out, first row at position `p`.
#[allow(clippy::too_many_arguments)]
fn launch(f: &Fix, q: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, row: usize, p: usize, mm: usize, mask: *const u32,
          ld_mask: usize, mask_row0: usize) {
    let rc = unsafe {
        laiath_qwen4moe_fa_prefill2(q.as_ptr().add(row * NH * HD), f.d_k.as_ptr(), f.d_v.as_ptr(), f.d_bt.as_ptr(),
            f.nb as i32, PAGE as i32, KV_STRIDE as i32, f.pr as i32, p as i32, mm as i32, NH as i32, NKV as i32, scale(),
            mask, ld_mask as i32, mask_row0 as i32, out.as_mut_ptr().add(row * NH * HD), std::ptr::null(),
            std::ptr::null_mut())
    };
    assert_eq!(rc, 0, "fa_prefill2 rc (p={p} m={mm})");
}

/// `sel_group_mask_m` over rows `[row, row + cnt)` (first row at position `p`) into `mask` (row 0 first).
fn build_mask(f: &Fix, sel: &DeviceBuffer<i32>, mask: &DeviceBuffer<u32>, row: usize, p: usize, cnt: usize) {
    let ld_sel = sel_stride(TOP_G);
    let rc = unsafe {
        laiath_qwen4moe_sel_group_mask_m(sel.as_ptr().add(row * ld_sel), ld_sel as i32, p as i32, cnt as i32,
            TOP_G as i32, mask.as_mut_ptr(), f.ld_mask() as i32)
    };
    assert_eq!(rc, 0, "mask rc");
}

/// The engine's launch sequence for rows `[row0, row0 + m)` (first row at position `p0`): dense launch over
/// d0 rows, then masked launches of at most `sub` rows. Returns the number of masked launches.
#[allow(clippy::too_many_arguments)]
fn engine(f: &Fix, q: &DeviceBuffer<f32>, sel: &DeviceBuffer<i32>, out: &DeviceBuffer<f32>, mask: &DeviceBuffer<u32>,
          row0: usize, p0: usize, m: usize, sub: usize) -> usize {
    let n_dense = fa_prefill_dense_rows(p0, m, TOP_G);
    let d0 = n_dense / 128 * 128;
    let ld_mask = f.ld_mask();
    if d0 > 0 { launch(f, q, out, row0, p0, d0, std::ptr::null(), 0, 0); }
    let (mut a, mut n_masked) = (d0, 0usize);
    while a < m {
        let b = (a + sub).min(m);
        let ms0 = a.max(n_dense);
        if ms0 < b {
            build_mask(f, sel, mask, row0 + ms0, p0 + ms0, b - ms0);
            launch(f, q, out, row0 + a, p0 + a, b - a, mask.as_ptr(), ld_mask, ms0 - a);
            n_masked += 1;
        } else {
            launch(f, q, out, row0 + a, p0 + a, b - a, std::ptr::null(), 0, 0);
        }
        a = b;
    }
    n_masked
}

/// One launch over all m rows, mask rows starting at n_dense (mask_row0 = n_dense).
#[allow(clippy::too_many_arguments)]
fn one_launch(f: &Fix, q: &DeviceBuffer<f32>, sel: &DeviceBuffer<i32>, out: &DeviceBuffer<f32>,
              mask: &DeviceBuffer<u32>, row0: usize, p0: usize, m: usize) {
    let n_dense = fa_prefill_dense_rows(p0, m, TOP_G);
    if m > n_dense {
        build_mask(f, sel, mask, row0 + n_dense, p0 + n_dense, m - n_dense);
        launch(f, q, out, row0, p0, m, mask.as_ptr(), f.ld_mask(), n_dense);
    } else {
        launch(f, q, out, row0, p0, m, std::ptr::null(), 0, 0);
    }
}

/// Today's route: `sparse_fa_m` over `SUB_OLD`-row sub-batches, scratch passed in (allocated once by the caller).
fn old_arm(f: &Fix, q: &DeviceBuffer<f32>, sel: &DeviceBuffer<i32>, out: &DeviceBuffer<f32>, pa: &DeviceBuffer<f32>,
           pm: &DeviceBuffer<f32>, row0: usize, p0: usize, m: usize) -> usize {
    let (mut r, mut n) = (0usize, 0usize);
    while r < m {
        let rr = SUB_OLD.min(m - r);
        let rc = unsafe {
            laiath_qwen4exp_sparse_fa_m(q.as_ptr().add((row0 + r) * NH * HD), f.d_k.as_ptr(), f.d_v.as_ptr(),
                f.d_bt.as_ptr(), 0, f.nb as i32, PAGE as i32, KV_STRIDE as i32,
                sel.as_ptr().add((row0 + r) * sel_stride(TOP_G)), sel_stride(TOP_G) as i32, (p0 + r) as i32, rr as i32,
                TOP_G as i32, NH as i32, NKV as i32, scale(), out.as_mut_ptr().add((row0 + r) * NH * HD),
                pa.as_mut_ptr(), pm.as_mut_ptr())
        };
        assert_eq!(rc, 0, "sparse_fa_m rc");
        r += rr;
        n += 1;
    }
    n
}

fn old_scratch(gpu: &GpuDevice) -> (DeviceBuffer<f32>, DeviceBuffer<f32>) {
    let (na, nm) = sparse_fa_scratch_floats(SUB_OLD, NH, TOP_G);
    (gpu.alloc::<f32>(na).unwrap(), gpu.alloc::<f32>(nm).unwrap())
}

/// Host mask from the cell list (the contract of laiath_qwen4moe_sel_group_mask_m).
fn host_mask_row(sel_row: &[i32], p: usize, n_words: usize) -> Vec<u32> {
    let n_vis = (p + 1) / KPOOL;
    let k = n_vis.min(TOP_G);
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
fn host_ref(f: &Fix, q: &[f32], sel: &[i32], p0: usize, t: usize, h: usize) -> Vec<f64> {
    let ld_sel = sel_stride(TOP_G);
    let ns = n_sel(p0 + t, TOP_G);
    let cells = &sel[t * ld_sel..t * ld_sel + ns];
    let kvh = h / (NH / NKV);
    let qh = &q[(t * NH + h) * HD..(t * NH + h + 1) * HD];
    let sc = 1.0 / (HD as f64).sqrt();
    let s: Vec<f64> = cells.iter().map(|&c| {
        let r = f.row_of(c as usize) * KV_STRIDE + kvh * HD;
        (0..HD).map(|i| qh[i] as f64 * bf16_val(f.kp[r + i]) as f64).sum::<f64>() * sc
    }).collect();
    let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let wts: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
    let l: f64 = wts.iter().sum();
    let mut o = vec![0f64; HD];
    for (j, &c) in cells.iter().enumerate() {
        let r = f.row_of(c as usize) * KV_STRIDE + kvh * HD;
        for i in 0..HD { o[i] += wts[j] / l * bf16_val(f.vp[r + i]) as f64; }
    }
    o
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) { ab += x * y; aa += x * x; bb += y * y; }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

fn check_rows(m: usize, n_dense: usize) -> Vec<usize> {
    let mut rows: Vec<usize> = (0..m).step_by(53).collect();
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
fn q4e_fa_prefill_accuracy() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(0xF424);
    // (label, p0, m); pool written length = p0 + m, everything past it is NaN.
    let cases: &[(&str, usize, usize)] = &[
        ("dense only", 0, 2051),
        ("dense + masked", 0, 4096),
        ("2048 + 2048", 2048, 2048),
        ("12288 + 4096", 12288, 4096),
        ("m < 128", 4093, 7),
        ("page boundary p0 = 64k-1", 4095, 200),
    ];
    let (pa, pm) = old_scratch(&gpu);
    let ld_sel = sel_stride(TOP_G);
    let (mut n_cases, mut min_cos, mut max_relrms) = (0usize, 1f64, 0f64);
    for &(label, p0, m) in cases {
        let f = Fix::new(&gpu, MAX_CTX, p0 + m);
        let n_dense = fa_prefill_dense_rows(p0, m, TOP_G);
        let ld_mask = f.ld_mask();
        let sel = gpu_select(&gpu, &f, &mut rng, p0, m);
        let q: Vec<f32> = (0..m * NH * HD).map(|_| rng.unit() * 4.0).collect();
        let (d_q, d_sel) = (upload(&gpu, &q), upload(&gpu, &sel));
        let d_mask = upload(&gpu, &vec![0u32; m * ld_mask]);

        // group mask == host mask (exact), rows n_dense..m
        if m > n_dense {
            build_mask(&f, &d_sel, &d_mask, n_dense, p0 + n_dense, m - n_dense);
            let mask = d2h(&d_mask, (m - n_dense) * ld_mask);
            let nw = fa_prefill_mask_words(p0 + m);
            for t in n_dense..m {
                let hm = host_mask_row(&sel[t * ld_sel..(t + 1) * ld_sel], p0 + t, nw);
                let gm = &mask[(t - n_dense) * ld_mask..(t - n_dense) * ld_mask + nw];
                assert_eq!(gm, &hm[..], "{label}: group mask row {t}");
            }
        }

        let d_new = upload(&gpu, &vec![0f32; m * NH * HD]);
        engine(&f, &d_q, &d_sel, &d_new, &d_mask, 0, p0, m, SUB_NEW);
        let d_old = upload(&gpu, &vec![0f32; m * NH * HD]);
        old_arm(&f, &d_q, &d_sel, &d_old, &pa, &pm, 0, p0, m);
        let (new, old) = (d2h(&d_new, m * NH * HD), d2h(&d_old, m * NH * HD));
        assert!(old.iter().all(|v| v.is_finite()), "{label}: old non-finite");
        let n_bad = new.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(n_bad, 0, "{label}: new has {n_bad} non-finite outputs");

        let (mut se, mut sr) = (0f64, 0f64);
        for (a, b) in new.iter().zip(&old) {
            let d = *a as f64 - *b as f64;
            se += d * d;
            sr += (*b as f64) * (*b as f64);
        }
        let rel_rms = (se / sr.max(1e-30)).sqrt();
        let rows = check_rows(m, n_dense);
        let (mut cos, mut abs) = (1f64, 0f64);
        for &t in &rows {
            for h in 0..NH {
                let r = host_ref(&f, &q, &sel, p0, t, h);
                let g: Vec<f64> = new[(t * NH + h) * HD..(t * NH + h + 1) * HD].iter().map(|&v| v as f64).collect();
                cos = cos.min(cosine(&g, &r));
                abs = abs.max(g.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max));
            }
        }
        println!("  {label}: p0={p0} m={m} dense={n_dense}: vs f64 ({} rows x {NH} heads) cos {cos:.7} abs {abs:.3e}; \
                  vs sparse_fa_m rel-rms {rel_rms:.3e}", rows.len());
        assert!(cos >= 0.9995 && abs <= 1e-2, "{label}: new vs f64 cos {cos} abs {abs}");
        assert!(rel_rms <= 1e-2, "{label}: new vs sparse_fa_m rel-rms {rel_rms}");
        n_cases += 1;
        min_cos = min_cos.min(cos);
        max_relrms = max_relrms.max(rel_rms);
    }
    println!("RAN q4e_fa_pf_acc cases={n_cases} min_cos={min_cos:.7} max_relrms={max_relrms:.3e}");
}

fn bits(gpu: &GpuDevice, out: &DeviceBuffer<f32>, row0: usize, rows: usize) -> Vec<u32> {
    gpu.sync();
    let v = d2h(out, (row0 + rows) * NH * HD);
    v[row0 * NH * HD..].iter().map(|x| x.to_bits()).collect()
}

fn ndiff(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q4e_fa_prefill_split_invariance() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(0xF425);
    let mut total_diff = 0usize;

    // Shape A: rows [0, 4096) from p0 = 0, max ctx 8192.
    {
        let (p0, m) = (0usize, 4096usize);
        let f = Fix::new(&gpu, 8192, m);
        let sel = gpu_select(&gpu, &f, &mut rng, p0, m);
        let q: Vec<f32> = (0..m * NH * HD).map(|_| rng.unit() * 4.0).collect();
        let (d_q, d_sel) = (upload(&gpu, &q), upload(&gpu, &sel));
        let d_mask = upload(&gpu, &vec![0u32; m * f.ld_mask()]);
        let fresh = || upload(&gpu, &vec![0f32; m * NH * HD]);

        let o1 = fresh();
        engine(&f, &d_q, &d_sel, &o1, &d_mask, 0, p0, m, SUB_NEW);
        let b1 = bits(&gpu, &o1, 0, m);
        assert!(b1.iter().all(|b| f32::from_bits(*b).is_finite()), "form (i) non-finite");

        // run-to-run repeat of (i)
        let o1b = fresh();
        engine(&f, &d_q, &d_sel, &o1b, &d_mask, 0, p0, m, SUB_NEW);
        let d_rr = ndiff(&b1, &bits(&gpu, &o1b, 0, m));

        // (ii) [0, 1000) + [1000, 4096)
        let o2 = fresh();
        engine(&f, &d_q, &d_sel, &o2, &d_mask, 0, 0, 1000, SUB_NEW);
        engine(&f, &d_q, &d_sel, &o2, &d_mask, 1000, 1000, m - 1000, SUB_NEW);
        let d_ii = ndiff(&b1, &bits(&gpu, &o2, 0, m));

        // (iii) one launch
        let o3 = fresh();
        one_launch(&f, &d_q, &d_sel, &o3, &d_mask, 0, p0, m);
        let d_iii = ndiff(&b1, &bits(&gpu, &o3, 0, m));

        // (iv) [0, 2051) + [2051, 4096)
        let o4 = fresh();
        engine(&f, &d_q, &d_sel, &o4, &d_mask, 0, 0, 2051, SUB_NEW);
        engine(&f, &d_q, &d_sel, &o4, &d_mask, 2051, 2051, m - 2051, SUB_NEW);
        let d_iv = ndiff(&b1, &bits(&gpu, &o4, 0, m));
        println!("  shape A: run-to-run {d_rr}, (ii) {d_ii}, (iii) {d_iii}, (iv) {d_iv} differing words");
        total_diff += d_rr + d_ii + d_iii + d_iv;
    }

    // Shape B (v): rows [4096, 8192) from p0 = 4096 at max ctx 17408: sub-batches of 2564 rows (mask rebuilt per
    // sub-batch, mask_row0 = 0) vs the same rows in one masked launch.
    let d_v;
    {
        let (p0, m) = (4096usize, 4096usize);
        let f = Fix::new(&gpu, 17408, p0 + m);
        let sel = gpu_select(&gpu, &f, &mut rng, p0, m);
        let q: Vec<f32> = (0..m * NH * HD).map(|_| rng.unit() * 4.0).collect();
        let (d_q, d_sel) = (upload(&gpu, &q), upload(&gpu, &sel));
        let d_mask = upload(&gpu, &vec![0u32; m * f.ld_mask()]);
        let (oa, ob) = (upload(&gpu, &vec![0f32; m * NH * HD]), upload(&gpu, &vec![0f32; m * NH * HD]));
        let n_sub = engine(&f, &d_q, &d_sel, &oa, &d_mask, 0, p0, m, SUB_NEW);
        assert_eq!(n_sub, 2, "form (v): expected 2 masked sub-batches of <= {SUB_NEW} rows");
        one_launch(&f, &d_q, &d_sel, &ob, &d_mask, 0, p0, m);
        let ba = bits(&gpu, &oa, 0, m);
        assert!(ba.iter().all(|b| f32::from_bits(*b).is_finite()), "form (v) non-finite");
        d_v = ndiff(&ba, &bits(&gpu, &ob, 0, m));
        println!("  shape B (v): {n_sub} sub-batches vs one masked launch: {d_v} differing words");
        total_diff += d_v;
    }
    assert_eq!(total_diff, 0, "rows differ across launch forms: {total_diff} words");
    println!("RAN q4e_fa_pf_split forms=5 ndiff={total_diff}");
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q4e_fa_prefill_bench() {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(0xF426);
    let m = 4096usize;
    let f = Fix::new(&gpu, MAX_CTX, 16384);
    let q: Vec<f32> = (0..m * NH * HD).map(|_| rng.unit() * 4.0).collect();
    let d_q = upload(&gpu, &q);
    // Selections for the four 4096-row calls at p0 = 0, 4096, 8192, 12288 (shape 4096 uses the first only).
    let sels: Vec<DeviceBuffer<i32>> = (0..4).map(|c| {
        let s = gpu_select(&gpu, &f, &mut rng, c * m, m);
        upload(&gpu, &s)
    }).collect();
    // Buffers allocated before every timed region: old scratch (76 rows, as the engine), new mask (<= SUB_NEW rows).
    let (pa, pm) = old_scratch(&gpu);
    let d_mask = upload(&gpu, &vec![0u32; SUB_NEW * f.ld_mask()]);
    let d_out_new = gpu.alloc::<f32>(m * NH * HD).unwrap();
    let d_out_old = gpu.alloc::<f32>(m * NH * HD).unwrap();

    for &shape in &[4096usize, 16384] {
        let n_calls = shape / m;
        let sub_new = std::cell::Cell::new(0usize);
        let new_run = || {
            let mut n = 0;
            for c in 0..n_calls { n += engine(&f, &d_q, &sels[c], &d_out_new, &d_mask, 0, c * m, m, SUB_NEW); }
            sub_new.set(n);
        };
        let n_old = std::cell::Cell::new(0usize);
        let old_run = || {
            let mut n = 0;
            for c in 0..n_calls { n += old_arm(&f, &d_q, &sels[c], &d_out_old, &pa, &pm, 0, c * m, m); }
            n_old.set(n);
        };
        let time = |fun: &dyn Fn()| -> f64 {
            fun();
            gpu.sync();
            let mut v = Vec::new();
            for _ in 0..5 {
                gpu.sync();
                let t = std::time::Instant::now();
                fun();
                gpu.sync();
                v.push(t.elapsed().as_secs_f64() * 1e3);
            }
            median(v)
        };
        let new_ms = time(&new_run);
        let old_ms = time(&old_run);
        let flops: f64 = (0..n_calls).map(|c| (0..m).map(|t| (n_sel(c * m + t, TOP_G) * NH * HD * 4) as f64).sum::<f64>()).sum();
        println!("Q4E-FA-PF-BENCH shape={shape} new_ms={new_ms:.3} old_ms={old_ms:.3} tflops={:.2} old_alloc=excluded \
                  sub_new={} sub_old={}", flops / new_ms / 1e9, sub_new.get(), n_old.get());
    }
    println!("RAN q4e_fa_pf_bench");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
