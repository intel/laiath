// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe PREFILL routed MoE of a Q5_K layer (`laiath_qwen4moe_moe_q5k_prefill`,
//! sycl/esimd_qwen4moe_moe_q5k_prefill.cpp) against the existing K-quant route of the same layer.
//!
//! Reference: the existing Q5_K MoE route of forward/qwen4moe_moe.rs at m = 1, `laiath_qwen4moe_moe_q5k_decode`
//! (the fused replacement of the `moe_kquant` chain at m = 1, same semantics: bf16(RNE) x, the gate_inp_bf16
//! router with f32 accumulate, top-8 ties -> lowest index, softmax over the 8, Q5_K SOA gate/up (legacy qh), Q6_K SOA
//! down, slot-order sum, f32 act), run once per row with an all-zero Q8_0 shared expert (scales and values 0: the
//! shared term is sigmoid(.) * 0 = 0, so the output is the routed sum). The prefill route of the engine (the
//! kquant hybrid of layers/moe_qwen.rs) is not callable from this crate; it uses the same router, top-k and weights.
//! Real weights of three Q5_K layers (32, 35, 39) of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), laid out as
//! the engine holds them (Q5_K SOA gate/up with legacy qh, Q6_K SOA down, bf16 router from
//! `laiath_esimd_f32_to_bf16_copy` of the f32 gate_inp). x = N(0,1) rows. The new route rounds act to bf16 (RNE)
//! as the down MMA operand (the reference keeps f32 act), so it is compared within a tolerance: per row
//! rel_l2 <= 1e-2 and max |got - ref| <= 1e-2 * max |ref|, over the rows whose top-8 expert set is the same in
//! both routes (the two routers sum the same bf16 products in a different order; a row whose 8th/9th logits sit
//! within that rounding may select another expert; at most 8 such rows of 4096 are allowed and printed).
//! Cases: m = 1, 5, 64, 65, 500, 2048, 2549, 4096 (each m call also bit-identical to the first m rows of the m = 4096 call:
//! rows are independent of m and of the tile split), a second call bit-identical, an exact tie at the 8th/9th
//! logit (router row of the 9th expert := row of the 8th: the logits are bit-equal and the new route keeps the
//! lower expert index, as the reference), a NaN input row (that row is all NaN in both routes: no logit > -inf,
//! slot experts 0 with NaN weights; every other row bit-identical to the clean call), a skewed load (all 4096 rows
//! the same token: all pairs on the same 8 experts, 4096 pairs each; every row bit-identical), the -4 argument
//! contract, a control (another x gives a far-off out), and a cold timing at m = 4096, 2048 and 500 (layers rotated;
//! printed as MOE-Q5K-PREFILL-TIME, not asserted).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_moe_q5k_prefill_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_moe_q5k_decode, laiath_qwen4moe_moe_q5k_prefill, moe_q5k_prefill_scratch_bytes,
    MOE_Q5K_PREFILL_M_MAX, MOE_Q5K_PREFILL_SHAPE,
};
use laiath_model::gguf::GgufFile;

const HIDDEN: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const Q5_BLK: usize = 176;
const Q6_BLK: usize = 210;
const MMAX: usize = 4096;
const LAYERS: [usize; 3] = [32, 35, 39];

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

fn read_tensor(gguf: &GgufFile, name: &str, dtype: u32, nbytes: usize) -> Vec<u8> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.dtype, dtype, "{name}: dtype {} != {dtype}", t.dtype);
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    b
}

/// Split fixed-size blocks into planes of the given (offset, width) fields.
fn planes(b: &[u8], blk: usize, fields: &[(usize, usize)]) -> Vec<Vec<u8>> {
    assert_eq!(b.len() % blk, 0);
    fields.iter().map(|&(o, w)| b.chunks_exact(blk).flat_map(|c| c[o..o + w].iter().copied()).collect()).collect()
}

fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// One layer on the device in the engine's layout (router f32 + bf16 shadow, Q5_K SOA gate/up, Q6_K SOA down).
struct Layer {
    id: usize,
    router_host: Vec<f32>,
    router_f32: DeviceBuffer<f32>,
    router: DeviceBuffer<u16>,
    gate: Vec<DeviceBuffer<u8>>, // d, dmin, scales, qh, qs
    up: Vec<DeviceBuffer<u8>>,
    down: Vec<DeviceBuffer<u8>>, // ql, qh, scales, d
}

impl Layer {
    /// router (bf16) := bf16(router_f32), the engine's gate_inp_bf16 conversion.
    fn sync_router(&self) {
        unsafe {
            assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(self.router_f32.as_ptr(), self.router.as_mut_ptr(), (NEXP * HIDDEN) as i32), 0);
        }
    }
}

fn load_layer(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let q5b = NEXP * FFN * (HIDDEN / 256) * Q5_BLK;
    let q6b = NEXP * HIDDEN * (FFN / 256) * Q6_BLK;
    let q5f = [(0, 2), (2, 2), (4, 12), (16, 32), (48, 128)];
    let router_host = f32s(&read_tensor(gguf, &n("ffn_gate_inp"), 0, NEXP * HIDDEN * 4));
    let w = Layer {
        id: l,
        router_f32: upload(gpu, &router_host),
        router: gpu.alloc::<u16>(NEXP * HIDDEN).unwrap(),
        router_host,
        gate: planes(&read_tensor(gguf, &n("ffn_gate_exps"), 13, q5b), Q5_BLK, &q5f).iter().map(|p| upload(gpu, p)).collect(),
        up: planes(&read_tensor(gguf, &n("ffn_up_exps"), 13, q5b), Q5_BLK, &q5f).iter().map(|p| upload(gpu, p)).collect(),
        down: planes(&read_tensor(gguf, &n("ffn_down_exps"), 14, q6b), Q6_BLK, &[(0, 128), (128, 64), (192, 16), (208, 2)])
            .iter().map(|p| upload(gpu, p)).collect(),
    };
    w.sync_router();
    gpu.sync();
    w
}

/// Scratch of the per-row reference (zero Q8_0 shared expert; idx / wgt kept per row).
struct RefScratch {
    sh_sc: DeviceBuffer<u16>,
    sh_va: DeviceBuffer<i8>,
    sh_gin: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    wgt: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    sha: DeviceBuffer<f32>,
    ssc: DeviceBuffer<f32>,
    xr: DeviceBuffer<f32>,
    xs: DeviceBuffer<f32>,
    ctr: DeviceBuffer<u32>,
}

impl RefScratch {
    fn new(gpu: &GpuDevice) -> Self {
        RefScratch {
            sh_sc: upload(gpu, &vec![0u16; HIDDEN * FFN / 32]),
            sh_va: upload(gpu, &vec![0i8; HIDDEN * FFN]),
            sh_gin: upload(gpu, &vec![0f32; HIDDEN]),
            logits: gpu.alloc(NEXP).unwrap(), idx: gpu.alloc(MMAX * K).unwrap(), wgt: gpu.alloc(MMAX * K).unwrap(),
            act: gpu.alloc(K * FFN).unwrap(), sha: gpu.alloc(FFN).unwrap(), ssc: gpu.alloc(16).unwrap(),
            xr: gpu.alloc(HIDDEN).unwrap(), xs: gpu.alloc(64).unwrap(), ctr: upload(gpu, &[0u32; 16]),
        }
    }
}

/// Reference over `m` rows of `x` into `out`: `laiath_qwen4moe_moe_q5k_decode` per row; row t's expert ids land in
/// `s.idx[t * 8..]`.
fn reference(w: &Layer, s: &RefScratch, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, m: usize) {
    let h = |b: &DeviceBuffer<u8>| b.as_ptr() as *const u16;
    for t in 0..m {
        let rc = unsafe {
            laiath_qwen4moe_moe_q5k_decode(
                x.as_ptr().add(t * HIDDEN), w.router.as_ptr(),
                h(&w.gate[0]), h(&w.gate[1]), w.gate[2].as_ptr(), w.gate[3].as_ptr(), w.gate[4].as_ptr(),
                h(&w.up[0]), h(&w.up[1]), w.up[2].as_ptr(), w.up[3].as_ptr(), w.up[4].as_ptr(),
                w.down[0].as_ptr(), w.down[1].as_ptr(), w.down[2].as_ptr() as *const i8, h(&w.down[3]),
                s.sh_sc.as_ptr(), s.sh_va.as_ptr(), s.sh_sc.as_ptr(), s.sh_va.as_ptr(), s.sh_sc.as_ptr(), s.sh_va.as_ptr(),
                s.sh_gin.as_ptr(), out.as_mut_ptr().add(t * HIDDEN), s.logits.as_mut_ptr(),
                s.idx.as_mut_ptr().add(t * K), s.wgt.as_mut_ptr().add(t * K), s.act.as_mut_ptr(), s.sha.as_mut_ptr(),
                s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(), s.ctr.as_mut_ptr(),
                HIDDEN as i32, FFN as i32, NEXP as i32, K as i32)
        };
        assert_eq!(rc, 0, "reference q5k_decode row {t} rc={rc}");
    }
}

/// The new call; raw pointers so the -4 checks can pass bad ones.
#[allow(clippy::too_many_arguments)]
fn fused(w: &Layer, x: *const f32, out: *mut f32, scr: *mut u8, scr_bytes: usize, m: usize,
         shape: (usize, usize, usize, usize)) -> i32 {
    let (hidden, ffn, n_experts, k) = shape;
    let h = |b: &DeviceBuffer<u8>| b.as_ptr() as *const u16;
    unsafe {
        laiath_qwen4moe_moe_q5k_prefill(
            x, w.router.as_ptr(),
            h(&w.gate[0]), h(&w.gate[1]), w.gate[2].as_ptr(), w.gate[3].as_ptr(), w.gate[4].as_ptr(),
            h(&w.up[0]), h(&w.up[1]), w.up[2].as_ptr(), w.up[3].as_ptr(), w.up[4].as_ptr(),
            w.down[0].as_ptr(), w.down[1].as_ptr(), w.down[2].as_ptr() as *const i8, h(&w.down[3]),
            out, scr, scr_bytes as i64, m as i32, hidden as i32, ffn as i32, n_experts as i32, k as i32)
    }
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() }

/// (worst per-row rel_l2, max |got - want|, max |want|) over the rows of `want`.
fn compare(got: &[f32], want: &[f32]) -> (f32, f32, f32) {
    let (mut wl2, mut ma, mut mr) = (0f32, 0f32, 0f32);
    for (g, w) in got.chunks_exact(HIDDEN).zip(want.chunks_exact(HIDDEN)) {
        let (mut num, mut den) = (0f64, 0f64);
        for (a, b) in g.iter().zip(w) {
            let d = (*a - *b) as f64;
            num += d * d;
            den += (*b as f64) * (*b as f64);
            ma = ma.max((a - b).abs());
            mr = mr.max(b.abs());
        }
        wl2 = wl2.max((num / den.max(1e-30)).sqrt() as f32);
    }
    (wl2, ma, mr)
}

/// Sorted expert set of row t from an idx array [m * 8].
fn set_of(idx: &[i32], t: usize) -> Vec<i32> {
    let mut v = idx[t * K..(t + 1) * K].to_vec();
    v.sort_unstable();
    v
}

/// The new route's idx [m, 8] from its scratch (kernel layout: logits f32 [m, 256] at byte 0, idx i32 [m, 8] next,
/// 256-byte aligned).
fn new_idx(scr: &DeviceBuffer<u8>, m: usize) -> Vec<i32> {
    let off = (m * NEXP * 4 + 255) & !255;
    let b = d2h(scr, off + m * K * 4);
    b[off..].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_q5k_prefill_matches_reference() {
    assert_eq!(MOE_Q5K_PREFILL_SHAPE, (HIDDEN, FFN, NEXP, K));
    assert_eq!(MOE_Q5K_PREFILL_M_MAX, MMAX);
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let rs = RefScratch::new(&gpu);
    let sb = moe_q5k_prefill_scratch_bytes(MMAX);
    let d_scr = gpu.alloc::<u8>(sb).unwrap();
    let d_ref = gpu.alloc::<f32>(MMAX * HIDDEN).unwrap();
    let d_out = gpu.alloc::<f32>(MMAX * HIDDEN).unwrap();
    let d_x = gpu.alloc::<f32>(MMAX * HIDDEN + 4).unwrap();
    let ok = |tag: &str, got: &[f32], want: &[f32]| {
        let (wl2, ma, mr) = compare(got, want);
        println!("MOE-Q5K-PREFILL {tag}: worst_row_rel_l2={wl2:.3e} max_abs={ma:.3e} max_ref={mr:.3e}");
        assert!(mr > 0.0, "{tag}: reference is all zero");
        assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite output");
        assert!(wl2 <= 1e-2, "{tag}: worst row rel_l2 {wl2} > 1e-2");
        assert!(ma <= 1e-2 * mr, "{tag}: max_abs {ma} > 1e-2 * max_ref {mr}");
    };
    let run = |w: &Layer, m: usize| -> Vec<f32> {
        assert_eq!(fused(w, d_x.as_ptr(), d_out.as_mut_ptr(), d_scr.as_mut_ptr(), sb, m, MOE_Q5K_PREFILL_SHAPE), 0);
        gpu.sync();
        d2h(&d_out, m * HIDDEN)
    };
    // Rows of `v` (m rows) restricted to `rows`.
    let pick = |v: &[f32], rows: &[usize]| rows.iter().flat_map(|&t| v[t * HIDDEN..(t + 1) * HIDDEN].to_vec()).collect::<Vec<f32>>();

    let layers: Vec<Layer> = LAYERS.iter().map(|&l| load_layer(&gpu, &gguf, l)).collect();
    for w in &layers {
        let layer = w.id;
        let mut rng = Rng::new(0x9F_2027 + layer as u64);
        let x: Vec<f32> = (0..MMAX * HIDDEN).map(|_| rng.normal()).collect();
        d_x.copy_from_host(&x).unwrap();
        reference(w, &rs, &d_x, &d_ref, MMAX);
        gpu.sync();
        let want = d2h(&d_ref, MMAX * HIDDEN);
        let ref_idx = d2h(&rs.idx, MMAX * K);
        let full = run(w, MMAX);
        let got_idx = new_idx(&d_scr, MMAX);
        let flips: Vec<usize> = (0..MMAX).filter(|&t| set_of(&got_idx, t) != set_of(&ref_idx, t)).collect();
        for &t in &flips {
            println!("MOE-Q5K-PREFILL layer={layer} top-8 set differs at row {t}: new {:?} ref {:?}",
                     set_of(&got_idx, t), set_of(&ref_idx, t));
        }
        assert!(flips.len() <= 8, "layer {layer}: {} rows with a different top-8 set", flips.len());
        let same = |m: usize| (0..m).filter(|t| !flips.contains(t)).collect::<Vec<usize>>();
        let rows = same(MMAX);
        ok(&format!("layer={layer} m=4096 ({} of 4096 rows, {} top-8 flips)", rows.len(), flips.len()),
           &pick(&full, &rows), &pick(&want, &rows));
        assert_eq!(bits(&run(w, MMAX)), bits(&full), "layer {layer}: second m=4096 call not bit-identical");
        for &m in &[1usize, 5, 64, 65, 500, 2048, 2549] {
            let got = run(w, m);
            let rows = same(m);
            ok(&format!("layer={layer} m={m}"), &pick(&got, &rows), &pick(&want, &rows));
            assert_eq!(bits(&got), bits(&full[..m * HIDDEN]), "layer {layer} m={m}: rows differ from the m=4096 call");
        }

        // Control: another x gives a far-off output.
        let x2: Vec<f32> = (0..64 * HIDDEN).map(|_| rng.normal()).collect();
        d_x.copy_from_host(&x2).unwrap();
        let other = run(w, 64);
        let (_, d_ctl, mr) = compare(&other, &want[..64 * HIDDEN]);
        assert!(d_ctl > 0.2 * mr, "layer {layer}: control: another x gives a close output ({d_ctl} vs {mr})");

        // NaN row: m = 65, row 3 holds one NaN.
        let mut xn = x[..65 * HIDDEN].to_vec();
        xn[3 * HIDDEN + 5] = f32::NAN;
        d_x.copy_from_host(&xn).unwrap();
        let gn = run(w, 65);
        reference(w, &rs, &d_x, &d_ref, 65);
        gpu.sync();
        let cn = d2h(&d_ref, 65 * HIDDEN);
        let nan_new = gn[3 * HIDDEN..4 * HIDDEN].iter().filter(|v| v.is_nan()).count();
        let nan_ref = cn[3 * HIDDEN..4 * HIDDEN].iter().filter(|v| v.is_nan()).count();
        println!("MOE-Q5K-PREFILL layer={layer} NaN row 3: new {nan_new}/{HIDDEN} NaN, reference {nan_ref}/{HIDDEN} NaN");
        assert_eq!(nan_new, HIDDEN, "NaN row: new output row is not all NaN");
        assert_eq!(nan_ref, HIDDEN, "NaN row: reference output row is not all NaN (reference contract changed)");
        for t in (0..65).filter(|&t| t != 3) {
            assert_eq!(bits(&gn[t * HIDDEN..(t + 1) * HIDDEN]), bits(&full[t * HIDDEN..(t + 1) * HIDDEN]),
                "NaN row: row {t} changed");
        }

        // Skewed load: every row = row 0 (all 4096 rows on the same 8 experts).
        let xs: Vec<f32> = (0..MMAX).flat_map(|_| x[..HIDDEN].to_vec()).collect();
        d_x.copy_from_host(&xs).unwrap();
        let gs = run(w, MMAX);
        for t in 1..MMAX {
            assert_eq!(bits(&gs[t * HIDDEN..(t + 1) * HIDDEN]), bits(&gs[..HIDDEN]), "skewed: row {t} != row 0");
        }
        assert_eq!(bits(&gs[..HIDDEN]), bits(&full[..HIDDEN]), "skewed: row 0 differs from the balanced call");

        // Exact tie at the 8th / 9th logit of token 0: router row q := row p (ranks 7 / 8 of token 0 in the new
        // route's logits). Both routes must keep the lower index; compare all 64 rows with the reference.
        d_x.copy_from_host(&x[..64 * HIDDEN]).unwrap();
        let _ = run(w, 64);
        let lg: Vec<f32> = d2h(&d_scr, NEXP * 4).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut o: Vec<usize> = (0..NEXP).collect();
        o.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap().then(a.cmp(&b)));
        let (p, q) = (o[7], o[8]);
        let mut r2 = w.router_host.clone();
        let src = r2[p * HIDDEN..(p + 1) * HIDDEN].to_vec();
        r2[q * HIDDEN..(q + 1) * HIDDEN].copy_from_slice(&src);
        w.router_f32.copy_from_host(&r2).unwrap();
        w.sync_router();
        let gt = run(w, 64);
        let scr = d2h(&d_scr, 64 * NEXP * 4);
        let word = |b: usize| u32::from_le_bytes([scr[b], scr[b + 1], scr[b + 2], scr[b + 3]]);
        let (new_lp, new_lq) = (word(p * 4), word(q * 4));
        let new_sel = set_of(&new_idx(&d_scr, 64), 0);
        reference(w, &rs, &d_x, &d_ref, 64);
        gpu.sync();
        let ct = d2h(&d_ref, 64 * HIDDEN);
        let ref_sel = set_of(&d2h(&rs.idx, 64 * K), 0);
        let (keep, drop) = (p.min(q) as i32, p.max(q) as i32);
        println!("MOE-Q5K-PREFILL layer={layer} tie token=0 experts {p}/{q}: new logits bit-tied={} idx {new_sel:?}; reference idx {ref_sel:?}",
                 new_lp == new_lq);
        assert_eq!(new_lp, new_lq, "tie setup: the new route's logits of {p} and {q} differ");
        assert!(new_sel.contains(&keep) && !new_sel.contains(&drop), "tie: the new route did not keep the lower index {keep}");
        assert!(ref_sel.contains(&keep) && !ref_sel.contains(&drop), "tie: the reference did not keep the lower index {keep}");
        let tie_rows = (0..64).filter(|t| !flips.contains(t)).collect::<Vec<usize>>();
        ok(&format!("layer={layer} tie case ({} rows)", tie_rows.len()), &pick(&gt, &tie_rows), &pick(&ct, &tie_rows));
        w.router_f32.copy_from_host(&w.router_host).unwrap();
        w.sync_router();
        gpu.sync();

        // Bad arguments: -4, no launch.
        let shp = MOE_Q5K_PREFILL_SHAPE;
        let (xp, op, sp) = (d_x.as_ptr(), d_out.as_mut_ptr(), d_scr.as_mut_ptr());
        assert_eq!(fused(w, xp, op, sp, sb, 64, (shp.0, shp.1, shp.2, 4)), -4);
        assert_eq!(fused(w, xp, op, sp, sb, 64, (1024, shp.1, shp.2, shp.3)), -4);
        assert_eq!(fused(w, xp, op, sp, sb, 64, (shp.0, 768, shp.2, shp.3)), -4);
        assert_eq!(fused(w, xp, op, sp, sb, 64, (shp.0, shp.1, 128, shp.3)), -4);
        assert_eq!(fused(w, xp, op, sp, sb, 0, shp), -4);
        assert_eq!(fused(w, xp, op, sp, sb, MMAX + 1, shp), -4);
        assert_eq!(fused(w, xp, op, sp, moe_q5k_prefill_scratch_bytes(64) - 1, 64, shp), -4);
        assert_eq!(fused(w, unsafe { xp.add(1) }, op, sp, sb, 64, shp), -4);
        assert_eq!(fused(w, std::ptr::null(), op, sp, sb, 64, shp), -4);
    }

    // Cold timing: one call per layer in rotation (each layer's weights, ~570 MB, evict the previous layer's).
    let mut rng = Rng::new(0x7_2027);
    let x: Vec<f32> = (0..MMAX * HIDDEN).map(|_| rng.normal()).collect();
    d_x.copy_from_host(&x).unwrap();
    for &m in &[MMAX, 2048, 500] {
        let mut ms = Vec::new();
        for rep in 0..4 {
            for w in &layers {
                gpu.sync();
                let t0 = std::time::Instant::now();
                assert_eq!(fused(w, d_x.as_ptr(), d_out.as_mut_ptr(), d_scr.as_mut_ptr(), sb, m, MOE_Q5K_PREFILL_SHAPE), 0);
                gpu.sync();
                if rep > 0 {
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("MOE-Q5K-PREFILL-TIME m={m} cold ms: min {:.3} median {:.3} max {:.3} (n={})",
                 ms[0], ms[ms.len() / 2], ms[ms.len() - 1], ms.len());
    }
    println!("*** PASS (qwen4moe moe q5k prefill) ***");
}
