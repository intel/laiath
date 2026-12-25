// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe PREFILL routed MoE of an IQ4_XS layer (`laiath_qwen4moe_moe_iq4_prefill`,
//! sycl/esimd_qwen4moe_moe_iq4_prefill.cpp) against the 64-row-slice chain it replaces in forward/qwen4moe_moe.rs
//! `moe_prefill_layer` (IQ4_XS arm, `moe_iq4xs_routed` per slice): laiath_matvec_f32_batched (router) ->
//! laiath_top_k_softmax_batched -> laiath_moe_iq4xs_gate_up_swiglu_rows_f32 ->
//! laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch -> laiath_moe_weighted_sum_f32_m (routed sum only).
//!
//! Real weights of two IQ4_XS layers (0 and 5) of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), laid out as
//! the engine holds them (IQ4_XS raw rows, Q5_K SOA planes with legacy qh). x = N(0,1) rows. The new route rounds
//! x and act to bf16 (RNE) as the MMA operands (the weights enter as exact integer codes), so it is compared to the
//! f32 chain within a tolerance: per row rel_l2 <= 1e-2 and max |got - ref| <= 1e-2 * max |ref| (measured on
//! layer 2: rel_l2 <= 4.0e-3, max abs 2.1e-2 of max |ref| 6.15).
//! Cases: m = 1, 5, 64, 65, 500, 2048, 2549, 4096 (each m call also bit-identical to the first m rows of the m = 4096 call:
//! rows are independent of m and of the tile split), a second call bit-identical, an exact tie at the 8th/9th
//! logit (router row of the 9th expert := row of the 8th, the two logits bit-equal in both routes: the new route
//! keeps the lower expert index (task rule, as laiath_qwen4moe_moe_iq4xs_decode); the chain's
//! laiath_top_k_softmax_batched was measured to keep the higher one (17/118 -> 118, 233/246 -> 246), so the tie row
//! is compared with the chain only when the chain kept the same expert, every other row always), a NaN
//! input row (that row is all NaN, as the chain gives: no logit > -inf, slot experts 0 with NaN weights; every
//! other row bit-identical to the clean call), a skewed load (all 4096 rows the same token: all pairs on the same
//! 8 experts, 4096 pairs each; every row bit-identical), the -4 argument contract, and a control (another x gives
//! a far-off out).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips).
//! Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_qwen4moe_moe_iq4_prefill_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use std::io::{Read, Seek, SeekFrom};

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch;
use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{
    laiath_moe_iq4xs_gate_up_swiglu_rows_f32, laiath_qwen4moe_moe_iq4_prefill, moe_iq4_prefill_scratch_bytes,
    MOE_IQ4_PREFILL_M_MAX, MOE_IQ4_PREFILL_SHAPE,
};
use laiath_model::gguf::GgufFile;

const HIDDEN: usize = 2048;
const FFN: usize = 512;
const NEXP: usize = 256;
const K: usize = 8;
const IQ4_BLK: usize = 136;
const Q5_BLK: usize = 176;
const SLICE: usize = 64;
const MMAX: usize = 4096;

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

/// One layer on the device in the engine's layout (router f32, IQ4_XS raw gate/up, Q5_K SOA down).
struct Layer {
    router_host: Vec<f32>,
    router: DeviceBuffer<f32>,
    gate: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    down: Vec<DeviceBuffer<u8>>, // d, dmin, scales, qh, qs
}

fn load_layer(gpu: &GpuDevice, gguf: &GgufFile, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.{s}.weight");
    let iqb = NEXP * FFN * (HIDDEN / 256) * IQ4_BLK;
    let q5b = NEXP * HIDDEN * (FFN / 256) * Q5_BLK;
    let router_host = f32s(&read_tensor(gguf, &n("ffn_gate_inp"), 0, NEXP * HIDDEN * 4));
    Layer {
        router: upload(gpu, &router_host),
        router_host,
        gate: upload(gpu, &read_tensor(gguf, &n("ffn_gate_exps"), 23, iqb)),
        up: upload(gpu, &read_tensor(gguf, &n("ffn_up_exps"), 23, iqb)),
        down: planes(&read_tensor(gguf, &n("ffn_down_exps"), 13, q5b), Q5_BLK,
                     &[(0, 2), (2, 2), (4, 12), (16, 32), (48, 128)])
            .iter().map(|p| upload(gpu, p)).collect(),
    }
}

/// Per-slice scratch of the chain.
struct ChainScratch {
    logits: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    wgt: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    down_out: DeviceBuffer<f32>,
}

impl ChainScratch {
    fn new(gpu: &GpuDevice) -> Self {
        ChainScratch {
            logits: gpu.alloc(SLICE * NEXP).unwrap(), idx: gpu.alloc(SLICE * K).unwrap(), wgt: gpu.alloc(SLICE * K).unwrap(),
            act: gpu.alloc(SLICE * K * FFN).unwrap(), down_out: gpu.alloc(SLICE * K * HIDDEN).unwrap(),
        }
    }
}

/// The 64-row-slice chain of `moe_prefill_layer` (IQ4_XS arm, routed part) over `m` rows of `x` into `out`.
/// `s.idx` / `s.wgt` keep the routing of the last slice.
fn chain(w: &Layer, s: &ChainScratch, x: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, m: usize) {
    let stride = (FFN * (HIDDEN / 256) * IQ4_BLK) as i64;
    let mut r0 = 0usize;
    while r0 < m {
        let n = SLICE.min(m - r0);
        let (xs, os) = unsafe { (x.as_ptr().add(r0 * HIDDEN), out.as_mut_ptr().add(r0 * HIDDEN)) };
        let (ni, rows) = (n as i32, (n * K) as i32);
        unsafe {
            assert_eq!(ew::laiath_matvec_f32_batched(w.router.as_ptr(), xs, s.logits.as_mut_ptr(), ni, NEXP as i32, HIDDEN as i32), 0);
            assert_eq!(ew::laiath_top_k_softmax_batched(s.logits.as_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), ni, NEXP as i32, K as i32), 0);
            assert_eq!(laiath_moe_iq4xs_gate_up_swiglu_rows_f32(
                w.gate.as_ptr(), w.up.as_ptr(), stride, xs, s.idx.as_ptr(), s.act.as_mut_ptr(),
                rows, FFN as i32, HIDDEN as i32, K as i32, NEXP as i32), 0);
            assert_eq!(laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(
                w.down[0].as_ptr(), w.down[1].as_ptr(), w.down[2].as_ptr(), w.down[3].as_ptr(), w.down[4].as_ptr(),
                s.idx.as_ptr(), s.act.as_ptr(), s.down_out.as_mut_ptr(), HIDDEN as i32, FFN as i32, rows), 0);
            assert_eq!(ew::laiath_moe_weighted_sum_f32_m(
                s.down_out.as_ptr(), s.wgt.as_ptr(), std::ptr::null(), os, std::ptr::null_mut(),
                ni, K as i32, HIDDEN as i32), 0);
        }
        r0 += n;
    }
}

/// The new call; raw pointers so the -4 checks can pass bad ones.
#[allow(clippy::too_many_arguments)]
fn fused(w: &Layer, x: *const f32, out: *mut f32, scr: *mut u8, scr_bytes: usize, m: usize,
         shape: (usize, usize, usize, usize)) -> i32 {
    let (hidden, ffn, n_experts, k) = shape;
    unsafe {
        laiath_qwen4moe_moe_iq4_prefill(
            x, w.router.as_ptr(), w.gate.as_ptr(), w.up.as_ptr(),
            w.down[0].as_ptr() as *const u16, w.down[1].as_ptr() as *const u16, w.down[2].as_ptr(),
            w.down[3].as_ptr(), w.down[4].as_ptr(), out, scr, scr_bytes as i64,
            m as i32, hidden as i32, ffn as i32, n_experts as i32, k as i32)
    }
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() }

/// (worst per-row rel_l2, max |got - want|, max |want|) over rows of `want` that are finite.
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

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_moe_iq4_prefill_matches_chain() {
    assert_eq!(MOE_IQ4_PREFILL_SHAPE, (HIDDEN, FFN, NEXP, K));
    assert_eq!(MOE_IQ4_PREFILL_M_MAX, MMAX);
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let cs = ChainScratch::new(&gpu);
    let sb = moe_iq4_prefill_scratch_bytes(MMAX);
    let d_scr = gpu.alloc::<u8>(sb).unwrap();
    let d_ref = gpu.alloc::<f32>(MMAX * HIDDEN).unwrap();
    let d_out = gpu.alloc::<f32>(MMAX * HIDDEN).unwrap();
    let d_x = gpu.alloc::<f32>(MMAX * HIDDEN + 4).unwrap();
    let ok = |tag: &str, got: &[f32], want: &[f32]| {
        let (wl2, ma, mr) = compare(got, want);
        println!("MOE-PREFILL {tag}: worst_row_rel_l2={wl2:.3e} max_abs={ma:.3e} max_ref={mr:.3e}");
        assert!(mr > 0.0, "{tag}: reference is all zero");
        assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite output");
        assert!(wl2 <= 1e-2, "{tag}: worst row rel_l2 {wl2} > 1e-2");
        assert!(ma <= 1e-2 * mr, "{tag}: max_abs {ma} > 1e-2 * max_ref {mr}");
    };
    let run = |w: &Layer, m: usize| -> Vec<f32> {
        assert_eq!(fused(w, d_x.as_ptr(), d_out.as_mut_ptr(), d_scr.as_mut_ptr(), sb, m, MOE_IQ4_PREFILL_SHAPE), 0);
        gpu.sync();
        d2h(&d_out, m * HIDDEN)
    };

    for &layer in &[0usize, 5] {
        let w = load_layer(&gpu, &gguf, layer);
        let mut rng = Rng::new(0x9F_2026 + layer as u64);
        let x: Vec<f32> = (0..MMAX * HIDDEN).map(|_| rng.normal()).collect();
        d_x.copy_from_host(&x).unwrap();
        chain(&w, &cs, &d_x, &d_ref, MMAX);
        gpu.sync();
        let want = d2h(&d_ref, MMAX * HIDDEN);
        let full = run(&w, MMAX);
        ok(&format!("layer={layer} m=4096"), &full, &want);
        assert_eq!(bits(&run(&w, MMAX)), bits(&full), "layer {layer}: second m=4096 call not bit-identical");
        for &m in &[1usize, 5, 64, 65, 500, 2048, 2549] {
            let got = run(&w, m);
            ok(&format!("layer={layer} m={m}"), &got, &want[..m * HIDDEN]);
            assert_eq!(bits(&got), bits(&full[..m * HIDDEN]), "layer {layer} m={m}: rows differ from the m=4096 call");
        }

        // Control: another x gives a far-off output.
        let x2: Vec<f32> = (0..64 * HIDDEN).map(|_| rng.normal()).collect();
        d_x.copy_from_host(&x2).unwrap();
        let other = run(&w, 64);
        let (_, d_ctl, mr) = compare(&other, &want[..64 * HIDDEN]);
        assert!(d_ctl > 0.2 * mr, "layer {layer}: control: another x gives a close output ({d_ctl} vs {mr})");

        // NaN row: m = 65, row 3 holds one NaN.
        let mut xn = x[..65 * HIDDEN].to_vec();
        xn[3 * HIDDEN + 5] = f32::NAN;
        d_x.copy_from_host(&xn).unwrap();
        let gn = run(&w, 65);
        chain(&w, &cs, &d_x, &d_ref, 65);
        gpu.sync();
        let cn = d2h(&d_ref, 65 * HIDDEN);
        let nan_new = gn[3 * HIDDEN..4 * HIDDEN].iter().filter(|v| v.is_nan()).count();
        let nan_chain = cn[3 * HIDDEN..4 * HIDDEN].iter().filter(|v| v.is_nan()).count();
        println!("MOE-PREFILL layer={layer} NaN row 3: new {nan_new}/{HIDDEN} NaN, chain {nan_chain}/{HIDDEN} NaN");
        assert_eq!(nan_new, HIDDEN, "NaN row: new output row is not all NaN");
        assert_eq!(nan_chain, HIDDEN, "NaN row: chain output row is not all NaN (baseline contract changed)");
        for t in (0..65).filter(|&t| t != 3) {
            assert_eq!(bits(&gn[t * HIDDEN..(t + 1) * HIDDEN]), bits(&full[t * HIDDEN..(t + 1) * HIDDEN]),
                "NaN row: row {t} changed");
        }

        // Skewed load: every row = row 0 (all 4096 rows on the same 8 experts).
        let xs: Vec<f32> = (0..MMAX).flat_map(|_| x[..HIDDEN].to_vec()).collect();
        d_x.copy_from_host(&xs).unwrap();
        let gs = run(&w, MMAX);
        for t in 1..MMAX {
            assert_eq!(bits(&gs[t * HIDDEN..(t + 1) * HIDDEN]), bits(&gs[..HIDDEN]), "skewed: row {t} != row 0");
        }
        assert_eq!(bits(&gs[..HIDDEN]), bits(&full[..HIDDEN]), "skewed: row 0 differs from the balanced call");

        // Exact tie at the 8th / 9th logit: router row q := row p, (p, q) the ranks 7 / 8 of some token (the first
        // token whose lower index is also the lower lane index mod 32). The new route must keep the lower index;
        // compare with the chain on 64 rows.
        let lg = {
            let d_lg = gpu.alloc::<f32>(SLICE * NEXP).unwrap();
            d_x.copy_from_host(&x[..SLICE * HIDDEN]).unwrap();
            unsafe {
                assert_eq!(ew::laiath_matvec_f32_batched(w.router.as_ptr(), d_x.as_ptr(), d_lg.as_mut_ptr(),
                    SLICE as i32, NEXP as i32, HIDDEN as i32), 0);
            }
            gpu.sync();
            d2h(&d_lg, SLICE * NEXP)
        };
        let (tok, p, q) = (0..SLICE)
            .find_map(|t| {
                let l = &lg[t * NEXP..(t + 1) * NEXP];
                let mut o: Vec<usize> = (0..NEXP).collect();
                o.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
                let (p, q) = (o[7], o[8]);
                (p.min(q) % 32 <= p.max(q) % 32).then_some((t, p, q))
            })
            .expect("no token with a lane-ordered 8th/9th pair");
        let mut r2 = w.router_host.clone();
        let src = r2[p * HIDDEN..(p + 1) * HIDDEN].to_vec();
        r2[q * HIDDEN..(q + 1) * HIDDEN].copy_from_slice(&src);
        w.router.copy_from_host(&r2).unwrap();
        let gt = run(&w, SLICE);
        // The new route's own logits / idx (scratch layout of the kernel: logits f32 [m, 256] at byte 0, idx i32
        // [m, 8] at byte m * 1024).
        let scr = d2h(&d_scr, SLICE * NEXP * 4 + SLICE * K * 4);
        let word = |b: usize| u32::from_le_bytes([scr[b], scr[b + 1], scr[b + 2], scr[b + 3]]);
        let new_lp = word((tok * NEXP + p) * 4);
        let new_lq = word((tok * NEXP + q) * 4);
        let new_sel: Vec<i32> = (0..K).map(|j| word(SLICE * NEXP * 4 + (tok * K + j) * 4) as i32).collect();
        chain(&w, &cs, &d_x, &d_ref, SLICE);
        gpu.sync();
        let ct = d2h(&d_ref, SLICE * HIDDEN);
        let ci = d2h(&cs.idx, SLICE * K);
        let cl = d2h(&cs.logits, SLICE * NEXP);
        let chain_sel = &ci[tok * K..(tok + 1) * K];
        let keep = p.min(q) as i32;
        let drop = p.max(q) as i32;
        let chain_tied = cl[tok * NEXP + p].to_bits() == cl[tok * NEXP + q].to_bits();
        println!("MOE-PREFILL layer={layer} tie token={tok} experts {p}/{q}: new logits bit-tied={} idx {new_sel:?};                   chain logits {:e}/{:e} bit-tied={chain_tied} idx {chain_sel:?}",
                 new_lp == new_lq, cl[tok * NEXP + p], cl[tok * NEXP + q]);
        assert_eq!(new_lp, new_lq, "tie setup: the new route's logits of {p} and {q} differ");
        assert!(new_sel.contains(&keep) && !new_sel.contains(&drop), "tie: the new route did not keep the lower index {keep}");
        // Rows other than the tie token against the chain; the tie row too when the chain kept the same expert.
        let chain_keeps = chain_sel.contains(&keep) && !chain_sel.contains(&drop);
        let rows: Vec<usize> = (0..SLICE).filter(|&t| t != tok || chain_keeps).collect();
        let pick = |v: &[f32]| rows.iter().flat_map(|&t| v[t * HIDDEN..(t + 1) * HIDDEN].to_vec()).collect::<Vec<f32>>();
        ok(&format!("layer={layer} tie case ({} rows, tie row included: {chain_keeps})", rows.len()), &pick(&gt), &pick(&ct));
        w.router.copy_from_host(&w.router_host).unwrap();

        // Bad arguments: -4, no launch.
        let shp = MOE_IQ4_PREFILL_SHAPE;
        let (xp, op, sp) = (d_x.as_ptr(), d_out.as_mut_ptr(), d_scr.as_mut_ptr());
        assert_eq!(fused(&w, xp, op, sp, sb, 64, (shp.0, shp.1, shp.2, 4)), -4);
        assert_eq!(fused(&w, xp, op, sp, sb, 64, (1024, shp.1, shp.2, shp.3)), -4);
        assert_eq!(fused(&w, xp, op, sp, sb, 64, (shp.0, 768, shp.2, shp.3)), -4);
        assert_eq!(fused(&w, xp, op, sp, sb, 64, (shp.0, shp.1, 128, shp.3)), -4);
        assert_eq!(fused(&w, xp, op, sp, sb, 0, shp), -4);
        assert_eq!(fused(&w, xp, op, sp, sb, MMAX + 1, shp), -4);
        assert_eq!(fused(&w, xp, op, sp, moe_iq4_prefill_scratch_bytes(64) - 1, 64, shp), -4);
        assert_eq!(fused(&w, unsafe { xp.add(1) }, op, sp, sb, 64, shp), -4);
        assert_eq!(fused(&w, std::ptr::null(), op, sp, sb, 64, shp), -4);
    }
    println!("*** PASS (qwen4moe moe iq4 prefill) ***");
}
