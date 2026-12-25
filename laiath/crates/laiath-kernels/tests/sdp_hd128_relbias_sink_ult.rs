// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT: HD=128 causal flash attention with rel-pos bias, sink logit and sliding
//! window (`laiath_esimd_sdp_hd128_bf16_relbias_sink[_paged]_lgrf`,
//! `sdp_hd128_bf16_causal_lgrf.cpp` EXT path), the Inkling2-loop attention
//! (24 Q heads / 8 KV heads, head_dim 128, SWA window 1024).
//!
//! Cases:
//!   * flat kernel vs a CPU f32 oracle of the reference semantics (score =
//!     q.k/sqrt(128) + bias(dist) with bias 0 outside [0, extent); softmax over
//!     [scores, sink] with a zero-value sink; key allowed iff dist < window), over
//!     whole prompts, chunked prefill and decode, SWA and global, every on/off
//!     combination of bias / sink / window; worst-row cosine >= 0.9999;
//!   * each feature takes effect (kernel output differs from the oracle without it);
//!   * EXT with no bias / sink / window equals the existing causal kernel (paged
//!     pair, same block table);
//!   * paged ring KV (page 16 and page 64, modulo block table, ring = window - 1
//!     + q_len rows rounded to the page) vs the oracle and vs flat;
//!   * argument rejection; run-to-run byte equality (5 runs).
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test sdp_hd128_relbias_sink_ult -- --nocapture --test-threads=1
#![cfg(feature = "sycl")]

use laiath_kernels::attention::{
    laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf, laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf,
    laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf,
};
use laiath_kernels::gpu::GpuDevice;

const HD: usize = 128;
const N_Q: usize = 24;
const N_KV: usize = 8;
const N_REL: usize = 16;
const WIN: usize = 1024;
const COS_MIN: f64 = 0.9999;

fn f32_to_bf16_round(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn wave(n: usize, f1: f32, f2: f32, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = i as f32;
            ((x * f1).sin() + 0.5 * (x * f2 + 1.3).cos()) * amp
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct Cfg {
    q_len: usize,
    kv_len: usize,
    #[allow(dead_code)] // shown in assert messages via Debug
    window: usize, // 0 = none
    extent: usize, // 0 = no bias
}

struct Inputs {
    qb: Vec<u16>, kb: Vec<u16>, vb: Vec<u16>,
    q: Vec<f32>, k: Vec<f32>, v: Vec<f32>,
    rs: Vec<f32>,   // [q_len, N_Q, 16]
    proj: Vec<f32>, // [extent][16]
    sink: Vec<f32>, // [q_len, N_Q]
}

fn inputs(c: &Cfg) -> Inputs {
    let to_b = |v: Vec<f32>| -> Vec<u16> { v.into_iter().map(f32_to_bf16_round).collect() };
    let qb = to_b(wave(c.q_len * N_Q * HD, 0.0173, 0.0071, 1.2));
    let kb = to_b(wave(c.kv_len * N_KV * HD, 0.0131, 0.0057, 1.2));
    // Per-channel offset on V (as in sdp_hd128_bf16_causal_ult) so the output does
    // not average to ~0 over long KV, where bf16 P rounding would swamp the cosine.
    // The feature-effect test uses relative L2, which the offset does not blind.
    let vb = to_b(
        wave(c.kv_len * N_KV * HD, 0.0113, 0.0039, 1.0)
            .into_iter()
            .enumerate()
            .map(|(i, x)| x * 0.5 + 0.25 * ((i % HD) % 7) as f32 - 0.75)
            .collect(),
    );
    let f = |b: &Vec<u16>| b.iter().map(|&x| bf16_to_f32(x)).collect::<Vec<f32>>();
    // rs varies across the 16 components (high frequency) and proj has a non-zero
    // mean per component, so sum_r rs*proj does not cancel: the bias is a few
    // logits, largest at short distance, and reorders attention across the window.
    let rs = wave(c.q_len * N_Q * N_REL, 0.91, 0.37, 0.6);
    let proj = (0..c.extent.max(1) * N_REL)
        .map(|i| {
            let (d, r) = ((i / N_REL) as f32, (i % N_REL) as f32);
            (1.5 * (-d / 300.0).exp() + 0.3) * (0.5 + (r * 0.9 + d * 0.013 * (1.0 + r % 3.0)).sin())
        })
        .collect();
    // Sink around e^7.5: comparable to the summed weight of ~1000 keys, so it matters.
    let sink = wave(c.q_len * N_Q, 0.29, 0.13, 1.5).into_iter().map(|x| x + 7.5).collect();
    Inputs { q: f(&qb), k: f(&kb), v: f(&vb), qb, kb, vb, rs, proj, sink }
}

/// CPU f32 oracle (reference semantics). `bias`/`sink`/`window` switch the features.
fn cpu_ref(inp: &Inputs, c: &Cfg, bias: bool, sink: bool, window: usize) -> Vec<f32> {
    let scale = 1.0f32 / (HD as f32).sqrt();
    let grp = N_Q / N_KV;
    let off = c.kv_len - c.q_len;
    let row = N_Q * HD;
    let mut out = vec![0.0f32; c.q_len * row];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(32);
    let rows_per = c.q_len.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(rows_per * row).enumerate() {
            s.spawn(move || {
                let mut scores = vec![0.0f32; c.kv_len];
                for (li, orow) in chunk.chunks_mut(row).enumerate() {
                    let i = ci * rows_per + li;
                    let p = off + i;
                    let lo = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
                    for hq in 0..N_Q {
                        let hkv = hq / grp;
                        let qo = (i * N_Q + hq) * HD;
                        let rso = (i * N_Q + hq) * N_REL;
                        let mut mx = if sink { inp.sink[i * N_Q + hq] } else { f32::NEG_INFINITY };
                        for j in lo..=p {
                            let ko = (j * N_KV + hkv) * HD;
                            let mut acc = 0.0f32;
                            for d in 0..HD {
                                acc += inp.q[qo + d] * inp.k[ko + d];
                            }
                            let mut sc = acc * scale;
                            let dist = p - j;
                            if bias && dist < c.extent {
                                for r in 0..N_REL {
                                    sc += inp.rs[rso + r] * inp.proj[dist * N_REL + r];
                                }
                            }
                            scores[j] = sc;
                            mx = mx.max(sc);
                        }
                        let mut denom = if sink { (inp.sink[i * N_Q + hq] - mx).exp() } else { 0.0 };
                        for s in scores[lo..=p].iter_mut() {
                            *s = (*s - mx).exp();
                            denom += *s;
                        }
                        let o = &mut orow[hq * HD..(hq + 1) * HD];
                        o.iter_mut().for_each(|x| *x = 0.0);
                        for j in lo..=p {
                            let vo = (j * N_KV + hkv) * HD;
                            let w = scores[j];
                            for d in 0..HD {
                                o[d] += w * inp.v[vo + d];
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

/// Worst per-(row, head) cosine and max |diff|; a non-finite output fails.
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

struct Dev {
    q: laiath_kernels::gpu::DeviceBuffer<u16>,
    a: laiath_kernels::gpu::DeviceBuffer<f32>,
    o: laiath_kernels::gpu::DeviceBuffer<u16>,
    rs: laiath_kernels::gpu::DeviceBuffer<f32>,
    proj: laiath_kernels::gpu::DeviceBuffer<f32>,
    sink: laiath_kernels::gpu::DeviceBuffer<f32>,
}

fn upload<T: Copy>(gpu: &GpuDevice, h: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).unwrap();
    d.copy_from_host(h).unwrap();
    d
}

fn dev_common(gpu: &GpuDevice, inp: &Inputs, c: &Cfg) -> Dev {
    Dev {
        q: upload(gpu, &inp.qb),
        a: upload(gpu, &vec![1.0f32; N_Q * HD]),
        o: gpu.alloc::<u16>(c.q_len * N_Q * HD).unwrap(),
        rs: upload(gpu, &inp.rs),
        proj: upload(gpu, &inp.proj),
        sink: upload(gpu, &inp.sink),
    }
}

fn ext_ptrs(d: &Dev, bias: bool, sink: bool) -> (*const f32, *const f32, *const f32) {
    let null = std::ptr::null::<f32>();
    (
        if bias { d.rs.as_ptr() } else { null },
        if bias { d.proj.as_ptr() } else { null },
        if sink { d.sink.as_ptr() } else { null },
    )
}

fn read_out(gpu: &GpuDevice, d: &Dev, c: &Cfg) -> (Vec<u16>, Vec<f32>) {
    gpu.sync();
    let mut ob = vec![0u16; c.q_len * N_Q * HD];
    d.o.copy_to_host(&mut ob).unwrap();
    let f = ob.iter().map(|&b| bf16_to_f32(b)).collect();
    (ob, f)
}

fn run_flat_raw(gpu: &GpuDevice, inp: &Inputs, c: &Cfg, bias: bool, sink: bool, window: usize) -> (Vec<u16>, Vec<f32>) {
    let d = dev_common(gpu, inp, c);
    let dk = upload(gpu, &inp.kb);
    let dv = upload(gpu, &inp.vb);
    let (rs, pj, sk) = ext_ptrs(&d, bias, sink);
    let rc = unsafe {
        laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf(
            d.q.as_ptr(), dk.as_ptr(), dv.as_ptr(), d.a.as_ptr(), d.o.as_mut_ptr(),
            c.q_len as i32, c.kv_len as i32, N_Q as i32, N_KV as i32,
            rs, pj, c.extent as i32, sk, window as i32)
    };
    assert_eq!(rc, 0, "flat ext rc={rc} cfg={c:?}");
    read_out(gpu, &d, c)
}

fn run_flat(gpu: &GpuDevice, inp: &Inputs, c: &Cfg, bias: bool, sink: bool, window: usize) -> Vec<f32> {
    run_flat_raw(gpu, inp, c, bias, sink, window).1
}

/// Ring KV in a paged pool: page `page` (16 or 64; a multiple of 16), ring of `ring`
/// rows (multiple of `page`), position p at pool row p % ring (later positions
/// overwrite earlier ones, as a SWA ring does); block table [ceil(kv_len / page)]
/// with entry i = i % (ring / page). `ring = kv_len rounded up to page` gives an
/// identity layout (global layers).
#[allow(clippy::too_many_arguments)]
fn run_paged_ring(
    gpu: &GpuDevice, inp: &Inputs, c: &Cfg, ring: usize, page: usize, bias: bool, sink: bool, window: usize,
) -> Vec<f32> {
    assert!(page % 16 == 0 && ring % page == 0, "page={page} ring={ring}");
    let per_row = N_KV * HD;
    let mut kpool = vec![0u16; ring * per_row];
    let mut vpool = vec![0u16; ring * per_row];
    for p in 0..c.kv_len {
        let r = p % ring;
        kpool[r * per_row..(r + 1) * per_row].copy_from_slice(&inp.kb[p * per_row..(p + 1) * per_row]);
        vpool[r * per_row..(r + 1) * per_row].copy_from_slice(&inp.vb[p * per_row..(p + 1) * per_row]);
    }
    let n_logical = c.kv_len.div_ceil(page);
    let ring_blocks = ring / page;
    let bt: Vec<i32> = (0..n_logical).map(|i| (i % ring_blocks) as i32).collect();
    let d = dev_common(gpu, inp, c);
    let dkp = upload(gpu, &kpool);
    let dvp = upload(gpu, &vpool);
    let dbt = upload(gpu, &bt);
    let (rs, pj, sk) = ext_ptrs(&d, bias, sink);
    let rc = unsafe {
        laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(
            d.q.as_ptr(), d.o.as_mut_ptr(), d.a.as_ptr(),
            c.q_len as i32, c.kv_len as i32, N_Q as i32, N_KV as i32,
            dkp.as_ptr(), dvp.as_ptr(), dbt.as_ptr(), page as i32, n_logical as i32,
            ring_blocks as i32, rs, pj, c.extent as i32, sk, window as i32)
    };
    assert_eq!(rc, 0, "paged ext rc={rc} cfg={c:?} ring={ring} page={page}");
    read_out(gpu, &d, c).1
}

fn cfg(q_len: usize, kv_len: usize, window: usize, extent: usize) -> Cfg {
    Cfg { q_len, kv_len, window, extent }
}

/// SWA (window 1024, extent 1024) and global (no window, extent 512 so the
/// zero-bias region past the extent is exercised) shapes: whole prompts incl.
/// partial Q blocks / KV chunks, chunked prefill, decode, and window > chunk span.
const SHAPES: &[(usize, usize)] = &[
    (1, 1), (37, 37), (128, 128), (129, 129), (300, 300), (1100, 1100),
    (1, 3000), (37, 1500), (128, 2048), (256, 2304), (2048, 4096),
];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_relbias_sink_flat_matches_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &(q_len, kv_len) in SHAPES {
        for &(window, extent) in &[(WIN, WIN), (0usize, 512usize)] {
            let c = cfg(q_len, kv_len, window, extent);
            let inp = inputs(&c);
            for &(b, s) in &[(true, true), (true, false), (false, true), (false, false)] {
                let want = cpu_ref(&inp, &c, b, s, window);
                let got = run_flat(&gpu, &inp, &c, b, s, window);
                let (cw, dw) = worst_cos(&got, &want);
                println!("q={q_len:>5} kv={kv_len:>5} win={window:>4} ext={extent:>4} bias={b:<5} sink={s:<5}: worst cos {cw:.6} maxd {dw:.4}");
                assert!(cw >= COS_MIN, "flat ext vs oracle {c:?} bias={b} sink={s}: worst cos {cw}");
            }
        }
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den).sqrt()
}

/// Each feature must change the output: with feature f on, the kernel's relative
/// L2 distance to the oracle with f off must be >= 10x its distance to the full
/// oracle (relative L2 is not blinded by the V offset the cosine shares).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_relbias_sink_each_feature_takes_effect() {
    let gpu = GpuDevice::init().expect("GPU init");
    let c = cfg(128, 2048, WIN, WIN);
    let inp = inputs(&c);
    let full = run_flat(&gpu, &inp, &c, true, true, WIN);
    let err = rel_l2(&full, &cpu_ref(&inp, &c, true, true, WIN));
    let d_nb = rel_l2(&full, &cpu_ref(&inp, &c, false, true, WIN));
    let d_ns = rel_l2(&full, &cpu_ref(&inp, &c, true, false, WIN));
    let d_nw = rel_l2(&full, &cpu_ref(&inp, &c, true, true, 0));
    println!("rel-L2 kernel vs full oracle {err:.2e}; vs oracle without: bias {d_nb:.2e} sink {d_ns:.2e} window {d_nw:.2e} (each must be >= 10x)");
    assert!(d_nb >= 10.0 * err, "bias has no effect");
    assert!(d_ns >= 10.0 * err, "sink has no effect");
    assert!(d_nw >= 10.0 * err, "window has no effect");
}

/// EXT with no bias / sink / window is the existing causal kernel: the paged pair
/// (`_relbias_sink_paged_lgrf` vs `_causal_paged_lgrf`) over the same page-64
/// identity pool and block table.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_relbias_sink_plain_equals_causal_kernel() {
    let gpu = GpuDevice::init().expect("GPU init");
    const PAGE: usize = 64;
    for &(q_len, kv_len) in &[(37usize, 37usize), (300, 300), (128, 2048)] {
        let c = cfg(q_len, kv_len, 0, 0);
        let inp = inputs(&c);
        let ring = kv_len.div_ceil(PAGE) * PAGE;
        let ext = run_paged_ring(&gpu, &inp, &c, ring, PAGE, false, false, 0);
        let per_row = N_KV * HD;
        let mut kpool = vec![0u16; ring * per_row];
        let mut vpool = vec![0u16; ring * per_row];
        kpool[..kv_len * per_row].copy_from_slice(&inp.kb[..kv_len * per_row]);
        vpool[..kv_len * per_row].copy_from_slice(&inp.vb[..kv_len * per_row]);
        let n_blocks = ring / PAGE;
        let bt: Vec<i32> = (0..n_blocks as i32).collect();
        let d = dev_common(&gpu, &inp, &c);
        let dkp = upload(&gpu, &kpool);
        let dvp = upload(&gpu, &vpool);
        let dbt = upload(&gpu, &bt);
        let rc = unsafe {
            laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(
                d.q.as_ptr(), d.o.as_mut_ptr(), d.a.as_ptr(),
                q_len as i32, kv_len as i32, N_Q as i32, N_KV as i32, 1,
                dkp.as_ptr(), dvp.as_ptr(), dbt.as_ptr(), PAGE as i32, n_blocks as i32, 0,
                n_blocks as i32)
        };
        assert_eq!(rc, 0);
        let (_, base) = read_out(&gpu, &d, &c);
        let (cw, dw) = worst_cos(&ext, &base);
        println!("q={q_len} kv={kv_len}: ext-plain vs causal kernel worst cos {cw:.7} maxd {dw:.2e}");
        assert!(cw >= 0.99999, "ext-plain differs from the causal kernel: {cw}");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_relbias_sink_paged_ring_matches_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    // (q_len, kv_len, window, extent, ring rows); ring = window - 1 + q_len rounded
    // up to 16 for SWA, kv_len rounded up to 16 (identity) for global.
    let cases: &[(usize, usize, usize, usize, usize)] = &[
        (1, 3000, WIN, WIN, 1024),
        (128, 2048, WIN, WIN, 1152),
        (300, 1324, WIN, WIN, 1328),
        (37, 37, WIN, WIN, 1072),
        (256, 2304, 0, 512, 2304),
        (1, 1000, 0, 512, 1008),
    ];
    check_paged_ring(&gpu, 16, cases);
}

/// Paged ring at `page` vs the CPU oracle (worst cos >= COS_MIN) and vs the flat
/// kernel (>= 0.99999), bias + sink on, for each (q_len, kv_len, window, extent, ring).
fn check_paged_ring(gpu: &GpuDevice, page: usize, cases: &[(usize, usize, usize, usize, usize)]) {
    for &(q_len, kv_len, window, extent, ring) in cases {
        let c = cfg(q_len, kv_len, window, extent);
        let inp = inputs(&c);
        let want = cpu_ref(&inp, &c, true, true, window);
        let flat = run_flat(gpu, &inp, &c, true, true, window);
        let paged = run_paged_ring(gpu, &inp, &c, ring, page, true, true, window);
        let (cp, dp) = worst_cos(&paged, &want);
        let (cfp, _) = worst_cos(&paged, &flat);
        println!("page={page:>2} q={q_len:>4} kv={kv_len:>5} win={window:>4} ring={ring:>5}: paged worst cos {cp:.6} maxd {dp:.4} | paged-vs-flat {cfp:.7}");
        assert!(cp >= COS_MIN, "paged ring vs oracle {c:?} ring={ring} page={page}: {cp}");
        assert!(cfp >= 0.99999, "paged ring vs flat {c:?} ring={ring} page={page}: {cfp}");
    }
}

/// Page 64 (Inkling2 KV page after the SharedKvBacking move): SWA rings of
/// window - 1 + q_len rows rounded up to 64 that wrap (decode, chunk, unaligned q,
/// the chunk-512 ring 1536, a ring larger than kv), and global identity tables.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_relbias_sink_paged_ring_page64_matches_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let cases: &[(usize, usize, usize, usize, usize)] = &[
        (1, 3000, WIN, WIN, 1024),
        (128, 2048, WIN, WIN, 1152),
        (300, 1324, WIN, WIN, 1344),
        (512, 3000, WIN, WIN, 1536),
        (37, 37, WIN, WIN, 1088),
        (256, 2304, 0, 512, 2304),
        (1, 1000, 0, 512, 1024),
    ];
    check_paged_ring(&gpu, 64, cases);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_relbias_sink_rejects_bad_arguments() {
    let gpu = GpuDevice::init().expect("GPU init");
    let d = gpu.alloc::<u16>(64 * N_Q * HD).unwrap();
    let f = gpu.alloc::<f32>(64 * N_Q * N_REL).unwrap();
    let a = upload(&gpu, &vec![1.0f32; N_Q * HD]);
    let bt = upload(&gpu, &[0i32, 1, 2, 3]);
    let null = std::ptr::null::<f32>();
    let flat = |q_len: i32, kv_len: i32, rs: *const f32, pj: *const f32, ext: i32, win: i32| unsafe {
        laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf(
            d.as_ptr(), d.as_ptr(), d.as_ptr(), a.as_ptr(), d.as_mut_ptr(),
            q_len, kv_len, N_Q as i32, N_KV as i32, rs, pj, ext, null, win)
    };
    assert_eq!(flat(64, 32, null, null, 0, 0), -1, "kv_len < q_len must be rejected");
    assert_eq!(flat(16, 16, f.as_ptr(), null, 16, 0), -1, "rel_states without rel_proj must be rejected");
    assert_eq!(flat(16, 16, null, f.as_ptr(), 16, 0), -1, "rel_proj without rel_states must be rejected");
    assert_eq!(flat(16, 16, f.as_ptr(), f.as_ptr(), 0, 0), -1, "rel_extent 0 with a bias must be rejected");
    assert_eq!(flat(16, 16, null, null, 0, -1), -1, "negative window must be rejected");
    let paged = |kv_len: i32, page: i32, nbs: i32| unsafe {
        laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(
            d.as_ptr(), d.as_mut_ptr(), a.as_ptr(), 16, kv_len, N_Q as i32, N_KV as i32,
            d.as_ptr(), d.as_ptr(), bt.as_ptr(), page, nbs, 4, null, null, 0, null, 0)
    };
    assert_eq!(paged(64, 24, 4), -1, "page_size not a multiple of 16 must be rejected");
    assert_eq!(paged(300, 64, 4), -1, "kv_len past the block table must be rejected");
    assert_eq!(paged(64, 64, 0), -1, "n_blocks_per_session 0 must be rejected");
    gpu.sync();
    println!("argument rejection: PASS");
}

/// Run-to-run determinism: 5 launches of the same SWA + global calls are byte-equal.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_hd128_relbias_sink_run_to_run_byte_equal() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(q_len, kv_len, window, extent) in &[(300usize, 2348usize, WIN, WIN), (256, 2304, 0, 512), (1, 3000, WIN, WIN)] {
        let c = cfg(q_len, kv_len, window, extent);
        let inp = inputs(&c);
        let first = run_flat_raw(&gpu, &inp, &c, true, true, window).0;
        for run in 1..5 {
            let again = run_flat_raw(&gpu, &inp, &c, true, true, window).0;
            assert!(again == first, "run {run} differs from run 0 for {c:?}");
        }
        println!("q={q_len} kv={kv_len} win={window}: 5 runs byte-equal");
    }
}
