// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer m-row verify attention (`laiath_muse_glimmer_verify_attn_gated_lgrf`,
//! sycl/esimd_muse_glimmer_verify_attn_gated_lgrf.cpp) and the m-row `laiath_esimd_rms_norm` at the verify shapes.
//!
//! Attention tests, per (pos_start, window): q / gate rows are 16 seeded [32, 128] rows, the bf16 K / V pool covers
//! 32768 positions through a scrambled 512-entry block table, with hot keys (aligned with the q direction of each kv
//! group, large V) on every tested block and around every row's window lower edge, so a key read past a row's own
//! position or outside its band moves the output.
//!   R2R      the m = 16 launch twice (part buffers poisoned with NaN before every launch): byte-identical.
//!   ROWS     m in {1, 2, 3, 8}: rows r < m bit-equal to row r of the m = 16 launch; dst words past m rows keep their
//!            sentinel.
//!   CHAIN    for every r, the m = 1 launch at pos_start + r on query row r is bit-equal to row r of the m = 16
//!            launch (row r depends only on its own position, the kernel form of the chained decode).
//!   DECODE   rows whose attend_len <= 8192: the decode entry (`_decode_attn_gated_lgrf_span`, min_span 1) on the
//!            same row and position is bit-equal (count printed and asserted).
//!   REF      every row of the m = 16 launch against an f64 reference (banded causal softmax, sigmoid gate, bf16
//!            K / V widened exactly): cosine >= 0.9999 and max |y - ref| / max |ref| <= 2e-3 per row. The 2e-3 is
//!            an empirical bound (worst 1.76e-3 on this fixed seed, about 12 % margin), not an analytic one; its
//!            source is the decode entry's bf16 rounding of P (round to nearest, relative error up to 2^-8 per
//!            weight); rows below 8192 are bit-equal to that entry.
//!   VA-OUT   attention-level bound against the AR fallback (not MS20 evidence): at attend lengths 4, 6, 8192, 9000
//!            and 32752 (row 0 of an m = 16 launch at pos_start = attend - 1), window 0 and 2048, the row against
//!            `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated` at seq_q 1 (the entry
//!            muse_glimmer/layer.rs decode_attention falls through to at or below 8192 keys when the muse decode
//!            entry declines; past 8192 keys decode_attention calls the verify entry at m = 1); prints
//!            `VA-OUT attend=<n> window=<w> maxdev=<..> relmax=<..>`, fails on a non-finite value or relmax > 5e-2.
//!   rc 0 at every listed position (a decline fails the test).
//! attn_rows_64k_global / attn_rows_64k_sliding run the same checks on a second fixture of 65664 positions (1026
//! pages over 1100 pool blocks) at pos_start 16368, 32752 and 65520 (row 15 attends 16384, 32768, 65536 keys), and
//! VA-OUT at attend 16384, 32768 and 65536 (global). 131072 positions are not tested (host f64 reference and pool size).
//! Shared-K/V entry (`laiath_muse_glimmer_verify_attn_rows_gated_lgrf`,
//! sycl/esimd_muse_glimmer_verify_attn_rows_gated_lgrf.cpp; the verify forward calls it), per (pos_start, window),
//! window 2048 and 0, part buffers NaN-poisoned before every launch:
//!   SHARED-CHAIN for m in {1, 2, 3, 5, 6, 7, 8, 16} (every WG shape of the entry) and every row r < m: row r is
//!            bit-equal to the first entry at m = 1 at position pos_start + r (the single-token route); dst words
//!            past m rows keep their sentinel (row invariance across m follows).
//!   SHARED-R2R the m = 16 and m = 8 launches twice: byte-identical.
//!   SHARED-REF rows of the m = 16 launch against the f64 reference (cos >= 0.9999, relmax <= 2e-3): every row on the
//!            32768-position fixture, rows 0 and 15 on the 65664-position one.
//! Positions put rows across a page edge (4088), the window start (2040), the 128 / 129 page chunk switch at
//! attend 8192 / 8193 (8184), 256 / 257 at 16384 (16376), 512 / 513 at 32768 (32760) and 1024 / 1025 at 65536 (65528),
//! so one launch holds rows of two chunk sizes.
//! rms_norm test: QNorm (m * 32 rows x 128), KNorm (m * 2 x 128) and hidden (m x 6656) shapes, m in {1, 2, 3, 8, 16}:
//! rows bit-equal to the m = 16 launch, a single row launched from any row offset bit-equal, sentinel past the rows,
//! R2R, f64 reference relmax <= 1e-5.
//! The tests panic when no GPU is found (`GpuDevice::init().expect`), never self-skip.
//!
//! Run: cd laiath && cargo test --release -p laiath-kernels --features sycl --test gpu_muse_glimmer_verify_attn_test --
//!      attn_rows_window_edges attn_rows_long_global attn_rows_long_sliding attn_rows_64k_global
//!      attn_rows_64k_sliding attn_rows_shared_edges attn_rows_shared_64k rms_norm_rows_verify_shapes --exact
//!      --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::attention;
use laiath_kernels::elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const HQ: usize = 32;
const HKV: usize = 2;
const HD: usize = 128;
const PAGE: usize = 64;
const MMAX: usize = 16;
const ROW: usize = HQ * HD;
const NPAGES: usize = 512; // 32768 positions
const POOL_BLOCKS: usize = 560;
const NPAGES_64K: usize = 1026; // 65664 positions (rows can straddle attend 65536 / 65537)
const POOL_BLOCKS_64K: usize = 1100;
const SLOTS: usize = MMAX * 4096;
const SENT: u32 = 0x7fc0_beef;
const HOT: [(usize, usize); 6] = [(0, 24), (2040, 2070), (6130, 6160), (8180, 8210), (30700, 30725), (32740, 32768)];
// 65536-position fixture: hot keys at the tip and around the window lower edge of the rows tested at attend
// 16384, 32768 and 65536, plus the near-origin and 8192 ones.
const HOT_64K: [(usize, usize); 9] = [(0, 24), (8180, 8210), (14315, 14355), (16360, 16400), (30700, 30725),
    (32740, 32768), (40000, 40020), (63465, 63495), (65500, 65536)];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn gauss(&mut self) -> f64 {
        let a = ((self.next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
        let b = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

fn bf(v: f64) -> u16 {
    let u = (v as f32).to_bits();
    ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16
}

struct Attn {
    gpu: GpuDevice,
    npos: usize,
    q: Vec<f32>,
    gate: Vec<f32>,
    kf: Vec<f32>,
    vf: Vec<f32>,
    bt: Vec<i32>,
    d_q: DeviceBuffer<f32>,
    d_g: DeviceBuffer<f32>,
    d_k: DeviceBuffer<u16>,
    d_v: DeviceBuffer<u16>,
    d_bt: DeviceBuffer<i32>,
    d_po: DeviceBuffer<f32>,
    d_pm: DeviceBuffer<f32>,
    d_pl: DeviceBuffer<f32>,
    d_dst: DeviceBuffer<f32>,
    nan_po: Vec<f32>,
    nan_s: Vec<f32>,
}

impl Attn {
    fn new() -> Attn { Attn::with_pool(NPAGES, POOL_BLOCKS, &HOT) }

    /// Fixture of `npages` pages (`npages * 64` positions) scrambled over `pool_blocks` pool blocks.
    fn with_pool(npages: usize, pool_blocks: usize, hot: &[(usize, usize)]) -> Attn {
        let gpu = GpuDevice::init().expect("GPU init");
        let mut rng = Rng(0x6d67_7661_2026_1228);
        let u: Vec<f64> = (0..HKV * HD).map(|_| rng.gauss()).collect();
        let mut q = vec![0f32; MMAX * ROW];
        for r in 0..MMAX {
            for h in 0..HQ {
                for d in 0..HD { q[r * ROW + h * HD + d] = (1.5 * u[(h / 16) * HD + d] + rng.gauss()) as f32; }
            }
        }
        let gate: Vec<f32> = (0..MMAX * ROW).map(|_| (1.5 * rng.gauss()) as f32).collect();
        let rows = pool_blocks * PAGE;
        let mut k: Vec<u16> = (0..rows * HKV * HD).map(|_| bf(rng.gauss())).collect();
        let mut v: Vec<u16> = (0..rows * HKV * HD).map(|_| bf(rng.gauss())).collect();
        let mut perm: Vec<i32> = (0..pool_blocks as i32).collect();
        for i in (1..perm.len()).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let bt: Vec<i32> = perm[..npages].to_vec();
        let mut i = 0usize;
        for &(a0, a1) in hot {
            for pos in a0..a1 {
                let row = bt[pos / PAGE] as usize * PAGE + pos % PAGE;
                for g in 0..HKV {
                    let amp = 0.15 + 0.02 * (((i * 7 + g * 3) % 11) as f64);
                    for d in 0..HD {
                        k[(row * HKV + g) * HD + d] = bf(amp * u[g * HD + d] + 0.1 * rng.gauss());
                        v[(row * HKV + g) * HD + d] = bf(3.0 * rng.gauss());
                    }
                }
                i += 1;
            }
        }
        let wid = |b: &u16| f32::from_bits((*b as u32) << 16);
        let kf: Vec<f32> = k.iter().map(wid).collect();
        let vf: Vec<f32> = v.iter().map(wid).collect();
        let d_q = gpu.alloc::<f32>(q.len()).expect("alloc");
        let d_g = gpu.alloc::<f32>(gate.len()).expect("alloc");
        let d_k = gpu.alloc::<u16>(k.len()).expect("alloc");
        let d_v = gpu.alloc::<u16>(v.len()).expect("alloc");
        let d_bt = gpu.alloc::<i32>(bt.len()).expect("alloc");
        let d_po = gpu.alloc::<f32>(SLOTS * HD).expect("alloc");
        let d_pm = gpu.alloc::<f32>(SLOTS).expect("alloc");
        let d_pl = gpu.alloc::<f32>(SLOTS).expect("alloc");
        let d_dst = gpu.alloc::<f32>((MMAX + 1) * ROW).expect("alloc");
        d_q.copy_from_host(&q).expect("h2d");
        d_g.copy_from_host(&gate).expect("h2d");
        d_k.copy_from_host(&k).expect("h2d");
        d_v.copy_from_host(&v).expect("h2d");
        d_bt.copy_from_host(&bt).expect("h2d");
        Attn {
            gpu, npos: npages * PAGE, q, gate, kf, vf, bt, d_q, d_g, d_k, d_v, d_bt, d_po, d_pm, d_pl, d_dst,
            nan_po: vec![f32::NAN; SLOTS * HD], nan_s: vec![f32::NAN; SLOTS],
        }
    }

    fn poison(&self) {
        self.d_po.copy_from_host(&self.nan_po).expect("h2d");
        self.d_pm.copy_from_host(&self.nan_s).expect("h2d");
        self.d_pl.copy_from_host(&self.nan_s).expect("h2d");
        self.d_dst.copy_from_host(&vec![f32::from_bits(SENT); (MMAX + 1) * ROW]).expect("h2d");
    }

    fn read(&self) -> Vec<f32> {
        self.gpu.sync();
        let mut h = vec![0f32; (MMAX + 1) * ROW];
        self.d_dst.copy_to_host(&mut h).expect("d2h");
        h
    }

    /// Verify entry on query / gate rows [row0, row0 + m) at pos_start; returns (rc, dst incl. the sentinel tail).
    fn verify(&self, m: usize, pos: usize, win: usize, row0: usize) -> (i32, Vec<f32>) {
        self.poison();
        let scale = 1.0f32 / (HD as f32).sqrt();
        let rc = unsafe {
            attention::laiath_muse_glimmer_verify_attn_gated_lgrf(
                self.d_q.as_ptr().add(row0 * ROW), self.d_dst.as_mut_ptr(),
                self.d_po.as_mut_ptr(), self.d_pm.as_mut_ptr(), self.d_pl.as_mut_ptr(), SLOTS as i32,
                m as i32, HQ as i32, HKV as i32, HD as i32, scale, pos as i32,
                self.d_k.as_ptr(), self.d_v.as_ptr(), self.d_bt.as_ptr(), PAGE as i32, win as i32,
                self.d_g.as_ptr().add(row0 * ROW))
        };
        (rc, self.read())
    }

    /// Shared-K/V verify entry on query / gate rows [row0, row0 + m) at pos_start.
    fn rows(&self, m: usize, pos: usize, win: usize, row0: usize) -> (i32, Vec<f32>) {
        self.poison();
        let scale = 1.0f32 / (HD as f32).sqrt();
        let rc = unsafe {
            attention::laiath_muse_glimmer_verify_attn_rows_gated_lgrf(
                self.d_q.as_ptr().add(row0 * ROW), self.d_dst.as_mut_ptr(),
                self.d_po.as_mut_ptr(), self.d_pm.as_mut_ptr(), self.d_pl.as_mut_ptr(), SLOTS as i32,
                m as i32, HQ as i32, HKV as i32, HD as i32, scale, pos as i32,
                self.d_k.as_ptr(), self.d_v.as_ptr(), self.d_bt.as_ptr(), PAGE as i32, win as i32,
                self.d_g.as_ptr().add(row0 * ROW))
        };
        (rc, self.read())
    }

    /// AR fallback entry (`_multiq_v2_lgrf_paged_gated`, seq_q 1, q_head_per_t 2, cs of `v2_lgrf_decode_cs`) on query /
    /// gate row 0 at position `pos`, as muse_glimmer/layer.rs decode_attention calls it.
    fn ar_v2(&self, pos: usize, win: usize) -> (i32, Vec<f32>) {
        self.poison();
        let attend = pos + 1;
        let cs: i32 = if attend <= 4096 { 128 } else if attend <= 8192 { 256 } else if attend <= 24000 { 512 }
            else if attend <= 48000 { 1024 } else { 2048 };
        let scale = 1.0f32 / (HD as f32).sqrt();
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(
                self.d_q.as_ptr(), self.d_dst.as_mut_ptr(),
                self.d_po.as_mut_ptr(), self.d_pm.as_mut_ptr(), self.d_pl.as_mut_ptr(),
                1, attend as i32, HQ as i32, HKV as i32, HD as i32, scale, pos as i32, 2, cs, cs,
                self.d_k.as_ptr(), self.d_v.as_ptr(), self.d_bt.as_ptr(), PAGE as i32, 0, win as i32,
                self.d_g.as_ptr())
        };
        (rc, self.read())
    }

    /// Decode entry (min_span 1) on query / gate row `row` at position `pos`.
    fn decode(&self, pos: usize, win: usize, row: usize) -> (i32, Vec<f32>) {
        self.poison();
        let scale = 1.0f32 / (HD as f32).sqrt();
        let rc = unsafe {
            attention::laiath_muse_glimmer_decode_attn_gated_lgrf_span(
                self.d_q.as_ptr().add(row * ROW), self.d_dst.as_mut_ptr(),
                self.d_po.as_mut_ptr(), self.d_pm.as_mut_ptr(), self.d_pl.as_mut_ptr(),
                1, pos as i32 + 1, HQ as i32, HKV as i32, HD as i32, scale, pos as i32,
                self.d_k.as_ptr(), self.d_v.as_ptr(), self.d_bt.as_ptr(), PAGE as i32, win as i32,
                self.d_g.as_ptr().add(row * ROW), 1)
        };
        (rc, self.read())
    }

    /// f64 reference of query row `r` at position `pos + r`.
    fn reference(&self, pos: usize, win: usize, r: usize) -> Vec<f64> {
        let attend = pos + r + 1;
        let lo = if win > 0 && attend > win { attend - win } else { 0 };
        let scale = 1.0 / (HD as f64).sqrt();
        let rows: Vec<usize> = (lo..attend).map(|j| self.bt[j / PAGE] as usize * PAGE + j % PAGE).collect();
        let mut out = vec![0f64; ROW];
        let nt = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).clamp(1, HQ);
        let per = HQ.div_ceil(nt);
        let (qv, kf, vf, gv) = (&self.q[..], &self.kf[..], &self.vf[..], &self.gate[..]);
        std::thread::scope(|sc| {
            for (ti, chunk) in out.chunks_mut(per * HD).enumerate() {
                let rows = &rows;
                sc.spawn(move || {
                    for (lh, o) in chunk.chunks_mut(HD).enumerate() {
                        let h = ti * per + lh;
                        let g = h / 16;
                        let qh = &qv[r * ROW + h * HD..r * ROW + (h + 1) * HD];
                        let sc: Vec<f64> = rows.iter().map(|&row| {
                            let kr = &kf[(row * HKV + g) * HD..(row * HKV + g + 1) * HD];
                            let mut s = 0f64;
                            for d in 0..HD { s += qh[d] as f64 * kr[d] as f64; }
                            s * scale
                        }).collect();
                        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let mut l = 0f64;
                        let mut acc = vec![0f64; HD];
                        for (&row, &s) in rows.iter().zip(&sc) {
                            let p = (s - mx).exp();
                            l += p;
                            let vr = &vf[(row * HKV + g) * HD..(row * HKV + g + 1) * HD];
                            for d in 0..HD { acc[d] += p * vr[d] as f64; }
                        }
                        for d in 0..HD {
                            let gt = gv[r * ROW + h * HD + d] as f64;
                            o[d] = acc[d] / l / (1.0 + (-gt).exp());
                        }
                    }
                });
            }
        });
        out
    }
}

fn bits_eq(a: &[f32], b: &[f32]) -> bool { a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) }

fn stats(g: &[f32], r: &[f64]) -> (f64, f64) {
    let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (a, b) in g.iter().zip(r) {
        let a = *a as f64;
        gr += a * b; g2 += a * a; r2 += b * b;
        mx = mx.max((a - b).abs()); rmax = rmax.max(b.abs());
    }
    (gr / (g2.sqrt() * r2.sqrt()).max(1e-30), mx / rmax.max(1e-30))
}

/// VA-OUT: row 0 of the m = 16 verify launch at pos_start = attend - 1 against the AR fallback entry, windows 2048 and 0.
fn ar_out_bound(t: &Attn, attend: usize) {
    for &win in &[2048usize, 0] {
        let pos = attend - 1;
        let (rc, got) = t.verify(MMAX, pos, win, 0);
        assert_eq!(rc, 0, "VA-OUT attend={attend} window={win}: verify rc {rc}");
        let (rca, ar) = t.ar_v2(pos, win);
        assert_eq!(rca, 0, "VA-OUT attend={attend} window={win}: AR fallback entry rc {rca}");
        let (g, a) = (&got[..ROW], &ar[..ROW]);
        assert!(g.iter().chain(a).all(|x| x.is_finite()), "VA-OUT attend={attend} window={win}: non-finite output");
        let maxdev = g.iter().zip(a).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let amax = a.iter().map(|x| x.abs()).fold(0f32, f32::max);
        let relmax = maxdev as f64 / (amax as f64).max(1e-30);
        println!("VA-OUT attend={attend} window={win} maxdev={maxdev:.3e} relmax={relmax:.3e}");
        assert!(relmax <= 5e-2, "VA-OUT attend={attend} window={win}: relmax {relmax} above the 5e-2 sanity bound");
    }
}

/// All attention checks of the module doc at one (pos_start, window).
fn check_case(t: &Attn, pos: usize, win: usize) {
    let tag = format!("pos={pos} win={win}");
    assert!(pos + MMAX <= t.npos, "{tag}: test position outside the {} domain", t.npos);
    // R2R
    let (rc, full) = t.verify(MMAX, pos, win, 0);
    assert_eq!(rc, 0, "{tag} m=16: rc {rc}");
    assert!(full[..MMAX * ROW].iter().all(|x| x.is_finite()), "{tag} m=16: non-finite output");
    assert!(full[MMAX * ROW..].iter().all(|x| x.to_bits() == SENT), "{tag} m=16: wrote past m rows");
    let (rc2, again) = t.verify(MMAX, pos, win, 0);
    assert_eq!(rc2, 0, "{tag} m=16 run 2: rc {rc2}");
    assert!(bits_eq(&full[..MMAX * ROW], &again[..MMAX * ROW]), "{tag}: m=16 run 2 not byte-identical");
    // ROWS
    for &m in &[1usize, 2, 3, 8] {
        let (rc, got) = t.verify(m, pos, win, 0);
        assert_eq!(rc, 0, "{tag} m={m}: rc {rc}");
        for r in 0..m {
            assert!(bits_eq(&got[r * ROW..(r + 1) * ROW], &full[r * ROW..(r + 1) * ROW]),
                "{tag} m={m}: row {r} differs from row {r} of m=16");
        }
        assert!(got[m * ROW..].iter().all(|x| x.to_bits() == SENT), "{tag} m={m}: wrote past m rows");
    }
    // CHAIN + DECODE + REF
    let (mut ndec, mut ndec_eq) = (0usize, 0usize);
    let (mut worst_cos, mut worst_rel) = (1f64, 0f64);
    for r in 0..MMAX {
        let rowv = &full[r * ROW..(r + 1) * ROW];
        let (rc, one) = t.verify(1, pos + r, win, r);
        assert_eq!(rc, 0, "{tag} chain row {r}: rc {rc}");
        assert!(bits_eq(&one[..ROW], rowv), "{tag}: m=1 at pos {} differs from row {r} of m=16", pos + r);
        if pos + r < 8192 {
            let (rcd, dec) = t.decode(pos + r, win, r);
            assert_eq!(rcd, 0, "{tag} decode row {r}: rc {rcd}");
            ndec += 1;
            if bits_eq(&dec[..ROW], rowv) {
                ndec_eq += 1;
            } else {
                let md = dec[..ROW].iter().zip(rowv).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                println!("VA {tag} row {r}: decode entry differs, maxdev {md:.3e}");
            }
        }
        let refv = t.reference(pos, win, r);
        let (cos, rel) = stats(rowv, &refv);
        worst_cos = worst_cos.min(cos);
        worst_rel = worst_rel.max(rel);
        assert!(cos >= 0.9999 && rel <= 2e-3, "{tag} row {r}: cos {cos} relmax {rel}");
    }
    println!("VA {tag}: R2R ok, rows m {{1,2,3,8}} = m 16, chain 16/16, decode bit-equal {ndec_eq}/{ndec}, \
              ref worst cos={worst_cos:.8} relmax={worst_rel:.3e}");
    assert_eq!(ndec_eq, ndec, "{tag}: decode entry not bit-equal on {} rows", ndec - ndec_eq);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn attn_rows_window_edges() {
    let t = Attn::new();
    for &pos in &[0usize, 2047, 2048, 2049] {
        for &win in &[2048usize, 0] { check_case(&t, pos, win); }
    }
    for &attend in &[4usize, 6] { ar_out_bound(&t, attend); }
    println!("*** PASS *** attn_rows_window_edges");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn attn_rows_long_global() {
    let t = Attn::new();
    for &pos in &[8184usize, 8192, 32752] { check_case(&t, pos, 0); }
    for &attend in &[8192usize, 9000, 32752] { ar_out_bound(&t, attend); }
    println!("*** PASS *** attn_rows_long_global");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn attn_rows_long_sliding() {
    let t = Attn::new();
    for &pos in &[8184usize, 8192, 32752] { check_case(&t, pos, 2048); }
    println!("*** PASS *** attn_rows_long_sliding");
}

/// Global rows on the 65536-position fixture: attend up to 16384, 32768 and 65536 (the single-token decode route
/// past 8192 keys calls this entry at m = 1), plus VA-OUT at those lengths.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn attn_rows_64k_global() {
    let t = Attn::with_pool(NPAGES_64K, POOL_BLOCKS_64K, &HOT_64K);
    for &pos in &[16368usize, 32752, 65520] { check_case(&t, pos, 0); }
    for &attend in &[16384usize, 32768, 65536] { ar_out_bound(&t, attend); }
    println!("*** PASS *** attn_rows_64k_global");
}

/// Sliding (window 2048) rows on the 65536-position fixture at attend up to 16384, 32768 and 65536.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn attn_rows_64k_sliding() {
    let t = Attn::with_pool(NPAGES_64K, POOL_BLOCKS_64K, &HOT_64K);
    for &pos in &[16368usize, 32752, 65520] { check_case(&t, pos, 2048); }
    println!("*** PASS *** attn_rows_64k_sliding");
}

/// SHARED-CHAIN, SHARED-R2R and SHARED-REF (module doc) for the shared-K/V entry at one (pos_start, window);
/// `ref_rows` are the rows of the m = 16 launch checked against the f64 reference.
fn check_shared_case(t: &Attn, pos: usize, win: usize, ref_rows: &[usize]) {
    let tag = format!("pos={pos} win={win}");
    assert!(pos + MMAX <= t.npos, "{tag}: test position outside the {} domain", t.npos);
    // the single-token route: the first entry at m = 1, position pos + r, query / gate row r
    let single: Vec<Vec<f32>> = (0..MMAX).map(|r| {
        let (rc, one) = t.verify(1, pos + r, win, r);
        assert_eq!(rc, 0, "{tag} first entry m=1 row {r}: rc {rc}");
        one[..ROW].to_vec()
    }).collect();
    let mut full = Vec::new();
    for &m in &[1usize, 2, 3, 5, 6, 7, 8, 16] {
        let (rc, got) = t.rows(m, pos, win, 0);
        assert_eq!(rc, 0, "{tag} shared m={m}: rc {rc}");
        assert!(got[..m * ROW].iter().all(|x| x.is_finite()), "{tag} shared m={m}: non-finite output");
        assert!(got[m * ROW..].iter().all(|x| x.to_bits() == SENT), "{tag} shared m={m}: wrote past m rows");
        for r in 0..m {
            let g = &got[r * ROW..(r + 1) * ROW];
            if !bits_eq(g, &single[r]) {
                let md = g.iter().zip(&single[r]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                panic!("{tag} shared m={m}: row {r} differs from the first entry at m=1 pos {} (maxdev {md:.3e})", pos + r);
            }
        }
        if m == 8 || m == MMAX {
            let (rc2, again) = t.rows(m, pos, win, 0);
            assert_eq!(rc2, 0, "{tag} shared m={m} run 2: rc {rc2}");
            assert!(bits_eq(&got[..m * ROW], &again[..m * ROW]), "{tag} shared m={m}: run 2 not byte-identical");
        }
        if m == MMAX { full = got; }
    }
    let (mut worst_cos, mut worst_rel) = (1f64, 0f64);
    for &r in ref_rows {
        let (cos, rel) = stats(&full[r * ROW..(r + 1) * ROW], &t.reference(pos, win, r));
        worst_cos = worst_cos.min(cos);
        worst_rel = worst_rel.max(rel);
        assert!(cos >= 0.9999 && rel <= 2e-3, "{tag} shared row {r}: cos {cos} relmax {rel}");
    }
    println!("VR {tag}: shared rows = first entry m=1 for m {{1,2,3,5,6,7,8,16}}, R2R ok, ref rows {} worst \
              cos={worst_cos:.8} relmax={worst_rel:.3e}", ref_rows.len());
}

/// Shared-K/V entry on the 32768-position fixture: the window start, a page edge, the 128 / 129 and 256 / 257 page
/// chunk switches and the fixture tip, window 2048 and 0, every row against the f64 reference.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn attn_rows_shared_edges() {
    let t = Attn::new();
    let all: Vec<usize> = (0..MMAX).collect();
    // 8187 and 16379 put the pages-per-chunk change (1 -> 2 at 128 pages, 2 -> 3 at 256 pages) 5 rows into the block,
    // so the row groups are unequal (5 + 3 at m 8 -> 3 row slots per work-group; 5 + 11 at m 16); the other start
    // positions split the rows 8 + 8 or 4 + 4 or not at all.
    for &pos in &[0usize, 2040, 4088, 8184, 8187, 16376, 16379, 32752] {
        for &win in &[2048usize, 0] { check_shared_case(&t, pos, win, &all); }
    }
    println!("*** PASS *** attn_rows_shared_edges");
}

/// Shared-K/V entry on the 65664-position fixture: rows across the 512 / 513 and 1024 / 1025 page chunk switches
/// (attend 32768 / 32769 and 65536 / 65537) and up to 65536 keys, window 0 and 2048, rows 0 and 15 against the f64
/// reference.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn attn_rows_shared_64k() {
    let t = Attn::with_pool(NPAGES_64K, POOL_BLOCKS_64K, &HOT_64K);
    for &pos in &[32760usize, 65520, 65528] {
        for &win in &[0usize, 2048] { check_shared_case(&t, pos, win, &[0, MMAX - 1]); }
    }
    println!("*** PASS *** attn_rows_shared_64k");
}

/// `laiath_esimd_rms_norm` at the verify shapes: QNorm (m * 32 rows x 128), KNorm (m * 2 x 128), hidden (m x 6656).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn rms_norm_rows_verify_shapes() {
    let gpu = GpuDevice::init().expect("GPU init");
    let eps = 1e-6f32;
    let mut rng = Rng(0x6d67_726d_2026_1228);
    for &(name, rpm, cols) in &[("q_norm", 32usize, 128usize), ("k_norm", 2, 128), ("hidden", 1, 6656)] {
        let nrow = MMAX * rpm;
        let mut x = vec![0f32; nrow * cols];
        for r in 0..nrow {
            let sc = (rng.gauss() * 0.7).exp();
            for c in 0..cols { x[r * cols + c] = (rng.gauss() * sc) as f32; }
        }
        let w: Vec<f32> = (0..cols).map(|_| (1.0 + 0.3 * rng.gauss()) as f32).collect();
        let pad = cols;
        let d_x = gpu.alloc::<f32>(x.len()).expect("alloc");
        let d_w = gpu.alloc::<f32>(cols).expect("alloc");
        let d_y = gpu.alloc::<f32>(nrow * cols + pad).expect("alloc");
        d_x.copy_from_host(&x).expect("h2d");
        d_w.copy_from_host(&w).expect("h2d");
        let sent = vec![f32::from_bits(SENT); nrow * cols + pad];
        let run = |row0: usize, rows: usize| -> Vec<f32> {
            d_y.copy_from_host(&sent).expect("h2d");
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(d_x.as_ptr().add(row0 * cols), d_w.as_ptr(), d_y.as_mut_ptr(),
                    rows as i32, cols as i32, eps)
            };
            assert_eq!(rc, 0, "rms_norm {name} rows={rows}: rc {rc}");
            gpu.sync();
            let mut h = vec![0f32; nrow * cols + pad];
            d_y.copy_to_host(&mut h).expect("d2h");
            h
        };
        let full = run(0, nrow);
        assert!(bits_eq(&full[..nrow * cols], &run(0, nrow)[..nrow * cols]), "rms_norm {name}: R2R not byte-identical");
        for &m in &[1usize, 2, 3, 8] {
            let rows = m * rpm;
            let got = run(0, rows);
            assert!(bits_eq(&got[..rows * cols], &full[..rows * cols]), "rms_norm {name} m={m}: rows differ from m=16");
            assert!(got[rows * cols..].iter().all(|v| v.to_bits() == SENT), "rms_norm {name} m={m}: wrote past the rows");
        }
        for &row in &[1usize, rpm, nrow / 2 + 1, nrow - 1] {
            let row = row.min(nrow - 1);
            let one = run(row, 1);
            assert!(bits_eq(&one[..cols], &full[row * cols..(row + 1) * cols]),
                "rms_norm {name}: row {row} launched alone differs");
        }
        let mut worst = 0f64;
        for r in 0..nrow {
            let xr = &x[r * cols..(r + 1) * cols];
            let ss: f64 = xr.iter().map(|&v| v as f64 * v as f64).sum();
            let inv = 1.0 / (ss / cols as f64 + eps as f64).sqrt();
            let refv: Vec<f64> = (0..cols).map(|c| xr[c] as f64 * inv * w[c] as f64).collect();
            let (_, rel) = stats(&full[r * cols..(r + 1) * cols], &refv);
            worst = worst.max(rel);
        }
        assert!(worst <= 1e-5, "rms_norm {name}: ref relmax {worst}");
        println!("RMS {name} ({rpm} rows/token x {cols}): rows m {{1,2,3,8}} = m 16, single rows ok, R2R ok, ref relmax {worst:.3e}");
    }
    println!("*** PASS *** rms_norm_rows_verify_shapes");
}
