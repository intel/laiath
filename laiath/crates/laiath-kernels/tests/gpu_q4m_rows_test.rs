// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-1 (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, plan.md 7.5 / 7.6, D33): N-row qwen4moe
//! kernels against their m = 1 (per-session) oracles, BIT-EXACT per (session, row):
//!   - `laiath_q4m_gdn_core_rows` vs `laiath_qwen4moe_gdn_core_decode` once per session (m = 1) and m
//!     consecutive decode steps per session (m = 2, conv ping-pong as the engine); out, f32 state, conv state;
//!   - `laiath_q4m_kv_idx_write_rows` vs `laiath_kv_write_pos_bf16_paged_m` (K/V) and
//!     `laiath_qwen4exp_idx_kwrite_pool_m`'s raw-key write per session at m = 1, 2 and 5; K/V pool bytes and the
//!     raw-key half of every index pool row; unsplit and split into row ranges of 2; plus its -4 contract;
//!   - `laiath_q4m_ple_mix_rows_f32` vs `laiath_ple_mix_f32` once per session (m = 1, m = 2).
//! Every GPU case uses distinct per-session data and positions, runs the row call in the given session order
//! and in a rotated order (C-UNIT-SHAPE), and runs the row call twice from the same inputs (R2R, bit-exact,
//! `R2R-HASH` line per kernel for a cross-process comparison). Then the -4 argument contract.
//! No existing entry point is changed by KD-1, so the oracles are the pre-KD-1 entries themselves.
//! Synthetic data, no GGUF. Needs a GPU (fails otherwise, never self-skips).
//! Run: cargo test -p laiath-kernels --features sycl --release -- --nocapture q4m_rows

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::ple::laiath_ple_mix_f32;
use laiath_kernels::qwen4exp_indexer::{laiath_qwen4exp_idx_kwrite_pool_m, laiath_qwen4exp_idx_pool_m};
use laiath_kernels::qwen4moe::*;

// The *_GOLDEN constants of this file are B70 codegen: asserted on the capture device only (q4m_golden_dev).
#[path = "q4m_common/q4m_golden_dev.rs"]
mod q4m_golden_dev;
use q4m_golden_dev::golden_on;

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> { (0..n).map(|_| self.normal() * s).collect() }
    fn bf16(&mut self, n: usize, s: f32) -> Vec<u16> { (0..n).map(|_| ((self.normal() * s).to_bits() >> 16) as u16).collect() }
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn dn<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}
fn fbits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }
fn fnv(words: &[u32]) -> u64 {
    words.iter().flat_map(|w| w.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}
fn assert_bits(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    let bad = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let dmax = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert_eq!(bad, 0, "{what}: {bad} of {} elements differ (max |d| {dmax:e})", a.len());
}
fn ptr<T: Copy>(b: &DeviceBuffer<T>) -> u64 { b.as_ptr() as u64 }

// ---------------------------------------------------------------------------------------------------------
// GDN core rows
// ---------------------------------------------------------------------------------------------------------
const QKV: usize = 8192;
const NV: usize = 32;
const VD: usize = 4096;
const HID: usize = 2048;
const ST: usize = 32 * 128 * 128;
const CS: usize = QKV * 3;

struct GdnW { conv_w: DeviceBuffer<f32>, ssm_a: DeviceBuffer<f32>, dt_bias: DeviceBuffer<f32>, ssm_norm: DeviceBuffer<f32>, sc: DeviceBuffer<u16>, va: DeviceBuffer<i8> }

fn gdn_weights(gpu: &GpuDevice, rng: &mut Rng) -> GdnW {
    let sc: Vec<u16> = (0..HID * (VD / 32)).map(|_| (6u16 << 10) | (rng.next() & 0x3FF) as u16).collect(); // ~2^-9
    let va: Vec<i8> = (0..HID * VD).map(|_| (rng.next() % 255) as i32 as i8).collect();
    GdnW {
        conv_w: up(gpu, &rng.vec(QKV * 4, 0.3)),
        ssm_a: up(gpu, &(0..NV).map(|_| -(rng.normal() * 0.5).exp()).collect::<Vec<_>>()),
        dt_bias: up(gpu, &rng.vec(NV, 0.5)),
        ssm_norm: up(gpu, &(0..128).map(|_| 1.0 + 0.1 * rng.normal()).collect::<Vec<_>>()),
        sc: up(gpu, &sc),
        va: up(gpu, &va),
    }
}

/// Runs the row entry for sessions `order` (indices into states) with m rows each; inputs are the global
/// per-(session, step) rows `inp[s][t]`. Returns (out per (s, t), state per s, conv per s).
#[allow(clippy::type_complexity)]
fn gdn_rows_run(
    gpu: &GpuDevice, w: &GdnW, m: usize, order: &[usize], st0: &[Vec<f32>], cv0: &[Vec<f32>],
    inp: &[Vec<[Vec<f32>; 4]>],
) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n = order.len();
    let (mut qkv, mut al, mut be, mut ga) = (vec![], vec![], vec![], vec![]);
    for &s in order {
        for t in 0..m {
            qkv.extend_from_slice(&inp[s][t][0]);
            al.extend_from_slice(&inp[s][t][1]);
            be.extend_from_slice(&inp[s][t][2]);
            ga.extend_from_slice(&inp[s][t][3]);
        }
    }
    let (dq, da, db, dg) = (up(gpu, &qkv), up(gpu, &al), up(gpu, &be), up(gpu, &ga));
    let sts: Vec<_> = order.iter().map(|&s| up(gpu, &st0[s])).collect();
    let cvs: Vec<_> = order.iter().map(|&s| up(gpu, &cv0[s])).collect();
    let (ncs, no, np) = q4m_gdn_core_rows_scratch(n, m);
    let (dcs, dos, dps) = (gpu.alloc::<f32>(ncs).unwrap(), gpu.alloc::<f32>(no).unwrap(), gpu.alloc::<f32>(np).unwrap());
    let dout = gpu.alloc::<f32>(n * m * HID).unwrap();
    let tst: Vec<u64> = sts.iter().map(ptr).collect();
    let tcv: Vec<u64> = cvs.iter().map(ptr).collect();
    let rc = unsafe {
        laiath_q4m_gdn_core_rows(
            dq.as_ptr(), da.as_ptr(), db.as_ptr(), dg.as_ptr(), &tcv, &tst, std::ptr::null(), std::ptr::null(),
            w.conv_w.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(),
            dout.as_mut_ptr(), dcs.as_mut_ptr(), dos.as_mut_ptr(), dps.as_mut_ptr(), m as i32, 16, 32, 128, 2048)
    };
    assert_eq!(rc, 0, "gdn_core_rows rc");
    let out = dn(&dout, n * m * HID);
    let mut o = vec![vec![vec![]; m]; st0.len()];
    let mut st = vec![vec![]; st0.len()];
    let mut cv = vec![vec![]; st0.len()];
    for (i, &s) in order.iter().enumerate() {
        for t in 0..m {
            o[s][t] = out[(i * m + t) * HID..(i * m + t + 1) * HID].to_vec();
        }
        st[s] = dn(&sts[i], ST);
        cv[s] = dn(&cvs[i], CS);
    }
    (o, st, cv)
}

fn gdn_case(gpu: &GpuDevice, w: &GdnW, rng: &mut Rng, n: usize, m: usize) {
    let st0: Vec<Vec<f32>> = (0..n).map(|_| rng.vec(ST, 0.05)).collect();
    let cv0: Vec<Vec<f32>> = (0..n).map(|_| rng.vec(CS, 1.0)).collect();
    let inp: Vec<Vec<[Vec<f32>; 4]>> = (0..n)
        .map(|_| (0..m).map(|_| [rng.vec(QKV, 1.0), rng.vec(NV, 1.0), rng.vec(NV, 1.0), rng.vec(VD, 1.0)]).collect())
        .collect();
    // Oracle: m consecutive decode steps per session.
    let (o_n, o_p) = GDN_CORE_DECODE_SCRATCH;
    let (dos, dps) = (gpu.alloc::<f32>(o_n).unwrap(), gpu.alloc::<f32>(o_p).unwrap());
    let mut ref_o = vec![vec![vec![]; m]; n];
    let (mut ref_st, mut ref_cv) = (vec![], vec![]);
    for s in 0..n {
        let dst = up(gpu, &st0[s]);
        let (mut ca, mut cb) = (up(gpu, &cv0[s]), gpu.alloc::<f32>(CS).unwrap());
        for t in 0..m {
            let [q, a, b, g] = &inp[s][t];
            let (dq, da, db, dg) = (up(gpu, q), up(gpu, a), up(gpu, b), up(gpu, g));
            let dout = gpu.alloc::<f32>(HID).unwrap();
            let rc = unsafe {
                laiath_qwen4moe_gdn_core_decode(
                    dq.as_ptr(), da.as_ptr(), db.as_ptr(), dg.as_ptr(), ca.as_ptr(), dst.as_mut_ptr(), w.conv_w.as_ptr(),
                    w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(),
                    dout.as_mut_ptr(), cb.as_mut_ptr(), dos.as_mut_ptr(), dps.as_mut_ptr(), 16, 32, 128, 2048)
            };
            assert_eq!(rc, 0, "gdn_core_decode rc");
            ref_o[s][t] = dn(&dout, HID);
            std::mem::swap(&mut ca, &mut cb);
        }
        ref_st.push(dn(&dst, ST));
        ref_cv.push(dn(&ca, CS));
    }
    let fwd: Vec<usize> = (0..n).collect();
    let rot: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut hashes = vec![];
    for (tag, order) in [("fwd", &fwd), ("rot", &rot), ("fwd-r2r", &fwd)] {
        let (o, st, cv) = gdn_rows_run(gpu, w, m, order, &st0, &cv0, &inp);
        let mut words = vec![];
        for s in 0..n {
            for t in 0..m {
                assert_bits(&format!("gdn n={n} m={m} {tag} out s={s} t={t}"), &o[s][t], &ref_o[s][t]);
                words.extend(fbits(&o[s][t]));
            }
            assert_bits(&format!("gdn n={n} m={m} {tag} state s={s}"), &st[s], &ref_st[s]);
            assert_bits(&format!("gdn n={n} m={m} {tag} conv s={s}"), &cv[s], &ref_cv[s]);
            words.extend(fbits(&st[s]));
        }
        hashes.push(fnv(&words));
    }
    assert_eq!(hashes[0], hashes[2], "gdn R2R");
    // Non-vacuous: the step changed the state and the sessions' outputs differ.
    let dstate = ref_st[0].iter().zip(&st0[0]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(dstate > 1e-3, "state unchanged ({dstate})");
    if n > 1 {
        assert!(ref_o[0][0] != ref_o[1][0], "sessions gave the same out");
    }
    println!("[q4m_rows] gdn n={n} m={m} bit-exact vs decode (fwd, rot, r2r) max|dstate|={dstate:.3e}");
    println!("R2R-HASH q4m_rows_gdn n={n} m={m} {:016x}", hashes[0]);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_gdn_core_vs_decode() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xD33_0001);
    let w = gdn_weights(&gpu, &mut rng);
    gdn_case(&gpu, &w, &mut rng, 3, 1);
    gdn_case(&gpu, &w, &mut rng, 4, 1);
    gdn_case(&gpu, &w, &mut rng, 2, 2);
    gdn_case(&gpu, &w, &mut rng, 1, 3);
    gdn_case(&gpu, &w, &mut rng, 4, 2);
    gdn_case(&gpu, &w, &mut rng, 3, 3);

    // -4 contract.
    let (ncs, no, np) = q4m_gdn_core_rows_scratch(17, 1);
    let (dcs, dos, dps, dout) = (gpu.alloc::<f32>(ncs).unwrap(), gpu.alloc::<f32>(no).unwrap(),
                                 gpu.alloc::<f32>(np).unwrap(), gpu.alloc::<f32>(17 * HID).unwrap());
    let din = gpu.alloc::<f32>(17 * QKV).unwrap();
    let sts: Vec<_> = (0..17).map(|_| gpu.alloc::<f32>(ST).unwrap()).collect();
    let cvs: Vec<_> = (0..17).map(|_| gpu.alloc::<f32>(CS).unwrap()).collect();
    let call = |tcv: &[u64], tst: &[u64], snap: *const u64, m: i32| unsafe {
        laiath_q4m_gdn_core_rows(
            din.as_ptr(), din.as_ptr().add(8 * QKV), din.as_ptr().add(9 * QKV), din.as_ptr().add(10 * QKV), tcv, tst,
            snap, std::ptr::null(), w.conv_w.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(),
            w.sc.as_ptr(), w.va.as_ptr(), dout.as_mut_ptr(), dcs.as_mut_ptr(), dos.as_mut_ptr(), dps.as_mut_ptr(),
            m, 16, 32, 128, 2048)
    };
    let tst: Vec<u64> = sts.iter().map(ptr).collect();
    let tcv: Vec<u64> = cvs.iter().map(ptr).collect();
    let one = [0u64; 1];
    assert_eq!(call(&tcv[..2], &tst[..2], one.as_ptr(), 1), -4, "non-null snapshot table");
    assert_eq!(call(&tcv[..17], &tst[..17], std::ptr::null(), 1), -4, "17 sessions");
    assert_eq!(call(&tcv[..2], &tst[..2], std::ptr::null(), 6), -4, "m 6");
    assert_eq!(call(&[tcv[0], tcv[0]], &tst[..2], std::ptr::null(), 1), -4, "shared conv state");
    assert_eq!(call(&tcv[..2], &[tst[0], tst[0] + 4096], std::ptr::null(), 1), -4, "overlapping states");
    assert_eq!(call(&tcv[..2], &[tst[0], 0], std::ptr::null(), 1), -4, "null state");
    assert_eq!(call(&tcv[..2], &tst[..1], std::ptr::null(), 1), -4, "table lengths");
    println!("*** PASS q4m_rows_gdn_core_vs_decode ***");
}

/// Device time per `laiath_q4m_gdn_core_rows` call (queued calls, one sync) at (n, m) = (1, 2), (4, 1), (4, 2).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn q4m_rows_gdn_core_time() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xD33_0002);
    let w = gdn_weights(&gpu, &mut rng);
    for (n, m) in [(1usize, 2usize), (4, 1), (4, 2)] {
        let rows = n * m;
        let (dq, da, db, dg) = (up(&gpu, &rng.vec(rows * QKV, 1.0)), up(&gpu, &rng.vec(rows * NV, 1.0)),
                                up(&gpu, &rng.vec(rows * NV, 1.0)), up(&gpu, &rng.vec(rows * VD, 1.0)));
        let sts: Vec<_> = (0..n).map(|_| up(&gpu, &rng.vec(ST, 0.05))).collect();
        let cvs: Vec<_> = (0..n).map(|_| up(&gpu, &rng.vec(CS, 1.0))).collect();
        let (ncs, no, np) = q4m_gdn_core_rows_scratch(n, m);
        let (dcs, dos, dps) = (gpu.alloc::<f32>(ncs).unwrap(), gpu.alloc::<f32>(no).unwrap(), gpu.alloc::<f32>(np).unwrap());
        let dout = gpu.alloc::<f32>(rows * HID).unwrap();
        let tst: Vec<u64> = sts.iter().map(ptr).collect();
        let tcv: Vec<u64> = cvs.iter().map(ptr).collect();
        let call = || unsafe {
            laiath_q4m_gdn_core_rows(
                dq.as_ptr(), da.as_ptr(), db.as_ptr(), dg.as_ptr(), &tcv, &tst, std::ptr::null(), std::ptr::null(),
                w.conv_w.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(),
                dout.as_mut_ptr(), dcs.as_mut_ptr(), dos.as_mut_ptr(), dps.as_mut_ptr(), m as i32, 16, 32, 128, 2048)
        };
        for _ in 0..10 { assert_eq!(call(), 0); }
        gpu.sync();
        let iters = 200;
        let t = std::time::Instant::now();
        for _ in 0..iters { assert_eq!(call(), 0); }
        gpu.sync();
        println!("GDN-ROWS-TIME n={n} m={m} {:.1} us/call", t.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
}

// ---------------------------------------------------------------------------------------------------------
// FA rows: laiath_q4m_kv_idx_write_rows vs the per-session _m writes, and its -4 contract (the m > 1 indexer and
// sparse FA row entries it fed had no caller and are removed; the fused path is tested below)
// ---------------------------------------------------------------------------------------------------------
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const KVS: usize = NKV * HD;
const PAGE: usize = 16;
const NB: usize = 64;
const NROT: i32 = 64;
const FREQ: f32 = 1.0e7;
const EPS: f32 = 1e-6;

// Fields past bt/k/v/idx/ksrc/vsrc/kraw keep the fixture's RNG draw order unchanged.
#[allow(dead_code)]
struct FaCase { pos: Vec<usize>, m: usize, bt: Vec<Vec<i32>>, k: Vec<u16>, v: Vec<u16>, idx: Vec<u16>,
                ksrc: Vec<f32>, vsrc: Vec<f32>, kraw: Vec<f32>, qi: Vec<f32>, fq: Vec<f32>, knorm: Vec<f32>, qnorm: Vec<f32> }

fn fa_case(gpu: &GpuDevice, rng: &mut Rng, pos: &[usize], m: usize) -> FaCase {
    let n = pos.len();
    let total_blocks = n * NB;
    let mut perm: Vec<i32> = (0..total_blocks as i32).collect();
    for i in (1..perm.len()).rev() { perm.swap(i, (rng.next() % (i as u64 + 1)) as usize); }
    let bt: Vec<Vec<i32>> = (0..n).map(|s| perm[s * NB..(s + 1) * NB].to_vec()).collect();
    let rows_total = total_blocks * PAGE;
    let r = n * m;
    let knorm: Vec<f32> = (0..128).map(|_| 1.0 + 0.1 * rng.normal()).collect();
    // Index pool: random raw keys, then valid pooled keys for every group completed below each session's pos.
    let idx_raw = rng.bf16(rows_total * 256, 1.0);
    let didx = up(gpu, &idx_raw);
    let dkn = up(gpu, &knorm);
    for s in 0..n {
        let dbt = up(gpu, &bt[s]);
        let rc = unsafe {
            laiath_qwen4exp_idx_pool_m(didx.as_mut_ptr(), dbt.as_ptr(), 0, NB as i32, PAGE as i32, 0, pos[s] as i32,
                                      dkn.as_ptr(), NROT, FREQ, EPS)
        };
        assert_eq!(rc, 0, "idx_pool_m setup rc");
    }
    FaCase {
        pos: pos.to_vec(), m, bt, k: rng.bf16(rows_total * KVS, 1.0), v: rng.bf16(rows_total * KVS, 1.0),
        idx: dn(&didx, rows_total * 256), ksrc: rng.vec(r * KVS, 1.0), vsrc: rng.vec(r * KVS, 1.0),
        kraw: rng.vec(r * 128, 1.0), qi: rng.vec(r * 512, 1.0), fq: rng.vec(r * NH * HD, 1.0), knorm,
        qnorm: (0..128).map(|_| 1.0 + 0.1 * rng.normal()).collect(),
    }
}

/// Pool bytes after a write: K pool, V pool, index pool.
struct KvOut { k: Vec<u16>, v: Vec<u16>, idx: Vec<u16> }

/// Per-session oracle: `laiath_kv_write_pos_bf16_paged_m` for K and V and `laiath_qwen4exp_idx_kwrite_pool_m`
/// (its first launch writes the raw index key, bf16 RNE, into pool row [0, 128); its second launch writes the
/// pooled key of completed groups into [128, 256), which the row entry does not write and the check skips).
fn kv_write_oracle(gpu: &GpuDevice, c: &FaCase) -> KvOut {
    let (n, m) = (c.pos.len(), c.m);
    let (dk, dv, didx) = (up(gpu, &c.k), up(gpu, &c.v), up(gpu, &c.idx));
    let (dks, dvs, dkr, dkn) = (up(gpu, &c.ksrc), up(gpu, &c.vsrc), up(gpu, &c.kraw), up(gpu, &c.knorm));
    for s in 0..n {
        let dbt = up(gpu, &c.bt[s]);
        let (p0, r0, mi) = (c.pos[s] as i32, s * m, m as i32);
        unsafe {
            assert_eq!(laiath_kv_write_pos_bf16_paged_m(dk.as_mut_ptr(), dbt.as_ptr(), 0, NB as i32, PAGE as i32, p0, KVS as i32, mi, dks.as_ptr().add(r0 * KVS)), 0);
            assert_eq!(laiath_kv_write_pos_bf16_paged_m(dv.as_mut_ptr(), dbt.as_ptr(), 0, NB as i32, PAGE as i32, p0, KVS as i32, mi, dvs.as_ptr().add(r0 * KVS)), 0);
            assert_eq!(laiath_qwen4exp_idx_kwrite_pool_m(didx.as_mut_ptr(), dbt.as_ptr(), 0, NB as i32, PAGE as i32, p0, mi, dkr.as_ptr().add(r0 * 128), dkn.as_ptr(), NROT, FREQ, EPS), 0);
        }
    }
    gpu.sync();
    KvOut { k: dn(&dk, c.k.len()), v: dn(&dv, c.v.len()), idx: dn(&didx, c.idx.len()) }
}

/// `laiath_q4m_kv_idx_write_rows` over all R = n * m rows, sessions in `order` (row buffers laid out in that
/// order), split into ranges of at most `cap` rows.
fn kv_write_rows(gpu: &GpuDevice, c: &FaCase, order: &[usize], cap: Option<usize>) -> KvOut {
    let m = c.m;
    let r = c.pos.len() * m;
    let pick = |v: &[f32], w: usize| -> Vec<f32> {
        order.iter().flat_map(|&s| v[s * m * w..(s + 1) * m * w].to_vec()).collect()
    };
    let (dk, dv, didx) = (up(gpu, &c.k), up(gpu, &c.v), up(gpu, &c.idx));
    let (dks, dvs, dkr) = (up(gpu, &pick(&c.ksrc, KVS)), up(gpu, &pick(&c.vsrc, KVS)), up(gpu, &pick(&c.kraw, 128)));
    let bts: Vec<DeviceBuffer<i32>> = order.iter().map(|&s| up(gpu, &c.bt[s])).collect();
    let sbt: Vec<u64> = bts.iter().map(ptr).collect();
    let spos: Vec<i32> = order.iter().map(|&s| c.pos[s] as i32).collect();
    for (r0, rows) in q4m_rows_ranges(r, cap) {
        unsafe {
            assert_eq!(laiath_q4m_kv_idx_write_rows(dk.as_mut_ptr(), dv.as_mut_ptr(), didx.as_mut_ptr(), &sbt, &spos, m as i32,
                r0 as i32, rows as i32, NB as i32, PAGE as i32, KVS as i32, KVS as i32, dks.as_ptr().add(r0 * KVS),
                dvs.as_ptr().add(r0 * KVS), dkr.as_ptr().add(r0 * 128)), 0, "write rows");
        }
    }
    gpu.sync();
    KvOut { k: dn(&dk, c.k.len()), v: dn(&dv, c.v.len()), idx: dn(&didx, c.idx.len()) }
}

/// Raw-key half [0, 128) and pooled half [128, 256) of every index pool row.
fn idx_halves(idx: &[u16]) -> (Vec<u16>, Vec<u16>) {
    let raw = idx.chunks(256).flat_map(|row| row[..128].to_vec()).collect();
    let pooled = idx.chunks(256).flat_map(|row| row[128..].to_vec()).collect();
    (raw, pooled)
}

fn kv_write_check(gpu: &GpuDevice, rng: &mut Rng, pos: &[usize], m: usize) {
    let c = fa_case(gpu, rng, pos, m);
    let o = kv_write_oracle(gpu, &c);
    let (o_raw, _) = idx_halves(&o.idx);
    let (_, init_pooled) = idx_halves(&c.idx);
    let n = pos.len();
    let fwd: Vec<usize> = (0..n).collect();
    let rot: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut hashes = vec![];
    for (tag, order, cap) in [("fwd", &fwd, None), ("rot", &rot, None), ("split2", &fwd, Some(2)), ("fwd-r2r", &fwd, None)] {
        let g = kv_write_rows(gpu, &c, order, cap);
        assert!(g.k == o.k, "kv write pos={pos:?} m={m} {tag}: K pool bytes differ");
        assert!(g.v == o.v, "kv write pos={pos:?} m={m} {tag}: V pool bytes differ");
        let (g_raw, g_pooled) = idx_halves(&g.idx);
        assert!(g_raw == o_raw, "kv write pos={pos:?} m={m} {tag}: raw index-key rows differ");
        assert!(g_pooled == init_pooled, "kv write pos={pos:?} m={m} {tag}: wrote the pooled-key half");
        let words: Vec<u32> = g.k.iter().chain(&g.v).chain(&g.idx).map(|&x| x as u32).collect();
        hashes.push(fnv(&words));
    }
    assert_eq!(hashes[0], hashes[3], "kv write R2R");
    // Non-vacuous: the write changed every pool.
    assert!(o.k != c.k && o.v != c.v && o_raw != idx_halves(&c.idx).0, "write left a pool unchanged");
    println!("[q4m_rows] kv write pos={pos:?} m={m} bit-exact vs per-session _m writes (fwd, rot, split2, r2r)");
    println!("R2R-HASH q4m_rows_kv_write n={n} m={m} {:016x}", hashes[0]);
}

/// `laiath_q4m_kv_idx_write_rows` (K, V and raw index key) vs per-session `_m` writes: multi-session, scrambled
/// block tables, m in {1, 2, 5} (production calls it with m > 1), page-crossing rows, rotated session order,
/// row ranges of 2, R2R.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_kv_write_vs_m() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xD33_0002);
    kv_write_check(&gpu, &mut rng, &[37, 130, 515], 1);
    kv_write_check(&gpu, &mut rng, &[3, 300, 64, 1001], 1);
    kv_write_check(&gpu, &mut rng, &[38, 131, 514], 2);
    kv_write_check(&gpu, &mut rng, &[13, 254, 700], 5);
    println!("*** PASS q4m_rows_kv_write_vs_m ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_kv_write_contract() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");

    // -4 contract (nothing launched).
    let pool = gpu.alloc::<u16>(1024).unwrap();
    let f = gpu.alloc::<f32>(1024).unwrap();
    let bt = gpu.alloc::<i32>(NB).unwrap();
    let sbt = [ptr(&bt), ptr(&bt)];
    let w = |sbt: &[u64], spos: &[i32], m: i32, r0: i32, rows: i32| unsafe {
        laiath_q4m_kv_idx_write_rows(pool.as_mut_ptr(), pool.as_mut_ptr(), pool.as_mut_ptr(), sbt, spos, m, r0, rows,
                                     NB as i32, PAGE as i32, KVS as i32, KVS as i32, f.as_ptr(), f.as_ptr(), f.as_ptr())
    };
    assert_eq!(w(&sbt, &[5, 6], 1, 0, 3), -4, "range past R");
    assert_eq!(w(&sbt, &[5, (NB * PAGE) as i32], 1, 0, 2), -4, "page past n_blocks");
    assert_eq!(w(&sbt, &[5, -1], 1, 0, 2), -4, "negative pos");
    assert_eq!(w(&[sbt[0], 0], &[5, 6], 1, 0, 2), -4, "null block table");
    assert_eq!(w(&sbt, &[5], 1, 0, 1), -4, "table lengths");
    let big: Vec<u64> = vec![sbt[0]; 5];
    assert_eq!(w(&big, &[1, 2, 3, 4, 5], 5, 0, 21), -4, "rows above Q4M_ROWS_FA_CAP");
    println!("*** PASS q4m_rows_kv_write_contract ***");
}

// ---------------------------------------------------------------------------------------------------------
// PLE rows
// ---------------------------------------------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_ple_vs_single() {
    const S: usize = 4;
    const D: usize = 2048;
    const C: usize = S * D;
    const K: usize = 4;
    const DIL: usize = 3;
    const H: usize = (K - 1) * DIL;
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xD33_0003);
    let (nk, nq, nc) = (up(&gpu, &rng.vec(C, 1.0)), up(&gpu, &rng.vec(C, 1.0)), up(&gpu, &rng.vec(C, 1.0)));
    let cw: Vec<u16> = (0..C * K).map(|_| (13u16 << 10) | (rng.next() & 0x3FF) as u16 | if rng.unit() < 0.5 { 0x8000 } else { 0 }).collect();
    let dcw = up(&gpu, &cw);
    for &(n, m) in &[(3usize, 1usize), (4, 1), (2, 2), (3, 3)] {
        let st0: Vec<Vec<f32>> = (0..n).map(|_| rng.vec(C * H, 1.0)).collect();
        let key: Vec<Vec<f32>> = (0..n).map(|_| rng.vec(m * C, 1.0)).collect();
        let val: Vec<Vec<f32>> = (0..n).map(|_| rng.vec(m * D, 1.0)).collect();
        let hid: Vec<Vec<f32>> = (0..n).map(|_| rng.vec(m * C, 1.0)).collect();
        let dg = gpu.alloc::<f32>(n * m * S).unwrap();
        let mut ref_h = vec![];
        let mut ref_st = vec![];
        for s in 0..n {
            let (dk, dv, dh, dst) = (up(&gpu, &key[s]), up(&gpu, &val[s]), up(&gpu, &hid[s]), up(&gpu, &st0[s]));
            let rc = unsafe {
                laiath_ple_mix_f32(dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
                                   dcw.as_ptr(), dst.as_mut_ptr(), dg.as_mut_ptr(), m as i32, S as i32, D as i32, K as i32, DIL as i32, EPS)
            };
            assert_eq!(rc, 0, "ple_mix_f32 rc");
            ref_h.push(dn(&dh, m * C));
            ref_st.push(dn(&dst, C * H));
        }
        let fwd: Vec<usize> = (0..n).collect();
        let rot: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
        let mut hashes = vec![];
        for (tag, order) in [("fwd", &fwd), ("rot", &rot), ("fwd-r2r", &fwd)] {
            let cat = |v: &[Vec<f32>]| -> Vec<f32> { order.iter().flat_map(|&s| v[s].clone()).collect() };
            let (dk, dv, dh) = (up(&gpu, &cat(&key)), up(&gpu, &cat(&val)), up(&gpu, &cat(&hid)));
            let sts: Vec<_> = order.iter().map(|&s| up(&gpu, &st0[s])).collect();
            let tab: Vec<u64> = sts.iter().map(ptr).collect();
            let rc = unsafe {
                laiath_q4m_ple_mix_rows_f32(dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
                                            dcw.as_ptr(), &tab, dg.as_mut_ptr(), m as i32, S as i32, D as i32, K as i32, DIL as i32, EPS)
            };
            assert_eq!(rc, 0, "ple_mix_rows rc");
            let h = dn(&dh, n * m * C);
            let mut words = vec![];
            for (i, &s) in order.iter().enumerate() {
                assert_bits(&format!("ple n={n} m={m} {tag} hidden s={s}"), &h[i * m * C..(i + 1) * m * C], &ref_h[s]);
                assert_bits(&format!("ple n={n} m={m} {tag} state s={s}"), &dn(&sts[i], C * H), &ref_st[s]);
            }
            for s in 0..n {
                let i = order.iter().position(|&x| x == s).unwrap();
                words.extend(fbits(&h[i * m * C..(i + 1) * m * C]));
            }
            hashes.push(fnv(&words));
        }
        assert_eq!(hashes[0], hashes[2], "ple R2R");
        assert!(ref_h[0] != hid[0], "ple left hidden unchanged");
        println!("[q4m_rows] ple n={n} m={m} bit-exact vs laiath_ple_mix_f32 per session (fwd, rot, r2r)");
        println!("R2R-HASH q4m_rows_ple n={n} m={m} {:016x}", hashes[0]);
    }
    // -4 contract.
    let b = gpu.alloc::<f32>(C * H * 2).unwrap();
    let t = [ptr(&b), ptr(&b) + 4];
    let rc = unsafe {
        laiath_q4m_ple_mix_rows_f32(b.as_mut_ptr(), b.as_ptr(), b.as_mut_ptr(), b.as_ptr(), b.as_ptr(), b.as_ptr(),
                                    dcw.as_ptr(), &t, b.as_mut_ptr(), 1, S as i32, D as i32, K as i32, DIL as i32, EPS)
    };
    assert_eq!(rc, -4, "overlapping session states");
    println!("*** PASS q4m_rows_ple_vs_single ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_ranges_split_by_rows() {
    assert_eq!(q4m_rows_ranges(4, None), vec![(0, 4)]);
    assert_eq!(q4m_rows_ranges(20, None), vec![(0, 20)]);
    assert_eq!(q4m_rows_ranges(20, Some(8)), vec![(0, 8), (8, 8), (16, 4)]);
    assert_eq!(q4m_rows_ranges(25, None), vec![(0, 20), (20, 5)]);
    assert_eq!(q4m_rows_ranges(5, Some(64)), vec![(0, 5)], "override above the kernel cap clamps to it");
    assert!(Q4M_ROWS_FA_CAP >= 20 && Q4M_ROWS_MAX_SESS * Q4M_ROWS_MAX_M >= 20);
    let tally: usize = Q4M_ROWS_FFI_PER_LAYER.iter().filter(|k| k.1 == "fa").map(|k| k.2).sum();
    assert_eq!(tally, 3, "FA layer: fa_write + indexer + sparse_fa per range");
    // KD-1b m == 1 table: same kinds and order; indexer = laiath_q4m_idx_attn_rows, sparse_fa inside it.
    let tally_m1: usize = Q4M_ROWS_FFI_PER_LAYER_M1.iter().filter(|k| k.1 == "fa").map(|k| k.2).sum();
    assert_eq!(tally_m1, 2, "FA layer at m == 1: fa_write (K/V only) + fused indexer/sparse FA per range");
    for (a, b) in Q4M_ROWS_FFI_PER_LAYER.iter().zip(Q4M_ROWS_FFI_PER_LAYER_M1.iter()) {
        assert_eq!((a.0, a.1), (b.0, b.1), "M1 table kinds / order");
        if a.0 != "sparse_fa" {
            assert_eq!(a.2, b.2, "M1 table differs from the m > 1 table only in sparse_fa");
        }
    }
    let (stride, ns, nc) = q4m_idx_attn_rows_scratch(3, 20004);
    assert_eq!(stride % 16, 0);
    assert!(stride >= idx_attn_decode_scratch(20004).0 && stride < idx_attn_decode_scratch(20004).0 + 16);
    assert_eq!((ns, nc), (3 * stride, 3 * IDX_ATTN_DECODE_CTR_U32));
}

// ---------------------------------------------------------------------------------------------------------
// KD-1b: laiath_q4m_idx_attn_rows (fused R-row indexer + sparse FA, m == 1) vs laiath_qwen4moe_idx_attn_decode
// per row (bit-exact), the K/V-only sentinel of laiath_q4m_kv_idx_write_rows, and the U5 launch probes.
// ---------------------------------------------------------------------------------------------------------
#[path = "q4m_ia_common.rs"]
mod q4m_ia_common;
use q4m_ia_common as ia;

struct IaDev {
    iq: DeviceBuffer<u16>,
    ik: DeviceBuffer<u16>,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
    k: DeviceBuffer<u16>,
    v: DeviceBuffer<u16>,
    bts: Vec<DeviceBuffer<i32>>,
}

fn ia_dev(gpu: &GpuDevice, d: &ia::IaData) -> IaDev {
    IaDev {
        iq: up(gpu, &d.iq), ik: up(gpu, &d.ik), qn: up(gpu, &d.qn), kn: up(gpu, &d.kn), k: up(gpu, &d.k),
        v: up(gpu, &d.v), bts: d.bt.iter().map(|b| up(gpu, b)).collect(),
    }
}

/// m = 1 oracle: one `laiath_qwen4moe_idx_attn_decode` per row of `rows` (session t, position pos[t]) on a copy of
/// the initial index pool. Returns (out per row of `rows`, index pool after).
fn ia_oracle(gpu: &GpuDevice, dv: &IaDev, d: &ia::IaData, pos: &[usize], x: &DeviceBuffer<f32>,
             fq: &DeviceBuffer<f32>, rows: std::ops::Range<usize>) -> (Vec<Vec<f32>>, Vec<u16>) {
    let pool = up(gpu, &d.idx);
    let (ns, nc) = idx_attn_decode_scratch(ia::NB * ia::PAGE);
    let (scr, ctr) = (gpu.alloc::<f32>(ns).unwrap(), up(gpu, &vec![0u32; nc]));
    let o = gpu.alloc::<f32>(ia::NH * ia::HD).unwrap();
    let mut outs = vec![];
    for t in rows {
        let rc = unsafe {
            laiath_qwen4moe_idx_attn_decode(
                x.as_ptr().add(t * ia::HIDDEN), dv.iq.as_ptr(), dv.ik.as_ptr(), dv.qn.as_ptr(), dv.kn.as_ptr(),
                pool.as_mut_ptr(), dv.bts[t].as_ptr(), 0, ia::NB as i32, ia::PAGE as i32,
                fq.as_ptr().add(t * ia::NH * ia::HD), dv.k.as_ptr(), dv.v.as_ptr(), ia::KVS as i32,
                ia::POOL_ROWS as i32, pos[t] as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32,
                ia::HIDDEN as i32, ia::NROT, ia::FREQ, ia::EPS, ia::SCALE, o.as_mut_ptr(), scr.as_mut_ptr(),
                ctr.as_mut_ptr())
        };
        assert_eq!(rc, 0, "decode oracle rc (pos {})", pos[t]);
        outs.push(dn(&o, ia::NH * ia::HD));
    }
    (outs, dn(&pool, ia::POOL_ROWS * ia::IDX_ROW))
}

/// Arguments of one fused call that the -4 checks vary.
#[derive(Clone, Copy)]
struct IaArgs { m: i32, r0: usize, rows: usize, stride_delta: i64 }

/// One fused call over [r0, r0 + rows) of the table `pos` (session t = row t). Returns (rc, out [rows, 16, 256],
/// index pool after, ctr after).
fn ia_fused(gpu: &GpuDevice, dv: &IaDev, d: &ia::IaData, pos: &[usize], x: &DeviceBuffer<f32>, fq: &DeviceBuffer<f32>,
            a: IaArgs) -> (i32, Vec<f32>, Vec<u16>, Vec<u32>) {
    let pool = up(gpu, &d.idx);
    let sbt: Vec<u64> = dv.bts[..pos.len()].iter().map(ptr).collect();
    let spos: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
    let rr = a.rows.min(Q4M_ROWS_FA_CAP);
    let pmax = pos[a.r0..(a.r0 + rr).min(pos.len())].iter().copied().max().unwrap_or(0);
    let (stride, ns, nc) = q4m_idx_attn_rows_scratch(rr.max(1), pmax + 1);
    let scr = gpu.alloc::<f32>(ns + 64).unwrap();
    let ctr = up(gpu, &vec![0u32; nc]);
    let out = gpu.alloc::<f32>(rr.max(1) * ia::NH * ia::HD).unwrap();
    let rc = unsafe {
        laiath_q4m_idx_attn_rows(
            x.as_ptr().add(a.r0 * ia::HIDDEN), dv.iq.as_ptr(), dv.ik.as_ptr(), dv.qn.as_ptr(), dv.kn.as_ptr(),
            pool.as_mut_ptr(), &sbt, &spos, a.m, a.r0 as i32, a.rows as i32, ia::NB as i32, ia::PAGE as i32,
            fq.as_ptr().add(a.r0 * ia::NH * ia::HD), dv.k.as_ptr(), dv.v.as_ptr(), ia::KVS as i32,
            ia::POOL_ROWS as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32, ia::HIDDEN as i32, ia::NROT,
            ia::FREQ, ia::EPS, ia::SCALE, out.as_mut_ptr(), scr.as_mut_ptr(), (stride as i64 + a.stride_delta) as i32,
            ctr.as_mut_ptr())
    };
    (rc, dn(&out, rr.max(1) * ia::NH * ia::HD), dn(&pool, ia::POOL_ROWS * ia::IDX_ROW), dn(&ctr, nc))
}

fn ia_ok(r0: usize, rows: usize) -> IaArgs { IaArgs { m: 1, r0, rows, stride_delta: 0 } }

/// Checks one fused range against the oracle; returns the FNV of (out, written pool rows).
#[allow(clippy::too_many_arguments)]
fn ia_check(gpu: &GpuDevice, dv: &IaDev, d: &ia::IaData, name: &str, ti: usize, pos: &[usize], r0: usize, rows: usize) -> u64 {
    let (x, fq) = ia::ia_rows(ti, pos.len());
    let (dx, dfq) = (up(gpu, &x), up(gpu, &fq));
    let (want, want_pool) = ia_oracle(gpu, dv, d, pos, &dx, &dfq, r0..r0 + rows);
    let (rc, got, pool, ctr) = ia_fused(gpu, dv, d, pos, &dx, &dfq, ia_ok(r0, rows));
    assert_eq!(rc, 0, "{name} r0={r0} rows={rows}: rc");
    for t in 0..rows {
        assert_bits(&format!("{name} r0={r0} row {} pos {} out", r0 + t, pos[r0 + t]),
                    &got[t * ia::NH * ia::HD..(t + 1) * ia::NH * ia::HD], &want[t]);
        assert!(want[t].iter().any(|v| *v != 0.0), "{name}: oracle out all zero");
    }
    let bad = pool.iter().zip(&want_pool).filter(|(a, b)| a != b).count();
    assert_eq!(bad, 0, "{name} r0={r0} rows={rows}: {bad} index-pool elements differ from the m = 1 pool");
    assert!(pool != d.idx, "{name}: index pool unchanged (vacuous)");
    for t in r0..r0 + rows {
        let r = ia::ia_row(d, t, pos[t]);
        assert!(pool[r * ia::IDX_ROW..r * ia::IDX_ROW + 128] != d.idx[r * ia::IDX_ROW..r * ia::IDX_ROW + 128],
                "{name}: raw key of row {t} not written");
    }
    assert!(ctr.iter().all(|&c| c == 0), "{name}: tickets not reset {ctr:?}");
    assert!(dn(&dv.k, d.k.len()) == d.k && dn(&dv.v, d.v.len()) == d.v, "{name}: K / V pool written");
    let mut h = ia::fnv_bytes(ia::FNV0, &got.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>());
    for t in r0..r0 + rows {
        let r = ia::ia_row(d, t, pos[t]);
        h = ia::fnv_bytes(h, &pool[r * ia::IDX_ROW..(r + 1) * ia::IDX_ROW].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    }
    println!("[q4m_rows] idx_attn_rows {name} pos={pos:?} r0={r0} rows={rows}: out + whole index pool bit-exact vs \
              m = 1 decode per row, K/V untouched, tickets 0 (hash {h:016x})");
    h
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_idx_attn_vs_decode() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let dv = ia_dev(&gpu, &d);
    let tables = ia::ia_tables();
    for (ti, (name, pos)) in tables.iter().enumerate() {
        ia_check(&gpu, &dv, &d, name, ti, pos, 0, pos.len());
    }
    // A range inside the table (C-CAP split): r0 = 1, rows = 2 of the R = 4 mixed table.
    let mi = tables.iter().position(|t| t.0 == "mixed").unwrap();
    ia_check(&gpu, &dv, &d, "mixed-range", mi, &tables[mi].1, 1, 2);
    // Coverage of the select paths (non-vacuous): identity, rank, radix and n_vis 0 rows in the tables.
    let all: Vec<usize> = tables.iter().flat_map(|t| t.1.clone()).collect();
    let nv = |p: usize| (p + 1) / 4;
    assert!(all.iter().any(|&p| nv(p) == 0) && all.iter().any(|&p| nv(p) > 0 && nv(p) <= ia::TOP_G));
    assert!(all.iter().any(|&p| nv(p) > ia::TOP_G && nv(p) <= 4096) && all.iter().any(|&p| nv(p) > 4096));
    assert!(all.iter().any(|&p| p % 4 == 3) && all.iter().any(|&p| p % 64 == 63));

    // -4 contract: nothing launched (index pool and tickets unchanged).
    let pos = &tables[mi].1;
    let (x, fq) = ia::ia_rows(mi, pos.len());
    let (dx, dfq) = (up(&gpu, &x), up(&gpu, &fq));
    for (what, a) in [
        ("m 6", IaArgs { m: 6, ..ia_ok(0, 4) }),
        ("rows 21", ia_ok(0, 21)),
        ("rows 0", ia_ok(0, 0)),
        ("range past n_sess", ia_ok(2, 3)),
        ("short scratch_stride", IaArgs { stride_delta: -16, ..ia_ok(0, 4) }),
        ("scratch_stride not a multiple of 16", IaArgs { stride_delta: 1, ..ia_ok(0, 4) }),
    ] {
        let (rc, _, pool, ctr) = ia_fused(&gpu, &dv, &d, pos, &dx, &dfq, a);
        assert_eq!(rc, -4, "{what}");
        assert!(pool == d.idx && ctr.iter().all(|&c| c == 0), "{what}: launched");
    }
    {
        // Two rows of the range on one block table (race on the index pool): -4, nothing launched.
        let pool = up(&gpu, &d.idx);
        let (stride, ns, nc) = q4m_idx_attn_rows_scratch(2, 1024);
        let (scr, ctr, out) = (gpu.alloc::<f32>(ns).unwrap(), up(&gpu, &vec![0u32; nc]), gpu.alloc::<f32>(2 * ia::NH * ia::HD).unwrap());
        let sbt = [ptr(&dv.bts[0]), ptr(&dv.bts[0])];
        let rc = unsafe {
            laiath_q4m_idx_attn_rows(
                dx.as_ptr(), dv.iq.as_ptr(), dv.ik.as_ptr(), dv.qn.as_ptr(), dv.kn.as_ptr(), pool.as_mut_ptr(), &sbt,
                &[515, 1023], 1, 0, 2, ia::NB as i32, ia::PAGE as i32, dfq.as_ptr(), dv.k.as_ptr(), dv.v.as_ptr(),
                ia::KVS as i32, ia::POOL_ROWS as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32,
                ia::HIDDEN as i32, ia::NROT, ia::FREQ, ia::EPS, ia::SCALE, out.as_mut_ptr(), scr.as_mut_ptr(),
                stride as i32, ctr.as_mut_ptr())
        };
        assert_eq!(rc, -4, "two rows on one block table");
        assert!(dn(&pool, d.idx.len()) == d.idx && dn(&ctr, nc).iter().all(|&c| c == 0), "shared table: launched");
    }
    println!("*** PASS q4m_rows_idx_attn_vs_decode ***");
}

/// KD-IA-M U3: FNV of the m = 1 ia_check hashes (every ia_tables table, full range, plus the mixed r0 = 1 rows 2
/// range) captured on the tree before KD-IA-M (scratch/kd-ia-m/u3_preedit.log).
/// Recaptured 2026-12-19 on a B70 box (driver libze-intel-gpu1 26.40.40196.15, IGC 2.42.14, icpx 2026.2.1)
/// from base 937711b (task 12-08-inkling-2-mini-enable-s3-perf, d-s3p-golden-gate-route); previous value 0xeab4_e9ae_3dbb_b982
/// captured on box laiath-ci-port (q4m_golden_dev.rs:2).
const IA_ROWS_M1_GOLDEN: u64 = 0x9048_261a_b889_a5f0;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_idx_attn_rows_m1_golden_hash() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let dv = ia_dev(&gpu, &d);
    let tables = ia::ia_tables();
    let mut h = ia::FNV0;
    for (ti, (name, pos)) in tables.iter().enumerate() {
        h = ia::fnv_bytes(h, &ia_check(&gpu, &dv, &d, name, ti, pos, 0, pos.len()).to_le_bytes());
    }
    let mi = tables.iter().position(|t| t.0 == "mixed").unwrap();
    h = ia::fnv_bytes(h, &ia_check(&gpu, &dv, &d, "mixed-range", mi, &tables[mi].1, 1, 2).to_le_bytes());
    println!("IA-ROWS-M1-GOLDEN {h:016x}");
    if golden_on(&gpu, "IA-ROWS-M1-GOLDEN", h, IA_ROWS_M1_GOLDEN) {
        assert_eq!(h, IA_ROWS_M1_GOLDEN, "m = 1 bytes of laiath_q4m_idx_attn_rows changed");
    }
    println!("*** PASS q4m_idx_attn_rows_m1_golden_hash ***");
}

// ---------------------------------------------------------------------------------------------------------
// KD-IA-M: laiath_q4m_idx_attn_rows at m in 1..=5 (N sessions x m rows, row r = session r / m at position
// sess_pos[r / m] + r % m) vs the session's m laiath_qwen4moe_idx_attn_decode calls in row order (bit-exact).
// ---------------------------------------------------------------------------------------------------------

/// Base position per session of the KD-IA-M cases (rows p .. p + m - 1 of each session).
/// n1: 16384 at m = 5 straddles n_vis 4096 (rank rows 16384..16386, radix rows 16387..16388) and completes group
///     4096 at t = 3 (its own row reads it on the radix path).
/// n2: 37 completes group 9 at t = 2 (identity); 4097 completes group 1024 at t = 2 (rank path, long context).
/// n4: 0 (n_vis 0 rows, group 0 completed at t = 3), 515 (completes at t = 0 and t = 4), 20000 (radix, completes
///     at t = 3), 2048 (identity n_vis 512 -> rank n_vis 513 at t = 3, the group the call completes).
fn iam_tables() -> Vec<(&'static str, Vec<usize>)> {
    vec![("n1", vec![16384]), ("n2", vec![37, 4097]), ("n4", vec![0, 515, 20000, 2048])]
}

/// Position of global row r.
fn iam_pos(spos: &[usize], m: usize, r: usize) -> usize { spos[r / m] + r % m }

/// Oracle: per row r in 0..total (session r / m, in row order) one laiath_qwen4moe_idx_attn_decode on one copy
/// of the initial index pool. Returns (out per row, index pool after).
#[allow(clippy::too_many_arguments)]
fn iam_oracle(gpu: &GpuDevice, dv: &IaDev, d: &ia::IaData, spos: &[usize], m: usize, x: &DeviceBuffer<f32>,
              fq: &DeviceBuffer<f32>, total: usize) -> (Vec<Vec<f32>>, Vec<u16>) {
    let pool = up(gpu, &d.idx);
    let (ns, nc) = idx_attn_decode_scratch(ia::NB * ia::PAGE);
    let (scr, ctr) = (gpu.alloc::<f32>(ns).unwrap(), up(gpu, &vec![0u32; nc]));
    let o = gpu.alloc::<f32>(ia::NH * ia::HD).unwrap();
    let mut outs = vec![];
    for r in 0..total {
        let (s, p) = (r / m, iam_pos(spos, m, r));
        let rc = unsafe {
            laiath_qwen4moe_idx_attn_decode(
                x.as_ptr().add(r * ia::HIDDEN), dv.iq.as_ptr(), dv.ik.as_ptr(), dv.qn.as_ptr(), dv.kn.as_ptr(),
                pool.as_mut_ptr(), dv.bts[s].as_ptr(), 0, ia::NB as i32, ia::PAGE as i32,
                fq.as_ptr().add(r * ia::NH * ia::HD), dv.k.as_ptr(), dv.v.as_ptr(), ia::KVS as i32,
                ia::POOL_ROWS as i32, p as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32,
                ia::HIDDEN as i32, ia::NROT, ia::FREQ, ia::EPS, ia::SCALE, o.as_mut_ptr(), scr.as_mut_ptr(),
                ctr.as_mut_ptr())
        };
        assert_eq!(rc, 0, "decode oracle rc (session {s} pos {p})");
        outs.push(dn(&o, ia::NH * ia::HD));
    }
    (outs, dn(&pool, ia::POOL_ROWS * ia::IDX_ROW))
}

/// Fused calls over `ranges` in order on one index pool (one scratch / ctr set sized for the largest range).
/// `sbt` = the session block-table pointers. Returns (first non-zero rc or 0, out [total, 16, 256], pool, ctr).
#[allow(clippy::too_many_arguments)]
fn iam_fused(gpu: &GpuDevice, dv: &IaDev, d: &ia::IaData, sbt: &[u64], spos: &[usize], m: i32, x: &DeviceBuffer<f32>,
             fq: &DeviceBuffer<f32>, total: usize, ranges: &[(usize, usize)]) -> (i32, Vec<f32>, Vec<u16>, Vec<u32>) {
    let pool = up(gpu, &d.idx);
    let sp: Vec<i32> = spos.iter().map(|&p| p as i32).collect();
    let rmax = ranges.iter().map(|r| r.1).max().unwrap_or(1).clamp(1, Q4M_ROWS_FA_CAP);
    let pmax = spos.iter().max().copied().unwrap_or(0) + Q4M_ROWS_MAX_M - 1;
    let (stride, ns, nc) = q4m_idx_attn_rows_scratch(rmax, pmax + 1);
    let scr = gpu.alloc::<f32>(ns + 64).unwrap();
    let ctr = up(gpu, &vec![0u32; nc]);
    let out = gpu.alloc::<f32>(total.max(1) * ia::NH * ia::HD).unwrap();
    let mut rc = 0;
    for &(r0, rows) in ranges {
        rc = unsafe {
            laiath_q4m_idx_attn_rows(
                x.as_ptr().add(r0 * ia::HIDDEN), dv.iq.as_ptr(), dv.ik.as_ptr(), dv.qn.as_ptr(), dv.kn.as_ptr(),
                pool.as_mut_ptr(), sbt, &sp, m, r0 as i32, rows as i32, ia::NB as i32, ia::PAGE as i32,
                fq.as_ptr().add(r0 * ia::NH * ia::HD), dv.k.as_ptr(), dv.v.as_ptr(), ia::KVS as i32,
                ia::POOL_ROWS as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32, ia::HIDDEN as i32, ia::NROT,
                ia::FREQ, ia::EPS, ia::SCALE, out.as_mut_ptr().add(r0 * ia::NH * ia::HD), scr.as_mut_ptr(),
                stride as i32, ctr.as_mut_ptr())
        };
        if rc != 0 {
            break;
        }
    }
    (rc, dn(&out, total.max(1) * ia::NH * ia::HD), dn(&pool, ia::POOL_ROWS * ia::IDX_ROW), dn(&ctr, nc))
}

/// Inputs of KD-IA-M case `ti` with `total` rows (seeds distinct from the m = 1 tables).
fn iam_inputs(gpu: &GpuDevice, ti: usize, total: usize) -> (DeviceBuffer<f32>, DeviceBuffer<f32>) {
    let (x, fq) = ia::ia_rows(200 + ti, total);
    (up(gpu, &x), up(gpu, &fq))
}

/// Checks the fused ranges `q4m_rows_ranges(N * m, cap)` against the oracle (out of every row bit-exact, whole
/// index pool equal, every row's raw key written, tickets 0, K / V untouched). Returns the FNV of (out, pool).
#[allow(clippy::too_many_arguments)]
fn iam_check(gpu: &GpuDevice, dv: &IaDev, d: &ia::IaData, name: &str, ti: usize, spos: &[usize], m: usize,
             cap: Option<usize>) -> u64 {
    let total = spos.len() * m;
    let (dx, dfq) = iam_inputs(gpu, ti, total);
    let (want, want_pool) = iam_oracle(gpu, dv, d, spos, m, &dx, &dfq, total);
    let sbt: Vec<u64> = dv.bts[..spos.len()].iter().map(ptr).collect();
    let ranges = q4m_rows_ranges(total, cap);
    let (rc, got, pool, ctr) = iam_fused(gpu, dv, d, &sbt, spos, m as i32, &dx, &dfq, total, &ranges);
    assert_eq!(rc, 0, "{name} m={m} ranges={ranges:?}: rc");
    for r in 0..total {
        assert_bits(&format!("{name} m={m} row {r} (session {} pos {}) out", r / m, iam_pos(spos, m, r)),
                    &got[r * ia::NH * ia::HD..(r + 1) * ia::NH * ia::HD], &want[r]);
        assert!(want[r].iter().any(|v| *v != 0.0), "{name}: oracle out all zero");
    }
    let bad = pool.iter().zip(&want_pool).filter(|(a, b)| a != b).count();
    assert_eq!(bad, 0, "{name} m={m} ranges={ranges:?}: {bad} index-pool elements differ from the in-order decode pool");
    for r in 0..total {
        let pr = ia::ia_row(d, r / m, iam_pos(spos, m, r));
        assert!(pool[pr * ia::IDX_ROW..pr * ia::IDX_ROW + 128] != d.idx[pr * ia::IDX_ROW..pr * ia::IDX_ROW + 128],
                "{name}: raw key of row {r} not written");
        if iam_pos(spos, m, r) % 4 == 3 {
            assert!(pool[pr * ia::IDX_ROW + 128..(pr + 1) * ia::IDX_ROW] != d.idx[pr * ia::IDX_ROW + 128..(pr + 1) * ia::IDX_ROW],
                    "{name}: pooled key of row {r} not written");
        }
    }
    assert!(ctr.iter().all(|&c| c == 0), "{name}: tickets not reset");
    assert!(dn(&dv.k, d.k.len()) == d.k && dn(&dv.v, d.v.len()) == d.v, "{name}: K / V pool written");
    let mut h = ia::fnv_bytes(ia::FNV0, &got.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect::<Vec<u8>>());
    h = ia::fnv_bytes(h, &pool.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    println!("[q4m_rows] idx_attn_m {name} spos={spos:?} m={m} ranges={ranges:?}: out + whole index pool bit-exact \
              vs in-order m = 1 decode, tickets 0, K/V untouched (hash {h:016x})");
    h
}

/// U1 (KD-IA-M): N in {1, 2, 4} x m in {1, 2, 3, 5}; range splits inside a session (cap 3); RT-174 50-repeat
/// group-completion row; negative rows (shared block table across sessions, m 6, range past N x m); RT-179
/// select-path coverage at m > 1 incl. a session straddling n_vis 4096 inside one call.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_idx_attn_m() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let dv = ia_dev(&gpu, &d);
    let tables = iam_tables();
    for (ti, (name, spos)) in tables.iter().enumerate() {
        for m in [1usize, 2, 3, 5] {
            iam_check(&gpu, &dv, &d, name, ti, spos, m, None);
        }
    }
    // Ranges of 3 rows: ranges start inside sessions (n4 x m 5 = 20 rows; n2 x m 2 = 4 rows).
    iam_check(&gpu, &dv, &d, "n4-cap3", 2, &tables[2].1, 5, Some(3));
    iam_check(&gpu, &dv, &d, "n2-cap3", 1, &tables[1].1, 2, Some(3));

    // RT-179: select-path coverage over the m > 1 rows (identity / n_vis 0, rank, radix) and the straddle.
    let nv = |p: usize| (p + 1) / 4;
    let mut all = vec![];
    for (_, spos) in &tables {
        for m in [2usize, 3, 5] {
            all.extend((0..spos.len() * m).map(|r| (m, r % m, iam_pos(spos, m, r))));
        }
    }
    assert!(all.iter().any(|&(_, _, p)| nv(p) == 0) && all.iter().any(|&(_, _, p)| nv(p) > 0 && nv(p) <= ia::TOP_G));
    assert!(all.iter().any(|&(_, _, p)| nv(p) > ia::TOP_G && nv(p) <= 4096) && all.iter().any(|&(_, _, p)| nv(p) > 4096));
    assert!(all.iter().any(|&(m, t, p)| p % 4 == 3 && t < m - 1), "a group completed before the session's last row");
    let s1 = tables[0].1[0];
    assert!(nv(s1) <= 4096 && nv(s1 + 4) > 4096, "n1 at m = 5 straddles n_vis 4096 inside one call");

    // RT-174: 4 sessions at sess_pos % 4 == 0, m = 5 (group completed at t = 3 from rows 0..2 of the same call),
    // repeated 50 times, every repeat byte-equal to the in-order decode oracle.
    {
        let spos = [1024usize, 4096, 8192, 20000];
        let (m, total) = (5usize, 20usize);
        assert!(spos.iter().all(|p| p % 4 == 0));
        let (dx, dfq) = iam_inputs(&gpu, 7, total);
        let (want, want_pool) = iam_oracle(&gpu, &dv, &d, &spos, m, &dx, &dfq, total);
        let want_out: Vec<f32> = want.concat();
        let sbt: Vec<u64> = dv.bts[..4].iter().map(ptr).collect();
        for i in 0..50 {
            let (rc, got, pool, ctr) = iam_fused(&gpu, &dv, &d, &sbt, &spos, m as i32, &dx, &dfq, total, &[(0, total)]);
            assert_eq!(rc, 0, "repeat {i}: rc");
            let ob = got.iter().zip(&want_out).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let pb = pool.iter().zip(&want_pool).filter(|(a, b)| a != b).count();
            assert!(ob == 0 && pb == 0 && ctr.iter().all(|&c| c == 0),
                    "RT-174 repeat {i}: {ob} out / {pb} pool elements differ from the in-order decode");
        }
        println!("[q4m_rows] idx_attn_m RT-174 spos={spos:?} m=5: 50 repeats byte-equal to the in-order decode");
    }

    // -4 contract: nothing launched (index pool and tickets unchanged).
    {
        let spos = &tables[2].1;
        let (dx, dfq) = iam_inputs(&gpu, 2, 20);
        let good: Vec<u64> = dv.bts[..4].iter().map(ptr).collect();
        let mut shared = good.clone();
        shared[1] = shared[0];
        for (what, sbt, m, rng) in [
            ("two sessions on one block table", &shared, 2, (0usize, 4usize)),
            ("two sessions on one block table (range)", &shared, 5, (3, 4)),
            ("m 6", &good, 6, (0, 4)),
            ("m 0", &good, 0, (0, 4)),
            ("range past n_sess * m", &good, 2, (6, 3)),
        ] {
            let (rc, _, pool, ctr) = iam_fused(&gpu, &dv, &d, sbt, spos, m, &dx, &dfq, 20, &[rng]);
            assert_eq!(rc, -4, "{what}");
            assert!(pool == d.idx && ctr.iter().all(|&c| c == 0), "{what}: launched");
        }
        // The m rows of ONE session share its table (not a duplicate): accepted.
        let (rc, _, _, _) = iam_fused(&gpu, &dv, &d, &shared, spos, 5, &dx, &dfq, 20, &[(10, 5)]);
        assert_eq!(rc, 0, "rows of one session on its own table");
    }
    println!("*** PASS q4m_rows_idx_attn_m ***");
}

/// U4 (KD-IA-M) launch probe: one fused call of N sessions x m rows (unitrace -d counts q4m_idx_attn_rows*).
fn iam_probe(spos: &[usize], m: usize) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let dv = ia_dev(&gpu, &d);
    let total = spos.len() * m;
    let (dx, dfq) = iam_inputs(&gpu, 99, total);
    let sbt: Vec<u64> = dv.bts[..spos.len()].iter().map(ptr).collect();
    let (rc, out, _, ctr) = iam_fused(&gpu, &dv, &d, &sbt, spos, m as i32, &dx, &dfq, total, &[(0, total)]);
    assert_eq!(rc, 0);
    assert!(out.iter().all(|v| v.is_finite()) && ctr.iter().all(|&c| c == 0));
    println!("IA-M-PROBE n={} m={m} rows={total} one call", spos.len());
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_idx_attn_m_launch_probe_n1m2() { iam_probe(&[4099], 2); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_idx_attn_m_launch_probe_n4m5() { iam_probe(&[0, 515, 20000, 2048], 5); }

/// Device-time sanity (informational, no threshold): wall time per N 4 x m 5 verify step at the given session
/// positions: one 20-row call vs four 5-row calls (one per session) vs 20 m = 1 decode calls.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_idx_attn_m_time() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let dv = ia_dev(&gpu, &d);
    let sbt: Vec<u64> = dv.bts[..4].iter().map(ptr).collect();
    for spos in [vec![1024usize, 1029, 1034, 1039], vec![4097, 8190, 12000, 16000], vec![20000, 20001, 20002, 20003]] {
        let (m, total) = (5usize, 20usize);
        let sp: Vec<i32> = spos.iter().map(|&p| p as i32).collect();
        let (dx, dfq) = iam_inputs(&gpu, 11, total);
        let pool = up(&gpu, &d.idx);
        let (stride, ns, nc) = q4m_idx_attn_rows_scratch(total, spos.iter().max().unwrap() + m);
        let (scr, ctr, out) = (gpu.alloc::<f32>(ns).unwrap(), up(&gpu, &vec![0u32; nc]), gpu.alloc::<f32>(total * ia::NH * ia::HD).unwrap());
        let (dns, dnc) = idx_attn_decode_scratch(ia::NB * ia::PAGE);
        let (dscr, dctr) = (gpu.alloc::<f32>(dns).unwrap(), up(&gpu, &vec![0u32; dnc]));
        let call = |r0: usize, rows: usize| unsafe {
            laiath_q4m_idx_attn_rows(
                dx.as_ptr().add(r0 * ia::HIDDEN), dv.iq.as_ptr(), dv.ik.as_ptr(), dv.qn.as_ptr(), dv.kn.as_ptr(),
                pool.as_mut_ptr(), &sbt, &sp, m as i32, r0 as i32, rows as i32, ia::NB as i32, ia::PAGE as i32,
                dfq.as_ptr().add(r0 * ia::NH * ia::HD), dv.k.as_ptr(), dv.v.as_ptr(), ia::KVS as i32,
                ia::POOL_ROWS as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32, ia::HIDDEN as i32, ia::NROT,
                ia::FREQ, ia::EPS, ia::SCALE, out.as_mut_ptr().add(r0 * ia::NH * ia::HD), scr.as_mut_ptr(),
                stride as i32, ctr.as_mut_ptr())
        };
        let dec = |r: usize| unsafe {
            laiath_qwen4moe_idx_attn_decode(
                dx.as_ptr().add(r * ia::HIDDEN), dv.iq.as_ptr(), dv.ik.as_ptr(), dv.qn.as_ptr(), dv.kn.as_ptr(),
                pool.as_mut_ptr(), dv.bts[r / m].as_ptr(), 0, ia::NB as i32, ia::PAGE as i32,
                dfq.as_ptr().add(r * ia::NH * ia::HD), dv.k.as_ptr(), dv.v.as_ptr(), ia::KVS as i32,
                ia::POOL_ROWS as i32, iam_pos(&spos, m, r) as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32,
                ia::HIDDEN as i32, ia::NROT, ia::FREQ, ia::EPS, ia::SCALE, out.as_mut_ptr(), dscr.as_mut_ptr(),
                dctr.as_mut_ptr())
        };
        let mut us = [0f64; 3];
        for (i, form) in [0usize, 1, 2].into_iter().enumerate() {
            let step = || match form {
                0 => assert_eq!(call(0, 20), 0),
                1 => (0..4).for_each(|s| assert_eq!(call(s * 5, 5), 0)),
                _ => (0..20).for_each(|r| assert_eq!(dec(r), 0)),
            };
            for _ in 0..3 { step(); }
            gpu.sync();
            let t = std::time::Instant::now();
            for _ in 0..20 { step(); }
            gpu.sync();
            us[i] = t.elapsed().as_secs_f64() * 1e6 / 20.0;
        }
        println!("IA-M-TIME spos={spos:?} m=5: one 20-row call {:.1} us | 4 x 5-row calls {:.1} us (ratio {:.2}) | \
                  20 decode calls {:.1} us (ratio {:.2})", us[0], us[1], us[0] / us[1], us[2], us[0] / us[2]);
    }
}

/// Device time of the served N 4 x m 2 batched call (wl07: ~7K-token sessions), whole call and per stage (the
/// test-only stage mask runs one stage alone on the scratch the full call left). Informational, no threshold.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_idx_attn_m2_stage_time() {
    use laiath_kernels::qwen4moe::idx_attn_rows_test_launch_mask;
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let dv = ia_dev(&gpu, &d);
    let sbt: Vec<u64> = dv.bts[..4].iter().map(ptr).collect();
    for (m, spos) in [(2usize, vec![7000usize, 7301, 7602, 7903]), (1, vec![7000, 7301, 7602, 7903])] {
        let total = spos.len() * m;
        let sp: Vec<i32> = spos.iter().map(|&p| p as i32).collect();
        let (dx, dfq) = iam_inputs(&gpu, 13, total);
        let pool = up(&gpu, &d.idx);
        let (stride, ns, nc) = q4m_idx_attn_rows_scratch(total, spos.iter().max().unwrap() + m);
        let (scr, ctr, out) = (gpu.alloc::<f32>(ns).unwrap(), up(&gpu, &vec![0u32; nc]), gpu.alloc::<f32>(total * ia::NH * ia::HD).unwrap());
        let call = || unsafe {
            laiath_q4m_idx_attn_rows(
                dx.as_ptr(), dv.iq.as_ptr(), dv.ik.as_ptr(), dv.qn.as_ptr(), dv.kn.as_ptr(),
                pool.as_mut_ptr(), &sbt, &sp, m as i32, 0, total as i32, ia::NB as i32, ia::PAGE as i32,
                dfq.as_ptr(), dv.k.as_ptr(), dv.v.as_ptr(), ia::KVS as i32,
                ia::POOL_ROWS as i32, ia::TOP_G as i32, ia::NH as i32, ia::NKV as i32, ia::HIDDEN as i32, ia::NROT,
                ia::FREQ, ia::EPS, ia::SCALE, out.as_mut_ptr(), scr.as_mut_ptr(), stride as i32, ctr.as_mut_ptr())
        };
        let mut line = format!("IA-STAGE-TIME n={} m={m} rows={total}", spos.len());
        for (name, mask) in [("all", 15), ("l1", 1), ("l2", 2), ("l3", 4), ("l4", 8)] {
            idx_attn_rows_test_launch_mask(15);
            for _ in 0..3 { assert_eq!(call(), 0); }
            gpu.sync();
            idx_attn_rows_test_launch_mask(mask);
            let t = std::time::Instant::now();
            for _ in 0..20 { assert_eq!(call(), 0); }
            gpu.sync();
            line += &format!(" {name}={:.1}us", t.elapsed().as_secs_f64() * 1e6 / 20.0);
        }
        idx_attn_rows_test_launch_mask(15);
        println!("{line}");
    }
}

/// U5 launch probe: one fused call (unitrace -d counts the kernels named q4m_idx_attn_rows*).
fn ia_probe(pos: &[usize]) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let d = ia::ia_data();
    let dv = ia_dev(&gpu, &d);
    let (x, fq) = ia::ia_rows(99, pos.len());
    let (dx, dfq) = (up(&gpu, &x), up(&gpu, &fq));
    let (rc, out, _, ctr) = ia_fused(&gpu, &dv, &d, pos, &dx, &dfq, ia_ok(0, pos.len()));
    assert_eq!(rc, 0);
    assert!(out.iter().all(|v| v.is_finite()) && ctr.iter().all(|&c| c == 0));
    println!("IA-ROWS-PROBE rows={} pos={pos:?} one call", pos.len());
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_idx_attn_rows_launch_probe_r1() { ia_probe(&[4099]); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_idx_attn_rows_launch_probe_r4() { ia_probe(&[2, 1023, 4099, 20003]); }

/// U2: K/V-only sentinel of laiath_q4m_kv_idx_write_rows (both index pointers null): K / V equal to the non-null
/// call, the whole index pool untouched; each single-null form returns -4 and writes nothing.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_kv_write_sentinel() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xD33_0004);
    let pos = [37usize, 130, 515];
    let c = fa_case(&gpu, &mut rng, &pos, 1);
    let r = pos.len();
    let bts: Vec<DeviceBuffer<i32>> = c.bt.iter().map(|b| up(&gpu, b)).collect();
    let sbt: Vec<u64> = bts.iter().map(ptr).collect();
    let spos: Vec<i32> = pos.iter().map(|&p| p as i32).collect();
    let (dks, dvs, dkr) = (up(&gpu, &c.ksrc), up(&gpu, &c.vsrc), up(&gpu, &c.kraw));
    let run = |idx_null: bool, raw_null: bool| -> (i32, Vec<u16>, Vec<u16>, Vec<u16>) {
        let (dk, dv, didx) = (up(&gpu, &c.k), up(&gpu, &c.v), up(&gpu, &c.idx));
        let ip = if idx_null { std::ptr::null_mut() } else { didx.as_mut_ptr() };
        let kp = if raw_null { std::ptr::null() } else { dkr.as_ptr() };
        let rc = unsafe {
            laiath_q4m_kv_idx_write_rows(dk.as_mut_ptr(), dv.as_mut_ptr(), ip, &sbt, &spos, 1, 0, r as i32,
                NB as i32, PAGE as i32, KVS as i32, KVS as i32, dks.as_ptr(), dvs.as_ptr(), kp)
        };
        (rc, dn(&dk, c.k.len()), dn(&dv, c.v.len()), dn(&didx, c.idx.len()))
    };
    let (rc_full, k_full, v_full, idx_full) = run(false, false);
    assert_eq!(rc_full, 0);
    assert!(k_full != c.k && v_full != c.v && idx_full != c.idx, "non-null call wrote nothing (vacuous)");
    let (rc_kv, k_kv, v_kv, idx_kv) = run(true, true);
    assert_eq!(rc_kv, 0, "null/null (K/V only) rc");
    assert!(k_kv == k_full && v_kv == v_full, "K/V-only bytes differ from the non-null call");
    assert!(idx_kv == c.idx, "K/V-only call wrote the index pool");
    for (what, a, b) in [("idx_pool null only", true, false), ("idx_k_raw null only", false, true)] {
        let (rc, k, v, idx) = run(a, b);
        assert_eq!(rc, -4, "{what}");
        assert!(k == c.k && v == c.v && idx == c.idx, "{what}: wrote");
    }
    println!("*** PASS q4m_rows_kv_write_sentinel ***");
}

// ---------------------------------------------------------------------------------------------------------
// KD-HC: laiath_q4m_hc_mix_rows_q8 (R-row hc mix, Q8_0 SOA, m == 1) vs laiath_qwen4moe_hc_mix_decode_q8 per row
// (bit-exact), the U4 golden hash of the m = 1 symbol and the U5 launch probes. Synthetic data of q4m_hc_common.
// ---------------------------------------------------------------------------------------------------------
#[path = "q4m_hc_common.rs"]
mod q4m_hc_common;
use q4m_hc_common as hcc;

/// U1 / U4 input set of case `ci` at R rows (distinct per case and R).
fn hc_case_in(ci: usize, r: usize) -> hcc::HcIn { hcc::hc_rows_in((ci * 16 + r) as u64, r) }

/// FNV-1a 64 over res, mixed, inj_out of the m = 1 Q8 symbol on every U1 input (6 cases x R = 1..4, then the
/// mixed set under combine+inj), taken on the tree before the KD-HC kernel edit (log
/// /out/12-09-qwen4-35b-a3b-concurrent-decode-s1-quality/kdhc_u4_pre_edit.log).
const HC_Q8_M1_GOLDEN: u64 = 0xf397_d20c_1202_540e;

/// U4: the m = 1 bytes are unchanged by KD-HC (neighbour rule).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_hc_mix_decode_q8_golden_hash() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let w = hcc::hc_weights(&gpu);
    let b = hcc::m1_bufs(&gpu);
    let mut h = hcc::FNV0;
    for (ci, (_, mode, inject)) in hcc::CASES.iter().enumerate() {
        for r in 1..=4 {
            for o in hcc::m1_ref(&w, &b, *mode, *inject, &hc_case_in(ci, r)) {
                assert!(o.mixed.iter().all(|v| v.is_finite()) && o.mixed.iter().any(|v| *v != 0.0));
                h = hcc::fnv_bits(hcc::fnv_bits(hcc::fnv_bits(h, &o.res), &o.mixed), &o.io);
            }
        }
    }
    for o in hcc::m1_ref(&w, &b, hcc::MODE_COMBINE, true, &hcc::hc_mixed_in()) {
        assert!(o.mixed.iter().chain(&o.res).chain(&o.io).all(|v| v.is_finite()), "mixed set: non-finite m = 1 output");
        h = hcc::fnv_bits(hcc::fnv_bits(hcc::fnv_bits(h, &o.res), &o.mixed), &o.io);
    }
    println!("HC-Q8-M1-GOLDEN {h:016x}");
    if HC_Q8_M1_GOLDEN == 0 {
        panic!("print mode: paste HC-Q8-M1-GOLDEN {h:016x} into HC_Q8_M1_GOLDEN");
    }
    if golden_on(&gpu, "HC-Q8-M1-GOLDEN", h, HC_Q8_M1_GOLDEN) {
        assert_eq!(h, HC_Q8_M1_GOLDEN, "m = 1 hc_mix_decode_q8 bytes changed");
    }
    println!("*** PASS qwen4moe_hc_mix_decode_q8_golden_hash ***");
}

/// Asserts row `t` of `all` is untouched: res = the input row, mixed / inj_out / scratch set still the sentinel.
fn hc_untouched(what: &str, all: &(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), x: &hcc::HcIn, stride: usize, t: usize) {
    let o = hcc::row_of(all, t);
    assert!(fbits(&o.res) == fbits(&x.res[t * hcc::WIDE..(t + 1) * hcc::WIDE]), "{what}: res row {t} written");
    assert!(o.mixed.iter().chain(&o.io).all(|v| v.to_bits() == hcc::SENT), "{what}: mixed / inj_out row {t} written");
    assert!(all.3[t * stride..(t + 1) * stride].iter().all(|v| v.to_bits() == hcc::SENT), "{what}: scratch set {t} written");
}

/// U1: per row bit-equal to the m = 1 Q8 symbol, both device paths, every mode x inject at R = 1..4, the mixed
/// set, the offset call, the -4 contract (nothing written) and the interleaved-R sequence (RT-124, 120 s guard).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_hc_mix_vs_decode() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t0 = std::time::Instant::now();
    let fused = hcc::with_guard(600, "hc rows U1 (non-interleaved part)", || {
        let gpu = GpuDevice::init().expect("GPU init");
        let w = hcc::hc_weights(&gpu);
        let m1b = hcc::m1_bufs(&gpu);
        let guard = hcc::hc_rows_in(0x6A2D, 1);
        // (selector, expected path): 1 takes the fused grid where the launcher's residency verdict admits it
        // (hcc::fused_fits), else the two-launch path; 0 (auto) the two-launch path. Every bit check runs either way.
        let fused = hcc::fused_fits(&gpu, &w, "q4m_rows_hc_mix_vs_decode");
        let paths = [(1, if fused { 1 } else { 2 }), (0, 2)];
        for (ci, (name, mode, inject)) in hcc::CASES.iter().enumerate() {
            for r in 1..=4usize {
                let x = hc_case_in(ci, r);
                let want = hcc::m1_ref(&w, &m1b, *mode, *inject, &x);
                let xg = hcc::hc_concat(&x, &guard);
                for (sel, path) in paths {
                    let b = hcc::rows_bufs(&gpu, &xg);
                    q4m_hc_mix_rows_q8_test_path(sel);
                    let rc = hcc::rows_call(&w, &b, *mode, *inject, 0, r as i32, None);
                    assert_eq!(rc, 0, "{name} R={r} sel {sel}: rc");
                    assert_eq!(q4m_hc_mix_rows_q8_test_path(-1), path, "{name} R={r}: path taken");
                    let all = hcc::rows_all(&b);
                    for t in 0..r {
                        hcc::assert_row(&format!("{name} R={r} path {path} row {t}"), &hcc::row_of(&all, t), &want[t]);
                    }
                    hc_untouched(&format!("{name} R={r} path {path}"), &all, &xg, b.stride, r);
                }
            }
            println!("[q4m_rows] hc_mix_rows {name}: R = 1..4 bit-exact vs m = 1 per row, fused and two-launch, guard row untouched");
        }
        // mixed set (near-zero, ~1e4, inj_prev +-40, typical), combine+inj, both paths
        let x = hcc::hc_mixed_in();
        let want = hcc::m1_ref(&w, &m1b, hcc::MODE_COMBINE, true, &x);
        for (sel, path) in paths {
            let b = hcc::rows_bufs(&gpu, &x);
            q4m_hc_mix_rows_q8_test_path(sel);
            assert_eq!(hcc::rows_call(&w, &b, hcc::MODE_COMBINE, true, 0, 4, None), 0);
            assert_eq!(q4m_hc_mix_rows_q8_test_path(-1), path);
            let all = hcc::rows_all(&b);
            for t in 0..4 {
                let o = hcc::row_of(&all, t);
                assert!(o.res.iter().chain(&o.mixed).chain(&o.io).all(|v| v.is_finite()), "mixed set row {t}: non-finite");
                hcc::assert_row(&format!("mixed set path {path} row {t}"), &o, &want[t]);
            }
        }
        println!("[q4m_rows] hc_mix_rows mixed set: bit-exact vs m = 1 per row, both paths");
        // offset call (RT-127): rows [1, 3) of a 4-row set
        let x = hc_case_in(2, 4);
        let want = hcc::m1_ref(&w, &m1b, hcc::MODE_COMBINE, true, &x);
        for (sel, path) in paths {
            let b = hcc::rows_bufs(&gpu, &x);
            q4m_hc_mix_rows_q8_test_path(sel);
            assert_eq!(hcc::rows_call(&w, &b, hcc::MODE_COMBINE, true, 1, 2, None), 0);
            assert_eq!(q4m_hc_mix_rows_q8_test_path(-1), path);
            let all = hcc::rows_all(&b);
            for t in [1usize, 2] {
                hcc::assert_row(&format!("offset call path {path} row {t}"), &hcc::row_of(&all, t), &want[t]);
            }
            for t in [0usize, 3] {
                hc_untouched(&format!("offset call path {path}"), &all, &x, b.stride, t);
            }
        }
        println!("[q4m_rows] hc_mix_rows offset call r0 = 1 rows = 2: rows 1-2 bit-exact, rows 0 and 3 untouched");
        q4m_hc_mix_rows_q8_test_path(0);
        // -4 contract: nothing written
        let x = hc_case_in(2, 4);
        let b = hcc::rows_bufs(&gpu, &x);
        let (stride, _) = q4m_hc_mix_rows_scratch(1);
        let cases: [(&str, i32, Option<i32>, i32); 6] = [
            ("rows 0", 0, None, 0), ("rows cap + 1", Q4M_HC_ROWS_CAP as i32 + 1, None, 0),
            ("short stride", 4, Some(256), 0), ("stride not a multiple of 16", 4, Some(stride as i32 + 1), 0),
            ("w_inject_d null only", 4, None, 1), ("w_inject_q null only", 4, None, 2),
        ];
        for (what, rows, st, null_one) in cases {
            let rc = if null_one == 0 {
                hcc::rows_call(&w, &b, hcc::MODE_COMBINE, true, 0, rows, st)
            } else {
                unsafe {
                    laiath_q4m_hc_mix_rows_q8(
                        hcc::MODE_COMBINE, b.res.as_mut_ptr(), b.bo.as_ptr(), b.ip.as_ptr(), w.gamma.as_ptr(),
                        if null_one == 1 { std::ptr::null() } else { w.wid.as_ptr() },
                        if null_one == 2 { std::ptr::null() } else { w.wiq.as_ptr() },
                        w.wdd.as_ptr(), w.wdq.as_ptr(), w.wud.as_ptr(), w.wuq.as_ptr(), b.scr.as_mut_ptr(),
                        b.stride as i32, b.mixed.as_mut_ptr(), b.io.as_mut_ptr(), rows, hcc::HC as i32,
                        hcc::HIDDEN as i32, hcc::LOW_RANK as i32, hcc::EPS)
                }
            };
            assert_eq!(rc, -4, "{what}");
            let all = hcc::rows_all(&b);
            for t in 0..4 {
                hc_untouched(what, &all, &x, b.stride, t);
            }
        }
        println!("[q4m_rows] hc_mix_rows -4 contract: rows 0 / cap + 1, short and non-16 stride, one-null inject pair; nothing written");
        fused
    });
    println!("[q4m_rows] hc_mix_rows U1 checks in {:.1} s", t0.elapsed().as_secs_f64());
    // interleaved R sequence, both paths, >= 50 passes, 120 s for the whole sequence
    let t1 = std::time::Instant::now();
    let (hf, ht, pf, pt) = hcc::with_guard(120, "hc rows interleaved", || {
        let gpu = GpuDevice::init().expect("GPU init");
        let w = hcc::hc_weights(&gpu);
        let m1b = hcc::m1_bufs(&gpu);
        let (hf, pf) = hcc::interleaved(&gpu, &w, &m1b, 1, 50);
        let (ht, pt) = hcc::interleaved(&gpu, &w, &m1b, 0, 50);
        (hf, ht, pf, pt)
    });
    assert_eq!((pf, pt), (if fused { 1 } else { 2 }, 2), "interleaved paths");
    assert_eq!(hf, ht, "interleaved: fused and two-launch bytes differ");
    println!("[q4m_rows] hc_mix_rows interleaved R {:?} x 50 per path (m = 1 call between pairs), fused + two-launch: \
              every row bit-exact vs m = 1, {:.1} s (hash {hf:016x})", hcc::RSEQ, t1.elapsed().as_secs_f64());
    println!("*** PASS q4m_rows_hc_mix_vs_decode ***");
}

/// U5 launch probe: one rows call (unitrace -d counts the kernels named q4m_hc_mix_rows*); no m = 1 call.
fn hc_probe(r: usize) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let w = hcc::hc_weights(&gpu);
    let x = hc_case_in(2, r);
    let b = hcc::rows_bufs(&gpu, &x);
    q4m_hc_mix_rows_q8_test_path(0);
    assert_eq!(hcc::rows_call(&w, &b, hcc::MODE_COMBINE, true, 0, r as i32, None), 0);
    let all = hcc::rows_all(&b);
    assert!(all.0.iter().chain(&all.1).chain(&all.2).all(|v| v.is_finite()));
    let p = q4m_hc_mix_rows_q8_test_path(-1);
    println!("HC-ROWS-PATH {} rows={r} one call", match p { 1 => "fused", 2 => "two", _ => "none" });
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_hc_mix_rows_launch_probe_r1() { hc_probe(1); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_hc_mix_rows_launch_probe_r4() { hc_probe(4); }

// ---------------------------------------------------------------------------------------------------------
// KD-FA: laiath_qwen4moe_fa_verify_glue null-pool (no K / V write) mode and the row cap 20, per row bit-equal to
// the m = 1 call on that row (U1), and the golden hash of the write-mode contract at m in {1, 2, 5} (U3).
// Synthetic data of q4m_fa_glue_common.
// ---------------------------------------------------------------------------------------------------------
#[path = "q4m_common/q4m_fa_glue_common.rs"]
mod q4m_fa_glue_common;
use q4m_fa_glue_common as fgc;

/// FNV-1a 64 of fgc::golden_hash (write mode, m in {1, 2, 5}, two pos_start each), taken on the tree before
/// the KD-FA kernel edit (log /out/12-09-qwen4-35b-a3b-concurrent-decode-s1-quality/kdfa_u3_pre_edit.log).
const FA_VGLUE_GOLDEN: u64 = 0x16bb_5e83_f3c4_c6a6;

/// U3: the write-mode bytes of the existing callers (non-null pools, m <= 5) are unchanged by KD-FA.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_fa_verify_glue_golden_hash() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let w = fgc::weights(&gpu);
    let h = fgc::golden_hash(&gpu, &w);
    println!("FA-VGLUE-GOLDEN {h:016x}");
    if FA_VGLUE_GOLDEN == 0 {
        panic!("print mode: paste FA-VGLUE-GOLDEN {h:016x} into FA_VGLUE_GOLDEN");
    }
    if golden_on(&gpu, "FA-VGLUE-GOLDEN", h, FA_VGLUE_GOLDEN) {
        assert_eq!(h, FA_VGLUE_GOLDEN, "fa_verify_glue write-mode bytes changed");
    }
    println!("*** PASS qwen4moe_fa_verify_glue_golden_hash ***");
}

fn fa_untouched_tail(what: &str, o: &fgc::FaOut, m: usize) {
    let s = fgc::SENT;
    assert!(o.q[m * fgc::Q_ROW..].iter().chain(&o.gate[m * fgc::Q_ROW..]).chain(&o.k[m * fgc::KVS..])
        .all(|v| v.to_bits() == s), "{what}: rows >= {m} written");
}

/// U1: null-pool mode at R in {1, 4, 8, 12, 20} (4 sessions, 1..5 consecutive positions each, ragged at 12):
/// per row q / gate / roped k bits == the m = 1 write-mode call on that row; pools untouched (canary); rows >= R
/// untouched. Write mode at R = 4 (page crossing) and R = 20: pools == laiath_kv_write_pos_bf16_paged_m of the
/// roped k / v, f32 outputs == the null-pool call. The -2 contract (m 0 / 21, one null pool) writes nothing.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_fa_glue_nowrite() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let w = fgc::weights(&gpu);
    use fgc::PoolArg;
    let canary = vec![fgc::SENT16; fgc::POOL_ROWS * fgc::KVS];
    let cp = fgc::pools(&gpu, &canary, &canary);
    let (ok, ov) = fgc::pool_init(0xFA_4000);
    let oracle_pools = fgc::pools(&gpu, &ok, &ov);
    for (li, lay) in fgc::LAYOUTS.iter().enumerate() {
        let rows = fgc::layout_positions(lay);
        let x = fgc::fa_in(0xFA_1000 + li as u64, &rows);
        let r = x.m;
        let (rc, o) = fgc::call(&gpu, &w, &x, r as i32, None, PoolArg::None, 0);
        assert_eq!(rc, 0, "no-write R={r} rc");
        fa_untouched_tail(&format!("no-write R={r}"), &o, r);
        for t in 0..r {
            let (rc1, o1) = fgc::call(&gpu, &w, &x.row(t), 1, Some(&oracle_pools), PoolArg::Both, 0);
            assert_eq!(rc1, 0, "m = 1 oracle rc");
            assert_bits(&format!("R={r} q row {t} (pos {})", rows[t]), o.q_row(t), o1.q_row(0));
            assert_bits(&format!("R={r} gate row {t}"), o.gate_row(t), o1.gate_row(0));
            assert_bits(&format!("R={r} k row {t}"), o.k_row(t), o1.k_row(0));
        }
        // Non-vacuous: k was roped, rows differ.
        assert!(fbits(o.k_row(0)) != fbits(&x.k[..fgc::KVS]), "R={r}: k not roped");
        if r > 1 {
            assert!(fbits(o.q_row(0)) != fbits(o.q_row(r - 1)), "R={r}: rows gave the same q");
        }
        // The canary pools are never handed to the null-pool call; check them after the whole R anyway.
        assert!(fgc::dn(&cp.k, canary.len()) == canary && fgc::dn(&cp.v, canary.len()) == canary, "canary pools written");
        println!("[q4m_rows] fa_glue no-write R={r} layout {lay:?} bit-exact vs m = 1 per row");
    }
    // Write mode at the new cap and across a page boundary: pools == the documented writer on the same rows.
    for (r, p0) in [(4usize, 62usize), (20, 50)] {
        let rows: Vec<usize> = (0..r).map(|t| p0 + t).collect();
        let x = fgc::fa_in(0xFA_5000 + r as u64, &rows);
        let (k0, v0) = fgc::pool_init(0xFA_6000 + r as u64);
        let pw = fgc::pools(&gpu, &k0, &v0);
        let (rc, ow) = fgc::call(&gpu, &w, &x, r as i32, Some(&pw), PoolArg::Both, p0 as i32);
        assert_eq!(rc, 0, "write R={r} rc");
        let (rc, on) = fgc::call(&gpu, &w, &x, r as i32, None, PoolArg::None, 0);
        assert_eq!(rc, 0);
        assert_bits(&format!("write R={r} q"), &ow.q, &on.q);
        assert_bits(&format!("write R={r} gate"), &ow.gate, &on.gate);
        assert_bits(&format!("write R={r} k"), &ow.k, &on.k);
        let pr = fgc::pools(&gpu, &k0, &v0);
        let (dkr, dvr) = (fgc::up(&gpu, &on.k[..r * fgc::KVS]), fgc::up(&gpu, &x.v));
        unsafe {
            assert_eq!(laiath_kv_write_pos_bf16_paged_m(pr.k.as_mut_ptr(), pr.bt.as_ptr(), 0, fgc::NB as i32,
                fgc::PAGE as i32, p0 as i32, fgc::KVS as i32, r as i32, dkr.as_ptr()), 0);
            assert_eq!(laiath_kv_write_pos_bf16_paged_m(pr.v.as_mut_ptr(), pr.bt.as_ptr(), 0, fgc::NB as i32,
                fgc::PAGE as i32, p0 as i32, fgc::KVS as i32, r as i32, dvr.as_ptr()), 0);
        }
        gpu.sync();
        let n = fgc::POOL_ROWS * fgc::KVS;
        let (kw, vw) = (fgc::dn(&pw.k, n), fgc::dn(&pw.v, n));
        assert!(kw == fgc::dn(&pr.k, n) && vw == fgc::dn(&pr.v, n), "write R={r}: pools differ from kv_write_pos_bf16_paged_m");
        assert!(kw != k0 && vw != v0, "write R={r}: pools unchanged (vacuous)");
        println!("[q4m_rows] fa_glue write R={r} pos {p0}: pools = kv_write_pos_bf16_paged_m, f32 = no-write call");
    }
    // -2 contract: nothing written.
    let x = fgc::fa_in(0xFA_7000, &(0..fgc::RBUF).map(|t| 100 + t).collect::<Vec<_>>());
    let (k0, v0) = fgc::pool_init(0xFA_7001);
    for (what, m, which) in [("m 0", 0, PoolArg::Both), ("m 21 write", 21, PoolArg::Both), ("m 21 no-write", 21, PoolArg::None),
        ("k_pool only", 2, PoolArg::KOnly), ("v_pool only", 2, PoolArg::VOnly)] {
        let p = fgc::pools(&gpu, &k0, &v0);
        let (rc, o) = fgc::call(&gpu, &w, &x, m, Some(&p), which, 100);
        assert_eq!(rc, -2, "{what} rc");
        assert!(o.q.iter().chain(&o.gate).all(|v| v.to_bits() == fgc::SENT), "{what}: q / gate written");
        assert!(fbits(&o.k[..fgc::RBUF * fgc::KVS]) == fbits(&x.k), "{what}: k written");
        let n = fgc::POOL_ROWS * fgc::KVS;
        assert!(fgc::dn(&p.k, n) == k0 && fgc::dn(&p.v, n) == v0, "{what}: pools written");
    }
    println!("*** PASS q4m_rows_fa_glue_nowrite ***");
}

// ---------------------------------------------------------------------------------------------------------
// KD-MV: the batched body's PLE key / value BF16 matvecs over R rows vs R m = 1 decode matvecs
// (`quant_matvec` dtype 30 = laiath_bf16w_matvec_f32io_m(.., 1, ..)). Step 1 measures the existing batched entry
// (`quant_matvec_batched_g(DTYPE_BF16, .., IQ_GEMM_GRAIN)` = laiath_bf16w_gemm_f32io grain 256 at m > 1) and prints
// MV-INVARIANT lines (informational, no assert); step 2 asserts laiath_q4m_bf16w_matvec_rows_f32io bit-equal per row.
// Synthetic seeded bf16 weights of both qwen4moe PLE shapes (HC = 4, hidden = 2048, emb_len = 2048).
// ---------------------------------------------------------------------------------------------------------
const PLE_MV_SITES: [(&str, usize, usize); 2] = [("ple_key", 4 * 2048, 2048), ("ple_value", 2048, 2048)];
/// = utils.rs IQ_GEMM_GRAIN (the grain `ple_rows` passes to quant_matvec_batched_g).
const PLE_MV_GRAIN: i32 = 256;

/// R rows through `laiath_q4m_bf16w_matvec_rows_f32io` in `order` (row i of the call = input row order[i]);
/// returns the outputs back in input-row order, and checks the sentinel row past R.
fn ple_mv_rows_call(gpu: &GpuDevice, dw: &DeviceBuffer<u16>, x: &[f32], order: &[usize], n: usize, k: usize) -> Vec<f32> {
    let r = order.len();
    let xin: Vec<f32> = order.iter().flat_map(|&i| x[i * k..(i + 1) * k].to_vec()).collect();
    let dx = up(gpu, &xin);
    let sent = f32::from_bits(0x7FC0_0D1E);
    let dy = up(gpu, &vec![sent; (r + 1) * n]);
    let rc = unsafe { laiath_q4m_bf16w_matvec_rows_f32io(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), r as i32, n as i32, k as i32) };
    assert_eq!(rc, 0, "bf16w rows rc (R={r})");
    let y = dn(&dy, (r + 1) * n);
    assert!(y[r * n..].iter().all(|v| v.to_bits() == sent.to_bits()), "bf16w rows R={r}: wrote past R rows");
    let mut out = vec![0f32; r * n];
    for (i, &src) in order.iter().enumerate() {
        out[src * n..(src + 1) * n].copy_from_slice(&y[i * n..(i + 1) * n]);
    }
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_ple_mv_vs_decode() {
    use laiath_kernels::bf16w::{laiath_bf16w_gemm_f32io, laiath_bf16w_matvec_f32io_m};
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xD_4D00);
    const RMAX: usize = 20;
    for &(site, n, k) in &PLE_MV_SITES {
        let dw = up(&gpu, &rng.bf16(n * k, 0.05));
        let x = rng.vec(RMAX * k, 1.0);
        // Oracle: one m = 1 decode matvec per row.
        let dx = up(&gpu, &x);
        let dy1 = gpu.alloc::<f32>(RMAX * n).unwrap();
        for t in 0..RMAX {
            let rc = unsafe {
                laiath_bf16w_matvec_f32io_m(dw.as_ptr(), dx.as_ptr().add(t * k), dy1.as_mut_ptr().add(t * n), 1, n as i32, k as i32)
            };
            assert_eq!(rc, 0, "m = 1 oracle rc");
        }
        let oracle = dn(&dy1, RMAX * n);
        assert!(oracle.iter().all(|v| v.is_finite()), "{site}: oracle non-finite");
        assert!(fbits(&oracle[..n]) != fbits(&oracle[n..2 * n]), "{site}: rows 0 and 1 equal (vacuous)");
        // Step 1: the existing batched entry (measurement only).
        for &r in &[2usize, 4, 5, 12, 20] {
            let dyb = gpu.alloc::<f32>(r * n).unwrap();
            let rc = unsafe { laiath_bf16w_gemm_f32io(dw.as_ptr(), dx.as_ptr(), dyb.as_mut_ptr(), r as i32, n as i32, k as i32, PLE_MV_GRAIN) };
            assert_eq!(rc, 0, "bf16w_gemm_f32io rc");
            let yb = dn(&dyb, r * n);
            let bad = yb.iter().zip(&oracle[..r * n]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let dmax = yb.iter().zip(&oracle[..r * n]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("MV-INVARIANT site={site} r={r} equal={} (entry=quant_matvec_batched_g grain={PLE_MV_GRAIN}, {bad} of {} differ, max |d| {dmax:e})",
                     (bad == 0) as i32, r * n);
        }
        // Step 2: the R-row entry, bit-equal per row, forward and rotated row order, run twice (R2R).
        for &r in &[1usize, 2, 3, 4, 5, 8, 12, 20] {
            let fwd: Vec<usize> = (0..r).collect();
            let rot: Vec<usize> = (0..r).map(|i| (i + 1) % r).collect();
            let a = ple_mv_rows_call(&gpu, &dw, &x, &fwd, n, k);
            assert_bits(&format!("{site} R={r} rows vs m = 1"), &a, &oracle[..r * n]);
            let b = ple_mv_rows_call(&gpu, &dw, &x, &rot, n, k);
            assert_bits(&format!("{site} R={r} rotated vs m = 1"), &b, &oracle[..r * n]);
            let c = ple_mv_rows_call(&gpu, &dw, &x, &fwd, n, k);
            assert_eq!(fnv(&fbits(&a)), fnv(&fbits(&c)), "{site} R={r}: R2R");
            println!("MV-ROWS site={site} r={r} equal=1 (laiath_q4m_bf16w_matvec_rows_f32io, fwd + rot + r2r) R2R-HASH {:016x}", fnv(&fbits(&a)));
        }
    }
    // -4 contract: nothing written.
    let b = up(&gpu, &vec![1.0f32; 4096]);
    let p = b.as_ptr() as *const u16;
    for (what, r, n, k) in [("rows 0", 0, 4, 64), ("nrows 0", 1, 0, 64), ("ncols 96", 1, 4, 96), ("ncols 0", 1, 4, 0)] {
        let rc = unsafe { laiath_q4m_bf16w_matvec_rows_f32io(p, b.as_ptr(), b.as_mut_ptr(), r, n, k) };
        assert_eq!(rc, -4, "{what}");
    }
    let rc = unsafe { laiath_q4m_bf16w_matvec_rows_f32io(std::ptr::null(), b.as_ptr(), b.as_mut_ptr(), 1, 4, 64) };
    assert_eq!(rc, -4, "null weight");
    assert!(dn(&b, 4096).iter().all(|v| *v == 1.0), "-4 call wrote");
    println!("*** PASS q4m_rows_ple_mv_vs_decode ***");
}

// ---------------------------------------------------------------------------------------------------------
// KD-MOE (wp/KD-MOE.md): the PR 297 MoE rows symbols (Q4_K / Q5_K / IQ4_XS layers) and the block-40 MTP MoE at
// m up to the row cap 20 (row-group grid). Synthetic seeded weights of the served shape (q4m_moe_common).
//   U1 q4m_rows_moe_cap20: per row, every scratch field and out bit-equal to the m = 1 entry, m in {2, 5, 6, 12,
//      20} x {full, partial, no expert overlap, random rows}; rows >= m untouched; m = 21 -> -4, nothing written;
//      exception (verify contract): the dGPU union-major path of kq / q5k / iq4 at 2 <= m <= 8 (moe_relaxed) is
//      checked by tolerance vs the m = 1 entry (same top-8 set, fields within MOE_REL_TOL), row-position
//      invariance (every row bitwise equal at every position of the call and with replaced neighbours) and R2R;
//      RT-173 m = 20 with 4 row groups of disjoint expert sets, 50 repeats byte-equal; RT-172 tickets back to 0 and
//      the guard word after the Q4M_MOE_CTR_WORDS ticket array unchanged.
//   U3 q4m_moe_rows_golden_hash: m in {2, 5} hashes of every family = the pre-KD-MOE constants.
//   U4 q4m_moe_rows_launch_probe_m2 / _m20: one call per family (unitrace -d counts 3 launches per family).
// ---------------------------------------------------------------------------------------------------------
#[path = "q4m_common/q4m_moe_common.rs"]
mod q4m_moe_common;
use q4m_moe_common as mc;

/// Hashes of rows 0..m of every field (q4m_moe_common::hash_rows) of the Part then Rand case, chained, captured on
/// the tree before KD-MOE (log: .laiath/tasks/12-09-qwen4-35b-a3b-concurrent-decode-s1-quality/scratch/kd-moe/u3_preedit.log).
const MOE_GOLDEN: [(&str, usize, u64); 8] = [
    ("kq", 2, 0x19b8_9ec0_8659_4c4f), ("kq", 5, 0x27a4_0e2a_1987_a12b),
    ("q5k", 2, 0x301d_7c29_a8ad_b024), ("q5k", 5, 0x3eed_fce8_8ad2_731e),
    ("iq4", 2, 0xa7be_92d0_a822_4a04), ("iq4", 5, 0x06ea_07b2_4093_2829),
    ("mtp", 2, 0x4ef1_7e91_242d_e0cc), ("mtp", 5, 0xe50a_f882_d632_fd3d),
];

fn moe_golden_of(gpu: &GpuDevice, w: &mc::MoeW, s: &mc::Scr, m: usize) -> u64 {
    let mut h = 0u64;
    for (ci, case) in [mc::Case::Part, mc::Case::Rand].into_iter().enumerate() {
        let x = up(gpu, &mc::inputs(w, case, m, 0x601D + (m * 10 + ci) as u64));
        s.poison();
        assert_eq!(mc::call(w, s, x.as_ptr(), m), 0, "{} m {m} golden rc", w.fam.name());
        gpu.sync();
        h = h.rotate_left(17) ^ mc::hash_rows(&s.fields(w.fam), m);
    }
    h
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_moe_rows_golden_hash() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut bad = Vec::new();
    for fam in mc::Fam::ALL {
        let w = mc::MoeW::new(&gpu, fam, 0x4D0E_601D);
        let s = mc::Scr::new(&gpu, mc::ROWS);
        for m in [2usize, 5] {
            let h = moe_golden_of(&gpu, &w, &s, m);
            let want = MOE_GOLDEN.iter().find(|g| g.0 == fam.name() && g.1 == m).unwrap().2;
            println!("MOE-GOLDEN fam={} m={m} hash={h:#018x} want={want:#018x} {}", fam.name(),
                     if h == want { "EQUAL" } else { "DIFF" });
            if golden_on(&gpu, &format!("MOE-GOLDEN fam={} m={m}", fam.name()), h, want) && h != want {
                bad.push(format!("{} m={m}", fam.name()));
            }
        }
    }
    assert!(bad.is_empty(), "m <= 5 bytes changed: {bad:?}");
    println!("*** PASS q4m_moe_rows_golden_hash ***");
}

/// Verify contract instead of bit-equal-to-m = 1: the dGPU kernels' union-major path of the kq / q5k / iq4 rows
/// symbols for 2 <= m <= 8 (on unless the family's `LAIATH_Q4M_MOE_{,Q5K_,IQ4_}ROWS_FMA=0`). Same rule as the
/// `relaxed` helper of gpu_qwen4moe_moe_{kq,q5k,iq4}_rows_test.rs. The MTP MoE symbol keeps the bit-equal contract.
fn moe_relaxed(fam: mc::Fam, m: usize) -> bool {
    let env = match fam {
        mc::Fam::Kq => "LAIATH_Q4M_MOE_ROWS_FMA",
        mc::Fam::Q5k => "LAIATH_Q4M_MOE_Q5K_ROWS_FMA",
        mc::Fam::Iq4 => "LAIATH_Q4M_MOE_IQ4_ROWS_FMA",
        mc::Fam::Mtp => return false,
    };
    !laiath_kernels::gpu::q4m_igpu_batch_kernels()
        && (2..=8).contains(&m)
        && std::env::var(env).map(|v| !v.starts_with('0')).unwrap_or(true)
}

/// Relative tolerance of the verify contract (as the kernel tests: max |diff| <= MOE_REL_TOL x the row's largest
/// magnitude of the field).
const MOE_REL_TOL: f32 = 1e-5;

/// Verify-contract comparison of one row: `want` = the m = 1 entry's fields, `got` = row r of the rows call (bits).
/// Same top-8 set; every float field within tolerance (NaN positions equal). q5k `xs` is launch-1 scratch of the
/// bit-equal path that the union-major path does not write (never read back by the engine): skipped.
fn moe_row_tol(fam: mc::Fam, name: &str, a: &[u32], b: &[u32]) -> Option<String> {
    if fam == mc::Fam::Q5k && name == "xs" { return None; }
    if name == "idx" {
        let (mut x, mut y) = (a.to_vec(), b.to_vec());
        x.sort_unstable();
        y.sort_unstable();
        return if x == y { None } else { Some(format!("idx sets differ: m=1 {a:?} rows {b:?}")) };
    }
    if let Some(i) = b.iter().position(|&v| v == mc::SENT) { return Some(format!("{name}: element {i} never written")); }
    let fa: Vec<f32> = a.iter().map(|&v| f32::from_bits(v)).collect();
    let fb: Vec<f32> = b.iter().map(|&v| f32::from_bits(v)).collect();
    let scale = fa.iter().filter(|v| v.is_finite()).fold(0.0f32, |m, v| m.max(v.abs()));
    let mut worst = 0.0f32;
    for (i, (p, q)) in fa.iter().zip(&fb).enumerate() {
        if p.is_nan() != q.is_nan() { return Some(format!("{name}: NaN mismatch at {i}")); }
        if !p.is_nan() { worst = worst.max((p - q).abs()); }
    }
    if worst > MOE_REL_TOL * scale + 1e-30 { Some(format!("{name}: max |diff| {worst:e} > {MOE_REL_TOL:e} x {scale:e}")) } else { None }
}

/// Experts of row r (sorted) from an idx field of a rows call.
fn moe_row_set(idx: &[u32], r: usize) -> Vec<u32> {
    let mut v = idx[r * mc::K..(r + 1) * mc::K].to_vec();
    v.sort_unstable();
    v
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_moe_cap20() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    assert!(MOE_Q4K_DECODE_ROWS_M_MAX >= 20, "row cap (80 since the MTP batch merge)");
    assert!(laiath_kernels::qwen4moe_mtp_moe::MTP_MOE_M_MAX >= 20, "MTP MoE row cap");
    for fam in mc::Fam::ALL {
        let fname = fam.name();
        let w = mc::MoeW::new(&gpu, fam, 0x4D0E_0001);
        let s1 = mc::Scr::new(&gpu, 1);
        let sm = mc::Scr::new(&gpu, mc::ROWS);
        let check_ctr = |what: &str| {
            let c = sm.ctr();
            assert!(c[..Q4M_MOE_CTR_WORDS].iter().all(|&v| v == 0), "{fname} {what}: tickets not reset {:?}", &c[..mc::ROWS]);
            assert_eq!(c[Q4M_MOE_CTR_WORDS], mc::CTR_GUARD, "{fname} {what}: guard word after the ticket array written");
        };
        // Per row bit-equal to the m = 1 entry (verify contract for moe_relaxed: tolerance); rows >= m untouched.
        let run_check = |m: usize, case: mc::Case, seed: u64| -> (Vec<(&'static str, usize, Vec<u32>)>, usize) {
            let xh = mc::inputs(&w, case, m, seed);
            let x = up(&gpu, &xh);
            sm.poison();
            assert_eq!(mc::call(&w, &sm, x.as_ptr(), m), 0, "{fname} m {m} {case:?}: rows rc");
            gpu.sync();
            let got = sm.fields(fam);
            let idx = got.iter().find(|f| f.0 == "idx").unwrap().2.clone();
            let relaxed = moe_relaxed(fam, m);
            let mut union = std::collections::BTreeSet::new();
            for r in 0..m {
                s1.poison();
                assert_eq!(mc::call(&w, &s1, unsafe { x.as_ptr().add(r * mc::H) }, 0), 0, "{fname} m = 1 rc");
                gpu.sync();
                let want = s1.fields(fam);
                for ((name, wd, a), (_, _, b)) in want.iter().zip(got.iter()) {
                    let gr = &b[r * wd..(r + 1) * wd];
                    if relaxed {
                        if let Some(d) = moe_row_tol(fam, name, &a[..*wd], gr) {
                            panic!("{fname} m {m} {case:?} row {r} (verify contract vs m = 1): {d}");
                        }
                        continue;
                    }
                    if let Some(i) = a[..*wd].iter().zip(gr).position(|(p, q)| p != q) {
                        let n = a[..*wd].iter().zip(gr).filter(|(p, q)| p != q).count();
                        panic!("{fname} m {m} {case:?} row {r} field {name}: {n} of {wd} differ from m = 1, first at {i} (m=1 {:#x} rows {:#x})",
                               a[i], gr[i]);
                    }
                }
                for e in moe_row_set(&idx, r) { union.insert(e); }
                if let Some(ss) = mc::sets(case, m) {
                    let mut want_set: Vec<u32> = ss[r].iter().map(|&e| e as u32).collect();
                    want_set.sort_unstable();
                    assert_eq!(moe_row_set(&idx, r), want_set, "{fname} m {m} {case:?} row {r}: top-8 is not the chosen expert set");
                }
            }
            for (name, wd, b) in &got {
                let sent = if *name == "idx" { u32::MAX } else { mc::SENT };
                assert!(b[m * wd..].iter().all(|&v| v == sent), "{fname} m {m} {case:?}: field {name} written at a row >= m");
            }
            check_ctr("after rows call");
            if relaxed {
                // Row-position invariance: rotation k puts input row r at position (r + k) % m (every row visits every
                // position); one more call keeps row 0 at position m - 1 with every other row replaced. Each row's
                // fields bitwise equal to the first call's. Then R2R: the first input again, all rows bitwise.
                let row_bits = |f: &[(&'static str, usize, Vec<u32>)], r: usize| -> Vec<u32> {
                    f.iter().flat_map(|(_, wd, b)| b[r * wd..(r + 1) * wd].iter().copied()).collect()
                };
                let mut calls: Vec<(Vec<f32>, Vec<(usize, usize)>)> = Vec::new(); // (input, [(src row, position)])
                for k in 1..m {
                    let mut v = vec![0.0f32; m * mc::H];
                    for r in 0..m {
                        let q = (r + k) % m;
                        v[q * mc::H..(q + 1) * mc::H].copy_from_slice(&xh[r * mc::H..(r + 1) * mc::H]);
                    }
                    calls.push((v, (0..m).map(|r| (r, (r + k) % m)).collect()));
                }
                let mut v = mc::inputs(&w, mc::Case::Rand, m, seed ^ 0x5157);
                v[(m - 1) * mc::H..m * mc::H].copy_from_slice(&xh[..mc::H]);
                calls.push((v, vec![(0, m - 1)]));
                calls.push((xh.clone(), (0..m).map(|r| (r, r)).collect()));
                for (ci, (v, map)) in calls.iter().enumerate() {
                    let xv = up(&gpu, v);
                    sm.poison();
                    assert_eq!(mc::call(&w, &sm, xv.as_ptr(), m), 0, "{fname} m {m} {case:?}: position call rc");
                    gpu.sync();
                    let g2 = sm.fields(fam);
                    for &(r, q) in map {
                        assert!(row_bits(&g2, q) == row_bits(&got, r),
                                "{fname} m {m} {case:?} call {ci}: row {r} at position {q} differs bitwise from position {r}");
                    }
                    check_ctr("after a position call");
                }
                println!("MOE-CAP20-POS fam={fname} m={m} case={case:?} {} position / neighbour / R2R calls bitwise", calls.len());
            }
            (got, union.len())
        };
        for &m in &mc::U1_MS {
            for (ci, &case) in mc::Case::U1.iter().enumerate() {
                let (_, union) = run_check(m, case, (m * 10 + ci) as u64 + 0x4D0E);
                println!("MOE-CAP20 fam={fname} m={m} case={case:?} union={union} of {} rows {}", m * mc::K,
                         if moe_relaxed(fam, m) { "within tolerance of m = 1 (verify contract)" } else { "bit-equal to m = 1" });
            }
        }
        // RT-173: m = 20, four row groups whose expert sets are disjoint across groups; 50 repeats byte-equal.
        {
            let (got, union) = run_check(20, mc::Case::Groups, 0x4D0E_0173);
            let idx = &got.iter().find(|f| f.0 == "idx").unwrap().2;
            for r in 0..20 {
                assert!(moe_row_set(idx, r).iter().all(|&e| e as usize / 64 == r / 5), "{fname} groups row {r}: expert outside its group range");
            }
            let h0 = mc::hash_rows(&got, 20);
            let x = up(&gpu, &mc::inputs(&w, mc::Case::Groups, 20, 0x4D0E_0173));
            for rep in 0..50 {
                sm.poison();
                assert_eq!(mc::call(&w, &sm, x.as_ptr(), 20), 0);
                gpu.sync();
                assert_eq!(mc::hash_rows(&sm.fields(fam), 20), h0, "{fname} groups repeat {rep} differs");
            }
            check_ctr("after 50 repeats");
            println!("MOE-CAP20 fam={fname} m=20 case=Groups union={union} 4 disjoint groups, 50 repeats byte-equal R2R-HASH {h0:016x}");
        }
        // -4 contract: m above the cap: nothing written. After the merge of feat/qwen4-mtp-batch every family's
        // rows symbol takes m 1..=80 (the R-row union path), so the refused m is 81.
        let cap = if fam == mc::Fam::Mtp {
            laiath_kernels::qwen4moe_mtp_moe::MTP_MOE_M_MAX
        } else {
            MOE_Q4K_DECODE_ROWS_M_MAX
        };
        let x = up(&gpu, &vec![0.5f32; (cap + 1) * mc::H]);
        let mut refused: Vec<usize> = vec![cap + 1];
        // d-b70-igpu-dgpu-split: main's kernels (`*_dgpu`, every device but PTL) keep main's contract: m 21, 64 and,
        // for the three decode-rows symbols, m = 1 are refused.
        if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
            refused.extend([21usize, 64]);
            if fam != mc::Fam::Mtp { refused.push(1); }
        }
        for &m in &refused {
            sm.poison();
            let rc = mc::call(&w, &sm, x.as_ptr(), m);
            gpu.sync();
            assert_eq!(rc, -4, "{fname} m {m} must be refused");
            for (name, _, b) in sm.fields(fam) {
                let sent = if name == "idx" { u32::MAX } else { mc::SENT };
                assert!(b.iter().all(|&v| v == sent), "{fname} refused m {m} wrote {name}");
            }
            check_ctr("after a refused call");
        }
        println!("MOE-CAP20 fam={fname} -4 contract (m {refused:?}) nothing written, tickets 0, guard intact");
    }
    println!("*** PASS q4m_rows_moe_cap20 ***");
}

/// U4 launch probe: one rows call per family at `m` (unitrace -d: 3 launches per family whatever m).
fn moe_probe(m: usize) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    for fam in mc::Fam::ALL {
        let w = mc::MoeW::new(&gpu, fam, 0x4D0E_0004);
        let s = mc::Scr::new(&gpu, mc::ROWS);
        let x = up(&gpu, &mc::inputs(&w, mc::Case::Rand, m, 4));
        gpu.sync();
        assert_eq!(mc::call(&w, &s, x.as_ptr(), m), 0);
        gpu.sync();
        assert!(dn(&s.out, m * mc::H).iter().all(|v| v.is_finite()), "{} probe out not finite", fam.name());
        println!("MOE-ROWS-PROBE fam={} ns={} m={m} one call", fam.name(), fam.kernel_ns());
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_moe_rows_launch_probe_m2() { moe_probe(2); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_moe_rows_launch_probe_m20() { moe_probe(20); }

// ---------------------------------------------------------------------------------------------------------
// KD-GDNIN (wp/KD-GDNIN.md): row cap 20 of the GDN in-proj rows, the LM head rows, the block-40 Q5_K m-row matvec
// and the batched hc rows (row-group grid; m <= old cap keeps its kernels). Synthetic seeded data of the served
// shapes (q4m_cap20_common).
//   U3 q4m_cap20_misc_golden_hash: m in {2, 5} hashes of every kernel = the pre-KD-GDNIN constants.
// ---------------------------------------------------------------------------------------------------------
#[path = "q4m_common/q4m_cap20_common.rs"]
mod q4m_cap20_common;
use q4m_cap20_common as cc;

/// U3 hashes (q4m_cap20_common::golden_of) captured on the tree before KD-GDNIN (log:
/// .laiath/tasks/12-09-qwen4-35b-a3b-concurrent-decode-s1-quality/scratch/kd-gdnin/u3_preedit.log).
const CAP20_GOLDEN: [(&str, usize, u64); 8] = [
    ("inproj", 2, 0x58b0_c663_ed96_6688), ("inproj", 5, 0xe8d6_de52_b719_3aed),
    ("lm_head", 2, 0xe990_435f_9766_b91e), ("lm_head", 5, 0x0053_bf99_eb18_28dd),
    ("q5k", 2, 0x7833_8946_c24b_c490), ("q5k", 5, 0x7ca6_80ea_3258_9308),
    ("hc", 2, 0xc247_b074_95b2_3247), ("hc", 5, 0x79df_ed4d_8589_5028),
];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_cap20_misc_golden_hash() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mut bad = Vec::new();
    for k in cc::Kern::ALL {
        let mut f = cc::Fix::new(&gpu, k, 0x601D);
        for m in [2usize, 5] {
            let h = cc::golden_of(&gpu, &mut f, m);
            let want = CAP20_GOLDEN.iter().find(|g| g.0 == k.name() && g.1 == m).unwrap().2;
            println!("CAP20-GOLDEN kern={} m={m} hash={h:#018x} want={want:#018x} {}", k.name(),
                     if h == want { "EQUAL" } else { "DIFF" });
            if golden_on(&gpu, &format!("CAP20-GOLDEN kern={} m={m}", k.name()), h, want) && h != want {
                bad.push(format!("{} m={m}", k.name()));
            }
        }
    }
    assert!(bad.is_empty(), "old-cap bytes changed: {bad:?}");
    println!("*** PASS q4m_cap20_misc_golden_hash ***");
}

/// U1: per kernel, per row every output bit-equal to the m = 1 reference at the U1 row counts (cc::Kern::u1_ms;
/// hc on both device paths; lm head with and without logits), rows >= m untouched, m = 21 -> -4 with nothing
/// written, and the m = 20 call repeated 10x byte-equal.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_cap20_misc() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    assert!(GDN_INPROJ_ROWS_M_MAX >= 20, "in-proj row cap");
    assert!(laiath_kernels::qwen4moe_lm_head::LM_HEAD_ROWS_M_MAX >= 20, "LM head row cap");
    assert!(laiath_kernels::qwen4moe_mtp_rows::Q5K_MROW_M_MAX >= 20, "q5k m-row cap");
    assert_eq!(Q4M_HC_ROWS_CAP, 20, "hc rows cap");
    assert_eq!(GDN_ROWS_M_MAX, 5, "the core rows cap is not KD-GDNIN's");
    // selector 1 takes the fused grid only where the launcher's residency verdict admits it (hcc::fused_fits)
    let fused = hcc::fused_fits(&gpu, &hcc::hc_weights(&gpu), "q4m_rows_cap20_misc");
    for k in cc::Kern::ALL {
        let kn = k.name();
        let mut f = cc::Fix::new(&gpu, k, 0xCA20);
        let paths: &[i32] = if k == cc::Kern::Hc { &[0, 1] } else { &[0] };
        for &path in paths {
            if k == cc::Kern::Hc { q4m_hc_mix_rows_q8_test_path(path); }
            for m in k.u1_ms() {
                f.set_inputs(0xCA20 + m as u64 * 3 + path as u64);
                f.poison();
                gpu.sync();
                let blank = f.fields();
                assert_eq!(f.run(m, true), 0, "{kn} m {m}: rows rc");
                gpu.sync();
                if k == cc::Kern::Hc {
                    assert_eq!(q4m_hc_mix_rows_q8_test_path(-1), if path == 1 && fused { 1 } else { 2 }, "hc m {m}: path taken");
                }
                let got = f.fields();
                for r in 0..m {
                    let want = f.ref_row(&gpu, r);
                    for ((name, wd, a), (_, _, b)) in want.iter().zip(got.iter()) {
                        let gr = &b[r * wd..(r + 1) * wd];
                        if let Some(i) = a.iter().zip(gr).position(|(p, q)| p != q) {
                            let n = a.iter().zip(gr).filter(|(p, q)| p != q).count();
                            panic!("{kn} path {path} m {m} row {r} field {name}: {n} of {wd} differ from m = 1, first at {i} \
                                    (m=1 {:#x} rows {:#x})", a[i], gr[i]);
                        }
                    }
                }
                for ((name, wd, a), (_, _, b)) in got.iter().zip(blank.iter()) {
                    assert!(a[m * wd..] == b[m * wd..], "{kn} path {path} m {m}: field {name} written at a row >= m");
                }
                if k == cc::Kern::LmHead {
                    // logits optional: a null logits pointer gives the same argmax and writes no logits row
                    f.poison();
                    gpu.sync();
                    assert_eq!(f.run(m, false), 0, "lm_head m {m} no-logits rc");
                    gpu.sync();
                    let nl = f.fields();
                    assert!(nl[1].2[..m] == got[1].2[..m], "lm_head m {m}: argmax without logits differs");
                    assert!(nl[0].2 == blank[0].2, "lm_head m {m}: a null-logits call wrote logits");
                    let ties = (0..m).filter(|r| r % 4 == 0).count();
                    assert!((0..m).step_by(4).all(|r| got[1].2[r] == 7), "lm_head m {m}: tie rows not at index 7");
                    println!("CAP20-MISC kern=lm_head m={m} argmax tie rows={ties} at 7, null logits ok");
                }
                println!("CAP20-MISC kern={kn} path={path} m={m} rows bit-equal to m = 1, rows >= m untouched");
            }
            // m = 20, 10 repeats byte-equal
            let h0 = f.hash_at(&gpu, 20, 0xCA20_0020);
            for rep in 0..10 {
                assert_eq!(f.hash_at(&gpu, 20, 0xCA20_0020), h0, "{kn} path {path} m 20 repeat {rep} differs");
            }
            println!("CAP20-MISC kern={kn} path={path} m=20 10 repeats byte-equal R2R-HASH {h0:016x}");
        }
        if k == cc::Kern::Hc { q4m_hc_mix_rows_q8_test_path(0); }
        // -4 contract: m above the cap: nothing written. After the merge of feat/qwen4-mtp-batch the in-proj, lm head
        // and q5k rows symbols take up to BATCH_ROWS_MAX rows (in-proj also m = 1), so the refused m is cap + 1.
        let mut refused = vec![k.cap() + 1];
        // d-b70-igpu-dgpu-split: main's kernels (`*_dgpu`, every device but PTL) keep main's contract (m 21, 64;
        // in-proj also m = 1).
        if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
            refused.extend([21usize, 64]);
            if k == cc::Kern::Inproj { refused.push(1); }
        }
        for &m in &refused {
            f.poison();
            gpu.sync();
            let blank = f.fields();
            let rc = f.run(m, true);
            gpu.sync();
            assert_eq!(rc, -4, "{kn} m {m} must be refused");
            assert!(f.fields() == blank, "{kn} refused m {m} wrote an output");
        }
        println!("CAP20-MISC kern={kn} -4 contract (m {refused:?}) nothing written");
    }
    println!("*** PASS q4m_rows_cap20_misc ***");
}

/// U4 launch probe: one run per kernel at `m` (unitrace -d: Calls per kernel name equal at m = 2 and m = 20).
fn cap20_probe(m: usize) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    q4m_hc_mix_rows_q8_test_path(0);
    for k in cc::Kern::ALL {
        let mut f = cc::Fix::new(&gpu, k, 0xCA20_0004);
        f.set_inputs(4);
        f.poison();
        gpu.sync();
        assert_eq!(f.run(m, true), 0, "{} probe rc", k.name());
        gpu.sync();
        let (ns, n) = k.kernel_ns();
        println!("CAP20-PROBE kern={} ns={ns} m={m} launches_expected={n}", k.name());
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_cap20_misc_launch_probe_m2() { cap20_probe(2); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_cap20_misc_launch_probe_m20() { cap20_probe(20); }

/// Device-time sanity of the row-group grid (informational, no threshold): wall time per run at m = 5 and m = 20
/// (one run at m = 20 vs four runs at m = 5 = the host-tile-5 alternative).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_cap20_misc_time() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    q4m_hc_mix_rows_q8_test_path(0);
    for k in cc::Kern::ALL {
        let mut f = cc::Fix::new(&gpu, k, 0xCA20_0007);
        f.set_inputs(7);
        let mut us = [0f64; 2];
        for (i, m) in [5usize, 20].into_iter().enumerate() {
            for _ in 0..3 { assert_eq!(f.run(m, false), 0); }
            gpu.sync();
            let t = std::time::Instant::now();
            for _ in 0..20 { f.run(m, false); }
            gpu.sync();
            us[i] = t.elapsed().as_secs_f64() * 1e6 / 20.0;
        }
        println!("CAP20-TIME kern={} m=5 {:.1} us  m=20 {:.1} us  (4 x m=5 = {:.1} us, ratio {:.2})", k.name(), us[0], us[1],
                 4.0 * us[0], us[1] / (4.0 * us[0]));
        // The served batched widths (N=1 MTP m 2, N=3 / N=4 MTP m 6 / 8).
        for m in [2usize, 6, 8] {
            for _ in 0..3 { assert_eq!(f.run(m, false), 0); }
            gpu.sync();
            let t = std::time::Instant::now();
            for _ in 0..20 { f.run(m, false); }
            gpu.sync();
            println!("CAP20-TIME-M kern={} m={m} {:.1} us", k.name(), t.elapsed().as_secs_f64() * 1e6 / 20.0);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// KD-2: per-token snapshots of laiath_q4m_gdn_core_rows (vs PR 297 laiath_qwen4moe_gdn_core1_rows per session), PLE
// conv snapshots of laiath_q4m_ple_mix_rows_snap_f32 (vs the solo verify's per-row laiath_ple_mix_f32 + save_ple),
// BF16 hc rows laiath_q4m_hc_mix_rows_bf16 (vs laiath_qwen4moe_hc_mix_decode per row). Synthetic data of
// q4m_snap_common.
// ---------------------------------------------------------------------------------------------------------
#[path = "q4m_common/q4m_snap_common.rs"]
mod q4m_snap_common;
use q4m_snap_common as snc;

/// R1 golden: q4m_snap_common::null_golden (null-table GDN rows and PLE rows bytes) captured on the tree before KD-2
/// (log: .laiath/tasks/12-09-qwen4-35b-a3b-concurrent-decode-s1-quality/scratch/kd-2/u3_preedit.log).
const SNAP_NULL_GOLDEN: u64 = 0xda34_7dfb_877b_6532;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_snap_null_golden() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let h = snc::null_golden(&gpu);
    println!("SNAP-NULL-GOLDEN {h:016x}");
    if golden_on(&gpu, "SNAP-NULL-GOLDEN", h, SNAP_NULL_GOLDEN) {
        assert_eq!(h, SNAP_NULL_GOLDEN, "null-table bytes of laiath_q4m_gdn_core_rows / laiath_q4m_ple_mix_rows_f32 changed");
    }
    println!("*** PASS q4m_rows_snap_null_golden ***");
}

/// KD-2 U1: (R1) null-table golden; (item 1) GDN snapshots N {1, 2, 4} x m {2, 3, 5}: every slot t and the final
/// state / conv state byte-equal to laiath_qwen4moe_gdn_core1_rows per session, out byte-equal too except on the dGPU
/// K2R form (verify contract: within the K2R tolerance, q4m_snap_common::gdn_core1_k2r), live bytes equal to the
/// null-table call; (item 3, RT-175) PLE slot t == the solo per-row laiath_ple_mix_f32 + save_ple slot t, forward
/// and rotated session order; (item 2) BF16 hc rows R {1, 5, 12, 20} x 6 modes per row == laiath_qwen4moe_hc_mix_decode;
/// 50-repeat of the N 4 x m 5 GDN and PLE snapshot calls (byte-equal); the -4 contract of the snapshot tables.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4m_rows_gdn_snap() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let h = snc::null_golden(&gpu);
    if golden_on(&gpu, "SNAP-NULL-GOLDEN R1", h, SNAP_NULL_GOLDEN) {
        assert_eq!(h, SNAP_NULL_GOLDEN, "R1: null-table bytes of laiath_q4m_gdn_core_rows / laiath_q4m_ple_mix_rows_f32 changed");
    }
    println!("[q4m_snap] R1 null-table golden {h:016x} == pre-KD-2");

    let gw = snc::gdn_weights(&gpu);
    let pw = snc::ple_weights(&gpu);
    for (i, &(n, m)) in snc::SNAP_GRID.iter().enumerate() {
        let hg = snc::gdn_snap_check(&gpu, &gw, &snc::gdn_in(0x70_0000 + i as u64, n, m), true);
        println!("[q4m_snap] gdn n={n} m={m}: out {}, slots 0..{}, final state/conv bit-exact vs gdn_core1_rows; live == null table ({hg:016x})",
                 if snc::gdn_core1_k2r() { "within K2R tolerance" } else { "bit-exact" }, m - 2);
        let hp = snc::ple_snap_check(&gpu, &pw, &snc::ple_in(0x71_0000 + i as u64, n, m), true);
        println!("[q4m_snap] ple n={n} m={m}: hidden, slots 0..{}, final state bit-exact vs solo ple_mix + save_ple (fwd, rot); live == null ({hp:016x})", m - 2);
    }
    let hw = snc::hc_bf16_weights(&gpu);
    for (ci, c) in snc::HC_CASES.iter().enumerate() {
        for &r in &snc::HC_ROWS {
            let hh = snc::hc_bf16_check(&gpu, &hw, ci, r, true);
            println!("[q4m_snap] hc bf16 {} rows={r}: every row bit-exact vs hc_mix_decode ({hh:016x})", c.0);
        }
    }

    // 50-repeat of the largest snapshot calls (race surface: slot stores vs the K2 conv copy-back / PLE shift).
    let xg = snc::gdn_in(0x72_0000, 4, 5);
    let dg = snc::gdn_dev(&gpu, &xg, true);
    let (tst, tcv) = snc::gdn_tables(&dg);
    let xp = snc::ple_in(0x72_0001, 4, 5);
    let fwd: Vec<usize> = (0..4).collect();
    let (mut h0g, mut h0p) = (0u64, 0u64);
    for rep in 0..50 {
        let (rc, o) = snc::gdn_rows_call(&gw, &dg, &xg, Some((&tst, &tcv)));
        assert_eq!(rc, 0, "50-repeat gdn rc");
        let hg = snc::gdn_hash(snc::FNV0, &o);
        let (rc, hs, ss, fs) = snc::ple_snap_call(&gpu, &pw, &xp, &fwd, true);
        assert_eq!(rc, 0, "50-repeat ple rc");
        let mut hp = snc::FNV0;
        for s in 0..4 {
            hp = snc::fnv_bits(hp, &hs[s]);
            for v in &ss[s] { hp = snc::fnv_bits(hp, v); }
            hp = snc::fnv_bits(hp, &fs[s]);
        }
        if rep == 0 {
            (h0g, h0p) = (hg, hp);
        } else {
            assert_eq!((hg, hp), (h0g, h0p), "50-repeat: rep {rep} bytes differ from rep 0");
        }
    }
    println!("[q4m_snap] 50-repeat N 4 x m 5: gdn {h0g:016x} ple {h0p:016x} byte-equal");

    // -4 contract (nothing launched).
    let (n, m) = (2usize, 3usize);
    let x = snc::gdn_in(0x73_0000, n, m);
    let d = snc::gdn_dev(&gpu, &x, true);
    let (tst, tcv) = snc::gdn_tables(&d);
    let call = |a: &[u64], b: &[u64], _mm: usize| -> i32 { snc::gdn_rows_call(&gw, &d, &x, Some((a, b))).0 };
    let raw = |ts: *const u64, tc: *const u64, mm: i32| unsafe {
        let tsv: Vec<u64> = d.sts.iter().map(snc::ptr).collect();
        let tcvv: Vec<u64> = d.cvs.iter().map(snc::ptr).collect();
        laiath_q4m_gdn_core_rows(
            d.qkv.as_ptr(), d.al.as_ptr(), d.be.as_ptr(), d.ga.as_ptr(), &tcvv, &tsv, ts, tc,
            gw.conv_w.as_ptr(), gw.ssm_a.as_ptr(), gw.dt_bias.as_ptr(), gw.ssm_norm.as_ptr(), gw.sc.as_ptr(), gw.va.as_ptr(),
            d.out.as_mut_ptr(), d.cs.as_mut_ptr(), d.os.as_mut_ptr(), d.ps.as_mut_ptr(), mm, 16, 32, 128, 2048)
    };
    assert_eq!(raw(tst.as_ptr(), std::ptr::null(), m as i32), -4, "gdn: state table set, conv table null");
    assert_eq!(raw(std::ptr::null(), tcv.as_ptr(), m as i32), -4, "gdn: conv table set, state table null");
    assert_eq!(raw(tst.as_ptr(), tcv.as_ptr(), 1), -4, "gdn: tables at m == 1");
    let mut bad = tst.clone();
    bad[1] = snc::ptr(&d.sts[0]);
    assert_eq!(call(&bad, &tcv, m), -4, "gdn: slot aliases a live state");
    let mut bad = tst.clone();
    bad[2] = bad[0];
    assert_eq!(call(&bad, &tcv, m), -4, "gdn: two slots share a buffer");
    let mut bad = tcv.clone();
    bad[3] = snc::ptr(&d.cvs[1]) + 64;
    assert_eq!(call(&tst, &bad, m), -4, "gdn: conv slot overlaps a live conv state");
    let mut bad = tcv.clone();
    bad[0] = tst[0] + 1024;
    assert_eq!(call(&tst, &bad, m), -4, "gdn: conv slot inside a state slot");
    let mut bad = tst.clone();
    bad[1] = 0;
    assert_eq!(call(&bad, &tcv, m), -4, "gdn: null slot");
    let mut bad = tst.clone();
    bad[1] += 4;
    assert_eq!(call(&bad, &tcv, m), -4, "gdn: slot not 16 B aligned");
    let mut bad = tst.clone();
    bad[0] = snc::ptr(&d.qkv);
    assert_eq!(call(&bad, &tcv, m), -4, "gdn: slot over a read range");
    assert_eq!(call(&tst, &tcv, m), 0, "gdn: the valid tables after the -4 cases");

    let xp = snc::ple_in(0x73_0002, n, m);
    let ple = |sn: &[u64], mm: i32, same_state: bool| -> i32 {
        let k = snc::up(&gpu, &xp.key);
        let v = snc::up(&gpu, &xp.val);
        let hd = snc::up(&gpu, &xp.hid);
        let sts: Vec<_> = xp.st0.iter().map(|s| snc::up(&gpu, s)).collect();
        let tab: Vec<u64> = sts.iter().map(snc::ptr).collect();
        let sn: Vec<u64> = if same_state { let mut z = sn.to_vec(); z[0] = tab[1]; z } else { sn.to_vec() };
        let g = gpu.alloc::<f32>(n * m * snc::PS).unwrap();
        unsafe {
            laiath_q4m_ple_mix_rows_snap_f32(k.as_mut_ptr(), v.as_ptr(), hd.as_mut_ptr(), pw.nk.as_ptr(), pw.nq.as_ptr(), pw.nc.as_ptr(),
                pw.cw.as_ptr(), &tab, &sn, g.as_mut_ptr(), mm, snc::PS as i32, snc::PD as i32, snc::PK as i32, snc::PDIL as i32, snc::EPS)
        }
    };
    let slots: Vec<_> = (0..n * (m - 1)).map(|_| gpu.alloc::<f32>(snc::PC * snc::PH).unwrap()).collect();
    let sp: Vec<u64> = slots.iter().map(snc::ptr).collect();
    assert_eq!(ple(&sp[..3], m as i32, false), -4, "ple: table length != n_sess * (m - 1)");
    assert_eq!(ple(&sp[..2], 1, false), -4, "ple: snapshot at m == 1");
    assert_eq!(ple(&sp, m as i32, true), -4, "ple: slot aliases a session state");
    let mut bad = sp.clone();
    bad[3] = bad[1] + 8;
    assert_eq!(ple(&bad, m as i32, false), -4, "ple: overlapping slots");
    let mut bad = sp.clone();
    bad[2] = 0;
    assert_eq!(ple(&bad, m as i32, false), -4, "ple: null slot");
    let mut bad = sp.clone();
    bad[2] += 2;
    assert_eq!(ple(&bad, m as i32, false), -4, "ple: slot not 4 B aligned");
    assert_eq!(ple(&sp, m as i32, false), 0, "ple: the valid table after the -4 cases");

    // hc bf16 -4: rows 0 / 21, misaligned stride, inject with null inj_out.
    let xh = snc::hc_in(0x74, 21);
    let (_, ns) = q4m_hc_mix_rows_scratch(21);
    let (res, bo, ip, scr, mx, io) = (snc::up(&gpu, &xh.res), snc::up(&gpu, &xh.bo), snc::up(&gpu, &xh.ip),
        gpu.alloc::<f32>(ns).unwrap(), gpu.alloc::<f32>(21 * snc::HID).unwrap(), gpu.alloc::<f32>(21 * snc::HC).unwrap());
    let hcall = |rows: i32, stride: i32, inj_out: *mut f32| unsafe {
        laiath_q4m_hc_mix_rows_bf16(1, res.as_mut_ptr(), bo.as_ptr(), ip.as_ptr(), hw.gamma.as_ptr(), hw.wi.as_ptr(),
            hw.wd.as_ptr(), hw.wu.as_ptr(), scr.as_mut_ptr(), stride, mx.as_mut_ptr(), inj_out, rows, 4, 2048, 256, snc::EPS)
    };
    assert_eq!(hcall(0, 272, io.as_mut_ptr()), -4, "hc bf16: rows 0");
    assert_eq!(hcall(21, 272, io.as_mut_ptr()), -4, "hc bf16: rows 21 > cap");
    assert_eq!(hcall(2, 264, io.as_mut_ptr()), -4, "hc bf16: stride below 272");
    assert_eq!(hcall(2, 272, std::ptr::null_mut()), -4, "hc bf16: inject with null inj_out");
    assert_eq!(hcall(2, 272, io.as_mut_ptr()), 0, "hc bf16: valid call");
    println!("*** PASS q4m_rows_gdn_snap ***");
}
