// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-2 shared synthetic data and GPU helpers (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, wp/KD-2.md):
//! per-token snapshots of `laiath_q4m_gdn_core_rows` (oracle: PR 297 `laiath_qwen4moe_gdn_core1_rows` per session),
//! PLE conv snapshots of `laiath_q4m_ple_mix_rows_snap_f32` (oracle: the solo verify's per-row `laiath_ple_mix_f32`
//! n_tokens 1 + `save_ple` copy) and the BF16 hc rows `laiath_q4m_hc_mix_rows_bf16` (oracle: `laiath_qwen4moe_hc_mix_decode`).
//! Included via `#[path = "q4m_snap_common.rs"] mod q4m_snap_common;` by gpu_q4m_rows_test (U1) and
//! gpu_r2r_determinism_test (U2), so U1 and U2 run the same bytes. Host data: deterministic xorshift, no GGUF.
#![allow(dead_code)]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

pub const QKV: usize = 8192;
pub const NV: usize = 32;
pub const VD: usize = 4096;
pub const HID: usize = 2048;
pub const ST: usize = 32 * 128 * 128;
pub const CS: usize = QKV * 3;
// PLE (qwen4moe: 4 streams x 2048, conv kernel 4, dilation 3)
pub const PS: usize = 4;
pub const PD: usize = 2048;
pub const PC: usize = PS * PD;
pub const PK: usize = 4;
pub const PDIL: usize = 3;
pub const PH: usize = (PK - 1) * PDIL;
pub const EPS: f32 = 1e-6;
/// Bit pattern written into every snapshot slot before a call (a quiet NaN no kernel produces).
pub const SENT: u32 = 0xFFC0_5A5A;

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
    pub fn sym(&mut self, a: f32) -> f32 { a * (2.0 * self.unit() - 1.0) }
    pub fn vec(&mut self, n: usize, a: f32) -> Vec<f32> { (0..n).map(|_| self.sym(a)).collect() }
}

pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}
pub fn dn<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).expect("d2h");
    h
}
pub fn ptr<T: Copy>(b: &DeviceBuffer<T>) -> u64 { b.as_ptr() as u64 }
pub const FNV0: u64 = 0xcbf2_9ce4_8422_2325;
pub fn fnv_bits(h: u64, v: &[f32]) -> u64 {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).fold(h, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}
pub fn sent(n: usize) -> Vec<f32> { vec![f32::from_bits(SENT); n] }
pub fn assert_bits(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}: len");
    let bad = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let dmax = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert_eq!(bad, 0, "{what}: {bad} of {} elements differ (max |d| {dmax:e})", a.len());
}

// ---------------------------------------------------------------------------------------------------------------
// GDN
// ---------------------------------------------------------------------------------------------------------------
pub struct GdnW { pub conv_w: DeviceBuffer<f32>, pub ssm_a: DeviceBuffer<f32>, pub dt_bias: DeviceBuffer<f32>, pub ssm_norm: DeviceBuffer<f32>, pub sc: DeviceBuffer<u16>, pub va: DeviceBuffer<i8> }

pub fn gdn_weights(gpu: &GpuDevice) -> GdnW {
    let mut rng = Rng::new(0x4B44_3247_0001);
    let sc: Vec<u16> = (0..HID * (VD / 32)).map(|_| (6u16 << 10) | (rng.next() & 0x3FF) as u16).collect();
    let va: Vec<i8> = (0..HID * VD).map(|_| (rng.next() % 255) as i32 as i8).collect();
    GdnW {
        conv_w: up(gpu, &rng.vec(QKV * 4, 0.5)),
        ssm_a: up(gpu, &(0..NV).map(|_| -(rng.sym(0.8)).exp()).collect::<Vec<_>>()),
        dt_bias: up(gpu, &rng.vec(NV, 0.8)),
        ssm_norm: up(gpu, &(0..128).map(|_| 1.0 + rng.sym(0.15)).collect::<Vec<_>>()),
        sc: up(gpu, &sc),
        va: up(gpu, &va),
    }
}

/// Inputs of one GDN case: n sessions x m rows (session-major), per-session initial f32 state and conv state.
pub struct GdnIn { pub n: usize, pub m: usize, pub st0: Vec<Vec<f32>>, pub cv0: Vec<Vec<f32>>, pub qkv: Vec<f32>, pub al: Vec<f32>, pub be: Vec<f32>, pub ga: Vec<f32> }

pub fn gdn_in(seed: u64, n: usize, m: usize) -> GdnIn {
    let mut rng = Rng::new(0x4B44_3247_1000 ^ seed);
    let r = n * m;
    GdnIn {
        n, m,
        st0: (0..n).map(|_| rng.vec(ST, 0.08)).collect(),
        cv0: (0..n).map(|_| rng.vec(CS, 1.7)).collect(),
        qkv: rng.vec(r * QKV, 1.7), al: rng.vec(r * NV, 1.7), be: rng.vec(r * NV, 1.7), ga: rng.vec(r * VD, 1.7),
    }
}

/// Outputs of one GDN rows call: out [n*m, HID], final state / conv per session, snapshot state / conv per (s, t<m-1).
pub struct GdnOut { pub out: Vec<f32>, pub st: Vec<Vec<f32>>, pub cv: Vec<Vec<f32>>, pub snap_st: Vec<Vec<Vec<f32>>>, pub snap_cv: Vec<Vec<Vec<f32>>> }

/// Device buffers of one rows call (allocated once, re-uploaded by [`gdn_rows_call`]).
pub struct GdnDev {
    pub qkv: DeviceBuffer<f32>, pub al: DeviceBuffer<f32>, pub be: DeviceBuffer<f32>, pub ga: DeviceBuffer<f32>,
    pub sts: Vec<DeviceBuffer<f32>>, pub cvs: Vec<DeviceBuffer<f32>>,
    pub snap_st: Vec<Vec<DeviceBuffer<f32>>>, pub snap_cv: Vec<Vec<DeviceBuffer<f32>>>,
    pub cs: DeviceBuffer<f32>, pub os: DeviceBuffer<f32>, pub ps: DeviceBuffer<f32>, pub out: DeviceBuffer<f32>,
}

pub fn gdn_dev(gpu: &GpuDevice, x: &GdnIn, snaps: bool) -> GdnDev {
    let (ncs, no, np) = laiath_kernels::qwen4moe::q4m_gdn_core_rows_scratch(x.n, x.m);
    let ns = if snaps { x.m - 1 } else { 0 };
    GdnDev {
        qkv: up(gpu, &x.qkv), al: up(gpu, &x.al), be: up(gpu, &x.be), ga: up(gpu, &x.ga),
        sts: x.st0.iter().map(|v| up(gpu, v)).collect(), cvs: x.cv0.iter().map(|v| up(gpu, v)).collect(),
        snap_st: (0..x.n).map(|_| (0..ns).map(|_| gpu.alloc::<f32>(ST).unwrap()).collect()).collect(),
        snap_cv: (0..x.n).map(|_| (0..ns).map(|_| gpu.alloc::<f32>(CS).unwrap()).collect()).collect(),
        cs: gpu.alloc::<f32>(ncs).unwrap(), os: gpu.alloc::<f32>(no).unwrap(), ps: gpu.alloc::<f32>(np).unwrap(),
        out: gpu.alloc::<f32>(x.n * x.m * HID).unwrap(),
    }
}

/// Host snapshot tables of `d` (entry s * (m - 1) + t), empty when the case has no snapshot slots.
pub fn gdn_tables(d: &GdnDev) -> (Vec<u64>, Vec<u64>) {
    let st = d.snap_st.iter().flat_map(|v| v.iter().map(ptr)).collect();
    let cv = d.snap_cv.iter().flat_map(|v| v.iter().map(ptr)).collect();
    (st, cv)
}

/// Re-uploads the inputs / initial states of `x`, fills the snapshot slots with the sentinel, runs one rows call with
/// the given tables (null pointers when `tabs` is None) and reads every output back.
pub fn gdn_rows_call(w: &GdnW, d: &GdnDev, x: &GdnIn, tabs: Option<(&[u64], &[u64])>) -> (i32, GdnOut) {
    for s in 0..x.n {
        d.sts[s].copy_from_host(&x.st0[s]).unwrap();
        d.cvs[s].copy_from_host(&x.cv0[s]).unwrap();
        for b in &d.snap_st[s] { b.copy_from_host(&sent(ST)).unwrap(); }
        for b in &d.snap_cv[s] { b.copy_from_host(&sent(CS)).unwrap(); }
    }
    d.qkv.copy_from_host(&x.qkv).unwrap();
    let tst: Vec<u64> = d.sts.iter().map(ptr).collect();
    let tcv: Vec<u64> = d.cvs.iter().map(ptr).collect();
    let (ps, pc) = match tabs {
        Some((a, b)) => (a.as_ptr(), b.as_ptr()),
        None => (std::ptr::null(), std::ptr::null()),
    };
    let rc = unsafe {
        laiath_kernels::qwen4moe::laiath_q4m_gdn_core_rows(
            d.qkv.as_ptr(), d.al.as_ptr(), d.be.as_ptr(), d.ga.as_ptr(), &tcv, &tst, ps, pc,
            w.conv_w.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(),
            d.out.as_mut_ptr(), d.cs.as_mut_ptr(), d.os.as_mut_ptr(), d.ps.as_mut_ptr(), x.m as i32, 16, 32, 128, 2048)
    };
    if rc != 0 {
        return (rc, GdnOut { out: vec![], st: vec![], cv: vec![], snap_st: vec![], snap_cv: vec![] });
    }
    let o = GdnOut {
        out: dn(&d.out, x.n * x.m * HID),
        st: d.sts.iter().map(|b| dn(b, ST)).collect(),
        cv: d.cvs.iter().map(|b| dn(b, CS)).collect(),
        snap_st: d.snap_st.iter().map(|v| v.iter().map(|b| dn(b, ST)).collect()).collect(),
        snap_cv: d.snap_cv.iter().map(|v| v.iter().map(|b| dn(b, CS)).collect()).collect(),
    };
    (0, o)
}

pub fn gdn_hash(h: u64, o: &GdnOut) -> u64 {
    let mut h = fnv_bits(h, &o.out);
    for v in o.st.iter().chain(&o.cv) { h = fnv_bits(h, v); }
    for v in o.snap_st.iter().chain(&o.snap_cv).flatten() { h = fnv_bits(h, v); }
    h
}

// ---------------------------------------------------------------------------------------------------------------
// PLE
// ---------------------------------------------------------------------------------------------------------------
pub struct PleW { pub nk: DeviceBuffer<f32>, pub nq: DeviceBuffer<f32>, pub nc: DeviceBuffer<f32>, pub cw: DeviceBuffer<u16> }

pub fn ple_weights(gpu: &GpuDevice) -> PleW {
    let mut rng = Rng::new(0x4B44_3250_0001);
    let cw: Vec<u16> = (0..PC * PK).map(|_| (13u16 << 10) | (rng.next() & 0x3FF) as u16 | if rng.unit() < 0.5 { 0x8000 } else { 0 }).collect();
    PleW {
        nk: up(gpu, &(0..PC).map(|_| 1.0 + rng.sym(0.5)).collect::<Vec<_>>()),
        nq: up(gpu, &(0..PC).map(|_| 1.0 + rng.sym(0.5)).collect::<Vec<_>>()),
        nc: up(gpu, &(0..PC).map(|_| 1.0 + rng.sym(0.5)).collect::<Vec<_>>()),
        cw: up(gpu, &cw),
    }
}

/// n sessions x m rows (session-major): key [R, PC], value [R, PD], hidden [R, PC], per-session conv state [PC * PH].
pub struct PleIn { pub n: usize, pub m: usize, pub st0: Vec<Vec<f32>>, pub key: Vec<f32>, pub val: Vec<f32>, pub hid: Vec<f32> }

pub fn ple_in(seed: u64, n: usize, m: usize) -> PleIn {
    let mut rng = Rng::new(0x4B44_3250_1000 ^ seed);
    let r = n * m;
    PleIn {
        n, m, st0: (0..n).map(|_| rng.vec(PC * PH, 1.7)).collect(),
        key: rng.vec(r * PC, 1.7), val: rng.vec(r * PD, 1.7), hid: rng.vec(r * PC, 1.7),
    }
}

/// Runs `laiath_q4m_ple_mix_rows_f32` (null table, the KD-1 entry) on fresh buffers. Returns (hidden, states).
pub fn ple_rows_null(gpu: &GpuDevice, w: &PleW, x: &PleIn) -> (Vec<f32>, Vec<Vec<f32>>) {
    let (dk, dv, dh) = (up(gpu, &x.key), up(gpu, &x.val), up(gpu, &x.hid));
    let sts: Vec<_> = x.st0.iter().map(|v| up(gpu, v)).collect();
    let tab: Vec<u64> = sts.iter().map(ptr).collect();
    let dg = gpu.alloc::<f32>(x.n * x.m * PS).unwrap();
    let rc = unsafe {
        laiath_kernels::qwen4moe::laiath_q4m_ple_mix_rows_f32(
            dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
            &tab, dg.as_mut_ptr(), x.m as i32, PS as i32, PD as i32, PK as i32, PDIL as i32, EPS)
    };
    assert_eq!(rc, 0, "ple_mix_rows rc");
    (dn(&dh, x.n * x.m * PC), sts.iter().map(|b| dn(b, PC * PH)).collect())
}

/// R1 golden: FNV of the null-table GDN rows and PLE rows bytes over fixed cases.
pub const GOLDEN_GDN: [(usize, usize); 3] = [(3, 1), (2, 3), (4, 2)];
pub const GOLDEN_PLE: [(usize, usize); 3] = [(3, 1), (2, 3), (4, 5)];

pub fn null_golden(gpu: &GpuDevice) -> u64 {
    let w = gdn_weights(gpu);
    let mut h = FNV0;
    for (i, &(n, m)) in GOLDEN_GDN.iter().enumerate() {
        let x = gdn_in(0x60_0000 + i as u64, n, m);
        let d = gdn_dev(gpu, &x, false);
        let (rc, o) = gdn_rows_call(&w, &d, &x, None);
        assert_eq!(rc, 0, "golden gdn n={n} m={m} rc");
        let hc = gdn_hash(FNV0, &o);
        println!("SNAP-GOLDEN gdn n={n} m={m} {hc:016x}");
        h = gdn_hash(h, &o);
    }
    let pw = ple_weights(gpu);
    for (i, &(n, m)) in GOLDEN_PLE.iter().enumerate() {
        let x = ple_in(0x61_0000 + i as u64, n, m);
        let (hd, st) = ple_rows_null(gpu, &pw, &x);
        let mut hc = fnv_bits(FNV0, &hd);
        for v in &st { hc = fnv_bits(hc, v); }
        println!("SNAP-GOLDEN ple n={n} m={m} {hc:016x}");
        h = fnv_bits(h, &hd);
        for v in &st { h = fnv_bits(h, v); }
    }
    h
}

// ---------------------------------------------------------------------------------------------------------------
// KD-2 oracles and snapshot calls
// ---------------------------------------------------------------------------------------------------------------
/// The U1 / U2 shape grid (N sessions x m rows).
pub const SNAP_GRID: [(usize, usize); 9] = [(1, 2), (1, 3), (1, 5), (2, 2), (2, 3), (2, 5), (4, 2), (4, 3), (4, 5)];

/// Solo verify GDN oracle per session: PR 297 `laiath_qwen4moe_gdn_core1_rows` over that session's m rows with
/// distinct state_out[t] / conv_out[t] buffers. Returns per session (out [m, HID], state_out[t], conv_out[t]).
#[allow(clippy::type_complexity)]
pub fn gdn_oracle(gpu: &GpuDevice, w: &GdnW, x: &GdnIn) -> Vec<(Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_core1_rows;
    let m = x.m;
    let os = gpu.alloc::<f32>(m * VD).unwrap();
    let ps = gpu.alloc::<f32>(m * 2048).unwrap();
    (0..x.n).map(|s| {
        let q = up(gpu, &x.qkv[s * m * QKV..(s + 1) * m * QKV]);
        let a = up(gpu, &x.al[s * m * NV..(s + 1) * m * NV]);
        let b = up(gpu, &x.be[s * m * NV..(s + 1) * m * NV]);
        let g = up(gpu, &x.ga[s * m * VD..(s + 1) * m * VD]);
        let st_in0 = up(gpu, &x.st0[s]);
        let cv_in0 = up(gpu, &x.cv0[s]);
        let st_out: Vec<_> = (0..m).map(|_| gpu.alloc::<f32>(ST).unwrap()).collect();
        let cv_out: Vec<_> = (0..m).map(|_| gpu.alloc::<f32>(CS).unwrap()).collect();
        let so: Vec<*mut f32> = st_out.iter().map(|b| b.as_mut_ptr()).collect();
        let co: Vec<*mut f32> = cv_out.iter().map(|b| b.as_mut_ptr()).collect();
        let si: Vec<*const f32> = (0..m).map(|t| if t == 0 { st_in0.as_ptr() } else { so[t - 1] as *const f32 }).collect();
        let ci: Vec<*const f32> = (0..m).map(|t| if t == 0 { cv_in0.as_ptr() } else { co[t - 1] as *const f32 }).collect();
        let out = gpu.alloc::<f32>(m * HID).unwrap();
        let rc = unsafe {
            laiath_qwen4moe_gdn_core1_rows(
                q.as_ptr(), a.as_ptr(), b.as_ptr(), g.as_ptr(), ci.as_ptr(), co.as_ptr(), si.as_ptr(), so.as_ptr(),
                w.conv_w.as_ptr(), w.ssm_a.as_ptr(), w.dt_bias.as_ptr(), w.ssm_norm.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(),
                out.as_mut_ptr(), os.as_mut_ptr(), ps.as_mut_ptr(), m as i32, 16, 32, 128, 2048)
        };
        assert_eq!(rc, 0, "gdn_core1_rows oracle rc (s={s} m={m})");
        (dn(&out, m * HID), st_out.iter().map(|b| dn(b, ST)).collect(), cv_out.iter().map(|b| dn(b, CS)).collect())
    }).collect()
}

/// Whether the oracle `laiath_qwen4moe_gdn_core1_rows` runs the K2R ssm_out form: the dGPU kernel
/// (dgpu_esimd_qwen4moe_gdn_core1_rows.cpp) with LAIATH_Q4M_GDN1_K2RW 3 | 4 (default 3; the env is read only with
/// diagnostics). Same rule as `gdn_k2r_on` in gpu_r2r_determinism_test.rs. The PTL iGPU kernel keeps the AR K2 order.
pub fn gdn_core1_k2r() -> bool {
    if laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        return false;
    }
    if !laiath_diag::ENABLED {
        return true;
    }
    match std::env::var("LAIATH_Q4M_GDN1_K2RW") {
        Ok(v) => matches!(v.as_bytes().first(), Some(b'3') | Some(b'4')),
        Err(_) => true,
    }
}
/// K2R verify contract for the GDN out rows (gpu_r2r_determinism_test.rs GDN_K2R_OUT_ATOL / _RTOL): the K2R form sums
/// the 4096-term ssm_out dot in another order than the AR K2, so out is compared within |d| <= 5e-5 + 1e-5 |ref|
/// (not bitwise). States and conv states (K1) stay bitwise.
pub fn assert_k2r_tol(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: len");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.is_nan(), w.is_nan(), "{what}: NaN mismatch at {i}");
        if w.is_nan() { continue; }
        assert!((g - w).abs() <= 5e-5 + 1e-5 * w.abs(), "{what} (K2R tolerance): [{i}] {g:e} vs {w:e}");
    }
}

/// One GDN snapshot case: rows call with tables vs the core1 oracle (out within the K2R tolerance on the dGPU, else
/// bitwise; every slot and the final state / conv bitwise) and vs the null-table call (live bytes unchanged by the
/// snapshots). Returns the FNV of the snapshot call's outputs.
pub fn gdn_snap_check(gpu: &GpuDevice, w: &GdnW, x: &GdnIn, oracle: bool) -> u64 {
    let (n, m) = (x.n, x.m);
    let d = gdn_dev(gpu, x, true);
    let (tst, tcv) = gdn_tables(&d);
    assert_eq!((tst.len(), tcv.len()), (n * (m - 1), n * (m - 1)));
    let (rc, o) = gdn_rows_call(w, &d, x, Some((&tst, &tcv)));
    assert_eq!(rc, 0, "gdn snap n={n} m={m} rc");
    if oracle {
        let r = gdn_oracle(gpu, w, x);
        for s in 0..n {
            let what = format!("gdn snap n={n} m={m} out s={s}");
            if gdn_core1_k2r() {
                assert_k2r_tol(&what, &o.out[s * m * HID..(s + 1) * m * HID], &r[s].0);
            } else {
                assert_bits(&what, &o.out[s * m * HID..(s + 1) * m * HID], &r[s].0);
            }
            for t in 0..m - 1 {
                assert_bits(&format!("gdn snap n={n} m={m} state slot s={s} t={t}"), &o.snap_st[s][t], &r[s].1[t]);
                assert_bits(&format!("gdn snap n={n} m={m} conv slot s={s} t={t}"), &o.snap_cv[s][t], &r[s].2[t]);
            }
            assert_bits(&format!("gdn snap n={n} m={m} final state s={s}"), &o.st[s], &r[s].1[m - 1]);
            assert_bits(&format!("gdn snap n={n} m={m} final conv s={s}"), &o.cv[s], &r[s].2[m - 1]);
            // Non-vacuous: slot 0 differs from the initial and the final state.
            assert!(o.snap_st[s][0] != x.st0[s] && o.snap_st[s][0] != o.st[s], "gdn snap slot 0 not an intermediate state");
            assert!(o.snap_cv[s][0] != x.cv0[s] && o.snap_cv[s][0] != o.cv[s], "gdn snap conv slot 0 not intermediate");
        }
        let dn0 = gdn_dev(gpu, x, false);
        let (rc, z) = gdn_rows_call(w, &dn0, x, None);
        assert_eq!(rc, 0, "gdn null n={n} m={m} rc");
        assert_bits(&format!("gdn n={n} m={m} out snap vs null"), &o.out, &z.out);
        for s in 0..n {
            assert_bits(&format!("gdn n={n} m={m} state snap vs null s={s}"), &o.st[s], &z.st[s]);
            assert_bits(&format!("gdn n={n} m={m} conv snap vs null s={s}"), &o.cv[s], &z.cv[s]);
        }
    }
    gdn_hash(FNV0, &o)
}

/// Solo verify PLE oracle per session: per row t one `laiath_ple_mix_f32(n_tokens 1)` (the AR decode call of the
/// snapshot branch in qwen4moe_prefill.rs) and the conv state copied after row t < m - 1 (save_ple slot t).
/// Returns per session (hidden [m, PC], slots, final state).
#[allow(clippy::type_complexity)]
pub fn ple_oracle(gpu: &GpuDevice, w: &PleW, x: &PleIn) -> Vec<(Vec<f32>, Vec<Vec<f32>>, Vec<f32>)> {
    use laiath_kernels::ple::laiath_ple_mix_f32;
    let m = x.m;
    let dg = gpu.alloc::<f32>(m * PS).unwrap();
    (0..x.n).map(|s| {
        let k = up(gpu, &x.key[s * m * PC..(s + 1) * m * PC]);
        let v = up(gpu, &x.val[s * m * PD..(s + 1) * m * PD]);
        let h = up(gpu, &x.hid[s * m * PC..(s + 1) * m * PC]);
        let st = up(gpu, &x.st0[s]);
        let mut slots = vec![];
        for t in 0..m {
            let rc = unsafe {
                laiath_ple_mix_f32(k.as_mut_ptr().add(t * PC), v.as_ptr().add(t * PD), h.as_mut_ptr().add(t * PC),
                                   w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(), st.as_mut_ptr(),
                                   dg.as_mut_ptr().add(t * PS), 1, PS as i32, PD as i32, PK as i32, PDIL as i32, EPS)
            };
            assert_eq!(rc, 0, "ple_mix_f32 oracle rc");
            if t + 1 < m {
                slots.push(dn(&st, PC * PH));
            }
        }
        (dn(&h, m * PC), slots, dn(&st, PC * PH))
    }).collect()
}

/// PLE snapshot call on fresh buffers (session order = `order`, indices into x's sessions): returns (rc, hidden per
/// session, slots per session, final state per session), all in x's session order.
#[allow(clippy::type_complexity)]
pub fn ple_snap_call(gpu: &GpuDevice, w: &PleW, x: &PleIn, order: &[usize], snap: bool)
    -> (i32, Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>) {
    let m = x.m;
    let pick = |v: &[f32], wd: usize| -> Vec<f32> { order.iter().flat_map(|&s| v[s * m * wd..(s + 1) * m * wd].to_vec()).collect() };
    let (dk, dv, dh) = (up(gpu, &pick(&x.key, PC)), up(gpu, &pick(&x.val, PD)), up(gpu, &pick(&x.hid, PC)));
    let sts: Vec<_> = order.iter().map(|&s| up(gpu, &x.st0[s])).collect();
    let tab: Vec<u64> = sts.iter().map(ptr).collect();
    let ns = if snap { m - 1 } else { 0 };
    let slots: Vec<Vec<DeviceBuffer<f32>>> = order.iter().map(|_| (0..ns).map(|_| up(gpu, &sent(PC * PH))).collect()).collect();
    let stab: Vec<u64> = slots.iter().flat_map(|v| v.iter().map(ptr)).collect();
    let dg = gpu.alloc::<f32>(order.len() * m * PS).unwrap();
    let rc = unsafe {
        laiath_kernels::qwen4moe::laiath_q4m_ple_mix_rows_snap_f32(
            dk.as_mut_ptr(), dv.as_ptr(), dh.as_mut_ptr(), w.nk.as_ptr(), w.nq.as_ptr(), w.nc.as_ptr(), w.cw.as_ptr(),
            &tab, &stab, dg.as_mut_ptr(), m as i32, PS as i32, PD as i32, PK as i32, PDIL as i32, EPS)
    };
    if rc != 0 {
        return (rc, vec![], vec![], vec![]);
    }
    let h = dn(&dh, order.len() * m * PC);
    let n = x.n;
    let (mut hs, mut ss, mut fs) = (vec![vec![]; n], vec![vec![]; n], vec![vec![]; n]);
    for (i, &s) in order.iter().enumerate() {
        hs[s] = h[i * m * PC..(i + 1) * m * PC].to_vec();
        ss[s] = slots[i].iter().map(|b| dn(b, PC * PH)).collect();
        fs[s] = dn(&sts[i], PC * PH);
    }
    (0, hs, ss, fs)
}

/// One PLE snapshot case: forward and rotated session order vs the solo oracle (hidden, every slot, final state) and
/// the null-table call. Returns the FNV of the forward snapshot call.
pub fn ple_snap_check(gpu: &GpuDevice, w: &PleW, x: &PleIn, oracle: bool) -> u64 {
    let (n, m) = (x.n, x.m);
    let fwd: Vec<usize> = (0..n).collect();
    let (rc, hs, ss, fs) = ple_snap_call(gpu, w, x, &fwd, true);
    assert_eq!(rc, 0, "ple snap n={n} m={m} rc");
    let mut h = FNV0;
    for s in 0..n {
        h = fnv_bits(h, &hs[s]);
        for v in &ss[s] { h = fnv_bits(h, v); }
        h = fnv_bits(h, &fs[s]);
    }
    if oracle {
        let r = ple_oracle(gpu, w, x);
        let rot: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
        let (rc2, hs2, ss2, fs2) = ple_snap_call(gpu, w, x, &rot, true);
        assert_eq!(rc2, 0, "ple snap rot rc");
        let (rc3, hs3, _, fs3) = ple_snap_call(gpu, w, x, &fwd, false);
        assert_eq!(rc3, 0, "ple null rc");
        for s in 0..n {
            for (tag, hh, sl, fl) in [("fwd", &hs, &ss, &fs), ("rot", &hs2, &ss2, &fs2)] {
                assert_bits(&format!("ple snap n={n} m={m} {tag} hidden s={s}"), &hh[s], &r[s].0);
                assert_eq!(sl[s].len(), m - 1);
                for t in 0..m - 1 {
                    assert_bits(&format!("ple snap n={n} m={m} {tag} slot s={s} t={t} vs save_ple"), &sl[s][t], &r[s].1[t]);
                }
                assert_bits(&format!("ple snap n={n} m={m} {tag} final state s={s}"), &fl[s], &r[s].2);
            }
            assert_bits(&format!("ple n={n} m={m} hidden snap vs null s={s}"), &hs[s], &hs3[s]);
            assert_bits(&format!("ple n={n} m={m} state snap vs null s={s}"), &fs[s], &fs3[s]);
            assert!(ss[s][0] != x.st0[s] && ss[s][0] != fs[s], "ple slot 0 not an intermediate state");
        }
    }
    h
}

// ---------------------------------------------------------------------------------------------------------------
// BF16 hc rows (item 2)
// ---------------------------------------------------------------------------------------------------------------
pub const HC: usize = 4;
pub const LOW_RANK: usize = 256;
pub const WIDE: usize = HC * HID;
pub const SCR1: usize = 260;
/// (name, mode, inject): the six modes; the draft uses norm_only+inj (attn), combine+inj (ffn), combine (head).
pub const HC_CASES: [(&str, i32, bool); 6] = [
    ("init+inj", 2, true), ("init", 2, false), ("combine+inj", 1, true), ("combine", 1, false),
    ("norm_only+inj", 0, true), ("norm_only", 0, false),
];
pub const HC_ROWS: [usize; 4] = [1, 5, 12, 20];

pub struct HcBW { pub gamma: DeviceBuffer<f32>, pub wi: DeviceBuffer<u16>, pub wd: DeviceBuffer<u16>, pub wu: DeviceBuffer<u16> }

fn bf16v(rng: &mut Rng, n: usize, a: f32) -> Vec<u16> { (0..n).map(|_| (rng.sym(a).to_bits() >> 16) as u16).collect() }

pub fn hc_bf16_weights(gpu: &GpuDevice) -> HcBW {
    let mut rng = Rng::new(0x4B44_3248_0001);
    let gamma: Vec<f32> = (0..WIDE).map(|_| 1.0 + rng.sym(0.5)).collect();
    HcBW {
        gamma: up(gpu, &gamma), wi: up(gpu, &bf16v(&mut rng, HC * WIDE, 0.05)),
        wd: up(gpu, &bf16v(&mut rng, LOW_RANK * WIDE, 0.05)), wu: up(gpu, &bf16v(&mut rng, WIDE * LOW_RANK, 0.2)),
    }
}

/// Inputs of `rows` rows: res [rows, WIDE], block_out [rows, HID], inj_prev [rows, HC].
pub struct HcIn { pub rows: usize, pub res: Vec<f32>, pub bo: Vec<f32>, pub ip: Vec<f32> }
pub fn hc_in(seed: u64, rows: usize) -> HcIn {
    let mut rng = Rng::new(0x4B44_3248_1000 ^ seed);
    HcIn { rows, res: rng.vec(rows * WIDE, 3.0), bo: rng.vec(rows * HID, 1.0), ip: rng.vec(rows * HC, 3.0) }
}

/// m = 1 oracle: one `laiath_qwen4moe_hc_mix_decode` per row. Returns per row (res, mixed, inj_out).
pub fn hc_m1(gpu: &GpuDevice, w: &HcBW, mode: i32, inject: bool, x: &HcIn) -> Vec<[Vec<f32>; 3]> {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_hc_mix_decode;
    let (res, bo, ip) = (gpu.alloc::<f32>(WIDE).unwrap(), gpu.alloc::<f32>(HID).unwrap(), gpu.alloc::<f32>(HC).unwrap());
    let (scr, mixed, io) = (gpu.alloc::<f32>(SCR1 + 12).unwrap(), gpu.alloc::<f32>(HID).unwrap(), gpu.alloc::<f32>(HC).unwrap());
    (0..x.rows).map(|t| {
        res.copy_from_host(&x.res[t * WIDE..(t + 1) * WIDE]).unwrap();
        bo.copy_from_host(&x.bo[t * HID..(t + 1) * HID]).unwrap();
        ip.copy_from_host(&x.ip[t * HC..(t + 1) * HC]).unwrap();
        mixed.copy_from_host(&sent(HID)).unwrap();
        io.copy_from_host(&sent(HC)).unwrap();
        let rc = unsafe {
            laiath_qwen4moe_hc_mix_decode(
                mode, res.as_mut_ptr(), bo.as_ptr(), ip.as_ptr(), w.gamma.as_ptr(),
                if inject { w.wi.as_ptr() } else { std::ptr::null() }, w.wd.as_ptr(), w.wu.as_ptr(), scr.as_mut_ptr(),
                mixed.as_mut_ptr(), if inject { io.as_mut_ptr() } else { std::ptr::null_mut() },
                HC as i32, HID as i32, LOW_RANK as i32, EPS)
        };
        assert_eq!(rc, 0, "hc_mix_decode bf16 rc");
        [dn(&res, WIDE), dn(&mixed, HID), dn(&io, HC)]
    }).collect()
}

/// One `laiath_q4m_hc_mix_rows_bf16` call over all rows of `x` on fresh buffers. Returns (rc, per row outputs).
pub fn hc_rows_bf16(gpu: &GpuDevice, w: &HcBW, mode: i32, inject: bool, x: &HcIn) -> (i32, Vec<[Vec<f32>; 3]>) {
    let (stride, ns) = laiath_kernels::qwen4moe::q4m_hc_mix_rows_scratch(x.rows);
    let (res, bo, ip) = (up(gpu, &x.res), up(gpu, &x.bo), up(gpu, &x.ip));
    let (scr, mixed, io) = (up(gpu, &sent(ns)), up(gpu, &sent(x.rows * HID)), up(gpu, &sent(x.rows * HC)));
    let rc = unsafe {
        laiath_kernels::qwen4moe::laiath_q4m_hc_mix_rows_bf16(
            mode, res.as_mut_ptr(), bo.as_ptr(), ip.as_ptr(), w.gamma.as_ptr(),
            if inject { w.wi.as_ptr() } else { std::ptr::null() }, w.wd.as_ptr(), w.wu.as_ptr(), scr.as_mut_ptr(),
            stride as i32, mixed.as_mut_ptr(), if inject { io.as_mut_ptr() } else { std::ptr::null_mut() },
            x.rows as i32, HC as i32, HID as i32, LOW_RANK as i32, EPS)
    };
    if rc != 0 {
        return (rc, vec![]);
    }
    let (r, mx, o) = (dn(&res, x.rows * WIDE), dn(&mixed, x.rows * HID), dn(&io, x.rows * HC));
    (0, (0..x.rows).map(|t| [r[t * WIDE..(t + 1) * WIDE].to_vec(), mx[t * HID..(t + 1) * HID].to_vec(), o[t * HC..(t + 1) * HC].to_vec()]).collect())
}

/// One hc bf16 case: every row vs the m = 1 bf16 symbol. Returns the FNV of the rows outputs.
pub fn hc_bf16_check(gpu: &GpuDevice, w: &HcBW, ci: usize, rows: usize, oracle: bool) -> u64 {
    let (name, mode, inject) = HC_CASES[ci];
    let x = hc_in((ci * 100 + rows) as u64, rows);
    let (rc, got) = hc_rows_bf16(gpu, w, mode, inject, &x);
    assert_eq!(rc, 0, "hc rows bf16 {name} rows={rows} rc");
    if oracle {
        let want = hc_m1(gpu, w, mode, inject, &x);
        for t in 0..rows {
            for (k, what) in ["res", "mixed", "inj_out"].iter().enumerate() {
                assert_bits(&format!("hc bf16 {name} rows={rows} row {t} {what}"), &got[t][k], &want[t][k]);
            }
        }
    }
    got.iter().flatten().fold(FNV0, |h, v| fnv_bits(h, v))
}

/// The U2 sequence: every SNAP_GRID GDN and PLE snapshot case, then every hc bf16 (case, rows); one hash per call.
pub fn snap_sequence(gpu: &GpuDevice) -> Vec<u64> {
    let gw = gdn_weights(gpu);
    let pw = ple_weights(gpu);
    let hw = hc_bf16_weights(gpu);
    let mut v = vec![];
    for (i, &(n, m)) in SNAP_GRID.iter().enumerate() {
        v.push(gdn_snap_check(gpu, &gw, &gdn_in(0x70_0000 + i as u64, n, m), false));
        v.push(ple_snap_check(gpu, &pw, &ple_in(0x71_0000 + i as u64, n, m), false));
    }
    for ci in 0..HC_CASES.len() {
        for &r in &HC_ROWS {
            v.push(hc_bf16_check(gpu, &hw, ci, r, false));
        }
    }
    v
}
