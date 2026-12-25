// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP batch, KB4: `laiath_qwen4moe_gdn_core1_rows_lazy_sess` (GDN conv + recurrence + ssm_out over R rows
//! of M sessions, lazy commit, one K1 + one K2 launch).
//!
//! `batch_gdn_sess_bitident`: M in {1, 2, 4, 8, 16} sessions with ragged row counts n_s in 1..=5 (plus one pure
//! replay session, n_s = 0), R up to 80, per-session pending log rows n_rep in 0..=7, log flips (n_rep + n_s > 8:
//! write_base, the other log buffer, log_off 0) and in-buffer appends (log_off = n_rep). Per session everything the
//! batched call writes (its out rows, every conv-out row, its final state, both log buffers, its base state) equals
//! the single-session `laiath_qwen4moe_gdn_core1_rows_lazy` on that session alone, bitwise. n_s = 1 (which the
//! single-session entry refuses): out row 0, conv-out and the log row from a 2-row single-session call (row 1 a
//! dummy, log written to a scratch log), the final state as the base replayed through the pending rows and that
//! log row (m = 0 calls: the replay is the forward's arithmetic, proven by `r2r_qwen4moe_gdn_core1_rows_lazy`).
//! Every call must raise `laiath_kernels::submit_count()` by exactly `GDN_CORE_SESS_SUBMITS` (2), the same at every
//! M / R (DA-13); bad arguments / cross-session overlaps return -4 with no submission.
//!
//! Both K1 forms run (test hook `laiath_qwen4moe_gdn_core1_chunk`): the default row-loop K1 and the chunked (WY) K1 of
//! `LAIATH_Q4M_GDN1_CHUNK=1`, under which both the batched and the single-session entry run the same chunk body, so
//! the per-session bitwise equality holds in either form.
//!
//! `r2r_qwen4moe_batch_gdn_sess`: M = 16, R = 80, the same call twice from the same inputs (outputs never cleared
//! between runs), every written byte equal (`tests/r2r_util.rs`).
//!
//! Synthetic weights (no GGUF needed). Needs a GPU (fails otherwise, never self-skips). Run:
//!   cargo test --release -p laiath-kernels --features sycl --test gpu_qwen4moe_batch_gdn_test -- \
//!     --include-ignored <name> --exact --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use std::sync::Mutex;

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice, HostBuffer};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_gdn_core1_chunk, laiath_qwen4moe_gdn_core1_rows_lazy, GDN_CORE_DECODE_SCRATCH,
    GDN_CORE_DECODE_SHAPE, GDN_LAZY_LOG_ROW, GDN_LAZY_LOG_ROWS,
};
use laiath_kernels::qwen4moe_batch_gdn::{
    laiath_qwen4moe_gdn_core1_rows_lazy_sess, GDN_CORE_SESS_N_MAX, GDN_CORE_SESS_ROWS_M_MAX,
    GDN_CORE_SESS_ROWS_PER_SESS_MAX, GDN_CORE_SESS_SUBMITS,
};
use laiath_kernels::submit_count;
use laiath_test_macros::laiath_test;

const NQK: usize = GDN_CORE_DECODE_SHAPE.0;
const NV: usize = GDN_CORE_DECODE_SHAPE.1;
const SK: usize = GDN_CORE_DECODE_SHAPE.2;
const HID: usize = GDN_CORE_DECODE_SHAPE.3;
const QKV: usize = 2 * NQK * SK + NV * SK;
const VD: usize = NV * SK;
const NO: usize = GDN_CORE_DECODE_SCRATCH.0;
const NPART: usize = GDN_CORE_DECODE_SCRATCH.1;
const SB: usize = NV * SK * SK;
const CB: usize = QKV * 3;
const LB: usize = GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS;
const LR: usize = GDN_LAZY_LOG_ROW;

/// The tests share the process-wide submit counter and the GPU: one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// Restores the start-up K1 form of the GDN core1 lazy entries (`laiath_qwen4moe_gdn_core1_chunk`), also on a panic.
struct ChunkRestore(i32);
impl Drop for ChunkRestore {
    fn drop(&mut self) {
        laiath_qwen4moe_gdn_core1_chunk(self.0);
    }
}

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn sym(&mut self, s: f32) -> f32 {
        s * (2.0 * self.unit() - 1.0)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f32) as usize).min(n - 1)
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.sym(s)).collect()
    }
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}
fn rd(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
    b.copy_to_host(&mut h).expect("d2h");
    h
}
fn nan_buf(gpu: &GpuDevice, n: usize) -> DeviceBuffer<f32> {
    up(gpu, &vec![f32::NAN; n])
}
/// A pinned host table (read by the entry on the host and by the kernel).
fn tab<T: Copy>(v: &[T]) -> HostBuffer {
    let bytes = std::mem::size_of_val(v).max(8);
    let h = HostBuffer::new(bytes).expect("pinned alloc");
    // SAFETY: the buffer holds `bytes` >= size_of_val(v) bytes; T is plain data.
    unsafe { h.write(0, std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))) };
    h
}
fn cmp(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()) {
        let nd = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        panic!("{what}: {nd} values differ, first at {i}: got {} want {}", got[i], want[i]);
    }
}
fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

/// Synthetic GDN layer weights (as `r2r_qwen4moe_gdn_core1_rows_lazy`).
struct Wt {
    cw: DeviceBuffer<f32>,
    sa: DeviceBuffer<f32>,
    dt: DeviceBuffer<f32>,
    sn: DeviceBuffer<f32>,
    sc: DeviceBuffer<u16>,
    va: DeviceBuffer<i8>,
}
fn weights(gpu: &GpuDevice) -> Wt {
    let mut r = Rng(0xC1_2027);
    let cw = r.vec(QKV * 4, 0.5);
    let sa: Vec<f32> = (0..NV).map(|_| -0.1 - r.sym(1.0).abs() * 4.0).collect();
    let dt = r.vec(NV, 1.0);
    let sn: Vec<f32> = (0..SK).map(|_| 1.0 + r.sym(0.2)).collect();
    let nsc = HID * VD / 32;
    let sc: Vec<u16> = (0..nsc)
        .map(|_| {
            let e = 5 + ((r.sym(1.0) + 1.0) * 2.0) as u16;
            (e << 10) | ((r.sym(1.0) + 1.0) * 511.0) as u16
        })
        .collect();
    let va: Vec<i8> = (0..HID * VD).map(|_| r.sym(127.0) as i8).collect();
    Wt { cw: up(gpu, &cw), sa: up(gpu, &sa), dt: up(gpu, &dt), sn: up(gpu, &sn), sc: up(gpu, &sc), va: up(gpu, &va) }
}

/// One session of a call: its rows and lazy-log arguments (the engine's `LazyLayer::launch_args` rule).
#[derive(Clone, Copy, Debug)]
struct Case {
    n: usize,
    n_rep: usize,
}
impl Case {
    /// Flip (or pure replay): write_base, log_rd = log 0, log_wr = log 1, log_off 0; else append in log 0.
    fn flip(&self) -> bool {
        self.n == 0 || self.n_rep + self.n > GDN_LAZY_LOG_ROWS
    }
    fn off(&self) -> usize {
        if self.flip() { 0 } else { self.n_rep }
    }
}

/// Host initial state of one session (both paths start from it).
struct Init {
    base: Vec<f32>,
    log: [Vec<f32>; 2],
    conv: Vec<f32>,
}
fn init(r: &mut Rng) -> Init {
    let base = r.vec(SB, 0.05);
    let mut log0 = vec![0f32; LB];
    for row in 0..GDN_LAZY_LOG_ROWS {
        let l = &mut log0[row * LR..(row + 1) * LR];
        for v in l[..NQK * SK].iter_mut() {
            *v = r.sym(0.15);
        }
        for v in l[NQK * SK..NQK * SK + VD].iter_mut() {
            *v = r.sym(1.0);
        }
        for h in 0..NV {
            l[NQK * SK + VD + 2 * h] = 0.6 + 0.4 * r.unit();
            l[NQK * SK + VD + 2 * h + 1] = r.unit();
        }
    }
    let log1 = r.vec(LB, 7.0);
    Init { base, log: [log0, log1], conv: r.vec(CB, 1.0) }
}

/// Device buffers of one session on the batched path.
struct Dev {
    base: DeviceBuffer<f32>,
    fin: DeviceBuffer<f32>,
    log: [DeviceBuffer<f32>; 2],
    conv: DeviceBuffer<f32>,
    /// conv-out of rows 0 .. n-2 (the snapshot slots), then the last row's conv-new.
    co: Vec<DeviceBuffer<f32>>,
}
fn dev(gpu: &GpuDevice, c: &Case) -> Dev {
    Dev {
        base: gpu.alloc::<f32>(SB).unwrap(),
        fin: nan_buf(gpu, SB),
        log: [gpu.alloc::<f32>(LB).unwrap(), gpu.alloc::<f32>(LB).unwrap()],
        conv: gpu.alloc::<f32>(CB).unwrap(),
        co: (0..c.n).map(|_| nan_buf(gpu, CB)).collect(),
    }
}
fn load(d: &Dev, i: &Init) {
    d.base.copy_from_host(&i.base).unwrap();
    d.log[0].copy_from_host(&i.log[0]).unwrap();
    d.log[1].copy_from_host(&i.log[1]).unwrap();
    d.conv.copy_from_host(&i.conv).unwrap();
}

/// Row inputs of all R rows (device + host copies).
struct Rows {
    h: [Vec<f32>; 4],
    d: [DeviceBuffer<f32>; 4],
}
fn rows_in(gpu: &GpuDevice, r: &mut Rng, rows: usize) -> Rows {
    let h = [r.vec(rows * QKV, 2.0), r.vec(rows * NV, 3.0), r.vec(rows * NV, 3.0), r.vec(rows * VD, 3.0)];
    let d = [up(gpu, &h[0]), up(gpu, &h[1]), up(gpu, &h[2]), up(gpu, &h[3])];
    Rows { h, d }
}
const ROW_W: [usize; 4] = [QKV, NV, NV, VD];

struct Outs {
    out: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    part: DeviceBuffer<f32>,
}
fn outs(gpu: &GpuDevice, rows: usize) -> Outs {
    let n = rows.max(1);
    Outs { out: nan_buf(gpu, n * HID), o: nan_buf(gpu, n * NO), part: nan_buf(gpu, n * NPART) }
}

/// The pinned tables of one batched call (kept alive until the call has run).
struct Tabs {
    t: Vec<HostBuffer>,
}
impl Tabs {
    fn p<T>(&self, i: usize) -> *const T {
        self.t[i].as_ptr() as *const T
    }
}
fn tabs(cases: &[Case], devs: &[Dev]) -> Tabs {
    let (mut ci, mut co) = (Vec::<u64>::new(), Vec::<u64>::new());
    let (mut sb, mut sf, mut lr, mut lw) = (Vec::<u64>::new(), Vec::<u64>::new(), Vec::<u64>::new(), Vec::<u64>::new());
    let (mut nr, mut off, mut wb, mut r0) = (Vec::<i32>::new(), Vec::<i32>::new(), Vec::<i32>::new(), vec![0i32]);
    for (c, d) in cases.iter().zip(devs) {
        for t in 0..c.n {
            ci.push(if t == 0 { d.conv.as_ptr() as u64 } else { d.co[t - 1].as_ptr() as u64 });
            co.push(d.co[t].as_ptr() as u64);
        }
        sb.push(d.base.as_ptr() as u64);
        sf.push(d.fin.as_ptr() as u64);
        lr.push(d.log[0].as_ptr() as u64);
        lw.push(d.log[if c.flip() { 1 } else { 0 }].as_ptr() as u64);
        nr.push(c.n_rep as i32);
        off.push(c.off() as i32);
        wb.push(c.flip() as i32);
        r0.push(r0.last().unwrap() + c.n as i32);
    }
    Tabs { t: vec![tab(&ci), tab(&co), tab(&sb), tab(&sf), tab(&lr), tab(&lw), tab(&nr), tab(&off), tab(&wb), tab(&r0)] }
}

/// One batched call over `cases` (tables from [`tabs`]); returns (rc, submit_count delta).
fn call_batch(w: &Wt, x: &Rows, o: &Outs, tb: &Tabs, n_sess: usize, rows: usize) -> (i32, u64) {
    let c0 = submit_count();
    let rc = unsafe {
        laiath_qwen4moe_gdn_core1_rows_lazy_sess(
            x.d[0].as_ptr(), x.d[1].as_ptr(), x.d[2].as_ptr(), x.d[3].as_ptr(), tb.p(0), tb.p(1), tb.p(2), tb.p(3),
            tb.p(4), tb.p(5), tb.p(6), tb.p(7), tb.p(8), tb.p(9), n_sess as i32, w.cw.as_ptr(), w.sa.as_ptr(),
            w.dt.as_ptr(), w.sn.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(), o.out.as_mut_ptr(), o.o.as_mut_ptr(),
            o.part.as_mut_ptr(), rows as i32, NQK as i32, NV as i32, SK as i32, HID as i32,
        )
    };
    let c1 = submit_count();
    (rc, c1 - c0)
}

/// What one session's state looks like after a call (batched readback or single-session oracle).
struct Got {
    out: Vec<f32>,
    o: Vec<f32>,
    part: Vec<f32>,
    co: Vec<Vec<f32>>,
    fin: Vec<f32>,
    base: Vec<f32>,
    log: [Vec<f32>; 2],
}
fn got_batch(c: &Case, d: &Dev, o: &Outs, row0: usize) -> Got {
    let out = rd(&o.out, (row0 + c.n) * HID)[row0 * HID..].to_vec();
    Got {
        out,
        o: rd(&o.o, (row0 + c.n) * NO)[row0 * NO..].to_vec(),
        part: rd(&o.part, (row0 + c.n) * NPART)[row0 * NPART..].to_vec(),
        co: d.co.iter().map(|b| rd(b, CB)).collect(),
        fin: rd(&d.fin, SB),
        base: rd(&d.base, SB),
        log: [rd(&d.log[0], LB), rd(&d.log[1], LB)],
    }
}

/// m = 0 replay of `n` rows of `lg` into `base` (the single-session materialize call).
fn replay(base: &DeviceBuffer<f32>, lg: *const f32, n: usize) {
    let nul = std::ptr::null::<f32>();
    let rc = unsafe {
        laiath_qwen4moe_gdn_core1_rows_lazy(
            nul, nul, nul, nul, std::ptr::null(), std::ptr::null(), base.as_mut_ptr(), std::ptr::null_mut(), lg,
            std::ptr::null_mut(), n as i32, 0, 1, nul, nul, nul, nul, std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0, NQK as i32, NV as i32, SK as i32,
            HID as i32,
        )
    };
    assert_eq!(rc, 0, "replay n={n}");
}

/// The single-session oracle of session `c` (rows row0.. of `x`), from its initial state `i`.
fn oracle(gpu: &GpuDevice, w: &Wt, c: &Case, i: &Init, x: &Rows, row0: usize) -> Got {
    let d = dev(gpu, &Case { n: c.n.max(2), n_rep: c.n_rep });
    load(&d, i);
    let m = c.n.max(2) * (c.n > 0) as usize;
    // Row inputs of this session (n = 1: row 0 twice, the second a dummy).
    let xin: Vec<DeviceBuffer<f32>> = (0..4)
        .map(|k| {
            let wk = ROW_W[k];
            let mut v = Vec::new();
            for t in 0..m.max(1) {
                let src = row0 + t.min(c.n.max(1) - 1);
                if c.n > 0 {
                    v.extend_from_slice(&x.h[k][src * wk..(src + 1) * wk]);
                } else {
                    v.extend(std::iter::repeat(0f32).take(wk));
                }
            }
            up(gpu, &v)
        })
        .collect();
    let o = outs(gpu, m.max(1));
    let scratch_log = nan_buf(gpu, LB);
    let one = c.n == 1;
    let lw = if one { scratch_log.as_mut_ptr() } else { d.log[if c.flip() { 1 } else { 0 }].as_mut_ptr() };
    let off = if one { 0 } else { c.off() };
    let mut ci = [std::ptr::null::<f32>(); GDN_CORE_SESS_ROWS_PER_SESS_MAX];
    let mut co = [std::ptr::null_mut::<f32>(); GDN_CORE_SESS_ROWS_PER_SESS_MAX];
    for t in 0..m {
        ci[t] = if t == 0 { d.conv.as_ptr() } else { d.co[t - 1].as_ptr() };
        co[t] = d.co[t].as_mut_ptr();
    }
    let rc = unsafe {
        laiath_qwen4moe_gdn_core1_rows_lazy(
            xin[0].as_ptr(), xin[1].as_ptr(), xin[2].as_ptr(), xin[3].as_ptr(), ci.as_ptr(), co.as_ptr(),
            d.base.as_mut_ptr(), d.fin.as_mut_ptr(), d.log[0].as_ptr(), lw, c.n_rep as i32, off as i32,
            c.flip() as i32, w.cw.as_ptr(), w.sa.as_ptr(), w.dt.as_ptr(), w.sn.as_ptr(), w.sc.as_ptr(), w.va.as_ptr(),
            o.out.as_mut_ptr(), o.o.as_mut_ptr(), o.part.as_mut_ptr(), m as i32, NQK as i32, NV as i32, SK as i32,
            HID as i32,
        )
    };
    assert_eq!(rc, 0, "oracle {c:?} rc");
    gpu.sync();
    let mut g = Got {
        out: rd(&o.out, c.n * HID),
        o: rd(&o.o, c.n * NO),
        part: rd(&o.part, c.n * NPART),
        co: (0..c.n).map(|t| rd(&d.co[t], CB)).collect(),
        fin: if c.n == 0 { vec![f32::NAN; SB] } else { rd(&d.fin, SB) },
        base: rd(&d.base, SB),
        log: [rd(&d.log[0], LB), rd(&d.log[1], LB)],
    };
    if one {
        // The batched call logs row 0 at row log_off of its log_wr; its final state is the base after the pending
        // rows and that row (replayed from the initial base).
        let lrow = rd(&scratch_log, LR);
        let wi = c.flip() as usize;
        g.log[wi][c.off() * LR..(c.off() + 1) * LR].copy_from_slice(&lrow);
        let scr = up(gpu, &i.base);
        let lg0 = up(gpu, &i.log[0]);
        if c.n_rep > 0 {
            replay(&scr, lg0.as_ptr(), c.n_rep);
        }
        replay(&scr, scratch_log.as_ptr(), 1);
        gpu.sync();
        g.fin = rd(&scr, SB);
    }
    g
}

/// One batched call over `cases` vs the per-session oracle; asserts the submission count.
fn check_call(gpu: &GpuDevice, w: &Wt, cases: &[Case], seed: u64) {
    let rows: usize = cases.iter().map(|c| c.n).sum();
    let mut r = Rng(seed);
    let inits: Vec<Init> = cases.iter().map(|_| init(&mut r)).collect();
    let x = rows_in(gpu, &mut r, rows.max(1));
    let devs: Vec<Dev> = cases.iter().map(|c| dev(gpu, c)).collect();
    for (d, i) in devs.iter().zip(&inits) {
        load(d, i);
    }
    let o = outs(gpu, rows);
    let tb = tabs(cases, &devs);
    let (rc, dc) = call_batch(w, &x, &o, &tb, cases.len(), rows);
    assert_eq!(rc, 0, "M={} R={rows} {cases:?}: rc", cases.len());
    let want_sub = if rows > 0 { GDN_CORE_SESS_SUBMITS } else { 1 };
    assert_eq!(dc, want_sub, "M={} R={rows}: submit_count delta", cases.len());
    gpu.sync();
    let mut row0 = 0;
    for (s, (c, d)) in cases.iter().zip(&devs).enumerate() {
        let a = got_batch(c, d, &o, row0);
        let b = oracle(gpu, w, c, &inits[s], &x, row0);
        let tag = format!("M={} R={rows} sess {s} {c:?} flip={}", cases.len(), c.flip());
        cmp(&format!("{tag} o (K1)"), &a.o, &b.o);
        cmp(&format!("{tag} part (K1)"), &a.part, &b.part);
        cmp(&format!("{tag} out"), &a.out, &b.out);
        for t in 0..c.n {
            cmp(&format!("{tag} conv_out[{t}]"), &a.co[t], &b.co[t]);
        }
        cmp(&format!("{tag} state_final"), &a.fin, &b.fin);
        cmp(&format!("{tag} state_base"), &a.base, &b.base);
        cmp(&format!("{tag} log 0"), &a.log[0], &b.log[0]);
        cmp(&format!("{tag} log 1"), &a.log[1], &b.log[1]);
        row0 += c.n;
    }
    println!("BATCH-GDN-SESS ok M={} R={rows} n={:?} n_rep={:?} submits={dc}", cases.len(),
             cases.iter().map(|c| c.n).collect::<Vec<_>>(), cases.iter().map(|c| c.n_rep).collect::<Vec<_>>());
}

fn ragged(m: usize, seed: u64) -> Vec<Case> {
    let mut r = Rng(seed);
    (0..m).map(|_| Case { n: 1 + r.below(5), n_rep: r.below(8) }).collect()
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_gdn_sess_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!((GDN_CORE_SESS_N_MAX, GDN_CORE_SESS_ROWS_M_MAX, GDN_CORE_SESS_ROWS_PER_SESS_MAX), (16, 80, 8));
    let gpu = GpuDevice::init().expect("GPU init");
    let w = weights(&gpu);
    let c = |n, n_rep| Case { n, n_rep };
    // Both K1 forms (test hook, restored at the end): the default row-loop K1 and the chunked K1
    // (LAIATH_Q4M_GDN1_CHUNK=1; the _sess entry then runs the same chunk body per session).
    let _restore = ChunkRestore(laiath_qwen4moe_gdn_core1_chunk(-1));
    for chunk in [0, 1] {
        laiath_qwen4moe_gdn_core1_chunk(chunk);
        println!("--- K1 form: {} ---", if chunk == 1 { "chunked" } else { "row loop" });
        // M = 1: n_s = 1, 2 (flip: 7 + 2 > 8), 3, 5 (flip), 4 (4 + 4 == 8: no flip).
        for (i, cs) in [vec![c(1, 3)], vec![c(2, 7)], vec![c(3, 0)], vec![c(5, 6)], vec![c(4, 4)], vec![c(1, 0)]]
            .into_iter()
            .enumerate()
        {
            check_call(&gpu, &w, &cs, 0x100 + i as u64);
        }
        check_call(&gpu, &w, &[c(2, 7), c(1, 0)], 0x200);
        // M = 4 with a pure replay session (n_s = 0) and a flip.
        check_call(&gpu, &w, &[c(5, 4), c(0, 5), c(1, 7), c(3, 2)], 0x400);
        check_call(&gpu, &w, &ragged(4, 0x41), 0x401);
        check_call(&gpu, &w, &ragged(8, 0x81), 0x800);
        check_call(&gpu, &w, &ragged(16, 0x161), 0x1600);
        // M = 16, R = 80.
        let full: Vec<Case> = (0..16).map(|s| c(5, s % 8)).collect();
        check_call(&gpu, &w, &full, 0x1650);
        // Every session a pure replay: R = 0, one submission.
        check_call(&gpu, &w, &[c(0, 3), c(0, 8)], 0x10);
    }

    // Refusals: -4 and no submission.
    let cs = [c(3, 1), c(2, 0)];
    let mut r = Rng(0x99);
    let x = rows_in(&gpu, &mut r, 6);
    let o = outs(&gpu, 6);
    let devs: Vec<Dev> = cs.iter().map(|k| dev(&gpu, k)).collect();
    let refuse = |what: &str, tb: &Tabs, n_sess: usize, rows: usize| {
        let (rc, dc) = call_batch(&w, &x, &o, tb, n_sess, rows);
        assert_eq!((rc, dc), (-4, 0), "{what}: want -4 without a submission");
    };
    let ok = tabs(&cs, &devs);
    let (rc, dc) = call_batch(&w, &x, &o, &ok, 2, 5);
    assert_eq!((rc, dc), (0, GDN_CORE_SESS_SUBMITS), "refusal fixture accepted");
    gpu.sync();
    refuse("rows != sess_row0[n_sess]", &ok, 2, 4);
    refuse("n_sess = 0", &ok, 0, 0);
    refuse("n_sess = 17", &ok, 17, 5);
    // Session 1's final state aliased onto session 0's.
    let mut t2 = tabs(&cs, &devs);
    t2.t[3] = tab(&[devs[0].fin.as_ptr() as u64, devs[0].fin.as_ptr() as u64]);
    refuse("state_final shared across sessions", &t2, 2, 5);
    // Session 1 writes its log rows into session 0's base state.
    let mut t3 = tabs(&cs, &devs);
    t3.t[5] = tab(&[devs[0].log[0].as_ptr() as u64, devs[0].base.as_ptr() as u64]);
    refuse("log_wr over another session's state_base", &t3, 2, 5);
    // Session 1's row 0 conv input is session 0's conv-new (written by the same launch).
    let mut t4 = tabs(&cs, &devs);
    t4.t[0] = tab(&[devs[0].conv.as_ptr() as u64, devs[0].co[0].as_ptr() as u64, devs[0].co[1].as_ptr() as u64,
                    devs[0].co[2].as_ptr() as u64, devs[1].co[0].as_ptr() as u64]);
    refuse("conv_in reading another session's conv_out", &t4, 2, 5);
    // Broken row chain inside a session.
    let mut t5 = tabs(&cs, &devs);
    t5.t[0] = tab(&[devs[0].conv.as_ptr() as u64, devs[1].conv.as_ptr() as u64, devs[0].co[1].as_ptr() as u64,
                    devs[1].conv.as_ptr() as u64, devs[1].co[0].as_ptr() as u64]);
    refuse("conv rows not chained", &t5, 2, 5);
    // 9 rows in one session (12-11 S2 KR-K1c raised the cap to 8).
    let mut t6 = tabs(&cs, &devs);
    t6.t[9] = tab(&[0i32, 9, 9]);
    refuse("9 rows in one session", &t6, 2, 9);
    // Pure replay without write_base / without pending rows.
    let mut t7 = tabs(&cs, &devs);
    t7.t[9] = tab(&[0i32, 3, 3]);
    refuse("m = 0 without write_base", &t7, 2, 3);
    // Append into the rows being replayed (log_wr == log_rd, log_off < n_rep).
    let mut t8 = tabs(&cs, &devs);
    t8.t[7] = tab(&[0i32, 0]);
    refuse("log_off < n_rep in the same log", &t8, 2, 5);
    println!("*** PASS batch_gdn_sess_bitident ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_qwen4moe_batch_gdn_sess() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let w = weights(&gpu);
    let mut r = Rng(0x2216);
    let cases: Vec<Case> = (0..16).map(|s| Case { n: 5, n_rep: (s * 3) % 8 }).collect();
    let rows: usize = cases.iter().map(|c| c.n).sum();
    assert_eq!(rows, 80);
    let inits: Vec<Init> = cases.iter().map(|_| init(&mut r)).collect();
    let x = rows_in(&gpu, &mut r, rows);
    let devs: Vec<Dev> = cases.iter().map(|c| dev(&gpu, c)).collect();
    let o = outs(&gpu, rows);
    let tb = tabs(&cases, &devs);
    let _restore = ChunkRestore(laiath_qwen4moe_gdn_core1_chunk(-1));
    for chunk in [0, 1] {
        laiath_qwen4moe_gdn_core1_chunk(chunk);
        r2r_util::assert_r2r_bitexact(2, || {
            for (d, i) in devs.iter().zip(&inits) {
                load(d, i);
            }
            let (rc, dc) = call_batch(&w, &x, &o, &tb, cases.len(), rows);
            assert_eq!((rc, dc), (0, GDN_CORE_SESS_SUBMITS), "r2r call");
            gpu.sync();
            let mut b = bytes_of(&rd(&o.out, rows * HID));
            for d in &devs {
                b.extend(bytes_of(&rd(&d.fin, SB)));
                b.extend(bytes_of(&rd(&d.base, SB)));
                b.extend(bytes_of(&rd(&d.log[0], LB)));
                b.extend(bytes_of(&rd(&d.log[1], LB)));
                for c in &d.co {
                    b.extend(bytes_of(&rd(c, CB)));
                }
            }
            b
        });
    }
    println!("*** PASS r2r_qwen4moe_batch_gdn_sess (M=16 R=80, bit-exact x2, row-loop and chunked K1) ***");
}

// ---------------------------------------------------------------- 12-11 S2 KR-K1c helpers (gpu_qwen4moe_df2b_test.rs)
/// `df2b_sess_bitident_ns8`, GDN part: n_s 6..8 rows per session (the raised `GDN_CORE_SESS_ROWS_PER_SESS_MAX`),
/// alone and in mixed tables (with n_s 1 and pure replay sessions, log flips and in-buffer appends), each call vs
/// the single-session oracle per session, bitwise ([`check_call`]: every output, state and log buffer).
#[allow(dead_code)]
pub(crate) fn df2b_ns8_check(gpu: &GpuDevice) {
    assert_eq!(GDN_CORE_SESS_ROWS_PER_SESS_MAX, 8);
    let w = weights(gpu);
    let c = |n, n_rep| Case { n, n_rep };
    let mut tables: Vec<Vec<Case>> = vec![
        // M = 1: append (6 + 0, 7 + 1, 8 + 0 <= 8) and flip (6 + 3, 7 + 2, 8 + 5 > 8)
        vec![c(6, 0)], vec![c(6, 3)], vec![c(7, 1)], vec![c(7, 2)], vec![c(8, 0)], vec![c(8, 5)],
        vec![c(8, 0), c(8, 3), c(2, 6), c(3, 5)],
        vec![c(1, 0), c(1, 7), c(1, 2), c(1, 4)],
        vec![c(6, 1), c(7, 0), c(8, 7), c(1, 3)],
        vec![c(8, 2), c(0, 5), c(6, 7), c(1, 0)],
        (0..4).map(|s| c(6, 2 * s)).collect(),
        (0..4).map(|s| c(8, 2 * s)).collect(),
        (0..10).map(|s| c(8, s % 8)).collect(), // R = 80
    ];
    let mut r = Rng(0xD2B8);
    for m in [4usize, 8] {
        tables.push((0..m).map(|_| c(1 + r.below(8), r.below(8))).collect());
    }
    for (i, t) in tables.iter().enumerate() {
        check_call(gpu, &w, t, 0xD2B0 + i as u64);
    }
    println!("DF2B-NS8 gdn_core1_rows_lazy_sess ok ({} tables)", tables.len());
}

/// `df2b_budget`, GDN `_sess` row: ONE `_sess` call over sessions of `ns` rows vs the single-session lazy entry
/// once per session on the same buffers (the solo verify's calls), both timed by `tm` (us). Returns (sess, solo).
#[allow(dead_code)]
pub(crate) fn df2b_ns8_time(gpu: &GpuDevice, ns: &[usize], tm: &mut dyn FnMut(&mut dyn FnMut() -> i32) -> f64)
                            -> (f64, f64) {
    let w = weights(gpu);
    let cases: Vec<Case> = ns.iter().map(|&n| Case { n, n_rep: 2 }).collect();
    let rows: usize = ns.iter().sum();
    let mut r = Rng(0x71AE);
    let inits: Vec<Init> = cases.iter().map(|_| init(&mut r)).collect();
    let x = rows_in(gpu, &mut r, rows);
    let devs: Vec<Dev> = cases.iter().map(|c| dev(gpu, c)).collect();
    for (d, i) in devs.iter().zip(&inits) {
        load(d, i);
    }
    let o = outs(gpu, rows);
    let tb = tabs(&cases, &devs);
    let t_sess = tm(&mut || call_batch(&w, &x, &o, &tb, cases.len(), rows).0);
    let mut solo = || -> i32 {
        let (mut row0, mut acc) = (0usize, 0i32);
        for (c, d) in cases.iter().zip(&devs) {
            let mut ci = [std::ptr::null::<f32>(); GDN_CORE_SESS_ROWS_PER_SESS_MAX];
            let mut co = [std::ptr::null_mut::<f32>(); GDN_CORE_SESS_ROWS_PER_SESS_MAX];
            for t in 0..c.n {
                ci[t] = if t == 0 { d.conv.as_ptr() } else { d.co[t - 1].as_ptr() };
                co[t] = d.co[t].as_mut_ptr();
            }
            acc |= unsafe {
                laiath_qwen4moe_gdn_core1_rows_lazy(
                    x.d[0].as_ptr().add(row0 * QKV), x.d[1].as_ptr().add(row0 * NV), x.d[2].as_ptr().add(row0 * NV),
                    x.d[3].as_ptr().add(row0 * VD), ci.as_ptr(), co.as_ptr(), d.base.as_mut_ptr(), d.fin.as_mut_ptr(),
                    d.log[0].as_ptr(), d.log[c.flip() as usize].as_mut_ptr(), c.n_rep as i32, c.off() as i32,
                    c.flip() as i32, w.cw.as_ptr(), w.sa.as_ptr(), w.dt.as_ptr(), w.sn.as_ptr(), w.sc.as_ptr(),
                    w.va.as_ptr(), o.out.as_mut_ptr().add(row0 * HID), o.o.as_mut_ptr().add(row0 * NO),
                    o.part.as_mut_ptr().add(row0 * NPART), c.n as i32, NQK as i32, NV as i32, SK as i32, HID as i32,
                )
            };
            row0 += c.n;
        }
        acc
    };
    let t_solo = tm(&mut solo);
    gpu.sync();
    (t_sess, t_solo)
}
