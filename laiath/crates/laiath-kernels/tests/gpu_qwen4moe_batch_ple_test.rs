// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP batch, KB6: `laiath_ple_mix_rows_snap_sess_f32` (R rows of M sessions, ONE launch) and
//! `laiath_qwen4moe_multi_copy_tab_f32` (device-visible copy tables, cap 1024, ONE launch).
//!
//! `batch_ple_sess_bitident`:
//!  - PLE: real PLE norm / conv weights of `LAIATH_Q4M_GGUF` (the first layer with `ple_conv1d`); session layouts
//!    M in {1, 2, 4, 16}, ragged n_s in 1..=5, R up to 80, the C-BUNDLE conv chain (row 0 reads the live state, row
//!    t > 0 the slot t - 1; row t < n - 1 writes slot t, the last row the live state). ONE batched call; for every
//!    session the x (key), hidden, gate, slots and live state equal `laiath_ple_mix_rows_snap_f32` called on that
//!    session's rows alone with snap = its slots, bitwise (whole buffers compared, NaN-filled slots included, so a
//!    stray write shows). Every batched call raises `submit_count()` by exactly 1 (M in {1, 2, 4, 16}); bad args
//!    (overlap, R = 81, null entry) return -4 without a submission.
//!  - multi_copy_tab: cnt in {1, 31, 496, 1024} ragged arrays (tails, PLE-size arrays); destination ==
//!    `laiath_qwen4moe_multi_copy_f32` per entry (reference run in 40-entry chunks), bitwise over the whole buffer
//!    (gaps included) and == the host source; one submission per call; overlaps -> -4 without a submission; shared
//!    src ranges accepted.
//!
//! `r2r_qwen4moe_batch_ple_sess`: the PLE entry at R = 80 (16 x 5) and multi_copy_tab at cnt = 496, each run twice
//! (inputs re-uploaded because the live states are updated in place; outputs never cleared between runs).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips). Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_batch_ple_test -- --include-ignored <name> --exact --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice, HostBuffer};
use laiath_kernels::ple::{
    laiath_ple_mix_rows_snap_f32, laiath_ple_mix_rows_snap_sess_f32, laiath_ple_mix_rrow_f32, PLE_MIX_RROW_ROWS_MAX,
    PLE_MIX_RROW_SESS_ROWS_MAX, PLE_MIX_SESS_ROWS_MAX, ple_mix_snap_max,
};
use laiath_kernels::qwen4moe_verify_commit::{
    laiath_qwen4moe_multi_copy_f32, laiath_qwen4moe_multi_copy_tab_f32, MULTI_COPY_MAX, MULTI_COPY_TAB_MAX,
};
use laiath_kernels::submit_count;
use laiath_model::gguf::GgufFile;
use laiath_test_macros::laiath_test;

/// The two tests share the process-wide submit counter: run them one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const EPS: f32 = 1e-6;
const DT_F32: u32 = 0;
const DT_F16: u32 = 1;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn unit(s: &mut u64) -> f32 {
    (lcg(s) >> 40) as f32 / (1u64 << 24) as f32
}
fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn rd<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h[..n]).unwrap();
    h
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|i| {
            let u = unit(&mut s) - 0.5;
            if i % 389 == 17 { 0.0 } else if i % 701 == 3 { 30.0 * u } else { scale * u }
        })
        .collect()
}
fn cmp(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if bits(got) != bits(want) {
        let i = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
        panic!("{what}: element {i} got {} ({:#x}) want {} ({:#x})", got[i], got[i].to_bits(), want[i], want[i].to_bits());
    }
}
/// One call's submission count: `f` returns the rc, which must be `rc`; the counter must rise by `want`.
fn counted(name: &str, rc_want: i32, want: u64, f: impl FnOnce() -> i32) {
    let c0 = submit_count();
    let rc = f();
    let c1 = submit_count();
    assert_eq!(rc, rc_want, "{name}: rc");
    assert_eq!(c1 - c0, want, "{name}: submit_count delta");
}
/// Write `v` (pointer-sized or i32 items) into a pinned host buffer at byte offset `off`.
fn hb_put<T: Copy>(hb: &HostBuffer, off: usize, v: &[T]) {
    unsafe {
        hb.write(off, std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)));
    }
}

// ---------------------------------------------------------------- PLE weights (GGUF)
struct Ple {
    nk: DeviceBuffer<f32>,
    nq: DeviceBuffer<f32>,
    nc: DeviceBuffer<f32>,
    cw: DeviceBuffer<u16>,
    s: usize,
    d: usize,
    k: usize,
    dil: usize,
}
impl Ple {
    fn c(&self) -> usize {
        self.s * self.d
    }
    fn h(&self) -> usize {
        (self.k - 1) * self.dil
    }
}

fn read_raw(gguf: &GgufFile, name: &str, nbytes: usize) -> (u32, Vec<u8>) {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    (t.dtype, b)
}
fn load_ple(gpu: &GpuDevice) -> Ple {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let arch = gguf.get_str("general.architecture").expect("general.architecture").to_string();
    let k = gguf.get_u32(&format!("{arch}.ple.conv_kernel")).expect("ple.conv_kernel") as usize;
    let dil = gguf.get_u32(&format!("{arch}.ple.ngram_size")).expect("ple.ngram_size") as usize;
    let d = gguf.get_u32(&format!("{arch}.embedding_length")).expect("embedding_length") as usize;
    let s = gguf.get_u32(&format!("{arch}.hyper_connection.count")).map(|v| v as usize).unwrap_or(4);
    let l = (0..128)
        .find(|l| gguf.tensor_info(&format!("blk.{l}.ple_conv1d.weight")).is_some())
        .expect("no PLE layer in the GGUF");
    let c = s * d;
    let f32s = |name: &str| -> Vec<f32> {
        let (dt, b) = read_raw(&gguf, &format!("blk.{l}.{name}.weight"), c * 4);
        assert_eq!(dt, DT_F32, "{name} dtype");
        b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
    };
    let (nk, nq, nc) = (f32s("ple_norm_key"), f32s("ple_norm_query"), f32s("ple_norm_conv"));
    let (dt, cb) = read_raw(&gguf, &format!("blk.{l}.ple_conv1d.weight"), c * k * 2);
    assert_eq!(dt, DT_F16, "ple_conv1d dtype");
    let cw: Vec<u16> = cb.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect();
    println!("BATCH-PLE layer={l} arch={arch} S={s} D={d} K={k} dil={dil} H={} ({path})", (k - 1) * dil);
    assert!(k >= 2 && dil >= 1 && (k - 1) * dil <= 32);
    Ple { nk: up(gpu, &nk), nq: up(gpu, &nq), nc: up(gpu, &nc), cw: up(gpu, &cw), s, d, k, dil }
}

// ---------------------------------------------------------------- PLE case
/// Device state of one layout `ns` (rows per session): batched buffers and the solo-reference buffers.
struct PleCase {
    ns: Vec<usize>,
    r: usize,
    key0: Vec<f32>,
    hid0: Vec<f32>,
    live0: Vec<f32>,
    val: DeviceBuffer<f32>,
    // batched
    key: DeviceBuffer<f32>,
    hid: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    live: DeviceBuffer<f32>,  // [M, C*H]
    slots: DeviceBuffer<f32>, // [R, C*H]: slot of row r (r not the session's last row)
    tab: HostBuffer,          // conv_in [R] ptrs, conv_out [R] ptrs
    cin_v: Vec<*const f32>,   // the same tables in plain host memory (laiath_ple_mix_rrow_f32)
    cout_v: Vec<*mut f32>,
}
impl PleCase {
    fn new(gpu: &GpuDevice, p: &Ple, ns: &[usize], seed: u64) -> PleCase {
        let (c, h, d, s) = (p.c(), p.h(), p.d, p.s);
        let r: usize = ns.iter().sum();
        let m = ns.len();
        let key0 = rand_vec(r * c, seed, 2.0);
        let hid0 = rand_vec(r * c, seed ^ 0x55, 1.5);
        let val0 = rand_vec(r * d, seed ^ 0xaa, 1.0);
        let live0 = rand_vec(m * c * h, seed ^ 0x3c, 0.8);
        let pc = PleCase {
            ns: ns.to_vec(),
            r,
            val: up(gpu, &val0),
            key: up(gpu, &key0),
            hid: up(gpu, &hid0),
            gate: up(gpu, &vec![f32::NAN; r * s]),
            live: up(gpu, &live0),
            slots: up(gpu, &vec![f32::NAN; r * c * h]),
            tab: HostBuffer::new(2 * r * std::mem::size_of::<usize>()).unwrap(),
            key0,
            hid0,
            live0,
            cin_v: Vec::new(),
            cout_v: Vec::new(),
        };
        let mut pc = pc;
        let (mut cin, mut cout) = (Vec::with_capacity(r), Vec::with_capacity(r));
        let mut r0 = 0;
        for (si, &n) in ns.iter().enumerate() {
            let live = unsafe { pc.live.as_mut_ptr().add(si * c * h) };
            for t in 0..n {
                let slot = |rr: usize| unsafe { pc.slots.as_mut_ptr().add(rr * c * h) };
                cin.push(if t == 0 { live as *const f32 } else { slot(r0 + t - 1) as *const f32 });
                cout.push(if t + 1 < n { slot(r0 + t) } else { live });
            }
            r0 += n;
        }
        hb_put(&pc.tab, 0, &cin);
        hb_put(&pc.tab, r * std::mem::size_of::<usize>(), &cout);
        pc.cin_v = cin;
        pc.cout_v = cout;
        pc
    }
    fn cin(&self) -> *const *const f32 {
        self.tab.as_ptr() as *const *const f32
    }
    fn cout(&self) -> *const *mut f32 {
        unsafe { self.tab.as_ptr().add(self.r * std::mem::size_of::<usize>()) as *const *mut f32 }
    }
    /// Re-upload the inputs the call updates in place (key -> x, hidden, live states).
    fn reset_inputs(&self) {
        self.key.copy_from_host(&self.key0).unwrap();
        self.hid.copy_from_host(&self.hid0).unwrap();
        self.live.copy_from_host(&self.live0).unwrap();
    }
    fn batched(&self, p: &Ple) -> i32 {
        unsafe {
            laiath_ple_mix_rows_snap_sess_f32(
                self.key.as_mut_ptr(), self.val.as_ptr(), self.hid.as_mut_ptr(), p.nk.as_ptr(), p.nq.as_ptr(),
                p.nc.as_ptr(), p.cw.as_ptr(), self.cin(), self.cout(), self.gate.as_mut_ptr(), self.r as i32,
                p.s as i32, p.d as i32, p.k as i32, p.dil as i32, EPS,
            )
        }
    }
    /// 12-11 S2 KR-K1c: the R-row entry on the same buffers, tables in plain host memory.
    fn rrow(&self, p: &Ple) -> i32 {
        unsafe {
            laiath_ple_mix_rrow_f32(
                self.key.as_mut_ptr(), self.val.as_ptr(), self.hid.as_mut_ptr(), p.nk.as_ptr(), p.nq.as_ptr(),
                p.nc.as_ptr(), p.cw.as_ptr(), self.cin_v.as_ptr(), self.cout_v.as_ptr(), self.gate.as_mut_ptr(),
                self.r as i32, p.s as i32, p.d as i32, p.k as i32, p.dil as i32, EPS,
            )
        }
    }
    /// All batched outputs as bytes (hidden, x, gate, live, slots).
    fn out_bytes(&self, p: &Ple) -> Vec<u8> {
        let (c, h) = (p.c(), p.h());
        let mut v = bytes_f32(&rd(&self.hid, self.r * c));
        v.extend(bytes_f32(&rd(&self.key, self.r * c)));
        v.extend(bytes_f32(&rd(&self.gate, self.r * p.s)));
        v.extend(bytes_f32(&rd(&self.live, self.ns.len() * c * h)));
        v.extend(bytes_f32(&rd(&self.slots, self.r * c * h)));
        v
    }
}

/// One layout: ONE batched call (1 submission) vs the solo entry per session on separate buffers.
fn ple_layout(gpu: &GpuDevice, p: &Ple, ns: &[usize], seed: u64) {
    ple_layout_e(gpu, p, ns, seed, false)
}

/// [`ple_layout`] for the `_sess` entry (`rrow = false`) or the 12-11 S2 KR-K1c R-row entry (`rrow = true`).
fn ple_layout_e(gpu: &GpuDevice, p: &Ple, ns: &[usize], seed: u64, rrow: bool) {
    let (c, h, s) = (p.c(), p.h(), p.s);
    let pc = PleCase::new(gpu, p, ns, seed);
    let (r, m) = (pc.r, ns.len());
    let name = format!("{} M={m} R={r} ns={ns:?}", if rrow { "ple_rrow" } else { "ple_sess" });
    counted(&name, 0, 1, || if rrow { pc.rrow(p) } else { pc.batched(p) });

    // Solo reference: same inputs on separate buffers, one laiath_ple_mix_rows_snap_f32 per session.
    let key_r = up(gpu, &pc.key0);
    let hid_r = up(gpu, &pc.hid0);
    let gate_r = up(gpu, &vec![f32::NAN; r * s]);
    let live_r = up(gpu, &pc.live0);
    let slots_r = up(gpu, &vec![f32::NAN; r * c * h]);
    let mut r0 = 0;
    for (si, &n) in ns.iter().enumerate() {
        let snaps: Vec<*mut f32> = (0..n - 1).map(|t| unsafe { slots_r.as_mut_ptr().add((r0 + t) * c * h) }).collect();
        let rc = unsafe {
            laiath_ple_mix_rows_snap_f32(
                key_r.as_mut_ptr().add(r0 * c), pc.val.as_ptr().add(r0 * p.d), hid_r.as_mut_ptr().add(r0 * c),
                p.nk.as_ptr(), p.nq.as_ptr(), p.nc.as_ptr(), p.cw.as_ptr(), live_r.as_mut_ptr().add(si * c * h),
                gate_r.as_mut_ptr().add(r0 * s), n as i32, s as i32, p.d as i32, p.k as i32, p.dil as i32, EPS, &snaps,
            )
        };
        assert_eq!(rc, 0, "{name}: solo session {si} rc");
        r0 += n;
    }
    cmp(&format!("{name} x (key)"), &rd(&pc.key, r * c), &rd(&key_r, r * c));
    cmp(&format!("{name} hidden"), &rd(&pc.hid, r * c), &rd(&hid_r, r * c));
    cmp(&format!("{name} gate"), &rd(&pc.gate, r * s), &rd(&gate_r, r * s));
    cmp(&format!("{name} live states"), &rd(&pc.live, m * c * h), &rd(&live_r, m * c * h));
    cmp(&format!("{name} slots"), &rd(&pc.slots, r * c * h), &rd(&slots_r, r * c * h));
    // The call did something: hidden changed and the live states advanced.
    assert_ne!(bits(&rd(&pc.hid, r * c)), bits(&pc.hid0), "{name}: hidden unchanged");
    assert_ne!(bits(&rd(&pc.live, m * c * h)), bits(&pc.live0), "{name}: live states unchanged");
    println!("BATCH-PLE ok {name}");
}

/// Bad arguments: -4 and no submission.
fn ple_bad_args(gpu: &GpuDevice, p: &Ple) {
    let pc = PleCase::new(gpu, p, &[2, 3], 0xbad);
    let ps = std::mem::size_of::<usize>();
    let call = |pc: &PleCase, r: i32| unsafe {
        laiath_ple_mix_rows_snap_sess_f32(
            pc.key.as_mut_ptr(), pc.val.as_ptr(), pc.hid.as_mut_ptr(), p.nk.as_ptr(), p.nq.as_ptr(), p.nc.as_ptr(),
            p.cw.as_ptr(), pc.cin(), pc.cout(), pc.gate.as_mut_ptr(), r, p.s as i32, p.d as i32, p.k as i32,
            p.dil as i32, EPS,
        )
    };
    counted("ple_sess R=81", -4, 0, || call(&pc, PLE_MIX_SESS_ROWS_MAX as i32 + 1));
    counted("ple_sess R=0", -4, 0, || call(&pc, 0));
    // conv_out[0] (a slot) onto key_x: write ranges overlap.
    let good0: usize = unsafe { *(pc.tab.as_ptr().add(5 * ps) as *const usize) };
    hb_put(&pc.tab, 5 * ps, &[pc.key.as_mut_ptr() as usize]);
    counted("ple_sess conv_out onto key_x", -4, 0, || call(&pc, 5));
    hb_put(&pc.tab, 5 * ps, &[good0]);
    // conv_in[0] (session 0's old state) onto conv_out[3] (a slot session 1 writes): a chain reads another write.
    let in0: usize = unsafe { *(pc.tab.as_ptr() as *const usize) };
    let out3: usize = unsafe { *(pc.tab.as_ptr().add(8 * ps) as *const usize) };
    hb_put(&pc.tab, 0, &[out3]);
    counted("ple_sess old state onto another chain's slot", -4, 0, || call(&pc, 5));
    hb_put(&pc.tab, 0, &[in0]);
    // A null entry.
    hb_put(&pc.tab, 5 * ps, &[0usize]);
    counted("ple_sess null conv_out", -4, 0, || call(&pc, 5));
    hb_put(&pc.tab, 5 * ps, &[good0]);
    counted("ple_sess restored table", 0, 1, || call(&pc, 5));
    let _ = rd(&pc.hid, 1); // drain the queue before the buffers drop
    println!("BATCH-PLE ok bad args");
}

// ---------------------------------------------------------------- multi_copy_tab case
struct CopyCase {
    off: Vec<usize>,
    n: Vec<i32>,
    total: usize,
    src0: Vec<f32>,
    src: DeviceBuffer<f32>,
    dst: DeviceBuffer<f32>,
    dst_ref: DeviceBuffer<f32>,
    tab: HostBuffer, // src ptrs [cap], dst ptrs [cap], n [cap]
}
const TAB_SRC: usize = 0;
const TAB_DST: usize = MULTI_COPY_TAB_MAX * 8;
const TAB_N: usize = 2 * MULTI_COPY_TAB_MAX * 8;
const TAB_BYTES: usize = TAB_N + MULTI_COPY_TAB_MAX * 4;

impl CopyCase {
    fn new(gpu: &GpuDevice, cnt: usize, seed: u64) -> CopyCase {
        let mut s = seed;
        // Ragged sizes: the restore sizes (GDN conv 24576, PLE conv 73728) every 31st entry, chunk multiples,
        // 1-element and tail arrays otherwise.
        let n: Vec<i32> = (0..cnt)
            .map(|i| match i % 31 {
                30 => 73728,
                7 => 24576,
                11 => 256,
                13 => 1,
                _ => 1 + (lcg(&mut s) % 3000) as i32,
            })
            .collect();
        let mut off = Vec::with_capacity(cnt);
        let mut at = 4; // leading gap
        for &v in &n {
            off.push(at);
            at += (v as usize).div_ceil(4) * 4 + 4; // 16 B aligned, 4-float gap
        }
        let total = at;
        let src0 = rand_vec(total, seed ^ 0x77, 3.0);
        let fill = vec![f32::from_bits(0x7fc0_beef); total];
        let cc = CopyCase {
            off,
            n,
            total,
            src: up(gpu, &src0),
            dst: up(gpu, &fill),
            dst_ref: up(gpu, &fill),
            tab: HostBuffer::new(TAB_BYTES).unwrap(),
            src0,
        };
        cc.write_tab(&cc.dst);
        cc
    }
    fn ptrs(&self, base: &DeviceBuffer<f32>) -> Vec<usize> {
        self.off.iter().map(|&o| unsafe { base.as_mut_ptr().add(o) } as usize).collect()
    }
    fn write_tab(&self, dst: &DeviceBuffer<f32>) {
        hb_put(&self.tab, TAB_SRC, &self.ptrs(&self.src));
        hb_put(&self.tab, TAB_DST, &self.ptrs(dst));
        hb_put(&self.tab, TAB_N, &self.n);
    }
    fn call(&self, cnt: usize) -> i32 {
        let b = self.tab.as_ptr();
        unsafe {
            laiath_qwen4moe_multi_copy_tab_f32(
                b.add(TAB_SRC) as *const *const f32, b.add(TAB_DST) as *const *mut f32, b.add(TAB_N) as *const i32,
                cnt as i32,
            )
        }
    }
}

fn copy_tab_case(gpu: &GpuDevice, cnt: usize) {
    let cc = CopyCase::new(gpu, cnt, 0x1234 + cnt as u64);
    let name = format!("multi_copy_tab cnt={cnt}");
    counted(&name, 0, 1, || cc.call(cnt));
    // Reference: multi_copy_f32 per entry, in chunks of its 40-entry cap.
    let (sp, dp) = (cc.ptrs(&cc.src), cc.ptrs(&cc.dst_ref));
    for lo in (0..cnt).step_by(MULTI_COPY_MAX) {
        let hi = (lo + MULTI_COPY_MAX).min(cnt);
        let srcs: Vec<*const f32> = sp[lo..hi].iter().map(|&p| p as *const f32).collect();
        let dsts: Vec<*mut f32> = dp[lo..hi].iter().map(|&p| p as *mut f32).collect();
        let rc = unsafe { laiath_qwen4moe_multi_copy_f32(&srcs, &dsts, &cc.n[lo..hi]) };
        assert_eq!(rc, 0, "{name}: reference multi_copy_f32 rc");
    }
    let got = rd(&cc.dst, cc.total);
    cmp(&format!("{name} vs multi_copy_f32"), &got, &rd(&cc.dst_ref, cc.total));
    for i in 0..cnt {
        let (o, n) = (cc.off[i], cc.n[i] as usize);
        cmp(&format!("{name} entry {i} vs host src"), &got[o..o + n], &cc.src0[o..o + n]);
    }
    println!("BATCH-PLE ok {name} ({} f32)", cc.n.iter().map(|&v| v as i64).sum::<i64>());
}

fn copy_tab_bad_args(gpu: &GpuDevice) {
    let cc = CopyCase::new(gpu, 8, 0xc0de);
    counted("multi_copy_tab cnt=0", -4, 0, || cc.call(0));
    counted("multi_copy_tab cnt=1025", -4, 0, || cc.call(MULTI_COPY_TAB_MAX + 1));
    let d = cc.ptrs(&cc.dst);
    let s = cc.ptrs(&cc.src);
    // dst[1] starts inside dst[0] (n[0] > 4 forced).
    hb_put(&cc.tab, TAB_N, &[64i32]);
    hb_put(&cc.tab, TAB_DST + 8, &[d[0] + 16]);
    counted("multi_copy_tab dst-dst overlap", -4, 0, || cc.call(8));
    // dst[1] onto src[5].
    hb_put(&cc.tab, TAB_DST + 8, &[s[5]]);
    counted("multi_copy_tab dst-src overlap", -4, 0, || cc.call(8));
    // dst[1] onto its own src.
    hb_put(&cc.tab, TAB_DST + 8, &[s[1]]);
    counted("multi_copy_tab dst onto own src", -4, 0, || cc.call(8));
    // Not 16 B aligned.
    hb_put(&cc.tab, TAB_DST + 8, &[d[1] + 4]);
    counted("multi_copy_tab misaligned", -4, 0, || cc.call(8));
    // Shared src ranges are allowed (only read).
    hb_put(&cc.tab, TAB_N, &cc.n[..1]);
    hb_put(&cc.tab, TAB_DST + 8, &[d[1]]);
    hb_put(&cc.tab, TAB_SRC + 8, &[s[0]]);
    counted("multi_copy_tab shared src", 0, 1, || cc.call(8));
    // n <= 0.
    hb_put(&cc.tab, TAB_N + 4, &[0i32]);
    counted("multi_copy_tab n=0", -4, 0, || cc.call(8));
    let _ = rd(&cc.dst, 1); // drain the queue before the buffers drop
    println!("BATCH-PLE ok multi_copy_tab bad args");
}

const LAYOUTS: [&[usize]; 7] = [
    &[5],
    &[1],
    &[3, 1],
    &[2, 5, 1, 4],
    &[1, 5, 3, 2, 4, 5, 1, 1, 5, 2, 3, 4, 5, 1, 2, 3],
    &[5; 16],
    &[1; 16],
];

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_ple_sess_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    assert_eq!(PLE_MIX_SESS_ROWS_MAX, 80);
    assert_eq!(MULTI_COPY_TAB_MAX, 1024);
    let p = load_ple(&gpu);
    for (i, ns) in LAYOUTS.iter().enumerate() {
        assert!(ns.iter().sum::<usize>() <= 80 && ns.iter().all(|&n| (1..=5).contains(&n)));
        ple_layout(&gpu, &p, ns, 0x9e37 + i as u64);
    }
    ple_bad_args(&gpu, &p);
    for cnt in [1usize, 31, 496, 1024] {
        copy_tab_case(&gpu, cnt);
    }
    copy_tab_bad_args(&gpu);
    println!("*** PASS batch_ple_sess_bitident (PLE layouts {LAYOUTS:?}; multi_copy_tab cnt 1/31/496/1024) ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_qwen4moe_batch_ple_sess() {
    use r2r_util::assert_r2r_bitexact;
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let p = load_ple(&gpu);
    let pc = PleCase::new(&gpu, &p, &[5; 16], 0x2f2);
    assert_eq!(pc.r, 80);
    assert_r2r_bitexact(2, || {
        pc.reset_inputs(); // inputs only: gate and slots are never cleared between runs
        assert_eq!(pc.batched(&p), 0, "ple_sess R=80 rc");
        pc.out_bytes(&p)
    });
    println!("BATCH-PLE r2r ok ple_sess R=80");
    let cc = CopyCase::new(&gpu, 496, 0x496);
    assert_r2r_bitexact(2, || {
        assert_eq!(cc.call(496), 0, "multi_copy_tab cnt=496 rc");
        bytes_f32(&rd(&cc.dst, cc.total))
    });
    println!("BATCH-PLE r2r ok multi_copy_tab cnt=496");
    println!("*** PASS r2r_qwen4moe_batch_ple_sess ***");
}

// ---------------------------------------------------------------- 12-11 S2 KR-K1c helpers (gpu_qwen4moe_df2b_test.rs)
/// Ragged session sizes (each 1..=8) summing to `r`: the sizes 8, 3, 5, 1, 7, 2, 6, 4 in turn, the last one cut.
#[allow(dead_code)]
pub(crate) fn df2b_ragged(r: usize) -> Vec<usize> {
    let pat = [8usize, 3, 5, 1, 7, 2, 6, 4];
    let (mut v, mut left, mut i) = (Vec::new(), r, 0);
    while left > 0 {
        let n = pat[i % pat.len()].min(left);
        v.push(n);
        left -= n;
        i += 1;
    }
    v
}

/// `df2b_sess_bitident_ns8`, PLE part: `laiath_ple_mix_rows_snap_sess_f32` with n_s 6..8 (chains of up to 8 rows)
/// vs the solo `laiath_ple_mix_rows_snap_f32` per session with up to 7 snapshot slots (the raised
/// `ple_mix_snap_max()`), bitwise over every output buffer ([`ple_layout`]).
#[allow(dead_code)]
pub(crate) fn df2b_ns8_check(gpu: &GpuDevice) {
    assert_eq!(ple_mix_snap_max(), 7);
    let p = load_ple(gpu);
    let layouts: [&[usize]; 7] = [&[6], &[7], &[8], &[8, 8, 2, 3], &[6, 6, 6, 6], &[8, 8, 8, 8], &[6, 7, 8, 1, 5, 8, 2]];
    for (i, ns) in layouts.iter().enumerate() {
        ple_layout(gpu, &p, ns, 0xD2B8 + i as u64);
    }
    println!("DF2B-NS8 ple_mix_rows_snap_sess ok (layouts {layouts:?})");
}

/// `df2b_rrow_bitident`, PLE part: `laiath_ple_mix_rrow_f32` (tables in plain host memory) at every R in 1..=32
/// (ragged sessions of 1..=8 rows) and the named tables N=1 {1}, N=1 {8}, N=4 {1,1,1,1}, {8,8,2,3}, 4x4, 4x8: ONE
/// submission per call and every output equal to the solo entry per session, bitwise ([`ple_layout_e`]); then the
/// refusals (-4, no submission): R = 0, R = 33, a 9-row chain, a null entry, conv_out onto key_x, an old state
/// onto another chain's slot.
#[allow(dead_code)]
pub(crate) fn df2b_rrow_check(gpu: &GpuDevice) {
    assert_eq!((PLE_MIX_RROW_ROWS_MAX, PLE_MIX_RROW_SESS_ROWS_MAX), (32, 8));
    let p = load_ple(gpu);
    let named: [&[usize]; 6] = [&[1], &[8], &[1, 1, 1, 1], &[8, 8, 2, 3], &[4, 4, 4, 4], &[8, 8, 8, 8]];
    for (i, ns) in named.iter().enumerate() {
        ple_layout_e(gpu, &p, ns, 0xE2B0 + i as u64, true);
    }
    for r in 1..=PLE_MIX_RROW_ROWS_MAX {
        ple_layout_e(gpu, &p, &df2b_ragged(r), 0xE300 + r as u64, true);
    }
    // Refusals.
    let pc = PleCase::new(gpu, &p, &[2, 3], 0xbad1);
    let call = |pc: &PleCase, cin: &[*const f32], cout: &[*mut f32], r: i32| unsafe {
        laiath_ple_mix_rrow_f32(
            pc.key.as_mut_ptr(), pc.val.as_ptr(), pc.hid.as_mut_ptr(), p.nk.as_ptr(), p.nq.as_ptr(), p.nc.as_ptr(),
            p.cw.as_ptr(), cin.as_ptr(), cout.as_ptr(), pc.gate.as_mut_ptr(), r, p.s as i32, p.d as i32, p.k as i32,
            p.dil as i32, EPS,
        )
    };
    let (cin, cout) = (pc.cin_v.clone(), pc.cout_v.clone());
    counted("ple_rrow R=0", -4, 0, || call(&pc, &cin, &cout, 0));
    let big = PleCase::new(gpu, &p, &[8, 8, 8, 8, 1], 0xbad2);
    counted("ple_rrow R=33", -4, 0, || call(&big, &big.cin_v, &big.cout_v, 33));
    let long = PleCase::new(gpu, &p, &[9, 2], 0xbad3);
    counted("ple_rrow 9-row chain", -4, 0, || call(&long, &long.cin_v, &long.cout_v, 11));
    let mut bad = cout.clone();
    bad[4] = std::ptr::null_mut();
    counted("ple_rrow null conv_out", -4, 0, || call(&pc, &cin, &bad, 5));
    let mut bad = cout.clone();
    bad[0] = pc.key.as_mut_ptr();
    counted("ple_rrow conv_out onto key_x", -4, 0, || call(&pc, &cin, &bad, 5));
    let mut badi = cin.clone();
    badi[0] = cout[3] as *const f32;
    counted("ple_rrow old state onto another chain's slot", -4, 0, || call(&pc, &badi, &cout, 5));
    counted("ple_rrow restored table", 0, 1, || call(&pc, &cin, &cout, 5));
    let _ = rd(&pc.hid, 1);
    println!("DF2B-RROW ple_mix_rrow ok (named {named:?}, R 1..=32, refusals)");
}

/// `df2b_budget`, PLE row: ONE `laiath_ple_mix_rrow_f32` over sessions of `ns` rows vs the solo
/// `laiath_ple_mix_rows_snap_f32` once per session on separate buffers, timed by `tm` (us). Returns (rrow, solo).
#[allow(dead_code)]
pub(crate) fn df2b_rrow_time(gpu: &GpuDevice, ns: &[usize], tm: &mut dyn FnMut(&mut dyn FnMut() -> i32) -> f64)
                             -> (f64, f64) {
    let p = load_ple(gpu);
    let (c, h, s) = (p.c(), p.h(), p.s);
    let pc = PleCase::new(gpu, &p, ns, 0x71AE);
    let r = pc.r;
    let t_rrow = tm(&mut || pc.rrow(&p));
    let key_r = up(gpu, &pc.key0);
    let hid_r = up(gpu, &pc.hid0);
    let gate_r = up(gpu, &vec![0f32; r * s]);
    let live_r = up(gpu, &pc.live0);
    let slots_r = up(gpu, &vec![0f32; r * c * h]);
    let t_solo = tm(&mut || {
        let (mut r0, mut acc) = (0usize, 0i32);
        for (si, &n) in ns.iter().enumerate() {
            let snaps: Vec<*mut f32> = (0..n - 1).map(|t| unsafe { slots_r.as_mut_ptr().add((r0 + t) * c * h) }).collect();
            acc |= unsafe {
                laiath_ple_mix_rows_snap_f32(
                    key_r.as_mut_ptr().add(r0 * c), pc.val.as_ptr().add(r0 * p.d), hid_r.as_mut_ptr().add(r0 * c),
                    p.nk.as_ptr(), p.nq.as_ptr(), p.nc.as_ptr(), p.cw.as_ptr(), live_r.as_mut_ptr().add(si * c * h),
                    gate_r.as_mut_ptr().add(r0 * s), n as i32, s as i32, p.d as i32, p.k as i32, p.dil as i32, EPS,
                    &snaps)
            };
            r0 += n;
        }
        acc
    });
    let _ = rd(&hid_r, 1);
    (t_rrow, t_solo)
}

/// R2R of `laiath_ple_mix_rrow_f32` at R = 32 (4 x 8) and the ragged R = 31: two runs each (inputs re-uploaded,
/// gate and slots never cleared between runs), every output byte equal (`tests/r2r_util.rs`).
#[allow(dead_code)]
pub(crate) fn df2b_rrow_r2r(gpu: &GpuDevice) {
    let p = load_ple(gpu);
    for ns in [vec![8usize; 4], df2b_ragged(31)] {
        let pc = PleCase::new(gpu, &p, &ns, 0x2f3);
        r2r_util::assert_r2r_bitexact(2, || {
            pc.reset_inputs();
            assert_eq!(pc.rrow(&p), 0, "ple_rrow {ns:?} rc");
            pc.out_bytes(&p)
        });
        println!("R2R-DF2B ple_mix_rrow ns={ns:?} ok");
    }
}
