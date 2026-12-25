// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! dGPU SMoE CPU-expert null-slot skip (10-20 WP-Kb, plan §3.2 §C2, DA-2) and the
//! host-signalled Level Zero event feasibility bench (plan §3.6, D15).
//!
//! NULL_SKIP: the decode/MTP-verify scattered kernels (gate/up fused Q4_K
//! `_scattered_m`, Q5_K and Q6_K down `_scattered_m`) on synthetic SOA experts at
//! the Qwen3.6-35B-A3B shapes. A slot whose plane pointers are null (the CPU
//! export's contract) must produce exactly +0.0 rows, every other row must equal
//! the no-null run byte-for-byte, and a null slot whose other planes (and down
//! input row) point at poison (NaN) must still read nothing. Output buffers carry
//! sentinel guard bands. The no-null run is repeated (run-to-run determinism) and
//! its output hash is printed (SCATTERED_REF_HASH) for a base-vs-HEAD comparison.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test --offline -p laiath-kernels --features sycl \
//!     --test moe_null_skip_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m,
    laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m,
    laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m,
};
use laiath_kernels::gpu::{raw_free_tracked, raw_malloc_device_only, raw_memcpy_d2h, raw_memcpy_h2d, GpuDevice};

// Qwen3.6-35B-A3B expert shapes: gate/up 512x2048 Q4_K, down 2048x512 (Q5_K / Q6_K).
const HIDDEN: usize = 2048;
const FF: usize = 512;
const N_USED: usize = 8;
const N_EXPERTS: usize = 4;
const NB: usize = HIDDEN * FF / 256; // blocks per matrix (gate, up, down alike)
const SENTINEL: u8 = 0xA5;
const GUARD: usize = 64 * 1024;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn fill(&mut self, dst: &mut [u8]) {
        for c in dst.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
    /// Finite positive normal f16 bits, magnitude 2^-7 .. 2^-5.
    fn half(&mut self) -> [u8; 2] {
        let e = 8 + (self.next() % 3) as u16;
        let m = (self.next() & 0x3FF) as u16;
        ((e << 10) | m).to_le_bytes()
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect()
    }
}

fn dev_alloc(n: usize) -> *mut u8 {
    let p = raw_malloc_device_only(n);
    assert!(!p.is_null(), "raw_malloc_device_only({n}) returned null");
    p
}
fn h2d(dst: *mut u8, src: &[u8]) {
    assert_eq!(raw_memcpy_h2d(dst, src.as_ptr(), src.len()), 0, "raw_memcpy_h2d");
}
fn d2h(src: *const u8, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    assert_eq!(raw_memcpy_d2h(v.as_mut_ptr(), src, n), 0, "raw_memcpy_d2h");
    v
}
fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

/// Plane byte sizes of one expert: gate d,dmin,sc,qs; up d,dmin,sc,qs; then down.
/// `half` marks f16 planes (filled with finite halves).
fn planes(down_dtype: u32) -> Vec<(usize, bool)> {
    let mut v = Vec::new();
    for _ in 0..2 {
        v.extend([(NB * 2, true), (NB * 2, true), (NB * 12, false), (NB * 128, false)]);
    }
    match down_dtype {
        13 => v.extend([(NB * 2, true), (NB * 2, true), (NB * 12, false), (NB * 32, false), (NB * 128, false)]),
        14 => v.extend([(NB * 128, false), (NB * 64, false), (NB * 16, false), (NB * 2, true)]),
        _ => unreachable!(),
    }
    v
}

struct Dev(*mut u8, usize);
impl Drop for Dev {
    fn drop(&mut self) { raw_free_tracked(self.0, self.1) }
}

/// Synthetic experts + per-plane device pointers.
struct Experts {
    _bufs: Vec<Dev>,
    ptr: Vec<Vec<u64>>, // [expert][plane]
    poison: Dev,
}
impl Experts {
    fn new(down_dtype: u32, rng: &mut Rng) -> Self {
        let pl = planes(down_dtype);
        let mut bufs = Vec::new();
        let mut ptr = Vec::new();
        for _ in 0..N_EXPERTS {
            let mut row = Vec::new();
            for &(len, is_half) in &pl {
                let mut b = vec![0u8; len];
                if is_half {
                    for c in b.chunks_exact_mut(2) { c.copy_from_slice(&rng.half()); }
                } else {
                    rng.fill(&mut b);
                }
                let d = dev_alloc(len);
                h2d(d, &b);
                row.push(d as u64);
                bufs.push(Dev(d, len));
            }
            ptr.push(row);
        }
        let plen = NB * 128;
        let p = dev_alloc(plen);
        h2d(p, &vec![0xFFu8; plen]); // f16 0xFFFF = NaN: any read poisons the row
        Experts { _bufs: bufs, ptr, poison: Dev(p, plen) }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// every slot resolved (today's path)
    Ref,
    /// masked slots: all planes null (the export contract)
    AllNull,
    /// masked slots: test-point plane null, every other plane -> poison, down input row NaN
    Poison,
}

fn expert_of(slot: usize) -> usize { (slot * 5 + 1) % N_EXPERTS }
fn masked(slot: usize) -> bool { slot % 3 == 1 }

/// Index of the plane each kernel tests for null (gate/up: gate d = plane 0;
/// Q5_K down: d = plane 8; Q6_K down: ql = plane 8).
const TEST_PLANE_GU: usize = 0;
const TEST_PLANE_DOWN: usize = 8;

struct Out {
    act: Vec<u8>,  // guards included
    down: Vec<u8>, // guards included
}

fn launch(gpu: &GpuDevice, ex: &Experts, down_dtype: u32, m: usize, x: &[f32], mode: Mode, act_in: Option<&[u8]>) -> Out {
    let n_slots = m * N_USED;
    let n_planes = planes(down_dtype).len();
    // resolved pointer arrays (device), plane-major like the engine's resolved arrays
    let mut host = vec![vec![0u64; n_slots]; n_planes];
    for s in 0..n_slots {
        for p in 0..n_planes {
            let real = ex.ptr[expert_of(s)][p];
            host[p][s] = match mode {
                Mode::Ref => real,
                _ if !masked(s) => real,
                Mode::AllNull => 0,
                Mode::Poison => {
                    if p == TEST_PLANE_GU || p == TEST_PLANE_DOWN { 0 } else { ex.poison.0 as u64 }
                }
            };
        }
    }
    let arrs: Vec<Dev> = host
        .iter()
        .map(|v| {
            let d = dev_alloc(n_slots * 8);
            h2d(d, as_bytes(v));
            Dev(d, n_slots * 8)
        })
        .collect();
    let a = |p: usize| arrs[p].0 as *const *const u8;

    let x_dev = Dev(dev_alloc(x.len() * 4), x.len() * 4);
    h2d(x_dev.0, as_bytes(x));
    let act_bytes = n_slots * FF * 4;
    let down_bytes = n_slots * HIDDEN * 4;
    let act = Dev(dev_alloc(GUARD + act_bytes + GUARD), GUARD + act_bytes + GUARD);
    let down = Dev(dev_alloc(GUARD + down_bytes + GUARD), GUARD + down_bytes + GUARD);
    h2d(act.0, &vec![SENTINEL; act.1]);
    h2d(down.0, &vec![SENTINEL; down.1]);
    let act_p = unsafe { act.0.add(GUARD) } as *mut f32;
    let down_p = unsafe { down.0.add(GUARD) } as *mut f32;
    gpu.sync();

    let rc = unsafe {
        laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m(
            a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7),
            x_dev.0 as *const f32, act_p, FF as i32, HIDDEN as i32, N_USED as i32, m as i32,
        )
    };
    assert_eq!(rc, 0, "gate/up scattered_m");
    gpu.sync();
    let act_out = d2h(act.0, act.1);
    // Poison mode: the down input is the gate/up output with every masked slot's row NaN.
    if let Some(inp) = act_in {
        h2d(act_p as *mut u8, inp);
        gpu.sync();
    }
    let down_in = act_p as *const f32;
    let rc = unsafe {
        match down_dtype {
            13 => laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m(
                a(8), a(9), a(10), a(11), a(12), down_in, down_p, HIDDEN as i32, FF as i32, N_USED as i32, m as i32,
            ),
            14 => laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(
                a(8), a(9), a(10), a(11), down_in, down_p, HIDDEN as i32, FF as i32, N_USED as i32, m as i32,
            ),
            _ => unreachable!(),
        }
    };
    assert_eq!(rc, 0, "down scattered_m");
    gpu.sync();
    let down_out = d2h(down.0, down.1);
    Out { act: act_out, down: down_out }
}

fn guards_ok(b: &[u8]) -> bool {
    b[..GUARD].iter().all(|&x| x == SENTINEL) && b[b.len() - GUARD..].iter().all(|&x| x == SENTINEL)
}
fn body(b: &[u8]) -> &[u8] { &b[GUARD..b.len() - GUARD] }

#[derive(Default)]
struct Tally { null_rows_bad: usize, nonnull_bad: usize, poisoned: usize, guards_bad: usize, r2r_bad: usize, rows: usize }

/// Compare a null-mode output against the reference: masked slot rows must be +0.0 bits,
/// every other row byte-identical. Returns (bad null rows, bad non-null rows).
fn compare(got: &[u8], want: &[u8], row_len: usize, n_slots: usize) -> (usize, usize) {
    let (g, w) = (u32s(body(got)), u32s(body(want)));
    let (mut zb, mut nb) = (0, 0);
    for s in 0..n_slots {
        let r = s * row_len..(s + 1) * row_len;
        if masked(s) {
            zb += g[r].iter().filter(|&&v| v != 0).count();
        } else if g[r.clone()] != w[r] {
            nb += 1;
        }
    }
    (zb, nb)
}

fn run_dtype(gpu: &GpuDevice, down_dtype: u32, t: &mut Tally, hashes: &mut Vec<String>) {
    let mut rng = Rng::new(0x5EED_0000 + down_dtype as u64);
    let ex = Experts::new(down_dtype, &mut rng);
    for m in [1usize, 3] {
        let n_slots = m * N_USED;
        let x = rng.f32s(m * HIDDEN);
        let r1 = launch(gpu, &ex, down_dtype, m, &x, Mode::Ref, None);
        let r2 = launch(gpu, &ex, down_dtype, m, &x, Mode::Ref, None);
        if r1.act != r2.act || r1.down != r2.down { t.r2r_bad += 1; }
        assert!(u32s(body(&r1.down)).iter().any(|&v| v != 0), "reference down output all zero");
        assert!(f32_finite(body(&r1.down)), "reference down output not finite");
        hashes.push(format!("d{down_dtype}m{m}=act:{:016x},down:{:016x}", fnv(body(&r1.act)), fnv(body(&r1.down))));

        let n = launch(gpu, &ex, down_dtype, m, &x, Mode::AllNull, None);
        for b in [&r1.act, &r1.down, &n.act, &n.down] { if !guards_ok(b) { t.guards_bad += 1; } }
        let (za, na) = compare(&n.act, &r1.act, FF, n_slots);
        let (zd, nd) = compare(&n.down, &r1.down, HIDDEN, n_slots);
        let allnull_bad = za + zd;
        let mut nonnull_bad = na + nd;
        t.null_rows_bad += allnull_bad;

        // Poison: gate/up output of the null run with masked rows set to NaN as the down input.
        let mut poisoned_in = body(&n.act).to_vec();
        for s in (0..n_slots).filter(|&s| masked(s)) {
            poisoned_in[s * FF * 4..(s + 1) * FF * 4].fill(0xFF);
        }
        let p = launch(gpu, &ex, down_dtype, m, &x, Mode::Poison, Some(&poisoned_in));
        for b in [&p.act, &p.down] { if !guards_ok(b) { t.guards_bad += 1; } }
        let (za, na) = compare(&p.act, &r1.act, FF, n_slots);
        let (zd, nd) = compare(&p.down, &r1.down, HIDDEN, n_slots);
        t.poisoned += za + zd;
        nonnull_bad += na + nd;
        t.nonnull_bad += nonnull_bad;
        t.rows += n_slots * (FF + HIDDEN);
        println!(
            "[LAIATH] NULL_SKIP_CASE dtype={down_dtype} m={m} slots={n_slots} null_slots={} allnull_zero_bad={allnull_bad} poison_zero_bad={} nonnull_bad={nonnull_bad}",
            (0..n_slots).filter(|&s| masked(s)).count(), za + zd
        );
    }
}

fn f32_finite(b: &[u8]) -> bool {
    u32s(b).iter().all(|&v| f32::from_bits(v).is_finite())
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn null_slot_skip_scattered_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut t = Tally::default();
    let mut hashes = Vec::new();
    for dt in [13u32, 14] {
        run_dtype(&gpu, dt, &mut t, &mut hashes);
    }
    println!("[LAIATH] SCATTERED_REF_HASH {}", hashes.join(" "));
    let ok = t.null_rows_bad == 0 && t.nonnull_bad == 0 && t.poisoned == 0 && t.guards_bad == 0 && t.r2r_bad == 0;
    println!(
        "[LAIATH] NULL_SKIP dtypes=q5k,q6k null_rows_zero={} nonnull_bitexact={} poisoned_reads={} ok={} guards_bad={} r2r_bad={} rows={}",
        (t.null_rows_bad == 0) as u8, (t.nonnull_bad == 0) as u8, t.poisoned, ok as u8, t.guards_bad, t.r2r_bad, t.rows
    );
    assert!(ok, "NULL_SKIP failed");
}

/// Reference-only run (no null slot) printing SCATTERED_REF_HASH: used to prove the
/// default path is byte-identical between the base kernel and the skip kernel.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn scattered_m_reference_hash() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut hashes = Vec::new();
    for dt in [13u32, 14] {
        let mut rng = Rng::new(0x5EED_0000 + dt as u64);
        let ex = Experts::new(dt, &mut rng);
        for m in [1usize, 3] {
            let x = rng.f32s(m * HIDDEN);
            let r = launch(&gpu, &ex, dt, m, &x, Mode::Ref, None);
            assert!(guards_ok(&r.act) && guards_ok(&r.down), "guard band overwritten");
            hashes.push(format!("d{dt}m{m}=act:{:016x},down:{:016x}", fnv(body(&r.act)), fnv(body(&r.down))));
        }
    }
    println!("[LAIATH] SCATTERED_REF_HASH {}", hashes.join(" "));
}

// ------------------------------------------- qwen4moe Q4_K offload experts null record (12-16 WP-S1q6, C-NULL)

/// Synthetic C-PTR Q4_K-band records (Q4_K gate/up SOA + Q5_K down SOA) for `laiath_qwen4moe_moe_q4k_experts`.
mod q4m {
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
    pub const K: usize = 8;
    pub const FFN: usize = 512;
    pub const HIDDEN: usize = 2048;
    const NB: usize = 4096;
    const REC_UP: usize = NB * 144;
    const REC_DOWN: usize = 2 * REC_UP;
    const REC_BYTES: usize = REC_DOWN + NB * 176;
    pub const POISON: u32 = 0x7fa5_a5a5;

    pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    }
    pub fn bits(b: &DeviceBuffer<f32>, n: usize) -> Vec<u32> {
        let mut h = vec![0.0f32; n];
        b.copy_to_host(&mut h).unwrap();
        h.iter().map(|v| v.to_bits()).collect()
    }
    /// One record: random bytes, d / dmin planes of each matrix replaced by small positive f16 scales.
    pub fn record(rng: &mut super::Rng) -> Vec<u8> {
        let mut r = vec![0u8; REC_BYTES];
        rng.fill(&mut r);
        for base in [0, REC_UP, REC_DOWN] {
            for c in r[base..base + NB * 4].chunks_exact_mut(2) {
                let s = (rng.next() % 1000) as f32 * 7e-6 + 1e-3;
                c.copy_from_slice(&half::f16::from_f32(s).to_le_bytes());
            }
        }
        r
    }
}

/// C-NULL null-record row (task 12-16-qwen4-cpu-expert-enable WP-S1q6, red-team RT-17): the qwen4moe Q4_K offload
/// experts kernel with null entries in the record table (CPU slots). Tables for m = 1..5, including m = 3 rows where
/// an expert repeats across rows and inside a row with only one of its entries null, plus a table whose every
/// entry is a separate copy (distinct addresses). Each null run must equal, bit for bit, the full table with the
/// null slots' weights set to 0 (out and every non-null act slot), leave act of every null slot at its poison
/// value (nothing written), repeat bit-identically, and a table with no null entry must repeat bit-identically.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_q4k_experts_null_record_row() {
    use q4m::*;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x0004_C0DE);
    const NREC: usize = 12;
    let recs: Vec<Vec<u8>> = (0..NREC).map(|_| record(&mut rng)).collect();
    let dev: Vec<_> = recs.iter().map(|r| up(&gpu, r)).collect();
    let copies: Vec<_> = recs.iter().map(|r| up(&gpu, r)).collect(); // second address of every record
    let sd_sc: Vec<u16> = (0..HIDDEN * FFN / 32).map(|_| half::f16::from_f32(2e-3).to_bits()).collect();
    let mut va = vec![0u8; HIDDEN * FFN];
    rng.fill(&mut va);
    let sd_va: Vec<i8> = va.into_iter().map(|b| b as i8).collect();
    let (dsc, dva) = (up(&gpu, &sd_sc), up(&gpu, &sd_va));
    // (name, idx rows, null pairs). Pair p = row * 8 + slot.
    let cases: Vec<(&str, Vec<[i32; 8]>, Vec<usize>)> = vec![
        ("m1", vec![[0, 1, 2, 3, 4, 5, 6, 7]], vec![0, 7]),
        ("m2-shared", vec![[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]], vec![2, 13]), // expert 2 null in row 0 only
        ("m3-rt17", vec![[5, 1, 2, 3, 4, 0, 6, 7], [8, 5, 9, 10, 11, 1, 2, 3], [5, 5, 9, 1, 2, 6, 0, 4]],
         vec![0, 16, 10, 21]), // expert 5: (0,0) null, (1,1) owner, (2,0) null, (2,1) covered; expert 9: (1,2) null
        ("m3-later-null", vec![[0, 1, 2, 3, 4, 5, 6, 7], [3, 8, 9, 10, 11, 0, 1, 2], [3, 3, 9, 1, 2, 6, 0, 4]],
         vec![8, 17]), // expert 3: owner (0,3) valid, (1,0) null, (2,0) valid, (2,1) null
        ("m4", vec![[0, 1, 2, 3, 4, 5, 6, 7]; 4], vec![1, 9, 17, 25, 30]),
        ("m5-row-all-null", vec![[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 0, 1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11],
                                 [1, 3, 5, 7, 9, 11, 0, 2], [11, 10, 9, 8, 7, 6, 5, 4]], (16..24).chain([3, 33]).collect()),
    ];
    let (hd, ff, ne, k) = (HIDDEN as i32, FFN as i32, 256, K as i32);
    let mut rows = 0;
    for (name, idx_rows, nulls) in cases {
        let m = idx_rows.len();
        let idx: Vec<i32> = idx_rows.concat();
        let null: Vec<bool> = (0..m * K).map(|p| nulls.contains(&p)).collect();
        let wgt: Vec<f32> = (0..m * K).map(|_| 0.05 + (rng.next() % 1000) as f32 * 2e-4).collect();
        let wz: Vec<f32> = wgt.iter().zip(&null).map(|(&w, &n)| if n { 0.0 } else { w }).collect();
        let xr = rng.f32s(m * HIDDEN);
        let sha: Vec<f32> = rng.f32s(m * FFN).iter().map(|v| 0.1 * v).collect();
        let ssc: Vec<f32> = (0..m).map(|r| 0.25 + 0.1 * r as f32).collect();
        let (didx, dxr, dsha, dssc) = (up(&gpu, &idx), up(&gpu, &xr), up(&gpu, &sha), up(&gpu, &ssc));
        // mode 0: null table + wgt; 1: full table + zero-weight wgt; 2: null table on per-record copies; 3: full table.
        let run = |mode: usize| -> (Vec<u32>, Vec<u32>) {
            let tab: Vec<u64> = (0..m * K).map(|p| {
                if null[p] && mode != 1 && mode != 3 { 0 }
                else if mode == 2 { copies[idx[p] as usize].as_ptr() as u64 }
                else { dev[idx[p] as usize].as_ptr() as u64 }
            }).collect();
            let dtab = up(&gpu, &tab);
            let dwgt = up(&gpu, if mode == 1 { &wz } else { &wgt });
            let dout = up(&gpu, &vec![f32::from_bits(POISON); m * HIDDEN]);
            let dact = up(&gpu, &vec![f32::from_bits(POISON); m * K * FFN]);
            let rc = unsafe {
                laiath_kernels::qwen4moe::laiath_qwen4moe_moe_q4k_experts(
                    dtab.as_ptr() as *const *const u8, dsc.as_ptr(), dva.as_ptr(), dout.as_mut_ptr(), didx.as_ptr(),
                    dwgt.as_ptr(), dact.as_mut_ptr(), dsha.as_ptr(), dssc.as_ptr(), dxr.as_ptr(), hd, ff, ne, k, m as i32)
            };
            assert_eq!(rc, 0, "{name}: experts rc mode {mode}");
            gpu.sync();
            (bits(&dout, m * HIDDEN), bits(&dact, m * K * FFN))
        };
        let (out_n, act_n) = run(0);
        let (out_z, act_z) = run(1);
        let (out_c, act_c) = run(2);
        let (out_n2, act_n2) = run(0);
        let (out_f, act_f) = run(3);
        let (out_f2, act_f2) = run(3);
        assert!(out_n.iter().all(|&v| f32::from_bits(v).is_finite()), "{name}: non-finite output");
        assert!(out_n == out_z, "{name}: null run != zero-weight reference ({} of {} differ)",
                out_n.iter().zip(&out_z).filter(|(a, b)| a != b).count(), out_n.len());
        assert!(out_n == out_n2 && act_n == act_n2, "{name}: null run not R2R bit-equal");
        assert!(out_n == out_c && act_n == act_c, "{name}: per-record copies differ");
        assert!(out_f == out_f2 && act_f == act_f2, "{name}: no-null run not R2R bit-equal");
        for p in 0..m * K {
            let (a, az) = (&act_n[p * FFN..(p + 1) * FFN], &act_z[p * FFN..(p + 1) * FFN]);
            if null[p] {
                assert!(a.iter().all(|&v| v == POISON), "{name}: act of null pair {p} written");
            } else {
                assert!(a == az, "{name}: act of pair {p} differs from the zero-weight reference");
            }
        }
        rows += m;
        println!("[LAIATH] Q4M_NULL_REC case={name} m={m} nulls={} bitexact_vs_zero_weight=1 null_act_untouched=1 r2r=1", nulls.len());
    }
    println!("[LAIATH] Q4M_NULL_REC ok=1 rows={rows}");
}

// ---------------------------------------------------------------- HOSTSIG (plan §3.6)

#[repr(C)]
struct HostSigResult {
    trips: i32,
    hang: i32,
    early: i32,
    interop_ok: i32,
    dev_wait_us: f64,
    host_join_us: f64,
    dev_wait_p50_us: f64,
    host_join_p50_us: f64,
    reason: [u8; 64],
}

unsafe extern "C" {
    // sycl/gpu_runtime.cpp, test-only entry (not in ffi.h / gpu.rs, plan §7).
    fn laiath_test_hostsig_bench(trips: i32, out: *mut HostSigResult) -> i32;
}

const HOSTSIG_TRIPS: i32 = 10_000;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier,cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hostsig_feasibility_bench() {
    let _gpu = GpuDevice::init().expect("GPU init");
    let mut r: HostSigResult = unsafe { std::mem::zeroed() };
    let rc = unsafe { laiath_test_hostsig_bench(HOSTSIG_TRIPS, &mut r) };
    assert_eq!(rc, 0, "laiath_test_hostsig_bench rc");
    let reason_end = r.reason.iter().position(|&b| b == 0).unwrap_or(r.reason.len());
    let reason = String::from_utf8_lossy(&r.reason[..reason_end]).replace(' ', "_");
    let feasible = r.interop_ok == 1
        && r.trips >= HOSTSIG_TRIPS
        && r.hang == 0
        && r.early == 0
        && r.dev_wait_us <= r.host_join_us;
    let dev = if r.interop_ok == 1 && r.trips > 0 { format!("{:.2}", r.dev_wait_us) } else { "na".to_string() };
    let trips = if r.interop_ok == 1 { r.trips } else { 0 };
    println!(
        "[LAIATH] HOSTSIG trips={trips} hang={} dev_wait_us={dev} host_join_us={:.2} feasible={} early={} dev_wait_p50_us={:.2} host_join_p50_us={:.2} reason={reason}",
        r.hang, r.host_join_us, feasible as u8, r.early, r.dev_wait_p50_us, r.host_join_p50_us
    );
    if _gpu.platform_kind() == laiath_kernels::gpu::PlatformKind::IntegratedUMA {
        println!("[LAIATH] HOSTSIG BLOCKED platform=igpu reason=host-join-latency hang={} host_join_p50_us={:.2} (feature dropped, docs/features/feature-registry.yaml:1068)", r.hang, r.host_join_p50_us);
    } else {
        assert_eq!(r.hang, 0, "HOSTSIG: a host-signalled wait hung ({reason})");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
