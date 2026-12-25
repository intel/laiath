// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-CPU routed-expert math FFI (10-20 WP-C1; plan §3.2 §C1/§C4/§C6).
//!
//! `#[repr(C)]` mirrors of `cpu/cpu_expert.h` (layout test on both sides) and the
//! single-thread `laiath_cpu_expert_eval` entry. The C++ TU needs AVX2 + FMA + F16C +
//! AVX-VNNI: call [`isa_ok`] before any call into it.

/// Number of plane pointers per expert slot (`expert_plane_offsets` order).
pub const CPUEXP_NPLANES: usize = 13;
/// Down dtype ids (same numbering as the engine / GGUF: Q5_K = 13, Q6_K = 14).
pub const DT_Q5K: u32 = 13;
pub const DT_Q6K: u32 = 14;
/// Numerics flag: 0 = int8 (Q8_K activations), 1 = f32.
pub const NUM_INT8: u32 = 0;
pub const NUM_F32: u32 = 1;

/// §C1 window descriptor header. Followed in memory by `Slot[cap_slots]` then `f32 x[seq_cap * hidden]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuExpDescHdr {
    pub seq: u32,
    pub n_slots: u32,
    pub seq_len: u32,
    pub hidden: u32,
    pub ff: u32,
    pub down_dtype: u32,
    pub numerics: u32,
    pub cap_slots: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuExpSlot {
    pub tok: u32,
    pub j: u32,
    pub expert: u32,
    pub weight: f32,
    pub planes: [u64; CPUEXP_NPLANES],
}

/// §C1 result header; `f32 y[seq_cap * hidden]` follows.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuExpResult {
    pub done_seq: u32,
    pub n_rows: u32,
}

unsafe extern "C" {
    fn laiath_cpu_expert_eval(desc: *const CpuExpDescHdr, y: *mut f32) -> i32;
    fn laiath_cpu_expert_layout(out8: *mut u64);
    fn laiath_cpu_expert_pool_start(cpus: *const i32, n: i32, numerics: u32) -> i32;
    fn laiath_cpu_expert_pool_arm(desc2: *const *mut CpuExpDescHdr, res2: *const *mut CpuExpResult, seq: u32) -> i32;
    fn laiath_cpu_expert_pool_stats(out: *mut CpuExpPoolStats) -> i32;
    fn laiath_cpu_expert_pool_bound(out: *mut i32, cap: i32) -> i32;
    fn laiath_cpu_expert_pool_phases(out: *mut CpuExpWorkerPhase, cap: i32) -> i32;
    fn laiath_cpu_expert_pool_idle() -> i32;
    fn laiath_cpu_expert_pool_hold(on: i32);
    fn laiath_cpu_expert_pool_stop();
    fn laiath_cpu_expert_bench_read(p: *const u8, bytes: u64, threads: i32, passes: i32, cpus: *const i32) -> f64;
}

/// Pool counters (mirror of `CpuExpPoolStats` in `cpu/cpu_expert.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuExpPoolStats {
    pub windows: u64,
    pub experts: u64,
    pub ns_all: u64,
    pub windows_m1: u64,
    pub experts_m1: u64,
    pub ns_m1: u64,
    pub parks: u64,
    pub wakes: u64,
    pub invalid: u64,
    pub workers: u32,
    pub armed_seq: u32,
    pub done_seq: u32,
}

pub use crate::cpu_expert_phase::{CpuExpPhase, CpuExpWorkerPhase};

/// Start the pinned worker pool (`cpus` = logical CPU ids, one worker each; worker 0 leads). Returns after every
/// worker pinned itself and read its affinity back ([`pool_bound`]). Err = C++ return code.
pub fn pool_start(cpus: &[i32], numerics: u32) -> Result<(), i32> {
    assert!(isa_ok(), "cpu expert pool needs avx2+fma+f16c+avxvnni");
    let rc = unsafe { laiath_cpu_expert_pool_start(cpus.as_ptr(), cpus.len() as i32, numerics) };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

/// Publish window `seq` for the two parity buffers (`[p0, p1]`, parity = `seq & 1`). The producer writes
/// `desc[seq & 1].seq = seq` LAST (release / system-scope fence for the GPU export kernel).
///
/// # Safety
/// Buffers must stay valid and laid out per `cpu/cpu_expert.h` until the pool is stopped or idle.
pub unsafe fn pool_arm(desc: [*mut CpuExpDescHdr; 2], res: [*mut CpuExpResult; 2], seq: u32) -> Result<(), i32> {
    let rc = laiath_cpu_expert_pool_arm(desc.as_ptr(), res.as_ptr(), seq);
    if rc == 0 { Ok(()) } else { Err(rc) }
}

pub fn pool_stats() -> Option<CpuExpPoolStats> {
    let mut s = CpuExpPoolStats::default();
    (unsafe { laiath_cpu_expert_pool_stats(&mut s) } == 0).then_some(s)
}

/// Per-worker bound CPU read back after pinning (-1 = not exactly one CPU).
pub fn pool_bound() -> Vec<i32> {
    let mut v = vec![-1i32; 64];
    let n = unsafe { laiath_cpu_expert_pool_bound(v.as_mut_ptr(), 64) };
    v.truncate(n.max(0) as usize);
    v
}

/// Per-worker phase snapshot for the deadline-miss MOMENT rows; empty when the pool is not started.
/// Own entry: `pool_stats` runs every window (a 64-entry array there adds a copy per window) and `pool_bound` is a
/// startup readback with another meaning.
#[cfg(feature = "sycl")]
pub fn pool_phases() -> Vec<CpuExpWorkerPhase> {
    let mut v = vec![CpuExpWorkerPhase::default(); 64];
    let n = unsafe { laiath_cpu_expert_pool_phases(v.as_mut_ptr(), 64) };
    v.truncate(n.max(0) as usize);
    v
}

/// True when every armed window has stored its `done_seq` (or none was armed).
pub fn pool_idle() -> bool {
    unsafe { laiath_cpu_expert_pool_idle() != 0 }
}

/// Test only: workers wait at the start of a window while set.
pub fn pool_hold(on: bool) {
    unsafe { laiath_cpu_expert_pool_hold(on as i32) }
}

pub fn pool_stop() {
    unsafe { laiath_cpu_expert_pool_stop() }
}

/// True when the CPU supports every ISA extension the C++ TU is compiled with.
pub fn isa_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // `avxvnni` is not accepted by is_x86_feature_detected! on the pinned rustc (1.88):
        // read CPUID.(EAX=7,ECX=1):EAX bit 4 directly. avx2 above already proved OS YMM support.
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
            && unsafe { __cpuid(0).eax >= 7 && (__cpuid_count(7, 1).eax & (1 << 4)) != 0 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// C++-side layout probe: `[sizeof(Hdr), sizeof(Slot), offsetof(Slot,weight), offsetof(Slot,planes),
/// sizeof(Result), sizeof(Q8K), NPLANES, MAXM]`.
pub fn cpp_layout() -> [u64; 8] {
    let mut out = [0u64; 8];
    unsafe { laiath_cpu_expert_layout(out.as_mut_ptr()) };
    out
}

/// Single-thread evaluation of one window (tests / V10 CPU_VS_GPU rows). `desc` points at a
/// buffer laid out as header | `cap_slots` slots | x; `y` must hold `seq_len * hidden` floats
/// and is overwritten with the §C4 result.
///
/// # Safety
/// `desc` must point to a fully initialised window buffer of the layout above; every plane
/// pointer in the first `n_slots` slots must be valid for the expert's plane sizes.
pub unsafe fn cpu_expert_eval(desc: *const CpuExpDescHdr, y: &mut [f32]) -> Result<(), i32> {
    assert!(isa_ok(), "cpu_expert_eval needs avx2+fma+f16c+avxvnni");
    let hdr = &*desc;
    assert!(y.len() >= hdr.seq_len as usize * hdr.hidden as usize);
    let rc = laiath_cpu_expert_eval(desc, y.as_mut_ptr());
    if rc == 0 { Ok(()) } else { Err(rc) }
}

/// Streaming read bandwidth in GB/s (best of `passes`) of `[p, p+bytes)` by `threads` threads pinned to `cpus`
/// (one per thread, or empty = unpinned). PINNED_READ row.
///
/// # Safety
/// `p` must be readable for `bytes` bytes.
pub unsafe fn bench_read(p: *const u8, bytes: usize, threads: usize, passes: usize, cpus: &[i32]) -> f64 {
    assert!(cpus.is_empty() || cpus.len() >= threads);
    let c = if cpus.is_empty() { std::ptr::null() } else { cpus.as_ptr() };
    laiath_cpu_expert_bench_read(p, bytes as u64, threads as i32, passes as i32, c)
}
