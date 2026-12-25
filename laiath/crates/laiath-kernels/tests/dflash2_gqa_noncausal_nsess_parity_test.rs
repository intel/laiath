// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DFlash2 N-session NON-CAUSAL GQA draft-attention parity harness
//! (`laiath_esimd_gqa_noncausal_nsess_lgrf`,
//! `sycl/sdp_gqa_noncausal_nsess_lgrf.cpp`).
//!
//! Shape under test = the DFlash2 draft (ADR-009 A5/A6): `n_q_heads=32`,
//! `n_kv_heads=8` (GQA ratio 4), `head_dim=128`, `seq_q` = draft width (<= 8,
//! `dflash.block_size=8`), non-causal within the union-slice window
//! (`sliding_window=2048`, so `kv_len_win <= 2055`).
//!
//! THREE independent gates, deliberately layered so no single one can carry a
//! false PASS:
//!
//!   P1 `noncausal_nsess_batch_bitexact_vs_sequential`  — BIT-EXACT.
//!       The batching contract itself: N-session batched output must be
//!       bit-for-bit identical to N sequential `n_sessions=1` calls. The
//!       kernel's threads are (session, q_head) with no SLM, no atomics and no
//!       barriers, so anything less than bit-exact means the session axis is
//!       aliasing. A tolerance gate cannot catch a dropped/duplicated session.
//!
//!   P2 `noncausal_nsess_vs_cpu_f64_ref`               — vs f64 CPU ground truth.
//!       Independent of every GPU kernel. Same f64 reference used by
//!       `gpu_attention_noncausal_test.rs` (replicated per this repo's
//!       per-file duplication convention for test helpers), fed the identical
//!       bf16-ROUNDED inputs so the comparison isolates kernel error from
//!       quantization error.
//!
//!   P3 `noncausal_nsess_vs_onednn_production_kernel`  — vs the kernel it replaces.
//!       Cross-check against `laiath_gqa_attention_noncausal` (the oneDNN
//!       3-launch path currently called per session at
//!       `drafts/dflash.rs:2104`) on byte-identical inputs. Catches a layout
//!       or GQA-expansion misinterpretation that both P1 (self-consistent) and
//!       a loose P2 could miss, and runs at the FULL production `kv_len_win`
//!       (2055) where the f64 reference is too slow to be practical.
//!
//! Tolerance for P2/P3: `cossim >= 0.9999` and `rel = max_abs/|ref|_inf <=
//! 5e-3`. Rationale: both this kernel and the oneDNN path cast the softmax
//! probabilities to bf16 before the P.V matmul, so ~1 bf16 ULP (~0.39% rel) is
//! the intrinsic floor; `gpu_attention_noncausal_test.rs` gates the same
//! pipeline at 5e-3 abs+rel and measures ~2.5e-3. Do NOT loosen further — a
//! larger error means a real kernel bug, not bf16.
//!
//! R2R determinism (DPAS/doubleGRF gate) lives in
//! `gpu_r2r_determinism_test.rs::r2r_dflash2_gqa_noncausal_nsess_seqq8_n4`,
//! not here.
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test dflash2_gqa_noncausal_nsess_parity_test -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated
// kernel unit tests (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 +
// marker-vocabulary-spec §6.6 Case-B convention).

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

// `GpuDevice` wraps a process-global GPU context/queue (`laiath_gpu_init` is
// an idempotent no-op if already live, but `impl Drop for GpuDevice` calls
// `laiath_gpu_shutdown()` UNCONDITIONALLY, with no refcounting). Under the
// default parallel `cargo test` runner, this binary's 3 GPU tests run on
// separate threads; whichever finishes first drops its `GpuDevice` and tears
// down the shared queue out from under the still-running tests, which then
// see spurious `AllocFailed` (observed independently of, and in addition to,
// the `mem::forget` K/V leak fixed in `run_nsess` below). Serialize the GPU
// tests in THIS binary with a process-local mutex so they never overlap,
// without forcing `--test-threads=1` on the whole suite.
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const HEAD_DIM: usize = 128;
const N_Q_HEADS: usize = 32;
const N_KV_HEADS: usize = 8;

const COSSIM_GATE: f32 = 0.9999;
const REL_GATE: f32 = 5e-3;

// ---------------------------------------------------------------------------
// Deterministic LCG + bf16 helpers (per-file duplication convention).
// ---------------------------------------------------------------------------
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32_normal(&mut self) -> f32 {
        let u1 = (self.next_u64() as f64) / (u64::MAX as f64) + 1e-12;
        let u2 = (self.next_u64() as f64) / (u64::MAX as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        ((r * (2.0 * std::f64::consts::PI * u2).cos()) * 0.5) as f32
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}
fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}
/// bf16 round-trip so the CPU reference and the GPU kernel see the IDENTICAL
/// numerical values (isolates kernel error from quantization error).
fn roundtrip_bf16(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect()
}

fn count_nans(a: &[f32]) -> usize {
    a.iter().filter(|x| x.is_nan() || x.is_infinite()).count()
}

fn cossim(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        let (xx, yy) = (*x as f64, *y as f64);
        dot += xx * yy;
        na += xx * xx;
        nb += yy * yy;
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

struct DiffReport {
    max_abs: f32,
    rel: f32,
    cossim: f32,
}

fn diff_report(reference: &[f32], got: &[f32]) -> DiffReport {
    assert_eq!(reference.len(), got.len());
    let mut max_abs = 0f32;
    for (&r, &g) in reference.iter().zip(got.iter()) {
        let d = (r - g).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    let peak = reference.iter().cloned().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
    DiffReport { max_abs, rel: max_abs / peak, cossim: cossim(reference, got) }
}

/// Single PASS/FAIL verdict line (so a mechanical runner needs no judgment).
fn verdict(label: &str, r: &DiffReport) -> bool {
    let pass = r.rel <= REL_GATE && r.cossim >= COSSIM_GATE;
    println!(
        "[{label}] {} max_abs={:.3e} rel={:.3e} cossim={:.6} \
         (tol: rel<={REL_GATE:.1e} cossim>={COSSIM_GATE:.4})",
        if pass { "PASS" } else { "FAIL" },
        r.max_abs, r.rel, r.cossim,
    );
    pass
}

// ---------------------------------------------------------------------------
// Layout helpers.
//   THD = [seq, n_heads, head_dim]  (the f64 reference's layout)
//   HTD = [n_heads, seq, head_dim]  (the kernel's layout, both in and out)
// ---------------------------------------------------------------------------

fn to_htd_bf16(src_thd: &[f32], t: usize, h: usize, d: usize) -> Vec<u16> {
    assert_eq!(src_thd.len(), t * h * d);
    let mut out = vec![0u16; h * t * d];
    for ti in 0..t {
        for hi in 0..h {
            for di in 0..d {
                out[hi * t * d + ti * d + di] = f32_to_bf16(src_thd[ti * h * d + hi * d + di]);
            }
        }
    }
    out
}

/// Expand `[kv_len, n_kv, d]` (THD, unexpanded) -> `[n_q, kv_len, d]` (HTD,
/// GQA-expanded) bf16. Output head `qh` reads kv head `qh / (n_q/n_kv)` —
/// the same mapping the f64 reference and `laiath_repeat_kv_bf16` use, and the
/// mapping the kernel under test assumes when it indexes K/V by the Q head.
fn expand_kv_htd_bf16(kv_thd: &[f32], kv_len: usize, n_kv: usize, d: usize, n_q: usize) -> Vec<u16> {
    assert_eq!(kv_thd.len(), kv_len * n_kv * d);
    assert_eq!(n_q % n_kv, 0);
    let heads_per_kv = n_q / n_kv;
    let mut out = vec![0u16; n_q * kv_len * d];
    for qh in 0..n_q {
        let kvh = qh / heads_per_kv;
        for tj in 0..kv_len {
            for di in 0..d {
                out[qh * kv_len * d + tj * d + di] =
                    f32_to_bf16(kv_thd[tj * n_kv * d + kvh * d + di]);
            }
        }
    }
    out
}

fn from_htd_f32(src_htd: &[f32], t: usize, h: usize, d: usize) -> Vec<f32> {
    assert_eq!(src_htd.len(), h * t * d);
    let mut out = vec![0f32; t * h * d];
    for hi in 0..h {
        for ti in 0..t {
            for di in 0..d {
                out[ti * h * d + hi * d + di] = src_htd[hi * t * d + ti * d + di];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CPU f64 reference — non-causal GQA cross-attention, THD layout.
// Mirrors `gpu_attention_noncausal_test.rs::gqa_noncausal_ref_f64` (that one is
// in another integration test and therefore not importable).
// ---------------------------------------------------------------------------
fn gqa_noncausal_ref_f64(
    q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
    q_len: usize, kv_len: usize,
    n_q_heads: usize, n_kv_heads: usize, head_dim: usize,
    scale: f32,
) {
    assert_eq!(n_q_heads % n_kv_heads, 0);
    let heads_per_kv = n_q_heads / n_kv_heads;
    let scale = scale as f64;
    let mut scores = vec![0f64; kv_len];
    for qi in 0..q_len {
        for qh in 0..n_q_heads {
            let kv_h = qh / heads_per_kv;
            let q_off = (qi * n_q_heads + qh) * head_dim;
            let mut max_s = f64::NEG_INFINITY;
            for kj in 0..kv_len {
                let k_off = (kj * n_kv_heads + kv_h) * head_dim;
                let mut dot = 0f64;
                for d in 0..head_dim {
                    dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                }
                let s = dot * scale;
                scores[kj] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0f64;
            for kj in 0..kv_len {
                let e = (scores[kj] - max_s).exp();
                scores[kj] = e;
                denom += e;
            }
            let inv = 1f64 / denom;
            let dst_off = (qi * n_q_heads + qh) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0f64;
                for kj in 0..kv_len {
                    let v_off = (kj * n_kv_heads + kv_h) * head_dim;
                    acc += scores[kj] * inv * v[v_off + d] as f64;
                }
                out[dst_off + d] = acc as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// One synthetic draft session: bf16-rounded THD f32 (for the reference) plus
// the HTD bf16 buffers the kernel consumes.
// ---------------------------------------------------------------------------
struct Session {
    kv_len: usize,
    q_thd_rt: Vec<f32>,  // [seq_q, N_Q_HEADS, HEAD_DIM]        bf16-rounded f32
    k_thd_rt: Vec<f32>,  // [kv_len, N_KV_HEADS, HEAD_DIM]      bf16-rounded f32
    v_thd_rt: Vec<f32>,
    q_htd_bf: Vec<u16>,  // [N_Q_HEADS, seq_q, HEAD_DIM]        bf16
    k_htd_bf: Vec<u16>,  // [N_Q_HEADS, kv_len, HEAD_DIM]       bf16, GQA-expanded
    v_htd_bf: Vec<u16>,
}

fn make_session(seq_q: usize, kv_len: usize, seed: u64) -> Session {
    let mut rq = Lcg(seed ^ 0xC0FF_EE00);
    let mut rk = Lcg(seed ^ 0xA5A5_0001);
    let mut rv = Lcg(seed ^ 0x5A5A_0002);
    let q_thd: Vec<f32> = (0..seq_q * N_Q_HEADS * HEAD_DIM).map(|_| rq.next_f32_normal()).collect();
    let k_thd: Vec<f32> = (0..kv_len * N_KV_HEADS * HEAD_DIM).map(|_| rk.next_f32_normal()).collect();
    let v_thd: Vec<f32> = (0..kv_len * N_KV_HEADS * HEAD_DIM).map(|_| rv.next_f32_normal()).collect();
    let q_thd_rt = roundtrip_bf16(&q_thd);
    let k_thd_rt = roundtrip_bf16(&k_thd);
    let v_thd_rt = roundtrip_bf16(&v_thd);
    Session {
        kv_len,
        q_htd_bf: to_htd_bf16(&q_thd_rt, seq_q, N_Q_HEADS, HEAD_DIM),
        k_htd_bf: expand_kv_htd_bf16(&k_thd_rt, kv_len, N_KV_HEADS, HEAD_DIM, N_Q_HEADS),
        v_htd_bf: expand_kv_htd_bf16(&v_thd_rt, kv_len, N_KV_HEADS, HEAD_DIM, N_Q_HEADS),
        q_thd_rt,
        k_thd_rt,
        v_thd_rt,
    }
}

/// Runs the kernel under test over `sessions` in ONE launch and returns the
/// per-session HTD f32 output.
fn run_nsess(gpu: &GpuDevice, sessions: &[Session], seq_q: usize, scale: f32) -> Vec<Vec<f32>> {
    let n = sessions.len();
    assert!(n >= 1);
    let per_sess = N_Q_HEADS * seq_q * HEAD_DIM;

    let mut q_pooled: Vec<u16> = Vec::with_capacity(n * per_sess);
    for s in sessions {
        assert_eq!(s.q_htd_bf.len(), per_sess);
        q_pooled.extend_from_slice(&s.q_htd_bf);
    }
    let d_q = gpu.alloc::<u16>(n * per_sess).unwrap();
    d_q.copy_from_host(&q_pooled).unwrap();
    let d_out = gpu.alloc::<f32>(n * per_sess).unwrap();

    // Per-session K/V buffers are leaked (mem::forget) for the duration of the
    // call, matching the nsess-FFI convention in
    // `gqa6_cascade_batch_parity_test.rs` / `gpu_r2r_determinism_test.rs`.
    let k_ptrs: Vec<u64> = sessions.iter().map(|s| {
        let d = gpu.alloc::<u16>(s.k_htd_bf.len()).unwrap();
        d.copy_from_host(&s.k_htd_bf).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d);
        p
    }).collect();
    let v_ptrs: Vec<u64> = sessions.iter().map(|s| {
        let d = gpu.alloc::<u16>(s.v_htd_bf.len()).unwrap();
        d.copy_from_host(&s.v_htd_bf).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d);
        p
    }).collect();
    let kv_lens: Vec<i32> = sessions.iter().map(|s| s.kv_len as i32).collect();

    let d_k_ptrs = gpu.alloc::<u64>(n).unwrap();
    d_k_ptrs.copy_from_host(&k_ptrs).unwrap();
    let d_v_ptrs = gpu.alloc::<u64>(n).unwrap();
    d_v_ptrs.copy_from_host(&v_ptrs).unwrap();
    let d_kv_lens = gpu.alloc::<i32>(n).unwrap();
    d_kv_lens.copy_from_host(&kv_lens).unwrap();

    let kv_len_single = if n == 1 { kv_lens[0] } else { 0 };

    let rc = unsafe {
        attention::laiath_esimd_gqa_noncausal_nsess_lgrf(
            d_q.as_ptr(),
            d_out.as_mut_ptr(),
            n as i32, seq_q as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale,
            d_k_ptrs.as_ptr() as *const *const u16,
            d_v_ptrs.as_ptr() as *const *const u16,
            d_kv_lens.as_ptr(),
            kv_len_single,
        )
    };
    assert_eq!(
        rc, 0,
        "gqa_noncausal_nsess rc={rc} (n_sessions={n} seq_q={seq_q} kv_lens={kv_lens:?}) \
         -- rc=1 means the shape is not in the dispatch table, which is a FAIL here"
    );
    gpu.sync();

    // Free the per-session K/V buffers leaked (mem::forget) above — they were
    // kept alive only for the duration of the kernel call above. Under the
    // default parallel `cargo test` runner, N sessions x N test cases x
    // multiple KV shapes without freeing exhausts device memory
    // (`AllocFailed`). Safe to free now: `gpu.sync()` above guarantees the
    // kernel has finished reading them.
    for p in k_ptrs.iter().chain(v_ptrs.iter()) {
        unsafe { laiath_kernels::gpu::laiath_gpu_free(*p as *mut u8) };
    }

    let mut all = vec![0f32; n * per_sess];
    d_out.copy_to_host(&mut all).unwrap();
    all.chunks(per_sess).map(|c| c.to_vec()).collect()
}

/// The production per-session oneDNN path this kernel replaces.
fn run_onednn_single(gpu: &GpuDevice, s: &Session, seq_q: usize, scale: f32) -> Vec<f32> {
    let per_sess = N_Q_HEADS * seq_q * HEAD_DIM;
    let d_q = gpu.alloc::<u16>(per_sess).unwrap();
    d_q.copy_from_host(&s.q_htd_bf).unwrap();
    let d_k = gpu.alloc::<u16>(s.k_htd_bf.len()).unwrap();
    d_k.copy_from_host(&s.k_htd_bf).unwrap();
    let d_v = gpu.alloc::<u16>(s.v_htd_bf.len()).unwrap();
    d_v.copy_from_host(&s.v_htd_bf).unwrap();
    let d_o = gpu.alloc::<f32>(per_sess).unwrap();
    let rc = unsafe {
        attention::laiath_gqa_attention_noncausal(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(),
            d_o.as_mut_ptr(),
            seq_q as i32, s.kv_len as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale,
        )
    };
    assert_eq!(rc, 0, "oneDNN gqa_attention_noncausal rc={rc}");
    gpu.sync();
    let mut h = vec![0f32; per_sess];
    d_o.copy_to_host(&mut h).unwrap();
    h
}

// ===========================================================================
// P1 — batched vs sequential, BIT-EXACT.
// ===========================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn noncausal_nsess_batch_bitexact_vs_sequential() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // seq_q sweep across the full dispatched range, N sweep across the runtime
    // batch axis. kv_lens are DIVERGENT per session and deliberately mix
    // kv_len%16==0 with !=0 (partial final DPAS tile) plus a sub-tile length.
    let mut all_pass = true;
    let mut n_cells = 0usize;
    for &seq_q in &[1usize, 4, 8] {
        for &n_sessions in &[1usize, 2, 4] {
            n_cells += 1;
            let kv_lens: Vec<usize> = (0..n_sessions)
                .map(|i| [1024usize, 137, 16, 5][i % 4])
                .collect();
            let sessions: Vec<Session> = kv_lens.iter().enumerate()
                .map(|(i, &kl)| make_session(seq_q, kl, 0x9001 ^ ((seq_q as u64) << 8) ^ (i as u64)))
                .collect();

            let batched = run_nsess(&gpu, &sessions, seq_q, scale);
            let mut cell_pass = true;
            for i in 0..n_sessions {
                let seq_out = run_nsess(&gpu, &sessions[i..i + 1], seq_q, scale);
                assert_eq!(count_nans(&batched[i]), 0,
                    "seq_q={seq_q} N={n_sessions} session={i}: NaN/Inf batched");
                assert_eq!(count_nans(&seq_out[0]), 0,
                    "seq_q={seq_q} N={n_sessions} session={i}: NaN/Inf sequential");
                let n_diff = batched[i].iter().zip(seq_out[0].iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let first = batched[i].iter().zip(seq_out[0].iter())
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                let pass = n_diff == 0;
                println!(
                    "[bitexact seq_q={seq_q} N={n_sessions} session={i} kv_len={}] {} \
                     bitdiff={}/{}{}",
                    kv_lens[i],
                    if pass { "PASS" } else { "FAIL" },
                    n_diff, batched[i].len(),
                    match first {
                        Some(j) => format!(" first@{j} batched={:e} sequential={:e}",
                                           batched[i][j], seq_out[0][j]),
                        None => String::new(),
                    },
                );
                cell_pass &= pass;
            }
            all_pass &= cell_pass;
        }
    }
    assert!(n_cells >= 9, "seq_q x N matrix must be fully crossed, got {n_cells} cells");
    assert!(all_pass,
        "noncausal_nsess_batch_bitexact_vs_sequential: batched output is NOT bit-identical \
         to N sequential single-session calls -- the session axis is not independent");
    println!("*** PASS (DFlash2 noncausal nsess batched == sequential, bit-exact, {n_cells} cells) ***");
}

// ===========================================================================
// P2 — vs f64 CPU ground truth.
// ===========================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn noncausal_nsess_vs_cpu_f64_ref() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // kv_len coverage: sub-tile (5), exactly one tile (16), partial final tile
    // (137, 1025), multi-tile aligned (1024). The f64 reference is O(seq_q *
    // n_q * kv_len * head_dim) so 2055 is left to P3.
    let seq_q = 8usize;
    let kv_lens: Vec<usize> = vec![5, 16, 137, 1024, 1025];
    let sessions: Vec<Session> = kv_lens.iter().enumerate()
        .map(|(i, &kl)| make_session(seq_q, kl, 0x9002 ^ (i as u64)))
        .collect();

    let got = run_nsess(&gpu, &sessions, seq_q, scale);

    let mut all_pass = true;
    for (i, s) in sessions.iter().enumerate() {
        let mut ref_thd = vec![0f32; seq_q * N_Q_HEADS * HEAD_DIM];
        gqa_noncausal_ref_f64(
            &s.q_thd_rt, &s.k_thd_rt, &s.v_thd_rt, &mut ref_thd,
            seq_q, s.kv_len, N_Q_HEADS, N_KV_HEADS, HEAD_DIM, scale,
        );
        assert_eq!(count_nans(&got[i]), 0, "session={i} kv_len={}: NaN/Inf", s.kv_len);
        let got_thd = from_htd_f32(&got[i], seq_q, N_Q_HEADS, HEAD_DIM);
        let r = diff_report(&ref_thd, &got_thd);
        all_pass &= verdict(&format!("cpu_f64 seq_q={seq_q} session={i} kv_len={}", s.kv_len), &r);
    }
    assert!(all_pass,
        "noncausal_nsess_vs_cpu_f64_ref: at least one session exceeds the bf16 tolerance \
         against the f64 CPU reference");
    println!("*** PASS (DFlash2 noncausal nsess vs f64 CPU reference) ***");
}

// ===========================================================================
// P3 — vs the oneDNN production kernel this replaces, at the full production
// window length.
// ===========================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn noncausal_nsess_vs_onednn_production_kernel() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let seq_q = 8usize;
    // 2055 = sliding_window(2048) + width(8) - 1, the DFlash2 union-slice
    // ceiling (ADR-009 §4.3): the real production kv_len_win, and %16 != 0.
    let kv_lens: Vec<usize> = vec![2055, 2048, 771];
    let sessions: Vec<Session> = kv_lens.iter().enumerate()
        .map(|(i, &kl)| make_session(seq_q, kl, 0x9003 ^ (i as u64)))
        .collect();

    let got = run_nsess(&gpu, &sessions, seq_q, scale);

    let mut all_pass = true;
    for (i, s) in sessions.iter().enumerate() {
        let onednn = run_onednn_single(&gpu, s, seq_q, scale);
        assert_eq!(count_nans(&got[i]), 0, "session={i} kv_len={}: NaN/Inf (new kernel)", s.kv_len);
        assert_eq!(count_nans(&onednn), 0, "session={i} kv_len={}: NaN/Inf (oneDNN)", s.kv_len);
        let r = diff_report(&onednn, &got[i]);
        all_pass &= verdict(&format!("vs_onednn seq_q={seq_q} session={i} kv_len={}", s.kv_len), &r);
    }
    assert!(all_pass,
        "noncausal_nsess_vs_onednn_production_kernel: the new batched kernel disagrees with \
         the per-session oneDNN path it replaces");
    println!("*** PASS (DFlash2 noncausal nsess vs oneDNN per-session production path) ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
