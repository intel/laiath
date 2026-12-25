// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GQA-6 cascade/batched decode parity harness — Qwen3.8-27B
//! (`n_q_heads=24`, `n_kv_heads=4`, `head_dim=256`, `qpk=6`).
//!
//! T1 contract (design doc
//! `2026-08-20-qwen38-gqa6-cascade-batch-decode-kernel-design`
//! §6.3): batched/cascade GQA-6 decode kernel output must match the
//! per-session non-batch decode kernel output.
//!
//! Reference (per session, full `[0..attend_len)` range):
//! `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged` — this is
//! the same FFI entry the host-side `fa_decode_sdp_with_paging` dispatcher
//! (`attention_qwen.rs:1611`) calls for the (24,4,256) shape, so it is the
//! actual per-session decode path being replaced by the batched/cascade
//! kernels under test here. Mirrors the oracle convention already used by
//! `cascade_shared_tail_phase1_ult.rs` (GQA-8) for the same reason.
//!
//! Under test:
//!   1. `laiath_esimd_cascade_tail_phase1_nsess_lgrf` +
//!      `laiath_esimd_cascade_phase2_merge_lgrf` over N sessions (no shared
//!      prefix — the AR batched-decode steady state, design doc §1.4).
//!   2. `laiath_esimd_cascade_shared_prefix_sdp_lgrf` + tail_nsess + merge,
//!      for the shared-radix-prefix case.
//!
//! Tolerance (design doc §6.3, corrected per kernel-design-impl sign-off):
//! per-element `max_rel_diff` is unsatisfiable on this test's near-uniform
//! synthetic softmax (many true output elements sit near/under a 1e-6 floor
//! denominator regardless of kernel correctness). Adopt the same convention
//! as the already-validated sibling harnesses `cascade_shared_tail_phase1_ult.rs`
//! and `gpu_fa_decode_gqa6_parity.rs`: `cossim >= 0.9999` plus
//! `max_abs_diff <= 1.2e-5`.
//!
//! T2 coverage matrix (§6.4): QLEN ∈ {1,2,3,4}; N (tail, runtime) ∈
//! {1,2,3,5,8,16}; N (cascade, compile-time) ∈ {2,3,4,8}; `kv_start` ∈ {0,
//! small page-aligned, large page-aligned} (non-page-aligned `kv_start` is an
//! invalid FFI input, rejected with `rc=1` — see `gqa6_tail_kv_start_coverage`
//! and the guard in `sdp_cascade_shared_lgrf.cpp`); `attend_len` DIVERGENT across
//! sessions with both `attend_len % 16 == 0` and `!= 0` covered. QLEN×N is
//! crossed fully for the tail path (>= 24 cells). A cell returning `rc=1` is
//! a FAIL, not a skip (design doc's zero-fallback goal).
//!
//! CS values used (kernel-implement's build report, per task brief): tail
//! path CS ∈ {128,256,1024,1536,2048} (note: 512 is NOT in the GQA-6 tail
//! dispatch table — verified at `sdp_cascade_shared_lgrf.cpp:1569-1571`);
//! cascade CS=1536 only (`sdp_cascade_shared_lgrf.cpp:1346-1347`). The
//! per-session reference kernel's own dispatch table is wider ({128, 256,
//! 512, 1024, 2048}, `sdp_decode_multiq_v2_lgrf.cpp:1266-1285`) so its CS
//! selection is independent of the under-test CS.
//!
//! T3 (R2R determinism) lives in `gpu_r2r_determinism_test.rs`, not here.
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gqa6_cascade_batch_parity_test -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 256;
const N_Q_HEADS: usize = 24; // Qwen3.8-27B FA shape (GQA ratio 6).
const N_KV_HEADS: usize = 4;
const PAGE_SIZE: usize = 64; // hard-required by the shared-prefix cascade kernel.
const MAX_CHUNK_TOTAL: usize = 256; // test-buffer sizing convention (matches cascade_shared_tail_phase1_ult.rs).

// T1 tolerance — kernel-design-impl-approved convention (see module doc
// comment): cossim gate + max_abs_diff floor, matching the sibling
// already-validated harnesses. Do NOT loosen further.
const COSSIM_GATE: f32 = 0.9999;
const MAX_ABS_TOL: f32 = 1.2e-5;

// Production qhpt mapping (attention_qwen.rs:1609 `else` arm — GQA-6 falls
// through the same table as Qwen 3.6 FA).
fn qhpt_for_seq_q(seq_q: usize) -> i32 {
    match seq_q {
        1 => 2,
        2 => 4,
        3 => 6,
        4 => 4,
        _ => panic!("seq_q must be in 1..=4, got {seq_q}"),
    }
}

/// CS selection for the per-session reference kernel
/// (`..._multiq_v2_lgrf_paged`), whose own dispatch table for (24,4,256)
/// covers the full {128,256,512,1024,2048} ladder and caps `chunk_num<=64`.
fn oracle_cs_for_attend_len(attend_len: i32) -> i32 {
    *[128i32, 256, 512, 1024, 2048]
        .iter()
        .find(|&&cs| (attend_len + cs - 1) / cs <= 64)
        .unwrap_or_else(|| panic!("no oracle CS covers attend_len={attend_len}"))
}

/// CS selection for the under-test tail_nsess kernel, restricted to the
/// GQA-6 tail dispatch table {128,256,1024,1536,2048} (512 excluded — see
/// module doc comment). Caller-supplied `tail_len` must produce
/// `chunk_base + chunk_num <= MAX_CHUNK_TOTAL`.
fn tail_cs_for_len(tail_len: i32, chunk_base: i32) -> i32 {
    *[128i32, 256, 1024, 1536, 2048]
        .iter()
        .find(|&&cs| chunk_base + (tail_len + cs - 1) / cs <= MAX_CHUNK_TOTAL as i32)
        .unwrap_or_else(|| panic!("no tail CS covers tail_len={tail_len} chunk_base={chunk_base}"))
}

// ---------------------------------------------------------------------------
// Deterministic LCG (per-file duplication convention, matches
// gpu_fa_decode_gqa6_parity.rs / cascade_shared_tail_phase1_ult.rs).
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
        let z = r * (2.0 * std::f64::consts::PI * u2).cos();
        (z * 0.0625) as f32
    }
    fn next_f32_uniform(&mut self) -> f32 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        // Scaled 16x (H4) so softmax logits aren't near-uniform: raw K ~
        // N(0,0.0625) (see next_f32_normal) makes logits at Q~U(-0.5,0.5)
        // have sigma~0.018, which is unrepresentative and pushes many output
        // elements below the abs-diff floor.
        ((u - 0.5) * 16.0) as f32
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

fn count_nans(a: &[f32]) -> usize {
    a.iter().filter(|x| x.is_nan() || x.is_infinite()).count()
}

// cossim, copied verbatim from cascade_shared_tail_phase1_ult.rs /
// gpu_fa_decode_gqa6_parity.rs (per-file duplication convention).
fn cossim(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xx = *x as f64;
        let yy = *y as f64;
        dot += xx * yy;
        na += xx * xx;
        nb += yy * yy;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    (dot / denom) as f32
}

// ---------------------------------------------------------------------------
// cossim / max_abs_diff + single PASS/FAIL verdict line (T1 contract:
// "so kernel-runner needs no judgment").
// ---------------------------------------------------------------------------
struct DiffReport {
    max_abs: f32,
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
    DiffReport { max_abs, cossim: cossim(reference, got) }
}

/// Emits the single PASS/FAIL verdict line and returns whether it passed.
fn verdict(label: &str, r: &DiffReport) -> bool {
    let pass = r.max_abs <= MAX_ABS_TOL && r.cossim >= COSSIM_GATE;
    println!(
        "[{label}] {} max_abs_diff={:.3e} cossim={:.6} (tol: abs<={MAX_ABS_TOL:.1e} cossim>={COSSIM_GATE:.4})",
        if pass { "PASS" } else { "FAIL" },
        r.max_abs,
        r.cossim,
    );
    pass
}

// ---------------------------------------------------------------------------
// Per-session scrambled-paged bf16 KV pool (page_size=64). Copied structure
// from cascade_shared_tail_phase1_ult.rs, generalized to the module-level
// N_KV_HEADS/HEAD_DIM consts (GQA-6 here).
// ---------------------------------------------------------------------------
struct SessionKv {
    k_bf16: Vec<u16>,
    v_bf16: Vec<u16>,
    block_table: Vec<i32>,
    n_pos: usize, // physical pool positions (padded to full pages)
}

fn scramble_block_table(n_blocks: usize, seed: u64) -> Vec<i32> {
    let mut rng = Lcg(seed);
    let mut bt: Vec<i32> = (0..n_blocks as i32).collect();
    for i in (1..n_blocks).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        bt.swap(i, j);
    }
    bt
}

/// Generates the flat, unpaged logical K/V bytes for `n_pos` positions.
/// Split out from `make_session_kv` (H2 fix) so a caller can build one
/// contiguous logical stream and then carve BOTH a full-range paged pool
/// (for the kernel under test) and a tail-only paged pool re-based at
/// position 0 (for a comparable oracle call) out of the SAME underlying
/// K/V bytes.
fn gen_kv_logical(n_pos: usize, rng_k: &mut Lcg, rng_v: &mut Lcg) -> (Vec<u16>, Vec<u16>) {
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let mut k_logical = vec![0u16; n_pos * per_pos];
    let mut v_logical = vec![0u16; n_pos * per_pos];
    for pos in 0..n_pos {
        for i in 0..per_pos {
            k_logical[pos * per_pos + i] = f32_to_bf16(rng_k.next_f32_normal());
            v_logical[pos * per_pos + i] = f32_to_bf16(rng_v.next_f32_normal());
        }
    }
    (k_logical, v_logical)
}

/// Pages + scrambles a flat logical K/V stream (`n_pos` positions) into a
/// `SessionKv`.
fn page_scramble_kv(k_logical: &[u16], v_logical: &[u16], n_pos: usize, seed: u64) -> SessionKv {
    let per_pos = N_KV_HEADS * HEAD_DIM;
    assert_eq!(k_logical.len(), n_pos * per_pos);
    assert_eq!(v_logical.len(), n_pos * per_pos);
    let n_blocks = n_pos.div_ceil(PAGE_SIZE);
    let pool_pos = n_blocks * PAGE_SIZE;
    let total_elems = pool_pos * per_pos;
    let block_table = scramble_block_table(n_blocks, seed);
    let per_page = PAGE_SIZE * per_pos;
    let mut k_bf16 = vec![0u16; total_elems];
    let mut v_bf16 = vec![0u16; total_elems];
    for lp in 0..n_blocks {
        let pp = block_table[lp] as usize;
        let src_start = lp * per_page;
        let dst_start = pp * per_page;
        let copy_elems = std::cmp::min(per_page, n_pos * per_pos - src_start);
        k_bf16[dst_start..dst_start + copy_elems].copy_from_slice(&k_logical[src_start..src_start + copy_elems]);
        v_bf16[dst_start..dst_start + copy_elems].copy_from_slice(&v_logical[src_start..src_start + copy_elems]);
    }
    SessionKv { k_bf16, v_bf16, block_table, n_pos: pool_pos }
}

fn make_session_kv(n_pos: usize, rng_k: &mut Lcg, rng_v: &mut Lcg) -> SessionKv {
    let (k_logical, v_logical) = gen_kv_logical(n_pos, rng_k, rng_v);
    page_scramble_kv(&k_logical, &v_logical, n_pos, 0xDEAD_BEEF_u64 ^ (n_pos as u64))
}

// ---------------------------------------------------------------------------
// Reference: per-session `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
// over the FULL `[0..attend_len)` range.
// ---------------------------------------------------------------------------
fn oracle_single_session(
    gpu: &GpuDevice,
    q_host: &[f32],
    kv: &SessionKv,
    seq_q: usize,
    pos_start: i32,
    scale: f32,
) -> Vec<f32> {
    let attend_len = pos_start + seq_q as i32;
    let qhpt = qhpt_for_seq_q(seq_q);
    let cs = oracle_cs_for_attend_len(attend_len);
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;

    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(q_host).unwrap();
    let d_k = gpu.alloc::<u16>(kv.k_bf16.len()).unwrap();
    d_k.copy_from_host(&kv.k_bf16).unwrap();
    let d_v = gpu.alloc::<u16>(kv.v_bf16.len()).unwrap();
    d_v.copy_from_host(&kv.v_bf16).unwrap();
    let d_bt = gpu.alloc::<i32>(kv.block_table.len()).unwrap();
    d_bt.copy_from_host(&kv.block_table).unwrap();

    let part_out_sz = chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * seq_q * N_Q_HEADS;
    let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_out = gpu.alloc::<f32>(q_sz).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(),
            d_out.as_mut_ptr(),
            d_part_out.as_mut_ptr(),
            d_part_max.as_mut_ptr(),
            d_part_lse.as_mut_ptr(),
            seq_q as i32,
            kv.n_pos as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            pos_start,
            qhpt,
            cs,
            cs,
            d_k.as_ptr(),
            d_v.as_ptr(),
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0, // fa_layer_rank
            0, // window_len = 0 (causal-only, Qwen)
        )
    };
    assert_eq!(rc, 0, "oracle paged multiq SDP rc={rc} (seq_q={seq_q} attend_len={attend_len} cs={cs})");
    gpu.sync();
    let mut h_out = vec![0f32; q_sz];
    d_out.copy_to_host(&mut h_out).unwrap();
    h_out
}

// ---------------------------------------------------------------------------
// Under test 1: N-session-batched tail phase1 (no shared prefix) + merge.
// `kv_start`/`chunk_base` are shared scalars across the batch; `attend_lens`
// (per session) may diverge.
// ---------------------------------------------------------------------------
fn run_tail_nsess_batch(
    gpu: &GpuDevice,
    q_pooled_host: &[f32], // [n_sessions, seq_q, N_Q_HEADS, HEAD_DIM]
    sessions: &[SessionKv],
    attend_lens: &[i32],
    seq_q: usize,
    kv_start: i32,
    chunk_base: i32,
    tail_cs: i32,
    scale: f32,
) -> Vec<Vec<f32>> {
    let n_sessions = sessions.len();
    assert!(n_sessions >= 1);
    let q_sz_per_session = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_sz_total = n_sessions * q_sz_per_session;
    assert_eq!(q_pooled_host.len(), q_sz_total);
    assert_eq!(attend_lens.len(), n_sessions);

    let d_q = gpu.alloc::<f32>(q_sz_total).unwrap();
    d_q.copy_from_host(q_pooled_host).unwrap();

    let part_session_stride = (MAX_CHUNK_TOTAL * seq_q * N_Q_HEADS) as i32;
    let part_rows_total = n_sessions * part_session_stride as usize;
    let d_part_out = gpu.alloc::<f32>(part_rows_total * HEAD_DIM).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_rows_total).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_rows_total).unwrap();
    d_part_out.copy_from_host(&vec![0f32; part_rows_total * HEAD_DIM]).unwrap();
    d_part_max.copy_from_host(&vec![0f32; part_rows_total]).unwrap();
    d_part_lse.copy_from_host(&vec![0f32; part_rows_total]).unwrap();

    let mut chunk_num_tail = vec![0i32; n_sessions];
    for (i, &attend_len) in attend_lens.iter().enumerate() {
        let tail_len = attend_len - kv_start;
        assert!(tail_len > 0, "session {i}: attend_len {attend_len} <= kv_start {kv_start}");
        chunk_num_tail[i] = (tail_len + tail_cs - 1) / tail_cs;
        assert!(
            chunk_base + chunk_num_tail[i] <= MAX_CHUNK_TOTAL as i32,
            "session {i}: chunk_base({chunk_base}) + chunk_num_tail({}) > {MAX_CHUNK_TOTAL}",
            chunk_num_tail[i]
        );
    }
    let max_chunk_num_tail = *chunk_num_tail.iter().max().unwrap();

    let k_ptrs: Vec<u64> = sessions.iter().map(|s| {
        let d = gpu.alloc::<u16>(s.k_bf16.len()).unwrap();
        d.copy_from_host(&s.k_bf16).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d); // keep alive for the kernel call below.
        p
    }).collect();
    let v_ptrs: Vec<u64> = sessions.iter().map(|s| {
        let d = gpu.alloc::<u16>(s.v_bf16.len()).unwrap();
        d.copy_from_host(&s.v_bf16).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d);
        p
    }).collect();
    let bt_ptrs: Vec<u64> = sessions.iter().map(|s| {
        let d = gpu.alloc::<i32>(s.block_table.len()).unwrap();
        d.copy_from_host(&s.block_table).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d);
        p
    }).collect();

    let d_k_ptrs = gpu.alloc::<u64>(n_sessions).unwrap();
    d_k_ptrs.copy_from_host(&k_ptrs).unwrap();
    let d_v_ptrs = gpu.alloc::<u64>(n_sessions).unwrap();
    d_v_ptrs.copy_from_host(&v_ptrs).unwrap();
    let d_bt_ptrs = gpu.alloc::<u64>(n_sessions).unwrap();
    d_bt_ptrs.copy_from_host(&bt_ptrs).unwrap();
    let d_attend_lens = gpu.alloc::<i32>(n_sessions).unwrap();
    d_attend_lens.copy_from_host(attend_lens).unwrap();
    let d_chunk_nums = gpu.alloc::<i32>(n_sessions).unwrap();
    d_chunk_nums.copy_from_host(&chunk_num_tail).unwrap();

    let attend_len_single = if n_sessions == 1 { attend_lens[0] } else { 0 };

    let rc = unsafe {
        attention::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
            d_q.as_ptr(),
            d_part_out.as_mut_ptr(),
            d_part_max.as_mut_ptr(),
            d_part_lse.as_mut_ptr(),
            part_session_stride,
            n_sessions as i32,
            seq_q as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            kv_start,
            chunk_base,
            tail_cs,
            max_chunk_num_tail,
            attend_len_single,
            d_k_ptrs.as_ptr() as *const *const u16,
            d_v_ptrs.as_ptr() as *const *const u16,
            d_bt_ptrs.as_ptr() as *const *const i32,
            d_attend_lens.as_ptr(),
            d_chunk_nums.as_ptr(),
            PAGE_SIZE as i32,
        )
    };
    assert_eq!(
        rc, 0,
        "tail_phase1_nsess rc={rc} (n_sessions={n_sessions} seq_q={seq_q} kv_start={kv_start} \
         chunk_base={chunk_base} tail_cs={tail_cs}) -- rc=1 is a FAIL per the zero-fallback goal"
    );
    gpu.sync();

    let mut outs = Vec::with_capacity(n_sessions);
    for (i, &cn_tail) in chunk_num_tail.iter().enumerate() {
        let chunk_num_i = chunk_base + cn_tail;
        let part_out_i = unsafe { d_part_out.as_ptr().add(i * part_session_stride as usize * HEAD_DIM) };
        let part_max_i = unsafe { d_part_max.as_ptr().add(i * part_session_stride as usize) };
        let part_lse_i = unsafe { d_part_lse.as_ptr().add(i * part_session_stride as usize) };
        let d_dst = gpu.alloc::<f32>(q_sz_per_session).unwrap();
        let rc = unsafe {
            attention::laiath_esimd_cascade_phase2_merge_lgrf(
                part_out_i, part_max_i, part_lse_i,
                d_dst.as_mut_ptr(),
                seq_q as i32, N_Q_HEADS as i32, HEAD_DIM as i32,
                chunk_num_i,
            )
        };
        assert_eq!(rc, 0, "phase2_merge rc={rc} (session={i} chunk_num={chunk_num_i})");
        gpu.sync();
        let mut h_out = vec![0f32; q_sz_per_session];
        d_dst.copy_to_host(&mut h_out).unwrap();
        outs.push(h_out);
    }
    outs
}

// ---------------------------------------------------------------------------
// Under test 2: shared-prefix cascade phase1 + tail_nsess + merge.
// `shared_kv` is IDENTICAL for every session (radix-dedup); each session gets
// its own divergent tail (beyond `shared_len`) + (possibly divergent)
// attend_len.
//
// `full_sessions[i]` MUST be the FULL combined shared+tail pool/block_table
// for session i (i.e. shared prefix bytes ++ that session's own tail bytes,
// as one contiguous paged pool), not a tail-only pool. The tail FFI
// (`sdp_cascade_shared_lgrf.cpp` `submit_tail_phase1_nsess_dpas`) indexes
// `block_table[p0]` using an ABSOLUTE page number
// `p0 = (kv_start + chunk_idx*CS) / page_size`, so a tail-only block_table
// would be indexed far past its own end. Mirrors
// `cascade_shared_tail_phase1_ult.rs`'s `sessions` convention (GQA-8), which
// already passes the full per-session pool to this same FFI entry.
// ---------------------------------------------------------------------------
fn run_cascade_shared_prefix_batch(
    gpu: &GpuDevice,
    q_pooled_host: &[f32],
    shared_kv: &SessionKv,
    full_sessions: &[SessionKv],
    attend_lens: &[i32], // total (shared_len + tail_len) per session
    shared_len: i32,
    seq_q: usize,
    shared_cs: i32,
    tail_cs: i32,
    scale: f32,
) -> Vec<Vec<f32>> {
    let n_sessions = full_sessions.len();
    assert!(n_sessions >= 2, "shared-prefix cascade kernel requires n_sessions >= 2");
    let q_sz_per_session = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_sz_total = n_sessions * q_sz_per_session;
    assert_eq!(q_pooled_host.len(), q_sz_total);

    let d_q = gpu.alloc::<f32>(q_sz_total).unwrap();
    d_q.copy_from_host(q_pooled_host).unwrap();

    let part_session_stride = (MAX_CHUNK_TOTAL * seq_q * N_Q_HEADS) as i32;
    let part_rows_total = n_sessions * part_session_stride as usize;
    let d_part_out = gpu.alloc::<f32>(part_rows_total * HEAD_DIM).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_rows_total).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_rows_total).unwrap();
    d_part_out.copy_from_host(&vec![0f32; part_rows_total * HEAD_DIM]).unwrap();
    d_part_max.copy_from_host(&vec![0f32; part_rows_total]).unwrap();
    d_part_lse.copy_from_host(&vec![0f32; part_rows_total]).unwrap();

    let d_shared_k = gpu.alloc::<u16>(shared_kv.k_bf16.len()).unwrap();
    d_shared_k.copy_from_host(&shared_kv.k_bf16).unwrap();
    let d_shared_v = gpu.alloc::<u16>(shared_kv.v_bf16.len()).unwrap();
    d_shared_v.copy_from_host(&shared_kv.v_bf16).unwrap();
    let d_shared_bt = gpu.alloc::<i32>(shared_kv.block_table.len()).unwrap();
    d_shared_bt.copy_from_host(&shared_kv.block_table).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_cascade_shared_prefix_sdp_lgrf(
            d_q.as_ptr(),
            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
            part_session_stride,
            n_sessions as i32, seq_q as i32, shared_len,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, shared_cs,
            d_shared_k.as_ptr(), d_shared_v.as_ptr(), d_shared_bt.as_ptr(),
            PAGE_SIZE as i32,
            0, // fa_layer_rank
        )
    };
    assert_eq!(
        rc, 0,
        "shared_prefix_sdp rc={rc} (n_sessions={n_sessions} seq_q={seq_q} shared_len={shared_len} \
         cs={shared_cs}) -- rc=1 is a FAIL per the zero-fallback goal"
    );
    let chunk_num_shared = (shared_len + shared_cs - 1) / shared_cs;

    let mut chunk_num_tail = vec![0i32; n_sessions];
    for i in 0..n_sessions {
        let tail_len = attend_lens[i] - shared_len;
        assert!(tail_len >= 0, "session {i}: attend_len {} < shared_len {shared_len}", attend_lens[i]);
        chunk_num_tail[i] = (tail_len + tail_cs - 1) / tail_cs;
        assert!(
            chunk_num_shared + chunk_num_tail[i] <= MAX_CHUNK_TOTAL as i32,
            "session {i}: chunk_num_shared({chunk_num_shared}) + chunk_num_tail({}) > {MAX_CHUNK_TOTAL}",
            chunk_num_tail[i]
        );
    }
    let max_chunk_num_tail = *chunk_num_tail.iter().max().unwrap();

    let k_ptrs: Vec<u64> = full_sessions.iter().map(|s| {
        let d = gpu.alloc::<u16>(s.k_bf16.len()).unwrap();
        d.copy_from_host(&s.k_bf16).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d);
        p
    }).collect();
    let v_ptrs: Vec<u64> = full_sessions.iter().map(|s| {
        let d = gpu.alloc::<u16>(s.v_bf16.len()).unwrap();
        d.copy_from_host(&s.v_bf16).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d);
        p
    }).collect();
    let bt_ptrs: Vec<u64> = full_sessions.iter().map(|s| {
        let d = gpu.alloc::<i32>(s.block_table.len()).unwrap();
        d.copy_from_host(&s.block_table).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d);
        p
    }).collect();

    let d_k_ptrs = gpu.alloc::<u64>(n_sessions).unwrap();
    d_k_ptrs.copy_from_host(&k_ptrs).unwrap();
    let d_v_ptrs = gpu.alloc::<u64>(n_sessions).unwrap();
    d_v_ptrs.copy_from_host(&v_ptrs).unwrap();
    let d_bt_ptrs = gpu.alloc::<u64>(n_sessions).unwrap();
    d_bt_ptrs.copy_from_host(&bt_ptrs).unwrap();
    let d_attend_lens = gpu.alloc::<i32>(n_sessions).unwrap();
    d_attend_lens.copy_from_host(attend_lens).unwrap();
    let d_chunk_nums = gpu.alloc::<i32>(n_sessions).unwrap();
    d_chunk_nums.copy_from_host(&chunk_num_tail).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
            d_q.as_ptr(),
            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
            part_session_stride,
            n_sessions as i32, seq_q as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale,
            shared_len,       // kv_start
            chunk_num_shared, // chunk_base
            tail_cs,
            max_chunk_num_tail,
            0, // attend_len_single (unused at N>1)
            d_k_ptrs.as_ptr() as *const *const u16,
            d_v_ptrs.as_ptr() as *const *const u16,
            d_bt_ptrs.as_ptr() as *const *const i32,
            d_attend_lens.as_ptr(),
            d_chunk_nums.as_ptr(),
            PAGE_SIZE as i32,
        )
    };
    assert_eq!(
        rc, 0,
        "tail_phase1_nsess rc={rc} (n_sessions={n_sessions} seq_q={seq_q} tail_cs={tail_cs}) \
         -- rc=1 is a FAIL per the zero-fallback goal"
    );
    gpu.sync();

    let mut outs = Vec::with_capacity(n_sessions);
    for (i, &cn_tail) in chunk_num_tail.iter().enumerate() {
        let chunk_num_i = chunk_num_shared + cn_tail;
        let part_out_i = unsafe { d_part_out.as_ptr().add(i * part_session_stride as usize * HEAD_DIM) };
        let part_max_i = unsafe { d_part_max.as_ptr().add(i * part_session_stride as usize) };
        let part_lse_i = unsafe { d_part_lse.as_ptr().add(i * part_session_stride as usize) };
        let d_dst = gpu.alloc::<f32>(q_sz_per_session).unwrap();
        let rc = unsafe {
            attention::laiath_esimd_cascade_phase2_merge_lgrf(
                part_out_i, part_max_i, part_lse_i,
                d_dst.as_mut_ptr(),
                seq_q as i32, N_Q_HEADS as i32, HEAD_DIM as i32,
                chunk_num_i,
            )
        };
        assert_eq!(rc, 0, "phase2_merge rc={rc} (session={i} chunk_num={chunk_num_i})");
        gpu.sync();
        let mut h_out = vec![0f32; q_sz_per_session];
        d_dst.copy_to_host(&mut h_out).unwrap();
        outs.push(h_out);
    }
    outs
}

/// Builds `n_sessions` SessionKvs each covering `[0..attend_lens[i])`, plus
/// pooled Q, then runs the oracle per session and returns
/// `(sessions, q_hosts, oracle_outs)`.
fn build_sessions_and_oracle(
    gpu: &GpuDevice,
    attend_lens: &[i32],
    seq_q: usize,
    scale: f32,
    seed: u64,
) -> (Vec<SessionKv>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n_sessions = attend_lens.len();
    let mut sessions = Vec::with_capacity(n_sessions);
    let mut q_hosts = Vec::with_capacity(n_sessions);
    let mut oracle_outs = Vec::with_capacity(n_sessions);
    let mut rng_q = Lcg(seed ^ 0xC0FFEE);
    for (i, &attend_len) in attend_lens.iter().enumerate() {
        let mut rng_k = Lcg(seed ^ 0xA5A5_0000_u64 ^ ((i as u64) << 8));
        let mut rng_v = Lcg(seed ^ 0x5A5A_1111_u64 ^ ((i as u64) << 8));
        let kv = make_session_kv(attend_len as usize, &mut rng_k, &mut rng_v);
        let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
        let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
        let pos_start = attend_len - seq_q as i32;
        let oracle_out = oracle_single_session(gpu, &q_host, &kv, seq_q, pos_start, scale);
        sessions.push(kv);
        q_hosts.push(q_host);
        oracle_outs.push(oracle_out);
    }
    (sessions, q_hosts, oracle_outs)
}

/// Same as `build_sessions_and_oracle` but WITHOUT running the per-session
/// oracle. Needed for `seq_q > 4`: the oracle kernel
/// (`..._multiq_v2_lgrf_paged`) is only instantiated for QLEN 1..4 for the
/// GQA-6 shape (`sdp_decode_multiq_v2_lgrf.cpp:1266-1285`), and its
/// `qhpt_for_seq_q` mapping panics above 4. The `seq_q in 5..=8` tests below
/// therefore use (a) batched-vs-sequential BIT-EXACTNESS of the kernel under
/// test, and (b) a per-ROW comparison against the QLEN=1 oracle, instead of a
/// direct QLEN=8 oracle call.
fn build_sessions_only(
    attend_lens: &[i32],
    seq_q: usize,
    seed: u64,
) -> (Vec<SessionKv>, Vec<Vec<f32>>) {
    let n_sessions = attend_lens.len();
    let mut sessions = Vec::with_capacity(n_sessions);
    let mut q_hosts = Vec::with_capacity(n_sessions);
    let mut rng_q = Lcg(seed ^ 0xC0FFEE);
    for (i, &attend_len) in attend_lens.iter().enumerate() {
        let mut rng_k = Lcg(seed ^ 0xA5A5_0000_u64 ^ ((i as u64) << 8));
        let mut rng_v = Lcg(seed ^ 0x5A5A_1111_u64 ^ ((i as u64) << 8));
        sessions.push(make_session_kv(attend_len as usize, &mut rng_k, &mut rng_v));
        let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
        q_hosts.push((0..q_sz).map(|_| rng_q.next_f32_uniform()).collect::<Vec<f32>>());
    }
    (sessions, q_hosts)
}

fn pool_q(q_hosts: &[Vec<f32>]) -> Vec<f32> {
    let mut pooled = Vec::with_capacity(q_hosts.iter().map(|q| q.len()).sum());
    for q in q_hosts {
        pooled.extend_from_slice(q);
    }
    pooled
}

// ===========================================================================
// T1 — Under test 1: no shared prefix, N-session-batched tail + merge vs
// per-session oracle. This is the AR batched-decode steady state (§1.4).
// ===========================================================================
#[test]
fn gqa6_tail_nsess_batch_vs_oracle() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let seq_q = 1usize;
    let n_sessions = 4usize;
    // Divergent attend_lens across sessions, mixing attend_len%16==0 and !=0.
    let attend_lens: Vec<i32> = vec![2048, 2053, 4096, 4111];
    let (sessions, q_hosts, oracle_outs) =
        build_sessions_and_oracle(&gpu, &attend_lens, seq_q, scale, 0x1111_2222);

    let tail_cs = tail_cs_for_len(*attend_lens.iter().max().unwrap(), 0);
    let q_pooled = pool_q(&q_hosts);
    let cascade_outs =
        run_tail_nsess_batch(&gpu, &q_pooled, &sessions, &attend_lens, seq_q, 0, 0, tail_cs, scale);

    let mut all_pass = true;
    for i in 0..n_sessions {
        assert_eq!(count_nans(&cascade_outs[i]), 0, "session {i}: NaN/Inf in cascade output");
        let r = diff_report(&oracle_outs[i], &cascade_outs[i]);
        all_pass &= verdict(&format!("tail_nsess_batch session={i} attend_len={}", attend_lens[i]), &r);
    }
    assert!(all_pass, "gqa6_tail_nsess_batch_vs_oracle: one or more sessions FAILed T1 tolerance");
    println!("*** PASS (GQA-6 tail_nsess batch vs oracle) ***");
}

// ===========================================================================
// T1 — Under test 2: shared radix prefix + divergent tails vs per-session
// oracle over the full range.
// ===========================================================================
#[test]
fn gqa6_cascade_shared_prefix_vs_oracle() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let seq_q = 1usize;
    let shared_len = 4096i32; // page-aligned (64 * 64).
    let n_sessions = 4usize;
    // Divergent tails, mixing attend_len%16==0 and !=0.
    let tail_lens: Vec<i32> = vec![256, 261, 512, 517];
    let attend_lens: Vec<i32> = tail_lens.iter().map(|&t| shared_len + t).collect();

    let mut rng_shared_k = Lcg(0xDEADBEEF_u64);
    let mut rng_shared_v = Lcg(0xFACE0FF_u64);
    let shared_kv = make_session_kv(shared_len as usize, &mut rng_shared_k, &mut rng_shared_v);

    let mut full_sessions = Vec::with_capacity(n_sessions);
    let mut q_hosts = Vec::with_capacity(n_sessions);
    let mut oracle_outs = Vec::with_capacity(n_sessions);
    let mut rng_q = Lcg(0xC0FFEE_u64);
    for i in 0..n_sessions {
        // Build the FULL per-session pool (shared prefix ++ divergent tail):
        // used for BOTH the oracle call and the tail_nsess FFI call, since
        // the FFI indexes block_table[p0] with p0 an ABSOLUTE page number
        // (kv_start + chunk_idx*CS)/page_size, not one relative to a
        // tail-only slice (H1, see run_cascade_shared_prefix_batch doc).
        let mut rng_tail_k = Lcg(0xA5A5_0000_u64 ^ ((i as u64) << 8));
        let mut rng_tail_v = Lcg(0x5A5A_1111_u64 ^ ((i as u64) << 8));
        let tail_kv = make_session_kv(tail_lens[i] as usize, &mut rng_tail_k, &mut rng_tail_v);

        // Full pool for the oracle: shared prefix bytes ++ this session's tail.
        let per_pos = N_KV_HEADS * HEAD_DIM;
        let shared_n_blocks = shared_kv.block_table.len();
        let tail_n_blocks = tail_kv.block_table.len();
        let mut k_bf16 = shared_kv.k_bf16.clone();
        let mut v_bf16 = shared_kv.v_bf16.clone();
        k_bf16.truncate((shared_len as usize) * per_pos);
        v_bf16.truncate((shared_len as usize) * per_pos);
        k_bf16.extend_from_slice(&tail_kv.k_bf16);
        v_bf16.extend_from_slice(&tail_kv.v_bf16);
        let mut block_table = Vec::with_capacity(shared_n_blocks + tail_n_blocks);
        block_table.extend_from_slice(&shared_kv.block_table);
        for j in 0..tail_n_blocks {
            block_table.push(shared_n_blocks as i32 + tail_kv.block_table[j]);
        }
        let n_blocks_total = block_table.len();
        let pool_pos = n_blocks_total * PAGE_SIZE;
        k_bf16.resize(pool_pos * per_pos, 0);
        v_bf16.resize(pool_pos * per_pos, 0);
        let full_kv = SessionKv { k_bf16, v_bf16, block_table, n_pos: pool_pos };

        let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
        let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
        let pos_start = attend_lens[i] - seq_q as i32;
        let oracle_out = oracle_single_session(&gpu, &q_host, &full_kv, seq_q, pos_start, scale);

        full_sessions.push(full_kv);
        q_hosts.push(q_host);
        oracle_outs.push(oracle_out);
    }

    let shared_cs = 1536i32; // only CS instantiated for GQA-6 cascade phase1.
    let tail_cs = tail_cs_for_len(*tail_lens.iter().max().unwrap(), (shared_len + shared_cs - 1) / shared_cs);
    let q_pooled = pool_q(&q_hosts);
    let cascade_outs = run_cascade_shared_prefix_batch(
        &gpu, &q_pooled, &shared_kv, &full_sessions, &attend_lens, shared_len, seq_q, shared_cs, tail_cs, scale,
    );

    let mut all_pass = true;
    for i in 0..n_sessions {
        assert_eq!(count_nans(&cascade_outs[i]), 0, "session {i}: NaN/Inf in cascade output");
        let r = diff_report(&oracle_outs[i], &cascade_outs[i]);
        all_pass &= verdict(&format!("cascade_shared_prefix session={i} tail_len={}", tail_lens[i]), &r);
    }
    assert!(all_pass, "gqa6_cascade_shared_prefix_vs_oracle: one or more sessions FAILed T1 tolerance");
    println!("*** PASS (GQA-6 cascade shared-prefix vs oracle) ***");
}

// ===========================================================================
// T2 — coverage matrix: QLEN × N (tail path, runtime) fully crossed, 4×6=24
// cells minimum. Divergent attend_lens per cell (mixing %16==0 and !=0).
// kv_start=0 for this sweep (kv_start axis covered separately below).
// ===========================================================================
#[test]
fn gqa6_tail_qlen_x_n_coverage() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let qlens: &[usize] = &[1, 2, 3, 4];
    let ns: &[usize] = &[1, 2, 3, 5, 8, 16];

    let mut all_pass = true;
    let mut n_cells = 0usize;
    for &seq_q in qlens {
        for &n_sessions in ns {
            n_cells += 1;
            // Divergent attend_lens: base + session-dependent offset, mixing
            // attend_len%16==0 and !=0 across the batch.
            let base = 2048i32;
            let attend_lens: Vec<i32> = (0..n_sessions)
                .map(|i| base + seq_q as i32 + (i as i32) * 37) // 37 is coprime to 16
                .collect();
            let (sessions, q_hosts, oracle_outs) =
                build_sessions_and_oracle(&gpu, &attend_lens, seq_q, scale, 0x2222_0000 ^ ((seq_q as u64) << 8) ^ (n_sessions as u64));

            let tail_cs = tail_cs_for_len(*attend_lens.iter().max().unwrap(), 0);
            let q_pooled = pool_q(&q_hosts);
            let cascade_outs =
                run_tail_nsess_batch(&gpu, &q_pooled, &sessions, &attend_lens, seq_q, 0, 0, tail_cs, scale);

            let mut cell_pass = true;
            for i in 0..n_sessions {
                assert_eq!(count_nans(&cascade_outs[i]), 0, "QLEN={seq_q} N={n_sessions} session={i}: NaN/Inf");
                let r = diff_report(&oracle_outs[i], &cascade_outs[i]);
                cell_pass &= verdict(
                    &format!("QLEN={seq_q} N={n_sessions} tail_cs={tail_cs} session={i} attend_len={}", attend_lens[i]),
                    &r,
                );
            }
            all_pass &= cell_pass;
        }
    }
    assert!(n_cells >= 24, "coverage matrix must cross QLEN x N fully (>=24 cells), got {n_cells}");
    assert!(all_pass, "gqa6_tail_qlen_x_n_coverage: one or more cells FAILed (rc=1 or tolerance)");
    println!("*** PASS (GQA-6 tail QLEN x N coverage, {n_cells} cells) ***");
}

// ===========================================================================
// T2 — kv_start axis: {0, small page-aligned, large page-aligned}. QLEN=1, N=4.
//
// H2: with `chunk_base=0` the tail kernel only ever attends to
// `[kv_start, attend_len)` — it never sees or accounts for `[0, kv_start)`.
// So the oracle here must compute that SAME slice (not the full
// `[0, attend_len)` range) to be a comparable quantity. We build one
// contiguous logical K/V stream per session covering `[0, attend_len)`, then
// carve it into (a) a full-range paged pool with the REAL `kv_start` (for
// the kernel under test, whose block_table indexing is absolute — see
// `run_cascade_shared_prefix_batch` doc / H1) and (b) a tail-only paged pool
// re-based at position 0 holding the IDENTICAL `[kv_start, attend_len)`
// bytes (for the oracle call, run with kv_start=0 semantics on that slice).
// ===========================================================================
#[test]
fn gqa6_tail_kv_start_coverage() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let seq_q = 1usize;
    let n_sessions = 4usize;
    // kv_start MUST be page-aligned — it is part of the FFI's contract, now
    // enforced by `if (kv_start % page_size != 0) return 1;` in
    // `laiath_esimd_cascade_tail_phase1_nsess_lgrf`
    // (sdp_cascade_shared_lgrf.cpp): the DPAS tail floors K/V addressing to a
    // 16-token tile while the causal mask uses the unfloored offset, so a
    // non-aligned kv_start misaligns mask against loaded rows. Every real
    // caller passes 0 (whole sequence as tail) or the radix `shared_len`
    // (a whole multiple of page_size by block construction), so non-aligned
    // kv_start is an invalid input, not an unsupported-but-valid shape.
    // Coverage below spans zero / small / large magnitudes, all page-aligned.
    let kv_starts: &[i32] = &[0, 64 * 20, 101376];
    let per_pos = N_KV_HEADS * HEAD_DIM;

    let mut all_pass = true;
    for &kv_start in kv_starts {
        // attend_lens must exceed kv_start; mix attend_len%16==0 and !=0.
        let base = kv_start + 2048;
        let attend_lens: Vec<i32> = (0..n_sessions).map(|i| base + (i as i32) * 37).collect();

        let mut sessions = Vec::with_capacity(n_sessions); // full [0,attend_len) pool, for the kernel under test.
        let mut q_hosts = Vec::with_capacity(n_sessions);
        let mut oracle_outs = Vec::with_capacity(n_sessions);
        let mut rng_q = Lcg(0x3333_0000_u64 ^ (kv_start as u64) ^ 0xC0FFEE);
        for (i, &attend_len) in attend_lens.iter().enumerate() {
            let mut rng_k = Lcg(0x3333_0000_u64 ^ (kv_start as u64) ^ 0xA5A5_0000_u64 ^ ((i as u64) << 8));
            let mut rng_v = Lcg(0x3333_0000_u64 ^ (kv_start as u64) ^ 0x5A5A_1111_u64 ^ ((i as u64) << 8));
            let (k_logical, v_logical) = gen_kv_logical(attend_len as usize, &mut rng_k, &mut rng_v);

            let full_kv = page_scramble_kv(
                &k_logical, &v_logical, attend_len as usize,
                0xDEAD_BEEF_u64 ^ (attend_len as u64) ^ ((i as u64) << 16),
            );

            let tail_len = attend_len - kv_start;
            let tail_k_logical = &k_logical[(kv_start as usize) * per_pos..];
            let tail_v_logical = &v_logical[(kv_start as usize) * per_pos..];
            let tail_kv_for_oracle = page_scramble_kv(
                tail_k_logical, tail_v_logical, tail_len as usize,
                0xFEED_FACE_u64 ^ (tail_len as u64) ^ ((i as u64) << 16),
            );

            let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
            let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
            let pos_start_oracle = tail_len - seq_q as i32;
            let oracle_out = oracle_single_session(&gpu, &q_host, &tail_kv_for_oracle, seq_q, pos_start_oracle, scale);

            sessions.push(full_kv);
            q_hosts.push(q_host);
            oracle_outs.push(oracle_out);
        }

        let max_tail_len = attend_lens.iter().map(|&a| a - kv_start).max().unwrap();
        let tail_cs = tail_cs_for_len(max_tail_len, 0);
        let q_pooled = pool_q(&q_hosts);
        let cascade_outs =
            run_tail_nsess_batch(&gpu, &q_pooled, &sessions, &attend_lens, seq_q, kv_start, 0, tail_cs, scale);

        for i in 0..n_sessions {
            assert_eq!(count_nans(&cascade_outs[i]), 0, "kv_start={kv_start} session={i}: NaN/Inf");
            let r = diff_report(&oracle_outs[i], &cascade_outs[i]);
            all_pass &= verdict(&format!("kv_start={kv_start} session={i} attend_len={}", attend_lens[i]), &r);
        }
    }
    assert!(all_pass, "gqa6_tail_kv_start_coverage: one or more cases FAILed");
    println!("*** PASS (GQA-6 tail kv_start coverage: 0 / small page-aligned / large page-aligned) ***");
}

// ===========================================================================
// T2 — cascade N (compile-time) ∈ {2,3,4,8}, CS=1536 (the only cascade CS
// instantiated for GQA-6). Small QLEN sweep {1,4} crossed in.
// ===========================================================================
#[test]
fn gqa6_cascade_n_coverage() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let shared_len = 1536i32 * 2; // page-aligned (3072 = 48*64), multiple of shared_cs too.
    let shared_cs = 1536i32;
    let ns: &[usize] = &[2, 3, 4, 8];
    let qlens: &[usize] = &[1, 4];

    let mut rng_shared_k = Lcg(0xC0DE_C0DE_u64);
    let mut rng_shared_v = Lcg(0xFEED_FACE_u64);
    let shared_kv = make_session_kv(shared_len as usize, &mut rng_shared_k, &mut rng_shared_v);

    let mut all_pass = true;
    for &seq_q in qlens {
        for &n_sessions in ns {
            let tail_lens: Vec<i32> = (0..n_sessions).map(|i| 256 + (i as i32) * 37).collect();
            let attend_lens: Vec<i32> = tail_lens.iter().map(|&t| shared_len + t).collect();

            let mut full_sessions = Vec::with_capacity(n_sessions);
            let mut q_hosts = Vec::with_capacity(n_sessions);
            let mut oracle_outs = Vec::with_capacity(n_sessions);
            let mut rng_q = Lcg(0x4444_0000_u64 ^ ((seq_q as u64) << 8) ^ (n_sessions as u64));
            for i in 0..n_sessions {
                let mut rng_tail_k = Lcg(0xA5A5_2000_u64 ^ ((i as u64) << 8) ^ ((n_sessions as u64) << 16));
                let mut rng_tail_v = Lcg(0x5A5A_3000_u64 ^ ((i as u64) << 8) ^ ((n_sessions as u64) << 16));
                let tail_kv = make_session_kv(tail_lens[i] as usize, &mut rng_tail_k, &mut rng_tail_v);

                let per_pos = N_KV_HEADS * HEAD_DIM;
                let shared_n_blocks = shared_kv.block_table.len();
                let tail_n_blocks = tail_kv.block_table.len();
                let mut k_bf16 = shared_kv.k_bf16.clone();
                let mut v_bf16 = shared_kv.v_bf16.clone();
                k_bf16.truncate((shared_len as usize) * per_pos);
                v_bf16.truncate((shared_len as usize) * per_pos);
                k_bf16.extend_from_slice(&tail_kv.k_bf16);
                v_bf16.extend_from_slice(&tail_kv.v_bf16);
                let mut block_table = Vec::with_capacity(shared_n_blocks + tail_n_blocks);
                block_table.extend_from_slice(&shared_kv.block_table);
                for j in 0..tail_n_blocks {
                    block_table.push(shared_n_blocks as i32 + tail_kv.block_table[j]);
                }
                let n_blocks_total = block_table.len();
                let pool_pos = n_blocks_total * PAGE_SIZE;
                k_bf16.resize(pool_pos * per_pos, 0);
                v_bf16.resize(pool_pos * per_pos, 0);
                let full_kv = SessionKv { k_bf16, v_bf16, block_table, n_pos: pool_pos };

                let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
                let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
                let pos_start = attend_lens[i] - seq_q as i32;
                let oracle_out = oracle_single_session(&gpu, &q_host, &full_kv, seq_q, pos_start, scale);

                full_sessions.push(full_kv);
                q_hosts.push(q_host);
                oracle_outs.push(oracle_out);
            }

            let chunk_base = (shared_len + shared_cs - 1) / shared_cs;
            let tail_cs = tail_cs_for_len(*tail_lens.iter().max().unwrap(), chunk_base);
            let q_pooled = pool_q(&q_hosts);
            let cascade_outs = run_cascade_shared_prefix_batch(
                &gpu, &q_pooled, &shared_kv, &full_sessions, &attend_lens, shared_len, seq_q, shared_cs, tail_cs, scale,
            );

            let mut cell_pass = true;
            for i in 0..n_sessions {
                assert_eq!(count_nans(&cascade_outs[i]), 0, "N={n_sessions} QLEN={seq_q} session={i}: NaN/Inf");
                let r = diff_report(&oracle_outs[i], &cascade_outs[i]);
                cell_pass &= verdict(&format!("cascade N={n_sessions} QLEN={seq_q} session={i}"), &r);
            }
            all_pass &= cell_pass;
        }
    }
    assert!(all_pass, "gqa6_cascade_n_coverage: one or more cells FAILed");
    println!("*** PASS (GQA-6 cascade N coverage {{2,3,4,8}} x QLEN {{1,4}}) ***");
}

// ===========================================================================
// seq_q 5..=8 — the DFlash2 MxN batched-verify widening (block_size=8).
//
// The `seq_q <= 4` ceiling was raised to 8 on all three GQA-6 FFI entries in
// `sdp_cascade_shared_lgrf.cpp` (tail_nsess :1594-1613, shared_prefix
// :1360-1376, phase2_merge :1284-1305) plus the G6 dispatch rows
// (:1680-1684 tail, :1435-1447 shared). Nothing in the DPAS decomposition,
// the causal mask, or the part_* addressing was touched, because none of it
// depends on QLEN (MTILE = qpk, MT = POOL_AXIS/MTILE = QLEN).
//
// WHY NOT A DIRECT QLEN=8 ORACLE CALL: the per-session reference kernel used
// by the QLEN<=4 tests above is only instantiated for QLEN 1..4 at this shape.
// Two independent gates replace it, and together they are STRONGER than a
// single oracle comparison would be:
//
//   S1 (bit-exact) `..._seq_q5to8_batch_bitexact_vs_sequential`
//       N-session batched == N sequential n_sessions=1 calls, BIT-FOR-BIT.
//       This is the batching contract itself, and unlike a tolerance gate it
//       cannot be passed by a kernel that silently drops or duplicates work
//       across the session axis.
//
//   S2 (numeric) `..._seq_q8_rowwise_vs_qlen1_oracle`
//       Row qi of a seq_q=8 causal call attends exactly [0, history+qi], i.e.
//       the SAME range as a seq_q=1 decode at pos_start = history+qi. So each
//       of the 8 rows is compared against the already-validated QLEN=1 oracle.
//       This is the lossless spec-decode contract ("MTP matches AR") and it
//       independently pins the QLEN-dependent pieces: the causal mask
//       (history = attend_len - QLEN) and the part_* slot stride
//       ((chunk*QLEN + qi)*HEADQ + qh). A wrong QLEN would misplace rows or
//       mis-mask them and S2 would fire even though S1 still passed.
//
//   S3 (decomposition) `..._seq_q8_cascade_shared_prefix_vs_fullrange_tail`
//       shared-prefix cascade [0,S) + causal tail [S,attend) merged == the
//       same range computed as ONE full-range causal tail (kv_start=0). Covers
//       the shared-prefix kernel's own QLEN 5..8 instantiations, which S1/S2
//       do not touch.
// ===========================================================================

/// S1 — batched vs sequential BIT-EXACTNESS at seq_q in {5,6,7,8}.
///
/// Sessions are independent in this kernel (thread (sess, chunk, kvh, m_tile)
/// reads only session `sess`'s q/pool/block_table and writes only its own
/// part_* region; no SLM sharing, no atomics), so batching must be bit-exact,
/// not merely close. `tail_cs` is pinned to ONE value across both routes —
/// a different CS would repartition the online-softmax chunks and legitimately
/// change the low bits.
#[test]
fn gqa6_tail_nsess_seq_q5to8_batch_bitexact_vs_sequential() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let mut all_pass = true;
    for seq_q in 5usize..=8 {
        let n_sessions = 4usize;
        // Divergent attend_lens; 37 is coprime to 16 so the batch mixes
        // attend_len % 16 == 0 and != 0 (partial-final-DPAS-tile coverage).
        let attend_lens: Vec<i32> =
            (0..n_sessions).map(|i| 2048 + seq_q as i32 + (i as i32) * 37).collect();
        let (sessions, q_hosts) =
            build_sessions_only(&attend_lens, seq_q, 0x5555_0000 ^ (seq_q as u64));

        // ONE CS for both routes (see doc comment).
        let tail_cs = tail_cs_for_len(*attend_lens.iter().max().unwrap(), 0);

        let q_pooled = pool_q(&q_hosts);
        let batched = run_tail_nsess_batch(
            &gpu, &q_pooled, &sessions, &attend_lens, seq_q, 0, 0, tail_cs, scale,
        );

        for i in 0..n_sessions {
            let seq_out = run_tail_nsess_batch(
                &gpu, &q_hosts[i], &sessions[i..i + 1], &attend_lens[i..i + 1],
                seq_q, 0, 0, tail_cs, scale,
            );
            assert_eq!(count_nans(&batched[i]), 0, "seq_q={seq_q} session={i}: NaN/Inf batched");
            assert_eq!(count_nans(&seq_out[0]), 0, "seq_q={seq_q} session={i}: NaN/Inf sequential");
            let n_diff = batched[i].iter().zip(seq_out[0].iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let first = batched[i].iter().zip(seq_out[0].iter())
                .position(|(a, b)| a.to_bits() != b.to_bits());
            let pass = n_diff == 0;
            println!(
                "[bitexact seq_q={seq_q} N={n_sessions} tail_cs={tail_cs} session={i} \
                 attend_len={}] {} bitdiff={}/{}{}",
                attend_lens[i],
                if pass { "PASS" } else { "FAIL" },
                n_diff, batched[i].len(),
                match first {
                    Some(j) => format!(
                        " first@{j} batched={:e} sequential={:e}", batched[i][j], seq_out[0][j]),
                    None => String::new(),
                },
            );
            all_pass &= pass;
        }
    }
    assert!(all_pass,
        "gqa6_tail_nsess_seq_q5to8_batch_bitexact_vs_sequential: batched output is NOT \
         bit-identical to N sequential single-session calls");
    println!("*** PASS (GQA-6 tail_nsess seq_q 5..8 batched == sequential, bit-exact) ***");
}

/// S2 — seq_q=8 row-wise vs the QLEN=1 oracle (lossless verify contract).
#[test]
fn gqa6_tail_nsess_seq_q8_rowwise_vs_qlen1_oracle() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let seq_q = 8usize;
    let n_sessions = 4usize;
    let attend_lens: Vec<i32> =
        (0..n_sessions).map(|i| 2048 + seq_q as i32 + (i as i32) * 37).collect();
    let (sessions, q_hosts) = build_sessions_only(&attend_lens, seq_q, 0x6666_0000);

    let tail_cs = tail_cs_for_len(*attend_lens.iter().max().unwrap(), 0);
    let q_pooled = pool_q(&q_hosts);
    let got = run_tail_nsess_batch(
        &gpu, &q_pooled, &sessions, &attend_lens, seq_q, 0, 0, tail_cs, scale,
    );

    let row_sz = N_Q_HEADS * HEAD_DIM;
    let mut all_pass = true;
    for i in 0..n_sessions {
        assert_eq!(count_nans(&got[i]), 0, "session={i}: NaN/Inf");
        let history = attend_lens[i] - seq_q as i32;
        for qi in 0..seq_q {
            // Row qi attends [0, history+qi] == a seq_q=1 decode at that pos.
            let q_row = &q_hosts[i][qi * row_sz..(qi + 1) * row_sz];
            let oracle_row =
                oracle_single_session(&gpu, q_row, &sessions[i], 1, history + qi as i32, scale);
            let got_row = &got[i][qi * row_sz..(qi + 1) * row_sz];
            let r = diff_report(&oracle_row, got_row);
            all_pass &= verdict(
                &format!("rowwise seq_q=8 session={i} attend_len={} qi={qi} (oracle pos_start={})",
                         attend_lens[i], history + qi as i32),
                &r,
            );
        }
    }
    assert!(all_pass,
        "gqa6_tail_nsess_seq_q8_rowwise_vs_qlen1_oracle: at least one seq_q=8 row does not \
         match the QLEN=1 decode of its own causal range");
    println!("*** PASS (GQA-6 tail_nsess seq_q=8 rowwise == QLEN=1 oracle) ***");
}

/// S3 — seq_q=8 shared-prefix cascade + tail == the same range as ONE
/// full-range causal tail. Exercises the shared-prefix kernel's new QLEN 5..8
/// instantiations. Tolerance (not bit-exact) by construction: the two routes
/// partition the online-softmax over different chunk boundaries, so the fp32
/// summation order differs.
#[test]
fn gqa6_seq_q8_cascade_shared_prefix_vs_fullrange_tail() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let seq_q = 8usize;
    let n_sessions = 4usize;
    let shared_cs = 1536i32;        // the only CS instantiated for the G6 cascade.
    let shared_len = shared_cs * 2; // 3072 = 48*64, page-aligned AND a CS multiple.
    let tail_lens: Vec<i32> = (0..n_sessions).map(|i| 256 + (i as i32) * 37).collect();
    let attend_lens: Vec<i32> = tail_lens.iter().map(|&t| shared_len + t).collect();

    let mut rng_shared_k = Lcg(0x7777_AAAA_u64);
    let mut rng_shared_v = Lcg(0x7777_BBBB_u64);
    let shared_kv = make_session_kv(shared_len as usize, &mut rng_shared_k, &mut rng_shared_v);

    // Full per-session pool = shared prefix bytes ++ that session's own tail,
    // as ONE contiguous paged pool (the tail FFI indexes block_table[p0] with
    // an ABSOLUTE page number — see `run_cascade_shared_prefix_batch`'s doc).
    let mut full_sessions = Vec::with_capacity(n_sessions);
    let mut q_hosts = Vec::with_capacity(n_sessions);
    let mut rng_q = Lcg(0x7777_C0FFEE_u64);
    for i in 0..n_sessions {
        let mut rng_tail_k = Lcg(0x7777_0000_u64 ^ ((i as u64) << 8));
        let mut rng_tail_v = Lcg(0x7777_1111_u64 ^ ((i as u64) << 8));
        let tail_kv = make_session_kv(tail_lens[i] as usize, &mut rng_tail_k, &mut rng_tail_v);

        let per_pos = N_KV_HEADS * HEAD_DIM;
        let shared_n_blocks = shared_kv.block_table.len();
        let tail_n_blocks = tail_kv.block_table.len();
        let mut k_bf16 = shared_kv.k_bf16.clone();
        let mut v_bf16 = shared_kv.v_bf16.clone();
        k_bf16.truncate((shared_len as usize) * per_pos);
        v_bf16.truncate((shared_len as usize) * per_pos);
        k_bf16.extend_from_slice(&tail_kv.k_bf16);
        v_bf16.extend_from_slice(&tail_kv.v_bf16);
        let mut block_table = Vec::with_capacity(shared_n_blocks + tail_n_blocks);
        block_table.extend_from_slice(&shared_kv.block_table);
        for j in 0..tail_n_blocks {
            block_table.push(shared_n_blocks as i32 + tail_kv.block_table[j]);
        }
        let pool_pos = block_table.len() * PAGE_SIZE;
        k_bf16.resize(pool_pos * per_pos, 0);
        v_bf16.resize(pool_pos * per_pos, 0);
        full_sessions.push(SessionKv { k_bf16, v_bf16, block_table, n_pos: pool_pos });

        let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
        q_hosts.push((0..q_sz).map(|_| rng_q.next_f32_uniform()).collect::<Vec<f32>>());
    }
    let q_pooled = pool_q(&q_hosts);

    // Route A: shared-prefix cascade [0, shared_len) + causal tail.
    let chunk_base = (shared_len + shared_cs - 1) / shared_cs;
    let tail_cs_a = tail_cs_for_len(*tail_lens.iter().max().unwrap(), chunk_base);
    let route_a = run_cascade_shared_prefix_batch(
        &gpu, &q_pooled, &shared_kv, &full_sessions, &attend_lens, shared_len, seq_q,
        shared_cs, tail_cs_a, scale,
    );

    // Route B: ONE full-range causal tail over [0, attend_len). Equivalent
    // because shared_len <= attend_len - seq_q = history, so every shared
    // token is inside EVERY query row's causal span — i.e. the shared range
    // really is non-causal for all rows (the kernel's own §594-596 argument).
    let tail_cs_b = tail_cs_for_len(*attend_lens.iter().max().unwrap(), 0);
    let route_b = run_tail_nsess_batch(
        &gpu, &q_pooled, &full_sessions, &attend_lens, seq_q, 0, 0, tail_cs_b, scale,
    );

    let mut all_pass = true;
    for i in 0..n_sessions {
        assert_eq!(count_nans(&route_a[i]), 0, "session={i}: NaN/Inf in cascade route");
        assert_eq!(count_nans(&route_b[i]), 0, "session={i}: NaN/Inf in full-range route");
        let r = diff_report(&route_b[i], &route_a[i]);
        all_pass &= verdict(
            &format!("seq_q=8 cascade(S={shared_len},cs={shared_cs},tail_cs={tail_cs_a}) vs \
                      fullrange(tail_cs={tail_cs_b}) session={i} attend_len={}",
                     attend_lens[i]),
            &r,
        );
    }
    assert!(all_pass,
        "gqa6_seq_q8_cascade_shared_prefix_vs_fullrange_tail: the shared-prefix + tail \
         decomposition does not reproduce the full-range causal result at seq_q=8");
    println!("*** PASS (GQA-6 seq_q=8 shared-prefix cascade == full-range tail) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
