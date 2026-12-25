// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Cascade shared-prefix + tail-phase1 + phase2-merge — kernel ULT.
//!
//! PR #906 ("sdp-nsession-dpas-unify", 36c08b77) added the DPAS cascade
//! shared-prefix multi-session decode SDP + n-session-batched tail phase1
//! kernels in `sycl/sdp_cascade_shared_lgrf.cpp` with ZERO test coverage of
//! its own changes. This file gates the 3 FFI entries:
//!   - `laiath_esimd_cascade_shared_prefix_sdp_lgrf`   (shared prefix, pooled
//!     over N sessions, DPAS, non-causal over [0..shared_len))
//!   - `laiath_esimd_cascade_tail_phase1_nsess_lgrf`    (per-session causal
//!     tail, N sessions batched into one launch via device pointer arrays)
//!   - `laiath_esimd_cascade_phase2_merge_lgrf`         (online-softmax LSE
//!     merge over the {shared} ∪ {tail} partials)
//!
//! Oracle: there is no independent CPU reference for the fused cascade path
//! (see task brief). Instead we run the EXISTING, already-covered flat/
//! single-session paged multiq SDP kernel
//! (`laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`,
//! covered by `gpu_turboquant_paged_sdp_ult.rs`'s ref path and by its own
//! sibling ULTs) independently per session over the FULL kv range
//! (shared-prefix + that session's own divergent tail) as ground truth, then
//! compare the cascade path's merged output (shared-phase1 ⊕ tail-phase1 ⊕
//! phase2-merge) against it via cossim ≥ 0.9999. This mirrors the doc
//! comment at `sdp_cascade_shared_lgrf.cpp:1256-1264`/542-544: "full
//! per-session causal SDP == DPAS-shared[0..S) ⊕ tail[S..pos+m) ⊕ phase2".
//!
//! Shapes: Qwen 3.6 FA (HEAD_DIM=256, N_Q_HEADS=16, N_KV_HEADS=2) — the ONLY
//! shape the cascade kernels dispatch (hard-coded guards in the .cpp).
//! page_size MUST be exactly 64 for the shared-prefix kernel (DPAS tile
//! alignment, `sdp_cascade_shared_lgrf.cpp:1292`) — we build ALL KV pools at
//! page_size=64 so the same pool serves both the oracle and cascade calls.
//!
//! Run:
//! ```cmd
//! cargo build -p laiath-kernels --release --features sycl
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test cascade_shared_tail_phase1_ult -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 256;
const N_Q_HEADS: usize = 16;
const N_KV_HEADS: usize = 2;
const PAGE_SIZE: usize = 64; // hard-required by the shared-prefix cascade kernel.
const MAX_CHUNK_TOTAL: usize = 256; // FFI-side chunk_num<=256 guard (matches engine's MAX_CHUNK_TOTAL).

// Verify-shape qhpt mapping used by the oracle kernel's dispatch table
// (sdp_decode_multiq_v2_lgrf.cpp): seq_q=1->qhpt=2, 2->4, 3->6, 4->4.
fn qhpt_for_seq_q(seq_q: usize) -> i32 {
    match seq_q {
        1 => 2,
        2 => 4,
        3 => 6,
        4 => 4,
        _ => panic!("seq_q must be in 1..=4, got {seq_q}"),
    }
}

// ---------------------------------------------------------------------------
// Deterministic LCG (copied verbatim from gpu_turboquant_paged_sdp_ult.rs
// lines 67-89 — established per-file-duplication convention, no common.rs).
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
        ((u - 0.5) * 1.0) as f32
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

// ---------------------------------------------------------------------------
// cossim + compare_elementwise (copied from gpu_turboquant_paged_sdp_ult.rs
// lines 91-177, trimmed to what this file needs).
// ---------------------------------------------------------------------------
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

fn count_nans(a: &[f32]) -> usize {
    a.iter().filter(|x| x.is_nan() || x.is_infinite()).count()
}

struct CompareReport {
    cossim: f32,
    max_abs: f32,
    n_diff_1em4: usize,
}

fn compare_elementwise(label_a: &str, label_b: &str, a: &[f32], b: &[f32]) -> CompareReport {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0f32;
    let mut n_diff_1em4 = 0usize;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        if d > 1e-4 {
            n_diff_1em4 += 1;
        }
    }
    let cossim_val = cossim(a, b);
    println!(
        "  {label_a} vs {label_b}: cossim={cossim_val:.6} max_abs={max_abs:.3e} n>1e-4={n_diff_1em4}/{}",
        a.len(),
    );
    CompareReport { cossim: cossim_val, max_abs, n_diff_1em4 }
}

const COSSIM_GATE: f32 = 0.9999;

fn ult_assert(cs_val: f32, label: &str) {
    assert!(cs_val >= COSSIM_GATE, "{label}: cossim {cs_val:.6} < gate {COSSIM_GATE:.6}");
}

// ---------------------------------------------------------------------------
// Per-session scrambled-paged bf16 KV pool (page_size=64). The block_table is
// a Fisher-Yates scrambed mapping; the pool data is scattered into physical
// pages according to bt so that the kernel (which resolves logical pages
// through bt) sees the same logical data.
// ---------------------------------------------------------------------------
struct SessionKv {
    k_bf16: Vec<u16>, // [pool_pos, N_KV_HEADS, HEAD_DIM]
    v_bf16: Vec<u16>,
    block_table: Vec<i32>, // scrambled: logical page -> physical page
    n_pos: usize,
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

fn make_session_kv(n_pos: usize, rng_k: &mut Lcg, rng_v: &mut Lcg) -> SessionKv {
    let n_blocks = n_pos.div_ceil(PAGE_SIZE);
    let pool_pos = n_blocks * PAGE_SIZE; // full pages allocated
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let total_elems = pool_pos * per_pos;
    // Generate data in logical order first
    let mut k_logical = vec![0u16; total_elems];
    let mut v_logical = vec![0u16; total_elems];
    for pos in 0..n_pos {
        for i in 0..per_pos {
            k_logical[pos * per_pos + i] = f32_to_bf16(rng_k.next_f32_normal());
            v_logical[pos * per_pos + i] = f32_to_bf16(rng_v.next_f32_normal());
        }
    }
    // Scramble: build random block_table and scatter data into physical pages
    let block_table = scramble_block_table(n_blocks, 0xDEAD_BEEF_u64);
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

// ---------------------------------------------------------------------------
// Oracle: run the already-covered flat/single-session paged multiq SDP
// kernel over the FULL kv range [0..attend_len) for one session. Returns the
// f32 output [seq_q, N_Q_HEADS, HEAD_DIM].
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
    // CS ladder matching the oracle's own dispatch table (chunk_num<=64 cap):
    // pick the smallest CS in {128,256,512,1024,2048} such that
    // ceil(attend_len/cs) <= 64.
    let cs = *[128i32, 256, 512, 1024, 2048]
        .iter()
        .find(|&&cs| (attend_len + cs - 1) / cs <= 64)
        .unwrap_or_else(|| panic!("no CS in oracle ladder covers attend_len={attend_len}"));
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
            0,  // fa_layer_rank
            0,  // window_len = 0 (causal-only, Qwen)
        )
    };
    assert_eq!(rc, 0, "oracle paged multiq SDP rc={rc} (seq_q={seq_q} attend_len={attend_len} cs={cs})");
    gpu.sync();
    let mut h_out = vec![0f32; q_sz];
    d_out.copy_to_host(&mut h_out).unwrap();
    h_out
}

// ---------------------------------------------------------------------------
// Cascade path: shared-prefix phase1 (pooled over N sessions) + per-session
// tail phase1 (n-sess-batched) + phase2 merge.
// Returns per-session merged f32 outputs, each [seq_q, N_Q_HEADS, HEAD_DIM].
// ---------------------------------------------------------------------------
fn run_cascade(
    gpu: &GpuDevice,
    q_pooled_host: &[f32], // [n_sessions, seq_q, N_Q_HEADS, HEAD_DIM]
    sessions: &[SessionKv],
    shared_len: i32,
    seq_q: usize,
    shared_cs: i32,
    tail_cs: i32,
    scale: f32,
    actual_attend_lens: &[i32],
) -> Vec<Vec<f32>> {
    let n_sessions = sessions.len();
    assert!(n_sessions >= 1);
    let q_sz_per_session = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_sz_total = n_sessions * q_sz_per_session;
    assert_eq!(q_pooled_host.len(), q_sz_total);

    let d_q = gpu.alloc::<f32>(q_sz_total).unwrap();
    d_q.copy_from_host(q_pooled_host).unwrap();

    // part_session_stride: MAX_CHUNK_TOTAL * seq_q * N_Q_HEADS rows reserved
    // per session (matches engine's cascade_part_session_stride convention).
    let part_session_stride = (MAX_CHUNK_TOTAL * seq_q * N_Q_HEADS) as i32;
    let part_rows_total = n_sessions * part_session_stride as usize;
    let d_part_out = gpu.alloc::<f32>(part_rows_total * HEAD_DIM).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_rows_total).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_rows_total).unwrap();
    // Zero all part_* buffers: phase2 only reads [0..chunk_num) per session
    // so this isn't strictly required, but matches sibling-file hygiene
    // (catches "stale content masks a real bug" failure modes).
    d_part_out.copy_from_host(&vec![0f32; part_rows_total * HEAD_DIM]).unwrap();
    d_part_max.copy_from_host(&vec![0f32; part_rows_total]).unwrap();
    d_part_lse.copy_from_host(&vec![0f32; part_rows_total]).unwrap();

    // ---- Shared-prefix phase1: pool all sessions over [0..shared_len). All
    // sessions must share the SAME KV pool + block_table over the shared
    // range in production (radix-dedup). For this ULT we build ONE shared
    // pool (identical for every session) and additionally give every session
    // its own extended pool (shared prefix ++ divergent tail) for the oracle
    // + per-session tail phase1 calls.
    let shared_kv = &sessions[0]; // shared_len tokens are identical to session 0's prefix by construction.
    let d_shared_k = gpu.alloc::<u16>(shared_kv.k_bf16.len()).unwrap();
    d_shared_k.copy_from_host(&shared_kv.k_bf16).unwrap();
    let d_shared_v = gpu.alloc::<u16>(shared_kv.v_bf16.len()).unwrap();
    d_shared_v.copy_from_host(&shared_kv.v_bf16).unwrap();
    let d_shared_bt = gpu.alloc::<i32>(shared_kv.block_table.len()).unwrap();
    d_shared_bt.copy_from_host(&shared_kv.block_table).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_cascade_shared_prefix_sdp_lgrf(
            d_q.as_ptr(),
            d_part_out.as_mut_ptr(),
            d_part_max.as_mut_ptr(),
            d_part_lse.as_mut_ptr(),
            part_session_stride,
            n_sessions as i32,
            seq_q as i32,
            shared_len,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            shared_cs,
            d_shared_k.as_ptr(),
            d_shared_v.as_ptr(),
            d_shared_bt.as_ptr(),
            PAGE_SIZE as i32,
            0, // fa_layer_rank
        )
    };
    assert_eq!(rc, 0, "shared_prefix_sdp rc={rc} (n_sessions={n_sessions} seq_q={seq_q} shared_len={shared_len} cs={shared_cs})");
    let chunk_num_shared = ((shared_len + shared_cs - 1) / shared_cs) as i32;

    // ---- Per-session tail phase1: [shared_len .. pos_i+seq_q) causal.
    let mut chunk_num_tail = vec![0i32; n_sessions];
    let mut attend_lens = vec![0i32; n_sessions];
    assert_eq!(actual_attend_lens.len(), n_sessions, "actual_attend_lens length must match n_sessions");
    for (i, sess) in sessions.iter().enumerate() {
        let attend_len = actual_attend_lens[i];
        attend_lens[i] = attend_len;
        let tail_len = attend_len - shared_len;
        assert!(tail_len >= 0, "session {i}: attend_len {attend_len} < shared_len {shared_len}");
        chunk_num_tail[i] = (tail_len + tail_cs - 1) / tail_cs;
    }
    let max_chunk_num_tail = *chunk_num_tail.iter().max().unwrap();
    for (i, &cn) in chunk_num_tail.iter().enumerate() {
        assert!(
            chunk_num_shared + cn <= MAX_CHUNK_TOTAL as i32,
            "session {i}: chunk_num_shared({chunk_num_shared}) + chunk_num_tail({cn}) > {MAX_CHUNK_TOTAL}"
        );
    }

    {
        // ---- N-session-batched tail phase1: device pointer arrays (u64,
        // matches the production convention in
        // engine-base/src/model/forward/qwen/verify.rs:1176-1199).
        let k_ptrs: Vec<u64> = sessions.iter().map(|s| {
            let d = gpu.alloc::<u16>(s.k_bf16.len()).unwrap();
            d.copy_from_host(&s.k_bf16).unwrap();
            let p = d.as_ptr() as u64;
            std::mem::forget(d); // keep the allocation alive for the kernel call below.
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
        d_attend_lens.copy_from_host(&attend_lens).unwrap();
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
                shared_len,       // kv_start
                chunk_num_shared, // chunk_base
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
        assert_eq!(rc, 0, "tail_phase1_nsess rc={rc} (n_sessions={n_sessions} seq_q={seq_q} tail_cs={tail_cs})");
    }
    gpu.sync();

    // ---- Phase2 merge, per session.
    let mut outs = Vec::with_capacity(n_sessions);
    for (i, &cn_tail) in chunk_num_tail.iter().enumerate() {
        let chunk_num_i = chunk_num_shared + cn_tail;
        let part_out_i = unsafe { d_part_out.as_ptr().add(i * part_session_stride as usize * HEAD_DIM) };
        let part_max_i = unsafe { d_part_max.as_ptr().add(i * part_session_stride as usize) };
        let part_lse_i = unsafe { d_part_lse.as_ptr().add(i * part_session_stride as usize) };
        let d_dst = gpu.alloc::<f32>(q_sz_per_session).unwrap();
        let rc = unsafe {
            attention::laiath_esimd_cascade_phase2_merge_lgrf(
                part_out_i,
                part_max_i,
                part_lse_i,
                d_dst.as_mut_ptr(),
                seq_q as i32,
                N_Q_HEADS as i32,
                HEAD_DIM as i32,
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
// One-shot ULT runner: builds N sessions sharing a common prefix of
// `shared_len` tokens (page-aligned to 64) plus a per-session divergent tail
// of `tail_len` tokens, runs the oracle per session over the FULL range, runs
// the cascade path (shared phase1 + n-sess-batched tail phase1 +
// phase2 merge), and cossim-compares.
// ---------------------------------------------------------------------------
fn run_cascade_vs_oracle(
    n_sessions: usize,
    seq_q: usize,
    shared_len: i32,
    tail_len: i32,
    shared_cs: i32,
    tail_cs: i32,
    label: &str,
) {
    assert_eq!(shared_len % PAGE_SIZE as i32, 0, "shared_len must be page-aligned to {PAGE_SIZE}");
    let gpu = GpuDevice::init().expect("GPU init failed");
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    println!(
        "\n[{label}] n_sessions={n_sessions} seq_q={seq_q} shared_len={shared_len} tail_len={tail_len} \
         shared_cs={shared_cs} tail_cs={tail_cs}",
    );
    println!("  device={}", gpu.device_name());

    let n_pos = (shared_len + tail_len) as usize;

    // Build N sessions: identical shared prefix (built from a fixed seed so
    // every session's shared range is byte-identical, matching production
    // radix-dedup), independently random divergent tail per session.
    let mut rng_shared_k = Lcg(0xDEADBEEF_u64);
    let mut rng_shared_v = Lcg(0xFACE0FF_u64);
    let shared_kv = make_session_kv(shared_len as usize, &mut rng_shared_k, &mut rng_shared_v);

    let mut sessions = Vec::with_capacity(n_sessions);
    let mut q_hosts = Vec::with_capacity(n_sessions);
    let mut rng_q = Lcg(0xC0FFEE_u64);
    for s in 0..n_sessions {
        let mut rng_tail_k = Lcg(0xA5A5_0000_u64 ^ (s as u64) << 8);
        let mut rng_tail_v = Lcg(0x5A5A_1111_u64 ^ (s as u64) << 8);
        let tail_kv = make_session_kv(tail_len as usize, &mut rng_tail_k, &mut rng_tail_v);
        // Concatenate shared prefix + this session's tail into one flat pool
        // (page_size=64-aligned; shared_len is already a multiple of 64, so
        // the tail starts at a page boundary too — no cross-page splice).
        let per_pos = N_KV_HEADS * HEAD_DIM;
        let shared_n_blocks = shared_kv.block_table.len();
        let tail_n_blocks = tail_kv.block_table.len();
        // Build session pool: concatenate already-scrambled shared data +
        // already-scrambled tail data.
        let mut k_bf16 = shared_kv.k_bf16.clone();
        let mut v_bf16 = shared_kv.v_bf16.clone();
        k_bf16.truncate((shared_len as usize) * per_pos); // drop shared pool's own tail-page padding.
        v_bf16.truncate((shared_len as usize) * per_pos);
        k_bf16.extend_from_slice(&tail_kv.k_bf16);
        v_bf16.extend_from_slice(&tail_kv.v_bf16);
        // Build combined block_table: shared pages use the shared pool's
        // scrambled mapping; tail pages sit after the shared pages and use
        // the tail pool's mapping offset by shared_n_blocks.
        let mut block_table = Vec::with_capacity(shared_n_blocks + tail_n_blocks);
        block_table.extend_from_slice(&shared_kv.block_table);
        for i in 0..tail_n_blocks {
            block_table.push(shared_n_blocks as i32 + tail_kv.block_table[i]);
        }
        let n_blocks_total = block_table.len();
        let pool_pos = n_blocks_total * PAGE_SIZE;
        k_bf16.resize(pool_pos * per_pos, 0);
        v_bf16.resize(pool_pos * per_pos, 0);
        sessions.push(SessionKv { k_bf16, v_bf16, block_table, n_pos: pool_pos });

        let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
        let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
        q_hosts.push(q_host);
    }

    // ---- Oracle: independent full-range SDP per session.
    let mut oracle_outs = Vec::with_capacity(n_sessions);
    for s in 0..n_sessions {
        let pos_start = n_pos as i32 - seq_q as i32;
        let out = oracle_single_session(&gpu, &q_hosts[s], &sessions[s], seq_q, pos_start, scale);
        oracle_outs.push(out);
    }

    // ---- Cascade path: pooled Q across sessions.
    let mut q_pooled: Vec<f32> = Vec::with_capacity(n_sessions * seq_q * N_Q_HEADS * HEAD_DIM);
    for q in &q_hosts {
        q_pooled.extend_from_slice(q);
    }
    let cascade_outs = run_cascade(
        &gpu, &q_pooled, &sessions, shared_len, seq_q, shared_cs, tail_cs, scale,
        &vec![(shared_len + tail_len) as i32; n_sessions],
    );

    // ---- Compare per session.
    let mut worst_cossim = 1.0f32;
    for s in 0..n_sessions {
        assert_eq!(count_nans(&cascade_outs[s]), 0, "session {s}: cascade output has NaN/Inf");
        let r = compare_elementwise(
            &format!("oracle[s={s}]"), &format!("cascade[s={s}]"),
            &oracle_outs[s], &cascade_outs[s],
        );
        if r.cossim < worst_cossim {
            worst_cossim = r.cossim;
        }
        ult_assert(r.cossim, &format!("{label} session={s}"));
        assert!(r.max_abs.is_finite());
        let _ = r.n_diff_1em4;
    }
    println!("  [{label}] worst-session cossim={worst_cossim:.6}");
}

// ===========================================================================
// Shared-prefix phase1 chunk_size EXHAUSTIVE sweep — {128,256,512,1024,1536,
// 2048}, per user brief. Fixed small shape (n_sessions=3, seq_q=3, 1K
// bucket) so the sweep is fast; every boundary value is exercised at least
// once across this file (larger buckets below use a subset near the
// production hot values, since the small-bucket sweep already proves every
// dispatch-table CS arm compiles + is numerically correct).
// ===========================================================================
#[test]
fn cascade_shared_cs_exhaustive_sweep_1k() {
    // shared_len bucket ~1K, page-aligned to 64. tail_len small+fixed.
    let shared_len = 1024i32; // already a multiple of 64.
    let tail_len = 64i32;
    for &cs in &[128i32, 256, 512, 1024, 1536, 2048] {
        run_cascade_vs_oracle(
            3, 3, shared_len, tail_len, cs, 128,
            &format!("shared-cs-sweep cs={cs}"),
        );
    }
}

// Tail phase1 (n-session-batched call) chunk_size EXHAUSTIVE sweep —
// {128,256,512,1024,1536,2048} (the nsess kernel's own dispatch table goes up
// to 2048 — Correction: the plan brief
// said tail chunk_size only needs {128,256,512,1024}; the nsess FFI's actual
// DISPATCH_TAILN_CS macro (sdp_cascade_shared_lgrf.cpp:1490-1492) additionally
// supports 1536/2048, so we sweep the WIDER set here to match source truth).
#[test]
fn cascade_tail_nsess_cs_exhaustive_sweep_1k() {
    let shared_len = 1024i32;
    let tail_len = 512i32;
    for &cs in &[128i32, 256, 512, 1024, 1536, 2048] {
        run_cascade_vs_oracle(
            3, 3, shared_len, tail_len, 256, cs,
            &format!("tail-cs-sweep(nsess) cs={cs}"),
        );
    }
}

// ===========================================================================
// n_sessions sweep (2..8) — shared-prefix kernel's dispatch table is gated on
// n_sessions in 2..8. tail_phase1_nsess additionally allows n_sessions==1
// (the PR#906 unify-with-old-single-session-path change) — covered by a
// dedicated single-session test below.
// ===========================================================================
#[test]
fn cascade_n_sessions_sweep_4k() {
    let shared_len = 4096i32;
    let tail_len = 256i32;
    for n_sessions in 2..=8usize {
        run_cascade_vs_oracle(
            n_sessions, 3, shared_len, tail_len, 256, 128,
            &format!("n_sessions-sweep n={n_sessions}"),
        );
    }
}

// tail_phase1_nsess unify path: n_sessions==1 routes through the SAME kernel
// as N>=2 (PR#906 change, per doc comment at
// sdp_cascade_shared_lgrf.cpp:1450-1456). NOTE: the shared-prefix kernel
// itself still requires n_sessions>=2 (line 1288), so at n_sessions==1 there
// is by definition no "shared prefix" to pool — we drive ONLY the
// tail_phase1_nsess (N=1) + phase2_merge path directly (shared_len=0,
// chunk_base=0), comparing against the oracle over the session's full range.
#[test]
fn cascade_tail_nsess_single_session_unify() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let seq_q = 3usize;
    let n_pos = 2048usize;
    let mut rng_k = Lcg(0x1234_5678_u64);
    let mut rng_v = Lcg(0x8765_4321_u64);
    let mut rng_q = Lcg(0xC0FFEE_u64);
    let kv = make_session_kv(n_pos, &mut rng_k, &mut rng_v);
    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();

    println!("\n[nsess-unify N=1] seq_q={seq_q} n_pos={n_pos}");
    println!("  device={}", gpu.device_name());

    let pos_start = n_pos as i32 - seq_q as i32;
    let oracle_out = oracle_single_session(&gpu, &q_host, &kv, seq_q, pos_start, scale);

    let tail_cs = 256i32;
    let attend_len = n_pos as i32;
    let chunk_num_tail = (attend_len + tail_cs - 1) / tail_cs;
    let part_session_stride = (MAX_CHUNK_TOTAL * seq_q * N_Q_HEADS) as i32;

    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();
    let d_k = gpu.alloc::<u16>(kv.k_bf16.len()).unwrap();
    d_k.copy_from_host(&kv.k_bf16).unwrap();
    let d_v = gpu.alloc::<u16>(kv.v_bf16.len()).unwrap();
    d_v.copy_from_host(&kv.v_bf16).unwrap();
    let d_bt = gpu.alloc::<i32>(kv.block_table.len()).unwrap();
    d_bt.copy_from_host(&kv.block_table).unwrap();

    let part_rows = part_session_stride as usize;
    let d_part_out = gpu.alloc::<f32>(part_rows * HEAD_DIM).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_rows).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_rows).unwrap();
    d_part_out.copy_from_host(&vec![0f32; part_rows * HEAD_DIM]).unwrap();
    d_part_max.copy_from_host(&vec![0f32; part_rows]).unwrap();
    d_part_lse.copy_from_host(&vec![0f32; part_rows]).unwrap();

    // N=1 device pointer arrays (still required by the signature; kernel
    // reads attend_len_single/max_chunk_num scalars directly at N==1, per
    // the .cpp comment, but the arrays must still be valid non-null pointers).
    let k_ptr = d_k.as_ptr() as u64;
    let v_ptr = d_v.as_ptr() as u64;
    let bt_ptr = d_bt.as_ptr() as u64;
    let d_k_ptrs = gpu.alloc::<u64>(1).unwrap();
    d_k_ptrs.copy_from_host(&[k_ptr]).unwrap();
    let d_v_ptrs = gpu.alloc::<u64>(1).unwrap();
    d_v_ptrs.copy_from_host(&[v_ptr]).unwrap();
    let d_bt_ptrs = gpu.alloc::<u64>(1).unwrap();
    d_bt_ptrs.copy_from_host(&[bt_ptr]).unwrap();
    let d_attend_lens = gpu.alloc::<i32>(1).unwrap();
    d_attend_lens.copy_from_host(&[attend_len]).unwrap();
    let d_chunk_nums = gpu.alloc::<i32>(1).unwrap();
    d_chunk_nums.copy_from_host(&[chunk_num_tail]).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
            d_q.as_ptr(),
            d_part_out.as_mut_ptr(),
            d_part_max.as_mut_ptr(),
            d_part_lse.as_mut_ptr(),
            part_session_stride,
            1, // n_sessions
            seq_q as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            0, // kv_start = 0 (whole range is "tail" since there's no shared prefix at N=1)
            0, // chunk_base
            tail_cs,
            chunk_num_tail, // max_chunk_num
            attend_len,     // attend_len_single
            d_k_ptrs.as_ptr() as *const *const u16,
            d_v_ptrs.as_ptr() as *const *const u16,
            d_bt_ptrs.as_ptr() as *const *const i32,
            d_attend_lens.as_ptr(),
            d_chunk_nums.as_ptr(),
            PAGE_SIZE as i32,
        )
    };
    assert_eq!(rc, 0, "tail_phase1_nsess N=1 rc={rc}");
    gpu.sync();

    let d_dst = gpu.alloc::<f32>(q_sz).unwrap();
    let rc = unsafe {
        attention::laiath_esimd_cascade_phase2_merge_lgrf(
            d_part_out.as_ptr(),
            d_part_max.as_ptr(),
            d_part_lse.as_ptr(),
            d_dst.as_mut_ptr(),
            seq_q as i32,
            N_Q_HEADS as i32,
            HEAD_DIM as i32,
            chunk_num_tail,
        )
    };
    assert_eq!(rc, 0, "phase2_merge N=1 rc={rc}");
    gpu.sync();
    let mut cascade_out = vec![0f32; q_sz];
    d_dst.copy_to_host(&mut cascade_out).unwrap();

    assert_eq!(count_nans(&cascade_out), 0, "N=1 unify: cascade output has NaN/Inf");
    let r = compare_elementwise("oracle[N=1]", "cascade[N=1 unify]", &oracle_out, &cascade_out);
    ult_assert(r.cossim, "nsess-unify N=1");
}

#[test]
fn cascade_seq_q_sweep_8k_nsess_tail() {
    let shared_len = 8192i32;
    let tail_len = 256i32;
    for seq_q in 1..=4usize {
        run_cascade_vs_oracle(
            4, seq_q, shared_len, tail_len, 512, 256,
            &format!("seq_q-sweep(nsess-tail) seq_q={seq_q}"),
        );
    }
}

// ===========================================================================
// kv_len bucket sweep {1K,4K,8K,16K,32K,64K,100K} (page-aligned to 64),
// split into shared-prefix length + per-session divergent tail. shared_cs /
// tail_cs picked from the dispatch-table ladders so chunk_num stays within
// bounds (shared chunk_num<=256; chunk_base+tail_chunk_num<=256; oracle
// chunk_num<=64 — the oracle's own tighter cap is why the CS grows with
// bucket size below).
// ===========================================================================
#[test]
fn cascade_kv_len_bucket_sweep() {
    // (bucket label, shared_len, tail_len, shared_cs, tail_cs)
    // shared_len is page-aligned (mult of 64); tail_len kept small+fixed
    // (256) except where the bucket itself IS the tail-dominant case.
    let buckets: &[(&str, i32, i32, i32, i32)] = &[
        ("1K", 1024 - 256, 256, 128, 128),
        ("4K", 4096 - 256, 256, 256, 128),
        ("8K", 8192 - 256, 256, 512, 256),
        ("16K", 16384 - 256, 256, 512, 256),
        ("32K", 32768 - 256, 256, 1024, 256),
        ("64K", 65536 - 256, 256, 1536, 512),
        ("100K", 100096 - 256, 256, 2048, 512), // 100096 = 1564*64, nearest 64-multiple >= 100000.
    ];
    for &(label, shared_len, tail_len, shared_cs, tail_cs) in buckets {
        run_cascade_vs_oracle(
            3, 3, shared_len, tail_len, shared_cs, tail_cs,
            &format!("kv_len-bucket={label}"),
        );
    }
}

// ===========================================================================
// Tail-dominant scenarios (Fix 2): tail_len >> shared_len.
// ===========================================================================

#[test]
fn cascade_tail_dominant_64_shared_4096_tail() {
    // shared_len=64 (1 page), tail_len=4096 (64 pages) — tail 64x larger.
    // shared_cs=128 (minimum supported by the dispatch table), tail_cs=128.
    run_cascade_vs_oracle(
        3, 3, 64, 4096, 128, 128,
        "tail-dominant shared=64 tail=4096",
    );
}

#[test]
fn cascade_tail_dominant_0_shared_8192_tail() {
    // Pure-tail path: shared_len=0, tail_len=8192 covers the full range.
    // The shared prefix kernel expects shared_len>0, so we drive the cascade
    // path directly via tail_phase1_nsess (kv_start=0, chunk_base=0) + phase2.
    // Sessions share no prefix (each independently random), but the 3 sessions
    // are batched into one nsess call, mirroring the N=1 unify test at N=3.
    let gpu = GpuDevice::init().expect("GPU init failed");
    let n_sessions = 3usize;
    let seq_q = 3usize;
    let n_pos = 8192usize;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let tail_cs = 256i32;
    let chunk_num_tail = (n_pos as i32 + tail_cs - 1) / tail_cs;
    let part_session_stride = (MAX_CHUNK_TOTAL * seq_q * N_Q_HEADS) as i32;
    let q_sz_per_session = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_sz_total = n_sessions * q_sz_per_session;

    println!("\n[tail-only N=3 nsess] n_sessions={n_sessions} seq_q={seq_q} n_pos={n_pos} tail_cs={tail_cs}");
    println!("  device={}", gpu.device_name());

    // Build 3 independent sessions (no shared prefix).
    let mut sessions = Vec::with_capacity(n_sessions);
    let mut q_hosts = Vec::with_capacity(n_sessions);
    let mut rng_q = Lcg(0xC0FFEE_u64);
    for s in 0..n_sessions {
        let mut rng_k = Lcg(0xA5A5_0000_u64 ^ (s as u64) << 8);
        let mut rng_v = Lcg(0x5A5A_1111_u64 ^ (s as u64) << 8);
        let kv = make_session_kv(n_pos, &mut rng_k, &mut rng_v);
        sessions.push(kv);
        let q_host: Vec<f32> = (0..q_sz_per_session).map(|_| rng_q.next_f32_uniform()).collect();
        q_hosts.push(q_host);
    }

    // ---- Oracle: per-session full-range SDP.
    let mut oracle_outs = Vec::with_capacity(n_sessions);
    for s in 0..n_sessions {
        let pos_start = n_pos as i32 - seq_q as i32;
        let out = oracle_single_session(&gpu, &q_hosts[s], &sessions[s], seq_q, pos_start, scale);
        oracle_outs.push(out);
    }

    // ---- N-session batched tail phase1 (kv_start=0, no shared prefix).
    let mut q_pooled: Vec<f32> = Vec::with_capacity(q_sz_total);
    for q in &q_hosts { q_pooled.extend_from_slice(q); }
    let d_q = gpu.alloc::<f32>(q_sz_total).unwrap();
    d_q.copy_from_host(&q_pooled).unwrap();

    let part_rows_total = n_sessions * part_session_stride as usize;
    let d_part_out = gpu.alloc::<f32>(part_rows_total * HEAD_DIM).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_rows_total).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_rows_total).unwrap();
    d_part_out.copy_from_host(&vec![0f32; part_rows_total * HEAD_DIM]).unwrap();
    d_part_max.copy_from_host(&vec![0f32; part_rows_total]).unwrap();
    d_part_lse.copy_from_host(&vec![0f32; part_rows_total]).unwrap();

    let attend_lens: Vec<i32> = sessions.iter().map(|s| n_pos as i32).collect();
    let chunk_nums: Vec<i32> = vec![chunk_num_tail; n_sessions];

    let k_ptrs: Vec<u64> = sessions.iter().map(|s| {
        let d = gpu.alloc::<u16>(s.k_bf16.len()).unwrap();
        d.copy_from_host(&s.k_bf16).unwrap();
        let p = d.as_ptr() as u64;
        std::mem::forget(d);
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
    d_attend_lens.copy_from_host(&attend_lens).unwrap();
    let d_chunk_nums = gpu.alloc::<i32>(n_sessions).unwrap();
    d_chunk_nums.copy_from_host(&chunk_nums).unwrap();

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
            0,  // kv_start
            0,  // chunk_base
            tail_cs,
            chunk_num_tail,
            0,  // attend_len_single (unused at N>1)
            d_k_ptrs.as_ptr() as *const *const u16,
            d_v_ptrs.as_ptr() as *const *const u16,
            d_bt_ptrs.as_ptr() as *const *const i32,
            d_attend_lens.as_ptr(),
            d_chunk_nums.as_ptr(),
            PAGE_SIZE as i32,
        )
    };
    assert_eq!(rc, 0, "tail_phase1_nsess (shared=0) rc={rc}");
    gpu.sync();

    // Phase2 merge per session.
    let mut cascade_outs = Vec::with_capacity(n_sessions);
    for s in 0..n_sessions {
        let part_out_s = unsafe { d_part_out.as_ptr().add(s * part_session_stride as usize * HEAD_DIM) };
        let part_max_s = unsafe { d_part_max.as_ptr().add(s * part_session_stride as usize) };
        let part_lse_s = unsafe { d_part_lse.as_ptr().add(s * part_session_stride as usize) };
        let d_dst = gpu.alloc::<f32>(q_sz_per_session).unwrap();
        let rc = unsafe {
            attention::laiath_esimd_cascade_phase2_merge_lgrf(
                part_out_s, part_max_s, part_lse_s,
                d_dst.as_mut_ptr(),
                seq_q as i32, N_Q_HEADS as i32, HEAD_DIM as i32,
                chunk_num_tail,
            )
        };
        assert_eq!(rc, 0, "phase2_merge s={s} rc={rc}");
        gpu.sync();
        let mut h_out = vec![0f32; q_sz_per_session];
        d_dst.copy_to_host(&mut h_out).unwrap();
        cascade_outs.push(h_out);
    }

    let mut worst_cossim = 1.0f32;
    for s in 0..n_sessions {
        assert_eq!(count_nans(&cascade_outs[s]), 0, "session {s}: NaN/Inf");
        let r = compare_elementwise("oracle", "cascade(pure-tail)", &oracle_outs[s], &cascade_outs[s]);
        if r.cossim < worst_cossim { worst_cossim = r.cossim; }
        ult_assert(r.cossim, &format!("tail-only session={s}"));
    }
    println!("  [tail-only] worst-session cossim={worst_cossim:.6}");
}

// ===========================================================================
// Unaligned kv_len (Fix 4): last page partially filled. kv_len NOT a multiple
// of page_size=64. The kernel must correctly ignore padding in the last page.
// ===========================================================================
#[test]
fn cascade_unaligned_kv_len() {
    // shared_len=1024 (page-aligned, 16 pages), tail_len=26 (not page-aligned).
    // Total kv_len=1050 = 16*64 + 26, last page has only 26 valid tokens.
    run_cascade_vs_oracle(
        3, 3, 1024, 26, 128, 128,
        "unaligned-kv shared=1024 tail=26",
    );
}

// ===========================================================================
// Regression for the P·V DPAS over-read bug (uninitialized KV-pool padding
// rows past a session's attend_len poisoning the final partial DPAS tile —
// see `sdp_cascade_shared_lgrf.cpp`'s `submit_tail_phase1_nsess_dpas` /
// `submit_cascade_dpas_phase1`, guarded by `CASCADE_PV_PAD_MASK`, default 1).
// Unlike the other tests in this file, this one deliberately WRITES
// non-finite bf16 patterns into the padding rows the kernel must NOT read
// (rather than relying on `make_session_kv`'s incidental zero-fill), so the
// test can't silently pass just because padding happened to already be
// finite. It does not go through `SharedKvBacking`'s host-side zero-fill —
// this exercises the kernel's own invariant in isolation.
//
// Two asymmetric, 16-misaligned tail lengths (53, 71 -> attend_len 1077,
// 1095) mirror the original bug's symptom of one session poisoned and the
// other clean, and guarantee a nonzero number of over-read rows in the final
// DPAS tile for both sessions (1077 % 16 = 5 -> 11 over-read rows; 1095 % 16
// = 7 -> 9 over-read rows).
// ===========================================================================
#[test]
fn cascade_tail_pad_poison_asymmetric_nan_masking() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let seq_q = 2usize;
    let shared_len = 1024i32;
    let tail_lens = [53i32, 71i32];
    let attend_lens: Vec<i32> = tail_lens.iter().map(|&t| shared_len + t).collect();
    let n_sessions = tail_lens.len();

    for &al in &attend_lens {
        assert_ne!(al % 16, 0, "attend_len {al} is 16-aligned; test would be vacuous (no partial final DPAS tile)");
    }

    println!(
        "\n[pad-poison] n_sessions={n_sessions} seq_q={seq_q} shared_len={shared_len} \
         tail_lens={tail_lens:?} attend_lens={attend_lens:?}",
    );
    println!("  device={}", gpu.device_name());

    let mut rng_shared_k = Lcg(0xDEADBEEF_u64);
    let mut rng_shared_v = Lcg(0xFACE0FF_u64);
    let shared_kv = make_session_kv(shared_len as usize, &mut rng_shared_k, &mut rng_shared_v);

    let patterns: [u16; 4] = [0x7FC0, 0xFFC0, 0x7F80, 0xFF80]; // qNaN, -qNaN, +Inf, -Inf

    let mut sessions = Vec::with_capacity(n_sessions);
    let mut q_hosts = Vec::with_capacity(n_sessions);
    let mut rng_q = Lcg(0xC0FFEE_u64);
    for (s, &tail_len) in tail_lens.iter().enumerate() {
        let mut rng_tail_k = Lcg(0xA5A5_0000_u64 ^ (s as u64) << 8);
        let mut rng_tail_v = Lcg(0x5A5A_1111_u64 ^ (s as u64) << 8);
        let tail_kv = make_session_kv(tail_len as usize, &mut rng_tail_k, &mut rng_tail_v);

        let per_pos = N_KV_HEADS * HEAD_DIM;
        let shared_n_blocks = shared_kv.block_table.len();
        let tail_n_blocks = tail_kv.block_table.len();
        let mut k_bf16 = shared_kv.k_bf16.clone();
        let mut v_bf16 = shared_kv.v_bf16.clone();
        k_bf16.truncate((shared_len as usize) * per_pos); // drop shared pool's own tail-page padding.
        v_bf16.truncate((shared_len as usize) * per_pos);
        k_bf16.extend_from_slice(&tail_kv.k_bf16);
        v_bf16.extend_from_slice(&tail_kv.v_bf16);
        let mut block_table = Vec::with_capacity(shared_n_blocks + tail_n_blocks);
        block_table.extend_from_slice(&shared_kv.block_table);
        for i in 0..tail_n_blocks {
            block_table.push(shared_n_blocks as i32 + tail_kv.block_table[i]);
        }
        let n_blocks_total = block_table.len();
        let pool_pos = n_blocks_total * PAGE_SIZE;
        k_bf16.resize(pool_pos * per_pos, 0);
        v_bf16.resize(pool_pos * per_pos, 0);

        // Poison every padding position past this session's attend_len, up to
        // the end of its allocated blocks. MUST resolve through block_table
        // (Fisher-Yates scrambled) — a direct p-indexed write would hit the
        // wrong physical page and the test would pass for the wrong reason.
        let attend_len = attend_lens[s];
        let mut pat_idx = 0usize;
        for p in (attend_len as usize)..pool_pos {
            let row = block_table[p / PAGE_SIZE] as usize * PAGE_SIZE + p % PAGE_SIZE;
            for e in 0..per_pos {
                let pat = patterns[pat_idx % patterns.len()];
                pat_idx += 1;
                k_bf16[row * per_pos + e] = pat;
                v_bf16[row * per_pos + e] = pat;
            }
        }

        sessions.push(SessionKv { k_bf16, v_bf16, block_table, n_pos: pool_pos });

        let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
        let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
        q_hosts.push(q_host);
    }

    // ---- Oracle: independent full-range SDP per session, over [0..attend_len).
    // Its loop is bounded by valid_t/attend_len so it never reads the
    // poisoned padding rows above.
    let mut oracle_outs = Vec::with_capacity(n_sessions);
    for s in 0..n_sessions {
        let pos_start = attend_lens[s] - seq_q as i32;
        let out = oracle_single_session(&gpu, &q_hosts[s], &sessions[s], seq_q, pos_start, scale);
        assert_eq!(count_nans(&out), 0, "session {s}: oracle output has NaN/Inf — oracle assumption invalid");
        oracle_outs.push(out);
    }

    // ---- Cascade path: pooled Q across sessions, n-sess-batched tail phase1.
    let mut q_pooled: Vec<f32> = Vec::with_capacity(n_sessions * seq_q * N_Q_HEADS * HEAD_DIM);
    for q in &q_hosts {
        q_pooled.extend_from_slice(q);
    }
    let cascade_outs = run_cascade(
        &gpu, &q_pooled, &sessions, shared_len, seq_q, 128, 128, scale,
        &attend_lens,
    );

    let mut worst_cossim = 1.0f32;
    for s in 0..n_sessions {
        assert_eq!(
            count_nans(&cascade_outs[s]), 0,
            "session {s}: cascade output has NaN/Inf (padding-row poisoning leaked into P\u{b7}V DPAS accumulation)",
        );
        let r = compare_elementwise(
            &format!("oracle[s={s}]"), &format!("cascade[s={s}]"),
            &oracle_outs[s], &cascade_outs[s],
        );
        if r.cossim < worst_cossim {
            worst_cossim = r.cossim;
        }
        ult_assert(r.cossim, &format!("pad-poison session={s}"));
    }
    println!("  [pad-poison] worst-session cossim={worst_cossim:.6}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
