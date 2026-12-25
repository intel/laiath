// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Two-phase chunked decode SDP (int4-family port) — kernel ULT.
//!
//! Covers the 4 chunked decode-SDP FFI entries in
//! `sycl/esimd_attention_int4.cpp`:
//!   - `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged` (:454)
//!     seq_q must be exactly 1 (hard-enforced in source).
//!   - `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2` (:493)
//!     KV-free; reduces per-chunk partials into the final output.
//!   - `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged` (:563)
//!     single-call wrapper; computes chunk_size/chunk_num internally when
//!     the caller passes chunk_size<=0 (defaults to 128).
//!   - `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged` (:827)
//!     seq_q must be in [2,4] (hard-enforced in source); when chunk_size<=0
//!     the kernel defaults to 64 if attend_len<=512 else 128.
//!
//! Explicitly SKIPPED: `sdp_decode_multiq_v2_lgrf.cpp:607`
//! (`laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf`, flat/
//! non-paged) — confirmed dead code (unconditionally returns 1, "not
//! dispatched"). No test written for it; not touched.
//!
//! Oracle: `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
//! (`sdp_decode_multiq_v2_lgrf.cpp`), already covered by
//! `gpu_turboquant_paged_sdp_ult.rs` / `cascade_shared_tail_phase1_ult.rs`.
//! It supports seq_q in 1..=4 with the SAME causal convention
//! (`attend_len = pos_start + seq_q`, per-row causal offset) as the
//! chunked int4-family kernels under test here, so it serves as ground
//! truth for both the seq_q=1 (phase1/chunked_paged) and seq_q in {2,3,4}
//! (multiq_chunked_paged) cases. Run the oracle once over the full KV
//! range, then run the chunked path (split into the KV pool's own chunks)
//! and cossim-compare (>=0.9999 gate) the two.
//!
//! Shapes: Qwen 3.6 FA (HEAD_DIM=256, N_Q_HEADS=16, N_KV_HEADS=2) — the only
//! shape these kernels dispatch (hard-coded guards in the .cpp).
//!
//! Run:
//! ```cmd
//! cargo build -p laiath-kernels --release --features sycl
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test esimd_attention_int4_chunked_ult -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 256;
const N_Q_HEADS: usize = 16;
const N_KV_HEADS: usize = 2;
const PAGE_SIZE: usize = 64;
// `ESIMD_DEC_MAX_CHUNK_NUM_INT4` in esimd_attention_int4.cpp — shared by
// phase1_paged, chunked_paged, and multiq_chunked_paged.
const MAX_CHUNK_NUM: usize = 64;

// Oracle dispatch-table qhpt mapping (sdp_decode_multiq_v2_lgrf.cpp):
// seq_q=1->qhpt=2, 2->4, 3->6, 4->4. Copied from
// cascade_shared_tail_phase1_ult.rs's `qhpt_for_seq_q`.
fn qhpt_for_seq_q(seq_q: usize) -> i32 {
    match seq_q {
        1 => 2,
        2 => 4,
        3 => 6,
        4 => 4,
        _ => panic!("seq_q must be in 1..=4, got {seq_q}"),
    }
}

// Smallest CS in the oracle's own dispatch ladder such that
// ceil(attend_len/cs) <= 64 (oracle's chunk_num cap).
fn oracle_cs_for_attend_len(attend_len: i32) -> i32 {
    *[128i32, 256, 512, 1024, 2048]
        .iter()
        .find(|&&cs| (attend_len + cs - 1) / cs <= 64)
        .unwrap_or_else(|| panic!("no CS in oracle ladder covers attend_len={attend_len}"))
}

// ---------------------------------------------------------------------------
// Deterministic LCG (copied verbatim from gpu_turboquant_paged_sdp_ult.rs
// lines 67-89 / cascade_shared_tail_phase1_ult.rs — established
// per-file-duplication convention, no common.rs).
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
// lines 91-141 / cascade_shared_tail_phase1_ult.rs, trimmed to what this
// file needs).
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
// Scrambled-paged bf16 KV pool (page_size=64). Replaces identity block_table
// (previously in use) with a Fisher-Yates scrambled mapping; the pool data is
// scattered into physical pages according to the block table.
// ---------------------------------------------------------------------------
struct Kv {
    k_bf16: Vec<u16>, // [pool_pos, N_KV_HEADS, HEAD_DIM]
    v_bf16: Vec<u16>,
    block_table: Vec<i32>, // scrambled mapping: logical page -> physical page
    pool_pos: usize,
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

fn make_kv(n_pos: usize, rng_k: &mut Lcg, rng_v: &mut Lcg) -> Kv {
    let n_blocks = n_pos.div_ceil(PAGE_SIZE);
    let pool_pos = n_blocks * PAGE_SIZE;
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let total_elems = pool_pos * per_pos;
    let mut k_bf16 = vec![0u16; total_elems];
    let mut v_bf16 = vec![0u16; total_elems];
    for pos in 0..n_pos {
        for i in 0..per_pos {
            k_bf16[pos * per_pos + i] = f32_to_bf16(rng_k.next_f32_normal());
            v_bf16[pos * per_pos + i] = f32_to_bf16(rng_v.next_f32_normal());
        }
    }
    // Scramble: build block_table and scatter data into physical pages
    let block_table = scramble_block_table(n_blocks, 0xDEAD_BEEF_u64);
    let per_page = PAGE_SIZE * per_pos;
    let mut k_scrambled = vec![0u16; total_elems];
    let mut v_scrambled = vec![0u16; total_elems];
    for lp in 0..n_blocks {
        let pp = block_table[lp] as usize;
        let src_start = lp * per_page;
        let dst_start = pp * per_page;
        let copy_elems = std::cmp::min(per_page, n_pos * per_pos - src_start);
        k_scrambled[dst_start..dst_start + copy_elems].copy_from_slice(&k_bf16[src_start..src_start + copy_elems]);
        v_scrambled[dst_start..dst_start + copy_elems].copy_from_slice(&v_bf16[src_start..src_start + copy_elems]);
    }
    Kv { k_bf16: k_scrambled, v_bf16: v_scrambled, block_table, pool_pos }
}

// ---------------------------------------------------------------------------
// Oracle: run the already-covered flat/single-session paged multiq SDP
// kernel over the FULL kv range [0..attend_len). Returns f32 output
// [seq_q, N_Q_HEADS, HEAD_DIM].
// ---------------------------------------------------------------------------
fn oracle(
    gpu: &GpuDevice,
    q_host: &[f32],
    kv: &Kv,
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
            kv.pool_pos as i32,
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
            0, // window_len = 0 (causal-only, no SWA)
        )
    };
    assert_eq!(rc, 0, "oracle paged multiq SDP rc={rc} (seq_q={seq_q} attend_len={attend_len} cs={cs})");
    gpu.sync();
    let mut h_out = vec![0f32; q_sz];
    d_out.copy_to_host(&mut h_out).unwrap();
    h_out
}

// ---------------------------------------------------------------------------
// Chunked path (under test), seq_q == 1 only: phase1_paged + phase2, run as
// two SEPARATE calls (exercises both FFI entries independently — no reliance
// on the `_chunked_paged` wrapper for phase1/phase2 coverage).
// ---------------------------------------------------------------------------
fn chunked_phase1_then_phase2(
    gpu: &GpuDevice,
    q_host: &[f32],
    kv: &Kv,
    pos_start: i32,
    scale: f32,
    chunk_size: i32,
) -> Vec<f32> {
    let seq_q = 1usize;
    let attend_len = pos_start + 1;
    let chunk_num = ((attend_len + chunk_size - 1) / chunk_size) as usize;
    assert!(chunk_num <= MAX_CHUNK_NUM, "chunk_num={chunk_num} > {MAX_CHUNK_NUM}");

    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(q_host).unwrap();
    let d_k = gpu.alloc::<u16>(kv.k_bf16.len()).unwrap();
    d_k.copy_from_host(&kv.k_bf16).unwrap();
    let d_v = gpu.alloc::<u16>(kv.v_bf16.len()).unwrap();
    d_v.copy_from_host(&kv.v_bf16).unwrap();
    let d_bt = gpu.alloc::<i32>(kv.block_table.len()).unwrap();
    d_bt.copy_from_host(&kv.block_table).unwrap();

    let part_out_sz = chunk_num * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * N_Q_HEADS;
    let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged(
            d_q.as_ptr(),
            d_part_out.as_mut_ptr(),
            d_part_max.as_mut_ptr(),
            d_part_lse.as_mut_ptr(),
            seq_q as i32,
            kv.pool_pos as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            pos_start,
            chunk_size,
            chunk_num as i32,
            d_k.as_ptr(),
            d_v.as_ptr(),
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0, // fa_layer_rank
            0, // window_len
        )
    };
    assert_eq!(rc, 0, "chunked_phase1_paged rc={rc} (attend_len={attend_len} chunk_size={chunk_size} chunk_num={chunk_num})");
    gpu.sync();

    let d_out = gpu.alloc::<f32>(q_sz).unwrap();
    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2(
            d_part_out.as_ptr(),
            d_part_max.as_ptr(),
            d_part_lse.as_ptr(),
            d_out.as_mut_ptr(),
            N_Q_HEADS as i32,
            HEAD_DIM as i32,
            chunk_num as i32,
        )
    };
    assert_eq!(rc, 0, "chunked_phase2 rc={rc} (chunk_num={chunk_num})");
    gpu.sync();
    let mut h_out = vec![0f32; q_sz];
    d_out.copy_to_host(&mut h_out).unwrap();
    h_out
}

// ---------------------------------------------------------------------------
// Chunked path (under test), seq_q == 1 only, via the single-call
// `_chunked_paged` wrapper. `chunk_size<=0` exercises the kernel's own
// internal default (128).
// ---------------------------------------------------------------------------
fn chunked_paged_wrapper(
    gpu: &GpuDevice,
    q_host: &[f32],
    kv: &Kv,
    pos_start: i32,
    scale: f32,
    chunk_size: i32, // pass <=0 to exercise the kernel's internal default
) -> Vec<f32> {
    let seq_q = 1usize;
    let attend_len = pos_start + 1;
    let effective_cs = if chunk_size <= 0 { 128 } else { chunk_size };
    let chunk_num = ((attend_len + effective_cs - 1) / effective_cs) as usize;
    assert!(chunk_num <= MAX_CHUNK_NUM, "chunk_num={chunk_num} > {MAX_CHUNK_NUM}");

    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(q_host).unwrap();
    let d_k = gpu.alloc::<u16>(kv.k_bf16.len()).unwrap();
    d_k.copy_from_host(&kv.k_bf16).unwrap();
    let d_v = gpu.alloc::<u16>(kv.v_bf16.len()).unwrap();
    d_v.copy_from_host(&kv.v_bf16).unwrap();
    let d_bt = gpu.alloc::<i32>(kv.block_table.len()).unwrap();
    d_bt.copy_from_host(&kv.block_table).unwrap();

    let part_out_sz = chunk_num * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * N_Q_HEADS;
    let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_out = gpu.alloc::<f32>(q_sz).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(
            d_q.as_ptr(),
            d_out.as_mut_ptr(),
            d_part_out.as_mut_ptr(),
            d_part_max.as_mut_ptr(),
            d_part_lse.as_mut_ptr(),
            seq_q as i32,
            kv.pool_pos as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            pos_start,
            chunk_size, // caller-supplied, may be <=0
            d_k.as_ptr(),
            d_v.as_ptr(),
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0, // fa_layer_rank
            0, // window_len
        )
    };
    assert_eq!(rc, 0, "chunked_paged rc={rc} (attend_len={attend_len} chunk_size_arg={chunk_size})");
    gpu.sync();
    let mut h_out = vec![0f32; q_sz];
    d_out.copy_to_host(&mut h_out).unwrap();
    h_out
}

// ---------------------------------------------------------------------------
// Multi-Q chunked path (under test), seq_q in {2,3,4}. `chunk_size<=0`
// exercises the kernel's own internal default (64 if attend_len<=512 else
// 128).
// ---------------------------------------------------------------------------
fn multiq_chunked_paged(
    gpu: &GpuDevice,
    q_host: &[f32],
    kv: &Kv,
    seq_q: usize,
    pos_start: i32,
    scale: f32,
    chunk_size: i32, // pass <=0 to exercise the kernel's internal default
) -> Vec<f32> {
    let attend_len = pos_start + seq_q as i32;
    let effective_cs = if chunk_size <= 0 {
        if attend_len <= 512 { 64 } else { 128 }
    } else {
        chunk_size
    };
    let chunk_num = ((attend_len + effective_cs - 1) / effective_cs) as usize;
    assert!(chunk_num <= MAX_CHUNK_NUM, "chunk_num={chunk_num} > {MAX_CHUNK_NUM}");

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
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged(
            d_q.as_ptr(),
            d_out.as_mut_ptr(),
            d_part_out.as_mut_ptr(),
            d_part_max.as_mut_ptr(),
            d_part_lse.as_mut_ptr(),
            seq_q as i32,
            kv.pool_pos as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            pos_start,
            chunk_size, // caller-supplied, may be <=0
            d_k.as_ptr(),
            d_v.as_ptr(),
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0, // fa_layer_rank
            0, // window_len = 0 (causal-only)
        )
    };
    assert_eq!(rc, 0, "multiq_chunked_paged rc={rc} (seq_q={seq_q} attend_len={attend_len} chunk_size_arg={chunk_size})");
    gpu.sync();
    let mut h_out = vec![0f32; q_sz];
    d_out.copy_to_host(&mut h_out).unwrap();
    h_out
}

// ---------------------------------------------------------------------------
// End-to-end runners: build Q/KV, run oracle, run kernel-under-test, compare.
// ---------------------------------------------------------------------------
fn run_seq1_case(seq_k: usize, chunk_size: i32, use_wrapper: bool, label: &str) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let pos_start = (seq_k - 1) as i32;

    let mut rng_q = Lcg(0xC0FFEE_u64);
    let mut rng_k = Lcg(0xDEADBEEF_u64);
    let mut rng_v = Lcg(0xFACE0FF_u64);

    let q_sz = 1 * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
    let kv = make_kv(seq_k, &mut rng_k, &mut rng_v);

    println!("\n[{label}] seq_q=1 seq_k={seq_k} chunk_size_arg={chunk_size} wrapper={use_wrapper}");
    println!("  device={}", gpu.device_name());

    let oracle_out = oracle(&gpu, &q_host, &kv, 1, pos_start, scale);
    let kernel_out = if use_wrapper {
        chunked_paged_wrapper(&gpu, &q_host, &kv, pos_start, scale, chunk_size)
    } else {
        assert!(chunk_size > 0, "phase1/phase2 split path requires an explicit positive chunk_size");
        chunked_phase1_then_phase2(&gpu, &q_host, &kv, pos_start, scale, chunk_size)
    };

    assert_eq!(count_nans(&kernel_out), 0, "{label}: kernel output has NaN/Inf");
    let r = compare_elementwise("oracle", "chunked", &oracle_out, &kernel_out);
    ult_assert(r.cossim, label);
}

fn run_multiq_case(seq_q: usize, seq_k: usize, chunk_size: i32, label: &str) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    assert!(seq_k >= seq_q, "seq_k must be >= seq_q");
    let pos_start = (seq_k - seq_q) as i32;

    let mut rng_q = Lcg(0xC0FFEE_u64);
    let mut rng_k = Lcg(0xDEADBEEF_u64);
    let mut rng_v = Lcg(0xFACE0FF_u64);

    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
    let kv = make_kv(seq_k, &mut rng_k, &mut rng_v);

    println!("\n[{label}] seq_q={seq_q} seq_k={seq_k} chunk_size_arg={chunk_size}");
    println!("  device={}", gpu.device_name());

    let oracle_out = oracle(&gpu, &q_host, &kv, seq_q, pos_start, scale);
    let kernel_out = multiq_chunked_paged(&gpu, &q_host, &kv, seq_q, pos_start, scale, chunk_size);

    assert_eq!(count_nans(&kernel_out), 0, "{label}: kernel output has NaN/Inf");
    let r = compare_elementwise("oracle", "multiq_chunked", &oracle_out, &kernel_out);
    ult_assert(r.cossim, label);
}

// ===========================================================================
// seq_q=1 kv_len bucket sweep: phase1+phase2 split calls.
// Chunk sizes picked so chunk_num stays <= MAX_CHUNK_NUM=64.
// ===========================================================================
#[test]
fn seq1_phase1_phase2_kv_len_bucket_sweep() {
    let buckets: &[(&str, usize, i32)] = &[
        ("1K", 1024, 128),
        ("4K", 4096, 128),
        ("8K", 8192, 256),
        ("16K", 16384, 512),
        ("32K", 32768, 512),
        ("64K", 65536, 1024),
        ("100K", 100096, 2048), // 100096 = 1564*64, nearest 64-multiple >= 100000; cs=2048 keeps chunk_num=49 <= 64 (cs=1536 would give 66, over cap).
    ];
    for &(label, seq_k, cs) in buckets {
        run_seq1_case(seq_k, cs, false, &format!("seq1-phase1phase2 kv_len={label}"));
    }
}

// ===========================================================================
// seq_q=1 kv_len bucket sweep via the single-call `_chunked_paged` wrapper,
// explicit chunk_size.
// ===========================================================================
#[test]
fn seq1_chunked_paged_wrapper_kv_len_bucket_sweep() {
    let buckets: &[(&str, usize, i32)] = &[
        ("1K", 1024, 128),
        ("4K", 4096, 128),
        ("8K", 8192, 256),
        ("16K", 16384, 512),
        ("32K", 32768, 512),
        ("64K", 65536, 1024),
        ("100K", 100096, 2048),
    ];
    for &(label, seq_k, cs) in buckets {
        run_seq1_case(seq_k, cs, true, &format!("seq1-wrapper-explicit-cs kv_len={label}"));
    }
}

// ===========================================================================
// seq_q=1 `_chunked_paged` wrapper's own <=0 auto-default branch
// (defaults internally to chunk_size=128, ESIMD_DEC_CHUNK_SIZE_INT4).
// Sweep the same kv_len buckets so the auto-default path is covered at
// every chunk_num regime (including chunk_num > 64 at large buckets with a
// fixed cs=128 — those must be skipped since they'd exceed the dispatch cap).
// ===========================================================================
#[test]
fn seq1_chunked_paged_wrapper_auto_default_sweep() {
    let buckets: &[(&str, usize)] = &[
        ("1K", 1024),
        ("4K", 4096),
        ("8K", 8192),
        // cs=128 (auto default) at kv_len>=8K already gives chunk_num=64
        // (8192/128); the next bucket, 16K, would give chunk_num=128 > 64
        // (out of the kernel's own MAX_CHUNK_NUM dispatch cap) so it is
        // correctly rejected (rc!=0) rather than silently truncated — not
        // swept here, covered instead by explicit-cs buckets above.
    ];
    for &(label, seq_k) in buckets {
        run_seq1_case(seq_k, 0, true, &format!("seq1-wrapper-auto-default kv_len={label}"));
    }
}

// ===========================================================================
// seq_q sweep (2,3,4) x kv_len bucket sweep for multiq_chunked_paged, using
// explicit chunk_size values from the same ladder used elsewhere in this
// file (keeps chunk_num <= MAX_CHUNK_NUM).
// ===========================================================================
#[test]
fn multiq_seq_q_sweep_kv_len_bucket_sweep() {
    let buckets: &[(&str, usize, i32)] = &[
        ("1K", 1024, 128),
        ("4K", 4096, 128),
        ("8K", 8192, 256),
        ("16K", 16384, 512),
        ("32K", 32768, 512),
        ("64K", 65536, 1024),
        ("100K", 100096, 2048),
    ];
    for seq_q in 2..=4usize {
        for &(label, seq_k, cs) in buckets {
            run_multiq_case(seq_q, seq_k, cs, &format!("multiq(seq_q={seq_q}) kv_len={label}"));
        }
    }
}

// ===========================================================================
// multiq_chunked_paged's own <=0 auto-default branch, straddling the
// attend_len<=512 threshold (64 vs 128 chunk_size split) on BOTH sides:
//   - attend_len <= 512  -> kernel defaults chunk_size to 64
//   - attend_len > 512   -> kernel defaults chunk_size to 128
// Covered at seq_q in {2,3,4}.
// ===========================================================================
#[test]
fn multiq_auto_default_threshold_straddle() {
    // (label, seq_k, seq_q) chosen so attend_len = seq_k (pos_start=seq_k-seq_q,
    // attend_len=pos_start+seq_q=seq_k) straddles 512 on both sides.
    let below: &[(&str, usize)] = &[("attend=256", 256), ("attend=512", 512)];
    let above: &[(&str, usize)] = &[("attend=513", 513), ("attend=1024", 1024)];
    for seq_q in 2..=4usize {
        for &(label, attend_len) in below {
            run_multiq_case(seq_q, attend_len, 0, &format!("multiq-auto-default(seq_q={seq_q}) {label} (<=512, expect cs=64)"));
        }
        for &(label, attend_len) in above {
            run_multiq_case(seq_q, attend_len, 0, &format!("multiq-auto-default(seq_q={seq_q}) {label} (>512, expect cs=128)"));
        }
    }
}

// ===========================================================================
// multiq_chunked_paged's own <=0 auto-default branch, swept across the full
// kv_len bucket range (not just the 512 boundary) to confirm the >512 arm
// (chunk_size=128) stays within MAX_CHUNK_NUM at every bucket.
// ===========================================================================
#[test]
fn multiq_auto_default_kv_len_bucket_sweep() {
    let buckets: &[(&str, usize)] = &[
        ("1K", 1024),
        ("4K", 4096),
        ("8K", 8192),
        // cs=128 (auto default, attend>512) at kv_len>=8K already gives
        // chunk_num=64; 16K+ would exceed MAX_CHUNK_NUM=64 and correctly
        // rc!=0 rather than silently truncate — not swept here (covered by
        // explicit-cs buckets in multiq_seq_q_sweep_kv_len_bucket_sweep).
    ];
    for seq_q in 2..=4usize {
        for &(label, seq_k) in buckets {
            run_multiq_case(seq_q, seq_k, 0, &format!("multiq-auto-default(seq_q={seq_q}) kv_len={label}"));
        }
    }
}

// ===========================================================================
// Smoke tests: minimal shapes, fast feedback (Rule 4 of esimd-kernel-testing:
// test small before production).
// ===========================================================================
#[test]
fn seq1_smoke_small() {
    run_seq1_case(64, 32, false, "seq1-smoke phase1+phase2 seq_k=64 cs=32");
    run_seq1_case(64, 32, true, "seq1-smoke wrapper seq_k=64 cs=32");
}

#[test]
fn multiq_smoke_small() {
    for seq_q in 2..=4usize {
        run_multiq_case(seq_q, 64, 32, &format!("multiq-smoke(seq_q={seq_q}) seq_k=64 cs=32"));
    }
}

// ===========================================================================
// Boundary: minimum valid seq_k for each seq_q (seq_k == seq_q, i.e.
// pos_start=0, attend_len=seq_q — no history at all, first-ever tokens).
// ===========================================================================
#[test]
fn multiq_minimum_seq_k_boundary() {
    for seq_q in 2..=4usize {
        run_multiq_case(seq_q, seq_q, 0, &format!("multiq-min-boundary(seq_q={seq_q}) seq_k=seq_q"));
    }
}

#[test]
fn seq1_minimum_seq_k_boundary() {
    // seq_k=1 -> pos_start=0, attend_len=1 (single KV position, no history).
    run_seq1_case(1, 128, false, "seq1-min-boundary phase1+phase2 seq_k=1");
    run_seq1_case(1, 0, true, "seq1-min-boundary wrapper-auto-default seq_k=1");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
