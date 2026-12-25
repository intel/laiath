// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! SWA-clip parity ULT — Gemma 4 sliding-window kernel-clip byte-equal harness.
//!
//! Validates the decode SWA clip: `sdp_decode_multiq_v2_lgrf.cpp` — decode
//! `valid_t = 0` short-circuit in `submit_multiq_v2_lgrf_phase1<...,
//! IS_PAGED=true>` (called via
//! `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`). (The
//! prefill half of this harness tested the paged HD=256 band-SWA entry, which
//! was removed with its tests: it had no caller.)
//!
//! The change claims **bit-identical** output to the unclipped path. The
//! mathematical argument is documented in the kernel sources (-INF + exp2 +
//! 0-weight). This ULT is the **physical** complement of that argument:
//! we run the kernel twice with two block_tables that agree on in-window
//! pages but disagree on out-of-window pages (Run B's out-of-window slots
//! point to a NaN/Inf-filled "trash" block). If the kernel physically
//! deref'd a window-outside `block_table[]` entry (which the clip claims
//! it does NOT), Run B's output would diverge from Run A. We assert byte
//! equality on the output buffers — `assert_eq!` on `&[u8]`/`&[u32]`,
//! not approximate compare.
//!
//! The tests deliberately use `assert_eq!` and not `cossim` / `≈`: a
//! single non-zero diff anywhere is a kernel correctness regression.
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --features sycl --release \
//!   --test gpu_swa_clip_parity -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 256;
const N_Q_HEADS: usize = 16;
const N_KV_HEADS: usize = 2; // Per task brief — Qwen-shape SWA fixture, not Gemma 4 NKV=8.
const PAGE_SIZE: usize = 64;
const WINDOW_LEN: i32 = 1024;

// f32↔bf16 helpers (mirror conventions in shexp_fused_harness.rs:43-44).
fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

// Deterministic LCG for reproducible Q/K/V fill.
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        ((u - 0.5) as f32) * scale
    }
}

// Pool layout (matches sdp_hd256_bf16_causal.h:71-85 + sdp_decode_multiq_v2_lgrf.cpp:264-266):
//   kv_pool: [total_pool_rows, N_KV_HEADS, HEAD_DIM] bf16
// where total_pool_rows = n_blocks * PAGE_SIZE.
fn pool_u16_count(n_blocks: usize) -> usize {
    n_blocks * PAGE_SIZE * N_KV_HEADS * HEAD_DIM
}

/// Fill the K and V pool buffers for in-window pages (deterministic bf16
/// values) and a single dedicated "trash" block (scribble target for B's
/// out-of-window block-table entries). The trash block is filled with
/// alternating NaN / +Inf / -Inf / large-finite bf16 patterns.
///
/// `n_blocks` is the total physical block count in the pool. Block index
/// `trash_blk` is reserved as the trash block; all other blocks (0..n_blocks
/// excluding `trash_blk`) are filled with deterministic bf16 derived from
/// LCG seeded by `(seed, block_idx)`.
fn build_pools(
    n_blocks: usize,
    trash_blk: usize,
    seed_k: u64,
    seed_v: u64,
) -> (Vec<u16>, Vec<u16>) {
    let total_u16 = pool_u16_count(n_blocks);
    let mut k_pool = vec![0u16; total_u16];
    let mut v_pool = vec![0u16; total_u16];
    let elems_per_block = PAGE_SIZE * N_KV_HEADS * HEAD_DIM;

    // Diagnostic: setting LAIATH_SWA_TRASH_ZERO=1 replaces the trash
    // block with all-zeros instead of NaN/Inf. Used to disambiguate
    // "scribble leak" (drift disappears) from "block_table contents
    // perturb cache state" (drift persists).
    let trash_zero = std::env::var("LAIATH_SWA_TRASH_ZERO").ok().as_deref() == Some("1");
    if trash_zero {
        eprintln!("[probe] LAIATH_SWA_TRASH_ZERO=1 → trash block filled with zeros");
    }
    for blk in 0..n_blocks {
        let base = blk * elems_per_block;
        if blk == trash_blk {
            if trash_zero {
                // All-zeros: even if leaked, cannot influence output
                // through softmax × V multiply.
                for j in 0..elems_per_block {
                    k_pool[base + j] = 0u16;
                    v_pool[base + j] = 0u16;
                }
                continue;
            }
            // Trash block: alternating NaN / +Inf / -Inf / large finite.
            // bf16 NaN = 0x7FC0, +Inf = 0x7F80, -Inf = 0xFF80,
            // -1.0e30 ≈ bf16 0xF0CD, +1.0e30 ≈ 0x70CD. We use a 4-tap
            // pattern so any single bf16 deref'd from this block becomes
            // garbage that wildly differs from the in-window pool's
            // small-magnitude values.
            let pat = [0x7FC0u16, 0x7F80u16, 0xFF80u16, 0x70CDu16];
            for j in 0..elems_per_block {
                k_pool[base + j] = pat[j & 3];
                v_pool[base + j] = pat[(j + 1) & 3];
            }
        } else {
            // Honest in-window block: deterministic small-magnitude bf16.
            let mut rk = Lcg(seed_k.wrapping_add(blk as u64));
            let mut rv = Lcg(seed_v.wrapping_add(blk as u64));
            for j in 0..elems_per_block {
                k_pool[base + j] = f32_to_bf16(rk.next_f32(0.5));
                v_pool[base + j] = f32_to_bf16(rv.next_f32(0.5));
            }
        }
    }
    (k_pool, v_pool)
}

/// Build Run A's block_table.
///
/// IMPORTANT — sized to `n_paged_blocks`, NOT `n_logical`. The kernel's
/// `TRANSLATE_KV_ROW` macro uses `n_paged_blocks = total_pool_rows /
/// page_size` as the bound check (`_pi >= n_paged_blocks ? 0 : _pi`).
/// Speculative prefetches (kpf_row = kv_row + 2*KV_CHUNK in causal.h
/// outer loop) can compute `_pi_raw` values larger than `n_logical` but
/// still less than `n_paged_blocks` — these would hit `block_table[_pi]`
/// with `_pi` ∈ `[n_logical, n_paged_blocks)`. If bt is sized only to
/// `n_logical`, those reads are OUT OF BOUNDS and return undefined
/// memory contents that happen to differ between the bt_a / bt_b
/// allocations on the GPU heap, producing bogus run-to-run drift in
/// the parity test even though no SWA-clip leak occurred.
///
/// Layout (caller responsibility): `n_paged_blocks` = `n_logical + 1 +
/// N_PAD_BLOCKS`. Block layout in pool:
///   * blocks [0, trash_blk)        — honest in-window data
///   * block trash_blk              — NaN/Inf trash (scribble target)
///   * blocks [trash_blk+1, end)    — honest "pad" blocks (deterministic
///                                     data, NOT trash) used for bt
///                                     entries beyond `n_logical`.
///
/// bt[i] mapping:
///   * i < trash_blk          → phys = i           (honest in-window)
///   * i == trash_blk         → phys = trash_blk+1 (jump over trash)
///   * trash_blk < i < n_paged_blocks → phys = i (already past trash)
fn build_block_table_honest(n_paged_blocks: usize, trash_blk: usize) -> Vec<i32> {
    let mut bt = Vec::with_capacity(n_paged_blocks);
    for i in 0..n_paged_blocks {
        let phys = if i == trash_blk {
            trash_blk + 1
        } else {
            i
        };
        assert!(
            phys < n_paged_blocks,
            "build_block_table_honest: phys={phys} >= n_paged_blocks={n_paged_blocks} \
             at i={i} trash_blk={trash_blk} — caller must size n_paged_blocks ≥ \
             n_logical + 1 + N_PAD_BLOCKS"
        );
        bt.push(phys as i32);
    }
    bt
}

/// Build Run B's block_table: same as A for in-window pages; for
/// `out_of_window_pages` the entry is replaced with `trash_blk` (a real
/// in-pool block_id, but that physical block is filled with NaN/Inf).
fn build_block_table_scribble(
    n_paged_blocks: usize,
    trash_blk: usize,
    out_of_window_pages: &[usize],
) -> Vec<i32> {
    let mut bt = build_block_table_honest(n_paged_blocks, trash_blk);
    for &p in out_of_window_pages {
        assert!(
            p < n_paged_blocks,
            "scribble page {p} >= n_paged_blocks={n_paged_blocks}"
        );
        bt[p] = trash_blk as i32;
    }
    bt
}

// ============================================================================
// DECODE SWA CLIP PARITY
// ============================================================================
//
// Kernel: laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged
// Surface: phase1 + phase2 in-call; HD=256, N_KV=2, paged.
//
// Strategy: AR (QLEN=1) and MTP-shape (QLEN=4) decode at pos=2048 / 6144.
//   * attend_len = pos_start + seq_q (we set pos_start = pos+1 - seq_q so
//     attend_len = pos+1).
//   * Per kernel cpp:209-215, valid_t=0 fires when:
//       wg_kv_lo_min = attend_len - QLEN_T - window_len + 1
//       (kvLogicalOffset + valid_t) <= wg_kv_lo_min  ⇒ valid_t = 0
//   * All chunks/sp_blks fully below wg_kv_lo_min skip block_table[] reads.
//   * SP_BLK_SIZE = CHUNK_SIZE (no-SLM path, simplest dispatch). page_size=64.

fn run_decode_swa(
    pos: usize,
    seq_q: usize,
    qhpt: i32,
    chunk_size: i32,
    label: &str,
) {
    println!("\n=== DECODE SWA pos={pos} seq_q={seq_q} qhpt={qhpt} cs={chunk_size} ({label}) ===");
    let attend_len = pos + 1;
    let pos_start = (attend_len - seq_q) as i32;
    let seq_k = attend_len; // honest cap so we exercise exactly the working set.

    let n_logical = (attend_len + PAGE_SIZE - 1) / PAGE_SIZE;
    let trash_blk = n_logical;
    // Pad-block layout: see build_block_table_honest doc.
    const N_PAD_BLOCKS: usize = 4;
    let n_blocks_phys = n_logical + 1 + N_PAD_BLOCKS;

    // Compute the lower clip bound (exact mirror of cpp:209-215).
    let wg_kv_lo_min: i32 = (attend_len as i32) - (seq_q as i32) - WINDOW_LEN + 1;
    // Pages safe to scribble: any chunk-start kvLogicalOffset where
    //   kvLogicalOffset + chunk_size <= wg_kv_lo_min  →  whole chunk clipped.
    // Pages within those clipped chunks are never deref'd. Convert: the
    // largest fully-clipped kvLogicalOffset is `wg_kv_lo_min - chunk_size`,
    // so KV positions 0 .. (wg_kv_lo_min - chunk_size + chunk_size) =
    // 0..wg_kv_lo_min are clipped IF aligned. We round down to chunk_size:
    let last_clipped_kv: i32 = if wg_kv_lo_min <= 0 {
        -1
    } else {
        // largest kv-position whose chunk is entirely clipped
        let n_full_clipped_chunks = wg_kv_lo_min / chunk_size; // floor
        n_full_clipped_chunks * chunk_size - 1
    };
    let safe_pages_upper: usize = if last_clipped_kv < 0 {
        0
    } else {
        ((last_clipped_kv + 1) as usize) / PAGE_SIZE
    };
    println!(
        "  attend_len={attend_len} pos_start={pos_start} wg_kv_lo_min={wg_kv_lo_min} \
         last_clipped_kv={last_clipped_kv} safe_pages_upper={safe_pages_upper} \
         n_logical={n_logical} trash_blk={trash_blk}"
    );

    // K/V pool.
    let (k_pool_host, v_pool_host) = build_pools(n_blocks_phys, trash_blk, 0x1234ABCD, 0x5678FEED);

    // Q is f32 for the decode kernel (sdp_decode_multiq_v2_lgrf.cpp:62).
    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let mut rng_q = Lcg(0xC0DEC0DE);
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32(0.5)).collect();

    let bt_a = build_block_table_honest(n_blocks_phys, trash_blk);
    let scribble_pages: Vec<usize> = (0..safe_pages_upper).collect();
    let bt_b = build_block_table_scribble(n_blocks_phys, trash_blk, &scribble_pages);
    println!("  scribble_pages: {} entries (pages 0..{safe_pages_upper})",
             scribble_pages.len());

    // -------- GPU --------
    let gpu = GpuDevice::init().expect("GPU init");
    println!("  device={}", gpu.device_name());
    let total_pool_u16 = pool_u16_count(n_blocks_phys);
    let d_k = gpu.alloc::<u16>(total_pool_u16).unwrap();
    let d_v = gpu.alloc::<u16>(total_pool_u16).unwrap();
    d_k.copy_from_host(&k_pool_host).unwrap();
    d_v.copy_from_host(&v_pool_host).unwrap();
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();

    let d_bt_a = gpu.alloc::<i32>(bt_a.len()).unwrap();
    let d_bt_b = gpu.alloc::<i32>(bt_b.len()).unwrap();
    d_bt_a.copy_from_host(&bt_a).unwrap();
    d_bt_b.copy_from_host(&bt_b).unwrap();

    // Phase1/Phase2 buffers. The kernel does both phases internally and
    // writes the final reduced output to `dst`.
    let chunk_num = ((attend_len as i32) + chunk_size - 1) / chunk_size;
    let part_out_sz = (chunk_num as usize) * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = (chunk_num as usize) * seq_q * N_Q_HEADS;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let alloc_run = |gpu: &GpuDevice| {
        let dst = gpu.alloc::<f32>(q_sz).unwrap();
        let part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
        let part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
        let part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();
        // Zero everything so any leftover content can't mask divergence.
        dst.copy_from_host(&vec![0f32; q_sz]).unwrap();
        part_out.copy_from_host(&vec![0f32; part_out_sz]).unwrap();
        part_max
            .copy_from_host(&vec![0f32; part_scalar_sz])
            .unwrap();
        part_lse
            .copy_from_host(&vec![0f32; part_scalar_sz])
            .unwrap();
        (dst, part_out, part_max, part_lse)
    };

    let (d_dst_a, d_pout_a, d_pmax_a, d_plse_a) = alloc_run(&gpu);
    let (d_dst_b, d_pout_b, d_pmax_b, d_plse_b) = alloc_run(&gpu);
    gpu.sync();

    let launch = |bt_ptr: *const i32,
                  dst: *mut f32,
                  pout: *mut f32,
                  pmax: *mut f32,
                  plse: *mut f32|
     -> i32 {
        unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(),
                dst,
                pout,
                pmax,
                plse,
                seq_q as i32,
                seq_k as i32,
                N_Q_HEADS as i32,
                N_KV_HEADS as i32,
                HEAD_DIM as i32,
                scale,
                pos_start,
                qhpt,
                chunk_size, // sp_blk_size = chunk_size (no-SLM path)
                chunk_size,
                d_k.as_ptr(),
                d_v.as_ptr(),
                bt_ptr,
                PAGE_SIZE as i32,
                /*fa_layer_rank=*/ 0,
                WINDOW_LEN,
            )
        }
    };

    let rc_a = launch(
        d_bt_a.as_ptr(),
        d_dst_a.as_mut_ptr(),
        d_pout_a.as_mut_ptr(),
        d_pmax_a.as_mut_ptr(),
        d_plse_a.as_mut_ptr(),
    );
    assert_eq!(rc_a, 0, "Run A (honest BT) decode rc={rc_a}");
    gpu.sync();

    let rc_b = launch(
        d_bt_b.as_ptr(),
        d_dst_b.as_mut_ptr(),
        d_pout_b.as_mut_ptr(),
        d_pmax_b.as_mut_ptr(),
        d_plse_b.as_mut_ptr(),
    );
    assert_eq!(rc_b, 0, "Run B (scribbled BT) decode rc={rc_b}");
    gpu.sync();

    let mut h_dst_a = vec![0f32; q_sz];
    let mut h_dst_b = vec![0f32; q_sz];
    d_dst_a.copy_to_host(&mut h_dst_a).unwrap();
    d_dst_b.copy_to_host(&mut h_dst_b).unwrap();

    // Per-fp32 bit-pattern compare. cossim ≈ 1.0 is NOT enough — kernel's
    // claim is bit-identical; one ULP drift means the clip is changing
    // numerics somewhere.
    let mut diff_count = 0usize;
    let mut first_diff: Option<usize> = None;
    for i in 0..q_sz {
        if h_dst_a[i].to_bits() != h_dst_b[i].to_bits() {
            diff_count += 1;
            if first_diff.is_none() {
                first_diff = Some(i);
            }
        }
    }
    if diff_count != 0 {
        let i = first_diff.unwrap();
        println!(
            "  DIVERGENCE: {diff_count}/{q_sz} fp32 elements differ. First at idx={i}: \
             A=0x{:08x} ({}) B=0x{:08x} ({})",
            h_dst_a[i].to_bits(),
            h_dst_a[i],
            h_dst_b[i].to_bits(),
            h_dst_b[i],
        );
    }

    // Sanity: A output must be free of NaN/Inf. (B may contain NaN/Inf
    // if the clip is broken — that's exactly what we want the byte-equal
    // assertion below to catch.)
    let nan_inf_count_a = h_dst_a
        .iter()
        .filter(|&&f| f.is_nan() || f.is_infinite())
        .count();
    assert_eq!(
        nan_inf_count_a, 0,
        "DECODE SWA pos={pos}: Run A output has {nan_inf_count_a} NaN/Inf"
    );

    // dst byte-equality (hand-rolled to avoid huge panic-message
    // formatting if the assert fires).
    if diff_count != 0 {
        let i = first_diff.unwrap();
        panic!(
            "DECODE SWA pos={pos} seq_q={seq_q} ({label}): dst diverges between \
             honest BT (A) and scribbled-out-of-window BT (B). {diff_count}/{q_sz} \
             fp32 elements differ. First at idx={i}: A=0x{:08x} B=0x{:08x}. \
             Kernel deref'd window-outside block_table[] entries — \
             `valid_t=0` clip is NOT bit-identical.",
            h_dst_a[i].to_bits(),
            h_dst_b[i].to_bits(),
        );
    }

    // Also compare the phase1 buffers — phase2 reduction could in
    // principle hide divergence if multiple chunks cancel out; phase1
    // is the direct per-chunk kernel output.
    let mut h_pout_a = vec![0f32; part_out_sz];
    let mut h_pout_b = vec![0f32; part_out_sz];
    let mut h_pmax_a = vec![0f32; part_scalar_sz];
    let mut h_pmax_b = vec![0f32; part_scalar_sz];
    let mut h_plse_a = vec![0f32; part_scalar_sz];
    let mut h_plse_b = vec![0f32; part_scalar_sz];
    d_pout_a.copy_to_host(&mut h_pout_a).unwrap();
    d_pout_b.copy_to_host(&mut h_pout_b).unwrap();
    d_pmax_a.copy_to_host(&mut h_pmax_a).unwrap();
    d_pmax_b.copy_to_host(&mut h_pmax_b).unwrap();
    d_plse_a.copy_to_host(&mut h_plse_a).unwrap();
    d_plse_b.copy_to_host(&mut h_plse_b).unwrap();
    let check_phase1 = |label_buf: &str, a: &[f32], b: &[f32]| {
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x.to_bits() != y.to_bits() {
                panic!(
                    "DECODE SWA pos={pos}: phase1 {label_buf} diverges at idx={i}: \
                     A=0x{:08x} B=0x{:08x}",
                    x.to_bits(),
                    y.to_bits(),
                );
            }
        }
    };
    check_phase1("part_out", &h_pout_a, &h_pout_b);
    check_phase1("part_max", &h_pmax_a, &h_pmax_b);
    check_phase1("part_lse", &h_plse_a, &h_plse_b);

    println!(
        "  OK: byte-equal across dst ({} fp32 = {} bytes) + phase1 ({} fp32 + {} fp32 + {} fp32)",
        q_sz,
        q_sz * 4,
        part_out_sz,
        part_scalar_sz,
        part_scalar_sz
    );
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn decode_swa_clip_pos_2048_qlen_1() {
    // QLEN=1 (AR decode). chunk_size=128 → smallest dispatch shape.
    // attend_len=2049, wg_kv_lo_min=2049-1-1024+1=1025.
    // n_full_clipped_chunks = 1025/128 = 8 → KV positions 0..1024 clipped.
    // safe_pages_upper = 1024/64 = 16 → scribble pages 0..15.
    run_decode_swa(2048, 1, /*qhpt=*/ 2, /*cs=*/ 128, "AR QLEN=1 cs=128");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn decode_swa_clip_pos_2048_qlen_4() {
    // QLEN=4 (MTP verify shape). qhpt=8 (Q_AXIS=4*8=32, qhpt|32 ✓ for NKV=2).
    // attend_len=2049, wg_kv_lo_min=2049-4-1024+1=1022.
    // chunk_size=128, n_full_clipped_chunks = 1022/128 = 7 → KV 0..896 clipped.
    // safe_pages_upper = 896/64 = 14 → scribble pages 0..13.
    run_decode_swa(2048, 4, /*qhpt=*/ 8, /*cs=*/ 128, "MTP QLEN=4 cs=128");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn decode_swa_clip_pos_6144_qlen_1() {
    // Larger pos to drive a wider clipped region. chunk_size=256
    // (attend_len=6145 ≤ 8192, the production cs ladder for QLEN=1).
    // wg_kv_lo_min=6145-1-1024+1=5121.
    // n_full_clipped_chunks=5121/256=20 → KV 0..5120 clipped.
    // safe_pages_upper = 5120/64 = 80 → scribble pages 0..79.
    run_decode_swa(6144, 1, /*qhpt=*/ 2, /*cs=*/ 256, "AR QLEN=1 cs=256");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn decode_swa_clip_pos_6144_qlen_4() {
    // QLEN=4 at pos=6144. qhpt=8. cs=256.
    // wg_kv_lo_min=6145-4-1024+1=5118.
    // n_full_clipped_chunks=5118/256=19 → KV 0..4864 clipped.
    // safe_pages_upper = 4864/64 = 76 → scribble pages 0..75.
    run_decode_swa(6144, 4, /*qhpt=*/ 8, /*cs=*/ 256, "MTP QLEN=4 cs=256");
}

// ============================================================================
// FA byte-stability — `window_len = 0` reference path
// ============================================================================
//
// Two back-to-back calls of the SAME kernel with the SAME inputs and
// `window_len = 0` (the FA path that the SWA gate must NOT alter) must
// yield byte-equal output. This validates two things:
//   1. The kernel is deterministic on identical inputs (sanity-check our
//      assert_eq! infra).
//   2. The `window_len > 0` gate added to the decode clip does
//      NOT leak any state into the FA path: at window_len=0 the clip is
//      DCE'd / short-circuited, so two calls produce identical bytes.
//
// Decode passes window_len=0 directly.

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn fa_byte_stability_decode() {
    println!("\n=== FA decode byte-stability (window_len=0) ===");
    let pos = 4096usize;
    let seq_q = 1usize;
    let attend_len = pos + 1;
    let pos_start = (attend_len - seq_q) as i32;
    let seq_k = attend_len;
    let chunk_size = 128i32;
    let qhpt = 2i32;

    let n_logical = (attend_len + PAGE_SIZE - 1) / PAGE_SIZE;
    // No trash block needed (window_len=0 → no scribble); use only honest blocks.
    let n_blocks_phys = n_logical;
    let trash_blk_unused = n_blocks_phys; // build_pools skips this index

    let (k_pool_host, v_pool_host) =
        build_pools(n_blocks_phys, trash_blk_unused, 0xABCDEF01, 0x10FEDCBA);
    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let mut rng_q = Lcg(0x55AA55AA);
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32(0.5)).collect();
    let bt: Vec<i32> = (0..n_logical as i32).collect();

    let gpu = GpuDevice::init().expect("GPU init");
    let total_pool_u16 = pool_u16_count(n_blocks_phys);
    let d_k = gpu.alloc::<u16>(total_pool_u16).unwrap();
    let d_v = gpu.alloc::<u16>(total_pool_u16).unwrap();
    d_k.copy_from_host(&k_pool_host).unwrap();
    d_v.copy_from_host(&v_pool_host).unwrap();
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();
    let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
    d_bt.copy_from_host(&bt).unwrap();

    let chunk_num = ((attend_len as i32) + chunk_size - 1) / chunk_size;
    let part_out_sz = (chunk_num as usize) * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = (chunk_num as usize) * seq_q * N_Q_HEADS;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let do_run = |dst: &laiath_kernels::gpu::DeviceBuffer<f32>,
                  pout: &laiath_kernels::gpu::DeviceBuffer<f32>,
                  pmax: &laiath_kernels::gpu::DeviceBuffer<f32>,
                  plse: &laiath_kernels::gpu::DeviceBuffer<f32>| {
        dst.copy_from_host(&vec![0f32; q_sz]).unwrap();
        pout.copy_from_host(&vec![0f32; part_out_sz]).unwrap();
        pmax.copy_from_host(&vec![0f32; part_scalar_sz]).unwrap();
        plse.copy_from_host(&vec![0f32; part_scalar_sz]).unwrap();
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(),
                dst.as_mut_ptr(),
                pout.as_mut_ptr(),
                pmax.as_mut_ptr(),
                plse.as_mut_ptr(),
                seq_q as i32,
                seq_k as i32,
                N_Q_HEADS as i32,
                N_KV_HEADS as i32,
                HEAD_DIM as i32,
                scale,
                pos_start,
                qhpt,
                chunk_size,
                chunk_size,
                d_k.as_ptr(),
                d_v.as_ptr(),
                d_bt.as_ptr(),
                PAGE_SIZE as i32,
                0,
                /*window_len=*/ 0,
            )
        };
        assert_eq!(rc, 0, "FA decode rc={rc}");
    };

    let d_dst1 = gpu.alloc::<f32>(q_sz).unwrap();
    let d_pout1 = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_pmax1 = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_plse1 = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_dst2 = gpu.alloc::<f32>(q_sz).unwrap();
    let d_pout2 = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_pmax2 = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_plse2 = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    do_run(&d_dst1, &d_pout1, &d_pmax1, &d_plse1);
    gpu.sync();
    do_run(&d_dst2, &d_pout2, &d_pmax2, &d_plse2);
    gpu.sync();

    let mut h1 = vec![0f32; q_sz];
    let mut h2 = vec![0f32; q_sz];
    d_dst1.copy_to_host(&mut h1).unwrap();
    d_dst2.copy_to_host(&mut h2).unwrap();

    let nan_inf = h1
        .iter()
        .filter(|&&f| f.is_nan() || f.is_infinite())
        .count();
    assert_eq!(
        nan_inf, 0,
        "FA decode: run-1 output has {nan_inf} NaN/Inf"
    );

    let mut diff = 0usize;
    let mut first_diff: Option<usize> = None;
    for (i, (a, b)) in h1.iter().zip(h2.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            diff += 1;
            if first_diff.is_none() { first_diff = Some(i); }
        }
    }
    if diff != 0 {
        let i = first_diff.unwrap();
        panic!(
            "FA decode (window_len=0): {diff}/{q_sz} fp32 elements differ across \
             two identical-input runs. First at idx={i}: run1=0x{:08x} run2=0x{:08x}. \
             Either the kernel is non-deterministic or our harness has a bug.",
            h1[i].to_bits(),
            h2[i].to_bits(),
        );
    }
    println!("  OK: FA decode byte-stable across 2 runs ({} fp32)", q_sz);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
