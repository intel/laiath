// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DIAG ULT: flat bf16io HD=256 causal SDP correctness at SMALL q_len with
//! kv_len >> q_len (chunked-prefill final-chunk shape). Reproduces the
//! "rows 32..63 wrong of a 64-row chunk" bug in isolation (no engine).
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl \
//!     --test sdp_hd256_bf16io_smallq_ult -- --nocapture --test-threads=1
#![cfg(feature = "sycl")]

use laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16io_causal_lgrf;
use laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16io_causal_paged;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 256;
const N_KV: usize = 2;
const N_Q: usize = 16;

// ---------------------------------------------------------------------------
// Deterministic LCG for scrambling (embedded, not shared — matches sibling
// ULT convention).
// ---------------------------------------------------------------------------
struct LcgScramble(u64);
impl LcgScramble {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
}

fn scramble_block_table(n_blocks: usize, seed: u64) -> Vec<i32> {
    let mut rng = LcgScramble(seed);
    let mut bt: Vec<i32> = (0..n_blocks as i32).collect();
    for i in (1..n_blocks).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        bt.swap(i, j);
    }
    bt
}

fn build_scrambled_pool(kb: &[u16], vb: &[u16], kv_len: usize, page_size: usize) -> (Vec<u16>, Vec<u16>, Vec<i32>) {
    let per_row = N_KV * HEAD_DIM;
    let n_blocks = kv_len.div_ceil(page_size);
    let pool_rows = n_blocks * page_size;
    let mut kpool = vec![0u16; pool_rows * per_row];
    let mut vpool = vec![0u16; pool_rows * per_row];
    let bt = scramble_block_table(n_blocks, 0xC0FFEE_B16_u64);
    let per_page = page_size * per_row;
    for lp in 0..n_blocks {
        let pp = bt[lp] as usize;
        let src_start = lp * per_page;
        let dst_start = pp * per_page;
        let copy_elems = std::cmp::min(per_page, kv_len * per_row - src_start);
        kpool[dst_start..dst_start + copy_elems].copy_from_slice(&kb[src_start..src_start + copy_elems]);
        vpool[dst_start..dst_start + copy_elems].copy_from_slice(&vb[src_start..src_start + copy_elems]);
    }
    (kpool, vpool, bt)
}

fn f32_to_bf16_round(x: f32) -> u16 {
    // round-to-nearest-even bf16 (truncate-with-rounding of the f32 bits)
    let bits = x.to_bits();
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Run `f(row_index, row)` for every `row`-sized chunk of `out`, rows dealt round-robin to one thread per core.
fn par_rows<T: Send>(out: &mut [T], row: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut work: Vec<Vec<(usize, &mut [T])>> = (0..n).map(|_| Vec::new()).collect();
    for (i, o) in out.chunks_mut(row).enumerate() {
        work[i % n].push((i, o));
    }
    std::thread::scope(|s| {
        for part in work {
            let f = &f;
            s.spawn(move || part.into_iter().for_each(|(i, o)| f(i, o)));
        }
    });
}

/// CPU f32 reference: causal GQA SDP. Q[q,hq,d], K/V[k,hkv,d], causal_offset =
/// kv_len - q_len so Q row i attends K[0 ..= offset+i]. Output[q,hq,d].
fn cpu_ref(q: &[f32], k: &[f32], v: &[f32], q_len: usize, kv_len: usize) -> Vec<f32> {
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let offset = kv_len - q_len;
    let grp = N_Q / N_KV;
    let mut out = vec![0.0f32; q_len * N_Q * HEAD_DIM];
    par_rows(&mut out, N_Q * HEAD_DIM, |i, row| {
        let q_abs = offset + i;
        for hq in 0..N_Q {
            let hkv = hq / grp;
            let qoff = (i * N_Q + hq) * HEAD_DIM;
            // scores over allowed kv [0 ..= q_abs]
            let mut scores = vec![f32::NEG_INFINITY; kv_len];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..=q_abs {
                let koff = (j * N_KV + hkv) * HEAD_DIM;
                let mut s = 0.0f32;
                for d in 0..HEAD_DIM {
                    s += q[qoff + d] * k[koff + d];
                }
                s *= scale;
                scores[j] = s;
                if s > mx { mx = s; }
            }
            let mut denom = 0.0f32;
            for j in 0..=q_abs {
                let e = (scores[j] - mx).exp();
                scores[j] = e;
                denom += e;
            }
            let inv = 1.0 / denom;
            for d in 0..HEAD_DIM {
                let mut acc = 0.0f32;
                for j in 0..=q_abs {
                    let voff = (j * N_KV + hkv) * HEAD_DIM;
                    acc += scores[j] * v[voff + d];
                }
                row[hq * HEAD_DIM + d] = acc * inv;
            }
        }
    });
    out
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y; na += x * x; nb += y * y;
    }
    if na == 0.0 || nb == 0.0 { f64::NAN } else { dot / (na.sqrt() * nb.sqrt()) }
}
fn norm(a: &[f32]) -> f64 {
    a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

/// Paged variant: scrambled block_table scatters K/V into the pool, then the
/// paged kernel resolves pages through the block table. cpu_ref uses the
/// original flat (logical) K/V which represents the same data after the paged
/// kernel's block-table lookups.
fn run_case_paged(gpu: &GpuDevice, q_len: usize, kv_len: usize, page_size: usize) {
    let qf: Vec<f32> = (0..q_len * N_Q * HEAD_DIM)
        .map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let kf: Vec<f32> = (0..kv_len * N_KV * HEAD_DIM)
        .map(|i| ((i as f32) * 0.013).sin() * 0.12).collect();
    let vf: Vec<f32> = (0..kv_len * N_KV * HEAD_DIM)
        .map(|i| ((i as f32) * 0.011).cos() * 0.15).collect();
    let qb: Vec<u16> = qf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let kb: Vec<u16> = kf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let vb: Vec<u16> = vf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let q_q: Vec<f32> = qb.iter().map(|&b| bf16_to_f32(b)).collect();
    let k_q: Vec<f32> = kb.iter().map(|&b| bf16_to_f32(b)).collect();
    let v_q: Vec<f32> = vb.iter().map(|&b| bf16_to_f32(b)).collect();
    let cpu = cpu_ref(&q_q, &k_q, &v_q, q_len, kv_len);

    let (kpool, vpool, block_table) = build_scrambled_pool(&kb, &vb, kv_len, page_size);
    let n_blocks = block_table.len();

    let d_q = gpu.alloc::<u16>(qb.len()).unwrap();
    let d_kp = gpu.alloc::<u16>(kpool.len()).unwrap();
    let d_vp = gpu.alloc::<u16>(vpool.len()).unwrap();
    let d_bt = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_q.copy_from_host(&qb).unwrap();
    d_kp.copy_from_host(&kpool).unwrap();
    d_vp.copy_from_host(&vpool).unwrap();
    d_bt.copy_from_host(&block_table).unwrap();
    let alpha = vec![1.0f32; N_Q * HEAD_DIM];
    let d_alpha = gpu.alloc::<f32>(alpha.len()).unwrap();
    d_alpha.copy_from_host(&alpha).unwrap();
    let d_o = gpu.alloc::<u16>(q_len * N_Q * HEAD_DIM).unwrap();

    let rc = unsafe {
        laiath_esimd_sdp_hd256_bf16io_causal_paged(
            d_q.as_ptr(), d_o.as_mut_ptr(), d_alpha.as_ptr(),
            q_len as i32, kv_len as i32, N_Q as i32, N_KV as i32, 1,
            d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
            page_size as i32, n_blocks as i32, 0,
            n_blocks as i32,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "PAGED kernel rc={rc} (q_len={q_len}, kv_len={kv_len}, ps={page_size})");

    let mut ob = vec![0u16; q_len * N_Q * HEAD_DIM];
    d_o.copy_to_host(&mut ob).unwrap();
    let gpu_out: Vec<f32> = ob.iter().map(|&b| bf16_to_f32(b)).collect();

    let row = N_Q * HEAD_DIM;
    println!("\n=== PAGED q_len={q_len} kv_len={kv_len} page_size={page_size} (offset={}) ===",
        kv_len - q_len);
    let mut worst = 1.0f64; let mut worst_row = 0;
    for r in 0..q_len {
        let g = &gpu_out[r * row..(r + 1) * row];
        let c = &cpu[r * row..(r + 1) * row];
        let cs = cos(g, c);
        if cs < worst { worst = cs; worst_row = r; }
        if q_len <= 72 && (r < 2 || (r >= 30 && r <= 34) || r >= q_len - 2) {
            println!("  row {r:>3}: cos {cs:.4}  gpu_norm {:.3}  cpu_norm {:.3}",
                norm(g), norm(c));
        }
    }
    println!("  WORST row {worst_row}: cos {worst:.4}   ALL cos {:.4}", cos(&gpu_out, &cpu));
}

fn run_case(gpu: &GpuDevice, q_len: usize, kv_len: usize) {
    // Deterministic Q/K/V (bf16-representable-ish small values).
    let qf: Vec<f32> = (0..q_len * N_Q * HEAD_DIM)
        .map(|i| ((i as f32) * 0.017).cos() * 0.1)
        .collect();
    let kf: Vec<f32> = (0..kv_len * N_KV * HEAD_DIM)
        .map(|i| ((i as f32) * 0.013).sin() * 0.12)
        .collect();
    let vf: Vec<f32> = (0..kv_len * N_KV * HEAD_DIM)
        .map(|i| ((i as f32) * 0.011).cos() * 0.15)
        .collect();

    // bf16-round all inputs so CPU ref sees the same quantized values the
    // kernel does (the kernel keeps Q/K bf16, V bf16->fp16).
    let qb: Vec<u16> = qf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let kb: Vec<u16> = kf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let vb: Vec<u16> = vf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let q_q: Vec<f32> = qb.iter().map(|&b| bf16_to_f32(b)).collect();
    let k_q: Vec<f32> = kb.iter().map(|&b| bf16_to_f32(b)).collect();
    let v_q: Vec<f32> = vb.iter().map(|&b| bf16_to_f32(b)).collect();

    let cpu = cpu_ref(&q_q, &k_q, &v_q, q_len, kv_len);

    // GPU: feed bf16 Q/K/V directly to the flat bf16io kernel.
    let d_q = gpu.alloc::<u16>(qb.len()).unwrap();
    let d_k = gpu.alloc::<u16>(kb.len()).unwrap();
    let d_v = gpu.alloc::<u16>(vb.len()).unwrap();
    d_q.copy_from_host(&qb).unwrap();
    d_k.copy_from_host(&kb).unwrap();
    d_v.copy_from_host(&vb).unwrap();
    let alpha = vec![1.0f32; N_Q * HEAD_DIM];
    let d_alpha = gpu.alloc::<f32>(alpha.len()).unwrap();
    d_alpha.copy_from_host(&alpha).unwrap();
    let d_o = gpu.alloc::<u16>(q_len * N_Q * HEAD_DIM).unwrap();

    let rc = unsafe {
        laiath_esimd_sdp_hd256_bf16io_causal_lgrf(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_alpha.as_ptr(), d_o.as_mut_ptr(),
            q_len as i32, kv_len as i32, N_Q as i32, N_KV as i32, 1,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "kernel rc={rc} (q_len={q_len}, kv_len={kv_len})");

    let mut ob = vec![0u16; q_len * N_Q * HEAD_DIM];
    d_o.copy_to_host(&mut ob).unwrap();
    let gpu_out: Vec<f32> = ob.iter().map(|&b| bf16_to_f32(b)).collect();

    let row = N_Q * HEAD_DIM;
    println!("\n=== q_len={q_len} kv_len={kv_len} (causal_offset={}) ===", kv_len - q_len);
    let mut worst = 1.0f64;
    let mut worst_row = 0;
    for r in 0..q_len {
        let g = &gpu_out[r * row..(r + 1) * row];
        let c = &cpu[r * row..(r + 1) * row];
        let cs = cos(g, c);
        if cs < worst { worst = cs; worst_row = r; }
        // print a few representative rows (boundary at 32)
        if q_len <= 64 && (r < 4 || (r >= 28 && r <= 36) || r >= 60) {
            println!("  row {r:>3}: cos {cs:.4}  gpu_norm {:.3}  cpu_norm {:.3}",
                norm(g), norm(c));
        }
    }
    println!("  WORST row {worst_row}: cos {worst:.4}");
    // Overall
    let all_cos = cos(&gpu_out, &cpu);
    println!("  ALL cos {all_cos:.4}");
}

#[test]
fn sdp_bf16io_smallq_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    // Clean control: full 512-row chunk (all 4 sg_j in-bounds per WG).
    run_case(&gpu, 512, 1600);
    // The reported bug: 64-row final chunk (sg_j=2,3 fully OOB).
    run_case(&gpu, 64, 1600);
    // 72-row chunk (handoff says CLEAN; sg_j=2 partially in-bounds).
    run_case(&gpu, 72, 1600);

    // PAGED variant — the kernel the engine actually runs (page_size=64).
    run_case_paged(&gpu, 512, 1600, 64);
    run_case_paged(&gpu, 64, 1600, 64);
    run_case_paged(&gpu, 72, 1600, 64);
}

// ---------------------------------------------------------------------------
// Extension: kv_len sweep (7 buckets) at small q_len for the paged variant.
// ---------------------------------------------------------------------------

fn run_case_paged_q(gpu: &GpuDevice, q_len: usize, kv_len: usize, page_size: usize) {
    let qf: Vec<f32> = (0..q_len * N_Q * HEAD_DIM)
        .map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let kf: Vec<f32> = (0..kv_len * N_KV * HEAD_DIM)
        .map(|i| ((i as f32) * 0.013).sin() * 0.12).collect();
    let vf: Vec<f32> = (0..kv_len * N_KV * HEAD_DIM)
        .map(|i| ((i as f32) * 0.011).cos() * 0.15).collect();
    let qb: Vec<u16> = qf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let kb: Vec<u16> = kf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let vb: Vec<u16> = vf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let q_q: Vec<f32> = qb.iter().map(|&b| bf16_to_f32(b)).collect();
    let k_q: Vec<f32> = kb.iter().map(|&b| bf16_to_f32(b)).collect();
    let v_q: Vec<f32> = vb.iter().map(|&b| bf16_to_f32(b)).collect();
    let cpu = cpu_ref(&q_q, &k_q, &v_q, q_len, kv_len);

    let (kpool, vpool, block_table) = build_scrambled_pool(&kb, &vb, kv_len, page_size);
    let n_blocks = block_table.len();

    let d_q = gpu.alloc::<u16>(qb.len()).unwrap();
    let d_kp = gpu.alloc::<u16>(kpool.len()).unwrap();
    let d_vp = gpu.alloc::<u16>(vpool.len()).unwrap();
    let d_bt = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_q.copy_from_host(&qb).unwrap();
    d_kp.copy_from_host(&kpool).unwrap();
    d_vp.copy_from_host(&vpool).unwrap();
    d_bt.copy_from_host(&block_table).unwrap();
    let alpha = vec![1.0f32; N_Q * HEAD_DIM];
    let d_alpha = gpu.alloc::<f32>(alpha.len()).unwrap();
    d_alpha.copy_from_host(&alpha).unwrap();
    let d_o = gpu.alloc::<u16>(q_len * N_Q * HEAD_DIM).unwrap();

    let rc = unsafe {
        laiath_esimd_sdp_hd256_bf16io_causal_paged(
            d_q.as_ptr(), d_o.as_mut_ptr(), d_alpha.as_ptr(),
            q_len as i32, kv_len as i32, N_Q as i32, N_KV as i32, 1,
            d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
            page_size as i32, n_blocks as i32, 0,
            n_blocks as i32,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "PAGED qv kernel rc={rc} (q_len={q_len}, kv_len={kv_len}, ps={page_size})");

    let mut ob = vec![0u16; q_len * N_Q * HEAD_DIM];
    d_o.copy_to_host(&mut ob).unwrap();
    let gpu_out: Vec<f32> = ob.iter().map(|&b| bf16_to_f32(b)).collect();

    let all_cos = cos(&gpu_out, &cpu);
    println!("  kv_len={kv_len:>6}: ALL cos {all_cos:.6}");
}

#[test]
fn sdp_bf16io_paged_kvlen_sweep() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("\n=== PAGED kv_len sweep (q_len=32, page_size=64) ===");
    for kv_len in &[1024usize, 4096, 8192, 16384, 32768, 65536, 100000] {
        run_case_paged_q(&gpu, 32, *kv_len, 64);
    }
}

// ---------------------------------------------------------------------------
// Extension: seq_q ∈ {1,2,3,4} small query sweeps (flat + paged).
// ---------------------------------------------------------------------------

fn run_case_q(gpu: &GpuDevice, q_len: usize, kv_len: usize) {
    let qf: Vec<f32> = (0..q_len * N_Q * HEAD_DIM)
        .map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let kf: Vec<f32> = (0..kv_len * N_KV * HEAD_DIM)
        .map(|i| ((i as f32) * 0.013).sin() * 0.12).collect();
    let vf: Vec<f32> = (0..kv_len * N_KV * HEAD_DIM)
        .map(|i| ((i as f32) * 0.011).cos() * 0.15).collect();
    let qb: Vec<u16> = qf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let kb: Vec<u16> = kf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let vb: Vec<u16> = vf.iter().map(|&x| f32_to_bf16_round(x)).collect();
    let q_q: Vec<f32> = qb.iter().map(|&b| bf16_to_f32(b)).collect();
    let k_q: Vec<f32> = kb.iter().map(|&b| bf16_to_f32(b)).collect();
    let v_q: Vec<f32> = vb.iter().map(|&b| bf16_to_f32(b)).collect();
    let cpu = cpu_ref(&q_q, &k_q, &v_q, q_len, kv_len);

    let d_q = gpu.alloc::<u16>(qb.len()).unwrap();
    let d_k = gpu.alloc::<u16>(kb.len()).unwrap();
    let d_v = gpu.alloc::<u16>(vb.len()).unwrap();
    d_q.copy_from_host(&qb).unwrap();
    d_k.copy_from_host(&kb).unwrap();
    d_v.copy_from_host(&vb).unwrap();
    let alpha = vec![1.0f32; N_Q * HEAD_DIM];
    let d_alpha = gpu.alloc::<f32>(alpha.len()).unwrap();
    d_alpha.copy_from_host(&alpha).unwrap();
    let d_o = gpu.alloc::<u16>(q_len * N_Q * HEAD_DIM).unwrap();

    let rc = unsafe {
        laiath_esimd_sdp_hd256_bf16io_causal_lgrf(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_alpha.as_ptr(), d_o.as_mut_ptr(),
            q_len as i32, kv_len as i32, N_Q as i32, N_KV as i32, 1,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "FLAT kernel rc={rc} (q_len={q_len}, kv_len={kv_len})");

    let mut ob = vec![0u16; q_len * N_Q * HEAD_DIM];
    d_o.copy_to_host(&mut ob).unwrap();
    let gpu_out: Vec<f32> = ob.iter().map(|&b| bf16_to_f32(b)).collect();

    let all_cos = cos(&gpu_out, &cpu);
    println!("  seq_q={q_len} (kv={kv_len}): ALL cos {all_cos:.6}");
}

#[test]
fn sdp_bf16io_seq_q_sweep() {
    let gpu = GpuDevice::init().expect("GPU init");
    let kv_len = 1600;
    println!("\n=== FLAT seq_q sweep (kv_len={kv_len}) ===");
    for q_len in 1..=4 {
        run_case_q(&gpu, q_len, kv_len);
    }
    println!("\n=== PAGED seq_q sweep (kv_len={kv_len}, page_size=64) ===");
    for q_len in 1..=4 {
        run_case_paged_q(&gpu, q_len, kv_len, 64);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
