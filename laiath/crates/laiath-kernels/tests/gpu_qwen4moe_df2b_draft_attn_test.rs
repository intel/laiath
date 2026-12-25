// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KR-D1 (task 12-11, path S2): batched DFlash2 block-causal draft attention
//! for the qwen4moe drafter (16 q / 2 kv heads, hd 128, block 8, per-row 2048
//! window) over N sessions in ONE call of the solo entry
//! `laiath_esimd_df2_draft_attn_splitkv` (`sycl/sdp_gqa_noncausal_nsess_lgrf.cpp`)
//! through its existing session table (`k_ctx_arr` / `v_ctx_arr` pointer arrays
//! + `params_dev` [n][4] = {ctx_len, win_start, cache_base, kv_head_stride}).
//!
//! Gate `df2b_draft_attn_bitident`: for every N in 1..=4, every session's
//! output of the N-session call is BIT-IDENTICAL to an n_sessions = 1 call on
//! that session alone (host scalars, `params_dev = null`), at the production
//! split (nsplit 2, kv_chunk_tiles 4 = `DF2_DRAFT_ATTN_NSPLIT` /
//! `DF2_DRAFT_ATTN_KV_CHUNK_TILES`, dflash.rs:390-392) and at the other shipped
//! splits. The n = 1 launch sizes the chunk grid at nck(tiles) while the n >= 2
//! launch sizes it at DF2S_GCAP = 32 with idle chunk threads returning; the
//! chunk partition (df2s_tpe / df2s_nck) is a pure function of the session's
//! tile count and kv_chunk_tiles, and the merge walks a fixed 32-lane gather +
//! chunks 0..nck in order, so the two grids must give the same bits. This test
//! is the proof. Session mix: distinct ctx lengths (0 / 37 / 2055-tight /
//! 2100-tight with cache_base 50 / 2100-loose with 132 tiles so the 32-chunk
//! cap grows the chunk / 4000-tight with cache_base 1900, i.e. past the 2048
//! window), every session order (rotations) and one batch with a duplicated
//! session. Each batched launch also runs twice (repeat bit-identical) and the
//! output buffer is poisoned with NaN before every launch.
//!
//! Layouts (nT = n * 8): q [16][nT][128] bf16, k_blk / v_blk [2][nT][128] bf16,
//! dst [16][nT][128] f32 (session s owns rows s*8 .. s*8+8 of every head).
//!
//! Run (ignored, needs a GPU):
//! ```sh
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gpu_qwen4moe_df2b_draft_attn_test -- --ignored --exact df2b_draft_attn_bitident \
//!   --test-threads=1 --nocapture
//! ```

#![cfg(feature = "sycl")]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;
use laiath_test_macros::laiath_test;

const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 128;
const T: usize = 8;
const WIN: usize = 2048;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16
}

/// One draft session: ctx cache [NKV][cap][HD] (cache row c = position
/// cache_base + c), block q [NH][T][HD], block k/v [NKV][T][HD].
struct Sess {
    ctx_len: usize,
    win_start: usize,
    cache_base: usize,
    cap: usize,
    k_ctx: Vec<u16>,
    v_ctx: Vec<u16>,
    q: Vec<u16>,
    k_blk: Vec<u16>,
    v_blk: Vec<u16>,
}

fn sess(seed: u64, ctx_len: usize, win_start: usize, cache_base: usize) -> Sess {
    let mut r = Rng(seed | 1);
    let cap = ctx_len - cache_base + 16;
    let mut fill =|n: usize| -> Vec<u16> { (0..n).map(|_| f32_to_bf16(r.unit())).collect() };
    let k_ctx = fill(NKV * cap * HD);
    let v_ctx = fill(NKV * cap * HD);
    let q = fill(NH * T * HD);
    let k_blk = fill(NKV * T * HD);
    let v_blk = fill(NKV * T * HD);
    Sess { ctx_len, win_start, cache_base, cap, k_ctx, v_ctx, q, k_blk, v_blk }
}

/// One call of the solo entry over `ss` (n = ss.len(); n == 1 takes the host
/// scalars, n >= 2 the device session table). Returns per-session [NH][T][HD]
/// outputs, for `reps` launches on the same inputs.
fn run(gpu: &GpuDevice, ss: &[&Sess], ns: i32, tpc: i32, reps: usize) -> Vec<Vec<Vec<f32>>> {
    let n = ss.len();
    let nt = n * T;
    let mut q = vec![0u16; NH * nt * HD];
    let mut kb = vec![0u16; NKV * nt * HD];
    let mut vb = vec![0u16; NKV * nt * HD];
    for (si, s) in ss.iter().enumerate() {
        for h in 0..NH {
            let d = (h * nt + si * T) * HD;
            q[d..d + T * HD].copy_from_slice(&s.q[h * T * HD..(h + 1) * T * HD]);
        }
        for h in 0..NKV {
            let d = (h * nt + si * T) * HD;
            kb[d..d + T * HD].copy_from_slice(&s.k_blk[h * T * HD..(h + 1) * T * HD]);
            vb[d..d + T * HD].copy_from_slice(&s.v_blk[h * T * HD..(h + 1) * T * HD]);
        }
    }
    let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
    let d_kb = gpu.alloc::<u16>(kb.len()).expect("alloc k_blk");
    let d_vb = gpu.alloc::<u16>(vb.len()).expect("alloc v_blk");
    d_q.copy_from_host(&q).expect("h2d q");
    d_kb.copy_from_host(&kb).expect("h2d k_blk");
    d_vb.copy_from_host(&vb).expect("h2d v_blk");
    let mut caches = Vec::with_capacity(n);
    let mut params: Vec<i32> = Vec::with_capacity(4 * n);
    for s in ss {
        let d_k = gpu.alloc::<u16>(s.k_ctx.len()).expect("alloc k cache");
        let d_v = gpu.alloc::<u16>(s.v_ctx.len()).expect("alloc v cache");
        d_k.copy_from_host(&s.k_ctx).expect("h2d k cache");
        d_v.copy_from_host(&s.v_ctx).expect("h2d v cache");
        params.extend([s.ctx_len as i32, s.win_start as i32, s.cache_base as i32, (s.cap * HD) as i32]);
        caches.push((d_k, d_v));
    }
    let kp: Vec<u64> = caches.iter().map(|c| c.0.as_ptr() as u64).collect();
    let vp: Vec<u64> = caches.iter().map(|c| c.1.as_ptr() as u64).collect();
    let d_kp = gpu.alloc::<u64>(n).expect("alloc k ptrs");
    let d_vp = gpu.alloc::<u64>(n).expect("alloc v ptrs");
    let d_par = gpu.alloc::<i32>(4 * n).expect("alloc params");
    d_kp.copy_from_host(&kp).expect("h2d k ptrs");
    d_vp.copy_from_host(&vp).expect("h2d v ptrs");
    d_par.copy_from_host(&params).expect("h2d params");
    let (c1, w1, b1, st1, par) = if n == 1 {
        (params[0], params[1], params[2], params[3], std::ptr::null())
    } else {
        (0, 0, 0, 0, d_par.as_ptr())
    };
    let d_out = gpu.alloc::<f32>(NH * nt * HD).expect("alloc out");
    let poison = vec![f32::NAN; NH * nt * HD];
    let mut all = Vec::with_capacity(reps);
    for _ in 0..reps {
        d_out.copy_from_host(&poison).expect("h2d out poison");
        let rc = unsafe {
            attention::laiath_esimd_df2_draft_attn_splitkv(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_kb.as_ptr(), d_vb.as_ptr(),
                n as i32, T as i32, NH as i32, NKV as i32, HD as i32, 1.0f32 / (HD as f32).sqrt(),
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                par, c1, w1, b1, st1, ns, tpc,
            )
        };
        assert_eq!(rc, 0, "df2_draft_attn_splitkv n={n} nsplit={ns} tpc={tpc} rc={rc}");
        gpu.sync();
        let mut h = vec![0f32; NH * nt * HD];
        d_out.copy_to_host(&mut h).expect("d2h out");
        all.push(
            (0..n)
                .map(|si| {
                    let mut o = vec![0f32; NH * T * HD];
                    for hh in 0..NH {
                        let src = (hh * nt + si * T) * HD;
                        o[hh * T * HD..(hh + 1) * T * HD].copy_from_slice(&h[src..src + T * HD]);
                    }
                    o
                })
                .collect(),
        );
    }
    drop(caches);
    all
}

fn bitdiff(a: &[f32], b: &[f32]) -> (usize, Option<usize>) {
    let n = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    (n, a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()))
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn df2b_draft_attn_bitident() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let tight = |ctx: usize| ctx.saturating_sub(WIN - 1);
    // (ctx_len, win_start, cache_base)
    let cases: [(usize, usize, usize); 6] = [
        (0, 0, 0),
        (37, 0, 0),
        (2055, tight(2055), 3),
        (2100, tight(2100), 50),
        (2100, 0, 0),
        (4000, tight(4000), 1900),
    ];
    let ss: Vec<Sess> = cases
        .iter()
        .enumerate()
        .map(|(i, &(c, w, b))| sess(0xD1F2_B0A7_7E57_0001 ^ (i as u64 * 1_000_003), c, w, b))
        .collect();
    // Production split first, then the other shipped / boundary splits.
    let cfgs: [(i32, i32); 5] = [(2, 4), (1, 1), (1, 4), (4, 4), (1, 128)];
    // Batches over session indices: N = 1..=4, rotations, ctx past the window,
    // and one duplicated session.
    let batches: Vec<Vec<usize>> = vec![
        vec![5],
        vec![3, 5],
        vec![5, 1],
        vec![0, 4, 5],
        vec![1, 3, 4, 5],
        vec![5, 2, 0, 3],
        vec![4, 5, 1, 2],
        vec![5, 5, 3, 1],
    ];
    let mut all_pass = true;
    let mut cells = 0usize;
    for &(ns, tpc) in &cfgs {
        let solo: Vec<Vec<f32>> = ss.iter().map(|s| run(&gpu, &[s], ns, tpc, 1).remove(0).remove(0)).collect();
        for (i, o) in solo.iter().enumerate() {
            assert!(o.iter().all(|x| x.is_finite()), "solo case {i} {ns}/{tpc}: non-finite output");
        }
        for b in &batches {
            let refs: Vec<&Sess> = b.iter().map(|&i| &ss[i]).collect();
            let got = run(&gpu, &refs, ns, tpc, 2);
            for (pos, &si) in b.iter().enumerate() {
                cells += 1;
                let (nd, first) = bitdiff(&got[0][pos], &solo[si]);
                let (nr, _) = bitdiff(&got[0][pos], &got[1][pos]);
                let pass = nd == 0 && nr == 0;
                println!(
                    "DF2B-DRAFT-ATTN nsplit={ns} tpc={tpc} n={} batch={b:?} pos={pos} sess={si} \
                     ctx={} win_start={} cache_base={}: {} bitdiff_vs_solo={nd}/{} repeat_diff={nr}{}",
                    b.len(), ss[si].ctx_len, ss[si].win_start, ss[si].cache_base,
                    if pass { "PASS" } else { "FAIL" }, solo[si].len(),
                    match first {
                        Some(j) => format!(" first@{j} batched={:e} solo={:e}", got[0][pos][j], solo[si][j]),
                        None => String::new(),
                    },
                );
                all_pass &= pass;
            }
        }
    }
    assert!(cells >= 5 * 22, "matrix not fully crossed: {cells} cells");
    assert!(all_pass, "df2b_draft_attn_bitident: an N-session output differs from its solo call");
    println!("*** PASS df2b_draft_attn_bitident ({cells} session cells, N 1..=4) ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
