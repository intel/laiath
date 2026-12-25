// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-DR1 ULT: `laiath_scatter_rows_bf16` (moe_group_gemm_helpers.cpp), the bf16 indexed row
//! scatter used by DSpark radix publish (plan-radix-dspark.md §4.3, §5).
//!
//!   - `scatter_rows_bf16_pool_roundtrip`: head-major ctx-cache rows scattered into a paged pool
//!     under block ids [5, 2, 7] (pool row `(b*page + r)*n_kv + h`), then gathered back with
//!     `laiath_gather_rows_bf16`: gather(scatter(x)) == x bit for bit; pool rows not named stay
//!     untouched. Runs the 16-B vector path (hd 128) and the per-element path (hd 40, and an
//!     odd-offset src that breaks 16-B alignment).
//!   - `scatter_rows_bf16_m0_noop_and_bounds`: M = 0 writes nothing; indices < 0 or >= dst_rows
//!     are skipped; bad arguments return -4.
//!   - `scatter_rows_bf16_r2r`: bit-exact across 8 runs on a non-zeroed dst.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test scatter_rows_bf16_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_q4_0 as dq;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const SENTINEL: u16 = 0xDEAD;

/// `GpuDevice` drop shuts the process-wide runtime down: tests of this file run one at a time.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn gpu(test: &str) -> GpuDevice {
    GpuDevice::init().unwrap_or_else(|e| panic!("{test}: GPU init failed (never skips): {e:?}"))
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}

fn download<T: Copy + Default>(buf: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut out = vec![T::default(); n];
    buf.copy_to_host(&mut out).expect("d2h");
    out
}

/// Distinct, non-trivial bf16 bit patterns (raw copy test: any u16 incl. NaN/Inf patterns).
fn pattern(n: usize, seed: u32) -> Vec<u16> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let v = (s >> 8) as u16;
            if v == SENTINEL { v ^ 1 } else { v }
        })
        .collect()
}

/// plan §4.3 / C-DR-IDX: pool row of (token t, head h).
fn pool_row_indices(block_refs: &[u32], page: usize, n_kv: usize, h: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|t| ((block_refs[t / page] as usize * page + t % page) * n_kv + h) as i32)
        .collect()
}

/// Scatter `len` rows of every head of a head-major ctx cache `[n_kv, cache_rows, hd]` (starting
/// `src_elem_off` elements into its device buffer) into a pool of `total_blocks*page*n_kv` rows,
/// gather them back into a second head-major cache, and check both directions bit for bit.
fn roundtrip_case(gpu: &GpuDevice, hd: usize, src_elem_off: usize) {
    let (page, n_kv, cache_rows, total_blocks) = (4usize, 2usize, 16usize, 8usize);
    let block_refs = [5u32, 2, 7];
    let len = 10usize; // last block partially filled
    let pool_rows = total_blocks * page * n_kv;
    let cache_elems = n_kv * cache_rows * hd;

    let cache = pattern(cache_elems, hd as u32 * 31 + src_elem_off as u32);
    let mut cache_dev_host = vec![0u16; src_elem_off + cache_elems];
    cache_dev_host[src_elem_off..].copy_from_slice(&cache);
    let d_cache = upload(gpu, &cache_dev_host);
    let d_pool = upload(gpu, &vec![SENTINEL; pool_rows * hd]);
    let d_back = upload(gpu, &vec![0u16; cache_elems]);

    let idx: Vec<Vec<i32>> = (0..n_kv).map(|h| pool_row_indices(&block_refs, page, n_kv, h, len)).collect();
    let d_idx: Vec<DeviceBuffer<i32>> = idx.iter().map(|v| upload(gpu, v)).collect();

    for h in 0..n_kv {
        let src = d_cache.as_ptr().wrapping_add(src_elem_off + h * cache_rows * hd);
        let rc = unsafe {
            dq::laiath_scatter_rows_bf16(src, d_idx[h].as_ptr(), d_pool.as_mut_ptr(), len as i32, hd as i32, pool_rows as i32)
        };
        assert_eq!(rc, 0, "scatter rc hd={hd} h={h}");
    }
    gpu.sync();

    // Pool: named rows equal the source rows; every other row still holds the sentinel.
    let pool = download(&d_pool, pool_rows * hd);
    let mut named = vec![false; pool_rows];
    for h in 0..n_kv {
        for t in 0..len {
            let pr = idx[h][t] as usize;
            named[pr] = true;
            let s = (h * cache_rows + t) * hd;
            assert_eq!(&pool[pr * hd..(pr + 1) * hd], &cache[s..s + hd], "pool row {pr} (t={t} h={h} hd={hd})");
        }
    }
    let mut untouched = 0usize;
    for (pr, &n) in named.iter().enumerate() {
        if !n {
            assert!(pool[pr * hd..(pr + 1) * hd].iter().all(|&v| v == SENTINEL), "pool row {pr} written but not named (hd={hd})");
            untouched += 1;
        }
    }
    assert_eq!(untouched, pool_rows - n_kv * len);

    // gather(scatter(x)) == x.
    for h in 0..n_kv {
        let dst = d_back.as_mut_ptr().wrapping_add(h * cache_rows * hd);
        let rc = unsafe { dq::laiath_gather_rows_bf16(d_pool.as_ptr(), d_idx[h].as_ptr(), dst, len as i32, hd as i32) };
        assert_eq!(rc, 0, "gather rc hd={hd} h={h}");
    }
    gpu.sync();
    let back = download(&d_back, cache_elems);
    for h in 0..n_kv {
        let s = h * cache_rows * hd;
        assert_eq!(&back[s..s + len * hd], &cache[s..s + len * hd], "roundtrip head {h} hd={hd}");
    }
    println!("SCATTER-ROUNDTRIP hd={hd} src_off={src_elem_off} rows={} untouched={untouched} PASS", n_kv * len);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn scatter_rows_bf16_pool_roundtrip() {
    let _s = serial();
    let gpu = gpu("scatter_rows_bf16_pool_roundtrip");
    roundtrip_case(&gpu, 128, 0); // vector path (draft hd)
    roundtrip_case(&gpu, 40, 0); // per-element path: ncols % 8 != 0
    roundtrip_case(&gpu, 128, 1); // per-element path: src 2-byte aligned only
    drop(gpu);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn scatter_rows_bf16_m0_noop_and_bounds() {
    let _s = serial();
    let gpu = gpu("scatter_rows_bf16_m0_noop_and_bounds");
    for &hd in &[128usize, 40] {
        let dst_rows = 6usize;
        let src = pattern(5 * hd, 7 + hd as u32);
        let d_src = upload(&gpu, &src);
        let d_dst = upload(&gpu, &vec![SENTINEL; dst_rows * hd]);

        // M = 0: no-op (also with null pointers, which a zero-length call may carry).
        let idx0 = [0i32];
        let d_i0 = upload(&gpu, &idx0);
        let rc = unsafe { dq::laiath_scatter_rows_bf16(d_src.as_ptr(), d_i0.as_ptr(), d_dst.as_mut_ptr(), 0, hd as i32, dst_rows as i32) };
        assert_eq!(rc, 0);
        let rc = unsafe { dq::laiath_scatter_rows_bf16(std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 0, hd as i32, dst_rows as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        assert!(download(&d_dst, dst_rows * hd).iter().all(|&v| v == SENTINEL), "M=0 wrote (hd={hd})");

        // Out-of-range indices are skipped; the in-range ones land.
        let idx = [4i32, -1, 6, 1, i32::MAX];
        let d_idx = upload(&gpu, &idx);
        let rc = unsafe { dq::laiath_scatter_rows_bf16(d_src.as_ptr(), d_idx.as_ptr(), d_dst.as_mut_ptr(), 5, hd as i32, dst_rows as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        let got = download(&d_dst, dst_rows * hd);
        for r in 0..dst_rows {
            let row = &got[r * hd..(r + 1) * hd];
            match r {
                4 => assert_eq!(row, &src[0..hd], "dst row 4 (hd={hd})"),
                1 => assert_eq!(row, &src[3 * hd..4 * hd], "dst row 1 (hd={hd})"),
                _ => assert!(row.iter().all(|&v| v == SENTINEL), "dst row {r} written (hd={hd})"),
            }
        }

        // Bad arguments.
        let bad = |m: i32, nc: i32, dr: i32| unsafe {
            dq::laiath_scatter_rows_bf16(d_src.as_ptr(), d_idx.as_ptr(), d_dst.as_mut_ptr(), m, nc, dr)
        };
        assert_eq!(bad(-1, hd as i32, dst_rows as i32), -4);
        assert_eq!(bad(5, 0, dst_rows as i32), -4);
        assert_eq!(bad(5, hd as i32, -1), -4);
        let rc = unsafe { dq::laiath_scatter_rows_bf16(std::ptr::null(), d_idx.as_ptr(), d_dst.as_mut_ptr(), 5, hd as i32, dst_rows as i32) };
        assert_eq!(rc, -4);
        println!("SCATTER-BOUNDS hd={hd} PASS");
    }
    drop(gpu);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn scatter_rows_bf16_r2r() {
    let _s = serial();
    let gpu = gpu("scatter_rows_bf16_r2r");
    // Production-like draft pool slice: 64-token pages, 2 kv heads, head 1, 2048 rows.
    for &hd in &[128usize, 40] {
        let (page, n_kv, len) = (64usize, 2usize, 2048usize);
        let n_blocks = len / page;
        let total_blocks = n_blocks * 2 + 3;
        let pool_rows = total_blocks * page * n_kv;
        // Scrambled block ids, distinct.
        let block_refs: Vec<u32> = (0..n_blocks as u32).map(|b| (b * 7 + 3) % total_blocks as u32).collect();
        let idx = pool_row_indices(&block_refs, page, n_kv, 1, len);
        let src = pattern(len * hd, 99 + hd as u32);
        let d_src = upload(&gpu, &src);
        let d_idx = upload(&gpu, &idx);
        // dst allocated once and NOT zeroed (residue preservation).
        let d_dst = gpu.alloc::<u16>(pool_rows * hd).expect("alloc dst");
        r2r_util::assert_r2r_bitexact(8, || {
            let rc = unsafe { dq::laiath_scatter_rows_bf16(d_src.as_ptr(), d_idx.as_ptr(), d_dst.as_mut_ptr(), len as i32, hd as i32, pool_rows as i32) };
            assert_eq!(rc, 0);
            gpu.sync();
            let got = download(&d_dst, pool_rows * hd);
            // Only the named rows are defined (dst was never initialised): compare those.
            let mut out = Vec::with_capacity(len * hd * 2);
            for &pr in &idx {
                for &v in &got[pr as usize * hd..(pr as usize + 1) * hd] {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        });
        // And the defined rows equal the source.
        let got = download(&d_dst, pool_rows * hd);
        for (t, &pr) in idx.iter().enumerate() {
            assert_eq!(&got[pr as usize * hd..(pr as usize + 1) * hd], &src[t * hd..(t + 1) * hd], "row {t} hd={hd}");
        }
        println!("SCATTER-R2R hd={hd} rows={len} runs=8 PASS");
    }
    drop(gpu);
}
