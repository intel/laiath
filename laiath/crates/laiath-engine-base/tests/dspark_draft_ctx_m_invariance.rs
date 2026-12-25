// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-DR3 U2 (RD5, RD7): the DSpark radix draft seed. Draft ctx rows `[0, snap_pos)` gathered
//! from the draft sub-pool plus an absolute-aligned warm ingest of `[snap_pos, start)` must be
//! bit-identical to a cold absolute-aligned ingest of `[0, start)` (plan-radix-dspark.md §3.4-3.5).
//!
//! Needs a DSpark draft GGUF: `DSPARK_DRAFT_GGUF=<path>` (and `DSPARK_TARGET_VOCAB=<n>` when the
//! GGUF has no mask-token KV). Ignored by default (GPU).
//!
//!   cargo test -p laiath-engine-base --release --features sycl --test dspark_draft_ctx_m_invariance \
//!     -- --ignored --nocapture --exact draft_seed_gather_eq_cold

#![cfg(feature = "sycl")]

use laiath_cache::cache::Session;
use laiath_engine_base::model::drafts::dflash::{dflash_forward, DFlashCtxCache, DFlashRoundScratch};
use laiath_engine_base::model::forward::int4::{
    fast_batched_verify_qwen, prefill_with_cache_qwen, GpuSessionCache,
};
use laiath_engine_base::model::forward::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu};
use laiath_engine_base::model::gdn_pertok_pool::GdnPertokPool;
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_engine_base::spec_decode::dspark::alloc_thc_gpu;
use laiath_engine_base::model::drafts::draft_rows::draft_row_indices;
use laiath_engine_base::model::shared_kv_backing::SharedKvBacking;
use laiath_engine_base::model::weights_dflash::DFlashWeights;
use laiath_kernels::gpu::GpuDevice;

fn xorshift_f32_seq(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32 * 0.1
        })
        .collect()
}

fn d2h_u16(src: *const u16, n: usize) -> Vec<u16> {
    let mut out = vec![0u16; n];
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(out.as_mut_ptr() as *mut u8, src as *const u8, (n * 2) as i64)
    };
    assert_eq!(rc, 0, "d2h rc={rc}");
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="minicpm5", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU + DSpark draft GGUF (DSPARK_DRAFT_GGUF)"]
fn draft_seed_gather_eq_cold() {
    const CHUNK: usize = 2048;
    const SNAP: usize = 4096;
    const START: usize = SNAP + 300;
    const PAGE: usize = 64;
    let q_len = 4usize;
    let max_ctx = START + 64;

    let path = std::env::var("DSPARK_DRAFT_GGUF").expect("set DSPARK_DRAFT_GGUF");
    let vocab: usize = std::env::var("DSPARK_TARGET_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(130560);
    let gpu = GpuDevice::init().expect("GPU init");
    let draft = DFlashWeights::load(&path, vocab, &gpu).expect("load draft");
    let (hidden, n_extract) = (draft.hidden_size, draft.target_layer_ids.len());
    let (n_kv, hd, n_layers) = (draft.config.n_kv_heads, draft.config.head_dim, draft.config.n_hidden_layers);

    let thc_host = xorshift_f32_seq(0xD5FA_A55E, max_ctx * n_extract * hidden);
    let thc = gpu.alloc::<f32>(thc_host.len()).unwrap();
    thc.copy_from_host(&thc_host).unwrap();
    let noise_host = xorshift_f32_seq(0xC0FF_EE00, q_len * hidden);
    let noise = gpu.alloc::<f32>(noise_host.len()).unwrap();
    noise.copy_from_host(&noise_host).unwrap();

    // ---- cold: absolute-aligned ingest of [0, START) ----
    let (mut ctx_c, mut round_c) =
        DFlashRoundScratch::alloc_f32_thc_chunked(&draft, q_len, max_ctx, CHUNK, &gpu).expect("cold scratch");
    ctx_c.set_aligned_slabs(true);
    dflash_forward(&draft, &noise, &thc, q_len, START, true, false, &mut ctx_c, &mut round_c, &gpu).expect("cold fwd");
    assert_eq!(ctx_c.last_ingest_from(), 0);
    let stride = ctx_c.kv_head_stride();

    // ---- publish rows [0, SNAP) into a draft pool through a shuffled block table ----
    let n_blocks = SNAP / PAGE;
    let total_blocks = n_blocks + 8;
    let pool = SharedKvBacking::alloc(&gpu, n_layers, total_blocks, PAGE, n_kv * hd).expect("pool");
    let block_refs: Vec<u32> = (0..n_blocks as u32).map(|i| (i * 7 + 3) % total_blocks as u32).collect();
    {
        let mut seen = block_refs.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), n_blocks, "block table must be distinct");
    }
    let dst_rows = (total_blocks * PAGE * n_kv) as i32;
    for h in 0..n_kv {
        let idx_host = draft_row_indices(&block_refs, PAGE, n_kv, h, SNAP);
        let idx = gpu.alloc::<i32>(SNAP).unwrap();
        idx.copy_from_host(&idx_host).unwrap();
        for l in 0..n_layers {
            for (src, dst) in [(ctx_c.k_ctx_ptr(l), pool.k_mut_ptr(l)), (ctx_c.v_ctx_ptr(l), pool.v_mut_ptr(l))] {
                let rc = unsafe {
                    laiath_kernels::dequant_q4_0::laiath_scatter_rows_bf16(
                        src.add(h * stride) as *const u16, idx.as_ptr(), dst, SNAP as i32, hd as i32, dst_rows,
                    )
                };
                assert_eq!(rc, 0, "scatter rc={rc}");
            }
        }
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    }

    // ---- warm: seed [0, SNAP) from the pool, ingest only [SNAP, START) ----
    let (mut ctx_w, mut round_w) =
        DFlashRoundScratch::alloc_f32_thc_chunked(&draft, q_len, max_ctx, CHUNK, &gpu).expect("warm scratch");
    ctx_w.set_aligned_slabs(true);
    ctx_w
        .seed_from_pool(
            &|l| pool.k_ptr(l), &|l| pool.v_ptr(l), &block_refs, PAGE, n_kv, hd, SNAP,
            thc.as_ptr() as *const u8, &gpu,
        )
        .expect("seed");
    dflash_forward(&draft, &noise, &thc, q_len, START, true, false, &mut ctx_w, &mut round_w, &gpu).expect("warm fwd");
    assert_eq!(ctx_w.last_ingest_from(), SNAP, "warm run must trust exactly the seeded rows");
    assert_eq!(ctx_w.valid_ctx_len(), START);

    // ---- rows [0, START) bit-identical for every layer, K/V, head ----
    for l in 0..n_layers {
        for (name, a, b) in [
            ("K", ctx_c.k_ctx_ptr(l), ctx_w.k_ctx_ptr(l)),
            ("V", ctx_c.v_ctx_ptr(l), ctx_w.v_ctx_ptr(l)),
        ] {
            for h in 0..n_kv {
                let ra = d2h_u16(unsafe { a.add(h * stride) } as *const u16, START * hd);
                let rb = d2h_u16(unsafe { b.add(h * stride) } as *const u16, START * hd);
                if let Some(i) = ra.iter().zip(&rb).position(|(x, y)| x != y) {
                    panic!("layer {l} {name} head {h}: first diff at row {} col {}", i / hd, i % hd);
                }
            }
        }
    }
    eprintln!("[draft_seed_gather_eq_cold] rows [0,{START}) bit-identical (snap {SNAP}, chunk {CHUNK})");
}

/// WP-DR4 U1 (C-DR-IDX, KD-DR1): publish scatter round trip. Ctx rows scattered into a draft
/// pool through the block table [5, 2, 7] gather back bit-equal with the same `draft_row_indices`;
/// rows outside the table keep their sentinel; M = 0 is a no-op; `dst_rows` equals the pool rows.
/// Needs a GPU only (synthetic rows, no GGUF).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU"]
fn draft_publish_scatter_roundtrip() {
    const PAGE: usize = 64;
    const N_KV: usize = 2;
    const HD: usize = 64;
    const TOTAL_BLOCKS: usize = 8;
    const SENTINEL: u16 = 0xABCD;
    let block_refs: Vec<u32> = vec![5, 2, 7];
    let len = block_refs.len() * PAGE;
    let head_stride_rows = 256usize; // ctx cache rows per head (>= len)

    let gpu = GpuDevice::init().expect("GPU init");
    let pool = SharedKvBacking::alloc(&gpu, 1, TOTAL_BLOCKS, PAGE, N_KV * HD).expect("pool");
    let dst_rows = TOTAL_BLOCKS * PAGE * N_KV;
    assert_eq!(dst_rows * HD, pool.total_blocks * pool.page_size * pool.kv_stride, "dst_rows == pool rows");
    let pool_words = dst_rows * HD;
    pool.k[0].copy_from_host(&vec![SENTINEL; pool_words]).unwrap();

    // Synthetic ctx rows [N_KV][head_stride_rows][HD], distinct per (head, row, col).
    let mut ctx_host = vec![0u16; N_KV * head_stride_rows * HD];
    for (i, w) in ctx_host.iter_mut().enumerate() {
        *w = (i as u32).wrapping_mul(2654435761).rotate_left(7) as u16;
    }
    let ctx = gpu.alloc::<u16>(ctx_host.len()).unwrap();
    ctx.copy_from_host(&ctx_host).unwrap();

    // M = 0 first: a no-op, the pool stays all-sentinel.
    {
        let idx = gpu.alloc::<i32>(1).unwrap();
        idx.copy_from_host(&[0i32]).unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_scatter_rows_bf16(
                ctx.as_ptr() as *const u16, idx.as_ptr(), pool.k_mut_ptr(0), 0, HD as i32, dst_rows as i32,
            )
        };
        assert_eq!(rc, 0, "M=0 scatter rc={rc}");
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let all = d2h_u16(pool.k_ptr(0), pool_words);
        assert!(all.iter().all(|&w| w == SENTINEL), "M=0 must not write");
    }

    let mut expect = vec![SENTINEL; pool_words];
    for h in 0..N_KV {
        let idx_host = draft_row_indices(&block_refs, PAGE, N_KV, h, len);
        assert!(idx_host.iter().all(|&i| i >= 0 && (i as usize) < dst_rows), "host bound");
        let idx = gpu.alloc::<i32>(len).unwrap();
        idx.copy_from_host(&idx_host).unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_scatter_rows_bf16(
                (ctx.as_ptr() as *const u16).add(h * head_stride_rows * HD), idx.as_ptr(), pool.k_mut_ptr(0),
                len as i32, HD as i32, dst_rows as i32,
            )
        };
        assert_eq!(rc, 0, "scatter rc={rc}");
        for (m, &row) in idx_host.iter().enumerate() {
            let s = (h * head_stride_rows + m) * HD;
            expect[row as usize * HD..(row as usize + 1) * HD].copy_from_slice(&ctx_host[s..s + HD]);
        }
    }
    unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    let got = d2h_u16(pool.k_ptr(0), pool_words);
    assert!(got == expect, "pool rows differ from the host mirror (incl. untouched sentinel rows)");

    // Gather back through the same indices: bit-equal to the ctx rows.
    for h in 0..N_KV {
        let idx_host = draft_row_indices(&block_refs, PAGE, N_KV, h, len);
        let idx = gpu.alloc::<i32>(len).unwrap();
        idx.copy_from_host(&idx_host).unwrap();
        let back = gpu.alloc::<u16>(len * HD).unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_gather_rows_bf16(
                pool.k_ptr(0), idx.as_ptr(), back.as_mut_ptr(), len as i32, HD as i32,
            )
        };
        assert_eq!(rc, 0, "gather rc={rc}");
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let b = d2h_u16(back.as_ptr() as *const u16, len * HD);
        let s = h * head_stride_rows * HD;
        assert!(b == ctx_host[s..s + len * HD], "head {h}: gathered rows differ from the ctx rows");
    }

    // Out-of-range index: the kernel skips the row (dst unchanged) and the host assert would
    // have refused the launch; here only the skip is observed.
    let idx = gpu.alloc::<i32>(1).unwrap();
    idx.copy_from_host(&[dst_rows as i32]).unwrap();
    let rc = unsafe {
        laiath_kernels::dequant_q4_0::laiath_scatter_rows_bf16(
            ctx.as_ptr() as *const u16, idx.as_ptr(), pool.k_mut_ptr(0), 1, HD as i32, dst_rows as i32,
        )
    };
    assert_eq!(rc, 0);
    unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    assert!(d2h_u16(pool.k_ptr(0), pool_words) == expect, "out-of-range row must be skipped");
    eprintln!("[draft_publish_scatter_roundtrip] ok (blocks {block_refs:?}, dst_rows {dst_rows})");
}

// ---------------------------------------------------------------------------
// WP-DR0 (VR1): draft ctx row bit identity at production chunk sizes (RD7, RT-25, Q2).
//
//   LAIATH_TEST_MC5_DSPARK_GGUF (or DSPARK_DRAFT_GGUF) = DSpark draft GGUF  (legs A1, A2)
//   LAIATH_TEST_MC5_GGUF = MiniCPM5 target GGUF, plus the draft GGUF         (leg B)
//
//   cargo test -p laiath-engine-base --release --features sycl --test dspark_draft_ctx_m_invariance \
//     -- --ignored --nocapture --exact draft_ctx_rows_m_invariant thc_verify_row_eq_prefill_row
// ---------------------------------------------------------------------------

/// Same threshold as `dflash.rs` `PROJ_ONEDNN_M_THRESHOLD` (the switch-off tail rebalance trigger).
const REBALANCE_TAIL_MAX: usize = 64;

fn draft_path_env() -> Option<String> {
    std::env::var("LAIATH_TEST_MC5_DSPARK_GGUF").ok().or_else(|| std::env::var("DSPARK_DRAFT_GGUF").ok())
}

type CtxDiff = Option<(usize, &'static str, usize, usize)>;

/// First differing (layer, kv, head, row) of ctx rows `[0, rows)` between two ctx caches.
fn first_ctx_diff(a: &DFlashCtxCache, b: &DFlashCtxCache, n_layers: usize, n_kv: usize, hd: usize, rows: usize) -> CtxDiff {
    let stride = a.kv_head_stride();
    for l in 0..n_layers {
        for (name, pa, pb) in [("K", a.k_ctx_ptr(l), b.k_ctx_ptr(l)), ("V", a.v_ctx_ptr(l), b.v_ctx_ptr(l))] {
            for h in 0..n_kv {
                let ra = d2h_u16(unsafe { pa.add(h * stride) } as *const u16, rows * hd);
                let rb = d2h_u16(unsafe { pb.add(h * stride) } as *const u16, rows * hd);
                if let Some(i) = ra.iter().zip(&rb).position(|(x, y)| x != y) {
                    return Some((l, name, h, i / hd));
                }
            }
        }
    }
    None
}

fn fmt_diff(d: CtxDiff, m: usize) -> String {
    d.map(|(l, kv, h, r)| format!("{l},{kv},{h},{r},{m}")).unwrap_or_else(|| "-".into())
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="minicpm5", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU + DSpark draft GGUF (LAIATH_TEST_MC5_DSPARK_GGUF)"]
fn draft_ctx_rows_m_invariant() {
    let Some(path) = draft_path_env() else {
        panic!("set LAIATH_TEST_MC5_DSPARK_GGUF (or DSPARK_DRAFT_GGUF)");
    };
    let vocab: usize = std::env::var("DSPARK_TARGET_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(130560);
    let gpu = GpuDevice::init().expect("GPU init");
    let draft = DFlashWeights::load(&path, vocab, &gpu).expect("load draft");
    let (hidden, n_extract) = (draft.hidden_size, draft.target_layer_ids.len());
    let (n_kv, hd, n_layers) = (draft.config.n_kv_heads, draft.config.head_dim, draft.config.n_hidden_layers);
    let q_len = 4usize;

    let mut failures: Vec<String> = Vec::new();
    for rows in [4096usize + 300, 8192 + 17] {
        let max_ctx = rows + 64;
        let thc_host = xorshift_f32_seq(0xD5FA_A55E ^ rows as u64, max_ctx * n_extract * hidden);
        let thc = gpu.alloc::<f32>(thc_host.len()).unwrap();
        thc.copy_from_host(&thc_host).unwrap();
        let noise_host = xorshift_f32_seq(0xC0FF_EE00, q_len * hidden);
        let noise = gpu.alloc::<f32>(noise_host.len()).unwrap();
        noise.copy_from_host(&noise_host).unwrap();

        for chunk in [2048usize, 4096] {
            let snap = rows - rows % chunk;
            assert!(snap > 0 && snap % chunk == 0 && snap < rows);

            // switch-on aligned cold (reference of both legs)
            let (mut ctx_on, mut round_on) =
                DFlashRoundScratch::alloc_f32_thc_chunked(&draft, q_len, max_ctx, chunk, &gpu).expect("on scratch");
            ctx_on.set_aligned_slabs(true);
            dflash_forward(&draft, &noise, &thc, q_len, rows, true, false, &mut ctx_on, &mut round_on, &gpu)
                .expect("aligned cold fwd");
            assert_eq!(ctx_on.last_ingest_from(), 0);

            // ---- leg A1: aligned cold == seeded warm (seed_prefix_rows(snap) + forward from snap) ----
            let (mut ctx_w, mut round_w) =
                DFlashRoundScratch::alloc_f32_thc_chunked(&draft, q_len, max_ctx, chunk, &gpu).expect("warm scratch");
            ctx_w.set_aligned_slabs(true);
            dflash_forward(&draft, &noise, &thc, q_len, snap, true, false, &mut ctx_w, &mut round_w, &gpu)
                .expect("warm prefix fwd");
            ctx_w.seed_prefix_rows(snap, thc.as_ptr() as *const u8);
            dflash_forward(&draft, &noise, &thc, q_len, rows, true, false, &mut ctx_w, &mut round_w, &gpu)
                .expect("warm fwd");
            assert_eq!(ctx_w.last_ingest_from(), snap, "A1 warm run must trust exactly the seeded rows");
            let d1 = first_ctx_diff(&ctx_on, &ctx_w, n_layers, n_kv, hd, rows);
            eprintln!(
                "DR-MINV leg=A1 chunk={chunk} rows={rows} rebalance=- eq={} first_diff={}",
                d1.is_none() as u8,
                fmt_diff(d1, chunk),
            );
            eprintln!("DR-MINV A1 chunk={chunk} rows={rows} {}", if d1.is_none() { "PASS" } else { "FAIL" });
            if d1.is_some() {
                failures.push(format!("A1 chunk={chunk} rows={rows}: first_diff={}", fmt_diff(d1, chunk)));
            }
            drop((ctx_w, round_w));

            // ---- leg A2: switch-off cold (today's path) == switch-on aligned ----
            let n_slabs = rows.div_ceil(chunk);
            let last = rows - (n_slabs - 1) * chunk;
            let rebalance = n_slabs > 1 && last <= REBALANCE_TAIL_MAX;
            let (mut ctx_off, mut round_off) =
                DFlashRoundScratch::alloc_f32_thc_chunked(&draft, q_len, max_ctx, chunk, &gpu).expect("off scratch");
            dflash_forward(&draft, &noise, &thc, q_len, rows, true, false, &mut ctx_off, &mut round_off, &gpu)
                .expect("switch-off cold fwd");
            let d2 = first_ctx_diff(&ctx_off, &ctx_on, n_layers, n_kv, hd, rows);
            eprintln!(
                "DR-MINV leg=A2 chunk={chunk} rows={rows} rebalance={} eq={} first_diff={}",
                rebalance as u8,
                d2.is_none() as u8,
                fmt_diff(d2, chunk),
            );
            if rebalance {
                eprintln!("DR-MINV A2 chunk={chunk} rows={rows} INFO (rebalance fires by design)");
            } else {
                eprintln!("DR-MINV A2 chunk={chunk} rows={rows} {}", if d2.is_none() { "PASS" } else { "FAIL" });
                if d2.is_some() {
                    failures.push(format!("A2 chunk={chunk} rows={rows}: first_diff={}", fmt_diff(d2, chunk)));
                }
            }
        }
    }
    assert!(failures.is_empty(), "DR-MINV FAIL: {}", failures.join("; "));
}

const TAP_LAYERS: [usize; 5] = [1, 7, 13, 19, 25];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="minicpm5", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU + MiniCPM5 + DSpark GGUFs (LAIATH_TEST_MC5_GGUF, LAIATH_TEST_MC5_DSPARK_GGUF)"]
fn thc_verify_row_eq_prefill_row() {
    const M: usize = 8;
    const L: usize = 160;
    let (Some(target_path), Some(draft_path)) = (std::env::var("LAIATH_TEST_MC5_GGUF").ok(), draft_path_env()) else {
        eprintln!("SKIP: LAIATH_TEST_MC5_GGUF / LAIATH_TEST_MC5_DSPARK_GGUF not set");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&target_path).expect("open target");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let draft = DFlashWeights::load(&draft_path, weights.vocab_size, &gpu).expect("load draft");
    assert_eq!(draft.target_layer_ids, TAP_LAYERS.to_vec(), "draft target_layer_ids");
    let hidden = weights.hidden_size;
    let n_extract = TAP_LAYERS.len();
    let stride = n_extract * hidden;
    let thc_rows = L + 2;
    let prompt: Vec<u32> = (0..L).map(|i| ((i as u32 * 37 + 11) % 60000) + 100).collect();
    let layer_types = weights.layer_types.clone();
    let (n_kv, head_dim) = (weights.n_kv_heads, weights.head_dim);

    let fresh = |max_context: usize, n: usize| -> (Session, GpuSessionCache) {
        let sess = Session::new_paged(&layer_types, n_kv, head_dim, max_context, weights.config.gdn_geometry());
        let mut cache =
            GpuSessionCache::from_session_standalone(&sess, &weights, &gpu).expect("from_session_standalone");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, n).expect("alloc");
        }
        (sess, cache)
    };
    let read = |buf: &laiath_kernels::gpu::DeviceBuffer<f32>| -> Vec<f32> {
        let mut host = vec![0f32; thc_rows * stride];
        buf.copy_to_host(&mut host).expect("thc d2h");
        host
    };

    // reference: one prefill chunk over all L rows, taps at rows [0, L)
    let thc_p = alloc_thc_gpu(n_extract, hidden, thc_rows, &gpu).expect("alloc thc_p");
    {
        let (mut sess, mut cache) = fresh(L + M + 32, L);
        set_extract_layers_gpu(&TAP_LAYERS, thc_p.as_ptr() as *mut f32, 0);
        let mut emb: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
        let r = prefill_with_cache_qwen(&weights, &prompt, &mut sess, &gpu, Some(&mut cache), Vec::new(), &mut emb);
        clear_extract_layers();
        r.expect("full prefill");
    }
    let p_taps = read(&thc_p);

    // candidate: prefill [0, L-M) then ONE M-row verify of the last M prompt tokens, taps at [L-M, L)
    let n = L - M;
    let thc_v = alloc_thc_gpu(n_extract, hidden, thc_rows, &gpu).expect("alloc thc_v");
    {
        let (mut sess, mut cache) = fresh(L + M + 32, n);
        let mut emb: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
        prefill_with_cache_qwen(&weights, &prompt[..n], &mut sess, &gpu, Some(&mut cache), Vec::new(), &mut emb)
            .expect("short prefill");
        cache.ensure_paged_block_capacity_self(n + M).expect("ensure");
        let mut pool = GdnPertokPool::new(1);
        cache.skip_next_verify_bf16_state_resync = true;
        set_extract_layers_gpu(&TAP_LAYERS, thc_v.as_ptr() as *mut f32, n);
        let v = fast_batched_verify_qwen(
            &weights, &prompt[n..], &mut sess, &gpu, &mut cache, &mut pool, 0, 0, false, false,
        );
        clear_extract_layers();
        v.expect("verify");
    }
    let v_taps = read(&thc_v);

    let mut first: Option<(usize, usize)> = None; // (tap layer, row)
    'outer: for r in n..L {
        for (li, &layer) in TAP_LAYERS.iter().enumerate() {
            let b = r * stride + li * hidden;
            let (a, c) = (&v_taps[b..b + hidden], &p_taps[b..b + hidden]);
            if a.iter().zip(c).any(|(x, y)| x.to_bits() != y.to_bits()) {
                first = Some((layer, r));
                break 'outer;
            }
        }
    }
    let fd = first.map(|(l, r)| format!("{l},-,-,{r},{M}")).unwrap_or_else(|| "-".into());
    eprintln!("DR-MINV leg=B chunk={L} rows={M} rebalance=- eq={} first_diff={fd}", first.is_none() as u8);
    // Leg B is information only; Q2 answered no on MiniCPM5 (verify vs prefill-only routes), prompt-only publish (DA-DR5).
    eprintln!("DR-MINV B INFO eq={}", first.is_none() as u8);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
