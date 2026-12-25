// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-S1q3 U1: the DFlash2 target-layer capture of the qwen4moe forward (C-CAP). Rows written by a snapshot-free
//! verify of 8 rows equal the rows a prefill of the same 20 tokens writes (<= 1 bf16 ulp), and column block k holds
//! layer list[k], for each `LAIATH_DFLASH2_CAPTURE` value (hcin, mean, s0).
//!
//! Run:
//!   LAIATH_TEST_GGUF=<qwen4moe gguf> cargo test -p laiath-core --features sycl --release \
//!     --test df2_q4m_capture_verify_test -- --ignored --exact --nocapture --test-threads=1 df2_q4m_capture_rows_layout

#![cfg(feature = "sycl")]

use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::GpuSessionCache;
use laiath_core::model::forward::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu_bf16};
use laiath_core::model::forward::qwen4moe_prefill::prefill_qwen4moe;
use laiath_core::model::forward::qwen4moe_verify::verify_qwen4moe;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
const N_PREFILL: usize = 12;
const N_VERIFY: usize = 8;
const N_TOTAL: usize = N_PREFILL + N_VERIFY;
const MAX_CTX: usize = 256;

static GPU_LOCK: Mutex<()> = Mutex::new(());

struct Rig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa_backing: Arc<SharedKvBacking>,
}

fn build_rig(weights: &ModelWeights, gpu: &GpuDevice, max_sessions: usize) -> Rig {
    let n_fa_layers =
        weights.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
    let page_size = 64usize;
    let kv_stride = weights.n_kv_heads * weights.head_dim;
    let blocks_per_session = MAX_CTX.div_ceil(page_size);
    let total_blocks = max_sessions * blocks_per_session + 8;
    let shared_fa = Arc::new(SharedBlockPool::new(0, n_fa_layers, total_blocks, page_size, kv_stride));
    let radix = Arc::new(RadixTree::new());
    let backend = KvCacheBackend::new(shared_fa, None, radix);
    let pool = BlockPool::with_blocks((max_sessions * blocks_per_session + 8).max(64), MAX_CTX, 16);
    let coord = KVCacheCoordinator::new(pool, weights.layer_types.clone()).with_backend(backend);
    let coord = Arc::new(Mutex::new(coord));
    let fa_backing = {
        let g = coord.lock().expect("coord poisoned");
        let b = g.backend().expect("backend");
        let d = &b.shared_fa_pool;
        let a = SharedKvBacking::alloc(gpu, d.num_layers(), d.total_blocks_per_layer(), d.page_size(), d.kv_stride())
            .expect("alloc fa_backing");
        Arc::new(a.with_qwen4moe_idx(gpu).expect("with_qwen4moe_idx"))
    };
    Rig { coord, fa_backing }
}

fn new_session(w: &ModelWeights, gpu: &GpuDevice, rig: &Rig) -> (Session, GpuSessionCache) {
    let session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, MAX_CTX, w.config.gdn_geometry());
    let gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &session, w, gpu, backend, None, Some(rig.fa_backing.clone()), None, None, None, rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    (session, gc)
}

fn tokens(tok: &Tokenizer) -> Vec<u32> {
    let mut t = String::from("Read the log below and answer with one short sentence about its first entry.\n");
    for i in 0..40 {
        t.push_str(&format!("Entry {i}: the barge number {} travelled from Aldburg to Brissa carrying {} crates.\n", i * 13 + 7, i + 2));
    }
    let ids = tok.apply_chat_template(&[ChatMessage::user(&t)], true, Some(false));
    assert!(ids.len() >= N_TOTAL, "prompt shorter than {N_TOTAL} tokens");
    ids[..N_TOTAL].to_vec()
}

fn zeroed(gpu: &GpuDevice, n: usize) -> DeviceBuffer<u16> {
    let b = gpu.alloc::<u16>(n).expect("alloc capture buffer");
    b.copy_from_host(&vec![0u16; n]).expect("zero capture buffer");
    b
}

fn read(b: &DeviceBuffer<u16>, n: usize) -> Vec<u16> {
    unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    let mut h = vec![0u16; n];
    b.copy_to_host(&mut h).expect("read capture buffer");
    h
}

/// Prefill `ids` with the capture of `layers` into `buf` (row 0 = position 0).
fn prefill_capture(w: &ModelWeights, gpu: &GpuDevice, ids: &[u32], layers: &[usize], buf: &DeviceBuffer<u16>) {
    let rig = build_rig(w, gpu, 1);
    let (mut s, mut gc) = new_session(w, gpu, &rig);
    gc.allocate_paged_blocks(&rig.coord, ids.len()).expect("allocate blocks");
    set_extract_layers_gpu_bf16(layers, buf.as_mut_ptr(), 0);
    let r = prefill_qwen4moe(w, ids, &mut s, gpu, Some(&mut gc), 0);
    clear_extract_layers();
    r.expect("prefill_qwen4moe");
}

/// bf16 bit distance in ulps (sign-magnitude ordered); a sign flip counts through zero.
fn ulp_diff(a: u16, b: u16) -> u32 {
    let key = |x: u16| -> i32 { if x & 0x8000 != 0 { -((x & 0x7fff) as i32) } else { (x & 0x7fff) as i32 } };
    (key(a) - key(b)).unsigned_abs()
}

fn max_ulp(a: &[u16], b: &[u16]) -> u32 {
    a.iter().zip(b).map(|(&x, &y)| ulp_diff(x, y)).max().unwrap_or(0)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn df2_q4m_capture_rows_layout() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let h = w.hidden_size;
    let ids = tokens(&tokenizer);
    let ne = LAYERS.len();
    let row_w = ne * h;

    for value in ["hcin", "mean", "s0"] {
        unsafe { std::env::set_var("LAIATH_DFLASH2_CAPTURE", value) };

        // A: one prefill of all 20 tokens (the reference rows).
        let a_buf = zeroed(&gpu, MAX_CTX * row_w);
        prefill_capture(&w, &gpu, &ids, &LAYERS, &a_buf);
        let a = read(&a_buf, MAX_CTX * row_w);
        assert!(a[..N_TOTAL * row_w].iter().any(|&x| x != 0), "{value}: prefill wrote no capture rows");

        // V: prefill 12 tokens, then verify the next 8 rows with the capture installed at row 12.
        let v_buf = zeroed(&gpu, MAX_CTX * row_w);
        let rig = build_rig(&w, &gpu, 1);
        let (mut s, mut gc) = new_session(&w, &gpu, &rig);
        gc.allocate_paged_blocks(&rig.coord, N_PREFILL).expect("allocate blocks");
        set_extract_layers_gpu_bf16(&LAYERS, v_buf.as_mut_ptr(), 0);
        let r = prefill_qwen4moe(&w, &ids[..N_PREFILL], &mut s, &gpu, Some(&mut gc), 0);
        clear_extract_layers();
        r.expect("prefill_qwen4moe (12)");
        gc.ensure_paged_block_capacity(&rig.coord, s.pos + N_VERIFY - 1).expect("ensure blocks (verify)");
        set_extract_layers_gpu_bf16(&LAYERS, v_buf.as_mut_ptr(), N_PREFILL);
        let r = verify_qwen4moe(&w, &ids[N_PREFILL..], &mut s, &gpu, &mut gc, false, false);
        clear_extract_layers();
        r.expect("verify_qwen4moe (8)");
        let v = read(&v_buf, MAX_CTX * row_w);

        // Rows written by verify equal the prefill rows (<= 1 bf16 ulp).
        let (lo, hi) = (N_PREFILL * row_w, N_TOTAL * row_w);
        assert!(v[lo..hi].iter().any(|&x| x != 0), "{value}: verify wrote no capture rows");
        let d_verify = max_ulp(&v[lo..hi], &a[lo..hi]);
        let d_prefill = max_ulp(&v[..lo], &a[..lo]);
        eprintln!("[df2-cap] {value}: max ulp diff verify rows {d_verify}, prefill rows {d_prefill}");
        assert!(d_verify <= 1, "{value}: verify rows differ from prefill rows by {d_verify} ulp");
        assert!(d_prefill <= 1, "{value}: chunked prefill rows differ from the reference by {d_prefill} ulp");

        // Column block k holds layer LAYERS[k]: a one-layer capture equals block k of the 5-layer capture.
        for (k, &layer) in LAYERS.iter().enumerate() {
            let one = zeroed(&gpu, MAX_CTX * h);
            prefill_capture(&w, &gpu, &ids, &[layer], &one);
            let o = read(&one, MAX_CTX * h);
            for row in 0..N_TOTAL {
                let got = &a[row * row_w + k * h..row * row_w + (k + 1) * h];
                let want = &o[row * h..(row + 1) * h];
                let d = max_ulp(got, want);
                assert!(d <= 1, "{value}: column block {k} row {row} != one-layer capture of layer {layer} ({d} ulp)");
            }
        }
        // The blocks differ from each other (a layout slip that copied one layer five times would not).
        let b0 = &a[..h];
        let b1 = &a[h..2 * h];
        assert!(max_ulp(b0, b1) > 1, "{value}: column blocks 0 and 1 are identical");
        eprintln!("[df2-cap] {value}: PASS");
    }
    unsafe { std::env::remove_var("LAIATH_DFLASH2_CAPTURE") };
}
