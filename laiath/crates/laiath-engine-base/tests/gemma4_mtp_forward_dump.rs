// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Phase 4 dump test: Gemma 4 MTP forward driver, fed with the same
// synthetic inputs the HF reference dump used, with `LAIATH_GEMMA4_MTP_DUMP`
// set so each kernel stage emits a `.npy` to a fresh dump dir.
//
// Pairs with an HF-side reference dump script (`dump_gemma4_mtp_reference.py`,
// no longer in the repo; never committed under that path). After
// this test runs, the comparison script can do per-stage cosine of
//
//     .laiath/tmp/mtp_g4_ref/    (HF)
//   vs
//     .laiath/tmp/mtp_g4_laiath/ (LAIATH, this test)
//
// to localize the first divergent stage.
//
// K/V injection strategy (the "hardest part"): the SDP kernels read from a
// bf16 paged pool. We allocate per-arm `SharedKvBacking`s (1 layer each) and
// write the reference's [1, n_kv, seq_k, head_dim] f32 K/V into the pool,
// one position at a time, via the existing
// `laiath_kv_write_pos_bf16_paged` kernel — which converts f32 → bf16 with
// the same round-to-nearest-even the production write path uses. The block
// table is identity [0, 1, ...] so logical position p lands in block
// p/page_size, slot p%page_size — and seq_k=8 < page_size=64 means the
// whole 8-token window sits in block 0, slot 0..7.

#![cfg(feature = "sycl")]

use std::path::{Path, PathBuf};

fn mtp_gguf() -> String {
    laiath_test_meta::model_path_str("gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-MTP.gguf")
}
const REF_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/mtp_g4_ref");
const OUT_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/mtp_g4_laiath");

// ---------------------------------------------------------------------------
// Minimal .npy reader (matches `utils::load_npy_f32` semantics but is
// test-local so we don't have to make that helper pub).
// ---------------------------------------------------------------------------

fn read_npy_header(data: &[u8]) -> (usize, String) {
    assert_eq!(&data[..6], b"\x93NUMPY", "not a .npy file");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len])
        .unwrap()
        .to_string();
    (header_offset + header_len, header)
}

fn load_npy_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let (data_start, header) = read_npy_header(&data);
    assert!(
        header.contains("'<f4'") || header.contains("'float32'"),
        "{path:?} expected float32, got: {header}"
    );
    data[data_start..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn load_npy_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let (data_start, header) = read_npy_header(&data);
    assert!(
        header.contains("'<i8'") || header.contains("'int64'"),
        "{path:?} expected int64, got: {header}"
    );
    data[data_start..]
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect()
}

fn maybe_skip() -> Option<String> {
    if !Path::new(&mtp_gguf()).exists() {
        return Some(format!("MTP GGUF not present at {}; skipping", mtp_gguf()));
    }
    if !Path::new(REF_DIR).exists() {
        return Some(format!(
            "HF reference dump dir {REF_DIR} not present; run \
             dump_gemma4_mtp_reference.py first"
        ));
    }
    None
}

/// Transpose `K[1, n_kv, seq_k, head_dim]` (HF C-order, row-major as loaded
/// from numpy) to per-position slabs `[seq_k][n_kv * head_dim]` so each
/// position's slice can be passed straight to
/// `laiath_kv_write_pos_bf16_paged` (which expects head-major
/// `[n_kv, head_dim]` flat).
fn transpose_hnd_to_pos_hd(
    flat: &[f32],
    n_kv: usize,
    seq_k: usize,
    head_dim: usize,
) -> Vec<Vec<f32>> {
    assert_eq!(flat.len(), n_kv * seq_k * head_dim,
        "transpose_hnd_to_pos_hd: flat len mismatch ({} vs {}*{}*{})",
        flat.len(), n_kv, seq_k, head_dim);
    let mut out = vec![vec![0.0f32; n_kv * head_dim]; seq_k];
    for h in 0..n_kv {
        for p in 0..seq_k {
            for d in 0..head_dim {
                let src = (h * seq_k + p) * head_dim + d;
                let dst = h * head_dim + d;
                out[p][dst] = flat[src];
            }
        }
    }
    out
}

#[test]
fn gemma4_mtp_forward_dump_vs_hf_reference() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }

    use laiath_engine_base::model::drafts::gemma4_mtp::{
        mtp_draft_step_gemma4_soa, MtpMainKvSideChannel, MtpScratchBuffersGemma4,
    };
    use laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa;
    use laiath_engine_base::model::shared_kv_backing::SharedKvBacking;
    use laiath_kernels::gpu::GpuDevice;

    // ----------------------------------------------------------------
    // 0. Init SYCL + load MTP head.
    // ----------------------------------------------------------------
    let gpu = GpuDevice::init().expect("init SYCL device");
    let mtp = MtpHeadWeightsGemma4Soa::load(&mtp_gguf(), &gpu)
        .expect("load gemma4_mtp head");
    let c = &mtp.config;

    let main_hidden = c.backbone_hidden;       // 2816
    assert_eq!(c.hidden, 1024);
    assert_eq!(c.n_kv_swa, 8);  assert_eq!(c.head_dim_swa, 256);
    assert_eq!(c.n_kv_fa,  2);  assert_eq!(c.head_dim_fa,  512);

    // ----------------------------------------------------------------
    // 1. Load reference inputs from the HF dump dir.
    // ----------------------------------------------------------------
    let ref_dir = PathBuf::from(REF_DIR);
    let prev_token_id_arr = load_npy_i64(&ref_dir.join("input_prev_token_id.npy"));
    let prev_token_id = prev_token_id_arr[0] as u32;
    let prev_hidden_host = load_npy_f32(&ref_dir.join("input_prev_hidden.npy"));
    assert_eq!(prev_hidden_host.len(), main_hidden,
        "prev_hidden has {} f32, expected backbone_hidden={}",
        prev_hidden_host.len(), main_hidden);

    let position_ids_i64 = load_npy_i64(&ref_dir.join("input_position_ids.npy"));
    let draft_pos = position_ids_i64[0] as usize;  // = 7

    let swa_k = load_npy_f32(&ref_dir.join("input_shared_kv_sliding_K.npy"));
    let swa_v = load_npy_f32(&ref_dir.join("input_shared_kv_sliding_V.npy"));
    let fa_k  = load_npy_f32(&ref_dir.join("input_shared_kv_full_K.npy"));
    let fa_v  = load_npy_f32(&ref_dir.join("input_shared_kv_full_V.npy"));

    let seq_k: usize = 8; // matches the HF script's SEQ_K constant.
    assert_eq!(swa_k.len(), c.n_kv_swa * seq_k * c.head_dim_swa);
    assert_eq!(fa_k.len(),  c.n_kv_fa  * seq_k * c.head_dim_fa);

    // The HF script set draft_pos=7, with seq_k=8 — so MAIN already wrote
    // K/V for absolute positions 0..7 inclusive. The kernels read positions
    // [0, draft_pos+1) = [0, 8). Sanity check.
    assert_eq!(draft_pos + 1, seq_k,
        "expected draft_pos+1 == seq_k=8, got draft_pos={draft_pos}");

    // ----------------------------------------------------------------
    // 2. Allocate two single-layer paged pools (SWA + FA arms) and inject
    //    the reference K/V into block 0, slots 0..seq_k.
    // ----------------------------------------------------------------
    let page_size: usize = 64;
    let total_blocks: usize = 2; // 2 blocks × 64 = 128 capacity, way more than 8.
    let blocks_per_session = total_blocks as i32;

    let swa_kv_stride = c.n_kv_swa * c.head_dim_swa; // 2048
    let fa_kv_stride  = c.n_kv_fa  * c.head_dim_fa;  // 1024

    let swa_pool = SharedKvBacking::alloc(&gpu, 1, total_blocks, page_size, swa_kv_stride)
        .expect("alloc swa pool");
    let fa_pool  = SharedKvBacking::alloc(&gpu, 1, total_blocks, page_size, fa_kv_stride)
        .expect("alloc fa pool");

    // Zero-fill the entire pool so any unintended out-of-window read returns
    // 0.0 (deterministic) rather than garbage.
    {
        let zeros_swa = vec![0u16; total_blocks * page_size * swa_kv_stride];
        swa_pool.k[0].copy_from_host(&zeros_swa).unwrap();
        swa_pool.v[0].copy_from_host(&zeros_swa).unwrap();
        let zeros_fa  = vec![0u16; total_blocks * page_size * fa_kv_stride];
        fa_pool.k[0].copy_from_host(&zeros_fa).unwrap();
        fa_pool.v[0].copy_from_host(&zeros_fa).unwrap();
    }

    // Block tables: identity [0, 1].
    let bt_host: Vec<i32> = (0..blocks_per_session).collect();
    let swa_bt_dev = gpu.alloc::<i32>(bt_host.len()).expect("alloc swa bt");
    swa_bt_dev.copy_from_host(&bt_host).unwrap();
    let fa_bt_dev = gpu.alloc::<i32>(bt_host.len()).expect("alloc fa bt");
    fa_bt_dev.copy_from_host(&bt_host).unwrap();

    // Stage the per-position f32 slabs on host, then push to a temporary
    // device buffer per call (kv_write expects an f32 device pointer).
    let swa_k_pos = transpose_hnd_to_pos_hd(&swa_k, c.n_kv_swa, seq_k, c.head_dim_swa);
    let swa_v_pos = transpose_hnd_to_pos_hd(&swa_v, c.n_kv_swa, seq_k, c.head_dim_swa);
    let fa_k_pos  = transpose_hnd_to_pos_hd(&fa_k,  c.n_kv_fa,  seq_k, c.head_dim_fa);
    let fa_v_pos  = transpose_hnd_to_pos_hd(&fa_v,  c.n_kv_fa,  seq_k, c.head_dim_fa);

    let swa_src_dev = gpu.alloc::<f32>(swa_kv_stride).expect("alloc swa src");
    let fa_src_dev  = gpu.alloc::<f32>(fa_kv_stride).expect("alloc fa src");

    for p in 0..seq_k {
        // SWA K/V.
        swa_src_dev.copy_from_host(&swa_k_pos[p]).unwrap();
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged(
                swa_pool.k_mut_ptr(0), swa_bt_dev.as_ptr(), 0,
                blocks_per_session, page_size as i32, p as i32,
                swa_kv_stride as i32, swa_src_dev.as_ptr(),
            )
        };
        assert_eq!(rc, 0, "swa K write rc={rc} at pos {p}");
        swa_src_dev.copy_from_host(&swa_v_pos[p]).unwrap();
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged(
                swa_pool.v_mut_ptr(0), swa_bt_dev.as_ptr(), 0,
                blocks_per_session, page_size as i32, p as i32,
                swa_kv_stride as i32, swa_src_dev.as_ptr(),
            )
        };
        assert_eq!(rc, 0, "swa V write rc={rc} at pos {p}");

        // FA K/V.
        fa_src_dev.copy_from_host(&fa_k_pos[p]).unwrap();
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged(
                fa_pool.k_mut_ptr(0), fa_bt_dev.as_ptr(), 0,
                blocks_per_session, page_size as i32, p as i32,
                fa_kv_stride as i32, fa_src_dev.as_ptr(),
            )
        };
        assert_eq!(rc, 0, "fa K write rc={rc} at pos {p}");
        fa_src_dev.copy_from_host(&fa_v_pos[p]).unwrap();
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged(
                fa_pool.v_mut_ptr(0), fa_bt_dev.as_ptr(), 0,
                blocks_per_session, page_size as i32, p as i32,
                fa_kv_stride as i32, fa_src_dev.as_ptr(),
            )
        };
        assert_eq!(rc, 0, "fa V write rc={rc} at pos {p}");
    }

    let paged = MtpMainKvSideChannel {
        swa_k_pool: swa_pool.k_ptr(0),
        swa_v_pool: swa_pool.v_ptr(0),
        swa_block_table_dev: swa_bt_dev.as_ptr(),
        swa_fa_rank: 0,

        fa_k_pool: fa_pool.k_ptr(0),
        fa_v_pool: fa_pool.v_ptr(0),
        fa_block_table_dev: fa_bt_dev.as_ptr(),
        fa_fa_rank: 0,

        page_size: page_size as i32,
        blocks_per_session,
    };

    // ----------------------------------------------------------------
    // 3. Per-session scratch + dump dir.
    // ----------------------------------------------------------------
    let mut buf = MtpScratchBuffersGemma4::alloc(&gpu, &mtp, main_hidden)
        .expect("alloc mtp scratch");

    let out_dir = PathBuf::from(OUT_DIR);
    if out_dir.exists() {
        // Wipe the dir so stale files from a prior run don't confuse the
        // comparator. Best-effort.
        let _ = std::fs::remove_dir_all(&out_dir);
    }
    std::fs::create_dir_all(&out_dir).expect("create LAIATH dump dir");
    // SAFETY: this test runs single-threaded (cargo --test-threads=1 is used
    // throughout the engine-base test suite, and this binary has only one
    // `#[test]`); no other thread can be observing the environment. The
    // Rust 2024 unsafety on `set_var` is about cross-thread races.
    unsafe { std::env::set_var("LAIATH_GEMMA4_MTP_DUMP", &out_dir); }

    // ----------------------------------------------------------------
    // 4. Drive the forward.
    // ----------------------------------------------------------------
    let res = mtp_draft_step_gemma4_soa(
        &mtp, &prev_hidden_host, prev_token_id, draft_pos,
        &paged, &mut buf, &gpu,
    ).expect("mtp_draft_step_gemma4_soa returned Err");

    // Always unset the env var so it doesn't leak into other tests in the
    // same process.
    // SAFETY: see set_var note above.
    unsafe { std::env::remove_var("LAIATH_GEMMA4_MTP_DUMP"); }

    // ----------------------------------------------------------------
    // 5. Sanity + dump-presence assertions, then print the token id so the
    //    runner log captures it for the comparison report.
    // ----------------------------------------------------------------
    assert!(
        (res.token_id as usize) < c.vocab,
        "drafted token_id {} out of range [0, {})", res.token_id, c.vocab,
    );

    let must_have: &[&str] = &[
        "pre_projection_in", "pre_projection_out",
        "L0_input_layernorm_in",  "L0_input_layernorm_out",
        "L0_q_proj_out", "L0_q_norm_out",
        "L0_o_proj_in",  "L0_o_proj_out",
        "L0_post_attention_layernorm_out",
        "L0_pre_feedforward_layernorm_out",
        "L0_mlp_gate", "L0_mlp_up", "L0_mlp_act", "L0_mlp_down",
        "L0_post_feedforward_layernorm_out",
        "L0_layer_final_out",
        "L3_layer_final_out",
        "output_norm_in", "output_norm_out",
        "lm_head_out",
        "output_argmax_token_id",
    ];
    for stage in must_have {
        let p = out_dir.join(format!("{stage}.npy"));
        assert!(p.exists(), "expected dumped stage missing: {p:?}");
    }

    eprintln!(
        "[gemma4-mtp-dump] OK — drafted token_id={} (HF reference = 5679, vocab={}, draft_pos={}). \
         Dump dir: {}",
        res.token_id, c.vocab, draft_pos, OUT_DIR,
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
