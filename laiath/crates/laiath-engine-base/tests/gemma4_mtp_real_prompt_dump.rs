// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Phase 7: real-prompt LAIATH MTP dump test.
//
// Drives a chat-templated real prompt ("What is the capital of France?")
// through MAIN's `prefill_with_cache_gemma4`, captures MAIN's per-position
// post-RoPE/post-K-norm/post-V-norm K and V slabs straight out of the paged
// pool for the last SWA layer (fa_rank=28) and last FA layer (fa_rank=29),
// and runs ONE `mtp_draft_step_gemma4_soa_with_embed(MainEmbed)` call with
// `LAIATH_GEMMA4_MTP_DUMP=<dir>/mtp` set so the existing per-stage dumps
// fire.
//
// The K/V dump is implemented HOST-side after prefill completes (no
// invasive forward.rs patch — see Step C "fall back" in the Phase 7 plan):
//   1. `gpu_cache.fa_block_tables[fa_rank]` is the host-side block-id list
//      for the last SWA / FA layer (length >= seq_len/page_size).
//   2. For each pos in [0..seq_len): compute
//        physical_offset = (block_table[pos/page_size]*page_size + pos%page_size) * kv_stride
//      and `raw_memcpy_d2h` `kv_stride` bf16 words out of the K (V) pool.
//   3. Reshape the per-position [n_kv * head_dim] slab into the HF
//      `[1, n_kv, seq_len, head_dim]` layout (transpose pos<->kv axes from
//      the head-major `[seq_len][n_kv*head_dim]` storage).
//   4. Cast bf16 -> f32 host-side and save as .npy. Also save the
//      pre-transpose `[seq_len][n_kv*head_dim]` slab for sanity checks.
//
// Saves under `<DUMP_ROOT>/main/`:
//   * main_kv_swa_K.npy  (f32, shape [1, 8, seq_len, 256])  — HF layout
//   * main_kv_swa_V.npy  (f32, same shape)
//   * main_kv_fa_K.npy   (f32, shape [1, 2, seq_len, 512])
//   * main_kv_fa_V.npy   (f32, same shape)
//   * main_kv_swa_K_paged_raw.npy  (f32, shape [seq_len, 8*256]) — pre-transpose
//   * main_kv_swa_V_paged_raw.npy
//   * main_kv_fa_K_paged_raw.npy
//   * main_kv_fa_V_paged_raw.npy
//   * main_prev_hidden.npy        (f32, shape [2816])
//   * main_argmax_token_id.npy    (i32, shape [1])
//   * prompt_tokens.npy           (i32, shape [seq_len])
//   * prompt_text.txt             (utf-8 chat-template'd prompt)
//   * draft_pos_real.npy          (i32, shape [1] = seq_len-1)
//   * prev_token_id_real.npy      (i32, shape [1] = prompt_tokens[-1])
//   * seq_k_real.npy              (i32, shape [1] = seq_len)
//
// The MTP per-stage dump dir lives at `<DUMP_ROOT>/mtp/`.

#![cfg(feature = "sycl")]

use std::path::{Path, PathBuf};

fn main_gguf() -> String {
    laiath_test_meta::model_path_str("gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
}
fn mtp_gguf() -> String {
    laiath_test_meta::model_path_str("gemma-4-26B-A4B-it-GGUF/mtp-gemma-4-26B-A4B-it.gguf")
}
const DUMP_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_mtp_real");

const PROMPT_SYSTEM: &str = "You are a helpful assistant.";
const PROMPT_USER: &str = "What is the capital of France?";

// Page size used by `GpuSessionCache::from_session_standalone` (hard-coded
// at allocation time). Mirrored here so the de-paging math is unambiguous.
const PAGE_SIZE: usize = 64;

fn maybe_skip() -> Option<String> {
    if !Path::new(&main_gguf()).exists() {
        return Some(format!("MAIN GGUF not present at {}; skipping", main_gguf()));
    }
    if !Path::new(&mtp_gguf()).exists() {
        return Some(format!("MTP GGUF not present at {}; skipping", mtp_gguf()));
    }
    None
}

/// bf16 -> f32 host-side cast (high 16 bits of f32, low 16 = 0).
#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Save a flat f32 buffer to `<dir>/<name>.npy` using the .npy v1.0
/// header format. Mirrors `utils::save_npy` byte-for-byte (that
/// helper is `pub(crate)` so we re-implement the writer here instead of
/// adding a public re-export).
fn save_npy_f32(path: &Path, data: &[f32], shape: &[usize]) {
    use std::io::Write;
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!(
            "({})",
            shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': {}, }}",
        shape_str
    );
    let prefix_len = 10;
    let total = prefix_len + header.len() + 1;
    let padding = (64 - (total % 64)) % 64;
    let header_len = header.len() + padding + 1;

    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(b"\x93NUMPY").unwrap();
    f.write_all(&[1u8, 0u8]).unwrap();
    f.write_all(&(header_len as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    for _ in 0..padding {
        f.write_all(b" ").unwrap();
    }
    f.write_all(b"\n").unwrap();
    for &v in data {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn save_npy_i32(path: &Path, data: &[i32], shape: &[usize]) {
    use std::io::Write;
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!(
            "({})",
            shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let header = format!(
        "{{'descr': '<i4', 'fortran_order': False, 'shape': {}, }}",
        shape_str
    );
    let prefix_len = 10;
    let total = prefix_len + header.len() + 1;
    let padding = (64 - (total % 64)) % 64;
    let header_len = header.len() + padding + 1;

    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(b"\x93NUMPY").unwrap();
    f.write_all(&[1u8, 0u8]).unwrap();
    f.write_all(&(header_len as u16).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    for _ in 0..padding {
        f.write_all(b" ").unwrap();
    }
    f.write_all(b"\n").unwrap();
    for &v in data {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

/// De-page MAIN's bf16 K (or V) pool for ONE attention layer over absolute
/// positions [0..seq_len). The pool layout is
/// `[total_blocks * page_size * kv_stride]` u16, addressed via
/// `block_table[pos/PAGE_SIZE]` then `pos%PAGE_SIZE` slot within the block.
///
/// Returns `(slab_raw, slab_hf)` where:
///   * slab_raw — `[seq_len, kv_stride]` f32 (head-major within slot —
///                exactly what's in the pool, just bf16->f32 + de-paged).
///   * slab_hf  — `[1, n_kv, seq_len, head_dim]` f32 (HF's
///                `shared_kv_states` shape — pos<->kv axes transposed).
fn dump_paged_kv_layer(
    pool_ptr: *const u16,
    block_table_host: &[i32],
    seq_len: usize,
    n_kv: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let kv_stride = n_kv * head_dim;
    let mut slab_raw = vec![0.0f32; seq_len * kv_stride];

    // Read each position's `kv_stride` bf16 words.
    let mut scratch = vec![0u16; kv_stride];
    for pos in 0..seq_len {
        let block = block_table_host[pos / PAGE_SIZE] as usize;
        let slot = pos % PAGE_SIZE;
        let physical_word = (block * PAGE_SIZE + slot) * kv_stride;
        let src_ptr = unsafe { pool_ptr.add(physical_word) };
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(
            scratch.as_mut_ptr() as *mut u8,
            src_ptr as *const u8,
            kv_stride * std::mem::size_of::<u16>(),
        );
        assert_eq!(rc, 0, "raw_memcpy_d2h pool->host failed at pos {pos} (rc={rc})");
        for i in 0..kv_stride {
            slab_raw[pos * kv_stride + i] = bf16_to_f32(scratch[i]);
        }
    }

    // Transpose `[seq_len][n_kv][head_dim]` -> `[1, n_kv, seq_len, head_dim]`.
    // raw layout: slab_raw[(pos*n_kv + h)*head_dim + d]
    // hf  layout: slab_hf[(0*n_kv*seq_len + h*seq_len + pos)*head_dim + d]
    let mut slab_hf = vec![0.0f32; n_kv * seq_len * head_dim];
    for pos in 0..seq_len {
        for h in 0..n_kv {
            for d in 0..head_dim {
                let src = (pos * n_kv + h) * head_dim + d;
                let dst = (h * seq_len + pos) * head_dim + d;
                slab_hf[dst] = slab_raw[src];
            }
        }
    }

    (slab_raw, slab_hf)
}

#[test]
fn gemma4_mtp_real_prompt_dump() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }

    use laiath_engine_base::cache::Session;
    use laiath_engine_base::model::forward::int4::{
        prefill_with_cache_gemma4, GpuSessionCache,
    };
    use laiath_engine_base::model::drafts::gemma4_mtp::{
        mtp_draft_step_gemma4_soa_with_embed, Gemma4MtpEmbedSource,
        MtpMainKvSideChannel, MtpScratchBuffersGemma4,
    };
    use laiath_engine_base::model::generate::argmax;
    use laiath_engine_base::model::gguf::GgufFile;
    use laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa;
    use laiath_engine_base::model::tokenizer::{ChatMessage, Tokenizer};
    use laiath_engine_base::model::weight_util::tensor_dtype;
    use laiath_engine_base::model::weights::{LayerType, ModelWeights};
    use laiath_kernels::gpu::GpuDevice;

    // ----------------------------------------------------------------
    // 0. Init device + load main weights + MTP head + tokenizer.
    // ----------------------------------------------------------------
    let gpu = GpuDevice::init().expect("init SYCL device");
    eprintln!("[mtp-real] device: {}", gpu.device_name());

    let gguf = GgufFile::open(&main_gguf()).expect("open MAIN GGUF");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("ModelWeights::load");
    weights
        .convert_layers_q8_to_soa(&gpu)
        .expect("convert_layers_q8_to_soa");

    let mtp = MtpHeadWeightsGemma4Soa::load(&mtp_gguf(), &gpu)
        .expect("load gemma4_mtp head");
    let c = &mtp.config;
    assert_eq!(c.backbone_hidden, weights.hidden_size,
        "MTP backbone_hidden {} != main hidden_size {}",
        c.backbone_hidden, weights.hidden_size);

    // ----------------------------------------------------------------
    // 1. Build chat prompt.
    // ----------------------------------------------------------------
    let prompt_ids = tokenizer.apply_chat_template(
        &[
            ChatMessage::system(PROMPT_SYSTEM),
            ChatMessage::user(PROMPT_USER),
        ],
        /*add_generation_prompt=*/ true,
        Some(/*enable_thinking=*/ false));
    let seq_len = prompt_ids.len();
    eprintln!("[mtp-real] prompt seq_len={seq_len}");
    assert!(seq_len > 0, "empty prompt after chat-template");
    assert!(seq_len < 256,
        "expected short canned prompt, got seq_len={seq_len} — refusing to dump megabytes of K/V");

    // Reconstruct chat-template'd text for prompt_text.txt (best-effort
    // detokenize per-token concat). The real text doesn't have to match
    // byte-for-byte; we just want it human-readable for the analyst.
    let prompt_text = format!(
        "[system]\n{}\n[user]\n{}\n[assistant prompt added: {} tokens]",
        PROMPT_SYSTEM, PROMPT_USER, seq_len,
    );

    // ----------------------------------------------------------------
    // 2. Prepare dump dirs.
    // ----------------------------------------------------------------
    let root = PathBuf::from(DUMP_ROOT);
    let main_dir = root.join("main");
    let mtp_dir = root.join("mtp");
    if root.exists() {
        let _ = std::fs::remove_dir_all(&root);
    }
    std::fs::create_dir_all(&main_dir).expect("create main dump dir");
    std::fs::create_dir_all(&mtp_dir).expect("create mtp dump dir");

    // ----------------------------------------------------------------
    // 3. Build session + cache, run prefill.
    // ----------------------------------------------------------------
    let mut session = Session::new_paged(
        &weights.layer_types,
        weights.n_kv_heads,
        weights.head_dim,
        seq_len + 64,
        weights.config.gdn_geometry(),
    );
    let mut cache = GpuSessionCache::from_session_standalone(&session, &weights, &gpu)
        .expect("from_session_standalone");

    let pre = prefill_with_cache_gemma4(
        &weights, &prompt_ids, &mut session, &gpu, Some(&mut cache),
    ).expect("prefill_with_cache_gemma4");

    let prev_hidden = pre.hidden_state.expect("prefill must return hidden_state");
    assert_eq!(prev_hidden.len(), weights.hidden_size,
        "prev_hidden len {} != backbone_hidden {}",
        prev_hidden.len(), weights.hidden_size);
    let main_argmax = argmax(&pre.logits) as i32;
    eprintln!("[mtp-real] prefill done; main argmax token id = {}", main_argmax);

    // ----------------------------------------------------------------
    // 4. De-page MAIN's K/V at fa_rank=28 (last SWA) and 29 (last FA).
    // ----------------------------------------------------------------
    assert_eq!(weights.layer_types.len(), 30,
        "expected Gemma 4 to have 30 layers, got {}", weights.layer_types.len());
    assert_eq!(weights.layer_types[28], LayerType::SlidingWindow,
        "layer 28 expected to be SlidingWindow, got {:?}",
        weights.layer_types[28]);
    assert_eq!(weights.layer_types[29], LayerType::FullAttention,
        "layer 29 expected to be FullAttention, got {:?}",
        weights.layer_types[29]);
    let swa_fa_rank = cache.sub_idx(28);
    let fa_fa_rank = cache.sub_idx(29);

    let backing = cache.fa_backing.as_ref()
        .expect("fa_backing required for paged Gemma 4");

    // Host-side block table.
    //
    // `prefill_with_cache_gemma4` does NOT call
    // `GpuSessionCache::allocate_paged_blocks` itself when there is no
    // attached coordinator (the standalone path) — it just hands the
    // device-side `fa_block_tables_dev[fa_rank]` buffer to
    // `laiath_kv_write_pos_bf16_paged_m`, whose `blocks_per_session`
    // arg is `session.max_context.div_ceil(page_size)`. The kernel
    // uses block_table entries starting from -1 (sentinel) but for
    // an in-order prefill at pos=0..seq_len-1 with no radix hit, the
    // BlockPool is consumed contiguously starting at block 0, slot 0
    // — i.e. logical pos `p` lands at physical (block = p/page_size,
    // slot = p%page_size). So the on-device block table is `[0, 1, 2, ...]`
    // and we synthesize the host mirror here.
    //
    // The cheap assert below catches any future change that breaks this
    // assumption (e.g. radix-fork-on-prefill that reuses some prior
    // session's blocks): if it fires, the dump test should be updated to
    // call `allocate_paged_blocks` against the standalone coord BEFORE
    // prefill so the host-side table is materialized authoritatively.
    let blocks_per_session_host = (seq_len + PAGE_SIZE - 1) / PAGE_SIZE;
    let synthesized_block_table: Vec<i32> = (0..blocks_per_session_host as i32).collect();
    if let Some(fa_tables) = cache.fa_block_tables.as_ref() {
        if let Some(t) = fa_tables.first() {
            if !t.is_empty() {
                assert_eq!(
                    t[..blocks_per_session_host.min(t.len())],
                    synthesized_block_table[..blocks_per_session_host.min(t.len())],
                    "host fa_block_tables disagrees with synthesized identity table — update test",
                );
            }
        }
    }
    let fa_tables_host: Vec<Vec<i32>> = (0..weights.layer_types.iter()
        .filter(|lt| matches!(lt, LayerType::FullAttention | LayerType::SlidingWindow))
        .count())
        .map(|_| synthesized_block_table.clone())
        .collect();

    let n_kv_swa = c.n_kv_swa;       // 8
    let head_dim_swa = c.head_dim_swa; // 256
    let n_kv_fa = c.n_kv_fa;         // 2
    let head_dim_fa = c.head_dim_fa;  // 512
    assert_eq!(cache.page_size, PAGE_SIZE,
        "cache page_size {} != expected {}", cache.page_size, PAGE_SIZE);

    eprintln!("[mtp-real] de-paging SWA fa_rank={swa_fa_rank} (n_kv=8, head_dim=256)");
    let (swa_k_raw, swa_k_hf) = dump_paged_kv_layer(
        backing.k_ptr(swa_fa_rank),
        &fa_tables_host[swa_fa_rank],
        seq_len, n_kv_swa, head_dim_swa,
    );
    let (swa_v_raw, swa_v_hf) = dump_paged_kv_layer(
        backing.v_ptr(swa_fa_rank),
        &fa_tables_host[swa_fa_rank],
        seq_len, n_kv_swa, head_dim_swa,
    );

    eprintln!("[mtp-real] de-paging FA  fa_rank={fa_fa_rank} (n_kv=2, head_dim=512)");
    let (fa_k_raw, fa_k_hf) = dump_paged_kv_layer(
        backing.k_ptr(fa_fa_rank),
        &fa_tables_host[fa_fa_rank],
        seq_len, n_kv_fa, head_dim_fa,
    );
    let (fa_v_raw, fa_v_hf) = dump_paged_kv_layer(
        backing.v_ptr(fa_fa_rank),
        &fa_tables_host[fa_fa_rank],
        seq_len, n_kv_fa, head_dim_fa,
    );

    // Write the K/V dumps.
    save_npy_f32(&main_dir.join("main_kv_swa_K.npy"), &swa_k_hf,
        &[1, n_kv_swa, seq_len, head_dim_swa]);
    save_npy_f32(&main_dir.join("main_kv_swa_V.npy"), &swa_v_hf,
        &[1, n_kv_swa, seq_len, head_dim_swa]);
    save_npy_f32(&main_dir.join("main_kv_fa_K.npy"), &fa_k_hf,
        &[1, n_kv_fa, seq_len, head_dim_fa]);
    save_npy_f32(&main_dir.join("main_kv_fa_V.npy"), &fa_v_hf,
        &[1, n_kv_fa, seq_len, head_dim_fa]);

    save_npy_f32(&main_dir.join("main_kv_swa_K_paged_raw.npy"), &swa_k_raw,
        &[seq_len, n_kv_swa * head_dim_swa]);
    save_npy_f32(&main_dir.join("main_kv_swa_V_paged_raw.npy"), &swa_v_raw,
        &[seq_len, n_kv_swa * head_dim_swa]);
    save_npy_f32(&main_dir.join("main_kv_fa_K_paged_raw.npy"), &fa_k_raw,
        &[seq_len, n_kv_fa * head_dim_fa]);
    save_npy_f32(&main_dir.join("main_kv_fa_V_paged_raw.npy"), &fa_v_raw,
        &[seq_len, n_kv_fa * head_dim_fa]);

    // Save prev_hidden, argmax, prompt tokens, and metadata.
    save_npy_f32(&main_dir.join("main_prev_hidden.npy"), &prev_hidden,
        &[weights.hidden_size]);
    save_npy_i32(&main_dir.join("main_argmax_token_id.npy"), &[main_argmax], &[1]);

    let prompt_ids_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
    save_npy_i32(&main_dir.join("prompt_tokens.npy"), &prompt_ids_i32, &[seq_len]);

    let prev_token_id = *prompt_ids.last().unwrap() as i32;
    let draft_pos = (seq_len - 1) as i32;
    save_npy_i32(&main_dir.join("prev_token_id_real.npy"), &[prev_token_id], &[1]);
    save_npy_i32(&main_dir.join("draft_pos_real.npy"), &[draft_pos], &[1]);
    save_npy_i32(&main_dir.join("seq_k_real.npy"), &[seq_len as i32], &[1]);
    save_npy_i32(&main_dir.join("swa_block_table.npy"),
        &fa_tables_host[swa_fa_rank], &[fa_tables_host[swa_fa_rank].len()]);
    save_npy_i32(&main_dir.join("fa_block_table.npy"),
        &fa_tables_host[fa_fa_rank], &[fa_tables_host[fa_fa_rank].len()]);

    std::fs::write(main_dir.join("prompt_text.txt"), &prompt_text)
        .expect("write prompt_text.txt");

    // ----------------------------------------------------------------
    // 5. Run ONE MTP draft step with LAIATH_GEMMA4_MTP_DUMP set.
    // ----------------------------------------------------------------
    let blocks_per_session = fa_tables_host[swa_fa_rank].len() as i32;
    let bt_dev = cache.fa_block_tables_dev.as_ref()
        .expect("fa_block_tables_dev required");

    // Belt-and-suspenders: pre-populate the device-side block tables with
    // the same identity sequence we just used for the host-side de-paging.
    // For prompts that fit in one page (seq_len < PAGE_SIZE) this is a
    // no-op vs the zero-initialised USM the prefill ran with (block 0 is
    // hit either way), but it makes the MTP cross-attention read from the
    // exact same physical slots we just read on the host — eliminating
    // any divergence due to uninitialised USM tail bytes for prompts that
    // straddle a page.
    for rank in [swa_fa_rank, fa_fa_rank] {
        bt_dev[rank].copy_from_host(&synthesized_block_table)
            .expect("upload synthesized block table");
    }
    let side_channel = MtpMainKvSideChannel {
        swa_k_pool: backing.k_ptr(swa_fa_rank),
        swa_v_pool: backing.v_ptr(swa_fa_rank),
        swa_block_table_dev: bt_dev[swa_fa_rank].as_ptr(),
        swa_fa_rank: swa_fa_rank as i32,
        fa_k_pool: backing.k_ptr(fa_fa_rank),
        fa_v_pool: backing.v_ptr(fa_fa_rank),
        fa_block_table_dev: bt_dev[fa_fa_rank].as_ptr(),
        fa_fa_rank: fa_fa_rank as i32,
        page_size: cache.page_size as i32,
        blocks_per_session,
    };

    let mut mtp_buf = MtpScratchBuffersGemma4::alloc(&gpu, &mtp, weights.hidden_size)
        .expect("alloc mtp scratch");

    // SAFETY: single-threaded test; --test-threads=1 is enforced by
    // run_mtp_test.bat. Same justification as gemma4_mtp_forward_dump.rs.
    unsafe { std::env::set_var("LAIATH_GEMMA4_MTP_DUMP", &mtp_dir); }

    let main_embed_dtype = tensor_dtype(&gguf, "token_embd.weight");
    let main_embed_bytes = &weights.token_embd_cpu;
    let embed_source = Gemma4MtpEmbedSource::MainEmbed {
        bytes: main_embed_bytes,
        dtype: main_embed_dtype,
        hidden: weights.hidden_size,
        device_soa: None,
    };

    let prev_token = *prompt_ids.last().unwrap();
    let draft_pos_usize = seq_len - 1;

    let res = mtp_draft_step_gemma4_soa_with_embed(
        &mtp, &prev_hidden, prev_token, draft_pos_usize,
        /*kv_seq_k*/ None,
        &side_channel, &mut mtp_buf, &gpu, embed_source,
    );

    unsafe { std::env::remove_var("LAIATH_GEMMA4_MTP_DUMP"); }

    let res = res.expect("mtp_draft_step_gemma4_soa_with_embed Err");
    eprintln!("[mtp-real] mtp drafted token_id = {}", res.token_id);

    // ----------------------------------------------------------------
    // 6. Sanity assertions on the dump dirs.
    // ----------------------------------------------------------------
    let main_must_have: &[&str] = &[
        "main_kv_swa_K.npy", "main_kv_swa_V.npy",
        "main_kv_fa_K.npy",  "main_kv_fa_V.npy",
        "main_kv_swa_K_paged_raw.npy", "main_kv_swa_V_paged_raw.npy",
        "main_kv_fa_K_paged_raw.npy",  "main_kv_fa_V_paged_raw.npy",
        "main_prev_hidden.npy", "main_argmax_token_id.npy",
        "prompt_tokens.npy", "prev_token_id_real.npy",
        "draft_pos_real.npy", "seq_k_real.npy",
        "swa_block_table.npy", "fa_block_table.npy",
        "prompt_text.txt",
    ];
    for name in main_must_have {
        let p = main_dir.join(name);
        assert!(p.exists(), "expected MAIN dump file missing: {p:?}");
    }

    let mtp_must_have: &[&str] = &[
        "pre_projection_in", "pre_projection_out",
        "L0_input_layernorm_in", "L0_input_layernorm_out",
        "L0_q_proj_out", "L0_q_norm_out",
        "L0_o_proj_in",  "L0_o_proj_out",
        "L3_layer_final_out",
        "output_norm_in", "output_norm_out",
        "lm_head_out",
        "output_argmax_token_id",
    ];
    for stage in mtp_must_have {
        let p = mtp_dir.join(format!("{stage}.npy"));
        assert!(p.exists(), "expected MTP dump stage missing: {p:?}");
    }

    eprintln!(
        "[mtp-real] OK — main argmax={}, mtp argmax={}, dump root: {}",
        main_argmax, res.token_id, DUMP_ROOT,
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
