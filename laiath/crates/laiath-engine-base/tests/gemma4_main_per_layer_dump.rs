// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Phase 9: real-prompt LAIATH MAIN per-layer dump test.
//
// Drives a chat-templated real prompt ("What is the capital of France?")
// through MAIN's `prefill_with_cache_gemma4` with
// LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP=<dir> set so the per-layer residual /
// per-substage attention dumps fire. No MTP step is run here — this test
// only captures MAIN-side per-layer state for staircase comparison vs the
// HF ground-truth dump from Phase 8.
//
// Saves under `<DUMP_ROOT>/`:
//   * L{i}_hidden_in.npy        f32 [seq_len, hidden]   — input to attn_norm
//   * L{i}_hidden_out.npy       f32 [seq_len, hidden]   — post layer_scalar
//   * L{i}_q_proj_out.npy       f32 [seq_len, n_q,  hd] — post Q matvec
//   * L{i}_q_norm_out.npy       f32 [seq_len, n_q,  hd] — post Q-norm
//   * L{i}_q_rope_out.npy       f32 [seq_len, n_q,  hd] — post Q RoPE
//   * L{i}_k_proj_out.npy       f32 [seq_len, n_kv, hd] — post K matvec
//   * L{i}_k_norm_out.npy       f32 [seq_len, n_kv, hd] — post K-norm
//   * L{i}_k_rope_out.npy       f32 [seq_len, n_kv, hd] — post K RoPE
//   * L{i}_v_norm_out.npy       f32 [seq_len, n_kv, hd] — post V-norm
//   * L{i}_attn_out.npy         f32 [seq_len, hidden]   — post o_proj, pre
//                                                          residual / norm
//   for i in 0..30. Plus prompt_tokens.npy and prompt_text.txt for the
//   comparator's metadata sanity checks.

#![cfg(feature = "sycl")]

use std::path::{Path, PathBuf};

fn main_gguf() -> String {
    laiath_test_meta::model_path_str("gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")
}
const DUMP_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_main_per_layer");

const PROMPT_SYSTEM: &str = "You are a helpful assistant.";
const PROMPT_USER: &str = "What is the capital of France?";

fn maybe_skip() -> Option<String> {
    if !Path::new(&main_gguf()).exists() {
        return Some(format!("MAIN GGUF not present at {}; skipping", main_gguf()));
    }
    None
}

/// Save a flat f32 buffer to `<dir>/<name>.npy` using the .npy v1.0
/// header format (mirrors `utils::save_npy` byte-for-byte; that
/// helper is `pub(crate)` so we re-implement the writer here for
/// metadata-only files like prompt_tokens.npy).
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

#[test]
fn gemma4_main_per_layer_dump() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }

    use laiath_engine_base::cache::Session;
    use laiath_engine_base::model::forward::int4::{
        prefill_with_cache_gemma4, GpuSessionCache,
    };
    use laiath_engine_base::model::generate::argmax;
    use laiath_engine_base::model::gguf::GgufFile;
    use laiath_engine_base::model::tokenizer::{ChatMessage, Tokenizer};
    use laiath_engine_base::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    // ----------------------------------------------------------------
    // 0. Init device + load main weights + tokenizer.
    // ----------------------------------------------------------------
    let gpu = GpuDevice::init().expect("init SYCL device");
    eprintln!("[main-per-layer] device: {}", gpu.device_name());

    let gguf = GgufFile::open(&main_gguf()).expect("open MAIN GGUF");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("ModelWeights::load");
    weights
        .convert_layers_q8_to_soa(&gpu)
        .expect("convert_layers_q8_to_soa");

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
    eprintln!("[main-per-layer] prompt seq_len={seq_len}");
    assert!(seq_len > 0, "empty prompt after chat-template");
    assert!(seq_len < 256,
        "expected short canned prompt, got seq_len={seq_len} — refusing to dump megabytes per layer");

    // ----------------------------------------------------------------
    // 2. Prepare dump dir.
    // ----------------------------------------------------------------
    let dump_dir = PathBuf::from(DUMP_ROOT);
    if dump_dir.exists() {
        let _ = std::fs::remove_dir_all(&dump_dir);
    }
    std::fs::create_dir_all(&dump_dir).expect("create dump dir");

    // ----------------------------------------------------------------
    // 3. Build session + cache, run prefill with the dump env set.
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

    // SAFETY: single-threaded test (--test-threads=1 enforced by the .bat
    // launcher); same justification as gemma4_mtp_real_prompt_dump.rs.
    unsafe {
        std::env::set_var("LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP", &dump_dir);
    }

    let pre = prefill_with_cache_gemma4(
        &weights, &prompt_ids, &mut session, &gpu, Some(&mut cache),
    ).expect("prefill_with_cache_gemma4");

    unsafe {
        std::env::remove_var("LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP");
    }

    let main_argmax = argmax(&pre.logits) as i32;
    eprintln!("[main-per-layer] prefill done; main argmax token id = {}", main_argmax);

    // ----------------------------------------------------------------
    // 4. Save metadata.
    // ----------------------------------------------------------------
    let prompt_ids_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
    save_npy_i32(&dump_dir.join("prompt_tokens.npy"), &prompt_ids_i32, &[seq_len]);
    save_npy_i32(&dump_dir.join("main_argmax_token_id.npy"), &[main_argmax], &[1]);

    let prompt_text = format!(
        "[system]\n{}\n[user]\n{}\n[assistant prompt added: {} tokens]",
        PROMPT_SYSTEM, PROMPT_USER, seq_len,
    );
    std::fs::write(dump_dir.join("prompt_text.txt"), &prompt_text)
        .expect("write prompt_text.txt");

    // ----------------------------------------------------------------
    // 5. Sanity: every layer must have produced its 10 .npy files.
    // ----------------------------------------------------------------
    let n_layers = weights.layer_types.len();
    assert_eq!(n_layers, 30, "expected Gemma 4 to have 30 layers, got {n_layers}");

    let stages: &[&str] = &[
        "hidden_in", "hidden_out",
        "q_proj_out", "q_norm_out", "q_rope_out",
        "k_proj_out", "k_norm_out", "k_rope_out",
        "v_norm_out", "attn_out",
    ];

    let mut missing: Vec<String> = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut total_files: usize = 0;
    for il in 0..n_layers {
        for stage in stages {
            let p = dump_dir.join(format!("L{il}_{stage}.npy"));
            match std::fs::metadata(&p) {
                Ok(m) => {
                    total_bytes += m.len();
                    total_files += 1;
                }
                Err(_) => missing.push(format!("L{il}_{stage}.npy")),
            }
        }
    }
    if !missing.is_empty() {
        panic!(
            "{} expected dump files missing (showing first 10): {:?}",
            missing.len(),
            &missing[..missing.len().min(10)]
        );
    }

    eprintln!(
        "[main-per-layer] OK — {} files, {:.2} MiB total under {}",
        total_files,
        (total_bytes as f64) / (1024.0 * 1024.0),
        DUMP_ROOT,
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
