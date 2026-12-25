// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MiniCPM5 verify M-invariance probe (validation-testset case V02, C-MINV).
//!
//! Contract (plan.md sections 3.5 / 4): for a FIXED prefilled state and a FIXED
//! teacher-forced token sequence T, every row j of one M-row
//! `fast_batched_verify_qwen(T[0..M])` (M = 2..=8) equals the row of M sequential
//! `decode_step_fast` calls (the entry the AR server decode step uses), bit for
//! bit, including the 5 DSpark tap rows (layers 1, 7, 13, 19, 25).
//!
//! "Rows" compared: the post-output_norm hidden state of each row (the input of
//! the LM head; neither entry returns host logits) plus the per-row argmax
//! (top-1). Pattern copied from `qwen_verify_m_invariance.rs`.
//!
//! Rollback leg: verify M rows, commit an accepted prefix of k < M rows through
//! `commit_gdn_replay` (the driver's commit), check the write head is
//! prompt_len + k + 1, then run the next round on that session and on a twin
//! session whose rejected rows held different tokens: results must be bit-equal
//! (rejected K/V leave no live effect).
//!
//! It is expected to FAIL before KDI-1 lands; the FAIL output names the rows.
//!
//! Run (V02):
//!   set LAIATH_TEST_MC5_GGUF=...MiniCPM5-15B-A2.5B-...gguf
//!   set LAIATH_TEST_MC5_DSPARK_GGUF=...MiniCPM5-15B-A2.5B-1113-DSpark-bf16.gguf
//!   cargo test -p laiath-engine-base --release --features sycl
//!     --test minicpm5_verify_m_invariance -- --nocapture --ignored --exact
//!     minicpm5_verify_m_invariance
//! Optional: LAIATH_VERIFY_PROMPT_LEN (160).

#![cfg(feature = "sycl")]

use laiath_cache::cache::Session;
use laiath_engine_base::model::forward::int4::{
    decode_step_fast, fast_batched_verify_qwen, prefill_with_cache_qwen, GpuSessionCache,
};
use laiath_engine_base::model::forward::qwen::phase_state::{
    clear_extract_layers, set_extract_layers_gpu,
};
use laiath_engine_base::model::gdn_pertok_pool::GdnPertokPool;
use laiath_engine_base::model::generate::argmax;
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_engine_base::model::weights_dflash::DFlashWeights;
use laiath_engine_base::spec_decode::dspark::alloc_thc_gpu;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const MAX_M: usize = 8;
const TAP_LAYERS: [usize; 5] = [1, 7, 13, 19, 25];
/// Accepted prefix size of the rollback leg (k < MAX_M).
const ROLLBACK_K: usize = 3;
/// A token id outside the fixed prompt/AR range used to overwrite rejected rows.
const FILLER_BASE: u32 = 70000;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn bitdiff(a: &[f32], b: &[f32]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(0);
    }
    a.iter().zip(b.iter()).position(|(x, y)| x.to_bits() != y.to_bits())
}

fn read_thc(buf: &DeviceBuffer<f32>, rows: usize, stride: usize) -> Vec<f32> {
    let mut host = vec![0f32; rows * stride];
    buf.copy_to_host(&mut host).expect("thc copy_to_host");
    host
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="minicpm5", feature="M5-spec-decode,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn minicpm5_verify_m_invariance() {
    let (Some(target_path), Some(draft_path)) = (
        std::env::var("LAIATH_TEST_MC5_GGUF").ok(),
        std::env::var("LAIATH_TEST_MC5_DSPARK_GGUF").ok(),
    ) else {
        eprintln!("SKIP: LAIATH_TEST_MC5_GGUF / LAIATH_TEST_MC5_DSPARK_GGUF not set");
        return;
    };
    let prompt_len = env_usize("LAIATH_VERIFY_PROMPT_LEN", 160);

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&target_path).expect("open target");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let draft = DFlashWeights::load(&draft_path, weights.vocab_size, &gpu).expect("load draft");
    let n_extract = draft.target_layer_ids.len();
    let hidden = weights.hidden_size;
    assert_eq!(n_extract, 5, "draft n_extract");
    assert_eq!(draft.target_layer_ids, TAP_LAYERS.to_vec(), "draft target_layer_ids");
    assert_eq!(draft.hidden_size, hidden, "draft hidden != target hidden");
    let stride = n_extract * hidden;
    let eos = 0u32;
    eprintln!(
        "[mc5-minv] n_layers={} hidden={hidden} vocab={} prompt_len={prompt_len} n_extract={n_extract}",
        weights.n_layers, weights.vocab_size,
    );

    let layer_types = weights.layer_types.clone();
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let prompt: Vec<u32> =
        (0..prompt_len).map(|i| ((i as u32 * 37 + 11) % 60000) + 100).collect();
    let thc_rows = prompt_len + MAX_M + 2;

    let prefill_fresh = || -> (Session, GpuSessionCache, u32) {
        let max_context = prompt.len() + MAX_M + 32;
        let mut sess = Session::new_paged(
            &layer_types, n_kv, head_dim, max_context, weights.config.gdn_geometry());
        let mut cache = GpuSessionCache::from_session_standalone(&sess, &weights, &gpu)
            .expect("from_session_standalone");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, prompt.len()).expect("alloc");
        }
        let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
        let pre = prefill_with_cache_qwen(
            &weights, &prompt, &mut sess, &gpu, Some(&mut cache), Vec::new(),
            &mut computed_embeddings,
        ).expect("prefill");
        let first_pred = argmax(&pre.logits);
        // Blocks for the rows the verify / decode will write next (same call as
        // dspark.rs: ensure_paged_block_capacity_self(pos_start + width - 1)).
        cache
            .ensure_paged_block_capacity_self(prompt.len() + MAX_M)
            .expect("ensure_paged_block_capacity_self");
        (sess, cache, first_pred)
    };

    // ---- 1. M=1 reference: MAX_M chained greedy decode_step_fast ----------
    let thc_ref = alloc_thc_gpu(n_extract, hidden, thc_rows, &gpu).expect("alloc thc_ref");
    let (mut sess, mut cache, first_pred) = prefill_fresh();
    let mut feed: Vec<u32> = Vec::with_capacity(MAX_M);
    let mut ref_next: Vec<u32> = Vec::with_capacity(MAX_M);
    let mut ref_hidden: Vec<Vec<f32>> = Vec::with_capacity(MAX_M);
    let mut cur = first_pred;
    for j in 0..MAX_M {
        feed.push(cur);
        set_extract_layers_gpu(&TAP_LAYERS, thc_ref.as_ptr() as *mut f32, prompt_len + j);
        let r = decode_step_fast(&weights, cur, &mut sess, &gpu, Some(&mut cache), eos, false, true);
        clear_extract_layers();
        let r = r.expect("decode_step_fast");
        ref_next.push(r.next_token);
        ref_hidden.push(r.hidden_state.expect("want_hidden"));
        cur = r.next_token;
    }
    drop(cache);
    drop(sess);
    let ref_taps = read_thc(&thc_ref, thc_rows, stride);
    eprintln!("[mc5-minv] M=1 feed = {feed:?}");
    eprintln!("[mc5-minv] M=1 next = {ref_next:?}");

    // ---- 2. per-M verify vs the M=1 reference (collect, print, then assert) -
    let mut failures: Vec<String> = Vec::new();
    for m in 2..=MAX_M {
        let thc_v = alloc_thc_gpu(n_extract, hidden, thc_rows, &gpu).expect("alloc thc_v");
        let (mut sv, mut cv, fp) = prefill_fresh();
        assert_eq!(fp, first_pred, "prefill not deterministic across repeats");
        let mut pool = GdnPertokPool::new(1);
        set_extract_layers_gpu(&TAP_LAYERS, thc_v.as_ptr() as *mut f32, prompt_len);
        let v = fast_batched_verify_qwen(
            &weights, &feed[0..m], &mut sv, &gpu, &mut cv, &mut pool, 0, eos, false, true,
        );
        clear_extract_layers();
        let v = v.expect("fast_batched_verify_qwen");
        let vh = v.hidden_states.as_ref().expect("verify hidden");
        let v_taps = read_thc(&thc_v, thc_rows, stride);

        let mut rows_bitdiff = 0usize;
        let mut top1_diff = 0usize;
        let mut taps_bitdiff = 0usize;
        let mut first_row: Option<(usize, usize, f32, f32)> = None;
        let mut first_tap: Option<(usize, usize)> = None; // (row, tap layer)
        for j in 0..m {
            if let Some(i) = bitdiff(&vh[j], &ref_hidden[j]) {
                rows_bitdiff += 1;
                if first_row.is_none() {
                    let (a, b) = (vh[j].get(i).copied().unwrap_or(f32::NAN),
                                  ref_hidden[j].get(i).copied().unwrap_or(f32::NAN));
                    first_row = Some((j, i, a, b));
                }
            }
            if v.next_tokens[j] != ref_next[j] {
                top1_diff += 1;
            }
            let base = (prompt_len + j) * stride;
            for (li, &layer) in TAP_LAYERS.iter().enumerate() {
                let a = &v_taps[base + li * hidden..base + (li + 1) * hidden];
                let b = &ref_taps[base + li * hidden..base + (li + 1) * hidden];
                if bitdiff(a, b).is_some() {
                    taps_bitdiff += 1;
                    if first_tap.is_none() {
                        first_tap = Some((j, layer));
                    }
                }
            }
        }
        eprintln!("MC5-MINV m={m} rows_bitdiff={rows_bitdiff} top1_diff={top1_diff} taps_bitdiff={taps_bitdiff}");
        if let Some((r, i, a, b)) = first_row {
            eprintln!("MC5-MINV diff m={m} row={r} first_elem={i} verify={a} m1={b}");
        }
        if rows_bitdiff != 0 || top1_diff != 0 || taps_bitdiff != 0 {
            let tap = first_tap.map(|(r, l)| format!("tap row {r} layer {l}")).unwrap_or_else(|| "no tap diff".into());
            let row = first_row.map(|(r, ..)| format!("row {r}")).unwrap_or_else(|| "no row diff".into());
            failures.push(format!("M={m}: first differing {row}, {tap}"));
        }
    }

    // ---- 3. rollback leg ---------------------------------------------------
    let k = ROLLBACK_K;
    assert!(k < MAX_M);
    let next_round = &feed[k + 1..MAX_M]; // tokens of the following round
    let run_round = |tokens_a: &[u32]| -> (usize, Vec<Vec<f32>>, Vec<u32>) {
        let (mut s, mut c, _) = prefill_fresh();
        let mut pool = GdnPertokPool::new(1);
        // same one-shots the DSpark driver sets before the verify
        c.skip_next_verify_bf16_state_resync = true;
        c.gdn_replay_next_verify = true;
        fast_batched_verify_qwen(
            &weights, tokens_a, &mut s, &gpu, &mut c, &mut pool, 0, eos, false, false,
        ).expect("rollback verify");
        c.skip_next_rollback_bf16_state_resync = true;
        c.commit_gdn_replay(&pool, 0, &mut s, prompt_len, k, tokens_a.len());
        let write_head = s.pos;
        c.ensure_paged_block_capacity_self(s.pos + next_round.len() - 1).expect("ensure");
        let r = fast_batched_verify_qwen(
            &weights, next_round, &mut s, &gpu, &mut c, &mut pool, 0, eos, false, true,
        ).expect("re-run verify");
        (write_head, r.hidden_states.expect("hidden"), r.next_tokens)
    };
    let mut twin = feed.clone();
    for (i, t) in twin.iter_mut().enumerate().skip(k + 1) {
        *t = FILLER_BASE + i as u32; // rejected rows hold different tokens
    }
    let (wh_a, h_a, n_a) = run_round(&feed);
    let (wh_b, h_b, n_b) = run_round(&twin);
    let expect_head = prompt_len + k + 1;
    let wh_ok = wh_a == expect_head && wh_b == expect_head;
    eprintln!("MC5-MINV rollback accepted={k} write_head={wh_a} ok={wh_ok}");
    let rerun_equal = n_a == n_b
        && h_a.len() == h_b.len()
        && h_a.iter().zip(h_b.iter()).all(|(a, b)| bitdiff(a, b).is_none());
    eprintln!("MC5-MINV rollback rerun_logits_bit_equal={rerun_equal}");

    // ---- 4. verdict --------------------------------------------------------
    if failures.is_empty() && wh_ok && rerun_equal {
        eprintln!("MC5-MINV PASS");
    }
    assert!(
        failures.is_empty(),
        "C-MINV FAIL (verify rows != M=1 decode_step_fast rows): {}",
        failures.join("; ")
    );
    assert!(wh_ok, "rollback write head {wh_a}/{wh_b} != prompt_len + k + 1 = {expect_head}");
    assert!(rerun_equal, "rollback re-run logits not bit-equal to twin with different rejected rows");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
