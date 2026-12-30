// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! muse-glimmer m-row verify parity on the real GGUF (device test, run by the prep case that follows the verify
//! forward). Needs `LAIATH_MUSE_GLIMMER_GGUF` and a GPU; panics when either is missing (no self-skip).
//!
//! - `muse_verify_rows_match_chained_decode`: verify rows at widths 2, 3, 8, 16 against the rows of chained
//!   single-token decode (post-softcap logits), for two prompts (2 x 29 = 58 rows). All rows are compared and the
//!   numbers printed before any assert; the argmax must equal the decode argmax at every row whose decode
//!   top1-top2 margin is above the fixed margin `NEAR_TIE_MARGIN` (twice the end-to-end cap), and at least `MIN_COMPARED_ROWS` rows must be
//!   compared this way.
//! - `muse_verify_width_invariant_r2r`: row r of widths 2/3/8 is bit-equal to row r of width 16, and the same
//!   width run twice is bit-equal.
//! - `muse_taps_verify_equal_prefill`: the drafter taps of verify rows equal the taps a prefill over the same
//!   tokens writes, a 4 x 64 chunked prefill ends on the same greedy token as the single-chunk prefill, and a 2 x 128 chunked
//!   prefill writes the same taps.
//!
//! Every verify starts from the prompt position: `session.pos` is reset to the prompt length before each width and
//! each repeat (verify rewrites the K/V rows `[pos, pos + m)` before it reads them).

#![cfg(feature = "sycl")]

use laiath_cache::cache::Session;
use laiath_engine_base::model::forward::muse_glimmer::decode::decode_step_muse_glimmer;
use laiath_engine_base::model::forward::muse_glimmer::{
    prefill_from_pos_muse_glimmer, prefill_with_cache_muse_glimmer, verify_muse_glimmer, verify_muse_glimmer_logits,
    MgVerifyOpts,
};
use laiath_engine_base::model::forward::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu_bf16};
use laiath_engine_base::model::forward_result::DecodeOpts;
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::session_cache::GpuSessionCache;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_engine_base::spec_decode::dspark::alloc_thc_gpu_bf16;
use laiath_kernels::gpu::GpuDevice;

const WIDTHS: [usize; 4] = [2, 3, 8, 16];
const MAX_M: usize = 16;
/// End-to-end cap on |verify row - chained decode row| (post-softcap logits).
const CAP: f32 = 0.5;
/// Bound on |DPAS class row - decode row| in the first verify window, whose rows read only the prefill KV (there the
/// exact class equals the decode rows bit for bit, so the deviation is the DPAS class's own); measured max 0.40.
const WIN0_CAP: f32 = 1.0;
/// Fixed near-tie margin (2 x CAP): rows whose decode top1-top2 margin is at or below it may flip the argmax.
const NEAR_TIE_MARGIN: f32 = 1.0;
/// Floor on rows whose AR margin is above NEAR_TIE_MARGIN (their argmax is asserted); 26 measured. The near-tie
/// count is a property of the AR reference, not of verify.
const MIN_COMPARED_ROWS: usize = 20;
/// Tap layers of the drafter (the GGUF target layers 2/14/26/38/50 minus one).
const TAP_LAYERS: [usize; 5] = [1, 13, 25, 37, 49];
/// Tap tolerance: max |a - b| over a tap row relative to the row's max |b| (a few bf16 ulps accumulated).
const TAP_REL_TOL: f32 = 0.05;

/// Two fixed prompts: the first 64 ids and the next 64 ids of the refseq long prompt of the model.
const PROMPT_A: [u32; 64] = [
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227, 101712,
    17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 8048, 4282, 38, 220, 837,
    34, 25, 738, 25, 963, 1574, 34956, 300, 9762, 38, 220, 14274, 1574, 7533, 290, 10116, 41712, 393, 1789,
    3623, 4568, 25, 392, 2540, 1217, 1566, 35538, 341, 7935,
];
const PROMPT_B: [u32; 64] = [
    14479, 335, 25, 392, 13929, 811, 1217, 1941, 130639, 26001, 18870, 2467, 290, 43910, 917, 6639, 6050, 24,
    4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915, 335, 25, 392, 1556, 1217, 12485, 511,
    1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495, 537, 113026, 4097, 511, 110118, 393, 290, 46103,
    22383, 39, 641, 702, 1161, 393, 853, 55985, 18870, 537,
];

fn load() -> (GpuDevice, ModelWeights) {
    let path = std::env::var("LAIATH_MUSE_GLIMMER_GGUF")
        .expect("LAIATH_MUSE_GLIMMER_GGUF must name the muse-glimmer GGUF (this test does not self-skip)");
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open GGUF");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    (gpu, weights)
}

/// An empty paged session whose pool holds `tokens` positions of K/V.
fn empty_session(gpu: &GpuDevice, weights: &ModelWeights, tokens: usize) -> (Session, GpuSessionCache) {
    let max_context = tokens + MAX_M + 32;
    let sess = Session::new_paged(
        &weights.layer_types, weights.n_kv_heads, weights.head_dim, max_context, weights.config.gdn_geometry(),
    );
    let mut cache = GpuSessionCache::from_session_standalone(&sess, weights, gpu).expect("from_session_standalone");
    if let Some(coord) = cache.coord.clone() {
        cache.allocate_paged_blocks(&coord, tokens).expect("allocate_paged_blocks");
    }
    (sess, cache)
}

/// Prefill `prompt` into a fresh session; returns the session, its cache and the prefill logits row.
fn prefilled(gpu: &GpuDevice, weights: &ModelWeights, prompt: &[u32]) -> (Session, GpuSessionCache, Vec<f32>) {
    let (mut sess, mut cache) = empty_session(gpu, weights, prompt.len() + MAX_M);
    let pre = prefill_with_cache_muse_glimmer(weights, prompt, &mut sess, gpu, Some(&mut cache)).expect("prefill");
    cache.ensure_paged_block_capacity_self(prompt.len() + MAX_M).expect("ensure_paged_block_capacity_self");
    (sess, cache, pre.logits)
}

/// First index of the maximum (the device argmax breaks ties to the lower index too).
fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// (top id, top1 - top2) of a logits row.
fn top_and_margin(row: &[f32]) -> (usize, f32) {
    let top = argmax(row);
    let second = row.iter().enumerate().filter(|&(i, _)| i != top).map(|(_, &v)| v).fold(f32::NEG_INFINITY, f32::max);
    (top, row[top] - second)
}

fn fnv(row: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for v in row {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// The MAX_M greedy tokens fed by chained decode and the logits row each feed produced.
struct Chained {
    feed: Vec<u32>,
    rows: Vec<Vec<f32>>,
}

fn chained_decode(
    gpu: &GpuDevice, weights: &ModelWeights, sess: &mut Session, cache: &mut GpuSessionCache, first_logits: &[f32],
) -> Chained {
    let mut feed = vec![argmax(first_logits) as u32];
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(MAX_M);
    for j in 0..MAX_M {
        let r = decode_step_muse_glimmer(weights, feed[j], sess, gpu, Some(&mut *cache), DecodeOpts::default())
            .expect("decode_step_muse_glimmer");
        assert_eq!(r.logits.len(), weights.vocab_size, "decode returned no logits row");
        if j + 1 < MAX_M {
            feed.push(argmax(&r.logits) as u32);
        }
        rows.push(r.logits);
    }
    Chained { feed, rows }
}

fn verify_rows(
    gpu: &GpuDevice, weights: &ModelWeights, sess: &mut Session, cache: &mut GpuSessionCache, prompt_len: usize,
    ids: &[u32],
) -> Vec<f32> {
    sess.pos = prompt_len;
    let rows = verify_muse_glimmer_logits(weights, ids, sess, gpu, cache, MgVerifyOpts::EXACT).expect("verify_muse_glimmer_logits");
    assert_eq!(sess.pos, prompt_len + ids.len(), "verify did not advance session.pos by m");
    assert_eq!(rows.len(), ids.len() * weights.vocab_size);
    rows
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="server-bound", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn muse_verify_rows_match_chained_decode() {
    let (gpu, weights) = load();
    let vocab = weights.vocab_size;
    let mut maxdev = 0.0f32;
    let mut worst = String::new();
    let (mut rows_total, mut near_tie_rows) = (0usize, 0usize);
    let mut mismatches: Vec<String> = Vec::new();
    let mut hard_fail: Vec<String> = Vec::new();

    for (pi, prompt) in [&PROMPT_A[..], &PROMPT_B[..]].into_iter().enumerate() {
        let (mut sess, mut cache, first) = prefilled(&gpu, &weights, prompt);
        let ar = chained_decode(&gpu, &weights, &mut sess, &mut cache, &first);
        let margins: Vec<(usize, f32)> = ar.rows.iter().map(|r| top_and_margin(r)).collect();
        for &m in &WIDTHS {
            let ids = &ar.feed[..m];
            let v = verify_rows(&gpu, &weights, &mut sess, &mut cache, prompt.len(), ids);
            for r in 0..m {
                let vrow = &v[r * vocab..(r + 1) * vocab];
                let dev = vrow.iter().zip(&ar.rows[r]).map(|(a, b)| (a - b).abs()).fold(0.0f32, |x, y| if y.is_nan() { f32::INFINITY } else { x.max(y) });
                let (ar_top, ar_margin) = margins[r];
                let v_top = argmax(vrow);
                let near_tie = ar_margin <= NEAR_TIE_MARGIN;
                rows_total += 1;
                near_tie_rows += near_tie as usize;
                if dev > maxdev {
                    maxdev = dev;
                    worst = format!("MS20 worst width={m} row={r} prompt={pi} dev={dev:.4} ar_margin={ar_margin:.4}");
                }
                if v_top != ar_top {
                    mismatches.push(format!(
                        "MS20 argmax-mismatch width={m} row={r} prompt={pi} ar_margin={ar_margin:.4} verify_top={v_top} ar_top={ar_top} near_tie={near_tie}"
                    ));
                    if !near_tie {
                        hard_fail.push(format!("argmax mismatch outside a near tie: width={m} row={r} prompt={pi}"));
                    }
                }
            }
            // The device-mask variant (no row masked) equals the host argmax of the rows it came from.
            sess.pos = prompt.len();
            let dev_ids = verify_muse_glimmer(&weights, ids, &vec![false; m], 0, &mut sess, &gpu, &mut cache, MgVerifyOpts::EXACT)
                .expect("verify_muse_glimmer");
            for r in 0..m {
                let host_top = argmax(&v[r * vocab..(r + 1) * vocab]) as u32;
                if dev_ids[r] != host_top {
                    hard_fail.push(format!("device argmax {} != host argmax {host_top}: width={m} row={r} prompt={pi}", dev_ids[r]));
                }
            }
            // Mask control: masking row 0's top id changes row 0 and leaves the other rows alone.
            if m == MAX_M {
                sess.pos = prompt.len();
                let eos = argmax(&v[..vocab]) as u32;
                let mut mask = vec![false; m];
                mask[0] = true;
                let masked = verify_muse_glimmer(&weights, ids, &mask, eos, &mut sess, &gpu, &mut cache, MgVerifyOpts::EXACT)
                    .expect("verify_muse_glimmer masked");
                if masked[0] == eos {
                    hard_fail.push(format!("mask control: row 0 still returned the masked id {eos} (prompt={pi})"));
                }
                if masked[1..] != dev_ids[1..] {
                    hard_fail.push(format!("mask control: unmasked rows changed (prompt={pi})"));
                }
            }
        }
    }

    let compared_rows = rows_total - near_tie_rows;
    println!(
        "MS20 maxdev={maxdev:.4} rows={rows_total} near_tie_rows={near_tie_rows} compared_rows={compared_rows} min_compared={MIN_COMPARED_ROWS} cap={CAP} ok={}",
        maxdev <= CAP && compared_rows >= MIN_COMPARED_ROWS && hard_fail.is_empty()
    );
    println!("NEAR-TIE margin={NEAR_TIE_MARGIN:.1} fixed");
    println!("{worst}");
    for l in &mismatches {
        println!("{l}");
    }
    assert_eq!(rows_total, 58, "rows compared");
    assert!(maxdev <= CAP, "maxdev {maxdev} > cap {CAP}");
    assert!(compared_rows >= MIN_COMPARED_ROWS, "compared_rows {compared_rows} < {MIN_COMPARED_ROWS}");
    assert!(hard_fail.is_empty(), "{hard_fail:?}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="server-bound", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn muse_verify_width_invariant_r2r() {
    let (gpu, weights) = load();
    let vocab = weights.vocab_size;
    let (mut checked, mut bad_width, mut bad_r2r) = (0usize, 0usize, 0usize);

    for prompt in [&PROMPT_A[..], &PROMPT_B[..]] {
        let (mut sess, mut cache, first) = prefilled(&gpu, &weights, prompt);
        let chained = chained_decode(&gpu, &weights, &mut sess, &mut cache, &first);
        let hash_rows = |v: &[f32], m: usize| -> Vec<u64> { (0..m).map(|r| fnv(&v[r * vocab..(r + 1) * vocab])).collect() };
        let wide = hash_rows(&verify_rows(&gpu, &weights, &mut sess, &mut cache, prompt.len(), &chained.feed), MAX_M);
        // Same width twice (each run from the prompt position).
        let again = hash_rows(&verify_rows(&gpu, &weights, &mut sess, &mut cache, prompt.len(), &chained.feed), MAX_M);
        for r in 0..MAX_M {
            if wide[r] != again[r] {
                bad_r2r += 1;
                println!("MS20 r2r-mismatch row={r}");
            }
        }
        for &m in &WIDTHS[..3] {
            let narrow = hash_rows(&verify_rows(&gpu, &weights, &mut sess, &mut cache, prompt.len(), &chained.feed[..m]), m);
            for r in 0..m {
                checked += 1;
                if narrow[r] != wide[r] {
                    bad_width += 1;
                    println!("MS20 width-mismatch width={m} row={r}");
                }
            }
        }
    }
    assert_eq!(bad_width, 0, "rows of widths 2/3/8 differ from the same rows of width 16");
    assert_eq!(bad_r2r, 0, "two runs of width 16 differ");
    println!("MS20 width-invariant rows={checked} ok");
    println!("MS20 r2r ok");
}

/// `n` in-vocab ids: PROMPT_A then PROMPT_B repeated cyclically.
fn filler(n: usize) -> Vec<u32> {
    PROMPT_A.iter().chain(PROMPT_B.iter()).cycle().take(n).copied().collect()
}

/// Prefill `ids` in chunks of `chunk` (the last chunk may be partial) like a server prefill; returns the session,
/// its cache and the last chunk's logits row.
fn prefilled_chunked(
    gpu: &GpuDevice, weights: &ModelWeights, ids: &[u32], chunk: usize,
) -> (Session, GpuSessionCache, Vec<f32>) {
    let (mut sess, mut cache) = empty_session(gpu, weights, ids.len() + MAX_M);
    let mut last = Vec::new();
    for (c, part) in ids.chunks(chunk).enumerate() {
        let start = c * chunk;
        let p = if c == 0 {
            prefill_with_cache_muse_glimmer(weights, part, &mut sess, gpu, Some(&mut cache))
        } else {
            prefill_from_pos_muse_glimmer(weights, part, &mut sess, gpu, Some(&mut cache), start)
        };
        last = p.expect("chunk prefill").logits;
    }
    assert_eq!(sess.pos, ids.len(), "chunked prefill did not cover every id");
    cache.ensure_paged_block_capacity_self(ids.len() + MAX_M).expect("ensure_paged_block_capacity_self");
    (sess, cache, last)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="server-bound", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn muse_verify_width_invariant_adaptive_range() {
    let (gpu, weights) = load();
    let vocab = weights.vocab_size;
    let long_a = filler(4100);
    let long_b = filler(8000);
    let (mut rows_counted, mut bad_width, mut bad_r2r, mut bad_argmax) = (0usize, 0usize, 0usize, 0usize);
    let mut starts: Vec<usize> = Vec::new();

    for (si, ids) in [&PROMPT_A[..], &PROMPT_B[..], &long_a[..], &long_b[..]].into_iter().enumerate() {
        let (mut sess, mut cache, first) = if si < 2 {
            prefilled(&gpu, &weights, ids)
        } else {
            prefilled_chunked(&gpu, &weights, ids, 512)
        };
        assert_eq!(sess.pos, ids.len(), "prefill did not cover every id");
        let start = sess.pos;
        starts.push(start);
        let chained = chained_decode(&gpu, &weights, &mut sess, &mut cache, &first);
        let hash_rows = |v: &[f32], m: usize| -> Vec<u64> { (0..m).map(|r| fnv(&v[r * vocab..(r + 1) * vocab])).collect() };
        let wide_rows = verify_rows(&gpu, &weights, &mut sess, &mut cache, start, &chained.feed[..8]);
        let wide = hash_rows(&wide_rows, 8);
        let again = hash_rows(&verify_rows(&gpu, &weights, &mut sess, &mut cache, start, &chained.feed[..8]), 8);
        for r in 0..8 {
            rows_counted += 1;
            if wide[r] != again[r] {
                bad_r2r += 1;
                println!("MG-ADAPT r2r-mismatch start={start} row={r}");
            }
        }
        for w in 2..=8usize {
            let v = if w == 8 {
                wide_rows.clone()
            } else {
                verify_rows(&gpu, &weights, &mut sess, &mut cache, start, &chained.feed[..w])
            };
            if w < 8 {
                let narrow = hash_rows(&v, w);
                for r in 0..w {
                    rows_counted += 1;
                    if narrow[r] != wide[r] {
                        bad_width += 1;
                        println!("MG-ADAPT width-mismatch start={start} width={w} row={r}");
                    }
                }
            }
            // The device-mask variant (no row masked) equals the host argmax of the rows it came from.
            sess.pos = start;
            let dev_ids = verify_muse_glimmer(&weights, &chained.feed[..w], &vec![false; w], 0, &mut sess, &gpu, &mut cache, MgVerifyOpts::EXACT)
                .expect("verify_muse_glimmer");
            for r in 0..w {
                let host_top = argmax(&v[r * vocab..(r + 1) * vocab]) as u32;
                if dev_ids[r] != host_top {
                    bad_argmax += 1;
                    println!("MG-ADAPT argmax-mismatch start={start} width={w} row={r} dev={} host={host_top}", dev_ids[r]);
                }
            }
        }
    }
    // Per start: 8 r2r rows (width 8) + widths 2..=7 (27 rows) = 35.
    assert_eq!(rows_counted, 4 * 35, "rows compared");
    assert_eq!(bad_width, 0, "rows of widths 2..7 differ from the same rows of width 8");
    assert_eq!(bad_r2r, 0, "two runs of width 8 differ");
    assert_eq!(bad_argmax, 0, "device argmax differs from the host argmax");
    let starts_txt = starts.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
    println!("MG-ADAPT-WIDTHS widths=2..8 starts={starts_txt} rows={rows_counted} equal=true r2r=true argmax=true");
}

/// `verify_rows` under explicit verify options.
fn verify_rows_with(
    gpu: &GpuDevice, weights: &ModelWeights, sess: &mut Session, cache: &mut GpuSessionCache, start: usize,
    ids: &[u32], opts: MgVerifyOpts,
) -> Vec<f32> {
    sess.pos = start;
    let rows = verify_muse_glimmer_logits(weights, ids, sess, gpu, cache, opts).expect("verify_muse_glimmer_logits");
    assert_eq!(sess.pos, start + ids.len(), "verify did not advance session.pos by m");
    assert_eq!(rows.len(), ids.len() * weights.vocab_size);
    rows
}

/// DPAS verify class, engine level. The class is allowed to differ bitwise from the exact class, so it is judged by
/// rule, not by identity with the exact rows: (a) with the class on at every width (threshold 1) rows of widths 1..7
/// are bit-identical to the same rows of width 8; (b) width 8 twice is bit-identical; (c) with threshold 5, widths
/// 2..4 equal the exact-class rows and widths 5..8 equal the threshold-1 rows; (d) over four consecutive width-8
/// windows along the greedy chain every class row is finite; in the first window, whose rows read only the prefill KV,
/// every class row is within `WIN0_CAP` of the chained decode row of the same position over the full vocabulary; every
/// class row has the same argmax as that decode row unless the decode top1-top2 margin is at most `NEAR_TIE_MARGIN`,
/// and at least `MIN_COMPARED_ROWS` rows lie outside that margin. In the later windows the rows read KV written by
/// earlier verify calls and deviate from the decode rows by more than the short-context `CAP`, for the exact class too;
/// that deviation is printed per start and not gated;
/// (e) the device argmax equals the host argmax of the rows; (f) at least one class row differs bitwise from the exact
/// row of the same position, so a build that never dispatches the class cannot pass.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="server-bound", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn muse_verify_dpas_rows_near_tie() {
    const T1: MgVerifyOpts = MgVerifyOpts { dpas_min_m: 1 };
    const T5: MgVerifyOpts = MgVerifyOpts { dpas_min_m: 5 };
    let (gpu, weights) = load();
    let vocab = weights.vocab_size;
    let long_a = filler(4100);
    let long_b = filler(8000);
    let hash_rows = |v: &[f32], m: usize| -> Vec<u64> { (0..m).map(|r| fnv(&v[r * vocab..(r + 1) * vocab])).collect() };

    let mut fails: Vec<String> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    let mut seen: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    let (mut rows_a, mut near_tie_total) = (0usize, 0usize);
    let (mut maxdev_all, mut class_equal, mut r2r_ok, mut thresh_ok, mut argmax_ok) = (0.0f32, true, true, true, true);
    let (mut dpas_differs_all, mut maxdev_per_start): (Vec<usize>, Vec<f32>) = (Vec::new(), Vec::new());

    for (si, ids) in [&PROMPT_A[..], &PROMPT_B[..], &long_a[..], &long_b[..]].into_iter().enumerate() {
        let (mut sess, mut cache, first) = if si < 2 {
            prefilled(&gpu, &weights, ids)
        } else {
            prefilled_chunked(&gpu, &weights, ids, 512)
        };
        assert_eq!(sess.pos, ids.len(), "prefill did not cover every id");
        let start = sess.pos;
        starts.push(start);
        // Two chained decodes: 32 greedy tokens and the decode row of each position start..start+32.
        let mut ar = chained_decode(&gpu, &weights, &mut sess, &mut cache, &first);
        cache.ensure_paged_block_capacity_self(start + 3 * MAX_M).expect("ensure_paged_block_capacity_self");
        let last = ar.rows[MAX_M - 1].clone();
        let ar2 = chained_decode(&gpu, &weights, &mut sess, &mut cache, &last);
        ar.feed.extend(ar2.feed);
        ar.rows.extend(ar2.rows);
        assert_eq!(ar.feed.len(), 32);
        let margins: Vec<(usize, f32)> = ar.rows.iter().map(|r| top_and_margin(r)).collect();

        // Exact-class width-8 rows of window 0 (the reference of items c and f).
        let exact8 = verify_rows_with(&gpu, &weights, &mut sess, &mut cache, start, &ar.feed[..8], MgVerifyOpts::EXACT);
        let exact_h = hash_rows(&exact8, 8);

        // (a) threshold 1: widths 1..7 equal width 8; (b) width 8 twice equal.
        let t1_8 = verify_rows_with(&gpu, &weights, &mut sess, &mut cache, start, &ar.feed[..8], T1);
        let t1_h = hash_rows(&t1_8, 8);
        let again = hash_rows(&verify_rows_with(&gpu, &weights, &mut sess, &mut cache, start, &ar.feed[..8], T1), 8);
        if t1_h != again {
            r2r_ok = false;
            fails.push(format!("class width 8 twice differs: start={start}"));
        }
        for w in 1..=7usize {
            let h = hash_rows(&verify_rows_with(&gpu, &weights, &mut sess, &mut cache, start, &ar.feed[..w], T1), w);
            for r in 0..w {
                rows_a += 1;
                if h[r] != t1_h[r] {
                    class_equal = false;
                    fails.push(format!("class width {w} row {r} differs from width 8: start={start}"));
                }
            }
        }
        // (c) threshold 5: widths 2..4 exact, widths 5..8 class.
        for w in 2..=8usize {
            let h = hash_rows(&verify_rows_with(&gpu, &weights, &mut sess, &mut cache, start, &ar.feed[..w], T5), w);
            let want = if w < 5 { &exact_h } else { &t1_h };
            for r in 0..w {
                if h[r] != want[r] {
                    thresh_ok = false;
                    fails.push(format!("threshold 5 width {w} row {r} not on the {} class: start={start}", if w < 5 { "exact" } else { "dpas" }));
                }
            }
        }
        // (e) device argmax with the class on equals the host argmax of its rows.
        sess.pos = start;
        let dev_ids = verify_muse_glimmer(&weights, &ar.feed[..8], &[false; 8], 0, &mut sess, &gpu, &mut cache, T1)
            .expect("verify_muse_glimmer");
        for r in 0..8 {
            let host_top = argmax(&t1_8[r * vocab..(r + 1) * vocab]) as u32;
            if dev_ids[r] != host_top {
                argmax_ok = false;
                fails.push(format!("device argmax {} != host argmax {host_top}: start={start} row={r}", dev_ids[r]));
            }
        }
        // (f) the class really ran: some row differs bitwise from the exact row of the same position.
        let dpas_differs = (0..8).filter(|&r| t1_h[r] != exact_h[r]).count();
        // (d) four windows of width 8 along the greedy chain; window 0 reuses the rows above.
        let (mut maxdev, mut argmax_diff_rows, mut near_tie_rows) = (0.0f32, 0usize, 0usize);
        for win in 0..4usize {
            let wstart = start + 8 * win;
            let rows = if win == 0 {
                t1_8.clone()
            } else {
                verify_rows_with(&gpu, &weights, &mut sess, &mut cache, wstart, &ar.feed[8 * win..8 * win + 8], T1)
            };
            for r in 0..8 {
                let pos = 8 * win + r;
                let vrow = &rows[r * vocab..(r + 1) * vocab];
                let dev = vrow.iter().zip(&ar.rows[pos]).map(|(a, b)| (a - b).abs()).fold(0.0f32, |x, y| if y.is_nan() { f32::INFINITY } else { x.max(y) });
                let (ar_top, ar_margin) = margins[pos];
                let near_tie = ar_margin <= NEAR_TIE_MARGIN;
                seen.insert((si, start + pos));
                near_tie_rows += near_tie as usize;
                maxdev = maxdev.max(dev);
                if argmax(vrow) != ar_top {
                    argmax_diff_rows += 1;
                    if !near_tie {
                        fails.push(format!("argmax differs outside a near tie: start={start} pos={} margin={ar_margin:.4} dev={dev:.4}", start + pos));
                    }
                }
                if !vrow.iter().all(|x| x.is_finite()) {
                    fails.push(format!("non-finite class row: start={start} pos={}", start + pos));
                }
                if win == 0 && dev > WIN0_CAP {
                    fails.push(format!("window-0 dev {dev:.4} > {WIN0_CAP}: start={start} pos={}", start + pos));
                }
            }
        }
        println!(
            "MG-DPAS-DEV start={start} maxdev={maxdev:.4} argmax_diff_rows={argmax_diff_rows} near_tie_rows={near_tie_rows} dpas_differs={dpas_differs}"
        );
        if dpas_differs < 1 {
            fails.push(format!("no class row differs from the exact row: start={start}"));
        }
        maxdev_all = maxdev_all.max(maxdev);
        near_tie_total += near_tie_rows;
        dpas_differs_all.push(dpas_differs);
        maxdev_per_start.push(maxdev);
    }

    let compared_rows = seen.len();
    if rows_a != 4 * 28 {
        fails.push(format!("rows compared in (a) {rows_a} != 112"));
    }
    if compared_rows != 128 {
        fails.push(format!("distinct compared rows {compared_rows} != 128"));
    }
    let gated_rows = compared_rows - near_tie_total;
    if gated_rows < MIN_COMPARED_ROWS {
        fails.push(format!("gated rows {gated_rows} (compared {compared_rows} - near tie {near_tie_total}) < {MIN_COMPARED_ROWS}"));
    }
    assert!(fails.is_empty(), "{fails:?}");
    assert!(class_equal && r2r_ok && thresh_ok && argmax_ok);
    let starts_txt = starts.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
    let differs_txt = dpas_differs_all.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
    let dev_txt = maxdev_per_start.iter().map(|s| format!("{s:.4}")).collect::<Vec<_>>().join(",");
    println!(
        "MG-DPAS-ROWS starts={starts_txt} rows={rows_a} class_equal={class_equal} r2r={r2r_ok} thresh_equal={thresh_ok} maxdev={maxdev_all:.4} near_tie_rows={near_tie_total} compared_rows={compared_rows} argmax={argmax_ok} dpas_differs={differs_txt} maxdev_per_start={dev_txt}"
    );
}

/// Prefill `ids` in chunks of `chunk` (taps into `thc`, offset = chunk start); returns the last chunk's logits.
fn chunked_prefill(gpu: &GpuDevice, weights: &ModelWeights, ids: &[u32], chunk: usize, thc: &laiath_kernels::gpu::DeviceBuffer<u16>) -> Vec<f32> {
    let (mut sess, mut cache) = empty_session(gpu, weights, ids.len());
    let mut last = Vec::new();
    for c in 0..ids.len() / chunk {
        let start = c * chunk;
        set_extract_layers_gpu_bf16(&TAP_LAYERS, thc.as_ptr() as *mut u16, start);
        let part = &ids[start..start + chunk];
        let p = if c == 0 {
            prefill_with_cache_muse_glimmer(weights, part, &mut sess, gpu, Some(&mut cache))
        } else {
            prefill_from_pos_muse_glimmer(weights, part, &mut sess, gpu, Some(&mut cache), start)
        };
        clear_extract_layers();
        last = p.expect("chunk prefill").logits;
    }
    last
}

fn read_bf16(buf: &laiath_kernels::gpu::DeviceBuffer<u16>) -> Vec<f32> {
    let mut host = vec![0u16; buf.len()];
    buf.copy_to_host(&mut host).expect("tap copy_to_host");
    host.into_iter().map(|u| f32::from_bits((u as u32) << 16)).collect()
}

/// max over (row, tap layer) of max|a - b| / max(max|b|, 1e-6).
fn tap_maxdiff(a: &[f32], b: &[f32], rows: std::ops::Range<usize>, hidden: usize) -> f32 {
    let stride = TAP_LAYERS.len() * hidden;
    let mut worst = 0.0f32;
    for row in rows {
        for li in 0..TAP_LAYERS.len() {
            let o = row * stride + li * hidden;
            let (sa, sb) = (&a[o..o + hidden], &b[o..o + hidden]);
            // A NaN or infinite element on either side fails the row (f32::max would drop a NaN).
            let d = sa.iter().zip(sb).map(|(x, y)| (x - y).abs()).fold(0.0f32, |m, v| if v.is_finite() { m.max(v) } else { f32::INFINITY });
            let bad_side = sa.iter().chain(sb).any(|v| !v.is_finite());
            let scale = sb.iter().map(|y| y.abs()).fold(0.0f32, f32::max).max(1e-6);
            let rel = if d.is_finite() && !bad_side { d / scale } else { f32::INFINITY };
            worst = worst.max(rel);
        }
    }
    worst
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="server-bound", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn muse_taps_verify_equal_prefill() {
    let (gpu, weights) = load();
    let hidden = weights.hidden_size;
    let n_extract = TAP_LAYERS.len();
    let stride = n_extract * hidden;

    // Part 1: taps of a width-16 verify equal the taps of a prefill over the same 80 tokens (rows 64..80).
    let tokens: Vec<u32> = PROMPT_A.iter().chain(&PROMPT_B[..MAX_M]).copied().collect();
    let rows = tokens.len();
    let thc_v = alloc_thc_gpu_bf16(n_extract, hidden, rows, &gpu).expect("alloc thc_v");
    let thc_p = alloc_thc_gpu_bf16(n_extract, hidden, rows, &gpu).expect("alloc thc_p");
    {
        let (mut sess, mut cache) = empty_session(&gpu, &weights, rows);
        prefill_with_cache_muse_glimmer(&weights, &PROMPT_A, &mut sess, &gpu, Some(&mut cache)).expect("prefill A");
        set_extract_layers_gpu_bf16(&TAP_LAYERS, thc_v.as_ptr() as *mut u16, PROMPT_A.len());
        let v = verify_muse_glimmer_logits(&weights, &tokens[PROMPT_A.len()..], &mut sess, &gpu, &mut cache, MgVerifyOpts::EXACT);
        clear_extract_layers();
        v.expect("verify");
    }
    {
        let (mut sess, mut cache) = empty_session(&gpu, &weights, rows);
        set_extract_layers_gpu_bf16(&TAP_LAYERS, thc_p.as_ptr() as *mut u16, 0);
        let p = prefill_with_cache_muse_glimmer(&weights, &tokens, &mut sess, &gpu, Some(&mut cache));
        clear_extract_layers();
        p.expect("prefill taps");
    }
    let (tv, tp) = (read_bf16(&thc_v), read_bf16(&thc_p));
    assert_eq!(tv.len(), rows * stride);
    let verify_diff = tap_maxdiff(&tv, &tp, PROMPT_A.len()..rows, hidden);
    println!("MS20 taps layers=[1,13,25,37,49] maxdiff={verify_diff:.5} tol={TAP_REL_TOL} ok={}", verify_diff <= TAP_REL_TOL);

    // Part 2: 256 ids prefilled in chunks. Chunked vs one-shot prefill is judged on the greedy token (model-forward
    // contract 5.6): 4 x 64 chunks must give the same last-row argmax within the cap; 2 x 128 chunks must place every
    // tap row like the single-chunk prefill (tap placement at chunk offset 128).
    let long: Vec<u32> = PROMPT_A.iter().chain(&PROMPT_B).chain(&PROMPT_B).chain(&PROMPT_A).copied().collect();
    assert_eq!(long.len(), 256);
    let thc_one = alloc_thc_gpu_bf16(n_extract, hidden, long.len(), &gpu).expect("alloc thc_one");
    let thc_64 = alloc_thc_gpu_bf16(n_extract, hidden, long.len(), &gpu).expect("alloc thc_64");
    let thc_128 = alloc_thc_gpu_bf16(n_extract, hidden, long.len(), &gpu).expect("alloc thc_128");
    let one_logits = {
        let (mut sess, mut cache) = empty_session(&gpu, &weights, long.len());
        set_extract_layers_gpu_bf16(&TAP_LAYERS, thc_one.as_ptr() as *mut u16, 0);
        let p = prefill_with_cache_muse_glimmer(&weights, &long, &mut sess, &gpu, Some(&mut cache));
        clear_extract_layers();
        p.expect("single-chunk prefill").logits
    };
    assert!(top_and_margin(&one_logits).1 > NEAR_TIE_MARGIN, "chunked reference row is a near tie");
    let c64 = chunked_prefill(&gpu, &weights, &long, 64, &thc_64);
    let c128 = chunked_prefill(&gpu, &weights, &long, 128, &thc_128);
    let t1 = read_bf16(&thc_one);
    let tap64 = tap_maxdiff(&t1, &read_bf16(&thc_64), 0..long.len(), hidden);
    let tap128 = tap_maxdiff(&t1, &read_bf16(&thc_128), 0..long.len(), hidden);
    let last_top_equal = argmax(&c64) == argmax(&one_logits);
    let last_maxdev = c64.iter().zip(&one_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, |x, y| if y.is_nan() { f32::INFINITY } else { x.max(y) });
    println!(
        "MS20 chunked-logits chunks=4 last_top_equal={last_top_equal} last_maxdev={last_maxdev:.4} cap={CAP} taps_maxdiff_info={tap64:.5} ok={}",
        last_top_equal && last_maxdev <= CAP
    );
    println!("MS20 taps chunked chunks=2 maxdiff={tap128:.5} tol={TAP_REL_TOL} ok={}", tap128 <= TAP_REL_TOL);

    assert!(verify_diff <= TAP_REL_TOL, "verify taps differ from prefill taps: {verify_diff} > {TAP_REL_TOL}");
    assert!(last_top_equal, "4x64 chunked last-row argmax differs");
    assert!(last_maxdev <= CAP, "4x64 chunked last-row logits maxdev {last_maxdev} > cap {CAP}");
    assert!(tap128 <= TAP_REL_TOL, "2x128 chunked taps differ: {tap128} > {TAP_REL_TOL}");
}
