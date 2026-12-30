// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

use std::cmp::Ordering;

/// Configuration for the generate loop.
pub struct GenerateConfig {
    /// Maximum number of new tokens to generate (not counting the prompt).
    pub max_new_tokens: usize,
    /// Stop on EOS token. Default: true.
    pub stop_on_eos: bool,
    /// Presence penalty (subtracted once per unique token in history). 0.0 = no-op.
    pub presence_penalty: f32,
    /// Frequency penalty (subtracted per occurrence in history). 0.0 = no-op.
    pub frequency_penalty: f32,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            stop_on_eos: true,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

/// Per-step sampling parameters. A derived view over the relevant subset of
/// [`GenerateConfig`] used by the per-token sampling path.
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl SamplingParams {
    /// Returns true when both penalties are zero (apply_penalties is a no-op).
    pub fn penalties_are_noop(&self) -> bool {
        self.presence_penalty == 0.0 && self.frequency_penalty == 0.0
    }
}

impl From<&GenerateConfig> for SamplingParams {
    fn from(cfg: &GenerateConfig) -> Self {
        // GenerateConfig does not carry temperature/top_p/top_k directly —
        // those are caller-supplied per-step. The conversion preserves the
        // penalty subset and fills sampling fields with neutral defaults
        // (greedy / no truncation). Callers that want top-p sampling should
        // override these fields after the conversion.
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: cfg.presence_penalty,
            frequency_penalty: cfg.frequency_penalty,
        }
    }
}

/// Apply OpenAI-style presence + frequency penalties to `logits` in place.
///
/// - `presence`: subtracted once per UNIQUE token id present in `history`.
/// - `frequency`: subtracted once per OCCURRENCE of a token id in `history`
///   (so a token appearing N times has `frequency * N` subtracted).
///
/// No-op when both penalties are 0.0 or `history` is empty.
pub fn apply_penalties(logits: &mut [f32], history: &[u32], presence: f32, frequency: f32) {
    if (presence == 0.0 && frequency == 0.0) || history.is_empty() {
        return;
    }
    // Count occurrences per token id. Use a small hashmap to avoid scaling
    // with vocab size.
    use std::collections::HashMap;
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &t in history {
        *counts.entry(t).or_insert(0) += 1;
    }
    for (tok, count) in counts {
        let idx = tok as usize;
        if let Some(slot) = logits.get_mut(idx) {
            // presence: once per unique token; frequency: scaled by count.
            *slot -= presence + frequency * (count as f32);
        }
    }
}

/// Return the index of the maximum value in a float slice.
pub fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(best_i, best_v), (i, &v)| {
            if v > best_v { (i, v) } else { (best_i, best_v) }
        })
        .0 as u32
}

/// Compute the full-vocab log-sum-exp normalizer and the descending top-`k`
/// `(token_id, logprob)` pairs over `logits` (issue #512 streaming logprobs).
///
/// Returns `(logsumexp, top)` where:
///   - `logsumexp = max + ln(sum_j exp(logit_j - max))` — any token's logprob
///     is `logits[id] - logsumexp`.
///   - `top[j] = (id, logits[id] - logsumexp)`, sorted by logit descending with
///     ties broken by lower index (matches the GPU kernel + argmax tie-break).
///
/// Used both for the temperature>0 host slow path and as the CPU reference for
/// the `laiath_logprobs_topk_rows` kernel test.
pub fn log_softmax_topk(logits: &[f32], k: usize) -> (f32, Vec<(u32, f32)>) {
    if logits.is_empty() {
        return (f32::NEG_INFINITY, Vec::new());
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for &v in logits {
        if v != f32::NEG_INFINITY {
            sum += (v - max_val).exp();
        }
    }
    let logsumexp = max_val + sum.ln();
    // `logprobs: true` without `top_logprobs` (k = 0) still needs the normalizer
    // for the chosen token's logprob.
    if k == 0 {
        return (logsumexp, Vec::new());
    }

    let kk = k.min(logits.len());
    // Order: logit desc, then index asc (lower index wins ties). The index makes it a total order on non-NaN logits,
    // so the k best under it are the first k of a full sort. A full sort of a ~248k vocabulary row cost about 15 ms
    // per row on the host (DFlash2 greedy + logprobs verify rows); one pass keeping the k best costs about 0.5 ms.
    let cmp = |a: &(f32, u32), b: &(f32, u32)| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then(a.1.cmp(&b.1))
    };
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(kk.min(TOPK_STREAM_MAX) + 1);
    if kk <= TOPK_STREAM_MAX {
        for (i, &v) in logits.iter().enumerate() {
            let e = (v, i as u32);
            if best.len() == kk && cmp(&e, &best[kk - 1]) != Ordering::Less {
                continue;
            }
            let at = best.partition_point(|t| cmp(t, &e) == Ordering::Less);
            best.insert(at, e);
            best.truncate(kk);
        }
    } else {
        best = logits.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
        if kk < best.len() {
            best.select_nth_unstable_by(kk, cmp);
            best.truncate(kk);
        }
        best.sort_by(cmp);
    }
    let top = best.iter().map(|&(v, id)| (id, v - logsumexp)).collect();
    (logsumexp, top)
}

/// Largest `k` [`log_softmax_topk`] selects in one pass with a sorted buffer (the API caps `top_logprobs` at 20);
/// a larger `k` partitions a copy of the row instead.
const TOPK_STREAM_MAX: usize = 64;

/// Sample from logits using temperature + top-p (nucleus) sampling.
///
/// Qwen3.5 recommended:
///   thinking:     temperature=0.6, top_p=0.95, top_k=20, min_p=0.0
///   non-thinking: temperature=0.7, top_p=0.8,  top_k=20, min_p=0.0
pub fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, top_k: usize) -> u32 {
    sample_top_p_with_rand(logits, temperature, top_p, top_k, simple_rand_f32())
}

/// One xorshift64 step on a caller-owned state: returns the new state and a uniform f32 in [0, 1).
/// Used for per-request seeded sampling (`seed` in the OpenAI / vLLM API): the same seed and the same
/// logits sequence give the same tokens. `state` must be non-zero.
pub fn xorshift64_f32(state: u64) -> (u64, f32) {
    let mut x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    // Top 24 bits -> [0, 1).
    (x, ((x >> 40) as f32) / ((1u64 << 24) as f32))
}

/// Size of the exact top-N try of the nucleus select (plan 34.20.3a Host cost).
const NUCLEUS_TRY: usize = 1024;

/// Packed total-order key, ascending = (p desc, id asc) = the stable full-sort order of an index-ordered list.
/// Valid only for finite p >= 0 (never -0.0), i.e. inside the try-branch guard: then `p.to_bits()` is monotone in p.
fn nucleus_k64(x: &(f32, u32)) -> u64 {
    (((!x.0.to_bits()) as u64) << 32) | x.1 as u64
}

/// Below this length [`sort_prob_desc_stable`] uses the comparison sort (same order, less fixed cost).
const RADIX_MIN: usize = 2048;

/// Stable sort by probability descending: the order of `sort_by(|a, b| b.0.partial_cmp(&a.0))`, equal p keep
/// their input order. Valid only for finite p >= +0.0 (never -0.0, never NaN): then `!p.to_bits()` ascends as p
/// descends. LSD radix on that 32-bit key, 3 passes of 11 bits (a pass whose digit is the same for every entry is
/// skipped); each pass is stable, so the whole sort is. A full vocabulary row costs about a quarter of `sort_by`.
fn sort_prob_desc_stable(v: &mut Vec<(f32, u32)>) {
    let n = v.len();
    if n < RADIX_MIN {
        v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        return;
    }
    const BITS: u32 = 11;
    const BUCKETS: usize = 1 << BITS;
    const MASK: u32 = (BUCKETS as u32) - 1;
    let key = |e: &(f32, u32)| !e.0.to_bits();
    let mut hist = [[0usize; BUCKETS]; 3];
    for e in v.iter() {
        let k = key(e);
        hist[0][(k & MASK) as usize] += 1;
        hist[1][((k >> BITS) & MASK) as usize] += 1;
        hist[2][((k >> (2 * BITS)) & MASK) as usize] += 1;
    }
    let mut buf: Vec<(f32, u32)> = Vec::new();
    for (pass, h) in hist.iter_mut().enumerate() {
        if h.iter().any(|&c| c == n) {
            continue; // one digit for every entry: the pass would not move anything
        }
        let mut start = 0usize;
        for c in h.iter_mut() {
            let t = *c;
            *c = start;
            start += t;
        }
        if buf.len() != n {
            buf = vec![(0.0f32, 0u32); n];
        }
        let shift = pass as u32 * BITS;
        for e in v.iter() {
            let b = ((key(e) >> shift) & MASK) as usize;
            buf[h[b]] = *e;
            h[b] += 1;
        }
        std::mem::swap(v, &mut buf);
    }
}

/// Cumulative top-p cutoff over an already sorted list: `Some(i + 1)` at the first `i` with `cum >= top_p`.
fn cum_cutoff(sorted: &[(f32, u32)], top_p: f32) -> Option<usize> {
    let mut cum = 0.0f32;
    for (i, &(p, _)) in sorted.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            return Some(i + 1);
        }
    }
    None
}

/// Steps 1-6 of the sampler: the truncated, renormalised candidate list in descending probability order.
fn nucleus_candidates(logits: &[f32], temperature: f32, top_p: f32, top_k: usize) -> Vec<(f32, u32)> {
    // 1. Apply temperature
    let inv_t = 1.0 / temperature;
    let mut scored: Vec<(f32, u32)> = logits.iter().enumerate()
        .map(|(i, &v)| (v * inv_t, i as u32))
        .collect();

    // 2. Top-K: keep only the top_k highest scoring tokens
    let full_vocab = !(top_k > 0 && top_k < scored.len());
    if !full_vocab {
        scored.select_nth_unstable_by(top_k, |a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        scored.truncate(top_k);
    }

    // 3. Softmax over candidates (in place: the same per-element exp and the same sequential sum as a new list)
    let max_val = scored.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max);
    for e in &mut scored {
        e.0 = (e.0 - max_val).exp();
    }
    let mut probs = scored;
    let sum: f32 = probs.iter().map(|x| x.0).sum();
    for p in &mut probs {
        p.0 /= sum;
    }
    // A finite positive sum means no NaN term, and exp >= +0.0, so every p is a finite value >= +0.0 (never -0.0):
    // `p.to_bits()` is then monotone in p and the radix key orders exactly as `partial_cmp`. Any NaN term makes the
    // sum NaN (and every p NaN): that row keeps the comparison sort.
    let radix_ok = sum.is_finite() && sum > 0.0;

    // 4./5. Sort by probability descending, then Top-P: the smallest prefix whose cumulative probability >= top_p.
    // top_k == 0 (full vocab) and top_p < 1.0: one exact top-N try (select N by the total key, sort them, run the
    // cumulative loop); a cutoff inside N is bit-identical to the full sort, a miss runs the full sort (no doubling).
    // top_p >= 1.0 keeps the full sort: the f32 cumulative sum stalls below 1.0, the cutoff is `len`, and `sum2`
    // needs the full sorted order. A NaN sum keeps the full sort too (the key is not a total order there).
    let mut cutoff = None;
    if full_vocab && top_p < 1.0 && radix_ok && probs.len() > NUCLEUS_TRY {
        probs.select_nth_unstable_by_key(NUCLEUS_TRY - 1, nucleus_k64);
        probs[..NUCLEUS_TRY].sort_unstable_by_key(nucleus_k64);
        cutoff = cum_cutoff(&probs[..NUCLEUS_TRY], top_p);
        if cutoff.is_none() {
            // Full vocabulary: ids are exactly 0..len, so a scatter by id restores the index order the select
            // permuted; the stable radix sort of an index-ordered list is the (p desc, id asc) order of the key.
            let mut by_id = vec![(0.0f32, 0u32); probs.len()];
            for &e in &probs {
                by_id[e.1 as usize] = e;
            }
            probs = by_id;
            sort_prob_desc_stable(&mut probs);
        }
    } else if radix_ok {
        sort_prob_desc_stable(&mut probs);
    } else {
        probs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    }
    let cutoff = match cutoff {
        Some(c) => c,
        None => cum_cutoff(&probs, top_p).unwrap_or(probs.len()),
    };
    probs.truncate(cutoff);

    // 6. Re-normalize
    let sum2: f32 = probs.iter().map(|x| x.0).sum();
    for p in &mut probs {
        p.0 /= sum2;
    }
    probs
}

/// [`sample_top_p`] with the uniform random number supplied by the caller (for seeded sampling).
pub fn sample_top_p_with_rand(logits: &[f32], temperature: f32, top_p: f32, top_k: usize, rand01: f32) -> u32 {
    let probs = nucleus_candidates(logits, temperature, top_p, top_k);

    // 7. Sample from the distribution
    let r: f32 = rand01;
    let mut acc = 0.0f32;
    for &(p, id) in &probs {
        acc += p;
        if r < acc {
            return id;
        }
    }
    probs.last().map(|x| x.1).unwrap_or(0)
}

/// The shared row sampler of the AR path and the MTP sampled-verify path (state.rs `sample_logits` TopP arm):
/// penalties over `history` (when not a no-op), then one draw: a seeded request (`*rng_state != 0`) takes one
/// `xorshift64_f32` step and `sample_top_p_with_rand`, an unseeded one `sample_top_p`. `logits` is modified.
pub fn sample_row(params: &SamplingParams, logits: &mut [f32], history: &[u32], rng_state: &mut u64) -> u32 {
    if !params.penalties_are_noop() {
        apply_penalties(logits, history, params.presence_penalty, params.frequency_penalty);
    }
    if *rng_state != 0 {
        // Seeded request: draw from the per-request RNG (reproducible for equal logits).
        let (next, r) = xorshift64_f32(*rng_state);
        *rng_state = next;
        sample_top_p_with_rand(logits, params.temperature, params.top_p, params.top_k, r)
    } else {
        sample_top_p(logits, params.temperature, params.top_p, params.top_k)
    }
}

/// Probability that [`sample_row`] returns `tok` for `logits` and `history` (same transforms, no draw).
pub fn row_prob(params: &SamplingParams, logits: &[f32], history: &[u32], tok: u32) -> f64 {
    let mut l = logits.to_vec();
    if !params.penalties_are_noop() {
        apply_penalties(&mut l, history, params.presence_penalty, params.frequency_penalty);
    }
    nucleus_candidates(&l, params.temperature, params.top_p, params.top_k)
        .iter()
        .find(|&&(_, id)| id == tok)
        .map(|&(p, _)| p as f64)
        .unwrap_or(0.0)
}

/// Logprobs of one sampled or chosen token, taken from its host logits row.
#[derive(Debug, Clone, PartialEq)]
pub struct RowLogprobs {
    pub chosen_logprob: f32,
    /// Finite `(token_id, logprob)` alternatives, best first.
    pub top: Vec<(u32, f32)>,
}

/// The AR logprob block: logprob of `chosen` (`-inf` when out of range) and the top `k` finite alternatives.
/// Pass the row as [`sample_row`] left it (masked and penalised; temperature is not applied to it).
pub fn row_logprobs(logits: &[f32], chosen: u32, k: usize) -> RowLogprobs {
    let (logsumexp, mut top) = log_softmax_topk(logits, k);
    let chosen_logprob = logits
        .get(chosen as usize)
        .map(|&l| l - logsumexp)
        .unwrap_or(f32::NEG_INFINITY);
    top.truncate(k);
    // Masked (-inf) entries are not alternatives.
    top.retain(|&(_, lp)| lp.is_finite());
    RowLogprobs { chosen_logprob, top }
}

/// Result of [`sampled_accept`].
#[derive(Debug, Clone, PartialEq)]
pub struct SampledRun {
    /// The drawn tokens: the accepted drafts followed by the bonus token.
    pub tokens: Vec<u32>,
    /// Number of drafts the draws reproduced.
    pub accepted: usize,
    /// One entry per drawn token when logprobs were asked for, else empty.
    pub logprobs: Vec<RowLogprobs>,
}

impl SampledRun {
    /// `(accept length, bonus token)` of a well-formed run: exactly one token past the accepted prefix, and not the
    /// `u32::MAX` padding value. A speculative path reads both from here only and treats `None` as an error.
    pub fn accepted_bonus(&self) -> Option<(usize, u32)> {
        if self.tokens.len() != self.accepted + 1 {
            return None;
        }
        let bonus = self.tokens[self.accepted];
        (bonus != u32::MAX).then_some((self.accepted, bonus))
    }
}

/// Speculative accept for a sampled request. `rows` holds `m` host rows of `vocab` logits, row `i` predicting the
/// token after `drafts[..i]`, with `drafts.len() == m - 1`. Each row is drawn as AR would draw it (`pre_mask(i, row)`,
/// then [`sample_row`] with `history ++` the tokens drawn so far) until a draw differs from its draft or the rows end,
/// so a seeded request advances its RNG once per returned token. `logprobs: Some(k)` records [`row_logprobs`] of
/// every drawn token (`k` may be 0: chosen only). The rows are modified in place.
///
/// Reuse before new: no sampled accept existed (every speculative accept is an argmax prefix match). The draw and
/// the logprobs reuse `sample_top_p_with_rand`, `xorshift64_f32`, `apply_penalties` and `log_softmax_topk` unchanged.
#[allow(clippy::too_many_arguments)]
pub fn sampled_accept(
    rows: &mut [f32],
    vocab: usize,
    drafts: &[u32],
    p: &SamplingParams,
    history: &[u32],
    rng_state: &mut u64,
    logprobs: Option<usize>,
    pre_mask: &mut dyn FnMut(usize, &mut [f32]),
) -> SampledRun {
    debug_assert_eq!(rows.len(), (drafts.len() + 1) * vocab, "rows must be (drafts + 1) x vocab");
    let mut seen = history.to_vec();
    let mut tokens = Vec::with_capacity(drafts.len() + 1);
    let mut row_lps = Vec::new();
    for (i, row) in rows.chunks_exact_mut(vocab).enumerate() {
        pre_mask(i, row);
        let tok = sample_row(p, row, &seen, rng_state);
        if let Some(k) = logprobs {
            row_lps.push(row_logprobs(row, tok, k));
        }
        tokens.push(tok);
        seen.push(tok);
        if drafts.get(i) != Some(&tok) {
            break;
        }
    }
    let accepted = tokens.len().saturating_sub(1);
    SampledRun { tokens, accepted, logprobs: row_lps }
}

/// Simple pseudo-random f32 in [0, 1) using thread-local state.
fn simple_rand_f32() -> f32 {
    use std::cell::Cell;
    thread_local! {
        static STATE: Cell<u64> = Cell::new(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos() as u64
        );
    }
    STATE.with(|s| {
        // xorshift64
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        (x >> 40) as f32 / (1u64 << 24) as f32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn seeded_sampling_is_reproducible_and_seed_dependent() {
        let logits: Vec<f32> = (0..64).map(|i| ((i * 7919) % 13) as f32 * 0.3).collect();
        let run = |seed: u64| {
            let mut st = seed;
            (0..32)
                .map(|_| {
                    let (n, r) = xorshift64_f32(st);
                    st = n;
                    assert!((0.0..1.0).contains(&r));
                    sample_top_p_with_rand(&logits, 1.0, 1.0, 0, r)
                })
                .collect::<Vec<u32>>()
        };
        assert_eq!(run(12345), run(12345), "same seed -> same tokens");
        assert_ne!(run(12345), run(54321), "different seeds -> different draws");
    }

    #[test]
    fn log_softmax_topk_matches_manual() {
        // logits = [1, 3, 2, 0]; k=2.
        let logits = [1.0f32, 3.0, 2.0, 0.0];
        let (lse, top) = log_softmax_topk(&logits, 2);

        // Manual log-sum-exp.
        let max = 3.0f32;
        let sum = (1.0f32 - max).exp()
            + (3.0 - max).exp()
            + (2.0 - max).exp()
            + (0.0 - max).exp();
        let expected_lse = max + sum.ln();
        assert!((lse - expected_lse).abs() < 1e-5, "lse {lse} vs {expected_lse}");

        // Top-2 by logit desc: id 1 (3.0), id 2 (2.0).
        assert_eq!(top[0].0, 1);
        assert_eq!(top[1].0, 2);
        assert!((top[0].1 - (3.0 - expected_lse)).abs() < 1e-5);
        assert!((top[1].1 - (2.0 - expected_lse)).abs() < 1e-5);
        // Logprob = log of softmax prob, so it must be <= 0.
        assert!(top[0].1 <= 0.0 && top[1].1 <= 0.0);
    }

    #[test]
    fn log_softmax_topk_tie_break_lower_index() {
        // Equal top logits at ids 0 and 2 — lower index wins.
        let logits = [5.0f32, 1.0, 5.0];
        let (_lse, top) = log_softmax_topk(&logits, 2);
        assert_eq!(top[0].0, 0, "tie → lower index first");
        assert_eq!(top[1].0, 2);
    }

    #[test]
    fn log_softmax_topk_k_exceeds_len() {
        let logits = [1.0f32, 2.0];
        let (_lse, top) = log_softmax_topk(&logits, 10);
        assert_eq!(top.len(), 2, "k clamped to vocab size");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn log_softmax_topk_equals_full_sort() {
        // The top-k selection must return exactly the first k of the full index-tagged sort it replaced, ties
        // (lower index first) and -inf entries included, on both the one-pass (k <= 64) and the partition arm.
        fn full_sort(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
            let mut s: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
            s.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(a.1.cmp(&b.1)));
            s.into_iter().take(k).map(|(v, id)| (id, v)).collect()
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for row in 0..12 {
            let n = 1 + row * 997;
            let logits: Vec<f32> = (0..n)
                .map(|i| {
                    let (next, r) = xorshift64_f32(state);
                    state = next;
                    match row % 4 {
                        0 => (r * 8.0).round() / 2.0, // many ties
                        1 if i % 3 == 0 => f32::NEG_INFINITY,
                        2 => 1.0, // all equal
                        _ => r * 30.0 - 15.0,
                    }
                })
                .collect();
            for k in [1usize, 3, 20, 64, 65, 200] {
                let (lse, top) = log_softmax_topk(&logits, k);
                let want: Vec<(u32, f32)> =
                    full_sort(&logits, k).into_iter().map(|(id, v)| (id, v - lse)).collect();
                assert_eq!(top.len(), want.len(), "row {row} k {k}");
                for (got, want) in top.iter().zip(&want) {
                    assert!(got.0 == want.0 && got.1.to_bits() == want.1.to_bits(), "row {row} k {k}: {got:?} vs {want:?}");
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn log_softmax_topk_k_zero_keeps_normalizer() {
        // V14a: logprobs=true with no top_logprobs (k = 0) emitted a null first-token logprob.
        let logits = [1.0f32, 3.0, 2.0, 0.0];
        let (lse, top) = log_softmax_topk(&logits, 0);
        let (lse2, _) = log_softmax_topk(&logits, 2);
        assert!(top.is_empty());
        assert!(lse.is_finite() && (lse - lse2).abs() < 1e-6, "lse {lse} vs {lse2}");
        assert!((logits[1] - lse) <= 0.0);
    }

    mod __laiath_dump {
        laiath_test_meta::dump_meta_test!();
    }
}

#[cfg(test)]
mod cov_tests {
    // WP27a wave-2 (V15 fn rows apply_penalties, xorshift64_f32); pure host.
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp27a_apply_penalties_presence_and_frequency() {
        let mut logits = vec![1.0f32; 5];
        // token 2 twice, token 3 once, token 99 out of range (ignored).
        apply_penalties(&mut logits, &[2, 2, 3, 99], 0.5, 0.25);
        assert_eq!(logits, vec![1.0, 1.0, 1.0 - (0.5 + 0.25 * 2.0), 1.0 - (0.5 + 0.25), 1.0]);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp27a_apply_penalties_noop_cases() {
        let mut logits = vec![0.5f32, 1.5];
        apply_penalties(&mut logits, &[0, 1], 0.0, 0.0);
        assert_eq!(logits, vec![0.5, 1.5]);
        apply_penalties(&mut logits, &[], 1.0, 1.0);
        assert_eq!(logits, vec![0.5, 1.5]);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp27a_xorshift64_known_step() {
        // state 1: x ^= x<<13 -> 8193; x ^= x>>7 -> 8257; x ^= x<<17 -> 8257 + (8257<<17).
        let (s, r) = xorshift64_f32(1);
        assert_eq!(s, 8257u64 + (8257u64 << 17));
        assert_eq!(r, 0.0); // top 24 bits of a < 2^40 state are zero
        let (s2, r2) = xorshift64_f32(0x9E37_79B9_7F4A_7C15);
        assert_ne!(s2, 0x9E37_79B9_7F4A_7C15);
        assert!((0.0..1.0).contains(&r2));
        assert_eq!(xorshift64_f32(0x9E37_79B9_7F4A_7C15), (s2, r2));
    }
}

#[cfg(test)]
mod nucleus_tests {
    // WP-S1q32h U3: the exact nucleus select vs a frozen copy of the HEAD body; shared row sampler.
    use super::*;
    use std::time::Instant;

    /// Frozen copy of `sample_top_p_with_rand` at HEAD (before WP-S1q32h): the reference for bit-identity.
    fn head_sample(logits: &[f32], temperature: f32, top_p: f32, top_k: usize, rand01: f32) -> u32 {
        let inv_t = 1.0 / temperature;
        let mut scored: Vec<(f32, u32)> = logits.iter().enumerate()
            .map(|(i, &v)| (v * inv_t, i as u32))
            .collect();
        if top_k > 0 && top_k < scored.len() {
            scored.select_nth_unstable_by(top_k, |a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            scored.truncate(top_k);
        }
        let max_val = scored.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(f32, u32)> = scored.iter()
            .map(|&(s, id)| ((s - max_val).exp(), id))
            .collect();
        let sum: f32 = probs.iter().map(|x| x.0).sum();
        for p in &mut probs {
            p.0 /= sum;
        }
        probs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (i, &(p, _)) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = i + 1;
                break;
            }
        }
        probs.truncate(cutoff);
        let sum2: f32 = probs.iter().map(|x| x.0).sum();
        for p in &mut probs {
            p.0 /= sum2;
        }
        let r: f32 = rand01;
        let mut acc = 0.0f32;
        for &(p, id) in &probs {
            acc += p;
            if r < acc {
                return id;
            }
        }
        probs.last().map(|x| x.1).unwrap_or(0)
    }

    /// Frozen HEAD body up to the renormalised candidate list.
    fn head_candidates(logits: &[f32], temperature: f32, top_p: f32, top_k: usize) -> Vec<(f32, u32)> {
        let inv_t = 1.0 / temperature;
        let mut scored: Vec<(f32, u32)> = logits.iter().enumerate()
            .map(|(i, &v)| (v * inv_t, i as u32))
            .collect();
        if top_k > 0 && top_k < scored.len() {
            scored.select_nth_unstable_by(top_k, |a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            scored.truncate(top_k);
        }
        let max_val = scored.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(f32, u32)> = scored.iter()
            .map(|&(s, id)| ((s - max_val).exp(), id))
            .collect();
        let sum: f32 = probs.iter().map(|x| x.0).sum();
        for p in &mut probs {
            p.0 /= sum;
        }
        probs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (i, &(p, _)) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = i + 1;
                break;
            }
        }
        probs.truncate(cutoff);
        let sum2: f32 = probs.iter().map(|x| x.0).sum();
        for p in &mut probs {
            p.0 /= sum2;
        }
        probs
    }

    /// Candidate lists equal bit for bit by `(p.to_bits(), id)`.
    fn assert_list_eq(logits: &[f32], t: f32, top_p: f32, top_k: usize, what: &str) {
        let new = nucleus_candidates(logits, t, top_p, top_k);
        let head = head_candidates(logits, t, top_p, top_k);
        assert_eq!(new.len(), head.len(), "{what}: list length T={t} top_p={top_p} top_k={top_k}");
        for (i, (a, b)) in new.iter().zip(head.iter()).enumerate() {
            assert!(
                a.0.to_bits() == b.0.to_bits() && a.1 == b.1,
                "{what}: list entry {i} new={a:?} head={b:?} T={t} top_p={top_p} top_k={top_k}"
            );
        }
    }

    /// HEAD's sorted, normalised probability list for a full-vocab row (top_k 0).
    fn head_sorted(logits: &[f32], temperature: f32) -> Vec<(f32, u32)> {
        let inv_t = 1.0 / temperature;
        let max_val = logits.iter().map(|&v| v * inv_t).fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(f32, u32)> = logits.iter().enumerate().map(|(i, &v)| (((v * inv_t) - max_val).exp(), i as u32)).collect();
        let sum: f32 = probs.iter().map(|x| x.0).sum();
        for p in &mut probs {
            p.0 /= sum;
        }
        probs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        probs
    }

    /// HEAD's cutoff (number of kept candidates) for a row.
    fn head_cutoff(logits: &[f32], temperature: f32, top_p: f32) -> usize {
        let probs = head_sorted(logits, temperature);
        let mut cum = 0.0f32;
        for (i, &(p, _)) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                return i + 1;
            }
        }
        probs.len()
    }

    /// The f32 cumulative probability HEAD holds after `rank` candidates (the top_p that cuts at `rank`).
    fn head_cum_at(logits: &[f32], temperature: f32, rank: usize) -> f32 {
        let mut cum = 0.0f32;
        for &(p, _) in head_sorted(logits, temperature).iter().take(rank) {
            cum += p;
        }
        cum
    }

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32) / ((1u64 << 24) as f32)
    }

    const V: usize = 248_320;

    fn random_row(n: usize, seed: u64, spread: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| (lcg(&mut s) + lcg(&mut s) + lcg(&mut s) - 1.5) * spread).collect()
    }

    /// `top` distinct logits (10 - 0.002 i) on scattered ids, then `group` equal logits on scattered ids, the rest -30.
    fn straddle_row(top: usize, group: usize) -> Vec<f32> {
        let mut l = vec![-30.0f32; V];
        for i in 0..top + group {
            let id = (i * 7919) % V;
            l[id] = if i < top { 10.0 - 0.002 * i as f32 } else { 10.0 - 0.002 * top as f32 };
        }
        l
    }

    fn rands(n: usize) -> Vec<f32> {
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        let mut v = vec![0.0f32, 1.0 - 1.0 / (1u64 << 24) as f32];
        for _ in 0..n {
            let (s, r) = xorshift64_f32(st);
            st = s;
            v.push(r);
        }
        v
    }

    /// Equal ids new vs HEAD for every rand; returns the number of comparisons.
    fn check(logits: &[f32], t: f32, top_p: f32, top_k: usize, rs: &[f32], what: &str) -> usize {
        assert_list_eq(logits, t, top_p, top_k, what);
        for &r in rs {
            assert_eq!(
                sample_top_p_with_rand(logits, t, top_p, top_k, r),
                head_sample(logits, t, top_p, top_k, r),
                "{what}: T={t} top_p={top_p} top_k={top_k} r={r}"
            );
        }
        rs.len()
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn nucleus_small_rows_equal_head() {
        // 8 fixed rows; the lengths straddle the top-N try size (<= 1024 keeps the full sort, above it tries N).
        let lens = [5usize, 64, 300, 1024, 1025, 1500, 3000, 5000];
        let mut total = 0usize;
        for (ri, &n) in lens.iter().enumerate() {
            let mut row = random_row(n, 11 + ri as u64, 6.0);
            if ri % 2 == 1 {
                // quantised logits: many equal-p groups (tie order must match the stable sort)
                for v in row.iter_mut() {
                    *v = (*v * 2.0).round() / 2.0;
                }
            }
            if ri == 2 {
                row[7] = f32::NEG_INFINITY; // a masked id
            }
            let rs = rands(if n <= 1100 { 10_000 } else { 1_000 });
            for &t in &[0.6f32, 1.0] {
                for &top_p in &[0.3f32, 0.9, 0.95, 1.0] {
                    for &top_k in &[0usize, 20] {
                        total += check(&row, t, top_p, top_k, &rs, &format!("row{ri} len{n}"));
                    }
                }
            }
        }
        println!("RAN nucleus_small_rows_equal_head comparisons={total}");
        assert!(total > 100_000);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn nucleus_vocab_rows_equal_head() {
        let rs = rands(64);
        let mut total = 0usize;
        // top_p 1.0 (HEAD full sort kept), full vocab, T 0.6 and 1.0, top_k 0 and 20; plus a top_p 0.95 select path.
        let r1 = random_row(V, 99, 8.0);
        for &t in &[0.6f32, 1.0] {
            for &top_k in &[0usize, 20] {
                total += check(&r1, t, 1.0, top_k, &rs, "random248320");
            }
            total += check(&r1, t, 0.95, 0, &rs, "random248320");
        }
        assert!(total > 0);
        println!("RAN nucleus_vocab_rows_equal_head comparisons={total}");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn nucleus_tie_group_straddles_1024() {
        // 1000 distinct top tokens, then 100 equal-p tokens on scattered ids: ranks 1000..1100, the group straddles 1024.
        let row = straddle_row(1000, 100);
        // a spread over [0, 1) plus dense r values in the last 1% (inside the group)
        let mut rs = rands(60);
        for j in 0..40 {
            rs.push(0.990 + 0.00024 * j as f32);
        }
        // (a) cutoff inside the group, before position 1024 (rank 1010): a hit with the group cut mid-way
        let top_p_in = head_cum_at(&row, 1.0, 1010);
        assert!(top_p_in < 1.0);
        assert_eq!(head_cutoff(&row, 1.0, top_p_in), 1010, "setup: HEAD cutoff is rank 1010");
        check(&row, 1.0, top_p_in, 0, &rs, "straddle-in-group");
        // (b) cutoff exactly 1024
        let top_p_1024 = head_cum_at(&row, 1.0, 1024);
        assert_eq!(head_cutoff(&row, 1.0, top_p_1024), 1024, "setup: HEAD cutoff is exactly 1024");
        check(&row, 1.0, top_p_1024, 0, &rs, "cutoff-1024");
        // (c) cutoff inside the group but past 1024 (rank 1050): a miss -> the full sort
        let top_p_miss = head_cum_at(&row, 1.0, 1050);
        assert!(top_p_miss < 1.0);
        assert_eq!(head_cutoff(&row, 1.0, top_p_miss), 1050, "setup: HEAD cutoff is past 1024");
        check(&row, 1.0, top_p_miss, 0, &rs, "straddle-miss");
        // Positive control: the tie order matters. A variant that breaks equal-p ties by id DESC picks another id
        // for some r in the group, so the equality above cannot hold by accident of the row shape.
        let mut probs = head_sorted(&row, 1.0);
        probs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(b.1.cmp(&a.1)));
        probs.truncate(1010);
        let sum2: f32 = probs.iter().map(|x| x.0).sum();
        let desc_pick = |r: f32| -> u32 {
            let mut acc = 0.0f32;
            for &(p, id) in &probs {
                acc += p / sum2;
                if r < acc {
                    return id;
                }
            }
            probs.last().map(|x| x.1).unwrap_or(0)
        };
        let differs = (0..40)
            .filter(|&j| {
                let r = 0.990 + 0.00024 * j as f32;
                desc_pick(r) != head_sample(&row, 1.0, top_p_in, 0, r)
            })
            .count();
        assert!(differs > 0, "control: an id-desc tie order must change some pick in the group");
        println!("RAN nucleus_tie_group_straddles_1024 control_diffs={differs}");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn nucleus_flat_row_miss_equals_head() {
        // all logits equal: p = 1/V, the 0.95 cutoff is ~235k >> 1024 (a miss -> the full sort, tie order by id).
        let row = vec![0.25f32; V];
        let rs = rands(64);
        assert!(head_cutoff(&row, 1.0, 0.95) > 1024, "setup: a miss");
        check(&row, 1.0, 0.95, 0, &rs, "flat");
        check(&row, 0.6, 0.95, 0, &rs, "flat");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn nucleus_radix_sort_equals_head_full_vocab() {
        // The radix sort must give the stable comparison sort's list (bits and ids) and draws on full-size rows with
        // ties, exact-zero probabilities (underflow and -inf masks), negative logits and NaN rows.
        let mut rs = rands(6);
        for j in 0..6 {
            rs.push(0.999 + 0.000_166 * j as f32); // the tail, where tie and zero order decides the pick
        }
        let mut tied = random_row(V, 7, 6.0);
        for (i, v) in tied.iter_mut().enumerate() {
            *v = (*v * 2.0).round() / 2.0 - 3.0; // many equal-p groups, mostly negative logits
            if i % 11 == 0 {
                *v = f32::NEG_INFINITY; // masked ids: p = +0.0
            }
        }
        let mut wide = random_row(V, 8, 120.0); // exp underflows to +0.0 for most ids: a large zero tie group
        wide[5] = 40.0;
        wide[V - 1] = 40.0; // two equal maxima at the two ends
        let flat_neg = vec![-7.5f32; V];
        let mut nan_row = random_row(V, 9, 4.0);
        nan_row[12_345] = f32::NAN;
        let mut inf_row = random_row(V, 10, 4.0);
        inf_row[3] = f32::INFINITY;
        let masked = vec![f32::NEG_INFINITY; V];
        let mut total = 0usize;
        for (row, what) in [
            (&tied, "tied"), (&wide, "wide"), (&flat_neg, "flat-neg"),
            (&nan_row, "nan"), (&inf_row, "+inf"), (&masked, "all-masked"),
        ] {
            for &(top_p, top_k) in &[(1.0f32, 0usize), (0.95, 0), (1.0, 50), (0.9, 4096)] {
                total += check(row, 0.7, top_p, top_k, &rs, what);
            }
        }
        // Direct check on a permuted input (the top_k path sorts the select's order): ties keep their input order.
        let mut s = 31u64;
        let mut perm: Vec<(f32, u32)> = (0..V as u32)
            .map(|i| (((lcg(&mut s) * 64.0).floor() / 64.0) * if i % 5 == 0 { 0.0 } else { 1.0 }, i))
            .collect();
        for i in (1..perm.len()).rev() {
            let j = (lcg(&mut s) * (i + 1) as f32) as usize % (i + 1);
            perm.swap(i, j);
        }
        let mut want = perm.clone();
        want.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        let mut got = perm;
        sort_prob_desc_stable(&mut got);
        assert!(got.iter().zip(&want).all(|(a, b)| a.0.to_bits() == b.0.to_bits() && a.1 == b.1), "permuted input");
        println!("RAN nucleus_radix_sort_equals_head_full_vocab comparisons={total}");
        assert!(total > 0);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn row_prob_sums_to_one_and_matches_sampling() {
        let params = SamplingParams { temperature: 0.8, top_p: 0.9, top_k: 0, presence_penalty: 0.3, frequency_penalty: 0.2 };
        let row = random_row(300, 5, 4.0);
        let hist = [3u32, 3, 9, 14];
        let total: f64 = (0..300u32).map(|t| row_prob(&params, &row, &hist, t)).sum();
        assert!((total - 1.0).abs() < 1e-3, "sum {total}");
        // sample_row draws only ids with row_prob > 0 and moves the seeded state
        let mut st = 77u64;
        for _ in 0..200 {
            let mut l = row.clone();
            let before = st;
            let tok = sample_row(&params, &mut l, &hist, &mut st);
            assert_ne!(st, before, "a seeded draw advances the state");
            assert!(row_prob(&params, &row, &hist, tok) > 0.0);
        }
        // top_k = 1 + presence penalty: the penalised argmax is the only candidate
        let p1 = SamplingParams { temperature: 0.7, top_p: 1.0, top_k: 1, presence_penalty: 1.0, frequency_penalty: 0.0 };
        let mut best = row.clone();
        apply_penalties(&mut best, &hist, 1.0, 0.0);
        let want = argmax(&best);
        assert!((row_prob(&p1, &row, &hist, want) - 1.0).abs() < 1e-6);
        // control: an unseeded sample_row leaves the state at 0
        let mut z = 0u64;
        let mut l = row.clone();
        let _ = sample_row(&p1, &mut l, &hist, &mut z);
        assert_eq!(z, 0);
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    /// Interleaved head / new timings (median of 50), in microseconds: (new, head).
    fn time_pair(row: &[f32], t: f32, top_p: f32) -> (f64, f64) {
        let (mut new_us, mut head_us) = (Vec::new(), Vec::new());
        let mut sink = 0u64;
        for i in 0..50 {
            let r = 0.5 + (i as f32) * 0.001;
            let t0 = Instant::now();
            sink += head_sample(row, t, top_p, 0, r) as u64;
            head_us.push(t0.elapsed().as_secs_f64() * 1e6);
            let t1 = Instant::now();
            sink += sample_top_p_with_rand(row, t, top_p, 0, r) as u64;
            new_us.push(t1.elapsed().as_secs_f64() * 1e6);
        }
        std::hint::black_box(sink);
        (median(new_us), median(head_us))
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn nucleus_cost_line() {
        let row = random_row(V, 1234, 8.0);
        // top_p 0.95 miss row (gate: miss = select pass + HEAD full sort, new <= head x 1.25), the hit row (information),
        // then top_p 1.0 (gate: the same code as HEAD, new <= head x 1.10).
        assert!(head_cutoff(&row, 0.6, 0.95) > 1024, "setup: the random row is a miss at top_p 0.95");
        let mut ok95 = false;
        for attempt in 0..3 {
            let (n, h) = time_pair(&row, 0.6, 0.95);
            println!("Q32A-SORT top_p=0.95 new_us={n:.0} head_us={h:.0} attempt={attempt}");
            if n <= h * 1.25 {
                ok95 = true;
                break;
            }
        }
        assert!(ok95, "top_p 0.95 miss must cost no more than HEAD x 1.25");
        let mut peaked = random_row(V, 1234, 8.0);
        for i in 0..40usize {
            peaked[(i * 6007 + 13) % V] = 30.0 - 0.1 * i as f32;
        }
        let hit_cutoff = head_cutoff(&peaked, 0.6, 0.95);
        assert!(hit_cutoff <= 1024, "setup: the peaked row is a hit at top_p 0.95, cutoff {hit_cutoff}");
        let (nh, hh) = time_pair(&peaked, 0.6, 0.95);
        println!("Q32A-SORT hit top_p=0.95 cutoff={hit_cutoff} new_us={nh:.0} head_us={hh:.0}");
        // up to 3 attempts: a shared test process adds load noise; the pair is interleaved so both see it.
        let mut ok = false;
        for attempt in 0..3 {
            let (n, h) = time_pair(&row, 0.6, 1.0);
            println!("Q32A-SORT top_p=1.0 new_us={n:.0} head_us={h:.0} attempt={attempt}");
            if n <= h * 1.10 {
                ok = true;
                break;
            }
        }
        assert!(ok, "top_p 1.0 must cost no more than HEAD x 1.10");
    }
}

#[cfg(test)]
mod spec_accept_tests {
    use super::*;

    const VOCAB: usize = 4096;
    const SEED: u64 = 0x9E37_79B9_7F4A_7C15;
    /// The id the test stop mask removes at the first positions.
    const STOP_ID: u32 = 7;

    fn params(temperature: f32, top_p: f32, top_k: usize, presence: f32, frequency: f32) -> SamplingParams {
        SamplingParams { temperature, top_p, top_k, presence_penalty: presence, frequency_penalty: frequency }
    }

    /// A deterministic toy model: the logits row is a hash of the prefix. A few fixed ids are boosted so tokens
    /// repeat (penalties act) and `STOP_ID` is likely (the mask acts).
    fn toy_row(prefix: &[u32]) -> Vec<f32> {
        let mut st = prefix
            .iter()
            .fold(0xCBF2_9CE4_8422_2325u64, |h, &t| (h ^ u64::from(t)).wrapping_mul(0x100_0000_01B3))
            | 1;
        let mut row: Vec<f32> = (0..VOCAB)
            .map(|_| {
                let (next, r) = xorshift64_f32(st);
                st = next;
                r * 4.0
            })
            .collect();
        for id in [STOP_ID, 11, 13] {
            row[id as usize] += 9.0;
        }
        row
    }

    /// Masks `STOP_ID` while the absolute generated position is below `until`.
    fn mask_stop(position: usize, until: usize, row: &mut [f32]) {
        if position < until {
            row[STOP_ID as usize] = f32::NEG_INFINITY;
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn sample_row_is_ar_top_p_arm() {
        // Frozen copy of the top-p arm of the AR sampler as it was before `sample_row` existed.
        fn ar_arm(logits: &mut [f32], params: &SamplingParams, history: &[u32], rng_state: &mut u64) -> u32 {
            if !params.penalties_are_noop() {
                apply_penalties(logits, history, params.presence_penalty, params.frequency_penalty);
            }
            if *rng_state != 0 {
                let (next, r) = xorshift64_f32(*rng_state);
                *rng_state = next;
                sample_top_p_with_rand(logits, params.temperature, params.top_p, params.top_k, r)
            } else {
                sample_top_p(logits, params.temperature, params.top_p, params.top_k)
            }
        }
        let sets = [
            params(1.0, 1.0, 0, 0.0, 0.0),
            params(0.7, 0.9, 40, 0.0, 0.0),
            params(1.5, 1.0, 0, 0.5, 0.3),
            params(0.6, 0.95, 20, 0.5, 0.0),
        ];
        let (mut a_rng, mut b_rng) = (SEED, SEED);
        let mut history: Vec<u32> = Vec::new();
        for n in 0..200usize {
            let p = sets[n % sets.len()];
            let row = toy_row(&[n as u32]);
            let (mut a, mut b) = (row.clone(), row);
            let want = ar_arm(&mut a, &p, &history, &mut a_rng);
            let got = sample_row(&p, &mut b, &history, &mut b_rng);
            assert_eq!(got, want, "row {n}");
            assert_eq!(b_rng, a_rng, "rng state after row {n}");
            assert_eq!(b, a, "row contents after row {n}");
            history.push(want);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn sampled_accept_equals_ar_stream() {
        const LEN: usize = 32;
        const MASK_UNTIL: usize = 4;
        // (params, logprobs)
        let table = [
            (params(1.0, 1.0, 0, 0.0, 0.0), Some(3)),
            (params(0.7, 0.9, 40, 0.0, 0.0), Some(3)),
            (params(1.5, 1.0, 0, 0.5, 0.3), Some(3)),
            (params(1.0, 1.0, 0, 0.0, 0.0), Some(0)),
            (params(0.7, 1.0, 1, 0.5, 0.0), Some(3)),
            (params(0.7, 0.9, 40, 0.0, 0.0), None),
        ];
        for (p, lp) in table {
            // AR reference: one `sample_row` per token; long enough for the last round's drafts.
            let mut ar: Vec<u32> = Vec::new();
            let mut ar_lps: Vec<RowLogprobs> = Vec::new();
            let mut ar_rng = vec![SEED];
            let mut rng = SEED;
            while ar.len() < LEN + 16 {
                let mut row = toy_row(&ar);
                mask_stop(ar.len(), MASK_UNTIL, &mut row);
                let tok = sample_row(&p, &mut row, &ar, &mut rng);
                if let Some(k) = lp {
                    ar_lps.push(row_logprobs(&row, tok, k));
                }
                ar.push(tok);
                ar_rng.push(rng);
            }
            assert!(!ar[..MASK_UNTIL].contains(&STOP_ID));

            for m in [1usize, 2, 5, 16] {
                // 0 = drafts are AR's next ids, 1 = first draft wrong, 2 = alternating correct prefix lengths.
                for mode in 0..3 {
                    let mut done: Vec<u32> = Vec::new();
                    let mut rng = SEED;
                    let mut round = 0usize;
                    while done.len() < LEN {
                        let at = done.len();
                        let good = match mode {
                            0 => m - 1,
                            1 => 0,
                            _ => round % m,
                        };
                        let drafts: Vec<u32> = (0..m - 1)
                            .map(|i| if i < good { ar[at + i] } else { (ar[at + i] + 1) % VOCAB as u32 })
                            .collect();
                        let mut rows = Vec::with_capacity(m * VOCAB);
                        let mut prefix = done.clone();
                        for i in 0..m {
                            rows.extend(toy_row(&prefix));
                            if let Some(&d) = drafts.get(i) {
                                prefix.push(d);
                            }
                        }
                        let run = sampled_accept(&mut rows, VOCAB, &drafts, &p, &done, &mut rng, lp, &mut |i, row| {
                            mask_stop(at + i, MASK_UNTIL, row)
                        });
                        let n = run.tokens.len();
                        let ctx = format!("{p:?} lp={lp:?} m={m} mode={mode} at={at}");
                        assert_eq!(n, good + 1, "{ctx}");
                        assert_eq!(run.accepted_bonus(), Some((good, ar[at + good])), "{ctx}");
                        assert_eq!(run.tokens[..], ar[at..at + n], "{ctx}");
                        assert_eq!(rng, ar_rng[at + n], "{ctx}");
                        match lp {
                            Some(_) => assert_eq!(run.logprobs[..], ar_lps[at..at + n], "{ctx}"),
                            None => assert!(run.logprobs.is_empty(), "{ctx}"),
                        }
                        if lp == Some(0) {
                            assert!(run.logprobs.iter().all(|l| l.top.is_empty() && l.chosen_logprob.is_finite()));
                        }
                        done.extend(run.tokens);
                        round += 1;
                    }
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn sampled_accept_first_token_equals_ar_draw() {
        let p = params(1.0, 1.0, 0, 0.0, 0.0);
        let mut prefill = toy_row(&[1, 2, 3]);
        // Dominant unless masked, so a lost mask changes the drawn id.
        prefill[STOP_ID as usize] = 40.0;

        let mut ar_row = prefill.clone();
        mask_stop(0, 1, &mut ar_row);
        let mut ar_rng = SEED;
        let want = sample_row(&p, &mut ar_row, &[], &mut ar_rng);
        let want_lp = row_logprobs(&ar_row, want, 3);

        let mut rows = prefill;
        let mut rng = SEED;
        let run = sampled_accept(&mut rows, VOCAB, &[], &p, &[], &mut rng, Some(3), &mut |i, row| {
            mask_stop(i, 1, row)
        });
        assert_ne!(want, STOP_ID);
        assert_eq!(run.tokens, vec![want]);
        assert_eq!(run.accepted_bonus(), Some((0, want)));
        assert_eq!(run.logprobs, vec![want_lp]);
        assert_eq!(rng, ar_rng);
        assert_eq!(rng, xorshift64_f32(SEED).0, "exactly one RNG step");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn row_logprobs_is_ar_block() {
        // Frozen copy of the AR logprob block.
        fn ar_block(logits: &[f32], next_token: u32, k: usize) -> (f32, Vec<(u32, f32)>) {
            let (logsumexp, mut top) = log_softmax_topk(logits, k);
            let chosen_logprob = logits
                .get(next_token as usize)
                .map(|&l| l - logsumexp)
                .unwrap_or(f32::NEG_INFINITY);
            top.truncate(k);
            top.retain(|&(_, lp)| lp.is_finite());
            (chosen_logprob, top)
        }
        let plain = vec![1.0f32, 3.0, 2.0, 0.0, -1.0];
        let mut masked = vec![f32::NEG_INFINITY; 5];
        masked[1] = 0.5;
        masked[3] = 1.5;
        // (row, chosen, k): the masked row, a chosen id outside the top-k, k = 0, an out-of-range id.
        let table = [
            (&plain, 1u32, 3usize),
            (&plain, 4, 2),
            (&plain, 2, 0),
            (&plain, 99, 2),
            (&masked, 3, 4),
            (&masked, 0, 3),
        ];
        for (row, chosen, k) in table {
            let (chosen_logprob, top) = ar_block(row, chosen, k);
            assert_eq!(row_logprobs(row, chosen, k), RowLogprobs { chosen_logprob, top }, "chosen={chosen} k={k}");
        }
        assert_eq!(row_logprobs(&masked, 3, 4).top.len(), 2, "masked entries are not alternatives");
        assert!(row_logprobs(&plain, 4, 2).top.iter().all(|&(id, _)| id != 4));
        assert_eq!(row_logprobs(&plain, 99, 2).chosen_logprob, f32::NEG_INFINITY);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn accepted_bonus_table() {
        // (tokens, accepted, want)
        let table: [(&[u32], usize, Option<(usize, u32)>); 6] = [
            (&[4, 5, 6], 2, Some((2, 6))),
            (&[9], 0, Some((0, 9))),
            (&[3], 0, Some((0, 3))),
            (&[4, u32::MAX], 1, None),
            (&[4, 5, 6], 1, None),
            (&[], 0, None),
        ];
        for (tokens, accepted, want) in table {
            let run = SampledRun { tokens: tokens.to_vec(), accepted, logprobs: Vec::new() };
            assert_eq!(run.accepted_bonus(), want, "tokens={tokens:?} accepted={accepted}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "M5-spec-decode", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn sampled_accept_cap_rows() {
        let p = params(1.0, 1.0, 0, 0.0, 0.0);
        let drafts = [21u32, 22, 23, 24];
        for cap in [0usize, 1, 3] {
            // Row i puts all its mass on drafts[i], so every draw equals the next draft.
            let mut rows = vec![0.0f32; (cap + 1) * VOCAB];
            for (i, row) in rows.chunks_exact_mut(VOCAB).enumerate() {
                row[drafts[i] as usize] = 100.0;
            }
            let mut rng = SEED;
            let run = sampled_accept(&mut rows, VOCAB, &drafts[..cap], &p, &[], &mut rng, None, &mut |_, _| {});
            assert_eq!(run.accepted, cap);
            assert_eq!(run.accepted_bonus(), Some((cap, drafts[cap])), "cap={cap}");
            let stepped = (0..=cap).fold(SEED, |st, _| xorshift64_f32(st).0);
            assert_eq!(rng, stepped, "cap={cap}: one RNG step per row");
        }
    }
}
