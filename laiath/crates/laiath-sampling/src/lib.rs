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
    // Index-tagged sort: logit desc, then index asc (lower index wins ties).
    let mut scored: Vec<(f32, u32)> =
        logits.iter().enumerate().map(|(i, &v)| (v, i as u32)).collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let top = scored
        .iter()
        .take(kk)
        .map(|&(v, id)| (id, v - logsumexp))
        .collect();
    (logsumexp, top)
}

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

    // 3. Softmax over candidates
    let max_val = scored.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(f32, u32)> = scored.iter()
        .map(|&(s, id)| ((s - max_val).exp(), id))
        .collect();
    let sum: f32 = probs.iter().map(|x| x.0).sum();
    for p in &mut probs {
        p.0 /= sum;
    }

    // 4./5. Sort by probability descending, then Top-P: the smallest prefix whose cumulative probability >= top_p.
    // top_k == 0 (full vocab) and top_p < 1.0: one exact top-N try (select N by the total key, sort them, run the
    // cumulative loop); a cutoff inside N is bit-identical to the full sort, a miss runs the full sort (no doubling).
    // top_p >= 1.0 keeps the full sort: the f32 cumulative sum stalls below 1.0, the cutoff is `len`, and `sum2`
    // needs the full sorted order. A NaN sum keeps the full sort too (the key is not a total order there).
    let mut cutoff = None;
    if full_vocab && top_p < 1.0 && !sum.is_nan() && probs.len() > NUCLEUS_TRY {
        probs.select_nth_unstable_by_key(NUCLEUS_TRY - 1, nucleus_k64);
        probs[..NUCLEUS_TRY].sort_unstable_by_key(nucleus_k64);
        cutoff = cum_cutoff(&probs[..NUCLEUS_TRY], top_p);
        if cutoff.is_none() {
            probs.sort_unstable_by_key(nucleus_k64);
        }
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
