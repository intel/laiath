// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP draft LM head (S2 perf r3, dlm track): the draft step's `weights.output` matvec + argmax in ONE
//! launch pair through `laiath_qwen4moe_lm_head_rows_q8_0` (m = 1).
//!
//! `LAIATH_Q4M_DRAFT_HEAD_ROWS` (default on; `0` disables): the draft head runs the m-row lm_head kernel at m = 1
//! instead of the per-row `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd` + `laiath_argmax_f32` pair. Logits
//! are bit-identical to that aosparity kernel and the argmax rule is the same (lowest index of the maximum, NaN never
//! taken; esimd_qwen4moe_lm_head_rows.cpp:10-31, checked at m = 1 by tests/gpu_qwen4moe_lm_head_rows_test.rs and
//! r2r_qwen4moe_draft_lm_head). Used only where the per-row path would reach the aosparity kernel (Q8_0 output with
//! its SOA view, SOA K-quant path on).

use crate::model::weights::{KQuantSoa, ModelWeights};

/// `LAIATH_Q4M_DRAFT_HEAD_Q4` (read once; default on, `0` disables): when no logits are wanted, the draft head
/// runs `laiath_qwen4moe_draft_head_q4r_q8_0` (a 4-bit shadow of the output weight ranks every row, the rows
/// within `LAIATH_Q4M_DRAFT_HEAD_Q4_TAU` (default 2.0) of the coarse maximum get the exact Q8_0 logit of the m = 1
/// kernel below). Draft argmax equal to the Q8_0 head whenever its argmax row is rescored; the verify step decides
/// every output token either way (round 6, dhq4 track).
fn draft_head_q4() -> Option<f32> {
    static ON: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var("LAIATH_Q4M_DRAFT_HEAD_Q4").is_ok_and(|v| v == "0") {
            return None;
        }
        let tau = std::env::var("LAIATH_Q4M_DRAFT_HEAD_Q4_TAU").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(2.0);
        Some(tau)
    })
}

fn draft_head_rows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_DRAFT_HEAD_ROWS").map_or(true, |v| v != "0"))
}

/// The SOA Q8_0 output weight `(scales, values)` when the draft head may run the m-row kernel, else `None`
/// (the caller keeps the per-row matvec + argmax).
fn draft_head_rows_weight(weights: &ModelWeights, vocab: usize, hidden: usize) -> Option<(*const u16, *const i8)> {
    static SOA_Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let soa_q8 = *SOA_Q8.get_or_init(|| {
        std::env::var("LAIATH_PREFILL_SOA_KQ").ok().as_deref() != Some("0")
            && std::env::var("LAIATH_PREFILL_SOA_KQ_Q8_0").ok().as_deref() != Some("0")
    });
    if !draft_head_rows_on() || !soa_q8 || weights.output_dtype != 8 || hidden % 256 != 0 {
        return None;
    }
    match &weights.output_kq_soa {
        Some(KQuantSoa::Q8_0 { scales, values }) if scales.len() >= vocab * hidden / 32 * 2 => {
            Some((scales.as_ptr() as *const u16, values.as_ptr() as *const i8))
        }
        _ => None,
    }
}

/// Draft head on one device row `x` (`hidden` f32): writes the argmax into `argmax[0]` and, when `logits` is
/// non-null, the `vocab` logits. Returns `None` when the m-row path does not apply (caller falls back), else the
/// kernel return code.
///
/// # Safety
/// `x` is a device pointer to `hidden` f32 (16 B aligned), `argmax` to >= 1 i32, `logits` null or `vocab` f32.
pub(crate) unsafe fn draft_head_rows(
    weights: &ModelWeights,
    x: *const f32,
    logits: *mut f32,
    argmax: *mut i32,
    vocab: usize,
    hidden: usize,
) -> Option<i32> {
    let (sc, va) = draft_head_rows_weight(weights, vocab, hidden)?;
    if logits.is_null() {
        if let Some(tau) = draft_head_q4() {
            return Some(unsafe {
                laiath_kernels::qwen4moe_draft_head_q4r::laiath_qwen4moe_draft_head_q4r_q8_0(
                    sc, va, x, argmax, vocab as i32, hidden as i32, tau,
                )
            });
        }
    }
    Some(unsafe {
        laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0(
            sc, va, x, logits, argmax, vocab as i32, hidden as i32, 1,
        )
    })
}

/// K-M11 `LAIATH_Q4M_DRAFT_VOCAB` (default `0` = full head, subset off): the number of low token ids `n_lo` the
/// draft argmax searches, besides the trailing special-token block `[special_tail_lo, vocab)`. The draft token is
/// only a guess (the verify pass decides every emitted token), so the subset changes acceptance, never output.
/// Off by default because the default subset `[0, 49152)` misses most non-Latin text (measured on
/// Qwen4-35B-A3B-UD-Q4_K_M: 0 of 55328 Chinese-character tokens, 58/5455 kana, 75/6793 Korean, 252/18580 Cyrillic),
/// so MTP acceptance collapses on those languages. `LAIATH_Q4M_DRAFT_VOCAB=49152` (K-M18's measured value for
/// Latin text) or another value turns it on (debug-fault class: read through diag, so only in a `diagnostics` build).
fn draft_vocab_lo() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// `(n_lo, hi_lo)` of the draft vocabulary subset, `None` when it does not apply (`LAIATH_Q4M_DRAFT_VOCAB=0` or
/// the subset would not be smaller than the full head).
fn subset_bounds(vocab: usize, special_tail_lo: usize) -> Option<(usize, usize)> {
    let hi_lo = special_tail_lo.min(vocab);
    let n_lo = draft_vocab_lo().min(hi_lo);
    if n_lo == 0 || n_lo + (vocab - hi_lo) >= vocab {
        return None;
    }
    Some((n_lo, hi_lo))
}

/// Which head the BATCH draft runs over its m rows ([`draft_head_subset_rows`]).
#[derive(Debug, PartialEq, Eq)]
enum BatchHead {
    /// The shadowed vocabulary subset `(n_lo, hi_lo)` (`LAIATH_Q4M_DRAFT_VOCAB` on, diagnostics builds).
    SubsetQ4r(usize, usize),
    /// The full head, exact Q8_0 m-row kernel (the default, `LAIATH_Q4M_DRAFT_VOCAB=0`; no extra memory: a
    /// full-vocabulary 4-bit shadow is 286 MB and fails the `[mem_budget]` gate at mc=4 on the 34 GiB box).
    FullQ8,
}

/// The subset q4r rows kernel when the subset applies and `shadow` holds those bounds, else the full Q8_0 head.
fn batch_head(vocab: usize, special_tail_lo: usize, shadow: Option<(usize, usize)>) -> BatchHead {
    match subset_bounds(vocab, special_tail_lo) {
        Some(b) if shadow == Some(b) => BatchHead::SubsetQ4r(b.0, b.1),
        _ => BatchHead::FullQ8,
    }
}

/// True when the batch draft head can run (the SOA Q8_0 m-row weight view exists). Checked once at batch scratch
/// build so a model or env without it refuses the batch engine at boot (`reason=config`) instead of failing every
/// draft at runtime.
pub(crate) fn batch_draft_head_available(weights: &ModelWeights) -> bool {
    draft_head_rows_weight(weights, weights.vocab_size, weights.hidden_size).is_some()
}

/// K-M18: 4-bit shadow of the draft vocabulary subset rows of `weights.output` (built once at MTP scratch
/// allocation, before `weights_live` is read, so the `[mem_budget]` gate counts it). With it the subset draft head
/// runs `laiath_qwen4moe_draft_head_subset_q4r_q8_0`: the shadow ranks the subset, rows within
/// `LAIATH_Q4M_DRAFT_HEAD_Q4_TAU` of the coarse maximum get the exact Q8_0 subset logit (the q4r rule).
pub struct DraftQ4Shadow {
    q4: laiath_kernels::gpu::DeviceBuffer<u8>,
    d4: laiath_kernels::gpu::DeviceBuffer<u16>,
    n_lo: usize,
    hi_lo: usize,
    tau: f32,
}

impl DraftQ4Shadow {
    /// `None` when `LAIATH_Q4M_DRAFT_HEAD_Q4=0`, the subset does not apply, or the m-row weight view is unavailable.
    pub fn build(
        gpu: &laiath_kernels::gpu::GpuDevice, weights: &ModelWeights, special_tail_lo: usize,
    ) -> anyhow::Result<Option<Self>> {
        let (vocab, hidden) = (weights.vocab_size, weights.hidden_size);
        let Some(tau) = draft_head_q4() else { return Ok(None) };
        let Some((n_lo, hi_lo)) = subset_bounds(vocab, special_tail_lo) else { return Ok(None) };
        let Some((sc, va)) = draft_head_rows_weight(weights, vocab, hidden) else { return Ok(None) };
        let rows = n_lo + (vocab - hi_lo);
        let (n4, nd) = laiath_kernels::qwen4moe_lm_head::draft_subset_q4_len(rows, hidden);
        let s = Self { q4: gpu.alloc::<u8>(n4)?, d4: gpu.alloc::<u16>(nd)?, n_lo, hi_lo, tau };
        let rc = unsafe {
            laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_draft_subset_q4_build(
                sc, va, s.q4.as_mut_ptr(), s.d4.as_mut_ptr(), vocab as i32, hidden as i32, n_lo as i32, hi_lo as i32,
            )
        };
        anyhow::ensure!(rc == 0, "qwen4moe draft subset q4 shadow build rc={rc}");
        eprintln!("[q4m_mtp] alloc draft_q4 bytes={} rows={rows} n_lo={n_lo} hi_lo={hi_lo} tau={tau}", n4 + 2 * nd);
        Ok(Some(s))
    }
}

/// Draft head argmax over the vocabulary subset `[0, n_lo) U [special_tail_lo, vocab)` (no logits): through
/// `laiath_qwen4moe_draft_head_subset_q4r_q8_0` when `shadow` holds this subset (K-M18), else
/// `laiath_qwen4moe_draft_head_subset_q8_0`. `None` when the subset does not apply (`LAIATH_Q4M_DRAFT_VOCAB=0`, the
/// subset would not be smaller than the full head, or the m-row weight view is unavailable): the caller runs the
/// full head.
///
/// # Safety
/// As `draft_head_rows`.
pub(crate) unsafe fn draft_head_subset(
    weights: &ModelWeights,
    shadow: Option<&DraftQ4Shadow>,
    x: *const f32,
    argmax: *mut i32,
    vocab: usize,
    hidden: usize,
    special_tail_lo: usize,
) -> Option<i32> {
    let (n_lo, hi_lo) = subset_bounds(vocab, special_tail_lo)?;
    let (sc, va) = draft_head_rows_weight(weights, vocab, hidden)?;
    if let Some(sh) = shadow.filter(|sh| sh.n_lo == n_lo && sh.hi_lo == hi_lo) {
        return Some(unsafe {
            laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_draft_head_subset_q4r_q8_0(
                sc, va, sh.q4.as_ptr(), sh.d4.as_ptr(), x, argmax, vocab as i32, hidden as i32, n_lo as i32,
                hi_lo as i32, sh.tau,
            )
        });
    }
    Some(unsafe {
        laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_draft_head_subset_q8_0(
            sc, va, x, argmax, vocab as i32, hidden as i32, n_lo as i32, hi_lo as i32,
        )
    })
}

/// The batch draft head over `m` device rows `x[m, hidden]` (one per session), ONE launch group for every m:
/// `argmax[r]` for each row ([`batch_head`]). With the subset on (`LAIATH_Q4M_DRAFT_VOCAB`, diagnostics builds) and its
/// shared `shadow`: `laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows`. Otherwise (the default, subset off): the full
/// head through the exact Q8_0 m-row kernel `laiath_qwen4moe_lm_head_rows_q8_0` (no logits; per row equal to its
/// m = 1 call). The draft token is only a guess: the verify pass decides every output token. `None` only when the
/// m-row weight view is unavailable (refused at batch boot, [`batch_draft_head_available`]).
///
/// # Safety
/// As `draft_head_rows` with `x` `[m, hidden]` and `argmax` `m` i32.
pub(crate) unsafe fn draft_head_subset_rows(
    weights: &ModelWeights,
    shadow: Option<&DraftQ4Shadow>,
    x: *const f32,
    argmax: *mut i32,
    vocab: usize,
    hidden: usize,
    special_tail_lo: usize,
    m: usize,
) -> Option<i32> {
    let (sc, va) = draft_head_rows_weight(weights, vocab, hidden)?;
    let rc = match (batch_head(vocab, special_tail_lo, shadow.map(|sh| (sh.n_lo, sh.hi_lo))), shadow) {
        (BatchHead::SubsetQ4r(n_lo, hi_lo), Some(sh)) => unsafe {
            laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows(
                sc, va, sh.q4.as_ptr(), sh.d4.as_ptr(), x, argmax, vocab as i32, hidden as i32, n_lo as i32,
                hi_lo as i32, sh.tau, m as i32,
            )
        },
        _ => unsafe {
            laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0(
                sc, va, x, std::ptr::null_mut(), argmax, vocab as i32, hidden as i32, m as i32,
            )
        },
    };
    Some(rc)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Default config (`LAIATH_Q4M_DRAFT_VOCAB` unset = subset off, main's a25bdc284): the batch draft head selects
    /// the full Q8_0 m-row head, never "does not apply" (perf h3: every mc=4 request ended `finish=error` after
    /// `[q4m_batch] round 1 draft failed: ... vocabulary-subset draft head does not apply`). The subset q4r rows
    /// kernel is selected only with the subset on and a shadow of the same bounds.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-mtp-forward", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn batch_head_default_is_full_head() {
        let (vocab, tail) = (248_320usize, 248_044usize);
        match subset_bounds(vocab, tail) {
            None => {
                assert_eq!(draft_vocab_lo(), 0, "subset off only when the knob is 0 here");
                assert_eq!(batch_head(vocab, tail, None), BatchHead::FullQ8, "default: full head, no shadow");
                assert_eq!(batch_head(vocab, tail, Some((49_152, tail))), BatchHead::FullQ8, "stale shadow ignored");
            }
            Some(b) => {
                assert_eq!(batch_head(vocab, tail, Some(b)), BatchHead::SubsetQ4r(b.0, b.1), "subset on + shadow");
                assert_eq!(batch_head(vocab, tail, None), BatchHead::FullQ8, "subset on, no shadow: full head");
            }
        }
    }
}
