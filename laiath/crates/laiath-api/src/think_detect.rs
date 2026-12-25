// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `</think>` boundary detector (ADR-4).
//!
//! Thinking mode terminates at the `</think>` token. We detect it two ways:
//! 1. **Fast path** — single-token id comparison. Used when the vocab has
//!    `tokenizer.token_id("</think>") = Some(id)`. Robust, cheap, and
//!    lets us drop the boundary token's text from the output stream.
//! 2. **Fallback** — 16-char rolling tail substring match. Used when the
//!    vocab lacks a single-token `</think>` (some BPE vocabs encode it as
//!    multiple tokens). Emits a startup WARN. Cannot cleanly drop the
//!    boundary text, so the literal `</think>` leaks into the reasoning
//!    stream in this mode — callers are expected to filter if needed.

pub const TAIL_CAP_CHARS: usize = 16;

pub struct ThinkEndDetector {
    pub token_id: Option<u32>,
    tail: String,
}

impl ThinkEndDetector {
    /// Construct a fast-path detector from a known token id.
    pub fn with_token(id: u32) -> Self {
        Self {
            token_id: Some(id),
            tail: String::new(),
        }
    }

    /// Construct a text-fallback detector (no single-token `</think>`).
    pub fn fallback() -> Self {
        Self {
            token_id: None,
            tail: String::new(),
        }
    }

    /// Build from a tokenizer probe; the caller should emit a startup
    /// WARN via `tracing::warn!` when `is_fallback()` returns true.
    pub fn probe(token_id: Option<u32>) -> Self {
        Self {
            token_id,
            tail: String::new(),
        }
    }

    pub fn is_fallback(&self) -> bool {
        self.token_id.is_none()
    }

    /// Return `true` iff `id` + `text` just crossed the `</think>` boundary.
    pub fn observe(&mut self, id: u32, text: &str) -> bool {
        if self.token_id == Some(id) {
            return true;
        }
        if self.token_id.is_none() {
            self.tail.push_str(text);
            if self.tail.contains("</think>") {
                return true;
            }
            // Keep tail bounded to `TAIL_CAP_CHARS` characters (UTF-8 aware).
            while self.tail.chars().count() > TAIL_CAP_CHARS {
                let first_len = self
                    .tail
                    .chars()
                    .next()
                    .map(|c| c.len_utf8())
                    .unwrap_or(0);
                if first_len == 0 {
                    break;
                }
                self.tail.drain(..first_len);
            }
        }
        false
    }

    /// True when this token's *text* should be dropped from the output
    /// stream. Only the fast path can cleanly drop; the fallback emits
    /// the literal `</think>` into the preceding stream.
    pub fn drops_text(&self, id: u32) -> bool {
        self.token_id == Some(id)
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fast_path_flips_on_token_id() {
        let mut d = ThinkEndDetector::with_token(555);
        assert!(!d.observe(1, "foo"));
        assert!(d.observe(555, ""));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fast_path_drops_own_token_text() {
        let d = ThinkEndDetector::with_token(42);
        assert!(d.drops_text(42));
        assert!(!d.drops_text(43));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fallback_flips_on_exact_substring() {
        let mut d = ThinkEndDetector::fallback();
        assert!(!d.observe(42, "thinking..."));
        assert!(!d.observe(43, " more..."));
        assert!(d.observe(44, "</think>"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fallback_handles_split_substring() {
        let mut d = ThinkEndDetector::fallback();
        assert!(!d.observe(1, "cot</"));
        assert!(!d.observe(2, "thi"));
        assert!(d.observe(3, "nk>"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fallback_split_across_four_tokens() {
        let mut d = ThinkEndDetector::fallback();
        assert!(!d.observe(1, "pre"));
        assert!(!d.observe(2, "<"));
        assert!(!d.observe(3, "/thi"));
        assert!(d.observe(4, "nk>"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fallback_tail_is_bounded_across_many_observations() {
        let mut d = ThinkEndDetector::fallback();
        for _ in 0..200 {
            let _ = d.observe(0, "xxxxxxxxxxxx");
        }
        assert!(d.tail.chars().count() <= TAIL_CAP_CHARS + 12);
        assert!(d.tail.len() < 128);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fallback_handles_cjk_without_panic() {
        let mut d = ThinkEndDetector::fallback();
        for _ in 0..30 {
            let _ = d.observe(0, "你好世界");
        }
        // No panic from UTF-8 boundary drain.
        assert!(!d.tail.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fallback_never_drops_text() {
        let d = ThinkEndDetector::fallback();
        assert!(!d.drops_text(1));
        assert!(!d.drops_text(999));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fallback_flag_matches_constructor() {
        assert!(ThinkEndDetector::fallback().is_fallback());
        assert!(!ThinkEndDetector::with_token(7).is_fallback());
    }
}
