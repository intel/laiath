// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! UTF-8 boundary-safe flusher (ADR-6).
//!
//! Problem: the GGUF BPE tokenizer produces byte-level tokens. Decoding a
//! single token's bytes through `String::from_utf8_lossy` mid-word can
//! replace a valid continuation byte with U+FFFD. Multi-turn Chinese tests
//! hit this on every 3-byte CJK character that spans two tokens.
//!
//! Strategy: decode incrementally into a byte buffer and flush only up to
//! the last valid UTF-8 boundary via `std::str::from_utf8` +
//! `Utf8Error::valid_up_to`. Retain the trailing invalid bytes for the
//! next call. On stream end, `finalize` lossy-decodes whatever is left so
//! no genuinely invalid run silently disappears.

/// Incrementally appends bytes and flushes valid UTF-8 prefixes.
///
/// Typical usage in the streaming decode loop:
///
/// ```ignore
/// let mut buf = Utf8Flusher::new();
/// for tok in decoded_tokens {
///     buf.push_bytes(&tok_bytes);
///     if let Some(s) = buf.try_flush() { emit_delta(s); }
/// }
/// if let Some(s) = buf.finalize() { emit_delta(s); }
/// ```
pub struct Utf8Flusher {
    buf: Vec<u8>,
}

impl Utf8Flusher {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Try to flush every complete character currently in the buffer.
    /// Returns `None` when nothing can be flushed yet (buffer empty or its
    /// entire content is a valid-but-incomplete UTF-8 prefix).
    pub fn try_flush(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        match std::str::from_utf8(&self.buf) {
            Ok(s) => {
                let out = s.to_string();
                self.buf.clear();
                Some(out)
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid == 0 {
                    // Either the entire buffer is still a (valid) incomplete
                    // prefix (waiting for more bytes) or the very first byte
                    // is garbage. Distinguish via `error_len`: None = waiting.
                    if e.error_len().is_none() {
                        None
                    } else {
                        // First byte is invalid — drop it as U+FFFD and flush
                        // up to the next valid boundary. This is rare but
                        // possible with unexpected tokenizer output.
                        let out = "\u{FFFD}".to_string();
                        self.buf.drain(..1);
                        Some(out)
                    }
                } else {
                    // SAFETY: `from_utf8(&buf[..valid])` succeeds by
                    // definition of `valid_up_to`.
                    let s: String = unsafe {
                        std::str::from_utf8_unchecked(&self.buf[..valid])
                    }
                    .to_string();
                    self.buf.drain(..valid);
                    Some(s)
                }
            }
        }
    }

    /// Flush whatever is left at stream end. Residual invalid bytes are
    /// lossy-replaced with U+FFFD so no data disappears silently.
    pub fn finalize(self) -> Option<String> {
        if self.buf.is_empty() {
            None
        } else {
            Some(String::from_utf8_lossy(&self.buf).into_owned())
        }
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

impl Default for Utf8Flusher {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ascii_pass_through() {
        let mut f = Utf8Flusher::new();
        f.push_bytes(b"hello");
        assert_eq!(f.try_flush().as_deref(), Some("hello"));
        assert!(f.try_flush().is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn two_byte_split() {
        // "é" is 0xC3 0xA9.
        let mut f = Utf8Flusher::new();
        f.push_bytes(&[0xC3]);
        assert!(f.try_flush().is_none(), "incomplete continuation must wait");
        f.push_bytes(&[0xA9]);
        assert_eq!(f.try_flush().as_deref(), Some("é"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn three_byte_split_cjk() {
        // "好" = U+597D = 0xE5 0xA5 0xBD.
        let mut f = Utf8Flusher::new();
        f.push_bytes(&[0xE5]);
        assert!(f.try_flush().is_none());
        f.push_bytes(&[0xA5]);
        assert!(f.try_flush().is_none());
        f.push_bytes(&[0xBD]);
        assert_eq!(f.try_flush().as_deref(), Some("好"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cjk_byte_spread_over_tokens() {
        // Simulate three tokens emitting the three bytes of "好" separately.
        let mut f = Utf8Flusher::new();
        f.push_bytes(&[0xE5]);
        assert!(f.try_flush().is_none());
        f.push_bytes(&[0xA5, 0xBD]);
        assert_eq!(f.try_flush().as_deref(), Some("好"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mixed_ascii_then_incomplete_cjk() {
        let mut f = Utf8Flusher::new();
        f.push_bytes("hi ".as_bytes());
        f.push_bytes(&[0xE5, 0xA5]); // first two bytes of "好"
        // Only "hi " flushes — the trailing 2 bytes wait.
        assert_eq!(f.try_flush().as_deref(), Some("hi "));
        assert!(f.try_flush().is_none());
        f.push_bytes(&[0xBD]);
        assert_eq!(f.try_flush().as_deref(), Some("好"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn finalize_lossy_on_truncated_tail() {
        let mut f = Utf8Flusher::new();
        f.push_bytes(&[0xE5, 0xA5]); // incomplete "好"
        assert!(f.try_flush().is_none());
        // Stream ends — finalize lossy-replaces the orphan bytes.
        let s = f.finalize().unwrap();
        // Should contain a replacement character (U+FFFD).
        assert!(s.contains('\u{FFFD}'));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn finalize_empty_yields_none() {
        let f = Utf8Flusher::new();
        assert!(f.finalize().is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn invalid_leading_byte_emits_fffd() {
        let mut f = Utf8Flusher::new();
        // 0xFF is never valid anywhere in UTF-8.
        f.push_bytes(&[0xFF]);
        f.push_bytes(b"ok");
        let a = f.try_flush().unwrap();
        let b = f.try_flush().unwrap_or_default();
        // The replacement char shows up on one of the two flushes, followed by "ok".
        assert!((a.contains('\u{FFFD}') && b == "ok") || a == "\u{FFFD}ok");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multiple_cjk_chars_flush_together() {
        let mut f = Utf8Flusher::new();
        f.push_bytes("你好世界".as_bytes());
        assert_eq!(f.try_flush().as_deref(), Some("你好世界"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn empty_push_yields_none() {
        let mut f = Utf8Flusher::new();
        f.push_bytes(&[]);
        assert!(f.try_flush().is_none());
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24e_utf8_is_empty_and_default() {
        // Default delegates to new(); both start empty and become non-empty on push.
        let mut f = Utf8Flusher::default();
        assert!(f.is_empty());
        f.push_bytes(b"a");
        assert!(!f.is_empty());
    }
}
