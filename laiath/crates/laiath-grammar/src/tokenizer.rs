// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Adapter: [`laiath_model::tokenizer::Tokenizer`] -> llguidance [`TokEnv`].
//!
//! Builds a [`TokTrie`] once from the model's vocabulary, and delegates
//! `tokenize_bytes` to the BPE encoder. Returned as an `Arc<dyn TokenizerEnv>`
//! (the `TokEnv` type alias) for handoff to `ParserFactory::new_simple`.

use std::sync::Arc;

use laiath_model::tokenizer::Tokenizer;
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

/// llguidance-facing view of LAIATH's BPE tokenizer.
pub struct LaiathTokenizerEnv {
    tok_trie: TokTrie,
    // Owned clone of the decoded byte vocab so tokenize_bytes can do a
    // greedy fallback if needed. Not currently used (we always go through
    // the BPE encoder which is canonical), but kept for parity with
    // llguidance's reference adapters.
    _vocab: Vec<Vec<u8>>,
    // The underlying BPE tokenizer. Stored by value so we own it.
    tokenizer: Tokenizer,
}

impl LaiathTokenizerEnv {
    /// Build an adapter from an existing [`Tokenizer`]. Computes the
    /// token trie once; cost is O(vocab_size * avg_token_len).
    pub fn new(tokenizer: Tokenizer) -> Self {
        let vocab = tokenizer.token_bytes_table();
        let vocab_size = vocab.len() as u32;
        let info = TokRxInfo {
            vocab_size,
            tok_eos: tokenizer.eos_token_id,
            tok_bos: tokenizer.bos_token_id,
            tok_pad: tokenizer.pad_token_id,
            tok_unk: None,
            tok_end_of_turn: None,
        };
        let tok_trie = TokTrie::from(&info, &vocab);
        Self {
            tok_trie,
            _vocab: vocab,
            tokenizer,
        }
    }

    /// Consume the adapter and return it wrapped as an `Arc<dyn TokenizerEnv>`.
    /// This is the shape llguidance expects.
    pub fn into_tok_env(self) -> TokEnv {
        Arc::new(self)
    }

    /// Access the underlying tokenizer (immutable).
    pub fn inner(&self) -> &Tokenizer {
        &self.tokenizer
    }
}

impl TokenizerEnv for LaiathTokenizerEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.tok_trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        // LAIATH's BPE encoder works on `&str`. If the byte slice is not
        // valid UTF-8 we fall back to the trie's greedy tokenizer — which
        // is the documented behaviour for non-canonical slices in
        // llguidance's reference adapters.
        match std::str::from_utf8(s) {
            Ok(text) => self.tokenizer.encode(text),
            Err(_) => self.tok_trie.greedy_tokenize(s),
        }
    }

    fn tokenize_is_canonical(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod cov_tests {
    // wave 2 (WP27b2): coverage tests, test-only.
    use super::*;
    use laiath_model::gguf::{test_support::gguf_bytes, GgufFile, GgufValue};

    fn tiny_env() -> LaiathTokenizerEnv {
        let kv = [
            ("general.architecture", GgufValue::String("qwen35".into())),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(
                    ["a", "b", "ab", "<eos>"]
                        .iter()
                        .map(|s| GgufValue::String((*s).into()))
                        .collect(),
                ),
            ),
            ("tokenizer.ggml.merges", GgufValue::Array(vec![GgufValue::String("a b".into())])),
            ("tokenizer.ggml.eos_token_id", GgufValue::U32(3)),
        ];
        static NEXT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir()
            .join(format!("laiath_tok_test_{}_{}.gguf", std::process::id(), seq));
        std::fs::write(&path, gguf_bytes(&kv)).unwrap();
        let g = GgufFile::open(&path);
        let _ = std::fs::remove_file(&path);
        let tok = Tokenizer::from_gguf(&g.expect("open synthetic gguf")).expect("tokenizer");
        LaiathTokenizerEnv::new(tok)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b2_inner_returns_wrapped_tokenizer() {
        let env = tiny_env();
        // `inner()` exposes the Tokenizer built from the GGUF fields above.
        assert_eq!(env.inner().eos_token_id, 3);
        assert_eq!(env.tok_trie().vocab_size(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b2_tokenize_bytes_utf8_and_fallback() {
        let env = tiny_env();
        // Valid UTF-8 goes through the BPE encoder.
        assert_eq!(env.tokenize_bytes(b"ab"), env.inner().encode("ab"));
        assert!(env.tokenize_is_canonical());
        // Invalid UTF-8 falls back to the trie's greedy tokenizer.
        let bad = b"a\xffb";
        assert_eq!(env.tokenize_bytes(bad), env.tok_trie().greedy_tokenize(bad));
    }
}
