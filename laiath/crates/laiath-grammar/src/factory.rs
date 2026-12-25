// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Process-wide `ParserFactory` + `GrammarCache`, lazily initialised from
//! the first `GrammarSystem::install` call.
//!
//! Slice-1 only wires the factory once the tokenizer is known. The outer
//! API layer will call `GrammarSystem::install()` at server startup with
//! the fully-loaded [`Tokenizer`]; tests call the `_for_tests` helpers
//! which use the llguidance single-byte approximate tokenizer.

use std::sync::{Arc, OnceLock, RwLock};

use llguidance::{ParserFactory, toktrie::TokEnv};

use crate::{
    cache::GrammarCache,
    tokenizer::LaiathTokenizerEnv,
    GrammarError,
};

/// Shared backbone: one compiled `ParserFactory` + one grammar cache per
/// server process. Cloneable so individual request handlers can hold an
/// `Arc<GrammarSystem>` without contention.
pub struct GrammarSystem {
    factory: Arc<ParserFactory>,
    cache: Arc<GrammarCache>,
    tok_env: TokEnv,
}

impl GrammarSystem {
    /// Build a grammar system around the given `TokEnv`.
    pub fn from_tok_env(tok_env: TokEnv) -> Result<Self, GrammarError> {
        let mut factory = ParserFactory::new_simple(&tok_env)
            .map_err(|e| GrammarError::Compile(format!("ParserFactory init failed: {e}")))?;
        factory.set_stderr_log_level(0);
        Ok(Self {
            factory: Arc::new(factory),
            cache: Arc::new(GrammarCache::with_default_capacity()),
            tok_env,
        })
    }

    /// Build from a [`laiath_model::tokenizer::Tokenizer`]. Consumes the
    /// tokenizer; call `inner()` on the returned system's `tok_env` to
    /// borrow it back.
    pub fn from_model_tokenizer(
        tokenizer: laiath_model::tokenizer::Tokenizer,
    ) -> Result<Self, GrammarError> {
        let env = LaiathTokenizerEnv::new(tokenizer).into_tok_env();
        Self::from_tok_env(env)
    }

    /// Build a test system backed by llguidance's single-byte approximate
    /// tokenizer. Used by the crate's unit tests and by callers that want
    /// to probe a grammar without a real GGUF tokenizer.
    pub fn for_tests() -> Result<Self, GrammarError> {
        use toktrie::ApproximateTokEnv;
        Self::from_tok_env(ApproximateTokEnv::single_byte_env())
    }

    pub fn factory(&self) -> &Arc<ParserFactory> {
        &self.factory
    }

    pub fn cache(&self) -> &Arc<GrammarCache> {
        &self.cache
    }

    pub fn tok_env(&self) -> &TokEnv {
        &self.tok_env
    }
}

/// Process-wide singleton. Installed by the server at startup (slice-2+)
/// or lazily on first test use.
static GLOBAL: OnceLock<RwLock<Option<Arc<GrammarSystem>>>> = OnceLock::new();

fn slot() -> &'static RwLock<Option<Arc<GrammarSystem>>> {
    GLOBAL.get_or_init(|| RwLock::new(None))
}

/// Install the process-wide `GrammarSystem`. Returns an error if one is
/// already installed (single-writer invariant — server wires this once).
pub fn install_global(system: Arc<GrammarSystem>) -> Result<(), GrammarError> {
    let mut guard = slot()
        .write()
        .map_err(|e| GrammarError::Runtime(format!("grammar system lock poisoned: {e}")))?;
    if guard.is_some() {
        return Err(GrammarError::Runtime(
            "GrammarSystem already installed".into(),
        ));
    }
    *guard = Some(system);
    Ok(())
}

/// Fetch the process-wide `GrammarSystem`, if any. Slice-2 wiring will
/// make this mandatory at the API boundary; for slice-1 it simply returns
/// `None` when uninstalled.
pub fn try_global() -> Option<Arc<GrammarSystem>> {
    slot().read().ok().and_then(|g| g.clone())
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M6-grammar
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn for_tests_builds_successfully() {
        let s = GrammarSystem::for_tests().unwrap();
        assert_eq!(s.cache().len(), 0);
        let vocab_size = s.tok_env().tok_trie().vocab_size();
        assert!(vocab_size >= 256);
    }
}
