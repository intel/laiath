// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

pub use laiath_model::arches::*;

// PR-1 of the peer-arch decompose epic (issue #643): empty trait stubs
// for the per-arch APIs. Concrete impls land in PR-2 (`arches/qwen35moe/`
// and `arches/gemma4/`). Trait method signatures are intentionally
// minimal here — they will be filled in as each PR migrates the
// corresponding dispatch surface (PR-2 for ArchForward, PR-3 for
// ArchScratch, PR-8 for ArchLoader, PR-10 for ArchKvLayout).

/// Per-arch forward-pipeline dispatcher.
///
/// Concrete impls (PR-2): `arches::qwen35moe::Qwen35MoeArch` and
/// `arches::gemma4::Gemma4Arch`. The unsuffixed entry points in
/// `model/forward.rs` become a thin `match arch { ... }` over this trait.
pub trait ArchForward {}

/// Per-arch scratch-buffer allocator.
///
/// Concrete impls (PR-3): `forward::qwen35moe::scratch::QwenScratch` and
/// `forward::gemma4::scratch::Gemma4Scratch`. Eliminates the
/// `Option<gemma4_*>` bolt-ons on the shared `ScratchBuffers` struct.
pub trait ArchScratch {}

/// Per-arch GGUF loader.
///
/// Concrete impls (PR-8): `arches::qwen35moe::loader` and
/// `arches::gemma4::loader`. Replaces the stringly `if arch == "gemma4"`
/// dispatcher in `weights::load_layer_impl` with a trait method.
pub trait ArchLoader {}

/// Per-arch KV-cache layout descriptor.
///
/// Concrete impls (PR-10): `model::cache::QwenSessionCache` and
/// `model::cache::Gemma4SessionCache`. Eliminates the 3 `is_gemma4`
/// ladders in `forward.rs` that currently special-case paged-layer
/// filtering, per-layer KV strides, and FA backing allocation.
pub trait ArchKvLayout {}

/// Default `prefill_chunk_size` keyed by typed [`ModelArch`] tag.
///
/// PR-9 of the peer-arch decompose epic (issue #643). Wraps the
/// existing string-keyed [`default_prefill_chunk_size`] from
/// `laiath_model::arches`. Prefer this over the string-keyed peer at
/// new call sites — adding a third arch becomes a compile-error
/// reminder to register defaults at every call site.
pub fn default_prefill_chunk_size_for(arch: super::config::ModelArch) -> usize {
    match arch {
        super::config::ModelArch::Qwen35Moe => default_prefill_chunk_size("qwen35moe"),
        super::config::ModelArch::Qwen35Dense => default_prefill_chunk_size("qwen35"),
        super::config::ModelArch::Gemma4 => default_prefill_chunk_size("gemma4"),
        super::config::ModelArch::MiniCpm5 => default_prefill_chunk_size("minicpm5"),
        super::config::ModelArch::Llama => default_prefill_chunk_size("llama"),
        super::config::ModelArch::Qwen4Exp | super::config::ModelArch::Qwen4Moe => {
            default_prefill_chunk_size("qwen4exp")
        }
        super::config::ModelArch::Inkling2Loop => default_prefill_chunk_size("inkling2_loop"),
        super::config::ModelArch::MuseGlimmer => default_prefill_chunk_size("muse-glimmer"),
        super::config::ModelArch::Other => default_prefill_chunk_size(""),
    }
}

/// Whether this arch carries a structurally-supported `<think>...</think>` channel.
/// Typed peer of [`supports_thinking`].
pub fn supports_thinking_for(arch: super::config::ModelArch) -> bool {
    match arch {
        super::config::ModelArch::Qwen35Moe => supports_thinking("qwen35moe"),
        super::config::ModelArch::Qwen35Dense => supports_thinking("qwen35"),
        super::config::ModelArch::Gemma4 => supports_thinking("gemma4"),
        super::config::ModelArch::MiniCpm5 => supports_thinking("minicpm5"),
        super::config::ModelArch::Llama => supports_thinking("llama"),
        super::config::ModelArch::Qwen4Exp | super::config::ModelArch::Qwen4Moe => {
            supports_thinking("qwen4exp")
        }
        super::config::ModelArch::Inkling2Loop => supports_thinking("inkling2_loop"),
        super::config::ModelArch::MuseGlimmer => supports_thinking("muse-glimmer"),
        super::config::ModelArch::Other => false,
    }
}

/// Whether this arch has a tool-call rendering branch + extraction parser.
/// Typed peer of [`supports_tools`].
pub fn supports_tools_for(arch: super::config::ModelArch) -> bool {
    match arch {
        super::config::ModelArch::Qwen35Moe => supports_tools("qwen35moe"),
        super::config::ModelArch::Qwen35Dense => supports_tools("qwen35"),
        super::config::ModelArch::Gemma4 => supports_tools("gemma4"),
        super::config::ModelArch::MiniCpm5 => supports_tools("minicpm5"),
        super::config::ModelArch::Llama => supports_tools("llama"),
        super::config::ModelArch::Qwen4Exp | super::config::ModelArch::Qwen4Moe => {
            supports_tools("qwen4exp")
        }
        super::config::ModelArch::Inkling2Loop => supports_tools("inkling2_loop"),
        super::config::ModelArch::MuseGlimmer => supports_tools("muse-glimmer"),
        super::config::ModelArch::Other => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::config::ModelArch;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_flags_tools_thinking_true() {
        // The typed peer has no pre-type; MiniCPM5-2B capabilities come from `laiath_model::arches::family_key`.
        assert!(!supports_thinking_for(ModelArch::Llama));
        assert!(!supports_tools_for(ModelArch::Llama));
        assert_eq!(default_prefill_chunk_size_for(ModelArch::Llama), 512);
        // Negative control: `Other` keeps its meaning.
        assert!(!supports_thinking_for(ModelArch::Other));
        assert!(!supports_tools_for(ModelArch::Other));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_loop_thinking_flags() {
        assert!(supports_thinking_for(ModelArch::Inkling2Loop));
        assert!(supports_tools_for(ModelArch::Inkling2Loop));
        // Negative control: Other stays off.
        assert!(!supports_thinking_for(ModelArch::Other));
    }
}
