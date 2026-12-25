// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MiniCpm5-arch peer module (`general.architecture == "minicpm5"`).
//!
//! MiniCPM5-15B-A2.5B: 28 full-attention layers with a sigmoid output gate and no
//! QK-norm, block 0 a dense FFN, blocks 1..27 sigmoid+bias top-16-of-160 MoE with
//! one ungated shared expert. Modelled on `super::qwen35moe`: the forward, loader
//! and MoE bodies reuse the Qwen flat files and branch on `ModelArch::MiniCpm5`.

/// MiniCpm5-arch marker type; the `Arch*` trait surfaces are empty stubs today.
#[derive(Debug, Clone, Copy, Default)]
pub struct MiniCpm5Arch;

impl super::super::arches::ArchForward for MiniCpm5Arch {}
impl super::super::arches::ArchScratch for MiniCpm5Arch {}
impl super::super::arches::ArchLoader for MiniCpm5Arch {}
impl super::super::arches::ArchKvLayout for MiniCpm5Arch {}

#[cfg(test)]
mod tests {
    use crate::model::config::ModelArch;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_arch_parse() {
        assert_eq!(ModelArch::from_arch_str("minicpm5"), ModelArch::MiniCpm5);
        assert_ne!(ModelArch::from_arch_str("minicpm5"), ModelArch::Other);
        assert_eq!(ModelArch::from_arch_str("qwen35moe"), ModelArch::Qwen35Moe);
        assert_eq!(ModelArch::from_arch_str("minicpm4"), ModelArch::Other);
    }
}
