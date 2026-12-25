// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

pub mod backend;
pub mod memory;
pub mod cache;
pub mod dropkv;
pub mod eviction_policy;
pub mod kv_tiers;
pub mod mamba_lru;
pub mod radix;
#[cfg(test)]
mod radix_publish_lifecycle_tests;
pub mod shared_block_pool;
pub mod stats;

pub use backend::KvCacheBackend;
pub use shared_block_pool::SharedBlockPool;
pub use stats::{CacheStats, PagedStats};

/// Layer type — shared between cache, scheduler, and weights.
///
/// `SlidingWindow` layers behave like `FullAttention` for KV storage
/// (same paged-pool layout, same K/V write path) but the read kernel
/// caps the attention range at `sliding_window` tokens. Used by
/// Gemma 4's hybrid SWA+FA stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    Gdn,
    FullAttention,
    SlidingWindow,
}

/// Opaque handle to a slot in the engine-side `GdnStatePool` (the SGLang
/// MambaPool equivalent — per-layer big GPU tensor sliced by slot id). The
/// pool itself lives in `laiath-engine-base` because it owns GPU memory;
/// the handle type is defined here so `radix::RadixTree` can reference it
/// without taking a dependency on laiath-kernels.
///
/// Absence of a slot is represented by `Option<GdnSlotId>` at every call
/// site — no sentinel value. `None` means "no SSM/GDN checkpoint at this
/// location" (radix node before the first page boundary, fresh session
/// with no prior state, FA-only model). The `Option` forces every consumer
/// to handle both cases explicitly via pattern match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnSlotId(pub u32);

impl GdnSlotId {
    /// Raw index into a per-layer state tensor. Always valid (never a
    /// sentinel); `Option<GdnSlotId>` is the vocabulary for absence.
    #[inline]
    pub fn as_index(self) -> usize {
        self.0 as usize
    }
}

/// In-memory KV cache storage format.
///
/// Distinct from `KvDtype` (which controls serialization wire format for
/// session persistence). `KvFormat` describes how KV entries are stored
/// in GPU memory during live inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvFormat {
    Bf16,
    /// TurboQuant k3v4: 3-bit MSE Lloyd-Max keys (FWHT-rotated) + 4-bit uniform
    /// values. ~4x vs bf16. Opt-in via `LAIATH_KV_FORMAT=turboquant_k3v4`.
    TurboQuantK3V4,
    /// TurboQuant k8v4: FP8 (E4M3) keys + 4-bit uniform values. Matches vLLM's
    /// `turboquant_k8v4` preset (~2.6x vs bf16, near-lossless keys, +1.17% PPL).
    /// Shares the TQ pool, V path, scale buffers, and `enable_turboquant` entry
    /// point with k3v4; differs only in the key path (no FWHT, no centroids,
    /// 256 bytes/head). Opt-in via `LAIATH_KV_FORMAT=turboquant_k8v4`.
    TurboQuantK8V4,
    /// OSCAR INT2 (#528): data-derived per-layer rotation + asymmetric INT2 for
    /// both K and V. Opt-in only via `LAIATH_KV_FORMAT=oscar_int2`; default is
    /// `Bf16`, so all OSCAR code paths are dead unless explicitly selected.
    OscarInt2,
}

impl KvFormat {
    /// Parse the `LAIATH_KV_FORMAT` env string. Unknown / unset → `Bf16`
    /// (the kill-switch default: OSCAR + TQ are both off unless named).
    pub fn from_env_str(s: &str) -> Self {
        match s {
            "turboquant_k3v4" => KvFormat::TurboQuantK3V4,
            "turboquant_k8v4" => KvFormat::TurboQuantK8V4,
            "oscar_int2" => KvFormat::OscarInt2,
            _ => KvFormat::Bf16,
        }
    }

    /// True for any TurboQuant variant (k3v4 or k8v4). Both share the TQ paged
    /// pool (`SharedKvBackingTq`), the K/V scale buffers, the 4-bit uniform
    /// value path, and the `enable_turboquant` session entry point — they
    /// differ only in the key encoding. Every TQ dispatch gate in the Qwen
    /// forward path uses this so a new TQ variant slots in without a new branch.
    #[inline]
    pub fn is_turboquant(self) -> bool {
        matches!(self, KvFormat::TurboQuantK3V4 | KvFormat::TurboQuantK8V4)
    }

    /// True iff the KEY path stores FP8 E4M3 (k8v4). Switches the key
    /// compress/decompress kernel to the FP8 variant and FORBIDS the fused
    /// 3-bit-key LGRF read kernel (which hardcodes 96-byte keys + centroid
    /// lookup + Q-FWHT). FP8-key reads use decompress→bf16-scratch→bf16-SDP.
    #[inline]
    pub fn tq_key_is_fp8(self) -> bool {
        matches!(self, KvFormat::TurboQuantK8V4)
    }
}

#[cfg(test)]
mod kv_format_tests {
    use super::KvFormat;

    #[test]
    fn default_is_bf16_oscar_off_unless_named() {
        // The kill-switch contract: absent or unrecognized → Bf16 (OSCAR off).
        assert_eq!(KvFormat::from_env_str(""), KvFormat::Bf16);
        assert_eq!(KvFormat::from_env_str("bf16"), KvFormat::Bf16);
        assert_eq!(KvFormat::from_env_str("nonsense"), KvFormat::Bf16);
        // Explicit opt-in is the ONLY way to turn OSCAR on.
        assert_eq!(KvFormat::from_env_str("oscar_int2"), KvFormat::OscarInt2);
        // TQ still works.
        assert_eq!(KvFormat::from_env_str("turboquant_k3v4"), KvFormat::TurboQuantK3V4);
        assert_eq!(KvFormat::from_env_str("turboquant_k8v4"), KvFormat::TurboQuantK8V4);
    }

    #[test]
    fn tq_helpers_classify_variants() {
        // is_turboquant: both TQ presets, nothing else.
        assert!(KvFormat::TurboQuantK3V4.is_turboquant());
        assert!(KvFormat::TurboQuantK8V4.is_turboquant());
        assert!(!KvFormat::Bf16.is_turboquant());
        assert!(!KvFormat::OscarInt2.is_turboquant());
        // tq_key_is_fp8: only k8v4.
        assert!(KvFormat::TurboQuantK8V4.tq_key_is_fp8());
        assert!(!KvFormat::TurboQuantK3V4.tq_key_is_fp8());
        assert!(!KvFormat::Bf16.tq_key_is_fp8());
        assert!(!KvFormat::OscarInt2.tq_key_is_fp8());
    }
}

/// Configuration for TurboQuant KV cache compression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurboQuantConfig {
    pub key_bits: u8,
    pub value_bits: u8,
    pub head_dim: usize,
    pub enabled_layers: Vec<usize>,
    pub fallback_value_bits: u8,
    pub min_context_threshold: usize,
}

impl TurboQuantConfig {
    /// Default config for Qwen3.6-35B-A3B on PTL.
    pub fn qwen36_35b_a3b() -> Self {
        Self {
            key_bits: 3,
            value_bits: 2,
            head_dim: 256,
            enabled_layers: vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
            fallback_value_bits: 4,
            min_context_threshold: 4096,
        }
    }

    /// Check if a given layer index has TurboQuant enabled.
    pub fn is_enabled_for_layer(&self, layer_idx: usize) -> bool {
        self.enabled_layers.contains(&layer_idx)
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23b1_gdn_slot_id_as_index() {
        assert_eq!(GdnSlotId(7).as_index(), 7usize);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23b1_turboquant_qwen36_layers() {
        let c = TurboQuantConfig::qwen36_35b_a3b();
        assert_eq!((c.key_bits, c.value_bits, c.head_dim), (3, 2, 256));
        assert!(c.is_enabled_for_layer(3));
        assert!(c.is_enabled_for_layer(39));
        assert!(!c.is_enabled_for_layer(4));
    }
}
