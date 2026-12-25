// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `Inkling2Config`: the `inkling2_loop.*` GGUF KV keys of the Inkling-2 mini model.
//!
//! Host-only (no `sycl` gate): parsed once in `ModelConfig::from_gguf` and read by the loader.

use anyhow::{anyhow, bail, Result};

use crate::model::gguf::GgufFile;

/// KV key prefix (`general.architecture` value).
pub const ARCH: &str = "inkling2_loop";

/// Routed experts per layer; the per-expert `.scale` tensor is `[f32; N_EXPERT]` (C-SLOTSCALE).
pub const N_EXPERT: usize = 128;

#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub context_length: usize,
    pub hidden_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub key_length: usize,
    pub value_length: usize,
    /// `rope.dimension_count` (0 = no RoPE; absent key reads as 0).
    pub rope_dim: usize,
    pub rms_eps: f32,
    // Loop schedule: physical layers `loop_start..loop_end` form the looped body.
    pub loop_start: usize,
    pub loop_end: usize,
    pub gate_rank: usize,
    /// `loop.count`: passes over the loop core (required key, DA-15).
    pub loop_count: usize,
    pub loop_varying: bool,
    // Attention.
    pub swa_window: usize,
    /// Per physical layer: true = sliding-window (local), false = global.
    pub swa_pattern: Vec<bool>,
    pub relative_length: usize,
    pub relative_extent: usize,
    /// F32 in the GGUF (8.0).
    pub relative_clip: f32,
    pub qk_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub shortconv_l_cache: usize,
    pub attn_res_block_size: usize,
    // MoE.
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_expert_shared: usize,
    pub feed_forward_length: usize,
    pub expert_feed_forward_length: usize,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcap: f32,
    /// `vocab_size` key = `output.weight` rows (201024); the real vocab is the tokenizer token
    /// count (`ModelConfig::vocab_size`), which must stay below this (C-VOCAB).
    pub padded_vocab: usize,
}

fn key(k: &str) -> String {
    format!("{ARCH}.{k}")
}

fn req_u32(g: &GgufFile, k: &str) -> Result<usize> {
    // The real GGUF ships head_count / head_count_kv as per-layer arrays (uniform: 24 / 8).
    if let Some(crate::model::gguf::GgufValue::Array(arr)) = g.metadata.get(&key(k)) {
        let first = arr.first().and_then(|v| v.as_u32());
        return match first {
            Some(f) if arr.iter().all(|v| v.as_u32() == Some(f)) => Ok(f as usize),
            _ => Err(anyhow!("inkling2_loop: KV {} is a non-uniform or non-integer array", key(k))),
        };
    }
    g.get_u32(&key(k)).map(|v| v as usize).map_err(|_| anyhow!("inkling2_loop: missing or non-integer KV {}", key(k)))
}

fn opt_u32(g: &GgufFile, k: &str, default: usize) -> Result<usize> {
    match g.metadata.get(&key(k)) {
        None => Ok(default),
        Some(v) => v.as_u32().map(|v| v as usize).ok_or_else(|| anyhow!("inkling2_loop: KV {} is not an integer", key(k))),
    }
}

fn req_f32(g: &GgufFile, k: &str) -> Result<f32> {
    g.get_f32(&key(k)).map_err(|_| anyhow!("inkling2_loop: missing or non-float KV {}", key(k)))
}

impl Inkling2Config {
    /// Parse the arch-prefixed KV keys; a missing or mistyped required key errors naming the key.
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let n_layers = req_u32(g, "block_count")?;
        let swa_pattern = g
            .metadata
            .get(&key("attention.sliding_window_pattern"))
            .and_then(|v| v.as_bool_array())
            .ok_or_else(|| anyhow!("inkling2_loop: missing or non-bool-array KV {}", key("attention.sliding_window_pattern")))?;
        if swa_pattern.len() != n_layers {
            bail!("inkling2_loop: sliding_window_pattern has {} entries, block_count is {n_layers}", swa_pattern.len());
        }
        let loop_start = req_u32(g, "loop.start")?;
        let loop_end = req_u32(g, "loop.end")?;
        if !(loop_start < loop_end && loop_end <= n_layers) {
            bail!("inkling2_loop: loop range {loop_start}..{loop_end} invalid for {n_layers} layers");
        }
        let loop_varying = match g.metadata.get(&key("loop.varying")) {
            None => false,
            Some(crate::model::gguf::GgufValue::Bool(b)) => *b,
            Some(_) => bail!("inkling2_loop: KV {} is not a bool", key("loop.varying")),
        };
        let n_expert = req_u32(g, "expert_count")?;
        if n_expert != N_EXPERT {
            bail!("inkling2_loop: expert_count {n_expert} != {N_EXPERT} (the per-expert scale is [f32; {N_EXPERT}])");
        }
        Ok(Self {
            context_length: req_u32(g, "context_length")?,
            hidden_size: req_u32(g, "embedding_length")?,
            n_layers,
            n_heads: req_u32(g, "attention.head_count")?,
            n_kv_heads: req_u32(g, "attention.head_count_kv")?,
            key_length: req_u32(g, "attention.key_length")?,
            value_length: req_u32(g, "attention.value_length")?,
            rope_dim: opt_u32(g, "rope.dimension_count", 0)?,
            rms_eps: req_f32(g, "attention.layer_norm_rms_epsilon")?,
            loop_start,
            loop_end,
            gate_rank: req_u32(g, "loop.gate_rank")?,
            loop_count: req_u32(g, "loop.count")?,
            loop_varying,
            swa_window: req_u32(g, "attention.sliding_window")?,
            swa_pattern,
            relative_length: req_u32(g, "attention.relative_length")?,
            relative_extent: req_u32(g, "attention.relative_extent")?,
            relative_clip: req_f32(g, "attention.relative_clip")?,
            qk_clip: req_f32(g, "attention.qk_clip")?,
            log_scale_alpha: req_f32(g, "attention.log_scale_alpha")?,
            log_scale_floor: req_u32(g, "attention.log_scale_floor")?,
            shortconv_l_cache: req_u32(g, "shortconv.l_cache")?,
            attn_res_block_size: req_u32(g, "attn_res.block_size")?,
            n_expert,
            n_expert_used: req_u32(g, "expert_used_count")?,
            n_expert_shared: opt_u32(g, "expert_shared_count", 0)?,
            feed_forward_length: req_u32(g, "feed_forward_length")?,
            expert_feed_forward_length: req_u32(g, "expert_feed_forward_length")?,
            expert_weights_scale: req_f32(g, "expert_weights_scale")?,
            situ_beta: req_f32(g, "activation.situ_beta")?,
            situ_linear_beta: req_f32(g, "activation.situ_linear_beta")?,
            final_logit_softcap: req_f32(g, "final_logit_softcapping")?,
            padded_vocab: req_u32(g, "vocab_size")?,
        })
    }

    /// Physical layer `i` is a global-attention layer (swa pattern false).
    pub fn is_global(&self, i: usize) -> bool {
        !self.swa_pattern[i]
    }

    /// Physical layer `i` carries the loop control tensors (`loop_start <= i < loop_end`).
    pub fn is_loop_layer(&self, i: usize) -> bool {
        i >= self.loop_start && i < self.loop_end
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model::gguf::GgufValue;

    /// Synthetic `inkling2_loop` header with the KV keys of the Inkling-2 mini GGUF.
    pub(crate) fn synthetic_gguf() -> GgufFile {
        let mut metadata = std::collections::HashMap::new();
        let mut u = |k: &str, v: u32| {
            metadata.insert(format!("inkling2_loop.{k}"), GgufValue::U32(v));
        };
        u("context_length", 1_048_576);
        u("embedding_length", 2304);
        u("block_count", 24);
        u("loop.start", 6);
        u("loop.end", 18);
        u("loop.gate_rank", 64);
        u("attention.head_count", 24);
        u("attention.head_count_kv", 8);
        u("attention.key_length", 128);
        u("attention.value_length", 128);
        u("attention.sliding_window", 1024);
        u("rope.dimension_count", 0);
        u("attention.relative_length", 16);
        u("attention.relative_extent", 1024);
        u("attention.log_scale_floor", 8192);
        u("loop.count", 3);
        u("shortconv.l_cache", 4);
        u("attn_res.block_size", 6);
        u("expert_count", 128);
        u("expert_used_count", 8);
        u("expert_shared_count", 0);
        u("feed_forward_length", 1152);
        u("expert_feed_forward_length", 1152);
        u("vocab_size", 201_024);
        let mut f = |k: &str, v: f32| {
            metadata.insert(format!("inkling2_loop.{k}"), GgufValue::F32(v));
        };
        f("attention.layer_norm_rms_epsilon", 1e-6);
        f("attention.qk_clip", 22.627);
        f("attention.log_scale_alpha", 0.1);
        f("attention.relative_clip", 8.0);
        f("expert_weights_scale", 8.0);
        f("activation.situ_beta", 4.0);
        f("activation.situ_linear_beta", 25.0);
        f("final_logit_softcapping", 30.0);
        metadata.insert("inkling2_loop.loop.varying".to_string(), GgufValue::Bool(false));
        metadata.insert(
            "inkling2_loop.attention.sliding_window_pattern".to_string(),
            GgufValue::Array((0..24).map(|i| GgufValue::Bool(i % 6 != 5)).collect()),
        );
        metadata.insert("general.architecture".to_string(), GgufValue::String(ARCH.to_string()));
        GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors: vec![],
            tensor_map: std::collections::HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_config_parses_kv_keys() {
        let c = Inkling2Config::from_gguf(&synthetic_gguf()).expect("from_gguf");
        assert_eq!((c.n_layers, c.hidden_size, c.n_heads, c.n_kv_heads), (24, 2304, 24, 8));
        assert_eq!((c.loop_start, c.loop_end, c.gate_rank, c.loop_varying), (6, 18, 64, false));
        assert_eq!((c.swa_window, c.relative_length, c.relative_extent), (1024, 16, 1024));
        assert_eq!(c.relative_clip, 8.0f32);
        assert_eq!(c.loop_count, 3);
        assert_eq!((c.log_scale_floor, c.shortconv_l_cache, c.attn_res_block_size), (8192, 4, 6));
        assert_eq!((c.n_expert, c.n_expert_used, c.n_expert_shared), (128, 8, 0));
        assert_eq!(c.padded_vocab, 201_024);
        assert_eq!(c.rope_dim, 0);
        assert!((c.qk_clip - 22.627).abs() < 1e-4 && (c.log_scale_alpha - 0.1).abs() < 1e-6);
        assert_eq!((c.expert_weights_scale, c.situ_beta, c.situ_linear_beta, c.final_logit_softcap), (8.0, 4.0, 25.0, 30.0));
        // Global layers 5/11/17/23 (pattern false); loop layers 6..18.
        let globals: Vec<usize> = (0..24).filter(|&i| c.is_global(i)).collect();
        assert_eq!(globals, vec![5, 11, 17, 23]);
        let loops: Vec<usize> = (0..24).filter(|&i| c.is_loop_layer(i)).collect();
        assert_eq!(loops, (6..18).collect::<Vec<_>>());
    }

    /// Positive control: removing one key, or breaking the loop range or the expert count, fails.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_config_rejects_bad_kv() {
        for missing in ["loop.start", "attention.relative_extent", "vocab_size", "activation.situ_beta", "attn_res.block_size"] {
            let mut g = synthetic_gguf();
            g.metadata.remove(&format!("inkling2_loop.{missing}"));
            let err = Inkling2Config::from_gguf(&g).expect_err(missing);
            assert!(format!("{err:#}").contains(missing), "{missing}: {err:#}");
        }
        let mut g = synthetic_gguf();
        g.metadata.insert("inkling2_loop.loop.end".into(), GgufValue::U32(99));
        assert!(Inkling2Config::from_gguf(&g).is_err());
        let mut g = synthetic_gguf();
        g.metadata.insert("inkling2_loop.expert_count".into(), GgufValue::U32(64));
        assert!(Inkling2Config::from_gguf(&g).is_err());
    }
}

#[cfg(test)]
mod key_tests {
    use super::tests::synthetic_gguf;
    use super::*;
    use crate::model::gguf::GgufValue;

    /// U3: F32 relative_clip, real log_scale key names, old names rejected.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn relative_clip_is_f32_and_log_scale_keys() {
        let c = Inkling2Config::from_gguf(&synthetic_gguf()).unwrap();
        assert_eq!(c.relative_clip, 8.0f32);
        assert!((c.log_scale_alpha - 0.1).abs() < 1e-7 && c.log_scale_floor == 8192);
        // Control: an integer relative_clip no longer parses.
        let mut g = synthetic_gguf();
        g.metadata.insert("inkling2_loop.attention.relative_clip".into(), GgufValue::U32(8));
        assert!(Inkling2Config::from_gguf(&g).is_err());
        // Control: the old names error naming log_scale_alpha.
        let mut g = synthetic_gguf();
        let a = g.metadata.remove("inkling2_loop.attention.log_scale_alpha").unwrap();
        let f = g.metadata.remove("inkling2_loop.attention.log_scale_floor").unwrap();
        g.metadata.insert("inkling2_loop.attention.log_scaling_alpha".into(), a);
        g.metadata.insert("inkling2_loop.attention.log_scaling_floor".into(), f);
        let err = Inkling2Config::from_gguf(&g).unwrap_err();
        assert!(format!("{err:#}").contains("log_scale_alpha"), "{err:#}");
    }
}
