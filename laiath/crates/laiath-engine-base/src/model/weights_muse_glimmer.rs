// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer (dense; sliding + NoPE global attention with a sigmoid output gate,
//! sandwich norms) per-layer weight load.
//!
//! Norm weights are used as stored: the GGUF layer norms already carry the +1 and
//! `output_norm` is plain (no +1 applied anywhere). The per-head q/k norm tensors are
//! loaded and used as stored; no constant is hard-coded in the engine. The q/k projection
//! rows are un-permuted at load (the converter's adjacent-pair RoPE order, as for llama).

#![cfg_attr(not(feature = "sycl"), allow(dead_code))]

/// Per-layer tensor suffixes (14), in load order.
pub(crate) const MUSE_GLIMMER_LAYER_TENSORS: [&str; 14] = [
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_gate.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "post_attention_norm.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
    "post_ffw_norm.weight",
];

/// Global tensors (3).
pub(crate) const MUSE_GLIMMER_GLOBAL_TENSORS: [&str; 3] =
    ["token_embd.weight", "output_norm.weight", "output.weight"];

/// Tensor names one muse-glimmer layer consists of (arena sizing + load).
pub(crate) fn muse_glimmer_layer_tensor_names(i: usize) -> Vec<String> {
    MUSE_GLIMMER_LAYER_TENSORS.iter().map(|n| format!("blk.{i}.{n}")).collect()
}

/// Errors naming the first of `names` that `has` rejects (`split_arena_sizes`
/// skips missing names silently, so this runs before sizing).
pub(crate) fn first_missing_tensor(names: &[String], has: impl Fn(&str) -> bool) -> Result<(), anyhow::Error> {
    match names.iter().find(|n| !has(n.as_str())) {
        Some(n) => Err(anyhow::anyhow!("tensor not found: {n}")),
        None => Ok(()),
    }
}

#[cfg(feature = "sycl")]
mod load {
    use std::fs::File;

    use laiath_kernels::gpu::{DeviceArena, DeviceView};

    use crate::model::weights::{DenseMlpWeights, FaWeights, LayerLoader};
    use crate::model::weights_llama::load_unpermuted;

    /// One loaded muse-glimmer layer.
    pub(in crate::model) struct MuseGlimmerLayer {
        pub attn_norm: DeviceView<f32>,
        pub post_attention_norm: DeviceView<f32>,
        pub ffn_norm: DeviceView<f32>,
        pub post_ffw_norm: DeviceView<f32>,
        pub fa: FaWeights,
        pub mlp: DenseMlpWeights,
    }

    /// Load layer `ld.prefix` of a `general.architecture == "muse-glimmer"` GGUF.
    pub(in crate::model) fn load_muse_glimmer_layer(
        ld: &LayerLoader,
        file: &mut File,
        arena: &mut DeviceArena,
        soa_arena: &mut DeviceArena,
        kq_arena: &mut DeviceArena,
    ) -> Result<MuseGlimmerLayer, anyhow::Error> {
        let attn_norm = ld.load_f32(file, arena, "attn_norm.weight")?;
        let post_attention_norm = ld.load_f32(file, arena, "post_attention_norm.weight")?;
        let ffn_norm = ld.load_f32(file, arena, "ffn_norm.weight")?;
        let post_ffw_norm = ld.load_f32(file, arena, "post_ffw_norm.weight")?;
        let attn_q_norm = ld.load_f32(file, arena, "attn_q_norm.weight")?;
        let attn_k_norm = ld.load_f32(file, arena, "attn_k_norm.weight")?;

        // The muse-glimmer GGUF converter permutes the q/k output rows for adjacent-pair RoPE, as the
        // llama converter does (blk.0 attn_k Q8_0 vs HF k_proj: rel 1.38 as stored, 0.0056 after the
        // llama permute). The engine RoPE is NEOX, so restore the HF row order at load. Global (NoPE)
        // layers are unaffected: q.k is invariant under one row order applied to both, and the q/k
        // norm weights are constant per head.
        let u = |k: &str| ld.gguf.get_u32(&format!("muse-glimmer.{k}")).map(|v| v as usize);
        let n_head = u("attention.head_count")?;
        let n_kv = u("attention.head_count_kv")?;
        let head_dim = u("attention.key_length")?;
        let (attn_q, attn_q_dtype) =
            load_unpermuted(ld, file, arena, soa_arena, kq_arena, "attn_q.weight", n_head, head_dim)?;
        let (attn_k, attn_k_dtype) =
            load_unpermuted(ld, file, arena, soa_arena, kq_arena, "attn_k.weight", n_kv, head_dim)?;
        let (attn_v, attn_v_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_v.weight")?;
        let (attn_gate, attn_gate_dtype) =
            ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_gate.weight")?;
        let (attn_output, attn_output_dtype) =
            ld.load_quant_split(file, arena, soa_arena, kq_arena, "attn_output.weight")?;
        let (gate, gate_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_gate.weight")?;
        let (up, up_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_up.weight")?;
        let (down, down_dtype) = ld.load_quant_split(file, arena, soa_arena, kq_arena, "ffn_down.weight")?;

        Ok(MuseGlimmerLayer {
            attn_norm,
            post_attention_norm,
            ffn_norm,
            post_ffw_norm,
            fa: FaWeights {
                attn_q, attn_q_dtype,
                attn_k, attn_k_dtype,
                attn_v, attn_v_dtype,
                attn_output, attn_output_dtype,
                attn_q_norm,
                attn_k_norm,
                attn_q_soa: None, attn_k_soa: None, attn_v_soa: None,
                attn_output_soa: None,
                _soa_arenas: Vec::new(),
                attn_q_kq_soa: None, attn_k_kq_soa: None,
                attn_v_kq_soa: None, attn_output_kq_soa: None,
                _kq_soa_arenas: Vec::new(),
                attn_gate: Some(attn_gate), attn_gate_dtype,
                attn_gate_soa: None, attn_gate_kq_soa: None,
            },
            mlp: DenseMlpWeights {
                gate, gate_dtype,
                up, up_dtype,
                down, down_dtype,
                gate_soa: None, up_soa: None, down_soa: None,
                _soa_arenas: Vec::new(),
                gate_kq_soa: None, up_kq_soa: None, down_kq_soa: None,
                _kq_soa_arenas: Vec::new(),
            },
        })
    }
}

#[cfg(feature = "sycl")]
pub(in crate::model) use load::load_muse_glimmer_layer;

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn weights_muse_glimmer_name_map_and_missing_error() {
        let names = muse_glimmer_layer_tensor_names(7);
        assert_eq!(names.len(), 14);
        assert!(names.iter().all(|n| n.starts_with("blk.7.") && n.ends_with(".weight")));
        for want in ["attn_gate", "attn_q_norm", "attn_k_norm", "post_attention_norm", "post_ffw_norm", "ffn_norm"] {
            assert!(names.contains(&format!("blk.7.{want}.weight")), "{want}");
        }
        assert_eq!(MUSE_GLIMMER_GLOBAL_TENSORS.len(), 3);
        assert!(first_missing_tensor(&names, |_| true).is_ok());
        // positive control: dropping one name makes the check fail naming it
        let victim = "blk.7.post_ffw_norm.weight";
        let err = first_missing_tensor(&names, |n| n != victim).unwrap_err().to_string();
        assert_eq!(err, format!("tensor not found: {victim}"));
    }
}
