// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen4Exp-arch peer module (`general.architecture == "qwen4exp"`).
//!
//! Holds the tensor role map (D3). The hyper-connection norms (`hc_*_norm`,
//! `output_hc_norm`, width 4 x hidden) replace `attn_norm`, `post_attention_norm`
//! and `output_norm`, so none of those three names is ever requested. The forward /
//! loader bodies land here in later work packages.

use crate::model::weights::LayerType;

/// Qwen4Exp-arch marker type.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4ExpArch;

impl super::super::arches::ArchForward for Qwen4ExpArch {}
impl super::super::arches::ArchScratch for Qwen4ExpArch {}
impl super::super::arches::ArchLoader for Qwen4ExpArch {}
impl super::super::arches::ArchKvLayout for Qwen4ExpArch {}

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::DeviceView;

/// Extra per-layer qwen4exp tensors (plan C-Q4W). Every tensor keeps its file dtype on the
/// device as raw bytes: BF16 (`hc_*_{down,up,inject}`, `indexer_{q,k}_proj`, `ple_{key,value}`),
/// F16 (`ple_conv1d`), F32 (`indexer_{q,k}_norm`, `ple_norm_*`). The hc norms stay in the
/// `attn_norm` / `post_attention_norm` slots of `LayerWeights`.
#[cfg(feature = "sycl")]
pub struct Qwen4ExpLayerWeights {
    pub hc_attn_down: DeviceView<u8>,   // BF16 [10240, 320]
    pub hc_attn_up: DeviceView<u8>,     // BF16 [320, 10240]
    pub hc_attn_inject: DeviceView<u8>, // BF16 [10240, 4]
    pub hc_ffn_down: DeviceView<u8>,
    pub hc_ffn_up: DeviceView<u8>,
    pub hc_ffn_inject: DeviceView<u8>,
    /// FA layers only.
    pub indexer_q_proj: Option<DeviceView<u8>>, // BF16 [2560, 512]
    pub indexer_k_proj: Option<DeviceView<u8>>, // BF16 [2560, 128]
    pub indexer_q_norm: Option<DeviceView<f32>>, // F32 [128]
    pub indexer_k_norm: Option<DeviceView<f32>>, // F32 [128]
    /// Layer `QWEN4EXP_PLE_LAYER` only.
    pub ple_key: Option<DeviceView<u8>>,        // BF16 [2560, 10240]
    pub ple_value: Option<DeviceView<u8>>,      // BF16 [2560, 2560]
    pub ple_conv1d: Option<DeviceView<u8>>,     // F16 [4, 10240]
    pub ple_norm_key: Option<DeviceView<f32>>,  // F32 [10240]
    pub ple_norm_query: Option<DeviceView<f32>>, // F32 [10240]
    pub ple_norm_conv: Option<DeviceView<f32>>, // F32 [10240]
}

#[cfg(feature = "sycl")]
impl Qwen4ExpLayerWeights {
    /// Non-owning alias of every view (see `LayerWeights::alias`).
    pub(crate) fn alias(&self) -> Self {
        fn b8(v: &Option<DeviceView<u8>>) -> Option<DeviceView<u8>> { v.as_ref().map(DeviceView::borrow_raw) }
        fn b32(v: &Option<DeviceView<f32>>) -> Option<DeviceView<f32>> { v.as_ref().map(DeviceView::borrow_raw) }
        Self {
            hc_attn_down: self.hc_attn_down.borrow_raw(),
            hc_attn_up: self.hc_attn_up.borrow_raw(),
            hc_attn_inject: self.hc_attn_inject.borrow_raw(),
            hc_ffn_down: self.hc_ffn_down.borrow_raw(),
            hc_ffn_up: self.hc_ffn_up.borrow_raw(),
            hc_ffn_inject: self.hc_ffn_inject.borrow_raw(),
            indexer_q_proj: b8(&self.indexer_q_proj),
            indexer_k_proj: b8(&self.indexer_k_proj),
            indexer_q_norm: b32(&self.indexer_q_norm),
            indexer_k_norm: b32(&self.indexer_k_norm),
            ple_key: b8(&self.ple_key),
            ple_value: b8(&self.ple_value),
            ple_conv1d: b8(&self.ple_conv1d),
            ple_norm_key: b32(&self.ple_norm_key),
            ple_norm_query: b32(&self.ple_norm_query),
            ple_norm_conv: b32(&self.ple_norm_conv),
        }
    }
}

/// Model-global qwen4exp tensors and PLE host state (plan C-Q4W / C-PLE).
#[cfg(feature = "sycl")]
pub struct Qwen4ExpGlobals {
    pub output_hc_down: DeviceView<u8>, // BF16 [10240, 320]
    pub output_hc_up: DeviceView<u8>,   // BF16 [320, 10240]
    pub ple_params: super::qwen4exp_ple::PleParams,
    pub ple: super::qwen4exp_ple::Qwen4ExpPle,
    /// Decode PLE row prefetcher (C-PF); set after the weight cache is mapped. Holds a raw pointer into
    /// that mapping: `ModelWeights` declares `qwen4exp` before `weight_cache` so this drops first.
    pub ple_prefetch: Option<super::qwen4exp_ple::PlePrefetcher>,
    /// MTP head (separate head GGUF, `[q4e_mtp]`); set by the engine after the trunk load.
    pub mtp: Option<super::qwen4exp_mtp::Qwen4ExpMtpHead>,
}

/// Layer index that carries the PLE tensors (`ple.layers = [1]` in the analysed GGUF).
pub const QWEN4EXP_PLE_LAYER: usize = 1;

/// Final hyper-connection norm; the qwen4exp stand-in for `output_norm.weight`.
pub const QWEN4EXP_OUTPUT_NORM: &str = "output_hc_norm.weight";

/// Global (non-block) tensor roles. `per_layer_token_embd.weight` lives on the last
/// shard and is never uploaded to the device (DA-6).
pub fn qwen4exp_global_roles() -> Vec<String> {
    [
        "token_embd.weight",
        "output.weight",
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "per_layer_token_embd.weight",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// Tensor roles of block `i`. No `attn_norm` / `post_attention_norm`.
pub fn qwen4exp_layer_roles(i: usize, layer_type: LayerType) -> Vec<String> {
    let p = format!("blk.{i}");
    let mut names: Vec<String> = Vec::new();
    for hc in ["hc_attn", "hc_ffn"] {
        for r in ["norm", "down", "up", "inject"] {
            names.push(format!("{p}.{hc}_{r}.weight"));
        }
    }
    for r in [
        "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
        "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp",
    ] {
        names.push(format!("{p}.{r}.weight"));
    }
    match layer_type {
        LayerType::Gdn => {
            for r in ["attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight",
                      "ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "ssm_norm.weight", "ssm_out.weight"] {
                names.push(format!("{p}.{r}"));
            }
        }
        LayerType::FullAttention | LayerType::SlidingWindow => {
            for r in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                      "attn_q_norm.weight", "attn_k_norm.weight",
                      "indexer.q_proj.weight", "indexer.k_proj.weight",
                      "indexer.q_norm.weight", "indexer.k_norm.weight"] {
                names.push(format!("{p}.{r}"));
            }
        }
    }
    if i == QWEN4EXP_PLE_LAYER {
        for r in ["ple_key", "ple_value", "ple_conv1d", "ple_norm_conv", "ple_norm_key", "ple_norm_query"] {
            names.push(format!("{p}.{r}.weight"));
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Tensor names of the analysed GGUF (gguf-analysis.md "Tensor diff"), `blk.N` normalised to `blk.N`.
    fn analysed_names(i: usize, lt: LayerType) -> BTreeSet<String> {
        let mut s: BTreeSet<String> = BTreeSet::new();
        let p = format!("blk.{i}");
        for hc in ["hc_attn", "hc_ffn"] {
            for r in ["norm", "down", "up", "inject"] {
                s.insert(format!("{p}.{hc}_{r}.weight"));
            }
        }
        for r in ["ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
                  "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp"] {
            s.insert(format!("{p}.{r}.weight"));
        }
        let rest: &[&str] = if lt == LayerType::Gdn {
            &["attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_a",
              "ssm_dt.bias", "ssm_conv1d.weight", "ssm_norm.weight", "ssm_out.weight"]
        } else {
            &["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
              "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_proj.weight",
              "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"]
        };
        for r in rest {
            s.insert(format!("{p}.{r}"));
        }
        if i == 1 {
            for r in ["ple_key", "ple_value", "ple_conv1d", "ple_norm_conv", "ple_norm_key", "ple_norm_query"] {
                s.insert(format!("{p}.{r}.weight"));
            }
        }
        s
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-roles", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn roles_cover_tensor_list() {
        // block 0 = GDN, block 1 = GDN + PLE, block 3 = full attention (every 4th)
        for (i, lt) in [(0, LayerType::Gdn), (1, LayerType::Gdn), (3, LayerType::FullAttention)] {
            let roles = qwen4exp_layer_roles(i, lt);
            let set: BTreeSet<String> = roles.iter().cloned().collect();
            assert_eq!(set.len(), roles.len(), "duplicate role in block {i}");
            assert_eq!(set, analysed_names(i, lt), "block {i} role map differs from the tensor list");
        }
        let mut all: Vec<String> = qwen4exp_global_roles();
        for (i, lt) in [(0, LayerType::Gdn), (1, LayerType::Gdn), (3, LayerType::FullAttention)] {
            all.extend(qwen4exp_layer_roles(i, lt));
        }
        for n in &all {
            assert!(!n.contains("attn_norm.weight") || n.contains("hc_attn_norm"), "plain attn_norm: {n}");
            assert!(!n.contains("post_attention_norm"), "post_attention_norm: {n}");
            assert_ne!(n, "output_norm.weight");
        }
        assert!(all.iter().any(|n| n == QWEN4EXP_OUTPUT_NORM));
    }
}
