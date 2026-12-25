// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen4-35B-A3B peer module (`ModelArch::Qwen4Moe`): per-layer extra weights and role names.
//!
//! Copy-and-adapt of the Flash Next peer module; no code is shared with it (user constraint of the
//! S1 session). The hyper-connection norms (`hc_*_norm`, `output_hc_norm`, width 4 x hidden)
//! replace `attn_norm`, `post_attention_norm` and `output_norm`.

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::DeviceView;

use crate::model::gguf::{GgufFile, GgufValue};

/// Final hyper-connection norm; stands in for `output_norm.weight`.
pub const OUTPUT_NORM: &str = "output_hc_norm.weight";

/// Per-layer (pre-mixer, pre-FFN) norm tensor names; stand in for `attn_norm` / `post_attention_norm`.
pub const LAYER_NORM_ROLES: (&str, &str) = ("hc_attn_norm.weight", "hc_ffn_norm.weight");

/// Rows of the hc `down` part inside the fused `hc_*_down_inject` tensor (low rank 256).
pub const HC_DOWN_ROWS: usize = 256;
/// Rows of the hc `inject` part inside the fused `hc_*_down_inject` tensor (hc width 4).
pub const HC_INJECT_ROWS: usize = 4;

/// Layer index that carries the PLE tensors: first entry of `{arch}.ple.layers` (1 when absent).
pub fn ple_layer(gguf: &GgufFile) -> usize {
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    match gguf.metadata.get(&format!("{arch}.ple.layers")) {
        Some(GgufValue::Array(arr)) if !arr.is_empty() => arr[0].as_u32().unwrap_or(1) as usize,
        _ => 1,
    }
}

/// One hc weight on the device, in one of two layouts (one model holds one variant only):
/// `Bf16`: host-widened BF16 bytes. `Q8`: Q8_0 SOA pair, `d` fp16 scales `[rows, n_in / 32]` and `q` int8
/// values `[rows, n_in]`, both row-major and 64 B aligned.
#[cfg(feature = "sycl")]
pub enum HcWeight {
    Bf16(DeviceView<u8>),
    Q8 { d: DeviceView<u8>, q: DeviceView<u8> },
}

#[cfg(feature = "sycl")]
impl HcWeight {
    /// Non-owning alias of every view.
    pub(crate) fn alias(&self) -> Self {
        match self {
            HcWeight::Bf16(v) => HcWeight::Bf16(v.borrow_raw()),
            HcWeight::Q8 { d, q } => HcWeight::Q8 { d: d.borrow_raw(), q: q.borrow_raw() },
        }
    }

    /// BF16 pointer for the `Bf16` variant.
    pub fn bf16(&self) -> Option<*const u16> {
        match self {
            HcWeight::Bf16(v) => Some(v.as_ptr() as *const u16),
            HcWeight::Q8 { .. } => None,
        }
    }

    /// `(scales fp16, values int8)` pointers for the `Q8` variant.
    pub fn q8(&self) -> Option<(*const u16, *const i8)> {
        match self {
            HcWeight::Q8 { d, q } => Some((d.as_ptr() as *const u16, q.as_ptr() as *const i8)),
            HcWeight::Bf16(_) => None,
        }
    }
}

/// Extra per-layer tensors of the Qwen4-35B-A3B path. hc `down` / `inject` / `up` are `HcWeight`: Q8_0 SOA
/// pairs (default) or host-widened BF16 bytes (`LAIATH_QWEN4MOE_HC_Q8=0`); Q8_0 in the file. Indexer q/k proj
/// and PLE key/value keep their file dtype (BF16) as raw bytes, `ple_conv1d` F16 raw, the norms F32.
#[cfg(feature = "sycl")]
pub struct Qwen4MoeLayerWeights {
    pub hc_attn_down: HcWeight,   // [256, 8192]
    pub hc_attn_up: HcWeight,     // [8192, 256]
    pub hc_attn_inject: HcWeight, // [4, 8192]
    pub hc_ffn_down: HcWeight,
    pub hc_ffn_up: HcWeight,
    pub hc_ffn_inject: HcWeight,
    /// FA layers only.
    pub indexer_q_proj: Option<DeviceView<u8>>,
    pub indexer_k_proj: Option<DeviceView<u8>>,
    pub indexer_q_norm: Option<DeviceView<f32>>,
    pub indexer_k_norm: Option<DeviceView<f32>>,
    /// Layer `ple_layer(gguf)` only.
    pub ple_key: Option<DeviceView<u8>>,
    pub ple_value: Option<DeviceView<u8>>,
    pub ple_conv1d: Option<DeviceView<u8>>,
    pub ple_norm_key: Option<DeviceView<f32>>,
    pub ple_norm_query: Option<DeviceView<f32>>,
    pub ple_norm_conv: Option<DeviceView<f32>>,
}

/// Model-level globals of the Qwen4-35B-A3B path: the output hyper-connection weights (`HcWeight`: Q8_0 SOA
/// pair or BF16 on the device, Q8_0 in the file), the PLE parameters and the host-only PLE table handle (never uploaded; the decode
/// prefetcher reads the mmap). Declared before `weight_cache` in `ModelWeights` (the prefetcher joins first).
#[cfg(feature = "sycl")]
pub struct Qwen4MoeGlobals {
    pub output_hc_down: HcWeight, // [256, 8192]
    pub output_hc_up: HcWeight,   // [8192, 256]
    pub ple_params: super::qwen4moe_ple::PleParams,
    pub ple: super::qwen4moe_ple::Qwen4MoePle,
    pub ple_prefetch: Option<super::qwen4moe_ple::PlePrefetcher>,
    /// PLE row source chosen at load (C-SEL); `Mmap` until `load` / `load_global` overwrite it.
    pub ple_source: super::qwen4moe_ple::PleSourceKind,
    /// Embedded NextN/MTP head (block `mtp_block_idx`); `None` without the block, with `LAIATH_NO_MTP`, or on a load error.
    pub mtp: Option<super::qwen4moe_mtp::Qwen4MoeMtpHead>,
}

#[cfg(feature = "sycl")]
impl Qwen4MoeLayerWeights {
    /// Non-owning alias of every view (see `LayerWeights::alias`).
    pub(crate) fn alias(&self) -> Self {
        fn b8(v: &Option<DeviceView<u8>>) -> Option<DeviceView<u8>> { v.as_ref().map(DeviceView::borrow_raw) }
        fn b32(v: &Option<DeviceView<f32>>) -> Option<DeviceView<f32>> { v.as_ref().map(DeviceView::borrow_raw) }
        Self {
            hc_attn_down: self.hc_attn_down.alias(),
            hc_attn_up: self.hc_attn_up.alias(),
            hc_attn_inject: self.hc_attn_inject.alias(),
            hc_ffn_down: self.hc_ffn_down.alias(),
            hc_ffn_up: self.hc_ffn_up.alias(),
            hc_ffn_inject: self.hc_ffn_inject.alias(),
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
