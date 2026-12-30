// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DFlash draft model — BF16 safetensors loader.
//!
//! Companion to `dense.rs` (Qwen3-8B target). The draft is a 5-layer
//! non-causal cross-attention model that feeds `target_hidden` from the
//! target's intermediate layer hidden states. See
//! `$LAIATH_MODEL_DIR/Qwen3-8B-DFlash-b16/modeling_dflash.py`
//! for the reference Python implementation.
//!
//! The tensor naming in the draft checkpoint differs from the target:
//!   - Draft per-layer names drop the `model.` prefix:
//!     `layers.{i}.self_attn.q_proj.weight`, etc.
//!   - Draft has three top-level tensors: `fc.weight`, `hidden_norm.weight`,
//!     `norm.weight`.

use std::path::Path;
#[cfg(feature = "sycl")]
use std::fs::File;
#[cfg(feature = "sycl")]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "sycl")]
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
#[cfg(feature = "sycl")]
use anyhow::bail;

#[cfg(feature = "sycl")]
use super::safetensors::{SafetensorDtype, SafetensorsIndex};
#[cfg(feature = "sycl")]
use super::gguf::{GgufFile, GgufValue};
#[cfg(feature = "sycl")]
use super::weight_util::tensor_byte_size;

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceArena, DeviceBuffer, GpuDevice};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct DFlashConfig {
    pub block_size: usize,          // 16
    pub n_hidden_layers: usize,     // 5
    pub num_target_layers: usize,   // 36 (target model's layer count)
    pub hidden_size: usize,         // 4096
    pub n_heads: usize,             // 32
    pub n_kv_heads: usize,          // 8
    pub head_dim: usize,            // 128
    pub intermediate_size: usize,   // 12288
    pub rms_eps: f32,               // 1e-6
    pub rope_theta: f32,            // 1e6
    pub rope_dim: usize,            // = head_dim
    pub max_position: usize,        // 40960

    /// Explicit tap indices into the target's per-layer hidden states, from
    /// `dflash_config.target_layer_ids` (e.g. DSpark's `[4,16,28,40,52]`).
    /// `None` for configs that don't declare this (Qwen3-8B / 35B-A3B
    /// drafts) — those fall back to [`build_target_layer_ids`].
    pub target_layer_ids: Option<Vec<usize>>,
    /// From top-level `mask_token_id` or `dflash_config.mask_token_id`.
    pub mask_token_id: Option<u32>,
    /// Markov-head embedding rank, from `dflash_config.markov_rank` (JSON)
    /// / `dspark.markov_rank` (GGUF). `None` when the config doesn't
    /// declare it (older DFlash configs with no markov head at all) — the
    /// loader then derives it from the loaded `markov_w1` tensor's own
    /// shape instead of trusting an absent config value.
    pub markov_rank: Option<usize>,
    /// RoPE scaling type from `rope_parameters.rope_type` (e.g. `"yarn"`).
    pub rope_scaling_type: Option<String>,
    /// RoPE scaling factor from `rope_parameters.factor`.
    pub rope_scaling_factor: Option<f32>,
    /// From `rope_parameters.original_max_position_embeddings`.
    pub rope_scaling_original_max_position: Option<usize>,

    // ---- DFlash2 fields (ADR-009 §5.2). `None` for DFlash1/DSpark configs
    // that don't declare them — [`Self::from_gguf`] never sets these. ----
    /// Grouped dynamic causal conv kernel size, from `dflash.conv_kernel_size`.
    pub conv_kernel_size: Option<usize>,
    /// Grouped dynamic causal conv group size, from `dflash.conv_group_size`.
    pub conv_group_size: Option<usize>,
    /// `CandidateSelector` codebook rank, from `dflash.selector_rank`.
    pub selector_rank: Option<usize>,
    /// `CandidateSelector` top-k candidate count, from `dflash.selector_top_k`.
    pub selector_top_k: Option<usize>,
    /// Attention lookback window, from `dflash.attention.sliding_window`.
    pub sliding_window: Option<usize>,
    /// Whether the draft's attention is causal, from `dflash.attention.causal`.
    /// [`Self::from_gguf_dflash2`] bails if the key is missing; it keeps the
    /// parsed flag (`Some(false)` for the non-causal 27B drafter, `Some(true)`
    /// for the causal top-k drafter) for the attention-mask select.
    pub is_causal: Option<bool>,
}

impl DFlashConfig {
    /// Parse the DFlash draft's `config.json`. Fails loudly on missing fields.
    pub fn from_hf_config_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading DFlash config.json at {path:?}"))?;
        let json: serde_json::Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing DFlash config.json at {path:?}"))?;
        let obj = json.as_object()
            .ok_or_else(|| anyhow!("config.json is not a JSON object: {path:?}"))?;

        fn u(obj: &serde_json::Map<String, serde_json::Value>, k: &str) -> Result<u64> {
            obj.get(k)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow!("config.json missing numeric field `{k}`"))
        }
        fn f(obj: &serde_json::Map<String, serde_json::Value>, k: &str) -> Result<f64> {
            obj.get(k)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| anyhow!("config.json missing float field `{k}`"))
        }

        let block_size = u(obj, "block_size")? as usize;
        let n_hidden_layers = u(obj, "num_hidden_layers")? as usize;
        let num_target_layers = u(obj, "num_target_layers")? as usize;
        let hidden_size = u(obj, "hidden_size")? as usize;
        let n_heads = u(obj, "num_attention_heads")? as usize;
        let n_kv_heads = u(obj, "num_key_value_heads")? as usize;
        let head_dim = u(obj, "head_dim").unwrap_or((hidden_size / n_heads) as u64) as usize;
        let intermediate_size = u(obj, "intermediate_size")? as usize;
        let rms_eps = f(obj, "rms_norm_eps")? as f32;
        let rope_dim = head_dim;
        let max_position = u(obj, "max_position_embeddings")? as usize;

        // `dflash_config` nests DSpark-specific fields (target_layer_ids,
        // mask_token_id) that older DFlash configs (Qwen3-8B / 35B-A3B
        // drafts) don't have. All optional — absence keeps existing configs
        // parsing unchanged.
        let dflash_config = obj.get("dflash_config").and_then(|v| v.as_object());

        let target_layer_ids: Option<Vec<usize>> = dflash_config
            .and_then(|d| d.get("target_layer_ids"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64())
                    .map(|v| v as usize)
                    .collect()
            });

        let mask_token_id: Option<u32> = obj.get("mask_token_id")
            .and_then(|v| v.as_u64())
            .or_else(|| dflash_config.and_then(|d| d.get("mask_token_id")).and_then(|v| v.as_u64()))
            .map(|v| v as u32);

        // Mirrors the converter's own precedence
        // (`convert_dspark_safetensors_to_gguf.py`:
        // `dflash_config.get('markov_rank', config.get('markov_rank'))`):
        // prefer the nested `dflash_config.markov_rank`, fall back to a
        // top-level `markov_rank`.
        let markov_rank: Option<usize> = dflash_config
            .and_then(|d| d.get("markov_rank"))
            .and_then(|v| v.as_u64())
            .or_else(|| obj.get("markov_rank").and_then(|v| v.as_u64()))
            .map(|v| v as usize);

        // RoPE: DSpark declares no top-level `rope_theta`; it lives under
        // `rope_parameters.rope_theta` (YaRN). Older configs have a flat
        // top-level `rope_theta` and no `rope_parameters` block. Prefer
        // top-level when present, else fall back to the nested value.
        let rope_parameters = obj.get("rope_parameters").and_then(|v| v.as_object());
        let rope_theta = match f(obj, "rope_theta") {
            Ok(v) => v as f32,
            Err(e) => rope_parameters
                .and_then(|r| r.get("rope_theta"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .ok_or(e)?,
        };
        let rope_scaling_type = rope_parameters
            .and_then(|r| r.get("rope_type"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let rope_scaling_factor = rope_parameters
            .and_then(|r| r.get("factor"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let rope_scaling_original_max_position = rope_parameters
            .and_then(|r| r.get("original_max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        Ok(Self {
            block_size,
            n_hidden_layers,
            num_target_layers,
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            intermediate_size,
            rms_eps,
            rope_theta,
            rope_dim,
            max_position,
            target_layer_ids,
            mask_token_id,
            markov_rank,
            rope_scaling_type,
            rope_scaling_factor,
            rope_scaling_original_max_position,
            conv_kernel_size: None,
            conv_group_size: None,
            selector_rank: None,
            selector_top_k: None,
            sliding_window: None,
            is_causal: None,
        })
    }

    /// Parse the DFlash draft's config straight from a GGUF's `dspark.*` KV
    /// pairs (mirrors [`Self::from_hf_config_json`]). Fails loudly on a
    /// missing *structural* field (`block_size`, `num_hidden_layers`,
    /// `hidden_size`, `num_attention_heads`, `num_key_value_heads`,
    /// `head_dim`, `intermediate_size`, `rms_norm_eps`, `rope_theta`) via
    /// `GgufFile::get_u32`/`get_f32`'s own `KeyNotFound` error. The optional
    /// fields (`target_layer_ids`, `mask_token_id`, RoPE scaling) are `None`
    /// if their KV is absent, matching the JSON loader's semantics.
    #[cfg(feature = "sycl")]
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let block_size = gguf.get_u32("dspark.block_size")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let n_hidden_layers = gguf.get_u32("dspark.num_hidden_layers")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let hidden_size = gguf.get_u32("dspark.hidden_size")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let n_heads = gguf.get_u32("dspark.num_attention_heads")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let n_kv_heads = gguf.get_u32("dspark.num_key_value_heads")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let head_dim = gguf.get_u32("dspark.head_dim")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let intermediate_size = gguf.get_u32("dspark.intermediate_size")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let rms_eps = gguf.get_f32("dspark.rms_norm_eps")
            .map_err(|e| anyhow!("gguf: {e}"))?;
        let rope_theta = gguf.get_f32("dspark.rope_theta")
            .map_err(|e| anyhow!("gguf: {e}"))?;
        let explicit_rope_dim = gguf.metadata
            .get("dspark.rope_dim")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize);
        let rope_dim = resolve_rope_dim(head_dim, explicit_rope_dim)?;

        // The draft's own GGUF has no notion of the *target* model's layer
        // count (unlike `config.json`'s `num_target_layers`) -- DSpark
        // families always ship an explicit `target_layer_ids` array instead
        // (see below), so `build_target_layer_ids`'s fallback path is never
        // exercised here. Kept at 0; `load_from_gguf` bails loudly if
        // `target_layer_ids` ever comes back `None` for a GGUF, rather than
        // silently calling `build_target_layer_ids(0, ..)`.
        let num_target_layers = 0usize;

        let target_layer_ids: Option<Vec<usize>> = gguf.metadata
            .get("dspark.target_layer_ids")
            .and_then(|v| v.as_u32_array())
            .map(|arr| arr.into_iter().map(|v| v as usize).collect());

        let mask_token_id: Option<u32> = gguf.metadata
            .get("dspark.mask_token_id")
            .and_then(|v| v.as_u32());

        let markov_rank: Option<usize> = gguf.metadata
            .get("dspark.markov_rank")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize);

        // `"none"` is the converter's own placeholder for "no rope scaling
        // declared in the source config.json" (see
        // `convert_dspark_safetensors_to_gguf.py`'s `rope_params.get(
        // 'rope_type', 'none')`) -- map it back to `None` here so the GGUF
        // and JSON loaders agree on Option semantics for a future DFlash
        // GGUF that has no YaRN scaling.
        let rope_scaling_type: Option<String> = gguf.metadata
            .get("dspark.rope_scaling_type")
            .and_then(|v| v.as_str())
            .filter(|s| !s.eq_ignore_ascii_case("none"))
            .map(|s| s.to_string());
        let rope_scaling_factor: Option<f32> = gguf.metadata
            .get("dspark.rope_scaling_factor")
            .and_then(|v| v.as_f32());
        let rope_scaling_original_max_position: Option<usize> = gguf.metadata
            .get("dspark.rope_scaling_original_max_position")
            .and_then(|v| v.as_u32())
            .filter(|&v| v != 0)
            .map(|v| v as usize);

        // `max_position` has no GGUF KV counterpart (the converter doesn't
        // emit `max_position_embeddings`) -- derive the YaRN-scaled
        // effective context (`original_max_position * factor`) when present,
        // else 0. This field is stored on `DFlashConfig` but not consumed
        // anywhere in the forward pass today (grep confirms), so 0 is safe
        // pending a real need.
        let max_position = match (rope_scaling_original_max_position, rope_scaling_factor) {
            (Some(orig), Some(factor)) => (orig as f64 * factor as f64).round() as usize,
            _ => 0,
        };

        Ok(Self {
            block_size,
            n_hidden_layers,
            num_target_layers,
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            intermediate_size,
            rms_eps,
            rope_theta,
            rope_dim,
            max_position,
            target_layer_ids,
            mask_token_id,
            markov_rank,
            rope_scaling_type,
            rope_scaling_factor,
            rope_scaling_original_max_position,
            conv_kernel_size: None,
            conv_group_size: None,
            selector_rank: None,
            selector_top_k: None,
            sliding_window: None,
            is_causal: None,
        })
    }

    /// Parse the DFlash2 draft's config from a GGUF's `dflash.*` KV pairs
    /// (ADR-009 §5.1/§5.2). Independent of [`Self::from_gguf`] — `dflash.*`
    /// and `dspark.*` share zero keys (ADR-009 A5), so this is a standalone
    /// reader rather than a shared/merged one: a typo in either scheme must
    /// not silently fall through to the other's default.
    ///
    /// Fails loudly (via `GgufFile::get_u32`/`get_f32`'s own `KeyNotFound`)
    /// on a missing structural field. `target_layer_ids` is `None` if
    /// `dflash.target_layers` is absent — the caller (`load_from_gguf_dflash2`,
    /// ADR-009 task 7) bails on that, since this arch has no
    /// `build_target_layer_ids` fallback (ADR-009 A11).
    ///
    /// `target_layer_ids` values are the raw GGUF `dflash.target_layers`
    /// array MINUS 1 (ADR-009 A10: reference `extract_context_feature` uses
    /// `offset=1` into HF `hidden_states`, so the GGUF's raw index needs the
    /// `-1` correction to become LAIATH's direct layer index `il`) — this is
    /// the single highest-consequence line in this function.
    #[cfg(feature = "sycl")]
    pub fn from_gguf_dflash2(gguf: &GgufFile) -> Result<Self> {
        let block_size = gguf.get_u32("dflash.block_size")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let n_hidden_layers = gguf.get_u32("dflash.block_count")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let hidden_size = gguf.get_u32("dflash.embedding_length")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let n_heads = gguf.get_u32("dflash.attention.head_count")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let n_kv_heads = gguf.get_u32("dflash.attention.head_count_kv")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let head_dim = gguf.get_u32("dflash.attention.key_length")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let intermediate_size = gguf.get_u32("dflash.feed_forward_length")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;
        let rms_eps = gguf.get_f32("dflash.attention.layer_norm_rms_epsilon")
            .map_err(|e| anyhow!("gguf: {e}"))?;
        let rope_theta = gguf.get_f32("dflash.rope.freq_base")
            .map_err(|e| anyhow!("gguf: {e}"))?;
        let rope_dim = head_dim;
        let max_position = gguf.get_u32("dflash.context_length")
            .map_err(|e| anyhow!("gguf: {e}"))? as usize;

        // No target-model depth is available here (unlike `config.json`'s
        // `num_target_layers`), same as `from_gguf`'s dspark path -- this
        // arch always ships an explicit `target_layer_ids` instead.
        let num_target_layers = 0usize;

        let raw_target_layers: Option<Vec<u32>> = gguf.metadata
            .get("dflash.target_layers")
            .and_then(|v| v.as_u32_array());
        let target_layer_ids: Option<Vec<usize>> = raw_target_layers.as_ref().map(|raw| {
            let raw_us: Vec<usize> = raw.iter().map(|&v| v as usize).collect();
            let tap_raw = laiath_diag::diag_env!("LAIATH_DFLASH2_TAP_RAW").map(|v| v == "1").unwrap_or(false);
            let corrected = dflash2_tap_ids(&raw_us, tap_raw);
            eprintln!(
                "[dflash2] target_layer_ids: raw_gguf={:?} corrected(il)={:?}",
                raw, corrected,
            );
            corrected
        });

        let mask_token_id: Option<u32> = gguf.metadata
            .get("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_u32());

        let conv_kernel_size: Option<usize> = gguf.metadata
            .get("dflash.conv_kernel_size")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize);
        let conv_group_size: Option<usize> = gguf.metadata
            .get("dflash.conv_group_size")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize);
        let selector_rank: Option<usize> = gguf.metadata
            .get("dflash.selector_rank")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize);
        let selector_top_k: Option<usize> = gguf.metadata
            .get("dflash.selector_top_k")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize);
        let sliding_window: Option<usize> = gguf.metadata
            .get("dflash.attention.sliding_window")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize);

        // Hard assertion (ADR-009 §5.2): a causal-true config silently
        // corrupts DFlash2's non-causal forward, so this arch requires the
        // key present AND false -- unlike the other new Option fields above,
        // absence is itself a bail, not a tolerated `None`.
        let is_causal_raw = gguf.metadata.get("dflash.attention.causal")
            .and_then(|v| match v {
                GgufValue::Bool(b) => Some(*b),
                GgufValue::U8(b) => Some(*b != 0),
                GgufValue::I8(b) => Some(*b != 0),
                _ => None,
            });
        let is_causal = match is_causal_raw {
            None => bail!("gguf: key not found: dflash.attention.causal"),
            Some(flag) => Some(flag),
        };

        Ok(Self {
            block_size,
            n_hidden_layers,
            num_target_layers,
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            intermediate_size,
            rms_eps,
            rope_theta,
            rope_dim,
            max_position,
            target_layer_ids,
            mask_token_id,
            markov_rank: None,
            rope_scaling_type: None,
            rope_scaling_factor: None,
            rope_scaling_original_max_position: None,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            sliding_window,
            is_causal,
        })
    }

    /// Config of the Inkling-2 BF16 DSpark draft (`general.architecture = "dflash"`, tensor
    /// `dspark_fuse`, `dflash.attention.causal = false`). Every value is read from the
    /// `dflash.*` keys. Unlike [`Self::from_gguf_dflash2`], `dflash.target_layers` is used as
    /// stored (`[5,23,41,48]`): the DFlash2 `-1` correction does not apply to this draft.
    #[cfg(feature = "sycl")]
    pub fn from_gguf_dspark_inkling(gguf: &GgufFile) -> Result<Self> {
        let u = |k: &str| -> Result<usize> {
            Ok(gguf.get_u32(k).map_err(|e| anyhow!("gguf: {e}"))? as usize)
        };
        let head_dim = u("dflash.attention.key_length")?;
        let target_layers: Vec<usize> = gguf.metadata.get("dflash.target_layers")
            .and_then(|v| v.as_u32_array())
            .ok_or_else(|| anyhow!("gguf: key not found: dflash.target_layers"))?
            .into_iter().map(|v| v as usize).collect();
        let mask_token_id = gguf.metadata.get("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_u32())
            .ok_or_else(|| anyhow!("gguf: key not found: tokenizer.ggml.mask_token_id"))?;
        let markov_rank = u("dflash.dspark.markov_rank")?;
        let is_causal = match gguf.metadata.get("dflash.attention.causal") {
            Some(GgufValue::Bool(b)) => *b,
            Some(GgufValue::U8(b)) => *b != 0,
            Some(GgufValue::I8(b)) => *b != 0,
            _ => bail!("gguf: key not found: dflash.attention.causal"),
        };
        if is_causal {
            bail!("dspark-inkling draft requires dflash.attention.causal=false");
        }
        Ok(Self {
            block_size: u("dflash.block_size")?,
            n_hidden_layers: u("dflash.block_count")?,
            num_target_layers: 0,
            hidden_size: u("dflash.embedding_length")?,
            n_heads: u("dflash.attention.head_count")?,
            n_kv_heads: u("dflash.attention.head_count_kv")?,
            head_dim,
            intermediate_size: u("dflash.feed_forward_length")?,
            rms_eps: gguf.get_f32("dflash.attention.layer_norm_rms_epsilon")
                .map_err(|e| anyhow!("gguf: {e}"))?,
            rope_theta: gguf.get_f32("dflash.rope.freq_base").map_err(|e| anyhow!("gguf: {e}"))?,
            rope_dim: u("dflash.rope.dimension_count").unwrap_or(head_dim),
            max_position: u("dflash.context_length")?,
            target_layer_ids: Some(target_layers),
            mask_token_id: Some(mask_token_id),
            markov_rank: Some(markov_rank),
            rope_scaling_type: None,
            rope_scaling_factor: None,
            rope_scaling_original_max_position: None,
            conv_kernel_size: None,
            conv_group_size: None,
            selector_rank: None,
            selector_top_k: None,
            sliding_window: Some(u("dflash.attention.sliding_window")?),
            is_causal: Some(is_causal),
        })
    }

    // Wired into `DFlashWeights::load()`'s dispatch on
    // `general.architecture == "dflash"` (vs `"dspark"` for `from_gguf`) —
    // see `DFlashWeights::load_gguf_dispatch` (ADR-009 task 7).
}

/// Resolve the draft's rotated-dim count (plan.md §5.2). `rotated =
/// explicit_rope_dim or head_dim`; refuses a malformed value rather than
/// over-rotating or truncating silently.
pub fn resolve_rope_dim(head_dim: usize, explicit_rope_dim: Option<usize>) -> Result<usize> {
    let rotated = explicit_rope_dim.unwrap_or(head_dim);
    if rotated == 0 || rotated % 2 != 0 {
        return Err(anyhow!(
            "dspark rope_dim={rotated} (head_dim={head_dim}) must be a positive even number"
        ));
    }
    if rotated > head_dim {
        return Err(anyhow!("dspark rope_dim={rotated} exceeds head_dim={head_dim}"));
    }
    Ok(rotated)
}

/// Number of tap ids that land on a full-attention layer of a
/// `full_attention_interval`-interleaved hybrid (FA where
/// `(il+1) % interval == 0`, `il < n_layers`).
pub fn dspark_tap_layers_are_fa(n_layers: usize, full_attention_interval: usize, ids: &[usize]) -> usize {
    ids.iter()
        .filter(|&&il| il < n_layers && full_attention_interval > 0 && (il + 1) % full_attention_interval == 0)
        .count()
}

/// Init-line facts read from the draft GGUF header: the explicit
/// `dspark.rope_dim` KV (if any) and the draft's tensor bytes in MiB.
#[cfg(feature = "sycl")]
pub fn dspark_gguf_init_facts(path: &Path) -> Option<(Option<usize>, f64)> {
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        return None;
    }
    let gguf = GgufFile::open(path).ok()?;
    let explicit = gguf.metadata.get("dspark.rope_dim").and_then(|v| v.as_u32()).map(|v| v as usize);
    let bytes: usize = gguf.tensors.iter()
        .filter(|t| t.name.starts_with("dspark."))
        .map(tensor_byte_size)
        .sum();
    Some((explicit, bytes as f64 / (1024.0 * 1024.0)))
}

// ---------------------------------------------------------------------------
// target_layer_ids
// ---------------------------------------------------------------------------

/// `modeling_dflash.py::build_target_layer_ids`.
///
/// For `(36, 5)` yields `[1, 9, 17, 25, 33]`. For `(40, 5)` yields
/// `[1, 10, 19, 28, 37]`. For `num_draft_layers == 1` yields a single
/// element at the midpoint.
///
/// Matches the Python `int(round(...))` which uses banker's rounding (round
/// half to even). In practice on the integer grids we use (36 or 40 target
/// layers) ties do not occur, so `round(x + 0.5) as i64` or `i32` would
/// also work — but we implement banker's rounding faithfully to avoid
/// silent drift if the formula is exercised with new shapes.
pub fn build_target_layer_ids(num_target_layers: usize, num_draft_layers: usize) -> Vec<usize> {
    assert!(num_draft_layers >= 1, "num_draft_layers must be >= 1");
    if num_draft_layers == 1 {
        return vec![num_target_layers / 2];
    }
    let start: f64 = 1.0;
    let end: f64 = (num_target_layers as f64) - 3.0;
    let span = end - start;
    let denom = (num_draft_layers - 1) as f64;
    (0..num_draft_layers)
        .map(|i| {
            let x = start + (i as f64) * span / denom;
            round_half_to_even(x) as usize
        })
        .collect()
}

/// Banker's rounding (IEEE-754 round-half-to-even) — matches Python's
/// built-in `round()` semantics used by `build_target_layer_ids`.
fn round_half_to_even(x: f64) -> i64 {
    let floor = x.floor();
    let diff = x - floor;
    if diff < 0.5 {
        floor as i64
    } else if diff > 0.5 {
        (floor as i64) + 1
    } else {
        // Tie: round to even.
        let f = floor as i64;
        if f % 2 == 0 { f } else { f + 1 }
    }
}

// ---------------------------------------------------------------------------
// Weights (GPU-resident)
// ---------------------------------------------------------------------------

/// Per-tensor storage for every draft projection ADR-011 migrates: Phase A's
/// five fixed-M tensors (q_proj, o_proj, gate_proj, up_proj, down_proj) plus
/// Phase B's three unbounded-M ones (k_proj, v_proj, fc). Either BF16-resident
/// (DFlash1/DSpark always) or Q4_K/Q6_K SOA-resident (DFlash2 only), dispatched
/// by `drafts/dflash.rs::run_proj_quant` — `quant_matvec_bf16in_kq_m`
/// (`model/utils.rs:510`) at m<=64, the oneDNN large-M dense-GEMM arm
/// (`laiath_onednn_prefill_dense_q4_k`/`_q6_k`) above that — instead of the
/// generic BF16 oneDNN GEMM path. `_arena` keeps the SOA planes' backing
/// `DeviceArena` alive for as long as `soa`'s `DeviceView`s are read.
#[cfg(feature = "sycl")]
pub enum DFlashProjWeight {
    Bf16(DeviceBuffer<u16>),
    Quant {
        dtype: u32,
        nrows: usize,
        ncols: usize,
        soa: Option<super::weights::KQuantSoa>,
        _arena: DeviceArena,
    },
}

#[cfg(feature = "sycl")]
impl DFlashProjWeight {
    /// Element count implied by this weight's shape (`nrows*ncols`) --
    /// mirrors `DeviceBuffer::len()`'s pre-ADR-011 contract so callers (e.g.
    /// shape-sanity tests) don't need to match on the variant themselves.
    pub fn elem_count(&self) -> usize {
        match self {
            DFlashProjWeight::Bf16(buf) => buf.len(),
            DFlashProjWeight::Quant { nrows, ncols, .. } => nrows * ncols,
        }
    }

    /// `true` iff this is the Q4_K/Q6_K SOA-resident (ADR-011 Phase A) case.
    pub fn is_soa_resident(&self) -> bool {
        matches!(self, DFlashProjWeight::Quant { .. })
    }

    /// The backing BF16 device buffer for the BF16-resident case, `None` for
    /// SOA-resident. Lets shape/readback tests reach the raw bf16 bits without
    /// matching on the variant.
    pub fn as_bf16(&self) -> Option<&DeviceBuffer<u16>> {
        match self {
            DFlashProjWeight::Bf16(buf) => Some(buf),
            DFlashProjWeight::Quant { .. } => None,
        }
    }

    /// GGML dtype tag (12=Q4_K, 14=Q6_K) for the SOA-resident case, `None`
    /// for BF16-resident.
    pub fn quant_dtype(&self) -> Option<u32> {
        match self {
            DFlashProjWeight::Quant { dtype, .. } => Some(*dtype),
            DFlashProjWeight::Bf16(_) => None,
        }
    }
}

/// Per-draft-layer projections + norms. Shape layout matches the target
/// model (Qwen3 HF convention: `out_features x in_features`).
#[cfg(feature = "sycl")]
pub struct DFlashLayerWeights {
    pub input_norm: DeviceBuffer<f32>,      // [hidden]
    pub post_attn_norm: DeviceBuffer<f32>,  // [hidden]

    pub q_norm: DeviceBuffer<f32>,          // [head_dim]
    pub k_norm: DeviceBuffer<f32>,          // [head_dim]

    pub q_proj: DFlashProjWeight,           // [n_heads    * head_dim, hidden]
    pub k_proj: DFlashProjWeight,           // [n_kv_heads * head_dim, hidden]
    pub v_proj: DFlashProjWeight,           // [n_kv_heads * head_dim, hidden]
    pub o_proj: DFlashProjWeight,           // [hidden, n_heads * head_dim]

    pub gate_proj: DFlashProjWeight,        // [intermediate, hidden]
    pub up_proj:   DFlashProjWeight,        // [intermediate, hidden]
    pub down_proj: DFlashProjWeight,        // [hidden, intermediate]

    // ---- DFlash2 GroupedDynamicCausalConv tensors (ADR-009 §4.4/§5.4).
    // `None` for DFlash1/DSpark layers -- `dflash_forward` gates the conv
    // on `attn_conv_base.is_some()`. ----
    /// F32 `[2, 2, hidden]`: `[phase, offset, channel]` (ADR-009 A16).
    pub attn_conv_base: Option<DeviceBuffer<f32>>,
    /// BF16 `[2*conv_kernel_size*(hidden/conv_group_size), hidden]`.
    pub attn_conv_proj: Option<DeviceBuffer<u16>>,
    /// F32 `[2, 2, hidden]`.
    pub ffn_conv_base: Option<DeviceBuffer<f32>>,
    /// BF16 `[2*conv_kernel_size*(hidden/conv_group_size), hidden]`.
    pub ffn_conv_proj: Option<DeviceBuffer<u16>>,
}

/// Tensors only the Inkling-2 BF16 DSpark draft carries (all 54 tensors are loaded; the
/// forward that consumes them is a later WP). `DFlashWeights::inkling` is `None` for every other draft.
#[cfg(feature = "sycl")]
pub struct DSparkInklingExtras {
    /// F32 `[4,4]` fuse matrix over the 4 tapped target layers.
    pub dspark_fuse: DeviceBuffer<f32>,
    /// BF16, GGUF dims `[256, 2304]`.
    pub hidden_out_w: DeviceBuffer<u16>,
    /// F32 `[2304]`.
    pub hidden_out_b: DeviceBuffer<f32>,
    /// BF16, GGUF dims `[5120, 768]`.
    pub joint_proj_w: DeviceBuffer<u16>,
    /// F32 `[768]`.
    pub joint_proj_b: DeviceBuffer<f32>,
    /// F32 `[2304]` mask-token embedding.
    pub mask_embd: DeviceBuffer<f32>,
    /// Draft layers using sliding-window attention (from `dflash.attention.sliding_window_pattern`).
    pub swa_layers: Vec<usize>,
    pub window: usize,
    /// Per draft block: F32 `[hidden]`.
    pub dflare_norm: Vec<DeviceBuffer<f32>>,
    /// Per draft block: F32 `[head_dim]`.
    pub k_ctx_norm: Vec<DeviceBuffer<f32>>,
    /// Per draft block: BF16 `[n_kv_heads*head_dim, hidden]` context K / V projections.
    pub attn_k_ctx: Vec<DeviceBuffer<u16>>,
    pub attn_v_ctx: Vec<DeviceBuffer<u16>>,
}

/// Full GPU-resident DFlash draft model. `fc` projects the concatenated
/// target hidden states (`n_extract * hidden` wide) down to `hidden`.
#[cfg(feature = "sycl")]
pub struct DFlashWeights {
    pub config: DFlashConfig,

    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub hidden_size: usize,
    pub head_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub intermediate_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,

    pub fc: DFlashProjWeight,               // [hidden, n_extract * hidden]
    pub hidden_norm: DeviceBuffer<f32>,     // F32  [hidden]
    pub norm: DeviceBuffer<f32>,            // F32  [hidden] (post-layer norm)

    pub layers: Vec<DFlashLayerWeights>,

    // ---- DSpark phase-2 heads (ADR-008 §5.8) ----
    //
    // `None` for a non-DSpark DFlash checkpoint (the Qwen3-8B / 35B-A3B
    // draft pairs) — this MUST stay non-fatal, matching the pre-existing
    // "phase-2 heads, ignored" tolerance both loaders had for these exact
    // tensor names before this change. `dspark.rs`'s round loop gates its
    // sequential markov-chain path on `markov_w1.is_some()` and falls back
    // to the original single-batched-argmax path otherwise.
    /// BF16 `[vocab, markov_rank]`, row-major (row `id` = embedding for
    /// token `id` — an `nn.Embedding(vocab, markov_rank)` table, so a
    /// step's bias input is plain pointer arithmetic, no gather kernel).
    pub markov_w1: Option<DeviceBuffer<u16>>,
    /// BF16 `[vocab, markov_rank]` (`nn.Linear(markov_rank, vocab,
    /// bias=False).weight`'s native `[out_features, in_features]` shape —
    /// same convention `laiath_esimd_matvec_bf16` expects for `nrows=vocab,
    /// ncols=markov_rank`).
    pub markov_w2: Option<DeviceBuffer<u16>>,
    /// f32 `[vocab]` per-row `||W2_v||_2` (bound_kind 0) for the pruned
    /// markov argmax kernel; computed once at load from `markov_w2`.
    pub markov_w2_bound: Option<DeviceBuffer<f32>>,
    /// Markov embedding rank. `0` iff `markov_w1`/`markov_w2` are `None`.
    /// Asserted against the loaded tensors' own shapes at load time (see
    /// `assert_markov_rank`) rather than trusting `DFlashConfig::markov_rank`
    /// alone.
    pub markov_rank: usize,
    /// BF16 `[1, hidden + markov_rank]` — confidence head's single output
    /// row's weight, laid out as [hidden-half][rank-half] so the two dot
    /// products (`draft_hidden[k]` and `markov_w1[prev_id]`) are each a
    /// plain `laiath_esimd_matvec_bf16(nrows=1, ncols=...)` call against a
    /// pointer offset into this one buffer.
    pub confidence_proj: Option<DeviceBuffer<u16>>,
    /// Confidence head's scalar bias, read to HOST at load time (not kept
    /// device-resident — it is added into a host-side f32 scalar sum
    /// alongside the two on-device dot products' D2H'd results, see
    /// `dspark.rs`'s round loop). `0.0` iff `confidence_proj` is `None`.
    pub confidence_bias: f32,

    // ---- DFlash2 CandidateSelector tensors (ADR-009 §4.5/§5.4). `None`
    // for DFlash1/DSpark checkpoints -- `spec_decode/dflash2.rs` gates the
    // selector path on `selector_hidden_proj.is_some()`. ----
    /// BF16 `[selector_rank, hidden]` (`hidden_projection` in the reference).
    pub selector_hidden_proj: Option<DeviceBuffer<u16>>,
    /// HOST f32 `[vocab, selector_rank]`, dequantized from Q4_K at load time
    /// (ADR-009 §4.5: the selector's 7-step loop runs on host, so its two
    /// codebooks live on host RAM rather than VRAM).
    pub selector_pred_cb: Option<Vec<f32>>,
    /// HOST f32 `[vocab, selector_rank]`.
    pub selector_succ_cb: Option<Vec<f32>>,

    /// `Some` only for the Inkling-2 BF16 DSpark draft ([`DSparkInklingExtras`]).
    pub inkling: Option<DSparkInklingExtras>,
}

#[cfg(feature = "sycl")]
impl DFlashWeights {
    /// Host-RAM bytes the draft holds outside the device tracker: the two selector codebook `Vec<f32>`s
    /// (`load_q4k_codebook_host_f32`). Read from the vectors, never a constant.
    pub fn host_bytes(&self) -> u64 {
        let n = |v: &Option<Vec<f32>>| v.as_ref().map_or(0u64, |c| c.len() as u64 * 4);
        n(&self.selector_pred_cb) + n(&self.selector_succ_cb)
    }

    /// Load the DFlash draft from its single-shard safetensors directory.
    ///
    /// Expected layout:
    /// ```text
    /// model_dir/
    ///   config.json
    ///   model.safetensors
    /// ```
    ///
    /// `target_vocab_size` is the caller-supplied vocab size of the paired
    /// target model (e.g. 151936 for Qwen3-8B). It becomes the draft's
    /// `mask_token_id` — the reserved embedding row we inject for mask
    /// positions. Extending the target embedding table is done elsewhere
    /// (Phase 4 / speculative decode driver), not here.
    pub fn load_from_safetensors(
        model_dir: impl AsRef<Path>,
        target_vocab_size: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        // DFlash's original convention is `config.json` + `model.safetensors`
        // in a self-contained model_dir. DSpark's on-disk layout instead
        // sits next to the target GGUF as `dspark_config.json` +
        // `dspark.safetensors`. Accept either, preferring the original names.
        let config_path = {
            let p = model_dir.join("config.json");
            if p.exists() { p } else { model_dir.join("dspark_config.json") }
        };
        let config = DFlashConfig::from_hf_config_json(&config_path)?;
        eprintln!(
            "[dflash] config: {} draft layers, target_layers={}, hidden={}, \
             heads={}/{}, head_dim={}, intermediate={}, block_size={}",
            config.n_hidden_layers, config.num_target_layers, config.hidden_size,
            config.n_heads, config.n_kv_heads, config.head_dim,
            config.intermediate_size, config.block_size,
        );

        let target_layer_ids = match &config.target_layer_ids {
            Some(ids) => {
                eprintln!("[dflash] using config-declared target_layer_ids: {:?}", ids);
                ids.clone()
            }
            None => {
                let ids = build_target_layer_ids(
                    config.num_target_layers, config.n_hidden_layers,
                );
                eprintln!(
                    "[dflash] config has no dflash_config.target_layer_ids; \
                     falling back to build_target_layer_ids -> {:?}", ids,
                );
                ids
            }
        };

        // DFlash ships as a single-shard safetensors file (no index.json).
        // Original convention: `model.safetensors` in a self-contained
        // model_dir. DSpark's on-disk layout instead names it
        // `dspark.safetensors` next to the target GGUF. Accept either.
        let shard_path = {
            let p = model_dir.join("model.safetensors");
            if p.exists() { p } else { model_dir.join("dspark.safetensors") }
        };
        if !shard_path.exists() {
            bail!(
                "neither {:?} nor {:?} exists — DFlash draft must ship as a \
                 single-shard safetensors file",
                model_dir.join("model.safetensors"),
                model_dir.join("dspark.safetensors"),
            );
        }
        let mut idx = SafetensorsIndex::load_single(&shard_path)?;
        eprintln!(
            "[dflash] safetensors: {} tensors, {:.2} GB declared",
            idx.tensor_names().count(),
            idx.total_tensor_bytes() as f64 / 1e9,
        );

        let t0 = Instant::now();

        // ---------- Global tensors ----------
        let fc = DFlashProjWeight::Bf16(load_bf16_gpu(&mut idx, "fc.weight", gpu)?);
        // Shape sanity: fc is [hidden, n_extract * hidden] as stored.
        let n_extract = target_layer_ids.len();
        let expected_fc_elems = config.hidden_size * n_extract * config.hidden_size;
        if fc.elem_count() != expected_fc_elems {
            bail!(
                "fc.weight has {} elements, expected {hidden}*{n}*{hidden}={expected_fc_elems}",
                fc.elem_count(),
                hidden = config.hidden_size,
                n = n_extract,
            );
        }
        let hidden_norm = load_bf16_as_f32_gpu(&mut idx, "hidden_norm.weight", gpu)?;
        let norm = load_bf16_as_f32_gpu(&mut idx, "norm.weight", gpu)?;

        // ---------- Per-layer ----------
        let mut layers = Vec::with_capacity(config.n_hidden_layers);
        for il in 0..config.n_hidden_layers {
            let layer = load_layer(&mut idx, il, gpu)?;
            layers.push(layer);
            eprintln!("[dflash] loaded layer {il}/{}", config.n_hidden_layers - 1);
        }

        // ---------- DSpark phase-2 heads (markov + confidence) ----------
        let (markov_w1, markov_w2, markov_rank, confidence_proj, confidence_bias) =
            load_dspark_heads_safetensors(&mut idx, target_vocab_size, config.markov_rank, gpu)?;
        let markov_w2_bound = build_markov_w2_bound_gpu(markov_w2.as_ref(), target_vocab_size, markov_rank, gpu)?;

        let elapsed = t0.elapsed();
        let total_gb = idx.total_tensor_bytes() as f64 / 1e9;
        eprintln!(
            "[dflash] load complete in {:.1}s  ({:.2} GB, {:.1} GB/s effective)",
            elapsed.as_secs_f64(),
            total_gb,
            total_gb / elapsed.as_secs_f64().max(1e-6),
        );

        // Phase 1 (this loader) loads fc/hidden_norm/norm/layers.*, and (see
        // above) the markov/confidence heads when present. Any tensor still
        // unaccounted for is a genuinely unrecognized name — tolerate it
        // (don't error), just log it.
        let unrecognized: Vec<&str> = idx.tensor_names()
            .filter(|n| {
                !n.starts_with("layers.")
                    && *n != "fc.weight"
                    && *n != "hidden_norm.weight"
                    && *n != "norm.weight"
                    && *n != "markov_head.markov_w1.weight"
                    && *n != "markov_head.markov_w2.weight"
                    && *n != "confidence_head.proj.weight"
                    && *n != "confidence_head.proj.bias"
            })
            .collect();
        if !unrecognized.is_empty() {
            eprintln!(
                "[dflash] {} tensor(s) present but not loaded (unrecognized name): {:?}",
                unrecognized.len(), unrecognized,
            );
        }

        Ok(Self {
            block_size: config.block_size,
            mask_token_id: config.mask_token_id.unwrap_or(target_vocab_size as u32),
            target_layer_ids,
            hidden_size: config.hidden_size,
            head_dim: config.head_dim,
            n_heads: config.n_heads,
            n_kv_heads: config.n_kv_heads,
            intermediate_size: config.intermediate_size,
            rms_eps: config.rms_eps,
            rope_theta: config.rope_theta,
            fc,
            hidden_norm,
            norm,
            layers,
            markov_w1,
            markov_w2,
            markov_w2_bound,
            markov_rank,
            confidence_proj,
            confidence_bias,
            selector_hidden_proj: None,
            selector_pred_cb: None,
            selector_succ_cb: None,
            inkling: None,
            config,
        })
    }

    /// Load the DFlash draft from a single self-describing GGUF file (the
    /// preferred format — see [`Self::load`]). Produces the exact same
    /// result as [`Self::load_from_safetensors`], sourcing bytes from the
    /// GGUF's `dspark.*` tensors instead of a safetensors shard + JSON
    /// config. See `skills/pipeline/scripts/convert_dspark_safetensors_to_gguf.py`
    /// for the tensor-naming / KV-naming scheme this reads.
    pub fn load_from_gguf(
        gguf_path: impl AsRef<Path>,
        target_vocab_size: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let gguf_path = gguf_path.as_ref();
        let gguf = GgufFile::open(gguf_path)
            .map_err(|e| anyhow!("opening DFlash GGUF {gguf_path:?}: {e}"))?;

        if let Ok(arch) = gguf.get_str("general.architecture") {
            if arch != "dspark" {
                eprintln!(
                    "[dflash] warning: gguf general.architecture={arch:?}, expected \"dspark\""
                );
            }
        }

        let config = DFlashConfig::from_gguf(&gguf)?;
        eprintln!(
            "[dflash] gguf config: {} draft layers, hidden={}, heads={}/{}, \
             head_dim={}, intermediate={}, block_size={}",
            config.n_hidden_layers, config.hidden_size,
            config.n_heads, config.n_kv_heads, config.head_dim,
            config.intermediate_size, config.block_size,
        );

        // Unlike the safetensors/JSON path, a GGUF with no declared
        // `target_layer_ids` has no `num_target_layers` to fall back to
        // `build_target_layer_ids` with — fail loudly instead of silently
        // computing taps from a bogus depth of 0.
        let target_layer_ids = match &config.target_layer_ids {
            Some(ids) => {
                eprintln!("[dflash] using gguf-declared target_layer_ids: {:?}", ids);
                ids.clone()
            }
            None => bail!(
                "GGUF {gguf_path:?} has no dspark.target_layer_ids KV; this loader has no \
                 target-model depth to derive a build_target_layer_ids() fallback from"
            ),
        };

        let mut file = File::open(gguf_path)
            .with_context(|| format!("opening {gguf_path:?} for tensor reads"))?;

        let t0 = Instant::now();

        // ---------- Global tensors ----------
        let fc = DFlashProjWeight::Bf16(load_bf16_gguf(&gguf, &mut file, "dspark.fc.weight", gpu)?);
        let n_extract = target_layer_ids.len();
        let expected_fc_elems = config.hidden_size * n_extract * config.hidden_size;
        if fc.elem_count() != expected_fc_elems {
            bail!(
                "dspark.fc.weight has {} elements, expected {hidden}*{n}*{hidden}={expected_fc_elems}",
                fc.elem_count(),
                hidden = config.hidden_size,
                n = n_extract,
            );
        }
        let hidden_norm = load_bf16_as_f32_gguf(&gguf, &mut file, "dspark.hidden_norm.weight", gpu)?;
        let norm = load_bf16_as_f32_gguf(&gguf, &mut file, "dspark.norm.weight", gpu)?;

        // ---------- Per-layer ----------
        let mut layers = Vec::with_capacity(config.n_hidden_layers);
        let q8 = std::env::var("LAIATH_DSPARK_DRAFT_Q8").map(|v| v != "0").unwrap_or(true);
        if q8 {
            let qd = config.n_heads * config.head_dim;
            let elems = 2 * qd * config.hidden_size + 2 * config.intermediate_size * config.hidden_size;
            let saved_mb = elems * config.n_hidden_layers * 2 * 30 / 64 / (1 << 20);
            eprintln!("[dflash] draft q8_0 projections: q,o,gate,up ({saved_mb} MB saved)");
        }
        for il in 0..config.n_hidden_layers {
            let layer = load_layer_gguf(&gguf, &mut file, il, gpu, &config, q8)?;
            layers.push(layer);
            eprintln!("[dflash] loaded gguf layer {il}/{}", config.n_hidden_layers - 1);
        }

        // ---------- DSpark phase-2 heads (markov + confidence) ----------
        let (markov_w1, markov_w2, markov_rank, confidence_proj, confidence_bias) =
            load_dspark_heads_gguf(&gguf, &mut file, target_vocab_size, config.markov_rank, gpu)?;
        let markov_w2_bound = build_markov_w2_bound_gpu(markov_w2.as_ref(), target_vocab_size, markov_rank, gpu)?;

        let elapsed = t0.elapsed();
        let total_bytes: usize = gguf.tensors.iter()
            .filter(|t| t.name.starts_with("dspark."))
            .map(tensor_byte_size)
            .sum();
        let total_gb = total_bytes as f64 / 1e9;
        eprintln!(
            "[dflash] gguf load complete in {:.1}s  ({:.2} GB, {:.1} GB/s effective)",
            elapsed.as_secs_f64(),
            total_gb,
            total_gb / elapsed.as_secs_f64().max(1e-6),
        );

        // Phase 1 (this loader) loads fc/hidden_norm/norm/blk.*, and (see
        // above) the markov/confidence heads when present. Anything still
        // unaccounted for is a genuinely unrecognized name — tolerate it
        // (don't error), just log it.
        let mut recognized: Vec<String> = vec![
            "dspark.fc.weight".to_string(),
            "dspark.hidden_norm.weight".to_string(),
            "dspark.norm.weight".to_string(),
            "dspark.markov_head.w1.weight".to_string(),
            "dspark.markov_head.w2.weight".to_string(),
            "dspark.confidence_head.proj.weight".to_string(),
            "dspark.confidence_head.proj.bias".to_string(),
        ];
        for il in 0..config.n_hidden_layers {
            for suffix in [
                "attn_norm.weight", "ffn_norm.weight",
                "attn_q_norm.weight", "attn_k_norm.weight",
                "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
            ] {
                recognized.push(format!("dspark.blk.{il}.{suffix}"));
            }
        }
        let unrecognized: Vec<&str> = gguf.tensors.iter()
            .map(|t| t.name.as_str())
            .filter(|n| !recognized.iter().any(|r| r == n))
            .collect();
        if !unrecognized.is_empty() {
            eprintln!(
                "[dflash] {} gguf tensor(s) present but not loaded (unrecognized name): {:?}",
                unrecognized.len(), unrecognized,
            );
        }

        Ok(Self {
            block_size: config.block_size,
            mask_token_id: config.mask_token_id.unwrap_or(target_vocab_size as u32),
            target_layer_ids,
            hidden_size: config.hidden_size,
            head_dim: config.head_dim,
            n_heads: config.n_heads,
            n_kv_heads: config.n_kv_heads,
            intermediate_size: config.intermediate_size,
            rms_eps: config.rms_eps,
            rope_theta: config.rope_theta,
            fc,
            hidden_norm,
            norm,
            layers,
            markov_w1,
            markov_w2,
            markov_w2_bound,
            markov_rank,
            confidence_proj,
            confidence_bias,
            selector_hidden_proj: None,
            selector_pred_cb: None,
            selector_succ_cb: None,
            inkling: None,
            config,
        })
    }

    /// Load the DFlash2 draft from a single self-describing GGUF file whose
    /// `general.architecture == "dflash"` (ADR-009 §5.1/§5.3/§5.4). Unlike
    /// [`Self::load_from_gguf`] (dspark: BF16, passthrough `dims`), every
    /// projection here is Q4_K or Q6_K (ADR-009 A4) and `dims` is
    /// GGML-reversed (A8) — this function is a standalone parallel
    /// implementation, not a variant of `load_from_gguf`, per ADR-009 §5.1's
    /// "fork on architecture, never merge" decision.
    ///
    /// Every quantized tensor is dequantized to BF16 at load time (ADR-009
    /// §5.3 Option D1): Q4_K tensors via `split_q4k_to_soa` +
    /// `laiath_dequant_q4k_to_bf16_grouped` (task 5/A21, called with
    /// `n_experts=1`), Q6_K tensors (the 4 `blk.{2,4}.attn_v`/`ffn_down`
    /// tensors, A4) via `split_q6k_to_soa` + task 6's
    /// `laiath_dequant_q6k_to_bf16`. The two selector codebooks are the one
    /// exception — dequantized to HOST f32 instead (ADR-009 §4.5), since the
    /// selector's 7-step loop runs on host and VRAM, not host RAM, is the
    /// constrained resource.
    ///
    /// `dims` for this GGUF are GGML-reversed relative to `load_from_gguf`'s
    /// dspark tensors (ADR-009 A8): for a row-major flat byte buffer this is
    /// purely a shape-bookkeeping distinction (GGML's `ne[0]`-fastest
    /// convention stores the exact same bytes as a row-major array of the
    /// reversed shape), so every `nrows`/`ncols` pair below is derived as
    /// `(HF_shape[0], HF_shape[1]) = (dims[1], dims[0])` and passed straight
    /// through to the existing SOA-split + dequant helpers unchanged.
    pub fn load_from_gguf_dflash2(
        gguf_path: impl AsRef<Path>,
        target_vocab_size: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let gguf_path = gguf_path.as_ref();
        let gguf = GgufFile::open(gguf_path)
            .map_err(|e| anyhow!("opening DFlash2 GGUF {gguf_path:?}: {e}"))?;

        if let Ok(arch) = gguf.get_str("general.architecture") {
            if arch != "dflash" {
                eprintln!(
                    "[dflash2] warning: gguf general.architecture={arch:?}, expected \"dflash\""
                );
            }
        }

        let config = DFlashConfig::from_gguf_dflash2(&gguf)?;
        eprintln!(
            "[dflash2] gguf config: {} draft layers, hidden={}, heads={}/{}, head_dim={}, \
             intermediate={}, block_size={}, conv_kernel_size={:?}, conv_group_size={:?}, \
             selector_rank={:?}, selector_top_k={:?}, sliding_window={:?}",
            config.n_hidden_layers, config.hidden_size, config.n_heads, config.n_kv_heads,
            config.head_dim, config.intermediate_size, config.block_size,
            config.conv_kernel_size, config.conv_group_size, config.selector_rank,
            config.selector_top_k, config.sliding_window,
        );

        // Unlike the safetensors/JSON path, and same as `load_from_gguf`'s
        // dspark path, this arch has no `build_target_layer_ids` fallback
        // (ADR-009 A11) -- fail loudly rather than deriving taps from a
        // bogus depth of 0.
        let target_layer_ids = match &config.target_layer_ids {
            Some(ids) => {
                eprintln!("[dflash2] using gguf-declared target_layer_ids: {:?}", ids);
                ids.clone()
            }
            None => bail!(
                "GGUF {gguf_path:?} has no dflash.target_layers KV; DFlash2 has no \
                 build_target_layer_ids() fallback (ADR-009 A11)"
            ),
        };

        // ADR-009 §4.7: a silent `unwrap_or(target_vocab_size)` fallback (as
        // `load_from_gguf`'s dspark path uses) would embed a garbage
        // embedding row for a DFlash2 checkpoint and quietly halve the
        // accept length -- fail loudly instead.
        let mask_token_id = config.mask_token_id.ok_or_else(|| anyhow!(
            "GGUF {gguf_path:?} has no tokenizer.ggml.mask_token_id KV -- refusing to \
             silently fall back to target_vocab_size ({target_vocab_size}), which would \
             embed a garbage row and quietly halve the accept length (ADR-009 §4.7)"
        ))?;

        let conv_kernel_size = config.conv_kernel_size
            .ok_or_else(|| anyhow!("gguf {gguf_path:?}: dflash2 config missing conv_kernel_size"))?;
        let conv_group_size = config.conv_group_size
            .ok_or_else(|| anyhow!("gguf {gguf_path:?}: dflash2 config missing conv_group_size"))?;
        let selector_rank = config.selector_rank
            .ok_or_else(|| anyhow!("gguf {gguf_path:?}: dflash2 config missing selector_rank"))?;

        let mut file = File::open(gguf_path)
            .with_context(|| format!("opening {gguf_path:?} for tensor reads"))?;

        let t0 = Instant::now();

        // ---------- Global tensors ----------
        // `fc.weight`: GGUF dims=[hidden*n_extract, hidden] -> HF (out, in) =
        // (hidden, hidden*n_extract) (ADR-009 A8/§5.4) -- same logical shape
        // dspark's own `fc` has, just sourced from reversed `dims`.
        // ADR-011 Phase B: kept Q4_K SOA-resident rather than dequantized to
        // BF16 at load. At [5120, 25600] this is the draft's single largest
        // tensor -- 262 MB BF16-resident vs ~74 MB as Q4_K SOA planes.
        let n_extract = target_layer_ids.len();
        let mut counts = Dflash2KindCounts::default();
        let fc = load_proj_gguf_dflash2(
            &gguf, &mut file, "fc.weight",
            config.hidden_size, config.hidden_size * n_extract, gpu, &mut counts,
        )?;

        // Renamed vs dspark's `hidden_norm.weight` (ADR-009 §5.4).
        let hidden_norm = load_bf16_as_f32_gguf(&gguf, &mut file, "enc.output_norm.weight", gpu)?;
        let norm = load_bf16_as_f32_gguf(&gguf, &mut file, "output_norm.weight", gpu)?;

        // ---------- Selector tensors (ADR-009 §4.5/§5.4) ----------
        let selector_hidden_proj = load_bf16_or_q4k_dequant_gguf(
            &gguf, &mut file, "selector_hidden.weight",
            selector_rank, config.hidden_size, gpu, &mut counts,
        )?;
        let selector_pred_cb = load_q4k_codebook_host_f32(
            &gguf, &mut file, "selector_predecessor.weight", target_vocab_size, selector_rank,
            &mut counts,
        )?;
        let selector_succ_cb = load_q4k_codebook_host_f32(
            &gguf, &mut file, "selector_successor.weight", target_vocab_size, selector_rank,
            &mut counts,
        )?;

        // ---------- Per-layer ----------
        let mut layers = Vec::with_capacity(config.n_hidden_layers);
        for il in 0..config.n_hidden_layers {
            let layer = load_layer_gguf_dflash2(
                &gguf, &mut file, il,
                config.n_heads, config.n_kv_heads, config.head_dim,
                config.hidden_size, config.intermediate_size,
                conv_kernel_size, conv_group_size, gpu, &mut counts,
            )?;
            layers.push(layer);
            eprintln!("[dflash2] loaded gguf layer {il}/{}", config.n_hidden_layers - 1);
        }

        let elapsed = t0.elapsed();
        eprintln!("[dflash2] gguf load complete in {:.1}s", elapsed.as_secs_f64());
        eprintln!(
            "[dflash2] weights bf16={} q4k={} q6k={}",
            counts.bf16, counts.q4k, counts.q6k,
        );

        // Anything not covered by the recognized-name list below is a
        // genuinely unrecognized tensor -- tolerate it (don't error), just
        // log it (ADR-009 §5.4, mirrors `load_from_gguf`'s dspark pattern).
        let mut recognized: Vec<String> = vec![
            "fc.weight".to_string(),
            "enc.output_norm.weight".to_string(),
            "output_norm.weight".to_string(),
            "selector_hidden.weight".to_string(),
            "selector_predecessor.weight".to_string(),
            "selector_successor.weight".to_string(),
        ];
        for il in 0..config.n_hidden_layers {
            for suffix in [
                "attn_norm.weight", "ffn_norm.weight",
                "attn_q_norm.weight", "attn_k_norm.weight",
                "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                "attn_conv_base", "attn_conv_proj.weight",
                "ffn_conv_base", "ffn_conv_proj.weight",
            ] {
                recognized.push(format!("blk.{il}.{suffix}"));
            }
        }
        let unrecognized: Vec<&str> = gguf.tensors.iter()
            .map(|t| t.name.as_str())
            .filter(|n| !recognized.iter().any(|r| r == n))
            .collect();
        if !unrecognized.is_empty() {
            eprintln!(
                "[dflash2] {} gguf tensor(s) present but not loaded (unrecognized name): {:?}",
                unrecognized.len(), unrecognized,
            );
        }

        Ok(Self {
            block_size: config.block_size,
            mask_token_id,
            target_layer_ids,
            hidden_size: config.hidden_size,
            head_dim: config.head_dim,
            n_heads: config.n_heads,
            n_kv_heads: config.n_kv_heads,
            intermediate_size: config.intermediate_size,
            rms_eps: config.rms_eps,
            rope_theta: config.rope_theta,
            fc,
            hidden_norm,
            norm,
            layers,
            markov_w1: None,
            markov_w2: None,
            markov_w2_bound: None,
            markov_rank: 0,
            confidence_proj: None,
            confidence_bias: 0.0,
            selector_hidden_proj: Some(selector_hidden_proj),
            selector_pred_cb: Some(selector_pred_cb),
            selector_succ_cb: Some(selector_succ_cb),
            inkling: None,
            config,
        })
    }

    /// Load the Inkling-2 BF16 DSpark draft (`general.architecture = "dflash"`, 54 tensors, BF16/F32 only).
    /// `dims` are GGML-reversed (`markov_w1` is `[rank, vocab]` in the file, row-major `[vocab, rank]` in memory).
    /// `fc` has no Inkling counterpart (1-element placeholder) and `hidden_norm` is `dspark_norm`; the
    /// Inkling forward reads [`DSparkInklingExtras`] instead.
    pub fn load_from_gguf_dspark_inkling(
        gguf_path: impl AsRef<Path>,
        _target_vocab_size: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let gguf_path = gguf_path.as_ref();
        let gguf = GgufFile::open(gguf_path)
            .map_err(|e| anyhow!("opening DSpark-Inkling GGUF {gguf_path:?}: {e}"))?;
        let config = DFlashConfig::from_gguf_dspark_inkling(&gguf)?;
        let target_layer_ids = config.target_layer_ids.clone()
            .ok_or_else(|| anyhow!("GGUF {gguf_path:?} has no dflash.target_layers KV"))?;
        let mask_token_id = config.mask_token_id
            .ok_or_else(|| anyhow!("GGUF {gguf_path:?} has no tokenizer.ggml.mask_token_id KV"))?;
        let rank = config.markov_rank
            .ok_or_else(|| anyhow!("GGUF {gguf_path:?} has no dflash.dspark.markov_rank KV"))?;
        let window = config.sliding_window.unwrap_or(0);
        let swa_layers: Vec<usize> = gguf.metadata.get("dflash.attention.sliding_window_pattern")
            .and_then(|v| v.as_bool_array())
            .ok_or_else(|| anyhow!("GGUF {gguf_path:?} has no dflash.attention.sliding_window_pattern KV"))?
            .iter().enumerate().filter(|(_, b)| **b).map(|(i, _)| i).collect();
        let n_tap = target_layer_ids.len();

        let mut file = File::open(gguf_path)
            .with_context(|| format!("opening {gguf_path:?} for tensor reads"))?;
        let t0 = Instant::now();

        let expect = |n: &str, want: &[u64]| -> Result<()> {
            let d = &gguf.tensor_info(n).ok_or_else(|| anyhow!("gguf tensor {n:?} not found"))?.dims;
            if d.as_slice() != want {
                bail!("gguf tensor {n:?} has dims {d:?}, expected {want:?}");
            }
            Ok(())
        };
        expect("dspark_fuse.weight", &[n_tap as u64, n_tap as u64])?;
        let vocab_padded = gguf.get_u32("dflash.vocab_size").map_err(|e| anyhow!("gguf: {e}"))? as u64;
        expect("markov_w1.weight", &[rank as u64, vocab_padded])?;

        let dspark_fuse = load_bf16_as_f32_gguf(&gguf, &mut file, "dspark_fuse.weight", gpu)?;
        let norm = load_bf16_as_f32_gguf(&gguf, &mut file, "output_norm.weight", gpu)?;
        let hidden_norm = load_bf16_as_f32_gguf(&gguf, &mut file, "dspark_norm.weight", gpu)?;
        let hidden_out_w = load_bf16_gguf(&gguf, &mut file, "dspark_hidden_out.weight", gpu)?;
        let hidden_out_b = load_bf16_as_f32_gguf(&gguf, &mut file, "dspark_hidden_out.bias", gpu)?;
        let markov_w1 = load_bf16_gguf(&gguf, &mut file, "markov_w1.weight", gpu)?;
        let joint_proj_w = load_bf16_gguf(&gguf, &mut file, "joint_proj.weight", gpu)?;
        let joint_proj_b = load_bf16_as_f32_gguf(&gguf, &mut file, "joint_proj.bias", gpu)?;
        let mask_embd = load_bf16_as_f32_gguf(&gguf, &mut file, "mask_embd.weight", gpu)?;
        let fc = DFlashProjWeight::Bf16(
            gpu.alloc::<u16>(1).map_err(|e| anyhow!("gpu alloc for fc placeholder: {e:?}"))?,
        );

        let mut layers = Vec::with_capacity(config.n_hidden_layers);
        let (mut dflare_norm, mut k_ctx_norm, mut attn_k_ctx, mut attn_v_ctx) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for il in 0..config.n_hidden_layers {
            let name = |suffix: &str| format!("blk.{il}.{suffix}");
            let mut bf = |n: String| load_bf16_gguf(&gguf, &mut file, &n, gpu).map(DFlashProjWeight::Bf16);
            let q_proj = bf(name("attn_q.weight"))?;
            let k_proj = bf(name("attn_k.weight"))?;
            let v_proj = bf(name("attn_v.weight"))?;
            let o_proj = bf(name("attn_output.weight"))?;
            let gate_proj = bf(name("ffn_gate.weight"))?;
            let up_proj = bf(name("ffn_up.weight"))?;
            let down_proj = bf(name("ffn_down.weight"))?;
            layers.push(DFlashLayerWeights {
                input_norm: load_bf16_as_f32_gguf(&gguf, &mut file, &name("attn_norm.weight"), gpu)?,
                post_attn_norm: load_bf16_as_f32_gguf(&gguf, &mut file, &name("ffn_norm.weight"), gpu)?,
                q_norm: load_bf16_as_f32_gguf(&gguf, &mut file, &name("attn_q_norm.weight"), gpu)?,
                k_norm: load_bf16_as_f32_gguf(&gguf, &mut file, &name("attn_k_norm.weight"), gpu)?,
                q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
                attn_conv_base: None,
                attn_conv_proj: None,
                ffn_conv_base: None,
                ffn_conv_proj: None,
            });
            dflare_norm.push(load_bf16_as_f32_gguf(&gguf, &mut file, &name("dflare_norm.weight"), gpu)?);
            k_ctx_norm.push(load_bf16_as_f32_gguf(&gguf, &mut file, &name("attn_k_ctx_norm.weight"), gpu)?);
            attn_k_ctx.push(load_bf16_gguf(&gguf, &mut file, &name("attn_k_ctx.weight"), gpu)?);
            attn_v_ctx.push(load_bf16_gguf(&gguf, &mut file, &name("attn_v_ctx.weight"), gpu)?);
        }

        let n_loaded = 9 + 15 * config.n_hidden_layers;
        if gguf.tensors.len() != n_loaded {
            bail!(
                "DSpark-Inkling GGUF {gguf_path:?} has {} tensors, loader reads {n_loaded}",
                gguf.tensors.len()
            );
        }
        eprintln!(
            "[dspark-inkling] draft kind=DSparkInkling loaded {n_loaded} tensors in {:.1}s: blocks={} \
             taps={:?} block_size={} swa_layers={:?} window={} markov_rank={}",
            t0.elapsed().as_secs_f64(), config.n_hidden_layers, target_layer_ids,
            config.block_size, swa_layers, window, rank,
        );

        Ok(Self {
            block_size: config.block_size,
            mask_token_id,
            target_layer_ids,
            hidden_size: config.hidden_size,
            head_dim: config.head_dim,
            n_heads: config.n_heads,
            n_kv_heads: config.n_kv_heads,
            intermediate_size: config.intermediate_size,
            rms_eps: config.rms_eps,
            rope_theta: config.rope_theta,
            fc,
            hidden_norm,
            norm,
            layers,
            markov_w1: Some(markov_w1),
            markov_w2: None,
            markov_w2_bound: None,
            markov_rank: rank,
            confidence_proj: None,
            confidence_bias: 0.0,
            selector_hidden_proj: None,
            selector_pred_cb: None,
            selector_succ_cb: None,
            inkling: Some(DSparkInklingExtras {
                dspark_fuse, hidden_out_w, hidden_out_b, joint_proj_w, joint_proj_b, mask_embd,
                swa_layers, window, dflare_norm, k_ctx_norm, attn_k_ctx, attn_v_ctx,
            }),
            config,
        })
    }

    /// Preferred entry point: `model_dir` is a directory that may contain
    /// either a GGUF (`dspark.gguf` or `model.gguf`, checked in that order)
    /// or the original safetensors+JSON layout. GGUF is tried first and
    /// preferred (single self-describing file, no separate config.json to
    /// keep in sync); falls back to [`Self::load_from_safetensors`] only if
    /// neither GGUF name is present. `model_dir` may also be a direct path
    /// to a `.gguf` file, in which case it is loaded directly.
    pub fn load(
        model_dir: impl AsRef<Path>,
        target_vocab_size: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();

        if model_dir.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            let w = Self::load_gguf_dispatch(model_dir, target_vocab_size, gpu)?;
            // a DFlash2 drafter (selector present) serves with the exact qwen4moe verify
            // kernels, so a batched ragged row equals the solo verify row (Rule 9). Idempotent; the engine already
            // requested it at start when `--dflash2-draft` is set.
            #[cfg(feature = "sycl")]
            if w.selector_hidden_proj.is_some() && !laiath_kernels::qwen4moe::q4m_solo_relaxed_verify() {
                laiath_kernels::qwen4moe::q4m_request_exact_verify();
            }
            return Ok(w);
        }

        for candidate in ["dspark.gguf", "model.gguf"] {
            let p = model_dir.join(candidate);
            if p.exists() {
                eprintln!("[dflash] load(): found {p:?}, using GGUF loader");
                return Self::load_gguf_dispatch(&p, target_vocab_size, gpu);
            }
        }

        eprintln!(
            "[dflash] load(): no dspark.gguf/model.gguf in {model_dir:?}, \
             falling back to safetensors loader"
        );
        Self::load_from_safetensors(model_dir, target_vocab_size, gpu)
    }

    /// Dispatch a `.gguf` path to the right loader by `general.architecture`
    /// (ADR-009 §5.1/§6 task 7): `"dflash"` -> [`Self::load_from_gguf_dflash2`],
    /// anything else (including `"dspark"`, absent, or unrecognized) ->
    /// [`Self::load_from_gguf`] -- preserving today's behavior for every
    /// non-dflash2 GGUF exactly (that function already warns rather than
    /// failing on an unexpected architecture string).
    fn load_gguf_dispatch(
        gguf_path: &Path,
        target_vocab_size: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let probe = GgufFile::open(gguf_path)
            .map_err(|e| anyhow!("opening {gguf_path:?} to detect architecture: {e}"))?;
        if laiath_model::draft_kind::classify_dflash_draft(&probe)
            == laiath_model::draft_kind::DflashDraftKind::DSparkInkling
        {
            // Inkling taps are `[5,23,41,48]` as stored: not the DFlash2 loader (its `-1` correction does not apply).
            return Self::load_from_gguf_dspark_inkling(gguf_path, target_vocab_size, gpu);
        }
        let arch = probe.get_str("general.architecture").ok().map(|s| s.to_string());

        match arch.as_deref() {
            Some("dflash") => Self::load_from_gguf_dflash2(gguf_path, target_vocab_size, gpu),
            _ => Self::load_from_gguf(gguf_path, target_vocab_size, gpu),
        }
    }
}

// ---------------------------------------------------------------------------
// Per-tensor upload helpers (mirror `dense.rs`)
// ---------------------------------------------------------------------------

/// Per-row L2 norm bound of a bf16 `[vocab, rank]` matrix, accumulated in f64
/// and rounded (nearest) to f32. `blocks == 1` -> `vocab` full-row norms;
/// `blocks > 1` -> `vocab * blocks` norms of consecutive `rank/blocks` slices
/// (row-major `[vocab, blocks]`).
pub fn markov_w2_bound(w2_bf16: &[u16], vocab: usize, rank: usize, blocks: usize) -> Vec<f32> {
    assert!(blocks >= 1 && rank % blocks == 0 && w2_bf16.len() == vocab * rank);
    let bs = rank / blocks;
    let mut out = Vec::with_capacity(vocab * blocks);
    for row in w2_bf16.chunks_exact(rank) {
        for blk in row.chunks_exact(bs) {
            let ss: f64 = blk
                .iter()
                .map(|&b| {
                    let x = f32::from_bits((b as u32) << 16) as f64;
                    x * x
                })
                .sum();
            out.push(ss.sqrt() as f32);
        }
    }
    out
}

/// D2H the uploaded bf16 W2, compute [`markov_w2_bound`] (bound_kind 0), upload as f32.
#[cfg(feature = "sycl")]
fn build_markov_w2_bound_gpu(
    w2: Option<&DeviceBuffer<u16>>,
    vocab: usize,
    rank: usize,
    gpu: &GpuDevice,
) -> Result<Option<DeviceBuffer<f32>>> {
    let Some(w2) = w2 else { return Ok(None) };
    let mut host = vec![0u16; w2.len()];
    w2.copy_to_host(&mut host).map_err(|e| anyhow!("d2h markov_w2: {e:?}"))?;
    let bound = markov_w2_bound(&host, vocab, rank, 1);
    let buf = gpu.alloc::<f32>(bound.len())
        .map_err(|e| anyhow!("gpu alloc markov_w2_bound ({} f32): {e:?}", bound.len()))?;
    buf.copy_from_host(&bound).map_err(|e| anyhow!("h2d markov_w2_bound: {e:?}"))?;
    crate::memtrace_alloc!(scope = "dflash_weights.bf16_tensor", bytes = buf.size_bytes(), device = "gpu");
    Ok(Some(buf))
}

#[cfg(feature = "sycl")]
fn load_bf16_gpu(
    idx: &mut SafetensorsIndex,
    name: &str,
    gpu: &GpuDevice,
) -> Result<DeviceBuffer<u16>> {
    let host = idx.read_tensor_bf16(name)
        .with_context(|| format!("reading bf16 tensor {name:?}"))?;
    let buf = gpu.alloc::<u16>(host.len())
        .map_err(|e| anyhow!("gpu alloc for {name:?} ({} u16 elems): {e:?}", host.len()))?;
    buf.copy_from_host(&host)
        .map_err(|e| anyhow!("h2d for {name:?}: {e:?}"))?;
    crate::memtrace_alloc!(scope = "dflash_weights.bf16_tensor", bytes = buf.size_bytes(), device = "gpu");
    Ok(buf)
}

/// Load DSpark's phase-2 markov + confidence heads from a safetensors
/// shard, if present. Returns `(None, None, 0, None, 0.0)` (all-tolerant,
/// non-fatal) when `markov_head.markov_w1.weight` is absent (a non-DSpark
/// DFlash checkpoint) — but once that tensor IS present, every other head
/// tensor is required and shape-checked, failing loudly on a mismatch
/// rather than silently trusting either the config's declared
/// `markov_rank` or the tensor's own shape alone (ADR-008 §5.8).
#[cfg(feature = "sycl")]
fn load_dspark_heads_safetensors(
    idx: &mut SafetensorsIndex,
    vocab: usize,
    declared_rank: Option<usize>,
    gpu: &GpuDevice,
) -> Result<(Option<DeviceBuffer<u16>>, Option<DeviceBuffer<u16>>, usize, Option<DeviceBuffer<u16>>, f32)> {
    const W1: &str = "markov_head.markov_w1.weight";
    const W2: &str = "markov_head.markov_w2.weight";
    const PROJ: &str = "confidence_head.proj.weight";
    const BIAS: &str = "confidence_head.proj.bias";

    let Some(w1_shape) = idx.tensor_info(W1).map(|t| t.shape.clone()) else {
        eprintln!(
            "[dflash] no {W1:?} tensor — markov/confidence heads disabled \
             (non-DSpark DFlash checkpoint); dspark.rs falls back to the \
             single-batched-argmax path"
        );
        return Ok((None, None, 0, None, 0.0));
    };
    if w1_shape.len() != 2 || w1_shape[0] != vocab {
        bail!("{W1:?} has shape {w1_shape:?}, expected 2D [vocab={vocab}, rank]");
    }
    let rank = w1_shape[1];
    if let Some(decl) = declared_rank {
        if decl != rank {
            bail!(
                "{W1:?} shape {w1_shape:?} implies markov_rank={rank}, but \
                 dflash_config.markov_rank declared {decl} — refusing to trust \
                 either source alone (ADR-008 §5.8)."
            );
        }
    }

    let w2_shape = idx.tensor_info(W2).map(|t| t.shape.clone())
        .ok_or_else(|| anyhow!("{W1:?} present but {W2:?} missing — markov head requires both"))?;
    if w2_shape != vec![vocab, rank] {
        bail!("{W2:?} has shape {w2_shape:?}, expected [{vocab}, {rank}]");
    }

    let proj_shape = idx.tensor_info(PROJ).map(|t| t.shape.clone())
        .ok_or_else(|| anyhow!(
            "{W1:?} present but {PROJ:?} missing — confidence head requires proj+bias"
        ))?;
    if proj_shape.len() != 2 || proj_shape[0] != 1 || proj_shape[1] <= rank {
        bail!("{PROJ:?} has shape {proj_shape:?}, expected [1, hidden+{rank}]");
    }

    let w1 = load_bf16_gpu(idx, W1, gpu)?;
    let w2 = load_bf16_gpu(idx, W2, gpu)?;
    let proj = load_bf16_gpu(idx, PROJ, gpu)?;
    let bias_bits = idx.read_tensor_bf16(BIAS)
        .with_context(|| format!("reading {BIAS:?}"))?;
    if bias_bits.len() != 1 {
        bail!("{BIAS:?} has {} elements, expected 1", bias_bits.len());
    }
    let bias = f32::from_bits((bias_bits[0] as u32) << 16);

    eprintln!(
        "[dflash] markov+confidence heads resident: markov_w1 {:.2} MB, markov_w2 {:.2} MB, \
         confidence_proj {:.2} MB (markov_rank={rank})",
        w1.len() as f64 * 2.0 / 1e6, w2.len() as f64 * 2.0 / 1e6, proj.len() as f64 * 2.0 / 1e6,
    );

    Ok((Some(w1), Some(w2), rank, Some(proj), bias))
}

#[cfg(feature = "sycl")]
fn load_bf16_as_f32_gpu(
    idx: &mut SafetensorsIndex,
    name: &str,
    gpu: &GpuDevice,
) -> Result<DeviceBuffer<f32>> {
    let info = idx.tensor_info(name)
        .ok_or_else(|| anyhow!("tensor {name:?} not found"))?;
    let host_f32: Vec<f32> = match info.dtype {
        SafetensorDtype::Bf16 => {
            let bf16_bits = idx.read_tensor_bf16(name)?;
            bf16_bits.into_iter()
                .map(|b| f32::from_bits((b as u32) << 16))
                .collect()
        }
        SafetensorDtype::F32 => idx.read_tensor_f32(name)?,
        other => bail!("tensor {name:?} has dtype {other:?}; expected BF16 or F32 for a norm"),
    };
    let buf = gpu.alloc::<f32>(host_f32.len())
        .map_err(|e| anyhow!("gpu alloc for {name:?} ({} f32 elems): {e:?}", host_f32.len()))?;
    buf.copy_from_host(&host_f32)
        .map_err(|e| anyhow!("h2d for {name:?}: {e:?}"))?;
    crate::memtrace_alloc!(scope = "dflash_weights.norm_f32", bytes = buf.size_bytes(), device = "gpu");
    Ok(buf)
}

#[cfg(feature = "sycl")]
fn load_layer(
    idx: &mut SafetensorsIndex,
    il: usize,
    gpu: &GpuDevice,
) -> Result<DFlashLayerWeights> {
    let name = |suffix: &str| format!("layers.{il}.{suffix}");
    Ok(DFlashLayerWeights {
        input_norm:     load_bf16_as_f32_gpu(idx, &name("input_layernorm.weight"), gpu)?,
        post_attn_norm: load_bf16_as_f32_gpu(idx, &name("post_attention_layernorm.weight"), gpu)?,

        q_norm: load_bf16_as_f32_gpu(idx, &name("self_attn.q_norm.weight"), gpu)?,
        k_norm: load_bf16_as_f32_gpu(idx, &name("self_attn.k_norm.weight"), gpu)?,

        q_proj: DFlashProjWeight::Bf16(load_bf16_gpu(idx, &name("self_attn.q_proj.weight"), gpu)?),
        k_proj: DFlashProjWeight::Bf16(load_bf16_gpu(idx, &name("self_attn.k_proj.weight"), gpu)?),
        v_proj: DFlashProjWeight::Bf16(load_bf16_gpu(idx, &name("self_attn.v_proj.weight"), gpu)?),
        o_proj: DFlashProjWeight::Bf16(load_bf16_gpu(idx, &name("self_attn.o_proj.weight"), gpu)?),

        gate_proj: DFlashProjWeight::Bf16(load_bf16_gpu(idx, &name("mlp.gate_proj.weight"), gpu)?),
        up_proj:   DFlashProjWeight::Bf16(load_bf16_gpu(idx, &name("mlp.up_proj.weight"), gpu)?),
        down_proj: DFlashProjWeight::Bf16(load_bf16_gpu(idx, &name("mlp.down_proj.weight"), gpu)?),

        attn_conv_base: None,
        attn_conv_proj: None,
        ffn_conv_base: None,
        ffn_conv_proj: None,
    })
}

// ---------------------------------------------------------------------------
// Per-tensor upload helpers — GGUF source (mirror the safetensors helpers
// above; byte-identical BF16 bits per the converter's design, see
// `skills/pipeline/scripts/convert_dspark_safetensors_to_gguf.py`).
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
pub(crate) fn read_gguf_tensor_bytes(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
) -> Result<(Vec<u8>, u32, u64)> {
    let info = gguf.tensor_info(name)
        .ok_or_else(|| anyhow!("gguf tensor {name:?} not found"))?;
    let byte_size = tensor_byte_size(info);
    let offset = gguf.tensor_data_offset(info);
    file.seek(SeekFrom::Start(offset))
        .with_context(|| format!("seeking to gguf tensor {name:?} at offset {offset}"))?;
    let mut bytes = vec![0u8; byte_size];
    file.read_exact(&mut bytes)
        .with_context(|| format!("reading gguf tensor {name:?} ({byte_size} bytes)"))?;
    Ok((bytes, info.dtype, info.n_elements))
}

#[cfg(feature = "sycl")]
fn load_bf16_gguf(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    gpu: &GpuDevice,
) -> Result<DeviceBuffer<u16>> {
    let (bytes, dtype, n_elements) = read_gguf_tensor_bytes(gguf, file, name)?;
    if dtype != 30 {
        bail!("gguf tensor {name:?} has dtype {dtype}; expected BF16 (30)");
    }
    let host: Vec<u16> = bytes.chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    debug_assert_eq!(host.len(), n_elements as usize);
    let buf = gpu.alloc::<u16>(host.len())
        .map_err(|e| anyhow!("gpu alloc for {name:?} ({} u16 elems): {e:?}", host.len()))?;
    buf.copy_from_host(&host)
        .map_err(|e| anyhow!("h2d for {name:?}: {e:?}"))?;
    crate::memtrace_alloc!(scope = "dflash_weights.bf16_tensor", bytes = buf.size_bytes(), device = "gpu");
    Ok(buf)
}

/// GGUF counterpart of [`load_dspark_heads_safetensors`] — same
/// all-tolerant-then-strict semantics, sourcing shapes from `TensorInfo::dims`
/// instead of a safetensors JSON `shape` array.
///
/// NOTE on dims order: unlike a llama.cpp-style converter (which reverses
/// numpy shape into GGML's `ne[]` fastest-varying-first convention — the
/// convention `weights.rs:2156`/`config.rs:534` rely on for the MAIN model's
/// GGUF), `convert_dspark_safetensors_to_gguf.py` writes `dims` as a
/// straight passthrough of the safetensors `shape` array (see that script's
/// `write_gguf_tensor_info(f, name, shape, ...)` call, `shape = info['shape']`
/// — no reversal). Confirmed empirically against the real
/// `dspark.gguf` (`dims=[248320, 256]` for `markov_head.w1.weight`, i.e.
/// `dims[0]==vocab`, `dims[1]==rank` — NOT reversed). So this function reads
/// `dims` in the SAME order as the safetensors loader reads `shape`.
#[cfg(feature = "sycl")]
fn load_dspark_heads_gguf(
    gguf: &GgufFile,
    file: &mut File,
    vocab: usize,
    declared_rank: Option<usize>,
    gpu: &GpuDevice,
) -> Result<(Option<DeviceBuffer<u16>>, Option<DeviceBuffer<u16>>, usize, Option<DeviceBuffer<u16>>, f32)> {
    const W1: &str = "dspark.markov_head.w1.weight";
    const W2: &str = "dspark.markov_head.w2.weight";
    const PROJ: &str = "dspark.confidence_head.proj.weight";
    const BIAS: &str = "dspark.confidence_head.proj.bias";

    let Some(w1_info) = gguf.tensor_info(W1) else {
        eprintln!(
            "[dflash] no {W1:?} tensor — markov/confidence heads disabled \
             (non-DSpark DFlash gguf); dspark.rs falls back to the \
             single-batched-argmax path"
        );
        return Ok((None, None, 0, None, 0.0));
    };
    if w1_info.dims.len() != 2 || w1_info.dims[0] as usize != vocab {
        bail!(
            "{W1:?} has dims {:?} (expected [vocab, rank], not GGML-reversed — see this \
             fn's doc comment), expected vocab dim (dims[0]) = {vocab}",
            w1_info.dims,
        );
    }
    let rank = w1_info.dims[1] as usize;
    if let Some(decl) = declared_rank {
        if decl != rank {
            bail!(
                "{W1:?} dims {:?} imply markov_rank={rank}, but dspark.markov_rank KV \
                 declared {decl} — refusing to trust either source alone (ADR-008 §5.8).",
                w1_info.dims,
            );
        }
    }

    let w2_info = gguf.tensor_info(W2)
        .ok_or_else(|| anyhow!("{W1:?} present but {W2:?} missing — markov head requires both"))?;
    if w2_info.dims != vec![vocab as u64, rank as u64] {
        bail!("{W2:?} has dims {:?}, expected [{vocab}, {rank}]", w2_info.dims);
    }

    let proj_info = gguf.tensor_info(PROJ)
        .ok_or_else(|| anyhow!(
            "{W1:?} present but {PROJ:?} missing — confidence head requires proj+bias"
        ))?;
    if proj_info.dims.len() != 2 || proj_info.dims[0] != 1 || (proj_info.dims[1] as usize) <= rank {
        bail!("{PROJ:?} has dims {:?}, expected [1, hidden+{rank}]", proj_info.dims);
    }

    let w1 = load_bf16_gguf(gguf, file, W1, gpu)?;
    let w2 = load_bf16_gguf(gguf, file, W2, gpu)?;
    let proj = load_bf16_gguf(gguf, file, PROJ, gpu)?;
    let (bias_bytes, bias_dtype, bias_n) = read_gguf_tensor_bytes(gguf, file, BIAS)?;
    if bias_n != 1 {
        bail!("{BIAS:?} has {bias_n} elements, expected 1");
    }
    let bias = match bias_dtype {
        30 => {
            let bits = u16::from_le_bytes([bias_bytes[0], bias_bytes[1]]);
            f32::from_bits((bits as u32) << 16)
        }
        0 => f32::from_le_bytes([bias_bytes[0], bias_bytes[1], bias_bytes[2], bias_bytes[3]]),
        other => bail!("{BIAS:?} has dtype {other}, expected BF16(30) or F32(0)"),
    };

    eprintln!(
        "[dflash] gguf markov+confidence heads resident: markov_w1 {:.2} MB, markov_w2 {:.2} MB, \
         confidence_proj {:.2} MB (markov_rank={rank})",
        w1.len() as f64 * 2.0 / 1e6, w2.len() as f64 * 2.0 / 1e6, proj.len() as f64 * 2.0 / 1e6,
    );

    Ok((Some(w1), Some(w2), rank, Some(proj), bias))
}

#[cfg(feature = "sycl")]
pub(crate) fn load_bf16_as_f32_gguf(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    gpu: &GpuDevice,
) -> Result<DeviceBuffer<f32>> {
    let (bytes, dtype, n_elements) = read_gguf_tensor_bytes(gguf, file, name)?;
    let host_f32: Vec<f32> = match dtype {
        30 => bytes.chunks_exact(2)
            .map(|b| { let bits = u16::from_le_bytes([b[0], b[1]]); f32::from_bits((bits as u32) << 16) })
            .collect(),
        0 => bytes.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => bail!("gguf tensor {name:?} has dtype {other}; expected BF16(30) or F32(0) for a norm"),
    };
    debug_assert_eq!(host_f32.len(), n_elements as usize);
    let buf = gpu.alloc::<f32>(host_f32.len())
        .map_err(|e| anyhow!("gpu alloc for {name:?} ({} f32 elems): {e:?}", host_f32.len()))?;
    buf.copy_from_host(&host_f32)
        .map_err(|e| anyhow!("h2d for {name:?}: {e:?}"))?;
    crate::memtrace_alloc!(scope = "dflash_weights.norm_f32", bytes = buf.size_bytes(), device = "gpu");
    Ok(buf)
}

/// WP-P15: host bf16 -> Q8_0 SOA quantizer (ggml `quantize_row_q8_0_ref`).
/// Returns `(scales, values)`: fp16-LE `d` per 32-block, and i8 per element,
/// both in row-major block order (the `Q8SoaExperts` plane layout).
#[cfg_attr(not(any(feature = "sycl", test)), allow(dead_code))]
pub(crate) fn quantize_bf16_to_q8_0_soa(
    src: &[u16],
    nrows: usize,
    ncols: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(ncols % 32, 0, "Q8_0 requires ncols % 32 == 0");
    assert_eq!(src.len(), nrows * ncols);
    let nblocks = src.len() / 32;
    let mut scales = Vec::with_capacity(nblocks * 2);
    let mut values = Vec::with_capacity(src.len());
    for blk in src.chunks_exact(32) {
        let x: Vec<f32> = blk.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        scales.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for v in x {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            values.push(q as u8);
        }
    }
    (scales, values)
}

/// WP-P15: load a BF16 GGUF tensor and keep it as device-resident Q8_0 SOA.
#[cfg(feature = "sycl")]
fn load_bf16_as_q8_0_soa_gguf(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    nrows: usize,
    ncols: usize,
    gpu: &GpuDevice,
) -> Result<DFlashProjWeight> {
    let (bytes, dtype, n_elements) = read_gguf_tensor_bytes(gguf, file, name)?;
    if dtype != 30 {
        bail!("gguf tensor {name:?} has dtype {dtype}; expected BF16 (30)");
    }
    if n_elements as usize != nrows * ncols {
        bail!(
            "gguf tensor {name:?} has {n_elements} elements, expected nrows*ncols={}*{}={}",
            nrows, ncols, nrows * ncols,
        );
    }
    if ncols % 32 != 0 {
        bail!("gguf tensor {name:?}: ncols={ncols} not a multiple of 32 (Q8_0 block size)");
    }
    let host: Vec<u16> = bytes.chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    let (scales, values) = quantize_bf16_to_q8_0_soa(&host, nrows, ncols);
    let total = scales.len() + values.len() + 256;
    let mut arena = DeviceArena::new(gpu, total)
        .map_err(|e| anyhow!("arena alloc for {name:?}: {e:?}"))?;
    let sc_dev = arena.alloc::<u8>(scales.len())
        .map_err(|e| anyhow!("arena alloc scales for {name:?}: {e:?}"))?;
    sc_dev.copy_from_host(&scales).map_err(|e| anyhow!("h2d scales for {name:?}: {e:?}"))?;
    let v_dev = arena.alloc::<u8>(values.len())
        .map_err(|e| anyhow!("arena alloc values for {name:?}: {e:?}"))?;
    v_dev.copy_from_host(&values).map_err(|e| anyhow!("h2d values for {name:?}: {e:?}"))?;
    crate::memtrace_alloc!(scope = "dflash_weights.q8_0_soa", bytes = total, device = "gpu");
    Ok(DFlashProjWeight::Quant {
        dtype: 8,
        nrows,
        ncols,
        soa: Some(super::weights::KQuantSoa::Q8_0 { scales: sc_dev, values: v_dev }),
        _arena: arena,
    })
}

/// Draft projection loader: BF16 by default, Q8_0 SOA when `q8` (WP-P15).
#[cfg(feature = "sycl")]
fn load_draft_proj_gguf(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    nrows: usize,
    ncols: usize,
    q8: bool,
    gpu: &GpuDevice,
) -> Result<DFlashProjWeight> {
    if q8 {
        load_bf16_as_q8_0_soa_gguf(gguf, file, name, nrows, ncols, gpu)
    } else {
        Ok(DFlashProjWeight::Bf16(load_bf16_gguf(gguf, file, name, gpu)?))
    }
}

#[cfg(feature = "sycl")]
fn load_layer_gguf(
    gguf: &GgufFile,
    file: &mut File,
    il: usize,
    gpu: &GpuDevice,
    cfg: &DFlashConfig,
    q8: bool,
) -> Result<DFlashLayerWeights> {
    let name = |suffix: &str| format!("dspark.blk.{il}.{suffix}");
    let (h, qd, inter) = (cfg.hidden_size, cfg.n_heads * cfg.head_dim, cfg.intermediate_size);
    Ok(DFlashLayerWeights {
        input_norm:     load_bf16_as_f32_gguf(gguf, file, &name("attn_norm.weight"), gpu)?,
        post_attn_norm: load_bf16_as_f32_gguf(gguf, file, &name("ffn_norm.weight"), gpu)?,

        q_norm: load_bf16_as_f32_gguf(gguf, file, &name("attn_q_norm.weight"), gpu)?,
        k_norm: load_bf16_as_f32_gguf(gguf, file, &name("attn_k_norm.weight"), gpu)?,

        q_proj: load_draft_proj_gguf(gguf, file, &name("attn_q.weight"), qd, h, q8, gpu)?,
        k_proj: DFlashProjWeight::Bf16(load_bf16_gguf(gguf, file, &name("attn_k.weight"), gpu)?),
        v_proj: DFlashProjWeight::Bf16(load_bf16_gguf(gguf, file, &name("attn_v.weight"), gpu)?),
        o_proj: load_draft_proj_gguf(gguf, file, &name("attn_output.weight"), h, qd, q8, gpu)?,

        gate_proj: load_draft_proj_gguf(gguf, file, &name("ffn_gate.weight"), inter, h, q8, gpu)?,
        up_proj:   load_draft_proj_gguf(gguf, file, &name("ffn_up.weight"), inter, h, q8, gpu)?,
        down_proj: DFlashProjWeight::Bf16(load_bf16_gguf(gguf, file, &name("ffn_down.weight"), gpu)?),

        attn_conv_base: None,
        attn_conv_proj: None,
        ffn_conv_base: None,
        ffn_conv_proj: None,
    })
}

// ---------------------------------------------------------------------------
// Per-tensor upload helpers — DFlash2 GGUF source (ADR-009 §5.3/§5.4).
// The integrated Q4_K_M drafter is Q4_K or Q6_K on disk (A4); the original
// drafter is BF16 (dtype 30). The dtype of each tensor's info picks the arm
// (`dflash2_tensor_kind`): BF16 stays BF16-resident, Q4_K / Q6_K keep the
// SOA-resident or dequant paths. `nrows`/`ncols` are the caller's
// already-reversed HF shape (dims[1], dims[0]) -- see the doc comment on
// `DFlashWeights::load_from_gguf_dflash2`.
// ---------------------------------------------------------------------------

/// Storage kind of a DFlash2 drafter tensor, from its GGUF dtype.
#[cfg_attr(not(any(feature = "sycl", test)), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dflash2Kind {
    Bf16,
    Q4K,
    Q6K,
}

/// GGUF dtype -> kind (30 BF16, 12 Q4_K, 14 Q6_K); anything else `None`.
#[cfg_attr(not(any(feature = "sycl", test)), allow(dead_code))]
pub(crate) fn dflash2_tensor_kind(dtype: u32) -> Option<Dflash2Kind> {
    match dtype {
        30 => Some(Dflash2Kind::Bf16),
        12 => Some(Dflash2Kind::Q4K),
        14 => Some(Dflash2Kind::Q6K),
        _ => None,
    }
}

/// Exact BF16 -> f32 widening of little-endian bf16 pairs.
#[cfg_attr(not(any(feature = "sycl", test)), allow(dead_code))]
pub(crate) fn bf16_le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect()
}

/// Shape check for a BF16 tensor: `n_elements` must be `nrows * ncols`
/// (`load_bf16_gguf` only has a debug-only length assert).
#[cfg_attr(not(any(feature = "sycl", test)), allow(dead_code))]
pub(crate) fn dflash2_check_elems(
    name: &str,
    n_elements: u64,
    nrows: usize,
    ncols: usize,
) -> Result<()> {
    if n_elements != (nrows * ncols) as u64 {
        anyhow::bail!("gguf tensor {name:?} has {n_elements} elements; expected {nrows}x{ncols}");
    }
    Ok(())
}

/// Count of DFlash2 tensors loaded per kind (printed once after the load).
#[cfg_attr(not(any(feature = "sycl", test)), allow(dead_code))]
#[derive(Debug, Default)]
pub(crate) struct Dflash2KindCounts {
    bf16: usize,
    q4k: usize,
    q6k: usize,
}

#[cfg_attr(not(any(feature = "sycl", test)), allow(dead_code))]
impl Dflash2KindCounts {
    fn add(&mut self, k: Dflash2Kind) {
        match k {
            Dflash2Kind::Bf16 => self.bf16 += 1,
            Dflash2Kind::Q4K => self.q4k += 1,
            Dflash2Kind::Q6K => self.q6k += 1,
        }
    }
}

/// Kind of tensor `name` from its tensor info (no data read).
#[cfg(feature = "sycl")]
fn dflash2_kind_of(gguf: &GgufFile, name: &str) -> Result<Dflash2Kind> {
    let info = gguf.tensor_info(name)
        .ok_or_else(|| anyhow!("gguf tensor {name:?} not found"))?;
    dflash2_tensor_kind(info.dtype).ok_or_else(|| anyhow!(
        "gguf tensor {name:?} has dtype {}; expected BF16 (30), Q4_K (12) or Q6_K (14)",
        info.dtype,
    ))
}

/// Projection weight by dtype: BF16 stays BF16-resident, Q4_K / Q6_K SOA-resident.
#[cfg(feature = "sycl")]
fn load_proj_gguf_dflash2(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    nrows: usize,
    ncols: usize,
    gpu: &GpuDevice,
    counts: &mut Dflash2KindCounts,
) -> Result<DFlashProjWeight> {
    let kind = dflash2_kind_of(gguf, name)?;
    let w = match kind {
        Dflash2Kind::Bf16 => {
            let n = gguf.tensor_info(name).map(|i| i.n_elements).unwrap_or(0);
            dflash2_check_elems(name, n, nrows, ncols)?;
            DFlashProjWeight::Bf16(load_bf16_gguf(gguf, file, name, gpu)?)
        }
        Dflash2Kind::Q4K => load_q4k_soa_resident_gguf(gguf, file, name, nrows, ncols, gpu)?,
        Dflash2Kind::Q6K => load_q6k_soa_resident_gguf(gguf, file, name, nrows, ncols, gpu)?,
    };
    counts.add(kind);
    Ok(w)
}

/// BF16-resident buffer: a BF16 tensor loads as is, a Q4_K tensor is dequantized.
#[cfg(feature = "sycl")]
fn load_bf16_or_q4k_dequant_gguf(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    nrows: usize,
    ncols: usize,
    gpu: &GpuDevice,
    counts: &mut Dflash2KindCounts,
) -> Result<DeviceBuffer<u16>> {
    let kind = dflash2_kind_of(gguf, name)?;
    let buf = match kind {
        Dflash2Kind::Bf16 => {
            let n = gguf.tensor_info(name).map(|i| i.n_elements).unwrap_or(0);
            dflash2_check_elems(name, n, nrows, ncols)?;
            load_bf16_gguf(gguf, file, name, gpu)?
        }
        Dflash2Kind::Q4K => load_q4k_dequant_bf16_gguf(gguf, file, name, nrows, ncols, gpu)?,
        Dflash2Kind::Q6K => bail!(
            "gguf tensor {name:?} has dtype 14; expected BF16 (30) or Q4_K (12)"
        ),
    };
    counts.add(kind);
    Ok(buf)
}

/// Dequantize a single Q4_K GGUF tensor to a device BF16 buffer via the
/// grouped kernel (task 6/A21's sibling, `laiath_dequant_q4k_to_bf16_grouped`)
/// called with `n_experts=1` -- there is no per-expert batching here, just
/// one tensor's SOA planes and a one-element device pointer array, since the
/// grouped kernel is the only bulk Q4_K->BF16 FFI export that already exists
/// (ADR-009 §5.3 Option D1/A21).
#[cfg(feature = "sycl")]
fn load_q4k_dequant_bf16_gguf(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    nrows: usize,
    ncols: usize,
    gpu: &GpuDevice,
) -> Result<DeviceBuffer<u16>> {
    let (bytes, dtype, n_elements) = read_gguf_tensor_bytes(gguf, file, name)?;
    if dtype != 12 {
        bail!("gguf tensor {name:?} has dtype {dtype}; expected Q4_K (12)");
    }
    if n_elements as usize != nrows * ncols {
        bail!(
            "gguf tensor {name:?} has {n_elements} elements, expected nrows*ncols={}*{}={}",
            nrows, ncols, nrows * ncols,
        );
    }
    if ncols % 256 != 0 {
        bail!("gguf tensor {name:?}: ncols={ncols} not a multiple of 256 (Q4_K block size)");
    }

    let (d, dmin, sc, qs) = super::weights::split_q4k_to_soa(&bytes);

    let d_dev = gpu.alloc::<u8>(d.len())
        .map_err(|e| anyhow!("gpu alloc d for {name:?}: {e:?}"))?;
    d_dev.copy_from_host(&d).map_err(|e| anyhow!("h2d d for {name:?}: {e:?}"))?;
    let dmin_dev = gpu.alloc::<u8>(dmin.len())
        .map_err(|e| anyhow!("gpu alloc dmin for {name:?}: {e:?}"))?;
    dmin_dev.copy_from_host(&dmin).map_err(|e| anyhow!("h2d dmin for {name:?}: {e:?}"))?;
    let sc_dev = gpu.alloc::<u8>(sc.len())
        .map_err(|e| anyhow!("gpu alloc scales for {name:?}: {e:?}"))?;
    sc_dev.copy_from_host(&sc).map_err(|e| anyhow!("h2d scales for {name:?}: {e:?}"))?;
    let qs_dev = gpu.alloc::<u8>(qs.len())
        .map_err(|e| anyhow!("gpu alloc qs for {name:?}: {e:?}"))?;
    qs_dev.copy_from_host(&qs).map_err(|e| anyhow!("h2d qs for {name:?}: {e:?}"))?;

    let out = gpu.alloc::<u16>(nrows * ncols)
        .map_err(|e| anyhow!("gpu alloc out for {name:?} ({} bf16 elems): {e:?}", nrows * ncols))?;

    // Single-element device pointer arrays -- the grouped kernel indexes
    // `d_arr[expert_id]` etc. on-device, so the arrays themselves (not just
    // what they point to) must be device-resident (mirrors
    // `moe_qwen.rs`'s `moe_g_dq_*_ptrs` usage of this same FFI).
    let d_ptr_arr = gpu.alloc::<u64>(1)
        .map_err(|e| anyhow!("gpu alloc d_ptr_arr for {name:?}: {e:?}"))?;
    d_ptr_arr.copy_from_host(&[d_dev.as_ptr() as u64])
        .map_err(|e| anyhow!("h2d d_ptr_arr for {name:?}: {e:?}"))?;
    let dmin_ptr_arr = gpu.alloc::<u64>(1)
        .map_err(|e| anyhow!("gpu alloc dmin_ptr_arr for {name:?}: {e:?}"))?;
    dmin_ptr_arr.copy_from_host(&[dmin_dev.as_ptr() as u64])
        .map_err(|e| anyhow!("h2d dmin_ptr_arr for {name:?}: {e:?}"))?;
    let sc_ptr_arr = gpu.alloc::<u64>(1)
        .map_err(|e| anyhow!("gpu alloc sc_ptr_arr for {name:?}: {e:?}"))?;
    sc_ptr_arr.copy_from_host(&[sc_dev.as_ptr() as u64])
        .map_err(|e| anyhow!("h2d sc_ptr_arr for {name:?}: {e:?}"))?;
    let qs_ptr_arr = gpu.alloc::<u64>(1)
        .map_err(|e| anyhow!("gpu alloc qs_ptr_arr for {name:?}: {e:?}"))?;
    qs_ptr_arr.copy_from_host(&[qs_dev.as_ptr() as u64])
        .map_err(|e| anyhow!("h2d qs_ptr_arr for {name:?}: {e:?}"))?;
    let out_ptr_arr = gpu.alloc::<u64>(1)
        .map_err(|e| anyhow!("gpu alloc out_ptr_arr for {name:?}: {e:?}"))?;
    out_ptr_arr.copy_from_host(&[out.as_mut_ptr() as u64])
        .map_err(|e| anyhow!("h2d out_ptr_arr for {name:?}: {e:?}"))?;

    let rc = unsafe {
        laiath_kernels::onednn::laiath_dequant_q4k_to_bf16_grouped(
            d_ptr_arr.as_ptr() as *const *const u16,
            dmin_ptr_arr.as_ptr() as *const *const u16,
            sc_ptr_arr.as_ptr() as *const *const u8,
            qs_ptr_arr.as_ptr() as *const *const u8,
            out_ptr_arr.as_ptr() as *const *mut u16,
            1, nrows as i32, ncols as i32,
        )
    };
    if rc != 0 {
        bail!("laiath_dequant_q4k_to_bf16_grouped rc={rc} for {name:?}");
    }
    gpu.sync();
    crate::memtrace_alloc!(scope = "dflash_weights.q4k_dequant_bf16", bytes = out.size_bytes(), device = "gpu");
    Ok(out)
}

/// Load a Q4_K GGUF tensor and KEEP it SOA-resident (ADR-011 Phase A)
/// instead of dequantizing to BF16 -- same 4 SOA planes
/// [`load_q4k_dequant_bf16_gguf`] already splits+uploads, just retained (in
/// a `DeviceArena`) instead of being fed to
/// `laiath_dequant_q4k_to_bf16_grouped` and discarded.
#[cfg(feature = "sycl")]
pub(crate) fn load_q4k_soa_resident_gguf(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    nrows: usize,
    ncols: usize,
    gpu: &GpuDevice,
) -> Result<DFlashProjWeight> {
    let (bytes, dtype, n_elements) = read_gguf_tensor_bytes(gguf, file, name)?;
    if dtype != 12 {
        bail!("gguf tensor {name:?} has dtype {dtype}; expected Q4_K (12)");
    }
    if n_elements as usize != nrows * ncols {
        bail!(
            "gguf tensor {name:?} has {n_elements} elements, expected nrows*ncols={}*{}={}",
            nrows, ncols, nrows * ncols,
        );
    }
    if ncols % 256 != 0 {
        bail!("gguf tensor {name:?}: ncols={ncols} not a multiple of 256 (Q4_K block size)");
    }

    let (d, dmin, sc, qs) = super::weights::split_q4k_to_soa(&bytes);
    let total = d.len() + dmin.len() + sc.len() + qs.len() + 256;
    let mut arena = DeviceArena::new(gpu, total)
        .map_err(|e| anyhow!("arena alloc for {name:?}: {e:?}"))?;
    let d_dev = arena.alloc::<u8>(d.len())
        .map_err(|e| anyhow!("arena alloc d for {name:?}: {e:?}"))?;
    d_dev.copy_from_host(&d).map_err(|e| anyhow!("h2d d for {name:?}: {e:?}"))?;
    let dmin_dev = arena.alloc::<u8>(dmin.len())
        .map_err(|e| anyhow!("arena alloc dmin for {name:?}: {e:?}"))?;
    dmin_dev.copy_from_host(&dmin).map_err(|e| anyhow!("h2d dmin for {name:?}: {e:?}"))?;
    let sc_dev = arena.alloc::<u8>(sc.len())
        .map_err(|e| anyhow!("arena alloc scales for {name:?}: {e:?}"))?;
    sc_dev.copy_from_host(&sc).map_err(|e| anyhow!("h2d scales for {name:?}: {e:?}"))?;
    let qs_dev = arena.alloc::<u8>(qs.len())
        .map_err(|e| anyhow!("arena alloc qs for {name:?}: {e:?}"))?;
    qs_dev.copy_from_host(&qs).map_err(|e| anyhow!("h2d qs for {name:?}: {e:?}"))?;

    crate::memtrace_alloc!(scope = "dflash_weights.q4k_soa", bytes = total, device = "gpu");
    Ok(DFlashProjWeight::Quant {
        dtype: 12,
        nrows,
        ncols,
        soa: Some(super::weights::KQuantSoa::Q4K {
            d: d_dev, dmin: dmin_dev, scales: sc_dev, qs: qs_dev,
        }),
        _arena: arena,
    })
}

/// Q6_K counterpart of [`load_q4k_soa_resident_gguf`] (ADR-011 Phase A) --
/// used only for the `blk.{2,4}.ffn_down` layers (the two Q6_K-quantized
/// `down_proj` tensors, A4).
#[cfg(feature = "sycl")]
pub(crate) fn load_q6k_soa_resident_gguf(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    nrows: usize,
    ncols: usize,
    gpu: &GpuDevice,
) -> Result<DFlashProjWeight> {
    let (bytes, dtype, n_elements) = read_gguf_tensor_bytes(gguf, file, name)?;
    if dtype != 14 {
        bail!("gguf tensor {name:?} has dtype {dtype}; expected Q6_K (14)");
    }
    if n_elements as usize != nrows * ncols {
        bail!(
            "gguf tensor {name:?} has {n_elements} elements, expected nrows*ncols={}*{}={}",
            nrows, ncols, nrows * ncols,
        );
    }
    if ncols % 256 != 0 {
        bail!("gguf tensor {name:?}: ncols={ncols} not a multiple of 256 (Q6_K block size)");
    }

    let (ql, qh, sc, d) = super::weights::split_q6k_to_soa(&bytes);
    let total = ql.len() + qh.len() + sc.len() + d.len() + 256;
    let mut arena = DeviceArena::new(gpu, total)
        .map_err(|e| anyhow!("arena alloc for {name:?}: {e:?}"))?;
    let ql_dev = arena.alloc::<u8>(ql.len())
        .map_err(|e| anyhow!("arena alloc ql for {name:?}: {e:?}"))?;
    ql_dev.copy_from_host(&ql).map_err(|e| anyhow!("h2d ql for {name:?}: {e:?}"))?;
    let qh_dev = arena.alloc::<u8>(qh.len())
        .map_err(|e| anyhow!("arena alloc qh for {name:?}: {e:?}"))?;
    qh_dev.copy_from_host(&qh).map_err(|e| anyhow!("h2d qh for {name:?}: {e:?}"))?;
    let sc_dev = arena.alloc::<u8>(sc.len())
        .map_err(|e| anyhow!("arena alloc scales for {name:?}: {e:?}"))?;
    sc_dev.copy_from_host(&sc).map_err(|e| anyhow!("h2d scales for {name:?}: {e:?}"))?;
    let d_dev = arena.alloc::<u8>(d.len())
        .map_err(|e| anyhow!("arena alloc d for {name:?}: {e:?}"))?;
    d_dev.copy_from_host(&d).map_err(|e| anyhow!("h2d d for {name:?}: {e:?}"))?;

    crate::memtrace_alloc!(scope = "dflash_weights.q6k_soa", bytes = total, device = "gpu");
    Ok(DFlashProjWeight::Quant {
        dtype: 14,
        nrows,
        ncols,
        soa: Some(super::weights::KQuantSoa::Q6K {
            ql: ql_dev, qh: qh_dev, scales: sc_dev, d: d_dev,
        }),
        _arena: arena,
    })
}

/// Dequantize a full Q4_K tensor's raw packed bytes into a flat row-major
/// HOST `Vec<f32>`, block by block, using the pure-host reference decoder
/// (`laiath_model::reference::dequant::dequantize_q4_k`) already used
/// elsewhere in this crate for CPU-side embedding lookups
/// (`model/utils.rs::embed_lookup`). `ncols` must be a multiple of 256
/// (the caller checks this).
#[cfg(feature = "sycl")]
fn dequant_q4k_full_to_host_f32(bytes: &[u8], nrows: usize, ncols: usize) -> Vec<f32> {
    const BLOCK_BYTES: usize = 144;
    const BLOCK_ELEMS: usize = 256;
    let blocks_per_row = ncols / BLOCK_ELEMS;
    let mut out = vec![0.0f32; nrows * ncols];
    let mut tmp = [0.0_f64; BLOCK_ELEMS];
    for row in 0..nrows {
        for b in 0..blocks_per_row {
            let block_idx = row * blocks_per_row + b;
            let block = &bytes[block_idx * BLOCK_BYTES..(block_idx + 1) * BLOCK_BYTES];
            laiath_model::reference::dequant::dequantize_q4_k(block, &mut tmp);
            let dst = &mut out[row * ncols + b * BLOCK_ELEMS..row * ncols + (b + 1) * BLOCK_ELEMS];
            for i in 0..BLOCK_ELEMS {
                dst[i] = tmp[i] as f32;
            }
        }
    }
    out
}

/// Read + dequantize one of the selector's two Q4_K codebooks to HOST f32
/// (ADR-009 §4.5: `selector_pred_cb`/`selector_succ_cb` live on host RAM,
/// not VRAM, since the selector's 7-step loop is host-sequential). `vocab`
/// is the TARGET model's vocab size (caller-supplied), asserted against the
/// tensor's own element count per ADR-009 §5.4.
#[cfg(feature = "sycl")]
fn load_q4k_codebook_host_f32(
    gguf: &GgufFile,
    file: &mut File,
    name: &str,
    vocab: usize,
    rank: usize,
    counts: &mut Dflash2KindCounts,
) -> Result<Vec<f32>> {
    let (bytes, dtype, n_elements) = read_gguf_tensor_bytes(gguf, file, name)?;
    let kind = match dflash2_tensor_kind(dtype) {
        Some(k @ (Dflash2Kind::Bf16 | Dflash2Kind::Q4K)) => k,
        _ => bail!("gguf tensor {name:?} has dtype {dtype}; expected BF16 (30) or Q4_K (12)"),
    };
    if n_elements as usize != vocab * rank {
        bail!(
            "gguf tensor {name:?} has {n_elements} elements, expected vocab*rank={vocab}*{rank}={}",
            vocab * rank,
        );
    }
    counts.add(kind);
    if kind == Dflash2Kind::Bf16 {
        return Ok(bf16_le_bytes_to_f32(&bytes));
    }
    if rank % 256 != 0 {
        bail!("gguf tensor {name:?}: selector_rank={rank} not a multiple of 256 (Q4_K block size)");
    }
    Ok(dequant_q4k_full_to_host_f32(&bytes, vocab, rank))
}

/// Load one DFlash2 draft layer's tensors (ADR-009 §5.3/§5.4). `blk.{2,4}`
/// have Q6_K `attn_v`/`ffn_down`; every other projection on every layer is
/// Q4_K (A4/A22).
#[cfg(feature = "sycl")]
fn load_layer_gguf_dflash2(
    gguf: &GgufFile,
    file: &mut File,
    il: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    hidden: usize,
    intermediate: usize,
    conv_kernel_size: usize,
    conv_group_size: usize,
    gpu: &GpuDevice,
    counts: &mut Dflash2KindCounts,
) -> Result<DFlashLayerWeights> {
    let name = |suffix: &str| format!("blk.{il}.{suffix}");
    let q_out = n_heads * head_dim;
    let kv_out = n_kv_heads * head_dim;

    // ADR-011 Phase B: v_proj (attn_v) kept SOA-resident (or BF16-resident
    // for the original drafter); the dtype of the tensor picks the arm
    // (Q6_K on layers 2/4 of the Q4_K_M file, A4).
    let attn_v = load_proj_gguf_dflash2(gguf, file, &name("attn_v.weight"), kv_out, hidden, gpu, counts)?;
    // Phase A (ADR-011): down_proj (ffn_down), same dtype-driven arm.
    let ffn_down = load_proj_gguf_dflash2(gguf, file, &name("ffn_down.weight"), hidden, intermediate, gpu, counts)?;

    // ADR-009 §5.4 shape assertions: conv_proj out-dim ==
    // 2*conv_kernel_size*(hidden/conv_group_size); conv_base elems ==
    // 2*conv_kernel_size*hidden.
    let conv_proj_out = 2 * conv_kernel_size * (hidden / conv_group_size);
    let conv_base_elems = 2 * conv_kernel_size * hidden;

    let attn_conv_base = load_bf16_as_f32_gguf(gguf, file, &name("attn_conv_base"), gpu)?;
    if attn_conv_base.len() != conv_base_elems {
        bail!(
            "{:?} has {} elements, expected 2*conv_kernel_size*hidden={conv_base_elems}",
            name("attn_conv_base"), attn_conv_base.len(),
        );
    }
    let attn_conv_proj = load_bf16_or_q4k_dequant_gguf(
        gguf, file, &name("attn_conv_proj.weight"), conv_proj_out, hidden, gpu, counts,
    )?;

    let ffn_conv_base = load_bf16_as_f32_gguf(gguf, file, &name("ffn_conv_base"), gpu)?;
    if ffn_conv_base.len() != conv_base_elems {
        bail!(
            "{:?} has {} elements, expected 2*conv_kernel_size*hidden={conv_base_elems}",
            name("ffn_conv_base"), ffn_conv_base.len(),
        );
    }
    let ffn_conv_proj = load_bf16_or_q4k_dequant_gguf(
        gguf, file, &name("ffn_conv_proj.weight"), conv_proj_out, hidden, gpu, counts,
    )?;

    Ok(DFlashLayerWeights {
        input_norm:     load_bf16_as_f32_gguf(gguf, file, &name("attn_norm.weight"), gpu)?,
        post_attn_norm: load_bf16_as_f32_gguf(gguf, file, &name("ffn_norm.weight"), gpu)?,

        q_norm: load_bf16_as_f32_gguf(gguf, file, &name("attn_q_norm.weight"), gpu)?,
        k_norm: load_bf16_as_f32_gguf(gguf, file, &name("attn_k_norm.weight"), gpu)?,

        // ADR-011 Phase A (q/o/gate/up/down_proj) + Phase B (k_proj/v_proj,
        // and `fc` at the top level): every draft projection is kept Q4_K/Q6_K
        // SOA-resident instead of dequantized to BF16 at load.
        q_proj: load_proj_gguf_dflash2(gguf, file, &name("attn_q.weight"), q_out, hidden, gpu, counts)?,
        k_proj: load_proj_gguf_dflash2(gguf, file, &name("attn_k.weight"), kv_out, hidden, gpu, counts)?,
        v_proj: attn_v,
        // ADR-009 A9: o_proj is [hidden out, n_h*hd in] = [5120, 4096], NOT
        // mirroring dspark's [hidden, hidden] shape (R1 lives in the
        // forward pass's `run_proj` K-dim hardcode, task 8 -- not this loader).
        o_proj: load_proj_gguf_dflash2(gguf, file, &name("attn_output.weight"), hidden, q_out, gpu, counts)?,

        gate_proj: load_proj_gguf_dflash2(gguf, file, &name("ffn_gate.weight"), intermediate, hidden, gpu, counts)?,
        up_proj:   load_proj_gguf_dflash2(gguf, file, &name("ffn_up.weight"), intermediate, hidden, gpu, counts)?,
        down_proj: ffn_down,

        attn_conv_base: Some(attn_conv_base),
        attn_conv_proj: Some(attn_conv_proj),
        ffn_conv_base: Some(ffn_conv_base),
        ffn_conv_proj: Some(ffn_conv_proj),
    })
}

// ---------------------------------------------------------------------------
// Unit tests (pure, no GPU) — integration tests in tests/ directory.
// ---------------------------------------------------------------------------

/// DFlash2 tap rule: the GGUF `dflash.target_layers` values minus one (`saturating_sub(1)`), because the reference
/// reads HF `hidden_states` with offset 1; `tap_raw` (diagnostics knob `LAIATH_DFLASH2_TAP_RAW=1`) keeps them as is.
pub fn dflash2_tap_ids(raw: &[usize], tap_raw: bool) -> Vec<usize> {
    if tap_raw {
        raw.to_vec()
    } else {
        raw.iter().map(|&v| v.saturating_sub(1)).collect()
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use super::build_target_layer_ids;

    /// Tap rule: minus one by default (0 saturates), raw with the knob; positive control: the two differ.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_tap_ids_minus_one_and_raw() {
        let raw = [0usize, 3, 10, 20];
        assert_eq!(super::dflash2_tap_ids(&raw, false), vec![0, 2, 9, 19]);
        assert_eq!(super::dflash2_tap_ids(&raw, true), raw.to_vec());
        assert_ne!(super::dflash2_tap_ids(&raw, false), super::dflash2_tap_ids(&raw, true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_tensor_kind_table() {
        use super::{dflash2_check_elems, dflash2_tensor_kind, Dflash2Kind};
        assert_eq!(dflash2_tensor_kind(30), Some(Dflash2Kind::Bf16));
        assert_eq!(dflash2_tensor_kind(12), Some(Dflash2Kind::Q4K));
        assert_eq!(dflash2_tensor_kind(14), Some(Dflash2Kind::Q6K));
        for d in [0u32, 1, 8, 13, 15, 29, 31] {
            assert_eq!(dflash2_tensor_kind(d), None, "dtype {d}");
        }
        // shape check: exact ok, one short / one long refused, error names the tensor
        assert!(dflash2_check_elems("t.weight", 12, 3, 4).is_ok());
        for bad in [11u64, 13] {
            let e = dflash2_check_elems("t.weight", bad, 3, 4).unwrap_err().to_string();
            assert!(e.contains("\"t.weight\""), "{e}");
            assert!(e.contains(&format!("has {bad} elements; expected 3x4")), "{e}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bf16_le_bytes_to_f32_exact() {
        use super::bf16_le_bytes_to_f32;
        // 1.0 = 0x3F80, -2.5 = 0xC020, 0 = 0x0000, -0.0 = 0x8000, inf = 0x7F80
        let bits: [u16; 5] = [0x3F80, 0xC020, 0x0000, 0x8000, 0x7F80];
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let f = bf16_le_bytes_to_f32(&bytes);
        assert_eq!(f.len(), 5);
        assert_eq!(f[0], 1.0f32);
        assert_eq!(f[1], -2.5f32);
        assert_eq!(f[2].to_bits(), 0);
        assert_eq!(f[3].to_bits(), 0x8000_0000);
        assert_eq!(f[4], f32::INFINITY);
        // every pattern widens bit-exactly (shift by 16)
        let all: Vec<u8> = (0..=u16::MAX).flat_map(|b| b.to_le_bytes()).collect();
        for (i, v) in bf16_le_bytes_to_f32(&all).iter().enumerate() {
            assert_eq!(v.to_bits(), (i as u32) << 16, "pattern {i:#06x}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q8_0_soa_quant_roundtrip() {
        use super::quantize_bf16_to_q8_0_soa;
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let f = |b: u16| f32::from_bits((b as u32) << 16);
        let (nrows, ncols) = (64usize, 256usize);
        let mut st: u64 = 0x1234_5678_9abc_def0;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let w: Vec<u16> = (0..nrows * ncols).map(|_| bf(rnd() * 0.1)).collect();
        let (sc, q) = quantize_bf16_to_q8_0_soa(&w, nrows, ncols);
        assert_eq!(sc.len(), nrows * ncols / 32 * 2);
        assert_eq!(q.len(), nrows * ncols);
        let mut deq = vec![0f32; nrows * ncols];
        let mut max_err_over_d = 0f32;
        for b in 0..nrows * ncols / 32 {
            let d = half::f16::from_bits(u16::from_le_bytes([sc[2 * b], sc[2 * b + 1]])).to_f32();
            for i in 0..32 {
                let k = b * 32 + i;
                deq[k] = (q[k] as i8) as f32 * d;
                let err = (deq[k] - f(w[k])).abs();
                // fp16 rounding of d adds up to 127*2^-11 ~ 0.062 d on top of d/2.
                assert!(err <= d * 0.57 + 1e-7, "blk {b} el {i}: err {err} d {d}");
                if d > 0.0 { max_err_over_d = max_err_over_d.max(err / d); }
            }
        }
        // matvec rel-L2 vs bf16
        let x: Vec<f32> = (0..ncols).map(|_| rnd()).collect();
        let (mut num, mut den) = (0f64, 0f64);
        for r in 0..nrows {
            let (mut a, mut b) = (0f64, 0f64);
            for c in 0..ncols {
                a += (f(w[r * ncols + c]) * x[c]) as f64;
                b += (deq[r * ncols + c] * x[c]) as f64;
            }
            num += (a - b) * (a - b);
            den += a * a;
        }
        let rel_l2 = (num / den).sqrt();
        println!("Q8_0_SOA rows={nrows} cols={ncols} max_err_over_d={max_err_over_d} rel_l2={rel_l2}");
        assert!(rel_l2 < 1e-2);

        // hand-built 1-block case: amax 127*0.5 -> d = 0.5 exactly (fp16 exact)
        let mut blk = vec![bf(0.0); 32];
        blk[3] = bf(63.5);
        blk[7] = bf(-63.5);
        blk[9] = bf(1.0);
        let (sc, q) = quantize_bf16_to_q8_0_soa(&blk, 1, 32);
        assert_eq!(sc, half::f16::from_f32(0.5).to_bits().to_le_bytes().to_vec());
        assert_eq!(q[3] as i8, 127);
        assert_eq!(q[7] as i8, -127);
        assert_eq!(q[9] as i8, 2);
        assert_eq!(q[0], 0);

        // all-zero block
        let (sc, q) = quantize_bf16_to_q8_0_soa(&[bf(0.0); 32], 1, 32);
        assert_eq!(sc, vec![0u8, 0u8]);
        assert!(q.iter().all(|&v| v == 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching,dspark,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn target_layer_ids_qwen3_8b() {
        assert_eq!(build_target_layer_ids(36, 5), vec![1, 9, 17, 25, 33]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching,dspark,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn target_layer_ids_qwen3_35b_a3b() {
        assert_eq!(build_target_layer_ids(40, 5), vec![1, 10, 19, 28, 37]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching,dspark,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn target_layer_ids_single_draft_layer() {
        assert_eq!(build_target_layer_ids(36, 1), vec![18]);
        assert_eq!(build_target_layer_ids(40, 1), vec![20]);
    }

    // V02 / V03 (dspark-enable): tap convention + rope-dim resolution.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_tap_layers_on_full_attention() {
        let ids = [3usize, 11, 19, 27, 35];
        let minus_one: Vec<usize> = ids.iter().map(|i| i - 1).collect();
        let direct = super::dspark_tap_layers_are_fa(40, 4, &ids);
        let under = super::dspark_tap_layers_are_fa(40, 4, &minus_one);
        use std::io::Write;
        let mut out = std::io::stderr();
        let _ = writeln!(out, "DSPARK_TAPS_ON_FA {direct}/5");
        let _ = writeln!(out, "DSPARK_TAPS_UNDER_MINUS_ONE_ON_FA {under}/5");
        assert_eq!(direct, 5);
        assert_eq!(under, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn markov_w2_bound_matches_naive() {
        let (vocab, rank) = (64usize, 256usize);
        let mut s: u32 = 0x1234_5678;
        let mut w = Vec::with_capacity(vocab * rank);
        for r in 0..vocab {
            for _ in 0..rank {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let b: u16 = match r {
                    3 | 17 => 0,                                  // zero rows
                    5 => (s >> 16) as u16 & 0x007f,               // bf16 denormals (+)
                    9 => ((s >> 16) as u16 & 0x007f) | 0x8000,    // bf16 denormals (-)
                    _ => {
                        let v = ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2;
                        (v.to_bits() >> 16) as u16
                    }
                };
                w.push(b);
            }
        }
        let bound = super::markov_w2_bound(&w, vocab, rank, 1);
        assert_eq!(bound.len(), vocab);
        let mut max_ulp = 0i64;
        for r in 0..vocab {
            let mut ss = 0f64;
            for c in 0..rank {
                let x = f32::from_bits((w[r * rank + c] as u32) << 16) as f64;
                ss += x * x;
            }
            let naive = ss.sqrt() as f32;
            let ulp = (bound[r].to_bits() as i64 - naive.to_bits() as i64).abs();
            max_ulp = max_ulp.max(ulp);
            if r == 3 || r == 17 {
                assert_eq!(bound[r], 0.0);
            }
        }
        let blk = super::markov_w2_bound(&w, vocab, rank, 16);
        assert_eq!(blk.len(), vocab * 16);
        for r in 0..vocab {
            let sum: f64 = blk[r * 16..(r + 1) * 16].iter().map(|&x| x as f64).sum();
            assert!(sum * (1.0 + 1e-6) >= bound[r] as f64, "row {r}: blocks {sum} < full {}", bound[r]);
        }
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "MARKOV_BOUND rows={vocab} max_ulp={max_ulp}");
        assert!(max_ulp <= 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dspark,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_rope_dim_table() {
        use super::resolve_rope_dim as r;
        use std::io::Write;
        let show = |row: &str, v: anyhow::Result<usize>| {
            let mut out = std::io::stderr();
            let _ = match v {
                Ok(n) => writeln!(out, "ROPE_DIM {row}={n}"),
                Err(_) => writeln!(out, "ROPE_DIM {row}=BAIL"),
            };
        };
        assert_eq!(r(256, Some(256)).unwrap(), 256);
        assert_eq!(r(128, None).unwrap(), 128);
        assert_eq!(r(256, Some(64)).unwrap(), 64);
        assert!(r(128, Some(256)).is_err());
        assert!(r(128, Some(63)).is_err());
        assert!(r(128, Some(0)).is_err());
        show("minicpm_ckpt", r(256, Some(256)));
        show("gguf_no_keys", r(128, None));
        show("explicit_lt_head", r(256, Some(64)));
        show("base_gt_head", r(128, Some(256)));
        show("odd_dim", r(128, Some(63)));

        // JSON loader is untouched: a Qwen3.6-35B-A3B-shape config declaring
        // partial_rotary_factor 0.25 still rotates head_dim dims.
        let dir = std::env::temp_dir().join(format!("laiath_v03_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("config.json");
        std::fs::write(&p, r#"{"block_size":16,"num_hidden_layers":5,"num_target_layers":40,
            "hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,
            "intermediate_size":6144,"rms_norm_eps":1e-6,"rope_theta":10000000.0,
            "partial_rotary_factor":0.25,"max_position_embeddings":262144}"#).unwrap();
        let cfg = super::DFlashConfig::from_hf_config_json(&p).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let _ = writeln!(std::io::stderr(), "ROPE_DIM json_unchanged={}", cfg.rope_dim);
        assert_eq!(cfg.rope_dim, 256);
    }

    // ADR-009 §5.1/§5.2 `DFlashConfig::from_gguf_dflash2` tests. `sycl`-gated:
    // `GgufFile`/`GgufValue` are only imported into this module under that
    // feature (see the top-of-file `#[cfg(feature = "sycl")] use` block).
    #[cfg(feature = "sycl")]
    mod dflash2_config {
        use super::super::{DFlashConfig, GgufFile, GgufValue};
        use std::collections::HashMap;
        use std::path::PathBuf;

        /// Values confirmed live against the real DFlash2 GGUF (ADR-009 A6/A7).
        fn dflash2_metadata(causal: bool) -> HashMap<String, GgufValue> {
            let mut m = HashMap::new();
            m.insert("dflash.block_size".to_string(), GgufValue::U32(8));
            m.insert("dflash.block_count".to_string(), GgufValue::U32(5));
            m.insert("dflash.embedding_length".to_string(), GgufValue::U32(5120));
            m.insert("dflash.feed_forward_length".to_string(), GgufValue::U32(17408));
            m.insert("dflash.attention.head_count".to_string(), GgufValue::U32(32));
            m.insert("dflash.attention.head_count_kv".to_string(), GgufValue::U32(8));
            m.insert("dflash.attention.key_length".to_string(), GgufValue::U32(128));
            m.insert("dflash.attention.layer_norm_rms_epsilon".to_string(), GgufValue::F32(1e-6));
            m.insert("dflash.rope.freq_base".to_string(), GgufValue::F32(1e7));
            m.insert("dflash.context_length".to_string(), GgufValue::U32(262144));
            m.insert("dflash.target_layers".to_string(), GgufValue::Array(vec![
                GgufValue::U32(6), GgufValue::U32(20), GgufValue::U32(34),
                GgufValue::U32(48), GgufValue::U32(62),
            ]));
            m.insert("tokenizer.ggml.mask_token_id".to_string(), GgufValue::U32(248070));
            m.insert("dflash.conv_kernel_size".to_string(), GgufValue::U32(2));
            m.insert("dflash.conv_group_size".to_string(), GgufValue::U32(16));
            m.insert("dflash.selector_rank".to_string(), GgufValue::U32(256));
            m.insert("dflash.selector_top_k".to_string(), GgufValue::U32(16));
            m.insert("dflash.attention.sliding_window".to_string(), GgufValue::U32(2048));
            m.insert("dflash.attention.causal".to_string(), GgufValue::Bool(causal));
            m
        }

        fn fake_gguf(metadata: HashMap<String, GgufValue>) -> GgufFile {
            GgufFile {
                path: PathBuf::new(),
                version: 3,
                metadata,
                tensors: Vec::new(),
                tensor_map: HashMap::new(),
                data_offset: 0,
                alignment: 32,
                shards: Vec::new(),
            }
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn from_gguf_dflash2_parses_dflash_keys() {
            let gguf = fake_gguf(dflash2_metadata(false));
            let cfg = DFlashConfig::from_gguf_dflash2(&gguf).expect("parse should succeed");

            assert_eq!(cfg.block_size, 8);
            assert_eq!(cfg.n_hidden_layers, 5);
            assert_eq!(cfg.hidden_size, 5120);
            assert_eq!(cfg.intermediate_size, 17408);
            assert_eq!(cfg.n_heads, 32);
            assert_eq!(cfg.n_kv_heads, 8);
            assert_eq!(cfg.head_dim, 128);
            assert_eq!(cfg.rms_eps, 1e-6);
            assert_eq!(cfg.rope_theta, 1e7);
            assert_eq!(cfg.max_position, 262144);
            // The offset-by-1 correction (ADR-009 A10): raw GGUF [6,20,34,48,62]
            // must become the stored [5,19,33,47,61], NOT the raw values.
            assert_eq!(cfg.target_layer_ids, Some(vec![5, 19, 33, 47, 61]));
            assert_eq!(cfg.mask_token_id, Some(248070));
            assert_eq!(cfg.conv_kernel_size, Some(2));
            assert_eq!(cfg.conv_group_size, Some(16));
            assert_eq!(cfg.selector_rank, Some(256));
            assert_eq!(cfg.selector_top_k, Some(16));
            assert_eq!(cfg.sliding_window, Some(2048));
            assert_eq!(cfg.is_causal, Some(false));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn from_gguf_dflash2_accepts_causal_true() {
            let gguf = fake_gguf(dflash2_metadata(true));
            let cfg = DFlashConfig::from_gguf_dflash2(&gguf)
                .expect("causal=true must be accepted");
            assert_eq!(cfg.is_causal, Some(true));
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::{
        build_markov_w2_bound_gpu, load_bf16_as_f32_gpu, load_bf16_gpu, markov_w2_bound,
        DFlashConfig, DFlashProjWeight, DFlashWeights,
    };
    use crate::model::safetensors::SafetensorsIndex;
    use laiath_kernels::gpu::{DeviceArena, GpuDevice};
    use std::path::PathBuf;

    const FULL_CFG: &str = r#"{"block_size":16,"num_hidden_layers":5,"num_target_layers":40,
        "hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,
        "intermediate_size":6144,"rms_norm_eps":1e-6,"max_position_embeddings":4096}"#;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("laiath_dflash_cov_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Writes a safetensors file: 8-byte LE header length, JSON header, data.
    fn write_st(path: &std::path::Path, header: &str, data: &[u8]) {
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        b.extend_from_slice(data);
        std::fs::write(path, b).unwrap();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash_proj_weight_variants_accessors() {
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let bf = DFlashProjWeight::Bf16(gpu.alloc::<u16>(6).expect("alloc"));
        assert_eq!(bf.elem_count(), 6);
        assert!(!bf.is_soa_resident());
        assert_eq!(bf.as_bf16().map(|b| b.len()), Some(6));
        assert_eq!(bf.quant_dtype(), None);

        let q = DFlashProjWeight::Quant {
            dtype: 12, nrows: 4, ncols: 256, soa: None,
            _arena: DeviceArena::new(&gpu, 256).expect("arena"),
        };
        assert_eq!(q.elem_count(), 1024);
        assert!(q.is_soa_resident());
        assert!(q.as_bf16().is_none());
        assert_eq!(q.quant_dtype(), Some(12));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_hf_config_json_parses_nested_dspark_fields() {
        let dir = scratch("nested");
        let p = dir.join("config.json");
        std::fs::write(&p, r#"{"block_size":16,"num_hidden_layers":5,"num_target_layers":40,
            "hidden_size":2048,"num_attention_heads":16,"num_key_value_heads":2,
            "intermediate_size":6144,"rms_norm_eps":1e-6,"max_position_embeddings":4096,
            "dflash_config":{"target_layer_ids":[1,3,5],"markov_rank":8,"mask_token_id":99},
            "rope_parameters":{"rope_theta":1000000.0,"rope_type":"yarn","factor":4.0,
                "original_max_position_embeddings":1024}}"#).unwrap();
        let c = DFlashConfig::from_hf_config_json(&p).unwrap();
        assert_eq!(c.target_layer_ids, Some(vec![1, 3, 5]));
        assert_eq!(c.markov_rank, Some(8));
        assert_eq!(c.mask_token_id, Some(99));
        assert_eq!(c.rope_theta, 1_000_000.0);
        assert_eq!(c.rope_scaling_type.as_deref(), Some("yarn"));
        assert_eq!(c.rope_scaling_factor, Some(4.0));
        assert_eq!(c.rope_scaling_original_max_position, Some(1024));
        assert_eq!(c.head_dim, 2048 / 16);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_hf_config_json_missing_field_errs() {
        let dir = scratch("missing");
        let err = |name: &str, body: &str| -> String {
            let p = dir.join(name);
            std::fs::write(&p, body).unwrap();
            format!("{:#}", DFlashConfig::from_hf_config_json(&p).err().expect("must fail"))
        };
        let e = format!("{:#}",
            DFlashConfig::from_hf_config_json(dir.join("absent.json")).err().expect("must fail"));
        assert!(e.contains("reading DFlash config.json"), "{e}");
        assert!(err("bad.json", "{not json").contains("parsing DFlash config.json"));
        assert!(err("arr.json", "[1,2]").contains("not a JSON object"));
        let e = err("nobs.json", &FULL_CFG.replace("\"block_size\":16,", ""));
        assert!(e.contains("missing numeric field `block_size`"), "{e}");
        let e = err("noeps.json", &FULL_CFG.replace("\"rms_norm_eps\":1e-6,", ""));
        assert!(e.contains("missing float field `rms_norm_eps`"), "{e}");
        // Neither top-level nor nested rope_theta.
        let e = err("norope.json", FULL_CFG);
        assert!(e.contains("missing float field `rope_theta`"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_bf16_gpu_and_f32_norm_roundtrip() {
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let dir = scratch("st");
        // w: BF16 [4] (8 B) | nb: BF16 [2] (4 B) | nf: F32 [2] (8 B) | h: F16 [2] (4 B)
        let hdr = r#"{"w":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},
            "nb":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]},
            "nf":{"dtype":"F32","shape":[2],"data_offsets":[12,20]},
            "h":{"dtype":"F16","shape":[2],"data_offsets":[20,24]}}"#;
        let mut data = Vec::new();
        for v in [0x3f80u16, 0x4000, 0x4040, 0x4080] { data.extend_from_slice(&v.to_le_bytes()); }
        for v in [0x3f80u16, 0x4000] { data.extend_from_slice(&v.to_le_bytes()); }
        for v in [1.5f32, -2.0] { data.extend_from_slice(&v.to_le_bytes()); }
        data.extend_from_slice(&[0u8; 4]);
        let p = dir.join("t.safetensors");
        write_st(&p, hdr, &data);
        let mut idx = SafetensorsIndex::load_single(&p).unwrap();

        let w = load_bf16_gpu(&mut idx, "w", &gpu).unwrap();
        let mut got = vec![0u16; 4];
        w.copy_to_host(&mut got).unwrap();
        assert_eq!(got, vec![0x3f80, 0x4000, 0x4040, 0x4080]);
        assert!(load_bf16_gpu(&mut idx, "absent", &gpu).is_err());
        assert!(load_bf16_gpu(&mut idx, "nf", &gpu).is_err(), "F32 tensor is not BF16");

        for (name, want) in [("nb", vec![1.0f32, 2.0]), ("nf", vec![1.5, -2.0])] {
            let b = load_bf16_as_f32_gpu(&mut idx, name, &gpu).unwrap();
            let mut g = vec![0f32; 2];
            b.copy_to_host(&mut g).unwrap();
            assert_eq!(g, want, "{name}");
        }
        let e = format!("{:#}", load_bf16_as_f32_gpu(&mut idx, "h", &gpu).err().expect("F16 must fail"));
        assert!(e.contains("expected BF16 or F32"), "{e}");
        let e = format!("{:#}", load_bf16_as_f32_gpu(&mut idx, "absent", &gpu).err().expect("must fail"));
        assert!(e.contains("not found"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn build_markov_w2_bound_gpu_none_and_some() {
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        assert!(build_markov_w2_bound_gpu(None, 2, 2, &gpu).unwrap().is_none());
        // vocab 2, rank 2: rows [3,4] and [0,0] in bf16.
        let host = [0x4040u16, 0x4080, 0, 0];
        let w2 = gpu.alloc::<u16>(4).expect("alloc");
        w2.copy_from_host(&host).unwrap();
        let b = build_markov_w2_bound_gpu(Some(&w2), 2, 2, &gpu).unwrap().expect("Some");
        let want = markov_w2_bound(&host, 2, 2, 1);
        assert_eq!(want, vec![5.0, 0.0]);
        let mut got = vec![9f32; want.len()];
        b.copy_to_host(&mut got).unwrap();
        assert_eq!(got, want);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_from_safetensors_missing_shard_errs() {
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let dir = scratch("noshard");
        std::fs::write(
            dir.join("config.json"),
            FULL_CFG.replace("\"max_position_embeddings\":4096", "\"max_position_embeddings\":4096,\"rope_theta\":10000.0"),
        ).unwrap();
        let e = format!("{:#}", DFlashWeights::load_from_safetensors(&dir, 32, &gpu)
            .err().expect("must fail without a shard"));
        assert!(e.contains("neither"), "{e}");
    }
}
