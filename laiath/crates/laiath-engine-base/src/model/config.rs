// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Declarative, GGUF-derived model configuration. One source of truth for the
//! numerical and structural constants that used to be hardcoded in forward.rs
//! (`n_qk_heads = 16`, `theta_base = 10_000_000.0`, `qkv_dim = 8192`, `n_rot = 64`,
//! `s_k = 128`, `intermediate_size = 512`, ...) and scattered across three copies
//! of `read_model_params` / layer-load code in weights.rs.
//!
//! Adding a new model should come down to (a) teaching `ModelConfig::from_gguf`
//! how to recognise the architecture's metadata keys, and (b) populating the
//! right sub-config (`gdn`, `moe`, `rope`). No core forward logic should need
//! to change for simple shape/dtype variants.
//!
//! Design:
//!   * Everything keyed as `{arch}.<k>` in GGUF metadata flows into this struct.
//!   * Optional sub-configs (`gdn`, `moe`) are `Option<_>` so non-GDN / non-MoE
//!     architectures don't pay the cost and don't conflate keys.
//!   * Call sites that previously inlined a hardcoded constant read from this
//!     struct instead. `ModelWeights` holds a `config: ModelConfig` and
//!     forwards the common fields (`hidden_size`, `n_heads`, ...) for source
//!     compatibility with existing code until everything migrates.

use anyhow::{bail, Context, Result};

use crate::model::gguf::{GgufFile, GgufValue};
use crate::model::weights::LayerType;
use crate::spec_decode::request_kind::{request_kind_ar_reason, spec_route_line_reason};

/// Peer architecture tag.
///
/// PR-1 of the peer-arch decompose epic (issue #643) introduces this enum
/// as the typed counterpart to the legacy `ModelConfig.arch: String` field.
/// In PR-1 it is structurally a tag (no typed payload) so the call sites
/// can migrate from stringly compares to `match arch { ... }` without
/// also lifting Qwen-specific knobs out of `ModelConfig`. PR-1b will fold
/// `head_dim` / `n_kv_heads` / `fa_layer_interval` into a typed
/// `Qwen35MoeConfig` payload analogous to the existing `Gemma4Config`.
///
/// Adding a third arch should be: register a new enum variant + register
/// it on `ModelConfig::arch_tag()` + implement the four `Arch*` traits in
/// `arches/<name>/`. No edits to existing `Qwen35Moe` / `Gemma4` arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    /// Qwen 3.5 / 3.6 MoE family (`general.architecture == "qwen35moe"`).
    Qwen35Moe,
    /// Qwen 3.8-27B dense-FFN GDN hybrid, the dense sibling of
    /// [`Self::Qwen35Moe`] (`general.architecture == "qwen35"`, no `moe`
    /// suffix). See ADR-007. Kept as its own variant (rather than a
    /// runtime `moe.is_some()` check on `Qwen35Moe`) so `arch_tag()`
    /// never reports a MoE tag for a zero-expert model.
    Qwen35Dense,
    /// Gemma 4 26B-A4B-it (`general.architecture == "gemma4"`).
    Gemma4,
    /// MiniCPM5-15B-A2.5B MoE (`general.architecture == "minicpm5"`): sigmoid
    /// router with bias, gated full attention on every layer, dense block 0.
    MiniCpm5,
    /// Dense all-full-attention Llama-style decoder (`general.architecture == "llama"`),
    /// e.g. MiniCPM5-2B: no GDN, no MoE, adjacent-pair RoPE.
    Llama,
    /// Qwen3.8 Flash-Next (`general.architecture == "qwen4exp"`): 512 x 640
    /// experts top-10 + shared expert, GDN 48 v-heads / 16 groups, layer
    /// pattern (GDN GDN GDN FA) x 12. A peer arch, not a qwen35moe flag.
    Qwen4Exp,
    /// Qwen4-35B-A3B (`general.architecture == "qwen4exp"` plus the fused GDN
    /// role tensor `blk.0.attn_qkv_gate.weight`). A separate path from
    /// [`Self::Qwen4Exp`]; only [`ModelArch::from_gguf`] yields it, never
    /// `from_arch_str`.
    Qwen4Moe,
    /// Inkling-2 mini (`general.architecture == "inkling2_loop"`): 24 physical
    /// layers, layers 6..18 applied in a loop, NVFP4 128-expert MoE, no RoPE.
    Inkling2Loop,
    /// Muse-Glimmer 1.5 30B (`general.architecture == "muse-glimmer"`): 52 dense-attention
    /// layers, sliding window 2048 with every 4th layer global and position-free (NoPE),
    /// sandwich norms, sigmoid attention gate, IQ3_XXS weights.
    MuseGlimmer,
    /// Architecture not yet onboarded onto the peer-arch enum. Carries the
    /// raw `general.architecture` string so existing string-keyed dispatch
    /// (chat template, blessed template hashes, etc.) can still resolve.
    Other,
}

impl ModelArch {
    /// Resolve a `general.architecture` string to a peer-arch tag.
    pub fn from_arch_str(arch: &str) -> Self {
        match arch {
            "qwen35moe" => ModelArch::Qwen35Moe,
            "qwen35" => ModelArch::Qwen35Dense,
            "gemma4" => ModelArch::Gemma4,
            "minicpm5" => ModelArch::MiniCpm5,
            "llama" => ModelArch::Llama,
            "qwen4exp" => ModelArch::Qwen4Exp,
            "inkling2_loop" => ModelArch::Inkling2Loop,
            "muse-glimmer" => ModelArch::MuseGlimmer,
            _ => ModelArch::Other,
        }
    }

    /// Load-time arch resolution: `from_arch_str` on `general.architecture`, with
    /// `qwen4exp` + the fused role tensor `blk.0.attn_qkv_gate.weight` resolving to
    /// [`ModelArch::Qwen4Moe`] (Flash Next has no such tensor and stays `Qwen4Exp`).
    pub fn from_gguf(gguf: &GgufFile) -> ModelArch {
        let arch = ModelArch::from_arch_str(gguf.get_str("general.architecture").unwrap_or(""));
        if arch == ModelArch::Qwen4Exp
            && gguf.tensor_info("blk.0.attn_qkv_gate.weight").is_some()
        {
            ModelArch::Qwen4Moe
        } else {
            arch
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,        // general.architecture — "qwen35moe", "llama3", ...
    pub name: String,        // general.name (human-readable label)

    pub hidden_size: usize,
    pub n_layers: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,

    // Full-attention block dims (always present — even GDN hybrids have some FA layers).
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,

    // Layer-structure config. For hybrids the FA layer positions come from
    // `{arch}.full_attention_interval` (FA at layers where (i+1) % interval == 0).
    pub fa_layer_interval: Option<u32>,
    pub layer_types: Vec<LayerType>,

    /// `{arch}.attention.causal == false` in the GGUF ("Instant" models, e.g.
    /// the v1.1 Instant decision models): prompt tokens attend to the WHOLE prompt in the
    /// full-attention layers (GDN layers stay causal; decode is unaffected). Needs a
    /// whole-prompt prefill and no prefix reuse.
    /// `LAIATH_FORCE_CAUSAL_PROMPT=1` overrides it back to causal for A/B debugging.
    pub prompt_bidirectional: bool,

    // RoPE parameters (common to all rotary-position models).
    pub rope: RopeArms,

    // Architecture-specific sub-configs.
    pub gdn: Option<GdnConfig>,
    pub moe: Option<MoeConfig>,
    pub gemma4: Option<Gemma4Config>,
    /// Inkling-2 sub-config (`Some` only for `ModelArch::Inkling2Loop`).
    pub inkling2: Option<super::arch::inkling2_loop::config::Inkling2Config>,
    /// Muse-Glimmer sub-config (`Some` only for `ModelArch::MuseGlimmer`).
    pub muse_glimmer: Option<MuseGlimmerConfig>,

    // Index of the embedded NextN/MTP head block, when the GGUF embeds one as a
    // trailing `blk.<N>.nextn.*` block (Qwen3.6 UD-* packaging). This block is
    // excluded from `n_layers` (it is NOT a decoder layer), but its weights stay
    // in the GGUF tensor map and can be loaded online by `model::mtp` for
    // self-speculative decode (#621). `None` when no embedded NextN block exists
    // (e.g. Qwen3.5, which shipped the MTP head in a separate GGUF).
    pub mtp_block_idx: Option<usize>,

    /// `{arch}.expert_weights_scale` (MiniCPM5: 3.66). Routed-expert weights are
    /// renormalised then multiplied by this. `1.0` for archs that do not read it.
    pub expert_weights_scale: f32,
    /// `{arch}.expert_gating_func == 2` (sigmoid router, MiniCPM5). `false` = softmax.
    pub expert_gating_sigmoid: bool,
    /// `{arch}.leading_dense_block_count` (MiniCPM5: 1, block 0 is a dense FFN).
    /// `0` for archs that do not read it.
    pub leading_dense_blocks: usize,
    /// `{arch}.feed_forward_length`: FFN width of the leading dense blocks (MiniCPM5: 8192).
    /// `0` when `leading_dense_blocks == 0`.
    pub dense_ffn_intermediate: usize,
    /// Set by `from_gguf` when the load-time discriminator picks an arch that
    /// `from_arch_str(&arch)` cannot yield (`Qwen4Moe`). `None` otherwise.
    pub arch_override: Option<ModelArch>,
    /// `prism.hadamard.*` activation-rotation spec (Ternary Bonsai). `None` when the GGUF
    /// has no `prism.hadamard.version`: every other model keeps the unrotated path (DA-3).
    pub hadamard: Option<super::hadamard::RotationSpec>,
}

/// Epsilon of the Muse-Glimmer post-attention / post-FFN norms: the HF config key
/// `post_norm_eps` (1e-8). The GGUF carries only the pre-norm epsilon, so this is
/// an arch constant.
pub const MUSE_GLIMMER_POST_NORM_EPS: f32 = 1e-8;

/// Muse-Glimmer per-arch parameters parsed from the GGUF header.
#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    /// `attention.sliding_window` (2048).
    pub sliding_window: usize,
    /// Per layer: `true` = global (full, position-free) attention. The
    /// `attention.sliding_window_pattern` entry is `false` for these layers.
    pub layer_global: Vec<bool>,
    /// RoPE base of the sliding layers (`rope.freq_base_swa`, else `rope.freq_base`).
    /// Global layers never read `rope.freq_base`: they carry no RoPE.
    pub rope_theta: f32,
    /// `{arch}.logit_scale`: multiplier on the output logits.
    pub logit_scale: f32,
    /// `{arch}.final_logit_softcapping` (0.0 = absent).
    pub final_softcap: f32,
    /// Pre-norm epsilon (`attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    /// Epsilon of the post-attention / post-FFN norms ([`MUSE_GLIMMER_POST_NORM_EPS`]).
    pub post_norm_eps: f32,
}

impl MuseGlimmerConfig {
    fn from_gguf(gguf: &GgufFile, n_layers: usize) -> Result<Self> {
        let key = |s: &str| format!("muse-glimmer.{s}");
        let pat = gguf
            .metadata
            .get(&key("attention.sliding_window_pattern"))
            .and_then(|v| v.as_bool_array())
            .with_context(|| {
                format!(
                    "muse-glimmer: missing or non-bool-array KV {}",
                    key("attention.sliding_window_pattern")
                )
            })?;
        if pat.len() != n_layers {
            bail!(
                "muse-glimmer: sliding_window_pattern has {} entries, block_count is {n_layers}",
                pat.len()
            );
        }
        let opt_f32 = |s: &str| gguf.metadata.get(&key(s)).and_then(|v| v.as_f32());
        let logit_scale = opt_f32("logit_scale")
            .with_context(|| format!("muse-glimmer: missing or non-float KV {}", key("logit_scale")))?;
        Ok(Self {
            sliding_window: gguf
                .get_u32(&key("attention.sliding_window"))
                .context("muse-glimmer: missing attention.sliding_window")? as usize,
            layer_global: pat.iter().map(|swa| !*swa).collect(),
            rope_theta: opt_f32("rope.freq_base_swa")
                .or_else(|| opt_f32("rope.freq_base"))
                .unwrap_or(500_000.0),
            logit_scale,
            final_softcap: opt_f32("final_logit_softcapping").unwrap_or(0.0),
            rms_eps: opt_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            post_norm_eps: MUSE_GLIMMER_POST_NORM_EPS,
        })
    }
}

/// Rotary position embedding parameters for one layer-type arm.
///
/// `theta_base` is the RoPE base frequency (often `freq_base` in GGUF
/// metadata). `dim_count` is the number of head dimensions that get
/// rotated (the "n_rot" parameter in the kernel signature). For full
/// rotation `dim_count == head_dim`; partial RoPE (Gemma 4 FA layers)
/// uses `dim_count < head_dim`.
#[derive(Debug, Clone, Copy)]
pub struct RopeParams {
    pub theta_base: f32,
    pub dim_count: usize,
    /// M-RoPE (multi-axis RoPE) frequency-slot split `[T, H, W]` slot
    /// counts (Qwen3.5/3.6-VL: `[11, 11, 10]`, summing to the 32 rotary
    /// frequency slots implied by `dim_count / 2 = 32`). `None` = 1D RoPE
    /// (Gemma4 / `Other`). Sourced from the GGUF's own
    /// `{arch}.rope.dimension_sections` array when present, falling back
    /// to the hardcoded `QWEN35_VL_MROPE_SECTION` checkpoint constant
    /// (mirroring the existing precedent of Gemma4's hardcoded
    /// `partial_rotary_factor = 0.25` fallback, this same file, FA arm
    /// construction below) for checkpoints lacking the key.
    pub mrope_section: Option<[usize; 3]>,
}

/// Qwen3.5/3.6-VL M-RoPE constants (Phase 3, image-support epic).
///
/// Also present in the GGUF's own `{arch}.rope.dimension_sections` array
/// (confirmed present as `[11, 11, 10, 0]` on both the qwen35moe and qwen35
/// GGUFs on disk — `ModelConfig::from_gguf` prefers that key and only falls
/// back to this hardcoded constant for checkpoints lacking it). Matches the
/// checkpoint's `config.json` (`Qwen3.6-35B-A3B/config.json:7-97`):
/// `rope_parameters = {mrope_section: [11,11,10], mrope_interleaved: true,
/// rope_theta: 10000000}`, `image_token_id = 248056`, `spatial_merge_size =
/// 2`. `11 + 11 + 10 == 32` matches the 32 rotary frequency slots
/// (`dim_count / 2` with `dim_count = 64`).
pub const QWEN35_VL_MROPE_SECTION: [usize; 3] = [11, 11, 10];
/// `mrope_interleaved` governs which position axis feeds each frequency
/// slot (see [`super::forward::qwen::mrope::axis_of_slot`]); it does NOT
/// change the GPT-NeoX split-half dimension pairing LAIATH's
/// `laiath_rope_neox` kernel already uses. Qwen3.5/3.6-VL always sets
/// this `true`; there is no non-interleaved variant to support, so it is
/// not modeled as a field — this constant documents the checkpoint fact.
pub const QWEN35_VL_MROPE_INTERLEAVED: bool = true;
/// Token id that marks an image-patch position in `input_ids` (used by
/// [`super::forward::qwen::mrope::compute_mrope_position_ids`] to find
/// image runs).
pub const QWEN35_VL_IMAGE_TOKEN_ID: u32 = 248056;
/// Token id of `<|video_pad|>` (one per post-merge video ViT output row).
pub const QWEN35_VL_VIDEO_TOKEN_ID: u32 = 248057;
/// Token id of `<|vision_start|>`.
pub const QWEN35_VL_VISION_START_TOKEN_ID: u32 = 248053;
/// Token id of `<|vision_end|>`.
pub const QWEN35_VL_VISION_END_TOKEN_ID: u32 = 248054;
/// Vision-tower patch-merge factor (divides both H and W of
/// `image_grid_thw` before deriving M-RoPE height/width position ids).
pub const QWEN35_VL_SPATIAL_MERGE_SIZE: u32 = 2;

/// Per-layer-type RoPE configuration.
///
/// Models with a single uniform RoPE (Qwen3.5/3.6, Llama, ...) populate
/// only `fa` and leave `swa = None`. Hybrid models with distinct RoPE
/// for sliding-window vs full-attention layers (Gemma 4) populate both.
///
/// Use `for_layer(layer_type)` to fetch the right params. For Qwen
/// archs the per-layer call returns the same `fa` arm regardless of
/// `LayerType` (FullAttention / Gdn both fall back to `fa`).
#[derive(Debug, Clone, Copy)]
pub struct RopeArms {
    /// Parameters for FullAttention (and GDN) layers.
    pub fa: RopeParams,
    /// Parameters for SlidingWindow layers, when distinct from `fa`.
    /// `None` for archs without SWA layers.
    pub swa: Option<RopeParams>,
}

impl RopeArms {
    /// Construct from a single (theta_base, dim_count) pair when the model
    /// uses one uniform RoPE config across all layers (Qwen3.5/3.6 etc.).
    pub fn uniform(theta_base: f32, dim_count: usize) -> Self {
        Self {
            fa: RopeParams { theta_base, dim_count, mrope_section: None },
            swa: None,
        }
    }

    /// Pick the right params for a given layer.
    /// SWA layers require `swa` to be populated; panicking is the right
    /// behavior for a misconfigured model (caught at load time).
    pub fn for_layer(&self, lt: laiath_cache::LayerType) -> RopeParams {
        match lt {
            laiath_cache::LayerType::SlidingWindow => self
                .swa
                .expect("SlidingWindow layer requires `swa` RopeParams"),
            laiath_cache::LayerType::FullAttention | laiath_cache::LayerType::Gdn => self.fa,
        }
    }
}

// `RopeConfig` (the pre-refactor name) was a flat
// `{theta_base, dim_count}` struct. The new `RopeArms` is structurally
// different — callsites that previously read `weights.config.rope.theta_base`
// must now call `weights.config.rope.for_layer(layer_type).theta_base`.
// No type alias is exposed because the field shapes differ; the rename
// is intentional to force every callsite through the per-layer accessor.

#[derive(Debug, Clone, Copy)]
pub struct GdnConfig {
    pub n_qk_heads: usize,    // {arch}.ssm.group_count      (16); == group_count
    pub n_v_heads: usize,     // {arch}.ssm.time_step_rank  (32 in Qwen3.5/3.6)
    pub s_k: usize,           // {arch}.ssm.state_size       (128)
    pub s_v: usize,           // same key
    pub conv_kernel: usize,   // {arch}.ssm.conv_kernel      (4)
    pub inner_size: usize,    // {arch}.ssm.inner_size       (4096 in Qwen3.5/3.6)
    pub group_count: usize,   // {arch}.ssm.group_count      (16)
}

impl GdnConfig {
    /// Combined QKV tensor output width: `2*n_qk_heads*s_k + n_v_heads*s_v`
    /// (= 8192 for Qwen3.5/3.6).
    pub fn qkv_dim(&self) -> usize {
        2 * self.n_qk_heads * self.s_k + self.n_v_heads * self.s_v
    }
    /// Gate / V output width: `n_v_heads * s_v` (= 4096).
    pub fn v_dim(&self) -> usize { self.n_v_heads * self.s_v }
    /// Full SSM state size per layer (stored in GPU buffers).
    pub fn state_size(&self) -> usize { self.n_v_heads * self.s_k * self.s_v }
}

/// Interpretation of `{arch}.attention.causal`: only an explicit `false` makes the prompt
/// bidirectional (an absent key or `true` = causal, as for every model before the Instant decision models);
/// `force_causal` (`LAIATH_FORCE_CAUSAL_PROMPT=1`) wins for A/B debugging.
fn prompt_bidirectional_from_gguf(v: Option<&GgufValue>, force_causal: bool) -> bool {
    matches!(v, Some(GgufValue::Bool(false))) && !force_causal
}

impl ModelConfig {
    /// Sign vector for the inverse rotation of the gathered `token_embd` row, when the
    /// model carries a rotation spec that lists `token_embd.weight` in its inverse set.
    pub fn embed_inverse_signs(&self) -> Option<&[f32]> {
        self.hadamard.as_ref()?.inverse_signs("token_embd.weight", self.hidden_size)
    }

    /// GDN geometry for `laiath_cache::cache::Session::new`/`new_paged`,
    /// derived from this model's real config. Returns
    /// `laiath_cache::cache::GdnGeometry::NONE` for architectures with no
    /// GDN layers (e.g. Gemma 4).
    pub fn gdn_geometry(&self) -> laiath_cache::cache::GdnGeometry {
        match &self.gdn {
            Some(g) => laiath_cache::cache::GdnGeometry {
                n_v_heads: g.n_v_heads,
                s_k: g.s_k,
                s_v: g.s_v,
                qkv_dim: g.qkv_dim(),
                conv_kernel_size: g.conv_kernel,
            },
            None => laiath_cache::cache::GdnGeometry::NONE,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MoeConfig {
    pub n_experts: usize,         // {arch}.expert_count                    (256)
    pub n_experts_used: usize,    // {arch}.expert_used_count               (8)
    pub intermediate_size: usize, // {arch}.expert_feed_forward_length      (512)
    pub shared_intermediate: usize, // {arch}.expert_shared_feed_forward_length (512)
}

/// MoE routing variants supported by the engine.
///
/// `TopkThenSoftmax` is the Qwen3.5/3.6 pattern: pick top-k by raw
/// logit, softmax over the top-k weights only. `SoftmaxThenTopkRenorm`
/// is the Gemma 4 pattern: softmax over ALL experts, take top-k of
/// the softmaxed weights, renormalize the surviving weights to sum
/// to 1. The two are not mathematically equivalent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeRoutingKind {
    TopkThenSoftmax,
    SoftmaxThenTopkRenorm,
}

/// Architecture-specific config for Gemma 4 (MoE variant — 26B-A4B / 27B-A6B).
///
/// Captures the deltas vs. Qwen3.6 that the forward path needs at runtime:
/// hybrid SWA+FA stack (different head shapes per layer-type), per-layer
/// RoPE base, parallel dense-MLP+MoE topology, per-layer learned scalar
/// at each layer's output, final-logit softcap, Gemma's distinct MoE
/// routing math.
///
/// Tensor-name mapping for the loader and the per-layer KV head shapes
/// are populated from the GGUF's per-layer arrays
/// (`gemma4.attention.head_count_kv`,
/// `gemma4.attention.sliding_window_pattern`).
#[derive(Debug, Clone)]
pub struct Gemma4Config {
    /// SWA window size in tokens (gemma4.attention.sliding_window). 1024 in 26B-A4B.
    pub sliding_window: usize,
    /// Per-layer SWA pattern (true = SWA, false = FA). Length == n_layers.
    /// Sourced from `gemma4.attention.sliding_window_pattern`.
    pub layer_swa_pattern: Vec<bool>,
    /// FA layer head_dim (gemma4.attention.key_length). 512 in 26B-A4B.
    pub fa_head_dim: usize,
    /// SWA layer head_dim (gemma4.attention.key_length_swa). 256 in 26B-A4B.
    pub swa_head_dim: usize,
    /// FA layer num_kv_heads (from gemma4.attention.head_count_kv array on FA index).
    pub fa_kv_heads: usize,
    /// SWA layer num_kv_heads (same array on SWA index).
    pub swa_kv_heads: usize,
    /// Final logit softcap value (gemma4.final_logit_softcapping). 30.0 in 26B-A4B.
    /// Applied as `logits = softcap * tanh(logits / softcap)`.
    pub final_logit_softcap: f32,
    /// Always-on dense MLP intermediate size (gemma4.feed_forward_length). 2112.
    pub dense_mlp_intermediate: usize,
    /// Whether the MoE branch runs in parallel with the dense MLP.
    /// True for 26B-A4B (every layer); leave configurable for forward-compat.
    pub enable_moe_block: bool,
    /// MoE routing math: Gemma 4 uses SoftmaxThenTopkRenorm.
    pub moe_routing: MoeRoutingKind,
    /// Whether per-layer learned scalar (`blk.{i}.layer_output_scale.weight`)
    /// is present. True for all 30 layers in 26B-A4B.
    pub layer_scalar_present: bool,
}

/// Llama geometry gate: the HD 128 prefill K1 takes no head_dim argument and the
/// decode K2 is the GQA 8:1 v2_lgrf kernel, so only the validated MiniCPM5-2B
/// geometry is admitted. Widening it is a kernel-validation task.
fn llama_geometry_gate(
    n_heads: usize, n_kv_heads: usize, head_dim: usize, rope_dim_count: usize,
) -> Result<(), String> {
    if n_heads == 16 && n_kv_heads == 2 && head_dim == 128 && rope_dim_count == head_dim {
        return Ok(());
    }
    Err(format!(
        "llama unsupported geometry: found n_heads={n_heads} n_kv_heads={n_kv_heads} \
         head_dim={head_dim} rope.dimension_count={rope_dim_count}; supported: \
         n_heads=16 n_kv_heads=2 head_dim=128 rope.dimension_count=head_dim"
    ))
}

impl ModelConfig {
    /// Populate from GGUF metadata. Architecture-specific keys are all prefixed
    /// with the value of `general.architecture` so swapping arch name is the
    /// primary mechanism; structural flags (`gdn`, `moe`) turn on based on
    /// presence of their defining keys.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf.get_str("general.architecture")
            .context("missing general.architecture")?
            .to_string();
        let name = gguf.get_str("general.name")
            .or_else(|_| gguf.get_str("general.basename"))
            .unwrap_or("unknown")
            .to_string();
        let k = |k: &str| format!("{arch}.{k}");

        let hidden_size = gguf.get_u32(&k("embedding_length"))
            .or_else(|_| gguf.get_u32("general.embedding_length"))
            .context("missing embedding_length")? as usize;
        let mut n_layers = gguf.get_u32(&k("block_count"))
            .or_else(|_| gguf.get_u32("general.block_count"))
            .context("missing block_count")? as usize;

        // Embedded NextN/MTP head exclusion. Qwen3.6 UD-* GGUFs embed the
        // Multi-Token-Prediction (NextN) draft head as the LAST block
        // (`blk.<N>.nextn.*`) and count it in `block_count` — so block_count is
        // (transformer layers + 1). This block is NOT a decoder layer: it has a
        // different tensor set (eh_proj, enorm, hnorm, shared_head_norm) and a
        // BF16 router, and loading it as a normal layer mis-sizes arenas and
        // fails. (In Qwen3.5 the MTP head shipped in a SEPARATE GGUF, so
        // block_count was already the true layer count.) Exclude any trailing
        // blocks that carry `nextn` tensors so `n_layers` is the transformer
        // depth. The MTP head, when used, is loaded separately via model::mtp.
        let mtp_blocks = (0..n_layers)
            .rev()
            .take_while(|&i| {
                let prefix = format!("blk.{i}.nextn.");
                gguf.tensors.iter().any(|t| t.name.starts_with(&prefix))
            })
            .count();
        // Record the FIRST embedded NextN block index (the head we can load
        // online for MTP, #621) before decrementing. With mtp_blocks==1 (the
        // Qwen3.6 case) this is the post-decrement n_layers; for the general
        // trailing-run case it is the lowest excluded index.
        let mtp_block_idx = if mtp_blocks > 0 {
            Some(n_layers - mtp_blocks)
        } else {
            None
        };
        if mtp_blocks > 0 {
            eprintln!(
                "[config] excluding {mtp_blocks} embedded NextN/MTP block(s) from layer count: \
                 block_count={n_layers} -> n_layers={} (mtp_block_idx={:?})",
                n_layers - mtp_blocks, mtp_block_idx,
            );
            n_layers -= mtp_blocks;
        }
        // inkling2_loop ships head_count as a per-layer array (uniform 24); other archs a scalar.
        let n_heads = match gguf.metadata.get(&k("attention.head_count")) {
            Some(GgufValue::Array(arr)) if !arr.is_empty() => {
                let first = arr[0].as_u32().context("attention.head_count[0] not u32")?;
                for (i, v) in arr.iter().enumerate() {
                    if v.as_u32().context("attention.head_count element not u32")? != first {
                        anyhow::bail!(
                            "attention.head_count is a non-uniform array (element {i} differs from element 0 = {first})"
                        );
                    }
                }
                first as usize
            }
            _ => gguf.get_u32(&k("attention.head_count"))
                .context("missing attention.head_count")? as usize,
        };
        // Gemma 4 ships head_count_kv as a per-layer ARRAY ([8,8,8,8,8,2,...]
        // → 8 for SWA layers, 2 for FA layers). Other archs ship a scalar.
        // For the global `n_kv_heads` field we keep a representative value
        // (the SWA one for hybrid Gemma; the scalar for non-hybrid). Per-layer
        // resolution lives in `Gemma4Config.{swa,fa}_kv_heads` for the loader.
        let n_kv_heads = match gguf.metadata.get(&k("attention.head_count_kv")) {
            Some(GgufValue::Array(arr)) if !arr.is_empty() => {
                // First element is SWA-layer count for Gemma 4 hybrid.
                arr[0].as_u32().context("attention.head_count_kv[0] not u32")? as usize
            }
            _ => gguf.get_u32(&k("attention.head_count_kv"))
                .context("missing attention.head_count_kv")? as usize,
        };
        // For Gemma 4 the FA head_dim (key_length=512) and SWA head_dim
        // (key_length_swa=256) differ. The model-global `head_dim` field is
        // unused on the Gemma forward path (the loader writes per-layer
        // head_dim onto LayerWeights); we set it to the SWA value because
        // 25/30 Gemma layers are SWA, but consumers must read the per-layer
        // head_dim for correctness.
        let head_dim = match ModelArch::from_arch_str(&arch) {
            ModelArch::Gemma4 => {
                gguf.get_u32(&k("attention.key_length_swa")).unwrap_or(256) as usize
            }
            ModelArch::Qwen35Moe | ModelArch::Qwen35Dense | ModelArch::Qwen4Exp | ModelArch::Qwen4Moe | ModelArch::Other => {
                gguf.get_u32(&k("attention.key_length")).unwrap_or(256) as usize
            }
            // Same derivation as weights_llama.rs: key_length, else hidden / n_heads.
            ModelArch::Llama => match gguf.get_u32(&k("attention.key_length")) {
                Ok(v) => v as usize,
                Err(_) => {
                    match (hidden_size.checked_rem(n_heads), hidden_size.checked_div(n_heads)) {
                        (Some(0), Some(q)) => q,
                        _ => anyhow::bail!(
                            "llama: cannot derive head_dim: embedding_length={hidden_size} \
                             not divisible by attention.head_count={n_heads}"
                        ),
                    }
                }
            },
            // Inkling-2 (head_dim 128); missing key = load error, never a default.
            ModelArch::Inkling2Loop => {
                gguf.get_u32(&k("attention.key_length"))
                    .context("inkling2_loop missing attention.key_length")? as usize
            }
            // Muse-Glimmer head_dim is 128 unless the GGUF says otherwise.
            ModelArch::MuseGlimmer => {
                gguf.get_u32(&k("attention.key_length")).unwrap_or(128) as usize
            }
            // Missing key = load error, never a default.
            ModelArch::MiniCpm5 => {
                gguf.get_u32(&k("attention.key_length"))
                    .context("minicpm5 missing attention.key_length")? as usize
            }
        };
        let rms_eps = gguf.metadata
            .get(&k("attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-6);

        // vocab_size: derive from tokenizer.tokens length when available
        // (most reliable); fall back to an explicit vocab_size key; final
        // fallback matches our historical Qwen3.5/3.6 default.
        let vocab_size = gguf.metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v { GgufValue::Array(a) => Some(a.len()), _ => None })
            .or_else(|| gguf.get_u32(&k("vocab_size")).ok().map(|v| v as usize))
            .unwrap_or(248320);

        // For Qwen-family archs (one uniform RoPE), populate `fa` only.
        // Gemma-family archs override `rope` further below to fill both
        // `fa` (full-attention layers) and `swa` (sliding-window layers)
        // arms with their respective theta_base / dim_count.
        // Inkling-2 has no RoPE: `rope.dimension_count` is 0 and must not take the
        // head_dim default.
        let rope_dim_default = if ModelArch::from_arch_str(&arch) == ModelArch::Inkling2Loop {
            0
        } else {
            head_dim as u32
        };
        let mut rope = RopeArms::uniform(
            gguf.metadata.get(&k("rope.freq_base"))
                .and_then(|v| v.as_f32()).unwrap_or(10_000.0),
            gguf.get_u32(&k("rope.dimension_count"))
                .unwrap_or(rope_dim_default) as usize,
        );
        if ModelArch::from_arch_str(&arch) == ModelArch::Llama {
            llama_geometry_gate(n_heads, n_kv_heads, head_dim, rope.fa.dim_count)
                .map_err(anyhow::Error::msg)?;
        }
        // Qwen3.5/3.6/3.8-VL M-RoPE section split `[T, H, W]`. Sourced from
        // the GGUF's own `{arch}.rope.dimension_sections` array when present
        // (confirmed present as `[11, 11, 10, 0]` on both the qwen35moe and
        // qwen35 GGUFs on disk — the trailing 0 is unused padding). Falls
        // back to the hardcoded `QWEN35_VL_MROPE_SECTION` checkpoint
        // constant (mirroring the Gemma4 `partial_rotary_factor = 0.25`
        // hardcoded-fallback precedent above) for older checkpoints that
        // lack the key.
        if matches!(
            ModelArch::from_arch_str(&arch),
            ModelArch::Qwen35Moe | ModelArch::Qwen35Dense | ModelArch::Qwen4Exp | ModelArch::Qwen4Moe,
        ) {
            let dim_count = rope.fa.dim_count;
            let raw_sections = gguf.metadata
                .get(&k("rope.dimension_sections"))
                .and_then(|v| v.as_u32_array());
            let from_gguf = raw_sections.as_ref()
                .filter(|sections| sections.len() >= 3)
                .and_then(|sections| {
                    let (t, h, w) = (
                        sections[0] as usize, sections[1] as usize, sections[2] as usize,
                    );
                    if t != 0 && h != 0 && w != 0 && t + h + w == dim_count / 2 {
                        Some([t, h, w])
                    } else {
                        None
                    }
                });
            // The key was present but unusable (too short, a zero slot count,
            // or a `[T,H,W]` split that does not sum to the `dim_count / 2`
            // rotary frequency slots this checkpoint actually has). Falling
            // back to the hardcoded constant is only right for checkpoints
            // that LACK the key entirely — for a present-but-rejected key the
            // fallback may not match this checkpoint's rotary geometry at all,
            // which would be silently wrong M-RoPE rather than a crash. Say so
            // (`[config]` eprintln!, this file's diagnostic convention — see
            // the MTP-block exclusion notice above).
            if raw_sections.is_some() && from_gguf.is_none() {
                eprintln!(
                    "[config] {arch}: ignoring unusable rope.dimension_sections \
                     {raw_sections:?} (expected >=3 non-zero slot counts summing to \
                     dim_count/2 = {}); falling back to hardcoded \
                     QWEN35_VL_MROPE_SECTION={QWEN35_VL_MROPE_SECTION:?}",
                    dim_count / 2,
                );
            }
            rope.fa.mrope_section = Some(from_gguf.unwrap_or(QWEN35_VL_MROPE_SECTION));
        }

        let gdn = if gguf.metadata.contains_key(&k("ssm.inner_size")) {
            let inner_size = gguf.get_u32(&k("ssm.inner_size"))? as usize;
            let state_size = gguf.get_u32(&k("ssm.state_size")).unwrap_or(128) as usize;
            // Required (not defaulted) once `ssm.inner_size` is present: a
            // missing key here would otherwise silently fabricate a GDN
            // geometry that the divisibility/inner_size/qkv-width asserts
            // below can't catch (the fabricated values can still happen to
            // satisfy them), and fail later inside a kernel with a cryptic
            // error instead of a clear one at load time.
            let time_step_rank = gguf.get_u32(&k("ssm.time_step_rank"))
                .context("GDN model (ssm.inner_size present) missing required ssm.time_step_rank")? as usize;
            // ADR-007 §4.3: `ssm.group_count` is the model's own declaration
            // of the GDN Q/K head count (confirmed against llama.cpp's
            // `qwen35.cpp:410-415` and both HF configs' `linear_num_key_heads`).
            // `ssm.group_count == 16` in both the Qwen3.5/3.6 incumbent (where
            // it happens to equal `n_heads`) and the new Qwen3.8 dense model
            // (where `n_heads == 24 != group_count`), so this is
            // backwards-compatible by construction. Required (not defaulted)
            // once `ssm.inner_size` is present, for the same reason as
            // `time_step_rank` above.
            let group_count = gguf.get_u32(&k("ssm.group_count"))
                .context("GDN model (ssm.inner_size present) missing required ssm.group_count")? as usize;

            let gdn_cfg = GdnConfig {
                n_qk_heads: group_count,
                n_v_heads: time_step_rank,
                s_k: state_size,
                s_v: state_size,
                conv_kernel: gguf.get_u32(&k("ssm.conv_kernel")).unwrap_or(4) as usize,
                inner_size,
                group_count,
            };

            // Hard load-time assertions (ADR-007 §4.3): three independent
            // derivations of the GDN geometry must all agree — the V-head
            // count must tile evenly over the Q/K-head count (required by
            // the split/expand kernels' `n_v_heads / n_qk_heads` ratio), the
            // constructed geometry must reproduce the real `blk.0.attn_qkv`
            // tensor width, and `ssm.inner_size` (a third, independent GGUF
            // key) must reproduce `n_v_heads * s_v`. Catches a silent
            // mis-slicing at load time instead of a fluent-but-wrong forward
            // pass.
            if gdn_cfg.n_v_heads.checked_rem(gdn_cfg.n_qk_heads) != Some(0) {
                bail!(
                    "GDN n_v_heads ({}) must be a nonzero-divisor multiple of n_qk_heads ({})",
                    gdn_cfg.n_v_heads, gdn_cfg.n_qk_heads,
                );
            }
            if gdn_cfg.inner_size != gdn_cfg.n_v_heads * gdn_cfg.s_v {
                bail!(
                    "GDN geometry mismatch: ssm.inner_size ({}) != n_v_heads*s_v ({})",
                    gdn_cfg.inner_size, gdn_cfg.n_v_heads * gdn_cfg.s_v,
                );
            }
            if let Some(&idx) = gguf.tensor_map.get("blk.0.attn_qkv.weight") {
                let qkv_width = gguf.tensors[idx].dims[1] as usize;
                if gdn_cfg.qkv_dim() != qkv_width {
                    bail!(
                        "GDN geometry mismatch: 2*n_qk_heads*s_k + n_v_heads*s_v = {} \
                         but blk.0.attn_qkv width = {qkv_width}",
                        gdn_cfg.qkv_dim(),
                    );
                }
            }

            Some(gdn_cfg)
        } else {
            None
        };

        let mut moe = if gguf.metadata.contains_key(&k("expert_count")) {
            Some(MoeConfig {
                n_experts: gguf.get_u32(&k("expert_count"))? as usize,
                n_experts_used: gguf.get_u32(&k("expert_used_count"))? as usize,
                intermediate_size: gguf.get_u32(&k("expert_feed_forward_length"))
                    .unwrap_or(512) as usize,
                shared_intermediate: gguf.get_u32(&k("expert_shared_feed_forward_length"))
                    .unwrap_or(512) as usize,
            })
        } else {
            None
        };

        // ADR-007 §4.4: `scratch.rs:600` calls `w.config.moe()` unconditionally,
        // and `moe()` `.expect(...)`s on `None` — a hard init panic for a dense
        // model with no `expert_count` key. Synthesize a single-expert
        // placeholder so the MoE-shaped scratch plumbing stays non-degenerate,
        // mirroring Gemma 4's documented dense-MLP trick (`dense_mlp.rs:17-21`).
        // Use `1`, not `0`, so no `gpu.alloc(0)` and no division degenerates.
        if matches!(ModelArch::from_arch_str(&arch), ModelArch::Qwen35Dense) && moe.is_none() {
            let feed_forward_length = gguf.get_u32(&k("feed_forward_length")).unwrap_or(1) as usize;
            moe = Some(MoeConfig {
                n_experts: 1,
                n_experts_used: 1,
                intermediate_size: 1,
                shared_intermediate: feed_forward_length,
            });
        }

        // MiniCPM5 router/dense-prefix keys: every key is required (a missing key is a
        // load error, never a default).
        let (expert_weights_scale, expert_gating_sigmoid, leading_dense_blocks, dense_ffn_intermediate) =
            if matches!(ModelArch::from_arch_str(&arch), ModelArch::MiniCpm5) {
                for key in ["expert_count", "expert_used_count"] {
                    gguf.get_u32(&k(key))
                        .with_context(|| format!("minicpm5 missing {arch}.{key}"))?;
                }
                let scale = gguf.metadata.get(&k("expert_weights_scale"))
                    .and_then(|v| v.as_f32())
                    .with_context(|| format!("minicpm5 missing {arch}.expert_weights_scale"))?;
                let gating = gguf.get_u32(&k("expert_gating_func"))
                    .with_context(|| format!("minicpm5 missing {arch}.expert_gating_func"))?;
                let dense = gguf.get_u32(&k("leading_dense_block_count"))
                    .with_context(|| format!("minicpm5 missing {arch}.leading_dense_block_count"))?;
                let dense_ff = if dense > 0 {
                    gguf.get_u32(&k("feed_forward_length"))
                        .with_context(|| format!("minicpm5 missing {arch}.feed_forward_length"))? as usize
                } else {
                    0
                };
                (scale, gating == 2, dense as usize, dense_ff)
            } else if matches!(ModelArch::from_arch_str(&arch), ModelArch::Inkling2Loop) {
                // Sigmoid router; scale from the model's own key (8.0), required.
                let scale = gguf.metadata.get(&k("expert_weights_scale"))
                    .and_then(|v| v.as_f32())
                    .with_context(|| format!("inkling2_loop missing {arch}.expert_weights_scale"))?;
                (scale, true, 0, 0)
            } else {
                (1.0, false, 0, 0)
            };

        let fa_layer_interval = gguf.get_u32(&k("full_attention_interval")).ok();

        // Rotation spec is read for the qwen35 dense branch only; absent version -> None.
        let hadamard = if matches!(ModelArch::from_arch_str(&arch), ModelArch::Qwen35Dense) {
            super::hadamard::spec::parse(&gguf.metadata)?
        } else {
            None
        };

        // Absent key = causal (every existing model). Only an explicit `false` flips it.
        let prompt_bidirectional = prompt_bidirectional_from_gguf(
            gguf.metadata.get(&k("attention.causal")),
            laiath_diag::diag_env!("LAIATH_FORCE_CAUSAL_PROMPT").ok().as_deref() == Some("1"),
        );

        // Gemma 4 declares its layer-type pattern via a per-layer bool array
        // (sliding_window_pattern: [True, True, True, True, True, False, ...]
        // where True = SWA, False = FA). Other archs derive layer types from
        // gdn presence + fa_layer_interval as before.
        // Muse-Glimmer also ships the key, but every one of its 52 layers owns a full-length
        // paged-KV slot (`FullAttention`); the sliding band lives in `MuseGlimmerConfig::layer_global`
        // and the kernel window. A `SlidingWindow` type here would make the non-Gemma rank count
        // (FullAttention only) alias each sliding layer onto a global layer's KV slot.
        let gemma4_swa_pattern: Option<Vec<bool>> = if matches!(ModelArch::from_arch_str(&arch), ModelArch::MuseGlimmer) {
            None
        } else {
            gguf.metadata
                .get(&k("attention.sliding_window_pattern"))
                .and_then(|v| v.as_bool_array())
        };

        let layer_types: Vec<LayerType> = (0..n_layers).map(|i| {
            if let Some(pat) = gemma4_swa_pattern.as_ref() {
                // Gemma 4: True = SWA layer, False = FA layer.
                if pat.get(i).copied().unwrap_or(false) {
                    LayerType::SlidingWindow
                } else {
                    LayerType::FullAttention
                }
            } else {
                let is_fa = match (gdn.is_some(), fa_layer_interval) {
                    // A zero interval has no remainder (`checked_rem` is `None`): no FA layers.
                    (true, Some(interval)) => (i as u32 + 1).checked_rem(interval) == Some(0),
                    // Absent interval: no FA layers.
                    (true, _) => false,
                    (false, _) => true,
                };
                if is_fa { LayerType::FullAttention } else { LayerType::Gdn }
            }
        }).collect();

        // Gemma 4 sub-config + per-layer-type RoPE override.
        let (rope, gemma4) = if matches!(ModelArch::from_arch_str(&arch), ModelArch::Gemma4) {
            let pat = gemma4_swa_pattern
                .clone()
                .context("gemma4 missing attention.sliding_window_pattern")?;
            if pat.len() != n_layers {
                bail!("sliding_window_pattern len {} != n_layers {}", pat.len(), n_layers);
            }

            // Per-layer-type head shapes from the GGUF.
            let fa_head_dim = gguf.get_u32(&k("attention.key_length"))
                .context("gemma4 missing attention.key_length")? as usize;
            let swa_head_dim = gguf.get_u32(&k("attention.key_length_swa"))
                .context("gemma4 missing attention.key_length_swa")? as usize;

            // Per-layer KV-head count is shipped as an array. Pick the
            // representative SWA / FA value by scanning for the first matching
            // layer in the pattern.
            let kv_arr = gguf.metadata
                .get(&k("attention.head_count_kv"))
                .and_then(|v| v.as_u32_array())
                .context("gemma4 missing attention.head_count_kv array")?;
            if kv_arr.len() != n_layers {
                bail!("head_count_kv len {} != n_layers {}", kv_arr.len(), n_layers);
            }
            let swa_kv_heads = pat.iter().zip(kv_arr.iter())
                .find(|(swa, _)| **swa)
                .map(|(_, kv)| *kv as usize)
                .unwrap_or(0);
            let fa_kv_heads = pat.iter().zip(kv_arr.iter())
                .find(|(swa, _)| !**swa)
                .map(|(_, kv)| *kv as usize)
                .unwrap_or(0);
            // Sanity: every layer with the same swa-flag must have the same kv-head count.
            for (i, (swa, kv)) in pat.iter().zip(kv_arr.iter()).enumerate() {
                let expected = if *swa { swa_kv_heads } else { fa_kv_heads };
                if *kv as usize != expected {
                    bail!("gemma4 layer {i} kv_heads mismatch: got {kv}, expected {expected}");
                }
            }

            // Two-arm RoPE for Gemma 4.
            //
            // SWA: rope_type=default, full rotation. dimension_count_swa
            // == swa_head_dim == 256, theta_base = freq_base_swa = 1e4.
            // Standard NeoX RoPE with denominator=dim_count, pair (i, i+n_rot/2).
            //
            // FA: rope_type="proportional" with partial_rotary_factor=0.25.
            // vLLM Gemma4RotaryEmbedding (gemma4_rope.py): rotary_dim
            // = head_size * 0.25 = 128 of the 512 head_dim. The
            // remaining 384 dims pass through (identity / nope_angles).
            // The inv_freq exponent denominator is `head_size` (= 512),
            // NOT `rotary_dim`. Pair partner offset is `head_dim/2 = 256`,
            // NOT `n_rot/2 = 64`.
            //
            // Standard NeoX RoPE in LAIATH's `laiath_rope_neox` kernel
            // uses `n_rot/2` as the partner offset AND `n_rot` as the
            // denominator — incompatible with Gemma 4's proportional
            // pattern. Therefore FA layers route through the new
            // `laiath_rope_neox_proportional` kernel (element_wise.cpp)
            // which:
            //   * pairs (i, i + head_dim/2) for i in [0, n_rot/2)
            //   * uses head_dim as freq exponent denominator
            //   * applies identity rotation for i in [n_rot/2, head_dim/2)
            //
            // Per-layer dispatch happens in `gemma4_attn_forward_with_idx`.
            let swa_arm = RopeParams {
                theta_base: gguf.metadata.get(&k("rope.freq_base_swa"))
                    .and_then(|v| v.as_f32()).unwrap_or(10_000.0),
                dim_count: gguf.get_u32(&k("rope.dimension_count_swa"))
                    .unwrap_or(swa_head_dim as u32) as usize,
                mrope_section: None, // Gemma 4 has no M-RoPE variant.
            };
            let fa_theta_base: f32 = gguf.metadata.get(&k("rope.freq_base"))
                .and_then(|v| v.as_f32()).unwrap_or(1_000_000.0);
            // GGUF stores rope.dimension_count = full head_dim (512) for
            // Gemma 4 26B-A4B, but vLLM applies partial RoPE with
            // rotary_dim = head_dim * 0.25 = 128. Override when GGUF
            // says full head_dim (== fa_head_dim).
            let fa_dim_count_metadata = gguf.get_u32(&k("rope.dimension_count"))
                .unwrap_or(fa_head_dim as u32) as usize;
            let fa_n_rot = if fa_dim_count_metadata < fa_head_dim {
                fa_dim_count_metadata
            } else {
                // partial_rotary_factor = 0.25 per HF config.
                fa_head_dim / 4
            };
            let fa_arm = RopeParams {
                theta_base: fa_theta_base,
                dim_count: fa_n_rot,
                mrope_section: None, // Gemma 4 has no M-RoPE variant.
            };
            let rope = RopeArms { fa: fa_arm, swa: Some(swa_arm) };

            let dense_mlp_intermediate = gguf.get_u32(&k("feed_forward_length"))
                .unwrap_or(0) as usize;

            // Overwrite MoeConfig.shared_intermediate so the engine's
            // ScratchBuffers::alloc_soa allocates `shared_*` buffers sized
            // for Gemma's always-on dense MLP (intermediate=2112), not for
            // a hypothetical Qwen-style shared expert. Gemma's MoE branch
            // doesn't have a shared expert — the dense MLP IS the parallel
            // sibling — so reusing the `shared_*` scratch slots is a clean
            // way to give the dense MLP its scratch without adding new
            // ScratchBuffers fields.
            if let Some(m) = moe.as_mut() {
                m.shared_intermediate = dense_mlp_intermediate;
            }

            let gemma4 = Gemma4Config {
                sliding_window: gguf.get_u32(&k("attention.sliding_window"))
                    .unwrap_or(1024) as usize,
                layer_swa_pattern: pat,
                fa_head_dim,
                swa_head_dim,
                fa_kv_heads,
                swa_kv_heads,
                final_logit_softcap: gguf.metadata.get(&k("final_logit_softcapping"))
                    .and_then(|v| v.as_f32()).unwrap_or(0.0),
                dense_mlp_intermediate,
                enable_moe_block: moe.is_some(),
                moe_routing: MoeRoutingKind::SoftmaxThenTopkRenorm,
                layer_scalar_present: true,
            };

            (rope, Some(gemma4))
        } else {
            // Non-Gemma archs keep the uniform RoPE built earlier.
            (rope, None)
        };

        let arch_override = (ModelArch::from_gguf(gguf) == ModelArch::Qwen4Moe)
            .then_some(ModelArch::Qwen4Moe);

        let inkling2 = if ModelArch::from_arch_str(&arch) == ModelArch::Inkling2Loop {
            Some(super::arch::inkling2_loop::config::Inkling2Config::from_gguf(gguf)?)
        } else {
            None
        };

        let muse_glimmer = if ModelArch::from_arch_str(&arch) == ModelArch::MuseGlimmer {
            Some(MuseGlimmerConfig::from_gguf(gguf, n_layers)?)
        } else {
            None
        };

        Ok(Self {
            arch, name, hidden_size, n_layers, vocab_size, rms_eps,
            n_heads, n_kv_heads, head_dim,
            fa_layer_interval, layer_types, prompt_bidirectional,
            rope, gdn, moe, gemma4, inkling2, muse_glimmer,
            mtp_block_idx,
            expert_weights_scale, expert_gating_sigmoid, leading_dense_blocks,
            dense_ffn_intermediate,
            arch_override,
            hadamard,
        })
    }

    /// Convenience accessor so callers don't unwrap `Option<GdnConfig>` inline.
    /// Panics only on architectures that don't have GDN — catch this at load time.
    pub fn gdn(&self) -> &GdnConfig {
        self.gdn.as_ref().expect("model has no GDN config")
    }

    /// Same for MoE.
    pub fn moe(&self) -> &MoeConfig {
        self.moe.as_ref().expect("model has no MoE config")
    }

    /// Convenience accessor for Gemma 4 sub-config.
    /// Panics if called on a non-Gemma model.
    pub fn gemma4(&self) -> &Gemma4Config {
        self.gemma4.as_ref().expect("model has no Gemma 4 config")
    }

    /// Whether this model uses Gemma 4 architecture (for forward-path branching).
    pub fn is_gemma4(&self) -> bool {
        // Both signals are equivalent in correctly-loaded models — `gemma4.is_some()`
        // is the loader-time invariant; matching on `arch_tag()` reflects the same
        // truth via the typed enum and stays consistent if the typed payload moves
        // (PR-1b will fold sub-config presence into the enum variant directly).
        self.gemma4.is_some()
    }

    /// Whether this model wants the NVMe backup-trigger to default to
    /// `Always` (proactive spill of every published node) when offload is
    /// configured. Today only Gemma 4 SWA returns `true`: its sliding-
    /// window architecture means an evicted node can be re-restored at
    /// window-only cost (`gather_blocks_to_host_window` shrinks the spill
    /// blob to ~42% of the legacy size, see step (4)), so eager spill is
    /// a clear win. Other archs keep `OnHit` (status quo: spill only after
    /// a later hit proves the node is reused).
    ///
    /// Engine init at `EngineState::from_config` consults this method ONLY
    /// when `LAIATH_BACKUP_TRIGGER` is unset; an explicit env var always
    /// wins (covered by the explicit-override-respected unit test in
    /// `lib.rs::tests`).
    pub fn prefers_always_backup_trigger(&self) -> bool {
        self.is_gemma4()
    }

    /// Whether this architecture's radix KV may be served by the tombstone KV
    /// donor (a match ending on an entry-less routing node borrows a descendant
    /// entry's leading blocks for the shared prefix, radix.rs
    /// `fa_tombstone_donor`). A typed capability of the arch's KV layout, read
    /// by engine init together with the "no GDN layer" rule; today only Gemma 4
    /// (validated layout: FA blocks + SWA window snapshots). Other arches stay
    /// off until their KV layout (compressed qwen4exp/qwen4moe KV, Llama) is
    /// validated for donor reuse.
    pub fn supports_fa_tombstone_kv_donor(&self) -> bool {
        matches!(self.arch_tag(), ModelArch::Gemma4)
    }

    /// Whether this model uses the qwen35moe / qwen36moe arch family.
    /// Peer accessor of [`Self::is_gemma4`]; reserved for follow-up PRs that
    /// migrate stringly `arch == "qwen35moe"` compares to a typed accessor.
    pub fn is_qwen35moe(&self) -> bool {
        matches!(self.arch_tag(), ModelArch::Qwen35Moe)
    }

    /// Whether this architecture has a wired-up Qwen3-VL vision path
    /// (M-RoPE + `qwen3vl_merger` mmproj splice). Qwen3.5/3.6 (`qwen35moe`)
    /// and Qwen3.8 (`qwen35`) share the identical vision tower and splice
    /// point; Gemma 4 rejects images at prefill. Inkling-2 (`inkling2_loop`)
    /// has its own ViT + mmproj splice (`VitWeights` Inkling arm).
    pub fn supports_vision(&self) -> bool {
        matches!(
            self.arch_tag(),
            ModelArch::Qwen35Moe
                | ModelArch::Qwen35Dense
                | ModelArch::Qwen4Moe
                | ModelArch::Inkling2Loop
        )
    }

    /// Whether this model is Inkling-2 (`general.architecture == "inkling2_loop"`).
    pub fn is_inkling2_loop(&self) -> bool {
        matches!(self.arch_tag(), ModelArch::Inkling2Loop)
    }

    /// Whether this model is Muse-Glimmer (`general.architecture == "muse-glimmer"`).
    pub fn is_muse_glimmer(&self) -> bool {
        matches!(self.arch_tag(), ModelArch::MuseGlimmer)
    }

    /// Whether this model is the dense all-full-attention Llama family.
    pub fn is_llama(&self) -> bool {
        matches!(self.arch_tag(), ModelArch::Llama)
    }

    /// Resolve `general.architecture` to a typed [`ModelArch`] tag.
    ///
    /// Prefer `match weights.config.arch_tag() { Qwen35Moe => ..., Gemma4 => ..., }`
    /// over stringly `if arch == "gemma4"` ladders. Adding a new arch becomes
    /// a compile error at every dispatch site instead of a silent fallthrough.
    pub fn arch_tag(&self) -> ModelArch {
        self.arch_override.unwrap_or_else(|| ModelArch::from_arch_str(&self.arch))
    }
}

/// Trait for accessing model configuration from layer functions.
/// Implemented by `weights::ModelWeights` (single definition for both default and int4-pure).
///
/// Uses `&impl ModelParams` (static dispatch / monomorphisation) at call sites
/// — zero runtime dispatch overhead on the decode hot path.
#[cfg(feature = "sycl")]
pub trait ModelParams {
    fn hidden_size(&self) -> usize;
    fn n_heads(&self) -> usize;
    fn n_kv_heads(&self) -> usize;
    fn head_dim(&self) -> usize;
    fn config(&self) -> &ModelConfig;
}

/// Single DSpark verify-width budget (`block_size + 1`). The Qwen3.6-MoE draft
/// is trained at a fixed block of 15 (verify width 16). Read by
/// [`dspark_init_decision`] (and by `dspark.rs`'s own budget site).
pub const DSPARK_MAX_VERIFY_WIDTH: usize = 16;

/// Default number of draft tokens verified per DSpark round (verify width
/// `K + 1`). The draft forward still runs at the full `block_size`.
pub const DSPARK_DEFAULT_VERIFY_K: usize = 5;

/// Resolve the DSpark verify depth `K`. `None`/`0` -> `min(DEFAULT, block_size)`.
/// `K < 1` is impossible after that; `K > block_size` is refused (never clamped).
pub fn resolve_dspark_verify_k(
    requested: Option<usize>,
    block_size: usize,
) -> Result<usize, String> {
    match requested {
        None | Some(0) => Ok(DSPARK_DEFAULT_VERIFY_K.min(block_size).max(1)),
        Some(k) if k > block_size => Err(format!(
            "--dspark-verify-k={k} exceeds dspark block_size={block_size} — refusing \
             rather than silently clamping."
        )),
        Some(k) => Ok(k),
    }
}

/// Pure `--dspark-draft` init decision. `Ok(n)` is the effective
/// `max_concurrent` (DSpark is single-session: any value > 1 is clamped to 1;
/// the caller prints the warning). `Err` carries the user-facing refusal text.
/// Under MiniCPM5 expert offload the offload arm serves verify rows through the
/// slot pool (moe_qwen.rs `mc5_offload_split`), so offload is not a gate input.
pub fn dspark_init_decision(
    arch: ModelArch,
    mtp_present: bool,
    dflash2_present: bool,
    block_size: usize,
    max_concurrent: usize,
) -> Result<usize, String> {
    if mtp_present {
        return Err(
            "--dspark-draft is set together with an MTP head (explicit \
             --mtp-gguf or an auto-detected/embedded NextN block) — DSpark \
             and MTP speculative decoding are mutually exclusive per model \
             (ADR-008 §5.6). Disable one (--no-mtp or --no-dspark)."
                .to_string(),
        );
    }
    if dflash2_present {
        return Err(
            "--dspark-draft is set together with --dflash2-draft — DFlash2 and \
             DSpark speculative decoding are mutually exclusive per model \
             (ADR-009 §4.7). Disable one (--no-dspark or --no-dflash2)."
                .to_string(),
        );
    }
    if !matches!(
        arch,
        ModelArch::Qwen35Dense | ModelArch::Qwen35Moe | ModelArch::MiniCpm5 | ModelArch::Inkling2Loop
    ) {
        return Err(
            "--dspark-draft is only supported for a target tagged \
             ModelArch::Qwen35Dense (general.architecture \"qwen35\"), \
             ModelArch::Qwen35Moe (\"qwen35moe\"), ModelArch::MiniCpm5 \
             (\"minicpm5\") or ModelArch::Inkling2Loop (\"inkling2_loop\"); the loaded \
             model is none of these."
                .to_string(),
        );
    }
    if block_size + 1 > DSPARK_MAX_VERIFY_WIDTH {
        return Err(format!(
            "dspark block_size={block_size} (+1 anchor = verify width {}) exceeds \
             the DSpark verify-width budget of {DSPARK_MAX_VERIFY_WIDTH} — refusing \
             rather than silently truncating (ADR-008 §5.5).",
            block_size + 1,
        ));
    }
    // Inkling2Loop serves N sessions with a draft (S4 WP3, C-SLOT): no clamp.
    if matches!(arch, ModelArch::Inkling2Loop) {
        return Ok(max_concurrent.max(1));
    }
    // max_concurrent > 1 is clamped (caller warns); 0 is treated as 1.
    Ok(if max_concurrent > 1 { 1 } else { max_concurrent.max(1) })
}

/// Pure caller-side DSpark routing decision (extracted from the
/// `state.rs` DSpark bypass condition). `true` = run the DSpark driver;
/// `false` = fall through to the AR path.
///
/// TEMPORARY guard: image requests are routed to AR because the DSpark
/// draft uses scalar positions (no M-RoPE). DSpark for image requests is
/// planned for a later phase; extend this helper (drop/replace the
/// `has_images` term) rather than adding conditions at the call site.
/// Sampled requests (`temperature > 0`) go to AR because the DSpark driver
/// is greedy-only and ignores the request's sampling params. Requests that
/// want logprobs go to AR because the DSpark driver emits no logprobs.
pub fn dspark_route_eligible(
    loaded: bool,
    needs_grammar: bool,
    disable_mtp: bool,
    has_images: bool,
    temperature: f32,
    want_logprobs: bool,
) -> bool {
    loaded
        && !needs_grammar
        && !disable_mtp
        && !has_images
        && temperature <= 0.0
        && !want_logprobs
}

/// The `reason=` of the `SPEC-ROUTE` line of a DSpark request: `Some` only when DSpark is loaded and the request kind
/// alone keeps it off the path [`dspark_route_eligible`] admits.
pub fn dspark_kind_reason(
    loaded: bool,
    needs_grammar: bool,
    disable_mtp: bool,
    has_images: bool,
    temperature: f32,
    want_logprobs: bool,
) -> Option<&'static str> {
    spec_route_line_reason(
        loaded,
        !needs_grammar && !disable_mtp && !has_images,
        request_kind_ar_reason(temperature <= 0.0, want_logprobs),
    )
}

#[cfg(test)]
mod dspark_route_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_route_table() {
        // (loaded, grammar, disable_mtp, images, temp, logprobs, want_dspark)
        let rows = [
            (true, false, false, false, 0.0, false, true),
            (false, false, false, false, 0.0, false, false),
            (true, true, false, false, 0.0, false, false),
            (true, false, true, false, 0.0, false, false),
            (true, false, false, true, 0.0, false, false),
            (true, false, false, false, 0.7, false, false),
            (true, false, false, true, 0.0, false, false),
            (true, false, false, false, 0.0, true, false),
            (true, false, false, false, 0.7, true, false),
        ];
        let unexpected = rows
            .iter()
            .filter(|&&(l, g, d, i, t, lp, want)| dspark_route_eligible(l, g, d, i, t, lp) != want)
            .count();
        // Raw stderr write: libtest does not capture it, so the evidence lines
        // reach the log of a passing `cargo test` without `--nocapture`.
        use std::io::Write;
        let mut out = std::io::stderr();
        let _ = writeln!(out, "DSPARK_ROUTE rows={} unexpected={unexpected}", rows.len());
        let img = if dspark_route_eligible(true, false, false, true, 0.0, false) { "DSPARK" } else { "AR" };
        let _ = writeln!(out, "DSPARK_ROUTE images={img}");
        let smp = if dspark_route_eligible(true, false, false, false, 0.7, false) { "DSPARK" } else { "AR" };
        let _ = writeln!(out, "DSPARK_ROUTE sampled={smp}");
        let lp = if dspark_route_eligible(true, false, false, false, 0.0, true) { "DSPARK" } else { "AR" };
        let _ = writeln!(out, "DSPARK_ROUTE logprobs={lp}");
        assert_eq!(rows.len(), 9);
        assert_eq!(unexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_kind_reason_table() {
        // (loaded, grammar, disable_mtp, images, temp, logprobs, reason): the rows of `dspark_route_table`.
        let rows = [
            (true, false, false, false, 0.0, false, None),
            (false, false, false, false, 0.0, false, None),
            (true, true, false, false, 0.0, false, None),
            (true, false, true, false, 0.0, false, None),
            (true, false, false, true, 0.0, false, None),
            (true, false, false, false, 0.7, false, Some("sampling")),
            (true, false, false, true, 0.0, false, None),
            (true, false, false, false, 0.0, true, Some("logprobs")),
            (true, false, false, false, 0.7, true, Some("sampling")),
        ];
        for (l, g, d, i, t, lp, want) in rows {
            assert_eq!(dspark_kind_reason(l, g, d, i, t, lp), want, "{l} {g} {d} {i} {t} {lp}");
            let kind = request_kind_ar_reason(t <= 0.0, lp);
            assert_eq!(
                dspark_route_eligible(l, g, d, i, t, lp),
                l && !g && !d && !i && kind.is_none(),
                "{l} {g} {d} {i} {t} {lp}"
            );
        }
    }
}

/// Pure sampled test of a request temperature. `true` = the request is sampled. Greedy matches the
/// engine's own rule (`Sampling::from_request`:
/// `temperature <= 0.0` is greedy); an omitted API temperature arrives here as 0.0.
pub fn dflash2_sampling_refused(temperature: f32) -> bool {
    temperature.is_nan() || temperature > 0.0
}

#[cfg(test)]
mod dflash2_sampling_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_sampling_refused_table() {
        // (temperature, refused). `None` (omitted) is mapped to 0.0 by laiath-api
        // (`engine.rs` `req.temperature.unwrap_or(0.0)`), so it is the 0.0 row.
        let omitted: Option<f32> = None;
        // The literal `None` is the point of the first row (documents the omitted mapping).
        #[allow(clippy::unnecessary_literal_unwrap)]
        let rows: [(f32, bool); 8] = [
            (omitted.unwrap_or(0.0), false),
            (0.0, false),
            (-0.0, false),
            (-1.0, false),
            (f32::MIN_POSITIVE, true),
            (1e-6, true),
            (1.0, true),
            (f32::NAN, true),
        ];
        for (t, want) in rows {
            assert_eq!(dflash2_sampling_refused(t), want, "temperature={t}");
        }
    }
}

/// DSpine init gate (C-GATE). Precedence mtp > dflash2 > dspark > arch. Every error starts
/// `DSPINE_REFUSED <reason>:` and names the flag to drop. The turboquant refusal (Q-A5) sits
/// after the arch check.
pub fn dspine_init_gate(
    has_mtp: bool,
    has_dflash2: bool,
    has_dspark: bool,
    is_qwen35_dense: bool,
    tq_kv: bool,
) -> Result<(), String> {
    if has_mtp {
        return Err("DSPINE_REFUSED mtp: --dspine-draft is set together with an MTP head \
            (explicit --mtp-gguf or an auto-detected/embedded NextN block); DSpine and MTP \
            are mutually exclusive. Drop one (--no-mtp or --no-dspine)."
            .to_string());
    }
    if has_dflash2 {
        return Err("DSPINE_REFUSED dflash2: --dspine-draft is set together with \
            --dflash2-draft; DSpine and DFlash2 are mutually exclusive. Drop one \
            (--no-dflash2 or --no-dspine)."
            .to_string());
    }
    if has_dspark {
        return Err("DSPINE_REFUSED dspark: --dspine-draft is set together with \
            --dspark-draft; DSpine and DSpark are mutually exclusive. Drop one \
            (--no-dspark or --no-dspine)."
            .to_string());
    }
    if !is_qwen35_dense {
        return Err("DSPINE_REFUSED arch: --dspine-draft is only supported for a dense \
            Qwen3.x target; the loaded model is not tagged ModelArch::Qwen35Dense. Drop \
            --dspine-draft (or --no-dspine)."
            .to_string());
    }
    if tq_kv {
        return Err("DSPINE_REFUSED turboquant: --dspine-draft is set together with a \
            TurboQuant KV cache (--kv-cache-dtype turboquant_*); the DSpine batched verify \
            has no TQ path. Drop one."
            .to_string());
    }
    Ok(())
}

/// DSpine verify context-ceiling gate (RT-250). The fused verify SDP
/// (`verify_order_sdp_split`) has no nsess form for a width-2..4 verify past the Tier-0 chunk
/// ceiling (64 chunks of `cs_max`: 4096 for (24, 4, 256), else 2048, as `v2_lgrf_decode_cs`);
/// the largest verify attend is `max_ctx + width - 1`. Refuse such a config at init instead of
/// reaching the split's Err at serve time. Widths 1 and >= 5 take a Tier-3 form past the ceiling.
pub fn dspine_verify_ctx_gate(
    width: usize,
    max_ctx: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
) -> Result<(), String> {
    let cs_max: usize = if n_heads == 24 && n_kv == 4 && head_dim == 256 { 4096 } else { 2048 };
    let ceiling = 64 * cs_max;
    if (2..=4).contains(&width) && max_ctx + width - 1 > ceiling {
        return Err(format!(
            "DSPINE_REFUSED ctx-ceiling: --dspine-width {width} with --max-ctx {max_ctx} verifies up \
             to {} tokens, past the {ceiling}-token Tier-0 verify SDP ceiling (64 * cs_max {cs_max}). \
             Lower --max-ctx to at most {} or use --dspine-width >= 5.",
            max_ctx + width - 1,
            ceiling - width + 1));
    }
    Ok(())
}

#[cfg(test)]
mod dspine_gate_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspine_init_gate_rows() {
        // (mtp, dflash2, dspark, dense, tq, expected prefix or "" for Ok, flag the error must name)
        let rows: [(bool, bool, bool, bool, bool, &str, &str); 15] = [
            (false, false, false, true, false, "", ""),
            (true, false, false, true, false, "DSPINE_REFUSED mtp:", "--no-mtp"),
            (false, true, false, true, false, "DSPINE_REFUSED dflash2:", "--no-dflash2"),
            (false, false, true, true, false, "DSPINE_REFUSED dspark:", "--no-dspark"),
            (false, false, false, false, false, "DSPINE_REFUSED arch:", "--no-dspine"),
            (true, true, true, false, false, "DSPINE_REFUSED mtp:", "--no-mtp"),
            (false, true, true, false, false, "DSPINE_REFUSED dflash2:", "--no-dflash2"),
            (false, false, true, false, false, "DSPINE_REFUSED dspark:", "--no-dspark"),
            // call-site rows: DSpark arm (F,F,T,T), DFlash2 arm (F,T,F,T)
            (false, false, true, true, false, "DSPINE_REFUSED dspark:", "--no-dspark"),
            (false, true, false, true, false, "DSPINE_REFUSED dflash2:", "--no-dflash2"),
            (true, false, true, true, false, "DSPINE_REFUSED mtp:", "--no-mtp"),
            (true, true, false, true, false, "DSPINE_REFUSED mtp:", "--no-mtp"),
            // turboquant (Q-A5): refused after the arch check
            (false, false, false, true, true, "DSPINE_REFUSED turboquant:", "Drop one"),
            (false, false, false, false, true, "DSPINE_REFUSED arch:", "--no-dspine"),
            (true, false, false, true, true, "DSPINE_REFUSED mtp:", "--no-mtp"),
        ];
        let unexpected = rows
            .iter()
            .filter(|&&(m, f, s, d, tq, pre, flag)| match dspine_init_gate(m, f, s, d, tq) {
                Ok(()) => !pre.is_empty(),
                Err(e) => pre.is_empty() || !e.starts_with(pre) || !e.contains(flag),
            })
            .count();
        use std::io::Write;
        let mut out = std::io::stderr();
        let _ = writeln!(out, "DSPINE_GATE rows={} unexpected={unexpected}", rows.len());
        assert_eq!(rows.len(), 15);
        assert_eq!(unexpected, 0);

        // RT-250 ctx-ceiling rows: (width, max_ctx, heads, kv, hd, refused).
        let ctx_rows: [(usize, usize, usize, usize, usize, bool); 6] = [
            (4, 262_141, 24, 4, 256, false),
            (4, 262_142, 24, 4, 256, true),
            (5, 1_000_000, 24, 4, 256, false),
            (1, 1_000_000, 24, 4, 256, false),
            (4, 131_070, 16, 2, 256, true),
            (4, 131_069, 16, 2, 256, false),
        ];
        for (w, c, h, k, d, refused) in ctx_rows {
            match dspine_verify_ctx_gate(w, c, h, k, d) {
                Ok(()) => assert!(!refused, "width {w} max_ctx {c} ({h},{k},{d}) must be refused"),
                Err(e) => {
                    assert!(refused, "width {w} max_ctx {c} ({h},{k},{d}) must pass: {e}");
                    assert!(e.starts_with("DSPINE_REFUSED ctx-ceiling:"), "{e}");
                    assert!(e.contains("--max-ctx") && e.contains("--dspine-width"), "{e}");
                }
            }
        }
    }
}

/// DSpine admission route (C-ROUTE): the speculative path or AR with the reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSpineRoute {
    Spec,
    Ar(&'static str),
}

/// DSpine route decision. Precedence grammar > disable_mtp > slot_busy; `Spec` otherwise.
/// `slot_free` is `pool.free_count() > 0` over the init-time slot pool (A6). Sampled requests are
/// served by the spec path, so `_temperature` does not change the route.
pub fn dspine_route(
    needs_grammar: bool,
    disable_mtp: bool,
    _temperature: f32,
    slot_free: bool,
) -> DSpineRoute {
    if needs_grammar {
        DSpineRoute::Ar("grammar")
    } else if disable_mtp {
        DSpineRoute::Ar("disable_mtp")
    } else if !slot_free {
        DSpineRoute::Ar("slot_busy")
    } else {
        DSpineRoute::Spec
    }
}

#[cfg(test)]
mod dspine_route_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspine_route_table() {
        use DSpineRoute::{Ar, Spec};
        // Explicit rows: (grammar, disable_mtp, temperature, slot_free, expected).
        let mut rows: Vec<(bool, bool, f32, bool, DSpineRoute)> = vec![
            (false, false, 0.0, true, Spec),
            (false, false, -0.0, true, Spec),
            (false, false, -1.0, true, Spec),
            (false, false, 0.0, false, Ar("slot_busy")),
            (false, false, 0.7, true, Spec),
            (false, false, 0.7, false, Ar("slot_busy")),
            (false, false, f32::NAN, true, Spec),
            (false, true, 0.0, true, Ar("disable_mtp")),
            (false, true, 0.7, false, Ar("disable_mtp")),
            (true, false, 0.0, true, Ar("grammar")),
            (true, true, 0.7, false, Ar("grammar")),
            (true, true, f32::NAN, true, Ar("grammar")),
        ];
        // Full grid over the plan's temperatures, expected written as a lookup by cell.
        for (gi, g) in [false, true].into_iter().enumerate() {
            for (di, d) in [false, true].into_iter().enumerate() {
                for t in [0.0f32, 1e-9, 0.7] {
                    for (si, s) in [true, false].into_iter().enumerate() {
                        let want = if gi == 1 {
                            Ar("grammar")
                        } else if di == 1 {
                            Ar("disable_mtp")
                        } else if si == 1 {
                            Ar("slot_busy")
                        } else {
                            Spec
                        };
                        rows.push((g, d, t, s, want));
                    }
                }
            }
        }
        let unexpected = rows
            .iter()
            .filter(|&&(g, d, t, s, want)| dspine_route(g, d, t, s) != want)
            .count();
        use std::io::Write;
        let mut out = std::io::stderr();
        let _ = writeln!(out, "DSPINE_ROUTE_TABLE rows={} unexpected={unexpected}", rows.len());
        assert_eq!(rows.len(), 12 + 24);
        assert_eq!(unexpected, 0);
    }
}

#[cfg(test)]
mod dropkv_layout_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_qwen35_27b_fa_layout() {
        // Synthetic Qwen3.5-27B header: block_count 65 (64 decoder + 1 NextN),
        // full_attention_interval 4, 24 heads, 4 KV heads, head_dim 256, GDN 48x128.
        let mut metadata = std::collections::HashMap::new();
        let mut put = |k: &str, v: u32| { metadata.insert(format!("qwen35.{k}"), GgufValue::U32(v)); };
        put("embedding_length", 5120);
        put("block_count", 65);
        put("attention.head_count", 24);
        put("attention.head_count_kv", 4);
        put("attention.key_length", 256);
        put("full_attention_interval", 4);
        put("ssm.inner_size", 6144);
        put("ssm.time_step_rank", 48);
        put("ssm.group_count", 16);
        metadata.insert("general.architecture".to_string(), GgufValue::String("qwen35".to_string()));
        let gguf = GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors: vec![crate::model::gguf::TensorInfo {
                name: "blk.64.nextn.eh_proj.weight".to_string(),
                n_dims: 2, dims: vec![1, 1], dtype: 0, offset: 0, n_elements: 1, shard: 0,
            }],
            tensor_map: std::collections::HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        };
        let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
        let fa: Vec<usize> = cfg.layer_types.iter().enumerate()
            .filter(|(_, t)| **t == LayerType::FullAttention).map(|(i, _)| i).collect();
        let want: Vec<usize> = (0..16).map(|j| 4 * j + 3).collect();
        use std::io::Write;
        let _ = writeln!(std::io::stderr(),
            "DROPKV_LAYOUT n_layers={} fa_count={} n_kv={} head_dim={} n_heads={} mtp_block_idx={:?} fa_first={:?} fa_last={:?}",
            cfg.n_layers, fa.len(), cfg.n_kv_heads, cfg.head_dim, cfg.n_heads, cfg.mtp_block_idx,
            fa.first(), fa.last());
        assert_eq!(cfg.n_layers, 64);
        assert_eq!(cfg.layer_types.len(), 64);
        assert_eq!(fa, want);
        assert_eq!(cfg.n_kv_heads, 4);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.n_heads, 24);
        assert_eq!(cfg.fa_layer_interval, Some(4));
        assert_eq!(cfg.mtp_block_idx, Some(64));
    }
}

#[cfg(test)]
mod dspark_init_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_init_decision_table() {
        use ModelArch::*;
        let mut rows = 0usize;
        let mut unexpected = 0usize;
        let mut ok = |a, mtp, d2, bs, mc, want: usize| {
            rows += 1;
            if dspark_init_decision(a, mtp, d2, bs, mc) != Ok(want) {
                unexpected += 1;
            }
        };
        ok(Qwen35Dense, false, false, 7, 1, 1);
        ok(Qwen35Moe, false, false, 7, 1, 1);
        ok(Qwen35Dense, false, false, 7, 4, 1);
        ok(Qwen35Moe, false, false, 7, 4, 1);
        ok(Qwen35Moe, false, false, 7, 2, 1);
        ok(Qwen35Moe, false, false, 15, 1, 1);
        ok(MiniCpm5, false, false, 7, 1, 1);
        ok(Inkling2Loop, false, false, 7, 1, 1);
        // HOOK-CHANGE-TRIAGE 2026-12-18 verdict: ADDED (S4 WP3 lifts the Inkling2Loop clamp, RT-26: mc 4 -> 4)
        ok(Inkling2Loop, false, false, 7, 4, 4);
        let mut err = |a, mtp, d2, bs, mc, needles: &[&str]| {
            rows += 1;
            match dspark_init_decision(a, mtp, d2, bs, mc) {
                Err(m) if needles.iter().all(|n| m.contains(n)) => {}
                _ => unexpected += 1,
            }
        };
        err(Gemma4, false, false, 7, 1, &["--dspark-draft", "qwen35", "qwen35moe", "minicpm5"]);
        err(Other, false, false, 7, 1, &["--dspark-draft", "qwen35", "qwen35moe", "minicpm5"]);
        err(Qwen35Moe, true, false, 7, 1, &["--no-mtp"]);
        err(Qwen35Moe, false, true, 7, 1, &["--no-dflash2"]);
        err(Qwen35Moe, false, false, 16, 1, &["17", "16"]);
        use std::io::Write;
        let mut out = std::io::stderr();
        let _ = writeln!(out, "ARCH_GATE rows={rows} unexpected={unexpected}");
        let _ = writeln!(
            out,
            "ARCH_GATE dense_still_accepted={}",
            dspark_init_decision(Qwen35Dense, false, false, 7, 1).is_ok()
        );
        let _ = writeln!(out, "ARCH_GATE default_mc4_effective={}", dspark_init_decision(Qwen35Moe, false, false, 15, 4).unwrap());
        let _ = writeln!(
            out,
            "ARCH_GATE block15_accepted={}",
            dspark_init_decision(Qwen35Moe, false, false, 15, 1).is_ok()
        );
        let _ = writeln!(out, "ARCH_GATE max_verify_width={DSPARK_MAX_VERIFY_WIDTH}");
        assert_eq!(rows, 14);
        assert_eq!(unexpected, 0);

        // DSPARK_VERIFY_K rows: separate counters (ARCH_GATE rows stays 11).
        let mut krows = 0usize;
        let mut kunexpected = 0usize;
        let cases: [(Option<usize>, usize, Option<usize>); 3] =
            [(None, 15, Some(5)), (Some(16), 15, None), (Some(3), 7, Some(3))];
        for (req, blk, want) in cases {
            krows += 1;
            let got = resolve_dspark_verify_k(req, blk);
            let shown = match &got {
                Ok(k) => k.to_string(),
                Err(_) => "ERR".to_string(),
            };
            if got.ok() != want {
                kunexpected += 1;
            }
            let r = req.map_or("None".to_string(), |v| v.to_string());
            let _ = writeln!(out, "DSPARK_VERIFY_K requested={r} block={blk} -> {shown}");
        }
        let _ = writeln!(out, "DSPARK_VERIFY_K rows={krows} unexpected={kunexpected}");
        assert_eq!(kunexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dspark", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_accepted_under_mc5_offload() {
        // MiniCPM5 with no MTP / DFlash2 is accepted (block_size 0 as the pre-load site passes).
        assert_eq!(dspark_init_decision(ModelArch::MiniCpm5, false, false, 0, 1), Ok(1));
        // MTP-present and DFlash2-present rows still refuse with their old text.
        match dspark_init_decision(ModelArch::MiniCpm5, true, false, 0, 1) {
            Err(m) => assert!(m.contains("--no-mtp"), "{m}"),
            Ok(v) => panic!("mtp row accepted: {v}"),
        }
        match dspark_init_decision(ModelArch::MiniCpm5, false, true, 0, 1) {
            Err(m) => assert!(m.contains("--no-dflash2"), "{m}"),
            Ok(v) => panic!("dflash2 row accepted: {v}"),
        }
    }
}

#[cfg(test)]
mod prompt_bidirectional_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn attention_causal_key_only_explicit_false_is_bidirectional() {
        // Absent key / true = causal (every pre-Instant model); only `false` flips it.
        assert!(!prompt_bidirectional_from_gguf(None, false));
        assert!(!prompt_bidirectional_from_gguf(Some(&GgufValue::Bool(true)), false));
        assert!(prompt_bidirectional_from_gguf(Some(&GgufValue::Bool(false)), false));
        // `LAIATH_FORCE_CAUSAL_PROMPT=1` wins for A/B debugging.
        assert!(!prompt_bidirectional_from_gguf(Some(&GgufValue::Bool(false)), true));
        // A non-bool value is not an explicit `false`.
        assert!(!prompt_bidirectional_from_gguf(Some(&GgufValue::U32(0)), false));
    }
}

#[cfg(test)]
mod llama_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_config_from_gguf_header() {
        let mut metadata = std::collections::HashMap::new();
        let mut put = |k: &str, v: u32| { metadata.insert(format!("llama.{k}"), GgufValue::U32(v)); };
        put("embedding_length", 2048);
        put("block_count", 42);
        put("attention.head_count", 16);
        put("attention.head_count_kv", 2);
        put("attention.key_length", 128);
        put("rope.dimension_count", 128);
        metadata.insert("general.architecture".to_string(), GgufValue::String("llama".to_string()));
        let gguf = GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors: vec![],
            tensor_map: std::collections::HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        };
        let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
        assert_eq!(cfg.arch_tag(), ModelArch::Llama);
        assert!(cfg.is_llama());
        assert_eq!(cfg.layer_types.len(), 42);
        assert!(cfg.layer_types.iter().all(|t| *t == LayerType::FullAttention));
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.rope.fa.dim_count, 128);
        assert!(cfg.gdn.is_none());
        assert!(cfg.moe.is_none());
    }

    fn llama_gguf(embd: u32, heads: u32, kv: u32, key_len: Option<u32>, rope: u32) -> GgufFile {
        let mut metadata = std::collections::HashMap::new();
        let mut put = |k: &str, v: u32| { metadata.insert(format!("llama.{k}"), GgufValue::U32(v)); };
        put("embedding_length", embd);
        put("block_count", 4);
        put("attention.head_count", heads);
        put("attention.head_count_kv", kv);
        if let Some(kl) = key_len { put("attention.key_length", kl); }
        put("rope.dimension_count", rope);
        metadata.insert("general.architecture".to_string(), GgufValue::String("llama".to_string()));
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

    fn gate_err(g: &GgufFile) -> String {
        format!("{:#}", ModelConfig::from_gguf(g).expect_err("must be rejected"))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_geometry_gate_accepts_supported_and_rejects_others() {
        let ok = ModelConfig::from_gguf(&llama_gguf(2048, 16, 2, Some(128), 128)).expect("accept");
        assert_eq!(ok.head_dim, 128);
        for g in [
            llama_gguf(2048, 32, 2, Some(128), 128),  // n_heads
            llama_gguf(2048, 16, 8, Some(128), 128),  // n_kv_heads
            llama_gguf(2048, 16, 2, Some(256), 256),  // head_dim
            llama_gguf(2048, 16, 2, Some(128), 64),   // rope dim
        ] {
            assert!(gate_err(&g).starts_with("llama unsupported geometry:"));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_head_dim_derived_without_key_length() {
        // 2048 / 16 = 128: derived, passes the gate.
        let ok = ModelConfig::from_gguf(&llama_gguf(2048, 16, 2, None, 128)).expect("accept");
        assert_eq!(ok.head_dim, 128);
        // 4096 / 16 = 256: derived, rejected by the gate (not defaulted to 256 silently passing).
        let e = gate_err(&llama_gguf(4096, 16, 2, None, 256));
        assert!(e.starts_with("llama unsupported geometry:") && e.contains("head_dim=256"), "{e}");
        // Non-divisible: derivation error.
        let e = gate_err(&llama_gguf(2050, 16, 2, None, 128));
        assert!(e.contains("cannot derive head_dim"), "{e}");
    }
}

#[cfg(test)]
mod muse_glimmer_config_tests {
    use super::*;

    fn muse_glimmer_gguf(pattern_len: usize) -> GgufFile {
        let mut metadata = std::collections::HashMap::new();
        let mut put = |k: &str, v: GgufValue| {
            metadata.insert(format!("muse-glimmer.{k}"), v);
        };
        put("embedding_length", GgufValue::U32(6656));
        put("block_count", GgufValue::U32(52));
        put("attention.head_count", GgufValue::U32(52));
        put("attention.head_count_kv", GgufValue::U32(8));
        put("attention.key_length", GgufValue::U32(128));
        put("attention.sliding_window", GgufValue::U32(2048));
        put("attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5));
        put("rope.dimension_count", GgufValue::U32(128));
        put("rope.freq_base", GgufValue::F32(500000.0));
        put("logit_scale", GgufValue::F32(0.196_116_13));
        put("final_logit_softcapping", GgufValue::F32(20.0));
        let pattern: Vec<GgufValue> =
            (0..pattern_len).map(|i| GgufValue::Bool(i % 4 != 3)).collect();
        put("attention.sliding_window_pattern", GgufValue::Array(pattern));
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("muse-glimmer".to_string()),
        );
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
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_config_from_gguf_header() {
        assert_eq!(ModelArch::from_arch_str("muse-glimmer"), ModelArch::MuseGlimmer);
        let cfg = ModelConfig::from_gguf(&muse_glimmer_gguf(52)).expect("from_gguf");
        assert!(cfg.is_muse_glimmer());
        assert_eq!(cfg.n_layers, 52);
        assert_eq!(cfg.head_dim, 128);
        let mg = cfg.muse_glimmer.as_ref().expect("muse_glimmer sub-config");
        assert_eq!(mg.sliding_window, 2048);
        let globals: Vec<usize> = (0..52).filter(|&i| mg.layer_global[i]).collect();
        assert_eq!(globals, (3..52).step_by(4).collect::<Vec<_>>());
        assert_eq!(globals.len(), 13);
        // Every layer owns a paged-KV slot: all 52 are FullAttention (the sliding band is
        // `layer_global` + the kernel window, never a `SlidingWindow` layer type).
        assert_eq!(
            cfg.layer_types.iter().filter(|t| **t == LayerType::FullAttention).count(),
            52
        );
        assert_eq!(mg.rope_theta, 500000.0);
        assert_eq!(mg.final_softcap, 20.0);
        assert_eq!(mg.rms_eps, 1e-5);
        assert_eq!(mg.post_norm_eps, 1e-8);
        assert!((mg.logit_scale - 0.196_116_13).abs() < 1e-7);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_config_refuses_short_pattern() {
        // Positive control of the test above: a mutated pattern length is refused.
        assert!(ModelConfig::from_gguf(&muse_glimmer_gguf(51)).is_err());
    }
}

#[cfg(test)]
mod supported_arches_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn supported_arches_map_to_model_arch() {
        for a in laiath_model::arches::SUPPORTED_ARCHES {
            assert_ne!(ModelArch::from_arch_str(a), ModelArch::Other, "{a}");
        }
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
    fn wp22d1_is_qwen35moe_follows_arch() {
        // Same synthetic header as dropkv_qwen35_27b_fa_layout (arch qwen35).
        let mut metadata = std::collections::HashMap::new();
        let mut put = |k: &str, v: u32| { metadata.insert(format!("qwen35.{k}"), GgufValue::U32(v)); };
        put("embedding_length", 5120);
        put("block_count", 65);
        put("attention.head_count", 24);
        put("attention.head_count_kv", 4);
        put("attention.key_length", 256);
        put("full_attention_interval", 4);
        put("ssm.inner_size", 6144);
        put("ssm.time_step_rank", 48);
        put("ssm.group_count", 16);
        metadata.insert("general.architecture".to_string(), GgufValue::String("qwen35".to_string()));
        let gguf = GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors: vec![crate::model::gguf::TensorInfo {
                name: "blk.64.nextn.eh_proj.weight".to_string(),
                n_dims: 2, dims: vec![1, 1], dtype: 0, offset: 0, n_elements: 1, shard: 0,
            }],
            tensor_map: std::collections::HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        };
        let mut cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
        assert!(!cfg.is_qwen35moe(), "qwen35 dense is not qwen35moe");
        cfg.arch = "qwen35moe".to_string();
        assert!(cfg.is_qwen35moe());
        assert_eq!(cfg.arch_tag(), ModelArch::Qwen35Moe);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_no_clamp_inkling2_loop() {
        for mc in [1usize, 2, 4, 8] {
            assert_eq!(dspark_init_decision(ModelArch::Inkling2Loop, false, false, 7, mc), Ok(mc));
        }
        assert_eq!(dspark_init_decision(ModelArch::Inkling2Loop, false, false, 7, 0), Ok(1));
        // other arches stay clamped
        assert_eq!(dspark_init_decision(ModelArch::Qwen35Moe, false, false, 7, 4), Ok(1));
    }

    fn minicpm5_gguf(skip: Option<&str>) -> GgufFile {
        let mut metadata = std::collections::HashMap::new();
        let mut put_u32 = |k: &str, v: u32| {
            if skip != Some(k) {
                metadata.insert(format!("minicpm5.{k}"), GgufValue::U32(v));
            }
        };
        put_u32("embedding_length", 2048);
        put_u32("block_count", 28);
        put_u32("attention.head_count", 32);
        put_u32("attention.head_count_kv", 2);
        put_u32("attention.key_length", 128);
        put_u32("expert_count", 160);
        put_u32("expert_used_count", 16);
        put_u32("expert_feed_forward_length", 512);
        put_u32("expert_gating_func", 2);
        put_u32("leading_dense_block_count", 1);
        put_u32("feed_forward_length", 8192);
        if skip != Some("expert_weights_scale") {
            metadata.insert("minicpm5.expert_weights_scale".to_string(), GgufValue::F32(3.66));
        }
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("minicpm5".to_string()),
        );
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
    fn minicpm5_config_keys() {
        let cfg = ModelConfig::from_gguf(&minicpm5_gguf(None)).expect("from_gguf");
        assert_eq!(cfg.arch_tag(), ModelArch::MiniCpm5);
        assert_eq!(cfg.expert_weights_scale, 3.66);
        assert!(cfg.expert_gating_sigmoid);
        let moe = cfg.moe();
        assert_eq!((moe.n_experts_used, moe.n_experts), (16, 160));
        assert_eq!(cfg.leading_dense_blocks, 1);
        assert_eq!(cfg.dense_ffn_intermediate, 8192);
        for key in [
            "expert_count", "expert_used_count", "expert_weights_scale",
            "expert_gating_func", "leading_dense_block_count", "attention.key_length",
            "feed_forward_length",
        ] {
            let err = ModelConfig::from_gguf(&minicpm5_gguf(Some(key)))
                .expect_err(&format!("missing {key} must error"));
            assert!(format!("{err:#}").contains(key), "{key}: {err:#}");
        }
    }

    /// Synthetic `inkling2_loop` header (KV keys of the Inkling-2 mini GGUF).
    fn inkling2_gguf() -> GgufFile {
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
            GgufValue::Array(
                (0..24).map(|i| GgufValue::Bool(i % 6 != 5)).collect(),
            ),
        );
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("inkling2_loop".to_string()),
        );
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
    fn inkling2_head_count_array_non_uniform_errors() {
        let key = "inkling2_loop.attention.head_count".to_string();
        let arr = |v: &[u32]| GgufValue::Array(v.iter().map(|x| GgufValue::U32(*x)).collect());
        let mut uniform = inkling2_gguf();
        uniform.metadata.insert(key.clone(), arr(&[24; 24]));
        let cfg = ModelConfig::from_gguf(&uniform).expect("uniform array");
        assert_eq!(cfg.n_heads, 24);
        // Positive control: a non-uniform array must error, not take arr[0].
        let mut mixed = inkling2_gguf();
        mixed.metadata.insert(key, arr(&[24, 16]));
        let err = ModelConfig::from_gguf(&mixed).expect_err("non-uniform must error");
        assert!(format!("{err:#}").contains("non-uniform"), "{err:#}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_loop_arch_head_dim_no_rope() {
        let gguf = inkling2_gguf();
        assert_eq!(ModelArch::from_gguf(&gguf), ModelArch::Inkling2Loop);
        let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
        assert_eq!(cfg.arch_tag(), ModelArch::Inkling2Loop);
        assert!(cfg.is_inkling2_loop());
        assert!(cfg.inkling2.is_some());
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.rope.fa.dim_count, 0, "no RoPE: dimension_count 0, not head_dim");
        assert_eq!(cfg.expert_weights_scale, 8.0);
        assert!(cfg.expert_gating_sigmoid);
        // Positive control: a Qwen-family arch with the same missing key keeps the
        // head_dim default (the no-RoPE arm is arch-specific).
        let mut other = inkling2_gguf();
        other.metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("qwen35".to_string()),
        );
        assert_ne!(ModelArch::from_gguf(&other), ModelArch::Inkling2Loop);
    }

    /// Synthetic `qwen4exp` header; `fused_role` adds `blk.0.attn_qkv_gate.weight`
    /// to both `tensors` and `tensor_map` (`tensor_info` reads `tensor_map`).
    fn qwen4exp_disc_gguf(fused_role: bool) -> GgufFile {
        let mut metadata = std::collections::HashMap::new();
        let mut put = |k: &str, v: u32| {
            metadata.insert(format!("qwen4exp.{k}"), GgufValue::U32(v));
        };
        put("embedding_length", 2048);
        put("block_count", 48);
        put("attention.head_count", 16);
        put("attention.head_count_kv", 2);
        put("attention.key_length", 256);
        put("rope.dimension_count", 64);
        put("full_attention_interval", 4);
        put("expert_count", 512);
        put("expert_used_count", 10);
        put("expert_feed_forward_length", 640);
        put("expert_shared_feed_forward_length", 640);
        put("ssm.inner_size", 6144);
        put("ssm.time_step_rank", 48);
        put("ssm.state_size", 128);
        put("ssm.conv_kernel", 4);
        put("ssm.group_count", 16);
        metadata.insert(
            "qwen4exp.rope.dimension_sections".to_string(),
            GgufValue::Array([11u32, 11, 10, 0].iter().map(|v| GgufValue::U32(*v)).collect()),
        );
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("qwen4exp".to_string()),
        );
        let mut tensors = Vec::new();
        let mut tensor_map = std::collections::HashMap::new();
        if fused_role {
            let name = "blk.0.attn_qkv_gate.weight".to_string();
            tensor_map.insert(name.clone(), 0usize);
            tensors.push(crate::model::gguf::TensorInfo {
                name,
                n_dims: 2,
                dims: vec![2048, 16],
                dtype: 0,
                offset: 0,
                n_elements: 2048 * 16,
                shard: 0,
            });
        }
        GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors,
            tensor_map,
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_gguf_qwen4moe_fused_role() {
        let g = qwen4exp_disc_gguf(true);
        assert_eq!(ModelArch::from_gguf(&g), ModelArch::Qwen4Moe);
        let cfg = ModelConfig::from_gguf(&g).expect("from_gguf");
        assert_eq!(cfg.arch_tag(), ModelArch::Qwen4Moe);
        assert_eq!(cfg.arch, "qwen4exp");
        // from_arch_str never yields Qwen4Moe.
        assert_eq!(ModelArch::from_arch_str(&cfg.arch), ModelArch::Qwen4Exp);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_gguf_flash_next_unchanged() {
        let g = qwen4exp_disc_gguf(false);
        assert_eq!(ModelArch::from_gguf(&g), ModelArch::Qwen4Exp);
        let cfg = ModelConfig::from_gguf(&g).expect("from_gguf");
        assert_eq!(cfg.arch_tag(), ModelArch::Qwen4Exp);
        assert!(cfg.arch_override.is_none());
        assert_eq!(cfg.arch, "qwen4exp");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn arch_tag_override() {
        let mut cfg = ModelConfig::from_gguf(&qwen4exp_disc_gguf(false)).expect("from_gguf");
        assert_eq!(cfg.arch_tag(), ModelArch::Qwen4Exp);
        cfg.arch_override = Some(ModelArch::Qwen4Moe);
        assert_eq!(cfg.arch_tag(), ModelArch::Qwen4Moe);
        assert_eq!(cfg.arch, "qwen4exp");
    }

    /// R2: Qwen4-35B-A3B (Qwen4Moe) has a wired vision path; Flash Next
    /// (Qwen4Exp, same `qwen4exp` arch string) stays text-only.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4moe_supports_vision() {
        let mut cfg = ModelConfig::from_gguf(&qwen4exp_disc_gguf(false)).expect("from_gguf");
        assert!(!cfg.supports_vision(), "Qwen4Exp stays text-only");
        cfg.arch_override = Some(ModelArch::Qwen4Moe);
        assert!(cfg.supports_vision());
    }

    /// RV-5: the tombstone KV donor capability is a typed per-arch flag (Gemma 4
    /// only); every other arch, a GDN-free Llama included, stays off.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tombstone_kv_donor_capability_by_arch() {
        let mut cfg = ModelConfig::from_gguf(&qwen4exp_disc_gguf(false)).expect("from_gguf");
        assert!(!cfg.supports_fa_tombstone_kv_donor());
        for (arch, want) in [
            (ModelArch::Gemma4, true),
            (ModelArch::Llama, false),
            (ModelArch::Qwen35Moe, false),
            (ModelArch::Qwen4Moe, false),
        ] {
            cfg.arch_override = Some(arch);
            assert_eq!(cfg.supports_fa_tombstone_kv_donor(), want, "{arch:?}");
        }
    }

    /// Real headers; env paths required (panics when unset).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4M_GGUF and LAIATH_FN_GGUF real shard paths"]
    fn from_gguf_real_headers() {
        let q4m = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must be set");
        let fnx = std::env::var("LAIATH_FN_GGUF").expect("LAIATH_FN_GGUF must be set");
        let g = GgufFile::open(std::path::Path::new(&q4m)).expect("open Qwen4-35B-A3B");
        assert_eq!(ModelArch::from_gguf(&g), ModelArch::Qwen4Moe);
        let g = GgufFile::open(std::path::Path::new(&fnx)).expect("open Flash Next");
        assert_eq!(ModelArch::from_gguf(&g), ModelArch::Qwen4Exp);
    }
}

#[cfg(test)]
mod qwen4exp_tests {
    use super::*;

    fn qwen4exp_gguf(with_group_count: bool) -> GgufFile {
        let mut metadata = std::collections::HashMap::new();
        let mut put = |k: &str, v: u32| { metadata.insert(format!("qwen4exp.{k}"), GgufValue::U32(v)); };
        put("embedding_length", 2048);
        put("block_count", 48);
        put("attention.head_count", 16);
        put("attention.head_count_kv", 2);
        put("attention.key_length", 256);
        put("rope.dimension_count", 64);
        put("full_attention_interval", 4);
        put("expert_count", 512);
        put("expert_used_count", 10);
        put("expert_feed_forward_length", 640);
        put("expert_shared_feed_forward_length", 640);
        put("ssm.inner_size", 6144);
        put("ssm.time_step_rank", 48);
        put("ssm.state_size", 128);
        put("ssm.conv_kernel", 4);
        if with_group_count {
            put("ssm.group_count", 16);
        }
        metadata.insert(
            "qwen4exp.rope.dimension_sections".to_string(),
            GgufValue::Array([11u32, 11, 10, 0].iter().map(|v| GgufValue::U32(*v)).collect()),
        );
        metadata.insert("general.architecture".to_string(), GgufValue::String("qwen4exp".to_string()));
        GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors: Vec::new(),
            tensor_map: std::collections::HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-arch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4exp_hparams_from_kv() {
        assert_eq!(ModelArch::from_arch_str("qwen4exp"), ModelArch::Qwen4Exp);
        let cfg = ModelConfig::from_gguf(&qwen4exp_gguf(true)).expect("from_gguf");
        assert_eq!(cfg.arch_tag(), ModelArch::Qwen4Exp);
        assert_eq!(cfg.n_layers, 48);
        assert_eq!(cfg.layer_types.len(), 48);
        for (i, t) in cfg.layer_types.iter().enumerate() {
            let want = if i % 4 == 3 { LayerType::FullAttention } else { LayerType::Gdn };
            assert_eq!(*t, want, "layer {i}");
        }
        let moe = cfg.moe.as_ref().expect("moe");
        assert_eq!((moe.n_experts, moe.n_experts_used), (512, 10));
        assert_eq!((moe.intermediate_size, moe.shared_intermediate), (640, 640));
        let gdn = cfg.gdn.as_ref().expect("gdn");
        assert_eq!((gdn.n_v_heads, gdn.n_qk_heads, gdn.group_count), (48, 16, 16));
        assert_eq!(cfg.rope.fa.mrope_section, Some([11, 11, 10]));
        assert!(ModelConfig::from_gguf(&qwen4exp_gguf(false)).is_err(), "missing ssm.group_count must error");
    }
}
