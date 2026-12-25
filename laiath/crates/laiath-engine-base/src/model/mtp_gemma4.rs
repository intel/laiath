// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Gemma 4 MTP head weights (Gemma4Assistant arch).
//
// Architectural diff vs Qwen 3.5/3.6 MTP (`mtp.rs`, single block, MoE):
//   * 4 layers (3 SWA + 1 FA — mirrors main 30-layer hybrid pattern in miniature).
//   * DENSE MLP only — no MoE / shared expert / router.
//   * Hidden 1024 (vs main backbone 2816). pre_projection consumes
//     2*backbone=5632 -> 1024; post_projection projects 1024 -> 2816.
//   * Hybrid head_dim per layer: SWA=256 (n_kv=8, theta=1e4, full rotation),
//     FA=512 (n_kv=2, theta=1e6, partial_rotary=0.25).
//   * Per-layer scalar (Gemma 4 quirk; same idiom as main `layer_output_scale`).
//   * q_norm only — no k_norm/v_norm. K/V are shared from MAIN (cross-attention
//     via `shared_kv_states` at forward time; num_kv_shared_layers=4 means all
//     4 MTP layers borrow main's last-layer-per-type K/V).
//   * Tied LM head (lm_head shares model.embed_tokens; vocab=262144 × 1024).
//
// This file is the LOADER ONLY. Forward path lives in
// `drafts::gemma4_mtp.rs` (Phase 3) and consumes these resident weights.

#[cfg(feature = "sycl")]
use std::fs::File;
#[cfg(feature = "sycl")]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "sycl")]
use std::time::Instant;

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceArena, DeviceView, GpuDevice};

#[cfg(feature = "sycl")]
use super::gguf::GgufFile;
#[cfg(feature = "sycl")]
use super::weight_util::tensor_byte_size;

/// MTP layer-type tag mirroring the main model `LayerType`. Encoded in the
/// `gemma4_mtp.layer_types` GGUF KV array as `"sliding_attention"` or
/// `"full_attention"` strings (matching the upstream HF `text_config.layer_types`).
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gemma4MtpLayerKind {
    SlidingWindow,
    FullAttention,
}

#[cfg(feature = "sycl")]
impl Gemma4MtpLayerKind {
    fn parse(s: &str) -> Result<Self, anyhow::Error> {
        match s {
            "sliding_attention" => Ok(Self::SlidingWindow),
            "full_attention" => Ok(Self::FullAttention),
            other => Err(anyhow::anyhow!("unknown gemma4_mtp.layer_types value {other:?}")),
        }
    }
}

/// Parsed config from the gemma4_mtp GGUF metadata. Mirrors the HF
/// `Gemma4AssistantConfig.text_config` shape so the forward path consumes
/// the same numerical constants as `transformers.models.gemma4_assistant`.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone)]
pub struct Gemma4MtpConfig {
    pub n_layers: usize,           // gemma4_mtp.block_count = 4
    pub hidden: usize,             // gemma4_mtp.embedding_length = 1024
    pub backbone_hidden: usize,    // gemma4_mtp.backbone_hidden_size = 2816
    pub intermediate: usize,       // gemma4_mtp.feed_forward_length = 8192
    pub vocab: usize,              // gemma4_mtp.vocab_size = 262144
    pub n_heads: usize,            // gemma4_mtp.attention.head_count = 16
    pub n_kv_swa: usize,           // gemma4_mtp.attention.head_count_kv_swa = 8
    pub n_kv_fa: usize,            // gemma4_mtp.attention.head_count_kv_fa = 2
    pub head_dim_swa: usize,       // gemma4_mtp.attention.key_length_swa = 256
    pub head_dim_fa: usize,        // gemma4_mtp.attention.key_length_fa = 512
    pub sliding_window: usize,     // gemma4_mtp.attention.sliding_window = 1024
    pub rms_eps: f32,              // gemma4_mtp.attention.layer_norm_rms_epsilon = 1e-6
    pub theta_swa: f32,            // gemma4_mtp.rope.theta_swa = 1e4
    pub theta_fa: f32,             // gemma4_mtp.rope.theta_fa = 1e6
    pub partial_fa: f32,           // gemma4_mtp.rope.partial_fa = 0.25
    pub layer_types: Vec<Gemma4MtpLayerKind>,
    pub tie_word_embeddings: bool, // = true
    pub k_eq_v: bool,              // = true (matches main FA k=v idiom)
    pub num_kv_shared_layers: usize, // = 4 (all MTP layers cross-attend to main)
}

#[cfg(feature = "sycl")]
impl Gemma4MtpConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, anyhow::Error> {
        use anyhow::Context;
        use crate::model::gguf::GgufValue;

        let g = |k: &str| gguf.get_u32(k)
            .with_context(|| format!("gemma4_mtp: missing u32 KV {k}"));
        let f = |k: &str| gguf.get_f32(k)
            .with_context(|| format!("gemma4_mtp: missing f32 KV {k}"));

        let n_layers = g("gemma4_mtp.block_count")? as usize;
        let hidden = g("gemma4_mtp.embedding_length")? as usize;
        let backbone_hidden = g("gemma4_mtp.backbone_hidden_size")? as usize;
        let intermediate = g("gemma4_mtp.feed_forward_length")? as usize;
        let vocab = g("gemma4_mtp.vocab_size")? as usize;
        let n_heads = g("gemma4_mtp.attention.head_count")? as usize;
        let n_kv_swa = g("gemma4_mtp.attention.head_count_kv_swa")? as usize;
        let n_kv_fa = g("gemma4_mtp.attention.head_count_kv_fa")? as usize;
        let head_dim_swa = g("gemma4_mtp.attention.key_length_swa")? as usize;
        let head_dim_fa = g("gemma4_mtp.attention.key_length_fa")? as usize;
        let sliding_window = g("gemma4_mtp.attention.sliding_window")? as usize;
        let rms_eps = f("gemma4_mtp.attention.layer_norm_rms_epsilon")?;
        let theta_swa = f("gemma4_mtp.rope.theta_swa")?;
        let theta_fa = f("gemma4_mtp.rope.theta_fa")?;
        let partial_fa = f("gemma4_mtp.rope.partial_fa")?;
        let num_kv_shared_layers = g("gemma4_mtp.num_kv_shared_layers")? as usize;

        let layer_types_arr = gguf.metadata.get("gemma4_mtp.layer_types")
            .and_then(|v| match v {
                GgufValue::Array(arr) => Some(arr),
                _ => None,
            })
            .context("gemma4_mtp.layer_types missing or not an array")?;
        anyhow::ensure!(
            layer_types_arr.len() == n_layers,
            "gemma4_mtp.layer_types len {} != block_count {}",
            layer_types_arr.len(), n_layers,
        );
        let layer_types: Vec<Gemma4MtpLayerKind> = layer_types_arr.iter()
            .map(|v| v.as_str()
                .ok_or_else(|| anyhow::anyhow!("gemma4_mtp.layer_types entry not a string"))
                .and_then(Gemma4MtpLayerKind::parse))
            .collect::<Result<_, _>>()?;

        let tie_word_embeddings = gguf.metadata.get("gemma4_mtp.tie_word_embeddings")
            .and_then(|v| match v { GgufValue::Bool(b) => Some(*b), _ => None })
            .unwrap_or(true);
        let k_eq_v = gguf.metadata.get("gemma4_mtp.attention.k_eq_v")
            .and_then(|v| match v { GgufValue::Bool(b) => Some(*b), _ => None })
            .unwrap_or(true);

        Ok(Self {
            n_layers, hidden, backbone_hidden, intermediate, vocab,
            n_heads, n_kv_swa, n_kv_fa, head_dim_swa, head_dim_fa,
            sliding_window, rms_eps, theta_swa, theta_fa, partial_fa,
            layer_types, tie_word_embeddings, k_eq_v, num_kv_shared_layers,
        })
    }

    /// Per-layer KV head count and head_dim (varies between SWA / FA arms).
    pub fn layer_dims(&self, i: usize) -> (usize, usize) {
        match self.layer_types[i] {
            Gemma4MtpLayerKind::SlidingWindow => (self.n_kv_swa, self.head_dim_swa),
            Gemma4MtpLayerKind::FullAttention => (self.n_kv_fa, self.head_dim_fa),
        }
    }
}

/// One MTP transformer layer's resident weights.
///
/// Q-projection is per-layer (varying head_dim/n_kv); K/V are sourced from the
/// main model via `shared_kv_states`, so this struct deliberately omits any
/// k_proj / v_proj tensors. q_norm is the only attention norm here; main's
/// shared K is already normed at the source.
#[cfg(feature = "sycl")]
pub struct Gemma4MtpLayerWeights {
    pub kind: Gemma4MtpLayerKind,
    /// Per-layer learned scalar (single F32). Stored as a host scalar to
    /// match `LayerWeights.layer_scalar` on the main path.
    pub layer_scalar: f32,

    // ----- Norms (all F32; GemmaRMSNorm convention: stored as-is, +1 at compute) -----
    pub attn_norm: DeviceView<f32>,            // [hidden=1024]
    pub post_attention_norm: DeviceView<f32>,  // [hidden]
    pub ffn_norm: DeviceView<f32>,             // [hidden] (pre-FFN)
    pub post_ffw_norm: DeviceView<f32>,        // [hidden] (post-FFN)
    pub attn_q_norm: DeviceView<f32>,          // [head_dim] — per-head Q norm

    // ----- Attention -----
    /// Q projection. Shape is layer-dependent: [n_heads*head_dim, hidden]
    ///   * SWA: 16*256 = 4096
    ///   * FA:  16*512 = 8192
    /// Q8_0 packed AOS — SOA conversion happens in Phase 3.
    pub attn_q: DeviceView<u8>,
    /// Output projection. Shape: [hidden, n_heads*head_dim]
    pub attn_output: DeviceView<u8>,

    // ----- Dense MLP (no MoE) -----
    pub ffn_gate: DeviceView<u8>,              // [intermediate=8192, hidden]
    pub ffn_up:   DeviceView<u8>,              // [intermediate, hidden]
    pub ffn_down: DeviceView<u8>,              // [hidden, intermediate]

    // ----- Phase-3 SOA views (batched draft head, `_soa_bf16in_m`) -----
    /// SOA `(scales, values)` split of each Q8_0 matvec weight above,
    /// built once at load via `split_q8_to_soa`. The AOS views stay
    /// authoritative for the N=1 / verify-reference single-row path; the
    /// SOA pair feeds the batched-N `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m`
    /// dispatch. `None` only on the (unreachable) failed-conversion path.
    pub attn_q_soa: (DeviceView<u8>, DeviceView<u8>),
    pub attn_output_soa: (DeviceView<u8>, DeviceView<u8>),
    pub ffn_gate_soa: (DeviceView<u8>, DeviceView<u8>),
    pub ffn_up_soa: (DeviceView<u8>, DeviceView<u8>),
    pub ffn_down_soa: (DeviceView<u8>, DeviceView<u8>),
}

/// Resident MTP head weights for the gemma4_mtp arch.
///
/// All quantized weights are Q8_0 packed AOS at load time; SOA splitting
/// (`split_q8_to_soa`) for the bf16in fast path is deferred to Phase 3
/// (mirrors main `convert_layers_q8_to_soa`'s timing).
#[cfg(feature = "sycl")]
pub struct MtpHeadWeightsGemma4Soa {
    pub config: Gemma4MtpConfig,

    /// Token embedding. Q8_0; tied with lm_head (no separate output tensor in
    /// the GGUF — lm_head reuses these bytes per HF `tie_word_embeddings`).
    /// Shape: [vocab=262144, hidden=1024].
    pub token_embd: DeviceView<u8>,
    /// Final pre-LM-head RMS norm. F32 [hidden=1024].
    pub output_norm: DeviceView<f32>,

    /// pre_projection: 2*backbone (5632) -> hidden (1024). Q8_0.
    pub pre_projection: DeviceView<u8>,
    /// post_projection: hidden (1024) -> backbone (2816). Q8_0.
    pub post_projection: DeviceView<u8>,

    // ----- Phase-3 SOA views (batched draft head, `_soa_bf16in_m`) -----
    /// SOA `(scales, values)` of `token_embd` (tied LM head weight). Used
    /// ONLY as the batched LM-head matvec weight in
    /// `batched_mtp_draft_step_gemma4_n_sessions`; the embed *gather* still
    /// reads the AOS `token_embd` bytes (host-side dequant of one row).
    pub token_embd_soa: (DeviceView<u8>, DeviceView<u8>),
    /// SOA split of `pre_projection` / `post_projection` for the batched path.
    pub pre_projection_soa: (DeviceView<u8>, DeviceView<u8>),
    pub post_projection_soa: (DeviceView<u8>, DeviceView<u8>),

    pub layers: Vec<Gemma4MtpLayerWeights>,

    _arena: DeviceArena,
    /// Backing arena for the Phase-3 SOA views (kept alive alongside the
    /// AOS `_arena`). Separate so the SOA conversion is a self-contained
    /// add-on that doesn't reshape the original arena sizing.
    _soa_arena: DeviceArena,
}

/// Split packed Q8_0 bytes into SOA `(scales, values)`. Byte-identical to
/// `weights.rs::split_q8_to_soa` (mirrored here to avoid widening that
/// module's visibility for this single consumer). Each Q8_0 block is 34
/// bytes = `[d: fp16(2) || qs: int8[32](32)]`; output is contiguous fp16
/// scales then contiguous int8 values, the layout
/// `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` consumes.
#[cfg(feature = "sycl")]
fn split_q8_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let block_bytes = 34;
    let n_blocks = packed.len() / block_bytes;
    let mut scales = Vec::with_capacity(n_blocks * 2);
    let mut values = Vec::with_capacity(n_blocks * 32);
    for b in 0..n_blocks {
        let off = b * block_bytes;
        scales.extend_from_slice(&packed[off..off + 2]);
        values.extend_from_slice(&packed[off + 2..off + 34]);
    }
    (scales, values)
}

/// Download a Q8_0 AOS `DeviceView`, split to SOA, and re-upload into
/// `soa_arena`. Returns the `(scales, values)` view pair. One D->H + two
/// H->D copies per tensor — only at load time.
#[cfg(feature = "sycl")]
fn soa_convert_view(
    dv: &DeviceView<u8>,
    soa_arena: &mut DeviceArena,
) -> Result<(DeviceView<u8>, DeviceView<u8>), anyhow::Error> {
    let mut host = vec![0u8; dv.len()];
    dv.copy_to_host(&mut host)?;
    let (scales, values) = split_q8_to_soa(&host);
    let sv = soa_arena.alloc::<u8>(scales.len())?;
    sv.copy_from_host(&scales)?;
    let vv = soa_arena.alloc::<u8>(values.len())?;
    vv.copy_from_host(&values)?;
    Ok((sv, vv))
}

#[cfg(feature = "sycl")]
fn load_q8_packed(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
) -> Result<DeviceView<u8>, anyhow::Error> {
    use anyhow::Context;
    let &idx = gguf.tensor_map.get(name)
        .with_context(|| format!("gemma4_mtp tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    anyhow::ensure!(info.dtype == 8,
        "gemma4_mtp {name}: expected Q8_0 (dtype=8), got {} ({})", info.dtype, info.dtype_name());
    let byte_size = tensor_byte_size(info);
    let offset = gguf.tensor_data_offset(info);
    let view = arena.alloc::<u8>(byte_size)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; byte_size];
    file.read_exact(&mut buf)?;
    view.copy_from_host(&buf)?;
    Ok(view)
}

#[cfg(feature = "sycl")]
fn load_f32_norm(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
) -> Result<DeviceView<f32>, anyhow::Error> {
    use anyhow::Context;
    let &idx = gguf.tensor_map.get(name)
        .with_context(|| format!("gemma4_mtp tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    anyhow::ensure!(info.dtype == 0,
        "gemma4_mtp {name}: expected F32 (dtype=0), got {} ({})", info.dtype, info.dtype_name());
    let n = info.n_elements as usize;
    let offset = gguf.tensor_data_offset(info);
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = vec![0u8; n * 4];
    file.read_exact(&mut bytes)?;
    let floats: Vec<f32> = bytes.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let view = arena.alloc::<f32>(n)?;
    view.copy_from_host(&floats)?;
    Ok(view)
}

#[cfg(feature = "sycl")]
fn load_f32_scalar(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
) -> Result<f32, anyhow::Error> {
    use anyhow::Context;
    let &idx = gguf.tensor_map.get(name)
        .with_context(|| format!("gemma4_mtp tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    anyhow::ensure!(info.dtype == 0,
        "gemma4_mtp {name}: expected F32 scalar, got {} ({})", info.dtype, info.dtype_name());
    anyhow::ensure!(info.n_elements == 1,
        "gemma4_mtp {name}: expected scalar (n_elements=1), got {}", info.n_elements);
    let offset = gguf.tensor_data_offset(info);
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = [0u8; 4];
    file.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

#[cfg(feature = "sycl")]
impl MtpHeadWeightsGemma4Soa {
    /// Architecture probe — returns true iff this GGUF's
    /// `general.architecture` is `"gemma4_mtp"`.
    pub fn is_gemma4_mtp_gguf(gguf: &GgufFile) -> bool {
        gguf.get_str("general.architecture")
            .map(|s| s == "gemma4_mtp")
            .unwrap_or(false)
    }

    /// Load Gemma 4 MTP head from a separate GGUF file.
    ///
    /// Tensor inventory (48 total, matches the converter):
    ///   * 4 globals: token_embd, output_norm, pre_projection, post_projection
    ///   * 11 per-layer × 4 layers = 44
    ///       attn_norm, post_attention_norm, ffn_norm, post_ffw_norm,
    ///       attn_q_norm, layer_scalar, attn_q, attn_output,
    ///       ffn_gate, ffn_up, ffn_down
    pub fn load(path: &str, gpu: &GpuDevice) -> Result<Self, anyhow::Error> {
        use anyhow::Context;

        let t0 = Instant::now();
        let gguf = GgufFile::open(path)?;

        anyhow::ensure!(
            Self::is_gemma4_mtp_gguf(&gguf),
            "gemma4_mtp loader: expected general.architecture=gemma4_mtp, got {:?}",
            gguf.get_str("general.architecture").ok(),
        );

        let config = Gemma4MtpConfig::from_gguf(&gguf)
            .context("parse gemma4_mtp config from GGUF KV")?;
        eprintln!(
            "[mtp_gemma4] Loading from {} ({} tensors, {} layers, hidden={}, backbone={}, vocab={})",
            path, gguf.tensors.len(), config.n_layers,
            config.hidden, config.backbone_hidden, config.vocab,
        );

        // Compute total arena size up front so all 48 tensors land in one
        // DeviceArena (matches the existing `MtpHeadWeightsSoa::load` pattern
        // — many small allocs trip Level Zero OUT_OF_RESOURCES).
        let mut total_bytes = 0usize;
        let mut bump = |info_name: &str| -> Result<(), anyhow::Error> {
            let &idx = gguf.tensor_map.get(info_name)
                .with_context(|| format!("gemma4_mtp tensor missing: {info_name}"))?;
            let info = &gguf.tensors[idx];
            // F32 scalar (layer_scalar) lives on host; everything else lands in arena.
            if !info_name.ends_with(".layer_scalar") {
                let sz = if info.dtype == 0 {
                    info.n_elements as usize * 4
                } else {
                    tensor_byte_size(info)
                };
                total_bytes += sz;
                total_bytes = (total_bytes + 15) & !15; // 16B align between tensors
            }
            Ok(())
        };
        bump("mtp.token_embd.weight")?;
        bump("mtp.output_norm.weight")?;
        bump("mtp.pre_projection.weight")?;
        bump("mtp.post_projection.weight")?;
        for i in 0..config.n_layers {
            let p = format!("mtp.blk.{i}");
            for n in [
                "attn_norm.weight",
                "post_attention_norm.weight",
                "ffn_norm.weight",
                "post_ffw_norm.weight",
                "attn_q_norm.weight",
                "attn_q.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
                "layer_scalar",
            ] {
                bump(&format!("{p}.{n}"))?;
            }
        }
        total_bytes += 4096; // arena alignment headroom

        // Phase-3 SOA arena: the split (scales || values) of a Q8_0 tensor is
        // exactly its packed byte count, so size = sum of the 8 matvec tensors'
        // AOS bytes + per-alloc 16B alignment headroom (2 allocs/tensor).
        let mut soa_bytes = 0usize;
        let mut bump_soa = |info_name: &str| -> Result<(), anyhow::Error> {
            let &idx = gguf.tensor_map.get(info_name)
                .with_context(|| format!("gemma4_mtp tensor missing: {info_name}"))?;
            let info = &gguf.tensors[idx];
            soa_bytes += tensor_byte_size(info);
            soa_bytes += 64; // 2 allocs * 16B align + slack per tensor
            Ok(())
        };
        bump_soa("mtp.token_embd.weight")?;
        bump_soa("mtp.pre_projection.weight")?;
        bump_soa("mtp.post_projection.weight")?;
        for i in 0..config.n_layers {
            let p = format!("mtp.blk.{i}");
            for n in ["attn_q.weight", "attn_output.weight",
                      "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                bump_soa(&format!("{p}.{n}"))?;
            }
        }
        soa_bytes += 4096;

        eprintln!("[mtp_gemma4] Arena size: {:.1} MB (+ {:.1} MB SOA)",
            total_bytes as f64 / 1024.0 / 1024.0,
            soa_bytes as f64 / 1024.0 / 1024.0);
        let mut arena = DeviceArena::new(gpu, total_bytes)?;
        memtrace_alloc!(scope = "mtp.weights", bytes = total_bytes, device = "gpu");
        let mut soa_arena = DeviceArena::new(gpu, soa_bytes)?;
        memtrace_alloc!(scope = "mtp.weights.soa", bytes = soa_bytes, device = "gpu");
        let mut file = File::open(path)?;

        // ----- Globals -----
        let token_embd = load_q8_packed("mtp.token_embd.weight", &gguf, &mut file, &mut arena)?;
        let output_norm = load_f32_norm("mtp.output_norm.weight", &gguf, &mut file, &mut arena)?;
        let pre_projection = load_q8_packed("mtp.pre_projection.weight", &gguf, &mut file, &mut arena)?;
        let post_projection = load_q8_packed("mtp.post_projection.weight", &gguf, &mut file, &mut arena)?;

        // Phase-3 SOA splits of the global matvec weights.
        let token_embd_soa = soa_convert_view(&token_embd, &mut soa_arena)?;
        let pre_projection_soa = soa_convert_view(&pre_projection, &mut soa_arena)?;
        let post_projection_soa = soa_convert_view(&post_projection, &mut soa_arena)?;

        // Sanity-check projection shapes against the parsed config.
        {
            let pre_idx = gguf.tensor_map["mtp.pre_projection.weight"];
            let pre_info = &gguf.tensors[pre_idx];
            anyhow::ensure!(
                pre_info.n_elements as usize == config.hidden * (2 * config.backbone_hidden),
                "pre_projection n_elements {} != hidden*2*backbone {}*{}",
                pre_info.n_elements, config.hidden, 2 * config.backbone_hidden,
            );
            let post_idx = gguf.tensor_map["mtp.post_projection.weight"];
            let post_info = &gguf.tensors[post_idx];
            anyhow::ensure!(
                post_info.n_elements as usize == config.backbone_hidden * config.hidden,
                "post_projection n_elements {} != backbone*hidden {}*{}",
                post_info.n_elements, config.backbone_hidden, config.hidden,
            );
        }

        // ----- Per-layer -----
        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let p = format!("mtp.blk.{i}");
            let kind = config.layer_types[i];
            let (n_kv, head_dim) = config.layer_dims(i);

            let attn_norm = load_f32_norm(&format!("{p}.attn_norm.weight"), &gguf, &mut file, &mut arena)?;
            let post_attention_norm = load_f32_norm(&format!("{p}.post_attention_norm.weight"), &gguf, &mut file, &mut arena)?;
            let ffn_norm = load_f32_norm(&format!("{p}.ffn_norm.weight"), &gguf, &mut file, &mut arena)?;
            let post_ffw_norm = load_f32_norm(&format!("{p}.post_ffw_norm.weight"), &gguf, &mut file, &mut arena)?;
            let attn_q_norm = load_f32_norm(&format!("{p}.attn_q_norm.weight"), &gguf, &mut file, &mut arena)?;
            let layer_scalar = load_f32_scalar(&format!("{p}.layer_scalar"), &gguf, &mut file)?;

            let attn_q = load_q8_packed(&format!("{p}.attn_q.weight"), &gguf, &mut file, &mut arena)?;
            let attn_output = load_q8_packed(&format!("{p}.attn_output.weight"), &gguf, &mut file, &mut arena)?;
            let ffn_gate = load_q8_packed(&format!("{p}.ffn_gate.weight"), &gguf, &mut file, &mut arena)?;
            let ffn_up = load_q8_packed(&format!("{p}.ffn_up.weight"), &gguf, &mut file, &mut arena)?;
            let ffn_down = load_q8_packed(&format!("{p}.ffn_down.weight"), &gguf, &mut file, &mut arena)?;

            // Shape sanity (catches silent rank/transpose bugs in the converter).
            {
                let q_info = &gguf.tensors[gguf.tensor_map[&format!("{p}.attn_q.weight")]];
                anyhow::ensure!(
                    q_info.n_elements as usize == config.n_heads * head_dim * config.hidden,
                    "layer {i} ({kind:?}) attn_q n_elements {} != n_heads*head_dim*hidden = {}*{}*{}",
                    q_info.n_elements, config.n_heads, head_dim, config.hidden,
                );
                let o_info = &gguf.tensors[gguf.tensor_map[&format!("{p}.attn_output.weight")]];
                anyhow::ensure!(
                    o_info.n_elements as usize == config.hidden * config.n_heads * head_dim,
                    "layer {i} ({kind:?}) attn_output shape mismatch",
                );
                let qn_info = &gguf.tensors[gguf.tensor_map[&format!("{p}.attn_q_norm.weight")]];
                anyhow::ensure!(
                    qn_info.n_elements as usize == head_dim,
                    "layer {i} ({kind:?}) attn_q_norm n_elements {} != head_dim {}",
                    qn_info.n_elements, head_dim,
                );
            }
            // n_kv is unused in this struct (K/V come from main); keep the
            // probe for forward path consumers.
            let _ = n_kv;

            // Phase-3 SOA splits of this layer's matvec weights.
            let attn_q_soa = soa_convert_view(&attn_q, &mut soa_arena)?;
            let attn_output_soa = soa_convert_view(&attn_output, &mut soa_arena)?;
            let ffn_gate_soa = soa_convert_view(&ffn_gate, &mut soa_arena)?;
            let ffn_up_soa = soa_convert_view(&ffn_up, &mut soa_arena)?;
            let ffn_down_soa = soa_convert_view(&ffn_down, &mut soa_arena)?;

            layers.push(Gemma4MtpLayerWeights {
                kind, layer_scalar,
                attn_norm, post_attention_norm, ffn_norm, post_ffw_norm, attn_q_norm,
                attn_q, attn_output,
                ffn_gate, ffn_up, ffn_down,
                attn_q_soa, attn_output_soa, ffn_gate_soa, ffn_up_soa, ffn_down_soa,
            });
        }

        let elapsed = t0.elapsed();
        eprintln!(
            "[mtp_gemma4] Loaded {:.1} MB in {:.2}s ({:.1} MB/s, {} layers)",
            arena.used() as f64 / 1024.0 / 1024.0,
            elapsed.as_secs_f64(),
            arena.used() as f64 / 1024.0 / 1024.0 / elapsed.as_secs_f64().max(1e-6),
            config.n_layers,
        );

        Ok(Self {
            config,
            token_embd, output_norm, pre_projection, post_projection,
            token_embd_soa, pre_projection_soa, post_projection_soa,
            layers,
            _arena: arena,
            _soa_arena: soa_arena,
        })
    }
}
