// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Dense Qwen3 model support — BF16 safetensors loader and config.
//!
//! This module is the Option-B isolated dense path (see `.laiath/tasks/
//! 04-20-qwen3-8b-dflash/design.md` §3). It lives beside the existing
//! GGUF/MoE/GDN `weights.rs` and `forward.rs`, not inside them, so work
//! on DFlash does NOT touch the Qwen3.5-35B-A3B code path that recently
//! hit 96% MTP acceptance.
//!
//! Current scope (#81c):
//!   - `Qwen3DenseConfig::from_hf_config_json` — parse HF `config.json`.
//!   - `Qwen3DenseWeights::load_from_safetensors` — stream every tensor
//!     from shard files to GPU buffers, one at a time, so peak host
//!     memory stays bounded by the largest single tensor (~1.25 GB for
//!     embed/lm_head; ~150 MB for layer projections).
//!
//! Forward pass (`dense_prefill`, `dense_decode_step`) lands in #81d.

use std::path::Path;
#[cfg(feature = "sycl")]
use std::path::PathBuf;
#[cfg(feature = "sycl")]
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
#[cfg(feature = "sycl")]
use anyhow::bail;

#[cfg(feature = "sycl")]
use super::safetensors::{SafetensorDtype, SafetensorsIndex};

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Qwen3DenseConfig {
    pub arch: String,            // "qwen3"
    pub hidden_size: usize,      // 4096
    pub n_layers: usize,         // 36
    pub vocab_size: usize,       // 151936
    pub n_heads: usize,          // 32
    pub n_kv_heads: usize,       // 8
    pub head_dim: usize,         // 128
    pub intermediate_size: usize, // 12288
    pub rms_eps: f32,            // 1e-6
    pub rope_theta: f32,         // 1e6
    pub rope_dim: usize,         // = head_dim (128)
    pub max_position: usize,     // 40960
    pub bos_token_id: u32,       // 151643
    pub eos_token_id: u32,       // 151645
    pub tie_word_embeddings: bool, // false for Qwen3-8B
}

impl Qwen3DenseConfig {
    /// Parse an HF `config.json` (e.g. Qwen3-8B's).
    ///
    /// Fails loudly if required numeric fields are missing — we want the
    /// loader to abort before GPU allocation if the config is wrong, rather
    /// than silently default to mismatched shapes.
    pub fn from_hf_config_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading HF config.json at {path:?}"))?;
        let json: serde_json::Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing HF config.json at {path:?}"))?;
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
        fn s<'a>(
            obj: &'a serde_json::Map<String, serde_json::Value>,
            k: &str,
        ) -> Result<&'a str> {
            obj.get(k)
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("config.json missing string field `{k}`"))
        }

        let arch = s(obj, "model_type").unwrap_or("qwen3").to_string();
        let hidden_size = u(obj, "hidden_size")? as usize;
        let n_layers = u(obj, "num_hidden_layers")? as usize;
        let vocab_size = u(obj, "vocab_size")? as usize;
        let n_heads = u(obj, "num_attention_heads")? as usize;
        let n_kv_heads = u(obj, "num_key_value_heads")? as usize;
        let head_dim = u(obj, "head_dim").unwrap_or((hidden_size / n_heads) as u64) as usize;
        let intermediate_size = u(obj, "intermediate_size")? as usize;
        let rms_eps = f(obj, "rms_norm_eps")? as f32;
        let rope_theta = f(obj, "rope_theta")? as f32;
        // `rope.dimension_count` isn't in the HF config; Qwen3 applies RoPE to
        // the full head_dim.
        let rope_dim = head_dim;
        let max_position = u(obj, "max_position_embeddings")? as usize;
        let bos = u(obj, "bos_token_id").unwrap_or(151643) as u32;
        let eos = match obj.get("eos_token_id") {
            Some(serde_json::Value::Number(n)) => n.as_u64().unwrap_or(151645) as u32,
            // HF sometimes lists a list of EOS ids; we take the first.
            Some(serde_json::Value::Array(a)) => a.first()
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(151645),
            _ => 151645,
        };
        let tie_word_embeddings = obj.get("tie_word_embeddings")
            .and_then(|v| v.as_bool()).unwrap_or(false);

        // Sanity: head_dim * n_heads must cover the attention output width we
        // expect (in Qwen3 this equals hidden_size, but some arches diverge).
        if head_dim * n_heads != hidden_size {
            // Not fatal — Qwen3 allows head_dim * n_heads != hidden_size in
            // principle — but worth a loud warning so a silent regression
            // surfaces early.
            eprintln!(
                "[qwen3-dense] warning: head_dim ({head_dim}) * n_heads ({n_heads}) = {} != hidden_size ({hidden_size})",
                head_dim * n_heads,
            );
        }

        Ok(Self {
            arch,
            hidden_size,
            n_layers,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            intermediate_size,
            rms_eps,
            rope_theta,
            rope_dim,
            max_position,
            bos_token_id: bos,
            eos_token_id: eos,
            tie_word_embeddings,
        })
    }
}

// ---------------------------------------------------------------------------
// Weights (GPU-resident)
// ---------------------------------------------------------------------------

/// Per-layer BF16 projections + F32 norms. 36 of these for Qwen3-8B.
#[cfg(feature = "sycl")]
pub struct Qwen3DenseLayer {
    /// RMSNorm on the pre-attention hidden state. F32 (BF16 norms are lossy
    /// and the kernels expect F32).
    pub input_norm: DeviceBuffer<f32>,    // [hidden]
    pub post_attn_norm: DeviceBuffer<f32>, // [hidden]

    /// Attention projections. BF16 as stored in safetensors.
    /// Shapes match HF layout `out_features x in_features`:
    ///   q_proj   [n_heads    * head_dim, hidden]  = [4096, 4096]
    ///   k_proj   [n_kv_heads * head_dim, hidden]  = [1024, 4096]
    ///   v_proj   [n_kv_heads * head_dim, hidden]  = [1024, 4096]
    ///   o_proj   [hidden, n_heads * head_dim]     = [4096, 4096]
    pub q_proj: DeviceBuffer<u16>,
    pub k_proj: DeviceBuffer<u16>,
    pub v_proj: DeviceBuffer<u16>,
    pub o_proj: DeviceBuffer<u16>,

    /// Per-head RMSNorm on Q and K (Qwen3 specific — applied after projection,
    /// before RoPE).
    pub q_norm: DeviceBuffer<f32>,        // [head_dim]
    pub k_norm: DeviceBuffer<f32>,        // [head_dim]

    /// SwiGLU MLP. BF16.
    ///   gate_proj [intermediate, hidden]       = [12288, 4096]
    ///   up_proj   [intermediate, hidden]       = [12288, 4096]
    ///   down_proj [hidden,       intermediate] = [4096, 12288]
    pub gate_proj: DeviceBuffer<u16>,
    pub up_proj:   DeviceBuffer<u16>,
    pub down_proj: DeviceBuffer<u16>,
}

/// Full GPU-resident Qwen3-8B dense model.
#[cfg(feature = "sycl")]
pub struct Qwen3DenseWeights {
    pub config: Qwen3DenseConfig,

    /// Token embedding [vocab, hidden], BF16. Size ≈ 1.25 GB for Qwen3-8B.
    pub embed: DeviceBuffer<u16>,
    /// Final layer norm before lm_head. F32.
    pub output_norm: DeviceBuffer<f32>,
    /// LM head [vocab, hidden], BF16. Size ≈ 1.25 GB. Kept separate from
    /// `embed` even when `tie_word_embeddings=true` (Qwen3-8B does NOT tie).
    pub lm_head: DeviceBuffer<u16>,

    pub layers: Vec<Qwen3DenseLayer>,
}

#[cfg(feature = "sycl")]
impl Qwen3DenseWeights {
    /// Load Qwen3-8B (or any Qwen3 dense BF16 checkpoint) from an HF
    /// safetensors directory.
    ///
    /// Expected layout:
    /// ```text
    /// model_dir/
    ///   config.json
    ///   model.safetensors.index.json
    ///   model-00001-of-0000N.safetensors
    ///   ...
    /// ```
    ///
    /// Streams tensor-by-tensor: read header bytes → H2D → drop host buffer.
    /// Peak host memory is bounded by the largest single tensor (~1.25 GB
    /// for embed/lm_head). Peak device memory ≈ sum of all tensors
    /// (~15.7 GB BF16 for Qwen3-8B).
    pub fn load_from_safetensors(
        model_dir: impl AsRef<Path>,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let model_dir: PathBuf = model_dir.as_ref().to_path_buf();
        let config_path = model_dir.join("config.json");
        let index_path = model_dir.join("model.safetensors.index.json");

        let config = Qwen3DenseConfig::from_hf_config_json(&config_path)?;
        eprintln!(
            "[qwen3-dense] config: {} layers, hidden={}, heads={}/{}, head_dim={}, \
             intermediate={}, vocab={}",
            config.n_layers, config.hidden_size, config.n_heads, config.n_kv_heads,
            config.head_dim, config.intermediate_size, config.vocab_size,
        );

        // Multi-shard is the norm for 8B+; but allow a single-file layout too.
        let mut idx = if index_path.exists() {
            SafetensorsIndex::load_multi_shard(&index_path)?
        } else {
            let single = model_dir.join("model.safetensors");
            if !single.exists() {
                bail!(
                    "neither {index_path:?} nor {single:?} exists — \
                     not a recognized safetensors layout"
                );
            }
            SafetensorsIndex::load_single(&single)?
        };
        eprintln!(
            "[qwen3-dense] safetensors: {} tensors, {} shards, {:.2} GB declared",
            idx.tensor_names().count(),
            idx.num_shards(),
            idx.total_tensor_bytes() as f64 / 1e9,
        );

        let t0 = Instant::now();

        // ---------- Global tensors ----------
        let embed = load_bf16_gpu(&mut idx, "model.embed_tokens.weight", gpu)?;
        let output_norm = load_bf16_as_f32_gpu(&mut idx, "model.norm.weight", gpu)?;
        let lm_head = if config.tie_word_embeddings {
            // Not the Qwen3-8B path, but honour HF's tie flag if ever true.
            eprintln!("[qwen3-dense] tie_word_embeddings=true — lm_head aliases embed");
            // For simplicity we upload a second copy rather than share a
            // DeviceBuffer; 1.25 GB extra is fine on 24 GB UMA for now.
            load_bf16_gpu(&mut idx, "model.embed_tokens.weight", gpu)?
        } else {
            load_bf16_gpu(&mut idx, "lm_head.weight", gpu)?
        };

        // ---------- Per-layer ----------
        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let layer = load_layer(&mut idx, il, gpu)?;
            layers.push(layer);
            if il == 0 || il == config.n_layers - 1 || il % 12 == 0 {
                eprintln!("[qwen3-dense] loaded layer {il}/{}", config.n_layers - 1);
            }
        }

        let elapsed = t0.elapsed();
        let total_gb = idx.total_tensor_bytes() as f64 / 1e9;
        eprintln!(
            "[qwen3-dense] load complete in {:.1}s  ({:.2} GB, {:.1} GB/s effective)",
            elapsed.as_secs_f64(),
            total_gb,
            total_gb / elapsed.as_secs_f64(),
        );

        Ok(Self { config, embed, output_norm, lm_head, layers })
    }
}

// ---------------------------------------------------------------------------
// Per-tensor upload helpers
// ---------------------------------------------------------------------------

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
    Ok(buf)
}

/// Some tensors (norms) are stored as BF16 in safetensors but the kernels
/// consume F32. Convert on the host and upload as F32. The volume is tiny
/// (4096 f32 = 16 KB per norm, ~73 norms in Qwen3-8B).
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
    Ok(buf)
}

#[cfg(feature = "sycl")]
fn load_layer(
    idx: &mut SafetensorsIndex,
    il: usize,
    gpu: &GpuDevice,
) -> Result<Qwen3DenseLayer> {
    let name = |suffix: &str| format!("model.layers.{il}.{suffix}");
    Ok(Qwen3DenseLayer {
        input_norm:      load_bf16_as_f32_gpu(idx, &name("input_layernorm.weight"), gpu)?,
        post_attn_norm:  load_bf16_as_f32_gpu(idx, &name("post_attention_layernorm.weight"), gpu)?,

        q_proj: load_bf16_gpu(idx, &name("self_attn.q_proj.weight"), gpu)?,
        k_proj: load_bf16_gpu(idx, &name("self_attn.k_proj.weight"), gpu)?,
        v_proj: load_bf16_gpu(idx, &name("self_attn.v_proj.weight"), gpu)?,
        o_proj: load_bf16_gpu(idx, &name("self_attn.o_proj.weight"), gpu)?,

        q_norm: load_bf16_as_f32_gpu(idx, &name("self_attn.q_norm.weight"), gpu)?,
        k_norm: load_bf16_as_f32_gpu(idx, &name("self_attn.k_norm.weight"), gpu)?,

        gate_proj: load_bf16_gpu(idx, &name("mlp.gate_proj.weight"), gpu)?,
        up_proj:   load_bf16_gpu(idx, &name("mlp.up_proj.weight"), gpu)?,
        down_proj: load_bf16_gpu(idx, &name("mlp.down_proj.weight"), gpu)?,
    })
}

// ---------------------------------------------------------------------------
// DenseSession — KV cache + position counter
// ---------------------------------------------------------------------------

/// One per generation stream. Holds BF16 KV caches (head-major per layer)
/// and the current position in the sequence.
#[cfg(feature = "sycl")]
pub struct DenseSession {
    pub pos: usize,
    pub max_context: usize,
    /// Per-layer K cache, each `[n_kv_heads, max_context, head_dim]` BF16.
    pub k_caches: Vec<DeviceBuffer<u16>>,
    /// Per-layer V cache, each `[n_kv_heads, max_context, head_dim]` BF16.
    pub v_caches: Vec<DeviceBuffer<u16>>,
}

#[cfg(feature = "sycl")]
impl DenseSession {
    pub fn new(
        config: &Qwen3DenseConfig,
        max_context: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let per_layer_elems = config.n_kv_heads * max_context * config.head_dim;
        let mut k_caches = Vec::with_capacity(config.n_layers);
        let mut v_caches = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let k = gpu.alloc::<u16>(per_layer_elems)
                .map_err(|e| anyhow!("k_cache alloc layer {il}: {e:?}"))?;
            let v = gpu.alloc::<u16>(per_layer_elems)
                .map_err(|e| anyhow!("v_cache alloc layer {il}: {e:?}"))?;
            k_caches.push(k);
            v_caches.push(v);
        }
        eprintln!(
            "[dense] session KV caches: {} layers × 2 × {:.1} MB = {:.2} GB",
            config.n_layers,
            (per_layer_elems * 2) as f64 / (1024.0 * 1024.0),
            (config.n_layers * per_layer_elems * 2 * 2) as f64 / 1e9,
        );
        Ok(Self { pos: 0, max_context, k_caches, v_caches })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

// ---------------------------------------------------------------------------
// DenseScratch — per-forward reusable buffers
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
struct DenseScratch {
    // F32 residual stream + per-sublayer outputs
    hidden: DeviceBuffer<f32>,     // [max_seq, hidden]
    attn_out_seq: DeviceBuffer<f32>, // [max_seq, hidden]
    mlp_out:      DeviceBuffer<f32>,
    // BF16 norm outputs (fused: esimd_rms_norm_bf16_out writes directly).
    // Kept as projection-matmul input, no F32 scratch needed anymore.
    norm1_bf16: DeviceBuffer<u16>,
    norm2_bf16: DeviceBuffer<u16>,
    // Q/K/V projection outputs (F32 from BF16 matmul accumulator)
    q_f32: DeviceBuffer<f32>,      // [max_seq, n_heads * head_dim]
    k_f32: DeviceBuffer<f32>,      // [max_seq, n_kv_heads * head_dim]
    v_f32: DeviceBuffer<f32>,
    q_normed: DeviceBuffer<f32>,
    k_normed: DeviceBuffer<f32>,
    q_roped:  DeviceBuffer<f32>,
    k_roped:  DeviceBuffer<f32>,
    // Positions for RoPE (int32)
    positions: DeviceBuffer<i32>,  // [max_seq]
    // Attention-time scratch (head-major BF16 + scratch f32)
    q_bf16:  DeviceBuffer<u16>,    // [n_heads, max_seq, head_dim]
    k_exp:   DeviceBuffer<u16>,    // [n_heads, max_context, head_dim]
    v_exp:   DeviceBuffer<u16>,
    scores:  DeviceBuffer<f32>,    // [n_heads, max_seq, max_context]
    // probs are written directly in BF16 by causal_scale_softmax_bf16_out.
    probs_bf16: DeviceBuffer<u16>,
    attn_out_hmtd: DeviceBuffer<f32>, // [n_heads, max_seq, head_dim]
    attn_out_bf16: DeviceBuffer<u16>, // [max_seq, hidden] BF16 (o_proj input)
    // MLP scratch. `act_f32` is NOT allocated — esimd_swiglu_bf16_out
    // writes act_bf16 directly from gate_f32 / up_f32.
    gate_f32: DeviceBuffer<f32>,   // [max_seq, intermediate]
    up_f32:   DeviceBuffer<f32>,
    act_bf16: DeviceBuffer<u16>,
    // Logits [max_seq, vocab]
    logits: DeviceBuffer<f32>,
    // Input ids on GPU (for embed_lookup)
    input_ids_buf: DeviceBuffer<i32>, // [max_seq]
    // Post-final-norm hidden — BF16, written directly by the fused final
    // RMSNorm. No F32 staging buffer needed.
    last_norm_bf16: DeviceBuffer<u16>, // [max_seq, hidden]
}

#[cfg(feature = "sycl")]
impl DenseScratch {
    fn alloc(
        config: &Qwen3DenseConfig,
        max_seq: usize,
        max_context: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let n_heads = config.n_heads;
        let n_kv = config.n_kv_heads;
        let hd = config.head_dim;
        let vocab = config.vocab_size;

        let mk_f32 = |n: usize, name: &str| -> Result<DeviceBuffer<f32>> {
            gpu.alloc::<f32>(n)
                .map_err(|e| anyhow!("scratch alloc f32 {name} ({n} elems): {e:?}"))
        };
        let mk_u16 = |n: usize, name: &str| -> Result<DeviceBuffer<u16>> {
            gpu.alloc::<u16>(n)
                .map_err(|e| anyhow!("scratch alloc u16 {name} ({n} elems): {e:?}"))
        };
        let mk_i32 = |n: usize, name: &str| -> Result<DeviceBuffer<i32>> {
            gpu.alloc::<i32>(n)
                .map_err(|e| anyhow!("scratch alloc i32 {name} ({n} elems): {e:?}"))
        };

        Ok(Self {
            hidden:       mk_f32(max_seq * hidden, "hidden")?,
            attn_out_seq: mk_f32(max_seq * hidden, "attn_out_seq")?,
            mlp_out:      mk_f32(max_seq * hidden, "mlp_out")?,
            norm1_bf16:   mk_u16(max_seq * hidden, "norm1_bf16")?,
            norm2_bf16:   mk_u16(max_seq * hidden, "norm2_bf16")?,
            q_f32:        mk_f32(max_seq * n_heads * hd, "q_f32")?,
            k_f32:        mk_f32(max_seq * n_kv * hd, "k_f32")?,
            v_f32:        mk_f32(max_seq * n_kv * hd, "v_f32")?,
            q_normed:     mk_f32(max_seq * n_heads * hd, "q_normed")?,
            k_normed:     mk_f32(max_seq * n_kv * hd, "k_normed")?,
            q_roped:      mk_f32(max_seq * n_heads * hd, "q_roped")?,
            k_roped:      mk_f32(max_seq * n_kv * hd, "k_roped")?,
            positions:    mk_i32(max_seq, "positions")?,
            q_bf16:       mk_u16(n_heads * max_seq * hd, "q_bf16")?,
            k_exp:        mk_u16(n_heads * max_context * hd, "k_exp")?,
            v_exp:        mk_u16(n_heads * max_context * hd, "v_exp")?,
            scores:       mk_f32(n_heads * max_seq * max_context, "scores")?,
            probs_bf16:   mk_u16(n_heads * max_seq * max_context, "probs_bf16")?,
            attn_out_hmtd: mk_f32(n_heads * max_seq * hd, "attn_out_hmtd")?,
            attn_out_bf16: mk_u16(max_seq * hidden, "attn_out_bf16")?,
            gate_f32:     mk_f32(max_seq * intermediate, "gate_f32")?,
            up_f32:       mk_f32(max_seq * intermediate, "up_f32")?,
            act_bf16:     mk_u16(max_seq * intermediate, "act_bf16")?,
            logits:       mk_f32(max_seq * vocab, "logits")?,
            input_ids_buf: mk_i32(max_seq, "input_ids")?,
            last_norm_bf16: mk_u16(max_seq * hidden, "last_norm_bf16")?,
        })
    }
}

// ---------------------------------------------------------------------------
// Forward result
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
pub struct DenseForwardResult {
    /// Logits over the vocab for the LAST input token (post-output-norm +
    /// lm_head). Shape: `[vocab]`. Populated when `return_argmax_ids` is
    /// false (normal prefill). When `return_argmax_ids` is true this is
    /// empty — caller should use `argmax_ids` instead.
    pub logits: Vec<f32>,
    /// Optional per-layer hidden-state captures. Each entry is
    /// `(layer_idx, flat [seq_len, hidden] F32 in row-major)` — the residual
    /// stream AFTER that layer's MLP residual (matching HF's
    /// `output_hidden_states=True` convention where index `i+1` is "after
    /// layer i"). Populated only when `want_hidden_layers` is `Some`.
    pub intermediate_hidden: Option<Vec<(usize, Vec<f32>)>>,
    /// Per-position greedy argmax IDs. Shape: `[seq_len]`. Populated only
    /// when `return_argmax_ids` is true — used by the DFlash spec-decode
    /// driver to skip a host-side argmax over `[seq_len, vocab]`.
    pub argmax_ids: Option<Vec<u32>>,
}

// ---------------------------------------------------------------------------
// dense_prefill — process all prompt tokens, populate KV cache, return
// logits for the last token.
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
pub fn dense_prefill(
    weights: &Qwen3DenseWeights,
    input_ids: &[u32],
    session: &mut DenseSession,
    gpu: &GpuDevice,
    want_hidden_layers: Option<&[usize]>,
    return_argmax_ids: bool,
) -> Result<DenseForwardResult> {
    use laiath_kernels::{elementwise, onednn};

    let cfg = &weights.config;
    let seq_len = input_ids.len();
    assert!(seq_len + session.pos <= session.max_context,
        "seq_len {} + pos {} > max_context {}", seq_len, session.pos, session.max_context);

    eprintln!(
        "[dense] {phase} seq_len={seq_len}, hidden={}, n_layers={}, pos={}",
        cfg.hidden_size, cfg.n_layers, session.pos,
        phase = if session.pos == 0 { "prefill" } else { "verify" },
    );

    let buf = DenseScratch::alloc(cfg, seq_len, session.max_context, gpu)?;

    // Intermediate-hidden captures (for DFlash target_hidden feed + Phase 0
    // fixture validation). Each listed layer's post-residual hidden is
    // downloaded to host as [seq_len * hidden] F32.
    let want_layers_set: std::collections::HashSet<usize> = want_hidden_layers
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default();
    let mut captured: Vec<(usize, Vec<f32>)> = Vec::new();

    let hidden = cfg.hidden_size;
    let n_heads = cfg.n_heads;
    let n_kv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let intermediate = cfg.intermediate_size;
    let vocab = cfg.vocab_size;
    let eps = cfg.rms_eps;
    let rope_theta = cfg.rope_theta;
    let rope_dim = cfg.rope_dim;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let max_ctx = session.max_context;

    // ---- Upload input_ids + positions ----
    let input_ids_i32: Vec<i32> = input_ids.iter().map(|&t| t as i32).collect();
    buf.input_ids_buf.copy_from_host(&input_ids_i32)
        .map_err(|e| anyhow!("h2d input_ids: {e:?}"))?;
    let pos_start = session.pos as i32;
    let positions_i32: Vec<i32> = (pos_start..pos_start + seq_len as i32).collect();
    buf.positions.copy_from_host(&positions_i32)
        .map_err(|e| anyhow!("h2d positions: {e:?}"))?;

    // ---- Embedding lookup (BF16 table → F32 residual stream) ----
    let rc = unsafe {
        elementwise::laiath_embed_bf16_to_f32(
            weights.embed.as_ptr(),
            buf.input_ids_buf.as_ptr(),
            buf.hidden.as_mut_ptr(),
            seq_len as i32, hidden as i32, vocab as i32,
        )
    };
    if rc != 0 { bail!("embed_bf16_to_f32 failed"); }

    // ---- Per-layer loop ----
    for il in 0..cfg.n_layers {
        let layer = &weights.layers[il];

        // 1. input_norm directly into BF16 (fused — saves one kernel launch).
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_bf16_out(
                buf.hidden.as_ptr(), layer.input_norm.as_ptr(), buf.norm1_bf16.as_mut_ptr(),
                seq_len as i32, hidden as i32, eps,
            )
        };
        if rc != 0 { bail!("layer {il} input_norm_bf16_out failed"); }

        // 2. Q/K/V projections — y = x @ W.T where W is stored [out, in].
        //    Use matmul_bf16_batched_bt with batch=1.
        let proj = |name: &str, w: &DeviceBuffer<u16>, dst: &DeviceBuffer<f32>,
                    out_dim: usize| -> Result<()> {
            let rc = unsafe {
                onednn::laiath_onednn_matmul_bf16_batched_bt(
                    buf.norm1_bf16.as_ptr(), w.as_ptr(), dst.as_mut_ptr(),
                    1, seq_len as i32, hidden as i32, out_dim as i32,
                )
            };
            if rc != 0 { bail!("layer {il} {name} failed"); }
            Ok(())
        };
        proj("q_proj", &layer.q_proj, &buf.q_f32, n_heads * hd)?;
        proj("k_proj", &layer.k_proj, &buf.k_f32, n_kv * hd)?;
        proj("v_proj", &layer.v_proj, &buf.v_f32, n_kv * hd)?;

        // 3. Per-head RMSNorm on Q and K (head_dim slices).
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.q_f32.as_ptr(), layer.q_norm.as_ptr(), buf.q_normed.as_mut_ptr(),
                (seq_len * n_heads) as i32, hd as i32, eps,
            )
        };
        if rc != 0 { bail!("layer {il} q_norm failed"); }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.k_f32.as_ptr(), layer.k_norm.as_ptr(), buf.k_normed.as_mut_ptr(),
                (seq_len * n_kv) as i32, hd as i32, eps,
            )
        };
        if rc != 0 { bail!("layer {il} k_norm failed"); }

        // 4. RoPE on Q and K (symmetric positions for the target's forward).
        let rc = unsafe {
            elementwise::laiath_rope_neox(
                buf.q_normed.as_ptr(), buf.q_roped.as_mut_ptr(), buf.positions.as_ptr(),
                seq_len as i32, n_heads as i32, hd as i32, rope_dim as i32, rope_theta,
            )
        };
        if rc != 0 { bail!("layer {il} q rope failed"); }
        let rc = unsafe {
            elementwise::laiath_rope_neox(
                buf.k_normed.as_ptr(), buf.k_roped.as_mut_ptr(), buf.positions.as_ptr(),
                seq_len as i32, n_kv as i32, hd as i32, rope_dim as i32, rope_theta,
            )
        };
        if rc != 0 { bail!("layer {il} k rope failed"); }

        // 5. Q → head-major BF16 scratch. K/V → BF16 KV cache at pos.
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                buf.q_roped.as_ptr(), buf.q_bf16.as_mut_ptr(),
                seq_len as i32, n_heads as i32, hd as i32, (seq_len * hd) as i32,
            )
        };
        if rc != 0 { bail!("layer {il} q transpose failed"); }

        let cache_head_stride = (max_ctx * hd) as i32;
        let k_cache = &mut session.k_caches[il];
        let v_cache = &mut session.v_caches[il];
        let kv_pos_offset = (session.pos * hd) as isize;
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                buf.k_roped.as_ptr(),
                k_cache.as_mut_ptr().offset(kv_pos_offset),
                seq_len as i32, n_kv as i32, hd as i32, cache_head_stride,
            )
        };
        if rc != 0 { bail!("layer {il} k cache write failed"); }
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                buf.v_f32.as_ptr(),
                v_cache.as_mut_ptr().offset(kv_pos_offset),
                seq_len as i32, n_kv as i32, hd as i32, cache_head_stride,
            )
        };
        if rc != 0 { bail!("layer {il} v cache write failed"); }

        // 6. GQA expansion of KV cache [:, 0..kv_len, :] → scratch [n_heads, kv_len, hd].
        let kv_len = session.pos + seq_len;
        let rc = unsafe {
            elementwise::laiath_repeat_kv_bf16(
                k_cache.as_ptr(), buf.k_exp.as_mut_ptr(),
                n_kv as i32, n_heads as i32, kv_len as i32, hd as i32, cache_head_stride,
            )
        };
        if rc != 0 { bail!("layer {il} k repeat failed"); }
        let rc = unsafe {
            elementwise::laiath_repeat_kv_bf16(
                v_cache.as_ptr(), buf.v_exp.as_mut_ptr(),
                n_kv as i32, n_heads as i32, kv_len as i32, hd as i32, cache_head_stride,
            )
        };
        if rc != 0 { bail!("layer {il} v repeat failed"); }

        // 7. Q @ K^T = scores [n_heads, seq, kv_len].
        //    K_exp stored as [n_heads, kv_len, hd]; used as K^T via stride trick.
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                buf.q_bf16.as_ptr(), buf.k_exp.as_ptr(), buf.scores.as_mut_ptr(),
                n_heads as i32, seq_len as i32, hd as i32, kv_len as i32,
            )
        };
        if rc != 0 { bail!("layer {il} QK^T failed"); }

        // 8. Fused causal mask + scale + softmax → BF16 (one kernel launch
        //    instead of softmax + cast). start_pos is session.pos so the
        //    mask offset matches the position of the first query token.
        let rc = unsafe {
            elementwise::laiath_causal_scale_softmax_bf16_out(
                buf.scores.as_ptr(), buf.probs_bf16.as_mut_ptr(),
                n_heads as i32, seq_len as i32, kv_len as i32,
                session.pos as i32, scale,
            )
        };
        if rc != 0 { bail!("layer {il} softmax_bf16_out failed"); }

        // 9. scores @ V = attn [n_heads, seq, hd].
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched(
                buf.probs_bf16.as_ptr(), buf.v_exp.as_ptr(), buf.attn_out_hmtd.as_mut_ptr(),
                n_heads as i32, seq_len as i32, kv_len as i32, hd as i32,
            )
        };
        if rc != 0 { bail!("layer {il} scores@V failed"); }

        // 10. [H, T, D] → [T, H*D] BF16 for o_proj.
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_htd_to_thd(
                buf.attn_out_hmtd.as_ptr(), buf.attn_out_bf16.as_mut_ptr(),
                n_heads as i32, seq_len as i32, hd as i32,
            )
        };
        if rc != 0 { bail!("layer {il} attn transpose failed"); }

        // 11. o_proj — y = attn_out @ o_proj.T
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                buf.attn_out_bf16.as_ptr(), layer.o_proj.as_ptr(), buf.attn_out_seq.as_mut_ptr(),
                1, seq_len as i32, (n_heads * hd) as i32, hidden as i32,
            )
        };
        if rc != 0 { bail!("layer {il} o_proj failed"); }

        // 12. Residual: hidden += attn_out_seq
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.attn_out_seq.as_ptr(), buf.hidden.as_mut_ptr(),
                (seq_len * hidden) as i32,
            )
        };
        if rc != 0 { bail!("layer {il} attn residual failed"); }

        // 13. MLP: post_attn_norm (fused BF16 out) → gate/up → SwiGLU → down.
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_bf16_out(
                buf.hidden.as_ptr(), layer.post_attn_norm.as_ptr(), buf.norm2_bf16.as_mut_ptr(),
                seq_len as i32, hidden as i32, eps,
            )
        };
        if rc != 0 { bail!("layer {il} post_attn_norm_bf16_out failed"); }

        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                buf.norm2_bf16.as_ptr(), layer.gate_proj.as_ptr(), buf.gate_f32.as_mut_ptr(),
                1, seq_len as i32, hidden as i32, intermediate as i32,
            )
        };
        if rc != 0 { bail!("layer {il} gate_proj failed"); }
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                buf.norm2_bf16.as_ptr(), layer.up_proj.as_ptr(), buf.up_f32.as_mut_ptr(),
                1, seq_len as i32, hidden as i32, intermediate as i32,
            )
        };
        if rc != 0 { bail!("layer {il} up_proj failed"); }

        // Fused SwiGLU → BF16 (one launch instead of swiglu + cast).
        let rc = unsafe {
            elementwise::laiath_esimd_swiglu_bf16_out(
                buf.gate_f32.as_ptr(), buf.up_f32.as_ptr(), buf.act_bf16.as_mut_ptr(),
                (seq_len * intermediate) as i32,
            )
        };
        if rc != 0 { bail!("layer {il} swiglu_bf16_out failed"); }

        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                buf.act_bf16.as_ptr(), layer.down_proj.as_ptr(), buf.mlp_out.as_mut_ptr(),
                1, seq_len as i32, intermediate as i32, hidden as i32,
            )
        };
        if rc != 0 { bail!("layer {il} down_proj failed"); }

        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.mlp_out.as_ptr(), buf.hidden.as_mut_ptr(),
                (seq_len * hidden) as i32,
            )
        };
        if rc != 0 { bail!("layer {il} mlp residual failed"); }

        // Optional hidden-state tap after this layer's MLP residual. HF's
        // convention `hidden_states[layer_id + 1]` corresponds to the post-
        // layer hidden captured here.
        if want_layers_set.contains(&il) {
            let mut h = vec![0.0f32; seq_len * hidden];
            buf.hidden.copy_to_host(&mut h)
                .map_err(|e| anyhow!("layer {il} hidden d2h: {e:?}"))?;
            captured.push((il, h));
        }

        if il == 0 || il == cfg.n_layers - 1 || il % 12 == 0 {
            eprintln!("[dense] layer {il}/{} done", cfg.n_layers - 1);
        }
    }

    // ---- Final norm → BF16 (fused) for all positions ----
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_bf16_out(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.last_norm_bf16.as_mut_ptr(),
            seq_len as i32, hidden as i32, eps,
        )
    };
    if rc != 0 { bail!("final norm_bf16_out failed"); }

    // ---- LM head: per-position when return_argmax_ids, else last-token only ----
    let (logits_host, argmax_ids) = if return_argmax_ids {
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                buf.last_norm_bf16.as_ptr(), weights.lm_head.as_ptr(), buf.logits.as_mut_ptr(),
                1, seq_len as i32, hidden as i32, vocab as i32,
            )
        };
        if rc != 0 { bail!("lm_head failed"); }

        let mut all_logits = vec![0f32; seq_len * vocab];
        buf.logits.copy_to_host(&mut all_logits)
            .map_err(|e| anyhow!("d2h logits: {e:?}"))?;

        let mut ids = vec![0u32; seq_len];
        for t in 0..seq_len {
            let row = &all_logits[t * vocab..(t + 1) * vocab];
            let mut best_i = 0usize;
            let mut best_v = row[0];
            for (i, &v) in row.iter().enumerate().skip(1) {
                if v > best_v { best_v = v; best_i = i; }
            }
            ids[t] = best_i as u32;
        }
        (Vec::new(), Some(ids))
    } else {
        // lm_head only on the last row of last_norm_bf16.
        let last_offset = ((seq_len - 1) * hidden) as isize;
        let last_ptr = unsafe { buf.last_norm_bf16.as_ptr().offset(last_offset) };
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                last_ptr, weights.lm_head.as_ptr(), buf.logits.as_mut_ptr(),
                1, 1, hidden as i32, vocab as i32,
            )
        };
        if rc != 0 { bail!("lm_head failed"); }

        let mut logits_host = vec![0f32; vocab];
        buf.logits.copy_to_host(&mut logits_host)
            .map_err(|e| anyhow!("d2h logits: {e:?}"))?;
        (logits_host, None)
    };

    session.pos += seq_len;
    eprintln!("[dense] forward done, session.pos={}", session.pos);

    let intermediate_hidden = if want_hidden_layers.is_some() {
        Some(captured)
    } else {
        None
    };
    Ok(DenseForwardResult { logits: logits_host, intermediate_hidden, argmax_ids })
}

// ---------------------------------------------------------------------------
// Non-SYCL stub so the module still compiles with `--no-default-features`
// ---------------------------------------------------------------------------

#[cfg(not(feature = "sycl"))]
impl Qwen3DenseConfig {
    /// Placeholder — on a SYCL-less build we can still expose the config type
    /// and its parser for CPU-only tools that inspect a checkpoint.
    pub fn require_sycl() -> ! {
        panic!("Qwen3DenseWeights requires the `sycl` feature")
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn cdir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("qpc-dense-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_cfg(name: &str, body: &str) -> std::path::PathBuf {
        let p = cdir(name).join("config.json");
        std::fs::write(&p, body).unwrap();
        p
    }

    const FULL: &str = r#"{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":2,
        "vocab_size":100,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
        "intermediate_size":128,"rms_norm_eps":1e-6,"rope_theta":1000000.0,
        "max_position_embeddings":256,"bos_token_id":1,"eos_token_id":[7,8],
        "tie_word_embeddings":true}"#;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dense_config_from_json_full_fields() {
        let c = Qwen3DenseConfig::from_hf_config_json(write_cfg("full", FULL)).unwrap();
        assert_eq!(c.arch, "qwen3");
        assert_eq!(c.hidden_size, 64);
        assert_eq!(c.n_layers, 2);
        assert_eq!(c.vocab_size, 100);
        assert_eq!(c.n_heads, 4);
        assert_eq!(c.n_kv_heads, 2);
        assert_eq!(c.head_dim, 16);
        assert_eq!(c.rope_dim, 16);
        assert_eq!(c.intermediate_size, 128);
        assert_eq!(c.max_position, 256);
        assert_eq!(c.bos_token_id, 1);
        assert_eq!(c.eos_token_id, 7);
        assert!(c.tie_word_embeddings);
        assert!((c.rope_theta - 1e6).abs() < 1.0);
        assert!((c.rms_eps - 1e-6).abs() < 1e-9);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dense_config_from_json_defaults_and_missing_key_err() {
        // No model_type, head_dim, bos, eos, tie: all defaults.
        let min = r#"{"hidden_size":64,"num_hidden_layers":1,"vocab_size":10,
            "num_attention_heads":4,"num_key_value_heads":4,"intermediate_size":32,
            "rms_norm_eps":1e-5,"rope_theta":10000.0,"max_position_embeddings":16}"#;
        let c = Qwen3DenseConfig::from_hf_config_json(write_cfg("min", min)).unwrap();
        assert_eq!(c.arch, "qwen3");
        assert_eq!(c.head_dim, 16);
        assert_eq!(c.bos_token_id, 151643);
        assert_eq!(c.eos_token_id, 151645);
        assert!(!c.tie_word_embeddings);

        // eos as a plain number, as an empty list, and as a non-number.
        let with_eos = |name: &str, eos: &str| {
            let body = min.replacen('{', &format!("{{\"eos_token_id\":{eos},"), 1);
            Qwen3DenseConfig::from_hf_config_json(write_cfg(name, &body)).unwrap().eos_token_id
        };
        assert_eq!(with_eos("eos-num", "42"), 42);
        assert_eq!(with_eos("eos-empty", "[]"), 151645);
        assert_eq!(with_eos("eos-str", "\"x\""), 151645);

        // Missing numeric / float field -> error naming the field.
        let no_hidden = min.replace("\"hidden_size\":64,", "");
        let e = Qwen3DenseConfig::from_hf_config_json(write_cfg("no-hidden", &no_hidden)).unwrap_err();
        assert!(format!("{e:#}").contains("hidden_size"), "{e:#}");
        let no_eps = min.replace("\"rms_norm_eps\":1e-5,", "");
        let e = Qwen3DenseConfig::from_hf_config_json(write_cfg("no-eps", &no_eps)).unwrap_err();
        assert!(format!("{e:#}").contains("rms_norm_eps"), "{e:#}");

        // Not an object, bad JSON, missing file.
        let e = Qwen3DenseConfig::from_hf_config_json(write_cfg("arr", "[1,2]")).unwrap_err();
        assert!(format!("{e:#}").contains("not a JSON object"), "{e:#}");
        assert!(Qwen3DenseConfig::from_hf_config_json(write_cfg("bad", "{nope")).is_err());
        let missing = cdir("nofile").join("config.json");
        assert!(Qwen3DenseConfig::from_hf_config_json(missing).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dense_config_from_json_nested_text_config() {
        // The dense parser reads top-level keys only: a VL-style nested
        // `text_config` without top-level fields is rejected.
        let nested = r#"{"model_type":"qwen3_vl","text_config":{"hidden_size":64,
            "num_hidden_layers":2,"vocab_size":100}}"#;
        let e = Qwen3DenseConfig::from_hf_config_json(write_cfg("nested", nested)).unwrap_err();
        assert!(format!("{e:#}").contains("hidden_size"), "{e:#}");

        // head_dim * n_heads != hidden_size: warning path, still Ok.
        let skew = FULL.replace("\"head_dim\":16", "\"head_dim\":32");
        let c = Qwen3DenseConfig::from_hf_config_json(write_cfg("skew", &skew)).unwrap();
        assert_eq!(c.head_dim, 32);
        assert_eq!(c.rope_dim, 32);
    }

    #[cfg(feature = "sycl")]
    mod gpu {
        use super::*;
        use std::io::Write;

        fn gpu_required(test: &str) -> GpuDevice {
            match GpuDevice::init() {
                Ok(g) => {
                    eprintln!("GPU_RAN={test}");
                    g
                }
                Err(e) => panic!("{test}: GPU init failed (dense cov tests never skip): {e:?}"),
            }
        }

        fn bf16_bytes(v: &[u16]) -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        }

        /// Single-file safetensors from `(name, dtype, n_elems, bytes)`.
        fn write_model(name: &str, ts: &[(String, &str, usize, Vec<u8>)]) -> SafetensorsIndex {
            let mut hdr = String::from("{");
            let mut data: Vec<u8> = Vec::new();
            for (i, (n, dt, ne, b)) in ts.iter().enumerate() {
                if i > 0 {
                    hdr.push(',');
                }
                hdr.push_str(&format!(
                    "\"{n}\":{{\"dtype\":\"{dt}\",\"shape\":[{ne}],\"data_offsets\":[{},{}]}}",
                    data.len(),
                    data.len() + b.len()
                ));
                data.extend_from_slice(b);
            }
            hdr.push('}');
            let p = cdir(name).join("model.safetensors");
            let mut f = std::fs::File::create(&p).unwrap();
            f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hdr.as_bytes()).unwrap();
            f.write_all(&data).unwrap();
            drop(f);
            SafetensorsIndex::load_single(&p).unwrap()
        }

        fn small_cfg() -> Qwen3DenseConfig {
            Qwen3DenseConfig {
                arch: "qwen3".into(),
                hidden_size: 8,
                n_layers: 2,
                vocab_size: 5,
                n_heads: 2,
                n_kv_heads: 1,
                head_dim: 4,
                intermediate_size: 6,
                rms_eps: 1e-6,
                rope_theta: 1e4,
                rope_dim: 4,
                max_position: 16,
                bos_token_id: 1,
                eos_token_id: 2,
                tie_word_embeddings: false,
            }
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn cov_dense_load_bf16_gpu_roundtrip() {
            let gpu = gpu_required("cov_dense_load_bf16_gpu_roundtrip");
            let vals: Vec<u16> = vec![0x3f80, 0x4000, 0x4040, 0x4080, 0, 1, 2, 0xffff];
            let mut idx = write_model("bf16", &[
                ("w".into(), "BF16", 8, bf16_bytes(&vals)),
                ("f".into(), "F32", 1, 1.0f32.to_le_bytes().to_vec()),
            ]);
            let buf = load_bf16_gpu(&mut idx, "w", &gpu).unwrap();
            assert_eq!(buf.len(), 8);
            let mut back = vec![0u16; 8];
            buf.copy_to_host(&mut back).unwrap();
            assert_eq!(back, vals);
            // Wrong dtype and missing name both surface as errors.
            assert!(load_bf16_gpu(&mut idx, "f", &gpu).is_err());
            assert!(load_bf16_gpu(&mut idx, "absent", &gpu).is_err());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn cov_dense_load_bf16_as_f32_gpu_roundtrip() {
            let gpu = gpu_required("cov_dense_load_bf16_as_f32_gpu_roundtrip");
            let mut idx = write_model("bf16f32", &[
                ("b".into(), "BF16", 2, bf16_bytes(&[0x3f80, 0x4000])),
                ("f".into(), "F32", 2, [1.5f32, -2.0f32].iter().flat_map(|x| x.to_le_bytes()).collect()),
                ("i".into(), "I32", 1, 7i32.to_le_bytes().to_vec()),
            ]);
            let mut back = vec![0f32; 2];
            load_bf16_as_f32_gpu(&mut idx, "b", &gpu).unwrap().copy_to_host(&mut back).unwrap();
            assert_eq!(back, vec![1.0, 2.0]);
            load_bf16_as_f32_gpu(&mut idx, "f", &gpu).unwrap().copy_to_host(&mut back).unwrap();
            assert_eq!(back, vec![1.5, -2.0]);
            let e = load_bf16_as_f32_gpu(&mut idx, "i", &gpu).err().expect("I32 norm must be rejected");
            assert!(format!("{e:#}").contains("expected BF16 or F32"), "{e:#}");
            let e = load_bf16_as_f32_gpu(&mut idx, "absent", &gpu).err().expect("missing tensor");
            assert!(format!("{e:#}").contains("not found"), "{e:#}");
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn cov_dense_load_layer_synthetic_tensors() {
            let gpu = gpu_required("cov_dense_load_layer_synthetic_tensors");
            let one = bf16_bytes(&[0x3f80; 4]);
            let norms = ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"];
            let projs = [
                "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
            ];
            let mut ts: Vec<(String, &str, usize, Vec<u8>)> = Vec::new();
            for n in norms.iter().chain(projs.iter()) {
                ts.push((format!("model.layers.0.{n}.weight"), "BF16", 4, one.clone()));
            }
            let mut idx = write_model("layer", &ts);
            let l = load_layer(&mut idx, 0, &gpu).unwrap();
            assert_eq!(l.input_norm.len(), 4);
            assert_eq!(l.post_attn_norm.len(), 4);
            assert_eq!(l.q_norm.len(), 4);
            assert_eq!(l.k_norm.len(), 4);
            for p in [&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj, &l.gate_proj, &l.up_proj, &l.down_proj] {
                assert_eq!(p.len(), 4);
            }
            let mut n = vec![0f32; 4];
            l.input_norm.copy_to_host(&mut n).unwrap();
            assert_eq!(n, vec![1.0; 4]);
            // Layer 1 has no tensors: first lookup fails.
            assert!(load_layer(&mut idx, 1, &gpu).is_err());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn cov_dense_session_new_and_reset() {
            let gpu = gpu_required("cov_dense_session_new_and_reset");
            let cfg = small_cfg();
            let mut s = DenseSession::new(&cfg, 4, &gpu).unwrap();
            assert_eq!(s.pos, 0);
            assert_eq!(s.max_context, 4);
            assert_eq!(s.k_caches.len(), cfg.n_layers);
            assert_eq!(s.v_caches.len(), cfg.n_layers);
            let per_layer = cfg.n_kv_heads * 4 * cfg.head_dim;
            assert!(s.k_caches.iter().chain(s.v_caches.iter()).all(|b| b.len() == per_layer));
            s.pos = 3;
            s.reset();
            assert_eq!(s.pos, 0);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
            model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn cov_dense_scratch_alloc_sizes() {
            let gpu = gpu_required("cov_dense_scratch_alloc_sizes");
            let cfg = small_cfg();
            let (seq, ctx) = (2usize, 4usize);
            let b = DenseScratch::alloc(&cfg, seq, ctx, &gpu).unwrap();
            assert_eq!(b.hidden.len(), seq * cfg.hidden_size);
            assert_eq!(b.norm1_bf16.len(), seq * cfg.hidden_size);
            assert_eq!(b.q_f32.len(), seq * cfg.n_heads * cfg.head_dim);
            assert_eq!(b.k_f32.len(), seq * cfg.n_kv_heads * cfg.head_dim);
            assert_eq!(b.positions.len(), seq);
            assert_eq!(b.k_exp.len(), cfg.n_heads * ctx * cfg.head_dim);
            assert_eq!(b.scores.len(), cfg.n_heads * seq * ctx);
            assert_eq!(b.gate_f32.len(), seq * cfg.intermediate_size);
            assert_eq!(b.logits.len(), seq * cfg.vocab_size);
            assert_eq!(b.input_ids_buf.len(), seq);
            assert_eq!(b.last_norm_bf16.len(), seq * cfg.hidden_size);
        }
    }
}
