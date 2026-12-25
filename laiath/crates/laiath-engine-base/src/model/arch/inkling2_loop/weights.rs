// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 weights loader: tensor-role map, per-expert host byte ranges, device loaders.
//!
//! Host-only part (no `sycl` gate): the role map (`layer_roles`, `missing_roles`), the NVFP4 / K-quant
//! expert records (`Inkling2ExpertTensor`: byte ranges into the GGUF mmap + the F32 `.scale`, C-HOSTMAP,
//! C-SLOTSCALE) and the vocab check (C-VOCAB). The `sycl` part loads the small per-layer tensors to the
//! device (`load_layer`, `load_globals`); routed experts are never copied to the device here.

use anyhow::{anyhow, bail, ensure, Result};

use super::config::{Inkling2Config, N_EXPERT};
use crate::model::gguf::{GgufFile, TensorInfo};
use crate::model::weight_util::tensor_byte_size;
use crate::model::weights::WeightCache;

/// ggml type of NVFP4 (WP1).
const DTYPE_NVFP4: u32 = 40;
const DTYPE_F32: u32 = 0;

// ---------------------------------------------------------------------------
// Tensor-role map
// ---------------------------------------------------------------------------

/// Base names (no `blk.N.` prefix, no `.weight`) of every per-layer tensor role of physical layer `i`.
/// Source: GGUF analysis `Tensor diff`. The sum over the 24 layers plus 5 globals plus 40 `.scale`
/// companions is the 744 tensors of the main GGUF.
pub fn layer_roles(cfg: &Inkling2Config, i: usize) -> Vec<String> {
    let mut r: Vec<&str> = vec![
        "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate",
        "attn_rel", "attn_rel_bias", "attn_rel_clip", "attn_q_clip", "attn_sink_proj",
        "attn_k_conv", "attn_v_conv", "attn_post_conv", "ffn_post_conv",
        "ffn_res_query", "ffn_norm", "ffn_gate_inp", "exp_probs_b.bias",
        "ffn_gate_up_exps", "ffn_down_exps",
    ];
    if cfg.is_global(i) {
        r.extend(["attn_k_conv_proj", "attn_v_conv_proj", "attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"]);
    } else {
        r.push("attn_norm");
    }
    if i >= 1 {
        r.push("attn_res_query");
    }
    let mut out: Vec<String> = r.into_iter().map(String::from).collect();
    if cfg.is_loop_layer(i) {
        for x in ["q", "k", "v", "ffn"] {
            for s in ["down", "forget", "gain"] {
                out.push(format!("loop_{x}_ctrl_{s}"));
            }
        }
        out.push("loop_msg_query".to_string());
    }
    out
}

/// Global tensor roles (full-name bases): embedding, its norm, LM head, output norm, residual read-out.
pub const GLOBAL_ROLES: [&str; 5] = ["token_embd", "token_embd_norm", "output", "output_norm", "output_res_query"];

/// Resolve `<prefix>.<base>` against the GGUF tensor map, trying `.weight`, the bare name, then `.bias`
/// (the GGUF analysis lists some roles without a suffix). Returns the name relative to `prefix`
/// (`prefix` empty = global tensor, the full name is returned).
pub fn resolve_rel(gguf: &GgufFile, prefix: &str, base: &str) -> Option<String> {
    let full = |s: &str| if prefix.is_empty() { s.to_string() } else { format!("{prefix}.{s}") };
    [format!("{base}.weight"), base.to_string(), format!("{base}.bias")]
        .into_iter()
        .find(|c| gguf.tensor_map.contains_key(&full(c)))
}

/// Layer `i` roles the GGUF does not contain (empty = complete). Names are the expected full base names.
pub fn missing_roles(gguf: &GgufFile, cfg: &Inkling2Config, i: usize) -> Vec<String> {
    let prefix = format!("blk.{i}");
    layer_roles(cfg, i)
        .into_iter()
        .filter(|b| resolve_rel(gguf, &prefix, b).is_none())
        .map(|b| format!("{prefix}.{b}"))
        .collect()
}

// ---------------------------------------------------------------------------
// Routed experts as host byte ranges (C-HOSTMAP) with per-expert scale (C-SLOTSCALE)
// ---------------------------------------------------------------------------

/// One routed-expert tensor (`ffn_gate_up_exps` or `ffn_down_exps`) of a layer: where its bytes live
/// in the GGUF and, for NVFP4, the F32 `[128]` per-expert scale. No expert byte is copied.
#[derive(Debug, Clone)]
pub struct Inkling2ExpertTensor {
    pub info: TensorInfo,
    pub n_expert: usize,
    /// Bytes of one expert (`tensor bytes / n_expert`).
    pub expert_bytes: usize,
    /// `Some` for NVFP4 tensors (`.scale`, `amax[expert] / outer_scale_denominator`), `None` otherwise.
    pub scale: Option<[f32; N_EXPERT]>,
}

/// Host byte range of one expert: `offset` is relative to the owning shard's tensor-data start
/// (the base `WeightCache::slice_tensor` adds); `scale` is 1.0 for a non-NVFP4 tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Inkling2ExpertRange {
    pub shard: u16,
    pub offset: u64,
    pub len: usize,
    pub scale: f32,
}

impl Inkling2ExpertTensor {
    pub fn range(&self, e: usize) -> Inkling2ExpertRange {
        Inkling2ExpertRange {
            shard: self.info.shard,
            offset: self.info.offset + (e * self.expert_bytes) as u64,
            len: self.expert_bytes,
            scale: self.scale.map(|s| s[e]).unwrap_or(1.0),
        }
    }

    /// Expert `e` bytes as a slice of the GGUF mmap (no copy).
    pub fn bytes<'a>(&self, cache: &'a WeightCache, e: usize) -> &'a [u8] {
        let all = cache.slice_tensor(&self.info, self.n_expert * self.expert_bytes);
        &all[e * self.expert_bytes..(e + 1) * self.expert_bytes]
    }
}

/// Gate+up (fused) and down expert tensors of one layer.
#[derive(Debug, Clone)]
pub struct Inkling2Experts {
    pub gate_up: Inkling2ExpertTensor,
    pub down: Inkling2ExpertTensor,
}

/// Decode a F32 `[128]` scale tensor.
pub fn decode_scale(name: &str, bytes: &[u8]) -> Result<[f32; N_EXPERT]> {
    ensure!(bytes.len() == N_EXPERT * 4, "{name}: scale tensor is {} bytes, expected {}", bytes.len(), N_EXPERT * 4);
    let mut s = [0f32; N_EXPERT];
    for (d, b) in s.iter_mut().zip(bytes.chunks_exact(4)) {
        *d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    }
    Ok(s)
}

fn expert_tensor(
    gguf: &GgufFile,
    cfg: &Inkling2Config,
    i: usize,
    base: &str,
    read: &mut dyn FnMut(&TensorInfo) -> Result<Vec<u8>>,
) -> Result<Inkling2ExpertTensor> {
    let prefix = format!("blk.{i}");
    let rel = resolve_rel(gguf, &prefix, base).ok_or_else(|| anyhow!("{prefix}.{base}: tensor not found"))?;
    let name = format!("{prefix}.{rel}");
    let info = gguf.tensor_info(&name).ok_or_else(|| anyhow!("{name}: tensor not found"))?.clone();
    ensure!(
        info.dims.last().copied() == Some(cfg.n_expert as u64),
        "{name}: last dim {:?} is not n_expert {}", info.dims, cfg.n_expert
    );
    let total = tensor_byte_size(&info);
    ensure!(total % cfg.n_expert == 0, "{name}: {total} bytes not divisible by {} experts", cfg.n_expert);
    let scale = if info.dtype == DTYPE_NVFP4 {
        // C-SLOTSCALE: `<tensor>.scale` F32 [128]; absent = load error naming the tensor.
        let sname = format!("{prefix}.{base}.scale");
        let sinfo = gguf
            .tensor_info(&sname)
            .ok_or_else(|| anyhow!("{sname}: NVFP4 tensor {name} has no per-expert .scale tensor"))?;
        ensure!(
            sinfo.dtype == DTYPE_F32 && sinfo.n_elements as usize == N_EXPERT,
            "{sname}: expected F32 [{N_EXPERT}], got {} with {} elements", sinfo.dtype_name(), sinfo.n_elements
        );
        Some(decode_scale(&sname, &read(sinfo)?)?)
    } else {
        None
    };
    Ok(Inkling2ExpertTensor { n_expert: cfg.n_expert, expert_bytes: total / cfg.n_expert, info, scale })
}

/// Build the expert records of layer `i`. `read` returns the raw bytes of a (small) tensor, used for the
/// `.scale` tensors only. NVFP4 layers (0-19) need both `.scale` tensors; Q5_K/Q8_0 layers (20-23) none.
pub fn load_experts(
    gguf: &GgufFile,
    cfg: &Inkling2Config,
    i: usize,
    read: &mut dyn FnMut(&TensorInfo) -> Result<Vec<u8>>,
) -> Result<Inkling2Experts> {
    Ok(Inkling2Experts {
        gate_up: expert_tensor(gguf, cfg, i, "ffn_gate_up_exps", read)?,
        down: expert_tensor(gguf, cfg, i, "ffn_down_exps", read)?,
    })
}

/// Read the raw bytes of `info` from its owning shard file (used for `.scale` tensors).
pub fn read_tensor_bytes(gguf: &GgufFile, info: &TensorInfo) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let (path, off) = gguf.tensor_location(info);
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(off))?;
    let mut buf = vec![0u8; tensor_byte_size(info)];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Production `Inkling2HostSource` (C-HOSTMAP): expert planes are read straight from the GGUF mmap, no
/// copy of the expert store. One base pointer per shard (the start of that shard's tensor data, taken
/// from the `WeightCache` at construction); expert `e` of a tensor starts at
/// `base[shard] + info.offset + e * expert_bytes`, the bytes `Inkling2ExpertTensor::bytes` returns.
/// The mapping must outlive the source (the model holds both).
pub struct Inkling2GgufExperts {
    /// Indexed by physical layer.
    layers: Vec<Option<Inkling2Experts>>,
    /// Indexed by shard; null for a shard no expert tensor lives in.
    shard_bases: Vec<*const u8>,
}

impl Inkling2GgufExperts {
    pub fn new(layers: Vec<Option<Inkling2Experts>>, shard_bases: Vec<*const u8>) -> Self {
        Self { layers, shard_bases }
    }

    /// Take each shard base from `cache` (no second mmap).
    pub fn from_cache(layers: Vec<Option<Inkling2Experts>>, cache: &WeightCache) -> Result<Self> {
        let mut bases: Vec<*const u8> = vec![std::ptr::null(); cache.shard_count()];
        for ex in layers.iter().flatten() {
            for t in [&ex.gate_up, &ex.down] {
                let s = t.info.shard as usize;
                ensure!(s < bases.len(), "{}: shard {s} >= {} mapped shards", t.info.name, bases.len());
                if bases[s].is_null() {
                    bases[s] = cache.slice_tensor(&t.info, 0).as_ptr().wrapping_sub(t.info.offset as usize);
                }
            }
        }
        Ok(Self::new(layers, bases))
    }

    fn tensor(&self, layer: usize, plane: usize) -> Option<&Inkling2ExpertTensor> {
        let x = self.layers.get(layer)?.as_ref()?;
        Some(if plane == crate::model::inkling2_slot_pool::PLANE_GATE_UP { &x.gate_up } else { &x.down })
    }
}

impl crate::model::inkling2_slot_pool::Inkling2HostSource for Inkling2GgufExperts {
    fn n_experts(&self) -> usize {
        N_EXPERT
    }
    fn layers(&self) -> Vec<usize> {
        self.layers.iter().enumerate().filter(|(_, l)| l.is_some()).map(|(i, _)| i).collect()
    }
    fn mat_bytes(&self, layer: usize, plane: usize) -> usize {
        self.tensor(layer, plane).map(|t| t.expert_bytes).unwrap_or(0)
    }
    fn mat_ptr(&self, layer: usize, plane: usize, e: usize) -> Result<*const u8> {
        let t = self.tensor(layer, plane).ok_or_else(|| anyhow!("layer {layer} has no experts"))?;
        ensure!(e < N_EXPERT, "expert {e} >= {N_EXPERT}");
        let base = self.shard_bases.get(t.info.shard as usize).copied().unwrap_or(std::ptr::null());
        ensure!(!base.is_null(), "{}: shard {} has no mapped base", t.info.name, t.info.shard);
        Ok(base.wrapping_add(t.range(e).offset as usize))
    }
    fn scale(&self, layer: usize, plane: usize, e: usize) -> Option<f32> {
        self.tensor(layer, plane)?.scale.map(|s| s[e])
    }
}

/// RT-152: `attn_res_query` of physical layer `phys` is `[2304, 3]` on the global layers 5/11/17/23 and
/// `[2304]` on every other layer above 0 (layer 0 has none). `dims` are the GGUF tensor-info dims.
pub fn check_res_query_shape(phys: usize, dims: &[u64]) -> Result<()> {
    let want: &[u64] = match phys {
        0 => bail!("inkling2_loop: attn_res_query is not expected on physical layer 0"),
        5 | 11 | 17 | 23 => &[2304, 3],
        _ => &[2304],
    };
    if dims != want {
        bail!("inkling2_loop: attn_res_query of blk.{phys} has dims {dims:?}, expected {want:?}");
    }
    Ok(())
}

/// C-VOCAB (RT-31): the tokenizer vocab must be smaller than the padded `output.weight` rows.
pub fn check_vocab(vocab_size: usize, padded_vocab: usize) -> Result<()> {
    if vocab_size >= padded_vocab {
        bail!("inkling2_loop: real vocab {vocab_size} is not below padded vocab {padded_vocab} (output.weight rows)");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Device weights (sycl)
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
pub use device::*;

#[cfg(feature = "sycl")]
mod device {
    use std::fs::File;

    use anyhow::{anyhow, bail, ensure, Result};
    use laiath_kernels::gpu::{DeviceArena, DeviceView, GpuDevice};

    use super::*;
    use crate::model::inkling2_slot_pool::{
        alloc_line, limit_line, plan_offload, read_rss_anon_bytes, uma_limit, AllocTerms, Inkling2SlotBackend, Inkling2SlotPool, ResidentKnob,
    };
    use crate::model::weights::{
        ModelWeights, load_f32_into_arena, split_arena_sizes, FaWeights, LayerLoader, LayerType, LayerWeights, MoeWeights,
    };

    /// One loop control triple (`down` [2*hidden, rank], `forget` / `gain` [rank, hidden]).
    pub struct Inkling2CtrlSet {
        pub down: DeviceView<f32>,
        pub forget: DeviceView<f32>,
        pub gain: DeviceView<f32>,
    }

    impl Inkling2CtrlSet {
        fn alias(&self) -> Self {
            Self { down: self.down.borrow_raw(), forget: self.forget.borrow_raw(), gain: self.gain.borrow_raw() }
        }
    }

    /// Loop control tensors of a loop layer (physical layers `loop_start..loop_end`).
    pub struct Inkling2LoopCtrl {
        pub q: Inkling2CtrlSet,
        pub k: Inkling2CtrlSet,
        pub v: Inkling2CtrlSet,
        pub ffn: Inkling2CtrlSet,
        /// `loop_msg_query` [hidden, 4].
        pub msg_query: DeviceView<f32>,
    }

    /// Inkling-2 per-layer tensors that have no slot in the shared `LayerWeights` fields. BF16 tensors
    /// (`attn_sink_proj`, `*_conv_proj`) are widened to F32 on load. Everything lives in `LayerWeights._arena`.
    pub struct Inkling2LayerWeights {
        /// `attn_rel` [hidden, 384] Q8_0 (raw blocks).
        pub attn_rel: DeviceView<u8>,
        pub attn_rel_dtype: u32,
        /// Prefill-only SOA copy of `attn_rel` (Q8_0); its arena lives in the layer's `fa._soa_arenas`.
        pub attn_rel_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
        pub attn_rel_bias: DeviceView<f32>,
        pub attn_rel_clip: DeviceView<f32>,
        pub attn_q_clip: DeviceView<f32>,
        pub attn_sink_proj: DeviceView<f32>,
        pub attn_k_conv: DeviceView<f32>,
        pub attn_v_conv: DeviceView<f32>,
        pub attn_post_conv: DeviceView<f32>,
        pub ffn_post_conv: DeviceView<f32>,
        /// Absent on layer 0.
        pub attn_res_query: Option<DeviceView<f32>>,
        pub ffn_res_query: DeviceView<f32>,
        // Global layers (5/11/17/23) only.
        pub attn_k_conv_proj: Option<DeviceView<f32>>,
        pub attn_v_conv_proj: Option<DeviceView<f32>>,
        pub attn_q_inp_norm: Option<DeviceView<f32>>,
        pub attn_k_inp_norm: Option<DeviceView<f32>>,
        pub attn_v_inp_norm: Option<DeviceView<f32>>,
        pub loop_ctrl: Option<Inkling2LoopCtrl>,
        /// Routed experts as host byte ranges + scales (not device memory).
        pub experts: Inkling2Experts,
    }

    impl Inkling2LayerWeights {
        /// Shallow alias (see `LayerWeights::alias`): views borrow `self`, expert records are cloned.
        pub(crate) fn alias(&self) -> Self {
            let o = |v: &Option<DeviceView<f32>>| v.as_ref().map(DeviceView::borrow_raw);
            Self {
                attn_rel: self.attn_rel.borrow_raw(),
                attn_rel_dtype: self.attn_rel_dtype,
                attn_rel_soa: self.attn_rel_soa.as_ref().map(|(s, v)| (s.borrow_raw(), v.borrow_raw())),
                attn_rel_bias: self.attn_rel_bias.borrow_raw(),
                attn_rel_clip: self.attn_rel_clip.borrow_raw(),
                attn_q_clip: self.attn_q_clip.borrow_raw(),
                attn_sink_proj: self.attn_sink_proj.borrow_raw(),
                attn_k_conv: self.attn_k_conv.borrow_raw(),
                attn_v_conv: self.attn_v_conv.borrow_raw(),
                attn_post_conv: self.attn_post_conv.borrow_raw(),
                ffn_post_conv: self.ffn_post_conv.borrow_raw(),
                attn_res_query: o(&self.attn_res_query),
                ffn_res_query: self.ffn_res_query.borrow_raw(),
                attn_k_conv_proj: o(&self.attn_k_conv_proj),
                attn_v_conv_proj: o(&self.attn_v_conv_proj),
                attn_q_inp_norm: o(&self.attn_q_inp_norm),
                attn_k_inp_norm: o(&self.attn_k_inp_norm),
                attn_v_inp_norm: o(&self.attn_v_inp_norm),
                loop_ctrl: self.loop_ctrl.as_ref().map(|c| Inkling2LoopCtrl {
                    q: c.q.alias(),
                    k: c.k.alias(),
                    v: c.v.alias(),
                    ffn: c.ffn.alias(),
                    msg_query: c.msg_query.borrow_raw(),
                }),
                experts: self.experts.clone(),
            }
        }
    }

    /// Inkling-2 global tensors (`ModelWeights.inkling2`). Owns its own arena.
    pub struct Inkling2GlobalWeights {
        /// `token_embd_norm` [hidden]: norm applied after the embedding lookup.
        pub token_embd_norm: DeviceView<f32>,
        /// `output_res_query` [hidden]: attention-residual read-out query.
        pub output_res_query: DeviceView<f32>,
        /// `output.weight` rows (201024); the real vocab (tokenizer count) is smaller (C-VOCAB).
        pub padded_vocab: usize,
        pub real_vocab: usize,
        /// Routed-expert slot pool, set once at load by `init_inkling2_pool` (DA-19). Holds raw device
        /// pointers; `Inkling2SlotPool` carries the `Send` impl, the mutex gives `Sync`.
        pub pool: std::sync::OnceLock<std::sync::Mutex<Inkling2SlotPool>>,
        /// The one chunk-sized prefill scratch of the engine, built on the first prefill chunk and shared by
        /// every session (the RA-3 `scratch_bytes` term counts one set; t131 H3b).
        pub(crate) prefill: std::sync::Mutex<Option<crate::model::arch::inkling2_loop::prefill::PrefillScratch>>,
        /// SOA (fp16 scales, i8 values) copy of a Q8_0 `output.weight`, the lm_head operand of
        /// `driver::lm_head_rows` (S3 perf r1). `None` for any other output dtype (the AoS path runs).
        /// The AoS `ModelWeights.output` stays: the generic readers and the fallback use it.
        pub(crate) lm_head_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
        _lm_head_soa_arena: Option<DeviceArena>,
        _arena: DeviceArena,
    }

    fn lf32(ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, base: &str) -> Result<DeviceView<f32>> {
        let rel = resolve_rel(ld.gguf, &ld.prefix, base).ok_or_else(|| anyhow!("{}.{base}: tensor not found", ld.prefix))?;
        ld.load_f32(file, arena, &rel)
    }

    fn lf32_opt(ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, base: &str, want: bool) -> Result<Option<DeviceView<f32>>> {
        if want { lf32(ld, file, arena, base).map(Some) } else { Ok(None) }
    }

    #[allow(clippy::too_many_arguments)]
    fn lquant(
        ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, soa: &mut DeviceArena, kq: &mut DeviceArena, base: &str,
    ) -> Result<(DeviceView<u8>, u32)> {
        let rel = resolve_rel(ld.gguf, &ld.prefix, base).ok_or_else(|| anyhow!("{}.{base}: tensor not found", ld.prefix))?;
        ld.load_quant_split(file, arena, soa, kq, &rel)
    }

    fn ctrl_set(ld: &LayerLoader, file: &mut File, arena: &mut DeviceArena, x: &str) -> Result<Inkling2CtrlSet> {
        Ok(Inkling2CtrlSet {
            down: lf32(ld, file, arena, &format!("loop_{x}_ctrl_down"))?,
            forget: lf32(ld, file, arena, &format!("loop_{x}_ctrl_forget"))?,
            gain: lf32(ld, file, arena, &format!("loop_{x}_ctrl_gain"))?,
        })
    }

    const QUANT_BASES: [&str; 5] = ["attn_q", "attn_k", "attn_v", "attn_output", "attn_gate"];

    /// Load physical layer `i`: small tensors to a device arena, routed experts as host ranges
    /// (`skip_routed_experts` has no effect: experts are never device-loaded here, C-HOSTMAP).
    pub(crate) fn load_layer(
        i: usize,
        layer_type: LayerType,
        gguf: &GgufFile,
        gpu: &GpuDevice,
        cache: Option<&WeightCache>,
        shared_file: Option<&mut File>,
        skip_routed_experts: bool,
    ) -> Result<LayerWeights, anyhow::Error> {
        let _ = skip_routed_experts;
        let cfg = Inkling2Config::from_gguf(gguf)?;
        ensure!(i < cfg.n_layers, "inkling2_loop: layer {i} out of range ({} layers)", cfg.n_layers);
        let missing = missing_roles(gguf, &cfg, i);
        if !missing.is_empty() {
            bail!("inkling2_loop blk.{i}: missing tensors: {}", missing.join(", "));
        }
        let prefix = format!("blk.{i}");
        let is_global = cfg.is_global(i);
        let is_loop = cfg.is_loop_layer(i);

        // Arena sizing: Q8_0 attention projections to the SOA-source arena (dropped after SOA convert),
        // attn_rel and every F32/BF16 tensor to the permanent arena (BF16 is widened: 4 B per element).
        let mut quant_names = Vec::new();
        let mut perm_names = Vec::new();
        let mut perm_extra = 0usize;
        for base in layer_roles(&cfg, i) {
            if base == "ffn_gate_up_exps" || base == "ffn_down_exps" {
                continue;
            }
            let rel = resolve_rel(gguf, &prefix, &base).ok_or_else(|| anyhow!("{prefix}.{base}: tensor not found"))?;
            let full = format!("{prefix}.{rel}");
            let info = gguf.tensor_info(&full).ok_or_else(|| anyhow!("{full}: tensor not found"))?;
            if QUANT_BASES.contains(&base.as_str()) {
                quant_names.push(full);
            } else if base == "attn_rel" {
                perm_extra += (tensor_byte_size(info) + 15) & !15;
            } else {
                if info.dtype == 30 {
                    perm_extra += info.n_elements as usize * 4;
                }
                perm_names.push(full);
            }
        }
        let (_, soa_size, kq_size) = split_arena_sizes(gguf, &quant_names);
        let (perm_a, _, _) = split_arena_sizes(gguf, &perm_names);
        let perm_size = perm_a + perm_extra;

        let mut arena = DeviceArena::new(gpu, perm_size + 4096)?;
        let mut soa_arena = if soa_size > 0 { DeviceArena::new(gpu, soa_size + 4096)? } else { DeviceArena::empty() };
        let mut kq_arena = if kq_size > 0 { DeviceArena::new(gpu, kq_size + 4096)? } else { DeviceArena::empty() };
        let mut owned_file;
        let file: &mut File = if let Some(f) = shared_file {
            f
        } else {
            owned_file = File::open(&gguf.path)?;
            &mut owned_file
        };
        let ld = LayerLoader::new(i, gguf, cache);

        // Norms. Global layers have no `attn_norm` (their q/k/v input norms replace it).
        let attn_norm = if is_global { DeviceView::<f32>::empty() } else { lf32(&ld, file, &mut arena, "attn_norm")? };
        let ffn_norm = lf32(&ld, file, &mut arena, "ffn_norm")?;

        // Attention projections (Q8_0) in the shared FaWeights; Inkling has no q/k norm tensors.
        let (attn_q, attn_q_dtype) = lquant(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena, "attn_q")?;
        let (attn_k, attn_k_dtype) = lquant(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena, "attn_k")?;
        let (attn_v, attn_v_dtype) = lquant(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena, "attn_v")?;
        let (attn_output, attn_output_dtype) = lquant(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena, "attn_output")?;
        let (attn_gate, attn_gate_dtype) = lquant(&ld, file, &mut arena, &mut soa_arena, &mut kq_arena, "attn_gate")?;
        // SOA copies of the Q8_0 projections: prefill, and decode for the shapes `driver::q8_matvec_dec` routes.
        let mut soa_copies: Vec<DeviceArena> = Vec::new();
        let mut q8_soa = |view: &DeviceView<u8>, dtype: u32| -> Result<Option<(DeviceView<u8>, DeviceView<u8>)>> {
            if dtype != 8 {
                return Ok(None);
            }
            let (pair, a) = crate::model::weights::soa_convert_one(view, dtype, gpu)?;
            soa_copies.push(a);
            Ok(Some(pair))
        };
        let attn_q_soa = q8_soa(&attn_q, attn_q_dtype)?;
        let attn_k_soa = q8_soa(&attn_k, attn_k_dtype)?;
        let attn_v_soa = q8_soa(&attn_v, attn_v_dtype)?;
        let attn_output_soa = q8_soa(&attn_output, attn_output_dtype)?;
        let attn_gate_soa = q8_soa(&attn_gate, attn_gate_dtype)?;
        let mut fa = FaWeights {
            attn_q, attn_q_dtype,
            attn_k, attn_k_dtype,
            attn_v, attn_v_dtype,
            attn_output, attn_output_dtype,
            attn_q_norm: DeviceView::empty(), attn_k_norm: DeviceView::empty(),
            attn_q_soa, attn_k_soa, attn_v_soa, attn_output_soa,
            _soa_arenas: Vec::new(),
            attn_q_kq_soa: None, attn_k_kq_soa: None, attn_v_kq_soa: None, attn_output_kq_soa: None,
            _kq_soa_arenas: Vec::new(),
            attn_gate: Some(attn_gate), attn_gate_dtype,
            attn_gate_soa, attn_gate_kq_soa: None,
        };

        // attn_rel: raw Q8_0 blocks, permanent arena (no SOA conversion path owns it).
        let attn_rel_rel = resolve_rel(gguf, &prefix, "attn_rel").ok_or_else(|| anyhow!("{prefix}.attn_rel: tensor not found"))?;
        let attn_rel_dtype = crate::model::weights::tensor_dtype(gguf, &format!("{prefix}.{attn_rel_rel}"));
        let attn_rel = crate::model::weights::load_tensor_into_arena(
            &format!("{prefix}.{attn_rel_rel}"), gguf, file, &mut arena, cache,
        )?;
        let attn_rel_soa = q8_soa(&attn_rel, attn_rel_dtype)?;
        fa._soa_arenas.extend(soa_copies);

        // Router.
        let gate_inp = lf32(&ld, file, &mut arena, "ffn_gate_inp")?;
        let exp_probs_b = lf32(&ld, file, &mut arena, "exp_probs_b.bias")?;

        // Routed experts: host byte ranges + scales.
        let experts = {
            let mut read = |info: &TensorInfo| read_tensor_bytes(gguf, info);
            load_experts(gguf, &cfg, i, &mut read)?
        };

        let moe = MoeWeights {
            gate_inp,
            gate_inp_bf16: None,
            gate_exps: DeviceView::empty(),
            up_exps: DeviceView::empty(),
            down_exps: DeviceView::empty(),
            gate_exp_dtype: experts.gate_up.info.dtype,
            up_exp_dtype: experts.gate_up.info.dtype,
            down_exp_dtype: experts.down.info.dtype,
            gate_shexp: DeviceView::empty(), up_shexp: DeviceView::empty(), down_shexp: DeviceView::empty(),
            shexp_dtype: 0, up_shexp_dtype: 0, down_shexp_dtype: 0,
            gate_inp_shexp: DeviceView::<f32>::empty(),
            gate_shexp_soa: None, up_shexp_soa: None, down_shexp_soa: None,
            _shexp_soa_arenas: Vec::new(),
            gate_shexp_kq_soa: None, up_shexp_kq_soa: None, down_shexp_kq_soa: None,
            _shexp_kq_soa_arenas: Vec::new(),
            gate_exps_soa: None, up_exps_soa: None, down_exps_soa: None,
            _exps_soa_arenas: Vec::new(),
            gate_exps_q4k_soa: None, up_exps_q4k_soa: None,
            down_exps_q4k_soa: None, down_exps_q6k_soa: None,
            gate_exps_q5k_soa: None, up_exps_q5k_soa: None,
            down_exps_q5k_soa: None,
            down_exps_q8_0_soa: None,
            gate_up_exps_q4k_soa: None,
            down_exps_q5_1_soa: None,
            down_exps_per_expert_scale: None,
            exp_probs_b: Some(exp_probs_b),
        };

        let loop_ctrl = if is_loop {
            Some(Inkling2LoopCtrl {
                q: ctrl_set(&ld, file, &mut arena, "q")?,
                k: ctrl_set(&ld, file, &mut arena, "k")?,
                v: ctrl_set(&ld, file, &mut arena, "v")?,
                ffn: ctrl_set(&ld, file, &mut arena, "ffn")?,
                msg_query: lf32(&ld, file, &mut arena, "loop_msg_query")?,
            })
        } else {
            None
        };

        if i >= 1 {
            let rel = resolve_rel(gguf, &prefix, "attn_res_query").ok_or_else(|| anyhow!("{prefix}.attn_res_query: tensor not found"))?;
            let info = gguf.tensor_info(&format!("{prefix}.{rel}")).ok_or_else(|| anyhow!("{prefix}.{rel}: tensor not found"))?;
            check_res_query_shape(i, &info.dims)?;
        }

        let ink = Inkling2LayerWeights {
            attn_rel,
            attn_rel_dtype,
            attn_rel_soa,
            attn_rel_bias: lf32(&ld, file, &mut arena, "attn_rel_bias")?,
            attn_rel_clip: lf32(&ld, file, &mut arena, "attn_rel_clip")?,
            attn_q_clip: lf32(&ld, file, &mut arena, "attn_q_clip")?,
            attn_sink_proj: lf32(&ld, file, &mut arena, "attn_sink_proj")?,
            attn_k_conv: lf32(&ld, file, &mut arena, "attn_k_conv")?,
            attn_v_conv: lf32(&ld, file, &mut arena, "attn_v_conv")?,
            attn_post_conv: lf32(&ld, file, &mut arena, "attn_post_conv")?,
            ffn_post_conv: lf32(&ld, file, &mut arena, "ffn_post_conv")?,
            attn_res_query: lf32_opt(&ld, file, &mut arena, "attn_res_query", i >= 1)?,
            ffn_res_query: lf32(&ld, file, &mut arena, "ffn_res_query")?,
            attn_k_conv_proj: lf32_opt(&ld, file, &mut arena, "attn_k_conv_proj", is_global)?,
            attn_v_conv_proj: lf32_opt(&ld, file, &mut arena, "attn_v_conv_proj", is_global)?,
            attn_q_inp_norm: lf32_opt(&ld, file, &mut arena, "attn_q_inp_norm", is_global)?,
            attn_k_inp_norm: lf32_opt(&ld, file, &mut arena, "attn_k_inp_norm", is_global)?,
            attn_v_inp_norm: lf32_opt(&ld, file, &mut arena, "attn_v_inp_norm", is_global)?,
            loop_ctrl,
            experts,
        };

        Ok(LayerWeights {
            layer_type,
            head_dim: cfg.key_length,
            n_kv_heads: cfg.n_kv_heads,
            attn_norm,
            post_attention_norm: DeviceView::empty(),
            moe,
            gdn: None,
            fa: Some(fa),
            ffn_norm: Some(ffn_norm),
            post_ffw_norm_1: None,
            pre_ffw_norm_2: None,
            post_ffw_norm_2: None,
            post_ffw_norm: None,
            layer_scalar: None,
            dense_mlp: None,
            gemma4_router: None,
            qwen4exp: None,
            qwen4moe: None,
            inkling2: Some(Box::new(ink)),
            _arena: Some(arena),
            _soa_source_arena: if soa_size > 0 { Some(soa_arena) } else { None },
            _kq_source_arena: if kq_size > 0 { Some(kq_arena) } else { None },
        })
    }

    /// Test-only holder of the Q8_0 attention SOA views taken out of the layers (RT-73 side C).
    /// Slot order per layer: q, k, v, output, gate, rel. The arenas stay owned by `fa._soa_arenas`.
    #[cfg(test)]
    pub(crate) type Q8AttnSoaPair = Option<(DeviceView<u8>, DeviceView<u8>)>;
    #[cfg(test)]
    pub(crate) struct TakenQ8AttnSoa {
        pub(crate) slots: Vec<(usize, [Q8AttnSoaPair; 6])>,
        pub(crate) count: usize,
    }

    /// Move every Q8_0 attention SOA view out of the layers; consumers fall back to AoS on `None`.
    #[cfg(test)]
    pub(crate) fn take_q8_attn_soa_views(weights: &mut ModelWeights) -> TakenQ8AttnSoa {
        let mut slots = Vec::new();
        let mut count = 0usize;
        for (i, lw) in weights.layers.iter_mut().enumerate() {
            let (Some(fa), Some(ink)) = (lw.fa.as_mut(), lw.inkling2.as_mut()) else { continue };
            let taken = [
                fa.attn_q_soa.take(),
                fa.attn_k_soa.take(),
                fa.attn_v_soa.take(),
                fa.attn_output_soa.take(),
                fa.attn_gate_soa.take(),
                ink.attn_rel_soa.take(),
            ];
            count += taken.iter().filter(|t| t.is_some()).count();
            slots.push((i, taken));
        }
        TakenQ8AttnSoa { slots, count }
    }

    /// Put every taken view back into its slot.
    #[cfg(test)]
    pub(crate) fn restore_q8_attn_soa_views(weights: &mut ModelWeights, taken: TakenQ8AttnSoa) {
        for (i, [q, k, v, o, g, r]) in taken.slots {
            let lw = &mut weights.layers[i];
            let fa = lw.fa.as_mut().expect("fa");
            fa.attn_q_soa = q;
            fa.attn_k_soa = k;
            fa.attn_v_soa = v;
            fa.attn_output_soa = o;
            fa.attn_gate_soa = g;
            lw.inkling2.as_mut().expect("inkling2").attn_rel_soa = r;
        }
    }

    /// Allocation limit of one device buffer used for the plane cap (RA-1 reads the real value; no
    /// engine API reports it): the Level Zero default `maxMemAllocSize` of 4 GiB less one 8 KiB page.
    const MAX_ALLOC_BYTES: u64 = 4_294_959_104;

    /// Scratch bytes (RA-3 term, RT-109): logits `chunk x real_vocab` f32, 16 activation f32 buffers of
    /// `chunk x 3072`, and the C-PREFILL wave buffers for `8 x chunk` rows (39168 B per row).
    fn scratch_bytes(chunk: usize, real_vocab: usize) -> u64 {
        let c = chunk as u64;
        c * real_vocab as u64 * 4 + 16 * c * 3072 * 4 + 8 * c * 39168
    }

    /// Create the routed-expert slot pool once (`pool` already set = no work): `plan_offload` ->
    /// `INKLING2-ALLOC` line (or the refusal, which fails the load before any device allocation) ->
    /// `Inkling2SlotPool::new` -> `log_state`. Reads no environment variable; the caller parses the knob
    /// and margin. `dense` is the tracked device total at call time (what the weight load allocated).
    pub(crate) fn init_inkling2_pool(
        weights: &ModelWeights, max_ctx: usize, chunk: usize, knob: ResidentKnob, margin_bytes: u64, backing_bytes: u64,
        conv_pool_bytes: u64,
    ) -> Result<()> {
        use crate::model::arch::inkling2_loop::kv::KvLayout;
        let g = weights.inkling2.as_ref().ok_or_else(|| anyhow!("inkling2_loop: weights carry no inkling2 globals"))?;
        if g.pool.get().is_some() {
            return Ok(());
        }
        let cache = weights.weight_cache().ok_or_else(|| anyhow!("inkling2_loop: host weight cache is not retained"))?;
        let layers: Vec<Option<Inkling2Experts>> =
            weights.layers.iter().map(|l| l.inkling2.as_ref().map(|x| x.experts.clone())).collect();
        let host = Inkling2GgufExperts::from_cache(layers, cache)?;
        let kv = KvLayout::new(max_ctx, chunk)?;
        let terms = AllocTerms {
            // N6 single count: the engine KV backing and the conv `GdnStatePool` are already allocated
            // and tracked, so they are counted in `kv` / `conv` and taken out of `dense`.
            dense: (laiath_kernels::vram_tracker::snapshot().0 as u64).saturating_sub(backing_bytes).saturating_sub(conv_pool_bytes),
            kv: backing_bytes,
            conv: conv_pool_bytes,
            scratch: scratch_bytes(chunk, g.real_vocab),
            margin: margin_bytes,
        };
        let ttm = crate::model::expert_tiers::read_ttm_limit_bytes();
        let mem = laiath_kernels::gpu::host_available_memory_bytes();
        let os_reserve = crate::model::expert_tiers::OS_RESERVE_BYTES as u64;
        // Add back every already-allocated term (dense, KV backing, conv pool), not dense alone.
        let limit = uma_limit(ttm, terms.allocated(), mem, os_reserve);
        let lim_line = limit_line(ttm, mem, os_reserve, terms.dense, limit);
        eprintln!("{lim_line}");
        tracing::info!("{lim_line}");
        let plan = match plan_offload(&terms, knob, limit, &host, MAX_ALLOC_BYTES, read_rss_anon_bytes()) {
            Ok(p) => p,
            Err(text) => {
                // The refusal plus the tally of every term behind it, before any device allocation.
                let line = alloc_line(&terms, 0, limit, read_rss_anon_bytes());
                eprintln!("{line}");
                eprintln!("{text}");
                tracing::error!("{text}");
                bail!("{text}");
            }
        };
        eprintln!("{}", plan.alloc_line);
        tracing::info!("{}", plan.alloc_line);
        // V06 / plan.md:123: the KV line is printed once at load, with the bytes the guard just
        // accepted (the per-session `Inkling2State::alloc` uses the same `KvLayout`, lazily).
        eprintln!("{}", kv.log_line());
        tracing::info!("{}", kv.log_line());
        // The engine backing (allocated before this call) printed its own INKLING2-KV-BACKING / -POOL lines.
        let pool = Inkling2SlotPool::new(
            std::sync::Arc::new(host),
            Box::new(Inkling2SlotBackend),
            weights.n_layers,
            plan.n_slots,
            MAX_ALLOC_BYTES,
            chunk * 8,
        )?;
        let _ = g.pool.set(std::sync::Mutex::new(pool));
        if let Some(p) = g.pool.get() {
            p.lock().map_err(|_| anyhow!("inkling2_loop: expert pool mutex poisoned"))?.log_state();
        }
        Ok(())
    }

    /// Load the Inkling-2 globals (`token_embd_norm`, `output_res_query`) and run the C-VOCAB check.
    /// `None` when the GGUF is not `inkling2_loop`. `token_embd` / `output` / `output_norm` stay with
    /// the shared global loader.
    pub(crate) fn load_globals(
        gguf: &GgufFile,
        gpu: &GpuDevice,
        file: &mut File,
        vocab_size: usize,
    ) -> Result<Option<Box<Inkling2GlobalWeights>>> {
        if gguf.get_str("general.architecture").ok() != Some(super::super::config::ARCH) {
            return Ok(None);
        }
        let cfg = Inkling2Config::from_gguf(gguf)?;
        check_vocab(vocab_size, cfg.padded_vocab)?;
        for g in GLOBAL_ROLES {
            ensure!(resolve_rel(gguf, "", g).is_some(), "inkling2_loop: global tensor {g} not found");
        }
        let out_rel = resolve_rel(gguf, "", "output").ok_or_else(|| anyhow!("output.weight not found"))?;
        let out = gguf.tensor_info(&out_rel).ok_or_else(|| anyhow!("{out_rel} not found"))?;
        ensure!(
            out.dims.last().copied() == Some(cfg.padded_vocab as u64),
            "{out_rel}: rows {:?} != padded_vocab {}", out.dims, cfg.padded_vocab
        );
        let n0 = resolve_rel(gguf, "", "token_embd_norm").ok_or_else(|| anyhow!("token_embd_norm: tensor not found"))?;
        let n1 = resolve_rel(gguf, "", "output_res_query").ok_or_else(|| anyhow!("output_res_query: tensor not found"))?;
        let bytes: usize = [&n0, &n1]
            .iter()
            .map(|n| gguf.tensor_info(n).map(|t| t.n_elements as usize * 4 + 16).unwrap_or(0))
            .sum();
        let mut arena = DeviceArena::new(gpu, bytes + 256)?;
        let token_embd_norm = load_f32_into_arena(&n0, gguf, file, &mut arena, None)?;
        let output_res_query = load_f32_into_arena(&n1, gguf, file, &mut arena, None)?;
        // Q8_0 lm_head SOA copy, built from the GGUF bytes before the pool sizes itself (the RA-3 dense
        // term reads the VRAM tracker, so these bytes are counted).
        let (lm_head_soa, lm_head_soa_arena) = if out.dtype == 8 {
            let packed = read_tensor_bytes(gguf, out)?;
            let (s, v) = crate::model::weights::split_q8_to_soa(&packed);
            drop(packed);
            let mut a = DeviceArena::new(gpu, s.len() + v.len() + 256)?;
            let sv = a.alloc::<u8>(s.len())?;
            sv.copy_from_host(&s).map_err(|e| anyhow!("inkling2 lm_head soa scales: {e:?}"))?;
            let vv = a.alloc::<u8>(v.len())?;
            vv.copy_from_host(&v).map_err(|e| anyhow!("inkling2 lm_head soa values: {e:?}"))?;
            (Some((sv, vv)), Some(a))
        } else {
            (None, None)
        };
        Ok(Some(Box::new(Inkling2GlobalWeights {
            token_embd_norm,
            output_res_query,
            padded_vocab: cfg.padded_vocab,
            real_vocab: vocab_size,
            pool: std::sync::OnceLock::new(),
            prefill: std::sync::Mutex::new(None),
            lm_head_soa,
            _lm_head_soa_arena: lm_head_soa_arena,
            _arena: arena,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::synthetic_gguf;
    use super::*;

    fn add(g: &mut GgufFile, name: &str, dtype: u32, dims: &[u64]) {
        let n: u64 = dims.iter().product();
        let off = g.tensors.last().map(|t| t.offset + 1_000_000).unwrap_or(0);
        g.tensor_map.insert(name.to_string(), g.tensors.len());
        g.tensors.push(TensorInfo {
            name: name.to_string(),
            n_dims: dims.len() as u32,
            dims: dims.to_vec(),
            dtype,
            offset: off,
            n_elements: n,
            shard: 0,
        });
    }

    /// Synthetic tensor list for the whole model, laid out like the GGUF analysis `Tensor diff`.
    fn full_gguf() -> (GgufFile, Inkling2Config) {
        let mut g = synthetic_gguf();
        let cfg = Inkling2Config::from_gguf(&g).unwrap();
        for r in GLOBAL_ROLES {
            add(&mut g, &if r == "output_res_query" { r.to_string() } else { format!("{r}.weight") }, 0, &[2304]);
        }
        for i in 0..cfg.n_layers {
            let nvfp4 = i < 20;
            for b in layer_roles(&cfg, i) {
                let (dtype, dims): (u32, Vec<u64>) = match b.as_str() {
                    "ffn_gate_up_exps" => (if nvfp4 { 40 } else { 13 }, vec![2304, 2304, 128]),
                    "ffn_down_exps" => (if nvfp4 { 40 } else { 8 }, vec![1152, 2304, 128]),
                    _ => (0, vec![2304]),
                };
                add(&mut g, &format!("blk.{i}.{b}"), dtype, &dims);
            }
            if nvfp4 {
                add(&mut g, &format!("blk.{i}.ffn_gate_up_exps.scale"), 0, &[128]);
                add(&mut g, &format!("blk.{i}.ffn_down_exps.scale"), 0, &[128]);
            }
        }
        (g, cfg)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_tensor_role_map_covers_ga_tensor_diff() {
        let (g, cfg) = full_gguf();
        // GA Tensor diff counts: 21 (layer 0), 22 (plain), 26 (global), 35 (loop local), 39 (loop global).
        let count = |i| layer_roles(&cfg, i).len();
        assert_eq!((count(0), count(1), count(5), count(6), count(11), count(18), count(23)), (21, 22, 26, 35, 39, 22, 26));
        let roles = |i| layer_roles(&cfg, i);
        assert!(roles(5).contains(&"attn_k_conv_proj".to_string()) && !roles(5).contains(&"attn_norm".to_string()));
        assert!(!roles(0).contains(&"attn_res_query".to_string()));
        assert!(roles(6).contains(&"loop_ffn_ctrl_gain".to_string()) && !roles(18).contains(&"loop_msg_query".to_string()));
        for i in 0..cfg.n_layers {
            assert!(missing_roles(&g, &cfg, i).is_empty(), "layer {i}: {:?}", missing_roles(&g, &cfg, i));
        }
        // The whole synthetic list is the 744-tensor main GGUF (699 layer + 5 global + 40 `.scale`).
        assert_eq!(g.tensors.len(), 744);
        // Positive control: dropping one role of a loop layer is reported by name.
        let mut m = full_gguf().0;
        m.tensor_map.remove("blk.7.loop_msg_query");
        assert_eq!(missing_roles(&m, &cfg, 7), vec!["blk.7.loop_msg_query".to_string()]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_missing_scale_errors_and_ranges() {
        let (g, cfg) = full_gguf();
        let scale_bytes: Vec<u8> = (0..128).flat_map(|e| (e as f32 * 0.5).to_le_bytes()).collect();
        let mut ok_read = |_: &TensorInfo| Ok(scale_bytes.clone());
        let ex = load_experts(&g, &cfg, 3, &mut ok_read).expect("NVFP4 layer with scales");
        let r = ex.gate_up.range(2);
        assert_eq!(r.len, 2304 * 2304 / 64 * 36);
        assert_eq!(r.offset, ex.gate_up.info.offset + 2 * r.len as u64);
        assert_eq!(r.scale, 1.0);
        assert_eq!(ex.down.range(127).scale, 63.5);
        assert_eq!(ex.down.expert_bytes, 1152 * 2304 / 64 * 36);
        // Layers 20-23: Q5_K / Q8_0, no scale needed, scale 1.0.
        let mut no_read = |_: &TensorInfo| -> Result<Vec<u8>> { panic!("no scale read expected") };
        let ex = load_experts(&g, &cfg, 21, &mut no_read).expect("K-quant layer");
        assert!(ex.gate_up.scale.is_none() && ex.down.range(5).scale == 1.0);
        assert_eq!((ex.gate_up.info.dtype, ex.down.info.dtype), (13, 8));
        // Missing `.scale` of an NVFP4 tensor is a load error naming the tensor.
        let mut m = full_gguf().0;
        m.tensor_map.remove("blk.4.ffn_down_exps.scale");
        let err = load_experts(&m, &cfg, 4, &mut ok_read).expect_err("missing scale must error");
        assert!(format!("{err:#}").contains("blk.4.ffn_down_exps.scale"), "{err:#}");
        // Wrong scale size is an error too.
        let mut short = |_: &TensorInfo| Ok(vec![0u8; 8]);
        assert!(load_experts(&g, &cfg, 3, &mut short).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gguf_host_source_maps_expert_ranges() {
        use crate::model::inkling2_slot_pool::{Inkling2HostSource, PLANE_DOWN, PLANE_GATE_UP};
        let (g, cfg) = full_gguf();
        let scale_bytes: Vec<u8> = (0..128).flat_map(|e| (e as f32 * 0.5).to_le_bytes()).collect();
        let mut read = |_: &TensorInfo| Ok(scale_bytes.clone());
        let l3 = load_experts(&g, &cfg, 3, &mut read).unwrap(); // NVFP4: scales
        let l21 = load_experts(&g, &cfg, 21, &mut read).unwrap(); // Q5_K / Q8_0: none
        let mut layers: Vec<Option<Inkling2Experts>> = (0..22).map(|_| None).collect();
        layers[3] = Some(l3.clone());
        layers[21] = Some(l21.clone());
        // The shard-0 tensor data lives in a plain Vec<u8>; the source holds only its base pointer.
        let data = vec![0u8; 1 << 16];
        let base = data.as_ptr();
        let src = Inkling2GgufExperts::new(layers, vec![base]);
        assert_eq!(src.n_experts(), 128);
        assert_eq!(src.layers(), vec![3, 21]);
        for (l, ex) in [(3usize, &l3), (21, &l21)] {
            for (p, t) in [(PLANE_GATE_UP, &ex.gate_up), (PLANE_DOWN, &ex.down)] {
                assert_eq!(src.mat_bytes(l, p), t.expert_bytes);
                let p0 = src.mat_ptr(l, p, 0).unwrap();
                assert_eq!(p0 as usize, base as usize + t.info.offset as usize);
                for e in [1usize, 2, 127] {
                    let pe = src.mat_ptr(l, p, e).unwrap();
                    assert_eq!(pe as usize - p0 as usize, e * t.expert_bytes, "layer {l} plane {p} expert {e}");
                }
            }
        }
        assert_eq!(src.scale(3, PLANE_GATE_UP, 4), Some(2.0));
        assert_eq!(src.scale(3, PLANE_DOWN, 127), Some(63.5));
        assert_eq!(src.scale(21, PLANE_GATE_UP, 4), None);
        assert_eq!(src.scale(21, PLANE_DOWN, 4), None);
        assert!(src.mat_ptr(4, PLANE_DOWN, 0).is_err() && src.mat_ptr(3, PLANE_DOWN, 128).is_err());
        // Control: a plane swap lands on a different pointer (gate_up and down tensors differ).
        assert_ne!(src.mat_ptr(3, PLANE_GATE_UP, 0).unwrap(), src.mat_ptr(3, PLANE_DOWN, 0).unwrap());
        assert_ne!(src.mat_bytes(3, PLANE_GATE_UP), src.mat_bytes(3, PLANE_DOWN));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn res_query_shape_checked() {
        assert!(check_res_query_shape(5, &[2304, 3]).is_ok());
        assert!(check_res_query_shape(4, &[2304]).is_ok());
        for (phys, dims) in [(5usize, vec![2304u64]), (4, vec![2304, 3]), (11, vec![2304]), (6, vec![2304, 3])] {
            let e = check_res_query_shape(phys, &dims).expect_err("wrong shape must error");
            assert!(format!("{e}").starts_with("inkling2_loop: attn_res_query"), "{e}");
        }
        for phys in [11usize, 17, 23] {
            assert!(check_res_query_shape(phys, &[2304, 3]).is_ok());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_vocab_check_refuses_padded_vocab() {
        assert!(check_vocab(200_058, 201_024).is_ok());
        assert!(check_vocab(201_024, 201_024).is_err());
        assert!(check_vocab(201_025, 201_024).is_err());
    }
}
