// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ViT (vision-tower) weights for Qwen3.5/3.6-VL, loaded from a separate
// "mmproj" GGUF file (`general.architecture = "clip"`,
// `general.type = "mmproj"`, `clip.projector_type = "qwen3vl_merger"`).
//
// Mirrors `mtp_qwen.rs`'s `MtpHeadWeightsSoa::load` pattern: an independent
// `GgufFile` open, a single `DeviceArena` sized from the tensor list, and
// per-tensor load helpers reading from a raw `File` handle at
// `gguf.tensor_data_offset(info)`. Unlike the MTP head, the ViT has no
// quantization (BF16 weights, F32 biases/norms) so no SOA repacking is
// needed — BF16 tensors are kept as raw bytes, F32 tensors as `DeviceView<f32>`.

#[cfg(feature = "sycl")]
use std::fs::File;
#[cfg(feature = "sycl")]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "sycl")]
use std::path::Path;
#[cfg(feature = "sycl")]
use std::time::Instant;

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceArena, DeviceView, GpuDevice};
#[cfg(feature = "sycl")]
use super::gguf::GgufFile;
#[cfg(feature = "sycl")]
use super::weight_util::tensor_byte_size;

/// ViT vision-tower dimension config, read from the mmproj GGUF's
/// `clip.vision.*` metadata at model-load time (Qwen3.5/3.6-VL
/// `qwen3vl_merger` mmproj). Mirrors the `RopeParams`/`mrope_section`
/// convention (`config.rs`): a struct field populated once at load time,
/// not a bare hardcoded `const`.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy)]
pub struct VitConfig {
    /// `clip.vision.block_count`.
    pub n_layers: usize,
    /// `clip.vision.embedding_length`.
    pub hidden_size: usize,
    /// `clip.vision.feed_forward_length`.
    pub intermediate_size: usize,
    /// `clip.vision.attention.head_count`.
    pub n_heads: usize,
    /// Derived: `hidden_size / n_heads`.
    pub head_dim: usize,
    /// Derived from `mm.2.weight`'s own tensor shape (out dim), not a
    /// separate GGUF key.
    pub out_hidden_size: usize,
    /// `clip.vision.patch_size`.
    pub patch_size: usize,
    /// `clip.vision.spatial_merge_size`.
    pub spatial_merge_size: usize,
}

#[cfg(feature = "sycl")]
impl VitConfig {
    /// Read the ViT tower dimensions from the mmproj GGUF's `clip.vision.*`
    /// metadata. Hard error if a key is missing — this is a single-
    /// supported-checkpoint feature where a mismatched mmproj should fail
    /// loudly at load time, not silently corrupt numerics downstream.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, anyhow::Error> {
        use anyhow::Context;

        let n_layers = gguf.get_u32("clip.vision.block_count")
            .context("VitConfig::from_gguf: missing clip.vision.block_count")?
            as usize;
        let hidden_size = gguf.get_u32("clip.vision.embedding_length")
            .context("VitConfig::from_gguf: missing clip.vision.embedding_length")?
            as usize;
        let intermediate_size = gguf.get_u32("clip.vision.feed_forward_length")
            .context("VitConfig::from_gguf: missing clip.vision.feed_forward_length")?
            as usize;
        let n_heads = gguf.get_u32("clip.vision.attention.head_count")
            .context("VitConfig::from_gguf: missing clip.vision.attention.head_count")?
            as usize;
        let patch_size = gguf.get_u32("clip.vision.patch_size")
            .context("VitConfig::from_gguf: missing clip.vision.patch_size")?
            as usize;
        let spatial_merge_size = gguf.get_u32("clip.vision.spatial_merge_size")
            .context("VitConfig::from_gguf: missing clip.vision.spatial_merge_size")?
            as usize;

        anyhow::ensure!(n_heads > 0, "VitConfig::from_gguf: clip.vision.attention.head_count is 0");
        anyhow::ensure!(
            hidden_size % n_heads == 0,
            "VitConfig::from_gguf: clip.vision.embedding_length {hidden_size} not divisible by \
             clip.vision.attention.head_count {n_heads}",
        );
        let head_dim = hidden_size / n_heads;

        // out_hidden_size is not a separate GGUF key — derive it from the
        // "mm.2.weight" tensor's own shape (dims[1] == out dim, per the
        // GGUF column-major convention: dims[0]=ncols/in, dims[1]=nrows/out
        // — see weights.rs's equivalent comment).
        let mm2_idx = *gguf.tensor_map.get("mm.2.weight")
            .with_context(|| "VitConfig::from_gguf: mm.2.weight tensor not found")?;
        let mm2_info = &gguf.tensors[mm2_idx];
        let out_hidden_size = *mm2_info.dims.get(1)
            .with_context(|| "VitConfig::from_gguf: mm.2.weight has fewer than 2 dims")?
            as usize;

        Ok(Self {
            n_layers,
            hidden_size,
            intermediate_size,
            n_heads,
            head_dim,
            out_hidden_size,
            patch_size,
            spatial_merge_size,
        })
    }
}

/// Which mmproj projector layout a `VitWeights` was loaded from. Read from
/// `clip.vision.projector_type`, else `clip.projector_type`; no key at all keeps the
/// Qwen behaviour. (Kept beside `VitConfig`, not inside it: `VitConfig` is built by struct
/// literal in `vit_forward.rs` tests, which this change must not touch.)
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VitProjector {
    /// `qwen3vl_merger`: Qwen3.5/3.6-VL (unchanged path).
    Qwen3vlMerger,
    /// `inkling2v`: Inkling-2 ViT (CLS row, pre_ln, interleaved axial RoPE folded into the
    /// q/k row order, LayerScale folded into out_proj / ffn_down, bias-free 2-layer merger).
    Inkling2v,
}

#[cfg(feature = "sycl")]
impl VitProjector {
    /// Resolve the projector from the mmproj metadata. Any value other than
    /// `qwen3vl_merger` / `inkling2v` is a load error naming the key and value.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, anyhow::Error> {
        let (key, val) = if let Ok(v) = gguf.get_str("clip.vision.projector_type") {
            ("clip.vision.projector_type", v)
        } else if let Ok(v) = gguf.get_str("clip.projector_type") {
            ("clip.projector_type", v)
        } else {
            return Ok(Self::Qwen3vlMerger);
        };
        match val {
            "qwen3vl_merger" => Ok(Self::Qwen3vlMerger),
            "inkling2v" => Ok(Self::Inkling2v),
            other => anyhow::bail!(
                "VitProjector::from_gguf: unsupported {key} = {other:?} \
                 (expected qwen3vl_merger or inkling2v)"
            ),
        }
    }

    /// A CLS row (`class_embd + class_pos_embd`) is prepended per image.
    pub fn has_cls(self) -> bool { self == Self::Inkling2v }
    /// A LayerNorm (`pre_ln`) runs before layer 0; Inkling has no `post_ln`.
    pub fn pre_ln(self) -> bool { self == Self::Inkling2v }
}

/// Inkling-only tensors (None for the Qwen projector).
#[cfg(feature = "sycl")]
pub struct Inkling2vExtra {
    pub class_embd: DeviceView<f32>,      // [1024]
    pub class_pos_embd: DeviceView<f32>,  // [1024]
    pub pre_ln_weight: DeviceView<f32>,   // [1024]
    pub pre_ln_bias: DeviceView<f32>,     // [1024]
}

/// One transformer block's tensors. BF16 weights are kept as raw bytes
/// (no quantization, no SOA split); F32 biases/norms are `DeviceView<f32>`.
#[cfg(feature = "sycl")]
pub struct VitLayerWeights {
    pub attn_qkv_weight: DeviceView<u8>,   // BF16 [1152, 3456]
    pub attn_qkv_bias: DeviceView<f32>,    // [3456]
    pub attn_out_weight: DeviceView<u8>,   // BF16 [1152, 1152]
    pub attn_out_bias: DeviceView<f32>,    // [1152]
    pub ffn_up_weight: DeviceView<u8>,     // BF16 [1152, 4304]
    pub ffn_up_bias: DeviceView<f32>,      // [4304]
    pub ffn_down_weight: DeviceView<u8>,   // BF16 [4304, 1152]
    pub ffn_down_bias: DeviceView<f32>,    // [1152]
    pub ln1_weight: DeviceView<f32>,       // [1152]
    pub ln1_bias: DeviceView<f32>,         // [1152]
    pub ln2_weight: DeviceView<f32>,       // [1152]
    pub ln2_bias: DeviceView<f32>,         // [1152]
}

/// All ViT (vision-tower) weights resident on GPU, loaded from a separate
/// mmproj GGUF file. Peer of `MtpHeadWeightsSoa` (own `GgufFile`, own
/// `DeviceArena`, independent of the main model's `WeightCache`).
#[cfg(feature = "sycl")]
pub struct VitWeights {
    pub config: VitConfig,

    pub layers: Vec<VitLayerWeights>,

    // Patch embedding (Conv3D temporal-dim split into 2 weight tensors).
    pub patch_embd_weight: DeviceView<f32>,    // [16, 16, 3, 1152]
    pub patch_embd_weight_1: DeviceView<f32>,  // [16, 16, 3, 1152]
    pub patch_embd_bias: DeviceView<f32>,      // [1152]

    pub position_embd_weight: DeviceView<f32>, // [1152, 2304]

    pub post_ln_weight: DeviceView<f32>,       // [1152]
    pub post_ln_bias: DeviceView<f32>,         // [1152]

    // Multimodal merger projection (mm.0 -> gelu -> mm.2).
    pub mm_0_weight: DeviceView<u8>,            // BF16 [4608, 4608]
    pub mm_0_bias: DeviceView<f32>,             // [4608]
    pub mm_2_weight: DeviceView<u8>,             // BF16 [4608, 2048]
    pub mm_2_bias: DeviceView<f32>,              // [2048]

    /// Projector layout. For `Inkling2v` (§C-WEIGHTS): `patch_embd_weight` is the Linear
    /// [1024, 1200] in HWC patch order (`patch_embd_weight_1` / `post_ln_*` are 1-element
    /// placeholders, never read), `patch_embd_bias`, `mm_0_bias`, `mm_2_bias` are zeros (the
    /// Inkling patch embed and merger have no bias), `position_embd_weight` is the [1024, 1024]
    /// table, `mm_0_weight` = merger fc1 [4096, 4096], `mm_2_weight` = fc2 [2304, 4096].
    pub projector: VitProjector,
    pub inkling: Option<Inkling2vExtra>,

    _arena: DeviceArena,
}

/// GGML tensor type ids of the two 16-bit float formats an mmproj may carry its weights in.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
const GGUF_TYPE_F16: u32 = 1;
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
const GGUF_TYPE_BF16: u32 = 30;

/// IEEE half -> f32 (exact).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // Subnormal half: normalise.
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> bf16 bits, round-to-nearest-even (NaN stays NaN).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Bytes a weight tensor occupies in the arena after loading: matrices load as 16-bit (BF16; an F16
/// source is converted), everything loaded through `load_f32` is widened to f32.
#[cfg(feature = "sycl")]
fn loaded_byte_size(name: &str, info: &super::gguf::TensorInfo) -> usize {
    let is_f32_target = !(name.ends_with("attn_qkv.weight")
        || name.ends_with("attn_out.weight")
        || name.ends_with("ffn_up.weight")
        || name.ends_with("ffn_down.weight")
        || name == "mm.0.weight"
        || name == "mm.2.weight");
    if is_f32_target { info.n_elements as usize * 4 } else { tensor_byte_size(info) }
}

/// Load a 16-bit matrix tensor into the arena as BF16. A BF16 source (Qwen3.6-VL mmproj) is copied
/// verbatim; an F16 source (decision-model mmproj, converted from the BF16 checkpoint) is converted, which is
/// lossless for in-range weights because a BF16 value has fewer mantissa bits than an F16 one.
#[cfg(feature = "sycl")]
fn load_raw(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
) -> Result<DeviceView<u8>, anyhow::Error> {
    use anyhow::Context;

    let idx = *gguf.tensor_map.get(name)
        .with_context(|| format!("ViT tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    let byte_size = tensor_byte_size(info);
    let offset = gguf.tensor_data_offset(info);

    anyhow::ensure!(
        info.dtype == GGUF_TYPE_BF16 || info.dtype == GGUF_TYPE_F16,
        "ViT matrix {name} must be BF16 or F16, got {}", info.dtype_name()
    );
    let view = arena.alloc::<u8>(byte_size)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; byte_size];
    file.read_exact(&mut buf)?;
    if info.dtype == GGUF_TYPE_F16 {
        for c in buf.chunks_exact_mut(2) {
            let h = u16::from_le_bytes([c[0], c[1]]);
            c.copy_from_slice(&f32_to_bf16_bits(f16_bits_to_f32(h)).to_le_bytes());
        }
    }
    view.copy_from_host(&buf)?;
    Ok(view)
}

/// Load an F32 tensor into the arena from a GGUF file.
#[cfg(feature = "sycl")]
fn load_f32(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
) -> Result<DeviceView<f32>, anyhow::Error> {
    let floats = read_tensor_f32(name, gguf, file)?;
    let view = arena.alloc::<f32>(floats.len())?;
    view.copy_from_host(&floats)?;
    Ok(view)
}

/// Read a tensor to host f32: F32 verbatim, F16 / BF16 widened (exact).
#[cfg(feature = "sycl")]
fn read_tensor_f32(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
) -> Result<Vec<f32>, anyhow::Error> {
    use anyhow::Context;

    let idx = *gguf.tensor_map.get(name)
        .with_context(|| format!("ViT tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    anyhow::ensure!(
        info.dtype == 0 || info.dtype == GGUF_TYPE_F16 || info.dtype == GGUF_TYPE_BF16,
        "expected F32 (or F16 / BF16, widened) for {name}, got {}", info.dtype_name()
    );
    let n = info.n_elements as usize;
    let offset = gguf.tensor_data_offset(info);

    file.seek(SeekFrom::Start(offset))?;
    let floats: Vec<f32> = if info.dtype == GGUF_TYPE_F16 || info.dtype == GGUF_TYPE_BF16 {
        let mut bytes = vec![0u8; n * 2];
        file.read_exact(&mut bytes)?;
        bytes.chunks_exact(2).map(|b| {
            let h = u16::from_le_bytes([b[0], b[1]]);
            if info.dtype == GGUF_TYPE_BF16 { bf16_bits_to_f32(h) } else { f16_bits_to_f32(h) }
        }).collect()
    } else {
        let mut bytes = vec![0u8; n * 4];
        file.read_exact(&mut bytes)?;
        bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    };
    Ok(floats)
}

/// bf16 bits -> f32 (exact).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn bf16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

// ---------------------------------------------------------------------------
// inkling2v: pure host transforms (no device), unit-tested in `mod tests`.
// ---------------------------------------------------------------------------

/// Per-head q/k row permutation (§C-ROPE). `w` is `[n_heads * head_dim, cols]` row-major
/// (`cols == 1` for a bias). For head h: new row `h*hd + j` = old row `h*hd + 2j` (j < hd/2),
/// new row `h*hd + hd/2 + j` = old row `h*hd + 2j + 1`. Interleaved pairs (2j, 2j+1) become
/// (j, j + hd/2), i.e. rotate-half layout.
#[cfg(feature = "sycl")]
pub(crate) fn permute_qk_rows(w: &[f32], n_heads: usize, head_dim: usize, cols: usize) -> Vec<f32> {
    assert_eq!(w.len(), n_heads * head_dim * cols);
    let half = head_dim / 2;
    let mut out = vec![0f32; w.len()];
    for h in 0..n_heads {
        for j in 0..half {
            let (a, b) = (h * head_dim + 2 * j, h * head_dim + 2 * j + 1);
            let (da, db) = (h * head_dim + j, h * head_dim + half + j);
            out[da * cols..(da + 1) * cols].copy_from_slice(&w[a * cols..(a + 1) * cols]);
            out[db * cols..(db + 1) * cols].copy_from_slice(&w[b * cols..(b + 1) * cols]);
        }
    }
    out
}

/// LayerScale fold (§C-LS): `lambda * (W x + b) = (diag(lambda) W) x + lambda * b`, in fp32.
/// `w` is `[rows, cols]` row-major with `rows == lambda.len()`.
#[cfg(feature = "sycl")]
pub(crate) fn fold_layerscale(w: &mut [f32], b: &mut [f32], lambda: &[f32]) {
    let rows = lambda.len();
    assert_eq!(b.len(), rows);
    assert_eq!(w.len() % rows, 0);
    let cols = w.len() / rows;
    for (r, &l) in lambda.iter().enumerate() {
        for v in &mut w[r * cols..(r + 1) * cols] {
            *v *= l;
        }
        b[r] *= l;
    }
}

/// Patch-embed reshape: the GGUF stores the Inkling linear patch embedding as a conv
/// `[out, 3, ps, ps]` (channel-major, converter permute (0,3,1,2) of an HWC linear). Return the
/// Linear weight `[out, ps*ps*3]` in HWC patch order: `[o][h][w][c]`.
#[cfg(feature = "sycl")]
pub(crate) fn patch_embed_conv_to_hwc_linear(w: &[f32], out: usize, ps: usize) -> Vec<f32> {
    assert_eq!(w.len(), out * 3 * ps * ps);
    let mut res = vec![0f32; w.len()];
    for o in 0..out {
        for c in 0..3 {
            for h in 0..ps {
                for x in 0..ps {
                    res[((o * ps + h) * ps + x) * 3 + c] = w[((o * 3 + c) * ps + h) * ps + x];
                }
            }
        }
    }
    res
}

/// Host-side tensors of one Inkling layer before the transforms (f32).
#[cfg(feature = "sycl")]
pub(crate) struct Inkling2vLayerSrc {
    pub qkv_w: Vec<f32>, pub qkv_b: Vec<f32>,     // rows [q; k; v]
    pub out_w: Vec<f32>, pub out_b: Vec<f32>,
    pub up_w: Vec<f32>, pub up_b: Vec<f32>,
    pub down_w: Vec<f32>, pub down_b: Vec<f32>,
    pub ls1: Vec<f32>, pub ls2: Vec<f32>,
    pub ln1_w: Vec<f32>, pub ln1_b: Vec<f32>,
    pub ln2_w: Vec<f32>, pub ln2_b: Vec<f32>,
}

/// Host-side layer after permute + fold: matrices as BF16 bits, biases / norms f32.
#[cfg(feature = "sycl")]
pub(crate) struct Inkling2vLayerHost {
    pub qkv_w: Vec<u16>, pub qkv_b: Vec<f32>,
    pub out_w: Vec<u16>, pub out_b: Vec<f32>,
    pub up_w: Vec<u16>, pub up_b: Vec<f32>,
    pub down_w: Vec<u16>, pub down_b: Vec<f32>,
    pub ln1_w: Vec<f32>, pub ln1_b: Vec<f32>,
    pub ln2_w: Vec<f32>, pub ln2_b: Vec<f32>,
}

#[cfg(feature = "sycl")]
fn to_bf16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16_bits(x)).collect()
}

/// §C-ROPE on q and k rows (weights and biases), §C-LS on out_proj and ffn_down; fold in f32,
/// store BF16 (weights) / f32 (biases).
#[cfg(feature = "sycl")]
pub(crate) fn build_inkling2v_layer(
    mut s: Inkling2vLayerSrc,
    hidden: usize,
    n_heads: usize,
    head_dim: usize,
) -> Inkling2vLayerHost {
    assert_eq!(hidden, n_heads * head_dim);
    assert_eq!(s.qkv_w.len(), 3 * hidden * hidden);
    assert_eq!(s.qkv_b.len(), 3 * hidden);
    let qk = 2 * hidden;
    let qk_w = permute_qk_rows(&s.qkv_w[..qk * hidden], 2 * n_heads, head_dim, hidden);
    s.qkv_w[..qk * hidden].copy_from_slice(&qk_w);
    let qk_b = permute_qk_rows(&s.qkv_b[..qk], 2 * n_heads, head_dim, 1);
    s.qkv_b[..qk].copy_from_slice(&qk_b);
    fold_layerscale(&mut s.out_w, &mut s.out_b, &s.ls1);
    fold_layerscale(&mut s.down_w, &mut s.down_b, &s.ls2);
    Inkling2vLayerHost {
        qkv_w: to_bf16(&s.qkv_w), qkv_b: s.qkv_b,
        out_w: to_bf16(&s.out_w), out_b: s.out_b,
        up_w: to_bf16(&s.up_w), up_b: s.up_b,
        down_w: to_bf16(&s.down_w), down_b: s.down_b,
        ln1_w: s.ln1_w, ln1_b: s.ln1_b,
        ln2_w: s.ln2_w, ln2_b: s.ln2_b,
    }
}

/// First candidate tensor name present in the GGUF (a name the file spells differently is
/// found here; the error lists every candidate tried).
#[cfg(feature = "sycl")]
fn resolve_name(gguf: &GgufFile, cands: &[String]) -> Result<String, anyhow::Error> {
    for c in cands {
        if gguf.tensor_map.contains_key(c.as_str()) {
            return Ok(c.clone());
        }
    }
    anyhow::bail!("inkling2v tensor not found, tried: {}", cands.join(", "))
}

/// `base` and `base.weight` as candidates.
#[cfg(feature = "sycl")]
fn with_weight(bases: &[&str]) -> Vec<String> {
    bases.iter().flat_map(|b| [format!("{b}.weight"), b.to_string()]).collect()
}

/// All tensor names in the mmproj GGUF (334 total for the checkpoint's 27
/// layers x 12 + 8 globals, matching `inspect_gguf`'s re-verified listing;
/// `n_layers` is read from `VitConfig::from_gguf` rather than hardcoded).
#[cfg(feature = "sycl")]
fn all_tensor_names(n_layers: usize) -> Vec<String> {
    let mut names = Vec::with_capacity(n_layers * 12 + 8);
    for i in 0..n_layers {
        names.push(format!("v.blk.{i}.attn_qkv.weight"));
        names.push(format!("v.blk.{i}.attn_qkv.bias"));
        names.push(format!("v.blk.{i}.attn_out.weight"));
        names.push(format!("v.blk.{i}.attn_out.bias"));
        names.push(format!("v.blk.{i}.ffn_up.weight"));
        names.push(format!("v.blk.{i}.ffn_up.bias"));
        names.push(format!("v.blk.{i}.ffn_down.weight"));
        names.push(format!("v.blk.{i}.ffn_down.bias"));
        names.push(format!("v.blk.{i}.ln1.weight"));
        names.push(format!("v.blk.{i}.ln1.bias"));
        names.push(format!("v.blk.{i}.ln2.weight"));
        names.push(format!("v.blk.{i}.ln2.bias"));
    }
    names.push("v.patch_embd.weight".to_string());
    names.push("v.patch_embd.weight.1".to_string());
    names.push("v.patch_embd.bias".to_string());
    names.push("v.position_embd.weight".to_string());
    names.push("v.post_ln.weight".to_string());
    names.push("v.post_ln.bias".to_string());
    names.push("mm.0.weight".to_string());
    names.push("mm.0.bias".to_string());
    names.push("mm.2.weight".to_string());
    names.push("mm.2.bias".to_string());
    names
}

#[cfg(feature = "sycl")]
impl VitWeights {
    /// Load the ViT vision-tower weights from a separate mmproj GGUF file
    /// into GPU memory. Uses a single `DeviceArena` allocation for all 334
    /// tensors to avoid Level Zero OUT_OF_RESOURCES from too many small
    /// allocations (same rationale as `MtpHeadWeightsSoa::load`).
    pub fn load(path: &Path, gpu: &GpuDevice) -> Result<Self, anyhow::Error> {
        use anyhow::Context;

        let path_str = path.to_str().context("mmproj path is not valid UTF-8")?;
        let t0 = Instant::now();
        let gguf = GgufFile::open(path_str)?;
        // Projector first: an unsupported projector_type is the error to report, not the
        // tensor or key it then lacks (RT-31).
        let projector = VitProjector::from_gguf(&gguf)?;
        let config = VitConfig::from_gguf(&gguf)?;

        eprintln!("[vit] Loading ViT vision tower from {} ({} tensors, projector {:?})",
            path_str, gguf.tensors.len(), projector);
        if projector == VitProjector::Inkling2v {
            return Self::load_inkling2v(path, &gguf, config, gpu, t0);
        }

        let names = all_tensor_names(config.n_layers);

        // Calculate total arena size.
        let mut total_bytes = 0usize;
        for name in &names {
            let idx = *gguf.tensor_map.get(name.as_str())
                .with_context(|| format!("ViT tensor not found: {name}"))?;
            let info = &gguf.tensors[idx];
            total_bytes += loaded_byte_size(name, info);
            // Alignment padding (16 bytes), matching MtpHeadWeightsSoa::load.
            total_bytes = (total_bytes + 15) & !15;
        }
        // Extra headroom for arena alignment.
        total_bytes += 4096;

        eprintln!("[vit] Arena size: {:.1} MB", total_bytes as f64 / 1024.0 / 1024.0);
        let mut arena = DeviceArena::new(gpu, total_bytes)?;
        let mut file = File::open(path)?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let attn_qkv_weight = load_raw(&format!("v.blk.{i}.attn_qkv.weight"), &gguf, &mut file, &mut arena)?;
            let attn_qkv_bias = load_f32(&format!("v.blk.{i}.attn_qkv.bias"), &gguf, &mut file, &mut arena)?;
            let attn_out_weight = load_raw(&format!("v.blk.{i}.attn_out.weight"), &gguf, &mut file, &mut arena)?;
            let attn_out_bias = load_f32(&format!("v.blk.{i}.attn_out.bias"), &gguf, &mut file, &mut arena)?;
            let ffn_up_weight = load_raw(&format!("v.blk.{i}.ffn_up.weight"), &gguf, &mut file, &mut arena)?;
            let ffn_up_bias = load_f32(&format!("v.blk.{i}.ffn_up.bias"), &gguf, &mut file, &mut arena)?;
            let ffn_down_weight = load_raw(&format!("v.blk.{i}.ffn_down.weight"), &gguf, &mut file, &mut arena)?;
            let ffn_down_bias = load_f32(&format!("v.blk.{i}.ffn_down.bias"), &gguf, &mut file, &mut arena)?;
            let ln1_weight = load_f32(&format!("v.blk.{i}.ln1.weight"), &gguf, &mut file, &mut arena)?;
            let ln1_bias = load_f32(&format!("v.blk.{i}.ln1.bias"), &gguf, &mut file, &mut arena)?;
            let ln2_weight = load_f32(&format!("v.blk.{i}.ln2.weight"), &gguf, &mut file, &mut arena)?;
            let ln2_bias = load_f32(&format!("v.blk.{i}.ln2.bias"), &gguf, &mut file, &mut arena)?;

            layers.push(VitLayerWeights {
                attn_qkv_weight, attn_qkv_bias,
                attn_out_weight, attn_out_bias,
                ffn_up_weight, ffn_up_bias,
                ffn_down_weight, ffn_down_bias,
                ln1_weight, ln1_bias,
                ln2_weight, ln2_bias,
            });
        }

        let patch_embd_weight = load_f32("v.patch_embd.weight", &gguf, &mut file, &mut arena)?;
        let patch_embd_weight_1 = load_f32("v.patch_embd.weight.1", &gguf, &mut file, &mut arena)?;
        let patch_embd_bias = load_f32("v.patch_embd.bias", &gguf, &mut file, &mut arena)?;
        let position_embd_weight = load_f32("v.position_embd.weight", &gguf, &mut file, &mut arena)?;
        let post_ln_weight = load_f32("v.post_ln.weight", &gguf, &mut file, &mut arena)?;
        let post_ln_bias = load_f32("v.post_ln.bias", &gguf, &mut file, &mut arena)?;
        let mm_0_weight = load_raw("mm.0.weight", &gguf, &mut file, &mut arena)?;
        let mm_0_bias = load_f32("mm.0.bias", &gguf, &mut file, &mut arena)?;
        let mm_2_weight = load_raw("mm.2.weight", &gguf, &mut file, &mut arena)?;
        let mm_2_bias = load_f32("mm.2.bias", &gguf, &mut file, &mut arena)?;

        let elapsed = t0.elapsed();
        eprintln!("[vit] ViT vision tower loaded: {:.1} MB in {:.2}s ({:.1} MB/s)",
            arena.used() as f64 / 1024.0 / 1024.0,
            elapsed.as_secs_f64(),
            arena.used() as f64 / 1024.0 / 1024.0 / elapsed.as_secs_f64());

        Ok(Self {
            config,
            layers,
            patch_embd_weight, patch_embd_weight_1, patch_embd_bias,
            position_embd_weight,
            post_ln_weight, post_ln_bias,
            mm_0_weight, mm_0_bias,
            mm_2_weight, mm_2_bias,
            projector,
            inkling: None,
            _arena: arena,
        })
    }

    /// `inkling2v` arm: every tensor is read to host f32, transformed (§C-QKV concat, §C-ROPE
    /// q/k row permutation, §C-LS fold, patch-embed conv -> HWC linear) and uploaded once.
    /// Tensor names are the llama.cpp conversion names (unconfirmed against the real file until
    /// RA-3 / `inspect_gguf`); `resolve_name` tries the `.weight` and bare spellings.
    fn load_inkling2v(
        path: &Path,
        gguf: &GgufFile,
        config: VitConfig,
        gpu: &GpuDevice,
        t0: Instant,
    ) -> Result<Self, anyhow::Error> {
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let mut file = File::open(path)?;

        // Read one tensor by the first candidate name present; check its element count.
        let mut rd = |cands: &[String], n: usize| -> Result<Vec<f32>, anyhow::Error> {
            let name = resolve_name(gguf, cands)?;
            let v = read_tensor_f32(&name, gguf, &mut file)?;
            anyhow::ensure!(v.len() == n, "inkling2v tensor {name}: {} elements, expected {n}", v.len());
            Ok(v)
        };
        let one = |s: String| vec![s];
        let wb = |s: &str| vec![format!("{s}.weight"), s.to_string()];

        let mut hosts: Vec<Inkling2vLayerHost> = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let b = format!("v.blk.{i}");
            let (qkv_w, qkv_b) = if gguf.tensor_map.contains_key(format!("{b}.attn_qkv.weight").as_str()) {
                let w = rd(&one(format!("{b}.attn_qkv.weight")), 3 * h * h)?;
                let bias = rd(&one(format!("{b}.attn_qkv.bias")), 3 * h)
                    .unwrap_or_else(|_| vec![0f32; 3 * h]);
                (w, bias)
            } else {
                let mut w = Vec::with_capacity(3 * h * h);
                let mut bias = Vec::with_capacity(3 * h);
                for p in ["attn_q", "attn_k", "attn_v"] {
                    w.extend(rd(&one(format!("{b}.{p}.weight")), h * h)?);
                    bias.extend(rd(&one(format!("{b}.{p}.bias")), h).unwrap_or_else(|_| vec![0f32; h]));
                }
                (w, bias)
            };
            let src = Inkling2vLayerSrc {
                qkv_w, qkv_b,
                out_w: rd(&one(format!("{b}.attn_out.weight")), h * h)?,
                out_b: rd(&one(format!("{b}.attn_out.bias")), h).unwrap_or_else(|_| vec![0f32; h]),
                up_w: rd(&one(format!("{b}.ffn_up.weight")), inter * h)?,
                up_b: rd(&one(format!("{b}.ffn_up.bias")), inter).unwrap_or_else(|_| vec![0f32; inter]),
                down_w: rd(&one(format!("{b}.ffn_down.weight")), h * inter)?,
                down_b: rd(&one(format!("{b}.ffn_down.bias")), h).unwrap_or_else(|_| vec![0f32; h]),
                ls1: rd(&wb(&format!("{b}.ls1")), h)?,
                ls2: rd(&wb(&format!("{b}.ls2")), h)?,
                ln1_w: rd(&one(format!("{b}.ln1.weight")), h)?,
                ln1_b: rd(&one(format!("{b}.ln1.bias")), h)?,
                ln2_w: rd(&one(format!("{b}.ln2.weight")), h)?,
                ln2_b: rd(&one(format!("{b}.ln2.bias")), h)?,
            };
            hosts.push(build_inkling2v_layer(src, h, config.n_heads, config.head_dim));
        }

        let ps = config.patch_size;
        let patch_conv = rd(&one("v.patch_embd.weight".to_string()), h * 3 * ps * ps)?;
        let patch_lin = patch_embed_conv_to_hwc_linear(&patch_conv, h, ps);
        drop(patch_conv);
        let pos = {
            let name = resolve_name(gguf, &wb("v.position_embd"))?;
            let n = gguf.tensors[gguf.tensor_map[name.as_str()]].n_elements as usize;
            rd(&[name], n)?
        };
        let class_embd = rd(&wb("v.class_embd"), h)?;
        let class_pos = rd(
            &{
                let mut c = wb("v.class_pos_embd");
                c.extend(wb("v.cls_pos_embd"));
                c.extend(wb("v.class_position_embd"));
                c
            },
            h,
        )?;
        let pre_ln_w = rd(&one("v.pre_ln.weight".to_string()), h)?;
        let pre_ln_b = rd(&one("v.pre_ln.bias".to_string()), h)?;
        let fc1_n = 4 * h;
        let fc1 = rd(&one("mm.1.weight".to_string()), fc1_n * fc1_n)?;
        let out_h = config.out_hidden_size;
        let fc2 = rd(&one("mm.2.weight".to_string()), out_h * fc1_n)?;

        // Arena size from what is actually stored (16-byte aligned per tensor).
        let mut total = 4096usize;
        let mut add = |bytes: usize| total += (bytes + 15) & !15;
        for l in &hosts {
            for m in [&l.qkv_w, &l.out_w, &l.up_w, &l.down_w] { add(m.len() * 2); }
            for v in [&l.qkv_b, &l.out_b, &l.up_b, &l.down_b, &l.ln1_w, &l.ln1_b, &l.ln2_w, &l.ln2_b] {
                add(v.len() * 4);
            }
        }
        for n in [patch_lin.len(), h, pos.len(), h, h, h, h, 1, 1, 1, fc1_n, out_h] { add(n * 4); }
        add(fc1.len() * 2);
        add(fc2.len() * 2);
        eprintln!("[vit] Arena size: {:.1} MB", total as f64 / 1024.0 / 1024.0);
        let mut arena = DeviceArena::new(gpu, total)?;

        fn up_bf16(arena: &mut DeviceArena, v: &[u16]) -> Result<DeviceView<u8>, anyhow::Error> {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let view = arena.alloc::<u8>(bytes.len())?;
            view.copy_from_host(&bytes)?;
            Ok(view)
        }
        fn up_f32(arena: &mut DeviceArena, v: &[f32]) -> Result<DeviceView<f32>, anyhow::Error> {
            let view = arena.alloc::<f32>(v.len())?;
            view.copy_from_host(v)?;
            Ok(view)
        }

        let mut layers = Vec::with_capacity(hosts.len());
        for l in &hosts {
            layers.push(VitLayerWeights {
                attn_qkv_weight: up_bf16(&mut arena, &l.qkv_w)?,
                attn_qkv_bias: up_f32(&mut arena, &l.qkv_b)?,
                attn_out_weight: up_bf16(&mut arena, &l.out_w)?,
                attn_out_bias: up_f32(&mut arena, &l.out_b)?,
                ffn_up_weight: up_bf16(&mut arena, &l.up_w)?,
                ffn_up_bias: up_f32(&mut arena, &l.up_b)?,
                ffn_down_weight: up_bf16(&mut arena, &l.down_w)?,
                ffn_down_bias: up_f32(&mut arena, &l.down_b)?,
                ln1_weight: up_f32(&mut arena, &l.ln1_w)?,
                ln1_bias: up_f32(&mut arena, &l.ln1_b)?,
                ln2_weight: up_f32(&mut arena, &l.ln2_w)?,
                ln2_bias: up_f32(&mut arena, &l.ln2_b)?,
            });
        }
        drop(hosts);

        let patch_embd_weight = up_f32(&mut arena, &patch_lin)?;
        let patch_embd_weight_1 = up_f32(&mut arena, &[0.0])?;
        let patch_embd_bias = up_f32(&mut arena, &vec![0f32; h])?;
        let position_embd_weight = up_f32(&mut arena, &pos)?;
        let post_ln_weight = up_f32(&mut arena, &[0.0])?;
        let post_ln_bias = up_f32(&mut arena, &[0.0])?;
        let mm_0_weight = up_bf16(&mut arena, &to_bf16(&fc1))?;
        let mm_0_bias = up_f32(&mut arena, &vec![0f32; fc1_n])?;
        let mm_2_weight = up_bf16(&mut arena, &to_bf16(&fc2))?;
        let mm_2_bias = up_f32(&mut arena, &vec![0f32; out_h])?;
        let inkling = Inkling2vExtra {
            class_embd: up_f32(&mut arena, &class_embd)?,
            class_pos_embd: up_f32(&mut arena, &class_pos)?,
            pre_ln_weight: up_f32(&mut arena, &pre_ln_w)?,
            pre_ln_bias: up_f32(&mut arena, &pre_ln_b)?,
        };

        let secs = t0.elapsed().as_secs_f64();
        eprintln!("[vit] inkling2v ViT loaded: {:.1} MB in {:.2}s",
            arena.used() as f64 / 1024.0 / 1024.0, secs);
        Ok(Self {
            config,
            layers,
            patch_embd_weight, patch_embd_weight_1, patch_embd_bias,
            position_embd_weight,
            post_ln_weight, post_ln_bias,
            mm_0_weight, mm_0_bias,
            mm_2_weight, mm_2_bias,
            projector: VitProjector::Inkling2v,
            inkling: Some(inkling),
            _arena: arena,
        })
    }
}

#[cfg(all(test, feature = "sycl"))]
mod tests {
    use super::*;

    fn mmproj_gguf() -> String {
        laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/mmproj-BF16.gguf")
    }

    fn maybe_skip() -> Option<String> {
        if !Path::new(&mmproj_gguf()).exists() {
            Some(format!("mmproj GGUF not present at {}; skipping", mmproj_gguf()))
        } else {
            None
        }
    }

    /// An mmproj whose `clip.vision.projector_type` is unsupported (V01 badtype: `gemma3`, no
    /// tensors) is refused by the projector check with the key and value named, while the
    /// config check would only report the missing `mm.2.weight`; `VitWeights::load` therefore
    /// runs the projector check first (no GPU, a zero-tensor GGUF written to the temp dir).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vit_projector_unsupported_type_named() {
        use crate::model::gguf::{test_support, GgufValue};
        let bytes = test_support::gguf_bytes(&[
            ("general.architecture", GgufValue::String("clip".into())),
            ("clip.vision.projector_type", GgufValue::String("gemma3".into())),
            ("clip.vision.block_count", GgufValue::U32(2)),
            ("clip.vision.embedding_length", GgufValue::U32(16)),
            ("clip.vision.feed_forward_length", GgufValue::U32(32)),
            ("clip.vision.attention.head_count", GgufValue::U32(2)),
            ("clip.vision.patch_size", GgufValue::U32(16)),
            ("clip.vision.spatial_merge_size", GgufValue::U32(2)),
        ]);
        let p = std::env::temp_dir()
            .join(format!("vit_badtype_{}.gguf", std::process::id()));
        std::fs::write(&p, &bytes).expect("write synthetic mmproj");
        let gguf = GgufFile::open(&p).expect("open synthetic mmproj");
        let _ = std::fs::remove_file(&p);
        let err = VitProjector::from_gguf(&gguf).expect_err("gemma3 must be refused");
        let msg = format!("{err:#}");
        assert!(msg.contains("clip.vision.projector_type") && msg.contains("gemma3"), "{msg}");
        let cfg_err = format!("{:#}", VitConfig::from_gguf(&gguf).expect_err("no mm.2.weight"));
        assert!(!cfg_err.contains("gemma3"), "config error must not be the one reported: {cfg_err}");
    }

    /// inkling2v load transforms on a synthetic weight set (2 heads, head_dim 8, hidden 16; no
    /// GPU, no file): fused qkv rows equal the independently permuted concat (q and k only), the
    /// LayerScale fold equals `lambda * (W x + b)`, and the patch-embed conv reshapes to HWC.
    /// All values are small integers / powers of two, exact in BF16, so equality is bitwise.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2v_load_permute_ls_fold() {
        let (hidden, nh, hd, inter) = (16usize, 2usize, 8usize, 8usize);
        let mat = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols).map(|i| (((i * 7 + seed * 13) % 17) as f32) - 8.0).collect()
        };
        let vecf = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i * 5 + seed) % 9) as f32) - 4.0).collect()
        };
        let q_w = mat(hidden, hidden, 1);
        let k_w = mat(hidden, hidden, 2);
        let v_w = mat(hidden, hidden, 3);
        let (q_b, k_b, v_b) = (vecf(hidden, 1), vecf(hidden, 2), vecf(hidden, 3));
        let concat = |a: &[f32], b: &[f32], c: &[f32]| [a, b, c].concat();
        let ls1: Vec<f32> = (0..hidden).map(|i| [0.5f32, 2.0, 0.25, 4.0][i % 4]).collect();
        let ls2: Vec<f32> = (0..hidden).map(|i| [2.0f32, 0.5, 8.0, 1.0][i % 4]).collect();
        let src = || Inkling2vLayerSrc {
            qkv_w: concat(&q_w, &k_w, &v_w),
            qkv_b: concat(&q_b, &k_b, &v_b),
            out_w: mat(hidden, hidden, 4), out_b: vecf(hidden, 4),
            up_w: mat(inter, hidden, 5), up_b: vecf(inter, 5),
            down_w: mat(hidden, inter, 6), down_b: vecf(hidden, 6),
            ls1: ls1.clone(), ls2: ls2.clone(),
            ln1_w: vec![1.0; hidden], ln1_b: vec![0.0; hidden],
            ln2_w: vec![1.0; hidden], ln2_b: vec![0.0; hidden],
        };
        let host = build_inkling2v_layer(src(), hidden, nh, hd);

        // Independent permuted-row expectation: new row h*hd+j <- old h*hd+2j (j<4),
        // new row h*hd+4+j <- old h*hd+2j+1.
        let old_row = |m: &[f32], r: usize| m[r * hidden..(r + 1) * hidden].to_vec();
        let mut checked_moved = 0;
        for (part, (w, b)) in [(&q_w, &q_b), (&k_w, &k_b), (&v_w, &v_b)].into_iter().enumerate() {
            for h in 0..nh {
                for j in 0..hd {
                    let new_r = part * hidden + h * hd + j;
                    let src_r = if part == 2 {
                        h * hd + j // v untouched
                    } else if j < hd / 2 {
                        h * hd + 2 * j
                    } else {
                        h * hd + 2 * (j - hd / 2) + 1
                    };
                    let got: Vec<f32> = host.qkv_w[new_r * hidden..(new_r + 1) * hidden]
                        .iter().map(|&x| bf16_bits_to_f32(x)).collect();
                    assert_eq!(got, old_row(w, src_r), "qkv weight row {new_r}");
                    assert_eq!(host.qkv_b[new_r], b[src_r], "qkv bias row {new_r}");
                    if part < 2 && src_r != h * hd + j { checked_moved += 1; }
                }
            }
        }
        // Positive control: the permutation really moves rows (the check above is not vacuous).
        assert!(checked_moved > 0);
        assert_ne!(host.qkv_w[..hidden * hidden], to_bf16(&q_w)[..], "q rows are permuted");

        // LS fold: out_proj and ffn_down equal lambda * (W x + b) on a probe vector.
        let probe_out: Vec<f32> = (0..hidden).map(|i| (i % 5) as f32 - 2.0).collect();
        let probe_down: Vec<f32> = (0..inter).map(|i| (i % 3) as f32 - 1.0).collect();
        let s = src();
        let matvec = |w: &[f32], b: &[f32], x: &[f32]| -> Vec<f32> {
            (0..b.len()).map(|r| {
                (0..x.len()).map(|c| w[r * x.len() + c] * x[c]).sum::<f32>() + b[r]
            }).collect()
        };
        let want_out: Vec<f32> = matvec(&s.out_w, &s.out_b, &probe_out)
            .iter().zip(&ls1).map(|(y, l)| y * l).collect();
        let fo: Vec<f32> = host.out_w.iter().map(|&x| bf16_bits_to_f32(x)).collect();
        assert_eq!(matvec(&fo, &host.out_b, &probe_out), want_out, "out_proj LS fold");
        let want_down: Vec<f32> = matvec(&s.down_w, &s.down_b, &probe_down)
            .iter().zip(&ls2).map(|(y, l)| y * l).collect();
        let fd: Vec<f32> = host.down_w.iter().map(|&x| bf16_bits_to_f32(x)).collect();
        assert_eq!(matvec(&fd, &host.down_b, &probe_down), want_down, "ffn_down LS fold");
        assert_ne!(want_out, matvec(&s.out_w, &s.out_b, &probe_out), "LS fold is not a no-op");
        // ffn_up is untouched.
        let fu: Vec<f32> = host.up_w.iter().map(|&x| bf16_bits_to_f32(x)).collect();
        assert_eq!(fu, s.up_w);

        // Patch-embed conv [o, 3, ps, ps] -> HWC linear [o, ps*ps*3].
        let (o, ps) = (2usize, 2usize);
        let conv: Vec<f32> = (0..o * 3 * ps * ps).map(|i| i as f32).collect();
        let lin = patch_embed_conv_to_hwc_linear(&conv, o, ps);
        for oo in 0..o { for c in 0..3 { for y in 0..ps { for x in 0..ps {
            assert_eq!(
                lin[((oo * ps + y) * ps + x) * 3 + c],
                conv[((oo * 3 + c) * ps + y) * ps + x]
            );
        }}}}
    }

    /// Loader smoke test: `VitWeights::load` succeeds against the real
    /// mmproj file, the arena size equals the independently-derived sum of
    /// all 334 tensors' byte sizes (from the GGUF's own tensor list, not
    /// hardcoded), and a GPU-to-host round-trip on `v.patch_embd.bias`
    /// matches the GGUF's raw bytes exactly.
    #[test]
    fn vit_weights_load_smoke_test() {
        if let Some(reason) = maybe_skip() {
            eprintln!("SKIP: {reason}");
            return;
        }

        let gpu = GpuDevice::init().expect("init SYCL device");
        let gguf = GgufFile::open(&mmproj_gguf()).expect("open mmproj gguf");
        assert_eq!(gguf.tensors.len(), 334, "expected 334 tensors in mmproj-BF16.gguf");
        assert_eq!(gguf.get_str("general.architecture").unwrap(), "clip");
        assert_eq!(gguf.get_str("general.type").unwrap(), "mmproj");
        assert_eq!(gguf.get_str("clip.projector_type").unwrap(), "qwen3vl_merger");

        // Independently derive the expected arena size from the GGUF's own
        // tensor list (not hardcoded) — same alignment scheme as `load`.
        let names = all_tensor_names(27);
        assert_eq!(names.len(), 334, "tensor-name list must cover all 334 tensors");
        let mut expected_bytes = 0usize;
        for name in &names {
            let idx = *gguf.tensor_map.get(name.as_str())
                .unwrap_or_else(|| panic!("tensor not found: {name}"));
            expected_bytes += tensor_byte_size(&gguf.tensors[idx]);
            expected_bytes = (expected_bytes + 15) & !15;
        }

        let vit = VitWeights::load(Path::new(&mmproj_gguf()), &gpu).expect("load ViT weights");
        assert_eq!(vit.layers.len(), 27);

        // Arena size (excluding the fixed 4096-byte alignment headroom added
        // in `load`) must equal the independently-derived sum.
        assert_eq!(vit._arena.used(), expected_bytes,
            "arena bytes used must equal the independently-summed tensor byte sizes");

        // GPU-to-host round-trip check on v.patch_embd.bias (small, F32):
        // confirm the loaded bytes match the GGUF's raw bytes exactly.
        let idx = *gguf.tensor_map.get("v.patch_embd.bias").unwrap();
        let info = &gguf.tensors[idx];
        assert_eq!(info.dtype, 0, "v.patch_embd.bias expected F32");
        let n = info.n_elements as usize;
        let offset = gguf.tensor_data_offset(info);

        let mut file = File::open(&mmproj_gguf()).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        let mut raw_bytes = vec![0u8; n * 4];
        file.read_exact(&mut raw_bytes).unwrap();
        let expected: Vec<f32> = raw_bytes.chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        let mut actual = vec![0f32; n];
        vit.patch_embd_bias.copy_to_host(&mut actual).expect("copy_to_host");
        assert_eq!(actual, expected, "v.patch_embd.bias GPU round-trip must match GGUF raw bytes exactly");
    }

    /// Regression lock (config-driven == today's hardcoded behavior):
    /// `VitConfig::from_gguf` parsed against the real mmproj fixture must
    /// equal the values that used to be hardcoded `const`s in this file/
    /// `vit_forward.rs` for the one supported checkpoint. No GPU needed —
    /// only opens the GGUF and reads metadata/tensor-info.
    #[test]
    fn vit_config_from_gguf_matches_hardcoded_checkpoint_values() {
        if let Some(reason) = maybe_skip() {
            eprintln!("SKIP: {reason}");
            return;
        }

        let gguf = GgufFile::open(&mmproj_gguf()).expect("open mmproj gguf");
        let config = VitConfig::from_gguf(&gguf).expect("VitConfig::from_gguf");

        assert_eq!(config.n_layers, 27);
        assert_eq!(config.hidden_size, 1152);
        assert_eq!(config.intermediate_size, 4304);
        assert_eq!(config.n_heads, 16);
        assert_eq!(config.head_dim, 72);
        assert_eq!(config.out_hidden_size, 2048);
        assert_eq!(config.patch_size, 16);
        assert_eq!(config.spatial_merge_size, 2);
    }
}

#[cfg(test)]
mod f16_conversion_tests {
    use super::{f16_bits_to_f32, f32_to_bf16_bits};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn f16_widening_is_exact_for_normals_subnormals_and_specials() {
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xc000), -2.0);
        assert_eq!(f16_bits_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_bits_to_f32(0x0400), 2f32.powi(-14), "smallest normal");
        assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24), "smallest subnormal");
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert!(f16_bits_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_bits_to_f32(0x7e00).is_nan());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bf16_values_survive_an_f16_roundtrip_bit_exactly() {
        // A BF16 checkpoint converted to F16 (decision-model mmproj) and back to BF16 must be lossless for every
        // BF16 value whose magnitude fits the F16 normal range: BF16 has 7 mantissa bits, F16 has 10.
        let mut checked = 0u32;
        for bf in 0u32..=0xffff {
            let x = f32::from_bits(bf << 16);
            if !x.is_finite() || x == 0.0 || x.abs() < 6.2e-5 || x.abs() > 65000.0 {
                continue;
            }
            // BF16 -> F16 (via f32, rounding to nearest even) -> f32 -> BF16.
            let h = f32_to_f16_bits_ref(x);
            let back = f32_to_bf16_bits(f16_bits_to_f32(h));
            assert_eq!(back as u32, bf, "bf16 {bf:#06x} ({x}) changed through f16");
            checked += 1;
        }
        assert!(checked > 7_000, "only {checked} values exercised");
    }

    /// Reference f32 -> f16 for normals (test-only; the loader never converts in this direction).
    fn f32_to_f16_bits_ref(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let man = b & 0x007f_ffff;
        assert!((1..31).contains(&exp), "outside the f16 normal range");
        let mut h = ((exp as u32) << 10) | (man >> 13);
        // Round to nearest even on the 13 dropped bits.
        let rest = man & 0x1fff;
        if rest > 0x1000 || (rest == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        sign | h as u16
    }
}
