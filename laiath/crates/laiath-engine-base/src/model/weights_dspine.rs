// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpine draft (Qwen3.6-27B, `general.architecture = "dflash"`, causal) config
//! parse, pinned constants, tensor-set check and device load.
//!
//! The pure parts (`DSpineConfig::from_gguf`, `validate_dspine_tensors`) carry no
//! `sycl` cfg so they run on any box; `DSpineWeights` is `sycl`-gated.
//! Tensor set / dtypes: `.laiath/tasks/11-09-dspine-qwen38-27b/gguf-analysis.md`
//! "Tensor diff" (73 names). Contracts C-CFG / C-PIN: task plan.md.

use std::collections::HashSet;

use anyhow::{anyhow, bail, Result};

use super::gguf::{GgufFile, GgufValue};

#[cfg(feature = "sycl")]
use std::fs::File;
#[cfg(feature = "sycl")]
use super::weight_util::tensor_byte_size;
#[cfg(feature = "sycl")]
use super::weights_dflash::{
    load_bf16_as_f32_gguf, load_q4k_soa_resident_gguf, load_q6k_soa_resident_gguf,
    read_gguf_tensor_bytes, DFlashProjWeight,
};
#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const DT_F32: u32 = 0;
const DT_Q4K: u32 = 12;
const DT_Q6K: u32 = 14;
const DT_BF16: u32 = 30;

/// Settings that no GGUF key carries (official `config.json` + SGLang `prepare()`), C-PIN.
/// `draft_block_causal_version` is deliberately not pinned (value not read, S2 item).
#[derive(Debug, Clone, PartialEq)]
pub struct DSpinePinned {
    pub kappa: f32,
    pub bridge_eps: f32,
    pub first_exact: usize,
    pub mode: &'static str,
    pub feature_layers: [usize; 5],
    pub last_write_refine_version: u32,
    pub independent_write_version: u32,
    pub terminal_disabled_version: u32,
    pub terminal_out: &'static str,
}

impl DSpinePinned {
    pub fn official() -> Self {
        Self {
            kappa: 10.0,
            bridge_eps: 1e-6,
            first_exact: 4,
            mode: "serial_table",
            feature_layers: [1, 2, 3, 4, 5],
            last_write_refine_version: 1,
            independent_write_version: 1,
            terminal_disabled_version: 1,
            terminal_out: "zero",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DSpineConfig {
    pub block_size: usize,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    pub head_topk: usize,
    pub code_size: usize,
    pub bridge_rank: usize,
    pub pinned: DSpinePinned,
}

fn req_u32(gguf: &GgufFile, key: &str) -> Result<usize> {
    gguf.get_u32(key).map(|v| v as usize).map_err(|e| anyhow!("gguf: {e}"))
}

fn req_f32(gguf: &GgufFile, key: &str) -> Result<f32> {
    gguf.get_f32(key).map_err(|e| anyhow!("gguf: {e}"))
}

fn expect_eq(key: &str, got: usize, want: usize) -> Result<()> {
    if got != want {
        bail!("DSpine draft: {key}={got}, expected {want}");
    }
    Ok(())
}

impl DSpineConfig {
    // Reuse-before-new: `DFlashConfig::from_gguf_dflash2` (weights_dflash.rs) is not
    // extended because it hard-requires `dflash.attention.causal=false` and reads the
    // DFlash2 selector/conv keys (`selector_rank`, `conv_*`), both of which a DSpine
    // file must NOT carry; only its `-1` target-layer rule is reused (same GGUF +1
    // convention).
    pub fn from_gguf(gguf: &GgufFile, target_vocab: usize) -> Result<Self> {
        let arch = gguf.get_str("general.architecture").map_err(|e| anyhow!("gguf: {e}"))?;
        if arch != "dflash" {
            bail!("DSpine draft: general.architecture={arch:?}, expected \"dflash\"");
        }

        let causal = gguf.metadata.get("dflash.attention.causal").and_then(|v| match v {
            GgufValue::Bool(b) => Some(*b),
            GgufValue::U8(b) => Some(*b != 0),
            GgufValue::I8(b) => Some(*b != 0),
            _ => None,
        });
        match causal {
            Some(true) => {}
            Some(false) => bail!(
                "DSpine draft: dflash.attention.causal=false (this is a DFlash2 draft; use --dflash2-draft)"
            ),
            None => bail!("DSpine draft: key not found: dflash.attention.causal"),
        }

        let block_size = req_u32(gguf, "dflash.block_size")?;
        expect_eq("dflash.block_size", block_size, 16)?;
        let n_layers = req_u32(gguf, "dflash.block_count")?;
        expect_eq("dflash.block_count", n_layers, 5)?;
        let sliding_window = req_u32(gguf, "dflash.attention.sliding_window")?;
        expect_eq("dflash.attention.sliding_window", sliding_window, 8192)?;

        let pattern = gguf
            .metadata
            .get("dflash.attention.sliding_window_pattern")
            .ok_or_else(|| anyhow!("DSpine draft: key not found: dflash.attention.sliding_window_pattern"))?
            .as_bool_array()
            .ok_or_else(|| anyhow!("DSpine draft: dflash.attention.sliding_window_pattern is not a bool array"))?;
        if pattern.len() != 5 || pattern.iter().any(|b| !*b) {
            bail!(
                "DSpine draft: dflash.attention.sliding_window_pattern={pattern:?}, expected 5 x true"
            );
        }

        for key in [
            "dflash.selector_rank",
            "dflash.conv_kernel_size",
            "dflash.conv_group_size",
        ] {
            if gguf.metadata.contains_key(key) {
                bail!("DSpine draft: key {key} present (DFlash2-only key; a DSpine file carries none)");
            }
        }

        let head_topk = req_u32(gguf, "dflash.selector_top_k")?;
        expect_eq("dflash.selector_top_k", head_topk, 16)?;

        let hidden_size = req_u32(gguf, "dflash.embedding_length")?;
        let n_heads = req_u32(gguf, "dflash.attention.head_count")?;
        let n_kv_heads = req_u32(gguf, "dflash.attention.head_count_kv")?;
        let head_dim = req_u32(gguf, "dflash.attention.key_length")?;
        let intermediate_size = req_u32(gguf, "dflash.feed_forward_length")?;
        let rms_eps = req_f32(gguf, "dflash.attention.layer_norm_rms_epsilon")?;
        let rope_theta = req_f32(gguf, "dflash.rope.freq_base")?;

        let raw = gguf
            .metadata
            .get("dflash.target_layers")
            .and_then(|v| v.as_u32_array())
            .ok_or_else(|| anyhow!("DSpine draft: key not found: dflash.target_layers"))?;
        // Same `-1` correction as weights_dflash.rs:379-386 (raw [2,17,32,47,62]).
        let target_layer_ids: Vec<usize> =
            raw.iter().map(|&v| (v as usize).saturating_sub(1)).collect();
        if target_layer_ids != [1usize, 16, 31, 46, 61] {
            bail!(
                "DSpine draft: dflash.target_layers raw={raw:?} corrected={target_layer_ids:?}, expected corrected [1, 16, 31, 46, 61]"
            );
        }

        let mask_token_id = gguf
            .metadata
            .get("tokenizer.ggml.mask_token_id")
            .and_then(|v| v.as_u32())
            .ok_or_else(|| anyhow!("DSpine draft: key not found: tokenizer.ggml.mask_token_id"))?;
        if (mask_token_id as usize) >= target_vocab {
            bail!(
                "DSpine draft: tokenizer.ggml.mask_token_id={mask_token_id} >= target vocab {target_vocab}"
            );
        }

        if let Some(k) = gguf.metadata.keys().find(|k| k.starts_with("dspine.")) {
            bail!("DSpine draft: unexpected metadata key {k} under dspine.");
        }

        // rank / code size come from tensor shapes (no GGUF key carries them).
        let write0 = gguf
            .tensor_info("blk.0.dspine_write.weight")
            .ok_or_else(|| anyhow!("DSpine draft: tensor blk.0.dspine_write.weight not found"))?;
        let bridge_rank = *write0
            .dims
            .first()
            .ok_or_else(|| anyhow!("DSpine draft: tensor blk.0.dspine_write.weight has no dims"))?
            as usize;
        let codebook = gguf
            .tensor_info("dspine_codebook.weight")
            .ok_or_else(|| anyhow!("DSpine draft: tensor dspine_codebook.weight not found"))?;
        let code_size = *codebook
            .dims
            .first()
            .ok_or_else(|| anyhow!("DSpine draft: tensor dspine_codebook.weight has no dims"))?
            as usize;

        Ok(Self {
            block_size,
            n_layers,
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            intermediate_size,
            rms_eps,
            rope_theta,
            sliding_window,
            target_layer_ids,
            mask_token_id,
            head_topk,
            code_size,
            bridge_rank,
            pinned: DSpinePinned::official(),
        })
    }
}

/// Expected tensors: (name, GGUF dims ne0-first, allowed dtypes).
fn expected_tensors(cfg: &DSpineConfig, target_vocab: usize) -> Vec<(String, Vec<u64>, &'static [u32])> {
    const PROJ: &[u32] = &[DT_Q4K, DT_Q6K, DT_BF16];
    const CODEBOOK: &[u32] = &[DT_Q4K, DT_BF16];
    const BRIDGE: &[u32] = &[DT_BF16];
    const NORM: &[u32] = &[DT_F32];
    let h = cfg.hidden_size as u64;
    let q_out = (cfg.n_heads * cfg.head_dim) as u64;
    let kv_out = (cfg.n_kv_heads * cfg.head_dim) as u64;
    let ff = cfg.intermediate_size as u64;
    let hd = cfg.head_dim as u64;
    let code = cfg.code_size as u64;
    let rank = cfg.bridge_rank as u64;
    let fc_in = h * cfg.target_layer_ids.len() as u64;

    let mut v: Vec<(String, Vec<u64>, &'static [u32])> = vec![
        ("fc.weight".into(), vec![fc_in, h], PROJ),
        ("enc.output_norm.weight".into(), vec![h], NORM),
        ("output_norm.weight".into(), vec![h], NORM),
        ("dspine_codebook.weight".into(), vec![code, target_vocab as u64], CODEBOOK),
        ("dspine_gate.weight".into(), vec![code, rank], BRIDGE),
        ("dspine_gate.bias".into(), vec![rank], NORM),
        ("dspine_pred_gate.weight".into(), vec![code, rank], BRIDGE),
        ("dspine_prev.weight".into(), vec![code, rank], BRIDGE),
    ];
    for il in 0..cfg.n_layers {
        let n = |s: &str| format!("blk.{il}.{s}");
        v.push((n("attn_q.weight"), vec![h, q_out], PROJ));
        v.push((n("attn_k.weight"), vec![h, kv_out], PROJ));
        v.push((n("attn_v.weight"), vec![h, kv_out], PROJ));
        v.push((n("attn_output.weight"), vec![q_out, h], PROJ));
        v.push((n("attn_q_norm.weight"), vec![hd], NORM));
        v.push((n("attn_k_norm.weight"), vec![hd], NORM));
        v.push((n("attn_norm.weight"), vec![h], NORM));
        v.push((n("ffn_norm.weight"), vec![h], NORM));
        v.push((n("ffn_gate.weight"), vec![h, ff], PROJ));
        v.push((n("ffn_up.weight"), vec![h, ff], PROJ));
        v.push((n("ffn_down.weight"), vec![ff, h], PROJ));
        v.push((n("dspine_read.weight"), vec![h, code], BRIDGE));
        v.push((n("dspine_write.weight"), vec![rank, h], BRIDGE));
    }
    v
}

fn dtype_label(dtype: u32) -> &'static str {
    match dtype {
        0 => "F32",
        1 => "F16",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        30 => "BF16",
        _ => "unknown",
    }
}

/// Exact-name-set, shape and dtype check of the DSpine draft GGUF (73 tensors). Pure.
/// Returns the parsed config on success.
pub fn validate_dspine_tensors(gguf: &GgufFile, target_vocab: usize) -> Result<DSpineConfig> {
    let cfg = DSpineConfig::from_gguf(gguf, target_vocab)?;
    let expected = expected_tensors(&cfg, target_vocab);
    let names: HashSet<&str> = expected.iter().map(|(n, _, _)| n.as_str()).collect();
    for (name, dims, allowed) in &expected {
        let info = gguf
            .tensor_info(name)
            .ok_or_else(|| anyhow!("DSpine draft: tensor {name} missing"))?;
        if &info.dims != dims {
            bail!("DSpine draft: tensor {name} dims {:?}, expected {dims:?}", info.dims);
        }
        if !allowed.contains(&info.dtype) {
            bail!(
                "DSpine draft: tensor {name} dtype {} ({}), allowed {:?}",
                info.dtype,
                dtype_label(info.dtype),
                allowed.iter().map(|d| dtype_label(*d)).collect::<Vec<_>>()
            );
        }
    }
    for t in &gguf.tensors {
        if !names.contains(t.name.as_str()) {
            bail!("DSpine draft: unexpected tensor {} (not in the 73-name DSpine set)", t.name);
        }
    }
    if gguf.tensors.len() != expected.len() {
        bail!(
            "DSpine draft: {} tensors in file, expected {} (duplicate names)",
            gguf.tensors.len(),
            expected.len()
        );
    }
    Ok(cfg)
}

#[cfg(feature = "sycl")]
pub struct DSpineLayerWeights {
    pub attn_norm: DeviceBuffer<f32>,
    pub ffn_norm: DeviceBuffer<f32>,
    pub q_norm: DeviceBuffer<f32>,
    pub k_norm: DeviceBuffer<f32>,
    pub q_proj: DFlashProjWeight,
    pub k_proj: DFlashProjWeight,
    pub v_proj: DFlashProjWeight,
    pub o_proj: DFlashProjWeight,
    pub gate_proj: DFlashProjWeight,
    pub up_proj: DFlashProjWeight,
    pub down_proj: DFlashProjWeight,
    /// D23: bf16 `[C, H]` row-major, GGUF bytes verbatim.
    pub read: DeviceBuffer<u16>,
    /// D23: bf16 `[H, R]` row-major, GGUF bytes verbatim.
    pub write: DeviceBuffer<u16>,
}

/// D23 codebook device layout (KB-design.md section 1): GGUF bytes verbatim, never SOA-converted.
#[cfg(feature = "sycl")]
pub enum DSpineCodebook {
    /// GGUF Q4_K blocks verbatim (AOS, 144 B per 256 values), row-major by token id.
    Q4kAos(DeviceBuffer<u8>),
    /// GGUF BF16 verbatim, `[V, C]`.
    Bf16(DeviceBuffer<u16>),
}

#[cfg(feature = "sycl")]
impl DSpineCodebook {
    pub fn dtype(&self) -> u32 {
        match self {
            Self::Q4kAos(_) => DT_Q4K,
            Self::Bf16(_) => DT_BF16,
        }
    }
    pub fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Q4kAos(b) => b.as_ptr() as *const u8,
            Self::Bf16(b) => b.as_ptr() as *const u8,
        }
    }
}

#[cfg(feature = "sycl")]
pub struct DSpineWeights {
    pub config: DSpineConfig,
    pub layers: Vec<DSpineLayerWeights>,
    pub fc: DFlashProjWeight,
    pub enc_output_norm: DeviceBuffer<f32>,
    pub output_norm: DeviceBuffer<f32>,
    pub codebook: DSpineCodebook,
    /// D23: bf16 `[3R, C]`: rows `[0,R)` gate, `[R,2R)` pred_gate, `[2R,3R)` prev.
    pub packed_w: DeviceBuffer<u16>,
    pub gate_b: DeviceBuffer<f32>,
    device_bytes: usize,
}

#[cfg(feature = "sycl")]
struct Loader<'a> {
    gguf: &'a GgufFile,
    file: File,
    gpu: &'a GpuDevice,
    bytes: usize,
}

#[cfg(feature = "sycl")]
impl Loader<'_> {
    /// Q4_K / Q6_K projection, SOA-resident. GGUF dims [ne0, ne1] = [ncols, nrows].
    fn proj(&mut self, name: &str) -> Result<DFlashProjWeight> {
        let info = self
            .gguf
            .tensor_info(name)
            .ok_or_else(|| anyhow!("DSpine draft: tensor {name} missing"))?;
        let (ncols, nrows) = (info.dims[0] as usize, info.dims[1] as usize);
        let dtype = info.dtype;
        let sz = tensor_byte_size(info) + 256;
        // `bf16_verbatim` counts its own exact bytes; Q4_K/Q6_K add file bytes + arena slack.
        let (w, sz) = match dtype {
            DT_Q4K => (load_q4k_soa_resident_gguf(self.gguf, &mut self.file, name, nrows, ncols, self.gpu)?, sz),
            DT_Q6K => (load_q6k_soa_resident_gguf(self.gguf, &mut self.file, name, nrows, ncols, self.gpu)?, sz),
            DT_BF16 => (DFlashProjWeight::Bf16(self.bf16_verbatim(&[name])?), 0),
            other => bail!("DSpine draft: tensor {name} dtype {other} is not Q4_K/Q6_K/BF16"),
        };
        self.bytes += sz;
        Ok(w)
    }

    /// BF16 tensors uploaded verbatim (no widening), concatenated in order; counts exactly
    /// `len * 2` bytes into `device_bytes`.
    fn bf16_verbatim(&mut self, names: &[&str]) -> Result<DeviceBuffer<u16>> {
        let mut host: Vec<u16> = Vec::new();
        for name in names {
            let (bytes, dtype, _) = read_gguf_tensor_bytes(self.gguf, &mut self.file, name)?;
            if dtype != DT_BF16 {
                bail!("DSpine draft: tensor {name} dtype {dtype}, expected BF16 (30)");
            }
            host.extend(bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
        }
        let buf = self
            .gpu
            .alloc::<u16>(host.len())
            .map_err(|e| anyhow!("DSpine draft: gpu alloc {names:?} ({} u16): {e:?}", host.len()))?;
        buf.copy_from_host(&host).map_err(|e| anyhow!("DSpine draft: h2d {names:?}: {e:?}"))?;
        self.bytes += host.len() * 2;
        Ok(buf)
    }

    /// Codebook, GGUF bytes verbatim (Q4_K AOS or BF16); never SOA-converted.
    fn codebook(&mut self, name: &str) -> Result<DSpineCodebook> {
        let dtype = self
            .gguf
            .tensor_info(name)
            .ok_or_else(|| anyhow!("DSpine draft: tensor {name} missing"))?
            .dtype;
        match dtype {
            DT_BF16 => Ok(DSpineCodebook::Bf16(self.bf16_verbatim(&[name])?)),
            DT_Q4K => {
                let (bytes, _, _) = read_gguf_tensor_bytes(self.gguf, &mut self.file, name)?;
                let buf = self
                    .gpu
                    .alloc::<u8>(bytes.len())
                    .map_err(|e| anyhow!("DSpine draft: gpu alloc {name} ({} B): {e:?}", bytes.len()))?;
                buf.copy_from_host(&bytes).map_err(|e| anyhow!("DSpine draft: h2d {name}: {e:?}"))?;
                self.bytes += bytes.len();
                Ok(DSpineCodebook::Q4kAos(buf))
            }
            other => bail!("DSpine draft: tensor {name} dtype {other} is not Q4_K/BF16"),
        }
    }

    /// BF16 / F32 tensor uploaded as F32.
    fn f32buf(&mut self, name: &str) -> Result<DeviceBuffer<f32>> {
        let buf = load_bf16_as_f32_gguf(self.gguf, &mut self.file, name, self.gpu)?;
        self.bytes += buf.len() * 4;
        Ok(buf)
    }
}

#[cfg(feature = "sycl")]
impl DSpineWeights {
    pub fn load(path: &std::path::Path, target_vocab: usize, gpu: &GpuDevice) -> Result<Self> {
        let gguf = GgufFile::open(path).map_err(|e| anyhow!("DSpine draft: open {}: {e}", path.display()))?;
        let config = validate_dspine_tensors(&gguf, target_vocab)?;
        let file = File::open(path).map_err(|e| anyhow!("DSpine draft: open {}: {e}", path.display()))?;
        let mut l = Loader { gguf: &gguf, file, gpu, bytes: 0 };

        let fc = l.proj("fc.weight")?;
        let enc_output_norm = l.f32buf("enc.output_norm.weight")?;
        let output_norm = l.f32buf("output_norm.weight")?;
        let codebook = l.codebook("dspine_codebook.weight")?;
        let packed_w = l.bf16_verbatim(&["dspine_gate.weight", "dspine_pred_gate.weight", "dspine_prev.weight"])?;
        let gate_b = l.f32buf("dspine_gate.bias")?;

        let mut layers = Vec::with_capacity(config.n_layers);
        for il in 0..config.n_layers {
            let n = |s: &str| format!("blk.{il}.{s}");
            layers.push(DSpineLayerWeights {
                attn_norm: l.f32buf(&n("attn_norm.weight"))?,
                ffn_norm: l.f32buf(&n("ffn_norm.weight"))?,
                q_norm: l.f32buf(&n("attn_q_norm.weight"))?,
                k_norm: l.f32buf(&n("attn_k_norm.weight"))?,
                q_proj: l.proj(&n("attn_q.weight"))?,
                k_proj: l.proj(&n("attn_k.weight"))?,
                v_proj: l.proj(&n("attn_v.weight"))?,
                o_proj: l.proj(&n("attn_output.weight"))?,
                gate_proj: l.proj(&n("ffn_gate.weight"))?,
                up_proj: l.proj(&n("ffn_up.weight"))?,
                down_proj: l.proj(&n("ffn_down.weight"))?,
                read: l.bf16_verbatim(&[&n("dspine_read.weight")])?,
                write: l.bf16_verbatim(&[&n("dspine_write.weight")])?,
            });
        }
        let device_bytes = l.bytes;
        Ok(Self {
            config,
            layers,
            fc,
            enc_output_norm,
            output_norm,
            codebook,
            packed_w,
            gate_b,
            device_bytes,
        })
    }

    /// Bytes uploaded to the device by `load` (Q4_K/Q6_K projections: file bytes + 256 arena
    /// slack; D23 bridge/codebook/BF16 projection tensors: exact `len * size_of`; norms and
    /// `gate_b`: n_elements * 4, stored as F32).
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Write;
    use std::path::PathBuf;

    use crate::model::gguf::TensorInfo;

    const VOCAB: usize = 248320;

    fn meta() -> HashMap<String, GgufValue> {
        let mut m = HashMap::new();
        let u = |v: u32| GgufValue::U32(v);
        m.insert("general.architecture".to_string(), GgufValue::String("dflash".into()));
        m.insert("dflash.block_size".to_string(), u(16));
        m.insert("dflash.block_count".to_string(), u(5));
        m.insert("dflash.embedding_length".to_string(), u(5120));
        m.insert("dflash.feed_forward_length".to_string(), u(17408));
        m.insert("dflash.attention.head_count".to_string(), u(32));
        m.insert("dflash.attention.head_count_kv".to_string(), u(8));
        m.insert("dflash.attention.key_length".to_string(), u(128));
        m.insert("dflash.attention.layer_norm_rms_epsilon".to_string(), GgufValue::F32(1e-6));
        m.insert("dflash.rope.freq_base".to_string(), GgufValue::F32(1e7));
        m.insert("dflash.context_length".to_string(), u(262144));
        m.insert(
            "dflash.target_layers".to_string(),
            GgufValue::Array([2, 17, 32, 47, 62].iter().map(|&v| u(v)).collect()),
        );
        m.insert("tokenizer.ggml.mask_token_id".to_string(), u(248070));
        m.insert("dflash.selector_top_k".to_string(), u(16));
        m.insert("dflash.attention.sliding_window".to_string(), u(8192));
        m.insert(
            "dflash.attention.sliding_window_pattern".to_string(),
            GgufValue::Array(vec![GgufValue::Bool(true); 5]),
        );
        m.insert("dflash.attention.causal".to_string(), GgufValue::Bool(true));
        m
    }

    /// (name, dims, dtype) of the Q4_K_M DSpine draft, written out independently of
    /// `expected_tensors` (GA Tensor diff table).
    fn tensor_rows() -> Vec<(String, Vec<u64>, u32)> {
        let mut v: Vec<(String, Vec<u64>, u32)> = vec![
            ("fc.weight".into(), vec![25600, 5120], 12),
            ("enc.output_norm.weight".into(), vec![5120], 0),
            ("output_norm.weight".into(), vec![5120], 0),
            ("dspine_codebook.weight".into(), vec![1024, 248320], 12),
            ("dspine_gate.weight".into(), vec![1024, 512], 30),
            ("dspine_gate.bias".into(), vec![512], 0),
            ("dspine_pred_gate.weight".into(), vec![1024, 512], 30),
            ("dspine_prev.weight".into(), vec![1024, 512], 30),
        ];
        for il in 0..5 {
            let q6 = il == 2 || il == 4;
            let n = |s: &str| format!("blk.{il}.{s}");
            v.push((n("attn_q.weight"), vec![5120, 4096], 12));
            v.push((n("attn_k.weight"), vec![5120, 1024], 12));
            v.push((n("attn_v.weight"), vec![5120, 1024], if q6 { 14 } else { 12 }));
            v.push((n("attn_output.weight"), vec![4096, 5120], 12));
            v.push((n("attn_q_norm.weight"), vec![128], 0));
            v.push((n("attn_k_norm.weight"), vec![128], 0));
            v.push((n("attn_norm.weight"), vec![5120], 0));
            v.push((n("ffn_norm.weight"), vec![5120], 0));
            v.push((n("ffn_gate.weight"), vec![5120, 17408], 12));
            v.push((n("ffn_up.weight"), vec![5120, 17408], 12));
            v.push((n("ffn_down.weight"), vec![17408, 5120], if q6 { 14 } else { 12 }));
            v.push((n("dspine_read.weight"), vec![5120, 1024], 30));
            v.push((n("dspine_write.weight"), vec![512, 5120], 30));
        }
        v
    }

    fn fake_gguf(metadata: HashMap<String, GgufValue>, rows: &[(String, Vec<u64>, u32)]) -> GgufFile {
        let tensors: Vec<TensorInfo> = rows
            .iter()
            .map(|(name, dims, dtype)| TensorInfo {
                name: name.clone(),
                n_dims: dims.len() as u32,
                dims: dims.clone(),
                dtype: *dtype,
                offset: 0,
                n_elements: dims.iter().product(),
                shard: 0,
            })
            .collect();
        let tensor_map = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        GgufFile {
            path: PathBuf::new(),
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
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn config_table() {
        let u = |v: u32| GgufValue::U32(v);
        type Mut = Box<dyn Fn(&mut HashMap<String, GgufValue>)>;
        let rows: Vec<(&str, Mut)> = vec![
            ("causal false", Box::new(|m: &mut HashMap<String, GgufValue>| { m.insert("dflash.attention.causal".into(), GgufValue::Bool(false)); })),
            ("causal absent", Box::new(|m: &mut HashMap<String, GgufValue>| { m.remove("dflash.attention.causal"); })),
            ("arch dspark", Box::new(|m: &mut HashMap<String, GgufValue>| { m.insert("general.architecture".into(), GgufValue::String("dspark".into())); })),
            ("block 8", Box::new(move |m: &mut HashMap<String, GgufValue>| { m.insert("dflash.block_size".into(), u(8)); })),
            ("block_count 4", Box::new(move |m: &mut HashMap<String, GgufValue>| { m.insert("dflash.block_count".into(), u(4)); })),
            ("window 2048", Box::new(move |m: &mut HashMap<String, GgufValue>| { m.insert("dflash.attention.sliding_window".into(), u(2048)); })),
            ("pattern length 4", Box::new(|m: &mut HashMap<String, GgufValue>| {
                m.insert("dflash.attention.sliding_window_pattern".into(), GgufValue::Array(vec![GgufValue::Bool(true); 4]));
            })),
            ("pattern has false", Box::new(|m: &mut HashMap<String, GgufValue>| {
                m.insert(
                    "dflash.attention.sliding_window_pattern".into(),
                    GgufValue::Array(vec![
                        GgufValue::Bool(true), GgufValue::Bool(true), GgufValue::Bool(false),
                        GgufValue::Bool(true), GgufValue::Bool(true),
                    ]),
                );
            })),
            ("selector_rank present", Box::new(move |m: &mut HashMap<String, GgufValue>| { m.insert("dflash.selector_rank".into(), u(256)); })),
            ("conv_kernel_size present", Box::new(move |m: &mut HashMap<String, GgufValue>| { m.insert("dflash.conv_kernel_size".into(), u(2)); })),
            ("top_k 8", Box::new(move |m: &mut HashMap<String, GgufValue>| { m.insert("dflash.selector_top_k".into(), u(8)); })),
            ("taps differ", Box::new(move |m: &mut HashMap<String, GgufValue>| {
                m.insert(
                    "dflash.target_layers".into(),
                    GgufValue::Array([6, 20, 34, 48, 62].iter().map(|&v| u(v)).collect()),
                );
            })),
            ("mask >= vocab", Box::new(move |m: &mut HashMap<String, GgufValue>| { m.insert("tokenizer.ggml.mask_token_id".into(), u(VOCAB as u32)); })),
            ("dspine.kappa key", Box::new(|m: &mut HashMap<String, GgufValue>| { m.insert("dspine.kappa".into(), GgufValue::F32(10.0)); })),
        ];
        let tensors = tensor_rows();
        // Control: the unmutated metadata is accepted.
        DSpineConfig::from_gguf(&fake_gguf(meta(), &tensors), VOCAB).expect("DSpine metadata accepted");
        let mut unexpected = 0;
        for (label, f) in &rows {
            let mut m = meta();
            f(&mut m);
            if DSpineConfig::from_gguf(&fake_gguf(m, &tensors), VOCAB).is_ok() {
                unexpected += 1;
                writeln!(std::io::stderr(), "DSPINE_CFG row {label:?} was accepted").ok();
            }
        }
        writeln!(std::io::stderr(), "DSPINE_CFG rows={} unexpected={}", rows.len(), unexpected).ok();
        assert_eq!(unexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tensor_table() {
        let full = tensor_rows();
        assert_eq!(full.len(), 73);
        let ok = validate_dspine_tensors(&fake_gguf(meta(), &full), VOCAB);
        assert!(ok.is_ok(), "full set must be accepted: {:?}", ok.err());

        type Mut = Box<dyn Fn(&mut Vec<(String, Vec<u64>, u32)>)>;
        let set_dtype = |name: &'static str, dt: u32| -> Mut {
            Box::new(move |t: &mut Vec<(String, Vec<u64>, u32)>| { t.iter_mut().find(|r| r.0 == name).unwrap().2 = dt; })
        };
        let rows: Vec<(&str, Mut)> = vec![
            ("missing blk.4.dspine_write", Box::new(|t: &mut Vec<(String, Vec<u64>, u32)>| t.retain(|r| r.0 != "blk.4.dspine_write.weight"))),
            ("extra dspine_out", Box::new(|t: &mut Vec<(String, Vec<u64>, u32)>| t.push(("dspine_out.weight".into(), vec![1024, 512], 30)))),
            ("codebook width != vocab", Box::new(|t: &mut Vec<(String, Vec<u64>, u32)>| {
                t.iter_mut().find(|r| r.0 == "dspine_codebook.weight").unwrap().1 = vec![1024, 248319];
            })),
            ("F16 attn_q", set_dtype("blk.0.attn_q.weight", 1)),
            ("F32 codebook", set_dtype("dspine_codebook.weight", 0)),
            ("F32 bridge read", set_dtype("blk.1.dspine_read.weight", 0)),
            ("BF16 norm", set_dtype("output_norm.weight", 30)),
        ];
        let mut unexpected = 0;
        for (label, f) in &rows {
            let mut t = tensor_rows();
            f(&mut t);
            if validate_dspine_tensors(&fake_gguf(meta(), &t), VOCAB).is_ok() {
                unexpected += 1;
                writeln!(std::io::stderr(), "DSPINE_TENSORS row {label:?} was accepted").ok();
            }
        }
        writeln!(std::io::stderr(), "DSPINE_TENSORS rows={} unexpected={}", rows.len(), unexpected).ok();
        assert_eq!(unexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn proj_dtype_table() {
        let proj = "blk.0.attn_q.weight";
        let mut unexpected = 0;
        // (dtype, accepted)
        let rows: [(u32, bool); 5] = [(30, true), (12, true), (14, true), (1, false), (8, false)];
        for (dt, accept) in rows {
            let mut t = tensor_rows();
            t.iter_mut().find(|r| r.0 == proj).unwrap().2 = dt;
            let r = validate_dspine_tensors(&fake_gguf(meta(), &t), VOCAB);
            if r.is_ok() != accept {
                unexpected += 1;
                writeln!(std::io::stderr(), "DSPINE_PROJ dtype {dt} accept={} want {accept}", r.is_ok()).ok();
            }
            if !accept {
                let msg = format!("{}", r.err().unwrap());
                assert!(msg.contains(proj), "rejection must name the tensor: {msg}");
            }
        }
        // Control: the codebook stays Q4_K/BF16 only (Q6_K rejected).
        let mut t = tensor_rows();
        t.iter_mut().find(|r| r.0 == "dspine_codebook.weight").unwrap().2 = 14;
        if validate_dspine_tensors(&fake_gguf(meta(), &t), VOCAB).is_ok() {
            unexpected += 1;
        }
        writeln!(std::io::stderr(), "DSPINE_PROJ rows={} unexpected={}", rows.len() + 1, unexpected).ok();
        assert_eq!(unexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parsed_fields() {
        let cfg = DSpineConfig::from_gguf(&fake_gguf(meta(), &tensor_rows()), VOCAB).expect("parse");
        assert_eq!(cfg.target_layer_ids, vec![1, 16, 31, 46, 61]);
        assert_eq!(cfg.mask_token_id, 248070);
        assert_eq!(cfg.head_topk, 16);
        assert_eq!(cfg.code_size, 1024);
        assert_eq!(cfg.bridge_rank, 512);
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.n_layers, 5);
        assert_eq!(cfg.sliding_window, 8192);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(cfg.pinned, DSpinePinned::official());
        assert_eq!(cfg.pinned.kappa, 10.0);
        assert_eq!(cfg.pinned.bridge_eps, 1e-6);
        assert_eq!(cfg.pinned.first_exact, 4);
        assert_eq!(cfg.pinned.mode, "serial_table");
        assert_eq!(cfg.pinned.feature_layers, [1, 2, 3, 4, 5]);
        assert_eq!(
            (
                cfg.pinned.last_write_refine_version,
                cfg.pinned.independent_write_version,
                cfg.pinned.terminal_disabled_version
            ),
            (1, 1, 1)
        );
        assert_eq!(cfg.pinned.terminal_out, "zero");
        writeln!(std::io::stderr(), "DSPINE_FIELDS ok=1").ok();
    }
}
