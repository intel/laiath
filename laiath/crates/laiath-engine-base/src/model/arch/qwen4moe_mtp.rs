// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen4-35B-A3B (`ModelArch::Qwen4Moe`) embedded NextN/MTP head: the weights of block `mtp_block_idx`
//! (block 40 of the served GGUF). Qwen4Moe-owned (`Qwen4MoeGlobals.mtp`); the shared `mtp_weights` slots
//! (`MtpHeadWeightsSoa`, qwen35 only) stay empty (plan C-SEP).
//!
//! Block 40 is a full FA + indexer + MoE (+ shared expert) layer with hc tensors, loaded by the S1
//! per-layer loader with the layer type passed explicitly (`config.layer_types` has 40 entries). The
//! `nextn.*` roles are read here: `eh_proj` (Q5_K, raw + K-quant SOA view), `enorm` / `hnorm` /
//! `hc_head_norm` (F32) and `hc_head_{down,up}` (Q5_K in the file, BF16 on the device).

#![cfg(feature = "sycl")]

use std::fs::File;

use laiath_kernels::gpu::{DeviceArena, DeviceView, GpuDevice};

use crate::model::config::ModelConfig;
use crate::model::gguf::GgufFile;
use crate::model::weight_util::tensor_byte_size;
use crate::model::weights::{
    convert_layer_soa, drop_layer_source_arenas, load_layer_impl_qwen, load_tensor_into_arena, soa_convert_kquant, KQuantSoa,
    LayerLoader, LayerType, LayerWeights,
};
use crate::model::arch::qwen4moe::HcWeight;
use crate::model::weights_qwen4moe::{hc_rows_to_bf16, mtp_hc_q8_on, q5_k_rows_to_q8_0, upload_aligned};

/// Embedded MTP head of block `blk`. Field order matters: views first, owning arenas last.
pub struct Qwen4MoeMtpHead {
    pub blk: usize,
    /// `nextn.eh_proj` [4096 in, 2048 out]: raw file bytes (Q5_K) and the K-quant SOA view of the same weights.
    pub eh_proj: DeviceView<u8>,
    pub eh_proj_dtype: u32,
    pub eh_proj_kq_soa: Option<KQuantSoa>,
    pub enorm: DeviceView<f32>,         // [2048]
    pub hnorm: DeviceView<f32>,         // [8192]
    pub hc_head_norm: DeviceView<f32>,  // [8192]
    /// [256 rows, 8192 in], `hc_head_up` [8192 rows, 256 in]: Q8_0 SOA requantized from the file's Q5_K
    /// (`LAIATH_Q4M_MTP_HC_Q8`, default) or widened BF16.
    pub hc_head_down: HcWeight,
    pub hc_head_up: HcWeight,
    /// Block `blk` FA + indexer + MoE + shexp with `layer.qwen4moe = Some(..)` hc tensors.
    pub layer: LayerWeights,
    /// K-M11: first id of the trailing block of non-normal tokens (`tokenizer.ggml.token_type` != 1: control,
    /// unused) that runs to the end of the vocabulary; the vocabulary size when the GGUF has no token types. The
    /// draft head keeps these rows in its vocabulary subset (qwen4moe_draft_head.rs).
    pub special_tail_lo: usize,
    _eh_soa_arena: Option<DeviceArena>,
    _arena: DeviceArena,
}

fn align16(n: usize) -> usize {
    (n + 15) & !15
}

/// First id of the trailing run of `tokenizer.ggml.token_type` != 1 (normal) entries; the token count when there is
/// no such run, and `usize::MAX` when the GGUF has no token types (the caller clamps to the vocabulary).
fn special_tail_lo(gguf: &GgufFile) -> usize {
    match gguf.get_u64_array("tokenizer.ggml.token_type") {
        Ok(tt) => tt.iter().rposition(|&t| t == 1).map_or(0, |i| i + 1),
        Err(_) => usize::MAX,
    }
}

impl Qwen4MoeMtpHead {
    /// Load block `blk`. A missing tensor is an `Err` naming it.
    pub fn load(
        gguf: &GgufFile, gpu: &GpuDevice, file: &mut File, blk: usize,
        n_experts: usize, intermediate: usize, hidden: usize,
    ) -> Result<Self, anyhow::Error> {
        use anyhow::Context;
        let p = format!("blk.{blk}.nextn");
        let name = |r: &str| format!("{p}.{r}.weight");
        let info = |n: &str| gguf.tensor_info(n).with_context(|| format!("tensor not found: {n}"));
        let (n_eh, n_en, n_hn) = (name("eh_proj"), name("enorm"), name("hnorm"));
        let (n_hd, n_hu, n_hnorm) = (name("hc_head_down"), name("hc_head_up"), name("hc_head_norm"));
        let eh_info = info(&n_eh)?;
        let eh_dtype = eh_info.dtype;
        let mut size = 4096 + align16(tensor_byte_size(eh_info)) + 64;
        for n in [&n_en, &n_hn, &n_hnorm] {
            size += align16(4 * info(n)?.n_elements as usize) + 64;
        }
        let head_q8 = mtp_hc_q8_on();
        for n in [&n_hd, &n_hu] {
            let el = info(n)?.n_elements as usize;
            // Q8_0 SOA: fp16 scales (el / 16 B) + int8 values (el B), each 64 B aligned; BF16: 2 B per element.
            size += if head_q8 { (el / 16 + 64) + (el + 64) + 128 } else { align16(2 * el) + 64 };
        }
        // DA-23: head arena plus the eh_proj SOA copy (same byte count as the raw tensor, `eh_proj.len()`); the
        // block-40 layer's own arenas (`load_layer_impl_qwen`, `convert_layer_soa`) are excluded: no size accessor.
        // The layer's raw source arenas are dropped after the SOA conversion (`[q4m_mtp] alloc layer freed_source`).
        let soa_bytes = if matches!(eh_dtype, 12 | 13 | 14) { align16(tensor_byte_size(eh_info)) } else { 0 };
        eprintln!("[q4m_mtp] alloc head bytes={}", size + soa_bytes);
        let mut arena = DeviceArena::new(gpu, size)?;

        let ld = LayerLoader::new(blk, gguf, None);
        let eh_proj = load_tensor_into_arena(&n_eh, gguf, file, &mut arena, None)?;
        let enorm = ld.load_f32(file, &mut arena, "nextn.enorm.weight")?;
        let hnorm = ld.load_f32(file, &mut arena, "nextn.hnorm.weight")?;
        let hc_head_norm = ld.load_f32(file, &mut arena, "nextn.hc_head_norm.weight")?;
        let mut hc = |n: &str| -> Result<HcWeight, anyhow::Error> {
            let i = info(n)?;
            anyhow::ensure!(i.dtype == 8 || i.dtype == 13, "{n}: dtype {} not Q8_0/Q5_K", i.dtype);
            let mut buf = vec![0u8; tensor_byte_size(i)];
            crate::model::weights::read_tensor_into(gguf, i, file, &mut buf)?;
            let n_in = i.dims[0] as usize;
            if head_q8 {
                let q8 = if i.dtype == 13 { q5_k_rows_to_q8_0(&buf, n_in) } else { buf };
                let (d, q) = crate::model::weights::split_q8_to_soa(&q8);
                Ok(HcWeight::Q8 { d: upload_aligned(&mut arena, &d, 64)?, q: upload_aligned(&mut arena, &q, 64)? })
            } else {
                Ok(HcWeight::Bf16(upload_aligned(&mut arena, &hc_rows_to_bf16(i.dtype, &buf, n_in), 16)?))
            }
        };
        let hc_head_down = hc(&n_hd)?;
        let hc_head_up = hc(&n_hu)?;

        let (eh_proj_kq_soa, eh_soa_arena) = if matches!(eh_dtype, 12 | 13 | 14) {
            let (kq, a) = soa_convert_kquant(&eh_proj, eh_dtype, gpu)?;
            (Some(kq), Some(a))
        } else {
            (None, None)
        };

        // Block 40 is FA (`layer_types[40]` does not exist), passed explicitly.
        let mut layer = load_layer_impl_qwen(blk, LayerType::FullAttention, gguf, gpu, None, Some(file), false)
            .with_context(|| format!("MTP head block {blk} layer"))?;
        convert_layer_soa(&mut layer, gpu, n_experts, intermediate, hidden, None)?;
        // WP-M5: the trunk drops each layer's raw source arenas after its SOA copies exist; the head layer is not in
        // `weights.layers`, so drop them here (the draft reads the SOA views: `mtp_moe_q5k`, `fa_indexer_prefill_with`).
        let freed_source = drop_layer_source_arenas(&mut layer);
        eprintln!("[q4m_mtp] alloc layer freed_source={freed_source}");
        let special_tail_lo = special_tail_lo(gguf);
        eprintln!("[q4m_mtp] special_tail_lo={special_tail_lo}");
        Ok(Self {
            blk, eh_proj, eh_proj_dtype: eh_dtype, eh_proj_kq_soa, enorm, hnorm, hc_head_norm,
            hc_head_down, hc_head_up, layer, special_tail_lo,
            _eh_soa_arena: eh_soa_arena, _arena: arena,
        })
    }

    /// The head of `config.mtp_block_idx`; `None` when the GGUF has no NextN block, `LAIATH_NO_MTP` is set, or
    /// the load fails (logged as `[mtp] head load failed: <e>`; AR serving is unaffected).
    pub fn try_load(gguf: &GgufFile, gpu: &GpuDevice, file: &mut File, config: &ModelConfig) -> Option<Self> {
        let blk = config.mtp_block_idx?;
        if std::env::var_os("LAIATH_NO_MTP").is_some() {
            return None;
        }
        let (n_experts, intermediate) = config.moe.as_ref().map_or((0, 0), |m| (m.n_experts, m.intermediate_size));
        match Self::load(gguf, gpu, file, blk, n_experts, intermediate, config.hidden_size) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("[mtp] head load failed: {e}");
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open() -> (GgufFile, ModelConfig, GpuDevice, File) {
        let p = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must be set");
        let g = GgufFile::open(std::path::Path::new(&p)).expect("open Qwen4-35B-A3B");
        let config = ModelConfig::from_gguf(&g).expect("config");
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let file = File::open(&g.path).expect("open shard 1");
        (g, config, gpu, file)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-head", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4M_GGUF (shard 1 of the real Qwen4-35B-A3B GGUF) and a GPU"]
    fn head_loads_block40() {
        let (g, config, gpu, mut file) = open();
        assert!(std::env::var_os("LAIATH_NO_MTP").is_none(), "run without LAIATH_NO_MTP");
        let h = Qwen4MoeMtpHead::try_load(&g, &gpu, &mut file, &config).expect("head loads");
        assert_eq!(h.blk, 40);
        assert_eq!(config.mtp_block_idx, Some(40));
        assert_eq!(h.eh_proj_dtype, 13);
        assert!(h.eh_proj_kq_soa.is_some());
        assert_eq!(h.enorm.len(), 2048);
        assert_eq!(h.hnorm.len(), 8192);
        assert_eq!(h.hc_head_norm.len(), 8192);
        // Head hc views: Q8_0 SOA (default) or BF16 (LAIATH_Q4M_MTP_HC_Q8=0).
        let q8 = mtp_hc_q8_on();
        assert_eq!(h.hc_head_down.q8().is_some(), q8);
        assert_eq!(h.hc_head_up.q8().is_some(), q8);
        assert!(matches!(h.layer.layer_type, LayerType::FullAttention));
        let q = h.layer.qwen4moe.as_ref().expect("block 40 hc tensors");
        // Block 40 hc is Q5_K in the file: Q8_0 SOA requantized (default) or BF16 (LAIATH_Q4M_MTP_HC_Q8=0).
        let len = |w: &HcWeight| match w {
            HcWeight::Bf16(v) => (false, v.len()),
            HcWeight::Q8 { q, .. } => (true, 2 * q.len()),
        };
        assert_eq!(len(&q.hc_attn_down), (q8, 2 * 8192 * 256));
        assert_eq!(len(&q.hc_attn_inject), (q8, 2 * 8192 * 4));
        assert_eq!(len(&q.hc_attn_up), (q8, 2 * 256 * 8192));
        assert_eq!(len(&q.hc_ffn_down), (q8, 2 * 8192 * 256));
        assert!(q.indexer_q_proj.is_some() && q.indexer_k_proj.is_some());
        assert!(q.indexer_q_norm.is_some() && q.indexer_k_norm.is_some());
        assert!(h.layer.fa.is_some(), "FA roles loaded");
        assert!(h.layer.moe.gate_exps.len() > 0 && h.layer.moe.gate_shexp.len() > 0, "MoE + shexp loaded");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-head", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4M_GGUF and LAIATH_NO_MTP=1 and a GPU"]
    fn head_skipped_no_mtp_env() {
        assert!(std::env::var_os("LAIATH_NO_MTP").is_some(), "run with LAIATH_NO_MTP=1");
        let (g, config, gpu, mut file) = open();
        assert_eq!(config.mtp_block_idx, Some(40), "control: the GGUF has the block, only the env skips it");
        assert!(Qwen4MoeMtpHead::try_load(&g, &gpu, &mut file, &config).is_none());
    }
}
