// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp (`ModelArch::Qwen4Exp`) MTP head: the separately packed head GGUF (arch `qwen4exp-mtp`, HF-style
//! `mtp.*` tensor names) loaded into one `DeviceArena` after `check_head` passed (plan C-HEAD, H1-H4).
//!
//! - The 9 F32 norm roles are stored as raw RMSNorm weights `w`; the loader uploads `w + 1.0` (H2).
//! - The fused q2_0 expert tensors are uploaded once and viewed per expert by stride (H3): gate_up 921600 B per
//!   expert (gate at `+0`, up at `+460800`), down 460800 B per expert.
//! - The head's own `token_embd` / `output` / special-token table are never read (the trunk's are used).
//! - Every failure is returned (no silent fallback): the caller turns it into a startup error.

#![cfg(feature = "sycl")]

use std::fs::File;
use std::path::Path;

use laiath_kernels::gpu::{DeviceArena, DeviceView, GpuDevice};

use crate::model::config::ModelConfig;
use crate::model::gguf::GgufFile;
use crate::model::mtp_qwen4exp_check::{check_head, HeadDims, Role, Q4E_MTP_ARCH, Q4E_MTP_ROLES, Q4E_NORM_PLUS_ONE};
use crate::model::weight_util::tensor_byte_size;
use crate::model::weights::{load_tensor_into_arena, read_tensor_into};

/// Bytes of one fused (gate, up) expert pair and of one down expert (Q2_0, 2560 x 640).
pub const Q4E_EXPERT_GU_STRIDE: usize = 921_600;
pub const Q4E_EXPERT_UP_OFFSET: usize = 460_800;
pub const Q4E_EXPERT_DOWN_STRIDE: usize = 460_800;

/// One hyper-connection set of the head. `inject` is `None` for the final mixer.
pub struct Q4eHcW {
    pub norm: DeviceView<f32>, // [10240], +1 applied
    pub down: DeviceView<u8>,  // BF16 [10240 in, 320 out]
    pub up: DeviceView<u8>,    // BF16 [320 in, 10240 out]
    pub inject: Option<DeviceView<u8>>, // BF16 [10240 in, 4 out]
}

/// Head full-attention weights (BF16 projections, F32 +1 norms).
pub struct Q4eHeadFa {
    pub q: DeviceView<u8>,
    pub k: DeviceView<u8>,
    pub v: DeviceView<u8>,
    pub o: DeviceView<u8>,
    pub q_norm: DeviceView<f32>, // [256]
    pub k_norm: DeviceView<f32>, // [256]
}

/// Embedded-by-file MTP head of the qwen4exp trunk. Field order matters: views first, the owning arena last.
pub struct Qwen4ExpMtpHead {
    pub fc_e: DeviceView<u8>, // BF16 [2560, 2560]
    pub fc_h: DeviceView<u8>, // BF16 [2560, 2560]
    pub pre_norm_e: DeviceView<f32>, // [2560]
    pub pre_norm_h: DeviceView<f32>, // [10240]
    pub mix_hc: Q4eHcW,
    pub attn_hc: Q4eHcW,
    pub ffn_hc: Q4eHcW,
    pub fa: Q4eHeadFa,
    /// Row views of `index_qk_proj`: q rows [0, 512), k rows [512, 640).
    pub idx_q: DeviceView<u8>,
    pub idx_k: DeviceView<u8>,
    pub idx_q_norm: DeviceView<f32>, // [128]
    pub idx_k_norm: DeviceView<f32>, // [128]
    pub router: DeviceView<u8>,      // BF16 [2560, 512]
    pub shexp_gate: DeviceView<u8>,  // BF16
    pub shexp_up: DeviceView<u8>,    // BF16
    pub shexp_down: DeviceView<u8>,  // BF16
    pub shexp_g: DeviceView<u8>,     // BF16 [2560, 1]
    pub experts_gate_up: DeviceView<u8>, // Q2_0, 512 x 921600 B
    pub experts_down: DeviceView<u8>,    // Q2_0, 512 x 460800 B
    pub n_experts: usize,
    pub resident_bytes: u64,
    _arena: DeviceArena,
}

impl Qwen4ExpMtpHead {
    /// Device pointer of expert `e`'s gate half (row-major [640, 2560] Q2_0).
    pub fn expert_gate(&self, e: usize) -> *const u8 {
        debug_assert!(e < self.n_experts);
        unsafe { self.experts_gate_up.as_ptr().add(e * Q4E_EXPERT_GU_STRIDE) }
    }

    /// Device pointer of expert `e`'s up half.
    pub fn expert_up(&self, e: usize) -> *const u8 {
        debug_assert!(e < self.n_experts);
        unsafe { self.experts_gate_up.as_ptr().add(e * Q4E_EXPERT_GU_STRIDE + Q4E_EXPERT_UP_OFFSET) }
    }

    /// Device pointer of expert `e`'s down matrix ([2560, 640] Q2_0).
    pub fn expert_down(&self, e: usize) -> *const u8 {
        debug_assert!(e < self.n_experts);
        unsafe { self.experts_down.as_ptr().add(e * Q4E_EXPERT_DOWN_STRIDE) }
    }

    /// Open the head file and validate it against the trunk: `Err` names the cause (always mentions `qwen4exp-mtp`).
    fn open_checked(path: &str, trunk_cfg: &ModelConfig) -> Result<GgufFile, anyhow::Error> {
        let fail = |cause: String| anyhow::anyhow!("qwen4exp-mtp head `{path}`: {cause}");
        let g = GgufFile::open(Path::new(path)).map_err(|e| fail(format!("open failed: {e}")))?;
        let arch = g.get_str("general.architecture").unwrap_or("").to_string();
        let dims = HeadDims::from_trunk(trunk_cfg).map_err(&fail)?;
        let file: Vec<(String, Vec<u64>, u32)> =
            g.tensors.iter().map(|t| (t.name.clone(), t.dims.clone(), t.dtype)).collect();
        check_head(&dims, &arch, &file).map_err(&fail)?;
        Ok(g)
    }

    /// Bytes of every mapped head tensor (the sum `weights_fit` counts before the trunk load). Opens the header,
    /// runs `check_head`: a bad head fails here, before any device work.
    pub fn bytes_for(path: &str, trunk_cfg: &ModelConfig) -> Result<u64, anyhow::Error> {
        let g = Self::open_checked(path, trunk_cfg)?;
        Ok(g.tensors.iter().map(|t| tensor_byte_size(t) as u64).sum())
    }

    pub fn load(path: &str, gpu: &GpuDevice, trunk_cfg: &ModelConfig) -> Result<Self, anyhow::Error> {
        use anyhow::Context;
        let g = Self::open_checked(path, trunk_cfg)?;
        let dims = HeadDims::from_trunk(trunk_cfg).map_err(|e| anyhow::anyhow!("qwen4exp-mtp head: {e}"))?;
        let mut file = File::open(&g.path).with_context(|| format!("qwen4exp-mtp head: open {path}"))?;
        let resident_bytes: u64 = g.tensors.iter().map(|t| tensor_byte_size(t) as u64).sum();

        let name = |r: Role| -> &'static str {
            Q4E_MTP_ROLES.iter().find(|x| x.0 == r).map(|x| x.1).expect("role in Q4E_MTP_ROLES")
        };
        // One arena: every tensor 64-B padded both sides; 4 KiB slack.
        let size: usize = g.tensors.iter().map(|t| tensor_byte_size(t) + 128).sum::<usize>() + 4096;
        let mut arena = DeviceArena::new(gpu, size)?;

        let norm_plus_one = |arena: &mut DeviceArena, file: &mut File, r: Role| -> Result<DeviceView<f32>, anyhow::Error> {
            debug_assert!(Q4E_NORM_PLUS_ONE.contains(&r));
            let n = name(r);
            let info = g.tensor_info(n).with_context(|| format!("tensor not found: {n}"))?;
            let mut buf = vec![0u8; tensor_byte_size(info)];
            read_tensor_into(&g, info, file, &mut buf).with_context(|| format!("read {n}"))?;
            let v: Vec<f32> = buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) + 1.0)
                .collect();
            pad_to(arena, 64)?;
            let view = arena.alloc::<f32>(v.len())?;
            view.copy_from_host(&v)?;
            Ok(view)
        };
        let raw = |arena: &mut DeviceArena, file: &mut File, r: Role| -> Result<DeviceView<u8>, anyhow::Error> {
            pad_to(arena, 64)?;
            load_tensor_into_arena(name(r), &g, file, arena, None)
        };

        let fc_e = raw(&mut arena, &mut file, Role::FcEmbedding)?;
        let fc_h = raw(&mut arena, &mut file, Role::FcHidden)?;
        let pre_norm_e = norm_plus_one(&mut arena, &mut file, Role::PreFcNormEmbedding)?;
        let pre_norm_h = norm_plus_one(&mut arena, &mut file, Role::PreFcNormHidden)?;
        let mix_hc = Q4eHcW {
            norm: norm_plus_one(&mut arena, &mut file, Role::MixerHcNorm)?,
            down: raw(&mut arena, &mut file, Role::MixerDown)?,
            up: raw(&mut arena, &mut file, Role::MixerUp)?,
            inject: None,
        };
        let attn_hc = Q4eHcW {
            norm: norm_plus_one(&mut arena, &mut file, Role::AttnHcNorm)?,
            down: raw(&mut arena, &mut file, Role::AttnDown)?,
            up: raw(&mut arena, &mut file, Role::AttnUp)?,
            inject: Some(raw(&mut arena, &mut file, Role::AttnInject)?),
        };
        let ffn_hc = Q4eHcW {
            norm: norm_plus_one(&mut arena, &mut file, Role::MlpHcNorm)?,
            down: raw(&mut arena, &mut file, Role::MlpDown)?,
            up: raw(&mut arena, &mut file, Role::MlpUp)?,
            inject: Some(raw(&mut arena, &mut file, Role::MlpInject)?),
        };
        let fa = Q4eHeadFa {
            q: raw(&mut arena, &mut file, Role::QProj)?,
            k: raw(&mut arena, &mut file, Role::KProj)?,
            v: raw(&mut arena, &mut file, Role::VProj)?,
            o: raw(&mut arena, &mut file, Role::OProj)?,
            q_norm: norm_plus_one(&mut arena, &mut file, Role::QNorm)?,
            k_norm: norm_plus_one(&mut arena, &mut file, Role::KNorm)?,
        };
        // `index_qk_proj` [2560 in, 640 out] BF16: q rows [0, 512), k rows [512, 640), uploaded as two views.
        let (idx_q, idx_k) = {
            let n = name(Role::IndexQkProj);
            let info = g.tensor_info(n).with_context(|| format!("tensor not found: {n}"))?;
            let mut buf = vec![0u8; tensor_byte_size(info)];
            read_tensor_into(&g, info, &mut file, &mut buf).with_context(|| format!("read {n}"))?;
            let row = dims.hidden * 2;
            let split = dims.idx_q_dim * row;
            anyhow::ensure!(buf.len() == (dims.idx_q_dim + dims.idx_k_dim) * row, "{n}: byte size {}", buf.len());
            pad_to(&mut arena, 64)?;
            let q = arena.alloc::<u8>(split)?;
            q.copy_from_host(&buf[..split])?;
            pad_to(&mut arena, 64)?;
            let k = arena.alloc::<u8>(buf.len() - split)?;
            k.copy_from_host(&buf[split..])?;
            (q, k)
        };
        let idx_q_norm = norm_plus_one(&mut arena, &mut file, Role::IndexQNorm)?;
        let idx_k_norm = norm_plus_one(&mut arena, &mut file, Role::IndexKNorm)?;
        let router = raw(&mut arena, &mut file, Role::Router)?;
        let shexp_gate = raw(&mut arena, &mut file, Role::ShexpGate)?;
        let shexp_up = raw(&mut arena, &mut file, Role::ShexpUp)?;
        let shexp_down = raw(&mut arena, &mut file, Role::ShexpDown)?;
        let shexp_g = raw(&mut arena, &mut file, Role::ShexpGateScalar)?;
        let experts_gate_up = raw(&mut arena, &mut file, Role::ExpertsGateUp)?;
        let experts_down = raw(&mut arena, &mut file, Role::ExpertsDown)?;
        anyhow::ensure!(
            experts_gate_up.len() == dims.n_experts * Q4E_EXPERT_GU_STRIDE
                && experts_down.len() == dims.n_experts * Q4E_EXPERT_DOWN_STRIDE,
            "qwen4exp-mtp head: expert tensor bytes {} / {} do not match strides {} / {} x {} experts",
            experts_gate_up.len(), experts_down.len(), Q4E_EXPERT_GU_STRIDE, Q4E_EXPERT_DOWN_STRIDE, dims.n_experts
        );

        Ok(Self {
            fc_e, fc_h, pre_norm_e, pre_norm_h, mix_hc, attn_hc, ffn_hc, fa, idx_q, idx_k, idx_q_norm, idx_k_norm,
            router, shexp_gate, shexp_up, shexp_down, shexp_g, experts_gate_up, experts_down,
            n_experts: dims.n_experts, resident_bytes, _arena: arena,
        })
    }

    /// Boot line of a successful load.
    pub fn boot_line(&self) -> String {
        format!("[q4e_mtp] head loaded arch={Q4E_MTP_ARCH} experts=Q2_0 bytes={}", self.resident_bytes)
    }
}

/// Advance the arena so the next allocation starts `align`-byte aligned (power of two).
fn pad_to(arena: &mut DeviceArena, align: usize) -> Result<(), anyhow::Error> {
    let cur = arena.alloc::<u8>(0)?.as_ptr() as usize;
    let pad = (align - (cur & (align - 1))) & (align - 1);
    if pad > 0 {
        arena.alloc::<u8>(pad)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};

    fn trunk_cfg() -> Option<ModelConfig> {
        let p = std::env::var("LAIATH_Q4E_GGUF").ok()?;
        let g = GgufFile::open(Path::new(&p)).expect("open trunk gguf");
        Some(ModelConfig::from_gguf(&g).expect("trunk config"))
    }

    fn file_bytes(g: &GgufFile, name: &str, rel: u64, len: usize) -> Vec<u8> {
        let ti = g.tensor_info(name).expect(name);
        let (path, base) = g.tensor_location(ti);
        let mut f = File::open(path).unwrap();
        f.seek(SeekFrom::Start(base + rel)).unwrap();
        let mut b = vec![0u8; len];
        f.read_exact(&mut b).unwrap();
        b
    }

    fn dev_bytes(v: &DeviceView<u8>, off: usize, len: usize) -> Vec<u8> {
        let mut all = vec![0u8; v.len()];
        v.copy_to_host(&mut all).unwrap();
        all[off..off + len].to_vec()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF, LAIATH_Q4E_MTP_RT and a GPU"]
    fn head_loads() {
        let (Some(cfg), Ok(head_path), Ok(rt)) =
            (trunk_cfg(), std::env::var("LAIATH_Q4E_MTP_GGUF"), std::env::var("LAIATH_Q4E_MTP_RT"))
        else {
            println!("SKIP: LAIATH_Q4E_GGUF / LAIATH_Q4E_MTP_GGUF / LAIATH_Q4E_MTP_RT unset");
            return;
        };
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let bytes = Qwen4ExpMtpHead::bytes_for(&head_path, &cfg).expect("bytes_for");
        let head = Qwen4ExpMtpHead::load(&head_path, &gpu, &cfg).expect("head load");
        assert_eq!(head.resident_bytes, bytes);
        println!("{}", head.boot_line());
        let g = GgufFile::open(Path::new(&head_path)).unwrap();

        // BF16 roles: device bytes equal the file bytes.
        let row = 2560 * 2;
        assert_eq!(dev_bytes(&head.fc_e, 0, row), file_bytes(&g, "mtp.fc_embedding.weight", 0, row), "fc_embedding row 0");
        let mrow = 10240 * 2;
        assert_eq!(
            dev_bytes(&head.mix_hc.down, 0, mrow),
            file_bytes(&g, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", 0, mrow),
            "mixer input_mix_weight_down row 0"
        );
        // Expert 7: gate row 0 at +7*921600, up row 0 at +7*921600+460800 (row = 2560/64*18 = 720 B).
        let erow = 2560 / 64 * 18;
        let gu = {
            let mut all = vec![0u8; head.experts_gate_up.len()];
            head.experts_gate_up.copy_to_host(&mut all).unwrap();
            all
        };
        let g7 = 7 * Q4E_EXPERT_GU_STRIDE;
        let name = "mtp.layers.0.mlp.experts.gate_up_proj";
        assert_eq!(&gu[g7..g7 + erow], &file_bytes(&g, name, g7 as u64, erow)[..], "expert 7 gate row 0");
        let u7 = g7 + Q4E_EXPERT_UP_OFFSET;
        assert_eq!(&gu[u7..u7 + erow], &file_bytes(&g, name, u7 as u64, erow)[..], "expert 7 up row 0");
        assert_ne!(&gu[g7..g7 + erow], &gu[u7..u7 + erow], "gate and up rows must differ (positive control)");
        assert_eq!(head.expert_up(7) as usize - head.expert_gate(7) as usize, Q4E_EXPERT_UP_OFFSET);

        // The 9 F32 norm roles equal the oracle (rt/dense.bin, offsets from rt/dense.txt), max abs diff <= 1e-6.
        let txt = std::fs::read_to_string(format!("{rt}/dense.txt")).expect("rt/dense.txt");
        let mut bin = File::open(format!("{rt}/dense.bin")).expect("rt/dense.bin");
        let norms: Vec<(&str, &DeviceView<f32>)> = vec![
            ("mtp.pre_fc_norm_embedding.weight", &head.pre_norm_e),
            ("mtp.pre_fc_norm_hidden.weight", &head.pre_norm_h),
            ("mtp.hyper_connection_mixer.hc_norm.weight", &head.mix_hc.norm),
            ("mtp.layers.0.attn_hyper_connection.hc_norm.weight", &head.attn_hc.norm),
            ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", &head.ffn_hc.norm),
            ("mtp.layers.0.self_attn.q_norm.weight", &head.fa.q_norm),
            ("mtp.layers.0.self_attn.k_norm.weight", &head.fa.k_norm),
            ("mtp.layers.0.self_attn.indexer.q_layernorm.weight", &head.idx_q_norm),
            ("mtp.layers.0.self_attn.indexer.k_layernorm.weight", &head.idx_k_norm),
        ];
        assert_eq!(norms.len(), Q4E_NORM_PLUS_ONE.len());
        let mut worst_raw = 0f32;
        for (gname, view) in &norms {
            let want_name = gname.strip_prefix("mtp.").unwrap();
            let want_name = want_name.strip_prefix("layers.0.").unwrap_or(want_name);
            let line = txt
                .lines()
                .map(|l| l.split_whitespace().collect::<Vec<_>>())
                .find(|p| p.len() >= 6 && p[0] == want_name)
                .unwrap_or_else(|| panic!("{want_name} not in rt/dense.txt"));
            assert_eq!(line[1], "f32", "{want_name} dtype");
            let (off, nbytes): (u64, usize) = (line[4].parse().unwrap(), line[5].parse().unwrap());
            let mut ob = vec![0u8; nbytes];
            bin.seek(SeekFrom::Start(off)).unwrap();
            bin.read_exact(&mut ob).unwrap();
            let oracle: Vec<f32> = ob.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut dev = vec![0f32; view.len()];
            view.copy_to_host(&mut dev).unwrap();
            assert_eq!(dev.len(), oracle.len(), "{gname} length");
            let diff = dev.iter().zip(&oracle).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff <= 1e-6, "{gname}: max abs diff {diff} vs oracle");
            // positive control: the same comparison against the un-incremented file value must fail.
            let raw = file_bytes(&g, gname, 0, nbytes);
            let rawf: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let rdiff = rawf.iter().zip(&oracle).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(rdiff > 0.5, "{gname}: raw file norm already equals the oracle ({rdiff}); +1 control vacuous");
            worst_raw = worst_raw.max(rdiff);
        }
        let _ = worst_raw;
        println!("RAN q4e_norm_oracle roles={}", norms.len());
        println!("RAN q4e_head_loads");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF and a GPU"]
    fn head_rejects_trunk_file() {
        let Some(cfg) = trunk_cfg() else {
            println!("SKIP: LAIATH_Q4E_GGUF unset");
            return;
        };
        let p = std::env::var("LAIATH_Q4E_GGUF").unwrap();
        let e = Qwen4ExpMtpHead::bytes_for(&p, &cfg).expect_err("bytes_for must reject a trunk shard");
        assert!(format!("{e:#}").contains("qwen4exp-mtp"), "{e:#}");
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        let e = match Qwen4ExpMtpHead::load(&p, &gpu, &cfg) {
            Ok(_) => panic!("load must reject a trunk shard"),
            Err(e) => e,
        };
        assert!(format!("{e:#}").contains("qwen4exp-mtp"), "{e:#}");
        println!("RAN q4e_head_rejects_trunk_file");
    }
}
