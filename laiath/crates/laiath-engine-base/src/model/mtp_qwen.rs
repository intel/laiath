// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// MTP (Multi-Token Prediction) head weights for speculative decoding.
//
// Qwen3.5-35B-A3B ships a single MTP head in a separate GGUF file (20 tensors).
// The head predicts the next-next token from concat(embedding, hidden_state),
// enabling speculative decoding with 1.4-1.8x throughput improvement.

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
use super::weights::tensor_byte_size;


/// Tensor name -> field name mapping (20 tensors).
#[cfg(feature = "sycl")]
const MTP_TENSOR_NAMES: &[&str] = &[
    "mtp.fc.weight",
    "mtp.enorm.weight",
    "mtp.hnorm.weight",
    "mtp.output_norm.weight",
    "mtp.blk.0.attn_q.weight",
    "mtp.blk.0.attn_k.weight",
    "mtp.blk.0.attn_v.weight",
    "mtp.blk.0.attn_output.weight",
    "mtp.blk.0.attn_q_norm.weight",
    "mtp.blk.0.attn_k_norm.weight",
    "mtp.blk.0.attn_norm.weight",
    "mtp.blk.0.ffn_norm.weight",
    "mtp.blk.0.ffn_gate_inp.weight",
    "mtp.blk.0.ffn_gate_exps.weight",
    "mtp.blk.0.ffn_up_exps.weight",
    "mtp.blk.0.ffn_down_exps.weight",
    "mtp.blk.0.ffn_gate_shexp.weight",
    "mtp.blk.0.ffn_up_shexp.weight",
    "mtp.blk.0.ffn_down_shexp.weight",
    "mtp.blk.0.ffn_gate_inp_shexp.weight",
];

/// Load a quantized tensor into the arena from a GGUF file.
#[cfg(feature = "sycl")]
fn load_q(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
) -> Result<DeviceView<u8>, anyhow::Error> {
    use anyhow::Context;

    let idx = *gguf.tensor_map.get(name)
        .with_context(|| format!("MTP tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    let byte_size = tensor_byte_size(info);
    let offset = gguf.tensor_data_offset(info);

    let view = arena.alloc::<u8>(byte_size)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; byte_size];
    file.read_exact(&mut buf)?;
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
    use anyhow::Context;

    let idx = *gguf.tensor_map.get(name)
        .with_context(|| format!("MTP tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    assert_eq!(info.dtype, 0, "expected F32 for {name}, got {}", info.dtype_name());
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

// === int4-pure MTP implementations ===


/// All 20 MTP tensors resident on GPU, loaded from a separate GGUF file.
#[cfg(feature = "sycl")]
pub struct MtpHeadWeightsSoa {
    // FC projection: concat(embd, hidden) [4096] -> [2048]
    pub fc: DeviceView<u8>,                    // [4096, 2048] Q8_0
    pub fc_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,

    // Norms
    pub enorm: DeviceView<f32>,                // [2048] F32 — embedding norm
    pub hnorm: DeviceView<f32>,                // [2048] F32 — hidden state norm
    pub output_norm: DeviceView<f32>,          // [2048] F32 — final output norm

    // Attention
    pub attn_q: DeviceView<u8>,                // [2048, 8192] Q8_0
    pub attn_k: DeviceView<u8>,                // [2048, 512] Q8_0
    pub attn_v: DeviceView<u8>,                // [2048, 512] Q8_0
    pub attn_output: DeviceView<u8>,           // [4096, 2048] Q8_0
    pub attn_q_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub attn_k_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub attn_v_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub attn_output_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub attn_q_norm: DeviceView<f32>,          // [256] F32
    pub attn_k_norm: DeviceView<f32>,          // [256] F32
    pub attn_norm: DeviceView<f32>,            // [2048] F32 — pre-attention norm
    pub ffn_norm: DeviceView<f32>,             // [2048] F32 — pre-FFN norm

    // MoE routed experts
    pub moe_gate_inp: DeviceView<f32>,         // [2048, 256] F32 — router
    /// bf16 shadow of moe_gate_inp for the bf16 router matvec kernel.
    /// Converted from f32 at load time; matches the main model's `gate_inp_bf16`.
    pub moe_gate_inp_bf16: Option<DeviceView<u16>>,
    pub moe_gate_exps: DeviceView<u8>,         // [2048, 131072] Q8_0
    pub moe_up_exps: DeviceView<u8>,           // [2048, 131072] Q8_0
    pub moe_down_exps: DeviceView<u8>,         // [512, 524288] Q8_0
    pub moe_gate_exps_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub moe_up_exps_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub moe_down_exps_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,

    // MoE shared expert
    pub moe_gate_shexp: DeviceView<u8>,        // [2048, 512] Q8_0
    pub moe_up_shexp: DeviceView<u8>,          // [2048, 512] Q8_0
    pub moe_down_shexp: DeviceView<u8>,        // [512, 2048] Q8_0
    pub moe_gate_shexp_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub moe_up_shexp_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub moe_down_shexp_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub moe_gate_inp_shexp: DeviceView<f32>,   // [2048, 1] F32

    /// GGML dtype of the FC (`eh_proj`) projection (2=Q4_0, 8=Q8_0, ...).
    /// For the legacy separate-file companion (Qwen3.5), ALL quantized MTP
    /// tensors — fc, attn q/k/v/o, AND the shared-expert gate/up/down — share
    /// this one dtype (`load` assigns it to all five `{fc,attn_*}_dtype`
    /// fields, so that path is unchanged). For the embedded NextN head, the
    /// projections can be MIXED per-projection (e.g. Qwen3.6 UD-Q4_K_M: Q8_0
    /// attn/fc, Q4_K gate/up exps, Q5_K down exps; Qwen3.8-27B: Q8_0 fc,
    /// Q4_K attn_q/k/output, Q6_K attn_v) — `load_embedded` reads each
    /// projection's actual GGUF dtype rather than assuming uniformity. The
    /// fast Q4_0-SOA draft path keys off `fc_dtype==2` (see `fast_draft`) and
    /// is therefore inactive for any mixed-quant embedded head (slow,
    /// dtype-aware path is used — see `dequant_matvec_by_dtype`).
    pub fc_dtype: u32,
    /// GGML dtype of the `attn_q` (Q+gate) projection. Equal to `fc_dtype`
    /// for the uniform separate-file companion; may differ on an embedded
    /// head with mixed per-projection quantization.
    pub attn_q_dtype: u32,
    /// GGML dtype of the `attn_k` projection. See `attn_q_dtype`.
    pub attn_k_dtype: u32,
    /// GGML dtype of the `attn_v` projection. See `attn_q_dtype`.
    pub attn_v_dtype: u32,
    /// GGML dtype of the `attn_output` projection. See `attn_q_dtype`.
    pub attn_o_dtype: u32,

    /// Per-projection GGML dtypes for the routed MoE experts. Equal to
    /// `fc_dtype` for the uniform separate-file companion; distinct for the
    /// embedded head (gate/up=Q4_K=12, down=Q5_K=13 on Qwen3.6 UD-Q4_K_M).
    pub gate_exp_dtype: u32,
    pub up_exp_dtype: u32,
    pub down_exp_dtype: u32,

    /// ADR-008 M2: populated instead of the `moe_*` fields when the embedded
    /// NextN head's FFN is plain dense SwiGLU (no router, no experts) — e.g.
    /// Qwen3.8-27B `blk.64`, whose `ffn_gate/up/down.weight` are byte-identical
    /// in shape to a normal decoder layer's. `None` for the MoE-shaped heads
    /// (the separate-file companion and Qwen3.6 UD's embedded head), which
    /// keep using the `moe_*` fields above unchanged. `load_embedded` detects
    /// which shape is present per-GGUF; `load` (separate-file path) never
    /// sets this — the companion head is always MoE-shaped.
    pub dense_ffn: Option<MtpDenseFfn>,

    /// Batched-prefill operands of the Q8_0 projections of the embedded MoE
    /// head (see `MtpPrefillWtF32`). All `None` on every other head.
    pub prefill_wt_f32: MtpPrefillWtF32,

    _arena: DeviceArena,
}

/// Exact f32 dequant of the embedded head's Q8_0 fc / attn_q / attn_k / attn_v,
/// stored transposed as `[ncols, nrows]` row-major: the B operand of
/// `laiath_onednn_matmul` (C[M,N] = A[M,K] x B[K,N]). Used only by the batched
/// MTP prefill (`mtp_prefill_soa_batched_inner`): without it a Q8_0 head has no
/// SOA, so each projection ran one matvec launch per position (re-reading the
/// whole weight per token, 6.07 s for 20,522 positions on the 32K case).
/// Every element is int8 * fp16 scale, exact in f32, so the GEMM differs from
/// the per-token matvec only by f32 summation order. The draft (decode) path
/// never reads these fields.
#[cfg(feature = "sycl")]
#[derive(Default)]
pub struct MtpPrefillWtF32 {
    pub fc: Option<DeviceView<f32>>,
    pub attn_q: Option<DeviceView<f32>>,
    pub attn_k: Option<DeviceView<f32>>,
    pub attn_v: Option<DeviceView<f32>>,
}

/// Dequantize a Q8_0 tensor of `nrows` rows x `ncols` columns (GGUF ne0 =
/// `ncols`; 34-byte blocks: fp16 scale + 32 int8) to f32, transposed to
/// `[ncols, nrows]` row-major (`out[c * nrows + r] = W[r][c]`).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn q8_0_to_f32_transposed(packed: &[u8], nrows: usize, ncols: usize) -> Result<Vec<f32>, anyhow::Error> {
    const QK: usize = 32;
    const BLK: usize = 34;
    if ncols % QK != 0 || packed.len() != nrows * (ncols / QK) * BLK {
        anyhow::bail!("q8_0_to_f32_transposed: {} bytes do not hold a {nrows}x{ncols} Q8_0 tensor", packed.len());
    }
    let mut out = vec![0.0f32; nrows * ncols];
    for (r, row) in packed.chunks_exact((ncols / QK) * BLK).enumerate() {
        for (b, blk) in row.chunks_exact(BLK).enumerate() {
            let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
            for (i, &q) in blk[2..].iter().enumerate() {
                out[(b * QK + i) * nrows + r] = d * (q as i8) as f32;
            }
        }
    }
    Ok(out)
}

/// Dense-FFN variant of the embedded MTP head's FFN block: a plain SwiGLU
/// (`silu(gate) * up -> down`, no router, no experts). Mirrors the field
/// shape of `weights::DenseMlpWeights` (the main model's own dense-FFN
/// struct, ADR-007 §4.4) for the 3-tensor case. K-quant SOA shadows are
/// deliberately deferred (ADR-008 N1: the draft head is ~1.57% of a decode
/// token's bytes, not worth optimizing before the accept rate is measured)
/// — tensors load as raw AOS bytes via the existing dtype-aware
/// `dequant_matvec_by_dtype` slow path, same as the MoE-shaped embedded
/// head's own per-projection quant tensors.
#[cfg(feature = "sycl")]
pub struct MtpDenseFfn {
    pub gate: DeviceView<u8>,
    pub gate_dtype: u32,
    pub up: DeviceView<u8>,
    pub up_dtype: u32,
    pub down: DeviceView<u8>,
    pub down_dtype: u32,
    /// D11: Q4_0 SOA shadows (scales, nibbles) of gate/up/down. `Some` only on a
    /// Hadamard-rotated head whose gate/up/down are all dtype 2; the packed copies stay.
    pub gate_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub up_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
    pub down_soa: Option<(DeviceView<u8>, DeviceView<u8>)>,
}

// MTP_TENSOR_NAMES and load_q removed — identical to MTP_TENSOR_NAMES
// and load_q (gated #[cfg(feature = "sycl")], which int4-pure implies).

/// Split packed Q4_0 bytes into SOA (scales, nibbles).
/// Per-block intra-layout is preserved: qs[i] lo -> weight[i], hi -> weight[i+16].
/// Matches `weights.rs::split_q4_0_to_soa` exactly.
#[cfg(feature = "sycl")]
fn split_q4_0_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let block_bytes = 18;
    let n_blocks = packed.len() / block_bytes;
    let mut scales  = Vec::with_capacity(n_blocks * 2);
    let mut nibbles = Vec::with_capacity(n_blocks * 16);
    for b in 0..n_blocks {
        let off = b * block_bytes;
        scales.extend_from_slice(&packed[off..off + 2]);
        nibbles.extend_from_slice(&packed[off + 2..off + 18]);
    }
    (scales, nibbles)
}

/// SOA-only variant: upload only scales+qs, skip packed. For tensors where
/// all runtime paths use SOA (fc, attn_q/k/v/output, shared experts).
#[cfg(feature = "sycl")]
fn load_q4_0_soa_only(
    name: &str,
    gguf: &GgufFile,
    file: &mut File,
    arena: &mut DeviceArena,
) -> Result<(DeviceView<u8>, DeviceView<u8>, DeviceView<u8>), anyhow::Error> {
    use anyhow::Context;

    let idx = *gguf.tensor_map.get(name)
        .with_context(|| format!("MTP tensor not found: {name}"))?;
    let info = &gguf.tensors[idx];
    if info.dtype != 2 {
        anyhow::bail!("MTP SOA split requires Q4_0 (dtype=2) for {name}, got {}", info.dtype_name());
    }
    let byte_size = tensor_byte_size(info);
    let offset = gguf.tensor_data_offset(info);

    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; byte_size];
    file.read_exact(&mut buf)?;

    let (scales_bytes, qs_bytes) = split_q4_0_to_soa(&buf);
    let scales = arena.alloc::<u8>(scales_bytes.len())?;
    scales.copy_from_host(&scales_bytes)?;
    let qs = arena.alloc::<u8>(qs_bytes.len())?;
    qs.copy_from_host(&qs_bytes)?;

    Ok((DeviceView::empty(), scales, qs))
}

// load_f32 removed — identical to load_f32 (gated #[cfg(feature = "sycl")],
// which int4-pure implies).

#[cfg(feature = "sycl")]
impl MtpHeadWeightsSoa {
    /// Load MTP head weights from a separate GGUF file into GPU memory.
    /// Uses a single DeviceArena allocation for all 20 tensors to avoid
    /// Level Zero OUT_OF_RESOURCES from too many small allocations.
    pub fn load(path: &str, gpu: &GpuDevice) -> Result<Self, anyhow::Error> {
        use anyhow::Context;

        let t0 = Instant::now();
        let gguf = GgufFile::open(path)?;

        eprintln!("[mtp] Loading MTP head from {} ({} tensors)",
            path, gguf.tensors.len());

        // Calculate total arena size
        let mut total_bytes = 0usize;
        for name in MTP_TENSOR_NAMES {
            let idx = *gguf.tensor_map.get(*name)
                .with_context(|| format!("MTP tensor not found: {name}"))?;
            let info = &gguf.tensors[idx];
            let size = tensor_byte_size(info);
            total_bytes += size;
            // Alignment padding (16 bytes)
            total_bytes = (total_bytes + 15) & !15;
        }

        // Detect dtype from FC tensor (all quantized MTP tensors use same dtype).
        let fc_idx = *gguf.tensor_map.get("mtp.fc.weight")
            .context("MTP FC tensor missing")?;
        let weight_dtype = gguf.tensors[fc_idx].dtype;
        eprintln!("[mtp] Weight dtype: {} ({})", weight_dtype,
            match weight_dtype { 2 => "Q4_0", 8 => "Q8_0", _ => "unknown" });
        if weight_dtype != 2 && weight_dtype != 8 {
            anyhow::bail!("MTP: unsupported weight dtype {} (only Q4_0=2, Q8_0=8)", weight_dtype);
        }

        // Q4_0 SOA-only budget: all Q4_0 tensors store only SOA (same byte size
        // as packed). The first loop already counted the right amount. We only
        // need extra for gate_inp bf16 shadow.
        let quant_soa_bf16 = if weight_dtype == 2 {
            let gate_inp_idx = *gguf.tensor_map.get("mtp.blk.0.ffn_gate_inp.weight")
                .context("mtp.blk.0.ffn_gate_inp.weight missing")?;
            let gate_inp_elems = gguf.tensors[gate_inp_idx].n_elements as usize;
            gate_inp_elems * 2 + 16 * 1024
        } else {
            0
        };
        total_bytes += quant_soa_bf16;
        // Extra headroom for arena alignment
        total_bytes += 4096;

        eprintln!("[mtp] Arena size: {:.1} MB (Q4_0 SOA overhead: {:.1} MB)",
            total_bytes as f64 / 1024.0 / 1024.0,
            quant_soa_bf16 as f64 / 1024.0 / 1024.0);
        let mut arena = DeviceArena::new(gpu, total_bytes)?;
        // Retag the arena bytes from Tag::Other (FFI seam default) to
        // Tag::Mtp so /v1/metrics tag="mtp" reflects MTP draft head
        // weights. Without this, ~456 MB sits in tag="other" instead.
        // The arena is held for the engine's lifetime; no symmetric
        // memtrace_free! is emitted (process exit handles cleanup).
        memtrace_alloc!(scope = "mtp.weights", bytes = total_bytes, device = "gpu");
        let mut file = File::open(path)?;

        // Load all 20 tensors. For Q4_0 weights, additionally split to SOA
        // (scales / qs) so the fast bf16in GEMV kernels can be used in the
        // draft hot path. All SOA fields stay None when weight_dtype != 2.
        let do_soa = weight_dtype == 2;

        let (fc, fc_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.fc.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.fc.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let enorm = load_f32("mtp.enorm.weight", &gguf, &mut file, &mut arena)?;
        let hnorm = load_f32("mtp.hnorm.weight", &gguf, &mut file, &mut arena)?;
        let output_norm = load_f32("mtp.output_norm.weight", &gguf, &mut file, &mut arena)?;

        let (attn_q, attn_q_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.attn_q.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.attn_q.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let (attn_k, attn_k_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.attn_k.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.attn_k.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let (attn_v, attn_v_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.attn_v.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.attn_v.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let (attn_output, attn_output_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.attn_output.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.attn_output.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let attn_q_norm = load_f32("mtp.blk.0.attn_q_norm.weight", &gguf, &mut file, &mut arena)?;
        let attn_k_norm = load_f32("mtp.blk.0.attn_k_norm.weight", &gguf, &mut file, &mut arena)?;
        let attn_norm = load_f32("mtp.blk.0.attn_norm.weight", &gguf, &mut file, &mut arena)?;
        let ffn_norm = load_f32("mtp.blk.0.ffn_norm.weight", &gguf, &mut file, &mut arena)?;

        let moe_gate_inp = load_f32("mtp.blk.0.ffn_gate_inp.weight", &gguf, &mut file, &mut arena)?;
        // bf16 shadow of the router weight. Router shape is [n_experts, hidden]
        // = [256, 2048] for Qwen3.6. Convert f32→bf16 on device.
        let moe_gate_inp_bf16 = if do_soa {
            let n_elems = moe_gate_inp.len();
            let bf_view = arena.alloc::<u16>(n_elems)?;
            unsafe {
                let rc = laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                    moe_gate_inp.as_ptr(), bf_view.as_mut_ptr(), n_elems as i32);
                if rc != 0 { anyhow::bail!("MTP gate_inp f32→bf16 conversion failed"); }
            }
            Some(bf_view)
        } else {
            None
        };
        let (moe_gate_exps, moe_gate_exps_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.ffn_gate_exps.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.ffn_gate_exps.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let (moe_up_exps, moe_up_exps_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.ffn_up_exps.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.ffn_up_exps.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let (moe_down_exps, moe_down_exps_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.ffn_down_exps.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.ffn_down_exps.weight", &gguf, &mut file, &mut arena)?, None)
        };

        let (moe_gate_shexp, moe_gate_shexp_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.ffn_gate_shexp.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.ffn_gate_shexp.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let (moe_up_shexp, moe_up_shexp_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.ffn_up_shexp.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.ffn_up_shexp.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let (moe_down_shexp, moe_down_shexp_soa) = if do_soa {
            let (p, s, q) = load_q4_0_soa_only("mtp.blk.0.ffn_down_shexp.weight", &gguf, &mut file, &mut arena)?;
            (p, Some((s, q)))
        } else {
            (load_q("mtp.blk.0.ffn_down_shexp.weight", &gguf, &mut file, &mut arena)?, None)
        };
        let moe_gate_inp_shexp = load_f32("mtp.blk.0.ffn_gate_inp_shexp.weight", &gguf, &mut file, &mut arena)?;

        let elapsed = t0.elapsed();
        eprintln!("[mtp] MTP head loaded: {:.1} MB in {:.2}s ({:.1} MB/s, SOA={})",
            arena.used() as f64 / 1024.0 / 1024.0,
            elapsed.as_secs_f64(),
            arena.used() as f64 / 1024.0 / 1024.0 / elapsed.as_secs_f64(),
            do_soa);

        Ok(Self {
            fc, fc_soa,
            enorm, hnorm, output_norm,
            attn_q, attn_k, attn_v, attn_output,
            attn_q_soa, attn_k_soa, attn_v_soa, attn_output_soa,
            attn_q_norm, attn_k_norm, attn_norm, ffn_norm,
            moe_gate_inp, moe_gate_inp_bf16,
            moe_gate_exps, moe_up_exps, moe_down_exps,
            moe_gate_exps_soa, moe_up_exps_soa, moe_down_exps_soa,
            moe_gate_shexp, moe_up_shexp, moe_down_shexp,
            moe_gate_shexp_soa, moe_up_shexp_soa, moe_down_shexp_soa,
            moe_gate_inp_shexp,
            // Uniform separate-file companion: fc, all four attn projections,
            // and all expert projections share one dtype (provably a no-op
            // split of the former single `weight_dtype` scalar).
            fc_dtype: weight_dtype,
            attn_q_dtype: weight_dtype,
            attn_k_dtype: weight_dtype,
            attn_v_dtype: weight_dtype,
            attn_o_dtype: weight_dtype,
            gate_exp_dtype: weight_dtype,
            up_exp_dtype: weight_dtype,
            down_exp_dtype: weight_dtype,
            // The separate-file companion (Qwen3.5) is always MoE-shaped.
            dense_ffn: None,
            prefill_wt_f32: MtpPrefillWtF32::default(),
            _arena: arena,
        })
    }

    /// Load the MTP head from the **embedded** NextN block of the main GGUF
    /// (`blk.<idx>.nextn.*` + `blk.<idx>.*`), online, with no separate companion
    /// file and no weight duplication (#621). Qwen3.6 UD-Q4_K_M embeds the head
    /// as `blk.40`; its experts are MIXED quant (Q8_0 attn/fc, Q4_K gate/up,
    /// Q5_K down, BF16 router), so this path does NOT assume a uniform dtype and
    /// records per-projection dtypes for the dtype-aware slow draft path.
    ///
    /// `gguf`/`gguf_path`: the SAME main-model GGUF already opened by the engine
    /// (we re-open the file handle for streaming reads; the tensor metadata is
    /// reused). `blk_idx`: `ModelConfig::mtp_block_idx` (the excluded NextN block).
    pub fn load_embedded(
        gguf: &GgufFile,
        gguf_path: &str,
        blk_idx: usize,
        gpu: &GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        use anyhow::Context;
        let t0 = Instant::now();

        // Embedded-name → companion-field map. Left = blk.<idx>.* names in the
        // main GGUF; right = the role each plays in MtpHeadWeightsSoa. These 12
        // are shared by BOTH the MoE-shaped head (Qwen3.6 UD, #621) and the
        // dense-FFN head (ADR-008 M2, Qwen3.8-27B `blk.64`): nextn.eh_proj→fc,
        // nextn.{enorm,hnorm,shared_head_norm}→{enorm,hnorm,output_norm},
        // attn_*→attn_*, post_attention_norm→ffn_norm.
        let b = |suffix: &str| format!("blk.{blk_idx}.{suffix}");
        let names = MtpEmbeddedNames {
            fc: b("nextn.eh_proj.weight"),
            enorm: b("nextn.enorm.weight"),
            hnorm: b("nextn.hnorm.weight"),
            output_norm: b("nextn.shared_head_norm.weight"),
            attn_q: b("attn_q.weight"),
            attn_k: b("attn_k.weight"),
            attn_v: b("attn_v.weight"),
            attn_output: b("attn_output.weight"),
            attn_q_norm: b("attn_q_norm.weight"),
            attn_k_norm: b("attn_k_norm.weight"),
            attn_norm: b("attn_norm.weight"),
            ffn_norm: b("post_attention_norm.weight"),
        };

        // ADR-008 M2: detect which FFN shape this head's block carries. Dense
        // (Qwen3.8-27B `blk.64`): plain `ffn_gate/up/down.weight`, same names
        // a normal decoder layer uses. MoE (Qwen3.6 UD `blk.40`): routed
        // `ffn_gate_exps/up_exps/down_exps.weight` + a router + a shared expert.
        // Hard-error if neither pattern is present — do not silently proceed.
        let dense_gate_name = b("ffn_gate.weight");
        let moe_gate_exps_name = b("ffn_gate_exps.weight");
        let is_dense = gguf.tensor_map.contains_key(&dense_gate_name);
        let is_moe = gguf.tensor_map.contains_key(&moe_gate_exps_name);
        if !is_dense && !is_moe {
            anyhow::bail!(
                "embedded MTP head at blk.{blk_idx}: neither dense FFN tensor \
                 ({dense_gate_name}) nor MoE FFN tensor ({moe_gate_exps_name}) \
                 found in the GGUF — cannot determine FFN shape"
            );
        }

        // Per-projection dtypes from the GGUF (NO uniform assumption).
        let dt = |name: &str| -> Result<u32, anyhow::Error> {
            let idx = *gguf.tensor_map.get(name)
                .with_context(|| format!("embedded MTP tensor not found: {name}"))?;
            Ok(gguf.tensors[idx].dtype)
        };
        let fc_dtype = dt(&names.fc)?;
        let attn_q_dtype = dt(&names.attn_q)?;
        let attn_k_dtype = dt(&names.attn_k)?;
        let attn_v_dtype = dt(&names.attn_v)?;
        let attn_o_dtype = dt(&names.attn_output)?;

        // Common 12-tensor byte total (+ alignment); the FFN-specific tensors
        // are added by each branch below.
        let common_names = [
            &names.fc, &names.enorm, &names.hnorm, &names.output_norm,
            &names.attn_q, &names.attn_k, &names.attn_v, &names.attn_output,
            &names.attn_q_norm, &names.attn_k_norm, &names.attn_norm, &names.ffn_norm,
        ];
        let mut total_bytes = 0usize;
        for n in common_names {
            let idx = *gguf.tensor_map.get(n)
                .with_context(|| format!("embedded MTP tensor not found: {n}"))?;
            total_bytes += tensor_byte_size(&gguf.tensors[idx]);
            total_bytes = (total_bytes + 15) & !15;
        }

        let lq = |nm: &str, f: &mut File, a: &mut DeviceArena| load_q(nm, gguf, f, a);
        let lf = |nm: &str, f: &mut File, a: &mut DeviceArena| load_f32(nm, gguf, f, a);

        if is_dense {
            // ADR-008 M2: dense-FFN branch (15 tensors total: the 12 common +
            // ffn_gate/up/down). No router, no experts, no BF16 shadow.
            let ffn_gate_name = dense_gate_name;
            let ffn_up_name = b("ffn_up.weight");
            let ffn_down_name = b("ffn_down.weight");
            let gate_dtype = dt(&ffn_gate_name)?;
            let up_dtype = dt(&ffn_up_name)?;
            let down_dtype = dt(&ffn_down_name)?;
            eprintln!("[mtp] Embedded NextN head at blk.{blk_idx}: DENSE FFN, fc dtype={fc_dtype}, \
                       attn q/k/v/o dtype={attn_q_dtype}/{attn_k_dtype}/{attn_v_dtype}/{attn_o_dtype}, \
                       ffn gate/up/down dtype={gate_dtype}/{up_dtype}/{down_dtype}");

            for n in [&ffn_gate_name, &ffn_up_name, &ffn_down_name] {
                let idx = *gguf.tensor_map.get(n)
                    .with_context(|| format!("embedded MTP tensor not found: {n}"))?;
                total_bytes += tensor_byte_size(&gguf.tensors[idx]);
                total_bytes = (total_bytes + 15) & !15;
            }
            // D11: rotated head with every projection Q4_0 -> SOA shadows beside the
            // packed copies (scales = bytes/9, nibbles = 8*bytes/9 = packed - scales).
            let rotated_soa = super::hadamard::spec::parse(&gguf.metadata).ok().flatten().is_some()
                && [fc_dtype, attn_q_dtype, attn_k_dtype, attn_v_dtype, attn_o_dtype,
                    gate_dtype, up_dtype, down_dtype].iter().all(|&d| d == 2);
            if rotated_soa {
                let soa_names = [
                    &names.fc, &names.attn_q, &names.attn_k, &names.attn_v, &names.attn_output,
                    &ffn_gate_name, &ffn_up_name, &ffn_down_name,
                ];
                for n in soa_names {
                    let idx = *gguf.tensor_map.get(n)
                        .with_context(|| format!("embedded MTP tensor not found: {n}"))?;
                    // two arena allocs per tensor, each 16-aligned: packed size + 32 slack.
                    total_bytes += tensor_byte_size(&gguf.tensors[idx]) + 32;
                    total_bytes = (total_bytes + 15) & !15;
                }
            }
            total_bytes += 4096; // alignment headroom, matches the MoE branch

            eprintln!("[mtp] Embedded arena size: {:.1} MB", total_bytes as f64 / 1024.0 / 1024.0);
            let mut arena = DeviceArena::new(gpu, total_bytes)?;
            memtrace_alloc!(scope = "mtp.weights", bytes = total_bytes, device = "gpu");
            let mut file = File::open(gguf_path)?;

            let fc = lq(&names.fc, &mut file, &mut arena)?;
            let enorm = lf(&names.enorm, &mut file, &mut arena)?;
            let hnorm = lf(&names.hnorm, &mut file, &mut arena)?;
            let output_norm = lf(&names.output_norm, &mut file, &mut arena)?;
            let attn_q = lq(&names.attn_q, &mut file, &mut arena)?;
            let attn_k = lq(&names.attn_k, &mut file, &mut arena)?;
            let attn_v = lq(&names.attn_v, &mut file, &mut arena)?;
            let attn_output = lq(&names.attn_output, &mut file, &mut arena)?;
            let attn_q_norm = lf(&names.attn_q_norm, &mut file, &mut arena)?;
            let attn_k_norm = lf(&names.attn_k_norm, &mut file, &mut arena)?;
            let attn_norm = lf(&names.attn_norm, &mut file, &mut arena)?;
            let ffn_norm = lf(&names.ffn_norm, &mut file, &mut arena)?;
            let gate = lq(&ffn_gate_name, &mut file, &mut arena)?;
            let up = lq(&ffn_up_name, &mut file, &mut arena)?;
            let down = lq(&ffn_down_name, &mut file, &mut arena)?;

            // D11: rot-only SOA shadows (non-rotated heads keep None -> unchanged paths).
            let shadow = |nm: &str, f: &mut File, a: &mut DeviceArena|
                -> Result<Option<(DeviceView<u8>, DeviceView<u8>)>, anyhow::Error> {
                if !rotated_soa { return Ok(None); }
                let (_p, s, q) = load_q4_0_soa_only(nm, gguf, f, a)?;
                Ok(Some((s, q)))
            };
            let fc_soa = shadow(&names.fc, &mut file, &mut arena)?;
            let attn_q_soa = shadow(&names.attn_q, &mut file, &mut arena)?;
            let attn_k_soa = shadow(&names.attn_k, &mut file, &mut arena)?;
            let attn_v_soa = shadow(&names.attn_v, &mut file, &mut arena)?;
            let attn_output_soa = shadow(&names.attn_output, &mut file, &mut arena)?;
            let gate_soa = shadow(&ffn_gate_name, &mut file, &mut arena)?;
            let up_soa = shadow(&ffn_up_name, &mut file, &mut arena)?;
            let down_soa = shadow(&ffn_down_name, &mut file, &mut arena)?;

            eprintln!("[mtp] Embedded MTP head loaded: {:.1} MB in {:.2}s (D11 dense SOA={})",
                arena.used() as f64 / 1024.0 / 1024.0, t0.elapsed().as_secs_f64(), rotated_soa);

            return Ok(Self {
                fc, fc_soa,
                enorm, hnorm, output_norm,
                attn_q, attn_k, attn_v, attn_output,
                attn_q_soa, attn_k_soa, attn_v_soa, attn_output_soa,
                attn_q_norm, attn_k_norm, attn_norm, ffn_norm,
                // No router / experts on a dense head — placeholder empty views,
                // never read (all `dequant_matvec_by_dtype` call sites for the
                // MoE stage are gated on `dense_ffn.is_some()`).
                moe_gate_inp: DeviceView::empty(), moe_gate_inp_bf16: None,
                moe_gate_exps: DeviceView::empty(), moe_up_exps: DeviceView::empty(),
                moe_down_exps: DeviceView::empty(),
                moe_gate_exps_soa: None, moe_up_exps_soa: None, moe_down_exps_soa: None,
                moe_gate_shexp: DeviceView::empty(), moe_up_shexp: DeviceView::empty(),
                moe_down_shexp: DeviceView::empty(),
                moe_gate_shexp_soa: None, moe_up_shexp_soa: None, moe_down_shexp_soa: None,
                moe_gate_inp_shexp: DeviceView::empty(),
                fc_dtype, attn_q_dtype, attn_k_dtype, attn_v_dtype, attn_o_dtype,
                gate_exp_dtype: 0, up_exp_dtype: 0, down_exp_dtype: 0,
                dense_ffn: Some(MtpDenseFfn {
                    gate, gate_dtype, up, up_dtype, down, down_dtype,
                    gate_soa, up_soa, down_soa,
                }),
                prefill_wt_f32: MtpPrefillWtF32::default(),
                _arena: arena,
            });
        }

        // MoE branch (20 tensors total: the 12 common + router + routed
        // experts + shared expert). Unchanged from the pre-M2 behaviour.
        let moe_names = MtpEmbeddedMoeNames {
            moe_gate_inp: b("ffn_gate_inp.weight"),
            moe_gate_exps: moe_gate_exps_name,
            moe_up_exps: b("ffn_up_exps.weight"),
            moe_down_exps: b("ffn_down_exps.weight"),
            moe_gate_shexp: b("ffn_gate_shexp.weight"),
            moe_up_shexp: b("ffn_up_shexp.weight"),
            moe_down_shexp: b("ffn_down_shexp.weight"),
            moe_gate_inp_shexp: b("ffn_gate_inp_shexp.weight"),
        };
        let gate_exp_dtype = dt(&moe_names.moe_gate_exps)?;
        let up_exp_dtype = dt(&moe_names.moe_up_exps)?;
        let down_exp_dtype = dt(&moe_names.moe_down_exps)?;
        eprintln!("[mtp] Embedded NextN head at blk.{blk_idx}: MOE FFN, fc dtype={fc_dtype}, \
                   attn q/k/v/o dtype={attn_q_dtype}/{attn_k_dtype}/{attn_v_dtype}/{attn_o_dtype}, \
                   gate/up exp dtype={gate_exp_dtype}, down exp dtype={down_exp_dtype}");

        // Arena sizing: sum the 20 tensors' byte sizes (+ alignment) + the BF16
        // router shadow. No Q4_0 SOA overhead (the embedded head is Q8_0/K-quant;
        // the fast Q4_0-SOA path is inactive, so SOA fields stay None).
        let moe_names_list = [
            &moe_names.moe_gate_inp, &moe_names.moe_gate_exps, &moe_names.moe_up_exps,
            &moe_names.moe_down_exps, &moe_names.moe_gate_shexp, &moe_names.moe_up_shexp,
            &moe_names.moe_down_shexp, &moe_names.moe_gate_inp_shexp,
        ];
        for n in moe_names_list {
            let idx = *gguf.tensor_map.get(n)
                .with_context(|| format!("embedded MTP tensor not found: {n}"))?;
            total_bytes += tensor_byte_size(&gguf.tensors[idx]);
            total_bytes = (total_bytes + 15) & !15;
        }
        // BF16 router shadow ([n_experts, hidden]) + headroom.
        let gi_idx = *gguf.tensor_map.get(&moe_names.moe_gate_inp)
            .context("embedded MTP gate_inp missing")?;
        total_bytes += gguf.tensors[gi_idx].n_elements as usize * 2 + 16 * 1024 + 4096;
        // f32 prefill operands (`MtpPrefillWtF32`) of the Q8_0 fc / attn_q / attn_k / attn_v.
        let prefill_f32_names: [(&String, u32); 4] = [
            (&names.fc, fc_dtype), (&names.attn_q, attn_q_dtype),
            (&names.attn_k, attn_k_dtype), (&names.attn_v, attn_v_dtype),
        ];
        for (n, d) in prefill_f32_names {
            if d == 8 {
                total_bytes += gguf.tensors[gguf.tensor_map[n]].n_elements as usize * 4 + 64;
                total_bytes = (total_bytes + 15) & !15;
            }
        }

        eprintln!("[mtp] Embedded arena size: {:.1} MB", total_bytes as f64 / 1024.0 / 1024.0);
        let mut arena = DeviceArena::new(gpu, total_bytes)?;
        memtrace_alloc!(scope = "mtp.weights", bytes = total_bytes, device = "gpu");
        let mut file = File::open(gguf_path)?;

        // gate_inp / gate_inp_shexp are BF16 in the UD head; load_f32 asserts F32.
        // Widen BF16→F32 on host (lossless), matching the main model's UD router.
        let load_router_f32 = |nm: &str, f: &mut File, a: &mut DeviceArena|
            -> Result<DeviceView<f32>, anyhow::Error> {
            let idx = *gguf.tensor_map.get(nm)
                .with_context(|| format!("embedded MTP tensor not found: {nm}"))?;
            let info = &gguf.tensors[idx];
            let n = info.n_elements as usize;
            let offset = gguf.tensor_data_offset(info);
            f.seek(SeekFrom::Start(offset))?;
            let floats: Vec<f32> = match info.dtype {
                0 => { // F32
                    let mut bytes = vec![0u8; n * 4]; f.read_exact(&mut bytes)?;
                    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0],b[1],b[2],b[3]])).collect()
                }
                30 => { // BF16 → F32 (UD router): widen each u16 to the high 16 bits of an f32
                    let mut bytes = vec![0u8; n * 2]; f.read_exact(&mut bytes)?;
                    bytes.chunks_exact(2)
                        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                        .collect()
                }
                d => anyhow::bail!("embedded MTP router {nm}: unsupported dtype {d} (want F32/BF16)"),
            };
            let view = a.alloc::<f32>(n)?;
            view.copy_from_host(&floats)?;
            Ok(view)
        };

        let fc = lq(&names.fc, &mut file, &mut arena)?;
        let enorm = lf(&names.enorm, &mut file, &mut arena)?;
        let hnorm = lf(&names.hnorm, &mut file, &mut arena)?;
        let output_norm = lf(&names.output_norm, &mut file, &mut arena)?;
        let attn_q = lq(&names.attn_q, &mut file, &mut arena)?;
        let attn_k = lq(&names.attn_k, &mut file, &mut arena)?;
        let attn_v = lq(&names.attn_v, &mut file, &mut arena)?;
        let attn_output = lq(&names.attn_output, &mut file, &mut arena)?;
        let attn_q_norm = lf(&names.attn_q_norm, &mut file, &mut arena)?;
        let attn_k_norm = lf(&names.attn_k_norm, &mut file, &mut arena)?;
        let attn_norm = lf(&names.attn_norm, &mut file, &mut arena)?;
        let ffn_norm = lf(&names.ffn_norm, &mut file, &mut arena)?;
        let moe_gate_inp = load_router_f32(&moe_names.moe_gate_inp, &mut file, &mut arena)?;
        let moe_gate_exps = lq(&moe_names.moe_gate_exps, &mut file, &mut arena)?;
        let moe_up_exps = lq(&moe_names.moe_up_exps, &mut file, &mut arena)?;
        let moe_down_exps = lq(&moe_names.moe_down_exps, &mut file, &mut arena)?;
        let moe_gate_shexp = lq(&moe_names.moe_gate_shexp, &mut file, &mut arena)?;
        let moe_up_shexp = lq(&moe_names.moe_up_shexp, &mut file, &mut arena)?;
        let moe_down_shexp = lq(&moe_names.moe_down_shexp, &mut file, &mut arena)?;
        let moe_gate_inp_shexp = load_router_f32(&moe_names.moe_gate_inp_shexp, &mut file, &mut arena)?;

        let load_prefill_f32 = |nm: &str, dtype: u32, f: &mut File, a: &mut DeviceArena|
            -> Result<Option<DeviceView<f32>>, anyhow::Error> {
            if dtype != 8 { return Ok(None); }
            let info = &gguf.tensors[gguf.tensor_map[nm]];
            let (ncols, nrows) = (info.dims[0] as usize, info.dims[1] as usize);
            let mut bytes = vec![0u8; tensor_byte_size(info)];
            f.seek(SeekFrom::Start(gguf.tensor_data_offset(info)))?;
            f.read_exact(&mut bytes)?;
            let wt = q8_0_to_f32_transposed(&bytes, nrows, ncols)
                .with_context(|| format!("embedded MTP {nm}"))?;
            let view = a.alloc::<f32>(wt.len())?;
            view.copy_from_host(&wt)?;
            Ok(Some(view))
        };
        let prefill_wt_f32 = MtpPrefillWtF32 {
            fc: load_prefill_f32(&names.fc, fc_dtype, &mut file, &mut arena)?,
            attn_q: load_prefill_f32(&names.attn_q, attn_q_dtype, &mut file, &mut arena)?,
            attn_k: load_prefill_f32(&names.attn_k, attn_k_dtype, &mut file, &mut arena)?,
            attn_v: load_prefill_f32(&names.attn_v, attn_v_dtype, &mut file, &mut arena)?,
        };

        eprintln!("[mtp] Embedded MTP head loaded: {:.1} MB in {:.2}s (f32 prefill fc/q/k/v={}/{}/{}/{})",
            arena.used() as f64 / 1024.0 / 1024.0, t0.elapsed().as_secs_f64(),
            prefill_wt_f32.fc.is_some(), prefill_wt_f32.attn_q.is_some(),
            prefill_wt_f32.attn_k.is_some(), prefill_wt_f32.attn_v.is_some());

        Ok(Self {
            fc, fc_soa: None,
            enorm, hnorm, output_norm,
            attn_q, attn_k, attn_v, attn_output,
            attn_q_soa: None, attn_k_soa: None, attn_v_soa: None, attn_output_soa: None,
            attn_q_norm, attn_k_norm, attn_norm, ffn_norm,
            moe_gate_inp, moe_gate_inp_bf16: None,
            moe_gate_exps, moe_up_exps, moe_down_exps,
            moe_gate_exps_soa: None, moe_up_exps_soa: None, moe_down_exps_soa: None,
            moe_gate_shexp, moe_up_shexp, moe_down_shexp,
            moe_gate_shexp_soa: None, moe_up_shexp_soa: None, moe_down_shexp_soa: None,
            moe_gate_inp_shexp,
            // Per-projection dtypes, read from the actual GGUF bytes above —
            // NOT assumed uniform. Fast Q4_0 path stays off unless fc_dtype
            // happens to be Q4_0 (see `fast_draft`'s `fc_dtype == 2` gate).
            fc_dtype, attn_q_dtype, attn_k_dtype, attn_v_dtype, attn_o_dtype,
            gate_exp_dtype, up_exp_dtype, down_exp_dtype,
            dense_ffn: None,
            prefill_wt_f32,
            _arena: arena,
        })
    }
}

/// Embedded NextN tensor names common to BOTH FFN shapes (resolved against
/// `blk.<idx>.*` in the main GGUF).
#[cfg(feature = "sycl")]
struct MtpEmbeddedNames {
    fc: String, enorm: String, hnorm: String, output_norm: String,
    attn_q: String, attn_k: String, attn_v: String, attn_output: String,
    attn_q_norm: String, attn_k_norm: String, attn_norm: String, ffn_norm: String,
}

/// Embedded NextN tensor names specific to the MoE-shaped FFN (Qwen3.6 UD's
/// embedded head, #621). See `MtpDenseFfn` for the dense-FFN counterpart.
#[cfg(feature = "sycl")]
struct MtpEmbeddedMoeNames {
    moe_gate_inp: String, moe_gate_exps: String, moe_up_exps: String, moe_down_exps: String,
    moe_gate_shexp: String, moe_up_shexp: String, moe_down_shexp: String, moe_gate_inp_shexp: String,
}

// ---------------------------------------------------------------------------
// MTP Scratch Buffers + Draft Step
// ---------------------------------------------------------------------------

/// P2.7-b (ADR-12 / PRD Row 2 Option B): MTP KV backing using the
/// engine-wide `shared_mtp_pool`. MTP KV is written/read at
/// `fa_layer_rank=0` against the session's `mtp_block_table` (on
/// `GpuSessionCache`).
///
/// `kv_pos` is the count of filled positions in this session's MTP KV,
/// advanced by `advance_kv_pos` from both the prefill batched write and
/// per-step draft writes.
#[cfg(feature = "sycl")]
pub struct MtpKvBacking {
    pub pool: std::sync::Arc<super::shared_kv_backing::SharedKvBacking>,
    pub kv_pos: usize,
}

/// P2.7-b: side-channel needed by the paged KV writer/reader kernels.
/// Populated by callers that have a `GpuSessionCache` in hand (the
/// engine driver's `run_mtp_speculative`). The values are passed
/// verbatim to the paged FFI.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub struct MtpPagedSideChannel {
    pub block_table_dev: *const i32,
    pub page_size: i32,
    pub n_blocks_per_session: i32,
}

// SAFETY: raw device-side `*const i32` already semantically shared across
// the SYCL in-order queue (same rationale as `SharedKvBacking`'s manual
// impls). Side-channel is only passed across function calls inside the
// driver thread; no true multi-thread aliasing.
#[cfg(feature = "sycl")]
unsafe impl Send for MtpPagedSideChannel {}
#[cfg(feature = "sycl")]
unsafe impl Sync for MtpPagedSideChannel {}

/// 2026-06-02 — N-session variant of `MtpPagedSideChannel` for the
/// batched MTP draft dispatch (`batched_mtp_draft_step_n_sessions`).
/// Each session in the batch has its own paged-KV `block_table_dev`
/// pointer and its own `n_blocks_per_session` (sessions can have
/// different `max_context`); `page_size` is shared across the engine.
///
/// Slice lifetimes are tied to the caller-owned `GpuSessionCache` set
/// — the driver builds the per-session arrays in scratch space and
/// passes them in the same scheduler tick the kernels consume them.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub struct MtpPagedSideChannelBatched<'a> {
    /// `block_tables_dev[i]` is the device-resident block-table pointer
    /// for session i. Must have length `N` matching the slot/scratch
    /// arrays the batched entry takes.
    pub block_tables_dev: &'a [*const i32],
    pub page_size: i32,
    /// `n_blocks_per_session[i]` — paged KV blocks for session i.
    /// Allowed to vary across sessions.
    pub n_blocks_per_session: &'a [i32],
}

// SAFETY: same rationale as MtpPagedSideChannel — slice of raw device
// pointers, no true multi-thread aliasing during a driver-thread
// scheduler tick.
#[cfg(feature = "sycl")]
unsafe impl<'a> Send for MtpPagedSideChannelBatched<'a> {}
#[cfg(feature = "sycl")]
unsafe impl<'a> Sync for MtpPagedSideChannelBatched<'a> {}

/// Attention input descriptor returned by `MtpKvBacking::attention_inputs`.
#[cfg(feature = "sycl")]
pub struct MtpAttentionInputs {
    pub k_pool_ptr: *const u16,
    pub v_pool_ptr: *const u16,
    pub block_table_dev: *const i32,
    pub page_size: i32,
    pub n_blocks_per_session: i32,
    pub fa_layer_rank: i32,
}

#[cfg(feature = "sycl")]
impl MtpKvBacking {
    #[inline]
    pub fn kv_pos(&self) -> usize {
        self.kv_pos
    }

    #[inline]
    pub fn set_kv_pos(&mut self, p: usize) {
        self.kv_pos = p;
    }

    #[inline]
    pub fn advance_kv_pos(&mut self, delta: usize) {
        self.kv_pos += delta;
    }

    /// Single-token K write at absolute position `pos`. Scatters through
    /// `block_table_dev` into `shared_mtp_pool.k[0]`.
    ///
    /// # Safety
    /// `k_src` must be a valid device pointer to `kv_stride` f32 values;
    /// `block_table_dev` + `n_blocks_per_session` + `page_size` must cover
    /// `pos` (caller extends the block_table before calling).
    pub unsafe fn write_k_single(
        &mut self,
        k_src: *const f32,
        pos: i32,
        kv_stride: i32,
        block_table_dev: Option<*const i32>,
        n_blocks_per_session: i32,
        page_size: i32,
    ) -> i32 {
        use laiath_kernels::elementwise_q4_0 as elementwise;
        let Some(bt) = block_table_dev else {
            eprintln!("[LAIATH BUG] write_k_single: Paged backing but block_table_dev=None (pos={pos})");
            return -1;
        };
        elementwise::laiath_kv_write_pos_bf16_paged(
            self.pool.k_mut_ptr(0),
            bt, 0, n_blocks_per_session, page_size,
            pos, kv_stride, k_src,
        )
    }

    /// Single-token V write. See `write_k_single`.
    pub unsafe fn write_v_single(
        &mut self,
        v_src: *const f32,
        pos: i32,
        kv_stride: i32,
        block_table_dev: Option<*const i32>,
        n_blocks_per_session: i32,
        page_size: i32,
    ) -> i32 {
        use laiath_kernels::elementwise_q4_0 as elementwise;
        let Some(bt) = block_table_dev else {
            eprintln!("[LAIATH BUG] write_v_single: Paged backing but block_table_dev=None (pos={pos})");
            return -1;
        };
        elementwise::laiath_kv_write_pos_bf16_paged(
            self.pool.v_mut_ptr(0),
            bt, 0, n_blocks_per_session, page_size,
            pos, kv_stride, v_src,
        )
    }

    /// Batched K write covering positions `[base_pos..base_pos+m)`.
    pub unsafe fn write_k_batched(
        &mut self,
        k_src: *const f32,
        base_pos: i32,
        kv_stride: i32,
        m: i32,
        block_table_dev: Option<*const i32>,
        n_blocks_per_session: i32,
        page_size: i32,
    ) -> i32 {
        use laiath_kernels::elementwise_q4_0 as elementwise;
        let Some(bt) = block_table_dev else {
            eprintln!("[LAIATH BUG] write_k_batched: Paged backing but block_table_dev=None (base_pos={base_pos}, m={m})");
            return -1;
        };
        elementwise::laiath_kv_write_pos_bf16_paged_m(
            self.pool.k_mut_ptr(0),
            bt, 0, n_blocks_per_session, page_size,
            base_pos, kv_stride, m, k_src,
        )
    }

    /// Batched V write.
    pub unsafe fn write_v_batched(
        &mut self,
        v_src: *const f32,
        base_pos: i32,
        kv_stride: i32,
        m: i32,
        block_table_dev: Option<*const i32>,
        n_blocks_per_session: i32,
        page_size: i32,
    ) -> i32 {
        use laiath_kernels::elementwise_q4_0 as elementwise;
        let Some(bt) = block_table_dev else {
            eprintln!("[LAIATH BUG] write_v_batched: Paged backing but block_table_dev=None (base_pos={base_pos}, m={m})");
            return -1;
        };
        elementwise::laiath_kv_write_pos_bf16_paged_m(
            self.pool.v_mut_ptr(0),
            bt, 0, n_blocks_per_session, page_size,
            base_pos, kv_stride, m, v_src,
        )
    }

    /// Attention read descriptor.
    ///
    /// Panics if `block_table_dev` is `None` — this indicates a caller
    /// wiring bug (paged MTP backing must always receive the side-channel).
    pub fn attention_inputs(
        &self,
        block_table_dev: Option<*const i32>,
        page_size: i32,
        n_blocks_per_session: i32,
    ) -> MtpAttentionInputs {
        MtpAttentionInputs {
            k_pool_ptr: self.pool.k_ptr(0),
            v_pool_ptr: self.pool.v_ptr(0),
            block_table_dev: block_table_dev
                .expect("MtpKvBacking attention_inputs requires block_table_dev"),
            page_size,
            n_blocks_per_session,
            fa_layer_rank: 0,
        }
    }
}

/// GPU scratch buffers for the Qwen35Moe-arch MTP head forward pass.
///
/// Peer of [`super::drafts::gemma4_mtp::MtpScratchBuffersGemma4`]. Both are
/// per-arch concrete types behind the (forthcoming) `MtpScratch` trait
/// introduced in PR-3 of the peer-arch decompose epic (issue #643).
#[cfg(feature = "sycl")]
pub struct MtpScratchBuffersQwen35Moe {
    pub concat: laiath_kernels::gpu::DeviceBuffer<f32>,    // [mtp_fc_input_dim] = [4096]
    pub fc_out: laiath_kernels::gpu::DeviceBuffer<f32>,    // [hidden_size] = [2048]
    pub normed: laiath_kernels::gpu::DeviceBuffer<f32>,    // [hidden_size]
    /// Rotated copy of `normed` feeding a Hadamard-rotated trunk's dtype-143 LM head.
    pub rot: laiath_kernels::gpu::DeviceBuffer<f32>,       // [hidden_size]
    /// bf16 shadow of `normed`. Populated after each RMS norm and used by the
    /// fast-path bf16in projections (Q/K/V/attn_output/MoE experts/shared).
    /// Skipped when the MTP weights aren't Q4_0 SOA-ready (fallback to f32).
    pub normed_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>, // [hidden_size]
    pub hidden: laiath_kernels::gpu::DeviceBuffer<f32>,    // [hidden_size]
    /// Device buffer for on-GPU argmax results. Sized for up to 8 chained
    /// draft steps (Qwen3.6 MTP max k); host reads all slots in ONE D→H at
    /// the end of the k-step loop. Slot 0 is also used by single-step paths.
    pub argmax_out: laiath_kernels::gpu::DeviceBuffer<i32>, // [8]
    // FA decoder scratch (reusing same pattern as main model)
    pub q_gate: laiath_kernels::gpu::DeviceBuffer<f32>,    // [n_heads * head_dim * 2] = [8192]
    pub q: laiath_kernels::gpu::DeviceBuffer<f32>,         // [n_heads * head_dim]
    pub k: laiath_kernels::gpu::DeviceBuffer<f32>,         // [n_kv * head_dim]
    pub v: laiath_kernels::gpu::DeviceBuffer<f32>,         // [n_kv * head_dim]
    pub gate: laiath_kernels::gpu::DeviceBuffer<f32>,      // [n_heads * head_dim]
    pub attn_out: laiath_kernels::gpu::DeviceBuffer<f32>,  // [n_heads * head_dim]
    pub ffn_normed: laiath_kernels::gpu::DeviceBuffer<f32>,// [hidden_size]
    /// bf16 shadow of `ffn_normed` for fast-path MoE router + expert matvecs.
    pub ffn_normed_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>, // [max(hidden_size, n_heads*head_dim)]
    // MoE scratch
    pub router_logits: laiath_kernels::gpu::DeviceBuffer<f32>, // [n_experts]
    pub top_k_indices: laiath_kernels::gpu::DeviceBuffer<i32>, // [n_experts_used]
    pub top_k_weights: laiath_kernels::gpu::DeviceBuffer<f32>, // [n_experts_used]
    pub moe_accum: laiath_kernels::gpu::DeviceBuffer<f32>,     // [hidden_size]
    /// bf16 accumulator for `laiath_moe_fused` seq=1 fast path. Produced
    /// by the fused kernel's bf16 batched-accum + shared-expert epilogue,
    /// then synced back into `moe_accum` (f32) for the downstream residual.
    pub moe_accum_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>, // [hidden_size]
    pub expert_gate: laiath_kernels::gpu::DeviceBuffer<f32>,   // [intermediate]
    pub expert_up: laiath_kernels::gpu::DeviceBuffer<f32>,     // [intermediate]
    pub expert_act: laiath_kernels::gpu::DeviceBuffer<f32>,    // [intermediate]
    /// D11: bf16 shadow of `expert_act` (dense-FFN down input). Only on a Qwen35Dense
    /// scratch with bf16 activations; `None` keeps the dense solo path on the f32 route.
    pub expert_act_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>, // [max(intermediate, 2*hidden_size)]
    /// D11: solo n=1 `_n_sessions` pointer arrays, uploaded once in `alloc`:
    /// [ffn_normed_bf16, expert_gate, ffn_normed_bf16, expert_up, expert_act_bf16, moe_accum,
    ///  expert_act_bf16 (concat bf16), hidden, normed_bf16, q_gate, normed_bf16, k,
    ///  normed_bf16, v, ffn_normed_bf16, normed] (slots 6..16: solo mirror of Phase A).
    pub dffn_solo_ptrs: Option<laiath_kernels::gpu::DeviceBuffer<u64>>,
    pub expert_down: laiath_kernels::gpu::DeviceBuffer<f32>,   // [hidden_size]
    pub shared_gate: laiath_kernels::gpu::DeviceBuffer<f32>,   // [intermediate]
    pub shared_up: laiath_kernels::gpu::DeviceBuffer<f32>,     // [intermediate]
    pub shared_act: laiath_kernels::gpu::DeviceBuffer<f32>,    // [intermediate]
    pub shared_down: laiath_kernels::gpu::DeviceBuffer<f32>,   // [hidden_size]
    pub shared_scalar: laiath_kernels::gpu::DeviceBuffer<f32>, // [1]
    // Logits + position
    pub logits: laiath_kernels::gpu::DeviceBuffer<f32>,        // [vocab_size]
    pub positions: laiath_kernels::gpu::DeviceBuffer<i32>,     // [1]
    /// Persistent host-side scratch for async H→D transfers. Must outlive
    /// the submitted memcpy — keep these as fields so the source buffer
    /// survives beyond the async call's submit-and-return.
    pub pos_host_scratch: Vec<i32>,
    pub hidden_host_scratch: Vec<f32>,  // [hidden_size] — for step 0 `last_hidden`
    pub normed_host_scratch: Vec<f32>,  // [hidden_size] — for step 0 embedding upload
    pub preload_tok_host: Vec<i32>,     // [1] — staged `last_confirmed` for chained step 0
    // MTP KV cache (1 FA layer). Stored as bf16 so the draft step attention
    // can use laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged (same
    // kernel as main-model AR decode). Backed by the engine-wide shared paged
    // pool; call sites go through writer/reader methods on `MtpKvBacking`.
    pub kv: MtpKvBacking,
    // Chunked SDP partials (mirrors main ScratchBuffers layout).
    pub sdp_part_out: laiath_kernels::gpu::DeviceBuffer<f32>,
    pub sdp_part_max: laiath_kernels::gpu::DeviceBuffer<f32>,
    pub sdp_part_lse: laiath_kernels::gpu::DeviceBuffer<f32>,

    // Batched-prefill scratch (M up to max_context-1). Lazily allocated at
    // the start of every MTP prefill call and released (explicit gpu.sync()
    // + drop) at the end, so the ~750 MB at max_ctx=9000 is OUT of scope
    // during AR prefill / decode. Prior revision allocated these once at
    // MTP head init and kept them resident forever — blowing peak GPU mem.
    //
    // The earlier stall-on-free hazard (sycl::free racing in-flight kernels)
    // is handled by calling gpu.sync() before drop — same pattern AR prefill
    // uses when it drops its own ScratchBuffers at function exit.
    pub bp_hidden_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_embed_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_enormed_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_hnormed_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_concat_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_fc_out_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_attn_normed_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_qg_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_q_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_gate_m: laiath_kernels::gpu::DeviceBuffer<f32>,         // [1, n_heads*head_dim] — tiny, always-alive trash slot
    pub bp_k_proj_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_v_proj_m: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub bp_pos_m: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,
    pub bp_capacity: usize,                                        // cap (tokens) of the currently-acquired bp_* scratch — always the requested cap (P2/P3: acquire_bp_scratch never reduces it); init'd to max_context before first acquire
    /// Whether the currently-resident bp_* buffers are non-owning overlay
    /// borrows into `main_scratch`'s contiguous arena (its f32 region, see
    /// `ScratchBuffers::mtp_bp_region`) rather than real `gpu.alloc`s —
    /// pre-P2 they borrowed the individual GDN donor buffers instead. Set
    /// by `acquire_bp_scratch`, read by
    /// `release_bp_scratch` so its memtrace_free byte count stays symmetric
    /// with what acquire actually counted as allocated (0 on the overlay
    /// path, since nothing new was allocated there).
    pub bp_overlay: bool,
    /// Vision-support epic Gap B: the main model's `session.mrope_position_delta`
    /// for the in-flight request, mirrored here so the MTP draft head's RoPE
    /// position (which only ever reads its own private `kv.kv_pos()`, never the
    /// main session) can stay aligned with the main model's M-RoPE axis after an
    /// image prefill shifted `session.pos` semantics. `0` for every text-only
    /// request (the overwhelming majority), which makes every RoPE position
    /// below bit-identical to before this field existed (regression guard).
    /// Set by the caller (`generate.rs`) right after cold-prefill returns;
    /// reset to `0` alongside `kv.set_kv_pos(0)` at the start of each new
    /// request.
    pub mrope_delta: i64,
}

/// FFN width the MTP head's `expert_*` / `shared_*` scratch is sized to and
/// its FFN matvecs are dispatched with. ADR-008 M5: on `Qwen35Dense`,
/// `moe.intermediate_size` is ADR-007's placeholder `1` (no routed experts
/// exist) and the real dense-FFN width lives in `moe.shared_intermediate`
/// (synthesized from `feed_forward_length` in `ModelConfig::from_gguf`,
/// mirroring `dense_mlp.rs`'s own dense-arm read of the same field). Reading
/// the placeholder would under-allocate by 17408x — a silent OOB, not a panic
/// (ADR-008 §2.1 R8). Every allocation site and every dispatch site MUST go
/// through this function so the two can never disagree.
#[cfg(feature = "sycl")]
fn mtp_ffn_intermediate(config: &crate::model::config::ModelConfig) -> usize {
    let moe = config.moe();
    match config.arch_tag() {
        crate::model::config::ModelArch::Qwen35Dense => moe.shared_intermediate,
        _ => moe.intermediate_size,
    }
}

/// Lengths (u16 elements) of `ffn_normed_bf16` (receives `h` and `o_dim` writes)
/// and `expert_act_bf16` (receives `intermediate` and the `2h` FC mirror write).
fn mtp_bf16_scratch_lens(h: usize, o_dim: usize, intermediate: usize) -> (usize, usize) {
    (h.max(o_dim), intermediate.max(2 * h))
}

#[cfg(feature = "sycl")]
impl MtpScratchBuffersQwen35Moe {
    /// Allocate MTP scratch. The KV cache lives in the shared paged pool
    /// (ADR-12 Q1) referenced by `mtp_backing`.
    pub fn alloc(
        gpu: &GpuDevice,
        weights: &super::weights::ModelWeights,
        max_context: usize,
        mtp_backing: std::sync::Arc<super::shared_kv_backing::SharedKvBacking>,
    ) -> Result<Self, anyhow::Error> {
        let h = weights.hidden_size;
        let fc_in = h * 2; // mtp_fc_input_dim = hidden_size * 2
        // MTP decoder uses main model FA dimensions (Q+gate interleaved)
        let n_heads = weights.n_heads;
        let n_kv = weights.n_kv_heads;
        let head_dim = weights.head_dim;
        // MTP's MoE topology matches the main model's (qwen35moe / qwen36 hybrid).
        // Drive these from ModelConfig rather than hardcoding so new models with
        // different expert counts pick up automatically.
        let moe = weights.config.moe();
        let n_experts = moe.n_experts;
        let n_used = moe.n_experts_used;
        let intermediate = mtp_ffn_intermediate(&weights.config);

        // bf16 shadows for the fast-path draft are always allocated — cheap
        // (2 KiB each) and the fast path runtime-checks Q4_0 SOA before using
        // them. The kernels that need bf16 input (Q/K/V/attn_output + MoE
        // router + expert matvecs) read from these; f32 ffn_normed/normed
        // remain for the attention/residual/MoE-interior math.
        let bf16_enabled = super::bf16_act::is_enabled();
        let normed_bf16 = if bf16_enabled { Some(gpu.alloc::<u16>(h)?) } else { None };
        let o_dim = n_heads * head_dim;
        let (ffn_nb_len, act_bf16_len) = mtp_bf16_scratch_lens(h, o_dim, intermediate);
        let ffn_normed_bf16 = if bf16_enabled { Some(gpu.alloc::<u16>(ffn_nb_len)?) } else { None };
        let moe_accum_bf16 = if bf16_enabled { Some(gpu.alloc::<u16>(h)?) } else { None };

        // D11: dense-FFN bf16 act shadow + solo pointer array (Qwen35Dense only).
        let dense_arch = matches!(
            weights.config.arch_tag(),
            crate::model::config::ModelArch::Qwen35Dense
        );
        let expert_gate = gpu.alloc::<f32>(intermediate)?;
        let expert_up = gpu.alloc::<f32>(intermediate)?;
        let moe_accum = gpu.alloc::<f32>(h)?;
        let expert_act_bf16 = if bf16_enabled && dense_arch {
            Some(gpu.alloc::<u16>(act_bf16_len)?)
        } else {
            None
        };
        // Hoisted so the solo n=1 FC/QG/K/V/O pointer slots below can name them.
        let normed = gpu.alloc::<f32>(h)?;
        let hidden = gpu.alloc::<f32>(h)?;
        let q_gate = gpu.alloc::<f32>(n_heads * head_dim * 2)?;
        let k = gpu.alloc::<f32>(n_kv * head_dim)?;
        let v = gpu.alloc::<f32>(n_kv * head_dim)?;
        let dffn_solo_ptrs = match (&expert_act_bf16, &ffn_normed_bf16, &normed_bf16) {
            (Some(ab), Some(fnb), Some(nb)) => {
                let p = gpu.alloc::<u64>(16)?;
                p.copy_from_host(&[
                    fnb.as_ptr() as u64, expert_gate.as_ptr() as u64,
                    fnb.as_ptr() as u64, expert_up.as_ptr() as u64,
                    ab.as_ptr() as u64, moe_accum.as_ptr() as u64,
                    // DRAFTEQ (V05): solo mirror of Phase A FC/QG/K/V/O (n=1).
                    ab.as_ptr() as u64, hidden.as_ptr() as u64,
                    nb.as_ptr() as u64, q_gate.as_ptr() as u64,
                    nb.as_ptr() as u64, k.as_ptr() as u64,
                    nb.as_ptr() as u64, v.as_ptr() as u64,
                    fnb.as_ptr() as u64, normed.as_ptr() as u64,
                ])?;
                Some(p)
            }
            _ => None,
        };

        Ok(Self {
            concat: gpu.alloc(fc_in)?,
            fc_out: gpu.alloc(h)?,
            normed,
            rot: gpu.alloc(h)?,
            normed_bf16,
            hidden,
            argmax_out: gpu.alloc(8)?,
            q_gate,
            q: gpu.alloc(n_heads * head_dim)?,
            k,
            v,
            gate: gpu.alloc(n_heads * head_dim)?,
            attn_out: gpu.alloc(n_heads * head_dim)?,
            ffn_normed: gpu.alloc(h)?,
            ffn_normed_bf16,
            router_logits: gpu.alloc(n_experts)?,
            top_k_indices: gpu.alloc(n_used)?,
            top_k_weights: gpu.alloc(n_used)?,
            moe_accum,
            moe_accum_bf16,
            expert_gate,
            expert_up,
            expert_act: gpu.alloc(intermediate)?,
            expert_act_bf16,
            dffn_solo_ptrs,
            expert_down: gpu.alloc(h)?,
            shared_gate: gpu.alloc(intermediate)?,
            shared_up: gpu.alloc(intermediate)?,
            shared_act: gpu.alloc(intermediate)?,
            shared_down: gpu.alloc(h)?,
            shared_scalar: gpu.alloc(1)?,
            logits: gpu.alloc(weights.vocab_size)?,
            positions: gpu.alloc(1)?,
            pos_host_scratch: vec![0i32; 1],
            hidden_host_scratch: vec![0.0f32; h],
            normed_host_scratch: vec![0.0f32; h],
            preload_tok_host: vec![0i32; 1],
            kv: MtpKvBacking {
                pool: mtp_backing,
                kv_pos: 0,
            },
            // SDP chunked partials: 64 chunks × seq_q × n_heads × head_dim
            // for out, × n_heads for max/lse. Matches main ScratchBuffers.
            // SDP_MAX_SEQ_Q = 8 (draft never exceeds that).
            sdp_part_out: gpu.alloc(64 * 8 * n_heads * head_dim)?,
            sdp_part_max: gpu.alloc(64 * 8 * n_heads)?,
            sdp_part_lse: gpu.alloc(64 * 8 * n_heads)?,

            // bp_* scratch is lazily allocated on first MTP prefill call and
            // released at call end — out of scope during AR prefill / decode.
            bp_hidden_m: None,
            bp_embed_m: None,
            bp_enormed_m: None,
            bp_hnormed_m: None,
            bp_concat_m: None,
            bp_fc_out_m: None,
            bp_attn_normed_m: None,
            bp_qg_m: None,
            bp_q_m: None,
            // gate slot is tiny (4 KB) and kept always-resident to avoid a
            // per-call alloc; interleaved-split writes here but MTP prefill
            // never reads it back.
            bp_gate_m: gpu.alloc(n_heads * head_dim)?,
            bp_k_proj_m: None,
            bp_v_proj_m: None,
            bp_pos_m: None,
            bp_capacity: max_context,
            bp_overlay: false,
            mrope_delta: 0,
        })
    }

    /// Allocate all bp_* scratch sized for `needed` positions. Called at
    /// the start of `mtp_prefill_soa_batched`.
    ///
    /// `cap` is now ALWAYS `needed` — this function never reduces it. Prior
    /// to the P2/P3 MTP-scratch-sizing fix (see
    /// `decision 009-unified-prefill-scratch-arena`), the overlay
    /// path derived a conservative `donor_cap` from 6 UNRELATED main-model
    /// GDN donor buffers and clamped MTP's own requested `cap` DOWN to it
    /// when it fell short (forcing more, smaller chunks) — a "patch" the
    /// user rejected: MTP's own scratch should be sized correctly/big-enough
    /// from its own true requirement (`mtp_bp_layout`) from the start, not
    /// worked around by shrinking the request to fit an unrelated donor's
    /// leftover capacity. The overlay now borrows from `main_scratch`'s
    /// contiguous arena (`ScratchBuffers::mtp_bp_region`), which
    /// `alloc_soa_opt`'s `mtp_bp_reserve` parameter has already widened (at
    /// the ONE chunked-prefill call site, `forward/qwen/prefill.rs`) to fit
    /// MTP's full `mtp_bp_layout(..., cap).bytes` — so the overlay either
    /// fits at the FULL requested cap, or (region absent/too-small — should
    /// not happen when `mtp_bp_reserve` was threaded correctly; the
    /// `debug_assert!` below exists to catch a wiring regression) falls
    /// through to the unchanged owning-allocation fallback, ALSO at the
    /// full requested cap. Either way the caller's chunk-sizing loop no
    /// longer needs to re-derive `cap` from this function's return value —
    /// it is kept as `Ok(cap)` (always == `needed`) rather than restructured
    /// to `Result<()>`, to avoid touching every call site for a value that
    /// can no longer change.
    pub fn acquire_bp_scratch(
        &mut self,
        gpu: &GpuDevice,
        weights: &super::weights::ModelWeights,
        needed: usize,
        // Stage 2 (Change B) / P2-P3 (MTP-scratch unified arena): main-model
        // scratch whose f32-region arena is 100% dead during MTP prefill (it
        // runs strictly AFTER the whole main prefill). When present and its
        // arena's f32-region capacity (`mtp_bp_region`) fits MTP's own
        // `mtp_bp_layout`, the 12 bp_* scratch buffers become NON-OWNING
        // `borrow_bytes` aliases into that arena instead of fresh
        // `gpu.alloc` (memory-neutral when the caller threaded
        // `mtp_bp_reserve` through `alloc_soa_opt`). Byte-identical owning
        // fallback otherwise.
        main_scratch: Option<&crate::model::forward::ScratchBuffers>,
    ) -> Result<usize, anyhow::Error> {
        if self.bp_hidden_m.is_some() { return Ok(self.bp_capacity); }
        let h = weights.hidden_size;
        let n_heads = weights.n_heads;
        let n_kv = weights.n_kv_heads;
        let head_dim = weights.head_dim;
        let cap = needed;

        // Overlay gate. Active ONLY when a borrowable main scratch is
        // present AND its arena's f32-region capacity is >= MTP's own
        // full-cap layout size. `mtp_bp_layout` mirrors the owning fallback
        // below exactly (12 sub-regions, 4096B-aligned offsets).
        let overlay_enabled = std::env::var("LAIATH_MTP_OVERLAY")
            .ok().as_deref() != Some("0");
        let layout = crate::model::scratch::mtp_bp_layout_for_weights(weights, cap);
        let region = main_scratch.and_then(|sc| sc.mtp_bp_region());
        let overlay = overlay_enabled
            && region.is_some_and(|(_, phase_bytes)| layout.bytes <= phase_bytes);

        if overlay {
            use laiath_kernels::gpu::DeviceBuffer;
            // `layout.bytes <= phase_bytes` needs no assert here — it IS
            // the `overlay` gate condition just above.
            let (arena, _) = region.expect("checked Some above");
            // Every `mtp_bp_layout` sub-region offset is padded to a 4096B
            // boundary (see `scratch.rs::align4096`'s doc comment) on the
            // assumption that `arena`'s own base address (this owning
            // `gpu.alloc` USM allocation) is itself >= 4096B aligned — check
            // that assumption directly rather than trusting it silently.
            debug_assert_eq!(
                (arena.as_ptr() as usize) % 4096, 0,
                "mtp_bp_region arena base {:p} is not 4096B-aligned — \
                 align4096's sub-region padding assumption is violated",
                arena.as_ptr(),
            );
            // Per-carve `off[i] + region_i_bytes <= phase_bytes` bound is
            // NOT re-checked per borrow below: `mtp_bp_layout` builds `off`
            // via a strictly monotonic running `cursor` (each `off[i+1] =
            // off[i] + align4096(elems[i]*4)`, terminating at `off[11] +
            // align4096(elems[11]*4) == layout.bytes`), so the `overlay`
            // gate's `layout.bytes <= phase_bytes` check already implies
            // every sub-region ends at or before `phase_bytes` — see
            // `scratch.rs::mtp_bp_layout`.
            self.bp_hidden_m      = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[0],  cap * h));
            self.bp_embed_m       = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[1],  cap * h));
            self.bp_enormed_m     = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[2],  cap * h));
            self.bp_hnormed_m     = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[3],  cap * h));
            self.bp_concat_m      = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[4],  cap * (h * 2)));
            self.bp_fc_out_m      = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[5],  cap * h));
            self.bp_attn_normed_m = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[6],  cap * h));
            self.bp_qg_m          = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[7],  cap * n_heads * head_dim * 2));
            self.bp_q_m           = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[8],  cap * n_heads * head_dim));
            self.bp_k_proj_m      = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[9],  cap * n_kv * head_dim));
            self.bp_v_proj_m      = Some(DeviceBuffer::<f32>::borrow_bytes(arena, layout.off[10], cap * n_kv * head_dim));
            self.bp_pos_m         = Some(DeviceBuffer::<i32>::borrow_bytes(arena, layout.off[11], cap));
            self.bp_overlay = true;
            self.bp_capacity = cap;
            memtrace_alloc!(scope = "mtp.bp_scratch.overlay", bytes = 0, device = "gpu");
            return Ok(cap);
        }
        // Overlay not taken: either no main_scratch, LAIATH_MTP_OVERLAY=0,
        // or (should not happen when `mtp_bp_reserve` was threaded correctly
        // by the caller) the arena's f32-region capacity fell short of
        // MTP's own full-cap layout — surface that wiring regression in
        // debug builds, then fall through to the unchanged owning path
        // below at the FULL requested `cap` (never reduced).
        //
        // `overlay_enabled` guard: with LAIATH_MTP_OVERLAY=0 the caller may
        // legitimately have skipped threading `mtp_bp_reserve` (or an arena
        // exists only because LAIATH_GDN_PREFILL_BF16 turned it on), so a
        // too-small region is expected there, not a wiring bug.
        if let (true, Some((_, phase_bytes))) = (overlay_enabled, region) {
            debug_assert!(
                layout.bytes <= phase_bytes,
                "mtp_bp_reserve mis-threaded: main_scratch arena present but \
                 too small for MTP's own layout (need {} have {}); falling \
                 back to owning allocation at the full requested cap",
                layout.bytes, phase_bytes,
            );
        }

        // Allocate into locals first: if any `gpu.alloc` fails part-way (the
        // realistic case here is device OOM), the already-allocated locals drop
        // and free. Assigning directly into `self` would leave a partial set
        // resident with no `release_bp_scratch` call on the `?` path, and the
        // `bp_hidden_m.is_some()` early-return above would then hand the next
        // request stale, wrongly-sized buffers.
        let hidden      = gpu.alloc(cap * h)?;
        let embed       = gpu.alloc(cap * h)?;
        let enormed     = gpu.alloc(cap * h)?;
        let hnormed     = gpu.alloc(cap * h)?;
        let concat      = gpu.alloc(cap * (h * 2))?;
        let fc_out      = gpu.alloc(cap * h)?;
        let attn_normed = gpu.alloc(cap * h)?;
        let qg          = gpu.alloc(cap * n_heads * head_dim * 2)?;
        let q           = gpu.alloc(cap * n_heads * head_dim)?;
        let k_proj      = gpu.alloc(cap * n_kv * head_dim)?;
        let v_proj      = gpu.alloc(cap * n_kv * head_dim)?;
        let pos         = gpu.alloc(cap)?;
        self.bp_hidden_m      = Some(hidden);
        self.bp_embed_m       = Some(embed);
        self.bp_enormed_m     = Some(enormed);
        self.bp_hnormed_m     = Some(hnormed);
        self.bp_concat_m      = Some(concat);
        self.bp_fc_out_m      = Some(fc_out);
        self.bp_attn_normed_m = Some(attn_normed);
        self.bp_qg_m          = Some(qg);
        self.bp_q_m           = Some(q);
        self.bp_k_proj_m      = Some(k_proj);
        self.bp_v_proj_m      = Some(v_proj);
        self.bp_pos_m         = Some(pos);
        self.bp_overlay = false;
        self.bp_capacity = cap;
        // memtrace: total f32 elements allocated above.
        let _bp_total_elems: usize = 7 * cap * h  // hidden, embed, enormed, hnormed, fc_out, attn_normed + concat(2h)
            + cap * (h * 2)  // concat is 2h but already counted: 6*h + 2h = recount
            + cap * n_heads * head_dim * 2 // qg
            + cap * n_heads * head_dim     // q
            + cap * n_kv * head_dim        // k_proj
            + cap * n_kv * head_dim        // v_proj
            + cap;                         // pos
        // Correction: hidden(h) + embed(h) + enormed(h) + hnormed(h) + concat(2h) + fc_out(h) + attn_normed(h) = 8h
        let _bp_total_elems_corrected: usize = cap * (8 * h + n_heads * head_dim * 3 + n_kv * head_dim * 2 + 1);
        memtrace_alloc!(scope = "mtp.bp_scratch", bytes = _bp_total_elems_corrected * 4, device = "gpu");
        Ok(cap)
    }

    /// Drop all bp_* scratch after synchronising the GPU queue. Must be
    /// called before any allocator returns those bytes to the OS — the
    /// earlier stall-on-free hazard was sycl::free racing in-flight kernels.
    pub fn release_bp_scratch(&mut self, gpu: &GpuDevice) {
        // Compute freed bytes before dropping buffers. On the overlay path
        // the bp_* buffers are non-owning borrows into main_scratch's arena
        // f32 region — acquire counted 0 bytes allocated for them
        // (see the `mtp.bp_scratch.overlay` memtrace_alloc above), so free
        // must symmetrically report 0 here rather than the full owning-path
        // byte total.
        let _freed: usize = if self.bp_overlay {
            0
        } else {
            let f32_bufs: usize = [
                &self.bp_hidden_m, &self.bp_embed_m, &self.bp_enormed_m,
                &self.bp_hnormed_m, &self.bp_concat_m, &self.bp_fc_out_m,
                &self.bp_attn_normed_m, &self.bp_qg_m, &self.bp_q_m,
                &self.bp_k_proj_m, &self.bp_v_proj_m,
            ].iter().map(|b| b.as_ref().map_or(0, |buf| buf.len() * 4)).sum();
            let i32_bufs: usize = self.bp_pos_m.as_ref().map_or(0, |buf| buf.len() * 4);
            f32_bufs + i32_bufs
        };
        memtrace_free!(scope = "mtp.bp_scratch", bytes = _freed, device = "gpu");
        gpu.sync();
        self.bp_hidden_m = None;
        self.bp_embed_m = None;
        self.bp_enormed_m = None;
        self.bp_hnormed_m = None;
        self.bp_concat_m = None;
        self.bp_fc_out_m = None;
        self.bp_attn_normed_m = None;
        self.bp_qg_m = None;
        self.bp_q_m = None;
        self.bp_k_proj_m = None;
        self.bp_v_proj_m = None;
        self.bp_pos_m = None;
    }
}

/// Result of a single MTP draft step.
///
/// Hot-path drafting never downloads logits (argmax is on-device) and never
/// materializes `hidden_state` on the host — instead, the post-output_norm
/// hidden stays in `buf.normed`, and the next `mtp_draft_step` is called with
/// `prev_hidden=None` to re-use it directly. The `hidden_state` field is
/// `Some` only when callers explicitly need host-side hidden (MTP prefill
/// seeding the bonus hidden for spec-decode next round).
#[cfg(feature = "sycl")]
pub struct MtpDraftResultSoa {
    /// Draft token ID (argmax of draft logits).
    pub token_id: u32,
    /// Draft logits [vocab_size] — only populated when `LAIATH_MTP_DEBUG` is
    /// set; hot path skips the 1 MB D→H copy and leaves this empty.
    pub logits: Vec<f32>,
    /// MTP post-output_norm hidden state [hidden_size]. `None` on the hot
    /// path (stays on-device in `buf.normed`); `Some` when explicitly
    /// requested or during prefill.
    pub hidden_state: Option<Vec<f32>>,
}

/// Batched MTP prefill: builds MTP KV cache in chunks of
/// `LAIATH_PREFILL_CHUNK_SIZE` (default 512) to bound bp_scratch memory.
///
/// Scope reduction: MTP prefill only needs the KV cache built. Attention
/// output, MoE, residual, ffn_norm, output_norm, and LM-head are ALL
/// discarded (the predicted tokens aren't consumed). So the batched path
/// implements only: embed_lookup (host bulk) → enorm + hnorm (batched
/// rms_norm) → concat halves → FC projection (batched) → attn_norm (batched)
/// → Q+gate, K, V projections (batched) → interleaved Q extraction (M-loop,
/// ~8KB shuffle per call) → Q_norm + K_norm (batched per-head) → RoPE
/// (batched, n_tokens=M) → KV-write (M-loop over laiath_kv_write_pos).
///
/// Marks a batched-prefill projection kernel failure as a device-resource-
/// exhaustion class error (`UR_RESULT_ERROR_OUT_OF_RESOURCES` / Level-Zero
/// error 40), as opposed to some other `rc != 0` cause the batched path can
/// legitimately fall through to the caller's per-position loop for.
///
/// Confirmed crash (2026-08): the batched FC projection at large M can hit a
/// genuine device VRAM budget exhaustion, caught here as `rc=-1` and logged
/// as "MTP batched FC proj failed". The caller (`mtp_prefill_soa`) used to
/// treat this the same as any other batched-path error and fall through to
/// the per-position loop — which immediately does its own `gpu.alloc` and
/// issues thousands more kernel submits against the SAME already-exhausted
/// device, turning a caught, survivable OOM into a process crash
/// (`0xC0000005`). This type lets the caller distinguish that one class and
/// abort the request cleanly instead.
///
/// NOTE on distinguishing OOM from other `rc!=0` causes at this call site:
/// the FFI boundary (`prefill_gemm_quant.cpp`'s catch blocks) currently
/// collapses BOTH `dnnl::error` (typically the OOM/allocation-exhaustion
/// exception for these large-M oneDNN/DPAS launches) and `sycl::exception`
/// into the same `rc=-1`; only generic `std::exception` gets `rc=-2` and
/// init failure gets `rc=-10`. There is no dedicated OOM-specific status
/// code plumbed through today. Rather than widen this fix into a broader
/// FFI error-code refactor, this treats `rc=-1` at THIS specific call site
/// (the one confirmed to crash) as the resource-exhaustion class — the
/// dominant real-world cause of a native-runtime exception in a large-M
/// batched quant-matvec launch. This is a judgment call, not a guaranteed
/// classification; other `rc!=0` call sites in this function are left
/// routing through the existing generic fallback.
#[derive(Debug)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
struct MtpBatchedResourceExhausted {
    rc: i32,
}

impl std::fmt::Display for MtpBatchedResourceExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MTP batched FC proj failed: rc={} (device resource exhaustion \
             — aborting request, not falling back to per-position retry)",
            self.rc
        )
    }
}

impl std::error::Error for MtpBatchedResourceExhausted {}

/// Wraps ANY error surfaced by `mtp_prefill_soa_batched_inner`, AND any error
/// from `acquire_bp_scratch` (a `gpu.alloc` failure — the realistic case is
/// device OOM). Both are entered only once real GPU state may already be
/// affected: `acquire_bp_scratch` itself issues `gpu.alloc`s (whose failure
/// mode is device OOM), and `_inner` runs only once scratch acquisition
/// succeeded and real GPU work for the chunk has started. Either way the
/// device may already be in a partially-exhausted or otherwise unsafe state,
/// so the caller must abort the request cleanly rather than fall through to
/// the per-position retry loop — that loop does its own fresh `gpu.alloc`
/// calls and issues thousands more kernel submits against the SAME device,
/// which is what turns a caught, survivable failure (the confirmed case being
/// `MtpBatchedResourceExhausted`, but the risk generalizes to the other 14
/// `rc != 0` sites in `_inner`, and to `acquire_bp_scratch`'s own OOM) into a
/// process crash (`0xC0000005`).
///
/// Only failures that happen BEFORE any `gpu.alloc`/GPU work at all (e.g. the
/// `seq_len < 2` early return in `mtp_prefill_soa_batched`) are NOT wrapped
/// here and keep the pre-existing per-position fallback behavior.
#[derive(Debug)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
struct MtpBatchedInnerFailed(anyhow::Error);

impl MtpBatchedInnerFailed {
    /// True when the wrapped failure is specifically the confirmed
    /// resource-exhaustion class (used only to pick a more specific log
    /// message at the call site — both cases abort identically).
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    fn is_resource_exhausted(&self) -> bool {
        self.0.downcast_ref::<MtpBatchedResourceExhausted>().is_some()
    }
}

impl std::fmt::Display for MtpBatchedInnerFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for MtpBatchedInnerFailed {}

/// Parses `LAIATH_PREFILL_CHUNK_SIZE` (already read via `std::env::var(..)
/// .ok()` by the caller) into a strictly-positive chunk size, or `None` to
/// fall back to the arch default. A `0` (or unparseable / absent) value
/// must never reach the caller's `alloc_cap` — `alloc_cap` feeds
/// `acquire_bp_scratch`'s `cap`, which is never reduced, and the caller's
/// `while c_start < m { chunk_len = (m - c_start).min(cap); ...; c_start +=
/// chunk_len }` loop would spin forever at `cap == 0`. Pure function (no
/// GPU/env dependency of its own) so the `0`-guard is unit-testable without
/// a live device — see `tests::parse_positive_chunk_size_env_*` below.
/// Mirrors the same `.filter(|&n| n > 0)` precedent in `lib.rs`'s own
/// `LAIATH_PREFILL_CHUNK_SIZE` resolution.
#[cfg(feature = "sycl")]
fn parse_positive_chunk_size_env(v: Option<String>) -> Option<usize> {
    v.and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0)
}

/// Falls through to the caller's per-position loop only for failures that
/// occur before any `gpu.alloc`/GPU work has happened at all (e.g. the
/// `seq_len < 2` early return below). Any error from `acquire_bp_scratch`
/// (device OOM) or from `_inner` itself is wrapped in `MtpBatchedInnerFailed`
/// and always propagates as a clean abort — see that type's docs for why.
#[cfg(feature = "sycl")]
fn mtp_prefill_soa_batched(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    all_hidden: &[f32],     // [seq_len * hidden_size] post-output_norm from main prefill
    input_ids: &[u32],
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    paged: Option<MtpPagedSideChannel>,
    // Stage 2 (Change B) / P2: the MAIN model's per-layer scratch, still
    // alive in the session cache and 100% dead during MTP prefill. When Some
    // (and its arena's f32 region fits MTP's `mtp_bp_layout`),
    // `acquire_bp_scratch` overlays the bp_* scratch onto that dead arena
    // region instead of owning fresh allocs.
    main_scratch: Option<&crate::model::forward::ScratchBuffers>,
) -> Result<(), anyhow::Error> {
    let h = main_weights.hidden_size;
    let seq_len = input_ids.len();
    if seq_len < 2 {
        buf.kv.set_kv_pos(0);
        return Ok(());
    }
    let m = seq_len - 1; // positions 0..seq_len-1 (KV slots to fill)
    let eps = 1e-6_f32;

    let n_heads = main_weights.n_heads;
    let n_kv = main_weights.n_kv_heads;
    let head_dim = main_weights.head_dim;
    let qg_dim = n_heads * head_dim * 2;
    let k_dim = n_kv * head_dim;

    // P2.7-b: kv_pos is the caller's responsibility. Cold path sets 0
    // explicitly; radix-hit replay sets snap_pos so MTP KV writes land at
    // [snap_pos..prompt_len] in the shared MTP pool (ADR-12 Q1 index-aliased).
    let zero_slots = vec![0i32; 8];
    buf.argmax_out.copy_from_host(&zero_slots)?;

    // Chunk MTP prefill to bound both bp_scratch AND the per-chunk H→D upload
    // (`bp_hidden_m.copy_from_host` of `chunk*h*4` bytes). Default mirrors the
    // MAIN prefill chunk (4096 for qwen35moe, #656/#609). A 4096-position chunk
    // uploads `4096*2048*4 = 33 MiB` in one H→D; on the ~26 GiB UMA iGPU this
    // is only safe with adequate device headroom. The offload regime gets that
    // headroom by shrinking the resident KV pool (`LAIATH_POOL_BLOCKS`, e.g.
    // 1400) — verified: the 60-turn NodeBB replay runs MTP-4096 at peak
    // 25592 MiB (< 26 GiB), no device-lost. The explicit
    // `LAIATH_PREFILL_CHUNK_SIZE` env still wins (drop to 2048/1024 on a
    // memory-tighter config or a model run without offload's pool shrink).
    //
    // [history] An earlier `MTP_PREFILL_CHUNK_CAP=1024` clamp lived here as an
    // interim device-lost guard from the offload bring-up; it was removed once
    // the pool-shrink headroom made the architecture default (4096) safe, so
    // MTP no longer needs an env override to run at full batch.
    //
    // `parse_positive_chunk_size_env`'s `> 0` filter: a `0` env value must
    // never reach `alloc_cap`. `alloc_cap` feeds `acquire_bp_scratch`'s `cap`
    // (never reduced — see its doc comment), and `chunk_len = (m -
    // c_start).min(cap)` below would compute `chunk_len = 0` at `cap == 0`,
    // spinning the `while c_start < m` loop forever with no progress. Same
    // precedent guard as `lib.rs`'s `LAIATH_PREFILL_CHUNK_SIZE` parse (search
    // `.filter(|&n| n > 0)` there). The now-deleted `donor_cap == 0` fold
    // into "overlay not possible" only ever covered `donor_cap`, never this
    // env parse, so a `0` here was unguarded before.
    let chunk_size = parse_positive_chunk_size_env(std::env::var("LAIATH_PREFILL_CHUNK_SIZE").ok())
        .unwrap_or_else(|| {
            laiath_model::arches::default_prefill_chunk_size(&main_weights.config.arch)
        });
    let alloc_cap = chunk_size.min(m);

    // `acquire_bp_scratch` no longer clamps the requested cap (P2/P3,
    // MTP-scratch unified arena) — its return value is always `cap ==
    // alloc_cap`. Kept as the loop's `cap` source (rather than reading
    // `alloc_cap` directly) purely to avoid touching this call site's
    // shape; see `acquire_bp_scratch`'s doc comment for why the return type
    // itself was NOT restructured to `Result<()>`.
    let cap = match buf.acquire_bp_scratch(gpu, main_weights, alloc_cap, main_scratch) {
        Ok(cap) => cap,
        Err(e) => {
            // Device OOM (`gpu.alloc` failure) is the realistic failure mode
            // here. This USED TO propagate unwrapped via `?` and fall through
            // to the per-position loop in `mtp_prefill_soa` below — the exact
            // crash-prone path (fresh `gpu.alloc`s + thousands of kernel
            // submits against an already-OOM device) that `MtpBatchedInnerFailed`
            // exists to avoid for `_inner` failures. Nothing was acquired onto
            // `buf` on this path (see `acquire_bp_scratch`'s alloc-into-locals-
            // first comment), so there is nothing to release here — just wrap
            // and abort identically to an `_inner` failure.
            return Err(MtpBatchedInnerFailed(e).into());
        }
    };

    let mut c_start = 0;
    while c_start < m {
        let chunk_len = (m - c_start).min(cap);
        let chunk_hidden = &all_hidden[c_start * h..(c_start + chunk_len) * h];
        let chunk_ids = &input_ids[c_start..c_start + chunk_len + 1];

        let result = mtp_prefill_soa_batched_inner(
            mtp, main_weights, chunk_hidden, chunk_ids, buf, gpu,
            chunk_len, h, eps, n_heads, n_kv, head_dim, qg_dim, k_dim,
            paged,
        );
        if let Err(e) = result {
            buf.release_bp_scratch(gpu);
            // Any failure from `_inner` (real GPU work already started for
            // this chunk) is non-retryable — see `MtpBatchedInnerFailed`.
            return Err(MtpBatchedInnerFailed(e).into());
        }
        c_start += chunk_len;
    }

    // dGPU 3-tier: keep an OWNING bp scratch (no main-scratch donor, e.g. a single-chunk prompt) for the
    // next request instead of re-allocating ~80 MiB of shared USM per request (fresh BOs woke kswapd for
    // high-order reclaim, see `session_cache::spare_scratch_offer`); `acquire_bp_scratch` reuses it.
    // Overlay (borrowed) buffers are always released: they alias a scratch that is handed on.
    if !(super::expert_ssd_store::dgpu_tiers_active() && !buf.bp_overlay) {
        buf.release_bp_scratch(gpu);
    }
    Ok(())
}

/// One batched MTP-prefill projection `output[m, nrows] = input[m, ncols] x W^T`:
/// the oneDNN f32 GEMM on the head's f32 operand when it has one
/// (`MtpPrefillWtF32`, embedded Q8_0 head), else `quant_matvec_batched_soa_kq`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
unsafe fn mtp_prefill_proj(
    wt_f32: &Option<DeviceView<f32>>,
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32, output: *mut f32,
    m: i32, nrows: i32, ncols: i32,
    gpu: &GpuDevice,
) -> i32 {
    match wt_f32 {
        Some(wt) => laiath_kernels::onednn::laiath_onednn_matmul(input, wt.as_ptr(), output, m, ncols, nrows),
        None => super::utils::quant_matvec_batched_soa_kq(
            dtype, packed, soa, &None, input, output, m, nrows, ncols, gpu),
    }
}

/// Inner body of batched MTP prefill. Runs with bp_* scratch already
/// allocated on `buf`; caller is responsible for releasing it afterwards.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn mtp_prefill_soa_batched_inner(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    all_hidden: &[f32],
    input_ids: &[u32],
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    m: usize,
    h: usize,
    eps: f32,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    qg_dim: usize,
    k_dim: usize,
    paged: Option<MtpPagedSideChannel>,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    // G2 (perf-visibility #606): ONE occurrence per MTP-prefill chunk (the outer
    // mtp_prefill_soa_batched loops this over default_prefill_chunk_size=4096
    // chunks). m=chunk_len. Draft-layer KV-build ONLY (MoE/attn-out/LM-head discarded).
    let _fwd = laiath_kernels::trace::FwdScope::new(&format!("mtp_prefill_chunk|b=1|m={m}"));
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::MtpPrefill);

    let fc_in = h * 2;
    // Vision-support epic Gap B: read before the bp_* mutable borrows below
    // alias `buf` (plain i64 copy — 0 for every text-only request).
    let mrope_delta = buf.mrope_delta;

    // Borrow bp_* slots as bare refs for the rest of this function — every
    // buffer was allocated by acquire_bp_scratch above, so unwrap() is safe.
    let bp_hidden_m      = buf.bp_hidden_m.as_mut().unwrap();
    let bp_embed_m       = buf.bp_embed_m.as_mut().unwrap();
    let bp_enormed_m     = buf.bp_enormed_m.as_mut().unwrap();
    let bp_hnormed_m     = buf.bp_hnormed_m.as_mut().unwrap();
    let bp_concat_m      = buf.bp_concat_m.as_mut().unwrap();
    let bp_fc_out_m      = buf.bp_fc_out_m.as_mut().unwrap();
    let bp_attn_normed_m = buf.bp_attn_normed_m.as_mut().unwrap();
    let bp_qg_m          = buf.bp_qg_m.as_mut().unwrap();
    let bp_q_m           = buf.bp_q_m.as_mut().unwrap();
    let bp_k_proj_m      = buf.bp_k_proj_m.as_mut().unwrap();
    let bp_v_proj_m      = buf.bp_v_proj_m.as_mut().unwrap();
    let bp_pos_m         = buf.bp_pos_m.as_mut().unwrap();

    // Upload all_hidden[0..m*h] and positions in one H→D each.
    // Positions = [kv_pos..kv_pos+m) so RoPE matches absolute sequence position
    // — cold path sets kv_pos=0 so this is [0..m); radix-hit suffix replay
    // sets kv_pos=snap_pos so this is [snap_pos..snap_pos+m) (matches the
    // cold-session's original RoPE at those positions, so MTP attention
    // state is invariant across the cold/warm boundary).
    //
    // Vision-support epic Gap B: `+ mrope_delta` mirrors the main model's
    // decode-time `session.pos + session.mrope_position_delta` (decode.rs)
    // — drafts always occur strictly after the image span, so a scalar
    // shift of the (still 1-axis) MTP RoPE position is sufficient; no
    // 3-axis M-RoPE kernel is needed here. `mrope_delta == 0` for every
    // text-only request, so this is bit-identical to before (regression
    // guard). The KV cache WRITE position (`kv.kv_pos()`, used elsewhere
    // in this function for `write_k_single`/`write_v_single`) is NOT
    // shifted — only the angle fed to RoPE changes.
    bp_hidden_m.copy_from_host(&all_hidden[0..m * h])?;
    let kv_pos_start = buf.kv.kv_pos() as i64 + mrope_delta;
    let positions_host: Vec<i32> =
        (kv_pos_start..kv_pos_start + m as i64).map(|p| p as i32).collect();
    bp_pos_m.copy_from_host(&positions_host)?;

    // Bulk host-side embed lookup for input_ids[1..seq_len].
    let embd_dtype = {
        use crate::model::weights::tensor_dtype;
        tensor_dtype(&main_weights.gguf, "token_embd.weight")
    };
    let embed_bytes = super::utils::embed_lookup_rot(
        &main_weights.token_embd_cpu, embd_dtype, &input_ids[1..], h,
        main_weights.config.embed_inverse_signs())?;
    bp_embed_m.copy_from_host(&embed_bytes)?;

    // 1. Batched enorm + hnorm.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            bp_embed_m.as_ptr(), mtp.enorm.as_ptr(), bp_enormed_m.as_mut_ptr(),
            m as i32, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched enorm failed: rc={rc}")); }
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            bp_hidden_m.as_ptr(), mtp.hnorm.as_ptr(), bp_hnormed_m.as_mut_ptr(),
            m as i32, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched hnorm failed: rc={rc}")); }

    // 2. Interleave enormed + hnormed into concat_m [M, 2h]. Single batched
    // kernel launch (was a per-token loop of 2 small D2D memcpys = 2*M
    // launches/chunk, ~268ms launch-bound over a 32K prefill).
    let swap = std::env::var("LAIATH_MTP_SWAP").is_ok();
    let (e_half_off, h_half_off) = if swap { (h, 0) } else { (0, h) };
    let rc = unsafe {
        elementwise::laiath_concat_halves_2h(
            bp_enormed_m.as_ptr(), bp_hnormed_m.as_ptr(), bp_concat_m.as_mut_ptr(),
            m as i32, h as i32, e_half_off as i32, h_half_off as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched concat_halves_2h failed: rc={rc}")); }

    // NOTE (P2.7-b): temporarily disable the oneDNN bf16 GEMM arm for MTP
    // projections. oneDNN's bf16 rounding path in quant_matvec_batched_soa_kq
    // degrades MTP accept-rate 14-22pt vs the per-position dequant-matvec
    // (utils.rs:511-514 — same Q5_K "97→71% on Q4_0-draft path"
    // family). Comes back ON at end of this function via the drop guard.
    //
    // The flags gate the m > 64 oneDNN arm per-dtype; the separate-file MTP
    // head is Q4_0 so we only need Q4_0 off. Other dtypes are kept as-is.
    //
    // ADR-008 M1: an embedded head is now genuinely mixed-dtype (Qwen3.8-27B:
    // Q8_0 fc, Q4_K attn_q/k/o, Q6_K attn_v), so the projections below DO pass
    // dtype 12/14 here. That is currently safe ONLY because `load_embedded`
    // leaves every `*_soa` / kq_soa field `None`, and each oneDNN arm in
    // `quant_matvec_batched_soa_kq` requires a populated SOA — so all of them
    // are unreachable and the per-token AOS loop runs instead. If the deferred
    // K-quant SOA shadows for the MTP head (ADR-008 N1, see `MtpDenseFfn`) are
    // ever added, the Q4_K/Q6_K oneDNN arms become reachable HERE and would
    // reintroduce exactly the accept-rate regression this guard exists to
    // prevent — that change must also scope `LAIATH_PREFILL_M64_ONEDNN_Q4K` /
    // `_Q6K` / `_Q8_0` off in this drop guard.
    struct OneDnnGate {
        prior_q4_0: Option<String>,
    }
    impl Drop for OneDnnGate {
        fn drop(&mut self) {
            unsafe {
                match self.prior_q4_0.take() {
                    Some(v) => std::env::set_var("LAIATH_PREFILL_M64_ONEDNN_Q4_0", v),
                    None => std::env::remove_var("LAIATH_PREFILL_M64_ONEDNN_Q4_0"),
                }
            }
        }
    }
    let _onednn_gate = OneDnnGate {
        prior_q4_0: std::env::var("LAIATH_PREFILL_M64_ONEDNN_Q4_0").ok(),
    };
    unsafe { std::env::set_var("LAIATH_PREFILL_M64_ONEDNN_Q4_0", "0"); }

    // 3. FC projection [M, 2h] -> [M, h].
    let rc = unsafe {
        mtp_prefill_proj(
            &mtp.prefill_wt_f32.fc, mtp.fc_dtype, mtp.fc.as_ptr(), &mtp.fc_soa,
            bp_concat_m.as_ptr(), bp_fc_out_m.as_mut_ptr(),
            m as i32, h as i32, fc_in as i32, gpu,
        )
    };
    // Resource-exhaustion class (see `MtpBatchedResourceExhausted`): this
    // specific call site is the confirmed source of the crash where the
    // per-position fallback's own alloc/submits killed the process after a
    // survivable OOM here. Return the typed error so the caller aborts the
    // request instead of falling through to that fallback.
    if rc != 0 { return Err(MtpBatchedResourceExhausted { rc }.into()); }

    // 4. attn_norm (batched).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            bp_fc_out_m.as_ptr(), mtp.attn_norm.as_ptr(), bp_attn_normed_m.as_mut_ptr(),
            m as i32, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched attn_norm failed: rc={rc}")); }

    // 5. Q+gate projection (batched).
    let rc = unsafe {
        mtp_prefill_proj(
            &mtp.prefill_wt_f32.attn_q, mtp.attn_q_dtype, mtp.attn_q.as_ptr(), &mtp.attn_q_soa,
            bp_attn_normed_m.as_ptr(), bp_qg_m.as_mut_ptr(),
            m as i32, qg_dim as i32, h as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched Q+gate proj failed: rc={rc}")); }

    // 6. K projection (batched).
    let rc = unsafe {
        mtp_prefill_proj(
            &mtp.prefill_wt_f32.attn_k, mtp.attn_k_dtype, mtp.attn_k.as_ptr(), &mtp.attn_k_soa,
            bp_attn_normed_m.as_ptr(), bp_k_proj_m.as_mut_ptr(),
            m as i32, k_dim as i32, h as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched K proj failed: rc={rc}")); }

    // 7. V projection (batched).
    let rc = unsafe {
        mtp_prefill_proj(
            &mtp.prefill_wt_f32.attn_v, mtp.attn_v_dtype, mtp.attn_v.as_ptr(), &mtp.attn_v_soa,
            bp_attn_normed_m.as_ptr(), bp_v_proj_m.as_mut_ptr(),
            m as i32, k_dim as i32, h as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched V proj failed: rc={rc}")); }

    // 8. Interleaved-split Q+gate -> Q (gate discarded). Single batched
    // launch over all M tokens (was a per-token loop = M kernel launches,
    // ~512 launches/chunk, ~218ms launch-bound over a 32K prefill). The
    // gate output is unused; sink it into bp_concat_m, which is free after
    // the step-3 FC projection and is sized cap*2h. The write below is
    // cap*n_heads*head_dim elements, so this is only in-bounds under the
    // invariant `n_heads*head_dim <= 2h` — NOT `n_heads*head_dim == 2h` (that
    // equality does not hold on GQA-6 archs like Qwen3.8-27B:
    // n_heads*head_dim=6144 vs 2h=10240; it happens to be safe there only
    // because the inequality holds in that direction). A future arch where
    // n_heads*head_dim > 2h would silently write past bp_concat_m in release
    // builds, so assert the real invariant here to fail loudly in debug
    // builds instead.
    {
        debug_assert!(
            n_heads * head_dim <= 2 * h,
            "MTP batched interleaved_split_qg: gate sink bp_concat_m is sized \
             cap*2h ({h}), but the write is cap*n_heads*head_dim ({}); this \
             requires n_heads*head_dim <= 2h to stay in-bounds",
            n_heads * head_dim,
        );
        let rc = unsafe {
            elementwise::laiath_interleaved_split_qg(
                bp_qg_m.as_ptr(),
                bp_q_m.as_mut_ptr(),
                bp_concat_m.as_mut_ptr(),
                m as i32, n_heads as i32, head_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched interleaved_split_qg failed: rc={rc}")); }
    }

    // 9. Q_norm and K_norm per-head.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            bp_q_m.as_ptr(), mtp.attn_q_norm.as_ptr(), bp_q_m.as_mut_ptr(),
            (m * n_heads) as i32, head_dim as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched Q norm failed: rc={rc}")); }
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            bp_k_proj_m.as_ptr(), mtp.attn_k_norm.as_ptr(), bp_k_proj_m.as_mut_ptr(),
            (m * n_kv) as i32, head_dim as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched K norm failed: rc={rc}")); }

    // 10. RoPE on Q and K.
    let n_rot = 64_i32;
    let theta = 10_000_000.0_f32;
    let rc = unsafe {
        elementwise::laiath_rope_neox(
            bp_q_m.as_ptr(), bp_q_m.as_mut_ptr(), bp_pos_m.as_ptr(),
            m as i32, n_heads as i32, head_dim as i32, n_rot, theta,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched Q RoPE failed: rc={rc}")); }
    let rc = unsafe {
        elementwise::laiath_rope_neox(
            bp_k_proj_m.as_ptr(), bp_k_proj_m.as_mut_ptr(), bp_pos_m.as_ptr(),
            m as i32, n_kv as i32, head_dim as i32, n_rot, theta,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched K RoPE failed: rc={rc}")); }

    // 11. KV-write (bf16, multi-M).
    // P2.7-b: dispatched through MtpKvBacking — paged variant hits
    // shared_mtp_pool via block_table + page_size; flat writes to the
    // per-session slab. `paged` side-channel carries block_table_dev +
    // page_size + n_blocks_per_session when the backing is Paged.
    //
    // base_pos = caller's kv_pos; cold path sets 0, radix-hit suffix-replay
    // sets snap_pos so MTP KV writes land at [snap_pos..snap_pos+m) in the
    // shared pool (ADR-12 Q1 index-aliased). Previously hardcoded 0, which
    // silently overwrote positions [0..m) on every call — corrupted the
    // shared MTP prefix on warm turns (WARM accept dropped to ~61%).
    let kv_stride = n_kv * head_dim;
    let (bt_dev, n_bps, ps) = match paged {
        Some(p) => (Some(p.block_table_dev), p.n_blocks_per_session, p.page_size),
        None => (None, 0, 0),
    };
    let base_pos: i32 = buf.kv.kv_pos() as i32;
    let rc = unsafe {
        buf.kv.write_k_batched(
            bp_k_proj_m.as_ptr(), base_pos, kv_stride as i32, m as i32,
            bt_dev, n_bps, ps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched KV write K failed: rc={rc}")); }
    let rc = unsafe {
        buf.kv.write_v_batched(
            bp_v_proj_m.as_ptr(), base_pos, kv_stride as i32, m as i32,
            bt_dev, n_bps, ps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP batched KV write V failed: rc={rc}")); }

    // Final sync + kv_pos advance. Mirrors per-position path's post-loop sync.
    gpu.sync();
    buf.kv.set_kv_pos(base_pos as usize + m);

    Ok(())
}

/// Build MTP KV cache from main model's prefill hidden states.
///
/// For each position t = 0..seq_len-2:
///   embed(tokens[t+1]) + hidden[t] → FC → MTP decoder layer → write K/V at t
///
/// After this, `buf.kv_pos = seq_len - 1`, ready for decode drafting.
///
/// For `seq_len > LAIATH_MTP_BATCHED_PREFILL_MIN_M` (default 65), dispatches
/// to `mtp_prefill_soa_batched` which runs ONE batched pass per kernel (FC,
/// Q+gate, K, V projections at M=seq_len-1). Per-position fallback preserved
/// for short prompts and on any batched-path error.
#[cfg(feature = "sycl")]
pub fn mtp_prefill_soa(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    all_hidden: &[f32],     // [seq_len * hidden_size] from main prefill
    input_ids: &[u32],       // prompt token IDs
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    paged: Option<MtpPagedSideChannel>,
    // Stage 2 (Change B): main-model scratch donor for bp_* overlay (see
    // `mtp_prefill_soa_batched`). Only the batched path overlays; the
    // per-position fallback below does not use bp_* scratch.
    main_scratch: Option<&crate::model::forward::ScratchBuffers>,
) -> Result<(), anyhow::Error> {
    let h = main_weights.hidden_size;
    // Defensive clamp: `all_hidden` carries the main-model post-norm hidden
    // states for the tokens that were actually prefilled. Under chunked
    // prefill the engine accumulates these across chunks; if MTP prefill is
    // ever dispatched before the accumulator holds the full prompt (e.g. a
    // scheduler race at long context), `input_ids` is longer than the hidden
    // buffer. The downstream batched/per-position loops compute
    // `m = seq_len - 1` and slice `all_hidden[..m*h]`, which then panics
    // (`range end index .. out of range for slice of length ..`, mtp.rs:925).
    // Clamp `seq_len` to the hidden coverage (`all_hidden.len()/h + 1`, since
    // m = seq_len-1 KV slots map to that many hidden rows) so MTP prefill
    // fills exactly the KV positions it has hidden states for, and warn so the
    // caller-side race is still visible.
    let hidden_tokens = all_hidden.len() / h;
    let input_ids: &[u32] = if input_ids.len() > hidden_tokens + 1 {
        eprintln!(
            "[mtp_prefill_soa] WARN: input_ids={} exceeds all_hidden coverage={} tokens; \
             clamping to {} (partial-prompt hidden states — chunked-prefill MTP fired early)",
            input_ids.len(), hidden_tokens, hidden_tokens + 1
        );
        &input_ids[..hidden_tokens + 1]
    } else {
        input_ids
    };
    let seq_len = input_ids.len();
    // G2 (perf-visibility #606): the MTP-head KV build chunks INTERNALLY over
    // `default_prefill_chunk_size` (=4096) — the per-chunk forward is tagged in
    // `mtp_prefill_soa_batched_inner` (one occurrence per chunk, real chunk_len),
    // NOT here (tagging the whole call would flatten the chunk loop). seq_len here
    // is the full MTP prompt length, used only for the early-clamp warning above.
    let t0 = std::time::Instant::now();

    // Batched prefill dispatch: m > threshold (default 64) routes through
    // mtp_prefill_soa_batched which issues ONE projection kernel at
    // M=seq_len-1 instead of seq_len-1 per-token kernels. Gated by
    // LAIATH_MTP_BATCHED_PREFILL (default ON; set =0 to force per-position).
    // The batched path now scopes `LAIATH_PREFILL_M64_ONEDNN_Q4_0=0` via a
    // drop guard — so it stays on the SOA-aosparity M-loop (no oneDNN bf16
    // rounding). This closes the 14pt MTP accept-rate gap vs per-position
    // that showed up under Paged on 05-10 (root cause in utils.rs
    // line 511-514 — same family as the Q5_K regression).
    let threshold = std::env::var("LAIATH_MTP_BATCHED_PREFILL_MIN_M")
        .ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(65);
    let allow_batched = std::env::var("LAIATH_MTP_BATCHED_PREFILL")
        .ok().as_deref() != Some("0");
    if allow_batched && seq_len >= threshold {
        let t_bat = std::time::Instant::now();
        match mtp_prefill_soa_batched(mtp, main_weights, all_hidden, input_ids, buf, gpu, paged, main_scratch) {
            Ok(()) => {
                let ms = t_bat.elapsed().as_millis();
                let m = seq_len.saturating_sub(1).max(1);
                eprintln!("[mtp_prefill_batched] Built MTP KV cache: {} positions in {}ms ({:.2} ms/tok)",
                    buf.kv.kv_pos(), ms, ms as f64 / m as f64);
                return Ok(());
            }
            Err(e) => {
                // Any failure surfaced from inside `_inner` (real GPU work
                // already started for the chunk) is non-retryable: do NOT
                // fall through to the per-position loop below — that loop
                // does its own `gpu.alloc` and issues thousands more kernel
                // submits against the SAME device, which is what turns a
                // caught, survivable failure into a process crash
                // (0xC0000005). Abort the request with a clean, propagated
                // error instead. `acquire_bp_scratch`'s own failures (device
                // OOM) are wrapped identically to `_inner` failures — only
                // failures from before any GPU work at all (e.g. the
                // `seq_len < 2` early return) are not wrapped in
                // `MtpBatchedInnerFailed` and still fall through below.
                if let Some(inner) = e.downcast_ref::<MtpBatchedInnerFailed>() {
                    if inner.is_resource_exhausted() {
                        eprintln!(
                            "[LAIATH] mtp_prefill_soa_batched hit device resource \
                             exhaustion: {e}. Aborting request (not retrying \
                             per-position — device is already out of resources)."
                        );
                    } else {
                        eprintln!(
                            "[LAIATH] mtp_prefill_soa_batched_inner failed: {e}. \
                             Aborting request (not retrying per-position — the \
                             device may already be in a partially-exhausted or \
                             unsafe state)."
                        );
                    }
                    return Err(e);
                }
                eprintln!("[LAIATH] mtp_prefill_soa_batched fell through: {e}. Using per-position loop.");
                // Per-position loop below starts from the current kv_pos
                // (caller-set) and advances per step; no reset needed.
            }
        }
    }

    // kv_pos is the caller's responsibility (see the note in
    // mtp_prefill_soa_batched). Cold path sets 0; radix-hit replay sets
    // snap_pos. Do NOT reset here.

    // Reset argmax_out[0..8] to 0 so that if the chained decoder reads a
    // slot that was last written by a prior-session run, it sees a
    // deterministic zero rather than stale data. Without skip_lm each
    // prefill step wrote slot 0; with skip_lm those writes are gone, so
    // the first decode step after prefill could observe whatever was in
    // slot 0 from the previous session. (Shouldn't matter functionally —
    // i=0 reads slot 7 preload — but the bits-equivalence guard is cheap.)
    let zero_slots = vec![0i32; 8];
    buf.argmax_out.copy_from_host(&zero_slots)?;

    // For t = 0..seq_len-2: MTP at position t uses hidden[t] + embed(token[t+1]).
    // MTP-prefill fast path: skip the LM-head matmul + argmax + D→H at
    // each prefill step. Opt-in via LAIATH_MTP_PREFILL_SKIP_LM=1 (default
    // OFF to preserve short-prompt MTP accept rate).
    //
    // Measured (Qwen3.6-35B-A3B + MTP-pure-Q4_0, 2659-token prompt, 50 decode):
    //   skip_lm=OFF:  MTP KV build = 22.0s (8.2 ms/tok), total prefill 28.9s
    //   skip_lm=ON:   MTP KV build =  0.6s (0.2 ms/tok), total prefill 15.4s  (−47%)
    //
    // Caveat: short-prompt (≤100 tokens) regression suite shows an MTP
    // accept dip 97% → ~80%. Under investigation — suspected cross-session
    // state not reset by `/reset`. Long-prompt (2K+) runs show no accept
    // regression. Opt into skip_lm for long-context prefill; leave off
    // for short-prompt latency-sensitive flows.
    // Default ON: short-prompt accept-dip bug fixed (see comment below).
    let skip_lm = std::env::var("LAIATH_MTP_PREFILL_SKIP_LM").ok().as_deref() != Some("0");

    // ROOT CAUSE of the short-prompt accept dip observed when skip_lm=1:
    //
    //   The per-iter prev_hidden H→D upload stages into a SHARED host
    //   buffer `buf.hidden_host_scratch` (line ~802) and then submits an
    //   async H→D from there. The NEXT iteration's copy_from_slice
    //   overwrites that host buffer. Without a per-iter GPU sync (which
    //   the LM-head/argmax path provided via its 4-byte D→H), the GPU
    //   queue falls far behind host — so iter t+1 can overwrite the
    //   scratch BEFORE iter t's H→D has been consumed. Result: some
    //   positions read the NEXT position's hidden, silently corrupting
    //   the KV cache. The LM-head sync hid this race by stalling host
    //   within each iter.
    //
    // FIX: upload hidden states into a bounded device staging buffer in
    // chunks (default 512 positions, same as LAIATH_PREFILL_CHUNK_SIZE),
    // then each iter issues a D→D memcpy from the staged buffer into
    // buf.hidden. In-order queue guarantees per-iter D→D is serialized
    // with prior kernels — no race. Chunking bounds peak memory to
    // chunk_size * h * 4 bytes (~4 MB at 512) regardless of prompt length.
    let pp_chunk_size = std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
        .ok().and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(512);
    let m_positions = seq_len.saturating_sub(1);

    if skip_lm {
        let stage_cap = pp_chunk_size.min(m_positions).max(1);
        let stage_buf = gpu.alloc::<f32>(stage_cap * h)?;
        let mut c_start = 0;
        while c_start < m_positions {
            let c_end = (c_start + stage_cap).min(m_positions);
            let chunk_hidden = &all_hidden[c_start * h..c_end * h];
            stage_buf.copy_from_host(chunk_hidden)?;
            for t in c_start..c_end {
                let next_token = input_ids[t + 1];
                // D→D copy: staged per-position hidden → buf.hidden. Safe
                // with in-order queue (no host-buffer race).
                unsafe {
                    let src = stage_buf.as_ptr().add((t - c_start) * h) as *const u8;
                    laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                        buf.hidden.as_mut_ptr() as *mut u8,
                        src,
                        (h * std::mem::size_of::<f32>()) as i64);
                }
                // Pass empty slice → inner sees hidden_pre_populated=true and
                // skips the H→D upload of prev_hidden (buf.hidden is now
                // correctly populated by the D→D above).
                let empty: &[f32] = &[];
                let _result = mtp_draft_step_inner_opt(
                    mtp, main_weights,
                    Some(empty), next_token,
                    None,
                    t,
                    buf, gpu,
                    /*want_hidden_host=*/ false,
                    /*argmax_slot=*/ 0,
                    /*skip_output_head=*/ skip_lm,
                    /*skip_moe=*/ false,
                    paged,
                )?;
                // Each step stages its token embedding (`normed_host_scratch`)
                // and RoPE position (`pos_host_scratch`) in ONE shared host
                // buffer and submits an async H->D from it. Without a sync the
                // next step overwrites both before the copy is consumed, so
                // K/V rows get another position's embedding / RoPE angle and
                // the MTP KV cache differs run to run (debug-graph-2 exp-4).
                gpu.sync();
            }
            // Sync before overwriting the staging buffer with the next chunk,
            // ensuring all D→D copies from this chunk have completed.
            gpu.sync();
            c_start = c_end;
        }
    } else {
        for t in 0..m_positions {
            let next_token = input_ids[t + 1];
            let prev_hidden = &all_hidden[t * h..(t + 1) * h];
            let _result = mtp_draft_step_inner_opt(
                mtp, main_weights,
                Some(prev_hidden), next_token,
                None,
                t,
                buf, gpu,
                /*want_hidden_host=*/ false,
                /*argmax_slot=*/ 0,
                /*skip_output_head=*/ skip_lm,
                /*skip_moe=*/ false,
                paged,
            )?;
            // Same shared host staging buffers as the skip_lm loop above.
            gpu.sync();
        }
    }
    // Final sync ensures KV writes are complete before decode reads them.
    if skip_lm { gpu.sync(); }

    let ms = t0.elapsed().as_millis();
    eprintln!("[mtp_prefill] Built MTP KV cache: {} positions in {}ms ({:.1} ms/tok)",
        buf.kv.kv_pos(), ms, ms as f64 / seq_len.saturating_sub(1).max(1) as f64);
    Ok(())
}

/// Run one MTP draft step: predict next-next token from (hidden, prev_token).
///
/// Computation:
///   1. embed(prev_token) → E [hidden_size]
///   2. RMSNorm(E, enorm) → E_normed
///   3. RMSNorm(hidden, hnorm) → H_normed
///   4. concat [E_normed || H_normed] → [fc_input_dim]
///   5. FC projection (Q8_0 matvec) → [hidden_size]
///   6. RMSNorm(fc_out, output_norm) → normed
///   7. FA decoder layer (attn + MoE) → mtp_hidden
///   8. LM head → draft_logits
///   9. argmax → draft_token
#[cfg(feature = "sycl")]
pub fn mtp_draft_step_soa(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    prev_hidden: Option<&[f32]>,  // [hidden_size] from host; None = re-use buf.normed (on-device chain)
    prev_token_id: u32,    // the confirmed token (ignored when prev_token_device=Some)
    draft_pos: usize,      // position for RoPE
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    want_hidden_host: bool,       // if true, download post-output_norm hidden to host
    paged: Option<MtpPagedSideChannel>,
) -> Result<MtpDraftResultSoa, anyhow::Error> {
    mtp_draft_step_inner(
        mtp, main_weights, prev_hidden, prev_token_id,
        None, draft_pos, buf, gpu, want_hidden_host,
        0, paged,
    )
}

/// Like `mtp_draft_step_soa` but with `skip_output_head=true`: runs
/// stages 1-8 (through `output_norm`), leaves the post-output-norm
/// hidden state in `buf.normed`, and skips LM-head + argmax + D→H
/// entirely. Used by `batched_mtp_draft_step_n_sessions` to defer
/// the LM head to a single batched-N call (amortizes the 510 MB
/// head-weight load once instead of N times).
///
/// Returned `MtpDraftResultSoa.token_id` is `u32::MAX` (sentinel) and
/// `logits` is empty. The caller is responsible for the batched
/// LM head + argmax dispatch.
#[cfg(feature = "sycl")]
pub fn mtp_draft_step_soa_skip_lm(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    prev_hidden: Option<&[f32]>,
    prev_token_id: u32,
    draft_pos: usize,
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    paged: Option<MtpPagedSideChannel>,
) -> Result<(), anyhow::Error> {
    mtp_draft_step_inner_opt(
        mtp, main_weights, prev_hidden, prev_token_id,
        None, draft_pos, buf, gpu, /*want_hidden_host=*/ false,
        /*argmax_slot=*/ 0,
        /*skip_output_head=*/ true, /*skip_moe=*/ false, paged,
    ).map(|_| ())
}

/// Like `mtp_draft_step_chained` but with `skip_output_head=true`.
/// See `mtp_draft_step_soa_skip_lm` for the why.
#[cfg(feature = "sycl")]
pub fn mtp_draft_step_chained_skip_lm(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    prev_token_device: *const i32,
    draft_pos: usize,
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    argmax_slot: usize,
    paged: Option<MtpPagedSideChannel>,
) -> Result<(), anyhow::Error> {
    mtp_draft_step_inner_opt(
        mtp, main_weights, /*prev_hidden=*/ None, 0,
        Some(prev_token_device), draft_pos, buf, gpu,
        /*want_hidden_host=*/ false, argmax_slot,
        /*skip_output_head=*/ true, /*skip_moe=*/ false, paged,
    ).map(|_| ())
}

/// Like `mtp_draft_step_soa_skip_lm` but ALSO returns before the MoE
/// block. Stages 1-7l execute (through FFN norm); MoE + post-MoE
/// residual + output_norm + LM head are skipped. The post-FFN-norm
/// state lives in `buf.ffn_normed` (f32) and `buf.ffn_normed_bf16`
/// (Option<u16>); `buf.hidden` (f32) holds the post-attn-residual.
///
/// Used by `batched_mtp_draft_step_n_sessions` to fan the MoE block
/// out across N stacked sessions in ONE `laiath_moe_fused_m` call,
/// then resume the post-MoE pipeline per session via
/// `mtp_draft_step_post_moe_skip_lm`.
#[cfg(feature = "sycl")]
pub fn mtp_draft_step_soa_skip_moe_lm(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    prev_hidden: Option<&[f32]>,
    prev_token_id: u32,
    draft_pos: usize,
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    paged: Option<MtpPagedSideChannel>,
) -> Result<(), anyhow::Error> {
    mtp_draft_step_inner_opt(
        mtp, main_weights, prev_hidden, prev_token_id,
        None, draft_pos, buf, gpu, /*want_hidden_host=*/ false,
        /*argmax_slot=*/ 0,
        /*skip_output_head=*/ true, /*skip_moe=*/ true, paged,
    ).map(|_| ())
}

/// Like `mtp_draft_step_chained_skip_lm` but ALSO returns before the
/// MoE block. See `mtp_draft_step_soa_skip_moe_lm` for the why.
#[cfg(feature = "sycl")]
pub fn mtp_draft_step_chained_skip_moe_lm(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    prev_token_device: *const i32,
    draft_pos: usize,
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    argmax_slot: usize,
    paged: Option<MtpPagedSideChannel>,
) -> Result<(), anyhow::Error> {
    mtp_draft_step_inner_opt(
        mtp, main_weights, /*prev_hidden=*/ None, 0,
        Some(prev_token_device), draft_pos, buf, gpu,
        /*want_hidden_host=*/ false, argmax_slot,
        /*skip_output_head=*/ true, /*skip_moe=*/ true, paged,
    ).map(|_| ())
}

/// Run only the post-MoE stages: 7n (residual `hidden += moe_accum`)
/// + 8 (output_norm). LM head + argmax are skipped.
///
/// Preconditions:
/// - `buf.hidden` holds post-attn-residual (set by stages 1-7l).
/// - `buf.moe_accum` holds the MoE-routed sum (caller-populated, e.g.
///   from a batched `laiath_moe_fused_m` dispatch).
///
/// Postcondition: `buf.normed` holds the post-output-norm hidden;
/// fed to the batched LM head by the caller.
#[cfg(feature = "sycl")]
pub fn mtp_draft_step_post_moe_skip_lm(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    buf: &mut MtpScratchBuffersQwen35Moe,
    _gpu: &GpuDevice,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    let h = main_weights.hidden_size;
    let eps = 1e-6_f32;

    // 7n+8. fused FFN residual (hidden += moe_accum) + output_norm → buf.normed.
    let rc = unsafe {
        elementwise::laiath_esimd_fused_add_rms_norm_f32(
            buf.hidden.as_mut_ptr(), buf.moe_accum.as_ptr(), mtp.output_norm.as_ptr(),
            buf.normed.as_mut_ptr(), 1, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP post-MoE ffn residual + output_norm failed")); }

    Ok(())
}

/// Chained variant of `mtp_draft_step` — the previous draft's argmax token
/// stays device-resident. Eliminates the 3-4 ms blocking D→H wait per draft
/// step that the host-side embed lookup otherwise forces. When
/// `prev_token_device=Some(ptr)`, the embedding row is produced by a
/// device-side dequant-gather kernel (`laiath_dequant_gather_row_q4_0`) that
/// reads the Q4_0 token table with the device-resident int32 index.
///
/// `argmax_slot`: which slot of `buf.argmax_out[0..8]` this step writes into.
/// Subsequent steps read the previous slot as their token index. At k up to
/// 8, the caller downloads all k slots in ONE D→H after the k-loop.
#[cfg(feature = "sycl")]
pub fn mtp_draft_step_chained(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    prev_hidden: Option<&[f32]>,
    prev_token_device: *const i32,  // device-resident int32 token id
    draft_pos: usize,
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    want_hidden_host: bool,
    argmax_slot: usize,
    paged: Option<MtpPagedSideChannel>,
) -> Result<MtpDraftResultSoa, anyhow::Error> {
    mtp_draft_step_inner(
        mtp, main_weights, prev_hidden, 0,
        Some(prev_token_device), draft_pos, buf, gpu, want_hidden_host,
        argmax_slot, paged,
    )
}

/// Fast-draft (Q4_0 SOA) dispatch eligibility. Pure/testable: the fast
/// bf16in kernels are only bit-compatible when EVERY dtype-sensitive input
/// (fc AND all four attention projections) is Q4_0 — a head with a mixed
/// dtype (e.g. Q8_0 fc / Q4_K attn, as on Qwen3.8-27B) must fall through to
/// the slow dtype-aware path (`dequant_matvec_by_dtype`) instead of silently
/// running the Q4_0 unpacker over non-Q4_0 bytes.
///
/// `fc_dtype == 2` is a necessary but not sufficient condition on its own
/// (the SOA views + bf16 scratch shadows must also be populated), but it is
/// the one that guards against exactly the M1 bug class: it can only be
/// `true` when every attn SOA field was populated by `load`/`load_embedded`,
/// which only happens when the source head was uniformly Q4_0.
#[cfg(feature = "sycl")]
fn mtp_fast_draft_eligible(
    fc_dtype: u32,
    has_normed_bf16: bool,
    has_ffn_normed_bf16: bool,
    has_attn_q_soa: bool,
    has_attn_k_soa: bool,
    has_attn_v_soa: bool,
    has_attn_output_soa: bool,
) -> bool {
    fc_dtype == 2
        && has_normed_bf16
        && has_ffn_normed_bf16
        && has_attn_q_soa
        && has_attn_k_soa
        && has_attn_v_soa
        && has_attn_output_soa
}

/// D11 (RT-140): the dense draft FFN takes the bf16-in SOA entries (solo n=1 and batched
/// n=N alike) only when fast-draft is on and gate, up and down all carry SOA shadows.
/// One helper, two callers: the solo dense FFN and the batched predicate's dense arm.
#[cfg(feature = "sycl")]
#[inline]
fn dense_ffn_fast_eligible(
    fast_draft: bool,
    has_gate_soa: bool,
    has_up_soa: bool,
    has_down_soa: bool,
) -> bool {
    fast_draft && has_gate_soa && has_up_soa && has_down_soa
}

/// D11 (RT-141): increments once per session iteration of the per-session draft loops of
/// `batched_mtp_draft_step_n_sessions` (inner fallback and outer else-branch). Independent
/// of `mtp_batched_draft_fused`, so a test can show the per-session loop really did not run.
#[cfg(feature = "sycl")]
pub static MTP_DRAFT_PER_SESSION_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// D11 (RT-141, RT-144): the ONE predicate that decides whether
/// `batched_mtp_draft_step_n_sessions` runs one batched pass (Phase A, then the MoE or the
/// dense FFN phase, then the stacked LM head) instead of the per-session loop. The engine
/// reads it too (state.rs COUNTS), so the two sites cannot drift.
/// `fused = env_ok && fast_ok_terms && (moe_fused_m_ok || dense_arm)`.
#[cfg(feature = "sycl")]
pub fn mtp_batched_draft_fused(
    mtp: &MtpHeadWeightsSoa,
    scratches: &[&mut MtpScratchBuffersQwen35Moe],
) -> bool {
    // Same read as the solo `fast_draft` (`LAIATH_MTP_FAST_DRAFT=0` -> per-session solo steps).
    let env_ok = std::env::var("LAIATH_MTP_FAST_DRAFT").ok().as_deref() != Some("0");
    // Exactly the inner `fast_ok` terms of `batched_mtp_draft_step_n_sessions_inner`.
    let fast_ok_terms = mtp.fc_dtype == 2
        && mtp.fc_soa.is_some()
        && mtp.attn_q_soa.is_some()
        && mtp.attn_k_soa.is_some()
        && mtp.attn_v_soa.is_some()
        && mtp.attn_output_soa.is_some()
        && super::bf16_act::is_enabled()
        && scratches.iter().all(|s| s.normed_bf16.is_some() && s.ffn_normed_bf16.is_some());
    // The existing MoE condition, unchanged.
    let moe_fused_m_ok = mtp.fc_dtype == 2
        && mtp.moe_gate_exps_soa.is_some()
        && mtp.moe_up_exps_soa.is_some()
        && mtp.moe_down_exps_soa.is_some()
        && mtp.moe_gate_shexp_soa.is_some()
        && mtp.moe_up_shexp_soa.is_some()
        && mtp.moe_down_shexp_soa.is_some()
        && mtp.moe_gate_inp_bf16.is_some()
        && super::bf16_act::is_enabled();
    let dense_arm = mtp.dense_ffn.as_ref().is_some_and(|d| {
        dense_ffn_fast_eligible(
            true,
            d.gate_soa.is_some(),
            d.up_soa.is_some(),
            d.down_soa.is_some(),
        )
    }) && scratches.iter().all(|s| s.expert_act_bf16.is_some());
    env_ok && fast_ok_terms && (moe_fused_m_ok || dense_arm)
}

#[cfg(all(feature = "sycl", test))]
mod fast_draft_gate_tests {
    use super::{dense_ffn_fast_eligible, mtp_bf16_scratch_lens, mtp_fast_draft_eligible};

    /// FIX2: bf16 transients cover every write (o_dim into ffn_normed_bf16, 2h into expert_act_bf16).
    #[test]
    fn mtp_bf16_scratch_lens_cover_all_writes() {
        assert_eq!(mtp_bf16_scratch_lens(5120, 24 * 256, 17408), (6144, 17408));
        assert_eq!(mtp_bf16_scratch_lens(4096, 32 * 128, 12288).0, 4096);
        assert_eq!(mtp_bf16_scratch_lens(5120, 6144, 8192).1, 10240);
    }

    /// D11 RT-140: every single false argument blocks the dense fast FFN.
    #[test]
    fn dense_ffn_fast_eligible_every_gate_blocks() {
        assert!(dense_ffn_fast_eligible(true, true, true, true));
        assert!(!dense_ffn_fast_eligible(false, true, true, true));
        assert!(!dense_ffn_fast_eligible(true, false, true, true));
        assert!(!dense_ffn_fast_eligible(true, true, false, true));
        assert!(!dense_ffn_fast_eligible(true, true, true, false));
    }

    /// M6: a head with fc_dtype=Q8_0 (8) and mixed Q4_K attn dtypes must
    /// never arm the Q4_0-only fast kernel, even if (hypothetically) every
    /// SOA/bf16 field were populated — the dtype check alone must block it.
    #[test]
    fn mixed_dtype_head_stays_off_fast_path() {
        let fc_dtype_q8_0 = 8u32; // Qwen3.8-27B fc dtype
        // attn_q/k/output = Q4_K (12), attn_v = Q6_K (14) on this checkpoint;
        // the eligibility check only takes fc_dtype, so the assertion is
        // that fc_dtype alone (8, not 2) is disqualifying regardless of the
        // SOA/bf16 flags passed.
        assert!(!mtp_fast_draft_eligible(fc_dtype_q8_0, true, true, true, true, true, true));
    }

    #[test]
    fn uniform_q4_0_head_is_eligible_when_soa_populated() {
        assert!(mtp_fast_draft_eligible(2, true, true, true, true, true, true));
    }

    #[test]
    fn q4_0_head_missing_soa_stays_off_fast_path() {
        assert!(!mtp_fast_draft_eligible(2, true, true, false, true, true, true));
    }
}

/// Does this MTP draft-attention shape need the shared `fa_decode_sdp_with_paging`
/// dispatch instead of the direct `..._decode_paged` kernels?
///
/// Only GQA-6 (Qwen3.8-27B: 24 Q / 4 KV / HD=256) does. The direct kernels gate
/// on `heads_per_kv == 8` (`esimd_attention_int4.cpp:265,490`), so GQA-6 always
/// falls through to the scalar bf16 path — which hard-caps at
/// `INT4_MAX_SEQ_LEN = 16384` and therefore has no landing at all past 16K
/// context. Ratio-8 shapes (Qwen3.6 / Gemma 4) are accepted by those kernels and
/// deliberately keep their original path: rerouting them would change which
/// kernel computes their draft attention for no functional gain.
#[cfg(feature = "sycl")]
#[inline]
fn mtp_draft_needs_shared_sdp(n_heads: usize, n_kv: usize, head_dim: usize) -> bool {
    n_heads == 24 && n_kv == 4 && head_dim == 256
}

#[cfg(feature = "sycl")]
fn mtp_draft_step_inner(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    prev_hidden: Option<&[f32]>,
    prev_token_id: u32,
    prev_token_device: Option<*const i32>,
    draft_pos: usize,
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    want_hidden_host: bool,
    argmax_slot: usize,
    paged: Option<MtpPagedSideChannel>,
) -> Result<MtpDraftResultSoa, anyhow::Error> {
    mtp_draft_step_inner_opt(
        mtp, main_weights, prev_hidden, prev_token_id, prev_token_device,
        draft_pos, buf, gpu, want_hidden_host, argmax_slot,
        /*skip_output_head=*/ false, /*skip_moe=*/ false, paged)
}

// Same as mtp_draft_step_inner but with two skip flags:
//
// `skip_output_head=true`: skip the final LM-head matmul + argmax +
// D→H. Used by MTP prefill (predicted-token logits at prefill
// positions are not consumed by the caller) AND by the batched MTP
// draft path (LM head fans out across N sessions in one call).
//
// `skip_moe=true`: return IMMEDIATELY after stage 7l (FFN norm). The
// function exits before issuing the MoE block, post-MoE residual,
// output_norm, and LM head. The post-FFN-norm bf16 hidden lives in
// `buf.ffn_normed_bf16` (and f32 in `buf.ffn_normed`). Used by the
// batched MTP draft path to factor MoE out into one batched
// `laiath_moe_fused_m` call across N stacked inputs.
//
// Note: `skip_moe` implies `skip_output_head` semantically — the
// downstream stages depend on `moe_accum` which the caller hasn't
// produced yet. Caller must set both to true. `skip_moe=false`
// runs the full pipeline (gated by `skip_output_head` for the LM
// head as before).
#[cfg(feature = "sycl")]
fn mtp_draft_step_inner_opt(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    prev_hidden: Option<&[f32]>,
    prev_token_id: u32,
    prev_token_device: Option<*const i32>,
    draft_pos: usize,
    buf: &mut MtpScratchBuffersQwen35Moe,
    gpu: &GpuDevice,
    want_hidden_host: bool,
    argmax_slot: usize,
    skip_output_head: bool,
    skip_moe: bool,
    paged: Option<MtpPagedSideChannel>,
) -> Result<MtpDraftResultSoa, anyhow::Error> {
    use laiath_kernels::{elementwise_q4_0 as elementwise, attention, dequant_q4_0 as klr_dequant};

    // G2 (perf-visibility #606): one MTP DRAFT step (decode-time). A spec round =
    // k=2 draft steps + 1 verify; this tags each draft so the round's draft vs
    // verify device cost is separable (was previously untagged → bled into the
    // verify segment / untagged). m=1 (single draft token).
    let _fwd = laiath_kernels::trace::FwdScope::new("mtp_draft|b=1|m=1");
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::MtpDraft);

    let h = main_weights.hidden_size;
    let eps = 1e-6_f32;
    let vocab_size = main_weights.vocab_size;

    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        if let Some(p) = prev_hidden {
            let hmx = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let hmn = p.iter().cloned().fold(f32::INFINITY, f32::min);
            let hm = p.iter().sum::<f32>() / p.len() as f32;
            eprintln!("[mtp_debug] INPUT hidden (host): min={hmn:.4} max={hmx:.4} mean={hm:.6} token={prev_token_id} pos={draft_pos}");
        } else {
            eprintln!("[mtp_debug] INPUT hidden (chained on-device from buf.normed) token={prev_token_id} pos={draft_pos}");
        }
    }

    // 1. Embed prev_token. Two paths:
    //    * prev_token_device=Some: device-side dequant-gather from
    //      main_weights.token_embd (Q4_0 on device). Writes one f32 row into
    //      buf.normed in one kernel launch; caller's token_id never touches
    //      host, so we avoid the 3-4 ms argmax_out.copy_to_host wait.
    //    * prev_token_device=None: legacy host lookup via embed_lookup(CPU)
    //      + H→D upload.
    let embd_dtype = {
        use crate::model::weights::tensor_dtype;
        tensor_dtype(&main_weights.gguf, "token_embd.weight")
    };
    // `token_embd_dropped` (LAIATH_DROP_TOKEN_EMBD_ARENA): no device table, so the token id is read
    // back from the device pointer and the same host row path runs (rows identical).
    let (prev_token_device, prev_token_id) = if main_weights.token_embd_dropped {
        match prev_token_device {
            Some(p) => (None, mtp_read_device_token(p)),
            None => (None, prev_token_id),
        }
    } else {
        (prev_token_device, prev_token_id)
    };
    let embd: Option<Vec<f32>> = if prev_token_device.is_none() {
        // Host row via `mtp_draft_embed_row` -> `embed_lookup_rot`: dequantises the
        // trunk's token_embd dtype (incl. PTQ1_0 type 143) and applies the inverse
        // Hadamard rotation exactly like the trunk's own embedding lookup.
        Some(mtp_draft_embed_row(main_weights, prev_token_id)?)
    } else {
        None  // device-gather path — no host-side dequant needed
    };

    // 2-3. RMSNorm on embedding and hidden — all on-device, no D↔H.
    //
    // Strategy: norm directly into the concat buffer's two halves. The
    // RMSNorm kernel reads the source row and writes to its output row; we
    // point the output at the appropriate half of `buf.concat`, eliminating
    // the D→H → CPU concat → H→D round-trip that was here before.
    //
    // ORDER MATTERS: the chained-draft path reads `buf.normed` (which holds
    // the previous draft's post-output_norm hidden) and copies it to
    // `buf.hidden`. We MUST do this BEFORE writing the embedding into
    // `buf.normed`, otherwise the chain reads the just-uploaded embedding.
    // skip_output_head when true + `prev_hidden=Some(empty)` means buf.hidden
    // was pre-populated by the caller (MTP prefill batched upload path).
    // Detected by an empty slice.
    let hidden_pre_populated = match prev_hidden {
        Some(s) => s.is_empty(),
        None => false,
    };
    match prev_hidden {
        Some(h_slice) if !hidden_pre_populated => {
            // Async H→D of last_hidden — we stage into `buf.hidden_host_scratch`
            // so the source outlives the async submit. Was blocking before
            // (copy_from_host → memcpy.wait()), ~2.5 ms/draft-step-0 wait.
            buf.hidden_host_scratch[..h].copy_from_slice(&h_slice[..h]);
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                    buf.hidden.as_mut_ptr() as *mut u8,
                    buf.hidden_host_scratch.as_ptr() as *const u8,
                    (h * std::mem::size_of::<f32>()) as i64,
                );
            }
        }
        Some(_) => {
            // hidden_pre_populated = true: buf.hidden already holds this
            // position's prev_hidden (uploaded in bulk by the caller).
            // No H→D needed — proceed with the embed + RMSNorm steps.
        }
        None => {
            // Chain: previous draft's post-output_norm hidden is in buf.normed.
            // Sync to ensure the previous step's output norm has fully written
            // buf.normed before we copy it. Without this, the async D→D copy
            // may race with the previous step's last kernels on some drivers.
            // OLD parity: commit 4a0cc563 "fix MTP chained draft race condition
            // — 88%→97% accept" — mtp_int4.rs:738-741.
            gpu.sync();
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                    buf.hidden.as_mut_ptr() as *mut u8,
                    buf.normed.as_ptr() as *const u8,
                    (h * std::mem::size_of::<f32>()) as i64,
                );
            }
        }
    }

    // Produce the embedding row into buf.normed.
    //   * Host path: embd = Some(Vec<f32>) — async H→D via normed_host_scratch.
    //   * Device gather: kernel reads main_weights.token_embd (Q4_0/Q8_0) at
    //     row=prev_token_device[0] and dequants directly into buf.normed.
    match (embd.as_ref(), prev_token_device) {
        (Some(embd_vec), _) => {
            buf.normed_host_scratch[..h].copy_from_slice(&embd_vec[..h]);
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                    buf.normed.as_mut_ptr() as *mut u8,
                    buf.normed_host_scratch.as_ptr() as *const u8,
                    (h * std::mem::size_of::<f32>()) as i64,
                );
            }
        }
        (None, Some(tok_ptr)) => {
            if embd_dtype == 143 {
                // C-K143G: device gather + rotate; host helper on a non-zero rc.
                mtp_draft_embed_143_device_or_host(
                    main_weights, tok_ptr, buf.normed.as_mut_ptr(), gpu,
                )?;
            } else {
            let rc = unsafe {
                match embd_dtype {
                    2 => klr_dequant::laiath_dequant_gather_row_q4_0(
                        main_weights.token_embd.as_ptr(), tok_ptr,
                        buf.normed.as_mut_ptr(), h as i32,
                    ),
                    8 => klr_dequant::laiath_dequant_gather_row_q8_0(
                        main_weights.token_embd.as_ptr(), tok_ptr,
                        buf.normed.as_mut_ptr(), h as i32,
                    ),
                    12 => klr_dequant::laiath_dequant_gather_row_q4_k(
                        main_weights.token_embd.as_ptr(), tok_ptr,
                        buf.normed.as_mut_ptr(), h as i32,
                    ),
                    _ => return Err(anyhow::anyhow!(
                        "MTP chained draft: dequant_gather not implemented for dtype {embd_dtype}"
                    )),
                }
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP dequant_gather_row failed (dtype={embd_dtype})")); }
            }
        }
        (None, None) => unreachable!("embd.is_none() implies prev_token_device.is_some() by construction"),
    }

    let swap = std::env::var("LAIATH_MTP_SWAP").is_ok();
    let (e_half_off, h_half_off) = if swap { (h, 0) } else { (0, h) };
    let concat_ptr = buf.concat.as_mut_ptr();
    let e_out_ptr = unsafe { concat_ptr.add(e_half_off) };
    let h_out_ptr = unsafe { concat_ptr.add(h_half_off) };

    // enorm: normed → concat[e_half]
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            buf.normed.as_ptr(), mtp.enorm.as_ptr(), e_out_ptr,
            1, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP enorm failed")); }

    // hnorm: hidden → concat[h_half]
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            buf.hidden.as_ptr(), mtp.hnorm.as_ptr(), h_out_ptr,
            1, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP hnorm failed")); }

    // Fast-draft dispatch flag. Enabled by default; opt out with
    // LAIATH_MTP_FAST_DRAFT=0 to fall back to the f32 path verbatim for
    // debugging numerical divergence. The fast path requires Q4_0 SOA
    // (populated at load time only when fc_dtype == 2) and pre-allocated
    // bf16 scratch shadows.
    let fast_draft = std::env::var("LAIATH_MTP_FAST_DRAFT").ok().as_deref() != Some("0")
        && mtp_fast_draft_eligible(
            mtp.fc_dtype,
            buf.normed_bf16.is_some(),
            buf.ffn_normed_bf16.is_some(),
            mtp.attn_q_soa.is_some(),
            mtp.attn_k_soa.is_some(),
            mtp.attn_v_soa.is_some(),
            mtp.attn_output_soa.is_some(),
        );
    // DRAFTEQ (V05, plan.md:1352): when the dense head is the fused batched one, the solo
    // step runs the SAME kernel sequence as Phase A (bf16 concat, then `_n_sessions` n=1
    // for FC, Q+gate, K, V and O) so its rows equal the batched rows bit for bit.
    let dense_mirror_ptrs = match (&mtp.dense_ffn, buf.dffn_solo_ptrs.as_ref()) {
        (Some(d), Some(p))
            if mtp.fc_soa.is_some()
                && buf.expert_act_bf16.is_some()
                && dense_ffn_fast_eligible(
                    fast_draft, d.gate_soa.is_some(), d.up_soa.is_some(), d.down_soa.is_some(),
                ) => Some(p.as_ptr() as *const u64),
        _ => None,
    };

    // 5+6. FC projection writes DIRECTLY into `buf.hidden`.
    let rc = if let Some(base) = dense_mirror_ptrs {
        let ab = buf.expert_act_bf16.as_ref().unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                buf.concat.as_ptr(), ab.as_mut_ptr(), (h * 2) as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP concat f32→bf16 failed")); }
        let (sc, qs) = mtp.fc_soa.as_ref().unwrap();
        // SAFETY: slots 6/7 of the 16-entry `dffn_solo_ptrs` (alloc) are FC in/out.
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                base.add(6) as *const *const u16, base.add(7) as *const *mut f32,
                h as i32, (h * 2) as i32, 1,
            )
        }
    } else {
        unsafe {
            super::utils::quant_matvec(
                mtp.fc_dtype,
                mtp.fc.as_ptr(), &mtp.fc_soa,
                buf.concat.as_ptr(), buf.hidden.as_mut_ptr(),
                h as i32, (h * 2) as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP FC projection failed")); }

    // Debug + dump paths — unchanged from original behavior. Only fire when
    // the LAIATH_MTP_DEBUG / LAIATH_MTP_DUMP env vars are set, so they don't
    // pollute the hot path. Skipped entirely otherwise (no D→H).
    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        let mut dbg = vec![0.0f32; h];
        buf.hidden.copy_to_host(&mut dbg)?;
        let mx = dbg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mn = dbg.iter().cloned().fold(f32::INFINITY, f32::min);
        let mean = dbg.iter().sum::<f32>() / dbg.len() as f32;
        eprintln!("[mtp_debug] fc_out(aliased as hidden): min={mn:.4} max={mx:.4} mean={mean:.6}");
    }
    if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_MTP") {
        if draft_pos >= 5 && draft_pos < 6 {
            std::fs::create_dir_all(&dir).ok();
            if let Some(p) = prev_hidden {
                super::forward::save_npy(
                    &std::path::Path::new(&dir).join("mtp_prev_hidden.npy"),
                    p, &[h],
                );
            }
            let mut fc_host = vec![0.0f32; h];
            buf.hidden.copy_to_host(&mut fc_host)?;
            super::forward::save_npy(
                &std::path::Path::new(&dir).join("mtp_fc_out.npy"),
                &fc_host, &[h],
            );
            eprintln!("[mtp_dump] Saved prev_hidden, fc_out to {dir} (kv_pos={})", buf.kv.kv_pos());
        }
    }

    // DEBUG: skip decoder layer, go straight to norm + LM head
    if laiath_diag::diag_env!("LAIATH_MTP_SKIP_DECODER").is_ok() {
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_mt(
                buf.hidden.as_ptr(), mtp.output_norm.as_ptr(), buf.normed.as_mut_ptr(),
                1, h as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP skip norm failed")); }
        let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
        let lm_in = mtp_lm_head_input(
            main_weights, buf.normed.as_ptr(), buf.rot.as_mut_ptr(), h,
        )?;
        let rc = unsafe {
            super::utils::quant_matvec_batched_soa_kq(
                main_weights.output_dtype,
                main_weights.output.as_ptr(), &no_soa, &main_weights.output_kq_soa,
                lm_in, buf.logits.as_mut_ptr(),
                1, vocab_size as i32, h as i32, gpu,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP skip LM head failed")); }
        let mut logits_host = vec![0.0f32; vocab_size];
        buf.logits.copy_to_host(&mut logits_host)?;
        let mut hidden_out = vec![0.0f32; h];
        buf.normed.copy_to_host(&mut hidden_out)?;
        let token_id = super::generate::argmax(&logits_host);
        if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
            eprintln!("[mtp_debug] SKIP_DECODER: draft_token={token_id}");
        }
        return Ok(MtpDraftResultSoa {
            token_id,
            logits: logits_host,
            hidden_state: Some(hidden_out),
        });
    }

    // 7. FA decoder layer — same pattern as main model FA layer
    //    (attn_norm → Q/K/V proj → interleaved split → norms → RoPE → attention → gate → out → ffn_norm → MoE)

    // (`fast_draft` is computed above, before the FC projection.)

    // 7a. attn_norm
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            buf.hidden.as_ptr(), mtp.attn_norm.as_ptr(), buf.normed.as_mut_ptr(),
            1, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP attn_norm failed")); }

    // Fast-path: mirror normed → normed_bf16 so the bf16in projections below
    // read a bf16-rounded input (matches main model's numerical path).
    if fast_draft {
        if let Some(ref nb) = buf.normed_bf16 {
            unsafe {
                let rc = elementwise::laiath_esimd_f32_to_bf16_copy(
                    buf.normed.as_ptr(), nb.as_mut_ptr(), h as i32);
                if rc != 0 { return Err(anyhow::anyhow!("MTP normed f32→bf16 failed")); }
            }
        }
    }

    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        gpu.sync();
        let mut nd = vec![0.0f32; h]; buf.normed.copy_to_host(&mut nd)?;
        let nmx = nd.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let nmn = nd.iter().cloned().fold(f32::INFINITY, f32::min);
        eprintln!("[mtp_debug] attn_normed[{nmn:.4},{nmx:.4}]");
        let mut hd = vec![0.0f32; h]; buf.hidden.copy_to_host(&mut hd)?;
        let hmx = hd.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let hmn = hd.iter().cloned().fold(f32::INFINITY, f32::min);
        eprintln!("[mtp_debug] hidden_pre_attn[{hmn:.4},{hmx:.4}]");
    }

    // 7b. Q+gate projection
    // MTP decoder reuses the same FA architecture as the main model, so the
    // shape comes from `main_weights`, not the MTP metadata (Qwen3.6: 16 Q /
    // 2 KV; Qwen3.8-27B: 24 Q / 4 KV — both at head_dim 256, Q+gate
    // interleaved).
    let n_heads = main_weights.n_heads;
    let n_kv = main_weights.n_kv_heads;
    let head_dim = main_weights.head_dim;
    let qg_dim = n_heads * head_dim * 2;

    let rc = if let Some(base) = dense_mirror_ptrs {
        let (sc, qs) = mtp.attn_q_soa.as_ref().unwrap();
        // SAFETY: slots 8/9 of `dffn_solo_ptrs` are Q+gate in/out.
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                base.add(8) as *const *const u16, base.add(9) as *const *mut f32,
                qg_dim as i32, h as i32, 1,
            )
        }
    } else if fast_draft {
        let (scales, qs) = mtp.attn_q_soa.as_ref().unwrap();
        let nb = buf.normed_bf16.as_ref().unwrap();
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                scales.as_ptr(), qs.as_ptr(),
                nb.as_ptr(), buf.q_gate.as_mut_ptr(),
                qg_dim as i32, h as i32,
            )
        }
    } else {
        unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                mtp.attn_q_dtype,
                mtp.attn_q.as_ptr(), buf.normed.as_ptr(), buf.q_gate.as_mut_ptr(),
                qg_dim as i32, h as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP Q+gate proj failed")); }

    // 7c. Split Q and gate from interleaved layout
    let rc = unsafe {
        elementwise::laiath_interleaved_split(
            buf.q_gate.as_ptr(), buf.q.as_mut_ptr(), buf.gate.as_mut_ptr(),
            n_heads as i32, head_dim as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP interleaved_split failed")); }

    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        gpu.sync();
        let mut q_dbg = vec![0.0f32; n_heads * head_dim]; buf.q.copy_to_host(&mut q_dbg)?;
        let mut g_dbg = vec![0.0f32; n_heads * head_dim]; buf.gate.copy_to_host(&mut g_dbg)?;
        let qmx = q_dbg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let qmn = q_dbg.iter().cloned().fold(f32::INFINITY, f32::min);
        let gmean = g_dbg.iter().sum::<f32>() / g_dbg.len() as f32;
        eprintln!("[mtp_debug] Q[{qmn:.3},{qmx:.3}] gate_mean={gmean:.4}  ref: Q[-6.2,6.2] gate_mean=0.317");
    }

    // 7d. K projection
    let k_dim = n_kv * head_dim;
    let rc = if let Some(base) = dense_mirror_ptrs {
        let (sc, qs) = mtp.attn_k_soa.as_ref().unwrap();
        // SAFETY: slots 10/11 of `dffn_solo_ptrs` are K in/out.
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                base.add(10) as *const *const u16, base.add(11) as *const *mut f32,
                k_dim as i32, h as i32, 1,
            )
        }
    } else if fast_draft {
        let (scales, qs) = mtp.attn_k_soa.as_ref().unwrap();
        let nb = buf.normed_bf16.as_ref().unwrap();
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                scales.as_ptr(), qs.as_ptr(),
                nb.as_ptr(), buf.k.as_mut_ptr(),
                k_dim as i32, h as i32,
            )
        }
    } else {
        unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                mtp.attn_k_dtype,
                mtp.attn_k.as_ptr(), buf.normed.as_ptr(), buf.k.as_mut_ptr(),
                k_dim as i32, h as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP K proj failed")); }

    // 7e. V projection
    let rc = if let Some(base) = dense_mirror_ptrs {
        let (sc, qs) = mtp.attn_v_soa.as_ref().unwrap();
        // SAFETY: slots 12/13 of `dffn_solo_ptrs` are V in/out.
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                base.add(12) as *const *const u16, base.add(13) as *const *mut f32,
                k_dim as i32, h as i32, 1,
            )
        }
    } else if fast_draft {
        let (scales, qs) = mtp.attn_v_soa.as_ref().unwrap();
        let nb = buf.normed_bf16.as_ref().unwrap();
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                scales.as_ptr(), qs.as_ptr(),
                nb.as_ptr(), buf.v.as_mut_ptr(),
                k_dim as i32, h as i32,
            )
        }
    } else {
        unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                mtp.attn_v_dtype,
                mtp.attn_v.as_ptr(), buf.normed.as_ptr(), buf.v.as_mut_ptr(),
                k_dim as i32, h as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP V proj failed")); }

    // 7f. Q norm, K norm
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.q.as_ptr(), mtp.attn_q_norm.as_ptr(), buf.q.as_mut_ptr(),
            n_heads as i32, head_dim as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP Q norm failed")); }

    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.k.as_ptr(), mtp.attn_k_norm.as_ptr(), buf.k.as_mut_ptr(),
            n_kv as i32, head_dim as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP K norm failed")); }

    // 7g. RoPE.
    //
    // Qwen3.5's MTP uses the SAME RoPE config as the main model:
    //   n_rot = partial_rotary_factor * head_dim = 0.25 * 256 = 64
    //   theta = rope.freq_base = 1e7
    // (Empirically verified against vLLM: cos_sim 0.9957 on prev_hidden and
    // 0.9972 on fc_out; MTP accept 96% on the "capital of France" prompt.
    // The earlier hardcoded (n_rot=256, theta=1e6) gave wrong attention and
    // was fixed alongside the output_norm-stage + kv_pos fixes.)
    //
    // Position: use `buf.kv_pos` — the KV-cache slot we're about to write.
    // Using `draft_pos` (= session.pos + i from the caller) creates an
    // off-by-one, since mtp_prefill does seq_len-1 iterations so the first
    // real draft should RoPE at kv_pos = seq_len - 1, not session.pos.
    //
    // Hardcoded until a future arch with a different MTP RoPE appears, at
    // which point promote to `config.mtp_rope`.
    let n_rot = 64_i32;
    let theta = 10_000_000.0_f32;
    // Async H→D — the blocking `copy_from_host` here was ~2.5 ms of pure
    // CPU wait (driver flushes the GPU command list on .wait() even for a
    // 4-byte transfer). The async variant enqueues without blocking; the
    // in-order queue ensures the subsequent RoPE kernels see the new pos.
    // We persist the host source in `buf.pos_host_scratch` so it outlives
    // the async memcpy (L0 memcpy requires the source to be live until
    // the GPU side drains, not just until submit returns).
    //
    // Vision-support epic Gap B: `+ buf.mrope_delta` mirrors the main
    // model's decode-time `session.pos + session.mrope_position_delta`
    // (decode.rs) — 0 for every text-only request (regression guard). Only
    // the RoPE angle shifts; the KV write below still uses the unshifted
    // `buf.kv.kv_pos()` physical slot index.
    buf.pos_host_scratch[0] = (buf.kv.kv_pos() as i64 + buf.mrope_delta) as i32;
    unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
            buf.positions.as_mut_ptr() as *mut u8,
            buf.pos_host_scratch.as_ptr() as *const u8,
            std::mem::size_of::<i32>() as i64,
        );
    }

    let rc = unsafe {
        elementwise::laiath_rope_neox(
            buf.q.as_ptr(), buf.q.as_mut_ptr(), buf.positions.as_ptr(),
            1, n_heads as i32, head_dim as i32, n_rot, theta,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP Q RoPE failed")); }

    let rc = unsafe {
        elementwise::laiath_rope_neox(
            buf.k.as_ptr(), buf.k.as_mut_ptr(), buf.positions.as_ptr(),
            1, n_kv as i32, head_dim as i32, n_rot, theta,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP K RoPE failed")); }

    // 7h. Write K/V to MTP KV cache, then attend to full context.
    // Scatters into `shared_mtp_pool` at `fa_layer_rank=0` via
    // `mtp_block_table_dev`.
    let kv_stride = n_kv * head_dim; // 512
    let pos = buf.kv.kv_pos();
    let (bt_dev, n_bps, ps) = match paged {
        Some(p) => (Some(p.block_table_dev), p.n_blocks_per_session, p.page_size),
        None => (None, 0, 0),
    };
    let rc = unsafe {
        buf.kv.write_k_single(
            buf.k.as_ptr(), pos as i32, kv_stride as i32,
            bt_dev, n_bps, ps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP KV write K failed")); }
    let rc = unsafe {
        buf.kv.write_v_single(
            buf.v.as_ptr(), pos as i32, kv_stride as i32,
            bt_dev, n_bps, ps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP KV write V failed")); }

    let seq_k = (pos + 1) as i32;
    let scale = 1.0 / (head_dim as f32).sqrt();
    // Use main-model AR decode's ESIMD 2-stage chunked SDP for bf16 KV.
    // For seq_k <= 512 prefer the non-chunked decode variant (lower
    // overhead on short contexts); for longer contexts use the chunked
    // kernel which splits along seq_k dimension for parallelism.
    let attn_in = buf.kv.attention_inputs(bt_dev, ps, n_bps);
    if mtp_draft_needs_shared_sdp(n_heads, n_kv, head_dim) {
        super::layers::attention_qwen::fa_decode_sdp_with_paging(
            buf.q.as_ptr(),
            std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(),
            buf.attn_out.as_mut_ptr(),
            buf.sdp_part_out.as_mut_ptr(),
            buf.sdp_part_max.as_mut_ptr(),
            buf.sdp_part_lse.as_mut_ptr(),
            /*kv_is_bf16*/ true,
            /*seq_q*/ 1,
            seq_k as usize,
            n_heads, n_kv, head_dim,
            scale,
            /*pos_start*/ pos,
            attn_in.k_pool_ptr, attn_in.v_pool_ptr, attn_in.block_table_dev,
            attn_in.page_size, attn_in.fa_layer_rank,
            /*window_len*/ 0,
        ).map_err(|e| anyhow::anyhow!("MTP attention (bf16 KV) failed: {e}"))?;
    } else {
        let rc = if seq_k <= 512 {
            unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_paged(
                    buf.q.as_ptr(), buf.attn_out.as_mut_ptr(),
                    1, seq_k, n_heads as i32, n_kv as i32, head_dim as i32,
                    scale, pos as i32,
                    attn_in.k_pool_ptr, attn_in.v_pool_ptr, attn_in.block_table_dev,
                    attn_in.page_size, attn_in.fa_layer_rank,
                    /*window_len*/ 0,
                )
            }
        } else {
            // Same dynamic chunk_size rule as the main AR decode dispatch in
            // layers/attention.rs — keep chunk_num <= 64 to avoid the scalar
            // bf16 fallback (~500x slower per call) at seq_k > 8192.
            let cs = std::cmp::max(128, ((seq_k + 63) / 64 + 15) & !15);
            unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(
                    buf.q.as_ptr(), buf.attn_out.as_mut_ptr(),
                    buf.sdp_part_out.as_mut_ptr(),
                    buf.sdp_part_max.as_mut_ptr(),
                    buf.sdp_part_lse.as_mut_ptr(),
                    1, seq_k, n_heads as i32, n_kv as i32, head_dim as i32,
                    scale, pos as i32, cs,
                    attn_in.k_pool_ptr, attn_in.v_pool_ptr, attn_in.block_table_dev,
                    attn_in.page_size, attn_in.fa_layer_rank,
                    /*window_len*/ 0,
                )
            }
        };
        if rc != 0 {
            // Fallback: scalar bf16 KV path if ESIMD decode kernel rejects shape.
            let attn_in2 = buf.kv.attention_inputs(bt_dev, ps, n_bps);
            let rc2 = unsafe {
                attention::laiath_gqa_attention_bf16_kv_paged(
                    buf.q.as_ptr(), buf.attn_out.as_mut_ptr(),
                    1, seq_k, n_heads as i32, n_kv as i32, head_dim as i32,
                    scale, pos as i32,
                    attn_in2.k_pool_ptr, attn_in2.v_pool_ptr, attn_in2.block_table_dev,
                    attn_in2.page_size, attn_in2.fa_layer_rank,
                    /*window_len*/ 0,
                )
            };
            if rc2 != 0 { return Err(anyhow::anyhow!("MTP attention (bf16 KV) failed")); }
        }
    }
    buf.kv.advance_kv_pos(1);

    // 7i. Gate: sigmoid(gate) * attn_out
    let o_dim = n_heads * head_dim;
    let rc = unsafe {
        elementwise::laiath_esimd_sigmoid(
            buf.gate.as_ptr(), buf.gate.as_mut_ptr(), o_dim as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP gate sigmoid failed")); }
    let rc = unsafe {
        elementwise::laiath_esimd_mul(
            buf.gate.as_ptr(), buf.attn_out.as_ptr(), buf.attn_out.as_mut_ptr(),
            o_dim as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP gate mul failed")); }

    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        gpu.sync();
        let mut ao = vec![0.0f32; o_dim]; buf.attn_out.copy_to_host(&mut ao)?;
        let amx = ao.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let amn = ao.iter().cloned().fold(f32::INFINITY, f32::min);
        eprintln!("[mtp_debug] gated_attn[{amn:.4},{amx:.4}]  ref: [-0.599,0.709]");
    }

    // 7j. Output projection.
    // Fast path: sync attn_out → bf16 scratch (reuse ffn_normed_bf16 as
    // transient bf16 input), then call bf16in. The ffn_normed_bf16 will be
    // overwritten later by the ffn_norm sync — safe reuse as a scratch.
    let rc = if fast_draft {
        let (scales, qs) = mtp.attn_output_soa.as_ref().unwrap();
        let bf_in = buf.ffn_normed_bf16.as_ref().unwrap();
        // Convert attn_out f32 → bf16 (scratch)
        let rc = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                buf.attn_out.as_ptr(), bf_in.as_mut_ptr(), o_dim as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP attn_out f32→bf16 failed")); }
        if let Some(base) = dense_mirror_ptrs {
            // SAFETY: slots 14/15 of `dffn_solo_ptrs` are O in (ffn_normed_bf16) / out (normed).
            unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                    scales.as_ptr(), qs.as_ptr(),
                    base.add(14) as *const *const u16, base.add(15) as *const *mut f32,
                    h as i32, o_dim as i32, 1,
                )
            }
        } else {
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                scales.as_ptr(), qs.as_ptr(),
                bf_in.as_ptr(), buf.normed.as_mut_ptr(),
                h as i32, o_dim as i32,
            )
        }
        }
    } else {
        unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                mtp.attn_o_dtype,
                mtp.attn_output.as_ptr(), buf.attn_out.as_ptr(), buf.normed.as_mut_ptr(),
                h as i32, o_dim as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP output proj failed")); }

    // 7k. Residual: hidden += attn_out
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.normed.as_ptr(), buf.hidden.as_mut_ptr(),
            h as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP attn residual failed")); }

    // DEBUG: check post-attention hidden
    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        gpu.sync();
        let mut dbg = vec![0.0f32; h];
        buf.hidden.copy_to_host(&mut dbg)?;
        let mx = dbg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mn = dbg.iter().cloned().fold(f32::INFINITY, f32::min);
        let has_nan = dbg.iter().any(|x| x.is_nan());
        eprintln!("[mtp_debug] post_attn_hidden: min={mn:.4} max={mx:.4} nan={has_nan}");
    }

    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        gpu.sync();
        let mut hd = vec![0.0f32; h]; buf.hidden.copy_to_host(&mut hd)?;
        let hmx = hd.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let hmn = hd.iter().cloned().fold(f32::INFINITY, f32::min);
        eprintln!("[mtp_debug] h_after_attn[{hmn:.4},{hmx:.4}]  ref: [-1.51,11.23]");
    }

    // 7l. FFN norm
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            buf.hidden.as_ptr(), mtp.ffn_norm.as_ptr(), buf.ffn_normed.as_mut_ptr(),
            1, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP ffn_norm failed")); }

    // Fast-path: sync ffn_normed → ffn_normed_bf16 for the bf16 router +
    // bf16in expert projections below.
    if fast_draft {
        if let Some(ref nb) = buf.ffn_normed_bf16 {
            unsafe {
                let rc = elementwise::laiath_esimd_f32_to_bf16_copy(
                    buf.ffn_normed.as_ptr(), nb.as_mut_ptr(), h as i32);
                if rc != 0 { return Err(anyhow::anyhow!("MTP ffn_normed f32→bf16 failed")); }
            }
        }
    }

    // Batched-MTP-draft hook: when `skip_moe` is set, return here
    // before the per-session MoE block. The caller (the batched draft
    // entry) is responsible for running ONE `laiath_moe_fused_m` call
    // over all N sessions' stacked `ffn_normed_bf16`, then for the
    // post-MoE residual + output_norm + LM head.
    //
    // Caller invariants the early-return preserves:
    // - `buf.hidden` (f32) holds the post-attn-residual hidden state.
    // - `buf.ffn_normed` (f32) holds the post-FFN-norm hidden state.
    // - `buf.ffn_normed_bf16` (Option<u16>) is populated when fast_draft.
    if skip_moe {
        return Ok(MtpDraftResultSoa {
            token_id: u32::MAX,
            logits: Vec::new(),
            hidden_state: None,
        });
    }

    // ADR-008 M3: dense-FFN draft compute. Mirrors `dense_mlp_forward`'s
    // `is_qwen_dense` arm (`dense_mlp.rs:276+`) — a plain 3-matvec SwiGLU
    // FFN, no router/experts — but on the MTP scratch buffers (`buf.expert_*`,
    // sized to `shared_intermediate` for this arch by ADR-008 M5) instead of
    // `ScratchBuffers`. Writes straight into `buf.moe_accum` so the shared
    // post-MoE residual add (`hidden += moe_accum`, stage 7n) is unchanged
    // for both branches. `dense_ffn.is_some()` is mutually exclusive with the
    // MoE branch below by construction (`load_embedded` populates exactly
    // one, never both — see `MtpHeadWeightsSoa::load_embedded`).
    if let Some(dense) = &mtp.dense_ffn {
        let intermediate = mtp_ffn_intermediate(&main_weights.config);

        // D11: solo n=1 on the SAME `_n_sessions` entry, SOA buffers and bf16 conversion the
        // batched path uses (DRAFTEQ: solo and batched rows bit-identical).
        let dense_fast = dense_ffn_fast_eligible(
            fast_draft,
            dense.gate_soa.is_some(),
            dense.up_soa.is_some(),
            dense.down_soa.is_some(),
        );
        if let (true, Some(ptrs), Some(act_bf16), Some(gs), Some(us), Some(ds)) = (
            dense_fast,
            buf.dffn_solo_ptrs.as_ref(),
            buf.expert_act_bf16.as_ref(),
            dense.gate_soa.as_ref(),
            dense.up_soa.as_ref(),
            dense.down_soa.as_ref(),
        ) {
            let base = ptrs.as_ptr() as *const u64;
            // SAFETY: `ptrs` holds 6 u64 device pointers; each call reads one input
            // pointer and one output pointer (arrays of length 1).
            let (in_g, out_g, in_u, out_u, in_d, out_d) = unsafe {(
                base as *const *const u16, base.add(1) as *const *mut f32,
                base.add(2) as *const *const u16, base.add(3) as *const *mut f32,
                base.add(4) as *const *const u16, base.add(5) as *const *mut f32,
            )};
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                    gs.0.as_ptr(), gs.1.as_ptr(), in_g, out_g, intermediate as i32, h as i32, 1,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN gate (n=1) failed: rc={rc}")); }
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                    us.0.as_ptr(), us.1.as_ptr(), in_u, out_u, intermediate as i32, h as i32, 1,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN up (n=1) failed: rc={rc}")); }
            let rc = unsafe {
                elementwise::laiath_esimd_swiglu(
                    buf.expert_gate.as_ptr(), buf.expert_up.as_ptr(),
                    buf.expert_act.as_mut_ptr(), intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN swiglu failed")); }
            let rc = unsafe {
                elementwise::laiath_esimd_f32_to_bf16_copy(
                    buf.expert_act.as_ptr(), act_bf16.as_mut_ptr(), intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN act f32→bf16 failed")); }
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                    ds.0.as_ptr(), ds.1.as_ptr(), in_d, out_d, h as i32, intermediate as i32, 1,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN down (n=1) failed: rc={rc}")); }
        } else {
        let rc = unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                dense.gate_dtype, dense.gate.as_ptr(), buf.ffn_normed.as_ptr(),
                buf.expert_gate.as_mut_ptr(), intermediate as i32, h as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN gate failed")); }

        let rc = unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                dense.up_dtype, dense.up.as_ptr(), buf.ffn_normed.as_ptr(),
                buf.expert_up.as_mut_ptr(), intermediate as i32, h as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN up failed")); }

        let rc = unsafe {
            elementwise::laiath_esimd_swiglu(
                buf.expert_gate.as_ptr(), buf.expert_up.as_ptr(),
                buf.expert_act.as_mut_ptr(), intermediate as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN swiglu failed")); }

        let rc = unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                dense.down_dtype, dense.down.as_ptr(), buf.expert_act.as_ptr(),
                buf.moe_accum.as_mut_ptr(), h as i32, intermediate as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP dense FFN down failed")); }
        }
    } else {
    // 7m. MoE FFN (non-fused, Q8_0 sequential — MTP experts are all Q8_0,
    //     unlike main model which uses Q4_K/Q5_K and the fused kernel)
    let moe_cfg = main_weights.config.moe();
    let intermediate = mtp_ffn_intermediate(&main_weights.config);
    let n_experts = moe_cfg.n_experts;
    let n_used = moe_cfg.n_experts_used;

    // Per-expert byte stride depends on the projection's quantization. Legacy
    // companion: all Q4_0(2)/Q8_0(8). Embedded head (#621): mixed — gate/up
    // Q4_K(12), down Q5_K(13). Block math: Q4_0=18B/32, Q8_0=34B/32, Q4_K=144B/256,
    // Q5_K=176B/256, Q6_K=210B/256. One expert's gate is [intermediate, h]; down
    // is [h, intermediate].
    let per_expert_bytes = |dtype: u32, rows: usize, cols: usize| -> Result<usize, anyhow::Error> {
        let elems = rows * cols;
        Ok(match dtype {
            2  => elems / 32 * 18,
            8  => elems / 32 * 34,
            12 => elems / 256 * 144,
            13 => elems / 256 * 176,
            14 => elems / 256 * 210,
            d  => return Err(anyhow::anyhow!("MTP expert stride: unsupported dtype {d}")),
        })
    };
    let gate_exp_stride = per_expert_bytes(mtp.gate_exp_dtype, intermediate, h)?;
    let up_exp_stride = per_expert_bytes(mtp.up_exp_dtype, intermediate, h)?;
    let down_exp_stride = per_expert_bytes(mtp.down_exp_dtype, h, intermediate)?;
    // Per-expert SOA strides (Q4_0 only): scales are fp16 per 32-elem block
    // (2 bytes), qs nibbles are 16 bytes per block. Used by the fast-path
    // MoE kernel swap below.
    let gate_exp_sc_stride = intermediate * (h / 32) * 2;
    let gate_exp_qs_stride = intermediate * (h / 32) * 16;
    let up_exp_sc_stride = gate_exp_sc_stride;
    let up_exp_qs_stride = gate_exp_qs_stride;
    let down_exp_sc_stride = h * (intermediate / 32) * 2;
    let down_exp_qs_stride = h * (intermediate / 32) * 16;

    // Router. Fast-path uses the bf16 ESIMD router (matches main model);
    // slow-path uses the f32 kernel.
    let rc = if fast_draft {
        let gi_bf = mtp.moe_gate_inp_bf16.as_ref().unwrap();
        let nb = buf.ffn_normed_bf16.as_ref().unwrap();
        unsafe {
            elementwise::laiath_esimd_matvec_bf16(
                gi_bf.as_ptr(), nb.as_ptr(),
                buf.router_logits.as_mut_ptr(),
                n_experts as i32, h as i32,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_matvec_f32(
                mtp.moe_gate_inp.as_ptr(), buf.ffn_normed.as_ptr(),
                buf.router_logits.as_mut_ptr(),
                n_experts as i32, h as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP router failed")); }

    // Top-k + softmax (GPU)
    let rc = unsafe {
        elementwise::laiath_top_k_softmax(
            buf.router_logits.as_ptr(), buf.top_k_indices.as_mut_ptr(),
            buf.top_k_weights.as_mut_ptr(), n_experts as i32, n_used as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP top-k failed")); }

    // --- Fused MoE path: single `laiath_moe_fused` call replaces the
    // 8-iteration expert loop + shared-expert chain below. Requires Q4_0
    // SOA on all six routed/shared MoE tensor pairs, bf16 input activation
    // (`ffn_normed_bf16`), and bf16 accumulator (`moe_accum_bf16`). The
    // fused kernel handles zero-init of accum, reads top-k indices/weights
    // directly from device memory (no D→H sync), and writes the bf16 result.
    // We then sync accum_bf16 → moe_accum (f32) so the downstream residual
    // add is unchanged.
    let use_fused_moe = fast_draft
        && mtp.moe_gate_exps_soa.is_some()
        && mtp.moe_up_exps_soa.is_some()
        && mtp.moe_down_exps_soa.is_some()
        && mtp.moe_gate_shexp_soa.is_some()
        && mtp.moe_up_shexp_soa.is_some()
        && mtp.moe_down_shexp_soa.is_some()
        && buf.ffn_normed_bf16.is_some()
        && buf.moe_accum_bf16.is_some();

    if use_fused_moe {
        let nb = buf.ffn_normed_bf16.as_ref().unwrap();
        let ac_bf16 = buf.moe_accum_bf16.as_ref().unwrap();
        let (ge_sc, ge_qs) = mtp.moe_gate_exps_soa.as_ref().unwrap();
        let (ue_sc, ue_qs) = mtp.moe_up_exps_soa.as_ref().unwrap();
        let (de_sc, de_qs) = mtp.moe_down_exps_soa.as_ref().unwrap();
        let (gs_sc, gs_qs) = mtp.moe_gate_shexp_soa.as_ref().unwrap();
        let (us_sc, us_qs) = mtp.moe_up_shexp_soa.as_ref().unwrap();
        let (ds_sc, ds_qs) = mtp.moe_down_shexp_soa.as_ref().unwrap();

        let rc = unsafe {
            elementwise::laiath_moe_fused(
                mtp.moe_gate_exps.as_ptr(), mtp.moe_up_exps.as_ptr(), mtp.moe_down_exps.as_ptr(),
                mtp.moe_gate_shexp.as_ptr(), mtp.moe_up_shexp.as_ptr(), mtp.moe_down_shexp.as_ptr(),
                mtp.moe_gate_inp_shexp.as_ptr() as *const f32,
                buf.ffn_normed.as_ptr(), buf.moe_accum.as_mut_ptr(),
                buf.top_k_indices.as_ptr() as *const i32,
                buf.top_k_weights.as_ptr() as *const f32,
                n_used as i32,
                intermediate as i32, h as i32, intermediate as i32,
                gate_exp_stride as i64, up_exp_stride as i64, down_exp_stride as i64,
                buf.expert_gate.as_mut_ptr(), buf.expert_up.as_mut_ptr(),
                buf.expert_act.as_mut_ptr(), buf.expert_down.as_mut_ptr(),
                buf.shared_gate.as_mut_ptr(), buf.shared_up.as_mut_ptr(),
                buf.shared_act.as_mut_ptr(), buf.shared_down.as_mut_ptr(),
                buf.shared_scalar.as_mut_ptr(),
                2, // down_dtype  = Q4_0
                2, // shexp_dtype = Q4_0
                2, // gate_up_dtype = Q4_0
                2, // down_shexp_dtype = Q4_0 (MTP path is Q4_0-only)
                gs_sc.as_ptr(), gs_qs.as_ptr(),
                us_sc.as_ptr(), us_qs.as_ptr(),
                ds_sc.as_ptr(), ds_qs.as_ptr(),
                ge_sc.as_ptr(), ge_qs.as_ptr(),
                ue_sc.as_ptr(), ue_qs.as_ptr(),
                de_sc.as_ptr(), de_qs.as_ptr(),
                nb.as_ptr(),
                ac_bf16.as_ptr() as *mut u16,
                // Q4_K routed gate/up SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                // Q5_K routed gate/up SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                // Shexp Q8_0 SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(),
                // Shexp Q6_K SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                // Down-exps Q4_K SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                // Down-exps Q6_K SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                // Down-exps Q8_0 SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(),
                // Down-exps Q5_K SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(),
                // skip_shexp: 0 — shexp handled inside kernel
                0,
                // Shexp Q4_K SOA (null: Q4_0 path)
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP MoE fused failed")); }

        // Sync bf16 accum → f32 for the existing f32 residual add.
        let rc = unsafe {
            elementwise::laiath_esimd_bf16_to_f32_copy(
                ac_bf16.as_ptr(), buf.moe_accum.as_mut_ptr(), h as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP MoE fused accum bf16→f32 failed")); }
    }

    // Download indices + weights to CPU for sequential dispatch (slow path only)
    let mut indices_host = vec![0i32; n_used];
    let mut weights_host = vec![0.0f32; n_used];
    if !use_fused_moe {
        buf.top_k_indices.copy_to_host(&mut indices_host)?;
        buf.top_k_weights.copy_to_host(&mut weights_host)?;
    }

    // Zero accumulator (slow path only; fused kernel zeroes internally).
    if !use_fused_moe {
        let rc = unsafe { elementwise::laiath_zero(buf.moe_accum.as_mut_ptr(), h as i32) };
        if rc != 0 { return Err(anyhow::anyhow!("MTP moe zero failed")); }
    }

    // Process each selected expert sequentially. For each one we run
    // gate+up matvecs → SwiGLU → down matvec → weighted accum.
    //
    // Fast path (Q4_0 SOA): gate/up read bf16 input (ffn_normed_bf16) via
    //   `laiath_esimd_dequant_matvec_q4_0_soa_bf16in`.
    //   The f32 SwiGLU output is converted to bf16 (reusing the free
    //   `expert_gate` slot as a transient bf16 buffer) and fed to the
    //   bf16in down-proj. Result accumulates as f32 (unchanged behavior).
    // Slow path: f32 `dequant_matvec_by_dtype` for all three projections.
    if !use_fused_moe {
    for e in 0..n_used {
        let expert_idx = indices_host[e] as usize;
        let weight = weights_host[e];

        if fast_draft {
            let (ge_sc_base, ge_qs_base) = mtp.moe_gate_exps_soa.as_ref().unwrap();
            let (ue_sc_base, ue_qs_base) = mtp.moe_up_exps_soa.as_ref().unwrap();
            let (de_sc_base, de_qs_base) = mtp.moe_down_exps_soa.as_ref().unwrap();
            let nb = buf.ffn_normed_bf16.as_ref().unwrap();

            let ge_sc = unsafe { ge_sc_base.as_ptr().add(expert_idx * gate_exp_sc_stride) };
            let ge_qs = unsafe { ge_qs_base.as_ptr().add(expert_idx * gate_exp_qs_stride) };
            let ue_sc = unsafe { ue_sc_base.as_ptr().add(expert_idx * up_exp_sc_stride) };
            let ue_qs = unsafe { ue_qs_base.as_ptr().add(expert_idx * up_exp_qs_stride) };
            let de_sc = unsafe { de_sc_base.as_ptr().add(expert_idx * down_exp_sc_stride) };
            let de_qs = unsafe { de_qs_base.as_ptr().add(expert_idx * down_exp_qs_stride) };

            // gate = Q4_0 SOA bf16in(gate_exp[expert], ffn_normed_bf16)
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                    ge_sc, ge_qs, nb.as_ptr(), buf.expert_gate.as_mut_ptr(),
                    intermediate as i32, h as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert gate (fast) failed")); }

            // up = Q4_0 SOA bf16in(up_exp[expert], ffn_normed_bf16)
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                    ue_sc, ue_qs, nb.as_ptr(), buf.expert_up.as_mut_ptr(),
                    intermediate as i32, h as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert up (fast) failed")); }

            // SwiGLU: expert_act = silu(expert_gate) * expert_up (f32)
            let rc = unsafe {
                elementwise::laiath_esimd_swiglu(
                    buf.expert_gate.as_ptr(), buf.expert_up.as_ptr(),
                    buf.expert_act.as_mut_ptr(), intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert swiglu (fast) failed")); }

            // Convert expert_act f32 → bf16 in-place reusing expert_gate
            // slot (free after swiglu). Then down-proj reads bf16 input.
            let expert_act_bf16 = buf.expert_gate.as_mut_ptr() as *mut u16;
            let rc = unsafe {
                elementwise::laiath_esimd_f32_to_bf16_copy(
                    buf.expert_act.as_ptr(),
                    expert_act_bf16,
                    intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert swiglu f32→bf16 failed")); }

            // down = Q4_0 SOA bf16in(down_exp[expert], expert_act_bf16)
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                    de_sc, de_qs, expert_act_bf16, buf.expert_down.as_mut_ptr(),
                    h as i32, intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert down (fast) failed")); }
        } else {
            let gate_ptr = unsafe { mtp.moe_gate_exps.as_ptr().add(expert_idx * gate_exp_stride) };
            let up_ptr = unsafe { mtp.moe_up_exps.as_ptr().add(expert_idx * up_exp_stride) };
            let down_ptr = unsafe { mtp.moe_down_exps.as_ptr().add(expert_idx * down_exp_stride) };

            let rc = unsafe {
                super::forward::int4::dequant_matvec_by_dtype(
                    mtp.gate_exp_dtype,
                    gate_ptr, buf.ffn_normed.as_ptr(), buf.expert_gate.as_mut_ptr(),
                    intermediate as i32, h as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert gate failed")); }

            let rc = unsafe {
                super::forward::int4::dequant_matvec_by_dtype(
                    mtp.up_exp_dtype,
                    up_ptr, buf.ffn_normed.as_ptr(), buf.expert_up.as_mut_ptr(),
                    intermediate as i32, h as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert up failed")); }

            let rc = unsafe {
                elementwise::laiath_esimd_swiglu(
                    buf.expert_gate.as_ptr(), buf.expert_up.as_ptr(),
                    buf.expert_act.as_mut_ptr(), intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert swiglu failed")); }

            let rc = unsafe {
                super::forward::int4::dequant_matvec_by_dtype(
                    mtp.down_exp_dtype,
                    down_ptr, buf.expert_act.as_ptr(), buf.expert_down.as_mut_ptr(),
                    h as i32, intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MTP expert down failed")); }
        }

        // accum += weight * down (f32, unchanged)
        let rc = unsafe {
            elementwise::laiath_scaled_add(
                buf.moe_accum.as_mut_ptr(), buf.expert_down.as_ptr(),
                weight, h as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP expert scaled_add failed")); }
    }

    // Shared expert: gate_shexp, up_shexp, down_shexp. Fast path uses the
    // ESIMD bf16 dot-sigmoid + Q4_0 SOA bf16in projections. Slow path stays
    // on f32 kernels (unchanged).
    let rc = if fast_draft {
        let nb = buf.ffn_normed_bf16.as_ref().unwrap();
        unsafe {
            elementwise::laiath_esimd_dot_sigmoid_bf16(
                mtp.moe_gate_inp_shexp.as_ptr() as *const f32,
                nb.as_ptr(), buf.shared_scalar.as_mut_ptr(), h as i32,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_dot_sigmoid(
                mtp.moe_gate_inp_shexp.as_ptr() as *const f32,
                buf.ffn_normed.as_ptr(), buf.shared_scalar.as_mut_ptr(), h as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP shared gate_inp failed")); }

    let rc = if fast_draft {
        let (sc, qs) = mtp.moe_gate_shexp_soa.as_ref().unwrap();
        let nb = buf.ffn_normed_bf16.as_ref().unwrap();
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                sc.as_ptr(), qs.as_ptr(), nb.as_ptr(),
                buf.shared_gate.as_mut_ptr(), intermediate as i32, h as i32,
            )
        }
    } else {
        unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                mtp.fc_dtype,
                mtp.moe_gate_shexp.as_ptr(), buf.ffn_normed.as_ptr(),
                buf.shared_gate.as_mut_ptr(), intermediate as i32, h as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP shared gate failed")); }

    let rc = if fast_draft {
        let (sc, qs) = mtp.moe_up_shexp_soa.as_ref().unwrap();
        let nb = buf.ffn_normed_bf16.as_ref().unwrap();
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                sc.as_ptr(), qs.as_ptr(), nb.as_ptr(),
                buf.shared_up.as_mut_ptr(), intermediate as i32, h as i32,
            )
        }
    } else {
        unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                mtp.fc_dtype,
                mtp.moe_up_shexp.as_ptr(), buf.ffn_normed.as_ptr(),
                buf.shared_up.as_mut_ptr(), intermediate as i32, h as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP shared up failed")); }

    let rc = unsafe {
        elementwise::laiath_esimd_swiglu(
            buf.shared_gate.as_ptr(), buf.shared_up.as_ptr(),
            buf.shared_act.as_mut_ptr(), intermediate as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP shared swiglu failed")); }

    let rc = if fast_draft {
        let (sc, qs) = mtp.moe_down_shexp_soa.as_ref().unwrap();
        // Convert shared_act f32 → bf16 in a transient scratch slot.
        // Reuse `shared_gate` (free after swiglu) as the bf16 buffer.
        let sa_bf16 = buf.shared_gate.as_mut_ptr() as *mut u16;
        let rc = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                buf.shared_act.as_ptr(), sa_bf16, intermediate as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP shared_act f32→bf16 failed")); }
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                sc.as_ptr(), qs.as_ptr(), sa_bf16,
                buf.shared_down.as_mut_ptr(), h as i32, intermediate as i32,
            )
        }
    } else {
        unsafe {
            super::forward::int4::dequant_matvec_by_dtype(
                mtp.fc_dtype,
                mtp.moe_down_shexp.as_ptr(), buf.shared_act.as_ptr(),
                buf.shared_down.as_mut_ptr(), h as i32, intermediate as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP shared down failed")); }

    // accum += shared_scalar * shared_down
    let rc = unsafe {
        elementwise::laiath_scaled_add_ptr(
            buf.moe_accum.as_mut_ptr(), buf.shared_down.as_ptr(),
            buf.shared_scalar.as_ptr(), h as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP shared scaled_add failed")); }
    } // end if !use_fused_moe (slow path block)
    } // end else (MoE branch, ADR-008 M3)

    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        gpu.sync();
        let mut mo = vec![0.0f32; h]; buf.moe_accum.copy_to_host(&mut mo)?;
        let mmx = mo.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mmn = mo.iter().cloned().fold(f32::INFINITY, f32::min);
        eprintln!("[mtp_debug] moe_accum[{mmn:.4},{mmx:.4}]  ref: [-0.361,0.432]");
    }

    // 7n. FFN residual: hidden += moe_out
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(),
            h as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP ffn residual failed")); }

    // 8. MTP output_norm + shared LM head → draft logits.
    // Fast path: output_norm writes to f32 `normed`, we additionally sync
    // to `normed_bf16`, then the LM head reads bf16 via the main model's
    // shared SOA pair — bit-identical to decode_step_fast's LM head when
    // LAIATH_LM_HEAD_BF16IN=1 (the default).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            buf.hidden.as_ptr(), mtp.output_norm.as_ptr(), buf.normed.as_mut_ptr(),
            1, h as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP final norm failed")); }

    // MTP prefill fast-path: skip LM head + argmax + D→H entirely. The
    // predicted-token logits at prefill positions 0..seq_len-1 are not
    // consumed by the caller (mtp_prefill_soa only builds the KV cache).
    // Saves one dense matvec + argmax + 4-byte D→H per prefill step.
    if skip_output_head {
        // BISECT: keep a subset of the LM-head-path work to find which of
        // {f32→bf16 copy, lm-head matmul, argmax} the short-prompt accept
        // rate depends on. LAIATH_MTP_SKIP_BISECT = bitmask:
        //   0: skip everything (original skip path)
        //   1: keep f32→bf16 copy only
        //   2: keep lm-head matmul (requires 1 too)
        //   3: keep copy + matmul + argmax (full compute, just no D→H)
        let bisect = laiath_diag::diag_env!("LAIATH_MTP_SKIP_BISECT")
            .ok().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
        if bisect >= 1 && buf.normed_bf16.is_some() {
            let nb = buf.normed_bf16.as_ref().unwrap();
            unsafe {
                elementwise::laiath_esimd_f32_to_bf16_copy(
                    buf.normed.as_ptr(), nb.as_mut_ptr(), h as i32);
            }
        }
        if bisect >= 2
            && fast_draft
            && main_weights.output_dtype == 2
            && main_weights.output_soa.is_some()
            && buf.normed_bf16.is_some()
        {
            let nb = buf.normed_bf16.as_ref().unwrap();
            let (sc, qs) = main_weights.output_soa.as_ref().unwrap();
            unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                    sc.as_ptr(), qs.as_ptr(),
                    nb.as_ptr(), buf.logits.as_mut_ptr(),
                    vocab_size as i32, h as i32);
            }
        }
        if bisect >= 3 {
            let argmax_slot_ptr = unsafe {
                buf.argmax_out.as_mut_ptr().add(argmax_slot)
            };
            unsafe {
                elementwise::laiath_argmax_f32(
                    buf.logits.as_ptr(),
                    vocab_size as i32, 0, 0, argmax_slot_ptr);
            }
        }
        let token_id = u32::MAX;
        let hidden_state: Option<Vec<f32>> = if want_hidden_host {
            let mut hv = vec![0.0f32; h];
            buf.normed.copy_to_host(&mut hv)?;
            Some(hv)
        } else { None };
        return Ok(MtpDraftResultSoa { token_id, logits: Vec::new(), hidden_state });
    }

    // Fast path: bf16-in LM head via either Q4_0 SOA (Q4_0 models) or
    // K-quant SOA (Q4_K_M / Q5_K_M / Q6_K / Q8_0 models). Mirrors the
    // main AR decode's LM-head dispatch in forward.rs so MTP draft
    // doesn't fall back to the slow per-element Q6_K GEMV kernel
    // (previously ~6.5 ms on Q4_K_M, 22% of draft step).
    let lm_fast_q4_0 = fast_draft
        && main_weights.output_dtype == 2
        && main_weights.output_soa.is_some()
        && buf.normed_bf16.is_some();
    let lm_fast_kq = buf.normed_bf16.is_some()
        && super::utils::has_bf16_matvec_input(
            main_weights.output_dtype,
            &main_weights.output_soa,
            &main_weights.output_kq_soa);

    let rc = if lm_fast_q4_0 {
        let nb = buf.normed_bf16.as_ref().unwrap();
        let rc_sync = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                buf.normed.as_ptr(), nb.as_mut_ptr(), h as i32)
        };
        if rc_sync != 0 { return Err(anyhow::anyhow!("MTP final normed f32→bf16 failed")); }
        let (sc, qs) = main_weights.output_soa.as_ref().unwrap();
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                sc.as_ptr(), qs.as_ptr(),
                nb.as_ptr(), buf.logits.as_mut_ptr(),
                vocab_size as i32, h as i32,
            )
        }
    } else if lm_fast_kq {
        // K-quant SOA bf16-in: same dispatcher AR decode uses.
        let nb = buf.normed_bf16.as_ref().unwrap();
        let rc_sync = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                buf.normed.as_ptr(), nb.as_mut_ptr(), h as i32)
        };
        if rc_sync != 0 { return Err(anyhow::anyhow!("MTP final normed f32→bf16 (kq) failed")); }
        unsafe {
            super::utils::quant_matvec_bf16in(
                main_weights.output_dtype,
                main_weights.output.as_ptr(),
                &main_weights.output_soa,
                &main_weights.output_kq_soa,
                nb.as_ptr(), buf.logits.as_mut_ptr(),
                vocab_size as i32, h as i32,
            )
        }
    } else {
        let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
        let lm_in = mtp_lm_head_input(
            main_weights, buf.normed.as_ptr(), buf.rot.as_mut_ptr(), h,
        )?;
        unsafe {
            super::utils::quant_matvec_batched_soa_kq(
                main_weights.output_dtype,
                main_weights.output.as_ptr(), &no_soa, &main_weights.output_kq_soa,
                lm_in, buf.logits.as_mut_ptr(),
                1, vocab_size as i32, h as i32, gpu,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP LM head failed")); }

    // 9. Device argmax over draft logits. Writes to argmax_out[argmax_slot];
    // chained callers read slot N-1 as the next step's token index and skip
    // the D→H entirely. Non-chained (legacy) callers still get token_id on
    // host via a 4-byte D→H immediately below.
    let argmax_slot_ptr = unsafe {
        buf.argmax_out.as_mut_ptr().add(argmax_slot)
    };
    let rc = unsafe {
        elementwise::laiath_argmax_f32(
            buf.logits.as_ptr(),
            vocab_size as i32,
            0, // eos_id unused by MTP draft (no eos masking here)
            0, // mask_eos = false
            argmax_slot_ptr,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MTP device argmax failed")); }
    // Legacy / debug callers need the token_id eagerly → keep the 4-byte
    // D→H. The chained spec-decode loop batches all k tokens in ONE D→H
    // at end of k-loop, so it passes `prev_token_device=Some(_)` and
    // receives a sentinel u32::MAX here.
    let token_id = if prev_token_device.is_some() {
        u32::MAX  // sentinel — caller's batched D→H will fetch the real id
    } else {
        let mut token_host = [0i32; 1];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                token_host.as_mut_ptr() as *mut u8,
                argmax_slot_ptr as *const u8,
                std::mem::size_of::<i32>() as i64,
            );
        }
        token_host[0] as u32
    };

    // Hidden state stays on-device in `buf.normed` for the next
    // mtp_draft_step chained call. Only materialize to host when the caller
    // explicitly requests it (debug/dump paths, or when generate.rs needs
    // the bonus hidden for the next verify round).
    let hidden_out: Option<Vec<f32>> = if want_hidden_host
        || laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok()
        || laiath_diag::diag_env!("LAIATH_DUMP_MTP").is_ok()
    {
        let mut hv = vec![0.0f32; h];
        buf.normed.copy_to_host(&mut hv)?;
        Some(hv)
    } else {
        None
    };

    // Debug / dump paths — unchanged. Gated on env vars; no D→H on hot path.
    let mut logits_host: Vec<f32> = Vec::new();
    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok()
        || laiath_diag::diag_env!("LAIATH_DUMP_MTP").is_ok()
    {
        logits_host = vec![0.0f32; vocab_size];
        buf.logits.copy_to_host(&mut logits_host)?;
    }

    if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_MTP") {
        if draft_pos >= 5 && draft_pos < 6 {
            super::forward::save_npy(
                &std::path::Path::new(&dir).join("mtp_logits.npy"),
                &logits_host, &[vocab_size],
            );
            if let Some(ref hv) = hidden_out {
                super::forward::save_npy(
                    &std::path::Path::new(&dir).join("mtp_hidden_out.npy"),
                    hv, &[h],
                );
            }
            eprintln!("[mtp_dump] Saved logits, hidden_out to {dir} (kv_pos={})", buf.kv.kv_pos());
            unsafe { std::env::remove_var("LAIATH_DUMP_MTP"); }
        }
    }

    if laiath_diag::diag_env!("LAIATH_MTP_DEBUG").is_ok() {
        let lmax = logits_host.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lmin = logits_host.iter().cloned().fold(f32::INFINITY, f32::min);
        let lmean = logits_host.iter().sum::<f32>() / logits_host.len() as f32;
        let near_max = logits_host.iter().filter(|&&v| v > lmax - 1.0).count();
        eprintln!("[mtp_debug] LOGITS: min={lmin:.2} max={lmax:.2} mean={lmean:.4} near_max(1.0)={near_max} → token={token_id}");
    }

    Ok(MtpDraftResultSoa {
        token_id,
        logits: logits_host,
        hidden_state: hidden_out,
    })
}

/// Per-session input descriptor for the batched MTP draft step.
///
/// Carries the inputs that vary per session (confirmed prev_token,
/// hidden state for step 0, draft start position) and the outputs
/// the caller harvests after the k-loop (`draft_tokens` filled by the
/// batched D→H of `multi_argmax_dev`, `mtp_kv_checkpoint` captured
/// before the k-loop and consumed by the verify-time rollback).
///
/// The non-varying inputs (`MtpHeadWeightsSoa`, `ModelWeights`,
/// `GpuDevice`, `k`) are passed once at the entry-point boundary.
#[cfg(feature = "sycl")]
pub struct SessionMtpInputs<'a> {
    /// Confirmed prev_token from the verify phase. Used as the host
    /// token for step 0 (`mtp_draft_step_soa` path).
    pub last_confirmed: u32,
    /// Hidden state slice for step 0 (host-resident, length =
    /// hidden_size). Used as the prev_hidden input for step 0.
    pub last_hidden: &'a [f32],
    /// Draft start position. Each step `i` uses `draft_start_pos + i`
    /// for RoPE / KV write. Per-session because sessions may be at
    /// different positions in their respective contexts.
    pub draft_start_pos: usize,
    /// Output: filled with `k` u32 tokens after the k-loop. Caller
    /// must pre-size to capacity `k`. Step 0's token is captured
    /// host-side from `mtp_draft_step_soa`'s return; steps 1..k-1
    /// are filled with `u32::MAX` sentinels and resolved by the
    /// caller's batched D→H of the per-session `argmax_out` slot.
    pub draft_tokens: &'a mut Vec<u32>,
    /// Output: MTP KV checkpoint captured BEFORE the k-loop. Consumed
    /// by `step_spec_verify_batched`'s post-verify rollback for any
    /// session whose draft was not fully accepted.
    pub mtp_kv_checkpoint: &'a mut usize,
}

/// Batched Phase A for `batched_mtp_draft_step_n_sessions`: runs MTP
/// head stages 1-7l (embed → enorm/hnorm → FC → attn-norm → Q/K/V proj
/// → split → Q/K-norm → RoPE → KV-write → FA SDP → gate → output_proj
/// → residual → ffn_norm) across N sessions for a single draft step,
/// with the 5 Q4_0 weight-load-heavy matvecs (FC, Q+gate, K, V,
/// output_proj) issued as ONE pointer-array `_n_sessions` kernel call
/// each instead of N per-session calls. The element-wise stages
/// (RMSNorm, sigmoid, mul, residual, copy, RoPE, KV-write, SDP) remain
/// per-session because their weight footprint is negligible and the
/// per-session paging / position state forbids batching without new
/// ragged kernels (out of scope this PR — see PR #561 description).
///
/// On entry for step ≥ 1, each session's `prev_token_device` is read
/// from `multi_argmax[(step-1)*N + sess]` (the prior step's batched
/// argmax slot), preserving the chain semantics from the per-session
/// `mtp_draft_step_chained` path.
///
/// On exit each per-session `MtpScratchBuffersQwen35Moe` holds:
///   - `buf.hidden` (f32) — post-attn-residual hidden (input to FFN-norm)
///   - `buf.ffn_normed` (f32) — post-FFN-norm hidden (caller's MoE
///     input upstack source)
///   - `buf.ffn_normed_bf16` (Option<u16>) — bf16 mirror of ffn_normed
///     (caller's batched MoE input)
///   - `buf.kv` advanced by 1 position (KV-write of this step's K/V)
///
/// Math-equivalence guarantee (AC1): argmax token id per session per
/// step matches `mtp_draft_step_chained_skip_moe_lm`. Bf16 truncation
/// of FC inputs is the only numerical delta vs the original f32-in FC
/// path; verified non-flipping by `cb_batch_n_m_draft_paged_equiv_test`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn batched_mtp_draft_step_n_sessions_inner(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    slots: &mut [SessionMtpInputs<'_>],
    scratches: &mut [&mut MtpScratchBuffersQwen35Moe],
    batched_scratch: &mut super::mtp_scratch_pool::MtpBatchedScratch,
    paged: &MtpPagedSideChannelBatched<'_>,
    step: usize,
    gpu: &GpuDevice,
    cascade_shared_len: usize,
    // Mem-fit reuse (2026-06-14): the draft cascade's N-partitioned SDP
    // partials. These are NOT owned by `batched_scratch` any more — the
    // caller passes the VERIFY cascade's `sdp_part_*` buffer (in the primary
    // session's `multi_scratch`). Draft and verify run sequentially within a
    // scheduler round (draft fully syncs via the argmax D→H before verify
    // starts; verify fully syncs before the next round's draft), so the two
    // never read/write these buffers concurrently. Verify's buffer is sized
    // for M≤CASCADE_VERIFY_M(4); the draft (m=1) needs ¼ of it → always fits.
    cascade_part_out: *mut f32,
    cascade_part_max: *mut f32,
    cascade_part_lse: *mut f32,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::{elementwise_q4_0 as elementwise, attention};

    let n = slots.len();
    let h = main_weights.hidden_size;
    let eps = 1e-6_f32;
    let n_heads = main_weights.n_heads;
    let n_kv = main_weights.n_kv_heads;
    let head_dim = main_weights.head_dim;
    let qg_dim = n_heads * head_dim * 2;
    let k_dim = n_kv * head_dim;
    let o_dim = n_heads * head_dim;

    // Q4_0 SOA fast-path is a precondition for the 5 batched matvecs.
    // Falls back to per-session `_skip_moe_lm` if any weight slot is
    // missing — same eligibility criterion as the per-session fast_draft
    // gate in mtp_draft_step_inner_opt.
    let fast_ok = mtp.fc_dtype == 2
        && mtp.fc_soa.is_some()
        && mtp.attn_q_soa.is_some()
        && mtp.attn_k_soa.is_some()
        && mtp.attn_v_soa.is_some()
        && mtp.attn_output_soa.is_some()
        && super::bf16_act::is_enabled()
        && scratches.iter().all(|s| s.normed_bf16.is_some() && s.ffn_normed_bf16.is_some());
    if !fast_ok {
        // Fallback: keep the original per-session pipeline. AC1 still
        // holds because this is exactly the prior implementation.
        for sess in 0..n {
            MTP_DRAFT_PER_SESSION_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let per_session_paged = MtpPagedSideChannel {
                block_table_dev: paged.block_tables_dev[sess],
                page_size: paged.page_size,
                n_blocks_per_session: paged.n_blocks_per_session[sess],
            };
            let draft_pos = slots[sess].draft_start_pos + step;
            if step == 0 {
                mtp_draft_step_soa_skip_moe_lm(
                    mtp, main_weights,
                    Some(slots[sess].last_hidden),
                    slots[sess].last_confirmed,
                    draft_pos, scratches[sess], gpu,
                    Some(per_session_paged),
                )?;
            } else {
                let prev_ptr = unsafe {
                    batched_scratch.multi_argmax.as_ptr().add((step - 1) * n + sess) as *const i32
                };
                mtp_draft_step_chained_skip_moe_lm(
                    mtp, main_weights, prev_ptr,
                    draft_pos, scratches[sess], gpu,
                    /*argmax_slot=*/ step,
                    Some(per_session_paged),
                )?;
            }
        }
        return Ok(());
    }

    // === Stages 1-3: per-session embed + enorm/hnorm into concat halves ===
    // The chained-draft path (step ≥ 1) reads `buf.normed` from the prior
    // step (post-output_norm hidden) and copies it to `buf.hidden`. We
    // sync once before stage 1 to mirror the per-session path's race-fix
    // (commit 4a0cc563).
    let swap = std::env::var("LAIATH_MTP_SWAP").is_ok();
    let (e_half_off, h_half_off) = if swap { (h, 0) } else { (0, h) };
    let embd_dtype = {
        use crate::model::weights::tensor_dtype;
        tensor_dtype(&main_weights.gguf, "token_embd.weight")
    };

    if step >= 1 {
        // Match inner_opt's chained-path sync before D→D copy of normed→hidden.
        gpu.sync();
    }

    for sess in 0..n {
        let buf = &mut *scratches[sess];

        // Hidden source: step 0 = host upload of last_hidden; step ≥ 1 =
        // D→D copy from the prior step's normed (post-output_norm hidden).
        if step == 0 {
            buf.hidden_host_scratch[..h].copy_from_slice(&slots[sess].last_hidden[..h]);
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                    buf.hidden.as_mut_ptr() as *mut u8,
                    buf.hidden_host_scratch.as_ptr() as *const u8,
                    (h * std::mem::size_of::<f32>()) as i64,
                );
            }
        } else {
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                    buf.hidden.as_mut_ptr() as *mut u8,
                    buf.normed.as_ptr() as *const u8,
                    (h * std::mem::size_of::<f32>()) as i64,
                );
            }
        }

        // Stage 1: embed prev_token. Step 0 uses host token; step ≥ 1
        // uses device-resident dequant_gather from main weights.
        if step == 0 {
            // Host embed lookup (Q4_0 path), async H→D into buf.normed.
            let embd = mtp_draft_embed_row(main_weights, slots[sess].last_confirmed)?;
            buf.normed_host_scratch[..h].copy_from_slice(&embd[..h]);
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                    buf.normed.as_mut_ptr() as *mut u8,
                    buf.normed_host_scratch.as_ptr() as *const u8,
                    (h * std::mem::size_of::<f32>()) as i64,
                );
            }
        } else if main_weights.token_embd_dropped {
            // Arena dropped: read the previous step's argmax id (gpu.sync() above) and use the
            // host row path, identical rows to the device gather.
            let tok_ptr = unsafe {
                batched_scratch.multi_argmax.as_ptr().add((step - 1) * n + sess) as *const i32
            };
            let embd = mtp_draft_embed_row(main_weights, mtp_read_device_token(tok_ptr))?;
            buf.normed_host_scratch[..h].copy_from_slice(&embd[..h]);
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                    buf.normed.as_mut_ptr() as *mut u8,
                    buf.normed_host_scratch.as_ptr() as *const u8,
                    (h * std::mem::size_of::<f32>()) as i64,
                );
            }
        } else {
            let tok_ptr = unsafe {
                batched_scratch.multi_argmax.as_ptr().add((step - 1) * n + sess) as *const i32
            };
            let rc = unsafe {
                match embd_dtype {
                    // C-K143G: device gather + rotate (host helper on non-zero rc).
                    143 => {
                        mtp_draft_embed_143_device_or_host(
                            main_weights, tok_ptr, buf.normed.as_mut_ptr(), gpu,
                        )?;
                        0
                    }
                    2 => laiath_kernels::dequant_q4_0::laiath_dequant_gather_row_q4_0(
                        main_weights.token_embd.as_ptr(), tok_ptr,
                        buf.normed.as_mut_ptr(), h as i32),
                    8 => laiath_kernels::dequant_q4_0::laiath_dequant_gather_row_q8_0(
                        main_weights.token_embd.as_ptr(), tok_ptr,
                        buf.normed.as_mut_ptr(), h as i32),
                    12 => laiath_kernels::dequant_q4_0::laiath_dequant_gather_row_q4_k(
                        main_weights.token_embd.as_ptr(), tok_ptr,
                        buf.normed.as_mut_ptr(), h as i32),
                    _ => return Err(anyhow::anyhow!(
                        "MTP batched-draft: dequant_gather not implemented for dtype {embd_dtype}"
                    )),
                }
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "MTP batched-draft dequant_gather_row failed at sess {sess}"
                ));
            }
        }

        // Stages 2-3: enorm + hnorm directly into concat halves.
        let concat_ptr = buf.concat.as_mut_ptr();
        let e_out_ptr = unsafe { concat_ptr.add(e_half_off) };
        let h_out_ptr = unsafe { concat_ptr.add(h_half_off) };
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_mt(
                buf.normed.as_ptr(), mtp.enorm.as_ptr(), e_out_ptr,
                1, h as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft enorm failed at sess {sess}")); }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_mt(
                buf.hidden.as_ptr(), mtp.hnorm.as_ptr(), h_out_ptr,
                1, h as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft hnorm failed at sess {sess}")); }
    }

    // === Stage 4-pre: per-session f32→bf16 stack of concat → concat_bf16_stack ===
    // The batched FC kernel is bf16-in only; per-session quant_matvec was
    // f32-in. This converts each session's concat (f32, [2h]) into a row
    // of `concat_bf16_stack` (bf16, [max_n, 2h]). One light kernel per
    // session, ~16 KB of scratch traffic each. AC1 (argmax-equivalence)
    // tolerates the bf16 truncation; verified by the equiv test.
    let fc_in_dim = h * 2;
    for sess in 0..n {
        let dst = unsafe {
            batched_scratch.concat_bf16_stack.as_mut_ptr().add(sess * fc_in_dim)
        };
        let rc = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                scratches[sess].concat.as_ptr(), dst, fc_in_dim as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("MTP batched-draft concat f32→bf16 stack failed at sess {sess}"));
        }
    }

    // === I4 sync-leak fix: hoist ALL 10 ptr-array uploads here, ONCE ===
    // The 5 batched matvecs (FC/qg/k/v/op) each upload an in+out N-ptr array.
    // Those device addresses (concat_bf16_stack + each session's scratch
    // buffers) are STABLE across all k draft steps AND across decode rounds
    // while the session set is unchanged. Re-uploading per stage per step was
    // 10 blocking copy_from_host per step — the dominant per-round host-sync
    // stall (profile: ~6.7 small h2d/round, ~95% of decode wall is sync). We
    // build the 10 arrays, hash them, and upload only when the signature
    // changed vs the last call. Stable session set ⇒ ZERO uploads after the
    // first. (Buffers are pool-allocated; addresses only change if the pool
    // re-allocates a session slot.)
    {
        use std::hash::{Hash, Hasher};
        let fc_in: Vec<u64> = (0..n)
            .map(|i| unsafe { batched_scratch.concat_bf16_stack.as_ptr().add(i * fc_in_dim) } as u64)
            .collect();
        let fc_out: Vec<u64> = scratches.iter().map(|s| s.hidden.as_ptr() as u64).collect();
        let qg_in: Vec<u64> = scratches.iter().map(|s| s.normed_bf16.as_ref().unwrap().as_ptr() as u64).collect();
        let qg_out: Vec<u64> = scratches.iter().map(|s| s.q_gate.as_ptr() as u64).collect();
        let k_out: Vec<u64> = scratches.iter().map(|s| s.k.as_ptr() as u64).collect();
        let v_out: Vec<u64> = scratches.iter().map(|s| s.v.as_ptr() as u64).collect();
        let op_in: Vec<u64> = scratches.iter().map(|s| s.ffn_normed_bf16.as_ref().unwrap().as_ptr() as u64).collect();
        let op_out: Vec<u64> = scratches.iter().map(|s| s.normed.as_ptr() as u64).collect();
        // Signature over all distinct ptr sets (qg_in==k_in==v_in==normed_bf16).
        let mut hsh = std::collections::hash_map::DefaultHasher::new();
        n.hash(&mut hsh);
        for v in [&fc_in, &fc_out, &qg_in, &qg_out, &k_out, &v_out, &op_in, &op_out] {
            v.hash(&mut hsh);
        }
        let sig = hsh.finish();
        if batched_scratch.ptr_sig != Some(sig) {
            batched_scratch.fc_in_ptrs.copy_from_host(&fc_in)?;
            batched_scratch.fc_out_ptrs.copy_from_host(&fc_out)?;
            batched_scratch.qg_in_ptrs.copy_from_host(&qg_in)?;
            batched_scratch.qg_out_ptrs.copy_from_host(&qg_out)?;
            // K and V share the normed_bf16 input (same as qg_in).
            batched_scratch.k_in_ptrs.copy_from_host(&qg_in)?;
            batched_scratch.k_out_ptrs.copy_from_host(&k_out)?;
            batched_scratch.v_in_ptrs.copy_from_host(&qg_in)?;
            batched_scratch.v_out_ptrs.copy_from_host(&v_out)?;
            batched_scratch.op_in_ptrs.copy_from_host(&op_in)?;
            batched_scratch.op_out_ptrs.copy_from_host(&op_out)?;
            batched_scratch.ptr_sig = Some(sig);
        }
    }

    // === Stage 5+6: ONE batched FC matvec across N sessions ===
    // (ptr arrays already uploaded above; just dispatch.) Q4_0 weight
    // (mtp.fc_soa) loads ONCE.
    {
        let (sc, qs) = mtp.fc_soa.as_ref().unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                batched_scratch.fc_in_ptrs.as_ptr() as *const *const u16,
                batched_scratch.fc_out_ptrs.as_ptr() as *const *mut f32,
                h as i32, fc_in_dim as i32, n as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("MTP batched-draft FC matvec failed: rc={rc}"));
        }
    }

    // === Stage 7a: per-session attn_norm + f32→bf16 mirror into normed_bf16 ===
    for sess in 0..n {
        let buf = &mut *scratches[sess];
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_mt(
                buf.hidden.as_ptr(), mtp.attn_norm.as_ptr(), buf.normed.as_mut_ptr(),
                1, h as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft attn_norm failed at sess {sess}")); }
        let nb = buf.normed_bf16.as_ref().unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                buf.normed.as_ptr(), nb.as_mut_ptr(), h as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft normed f32→bf16 failed at sess {sess}")); }
    }

    // === Stage 7b: ONE batched Q+gate matvec across N sessions ===
    // (ptr arrays uploaded once at the hoist block above.)
    {
        let (sc, qs) = mtp.attn_q_soa.as_ref().unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                batched_scratch.qg_in_ptrs.as_ptr() as *const *const u16,
                batched_scratch.qg_out_ptrs.as_ptr() as *const *mut f32,
                qg_dim as i32, h as i32, n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft Q+gate matvec failed: rc={rc}")); }
    }

    // === Stage 7c: per-session interleaved Q/gate split ===
    for sess in 0..n {
        let buf = &mut *scratches[sess];
        let rc = unsafe {
            elementwise::laiath_interleaved_split(
                buf.q_gate.as_ptr(), buf.q.as_mut_ptr(), buf.gate.as_mut_ptr(),
                n_heads as i32, head_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft interleaved_split failed at sess {sess}")); }
    }

    // === Stage 7d: ONE batched K matvec across N sessions ===
    // (ptr arrays uploaded once at the hoist block above.)
    {
        let (sc, qs) = mtp.attn_k_soa.as_ref().unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                batched_scratch.k_in_ptrs.as_ptr() as *const *const u16,
                batched_scratch.k_out_ptrs.as_ptr() as *const *mut f32,
                k_dim as i32, h as i32, n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft K matvec failed: rc={rc}")); }
    }

    // === Stage 7e: ONE batched V matvec across N sessions ===
    // (ptr arrays uploaded once at the hoist block above.)
    {
        let (sc, qs) = mtp.attn_v_soa.as_ref().unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                batched_scratch.v_in_ptrs.as_ptr() as *const *const u16,
                batched_scratch.v_out_ptrs.as_ptr() as *const *mut f32,
                k_dim as i32, h as i32, n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft V matvec failed: rc={rc}")); }
    }

    // === Stages 7f-7i: per-session Q/K-norm, RoPE, KV-write, FA SDP, gate ===
    // These cannot be batched without new ragged-batch kernels (each
    // session has a distinct kv_pos / block_table / seq_k). Scope this
    // PR ends at the 5 batched matvecs; the FA SDP across sessions is
    // a separate future kernel (see PR #561 follow-ups).
    //
    // DRAFT CASCADE: when cascade_shared_len > 0, the N sessions share the
    // same radix-deduped MTP-KV prefix [0..S). We read it ONCE via the DPAS
    // cascade (m=1 → N*8 pooled queries) instead of per-session full-KV SDP,
    // then a per-session causal tail [S..pos+1) + phase2 merge. The per-
    // session norm/rope/kv-write stay in the loop (the tail reads the token
    // just written); the SDP + gate run in a 2nd pass after all KV is
    // committed. Identical structure to the verify cascade.
    const DRAFT_CS_SHARED: usize = 1536;
    // CS_TAIL=512 (was 256): with phase1's cap raised to 128, the full shared
    // prefix (WL-11 101376 = 66 chunks) plus a 28K tail fits the 128-slot part
    // buffer (66 + 29337/512=58 = 124 ≤ 128); a 256-tail would need 181 > 128.
    const DRAFT_CS_TAIL: usize = 1024;  // ULT-optimal, matches verify CASCADE_CS_TAIL
    // No shared_len clamp: phase1 now accepts up to 128 chunks (= MAX_CHUNK_TOTAL),
    // so the full common prefix cascades. The draft_tail_fits guard below
    // deactivates the cascade gracefully if shared+tail ever exceeds 128.
    let chunk_num_shared_gate = cascade_shared_len / DRAFT_CS_SHARED;
    // The cascade partial buffers (cascade_part_out/max/lse) are sized for
    // exactly MAX_CHUNK_TOTAL=128 chunks per session (mtp_scratch_pool.rs).
    // The tail-phase1 FFI writes partials at chunk offsets
    // [chunk_num_shared .. chunk_num_shared + chunk_num_tail); once that sum
    // exceeds 128 the FFI overflows the buffer and returns rc!=0, taking the
    // whole batched draft down (→ all sessions capacity_exhausted). This is
    // what capped 3-session radix-hit decode at pos 114688 = 98304 (64 shared
    // chunks × 1536) + 16384 (64 tail chunks × 256). Mirror the verify path's
    // guard: when the longest tail no longer fits, deactivate the draft
    // cascade and fall back to the per-session SDP (no chunk cap), so decode
    // continues past 114688 to the configured max_ctx. (verify.rs ~700.)
    const MAX_CHUNK_TOTAL: usize = crate::model::utils::MAX_CHUNK_TOTAL;
    let draft_tail_fits = {
        let max_tail = slots.iter().map(|s| {
            // worst-case attend over the k draft steps for this session
            let attend = s.draft_start_pos + step + 1;
            attend.saturating_sub(cascade_shared_len).div_ceil(DRAFT_CS_TAIL)
        }).max().unwrap_or(0);
        chunk_num_shared_gate + max_tail <= MAX_CHUNK_TOTAL
    };
    // ULT-verified: shared-prefix dispatch covers N=2..8 (same
    // sdp_cascade_shared_lgrf.cpp DISPATCH_CASCADE_CS table verify.rs's
    // cascade uses). N ∈ 9..MAX_CASCADE_N degrades to the per-session draft
    // SDP below (draft has no full-sequence-as-tail nsess route wired), so
    // cap explicitly at n<=8 rather than relying on draft_tail_fits alone.
    // B3 guard (mirrors verify.rs's cascade_active guard): the shared-prefix
    // draft cascade reads session 0's kv.pool for the whole shared range
    // (below), which is only correct when every co-batched session's kv.pool
    // is the SAME underlying allocation (today's engine-wide MTP
    // shared_fa_kv_backing / draft-kv pool). A per-session-private pool
    // (e.g. DFlash2) can have trivially-identical block tables while
    // pointing at entirely different physical buffers — matching block ids
    // alone is not proof of a shared backing. Compare actual pointer
    // identity and fail closed on mismatch.
    let cascade_active = cascade_shared_len > 0
        && n >= 2 && n <= 8
        && crate::model::layers::attention::cascade_dpas_shape_ok(n_heads, n_kv, head_dim)
        && paged.page_size == 64
        && draft_tail_fits
        && crate::model::layers::attention::cascade_backings_shared(
            &(0..n).map(|i| Some(scratches[i].kv.pool.k_ptr(0) as *mut u16)).collect::<Vec<_>>(),
        );
    let n_rot = 64_i32;
    let theta = 10_000_000.0_f32;
    for sess in 0..n {
        let buf = &mut *scratches[sess];

        // 7f. Q/K norm.
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.q.as_ptr(), mtp.attn_q_norm.as_ptr(), buf.q.as_mut_ptr(),
                n_heads as i32, head_dim as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft Q-norm failed at sess {sess}")); }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.k.as_ptr(), mtp.attn_k_norm.as_ptr(), buf.k.as_mut_ptr(),
                n_kv as i32, head_dim as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft K-norm failed at sess {sess}")); }

        // 7g. RoPE — async H→D of pos, then Q/K rotations.
        // Vision-support epic Gap B: `+ buf.mrope_delta` (0 for text-only
        // sessions — regression guard). See the single-session draft-step
        // comment above for the full rationale; same per-session field,
        // same invariant.
        buf.pos_host_scratch[0] = (buf.kv.kv_pos() as i64 + buf.mrope_delta) as i32;
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                buf.positions.as_mut_ptr() as *mut u8,
                buf.pos_host_scratch.as_ptr() as *const u8,
                std::mem::size_of::<i32>() as i64,
            );
        }
        let rc = unsafe {
            elementwise::laiath_rope_neox(
                buf.q.as_ptr(), buf.q.as_mut_ptr(), buf.positions.as_ptr(),
                1, n_heads as i32, head_dim as i32, n_rot, theta,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft Q RoPE failed at sess {sess}")); }
        let rc = unsafe {
            elementwise::laiath_rope_neox(
                buf.k.as_ptr(), buf.k.as_mut_ptr(), buf.positions.as_ptr(),
                1, n_kv as i32, head_dim as i32, n_rot, theta,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft K RoPE failed at sess {sess}")); }

        // 7h. KV write + SDP attention. Per-session paged side channel.
        let per_paged = MtpPagedSideChannel {
            block_table_dev: paged.block_tables_dev[sess],
            page_size: paged.page_size,
            n_blocks_per_session: paged.n_blocks_per_session[sess],
        };
        let pos = buf.kv.kv_pos();
        let kv_stride = n_kv * head_dim;
        let rc = unsafe {
            buf.kv.write_k_single(
                buf.k.as_ptr(), pos as i32, kv_stride as i32,
                Some(per_paged.block_table_dev), per_paged.n_blocks_per_session, per_paged.page_size,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft KV write K failed at sess {sess}")); }
        let rc = unsafe {
            buf.kv.write_v_single(
                buf.v.as_ptr(), pos as i32, kv_stride as i32,
                Some(per_paged.block_table_dev), per_paged.n_blocks_per_session, per_paged.page_size,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft KV write V failed at sess {sess}")); }

        // Draft cascade: skip the per-session SDP + gate here; KV for this
        // token is now written, advance the cursor and continue. The cascade
        // SDP (shared prefix + tail) + per-session gate run in the 2nd pass
        // after the loop, once every session's KV is committed.
        if cascade_active {
            buf.kv.advance_kv_pos(1);
            continue;
        }
        let seq_k = (pos + 1) as i32;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let attn_in = buf.kv.attention_inputs(
            Some(per_paged.block_table_dev),
            per_paged.page_size,
            per_paged.n_blocks_per_session,
        );
        if mtp_draft_needs_shared_sdp(n_heads, n_kv, head_dim) {
            super::layers::attention_qwen::fa_decode_sdp_with_paging(
                buf.q.as_ptr(),
                std::ptr::null(), std::ptr::null(),
                std::ptr::null(), std::ptr::null(),
                buf.attn_out.as_mut_ptr(),
                buf.sdp_part_out.as_mut_ptr(),
                buf.sdp_part_max.as_mut_ptr(),
                buf.sdp_part_lse.as_mut_ptr(),
                /*kv_is_bf16*/ true,
                /*seq_q*/ 1,
                seq_k as usize,
                n_heads, n_kv, head_dim,
                scale,
                /*pos_start*/ pos,
                attn_in.k_pool_ptr, attn_in.v_pool_ptr, attn_in.block_table_dev,
                attn_in.page_size, attn_in.fa_layer_rank,
                /*window_len*/ 0,
            ).map_err(|e| anyhow::anyhow!("MTP batched-draft attention failed at sess {sess}: {e}"))?;
        } else {
            let rc = if seq_k <= 512 {
                unsafe {
                    attention::laiath_esimd_gqa_attention_bf16_kv_decode_paged(
                        buf.q.as_ptr(), buf.attn_out.as_mut_ptr(),
                        1, seq_k, n_heads as i32, n_kv as i32, head_dim as i32,
                        scale, pos as i32,
                        attn_in.k_pool_ptr, attn_in.v_pool_ptr, attn_in.block_table_dev,
                        attn_in.page_size, attn_in.fa_layer_rank,
                        /*window_len*/ 0,
                    )
                }
            } else {
                let cs = std::cmp::max(128, ((seq_k + 63) / 64 + 15) & !15);
                unsafe {
                    attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(
                        buf.q.as_ptr(), buf.attn_out.as_mut_ptr(),
                        buf.sdp_part_out.as_mut_ptr(),
                        buf.sdp_part_max.as_mut_ptr(),
                        buf.sdp_part_lse.as_mut_ptr(),
                        1, seq_k, n_heads as i32, n_kv as i32, head_dim as i32,
                        scale, pos as i32, cs,
                        attn_in.k_pool_ptr, attn_in.v_pool_ptr, attn_in.block_table_dev,
                        attn_in.page_size, attn_in.fa_layer_rank,
                        /*window_len*/ 0,
                    )
                }
            };
            if rc != 0 {
                // Scalar bf16 fallback path — same as inner_opt.
                let attn_in2 = buf.kv.attention_inputs(
                    Some(per_paged.block_table_dev),
                    per_paged.page_size,
                    per_paged.n_blocks_per_session,
                );
                let rc2 = unsafe {
                    attention::laiath_gqa_attention_bf16_kv_paged(
                        buf.q.as_ptr(), buf.attn_out.as_mut_ptr(),
                        1, seq_k, n_heads as i32, n_kv as i32, head_dim as i32,
                        scale, pos as i32,
                        attn_in2.k_pool_ptr, attn_in2.v_pool_ptr, attn_in2.block_table_dev,
                        attn_in2.page_size, attn_in2.fa_layer_rank,
                        /*window_len*/ 0,
                    )
                };
                if rc2 != 0 {
                    return Err(anyhow::anyhow!("MTP batched-draft attention failed at sess {sess}"));
                }
            }
        }
        buf.kv.advance_kv_pos(1);

        // 7i. sigmoid(gate) * attn_out.
        let rc = unsafe {
            elementwise::laiath_esimd_sigmoid(
                buf.gate.as_ptr(), buf.gate.as_mut_ptr(), o_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft gate sigmoid failed at sess {sess}")); }
        let rc = unsafe {
            elementwise::laiath_esimd_mul(
                buf.gate.as_ptr(), buf.attn_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                o_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft gate mul failed at sess {sess}")); }

        // 7j-pre. f32→bf16 sync of attn_out into ffn_normed_bf16 (transient
        // bf16 input scratch — overwritten later by the 7l ffn_norm sync).
        let bf_in = buf.ffn_normed_bf16.as_ref().unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                buf.attn_out.as_ptr(), bf_in.as_mut_ptr(), o_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft attn_out f32→bf16 failed at sess {sess}")); }
    }

    // === Draft cascade 2nd pass: shared-prefix DPAS once + per-session
    // causal tail + phase2 merge, then per-session gate. Only when
    // cascade_active (else the per-session SDP+gate already ran in the loop). ===
    if cascade_active {
        use laiath_kernels::attention as kattn;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let qss = n_heads * head_dim; // per-session pooled-Q stride (m=1)
        let part_session_stride = (128 * 1 * n_heads) as i32; // MAX_CHUNK_TOTAL*seq_q*n_heads
        let chunk_num_shared = cascade_shared_len / DRAFT_CS_SHARED;

        // Pool the N per-session draft Q (m=1, [n_heads, head_dim] f32) into
        // one contiguous buffer so the shared FFI reads session s at s*qss.
        for sess in 0..n {
            let dst = unsafe { batched_scratch.cascade_q_pool.as_mut_ptr().add(sess * qss) };
            let src = scratches[sess].q.as_ptr();
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    dst as *mut u8, src as *const u8,
                    (qss * std::mem::size_of::<f32>()) as i64,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("draft cascade: Q pool copy failed at sess {sess}")); }
        }

        // Shared pool + block_table from session 0 (radix-deduped [0..S) is
        // identical across sessions — index-aliased to fa_block_tables[0]).
        let shared_k = scratches[0].kv.pool.k_ptr(0) as *const u16;
        let shared_v = scratches[0].kv.pool.v_ptr(0) as *const u16;
        let shared_bt = paged.block_tables_dev[0];
        // Reuse the VERIFY cascade's sdp_part_* buffer (passed in by the
        // caller). The draft owns no separate partials any more (mem-fit).
        let part_out = cascade_part_out;
        let part_max = cascade_part_max;
        let part_lse = cascade_part_lse;

        // ONE shared-prefix call over [0..S) for all sessions (m=1 → N*8 Q).
        let rc = unsafe {
            kattn::laiath_esimd_cascade_shared_prefix_sdp_lgrf(
                batched_scratch.cascade_q_pool.as_ptr(),
                part_out, part_max, part_lse,
                part_session_stride,
                n as i32, 1, cascade_shared_len as i32,
                n_heads as i32, n_kv as i32, head_dim as i32,
                scale, DRAFT_CS_SHARED as i32,
                shared_k, shared_v, shared_bt,
                64, 0,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("draft cascade shared_prefix_sdp rc={rc} (n={n} S={cascade_shared_len})"));
        }

        // ONE N-session-BATCHED causal tail over [S..pos_s) (was N launches).
        // The draft Q is per-session (separate scratch); pool it like the shared
        // call already did (cascade_q_pool holds the N pooled Q). Build per-
        // session device arrays, upload, one launch.
        let mut tk = vec![0u64; n]; let mut tv = vec![0u64; n]; let mut tb = vec![0u64; n];
        let mut ta = vec![0i32; n]; let mut tc = vec![0i32; n];
        let mut max_ct = 0usize;
        for sess in 0..n {
            let pos = scratches[sess].kv.kv_pos();
            let chunk_num_tail = (pos - cascade_shared_len).div_ceil(DRAFT_CS_TAIL);
            if chunk_num_tail > max_ct { max_ct = chunk_num_tail; }
            tk[sess] = scratches[sess].kv.pool.k_ptr(0) as u64;
            tv[sess] = scratches[sess].kv.pool.v_ptr(0) as u64;
            tb[sess] = paged.block_tables_dev[sess] as u64;
            ta[sess] = pos as i32;
            tc[sess] = chunk_num_tail as i32;
        }
        batched_scratch.cascade_tail_k_ptrs.copy_from_host(&tk[..n])?;
        batched_scratch.cascade_tail_v_ptrs.copy_from_host(&tv[..n])?;
        batched_scratch.cascade_tail_bt_ptrs.copy_from_host(&tb[..n])?;
        batched_scratch.cascade_tail_attend.copy_from_host(&ta[..n])?;
        batched_scratch.cascade_tail_chunkn.copy_from_host(&tc[..n])?;
        let rc = unsafe {
            kattn::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
                batched_scratch.cascade_q_pool.as_ptr(),
                part_out, part_max, part_lse,
                part_session_stride,
                n as i32, 1, n_heads as i32, n_kv as i32, head_dim as i32,
                scale,
                cascade_shared_len as i32, chunk_num_shared as i32, DRAFT_CS_TAIL as i32,
                max_ct as i32,
                ta[0], // N=1 scalar attend_len (unused for N>=2)
                batched_scratch.cascade_tail_k_ptrs.as_ptr() as *const *const u16,
                batched_scratch.cascade_tail_v_ptrs.as_ptr() as *const *const u16,
                batched_scratch.cascade_tail_bt_ptrs.as_ptr() as *const *const i32,
                batched_scratch.cascade_tail_attend.as_ptr(),
                batched_scratch.cascade_tail_chunkn.as_ptr(),
                64,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("draft cascade tail_phase1_nsess rc={rc} (n={n} S={cascade_shared_len} max_ct={max_ct})"));
        }

        // Per-session phase2 merge + gate.
        for sess in 0..n {
            let buf = &mut *scratches[sess];
            let pos = buf.kv.kv_pos();
            let chunk_num_tail = (pos - cascade_shared_len).div_ceil(DRAFT_CS_TAIL);
            let chunk_num = chunk_num_shared + chunk_num_tail;
            let po_i = unsafe { part_out.add(sess * part_session_stride as usize * head_dim) };
            let pm_i = unsafe { part_max.add(sess * part_session_stride as usize) };
            let pl_i = unsafe { part_lse.add(sess * part_session_stride as usize) };
            let rc = unsafe {
                kattn::laiath_esimd_cascade_phase2_merge_lgrf(
                    po_i as *const f32, pm_i as *const f32, pl_i as *const f32,
                    buf.attn_out.as_mut_ptr(),
                    1, n_heads as i32, head_dim as i32, chunk_num as i32,
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("draft cascade phase2_merge rc={rc} s{sess} (chunk_num={chunk_num})"));
            }

            // 7i. sigmoid(gate) * attn_out (deferred from the loop).
            let rc = unsafe {
                elementwise::laiath_esimd_sigmoid(buf.gate.as_ptr(), buf.gate.as_mut_ptr(), o_dim as i32)
            };
            if rc != 0 { return Err(anyhow::anyhow!("draft cascade gate sigmoid failed s{sess}")); }
            let rc = unsafe {
                elementwise::laiath_esimd_mul(buf.gate.as_ptr(), buf.attn_out.as_ptr(), buf.attn_out.as_mut_ptr(), o_dim as i32)
            };
            if rc != 0 { return Err(anyhow::anyhow!("draft cascade gate mul failed s{sess}")); }
            let bf_in = buf.ffn_normed_bf16.as_ref().unwrap();
            let rc = unsafe {
                elementwise::laiath_esimd_f32_to_bf16_copy(buf.attn_out.as_ptr(), bf_in.as_mut_ptr(), o_dim as i32)
            };
            if rc != 0 { return Err(anyhow::anyhow!("draft cascade attn_out f32→bf16 failed s{sess}")); }
        }
    }

    // === Stage 7j: ONE batched output_proj matvec across N sessions ===
    // (ptr arrays uploaded once at the hoist block above.)
    {
        let (sc, qs) = mtp.attn_output_soa.as_ref().unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                sc.as_ptr(), qs.as_ptr(),
                batched_scratch.op_in_ptrs.as_ptr() as *const *const u16,
                batched_scratch.op_out_ptrs.as_ptr() as *const *mut f32,
                h as i32, o_dim as i32, n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft output_proj matvec failed: rc={rc}")); }
    }

    // === Stage 7k-7l: per-session residual + ffn_norm + bf16 mirror ===
    for sess in 0..n {
        let buf = &mut *scratches[sess];

        // 7k+7l. fused residual (hidden += normed = W_o * gated_attn) + FFN norm.
        let rc = unsafe {
            elementwise::laiath_esimd_fused_add_rms_norm_f32(
                buf.hidden.as_mut_ptr(), buf.normed.as_ptr(), mtp.ffn_norm.as_ptr(),
                buf.ffn_normed.as_mut_ptr(), 1, h as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft attn residual + ffn_norm failed at sess {sess}")); }
        let nb = buf.ffn_normed_bf16.as_ref().unwrap();
        let rc = unsafe {
            elementwise::laiath_esimd_f32_to_bf16_copy(
                buf.ffn_normed.as_ptr(), nb.as_mut_ptr(), h as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MTP batched-draft ffn_normed f32→bf16 failed at sess {sess}")); }
    }

    Ok(())
}

/// Batched MTP draft step over N concurrent `ReadyToDraft` sessions.
///
/// Math-equivalent to running `mtp_draft_step_chained` N times
/// sequentially, but packs the per-session work into a single Rust
/// driver call so the engine driver doesn't pay per-session lookup /
/// scratch-handle / side-channel overhead × N.
///
/// **Invariant 1-draft (Plan §7)** — when the caller's gate fires
/// (`MtpOperatingMode::permits_batching(N)` and `N >= 2`), every FA
/// projection / RMSNorm / LM head / argmax stage is run as part of
/// the per-session inner pipeline. KV write and FA SDP host-loop
/// per session — same exception verify makes.
///
/// **Step-0 / step-1+ asymmetry (PRD Q2)** — step 0 of the k-loop
/// uses `mtp_draft_step_soa` (host-token path, host `last_hidden`
/// upload). Steps 1..k-1 use `mtp_draft_step_chained` reading
/// device-resident argmax from the previous step. Same shape as
/// the per-session `step_spec_draft` driver.
///
/// **Math-equivalence test**: see
/// `laiath-core/tests/cb_batch_n_m_draft_paged_equiv_test.rs`.
///
/// # Preconditions
/// - `slots.len() == gpu_caches.len() == scratches.len() == N`
/// - `N >= 2` (caller's gate enforces; `debug_assert!` here)
/// - `k <= 8` (per-session `argmax_out: [i32; 8]` cap)
/// - For every i: `gpu_caches[i].mtp_block_table_dev.is_some()`
///   (paged MTP requirement)
/// - For every i: `slots[i].draft_tokens.capacity() >= k`
#[cfg(feature = "sycl")]
pub fn batched_mtp_draft_step_n_sessions(
    mtp: &MtpHeadWeightsSoa,
    main_weights: &super::weights::ModelWeights,
    slots: &mut [SessionMtpInputs<'_>],
    scratches: &mut [&mut MtpScratchBuffersQwen35Moe],
    batched_scratch: &mut super::mtp_scratch_pool::MtpBatchedScratch,
    paged: MtpPagedSideChannelBatched<'_>,
    k: usize,
    gpu: &GpuDevice,
    eos_id: u32,
    // Draft cascade: longest common radix-deduped MTP-KV prefix across the N
    // sessions, page-aligned + floored to 1536 (computed by the caller from
    // gc.mtp_block_table, index-aliased to fa_block_tables[0]). 0 = disabled
    // → per-session draft SDP (legacy). Same shared positions as verify.
    cascade_shared_len: usize,
    // Mem-fit reuse (2026-06-14): VERIFY cascade's `sdp_part_*` buffer
    // (primary session's `multi_scratch`). The draft cascade writes its
    // N-partitioned SDP partials here instead of owning a separate buffer.
    // Sequential within a round → no concurrent access (see inner doc).
    // Ignored when `cascade_shared_len == 0` (cascade off). The caller MUST
    // pass a buffer sized ≥ n * 128 * n_heads * head_dim f32 (draft m=1
    // partition); the verify buffer (n * 128 * CASCADE_VERIFY_M * …) is 4×
    // that, so it always fits.
    cascade_part_out: *mut f32,
    cascade_part_max: *mut f32,
    cascade_part_lse: *mut f32,
) -> Result<(), anyhow::Error> {
    let n = slots.len();
    // When LAIATH_EOS_MASK_MIN_TOKENS is set high (perf measurement forcing full
    // max_tokens), also mask EOS in the DRAFT argmax so the draft never proposes
    // EOS — otherwise an early draft-EOS can leak an early stop intermittently
    // even though verify masks it. Default (env unset / =4) → no draft masking
    // (production behavior unchanged).
    let draft_mask_eos: i32 = if crate::model::eos_mask::eos_mask_min_tokens(&main_weights.config.arch_tag()) > 64 { 1 } else { 0 };
    debug_assert!(n >= 2, "batched_mtp_draft_step_n_sessions requires N >= 2 (caller gates)");
    debug_assert_eq!(scratches.len(), n, "scratches.len() must match slots.len()");
    debug_assert_eq!(paged.block_tables_dev.len(), n, "paged.block_tables_dev.len() must match slots.len()");
    debug_assert_eq!(paged.n_blocks_per_session.len(), n, "paged.n_blocks_per_session.len() must match slots.len()");
    debug_assert!(k <= 8, "k must be <= 8 (argmax_out slot cap)");

    // Capture per-session MTP KV checkpoints BEFORE the k-loop. The
    // verify-time rollback (`step_spec_verify_batched`) reads these
    // when an individual session's draft is partially or fully rejected.
    for i in 0..n {
        *slots[i].mtp_kv_checkpoint = scratches[i].kv.kv_pos();
    }

    // Initialize per-session draft_tokens to capacity `k`. Step 0 fills
    // index 0 with the host-resolved token; steps 1..k-1 fill with
    // u32::MAX sentinels which the caller resolves via batched D→H of
    // the per-session argmax_out slabs.
    for i in 0..n {
        slots[i].draft_tokens.clear();
        slots[i].draft_tokens.reserve(k);
    }

    // === Batched scratch (LM head + MoE) ===
    // Pre-allocated at engine init in `MtpBatchedScratch::alloc`. The
    // earlier ad-hoc-per-call form regressed AC2 by ~70 ms over a
    // 64-tick run because each `gpu.alloc` syncs the L0 USM allocator
    // — at N=4 the alloc overhead exceeded the MoE weight-amortization
    // win. Long-lived scratch reclaims that gap.
    let h = main_weights.hidden_size;
    let vocab_size = main_weights.vocab_size;
    let moe_cfg = main_weights.config.moe();
    let n_experts = moe_cfg.n_experts;
    let n_used = moe_cfg.n_experts_used;
    let intermediate = mtp_ffn_intermediate(&main_weights.config);
    let shared_intermediate = intermediate; // MTP shexp uses same intermediate

    debug_assert!(
        n <= batched_scratch.max_n,
        "batched_mtp_draft_step_n_sessions: N={n} > batched_scratch.max_n={}",
        batched_scratch.max_n,
    );

    // Note: the prior implementation split `batched_scratch` into 8
    // disjoint mutable refs up-front. After Phase A was promoted to
    // call `batched_mtp_draft_step_n_sessions_inner` (which needs
    // `&mut batched_scratch` to write the per-stage pointer arrays),
    // those splits move inside the k-loop body so Phase A's full-struct
    // borrow ends before the splits take effect. No functional change.

    // Detect Q4_0 fast path eligibility once. The batched MoE dispatch
    // requires Q4_0 SOA on every routed + shared expert weight pair
    // and a bf16 router weight. If any of these are missing, fall back
    // to per-session MoE (host-loop), which still gets the LM-head
    // batching but loses the MoE-block amortization.
    let moe_fused_m_ok = mtp.fc_dtype == 2
        && mtp.moe_gate_exps_soa.is_some()
        && mtp.moe_up_exps_soa.is_some()
        && mtp.moe_down_exps_soa.is_some()
        && mtp.moe_gate_shexp_soa.is_some()
        && mtp.moe_up_shexp_soa.is_some()
        && mtp.moe_down_shexp_soa.is_some()
        && mtp.moe_gate_inp_bf16.is_some()
        && super::bf16_act::is_enabled();
    // D11: the one predicate (also read by the engine's COUNTS before this call).
    let fused = mtp_batched_draft_fused(mtp, scratches);

    // The k-loop: outermost over draft step. Within each step:
    //   Phase A:    per-session stages 1-7l (skip MoE + LM head).
    //   Phase MoE:  ONE batched router + top-k + laiath_moe_fused_m
    //               across N stacked inputs. (When fast path eligible.)
    //   Phase B0:   per-session stages 7n + 8 (residual + output_norm)
    //               consuming the per-session moe_accum.
    //   Phase B-D:  ONE batched LM-head + ONE batched argmax.
    //
    // The chain pointer (step ≥ 1) reads `multi_argmax[(step-1)*N + sess]`
    // as its `prev_token_device`. Same chain semantics as the per-session
    // path; different storage.
    for step in 0..k {
        // Perf-visibility: one batched N-session MTP DRAFT step. Mirrors the
        // single-session `mtp_draft_step` marker (one per step) so the unitrace
        // device timeline can segment each draft step of the 3-session round.
        let _fwd = laiath_kernels::trace::FwdScope::new(&format!("mtp_draft|b={n}|m=1|step={step}"));
        laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::MtpDraft);

        // Phase A: stages 1-7l for N sessions in ONE driver call. The
        // 5 Q4_0 weight-load-heavy matvecs (FC, Q+gate, K, V, output_proj)
        // are batched as `_n_sessions` calls; element-wise stages and the
        // ragged FA SDP / KV-write run per-session inside the inner.
        // Fast-path eligibility is checked once inside the inner; when
        // ineligible the inner falls back to per-session `_skip_moe_lm`.
        //
        // After the call, every scratches[sess] has post-FFN-norm state
        // exactly as the per-session `_skip_moe_lm` path would leave it,
        // so Phase MoE / Phase B0 / Phase B-D continue unchanged below.
        //
        // Only on the batched-MoE route: the `else` fallback below runs the
        // FULL per-session draft step (stages 1-8, incl. the MTP KV write and
        // the kv cursor advance). Running Phase A first as well wrote every
        // step's MTP K/V twice and advanced kv_pos by 2 per step, so the
        // step-1 write reached session.pos + 1 (past the block table the
        // previous verify sized) -> page fault on a dense / mixed-quant head
        // (V05: Qwen3.8-27B, FIRST-FAULT kv_write pos=2048 at kv 2046).
        // D11: `fused` (decided once, before the loop, by `mtp_batched_draft_fused`) is the
        // one predicate for both this site and the engine's COUNTS.
        if fused {
            batched_mtp_draft_step_n_sessions_inner(
                mtp, main_weights,
                slots, scratches, batched_scratch, &paged, step, gpu,
                cascade_shared_len,
                cascade_part_out, cascade_part_max, cascade_part_lse,
            )?;
        }

        // Phase Dense (D11): the dense SwiGLU FFN of a Bonsai-style head, batched over N.
        // One `_n_sessions` launch each for gate and up; per session swiglu + f32->bf16;
        // one `_n_sessions` launch for down into `moe_accum`.
        if fused && !moe_fused_m_ok {
            let dense = mtp.dense_ffn.as_ref()
                .ok_or_else(|| anyhow::anyhow!("batched dense draft: dense_ffn missing"))?;
            let (g_sc, g_qs) = dense.gate_soa.as_ref().unwrap();
            let (u_sc, u_qs) = dense.up_soa.as_ref().unwrap();
            let (d_sc, d_qs) = dense.down_soa.as_ref().unwrap();
            {
                use std::hash::{Hash, Hasher};
                let ffn_in: Vec<u64> = scratches.iter()
                    .map(|s| s.ffn_normed_bf16.as_ref().unwrap().as_ptr() as u64).collect();
                let gate_out: Vec<u64> = scratches.iter().map(|s| s.expert_gate.as_ptr() as u64).collect();
                let up_out: Vec<u64> = scratches.iter().map(|s| s.expert_up.as_ptr() as u64).collect();
                let act_in: Vec<u64> = scratches.iter()
                    .map(|s| s.expert_act_bf16.as_ref().unwrap().as_ptr() as u64).collect();
                let down_out: Vec<u64> = scratches.iter().map(|s| s.moe_accum.as_ptr() as u64).collect();
                let mut hsh = std::collections::hash_map::DefaultHasher::new();
                n.hash(&mut hsh);
                for v in [&ffn_in, &gate_out, &up_out, &act_in, &down_out] {
                    v.hash(&mut hsh);
                }
                let sig = hsh.finish();
                if batched_scratch.dense_ptr_sig != Some(sig) {
                    batched_scratch.dffn_in_ptrs.copy_from_host(&ffn_in)?;
                    batched_scratch.dffn_gate_out_ptrs.copy_from_host(&gate_out)?;
                    batched_scratch.dffn_up_out_ptrs.copy_from_host(&up_out)?;
                    batched_scratch.dffn_act_ptrs.copy_from_host(&act_in)?;
                    batched_scratch.dffn_down_out_ptrs.copy_from_host(&down_out)?;
                    batched_scratch.dense_ptr_sig = Some(sig);
                }
            }
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                    g_sc.as_ptr(), g_qs.as_ptr(),
                    batched_scratch.dffn_in_ptrs.as_ptr() as *const *const u16,
                    batched_scratch.dffn_gate_out_ptrs.as_ptr() as *const *mut f32,
                    intermediate as i32, h as i32, n as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched dense FFN gate failed at step {step}: rc={rc}")); }
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                    u_sc.as_ptr(), u_qs.as_ptr(),
                    batched_scratch.dffn_in_ptrs.as_ptr() as *const *const u16,
                    batched_scratch.dffn_up_out_ptrs.as_ptr() as *const *mut f32,
                    intermediate as i32, h as i32, n as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched dense FFN up failed at step {step}: rc={rc}")); }
            for sess in 0..n {
                let buf = &mut *scratches[sess];
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_swiglu(
                        buf.expert_gate.as_ptr(), buf.expert_up.as_ptr(),
                        buf.expert_act.as_mut_ptr(), intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched dense FFN swiglu failed at sess {sess} step {step}")); }
                let ab = buf.expert_act_bf16.as_ref().unwrap();
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                        buf.expert_act.as_ptr(), ab.as_mut_ptr(), intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched dense FFN act f32→bf16 failed at sess {sess} step {step}")); }
            }
            let rc = unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
                    d_sc.as_ptr(), d_qs.as_ptr(),
                    batched_scratch.dffn_act_ptrs.as_ptr() as *const *const u16,
                    batched_scratch.dffn_down_out_ptrs.as_ptr() as *const *mut f32,
                    h as i32, intermediate as i32, n as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched dense FFN down failed at step {step}: rc={rc}")); }
        }

        // Phase A's `&mut batched_scratch` borrow ends here. Re-split
        // into disjoint field borrows for Phase MoE / Phase B-D below.
        let multi_normed_f32 = &mut batched_scratch.multi_normed_f32;
        let multi_rot_f32 = &mut batched_scratch.multi_rot_f32;
        let multi_normed_bf16 = &mut batched_scratch.multi_normed_bf16;
        let multi_logits = &mut batched_scratch.multi_logits;
        let multi_argmax = &mut batched_scratch.multi_argmax;
        let multi_ffn_normed_bf16 = &mut batched_scratch.multi_ffn_normed_bf16;
        let multi_moe_accum_bf16 = &mut batched_scratch.multi_moe_accum_bf16;
        let multi_router_logits = &mut batched_scratch.multi_router_logits;
        let multi_top_k_idx = &mut batched_scratch.multi_top_k_idx;
        let multi_top_k_wgt = &mut batched_scratch.multi_top_k_wgt;

        // === Phase MoE: batched MoE across N stacked inputs ===
        if fused && moe_fused_m_ok {
            // Stack per-session ffn_normed_bf16 → multi_ffn_normed_bf16[i*h..].
            // Plain D→D memcpy of u16 bytes (no rounding needed; both are
            // already bf16). Async on the in-order queue; the subsequent
            // matvec_bf16_m kernel sees a coherent stacked input.
            for sess in 0..n {
                let dst = unsafe { multi_ffn_normed_bf16.as_mut_ptr().add(sess * h) };
                let src = scratches[sess]
                    .ffn_normed_bf16
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!(
                        "batched MoE: ffn_normed_bf16 not allocated for sess {sess}"
                    ))?
                    .as_ptr();
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                        dst as *mut u8,
                        src as *const u8,
                        (h * std::mem::size_of::<u16>()) as i64,
                    )
                };
                if rc != 0 {
                    return Err(anyhow::anyhow!(
                        "batched MoE: bf16 stack copy failed at sess {sess} step {step}"
                    ));
                }
            }

            // ONE router matvec across N rows: bf16 weight (gate_inp_bf16)
            // × stacked bf16 input → f32 logits [N, n_experts].
            let gi_bf = mtp.moe_gate_inp_bf16.as_ref().unwrap();
            let rc = unsafe {
                laiath_kernels::elementwise_q4_0::laiath_esimd_matvec_bf16_m(
                    gi_bf.as_ptr(),
                    multi_ffn_normed_bf16.as_ptr(),
                    multi_router_logits.as_mut_ptr(),
                    n_experts as i32, h as i32, n as i32,
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "batched MoE: router (matvec_bf16_m) failed at step {step}: rc={rc}"
                ));
            }

            // ONE top-k softmax across N rows.
            let rc = unsafe {
                laiath_kernels::elementwise_q4_0::laiath_top_k_softmax_batched(
                    multi_router_logits.as_ptr(),
                    multi_top_k_idx.as_mut_ptr(),
                    multi_top_k_wgt.as_mut_ptr(),
                    n as i32, n_experts as i32, n_used as i32,
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "batched MoE: top_k_softmax_batched failed at step {step}: rc={rc}"
                ));
            }

            // ONE laiath_moe_fused_m across N stacked inputs. The Q4_0
            // expert weights load ONCE (eight experts × ~57 MB) instead
            // of N times. This is the load-bearing optimization.
            //
            // Shared expert intermediate scratches (s_sg/s_su/s_sa/s_sd/
            // s_scalar) reuse scratches[0]'s shared buffers — the kernel
            // treats them as transient per-call scratch (sized
            // [intermediate] / [h] / [1] regardless of m), same way
            // moe.rs:217-221 reuses single-allocation buffers across
            // multi-M dispatches.
            let (ge_sc, ge_qs) = mtp.moe_gate_exps_soa.as_ref().unwrap();
            let (ue_sc, ue_qs) = mtp.moe_up_exps_soa.as_ref().unwrap();
            let (de_sc, de_qs) = mtp.moe_down_exps_soa.as_ref().unwrap();
            let (gs_sc, gs_qs) = mtp.moe_gate_shexp_soa.as_ref().unwrap();
            let (us_sc, us_qs) = mtp.moe_up_shexp_soa.as_ref().unwrap();
            let (ds_sc, ds_qs) = mtp.moe_down_shexp_soa.as_ref().unwrap();

            // Borrow shared scratches from scratches[0]. Split the
            // mutable borrow with split_at_mut so we can hold both
            // scratches[0] and the rest of the slice simultaneously.
            let (head, _tail) = scratches.split_at_mut(1);
            let s0 = &mut *head[0];

            let rc = unsafe {
                laiath_kernels::elementwise_q4_0::laiath_moe_fused_m(
                    ge_sc.as_ptr(), ge_qs.as_ptr(),
                    ue_sc.as_ptr(), ue_qs.as_ptr(),
                    de_sc.as_ptr(), de_qs.as_ptr(),
                    mtp.moe_gate_shexp.as_ptr(),
                    mtp.moe_up_shexp.as_ptr(),
                    mtp.moe_down_shexp.as_ptr(),
                    mtp.moe_gate_inp_shexp.as_ptr() as *const f32,
                    gs_sc.as_ptr(), gs_qs.as_ptr(),
                    us_sc.as_ptr(), us_qs.as_ptr(),
                    ds_sc.as_ptr(), ds_qs.as_ptr(),
                    multi_ffn_normed_bf16.as_ptr(),
                    multi_moe_accum_bf16.as_mut_ptr(),
                    multi_top_k_idx.as_ptr() as *const i32,
                    multi_top_k_wgt.as_ptr(),
                    n_used as i32,
                    intermediate as i32,
                    h as i32,
                    shared_intermediate as i32,
                    /*shexp_dtype=*/ 2, // Q4_0
                    s0.shared_gate.as_mut_ptr(),
                    s0.shared_up.as_mut_ptr(),
                    s0.shared_act.as_mut_ptr(),
                    s0.shared_down.as_mut_ptr(),
                    s0.shared_scalar.as_mut_ptr(),
                    n as i32, // m = N
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "batched MoE: laiath_moe_fused_m failed at step {step}: rc={rc}"
                ));
            }

            // Per-session: bf16 → f32 sync into each scratch's
            // moe_accum (the f32 buffer the post-MoE residual reads).
            for sess in 0..n {
                let src = unsafe { multi_moe_accum_bf16.as_ptr().add(sess * h) };
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_bf16_to_f32_copy(
                        src,
                        scratches[sess].moe_accum.as_mut_ptr(),
                        h as i32,
                    )
                };
                if rc != 0 {
                    return Err(anyhow::anyhow!(
                        "batched MoE: bf16→f32 unstack failed at sess {sess} step {step}"
                    ));
                }
            }
        } else if fused {
            // Dense route: Phase Dense above left `moe_accum` filled; Phase B0-D follow.
        } else {
            // Fallback: per-session full draft step (covers MoE + LM
            // head). When the Q4_0 fast path isn't viable (e.g. K-quant
            // routed experts, no SOA, bf16 disabled), we lose the
            // batched-MoE amortization but keep the LM-head batching
            // by doing per-session post-MoE + then batched LM head.
            //
            // This branch invokes the FULL per-session draft step
            // (including LM head + argmax), then the batched LM-head
            // path below is bypassed via an early-continue. The chain
            // pointer for step ≥ 1 still uses multi_argmax slots, but
            // the per-session path writes its argmax to its own
            // scratches[sess].argmax_out[step] — so we copy that into
            // multi_argmax after each session's call.
            for sess in 0..n {
                MTP_DRAFT_PER_SESSION_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let per_session_paged = MtpPagedSideChannel {
                    block_table_dev: paged.block_tables_dev[sess],
                    page_size: paged.page_size,
                    n_blocks_per_session: paged.n_blocks_per_session[sess],
                };
                let draft_pos = slots[sess].draft_start_pos + step;
                if step == 0 {
                    mtp_draft_step_soa(
                        mtp, main_weights,
                        Some(slots[sess].last_hidden),
                        slots[sess].last_confirmed,
                        draft_pos,
                        scratches[sess], gpu,
                        /*want_hidden_host=*/ false,
                        Some(per_session_paged),
                    )?;
                } else {
                    let prev_ptr = unsafe {
                        multi_argmax.as_ptr().add((step - 1) * n + sess) as *const i32
                    };
                    mtp_draft_step_chained(
                        mtp, main_weights,
                        /*prev_hidden=*/ None,
                        prev_ptr,
                        draft_pos,
                        scratches[sess], gpu,
                        /*want_hidden_host=*/ false,
                        /*argmax_slot=*/ step,
                        Some(per_session_paged),
                    )?;
                }
            }
            // Copy each session's per-step argmax into multi_argmax so
            // the chain pointer for step+1 reads from a stable buffer.
            // (Kernel-level: a small device-to-device i32 copy per
            // session per step. Total N × k extra copies — negligible.)
            for sess in 0..n {
                let dst = unsafe { multi_argmax.as_mut_ptr().add(step * n + sess) };
                let src = unsafe { scratches[sess].argmax_out.as_ptr().add(step) };
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                        dst as *mut u8,
                        src as *const u8,
                        std::mem::size_of::<i32>() as i64,
                    )
                };
                let _ = rc; // memcpy_async_raw is void on success
            }
            // Skip the batched LM-head path for this step — already
            // done per session above.
            continue;
        }

        // Phase B0: per-session post-MoE stages (residual 7n + output_norm 8).
        // Cheap kernels (one f32 add + one RMSNorm, both [h]); host-loop
        // is fine since amortizing them via _m kernels would gain ~µs.
        for sess in 0..n {
            mtp_draft_step_post_moe_skip_lm(
                mtp, main_weights, scratches[sess], gpu,
            )?;
        }

        // Phase C: ONE batched LM-head matmul across N stacked rows.
        // This is the load-bearing optimization: head weights load once.
        // Falls back to per-session `quant_matvec_batched_soa_kq` when
        // bf16-in path isn't available for the model's output_dtype.
        let lm_fast_q4_0 = main_weights.output_dtype == 2
            && main_weights.output_soa.is_some();
        let lm_fast_kq = super::utils::has_bf16_matvec_input(
            main_weights.output_dtype,
            &main_weights.output_soa,
            &main_weights.output_kq_soa,
        );

        // Phase B: stack per-session `normed` (f32) → `multi_normed_bf16`
        // (bf16) at row offset `sess * h`. Only the two bf16-in arms below
        // read it; the Hadamard dtype-143 arm does not, so skip the copies there.
        if lm_fast_q4_0 || lm_fast_kq {
            for sess in 0..n {
                let dst = unsafe { multi_normed_bf16.as_mut_ptr().add(sess * h) };
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                        scratches[sess].normed.as_ptr(),
                        dst,
                        h as i32,
                    )
                };
                if rc != 0 {
                    return Err(anyhow::anyhow!(
                        "batched LM head: f32→bf16 stack copy failed at sess {sess} step {step}"
                    ));
                }
            }
        }

        let rc = if lm_fast_q4_0 {
            let (sc, qs) = main_weights.output_soa.as_ref().unwrap();
            unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(
                    sc.as_ptr(), qs.as_ptr(),
                    multi_normed_bf16.as_ptr(), multi_logits.as_mut_ptr(),
                    vocab_size as i32, h as i32, n as i32,
                )
            }
        } else if lm_fast_kq {
            unsafe {
                super::utils::quant_matvec_bf16in_kq_m(
                    main_weights.output_dtype,
                    &main_weights.output_kq_soa,
                    multi_normed_bf16.as_ptr(), multi_logits.as_mut_ptr(),
                    vocab_size as i32, h as i32, n as i32,
                )
            }
        } else if main_weights.hadamard.is_some() && n <= 64 {
            // D11: dtype-143 LM head on a Hadamard-rotated trunk. Copy the N `normed` rows
            // contiguously, rotate them with ONE `rotate_into` (row-independent launch), then
            // ONE batched matvec (K1m at m <= 64: rows bit-identical to the m=1 call).
            let hd = main_weights.hadamard.as_ref().unwrap();
            for sess in 0..n {
                let rc_c = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                        multi_normed_f32.as_mut_ptr().add(sess * h) as *mut u8,
                        scratches[sess].normed.as_ptr() as *const u8,
                        (h * std::mem::size_of::<f32>()) as i64,
                    )
                };
                if rc_c != 0 {
                    return Err(anyhow::anyhow!(
                        "batched LM head: normed f32 stack copy failed at sess {sess} step {step}"
                    ));
                }
            }
            unsafe {
                hd.rotate_into(
                    multi_normed_f32.as_ptr(), multi_rot_f32.as_mut_ptr(), n, h, false, None,
                )?;
            }
            let no_soa: Option<(
                laiath_kernels::gpu::DeviceView<u8>,
                laiath_kernels::gpu::DeviceView<u8>,
            )> = None;
            unsafe {
                super::utils::quant_matvec_batched_soa_kq(
                    main_weights.output_dtype,
                    main_weights.output.as_ptr(), &no_soa, &main_weights.output_kq_soa,
                    multi_rot_f32.as_ptr(), multi_logits.as_mut_ptr(),
                    n as i32, vocab_size as i32, h as i32, gpu,
                )
            }
        } else {
            // Fallback: per-session `_m=1` calls. Still in scope for
            // model dtypes lacking the bf16-in dispatch (rare on the
            // current Q4_0 / Q4_K_M / Q5_K_M / Q6_K / Q8_0 lineup).
            let no_soa: Option<(
                laiath_kernels::gpu::DeviceView<u8>,
                laiath_kernels::gpu::DeviceView<u8>,
            )> = None;
            let mut any_rc = 0;
            for sess in 0..n {
                let logits_dst = unsafe {
                    multi_logits.as_mut_ptr().add(sess * vocab_size)
                };
                let lm_in = {
                    let sc = &mut *scratches[sess];
                    mtp_lm_head_input(
                        main_weights, sc.normed.as_ptr(), sc.rot.as_mut_ptr(), h,
                    )?
                };
                let rc_i = unsafe {
                    super::utils::quant_matvec_batched_soa_kq(
                        main_weights.output_dtype,
                        main_weights.output.as_ptr(), &no_soa, &main_weights.output_kq_soa,
                        lm_in, logits_dst,
                        1, vocab_size as i32, h as i32, gpu,
                    )
                };
                if rc_i != 0 { any_rc = rc_i; break; }
            }
            any_rc
        };
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "batched LM head failed at step {step}: rc={rc}"
            ));
        }

        // Phase D: ONE batched argmax across N rows of `multi_logits`.
        // Writes N i32 tokens into `multi_argmax[step*N..(step+1)*N]`.
        let argmax_dst = unsafe { multi_argmax.as_mut_ptr().add(step * n) };
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_argmax_f32_m(
                multi_logits.as_ptr(),
                vocab_size as i32,
                /*eos_id=*/ eos_id as i32,
                /*mask_eos=*/ draft_mask_eos, // eos-mask-via-caller: mtp_qwen.rs:batched_mtp_draft_step_n_sessions
                argmax_dst,
                n as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "batched argmax_f32_m failed at step {step}: rc={rc}"
            ));
        }
    }

    // Per-session draft_tokens fill: ONE D→H of all N×k argmax slots.
    // Drain the queue first: on the dense fallback the last step's slots were
    // filled by async copies (memcpy_async_raw, above). Their lazy anchor only
    // orders them before the next KERNEL; the D→H readout is a copy, so without
    // this wait it can read stale slots (V03 rot_cb_draft_rows_equal_solo: last
    // draft step differed from solo, flaky; passed with copies as kernels).
    gpu.sync();
    let mut tok_host = vec![0i32; n * k];
    batched_scratch.multi_argmax.copy_to_host(&mut tok_host)?;
    for sess in 0..n {
        for step in 0..k {
            slots[sess].draft_tokens.push(tok_host[step * n + sess] as u32);
        }
    }

    Ok(())
}

// PR-0 (peer-arch decompose, issue #643) — deprecation re-export.
// External callers (laiath-bench, laiath-core tests) import the type via
// `laiath_engine_base::model::mtp::MtpScratchBuffersSoa` (re-exported as
// `laiath_core::model::mtp::MtpScratchBuffersSoa`). Keep the historical
// name available for one release while we migrate them to the
// peer-arch-explicit form.
#[cfg(feature = "sycl")]
pub use self::MtpScratchBuffersQwen35Moe as MtpScratchBuffersSoa;

/// Host draft-embedding row of `id` from a raw token-embedding table, in the trunk's
/// convention (inverse Hadamard rotation applied when `inverse_signs` is `Some`).
/// Under `sycl` this is exactly `embed_lookup_rot`; without it only dtype 143 is
/// available (same dequant + rotation lines), which keeps the unit test device-free.
pub fn mtp_draft_embed_row_from_table(
    table: &[u8],
    dtype: u32,
    id: u32,
    hidden: usize,
    inverse_signs: Option<&[f32]>,
) -> anyhow::Result<Vec<f32>> {
    #[cfg(feature = "sycl")]
    {
        super::utils::embed_lookup_rot(table, dtype, &[id], hidden, inverse_signs)
    }
    #[cfg(not(feature = "sycl"))]
    {
        if dtype != 143 {
            anyhow::bail!("mtp_draft_embed_row_from_table: dtype {dtype} needs the sycl build");
        }
        let bytes_per_row = hidden / 128 * 28;
        let off = id as usize * bytes_per_row;
        let mut out = vec![0.0f32; hidden];
        super::ptq1_0::dequant_row(&table[off..off + bytes_per_row], &mut out);
        if let Some(signs) = inverse_signs {
            super::hadamard::rotate_cpu(&mut out, signs, true);
        }
        Ok(out)
    }
}

/// Blocking read of one i32 token id from a device pointer (the arena-dropped MTP draft path).
#[cfg(feature = "sycl")]
fn mtp_read_device_token(p: *const i32) -> u32 {
    let mut t = [0i32; 1];
    unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
            t.as_mut_ptr() as *mut u8,
            p as *const u8,
            std::mem::size_of::<i32>() as i64,
        );
    }
    t[0] as u32
}

/// RT-1 host helper: the MTP draft embedding row of `id`, rotated exactly like the trunk's
/// own embedding lookup (`embed_inverse_signs`). Oracle and fallback of the device gather.
#[cfg(feature = "sycl")]
pub fn mtp_draft_embed_row(
    main_weights: &super::weights::ModelWeights,
    id: u32,
) -> anyhow::Result<Vec<f32>> {
    let dtype = {
        use crate::model::weights::tensor_dtype;
        tensor_dtype(&main_weights.gguf, "token_embd.weight")
    };
    mtp_draft_embed_row_from_table(
        &main_weights.token_embd_cpu,
        dtype,
        id,
        main_weights.hidden_size,
        main_weights.config.embed_inverse_signs(),
    )
}

/// C-K143G consumer: device gather of the dtype-143 rows `ids_dev` into `out`
/// (`n_ids * hidden` f32), then the in-place inverse Hadamard rotate with the trunk
/// embedding's sign convention. Returns the gather rc (non-zero: `out` is undefined and
/// the caller falls back to [`mtp_draft_embed_row`]).
#[cfg(feature = "sycl")]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn mtp_draft_embed_rows_device(
    main_weights: &super::weights::ModelWeights,
    ids_dev: *const u32,
    n_ids: usize,
    out: *mut f32,
    _gpu: &GpuDevice,
) -> anyhow::Result<i32> {
    if main_weights.token_embd_dropped {
        return Ok(-1); // no device table: the caller falls back to `mtp_draft_embed_row`
    }
    let hidden = main_weights.hidden_size;
    let rc = unsafe {
        laiath_kernels::dequant::laiath_esimd_embed_gather_ptq1_0(
            main_weights.token_embd.as_ptr(),
            ids_dev,
            n_ids as i32,
            hidden as i32,
            out,
        )
    };
    if rc != 0 {
        return Ok(rc);
    }
    if main_weights.config.embed_inverse_signs().is_some() {
        if let Some(h) = main_weights.hadamard.as_ref() {
            unsafe { h.rotate_into(out as *const f32, out, n_ids, hidden, true, None)?; }
        }
    }
    Ok(0)
}

/// D4: the f32 input of the draft LM-head matvec. On a Hadamard-rotated trunk the output
/// matrix is rotated, so a forward-rotated copy of `normed` goes in `rot` (the unrotated
/// `normed` stays for every other reader); otherwise `normed` itself.
#[cfg(feature = "sycl")]
fn mtp_lm_head_input(
    main_weights: &super::weights::ModelWeights,
    normed: *const f32,
    rot: *mut f32,
    h: usize,
) -> anyhow::Result<*const f32> {
    match main_weights.hadamard.as_ref() {
        Some(hd) => {
            unsafe { hd.rotate_into(normed, rot, 1, h, false, None)?; }
            Ok(rot as *const f32)
        }
        None => Ok(normed),
    }
}

/// Dtype-143 draft embedding of the device-held token `tok_ptr` into the device row `out`:
/// device gather + rotate; on a non-zero gather rc, read the id D->H, build the row on the
/// host and upload it. Never fails for a 143 lookup short of a copy error.
#[cfg(feature = "sycl")]
fn mtp_draft_embed_143_device_or_host(
    main_weights: &super::weights::ModelWeights,
    tok_ptr: *const i32,
    out: *mut f32,
    gpu: &GpuDevice,
) -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    static DEV_ECHO: AtomicBool = AtomicBool::new(false);
    static HOST_ECHO: AtomicBool = AtomicBool::new(false);
    let rc = mtp_draft_embed_rows_device(main_weights, tok_ptr as *const u32, 1, out, gpu)?;
    if rc == 0 {
        if !DEV_ECHO.swap(true, Ordering::Relaxed) {
            eprintln!("[LAIATH] mtp draft embed path=device dtype=143");
        }
        return Ok(());
    }
    if !HOST_ECHO.swap(true, Ordering::Relaxed) {
        eprintln!("[LAIATH] mtp draft embed path=host dtype=143 rc={rc}");
    }
    gpu.sync();
    let mut id: u32 = 0;
    let drc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
            &mut id as *mut u32 as *mut u8, tok_ptr as *const u8, 4,
        )
    };
    if drc != 0 {
        anyhow::bail!("MTP draft embed host fallback: token id D->H failed rc={drc}");
    }
    let row = mtp_draft_embed_row(main_weights, id)?;
    let urc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
            out as *mut u8, row.as_ptr() as *const u8, (row.len() * 4) as i64,
        )
    };
    if urc != 0 {
        anyhow::bail!("MTP draft embed host fallback: row H->D failed rc={urc}");
    }
    Ok(())
}

#[cfg(test)]
mod rot_tests {
    use super::mtp_draft_embed_row_from_table;
    use crate::model::ptq1_0::dequant_row;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn draft_embed_row_matches_trunk_rot() {
        const HIDDEN: usize = 1024;
        const ROWS: usize = 3;
        let bpr = HIDDEN / 128 * 28;
        // Deterministic synthetic table: trit bytes from an LCG, f16 scale 0.5 (0x3800).
        let mut state: u64 = 0x9E3779B97F4A7C15;
        let mut table = vec![0u8; ROWS * bpr];
        for blk in table.chunks_exact_mut(28) {
            for b in blk[..26].iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (state >> 33) as u8;
            }
            blk[26..28].copy_from_slice(&0x3800u16.to_le_bytes());
        }
        let signs: Vec<f32> =
            (0..HIDDEN).map(|i| if (i * 7 + i / 3) % 5 < 2 { -1.0 } else { 1.0 }).collect();
        for id in 0..ROWS as u32 {
            let got = mtp_draft_embed_row_from_table(&table, 143, id, HIDDEN, Some(&signs)).unwrap();
            let mut plain = vec![0.0f32; HIDDEN];
            dequant_row(&table[id as usize * bpr..(id as usize + 1) * bpr], &mut plain);
            // Independent reference (not `rotate_cpu`): dense normalized Walsh-Hadamard
            // H[i][j] = (-1)^popcount(i & j) / sqrt(1024) in f64, then the sign vector
            // (inverse rotation: h = s * (H z)).
            let norm = 1.0 / (HIDDEN as f64).sqrt();
            let want: Vec<f32> = (0..HIDDEN)
                .map(|i| {
                    let acc: f64 = (0..HIDDEN)
                        .map(|j| {
                            let sgn = if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
                            sgn * plain[j] as f64
                        })
                        .sum();
                    (acc * norm) as f32 * signs[i]
                })
                .collect();
            let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-3, "row {id}: helper != dense WHT reference, max_err={max_err}");
            assert!(got.iter().zip(&plain).any(|(a, b)| a.to_bits() != b.to_bits()),
                "row {id}: rotated row equals the unrotated row");
            let unrot = mtp_draft_embed_row_from_table(&table, 143, id, HIDDEN, None).unwrap();
            assert!(unrot.iter().zip(&plain).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod tests {
    use super::parse_positive_chunk_size_env;

    // The embedded Q8_0 head's batched-prefill f32 operand: B[c][r] must be
    // exactly W[r][c] = fp16 scale * int8 (lossless in f32), for a 3x64 tensor
    // (two blocks per row, distinct scales, values over the whole int8 range).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q8_0_to_f32_transposed_is_exact_transpose() {
        let (nrows, ncols) = (3usize, 64usize);
        let mut packed = Vec::new();
        let mut want = vec![0.0f32; nrows * ncols];
        for r in 0..nrows {
            for b in 0..ncols / 32 {
                let d = half::f16::from_f32(0.0123 * (r * 2 + b + 1) as f32);
                packed.extend_from_slice(&d.to_bits().to_le_bytes());
                for i in 0..32 {
                    let q = ((r * 37 + b * 11 + i * 9) % 256) as u8 as i8;
                    packed.push(q as u8);
                    want[r * ncols + b * 32 + i] = d.to_f32() * q as f32;
                }
            }
        }
        let got = super::q8_0_to_f32_transposed(&packed, nrows, ncols).unwrap();
        for r in 0..nrows {
            for c in 0..ncols {
                assert_eq!(got[c * nrows + r].to_bits(), want[r * ncols + c].to_bits(), "r={r} c={c}");
            }
        }
        assert!(super::q8_0_to_f32_transposed(&packed[1..], nrows, ncols).is_err());
    }

    // Regression test for the migrated hang-guard: `LAIATH_PREFILL_CHUNK_SIZE
    // =0` (or any other unparseable/absent value) must never reach the
    // caller's `alloc_cap` — see `parse_positive_chunk_size_env`'s doc
    // comment for the hang mechanism this guards against. Device-free (pure
    // `Option<String>` -> `Option<usize>` logic).

    #[test]
    fn parse_positive_chunk_size_env_zero_is_rejected() {
        assert_eq!(parse_positive_chunk_size_env(Some("0".to_string())), None);
    }

    #[test]
    fn parse_positive_chunk_size_env_positive_is_accepted() {
        assert_eq!(parse_positive_chunk_size_env(Some("2048".to_string())), Some(2048));
    }

    #[test]
    fn parse_positive_chunk_size_env_absent_is_none() {
        assert_eq!(parse_positive_chunk_size_env(None), None);
    }

    #[test]
    fn parse_positive_chunk_size_env_unparseable_is_none() {
        assert_eq!(parse_positive_chunk_size_env(Some("not_a_number".to_string())), None);
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::{MtpBatchedInnerFailed, MtpBatchedResourceExhausted};

    #[test]
    fn wp22a2_is_resource_exhausted_distinguishes_wrapped_error() {
        let exhausted = MtpBatchedInnerFailed(anyhow::Error::new(MtpBatchedResourceExhausted { rc: -5 }));
        assert!(exhausted.is_resource_exhausted());
        let generic = MtpBatchedInnerFailed(anyhow::anyhow!("other failure"));
        assert!(!generic.is_resource_exhausted());
        assert_eq!(generic.to_string(), "other failure");
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w3 {
    use super::{mtp_draft_needs_shared_sdp, mtp_fast_draft_eligible};

    /// The fast Q4_0 draft path needs fc_dtype == 2 AND all six SOA/bf16 shadows: dropping any
    /// single one (or any other fc dtype) keeps the head on the slow dtype-aware path.
    #[test]
    fn wp28f2_fast_draft_eligible_every_gate_blocks() {
        assert!(mtp_fast_draft_eligible(2, true, true, true, true, true, true));
        assert!(!mtp_fast_draft_eligible(0, true, true, true, true, true, true), "fc dtype 0");
        assert!(!mtp_fast_draft_eligible(2, false, true, true, true, true, true), "normed_bf16 missing");
        assert!(!mtp_fast_draft_eligible(2, true, false, true, true, true, true), "ffn_normed_bf16 missing");
        assert!(!mtp_fast_draft_eligible(2, true, true, true, false, true, true), "attn_k soa missing");
        assert!(!mtp_fast_draft_eligible(2, true, true, true, true, false, true), "attn_v soa missing");
        assert!(!mtp_fast_draft_eligible(2, true, true, true, true, true, false), "attn_output soa missing");
    }

    /// Only the GQA-6 shape (24 Q heads / 4 KV heads / head_dim 256) needs the shared SDP dispatch;
    /// changing any one dimension, or a ratio-8 shape, keeps the direct paged kernels.
    #[test]
    fn wp28f2_draft_needs_shared_sdp_only_for_gqa6() {
        assert!(mtp_draft_needs_shared_sdp(24, 4, 256));
        assert!(!mtp_draft_needs_shared_sdp(32, 4, 256), "n_heads differs");
        assert!(!mtp_draft_needs_shared_sdp(24, 8, 256), "n_kv differs");
        assert!(!mtp_draft_needs_shared_sdp(24, 4, 128), "head_dim differs");
        assert!(!mtp_draft_needs_shared_sdp(16, 2, 256), "ratio-8 Qwen3.6 shape");
    }
}
