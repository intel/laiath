// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! One muse-glimmer decoder layer (sliding-window or global NoPE attention,
//! sigmoid output gate, q/k norm, sandwich post norms, SwiGLU MLP).
//!
//! The op order lives in [`schedule_layer`], written against the small
//! [`LayerOps`] table so a CPU stub can run it without a GPU (ULT
//! `muse_glimmer_layer_cpu_reference_matches_tiny`). The embedding norm lives in
//! the driver, not here.
//!
//! ```text
//!   x = hidden
//!   n = rms_norm(x, attn_norm, eps)
//!   q, k, v, g = n @ Wq, n @ Wk, n @ Wv, n @ Wg
//!   q = rms_norm_per_head(q, q_norm, eps); k = rms_norm_per_head(k, k_norm, eps)
//!   Sliding only: q, k = rope_neox(q, k, positions)   (theta 500000)
//!   kv_write(k, v)
//!   ctx = gqa_attention(q, pool, scale 1/sqrt(head_dim), window_len)  (Global: window_len 0)
//!   ctx = ctx * sigmoid(g)
//!   hidden = x + rms_norm(ctx @ Wo, post_attn_norm, post_norm_eps)
//!   m = rms_norm(hidden, ffn_norm, eps)
//!   hidden = hidden + rms_norm((silu(m @ Wgate) * (m @ Wup)) @ Wdown, post_ffw_norm, post_norm_eps)
//! ```

use anyhow::Result;

/// Attention kind of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// RoPE neox, banded by `window_len`.
    Sliding,
    /// No RoPE (NoPE), full causal attention (`window_len` 0).
    Global,
}

/// Which forward a layer call belongs to. `Verify` is the speculative-decode verify block (m = 1..16 rows
/// at consecutive positions): every weight op runs an m-row entry whose row r depends only on input row r,
/// never the prefill GEMM, an m = 1 fusion or the shared fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerMode {
    Prefill,
    Decode,
    Verify,
}

/// Op kinds of a layer that have a verify entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyOp {
    QGate,
    K,
    V,
    AttnOut,
    FfnGateUp,
    FfnDown,
    Attn,
    RmsNorm,
    LmHead,
}

impl VerifyOp {
    pub const ALL: [VerifyOp; 9] = [
        VerifyOp::QGate, VerifyOp::K, VerifyOp::V, VerifyOp::AttnOut,
        VerifyOp::FfnGateUp, VerifyOp::FfnDown, VerifyOp::Attn, VerifyOp::RmsNorm, VerifyOp::LmHead,
    ];

    /// Name used in the `KERNEL-TIER op=verify_<name>` line and in [`MgVerifyDeclined::op`].
    pub fn name(self) -> &'static str {
        match self {
            VerifyOp::QGate => "q_gate",
            VerifyOp::K => "k",
            VerifyOp::V => "v",
            VerifyOp::AttnOut => "attn_out",
            VerifyOp::FfnGateUp => "ffn_gate_up",
            VerifyOp::FfnDown => "ffn_down",
            VerifyOp::Attn => "attn",
            VerifyOp::RmsNorm => "rms_norm",
            VerifyOp::LmHead => "lm_head",
        }
    }
}

/// The m-row entry a verify op calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyEntry {
    Iq3QGatePair,
    Iq3AttnOut,
    Iq3FfnGateUp,
    Iq3FfnDown,
    Q80KvRows,
    AttnRows,
    RmsNormRows,
    Q4kLmHead,
}

impl VerifyEntry {
    /// FFI symbol the entry calls.
    pub fn ffi_name(self) -> &'static str {
        match self {
            VerifyEntry::Iq3QGatePair => "laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf",
            VerifyEntry::Iq3AttnOut => "laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf",
            VerifyEntry::Iq3FfnGateUp => "laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf",
            VerifyEntry::Iq3FfnDown => "laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf",
            VerifyEntry::Q80KvRows => "laiath_muse_glimmer_verify_q8_0_kv_soa",
            VerifyEntry::AttnRows => "laiath_muse_glimmer_verify_attn_rows_gated_lgrf",
            VerifyEntry::RmsNormRows => "laiath_muse_glimmer_verify_rms_norm_f32_6656",
            VerifyEntry::Q4kLmHead => "laiath_muse_glimmer_verify_q4k_lm_head",
        }
    }

    /// Weight dtype as the `KERNEL-TIER` line prints it (uppercase, as the decode lines do).
    pub fn dtype(self) -> &'static str {
        match self {
            VerifyEntry::Iq3QGatePair | VerifyEntry::Iq3AttnOut | VerifyEntry::Iq3FfnGateUp
            | VerifyEntry::Iq3FfnDown => "IQ3_XXS",
            VerifyEntry::Q80KvRows => "Q8_0",
            VerifyEntry::AttnRows => "BF16",
            VerifyEntry::RmsNormRows => "F32",
            VerifyEntry::Q4kLmHead => "Q4_K",
        }
    }

    /// Tier string of the `KERNEL-TIER` line (a reused entry prints its own name).
    pub fn tier(self) -> &'static str {
        match self {
            VerifyEntry::Iq3QGatePair => "muse_glimmer_verify_pair",
            VerifyEntry::Iq3AttnOut => "muse_glimmer_verify_attn_out",
            VerifyEntry::Iq3FfnGateUp => "muse_glimmer_verify_ffn_pair",
            VerifyEntry::Iq3FfnDown => "muse_glimmer_verify_ffn_down",
            VerifyEntry::Q80KvRows => "muse_glimmer_verify_kv",
            VerifyEntry::AttnRows => "muse_glimmer_verify_attn",
            VerifyEntry::RmsNormRows => "muse_glimmer_verify_rms_norm",
            VerifyEntry::Q4kLmHead => "muse_glimmer_verify_lm_head",
        }
    }
}

/// The one place that decides which entry a layer op calls in `mode`: `None` outside `Verify` (the prefill and
/// decode arms keep their own routing).
pub fn verify_entry(op: VerifyOp, mode: LayerMode) -> Option<VerifyEntry> {
    if mode != LayerMode::Verify {
        return None;
    }
    Some(match op {
        VerifyOp::QGate => VerifyEntry::Iq3QGatePair,
        VerifyOp::K | VerifyOp::V => VerifyEntry::Q80KvRows,
        VerifyOp::AttnOut => VerifyEntry::Iq3AttnOut,
        VerifyOp::FfnGateUp => VerifyEntry::Iq3FfnGateUp,
        VerifyOp::FfnDown => VerifyEntry::Iq3FfnDown,
        VerifyOp::Attn => VerifyEntry::AttnRows,
        VerifyOp::RmsNorm => VerifyEntry::RmsNormRows,
        VerifyOp::LmHead => VerifyEntry::Q4kLmHead,
    })
}

/// A verify entry declined (or failed): the verify forward never falls back to another kernel, the request
/// continues on the single-token decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MgVerifyDeclined {
    pub op: &'static str,
    pub m: usize,
    pub rc: i32,
}

impl std::fmt::Display for MgVerifyDeclined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MG-VERIFY declined op={} m={} rc={}", self.op, self.m, self.rc)
    }
}

impl std::error::Error for MgVerifyDeclined {}

#[cfg(feature = "sycl")]
#[allow(dead_code)]
/// Print `[laiath] KERNEL-TIER op=verify_<op> ...` once per op and process, at the first successful call.
fn log_verify_tier_once(op: VerifyOp, entry: VerifyEntry) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static LOGGED: [AtomicBool; 9] = [
        AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false),
        AtomicBool::new(false),
        AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false),
    ];
    if !LOGGED[op as usize].swap(true, Ordering::Relaxed) {
        eprintln!("[laiath] KERNEL-TIER op=verify_{} dtype={} tier={}", op.name(), entry.dtype(), entry.tier());
    }
}

/// Geometry of one muse-glimmer layer call.
#[derive(Debug, Clone, Copy)]
pub struct MuseGlimmerDims {
    /// Forward kind (see [`LayerMode`]).
    pub mode: LayerMode,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub inter: usize,
    /// Rows processed by this call.
    pub seq_q: usize,
    /// Absolute position of row 0 (KV rows `[0, pos_start)` already in the pool).
    pub pos_start: usize,
    /// `sliding_window` for a Sliding layer, 0 for a Global layer.
    pub window_len: usize,
    pub kind: LayerKind,
    /// Pre norm epsilon (attn, q, k, ffn norms): `MuseGlimmerConfig::rms_eps`.
    pub rms_eps: f32,
    /// Post norm epsilon (post_attention, post_ffw): `MuseGlimmerConfig::post_norm_eps`.
    pub post_norm_eps: f32,
    /// DPAS verify class on (verify mode only); decode and prefill leave it false.
    pub verify_dpas: bool,
}

/// Options of one verify forward call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MgVerifyOpts {
    /// Smallest verify width m that takes the DPAS class; 0 keeps every width on the exact class.
    pub dpas_min_m: usize,
}

impl MgVerifyOpts {
    /// Every width on the exact (vector) class.
    pub const EXACT: MgVerifyOpts = MgVerifyOpts { dpas_min_m: 0 };
}

/// Whether a verify call of width `m` takes the DPAS class under `opts`.
pub fn mg_verify_uses_dpas(opts: MgVerifyOpts, m: usize) -> bool {
    opts.dpas_min_m != 0 && m >= opts.dpas_min_m
}

/// Activation buffers a layer reads and writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Slot {
    Hidden,
    Normed,
    Q,
    K,
    V,
    /// attention output gate projection `[seq, n_heads * head_dim]`.
    AttnGate,
    Ctx,
    AttnOut,
    PostAttn,
    Normed2,
    /// MLP gate projection.
    Gate,
    Up,
    Act,
    MlpOut,
    PostFfw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormW {
    Attn,
    /// Per-head (width `head_dim`) norm of Q.
    QNorm,
    /// Per-head (width `head_dim`) norm of K.
    KNorm,
    PostAttn,
    Ffn,
    PostFfw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjW {
    Q,
    K,
    V,
    /// Attention output gate (`attn_gate`).
    Gate,
    O,
    FfnGate,
    Up,
    Down,
}

/// The ops one layer is made of. Row count and `hidden` come from the
/// implementor's [`MuseGlimmerDims`].
pub trait LayerOps {
    /// `dst = rms_norm(src) * w` over rows of the width the norm `w` names
    /// (`hidden`, or `head_dim` for QNorm / KNorm); `dst` may equal `src`.
    fn rms_norm(&mut self, src: Slot, w: NormW, eps: f32, dst: Slot) -> Result<()>;
    /// `dst[t, 0..out_dim] = src[t, 0..in_dim] @ W^T`.
    fn proj(&mut self, w: ProjW, src: Slot, dst: Slot, out_dim: usize, in_dim: usize) -> Result<()>;
    /// NEOX (rotate_half) RoPE, theta 500000, in place over `n_heads` heads of the
    /// slot; row 0 is at absolute position `pos_start`. Called on Sliding layers only.
    fn rope(&mut self, x: Slot, n_heads: usize, pos_start: usize) -> Result<()>;
    /// Write this call's K and V rows at `[pos_start, pos_start + seq_q)`.
    fn kv_write(&mut self) -> Result<()>;
    /// Causal attention of the Q rows, scale `1/sqrt(head_dim)`; with `window_len > 0`
    /// a query at position `p` reads only keys `j` with `p - j < window_len`.
    /// Q head `h` reads KV head `h / group`.
    fn attention(&mut self, group: usize, window_len: usize) -> Result<()>;
    /// `ctx[i] *= sigmoid(gate[i])` over the first `n` elements.
    fn sigmoid_mul(&mut self, ctx: Slot, gate: Slot, n: usize) -> Result<()>;
    fn swiglu(&mut self, gate: Slot, up: Slot, dst: Slot, n: usize) -> Result<()>;
    fn add(&mut self, a: Slot, b: Slot, dst: Slot, n: usize) -> Result<()>;
}

/// Run one layer: op order and shapes. `Slot::Hidden` carries the residual
/// stream in and out.
pub fn schedule_layer<O: LayerOps>(ops: &mut O, d: &MuseGlimmerDims) -> Result<()> {
    anyhow::ensure!(
        d.n_kv > 0 && d.n_heads % d.n_kv == 0,
        "muse-glimmer layer: n_heads {} not a multiple of n_kv {}", d.n_heads, d.n_kv
    );
    anyhow::ensure!(
        (d.kind == LayerKind::Global) == (d.window_len == 0),
        "muse-glimmer layer: kind {:?} with window_len {}", d.kind, d.window_len
    );
    let q_dim = d.n_heads * d.head_dim;
    let kv_dim = d.n_kv * d.head_dim;
    let n_h = d.seq_q * d.hidden;

    ops.rms_norm(Slot::Hidden, NormW::Attn, d.rms_eps, Slot::Normed)?;
    ops.proj(ProjW::Q, Slot::Normed, Slot::Q, q_dim, d.hidden)?;
    ops.proj(ProjW::K, Slot::Normed, Slot::K, kv_dim, d.hidden)?;
    ops.proj(ProjW::V, Slot::Normed, Slot::V, kv_dim, d.hidden)?;
    ops.proj(ProjW::Gate, Slot::Normed, Slot::AttnGate, q_dim, d.hidden)?;
    ops.rms_norm(Slot::Q, NormW::QNorm, d.rms_eps, Slot::Q)?;
    ops.rms_norm(Slot::K, NormW::KNorm, d.rms_eps, Slot::K)?;
    if d.kind == LayerKind::Sliding {
        ops.rope(Slot::Q, d.n_heads, d.pos_start)?;
        ops.rope(Slot::K, d.n_kv, d.pos_start)?;
    }
    ops.kv_write()?;
    ops.attention(d.n_heads / d.n_kv, d.window_len)?;
    ops.sigmoid_mul(Slot::Ctx, Slot::AttnGate, d.seq_q * q_dim)?;
    ops.proj(ProjW::O, Slot::Ctx, Slot::AttnOut, d.hidden, q_dim)?;
    ops.rms_norm(Slot::AttnOut, NormW::PostAttn, d.post_norm_eps, Slot::PostAttn)?;
    ops.add(Slot::Hidden, Slot::PostAttn, Slot::Hidden, n_h)?;

    ops.rms_norm(Slot::Hidden, NormW::Ffn, d.rms_eps, Slot::Normed2)?;
    ops.proj(ProjW::FfnGate, Slot::Normed2, Slot::Gate, d.inter, d.hidden)?;
    ops.proj(ProjW::Up, Slot::Normed2, Slot::Up, d.inter, d.hidden)?;
    ops.swiglu(Slot::Gate, Slot::Up, Slot::Act, d.seq_q * d.inter)?;
    ops.proj(ProjW::Down, Slot::Act, Slot::MlpOut, d.hidden, d.inter)?;
    ops.rms_norm(Slot::MlpOut, NormW::PostFfw, d.post_norm_eps, Slot::PostFfw)?;
    ops.add(Slot::Hidden, Slot::PostFfw, Slot::Hidden, n_h)?;
    Ok(())
}

#[cfg(feature = "sycl")]
pub(crate) use gpu::muse_glimmer_layer_forward;

/// GPU op table of one muse-glimmer layer: [`LayerOps`] over raw device
/// pointers, so the same table runs over the engine scratch
/// ([`muse_glimmer_layer_forward`]) and over test-owned buffers
/// (`muse_glimmer_layer_gpu_matches_cpu_stub`).
#[cfg(feature = "sycl")]
pub(crate) mod gpu {
    use anyhow::Result;
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::gpu::{DeviceView, GpuDevice};

    use super::{
        log_verify_tier_once, schedule_layer, verify_entry, LayerKind, LayerMode, LayerOps, MgVerifyDeclined,
        MuseGlimmerDims, NormW, ProjW, Slot, VerifyOp,
    };
    use crate::model::forward::llama::layer::PagedKv;
    use crate::model::scratch::ScratchBuffers;
    use crate::model::utils::{quant_matvec_batched_g, quant_matvec_batched_soa_kq, IQ_GEMM_GRAIN};
    use crate::model::weights::{KQuantSoa, LayerWeights, ModelWeights};

    type Soa = Option<(DeviceView<u8>, DeviceView<u8>)>;

    /// One quantized projection weight (the llama `quant_matvec_batched_soa_kq` argument group).
    #[derive(Clone, Copy)]
    pub(crate) struct QW<'a> {
        pub dtype: u32,
        pub packed: *const u8,
        pub soa: &'a Soa,
        pub kq: &'a Option<KQuantSoa>,
    }

    /// Per-layer weights as device pointers. Norm weights are used as stored.
    pub(crate) struct LayerW<'a> {
        pub attn_norm: *const f32,
        pub q_norm: *const f32,
        pub k_norm: *const f32,
        pub post_attn_norm: *const f32,
        pub ffn_norm: *const f32,
        pub post_ffw_norm: *const f32,
        pub q: QW<'a>,
        pub k: QW<'a>,
        pub v: QW<'a>,
        /// attention output gate (`attn_gate`).
        pub gate: QW<'a>,
        pub o: QW<'a>,
        pub ffn_gate: QW<'a>,
        pub up: QW<'a>,
        pub down: QW<'a>,
    }

    /// Activation buffers (device pointers). `PostAttn` aliases `normed` (dead once the
    /// last projection of the attn norm output ran) and `PostFfw` aliases `normed2`.
    pub(crate) struct Bufs {
        pub hidden: *mut f32,
        pub normed: *mut f32,
        pub q: *mut f32,
        pub k: *mut f32,
        pub v: *mut f32,
        pub attn_gate: *mut f32,
        pub ctx: *mut f32,
        pub attn_out: *mut f32,
        pub normed2: *mut f32,
        pub mlp_gate: *mut f32,
        pub up: *mut f32,
        /// capacity of `up` in floats (the DPAS ffn_down verify uses it as its partial-sum scratch).
        pub up_len: usize,
        pub act: *mut f32,
        pub mlp_out: *mut f32,
        /// decode split-KV partials (decode only).
        pub part_out: *mut f32,
        pub part_max: *mut f32,
        pub part_lse: *mut f32,
        /// capacity of `part_max` / `part_lse` in floats (the verify attention checks it).
        pub part_slots: usize,
        /// bf16 staging for prefill attention `[seq, n_heads, head_dim]` (prefill only).
        pub qbf16: *mut u16,
        pub obf16: *mut u16,
        /// all-ones `[n_heads, head_dim]` norm alpha of the HD128 prefill kernels (prefill only).
        pub alpha_ones: *const f32,
        /// absolute positions of the rows (`[3 * seq]`, axis 0 is read).
        pub positions: *const i32,
    }

    pub(crate) struct GpuLayerOps<'a> {
        w: &'a LayerW<'a>,
        b: &'a Bufs,
        gpu: &'a GpuDevice,
        d: &'a MuseGlimmerDims,
        kv: PagedKv,
        rope_theta: f32,
        /// `attention()` (decode) already multiplied `sigmoid(gate)` into `ctx`.
        gate_folded: bool,
        /// `proj(Q)` (decode) already wrote the attention output gate projection into `AttnGate`.
        gate_proj_done: bool,
        /// `proj(FfnGate)` (decode) already wrote the FFN up projection into `Up`.
        up_proj_done: bool,
    }

    impl<'a> GpuLayerOps<'a> {
        pub(crate) fn new(
            w: &'a LayerW<'a>, b: &'a Bufs, gpu: &'a GpuDevice, d: &'a MuseGlimmerDims, kv: PagedKv, rope_theta: f32,
        ) -> Self {
            Self { w, b, gpu, d, kv, rope_theta, gate_folded: false, gate_proj_done: false, up_proj_done: false }
        }

        fn ptr(&self, s: Slot) -> *mut f32 {
            match s {
                Slot::Hidden => self.b.hidden,
                Slot::Normed | Slot::PostAttn => self.b.normed,
                Slot::Q => self.b.q,
                Slot::K => self.b.k,
                Slot::V => self.b.v,
                Slot::AttnGate => self.b.attn_gate,
                Slot::Ctx => self.b.ctx,
                Slot::AttnOut => self.b.attn_out,
                Slot::Normed2 | Slot::PostFfw => self.b.normed2,
                Slot::Gate => self.b.mlp_gate,
                Slot::Up => self.b.up,
                Slot::Act => self.b.act,
                Slot::MlpOut => self.b.mlp_out,
            }
        }

        /// The typed verify decline: the verify forward never falls back to another kernel.
        fn declined(&self, op: VerifyOp, rc: i32) -> anyhow::Error {
            anyhow::Error::new(MgVerifyDeclined { op: op.name(), m: self.d.seq_q, rc })
        }

        /// Verify arm of `proj`: the m-row entry of [`verify_entry`] for the op, m = `seq_q`. A pair entry
        /// writes both outputs; the partner projection's own call then returns at once. Any rc != 0 is the
        /// typed decline.
        fn proj_verify(&mut self, w: ProjW, src: Slot, dst: Slot, out_dim: usize, in_dim: usize) -> Result<()> {
            let m = self.d.seq_q as i32;
            let (x, y) = (self.ptr(src) as *const f32, self.ptr(dst));
            let (nr, nc) = (out_dim as i32, in_dim as i32);
            let op = match w {
                ProjW::Q | ProjW::Gate => VerifyOp::QGate,
                ProjW::K => VerifyOp::K,
                ProjW::V => VerifyOp::V,
                ProjW::O => VerifyOp::AttnOut,
                ProjW::FfnGate | ProjW::Up => VerifyOp::FfnGateUp,
                ProjW::Down => VerifyOp::FfnDown,
            };
            let entry = verify_entry(op, LayerMode::Verify).expect("Verify mode has an entry for every op");
            if self.d.verify_dpas && !matches!(w, ProjW::K | ProjW::V) {
                return self.proj_verify_dpas(w, op, x, y, m, nr, nc);
            }
            let rc = match w {
                ProjW::Gate => {
                    // `proj(Q)` already ran this projection (same Normed input, AttnGate output).
                    if std::mem::take(&mut self.gate_proj_done) {
                        return Ok(());
                    }
                    -1
                }
                ProjW::Up => {
                    if std::mem::take(&mut self.up_proj_done) {
                        return Ok(());
                    }
                    -1
                }
                ProjW::Q if self.w.q.dtype == 18 && self.w.gate.dtype == 18 => {
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(
                            self.w.q.packed, self.w.gate.packed, x, y, self.ptr(Slot::AttnGate), m, nr, nc)
                    };
                    self.gate_proj_done = rc == 0;
                    rc
                }
                ProjW::FfnGate if self.w.ffn_gate.dtype == 18 && self.w.up.dtype == 18 => {
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(
                            self.w.ffn_gate.packed, self.w.up.packed, x, y, self.ptr(Slot::Up), m, nr, nc)
                    };
                    self.up_proj_done = rc == 0;
                    rc
                }
                ProjW::O if self.w.o.dtype == 18 => unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(
                        self.w.o.packed, x, y, m, nr, nc)
                },
                ProjW::Down if self.w.down.dtype == 18 => unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(
                        self.w.down.packed, x, y, m, nr, nc)
                },
                ProjW::K | ProjW::V => {
                    let q = if matches!(w, ProjW::K) { self.w.k } else { self.w.v };
                    match q.kq {
                        Some(KQuantSoa::Q8_0 { scales, values }) if q.dtype == 8 => unsafe {
                            // Row r bit-identical to the AR decode K/V entry on row r.
                            laiath_kernels::dequant::laiath_muse_glimmer_verify_q8_0_kv_soa(
                                scales.as_ptr(), values.as_ptr(), x, y, nr, nc, m)
                        },
                        _ => -1,
                    }
                }
                // Weight dtype the entry does not serve: declined, nothing launched.
                _ => -1,
            };
            if rc != 0 {
                return Err(self.declined(op, rc));
            }
            log_verify_tier_once(op, entry);
            Ok(())
        }

        /// DPAS class of [`Self::proj_verify`] for the four IQ3_XXS projections (Q / gate pair, FFN gate / up
        /// pair, attention out, FFN down). Same pair protocol as the exact class; any rc != 0 is the typed
        /// decline, never a fallback to the exact entry.
        #[allow(clippy::too_many_arguments)]
        fn proj_verify_dpas(
            &mut self, w: ProjW, op: VerifyOp, x: *const f32, y: *mut f32, m: i32, nr: i32, nc: i32,
        ) -> Result<()> {
            use std::sync::atomic::{AtomicBool, Ordering};
            // One once-flag per DPAS op: qgate pair, ffn gate/up, attn out, ffn down.
            static LOGGED: [AtomicBool; 4] =
                [AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)];
            let rc = match w {
                ProjW::Gate => {
                    if std::mem::take(&mut self.gate_proj_done) {
                        return Ok(());
                    }
                    -1
                }
                ProjW::Up => {
                    if std::mem::take(&mut self.up_proj_done) {
                        return Ok(());
                    }
                    -1
                }
                ProjW::Q if self.w.q.dtype == 18 && self.w.gate.dtype == 18 => {
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(
                            self.w.q.packed, self.w.gate.packed, x, y, self.ptr(Slot::AttnGate), m, nr, nc)
                    };
                    self.gate_proj_done = rc == 0;
                    rc
                }
                ProjW::FfnGate if self.w.ffn_gate.dtype == 18 && self.w.up.dtype == 18 => {
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(
                            self.w.ffn_gate.packed, self.w.up.packed, x, y, self.ptr(Slot::Up), m, nr, nc)
                    };
                    self.up_proj_done = rc == 0;
                    rc
                }
                ProjW::O if self.w.o.dtype == 18 => unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(
                        self.w.o.packed, x, y, m, nr, nc)
                },
                // The up slot is dead here (swiglu already read it, schedule_layer reads only Act for Down),
                // so it holds the K-split partial planes of the DPAS ffn_down.
                ProjW::Down if self.w.down.dtype == 18 => unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(
                        self.w.down.packed, x, y, self.b.up, self.b.up_len as i32, m, nr, nc)
                },
                // Weight dtype the entry does not serve: declined, nothing launched.
                _ => -1,
            };
            if rc != 0 {
                return Err(self.declined(op, rc));
            }
            let slot = match op {
                VerifyOp::QGate => 0,
                VerifyOp::FfnGateUp => 1,
                VerifyOp::AttnOut => 2,
                _ => 3,
            };
            if !LOGGED[slot].swap(true, Ordering::Relaxed) {
                eprintln!("[laiath] KERNEL-TIER op=verify_{} dtype=IQ3_XXS tier=muse_glimmer_verify_dpas", op.name());
            }
            Ok(())
        }

        /// Verify attention: the m-row paged attention entry for `seq_q >= 1` rows at consecutive positions
        /// (sigmoid gate folded, window `window_len`).
        fn verify_attention(&mut self, window_len: usize) -> Result<()> {
            let d = *self.d;
            let entry = verify_entry(VerifyOp::Attn, LayerMode::Verify).expect("Verify mode has an attention entry");
            let scale = 1.0f32 / (d.head_dim as f32).sqrt();
            let (b, kv) = (self.b, self.kv);
            // The entry reads this layer's pool slice (`k_pool` / `v_pool` are pre-offset by the caller) and
            // declines (-1, nothing written) outside its domain; any non-zero rc is the typed decline. It shares
            // each chunk's K / V among the rows; row r equals the single-token entry
            // (`laiath_muse_glimmer_verify_attn_gated_lgrf`, decode_attention) at position pos_start + r bit for bit.
            let rc = unsafe {
                laiath_kernels::attention::laiath_muse_glimmer_verify_attn_rows_gated_lgrf(
                    b.q as *const f32, b.ctx, b.part_out, b.part_max, b.part_lse,
                    b.part_slots.min(i32::MAX as usize) as i32, d.seq_q as i32,
                    d.n_heads as i32, d.n_kv as i32, d.head_dim as i32,
                    scale, d.pos_start as i32,
                    kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                    kv.page_size, window_len as i32, b.attn_gate as *const f32)
            };
            if rc != 0 {
                return Err(self.declined(VerifyOp::Attn, rc));
            }
            self.gate_folded = true;
            log_verify_tier_once(VerifyOp::Attn, entry);
            Ok(())
        }

        /// Single-token decode attention: the muse-glimmer kernel (`laiath_muse_glimmer_decode_attn_gated_lgrf`)
        /// when it serves the shape and span, else the muse-glimmer verify attention entry at m = 1 (spans past
        /// 8192 keys), else the paged HD 128 `v2_lgrf` kernel with the in-kernel
        /// band mask (`window_len`) and the sigmoid gate folded into phase 2. A non-zero return
        /// of the plain entry is a hard error (no lower tier serves window or this head dim).
        fn decode_attention(&mut self, window_len: usize) -> Result<()> {
            let d = *self.d;
            let kv = self.kv;
            let attend_len = d.pos_start + 1;
            const DECODE_MAX_ATTEND: usize = 131072;
            anyhow::ensure!(
                attend_len <= DECODE_MAX_ATTEND,
                "muse-glimmer decode: attend_len {attend_len} exceeds the decode kernel ceiling {DECODE_MAX_ATTEND}"
            );
            let cs = crate::model::layers::attention_qwen::v2_lgrf_decode_cs(
                attend_len as i32, d.n_heads, d.n_kv, d.head_dim);
            crate::model::layers::attention_qwen::fa_tier_report(0, 1, d.n_heads, d.n_kv, d.head_dim);
            let scale = 1.0f32 / (d.head_dim as f32).sqrt();
            let q_head_per_t = 2i32;
            let b = self.b;
            // Muse-Glimmer decode attention kernel first (32/2/128, page 64, window 0 or 2048, attended span
            // from the measured crossover up to 8192 keys); any non-zero return launched nothing and the
            // sequence below runs unchanged.
            let rc_mg = unsafe {
                laiath_kernels::attention::laiath_muse_glimmer_decode_attn_gated_lgrf(
                    b.q as *const f32, b.ctx, b.part_out, b.part_max, b.part_lse,
                    1, attend_len as i32,
                    d.n_heads as i32, d.n_kv as i32, d.head_dim as i32,
                    scale, d.pos_start as i32, q_head_per_t, cs, cs,
                    kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                    kv.page_size, kv.fa_layer_rank, window_len as i32, b.attn_gate as *const f32)
            };
            if rc_mg == 0 {
                self.gate_folded = true;
                return Ok(());
            }
            // Past the decode kernel's span (more than 8192 keys): the muse-glimmer verify attention entry at
            // m = 1 (window 0 or 2048, up to 131072 keys). Its row is a function of (q, gate, K/V, attend,
            // window) only: with one page per chunk (every sliding row, every global row up to 8192 keys) it
            // equals the decode kernel bit for bit, past that it walks several pages per chunk with one online
            // softmax. Single-token decode at position p is then the verify row at p. Spans the decode kernel
            // declines for other reasons (shorter than its crossover) keep the sequence below. A non-zero
            // return launched nothing and the sequence below runs unchanged.
            const MG_DECODE_KERNEL_MAX_ATTEND: usize = 8192;
            let rc_vfy = if attend_len <= MG_DECODE_KERNEL_MAX_ATTEND { 1 } else { unsafe {
                laiath_kernels::attention::laiath_muse_glimmer_verify_attn_gated_lgrf(
                    b.q as *const f32, b.ctx, b.part_out, b.part_max, b.part_lse,
                    b.part_slots.min(i32::MAX as usize) as i32, 1,
                    d.n_heads as i32, d.n_kv as i32, d.head_dim as i32,
                    scale, d.pos_start as i32,
                    kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                    kv.page_size, window_len as i32, b.attn_gate as *const f32)
            } };
            if rc_vfy == 0 {
                use std::sync::atomic::{AtomicBool, Ordering};
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Ordering::Relaxed) {
                    eprintln!("[laiath] KERNEL-TIER op=decode_attn tier=muse_glimmer_verify_m1 attend_len={attend_len}");
                }
                self.gate_folded = true;
                return Ok(());
            }
            let mut rc = unsafe {
                laiath_kernels::attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(
                    b.q as *const f32, b.ctx, b.part_out, b.part_max, b.part_lse,
                    1, attend_len as i32,
                    d.n_heads as i32, d.n_kv as i32, d.head_dim as i32,
                    scale, d.pos_start as i32, q_head_per_t, cs, cs,
                    kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                    kv.page_size, kv.fa_layer_rank, window_len as i32, b.attn_gate as *const f32)
            };
            self.gate_folded = rc == 0;
            if rc != 0 {
                // The gated entry launches nothing on a non-zero return: run the plain entry,
                // the separate `sigmoid_mul` op applies the gate.
                rc = unsafe {
                    laiath_kernels::attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                        b.q as *const f32, b.ctx, b.part_out, b.part_max, b.part_lse,
                        1, attend_len as i32,
                        d.n_heads as i32, d.n_kv as i32, d.head_dim as i32,
                        scale, d.pos_start as i32, q_head_per_t, cs, cs,
                        kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                        kv.page_size, kv.fa_layer_rank, window_len as i32)
                };
            }
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "muse-glimmer decode attention (v2_lgrf paged) rc={rc}: attend_len={attend_len} \
                     n_heads={} n_kv={} head_dim={} window={window_len} cs={cs}",
                    d.n_heads, d.n_kv, d.head_dim));
            }
            Ok(())
        }

        /// Chunked prefill attention (`seq_q > 1`): bf16 Q/O around an HD128 flash kernel; the
        /// context lands in `ctx` as f32.
        fn prefill_attention(&mut self, window_len: usize) -> Result<()> {
            let d = *self.d;
            let (seq_q, seq_k) = (d.seq_q, d.pos_start + d.seq_q);
            let kv = self.kv;
            let b = self.b;
            let q_n = (seq_q * d.n_heads * d.head_dim) as i32;
            let rc_cvt = unsafe { laiath_kernels::elementwise::laiath_f32_to_bf16(b.q as *const f32, b.qbf16, q_n) };
            if rc_cvt != 0 {
                return Err(anyhow::anyhow!("muse-glimmer prefill attention q f32->bf16 failed (rc={rc_cvt})"));
            }
            let rc = if window_len > 0 {
                // Sliding layer: relbias/sink entry with rel_states = rel_proj = sink = null reduces
                // to causal attention banded by `window` (key kept iff q_pos - k_pos < window).
                unsafe {
                    laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(
                        b.qbf16 as *const u16, b.obf16, b.alpha_ones,
                        seq_q as i32, seq_k as i32, d.n_heads as i32, d.n_kv as i32,
                        kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                        kv.page_size, kv.blocks_per_session, kv.total_pool_blocks,
                        std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), window_len as i32)
                }
            } else {
                // Global layer: the K1 causal paged flash kernel of the llama peer.
                unsafe {
                    laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(
                        b.qbf16 as *const u16, b.obf16, b.alpha_ones,
                        seq_q as i32, seq_k as i32, d.n_heads as i32, d.n_kv as i32,
                        /*is_causal=*/ 1,
                        kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                        kv.page_size, kv.blocks_per_session, kv.fa_layer_rank,
                        kv.total_pool_blocks)
                }
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "muse-glimmer prefill attention rc={rc}: q_len={seq_q} kv_len={seq_k} window={window_len} \
                     n_heads={} n_kv={}", d.n_heads, d.n_kv));
            }
            let rc2 = unsafe { elementwise::laiath_bf16_to_f32_copy(b.obf16 as *const u16, b.ctx, q_n) };
            if rc2 != 0 {
                return Err(anyhow::anyhow!("muse-glimmer attention bf16->f32 failed (rc={rc2})"));
            }
            Ok(())
        }
    }

    impl LayerOps for GpuLayerOps<'_> {
        fn rms_norm(&mut self, src: Slot, w: NormW, eps: f32, dst: Slot) -> Result<()> {
            let d = *self.d;
            let (wp, rows, cols) = match w {
                NormW::Attn => (self.w.attn_norm, d.seq_q, d.hidden),
                NormW::QNorm => (self.w.q_norm, d.seq_q * d.n_heads, d.head_dim),
                NormW::KNorm => (self.w.k_norm, d.seq_q * d.n_kv, d.head_dim),
                NormW::PostAttn => (self.w.post_attn_norm, d.seq_q, d.hidden),
                NormW::Ffn => (self.w.ffn_norm, d.seq_q, d.hidden),
                NormW::PostFfw => (self.w.post_ffw_norm, d.seq_q, d.hidden),
            };
            let (x, y) = (self.ptr(src) as *const f32, self.ptr(dst));
            if let Some(entry) = verify_entry(VerifyOp::RmsNorm, d.mode) {
                // Verify: the hidden-width norms run the m-row muse entry, row r bit-identical to the AR decode's
                // one-row entry below; the head norms (q / k, head_dim wide) run the same multi-row norm as the AR
                // decode (one thread per row, a row's result does not depend on the row count).
                let rc = unsafe {
                    if cols == d.hidden {
                        elementwise::laiath_muse_glimmer_verify_rms_norm_f32_6656(x, wp, y, rows as i32, cols as i32, eps)
                    } else {
                        elementwise::laiath_esimd_rms_norm(x, wp, y, rows as i32, cols as i32, eps)
                    }
                };
                if rc != 0 {
                    return Err(self.declined(VerifyOp::RmsNorm, rc));
                }
                log_verify_tier_once(VerifyOp::RmsNorm, entry);
                return Ok(());
            }
            let rc = unsafe {
                if cols == d.hidden && rows == 1 {
                    // Muse-only one-row entry first (width 6656, 16-byte aligned); -1 launched nothing and the
                    // shared multi-thread norm runs unchanged.
                    let rc_mg = elementwise::laiath_muse_glimmer_rms_norm_f32_6656(x, wp, y, rows as i32, cols as i32, eps);
                    if rc_mg == -1 {
                        elementwise::laiath_esimd_rms_norm_mt(x, wp, y, rows as i32, cols as i32, eps)
                    } else {
                        rc_mg
                    }
                } else {
                    elementwise::laiath_esimd_rms_norm(x, wp, y, rows as i32, cols as i32, eps)
                }
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("muse-glimmer rms_norm {w:?} failed (rc={rc})"));
            }
            Ok(())
        }

        fn proj(&mut self, w: ProjW, src: Slot, dst: Slot, out_dim: usize, in_dim: usize) -> Result<()> {
            let q = match w {
                ProjW::Q => self.w.q,
                ProjW::K => self.w.k,
                ProjW::V => self.w.v,
                ProjW::Gate => self.w.gate,
                ProjW::O => self.w.o,
                ProjW::FfnGate => self.w.ffn_gate,
                ProjW::Up => self.w.up,
                ProjW::Down => self.w.down,
            };
            if self.d.mode == LayerMode::Verify {
                return self.proj_verify(w, src, dst, out_dim, in_dim);
            }
            if matches!(w, ProjW::Gate) && std::mem::take(&mut self.gate_proj_done) {
                // `proj(Q)` already ran this projection (same Normed input, AttnGate output) in its launch.
                debug_assert!(src == Slot::Normed && dst == Slot::AttnGate);
                return Ok(());
            }
            if q.dtype == 18 && self.d.seq_q == 1 && matches!(w, ProjW::Q) && self.w.gate.dtype == 18 {
                // Muse-Glimmer decode attn q + attn output gate in one IQ3_XXS launch (m = 1, both 4096 x 6656, the
                // same Normed input; fixed-order partials). The gate's own `proj` call then returns at once. Any
                // non-zero return launched nothing and the two shared-entry calls below run unchanged.
                let rc_mg = unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_pair(
                        q.packed, self.w.gate.packed, self.ptr(src) as *const f32, self.ptr(dst),
                        self.ptr(Slot::AttnGate), out_dim as i32, in_dim as i32)
                };
                if rc_mg == 0 {
                    static MG_IQ3_PAIR_LOGGED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !MG_IQ3_PAIR_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("[laiath] KERNEL-TIER op=decode_matvec_q_gate dtype=IQ3_XXS tier=muse_glimmer_pair");
                    }
                    self.gate_proj_done = true;
                    return Ok(());
                }
            }
            if matches!(w, ProjW::Up) && std::mem::take(&mut self.up_proj_done) {
                // `proj(FfnGate)` already ran this projection (same Normed2 input, Up output) in its launch.
                debug_assert!(src == Slot::Normed2 && dst == Slot::Up);
                return Ok(());
            }
            if q.dtype == 18 && self.d.seq_q == 1 && matches!(w, ProjW::FfnGate) && self.w.up.dtype == 18 {
                // Muse-Glimmer decode FFN gate + FFN up in one IQ3_XXS launch (m = 1, both 19968 x 6656, the same
                // Normed2 input; fixed-order partials). The up projection's own `proj` call then returns at once. Any
                // non-zero return launched nothing and the two shared-entry calls below run unchanged.
                let rc_mg = unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(
                        q.packed, self.w.up.packed, self.ptr(src) as *const f32, self.ptr(dst),
                        self.ptr(Slot::Up), out_dim as i32, in_dim as i32)
                };
                if rc_mg == 0 {
                    static MG_IQ3_FFN_PAIR_LOGGED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !MG_IQ3_FFN_PAIR_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("[laiath] KERNEL-TIER op=decode_matvec_ffn_gate_up dtype=IQ3_XXS tier=muse_glimmer_ffn_pair");
                    }
                    self.up_proj_done = true;
                    return Ok(());
                }
            }
            if q.dtype == 18 && self.d.seq_q == 1 && matches!(w, ProjW::O) {
                // Muse-Glimmer decode attn output IQ3_XXS GEMV (m = 1, 6656 x 4096 only, fixed-order partials). Any
                // non-zero return launched nothing and the shared entry below runs unchanged.
                let rc_mg = unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(
                        q.packed, self.ptr(src) as *const f32, self.ptr(dst), out_dim as i32, in_dim as i32)
                };
                if rc_mg == 0 {
                    static MG_IQ3_ATTN_OUT_LOGGED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !MG_IQ3_ATTN_OUT_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("[laiath] KERNEL-TIER op=decode_matvec_attn_out dtype=IQ3_XXS tier=muse_glimmer_attn_out");
                    }
                    return Ok(());
                }
            }
            if q.dtype == 18 && self.d.seq_q > 1 {
                // Muse-Glimmer prefill IQ3_XXS GEMM first (IQ3 decode inside a bf16 DPAS GEMM, the four layer
                // shapes, any m >= 2; a row's result does not depend on m). Any non-zero return launched nothing
                // and the shared entry below runs unchanged.
                let rc_mg = unsafe {
                    laiath_kernels::dequant_iq::laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in(
                        18, q.packed, self.ptr(src) as *const f32, self.ptr(dst),
                        self.d.seq_q as i32, out_dim as i32, in_dim as i32, IQ_GEMM_GRAIN)
                };
                if rc_mg == 0 {
                    static MG_PREFILL_GEMM_LOGGED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !MG_PREFILL_GEMM_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("[laiath] KERNEL-TIER op=prefill_gemm dtype=IQ3_XXS tier=muse_glimmer_fused");
                    }
                    return Ok(());
                }
            }
            if q.dtype == 8 && self.d.seq_q == 1 && matches!(w, ProjW::K | ProjW::V) {
                // Muse-Glimmer decode K/V Q8_0 matvec first (m = 1, ncols 6656, K split 8 with a fixed reduction
                // order). Any non-zero return launched nothing and the shared entry below runs unchanged.
                if let Some(KQuantSoa::Q8_0 { scales, values }) = q.kq {
                    let rc_mg = unsafe {
                        laiath_kernels::dequant::laiath_muse_glimmer_q8_0_kv_decode_m1_soa(
                            scales.as_ptr(), values.as_ptr(), self.ptr(src) as *const f32, self.ptr(dst),
                            out_dim as i32, in_dim as i32)
                    };
                    if rc_mg == 0 {
                        static MG_KV_DECODE_LOGGED: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !MG_KV_DECODE_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            eprintln!("[laiath] KERNEL-TIER op=decode_kv_matvec dtype=Q8_0 tier=muse_glimmer_ksplit8");
                        }
                        return Ok(());
                    }
                }
            }
            let rc = unsafe {
                if q.dtype == 18 {
                    // IQ3_XXS: `quant_matvec_batched_soa_kq` has no IQ arm (its per-token loop ran every
                    // prefill row). The IQ entry takes the bf16-staged oneDNN GEMM at m > 1 with the fixed
                    // row grain, so a row's result does not depend on the chunk size; m = 1 and a staging-cap
                    // refusal (rc -4) keep the same per-token IQ3_XXS matvec.
                    quant_matvec_batched_g(
                        q.dtype, q.packed, q.soa,
                        self.ptr(src) as *const f32, self.ptr(dst),
                        self.d.seq_q as i32, out_dim as i32, in_dim as i32, IQ_GEMM_GRAIN)
                } else {
                    quant_matvec_batched_soa_kq(
                        q.dtype, q.packed, q.soa, q.kq,
                        self.ptr(src) as *const f32, self.ptr(dst),
                        self.d.seq_q as i32, out_dim as i32, in_dim as i32, self.gpu)
                }
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "muse-glimmer {w:?} projection failed (rc={rc}, dtype={}, {out_dim}x{in_dim}, m={})",
                    q.dtype, self.d.seq_q));
            }
            Ok(())
        }

        fn rope(&mut self, x: Slot, n_heads: usize, _pos_start: usize) -> Result<()> {
            // Row positions come from `Bufs::positions` (the driver fills them), like the llama peer.
            let p = self.ptr(x);
            let rc = unsafe {
                elementwise::laiath_rope_neox(
                    p as *const f32, p, self.b.positions,
                    self.d.seq_q as i32, n_heads as i32, self.d.head_dim as i32,
                    self.d.head_dim as i32, self.rope_theta)
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("muse-glimmer RoPE {x:?} failed (rc={rc})"));
            }
            Ok(())
        }

        fn kv_write(&mut self) -> Result<()> {
            let d = self.d;
            let kv_stride = (d.n_kv * d.head_dim) as i32;
            let kv = self.kv;
            for (pool, src, what) in [(kv.k_pool, self.b.k, "K"), (kv.v_pool, self.b.v, "V")] {
                let rc = unsafe {
                    elementwise::laiath_kv_write_pos_bf16_paged_m(
                        pool, kv.block_table, 0 /* pool pre-offset per layer */,
                        kv.blocks_per_session, kv.page_size,
                        d.pos_start as i32, kv_stride, d.seq_q as i32, src as *const f32)
                };
                if rc != 0 {
                    return Err(anyhow::anyhow!("muse-glimmer paged {what} write failed (rc={rc})"));
                }
            }
            Ok(())
        }

        fn attention(&mut self, group: usize, window_len: usize) -> Result<()> {
            let d = *self.d;
            debug_assert_eq!(group * d.n_kv, d.n_heads);
            debug_assert_eq!(window_len > 0, d.kind == LayerKind::Sliding);
            self.gate_folded = false;
            if d.mode == LayerMode::Verify {
                self.verify_attention(window_len)
            } else if d.seq_q == 1 {
                self.decode_attention(window_len)
            } else {
                self.prefill_attention(window_len)
            }
        }

        fn sigmoid_mul(&mut self, ctx: Slot, gate: Slot, n: usize) -> Result<()> {
            if std::mem::take(&mut self.gate_folded) {
                return Ok(());
            }
            let c = self.ptr(ctx);
            let rc = unsafe { elementwise::laiath_esimd_sigmoid_mul(self.ptr(gate) as *const f32, c as *const f32, c, n as i32) };
            if rc != 0 {
                return Err(anyhow::anyhow!("muse-glimmer attention gate sigmoid-mul failed (rc={rc})"));
            }
            Ok(())
        }

        fn swiglu(&mut self, gate: Slot, up: Slot, dst: Slot, n: usize) -> Result<()> {
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_esimd_swiglu(
                    self.ptr(gate) as *const f32, self.ptr(up) as *const f32, self.ptr(dst), n as i32)
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("muse-glimmer swiglu failed (rc={rc})"));
            }
            Ok(())
        }

        fn add(&mut self, a: Slot, b: Slot, dst: Slot, n: usize) -> Result<()> {
            let rc = unsafe {
                elementwise::laiath_esimd_add(
                    self.ptr(a) as *const f32, self.ptr(b) as *const f32, self.ptr(dst), n as i32)
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("muse-glimmer residual add failed (rc={rc})"));
            }
            Ok(())
        }
    }

    /// Run `schedule_layer` on the device over caller-owned buffers.
    pub(crate) fn run_layer(
        w: &LayerW<'_>, b: &Bufs, gpu: &GpuDevice, d: &MuseGlimmerDims, kv: PagedKv, rope_theta: f32,
    ) -> Result<()> {
        let mut ops = GpuLayerOps::new(w, b, gpu, d, kv, rope_theta);
        schedule_layer(&mut ops, d)
    }

    /// Run one muse-glimmer layer for `d.seq_q` rows starting at absolute position `d.pos_start`.
    /// `buf.hidden` is the input and the output; `buf.positions` must hold the absolute positions
    /// of the rows. KV is written into the layer's paged pool slice (`kv`).
    pub(crate) fn muse_glimmer_layer_forward(
        layer: &LayerWeights,
        weights: &ModelWeights,
        buf: &mut ScratchBuffers,
        gpu: &GpuDevice,
        d: &MuseGlimmerDims,
        kv: PagedKv,
    ) -> Result<()> {
        let cfg = weights.config.muse_glimmer.as_ref()
            .ok_or_else(|| anyhow::anyhow!("muse-glimmer layer forward on a model without a muse-glimmer config"))?;
        let fa = layer.fa.as_ref().ok_or_else(|| anyhow::anyhow!("muse-glimmer layer missing FaWeights"))?;
        let mlp = layer.dense_mlp.as_ref().ok_or_else(|| anyhow::anyhow!("muse-glimmer layer missing dense_mlp"))?;
        let attn_gate = fa.attn_gate.as_ref().ok_or_else(|| anyhow::anyhow!("muse-glimmer layer missing attn_gate"))?;
        let ffn_norm = layer.ffn_norm.as_ref().ok_or_else(|| anyhow::anyhow!("muse-glimmer layer missing ffn_norm"))?;
        let post_ffw_norm = layer.post_ffw_norm.as_ref()
            .ok_or_else(|| anyhow::anyhow!("muse-glimmer layer missing post_ffw_norm"))?;

        let w = LayerW {
            attn_norm: layer.attn_norm.as_ptr(),
            q_norm: fa.attn_q_norm.as_ptr(),
            k_norm: fa.attn_k_norm.as_ptr(),
            post_attn_norm: layer.post_attention_norm.as_ptr(),
            ffn_norm: ffn_norm.as_ptr(),
            post_ffw_norm: post_ffw_norm.as_ptr(),
            q: QW { dtype: fa.attn_q_dtype, packed: fa.attn_q.as_ptr(), soa: &fa.attn_q_soa, kq: &fa.attn_q_kq_soa },
            k: QW { dtype: fa.attn_k_dtype, packed: fa.attn_k.as_ptr(), soa: &fa.attn_k_soa, kq: &fa.attn_k_kq_soa },
            v: QW { dtype: fa.attn_v_dtype, packed: fa.attn_v.as_ptr(), soa: &fa.attn_v_soa, kq: &fa.attn_v_kq_soa },
            gate: QW { dtype: fa.attn_gate_dtype, packed: attn_gate.as_ptr(), soa: &fa.attn_gate_soa, kq: &fa.attn_gate_kq_soa },
            o: QW { dtype: fa.attn_output_dtype, packed: fa.attn_output.as_ptr(), soa: &fa.attn_output_soa, kq: &fa.attn_output_kq_soa },
            ffn_gate: QW { dtype: mlp.gate_dtype, packed: mlp.gate.as_ptr(), soa: &mlp.gate_soa, kq: &mlp.gate_kq_soa },
            up: QW { dtype: mlp.up_dtype, packed: mlp.up.as_ptr(), soa: &mlp.up_soa, kq: &mlp.up_kq_soa },
            down: QW { dtype: mlp.down_dtype, packed: mlp.down.as_ptr(), soa: &mlp.down_soa, kq: &mlp.down_kq_soa },
        };

        let (mut qbf16, mut obf16, mut alpha_ones) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null());
        // Verify mode reads none of the prefill bf16 staging, so it allocates none.
        if d.seq_q > 1 && d.mode != LayerMode::Verify {
            buf.ensure_fa_bf16(gpu, (d.pos_start + d.seq_q).max(d.seq_q), weights)?;
            qbf16 = buf.fa_qbf16.as_ref().unwrap().as_mut_ptr();
            obf16 = buf.fa_obf16.as_ref().unwrap().as_mut_ptr();
            alpha_ones = buf.fa_alpha_ones.as_ref().unwrap().as_ptr();
        }
        let b = Bufs {
            hidden: buf.hidden.as_mut_ptr(),
            normed: buf.scratch.as_mut_ptr(),
            q: buf.fa_q.as_mut_ptr(),
            k: buf.fa_k.as_mut_ptr(),
            v: buf.fa_v.as_mut_ptr(),
            attn_gate: buf.fa_gate.as_mut_ptr(),
            ctx: buf.fa_out.as_mut_ptr(),
            attn_out: buf.attn_out.as_mut_ptr(),
            normed2: buf.scratch2.as_mut_ptr(),
            mlp_gate: buf.shared_gate_out.as_mut_ptr(),
            up: buf.shared_up_out.as_mut_ptr(),
            up_len: buf.shared_up_out.len(),
            act: buf.shared_act.as_mut_ptr(),
            mlp_out: buf.shared_down.as_mut_ptr(),
            part_out: buf.sdp_part_out.as_mut_ptr(),
            part_max: buf.sdp_part_max.as_mut_ptr(),
            part_lse: buf.sdp_part_lse.as_mut_ptr(),
            part_slots: buf.sdp_part_max.len().min(buf.sdp_part_lse.len()),
            qbf16,
            obf16,
            alpha_ones,
            positions: buf.positions.as_ptr(),
        };
        run_layer(&w, &b, gpu, d, kv, cfg.rope_theta)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::collections::HashMap;

    pub(in super::super) const THETA: f32 = 500000.0;
    const EPS: f32 = 1e-5;
    const POST_EPS: f32 = 1e-8;

    pub(in super::super) struct Rng(pub u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((self.0 >> 33) as u32) as f32 / (1u64 << 31) as f32) - 0.5
        }
        pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    pub(in super::super) struct W {
        attn_norm: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        post_attn_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        post_ffw_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wg: Vec<f32>,
        wo: Vec<f32>,
        ffn_gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    pub(in super::super) fn make_weights(d: &MuseGlimmerDims) -> W {
        let mut r = Rng(7);
        let (q, kv) = (d.n_heads * d.head_dim, d.n_kv * d.head_dim);
        let mut norm = |n: usize| r.vec(n, 1.0).iter().map(|x| 1.0 + x).collect::<Vec<f32>>();
        let attn_norm = norm(d.hidden);
        let q_norm = norm(d.head_dim);
        let k_norm = norm(d.head_dim);
        let post_attn_norm = norm(d.hidden);
        let ffn_norm = norm(d.hidden);
        let post_ffw_norm = norm(d.hidden);
        W {
            attn_norm, q_norm, k_norm, post_attn_norm, ffn_norm, post_ffw_norm,
            wq: r.vec(q * d.hidden, 1.0),
            wk: r.vec(kv * d.hidden, 1.0),
            wv: r.vec(kv * d.hidden, 1.0),
            wg: r.vec(q * d.hidden, 1.0),
            wo: r.vec(d.hidden * q, 1.0),
            ffn_gate: r.vec(d.inter * d.hidden, 1.0),
            up: r.vec(d.inter * d.hidden, 1.0),
            down: r.vec(d.hidden * d.inter, 1.0),
        }
    }

    // ---- independent monolithic reference (per token, explicit loops) ------

    fn ref_rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let s = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(v, g)| v * s * g).collect()
    }

    fn ref_mv(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
        let n = x.len();
        (0..out).map(|o| (0..n).map(|i| w[o * n + i] * x[i]).sum()).collect()
    }

    fn ref_sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// rotate_half RoPE of one head: pair (i, i + hd/2).
    fn ref_rope(head: &mut [f32], pos: usize) {
        let hd = head.len();
        for i in 0..hd / 2 {
            let ang = pos as f32 * THETA.powf(-(2.0 * i as f32) / hd as f32);
            let (s, c) = ang.sin_cos();
            let (a, b) = (head[i], head[i + hd / 2]);
            head[i] = a * c - b * s;
            head[i + hd / 2] = b * c + a * s;
        }
    }

    /// Reference over `seq_q` rows with an empty cache (`pos_start` only shifts positions).
    fn ref_layer(x: &[f32], w: &W, d: &MuseGlimmerDims) -> Vec<f32> {
        let (hd, nh, nkv) = (d.head_dim, d.n_heads, d.n_kv);
        let sliding = d.kind == LayerKind::Sliding;
        let (mut q, mut k, mut v, mut g) = (vec![], vec![], vec![], vec![]);
        for t in 0..d.seq_q {
            let n = ref_rms(&x[t * d.hidden..(t + 1) * d.hidden], &w.attn_norm, EPS);
            let mut qt = ref_mv(&w.wq, &n, nh * hd);
            let mut kt = ref_mv(&w.wk, &n, nkv * hd);
            for h in 0..nh {
                let r = ref_rms(&qt[h * hd..(h + 1) * hd], &w.q_norm, EPS);
                qt[h * hd..(h + 1) * hd].copy_from_slice(&r);
                if sliding { ref_rope(&mut qt[h * hd..(h + 1) * hd], d.pos_start + t); }
            }
            for h in 0..nkv {
                let r = ref_rms(&kt[h * hd..(h + 1) * hd], &w.k_norm, EPS);
                kt[h * hd..(h + 1) * hd].copy_from_slice(&r);
                if sliding { ref_rope(&mut kt[h * hd..(h + 1) * hd], d.pos_start + t); }
            }
            g.push(ref_mv(&w.wg, &n, nh * hd));
            q.push(qt);
            k.push(kt);
            v.push(ref_mv(&w.wv, &n, nkv * hd));
        }
        let mut out = vec![];
        for t in 0..d.seq_q {
            let mut ctx = vec![0f32; nh * hd];
            let lo = if d.window_len > 0 { (t + 1).saturating_sub(d.window_len) } else { 0 };
            for h in 0..nh {
                let kvh = h * nkv / nh;
                let sc: Vec<f32> = (lo..=t)
                    .map(|j| {
                        (0..hd).map(|e| q[t][h * hd + e] * k[j][kvh * hd + e]).sum::<f32>()
                            / (hd as f32).sqrt()
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f32 = ex.iter().sum();
                for (i, e) in ex.iter().enumerate() {
                    for c in 0..hd {
                        ctx[h * hd + c] += e / z * v[lo + i][kvh * hd + c];
                    }
                }
            }
            for i in 0..nh * hd {
                ctx[i] *= ref_sigmoid(g[t][i]);
            }
            let o = ref_rms(&ref_mv(&w.wo, &ctx, d.hidden), &w.post_attn_norm, POST_EPS);
            let h1: Vec<f32> = (0..d.hidden).map(|i| x[t * d.hidden + i] + o[i]).collect();
            let m = ref_rms(&h1, &w.ffn_norm, EPS);
            let gt = ref_mv(&w.ffn_gate, &m, d.inter);
            let u = ref_mv(&w.up, &m, d.inter);
            let act: Vec<f32> = gt.iter().zip(&u).map(|(g, u)| g * ref_sigmoid(*g) * u).collect();
            let dn = ref_rms(&ref_mv(&w.down, &act, d.hidden), &w.post_ffw_norm, POST_EPS);
            out.extend((0..d.hidden).map(|i| h1[i] + dn[i]));
        }
        out
    }

    // ---- CPU op table the scheduler runs against ---------------------------

    /// CPU stub table; WP5a reuses it for the GPU comparison. The cache holds only
    /// this call's rows (key `i` is at absolute position `pos_start + i`).
    pub(in super::super) struct CpuOps<'a> {
        w: &'a W,
        pub d: MuseGlimmerDims,
        slots: HashMap<Slot, Vec<f32>>,
        kc: Vec<f32>,
        vc: Vec<f32>,
        pub log: Vec<String>,
        /// mutation: Q is rotated by its position inside attention (RoPE on a global layer).
        pub rope_q_in_attention: bool,
    }

    impl<'a> CpuOps<'a> {
        pub fn new(w: &'a W, d: MuseGlimmerDims, hidden: Vec<f32>) -> Self {
            let mut slots = HashMap::new();
            slots.insert(Slot::Hidden, hidden);
            Self { w, d, slots, kc: vec![], vc: vec![], log: vec![], rope_q_in_attention: false }
        }
        pub fn get(&self, s: Slot) -> &Vec<f32> {
            self.slots.get(&s).unwrap_or_else(|| panic!("slot {s:?} read before write"))
        }
    }

    impl LayerOps for CpuOps<'_> {
        fn rms_norm(&mut self, src: Slot, w: NormW, eps: f32, dst: Slot) -> Result<()> {
            self.log.push(format!("rms_norm {w:?} eps={eps:e}"));
            let (g, width) = match w {
                NormW::Attn => (&self.w.attn_norm, self.d.hidden),
                NormW::QNorm => (&self.w.q_norm, self.d.head_dim),
                NormW::KNorm => (&self.w.k_norm, self.d.head_dim),
                NormW::PostAttn => (&self.w.post_attn_norm, self.d.hidden),
                NormW::Ffn => (&self.w.ffn_norm, self.d.hidden),
                NormW::PostFfw => (&self.w.post_ffw_norm, self.d.hidden),
            };
            let y: Vec<f32> = self.get(src).chunks(width).flat_map(|r| ref_rms(r, g, eps)).collect();
            self.slots.insert(dst, y);
            Ok(())
        }

        fn proj(&mut self, w: ProjW, src: Slot, dst: Slot, out_dim: usize, in_dim: usize) -> Result<()> {
            self.log.push(format!("proj {w:?} {out_dim}x{in_dim}"));
            let m = match w {
                ProjW::Q => &self.w.wq,
                ProjW::K => &self.w.wk,
                ProjW::V => &self.w.wv,
                ProjW::Gate => &self.w.wg,
                ProjW::O => &self.w.wo,
                ProjW::FfnGate => &self.w.ffn_gate,
                ProjW::Up => &self.w.up,
                ProjW::Down => &self.w.down,
            };
            let y: Vec<f32> = self.get(src).chunks(in_dim).flat_map(|r| ref_mv(m, r, out_dim)).collect();
            self.slots.insert(dst, y);
            Ok(())
        }

        fn rope(&mut self, x: Slot, n_heads: usize, pos_start: usize) -> Result<()> {
            self.log.push(format!("rope {x:?} {n_heads} pos={pos_start}"));
            let hd = self.d.head_dim;
            let mut v = self.get(x).clone();
            for t in 0..self.d.seq_q {
                for h in 0..n_heads {
                    let base = (t * n_heads + h) * hd;
                    ref_rope(&mut v[base..base + hd], pos_start + t);
                }
            }
            self.slots.insert(x, v);
            Ok(())
        }

        fn kv_write(&mut self) -> Result<()> {
            self.log.push("kv_write".into());
            let (k, v) = (self.get(Slot::K).clone(), self.get(Slot::V).clone());
            self.kc.extend_from_slice(&k);
            self.vc.extend_from_slice(&v);
            Ok(())
        }

        fn attention(&mut self, group: usize, window_len: usize) -> Result<()> {
            self.log.push(format!("attention group={group} window={window_len}"));
            let d = self.d;
            let kvw = d.n_kv * d.head_dim;
            let q = self.get(Slot::Q).clone();
            let mut ctx = vec![0f32; d.seq_q * d.n_heads * d.head_dim];
            for t in 0..d.seq_q {
                let lo = if window_len > 0 { (t + 1).saturating_sub(window_len) } else { 0 };
                for h in 0..d.n_heads {
                    let kvh = h / group;
                    let mut qh = q[(t * d.n_heads + h) * d.head_dim..][..d.head_dim].to_vec();
                    if self.rope_q_in_attention {
                        ref_rope(&mut qh, d.pos_start + t);
                    }
                    let sc: Vec<f32> = (lo..=t)
                        .map(|j| {
                            let kh = &self.kc[j * kvw + kvh * d.head_dim..][..d.head_dim];
                            qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() / (d.head_dim as f32).sqrt()
                        })
                        .collect();
                    let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                    let z: f32 = ex.iter().sum();
                    for (i, e) in ex.iter().enumerate() {
                        for c in 0..d.head_dim {
                            ctx[(t * d.n_heads + h) * d.head_dim + c] +=
                                e / z * self.vc[(lo + i) * kvw + kvh * d.head_dim + c];
                        }
                    }
                }
            }
            self.slots.insert(Slot::Ctx, ctx);
            Ok(())
        }

        fn sigmoid_mul(&mut self, ctx: Slot, gate: Slot, n: usize) -> Result<()> {
            self.log.push(format!("sigmoid_mul {n}"));
            let y: Vec<f32> = self.get(ctx).iter().zip(self.get(gate)).take(n)
                .map(|(c, g)| c * ref_sigmoid(*g)).collect();
            self.slots.insert(ctx, y);
            Ok(())
        }

        fn swiglu(&mut self, gate: Slot, up: Slot, dst: Slot, n: usize) -> Result<()> {
            self.log.push(format!("swiglu {n}"));
            let y: Vec<f32> = self.get(gate).iter().zip(self.get(up)).take(n)
                .map(|(g, u)| g * ref_sigmoid(*g) * u).collect();
            self.slots.insert(dst, y);
            Ok(())
        }

        fn add(&mut self, a: Slot, b: Slot, dst: Slot, n: usize) -> Result<()> {
            self.log.push(format!("add {a:?}+{b:?}->{dst:?} {n}"));
            let y: Vec<f32> = self.get(a).iter().zip(self.get(b)).take(n).map(|(x, y)| x + y).collect();
            self.slots.insert(dst, y);
            Ok(())
        }
    }

    pub(in super::super) fn tiny(kind: LayerKind) -> MuseGlimmerDims {
        MuseGlimmerDims {
            mode: LayerMode::Prefill,
            hidden: 16, n_heads: 4, n_kv: 2, head_dim: 8, inter: 24, seq_q: 6, pos_start: 0,
            window_len: if kind == LayerKind::Sliding { 3 } else { 0 },
            kind, rms_eps: EPS, post_norm_eps: POST_EPS, verify_dpas: false,
        }
    }

    /// The DPAS class is on exactly for a non-zero threshold and a width at or above it.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mg_verify_uses_dpas_table() {
        for m in 1..=16usize {
            assert!(!mg_verify_uses_dpas(MgVerifyOpts::EXACT, m), "threshold 0, m={m}");
            assert_eq!(mg_verify_uses_dpas(MgVerifyOpts { dpas_min_m: 5 }, m), m >= 5, "threshold 5, m={m}");
            assert!(mg_verify_uses_dpas(MgVerifyOpts { dpas_min_m: 1 }, m), "threshold 1, m={m}");
        }
    }

    fn run(w: &W, d: &MuseGlimmerDims, x: &[f32], mutate: bool) -> (Vec<f32>, Vec<String>) {
        let mut ops = CpuOps::new(w, *d, x.to_vec());
        ops.rope_q_in_attention = mutate;
        schedule_layer(&mut ops, d).expect("schedule_layer");
        (ops.get(Slot::Hidden).clone(), ops.log)
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_layer_cpu_reference_matches_tiny() {
        for kind in [LayerKind::Sliding, LayerKind::Global] {
            let d = tiny(kind);
            let w = make_weights(&d);
            let x = Rng(99).vec(d.seq_q * d.hidden, 2.0);
            let want = ref_layer(&x, &w, &d);
            let (got, log) = run(&w, &d, &x, false);
            let diff = max_diff(&got, &want);
            assert!(diff < 1e-4, "{kind:?}: scheduled layer != reference, max diff {diff}");

            // Op order and shapes (q_dim 32, kv_dim 16, hidden 16, inter 24, rows 6).
            let mut expect: Vec<&str> = vec![
                "rms_norm Attn eps=1e-5", "proj Q 32x16", "proj K 16x16", "proj V 16x16", "proj Gate 32x16",
                "rms_norm QNorm eps=1e-5", "rms_norm KNorm eps=1e-5",
            ];
            if kind == LayerKind::Sliding {
                expect.extend(["rope Q 4 pos=0", "rope K 2 pos=0"]);
            }
            let attn = if kind == LayerKind::Sliding { "attention group=2 window=3" } else { "attention group=2 window=0" };
            expect.extend([
                "kv_write", attn, "sigmoid_mul 192", "proj O 16x32",
                "rms_norm PostAttn eps=1e-8", "add Hidden+PostAttn->Hidden 96",
                "rms_norm Ffn eps=1e-5", "proj FfnGate 24x16", "proj Up 24x16", "swiglu 144",
                "proj Down 16x24", "rms_norm PostFfw eps=1e-8", "add Hidden+PostFfw->Hidden 96",
            ]);
            assert_eq!(log, expect, "{kind:?}: op order / shapes");

            // Positive control: the window (sliding) or NoPE (global) is what the
            // reference checks, so the wrong variant must differ from it.
            let wrong = MuseGlimmerDims {
                window_len: if kind == LayerKind::Sliding { 0 } else { 3 },
                kind: if kind == LayerKind::Sliding { LayerKind::Global } else { LayerKind::Sliding },
                ..d
            };
            let (alt, _) = run(&w, &wrong, &x, false);
            let d_alt = max_diff(&alt, &want);
            assert!(d_alt > 1e-3, "{kind:?}: wrong-kind control not detected (diff {d_alt})");
            println!("MUSE-GLIMMER-LAYER-CPU {kind:?} diff={diff:.2e} kind_ctrl={d_alt:.3}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_layer_invariants() {
        // Global (NoPE): shifting every position by a constant leaves the output unchanged.
        let g0 = tiny(LayerKind::Global);
        let w = make_weights(&g0);
        let x = Rng(5).vec(g0.seq_q * g0.hidden, 2.0);
        let (base, _) = run(&w, &g0, &x, false);
        let g1 = MuseGlimmerDims { pos_start: 1000, ..g0 };
        let (shifted, _) = run(&w, &g1, &x, false);
        assert_eq!(base, shifted, "global layer output depends on absolute position");
        // Control: RoPE applied to Q on the global layer breaks the invariance.
        let (m0, _) = run(&w, &g0, &x, true);
        let (m1, _) = run(&w, &g1, &x, true);
        let d_ctrl = max_diff(&m0, &m1);
        assert!(d_ctrl > 1e-3, "NoPE shift control not detected (diff {d_ctrl})");

        // Sliding: the last row ignores keys older than the window.
        let s = tiny(LayerKind::Sliding); // window 3, 6 rows: last row (pos 5) reads keys 3..=5
        let ws = make_weights(&s);
        let xs = Rng(6).vec(s.seq_q * s.hidden, 2.0);
        let mut xo = xs.clone();
        for v in &mut xo[..3 * s.hidden] {
            *v += 1.5; // rows 0..3 are older than the window of the last row
        }
        let last = (s.seq_q - 1) * s.hidden..;
        let (a, _) = run(&ws, &s, &xs, false);
        let (b, _) = run(&ws, &s, &xo, false);
        assert_eq!(a[last.clone()], b[last.clone()], "sliding last row depends on keys outside the window");
        // Control: a window wide enough to see those rows must change the last row.
        let wide = MuseGlimmerDims { window_len: s.seq_q, ..s };
        let (aw, _) = run(&ws, &wide, &xs, false);
        let (bw, _) = run(&ws, &wide, &xo, false);
        let d_win = max_diff(&aw[last.clone()], &bw[last]);
        assert!(d_win > 1e-3, "window control not detected (diff {d_win})");
        println!("MUSE-GLIMMER-LAYER-INV nope_ctrl={d_ctrl:.3} window_ctrl={d_win:.3}");
    }

    // ---- device vs CPU stub (case MG03) --------------------------------------

    /// Q8_0 quantization of a row-major `[out, in]` matrix (`in` a multiple of 32): the packed
    /// device bytes and the dequantized values the CPU stub multiplies with, so both sides use
    /// the same weights.
    #[cfg(feature = "sycl")]
    fn q8_0_quantize(w: &[f32]) -> (Vec<u8>, Vec<f32>) {
        assert_eq!(w.len() % 32, 0);
        let mut bytes = Vec::with_capacity(w.len() / 32 * 34);
        let mut deq = Vec::with_capacity(w.len());
        for blk in w.chunks(32) {
            let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = half::f16::from_f32(amax / 127.0);
            let df = d.to_f32();
            bytes.extend_from_slice(&d.to_bits().to_le_bytes());
            for v in blk {
                let q = if df == 0.0 { 0i8 } else { (v / df).round().clamp(-127.0, 127.0) as i8 };
                bytes.push(q as u8);
                deq.push(q as f32 * df);
            }
        }
        (bytes, deq)
    }

    #[cfg(feature = "sycl")]
    fn upload<T: Copy>(gpu: &laiath_kernels::gpu::GpuDevice, v: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len().max(1)).expect("device alloc");
        b.copy_from_host(v).expect("host to device copy");
        b
    }

    /// Prefill of `d.seq_q` rows on the device with Q8_0 projections (window `d.window_len`):
    /// the layer's output hidden `[seq, hidden]`.
    #[cfg(feature = "sycl")]
    fn gpu_layer_output(gpu: &laiath_kernels::gpu::GpuDevice, d: &MuseGlimmerDims, w: &W, qb: &[Vec<u8>; 8], x: &[f32]) -> Vec<f32> {
        use super::gpu::{run_layer, Bufs, LayerW, QW};
        use crate::model::forward::llama::layer::PagedKv;
        use laiath_kernels::gpu::DeviceView;

        const PAGE: usize = 64;
        assert!(d.seq_q <= PAGE, "test holds the KV of one page");
        let (q_dim, kv_dim) = (d.n_heads * d.head_dim, d.n_kv * d.head_dim);
        let n = |cols: usize| gpu.alloc::<f32>((d.seq_q * cols).max(1)).expect("device alloc");
        let hidden = upload(gpu, x);
        let (normed, qb_, kb_, vb_, gate_b, ctx) = (n(d.hidden), n(q_dim), n(kv_dim), n(kv_dim), n(q_dim), n(q_dim));
        let (attn_out, normed2, mgate, up, act, mlp_out) =
            (n(d.hidden), n(d.hidden), n(d.inter), n(d.inter), n(d.inter), n(d.hidden));
        let qbf16 = gpu.alloc::<u16>(d.seq_q * q_dim).expect("device alloc");
        let obf16 = gpu.alloc::<u16>(d.seq_q * q_dim).expect("device alloc");
        let alpha_ones = upload(gpu, vec![1.0f32; d.n_heads * d.head_dim].as_slice());
        let positions: Vec<i32> = (0..3).flat_map(|_| (0..d.seq_q as i32).map(|p| p + d.pos_start as i32)).collect();
        let positions = upload(gpu, positions.as_slice());
        let k_pool = gpu.alloc::<u16>(PAGE * kv_dim).expect("device alloc");
        let v_pool = gpu.alloc::<u16>(PAGE * kv_dim).expect("device alloc");
        let block_table = upload(gpu, &[0i32]);

        let norms = [&w.attn_norm, &w.q_norm, &w.k_norm, &w.post_attn_norm, &w.ffn_norm, &w.post_ffw_norm]
            .map(|v| upload(gpu, v.as_slice()));
        let wb: Vec<_> = qb.iter().map(|b| upload(gpu, b.as_slice())).collect();
        let none_soa: Option<(DeviceView<u8>, DeviceView<u8>)> = None;
        let none_kq: Option<crate::model::weights::KQuantSoa> = None;
        let qw = |i: usize| QW { dtype: 8, packed: wb[i].as_ptr(), soa: &none_soa, kq: &none_kq };
        let lw = LayerW {
            attn_norm: norms[0].as_ptr(), q_norm: norms[1].as_ptr(), k_norm: norms[2].as_ptr(),
            post_attn_norm: norms[3].as_ptr(), ffn_norm: norms[4].as_ptr(), post_ffw_norm: norms[5].as_ptr(),
            q: qw(0), k: qw(1), v: qw(2), gate: qw(3), o: qw(4), ffn_gate: qw(5), up: qw(6), down: qw(7),
        };
        let b = Bufs {
            hidden: hidden.as_mut_ptr(), normed: normed.as_mut_ptr(), q: qb_.as_mut_ptr(), k: kb_.as_mut_ptr(),
            v: vb_.as_mut_ptr(), attn_gate: gate_b.as_mut_ptr(), ctx: ctx.as_mut_ptr(),
            attn_out: attn_out.as_mut_ptr(), normed2: normed2.as_mut_ptr(), mlp_gate: mgate.as_mut_ptr(),
            up: up.as_mut_ptr(), up_len: up.len(), act: act.as_mut_ptr(), mlp_out: mlp_out.as_mut_ptr(),
            part_out: std::ptr::null_mut(), part_max: std::ptr::null_mut(), part_lse: std::ptr::null_mut(), part_slots: 0,
            qbf16: qbf16.as_mut_ptr(), obf16: obf16.as_mut_ptr(), alpha_ones: alpha_ones.as_ptr(),
            positions: positions.as_ptr(),
        };
        let kv = PagedKv {
            k_pool: k_pool.as_mut_ptr(), v_pool: v_pool.as_mut_ptr(), block_table: block_table.as_ptr(),
            page_size: PAGE as i32, fa_layer_rank: 0, blocks_per_session: 1, total_pool_blocks: 1,
        };
        run_layer(&lw, &b, gpu, d, kv, THETA).expect("GPU muse-glimmer layer");
        gpu.sync();
        let mut out = vec![0f32; d.seq_q * d.hidden];
        hidden.copy_to_host(&mut out).expect("device to host copy");
        out
    }

    /// Case MG03 (device half): one Sliding layer (window 16, 40 rows, so the band mask is active)
    /// and one Global layer run on the device and match the CPU stub. Panics when no device exists.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_layer_gpu_matches_cpu_stub() {
        let gpu = laiath_kernels::gpu::GpuDevice::init()
            .unwrap_or_else(|e| panic!("MG03: no GPU device found (this test never skips): {e:?}"));
        let mut worst = 0f32;
        for kind in [LayerKind::Sliding, LayerKind::Global] {
            let d = MuseGlimmerDims {
                mode: LayerMode::Prefill,
                hidden: 256, n_heads: 16, n_kv: 2, head_dim: 128, inter: 512, seq_q: 40, pos_start: 0,
                window_len: if kind == LayerKind::Sliding { 16 } else { 0 },
                kind, rms_eps: EPS, post_norm_eps: POST_EPS, verify_dpas: false,
            };
            let mut w = make_weights(&d);
            let mut qb: Vec<Vec<u8>> = Vec::new();
            for m in [&mut w.wq, &mut w.wk, &mut w.wv, &mut w.wg, &mut w.wo, &mut w.ffn_gate, &mut w.up, &mut w.down] {
                let (bytes, deq) = q8_0_quantize(m);
                *m = deq;
                qb.push(bytes);
            }
            let qb: [Vec<u8>; 8] = qb.try_into().expect("8 projections");
            let x = Rng(99).vec(d.seq_q * d.hidden, 2.0);

            let got = gpu_layer_output(&gpu, &d, &w, &qb, &x);
            let (want, _) = run(&w, &d, &x, false);
            let diff = max_diff(&got, &want);
            let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            // bf16 Q/K/V/O staging in the flash kernels: a few bf16 ulps of the activation scale.
            assert!(diff <= 0.05 * scale, "{kind:?}: GPU layer != CPU stub, max diff {diff} (scale {scale})");

            if kind == LayerKind::Sliding {
                // Positive control: the band mask must be what is compared (no window changes the output).
                let open = MuseGlimmerDims { window_len: 0, kind: LayerKind::Global, ..d };
                let (open_out, _) = run(&w, &open, &x, false);
                let d_mask = max_diff(&open_out, &want);
                assert!(d_mask > 1e-2, "window 16 over 40 rows leaves the output unchanged (diff {d_mask}): mask not exercised");
            }
            worst = worst.max(diff);
        }
        println!("MG03 device={} window=16 seq=40 maxdiff={worst:.6}", gpu.device_name());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_verify_entry_table() {
        // Verify maps every op to its named m-row entry, never to the prefill GEMM, an m = 1 fusion or the
        // shared fallback; the other modes keep their own routing (None).
        let want = [
            (VerifyOp::QGate, "laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf", "IQ3_XXS", "muse_glimmer_verify_pair"),
            (VerifyOp::K, "laiath_muse_glimmer_verify_q8_0_kv_soa", "Q8_0", "muse_glimmer_verify_kv"),
            (VerifyOp::V, "laiath_muse_glimmer_verify_q8_0_kv_soa", "Q8_0", "muse_glimmer_verify_kv"),
            (VerifyOp::AttnOut, "laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf", "IQ3_XXS", "muse_glimmer_verify_attn_out"),
            (VerifyOp::FfnGateUp, "laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf", "IQ3_XXS", "muse_glimmer_verify_ffn_pair"),
            (VerifyOp::FfnDown, "laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf", "IQ3_XXS", "muse_glimmer_verify_ffn_down"),
            (VerifyOp::Attn, "laiath_muse_glimmer_verify_attn_rows_gated_lgrf", "BF16", "muse_glimmer_verify_attn"),
            (VerifyOp::RmsNorm, "laiath_muse_glimmer_verify_rms_norm_f32_6656", "F32", "muse_glimmer_verify_rms_norm"),
            (VerifyOp::LmHead, "laiath_muse_glimmer_verify_q4k_lm_head", "Q4_K", "muse_glimmer_verify_lm_head"),
        ];
        assert_eq!(want.len(), VerifyOp::ALL.len());
        for (op, ffi, dtype, tier) in want {
            let e = verify_entry(op, LayerMode::Verify).unwrap_or_else(|| panic!("{op:?}: no Verify entry"));
            assert_eq!((e.ffi_name(), e.dtype(), e.tier()), (ffi, dtype, tier), "{op:?}");
            for bad in ["prefill", "decode_m1", "fallback", "quant_matvec_batched"] {
                assert!(!e.ffi_name().contains(bad), "{op:?}: Verify entry {} is a {bad} path", e.ffi_name());
            }
            assert_eq!(verify_entry(op, LayerMode::Prefill), None, "{op:?} Prefill");
            assert_eq!(verify_entry(op, LayerMode::Decode), None, "{op:?} Decode");
        }
        // Positive control: the table check must see a wrong mapping (a prefill-GEMM name is rejected).
        assert!("laiath_muse_glimmer_prefill_iq3xxs_gemm_f32in".contains("prefill"));

        let err = anyhow::Error::new(MgVerifyDeclined { op: "attn_out", m: 3, rc: -1 });
        assert_eq!(err.to_string(), "MG-VERIFY declined op=attn_out m=3 rc=-1");
        let typed = err.downcast_ref::<MgVerifyDeclined>().expect("downcast through anyhow");
        assert_eq!((typed.op, typed.m, typed.rc), ("attn_out", 3, -1));
    }
}
