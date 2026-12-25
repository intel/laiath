// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-card (EP) MoE glue: copies of the EP-reachable arms of laiath-engine-base `forward/qwen4moe_moe.rs` at
//! c909df022 (the closed fn list of plan 18.18 B), calling the `_ep` kernel entries of
//! `laiath_multicard_kernels::qwen4moe_mc`. The scratch is built only by [`McMoeScratch::alloc_ep`] (ep is always
//! Some), so the non-EP arms are unreachable; the three non-EP calls that need engine-base items kept `pub(crate)`
//! return an error instead (plan 18.18, O4). Every copied item carries the origin file and line.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};
use laiath_engine_base::model::forward::qwen4moe_moe::MOE_M_MAX;
use laiath_engine_base::model::weights::{LayerWeights, ModelWeights, MoeWeights};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe as kd1;
use laiath_multicard_kernels::qwen4moe_mc as mck;

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:31 at c909df022
/// GGML dtype ids: Q4_K, Q5_K (K-quant route), IQ4_XS (E1 route).
const DTYPE_Q4_K: u32 = 12;
const DTYPE_Q5_K: u32 = 13;
const DTYPE_IQ4_XS: u32 = 23;

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:39 at c909df022 (without `down_out` / `sh_up`)
/// Device scratch of the EP MoE routes (and the shared expert), for up to `MOE_M_MAX` rows.
/// Built only by alloc_ep (plan 18.18): ep is always Some, the non-EP arms are unreachable and return an error.
pub struct McMoeScratch {
    logits: DeviceBuffer<f32>,
    pub topk_idx: DeviceBuffer<i32>,
    pub topk_wgt: DeviceBuffer<f32>,
    /// E1 output `[m*k, ffn]`.
    act: DeviceBuffer<f32>,
    sh_gate: DeviceBuffer<f32>,
    sh_act: DeviceBuffer<f32>,
    sh_down: DeviceBuffer<f32>,
    sh_scalar: DeviceBuffer<f32>,
    /// Arrival ticket of `laiath_qwen4moe_moe_q5k_decode` (zeroed once here; the kernel resets it per call).
    q5k_ctr: DeviceBuffer<u32>,
    /// Shared-expert scratch of the IQ4_XS prefill route at the full chunk row count (grown on demand to the
    /// largest `m` seen; never allocated by a decode-only scratch).
    pf_sh: Option<ShexpRows>,
    /// Device scratch shared by `laiath_qwen4moe_moe_iq4_prefill` (IQ4_XS layers, round P1) and
    /// `laiath_qwen4moe_moe_kq_prefill` (Q4_K layers, round P2): the layers run one after another on the in-order
    /// queue, so one buffer of the larger of the two sizes serves both. Sized for the largest `m` seen (grown on
    /// demand like `pf_sh`; never allocated by a decode-only scratch).
    pf_routed: Option<DeviceBuffer<u8>>,
    /// Router width the buffers are sized for (`logits` [MOE_M_MAX * n_experts]).
    n_experts: usize,
    k: usize,
    ffn: usize,
    hidden: usize,
    /// KD3 (multi-card): the EP / TP2 parameters of a rank (router width, local expert range, shared ffn), set by
    /// [`Self::alloc_ep`]. `None` = single card: every router expert local, shared ffn from the config (the
    /// pre-KD3 behaviour).
    ep: Option<mck::MoeEp>,
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:74 at c909df022
/// Shared-expert buffers for `rows` rows: gate/up/act `[rows, ffn]`, down `[rows, hidden]`, gate scalar `[rows]`.
struct ShexpRows {
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    down: DeviceBuffer<f32>,
    scalar: DeviceBuffer<f32>,
    rows: usize,
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:84 at c909df022
/// Raw shared-expert scratch pointers for `m` rows (each buffer holds at least `m` rows).
struct ShexpPtrs {
    gate: *mut f32,
    up: *mut f32,
    act: *mut f32,
    down: *mut f32,
    scalar: *mut f32,
}

impl McMoeScratch {
    // copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:93 at c909df022 (without `down_out` / `sh_up`)
    fn alloc(gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize) -> Result<Self> {
        let rows = MOE_M_MAX * k;
        let q5k_ctr = gpu.alloc::<u32>(16)?;
        q5k_ctr.copy_from_host(&[0u32; 16])?;
        Ok(Self {
            logits: gpu.alloc::<f32>(MOE_M_MAX * n_experts)?,
            topk_idx: gpu.alloc::<i32>(rows)?,
            topk_wgt: gpu.alloc::<f32>(rows)?,
            act: gpu.alloc::<f32>(rows * ffn)?,
            sh_gate: gpu.alloc::<f32>(MOE_M_MAX * ffn)?,
            sh_act: gpu.alloc::<f32>(MOE_M_MAX * ffn)?,
            sh_down: gpu.alloc::<f32>(MOE_M_MAX * hidden)?,
            sh_scalar: gpu.alloc::<f32>(MOE_M_MAX)?,
            q5k_ctr,
            pf_sh: None,
            pf_routed: None,
            n_experts,
            k,
            ffn,
            hidden,
            ep: None,
        })
    }

    // copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:123 at c909df022
    /// Scratch of a multi-card rank (KD3): sized for the router width `ep.n_router` (RT-30: every router-logit
    /// buffer and guard uses the router width, not the rank's local expert count), with the rank's EP range and
    /// shared ffn that the fused decode arms pass to the `_ep` kernels. The m = 1 fused decode arms (KD3a) and the
    /// prefill / m > 1 decode route `moe_ep_rows` (KD3b) take an EP scratch; the MTP verify refuses it (S2).
    pub fn alloc_ep(gpu: &GpuDevice, ep: mck::MoeEp, k: usize, ffn: usize, hidden: usize) -> Result<Self> {
        let mut s = Self::alloc(gpu, ep.n_router, k, ffn, hidden)?;
        s.ep = Some(ep);
        Ok(s)
    }

    // copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:131 at c909df022
    /// EP parameters of a call: the rank's (KD3) or the single-card values (every one of `weights.n_experts`
    /// local, shared ffn = `config.moe().shared_intermediate`, RT-31).
    fn ep_for(&self, weights: &ModelWeights) -> mck::MoeEp {
        self.ep.unwrap_or_else(|| mck::MoeEp::single(weights.n_experts, weights.config.moe().shared_intermediate))
    }

    // copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:148 at c909df022
    /// Shared-expert scratch for `m` prefill rows, grown to `m` when smaller. A grow waits for the queue first:
    /// the old buffers may still be read by kernels of an earlier chunk.
    fn pf_sh_ptrs(&mut self, m: usize, gpu: &GpuDevice) -> Result<ShexpPtrs> {
        if self.pf_sh.as_ref().is_none_or(|b| b.rows < m) {
            if self.pf_sh.is_some() {
                gpu.sync();
            }
            self.pf_sh = None;
            self.pf_sh = Some(ShexpRows {
                gate: gpu.alloc::<f32>(m * self.ffn)?,
                up: gpu.alloc::<f32>(m * self.ffn)?,
                act: gpu.alloc::<f32>(m * self.ffn)?,
                down: gpu.alloc::<f32>(m * self.hidden)?,
                scalar: gpu.alloc::<f32>(m)?,
                rows: m,
            });
        }
        let b = self.pf_sh.as_mut().expect("pf_sh allocated above");
        Ok(ShexpPtrs {
            gate: b.gate.as_mut_ptr(),
            up: b.up.as_mut_ptr(),
            act: b.act.as_mut_ptr(),
            down: b.down.as_mut_ptr(),
            scalar: b.scalar.as_mut_ptr(),
        })
    }

    // copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:176 at c909df022
    /// Routed prefill scratch for `m` rows of either grouped-XMX route (IQ4_XS or Q4_K layer): at least the larger
    /// of `moe_iq4_prefill_scratch_bytes(m)` and `moe_kq_prefill_scratch_bytes(m)`, grown when smaller. A grow
    /// waits for the queue first: the old buffer may still be read by kernels of an earlier layer or chunk.
    fn pf_routed_scratch(&mut self, m: usize, gpu: &GpuDevice) -> Result<(*mut u8, usize)> {
        let bytes = kd1::moe_iq4_prefill_scratch_bytes(m).max(kd1::moe_kq_prefill_scratch_bytes(m));
        if self.pf_routed.as_ref().is_none_or(|b| b.len() < bytes) {
            if self.pf_routed.is_some() {
                gpu.sync();
            }
            self.pf_routed = None;
            self.pf_routed = Some(gpu.alloc::<u8>(bytes)?);
        }
        let b = self.pf_routed.as_mut().expect("pf_routed allocated above");
        Ok((b.as_mut_ptr(), b.len()))
    }

    // copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:191 at c909df022
    /// `n_experts` is the model's (rank's) expert count: the router width on a single card, the local expert count
    /// on an EP rank (whose buffers are sized for the router width, RT-30).
    pub fn matches(&self, n_experts: usize, k: usize, ffn: usize, hidden: usize) -> bool {
        let experts_ok = match self.ep {
            None => self.n_experts == n_experts,
            Some(ep) => ep.n_local == n_experts && self.n_experts == ep.n_router,
        };
        experts_ok && self.k == k && self.ffn == ffn && self.hidden == hidden
    }
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:200 at c909df022
fn check_rc(il: usize, dtype: u32, op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op={op} failed rc={rc}");
    }
    Ok(())
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:209 at c909df022
/// One-shot `[moe] qwen4moe layer=<L> route=<r> <phase>` line per (layer, route, phase); `phase` is
/// `decode` or `prefill`.
fn note_route(il: usize, route: &str, phase: &str) {
    static SEEN: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    let slot = &SEEN[(route == "iq4xs") as usize + 2 * (phase == "prefill") as usize];
    if il < 64 {
        let bit = 1u64 << il;
        if slot.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
            return;
        }
    }
    eprintln!("[moe] qwen4moe layer={il} route={route} {phase}");
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:224 at c909df022 (`buf` parameter removed)
/// MoE of layer `il` over `m` rows at `x` (f32 `[m, hidden]`, device). The result (routed + gated shared
/// expert, no residual) is written to `out` (f32 `[m, hidden]`, device). `s` carries the EP scratch.
pub fn mc_moe_decode(
    weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    let Some(layer) = weights.layers.get(il) else {
        bail!("qwen4moe moe layer={il}: no such layer");
    };
    mc_moe_decode_with(layer, weights, il, x, out, m, s, gpu)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:237 at c909df022 (`buf` parameter removed)
/// `mc_moe_decode` on an explicit layer. `il` labels logs and errors only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mc_moe_decode_with(
    layer: &LayerWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    mc_moe_decode_layer(&layer.moe, weights, il, x, out, m, s, gpu)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:246 at c909df022 (`buf` parameter removed; two dead calls -> bail!)
/// `mc_moe_decode` on an explicit `MoeWeights`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mc_moe_decode_layer(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    if weights.config.expert_gating_sigmoid {
        bail!("qwen4moe moe layer={il}: sigmoid expert gating set, a softmax router is expected");
    }
    if m == 0 || m > MOE_M_MAX {
        bail!("qwen4moe moe layer={il}: m={m} outside 1..={MOE_M_MAX}");
    }
    if s.ep.is_some() && m != 1 {
        // KD3b: an EP rank's m > 1 decode takes the EP prefill route (the single-card m > 1 chain below has no EP).
        return moe_ep_rows(moe, weights, il, x, out, m, s, gpu, "decode");
    }
    let dtype = moe.gate_exp_dtype;
    match dtype {
        DTYPE_Q4_K | DTYPE_Q5_K => {
            note_route(il, "kquant", "decode");
            if m == 1 && dtype == DTYPE_Q4_K {
                moe_q4k_decode_fused(moe, weights, il, x, out, s)
            } else if m == 1 && dtype == DTYPE_Q5_K {
                moe_q5k_decode_fused(moe, weights, il, x, out, s)
            } else {
                bail!("qwen4moe moe layer={il} op=route: non-EP kquant arm has no multi-card copy (plan 18.18)")
            }
        }
        DTYPE_IQ4_XS => {
            note_route(il, "iq4xs", "decode");
            if m == 1 {
                moe_iq4xs_decode_fused(moe, weights, il, x, out, s)
            } else {
                bail!("qwen4moe moe layer={il} op=route: non-EP iq4xs rows arm has no multi-card copy (plan 18.18)")
            }
        }
        d => bail!("qwen4moe moe layer={il} dtype={d} op=route: gate/up dtype has no route"),
    }
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:288 at c909df022
/// IQ4_XS arm at m = 1: the whole `moe_iq4xs_rows` chain (router, top-k softmax, E1, Q5_K SOA down,
/// weighted sum, Q8_0 shared expert with sigmoid gate) in the 3-launch `laiath_qwen4moe_moe_iq4xs_decode`
/// (kernel_optimizer q4m_s1p_moe_decode_r1). Scratch: `s.logits`, `s.topk_idx`, `s.topk_wgt`, `s.act`,
/// `s.sh_act`, `s.sh_scalar`. No fallback: any other layout or shape, or rc != 0, is an error.
fn moe_iq4xs_decode_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32,
    s: &mut McMoeScratch,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    // KD3: router width n_router (256) and the rank's EP range / shared ffn (single card: all local, shared ffn
    // from the config); (hidden, ffn, k) as before ([`kd1::MOE_IQ4XS_DECODE_SHAPE`]).
    let ep = s.ep_for(weights);
    if !ep.decode_ok(hidden, ffn, k) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, ep {ep:?}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_IQ4_XS || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not IQ4_XS / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode: LAIATH_Q5K_SHUFFLE set, the fused decode reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4xs_decode: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    check_rc(il, dtype, "moe_iq4xs_decode", unsafe {
        mck::laiath_mc_qwen4moe_moe_iq4xs_decode_ep(
            x, moe.gate_inp.as_ptr() as *const f32, moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), hidden as i32, ffn as i32, ep.n_router as i32, k as i32,
            ep.expert_base as i32, ep.n_local as i32, ep.shared_ffn as i32)
    })
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:343 at c909df022
/// Q4_K gate/up arm at m = 1: the whole `moe_kquant` chain (bf16 router, top-k softmax, Q4_K SOA gate/up swiglu,
/// Q5_K SOA down, weighted sum, Q8_0 shared expert with sigmoid gate) in the 3-launch
/// `laiath_qwen4moe_moe_q4k_decode` (kernel_optimizer q4m_s1p_moe_kq_decode_r1). Scratch: `s.logits`,
/// `s.topk_idx`, `s.topk_wgt`, `s.act`, `s.sh_act`, `s.sh_scalar`, `s.sh_down` (bf16(x) as f32). No fallback:
/// any other layout, dtype or shape, or rc != 0, is an error.
fn moe_q4k_decode_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32,
    s: &mut McMoeScratch,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    // KD3: router width n_router (256) and the rank's EP range / shared ffn (single card: all local, shared ffn
    // from the config); (hidden, ffn, k) as before ([`kd1::MOE_Q4K_DECODE_SHAPE`]).
    let ep = s.ep_for(weights);
    if !ep.decode_ok(hidden, ffn, k) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, ep {ep:?}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_Q4_K || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q4_K / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q4k_soa.as_ref(), moe.up_exps_q4k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q4_k soa: no SOA view (gate_exps_q4k_soa / up_exps_q4k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: no bf16 router (gate_inp_bf16 is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: LAIATH_Q5K_SHUFFLE set, the fused decode reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q4k_decode: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    check_rc(il, dtype, "moe_q4k_decode", unsafe {
        mck::laiath_mc_qwen4moe_moe_q4k_decode_ep(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qs.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(),
            hidden as i32, ffn as i32, ep.n_router as i32, k as i32,
            ep.expert_base as i32, ep.n_local as i32, ep.shared_ffn as i32)
    })
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:407 at c909df022
/// Q5_K gate/up arm at m = 1 (layers 32-39): the whole `moe_kquant` chain (bf16 router, top-k softmax, Q5_K SOA
/// gate/up swiglu, Q6_K SOA down, weighted sum, Q8_0 shared expert with sigmoid gate) in the 3-launch
/// `laiath_qwen4moe_moe_q5k_decode` (kernel_optimizer q4m_s1p_moe_q5k_decode_r1). Scratch: `s.logits`,
/// `s.topk_idx`, `s.topk_wgt`, `s.act`, `s.sh_act`, `s.sh_scalar`, `s.sh_down` (bf16(x) as f32), `s.sh_gate`
/// (x sub-block sums), `s.q5k_ctr`. No fallback: any other layout, dtype or shape, or rc != 0, is an error.
fn moe_q5k_decode_fused(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32,
    s: &mut McMoeScratch,
) -> Result<()> {
    const DTYPE_Q6_K: u32 = 14;
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    // KD3: router width n_router (256) and the rank's EP range / shared ffn (single card: all local, shared ffn
    // from the config); (hidden, ffn, k) as before ([`kd1::MOE_Q5K_DECODE_SHAPE`]).
    let ep = s.ep_for(weights);
    if !ep.decode_ok(hidden, ffn, k) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, ep {ep:?}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_Q5_K || moe.down_exp_dtype != DTYPE_Q6_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q5_K / Q6_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q5k_soa.as_ref(), moe.up_exps_q5k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q5_k soa: no SOA view (gate_exps_q5k_soa / up_exps_q5k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q6k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q6_k soa: no SOA view (down_exps_q6k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: no bf16 router (gate_inp_bf16 is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: LAIATH_Q5K_SHUFFLE set, the fused decode reads the legacy Q5_K qh layout only");
    }
    const DTYPE_Q8_0: u32 = 8;
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    check_rc(il, dtype, "moe_q5k_decode", unsafe {
        mck::laiath_mc_qwen4moe_moe_q5k_decode_ep(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qh.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qh.as_ptr(), uq.qs.as_ptr(),
            dq.ql.as_ptr(), dq.qh.as_ptr(), dq.scales.as_ptr() as *const i8, dq.d.as_ptr() as *const u16,
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(), s.sh_gate.as_mut_ptr(),
            s.q5k_ctr.as_mut_ptr(), hidden as i32, ffn as i32, ep.n_router as i32, k as i32,
            ep.expert_base as i32, ep.n_local as i32, ep.shared_ffn as i32)
    })
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:473 at c909df022 (`buf` parameter removed)
/// MoE of layer `il` over `m` prompt rows: same in/out contract as [`mc_moe_decode`]. On an EP scratch every prompt
/// row count takes `moe_ep_rows`.
pub fn mc_moe_prefill(
    weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    let Some(layer) = weights.layers.get(il) else {
        bail!("qwen4moe moe layer={il}: no such layer");
    };
    mc_moe_prefill_with(layer, weights, il, x, out, m, s, gpu)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:485 at c909df022 (`buf` parameter removed)
/// `mc_moe_prefill` on an explicit layer (see [`mc_moe_decode_with`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mc_moe_prefill_with(
    layer: &LayerWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    mc_moe_prefill_layer(&layer.moe, weights, il, x, out, m, s, gpu)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:494 at c909df022 (`buf` parameter removed; one dead call -> bail!)
/// `mc_moe_prefill` on an explicit `MoeWeights`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mc_moe_prefill_layer(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    if weights.config.expert_gating_sigmoid {
        bail!("qwen4moe moe layer={il}: sigmoid expert gating set, a softmax router is expected");
    }
    if m == 0 {
        bail!("qwen4moe moe layer={il}: prefill with m == 0");
    }
    if s.ep.is_some() {
        return moe_ep_rows(moe, weights, il, x, out, m, s, gpu, "prefill");
    }
    let shared_ffn = s.ep_for(weights).shared_ffn;
    match moe.gate_exp_dtype {
        DTYPE_Q4_K => {
            note_route(il, "kquant", "prefill");
            // Routed experts (bf16 router, top-k, grouped Q4_K gate/up + Q5_K down, weighted sum) over all `m` rows
            // into `out` ...
            moe_q4k_prefill_routed(moe, weights, il, x, out, m, s, gpu)?;
            // ... then the gated shared expert once over all `m` rows (the m > 64 Q8_0 GEMM arm), added into `out`.
            let p = s.pf_sh_ptrs(m, gpu)?;
            moe_shexp_q8(moe, weights, il, x, out, m, shared_ffn, &p, gpu)
        }
        DTYPE_Q5_K => {
            note_route(il, "kquant", "prefill");
            bail!("qwen4moe moe layer={il} op=route: non-EP kquant arm has no multi-card copy (plan 18.18)")
        }
        DTYPE_IQ4_XS => {
            note_route(il, "iq4xs", "prefill");
            // Routed experts (router, top-k, grouped gate/up + down, weighted sum) over all `m` rows into `out` ...
            moe_iq4xs_prefill_routed(moe, weights, il, x, out, m, s, gpu)?;
            // ... then the gated shared expert once over all `m` rows (the m > 64 Q8_0 GEMM arm), added into `out`.
            let p = s.pf_sh_ptrs(m, gpu)?;
            moe_shexp_q8(moe, weights, il, x, out, m, shared_ffn, &p, gpu)
        }
        d => bail!("qwen4moe moe layer={il} dtype={d} op=route: gate/up dtype has no route"),
    }
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:542 at c909df022
/// KD3b: MoE of an EP (multi-card) rank over `m >= 1` rows (prefill, and decode with m > 1). Same in/out contract
/// as [`mc_moe_prefill`]; `out` = this rank's partial (its routed experts + its TP2 shared-expert half; the sum over the
/// ranks is the single-card value). Top-8 + softmax over all `n_router` router logits (global weights), every
/// router weight replicated. IQ4_XS / Q4_K layers: the grouped `_ep` prefill kernel (routed part, `m` up to the
/// kernel maximum) then the shared expert at `shared_ffn` rows; Q5_K layers (no grouped prefill kernel): slices of up
/// to `MOE_Q4K_DECODE_ROWS_M_MAX` rows through `laiath_qwen4moe_moe_q5k_decode_rows_ep` (one row: the m = 1 fused
/// `_ep` decode), shared expert included, every row bit-equal to the m = 1 EP decode of that row.
#[allow(clippy::too_many_arguments)]
fn moe_ep_rows(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice, phase: &str,
) -> Result<()> {
    let hidden = weights.hidden_size;
    let shared_ffn = s.ep_for(weights).shared_ffn;
    match moe.gate_exp_dtype {
        DTYPE_Q4_K => {
            note_route(il, "kquant", phase);
            moe_q4k_prefill_routed(moe, weights, il, x, out, m, s, gpu)?;
            let p = s.pf_sh_ptrs(m, gpu)?;
            moe_shexp_q8(moe, weights, il, x, out, m, shared_ffn, &p, gpu)
        }
        DTYPE_IQ4_XS => {
            note_route(il, "iq4xs", phase);
            moe_iq4xs_prefill_routed(moe, weights, il, x, out, m, s, gpu)?;
            let p = s.pf_sh_ptrs(m, gpu)?;
            moe_shexp_q8(moe, weights, il, x, out, m, shared_ffn, &p, gpu)
        }
        DTYPE_Q5_K => {
            note_route(il, "kquant", phase);
            let mut r0 = 0usize;
            while r0 < m {
                let n = kd1::MOE_Q4K_DECODE_ROWS_M_MAX.min(m - r0);
                let (xs, os) = unsafe { (x.add(r0 * hidden), out.add(r0 * hidden)) };
                if n == 1 {
                    moe_q5k_decode_fused(moe, weights, il, xs, os, s)?;
                } else {
                    moe_q5k_decode_rows_ep(moe, weights, il, xs, os, n, s)?;
                }
                r0 += n;
            }
            Ok(())
        }
        d => bail!("qwen4moe moe layer={il} dtype={d} op=route: gate/up dtype has no route"),
    }
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:583 at c909df022
/// KD3b: Q5_K gate/up layer of an EP rank over `2 <= m <= MOE_Q4K_DECODE_ROWS_M_MAX` rows in
/// `laiath_qwen4moe_moe_q5k_decode_rows_ep` (row t bit-equal to [`moe_q5k_decode_fused`] on row t with the same EP
/// values). Same checks and scratch as the m = 1 call, row t at row offset t.
fn moe_q5k_decode_rows_ep(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch,
) -> Result<()> {
    const DTYPE_Q6_K: u32 = 14;
    const DTYPE_Q8_0: u32 = 8;
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    let ep = s.ep_for(weights);
    if !ep.decode_ok(hidden, ffn, k) || !(2..=kd1::MOE_Q4K_DECODE_ROWS_M_MAX).contains(&m) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows_ep: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, m {m}, ep {ep:?}) unsupported");
    }
    if moe.up_exp_dtype != DTYPE_Q5_K || moe.down_exp_dtype != DTYPE_Q6_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q5_K / Q6_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q5k_soa.as_ref(), moe.up_exps_q5k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q5_k soa: no SOA view (gate_exps_q5k_soa / up_exps_q5k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q6k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q6_k soa: no SOA view (down_exps_q6k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows_ep: no bf16 router (gate_inp_bf16 is None)");
    };
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows_ep: LAIATH_Q5K_SHUFFLE set, the kernel reads the legacy Q5_K qh layout only");
    }
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows_ep: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_q5k_decode_rows_ep: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    check_rc(il, dtype, "moe_q5k_decode_rows_ep", unsafe {
        mck::laiath_mc_qwen4moe_moe_q5k_decode_rows_ep(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qh.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qh.as_ptr(), uq.qs.as_ptr(),
            dq.ql.as_ptr(), dq.qh.as_ptr(), dq.scales.as_ptr() as *const i8, dq.d.as_ptr() as *const u16,
            gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
            ds.as_ptr() as *const u16, dv.as_ptr() as *const i8, moe.gate_inp_shexp.as_ptr() as *const f32,
            out, s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
            s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(), s.sh_gate.as_mut_ptr(),
            s.q5k_ctr.as_mut_ptr(), hidden as i32, ffn as i32, ep.n_router as i32, k as i32, m as i32,
            ep.expert_base as i32, ep.n_local as i32, ep.shared_ffn as i32)
    })
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:868 at c909df022
/// IQ4_XS prefill routed part over all `m` rows (1 <= m <= `MOE_IQ4_PREFILL_M_MAX`) in the grouped-XMX
/// `laiath_qwen4moe_moe_iq4_prefill` (round P1): router, top-8 softmax, per-expert gate/up SwiGLU and Q5_K SOA down,
/// slot-order weighted sum; writes the routed result to `out` (no shared expert). Scratch: `s.pf_routed` (grown to
/// `m`). No fallback: another dtype, layout or shape, `m` above the maximum, LAIATH_Q5K_SHUFFLE or rc != 0 is an
/// error naming layer, dtype and op.
#[allow(clippy::too_many_arguments)]
fn moe_iq4xs_prefill_routed(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    // KD3b: router width n_router (256) and the rank EP range (single card: every expert local, = MOE_IQ4_PREFILL_SHAPE).
    let ep = s.ep_for(weights);
    if !ep.routed_ok(hidden, ffn, k) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4_prefill: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, ep {ep:?}) unsupported");
    }
    if m == 0 || m > kd1::MOE_IQ4_PREFILL_M_MAX {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4_prefill: m={m} outside 1..={}", kd1::MOE_IQ4_PREFILL_M_MAX);
    }
    if moe.up_exp_dtype != DTYPE_IQ4_XS || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not IQ4_XS / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_iq4_prefill: LAIATH_Q5K_SHUFFLE set, the prefill kernel reads the legacy Q5_K qh layout only");
    }
    let (scratch, scratch_bytes) = s.pf_routed_scratch(m, gpu)?;
    check_rc(il, dtype, "moe_iq4_prefill", unsafe {
        mck::laiath_mc_qwen4moe_moe_iq4_prefill_ep(
            x, moe.gate_inp.as_ptr() as *const f32, moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            out, scratch, scratch_bytes as i64, m as i32, hidden as i32, ffn as i32, ep.n_router as i32, k as i32,
            ep.expert_base as i32, ep.n_local as i32)
    })
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:916 at c909df022
/// Q4_K prefill routed part over all `m` rows (1 <= m <= `MOE_KQ_PREFILL_M_MAX`) in the grouped-XMX
/// `laiath_qwen4moe_moe_kq_prefill` (round P2): bf16 router, top-8 softmax, per-expert Q4_K gate/up SwiGLU and Q5_K
/// SOA down, slot-order weighted sum; writes the routed result to `out` (no shared expert). Scratch: `s.pf_routed`
/// (grown to `m`). No fallback: another dtype, layout or shape, a missing SOA view or bf16 router, `m` above the
/// maximum, LAIATH_Q5K_SHUFFLE or rc != 0 is an error naming layer, dtype and op.
#[allow(clippy::too_many_arguments)]
fn moe_q4k_prefill_routed(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut McMoeScratch, gpu: &GpuDevice,
) -> Result<()> {
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    // KD3b: router width n_router (256) and the rank EP range (single card: every expert local, = MOE_KQ_PREFILL_SHAPE).
    let ep = s.ep_for(weights);
    if !ep.routed_ok(hidden, ffn, k) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_kq_prefill: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}, ep {ep:?}) unsupported");
    }
    if m == 0 || m > kd1::MOE_KQ_PREFILL_M_MAX {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_kq_prefill: m={m} outside 1..={}", kd1::MOE_KQ_PREFILL_M_MAX);
    }
    if moe.up_exp_dtype != DTYPE_Q4_K || moe.down_exp_dtype != DTYPE_Q5_K {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=route: up dtype {} / down dtype {} not Q4_K / Q5_K",
              moe.up_exp_dtype, moe.down_exp_dtype);
    }
    let (Some(gq), Some(uq)) = (moe.gate_exps_q4k_soa.as_ref(), moe.up_exps_q4k_soa.as_ref()) else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=gate_up q4_k soa: no SOA view (gate_exps_q4k_soa / up_exps_q4k_soa is None)");
    };
    let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=down q5_k soa: no SOA view (down_exps_q5k_soa is None)");
    };
    let Some(router) = moe.gate_inp_bf16.as_ref() else {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_kq_prefill: no bf16 router (gate_inp_bf16 is None)");
    };
    // The kernel decodes the legacy (verbatim) Q5_K SOA qh plane only. LAIATH_Q5K_SHUFFLE (same first-char rule
    // as esimd_moe_batched.cpp laiath_q5k_shuffle_enabled) selects the pre-shuffled qh layout: refuse it.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe moe layer={il} dtype={dtype} op=moe_kq_prefill: LAIATH_Q5K_SHUFFLE set, the prefill kernel reads the legacy Q5_K qh layout only");
    }
    let (scratch, scratch_bytes) = s.pf_routed_scratch(m, gpu)?;
    check_rc(il, dtype, "moe_kq_prefill", unsafe {
        mck::laiath_mc_qwen4moe_moe_kq_prefill_ep(
            x, router.as_ptr(),
            gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qs.as_ptr(),
            uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qs.as_ptr(),
            dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(), dq.qs.as_ptr(),
            out, scratch, scratch_bytes as i64, m as i32, hidden as i32, ffn as i32, ep.n_router as i32, k as i32,
            ep.expert_base as i32, ep.n_local as i32)
    })
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_moe.rs:1080 at c909df022
/// KD1 B.0 step 5: shared expert (Q8_0 trio) with the sigmoid gate over `m` rows of `x`, added into `out`.
/// `p` holds at least `m` rows. `quant_matvec_batched_soa_kq` takes its oneDNN Q8_0 GEMM arm at `m > 64`.
#[allow(clippy::too_many_arguments)]
fn moe_shexp_q8(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    shared_ffn: usize, p: &ShexpPtrs, gpu: &GpuDevice,
) -> Result<()> {
    // `shared_ffn`: the shared-expert intermediate rows (RT-31: `config.moe().shared_intermediate` on a single card,
    // the TP2 half on a multi-card rank, KD3b); the scratch `p` holds at least `ffn` >= `shared_ffn` columns per row.
    let hidden = weights.hidden_size;
    let mi = m as i32;
    let sh = |op: &str, dt: u32, packed: *const u8, soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
              kq: &Option<laiath_engine_base::model::weights::KQuantSoa>, input: *const f32, dst: *mut f32, nrows: usize, ncols: usize| -> Result<()> {
        check_rc(il, dt, op, unsafe {
            laiath_engine_base::model::utils::quant_matvec_batched_soa_kq(dt, packed, soa, kq, input, dst, mi, nrows as i32, ncols as i32, gpu)
        })
    };
    sh("shexp gate", moe.shexp_dtype, moe.gate_shexp.as_ptr(), &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
       x, p.gate, shared_ffn, hidden)?;
    sh("shexp up", moe.up_shexp_dtype, moe.up_shexp.as_ptr(), &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
       x, p.up, shared_ffn, hidden)?;
    check_rc(il, moe.shexp_dtype, "shexp swiglu", unsafe {
        elementwise::laiath_esimd_swiglu(p.gate as *const f32, p.up as *const f32, p.act, (m * shared_ffn) as i32)
    })?;
    sh("shexp down", moe.down_shexp_dtype, moe.down_shexp.as_ptr(), &moe.down_shexp_soa, &moe.down_shexp_kq_soa,
       p.act as *const f32, p.down, hidden, shared_ffn)?;
    check_rc(il, moe.shexp_dtype, "shexp gate_inp", unsafe {
        elementwise::laiath_matvec_f32_batched(moe.gate_inp_shexp.as_ptr() as *const f32, x, p.scalar, mi, 1, hidden as i32)
    })?;
    check_rc(il, moe.shexp_dtype, "shexp sigmoid", unsafe {
        elementwise::laiath_esimd_sigmoid(p.scalar as *const f32, p.scalar, mi)
    })?;
    check_rc(il, moe.shexp_dtype, "shexp scaled_add", unsafe {
        elementwise::laiath_scaled_add_ptr_m(out, p.down as *const f32, p.scalar as *const f32, mi, hidden as i32)
    })
}
