// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp decode MoE arm (WP5b1; plan C-TIER, C-LOG, C-Q4W; DA-15).
//!
//! One token: router over `n_experts` (512 / 10), routed experts as native AOS records through K2
//! (gate/up/swiglu) and K1 (down), one fused combine, plus the sigmoid shared expert. Table on: device
//! `laiath_top_k_softmax` (KD-11, k <= 16) + `table_resolve`; table off: host top-k and the WP8c
//! tiered pool fetch (no tiered pool is a bail). Never the Q4_K SOA `push_planes` path.

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::dequant_iq2 as k2;
use laiath_kernels::dequant_q2_0 as k1;
use laiath_kernels::elementwise as ew; // top-k (KD-11) and the single combine (KD-10)
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, DeviceView, GpuDevice};

use super::qwen4exp_prefill::{union_view, PfUnion};
use crate::model::kernels::{kernel_tier_once, lookup_quant};
use crate::model::utils;
use crate::model::weights::{KQuantSoa, ModelWeights};

/// GGML dtype ids K2 accepts for gate/up (IQ2_XXS, IQ2_S, IQ1_M) and K1's down dtype (Q2_0).
const GATE_UP_DTYPES: [u32; 3] = [16, 22, 29];
const DOWN_DTYPE_Q2_0: u32 = 42;

/// Compute-queue barrier on this batch's dGPU tier copies (as `moe_qwen.rs` does before its kernels).
fn tier_copies_barrier(layer_idx: usize) -> Result<()> {
    if crate::model::expert_ssd_store::dgpu_tiers_active() {
        // WP-S1q45 (diag only): host time of the call and whether tier copies were pending. No clock read or extra
        // FFI call unless `arm_tier_timing` ran (diagnostics build, `LAIATH_Q4E_ROUND_HITS=1`). `depend_on_copies_tiers`
        // only enqueues a queue dependency, so this is host submit time, not the GPU wait.
        let stamp = if crate::model::expert_host_pool::barrier_timing_on() {
            Some((laiath_kernels::gpu::copy_events_pending(true) > 0, std::time::Instant::now()))
        } else {
            None
        };
        let rc = laiath_kernels::gpu::depend_on_copies_tiers();
        if let Some((pending, t0)) = stamp {
            crate::model::expert_host_pool::record_barrier(t0.elapsed().as_nanos() as u64, pending);
        }
        if rc != 0 {
            bail!("qwen4exp layer {layer_idx}: depend_on_copies_tiers failed (rc={rc})");
        }
    }
    Ok(())
}

/// The one gate/up dtype of the selected experts of a layer step; Err names both when two differ
/// (one kernel launch covers all experts, so a mix cannot be run) and when there is no expert.
fn uniform_gate_dtype(ds: impl Iterator<Item = u32>) -> std::result::Result<u32, String> {
    let mut first: Option<u32> = None;
    for d in ds {
        match first {
            None => first = Some(d),
            Some(f) if f != d => return Err(format!("mixed gate/up dtypes across experts: {f} and {d}")),
            Some(_) => {}
        }
    }
    first.ok_or_else(|| "no experts selected: gate/up dtype undefined".to_string())
}

/// Constant decode chunk table `{i, 0, i, 1}` for i in 0..k (`4k` i32); filled once at scratch alloc (D3).
fn decode_chunks_pattern(k: usize) -> Vec<i32> {
    let mut v = Vec::with_capacity(4 * k);
    for i in 0..k as i32 {
        v.extend_from_slice(&[i, 0, i, 1]);
    }
    v
}

/// Staging bytes of the one per-layer H2D (D3): gate ptrs `[0, 8n)`, up ptrs `[8n, 16n)`, down ptrs
/// `[16n, 24n)` (u64), then `n` f32 weights at `[24n, 28n)`. `n` = k (decode) or m*k (prefill).
fn pack_moe_ptrs(gate: &[u64], up: &[u64], down: &[u64], w: &[f32]) -> Vec<u8> {
    let n = gate.len();
    debug_assert!(up.len() == n && down.len() == n && w.len() == n);
    let mut v = Vec::with_capacity(28 * n);
    for p in [gate, up, down] {
        for x in p {
            v.extend_from_slice(&x.to_ne_bytes());
        }
    }
    for x in w {
        v.extend_from_slice(&x.to_ne_bytes());
    }
    v
}

/// Device scratch of one MoE decode step (m = 1).
pub struct Qwen4ExpMoeScratch {
    pub logits: DeviceBuffer<f32>,
    pub logits_host: Vec<f32>,
    /// Packed `[gate ptrs | up ptrs | down ptrs | w]`, `28k` bytes (see `pack_moe_ptrs`).
    pub packed: DeviceBuffer<u8>,
    /// `{i, 0, i, 1}` per selected expert, `4k` i32; constant, uploaded once at alloc.
    pub chunks: DeviceBuffer<i32>,
    /// K2 output, k x ffn.
    pub gu: DeviceBuffer<f32>,
    /// K1 output, k x hidden.
    pub down: DeviceBuffer<f32>,
    pub sh_g: DeviceBuffer<f32>,
    pub sh_u: DeviceBuffer<f32>,
    pub sh_o: DeviceBuffer<f32>,
    pub sh_s: DeviceBuffer<f32>,
    /// Table arm: device top-k expert ids (i32 x k) and softmax weights (f32 x k).
    pub topk_idx: DeviceBuffer<i32>,
    pub topk_w: DeviceBuffer<f32>,
    pub n_experts: usize,
    pub k: usize,
    pub ffn: usize,
    pub hidden: usize,
}

impl Qwen4ExpMoeScratch {
    pub(crate) fn alloc(gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize) -> Result<Self> {
        let chunks = gpu.alloc::<i32>(4 * k)?;
        chunks.copy_from_host(&decode_chunks_pattern(k))?;
        Ok(Self {
            // n_experts + 1: entry n_experts is the shared-expert gate logit (WP21 router row);
            // `logits_host` stays n_experts long so `route_top_k` never sees it.
            logits: gpu.alloc::<f32>(n_experts + 1)?,
            logits_host: vec![0.0; n_experts],
            packed: gpu.alloc::<u8>(28 * k)?,
            chunks,
            gu: gpu.alloc::<f32>(k * ffn)?,
            down: gpu.alloc::<f32>(k * hidden)?,
            sh_g: gpu.alloc::<f32>(ffn)?,
            sh_u: gpu.alloc::<f32>(ffn)?,
            sh_o: gpu.alloc::<f32>(hidden)?,
            sh_s: gpu.alloc::<f32>(1)?,
            topk_idx: gpu.alloc::<i32>(k)?,
            topk_w: gpu.alloc::<f32>(k)?,
            n_experts,
            k,
            ffn,
            hidden,
        })
    }

    /// Allocate on first use; re-allocate when a dimension differs.
    pub fn ensure(
        slot: &mut Option<Self>, gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize,
    ) -> Result<()> {
        if slot
            .as_ref()
            .is_some_and(|s| s.n_experts == n_experts && s.k == k && s.ffn == ffn && s.hidden == hidden)
        {
            return Ok(());
        }
        *slot = Some(Self::alloc(gpu, n_experts, k, ffn, hidden)?);
        Ok(())
    }
}

/// Shared-expert matvec over `m` rows (`m = 1` at decode). The loader converts a Q8_0 / K-quant
/// shexp tensor to SOA and then frees its AOS arena and empties the AOS view (weights.rs SOA dedup:
/// `_soa_source_arena` / `_kq_source_arena` drop, `down_shexp = DeviceView::empty()`), so a converted
/// tensor is read only through its SOA views; every other dtype (IQ*, Q2_0) keeps the AOS route.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn shexp_matvec(
    gpu: &GpuDevice,
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<KQuantSoa>,
    input: *const f32,
    output: *mut f32,
    m: i32,
    nrows: i32,
    ncols: i32,
) -> i32 {
    if soa.is_some() || kq_soa.is_some() {
        utils::quant_matvec_batched_soa_kq_g(dtype, packed, soa, kq_soa, input, output, m, nrows, ncols, gpu, utils::IQ_GEMM_GRAIN)
    } else {
        utils::quant_matvec_batched_gq(dtype, packed, &None, input, output, m, nrows, ncols, utils::IQ_GEMM_GRAIN)
    }
}

pub(crate) fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4exp moe {op} failed rc={rc}");
    }
    Ok(())
}

/// Run `f(r0, n)` over ascending row chunks of at most `chunk` rows (one call (0, m) when `chunk >= m`).
/// C-B1 (V18): the dense MoE matvecs (router, shared expert) are not m-invariant at m > M_B, so a layer-major
/// pass of T_L rows runs them in the row chunks the default chunk-major path (M_B = 2048) sees.
pub(crate) fn rows_chunked(m: i32, chunk: usize, mut f: impl FnMut(usize, i32) -> i32) -> i32 {
    let c = (chunk.min(i32::MAX as usize) as i32).min(m).max(1);
    let mut r0 = 0i32;
    while r0 < m {
        let n = (m - r0).min(c);
        let rc = f(r0 as usize, n);
        if rc != 0 {
            return rc;
        }
        r0 += n;
    }
    0
}

/// Top-k router: indices by descending logit (ties to the lower index), weights = softmax over
/// the selected k only (max-subtracted, sum 1). No weight scale.
pub(crate) fn route_top_k(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    // Stable sort by descending logit keeps the lower index first on ties.
    order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    order.truncate(k);
    let max = order.first().map_or(0.0, |&i| logits[i]);
    let mut w: Vec<f32> = order.iter().map(|&i| (logits[i] - max).exp()).collect();
    let sum: f32 = w.iter().sum();
    if sum > 0.0 {
        for v in &mut w {
            *v /= sum;
        }
    }
    (order, w)
}

/// Device launches counted per MoE layer (test hook for the table-arm launch budget, plan Risk 3).
static LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn count_launches(n: usize) {
    LAUNCHES.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Launches of the table-arm routed part: router matvec, top-k, resolve, K2, K1, one combine.
#[cfg(test)]
const TABLE_ARM_ROUTED_LAUNCHES: usize = 6;
/// Launches of the shared expert: gate, up, swiglu, down, dot_sigmoid, scaled_add.
#[cfg(test)]
const SHEXP_LAUNCHES: usize = 6;

/// Echo the decode route once per boot (first decode step).
fn echo_route_once(table: bool, reason: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if table {
            eprintln!("[qwen4exp_moe] decode route=device table=1");
        } else {
            eprintln!("[qwen4exp_moe] decode route=host table=0 reason={reason}");
        }
    });
}

/// Knob `LAIATH_QWEN4EXP_SHEXP_GATE_ROW`: `(on, from_env)`. Unset = (true, false); "0" = (false, true).
fn parse_shexp_gate_knob(v: Option<&str>) -> (bool, bool) {
    match v {
        None => (true, false),
        Some(s) => (s.trim() != "0", true),
    }
}

fn shexp_gate_knob() -> (bool, bool) {
    static V: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *V.get_or_init(|| parse_shexp_gate_knob(std::env::var("LAIATH_QWEN4EXP_SHEXP_GATE_ROW").ok().as_deref()))
}

/// Layout check of the production loader: true when at least one layer was checked and none failed.
fn shexp_gate_layout_ok() -> bool {
    let (checked, failed) = crate::model::weights::shexp_gate_layout_counts();
    checked > 0 && failed == 0
}

/// Whether this layer's decode folds the shared-expert gate into router row `n_experts`: knob on, the
/// loader's layout check passed, and the two views are contiguous (the decision at the pointer level).
fn shexp_gate_row_on(moe: &crate::model::weights::MoeWeights, n_experts: usize, hidden: usize) -> bool {
    shexp_gate_knob().0
        && shexp_gate_layout_ok()
        && crate::model::weights::shexp_gate_contiguous(
            moe.gate_inp.as_ptr(),
            moe.gate_inp_shexp.as_ptr(),
            n_experts,
            hidden,
        )
}

/// WP-S1q35f: the `smoe` argument of `table_resolve` for `LAIATH_Q4E_SMOE=1`: `Some((logits, k, stride))` only
/// when the flag is on and the table is active, else `None` (the base resolve, exactly as with the flag off).
fn q4e_smoe_arg(flag: bool, table_on: bool, logits: *const f32, k: usize, stride: usize) -> Option<(*const f32, usize, usize)> {
    (flag && table_on).then_some((logits, k, stride))
}

/// WP-S1q35c: whether the table prefetch (patch + predict + stage) runs on a q4e decode / verify-rows MoE call.
/// True only with the flag on, a live overlay and a streaming step (DA-105: flag off = no call, no launch).
fn q4e_prefetch_on(enabled: bool, live: bool, is_streaming: bool) -> bool {
    enabled && live && is_streaming
}

/// Test only (RT-461, plan.md 35.11.9 a): the router row count of layer `layer_idx`, `n_experts` plus the shared
/// gate row when the layer folds it in. The stride check's `expect_rr` comes from here, never from the call site.
#[cfg(test)]
pub(crate) fn q4e_router_rows_for_test(weights: &crate::model::weights::ModelWeights, layer_idx: usize) -> usize {
    let moe = &weights.layers[layer_idx].moe;
    weights.n_experts + shexp_gate_row_on(moe, weights.n_experts, weights.hidden_size) as usize
}

/// Source label of the echo: `env` when the knob is set to 0, `layout` when the check turned it off.
fn shexp_gate_source(knob: (bool, bool), layout_ok: bool) -> &'static str {
    if !knob.0 {
        "env"
    } else if !layout_ok {
        "layout"
    } else if knob.1 {
        "env"
    } else {
        "default"
    }
}

/// Echo the shared-gate arm once per boot (first decode step).
fn echo_shexp_gate_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let knob = shexp_gate_knob();
        let layout_ok = shexp_gate_layout_ok();
        let (checked, _failed) = crate::model::weights::shexp_gate_layout_counts();
        let arm = if knob.0 && layout_ok { "router_row" } else { "dot_sigmoid" };
        eprintln!(
            "[qwen4exp_moe] shexp_gate={arm} source={} layout_check={} layers={checked}",
            shexp_gate_source(knob, layout_ok),
            if layout_ok { "ok" } else { "fail" },
        );
    });
}

/// K2 (gate/up/swiglu), K1 (down) on the selected experts' plane pointer arrays, then the one combine
/// launch `out = sum_i w[i] * down[i]` (KD-10, overwrites `out`). `w_d` is device f32 `[k]`.
#[allow(clippy::too_many_arguments)]
fn expert_kernels(
    s: &mut Qwen4ExpMoeScratch,
    gate_dtype: u32,
    gate_d: *const *const u8,
    up_d: *const *const u8,
    down_d: *const *const u8,
    w_d: *const f32,
    x: *const f32,
    out: *mut f32,
) -> Result<()> {
    let (k_i, h_i, f_i) = (s.k as i32, s.hidden as i32, s.ffn as i32);
    check_rc("gate_up_swiglu", unsafe {
        k2::laiath_esimd_moe_gate_up_swiglu_iq_grouped(
            gate_dtype as i32,
            gate_d,
            up_d,
            s.chunks.as_ptr(),
            k_i,
            x,
            s.gu.as_mut_ptr(),
            f_i,
            h_i,
        )
    })?;
    kernel_tier_once("moe_gate_up", lookup_quant(gate_dtype).name, "fast");
    check_rc("down q2_0", unsafe {
        k1::laiath_esimd_dequant_matvec_q2_0_scattered_m(down_d, s.gu.as_ptr(), s.down.as_mut_ptr(), h_i, f_i, k_i, 1)
    })?;
    kernel_tier_once("moe_down", "Q2_0", "fast");
    check_rc("combine", unsafe { ew::laiath_weighted_sum_rows(out, s.down.as_ptr(), w_d, k_i, h_i) })?;
    count_launches(3);
    Ok(())
}

/// One MoE step. `x` is the K5 `mixed` (hidden f32, device); `out` (hidden f32, device) is
/// overwritten with routed sum + sigmoid-scaled shared output.
pub(crate) fn moe_decode(
    weights: &ModelWeights,
    layer_idx: usize,
    x: *const f32,
    out: *mut f32,
    s: &mut Qwen4ExpMoeScratch,
    gpu: &GpuDevice,
) -> Result<()> {
    let moe = &weights.layers[layer_idx].moe;
    let n_experts = weights.n_experts;
    let k = weights.n_experts_used;
    let hidden = weights.hidden_size;
    let ffn = s.ffn;
    if moe.gate_inp.len() != n_experts * hidden {
        bail!(
            "qwen4exp layer {layer_idx}: gate_inp len {} != n_experts {n_experts} x hidden {hidden}",
            moe.gate_inp.len()
        );
    }
    if s.n_experts != n_experts || s.k != k || s.hidden != hidden {
        bail!("qwen4exp layer {layer_idx}: MoE scratch shape does not match the model");
    }
    let (n_i, k_i, h_i, f_i) = (n_experts as i32, k as i32, hidden as i32, ffn as i32);

    // 1. Router on the device. With the shexp gate folded in (WP21) the matvec has n_experts + 1 rows;
    // top-k below still reads n_experts logits.
    // Batched entry with M = 1, not laiath_matvec_f32: on this tree the m = 1 entry takes the
    // K-split ESIMD path (other summation order), while the shared-gate
    // row must equal laiath_dot_sigmoid's sub-group order (knob on == knob off) and the
    // router bits must equal the batched prefill router's. RT2 (perf round) is the ESIMD form of
    // that entry, bit-equal per element (`LAIATH_RT2=0` runs the SYCL entry itself).
    echo_shexp_gate_once();
    let router_rows = if shexp_gate_row_on(moe, n_experts, hidden) { n_i + 1 } else { n_i };
    check_rc("router matvec", unsafe {
        ew::laiath_matvec_f32_batched_rt2(moe.gate_inp.as_ptr(), x, s.logits.as_mut_ptr(), 1, router_rows, h_i)
    })?;
    count_launches(1);

    // Table arm (C-A1, C-A4): device top-k -> table_resolve -> K2/K1 on the resolved planes -> one
    // combine. No host readback, no pool fetch, no per-layer H2D. A layer whose gate/up dtypes differ
    // or are outside the K2 set takes the host arm below.
    let table_on = crate::model::expert_ssd_store::table_active();
    let gate_dt = moe.gate_exp_dtype;
    let table_dtype_ok = crate::model::expert_table::qwen4exp_layer_table_ok(
        gate_dt,
        moe.up_exp_dtype,
        moe.down_exp_dtype,
    );
    if table_on && !table_dtype_ok {
        bail!(
            "qwen4exp layer {layer_idx}: table on but layer dtypes gate={} up={} down={} not table-uniform",
            gate_dt,
            moe.up_exp_dtype,
            moe.down_exp_dtype
        );
    }
    echo_route_once(table_on && table_dtype_ok, if !table_on { "table_off" } else { "gate_up_dtype" });
    if table_on && table_dtype_ok {
        check_rc("top_k_softmax", unsafe {
            ew::laiath_top_k_softmax(s.logits.as_ptr(), s.topk_idx.as_mut_ptr(), s.topk_w.as_mut_ptr(), n_i, k_i)
        })?;
        let topk_idx = s.topk_idx.as_ptr();
        // WP-S1q35f: `LAIATH_Q4E_SMOE=1` substitution (one row: the stride is unused at t = 0).
        let smoe = q4e_smoe_arg(
            crate::model::expert_ssd_store::q4e_smoe_enabled(), table_on, s.logits.as_ptr(), k, router_rows as usize,
        );
        // WP-S1q35c: the prefetch decision, once per call; flag off -> the live getter is never called (DA-105).
        let en = crate::model::expert_ssd_store::table_prefetch_enabled();
        let (tr, pf) = weights
            .with_decode_ssd_pool(|pool| {
                let tr = pool.table_resolve(layer_idx, topk_idx, k, smoe)?;
                Ok((tr, q4e_prefetch_on(en, en && pool.table_prefetch_live(), true)))
            })
            .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: table resolve failed: {e}"))?;
        #[cfg(test)]
        {
            if let Some((lg, _, st)) = smoe {
                weights.with_decode_ssd_pool(|pool| {
                    pool.table_smoe_check_observe(layer_idx, k, k, topk_idx, lg, st);
                    Ok(())
                })?;
            }
        }
        // Patch right after the resolve (and the unpatched-pointer observe above), before the barrier (DA-107).
        if pf {
            weights.with_decode_ssd_pool(|pool| {
                pool.table_prefetch_patch(layer_idx, k, topk_idx, true);
                Ok(())
            })?;
        }
        count_launches(2);
        if tr.down_dtype != DOWN_DTYPE_Q2_0 {
            bail!("qwen4exp layer {layer_idx}: table down dtype {} != 42 (Q2_0)", tr.down_dtype);
        }
        // The resolve may have queued tier H2D copies; the compute queue waits on them before K2 reads.
        tier_copies_barrier(layer_idx)?;
        let w_d = s.topk_w.as_ptr();
        expert_kernels(s, gate_dt, tr.planes[0], tr.planes[1], tr.planes[2], w_d, x, out)?;
        // Predict + stage layer L + 1 after this layer's K2/K1 launches.
        if pf && layer_idx + 1 < weights.layers.len() {
            let next_gate = weights.layers[layer_idx + 1].moe.gate_inp.as_ptr();
            weights.with_decode_ssd_pool(|pool| {
                if pool.table_prefetch_predict(next_gate, x, None, 1, n_experts, hidden, k) {
                    pool.table_prefetch_stage(layer_idx, 1, k, true);
                }
                Ok(())
            })?;
        }
        return shared_expert(weights, layer_idx, x, out, s, gpu);
    }

    // Host arm: top-k on the host, pool fetch and the routed experts. Slot pointers live only inside the closure.
    s.logits.copy_to_host(&mut s.logits_host)?;
    let (sel, wts) = route_top_k(&s.logits_host, k);
    let s_ref = &mut *s;
    weights
        .with_decode_ssd_pool(|pool| {
            pool.begin_batch();
            let mut gate_h = Vec::with_capacity(k);
            let mut up_h = Vec::with_capacity(k);
            let mut down_h = Vec::with_capacity(k);
            let mut gate_dtypes: Vec<u32> = Vec::with_capacity(k);
            for &e in &sel {
                let d = pool.get_or_fetch_all(layer_idx, e)?;
                if d.gate_dtype != d.up_dtype || !GATE_UP_DTYPES.contains(&d.gate_dtype) {
                    bail!(
                        "qwen4exp layer {layer_idx} expert {e}: gate/up dtype {}/{} not in {{16,22,29}}",
                        d.gate_dtype,
                        d.up_dtype
                    );
                }
                if d.down_dtype != DOWN_DTYPE_Q2_0 {
                    bail!("qwen4exp layer {layer_idx} expert {e}: down dtype {} != 42 (Q2_0)", d.down_dtype);
                }
                gate_dtypes.push(d.gate_dtype);
                gate_h.push(d.data as u64);
                up_h.push(d.data as u64 + d.gate_len as u64);
                down_h.push(d.data as u64 + (d.gate_len + d.up_len) as u64);
            }
            // dGPU 3-tier: the fetches above submit tier H2D copies on the out-of-order copy queue;
            // the compute queue must wait for them before the expert kernels read the slots.
            tier_copies_barrier(layer_idx)?;
            let gate_dtype = uniform_gate_dtype(gate_dtypes.iter().copied())
                .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: {e}"))?;
            // D3: chunks are constant (uploaded at alloc); one H2D for ptrs + weights.
            s_ref.packed.copy_from_host(&pack_moe_ptrs(&gate_h, &up_h, &down_h, &wts))?;
            let pk = s_ref.packed.as_ptr() as *const u8;
            let gate_d = pk as *const *const u8;
            let up_d = unsafe { pk.add(8 * k) } as *const *const u8;
            let down_d = unsafe { pk.add(16 * k) } as *const *const u8;
            let w_d = unsafe { pk.add(24 * k) } as *const f32;

            expert_kernels(s_ref, gate_dtype, gate_d, up_d, down_d, w_d, x, out)?;
            // D2: no per-layer gpu.sync(). Every launch above (K2, K1, combine) is on
            // get_queue() == g_queue (in_order; qwen4exp never selects the MoE queue), and the next
            // fetch that can evict a slot runs after the next router readback (d2h on g_queue), which
            // drains these kernels; the last layer is followed by the argmax d2h.
            Ok(())
        })
        .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: tiered expert pool unavailable or failed: {e}"))?;

    shared_expert(weights, layer_idx, x, out, s, gpu)
}

/// Sigmoid-gated shared expert added into `out` (after the routed combine).
fn shared_expert(
    weights: &ModelWeights,
    layer_idx: usize,
    x: *const f32,
    out: *mut f32,
    s: &mut Qwen4ExpMoeScratch,
    gpu: &GpuDevice,
) -> Result<()> {
    let moe = &weights.layers[layer_idx].moe;
    let (h_i, f_i) = (s.hidden as i32, s.ffn as i32);
    unsafe {
        check_rc("shexp gate", {
            shexp_matvec(
                gpu, moe.shexp_dtype, moe.gate_shexp.as_ptr(), &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
                x, s.sh_g.as_mut_ptr(), 1, f_i, h_i,
            )
        })?;
        check_rc("shexp up", {
            shexp_matvec(
                gpu, moe.up_shexp_dtype, moe.up_shexp.as_ptr(), &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
                x, s.sh_u.as_mut_ptr(), 1, f_i, h_i,
            )
        })?;
        check_rc("shexp swiglu", {
            elementwise::laiath_esimd_swiglu(s.sh_g.as_ptr(), s.sh_u.as_ptr(), s.sh_g.as_mut_ptr(), f_i)
        })?;
        check_rc("shexp down", {
            shexp_matvec(
                gpu,
                moe.down_shexp_dtype,
                moe.down_shexp.as_ptr(),
                &moe.down_shexp_soa,
                &moe.down_shexp_kq_soa,
                s.sh_g.as_ptr(),
                s.sh_o.as_mut_ptr(),
                1,
                h_i,
                f_i,
            )
        })?;
        if shexp_gate_row_on(moe, s.n_experts, s.hidden) {
            // The router matvec already wrote the shared-gate logit at logits[n_experts].
            check_rc("shexp gate_inp", {
                elementwise::laiath_sigmoid(s.logits.as_ptr().add(s.n_experts), s.sh_s.as_mut_ptr(), 1)
            })?;
        } else {
            check_rc("shexp gate_inp", {
                elementwise::laiath_dot_sigmoid(moe.gate_inp_shexp.as_ptr(), x, s.sh_s.as_mut_ptr(), h_i)
            })?;
        }
        check_rc("shexp scaled_add", {
            elementwise::laiath_scaled_add_ptr(out, s.sh_o.as_ptr(), s.sh_s.as_ptr(), h_i)
        })?;
    }
    count_launches(6);
    Ok(())
}

/// Device scratch of `moe_rows` (S1q2a, KD2 step 4): up to `m_cap` verify rows (m <= 8).
pub struct Qwen4ExpMoeRowsScratch {
    /// `[m_cap, n_experts + 1]` router logits (row stride `n_experts + 1`; the last column is the shared gate).
    pub logits: DeviceBuffer<f32>,
    pub logits_host: Vec<f32>,
    /// Packed `[gate ptrs | up ptrs | down ptrs | w]` over `m_cap * k` slots (`pack_moe_ptrs`, n = m * k).
    pub packed: DeviceBuffer<u8>,
    /// `{p, p / k, p, 1}` per slot `p = t * k + j`; a prefix of it serves every m (uploaded once at alloc).
    pub chunks: DeviceBuffer<i32>,
    pub gu: DeviceBuffer<f32>,
    pub down: DeviceBuffer<f32>,
    pub sh_g: DeviceBuffer<f32>,
    pub sh_u: DeviceBuffer<f32>,
    pub sh_o: DeviceBuffer<f32>,
    pub sh_s: DeviceBuffer<f32>,
    pub topk_idx: DeviceBuffer<i32>,
    pub topk_w: DeviceBuffer<f32>,
    pub n_experts: usize,
    pub k: usize,
    pub ffn: usize,
    pub hidden: usize,
    pub m_cap: usize,
}

impl Qwen4ExpMoeRowsScratch {
    pub(crate) fn alloc(gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize, m_cap: usize) -> Result<Self> {
        let chunks = gpu.alloc::<i32>(4 * m_cap * k)?;
        let pat: Vec<i32> = (0..(m_cap * k) as i32).flat_map(|p| [p, p / k as i32, p, 1]).collect();
        chunks.copy_from_host(&pat)?;
        let rows = n_experts + 1;
        Ok(Self {
            logits: gpu.alloc::<f32>(m_cap * rows)?,
            logits_host: vec![0.0; m_cap * rows],
            packed: gpu.alloc::<u8>(28 * m_cap * k)?,
            chunks,
            gu: gpu.alloc::<f32>(m_cap * k * ffn)?,
            down: gpu.alloc::<f32>(m_cap * k * hidden)?,
            sh_g: gpu.alloc::<f32>(m_cap * ffn)?,
            sh_u: gpu.alloc::<f32>(m_cap * ffn)?,
            sh_o: gpu.alloc::<f32>(m_cap * hidden)?,
            sh_s: gpu.alloc::<f32>(m_cap)?,
            topk_idx: gpu.alloc::<i32>(m_cap * k)?,
            topk_w: gpu.alloc::<f32>(m_cap * k)?,
            n_experts,
            k,
            ffn,
            hidden,
            m_cap,
        })
    }

    pub fn ensure(
        slot: &mut Option<Self>, gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize, m_cap: usize,
    ) -> Result<()> {
        if slot.as_ref().is_some_and(|s| {
            s.n_experts == n_experts && s.k == k && s.ffn == ffn && s.hidden == hidden && s.m_cap >= m_cap
        }) {
            return Ok(());
        }
        *slot = Some(Self::alloc(gpu, n_experts, k, ffn, hidden, m_cap)?);
        Ok(())
    }
}

/// Test knob: a nonzero value replaces the slot capacity `m_cap * k` of `moe_rows` (forces the per-row branch).
#[cfg(test)]
pub(crate) static ROWS_SLOT_CAP_TEST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn rows_slot_cap(s: &Qwen4ExpMoeRowsScratch) -> usize {
    #[cfg(test)]
    {
        let o = ROWS_SLOT_CAP_TEST.load(std::sync::atomic::Ordering::Relaxed);
        if o > 0 {
            return o;
        }
    }
    s.m_cap * s.k
}

/// K2 / K1 / per-row combine of the t-major slots `p = t * k + j` (KD2 "verify launch (chosen)"):
/// reuses the decode kernels `expert_kernels` launches (K2 grouped IQ, K1 Q2_0 scattered, `weighted_sum_rows`);
/// no prefill kernel.
#[allow(clippy::too_many_arguments)]
fn expert_kernels_rows(
    s: &mut Qwen4ExpMoeRowsScratch,
    m: usize,
    gate_dtype: u32,
    gate_d: *const *const u8,
    up_d: *const *const u8,
    down_d: *const *const u8,
    w_d: *const f32,
    x: *const f32,
    out: *mut f32,
) -> Result<()> {
    let (k, mk, h_i, f_i) = (s.k, (m * s.k) as i32, s.hidden as i32, s.ffn as i32);
    // GV2 m-row entry: an expert selected by several rows is decoded once (dedup on the device);
    // each output row stays bit-equal to the decode entry's (falls back to the grouped entry on
    // `s.chunks`, the same `{p, p / k, p, 1}` layout, outside its envelope).
    check_rc("rows gate_up_swiglu", unsafe {
        k2::laiath_esimd_moe_gate_up_swiglu_iq_rows(
            gate_dtype as i32, gate_d, up_d, s.chunks.as_ptr(), m as i32, k as i32, x, s.gu.as_mut_ptr(), f_i, h_i)
    })?;
    check_rc("rows down q2_0", unsafe {
        k1::laiath_esimd_dequant_matvec_q2_0_scattered_m(down_d, s.gu.as_ptr(), s.down.as_mut_ptr(), h_i, f_i, 1, mk)
    })?;
    for r in 0..m {
        check_rc("rows combine", unsafe {
            ew::laiath_weighted_sum_rows(
                out.add(r * s.hidden), s.down.as_ptr().add(r * k * s.hidden), w_d.add(r * k), k as i32, h_i)
        })?;
    }
    Ok(())
}

/// MoE over `m` (1..=8) verify rows: per row bitwise equal to `moe_decode`. `x` / `out` are device
/// `[m, hidden]` f32. The arm is the one `table_active()` selects, as at decode. When `m * k` slots exceed the
/// scratch slot capacity it calls `moe_decode` per row on `dec` (identical by construction).
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_rows(
    weights: &ModelWeights,
    layer_idx: usize,
    x: *const f32,
    out: *mut f32,
    m: usize,
    s: &mut Qwen4ExpMoeRowsScratch,
    dec: &mut Qwen4ExpMoeScratch,
    gpu: &GpuDevice,
) -> Result<()> {
    let moe = &weights.layers[layer_idx].moe;
    let (n_experts, k, hidden) = (weights.n_experts, weights.n_experts_used, weights.hidden_size);
    if m == 0 || m > 8 || m > s.m_cap {
        bail!("qwen4exp layer {layer_idx}: moe_rows m={m} outside 1..=min(8, {})", s.m_cap);
    }
    if s.n_experts != n_experts || s.k != k || s.hidden != hidden {
        bail!("qwen4exp layer {layer_idx}: MoE rows scratch shape does not match the model");
    }
    let mk = m * k;
    if mk > rows_slot_cap(s) {
        for r in 0..m {
            moe_decode(weights, layer_idx, unsafe { x.add(r * hidden) }, unsafe { out.add(r * hidden) }, dec, gpu)?;
        }
        return Ok(());
    }
    let (n_i, k_i, h_i) = (n_experts as i32, k as i32, hidden as i32);
    let gate_row = shexp_gate_row_on(moe, n_experts, hidden);
    let router_rows = if gate_row { n_i + 1 } else { n_i };
    // Router: the decode entry (RT2, bit-equal to `laiath_matvec_f32_batched`) with M = m; output row
    // stride = router_rows. RT2 reads the router weights once for the m rows.
    check_rc("rows router matvec", unsafe {
        ew::laiath_matvec_f32_batched_rt2(moe.gate_inp.as_ptr(), x, s.logits.as_mut_ptr(), m as i32, router_rows, h_i)
    })?;

    let table_on = crate::model::expert_ssd_store::table_active();
    let gate_dt = moe.gate_exp_dtype;
    let table_dtype_ok =
        crate::model::expert_table::qwen4exp_layer_table_ok(gate_dt, moe.up_exp_dtype, moe.down_exp_dtype);
    if table_on && !table_dtype_ok {
        bail!(
            "qwen4exp layer {layer_idx}: table on but layer dtypes gate={} up={} down={} not table-uniform",
            gate_dt, moe.up_exp_dtype, moe.down_exp_dtype
        );
    }
    let rr = router_rows as usize;
    if table_on && table_dtype_ok {
        // One launch for the m rows; row r bit-equal to the decode `laiath_top_k_softmax` on row r.
        check_rc("rows top_k_softmax", unsafe {
            ew::laiath_top_k_softmax_rows(
                s.logits.as_ptr(), rr as i32, s.topk_idx.as_mut_ptr(), s.topk_w.as_mut_ptr(), n_i, k_i, m as i32)
        })?;
        let topk_idx = s.topk_idx.as_ptr();
        // WP-S1q35f: row t of the router output starts at `t * router_rows` (DA-108).
        let smoe = q4e_smoe_arg(crate::model::expert_ssd_store::q4e_smoe_enabled(), table_on, s.logits.as_ptr(), k, rr);
        let en = crate::model::expert_ssd_store::table_prefetch_enabled();
        let (tr, pf) = weights
            .with_decode_ssd_pool(|pool| {
                let tr = pool.table_resolve(layer_idx, topk_idx, mk, smoe)?;
                Ok((tr, q4e_prefetch_on(en, en && pool.table_prefetch_live(), true)))
            })
            .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: table resolve failed: {e}"))?;
        #[cfg(test)]
        {
            if let Some((lg, _, st)) = smoe {
                weights.with_decode_ssd_pool(|pool| {
                    pool.table_smoe_check_observe(layer_idx, mk, k, topk_idx, lg, st);
                    Ok(())
                })?;
            }
        }
        if pf {
            weights.with_decode_ssd_pool(|pool| {
                pool.table_prefetch_patch(layer_idx, mk, topk_idx, true);
                Ok(())
            })?;
        }
        if tr.down_dtype != DOWN_DTYPE_Q2_0 {
            bail!("qwen4exp layer {layer_idx}: table down dtype {} != 42 (Q2_0)", tr.down_dtype);
        }
        tier_copies_barrier(layer_idx)?;
        let w_d = s.topk_w.as_ptr();
        expert_kernels_rows(s, m, gate_dt, tr.planes[0], tr.planes[1], tr.planes[2], w_d, x, out)?;
        if pf && layer_idx + 1 < weights.layers.len() {
            let next_gate = weights.layers[layer_idx + 1].moe.gate_inp.as_ptr();
            weights.with_decode_ssd_pool(|pool| {
                if pool.table_prefetch_predict(next_gate, x, None, m, n_experts, hidden, k) {
                    pool.table_prefetch_stage(layer_idx, m, k, true);
                }
                Ok(())
            })?;
        }
        return shared_expert_rows(weights, layer_idx, x, out, m, s, gate_row, router_rows, gpu);
    }

    // Host arm: one batch, K experts per row in row order; slot pointers live only inside the closure.
    s.logits.copy_to_host(&mut s.logits_host[..m * rr])?;
    let mut sel_all: Vec<usize> = Vec::with_capacity(mk);
    let mut wts_all: Vec<f32> = Vec::with_capacity(mk);
    for r in 0..m {
        let (sel, wts) = route_top_k(&s.logits_host[r * rr..r * rr + n_experts], k);
        sel_all.extend(sel);
        wts_all.extend(wts);
    }
    let s_ref = &mut *s;
    weights
        .with_decode_ssd_pool(|pool| {
            pool.begin_batch();
            let mut gate_h = Vec::with_capacity(mk);
            let mut up_h = Vec::with_capacity(mk);
            let mut down_h = Vec::with_capacity(mk);
            let mut gate_dtypes: Vec<u32> = Vec::with_capacity(mk);
            for &e in &sel_all {
                let d = pool.get_or_fetch_all(layer_idx, e)?;
                if d.gate_dtype != d.up_dtype || !GATE_UP_DTYPES.contains(&d.gate_dtype) {
                    bail!(
                        "qwen4exp layer {layer_idx} expert {e}: gate/up dtype {}/{} not in {{16,22,29}}",
                        d.gate_dtype, d.up_dtype
                    );
                }
                if d.down_dtype != DOWN_DTYPE_Q2_0 {
                    bail!("qwen4exp layer {layer_idx} expert {e}: down dtype {} != 42 (Q2_0)", d.down_dtype);
                }
                gate_dtypes.push(d.gate_dtype);
                gate_h.push(d.data as u64);
                up_h.push(d.data as u64 + d.gate_len as u64);
                down_h.push(d.data as u64 + (d.gate_len + d.up_len) as u64);
            }
            tier_copies_barrier(layer_idx)?;
            let gate_dtype = uniform_gate_dtype(gate_dtypes.iter().copied())
                .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: {e}"))?;
            s_ref.packed.copy_from_host(&pack_moe_ptrs(&gate_h, &up_h, &down_h, &wts_all))?;
            let pk = s_ref.packed.as_ptr() as *const u8;
            let gate_d = pk as *const *const u8;
            let up_d = unsafe { pk.add(8 * mk) } as *const *const u8;
            let down_d = unsafe { pk.add(16 * mk) } as *const *const u8;
            let w_d = unsafe { pk.add(24 * mk) } as *const f32;
            expert_kernels_rows(s_ref, m, gate_dtype, gate_d, up_d, down_d, w_d, x, out)
        })
        .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: tiered expert pool unavailable or failed: {e}"))?;
    shared_expert_rows(weights, layer_idx, x, out, m, s, gate_row, router_rows, gpu)
}

/// Shared expert over `m` rows, added into `out`: `proj_rows` (KD2 projection forms) + one `swiglu(n = m * ffn)`
/// + the per-row shared-gate sigmoid (decode's own launch, row by row) + `scaled_add_ptr_m`.
#[allow(clippy::too_many_arguments)]
fn shared_expert_rows(
    weights: &ModelWeights,
    layer_idx: usize,
    x: *const f32,
    out: *mut f32,
    m: usize,
    s: &mut Qwen4ExpMoeRowsScratch,
    gate_row: bool,
    router_rows: i32,
    gpu: &GpuDevice,
) -> Result<()> {
    use super::qwen4exp_rows::proj_rows;
    let moe = &weights.layers[layer_idx].moe;
    let (h_i, f_i, m_i) = (s.hidden as i32, s.ffn as i32, m as i32);
    unsafe {
        proj_rows(
            gpu, moe.shexp_dtype, moe.gate_shexp.as_ptr(), &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
            x, s.sh_g.as_mut_ptr(), m_i, f_i, h_i)?;
        proj_rows(
            gpu, moe.up_shexp_dtype, moe.up_shexp.as_ptr(), &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
            x, s.sh_u.as_mut_ptr(), m_i, f_i, h_i)?;
        check_rc("rows shexp swiglu", elementwise::laiath_esimd_swiglu(
            s.sh_g.as_ptr(), s.sh_u.as_ptr(), s.sh_g.as_mut_ptr(), m_i * f_i))?;
        proj_rows(
            gpu, moe.down_shexp_dtype, moe.down_shexp.as_ptr(), &moe.down_shexp_soa, &moe.down_shexp_kq_soa,
            s.sh_g.as_ptr(), s.sh_o.as_mut_ptr(), m_i, h_i, f_i)?;
        for r in 0..m {
            if gate_row {
                check_rc("rows shexp gate_inp", elementwise::laiath_sigmoid(
                    s.logits.as_ptr().add(r * router_rows as usize + s.n_experts), s.sh_s.as_mut_ptr().add(r), 1))?;
            } else {
                check_rc("rows shexp gate_inp", elementwise::laiath_dot_sigmoid(
                    moe.gate_inp_shexp.as_ptr(), x.add(r * s.hidden), s.sh_s.as_mut_ptr().add(r), h_i))?;
            }
        }
        check_rc("rows shexp scaled_add", elementwise::laiath_scaled_add_ptr_m(
            out, s.sh_o.as_ptr(), s.sh_s.as_ptr(), m_i, h_i))?;
    }
    Ok(())
}

/// `LAIATH_TOPK_K_MAX` of the device top-k kernel (element_wise.cpp): k outside [1, 16] returns -4.
const LAIATH_TOPK_K_MAX: usize = 16;

/// Device scratch of one MoE prefill chunk (m rows, WP6c). The caller owns the slot.
pub struct Qwen4ExpMoePrefillScratch {
    pub logits: DeviceBuffer<f32>,
    /// Device top-k of the router rows, `[m_cap * k]` i32 expert ids (t-major) and f32 softmax weights.
    pub topk_idx: DeviceBuffer<i32>,
    pub topk_w: DeviceBuffer<f32>,
    /// Packed `[gate ptrs | up ptrs | down ptrs | w]` over `m * k` pair slots, `28 * m_cap * k` bytes.
    pub packed: DeviceBuffer<u8>,
    /// `{p, t, p, 1}` per pair slot, `4 * m * k` i32 (depends on m: uploaded per call).
    pub chunks: DeviceBuffer<i32>,
    /// K2 output, `m * k` x ffn.
    pub gu: DeviceBuffer<f32>,
    /// K1 output, `m * k` x hidden.
    pub down: DeviceBuffer<f32>,
    pub sh_g: DeviceBuffer<f32>,
    pub sh_u: DeviceBuffer<f32>,
    pub sh_o: DeviceBuffer<f32>,
    pub sh_s: DeviceBuffer<f32>,
    /// KD-6: bf16 copy of the chunk activations, `m_cap * hidden`.
    pub x_bf16: DeviceBuffer<u16>,
    /// KD-6: bf16 swiglu output, `mk * ffn`.
    pub gu_bf16: DeviceBuffer<u16>,
    /// KD-6 meta: D3 (one H2D per chunk-layer), layout of `pack_kd6_meta`, capacity `kd6_meta_capacity`.
    pub meta: DeviceBuffer<u8>,
    pub n_experts: usize,
    pub k: usize,
    pub ffn: usize,
    pub hidden: usize,
    pub m_cap: usize,
    /// WP9: device address of the donor union `gu`, `down`, `gu_bf16` are views of; 0 = owned buffers.
    pub donor_base: usize,
    /// C-B2: two device staging sets (device addresses), each `PREFILL_STAGING_SLOTS * staging_rec` bytes;
    /// 0 = not allocated. Allocated once (`ensure_staging`), freed in `Drop`.
    pub(crate) staging: [usize; 2],
    staging_rec: usize,
    staging_failed: bool,
    /// Group size G (<= `PREFILL_STAGING_SLOTS`); tests lower it.
    pub(crate) group: usize,
    /// Preload state of the layer whose mixer is running (C-B3 step 0), consumed by that layer's `moe_prefill`.
    pub(crate) preload: Option<PreloadState>,
    /// Gather counters summed over the layers of one call, printed by `echo_prefill_gather`.
    pub(crate) stats: GatherStats,
    /// WP-S1q40 (diag only, empty otherwise): per layer of the current call `[entries, unique, vram, staged,
    /// zerocopy, h2d_bytes]`, indexed by layer; printed and cleared by `echo_prefill_gather`.
    layer_pf: Vec<[usize; 8]>,
    /// WP-S1q42 (diag only, idle unless `LAIATH_Q4E_PF_LAYER_MS=1`): host-time stamps of the current call.
    pf_ms: PfMs,
    /// WP11: host microseconds spent in `build_prefill_plan` over the layer passes of one call (`take_plan_us`).
    plan_us: u64,
    /// WP20: pinned host buffer the layer pass packs every group's KD-6 meta (and the pair weights) into, uploaded
    /// once per pass; `None` = allocation failed (per-group fallback).
    meta_pin: Option<laiath_kernels::gpu::HostBuffer>,
    /// WP20 WAR rule: the async copies out of `meta_pin` may still be in flight (cleared after a blocking readback).
    pub(crate) meta_copy_pending: bool,
    /// WP-PF8 (L2-2): engine of the staged H2D copies; resolved at the first `ensure_staging` (tests set it per arm).
    pub(crate) staging_engine: Option<StagingEngine>,
}

/// WP-PF8 (L2-2): where the staged expert H2D copies run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StagingEngine {
    /// Today's `g_copy_queue` + per-group `Sync` schedule; reason = `env` / `no_copy_ordinal` / `init_failed`.
    CopyQueue(&'static str),
    /// The copy-only (BCS) queue; `device_wait` = copy g+2 waits on GEMM g on the device (no per-group sync).
    Bcs { device_wait: bool },
}

/// WP-PF8 Step 0 (`kd/PF8-design.md` §0): U2 `PF8-ORDER runs=8 mismatches=0`, so the BCS copy honours the
/// cross-queue barrier and mode c (device wait) is built.
const PF8_DEVICE_WAIT: bool = true;

/// Once per process: `LAIATH_QWEN4EXP_PREFILL_BCS` default 0; `=1` opts in. Unset, any other value or a
/// failed BCS init keeps today's copy queue.
fn resolve_staging_engine() -> StagingEngine {
    static V: std::sync::OnceLock<StagingEngine> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let env_off = !std::env::var("LAIATH_QWEN4EXP_PREFILL_BCS").ok().is_some_and(|v| v.trim() == "1");
        let (eng, engines) = if env_off {
            (StagingEngine::CopyQueue("env"), None)
        } else {
            match laiath_kernels::gpu::prefill_bcs_init() {
                Ok(b) => (StagingEngine::Bcs { device_wait: PF8_DEVICE_WAIT }, Some(b.engines)),
                Err(-1) => (StagingEngine::CopyQueue("no_copy_ordinal"), None),
                Err(_) => (StagingEngine::CopyQueue("init_failed"), None),
            }
        };
        let (name, dw, reason) = match eng {
            StagingEngine::Bcs { device_wait } => ("bcs", device_wait, "ok"),
            StagingEngine::CopyQueue(r) => ("copy_queue", false, r),
        };
        eprintln!(
            "[qwen4exp_moe] prefill staging engine={name} device_wait={} engines={} reason={reason}",
            dw as u8,
            engines.map_or("-".to_string(), |n| n.to_string())
        );
        eng
    })
}

/// WP20: slack on `meta` for the 8 B alignment padding between regions and the per-group tile round-up.
pub(crate) const KD6_META_SLACK: usize = 65536;

/// Staging slots (experts) per set: G <= 32.
pub(crate) const PREFILL_STAGING_SLOTS: usize = 32;

/// Default floor on `m` for the routing-free preload.
const PRELOAD_MIN_M_DEFAULT: usize = 256;

/// Preload of one layer: the snapshot taken before the mixer (pins stay held until the layer's MoE ends)
/// and the host-tier experts already copied into sets 0 and 1.
pub(crate) struct PreloadState {
    layer: usize,
    g: usize,
    /// Experts copied, in index order: chunk c (`g` each) went to set c, slot = position in the chunk.
    ids: Vec<usize>,
    /// Per expert id: (is_vram, record base address).
    src: Vec<(bool, usize)>,
}

/// `[q4e_prefill_layer] call=<n> ent=[..] uniq=[..] vram=[..] staged=[..] zerocopy=[..] bytes=[..] evram=[..] emiss=[..]`
/// (WP-S1q40/S1q48, diag only): per-layer arrays of one prefill call (rows = `[entries, unique, vram, staged,
/// zerocopy, h2d_bytes, entries_resident, entries_not_resident]`; `vram`/`staged` count unique experts, `evram`/`emiss`
/// count token-expert entries).
fn prefill_layer_line(call: usize, rows: &[[usize; 8]]) -> String {
    let arr = |i: usize| format!("[{}]", rows.iter().map(|r| r[i].to_string()).collect::<Vec<_>>().join(","));
    format!(
        "[q4e_prefill_layer] call={call} ent={} uniq={} vram={} staged={} zerocopy={} bytes={} evram={} emiss={}",
        arr(0), arr(1), arr(2), arr(3), arr(4), arr(5), arr(6), arr(7)
    )
}

/// WP-S1q48 (diag only): entries (token-expert pairs) whose expert is resident in the layer snapshot `src`, and the rest.
fn classify_entries(slot_expert: &[usize], src: &[(bool, usize)]) -> (usize, usize) {
    let evram = slot_expert.iter().filter(|&&e| src[e].0).count();
    (evram, slot_expert.len() - evram)
}

/// `LAIATH_Q4E_PF_LAYER_MS=1` (diag only, WP-S1q42): per-layer host milliseconds of the prefill MoE. Read once;
/// always false without the `diagnostics` feature, and no clock is read while false.
fn pf_ms_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4E_PF_LAYER_MS").ok().as_deref() == Some("1"))
}

fn dur_ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// WP-S1q42 (diag only): host stamps (submit side, no device sync added) of one prefill call.
#[derive(Default)]
struct PfMs {
    /// Per layer `[route, stage, compute, total]` ms; printed and cleared by `echo_prefill_gather`.
    rows: Vec<[f64; 6]>,
    /// First stamp of the call (`moe_prefill_preload` or `moe_prefill` of the first layer).
    call_t0: Option<std::time::Instant>,
    /// Rows of the MoE chunk (constant over the layers of one call).
    m: usize,
    /// Transients of the layer in flight, moved into `rows` by `moe_prefill`.
    preload: f64,
    route: f64,
    stage: f64,
    compute: f64,
    /// WP-S1q57: sync span before the router, and router-to-end-of-route span (both after a diag-only sync).
    pre_router: f64,
    router: f64,
}

/// `[q4e_prefill_layer_ms] call=<n> route=[..] stage=[..] compute=[..] total=[..] pre_router_ms=[..] router_ms=[..]`
/// (WP-S1q42, diag only): per-layer host milliseconds (3 decimals) of one prefill call, rows =
/// `[route, stage, compute, total, pre_router, router]`. WP-S1q57: the last two fields come from a sync added
/// before the router, so the totals of a run with this timer on are not production totals.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn prefill_layer_ms_line(call: usize, rows: &[[f64; 6]]) -> String {
    let arr = |i: usize| format!("[{}]", rows.iter().map(|r| format!("{:.3}", r[i])).collect::<Vec<_>>().join(","));
    format!(
        "[q4e_prefill_layer_ms] call={call} route={} stage={} compute={} total={} pre_router_ms={} router_ms={}",
        arr(0),
        arr(1),
        arr(2),
        arr(3),
        arr(4),
        arr(5)
    )
}

/// `[q4e_prefill_call_ms] call=<n> m=<tokens> total=<f>` (WP-S1q42, diag only).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn prefill_call_ms_line(call: usize, m: usize, total: f64) -> String {
    format!("[q4e_prefill_call_ms] call={call} m={m} total={total:.3}")
}

#[derive(Default, Clone, Copy)]
pub(crate) struct GatherStats {
    pub(crate) layers: usize,
    pub(crate) vram: usize,
    pub(crate) staged: usize,
    pub(crate) zerocopy: usize,
    pub(crate) groups: usize,
    pub(crate) preload: usize,
    pub(crate) h2d_bytes: usize,
    /// Layer passes whose group metas went up in one packed upload / through the per-group fallback (WP20).
    pub(crate) meta_packed: usize,
    pub(crate) meta_fallback: usize,
}

impl Drop for Qwen4ExpMoePrefillScratch {
    fn drop(&mut self) {
        if self.meta_copy_pending {
            // The pinned buffer is freed after this: let in-flight async copies out of it finish.
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        }
        for p in self.staging {
            if p != 0 {
                laiath_kernels::gpu::raw_free_tracked(p as *mut u8, PREFILL_STAGING_SLOTS * self.staging_rec);
            }
        }
    }
}

impl Qwen4ExpMoePrefillScratch {
    /// Allocate the two staging sets for records of `rec` bytes once (grows when `rec` grows). `false` =
    /// allocation failed: the caller reads host-tier experts zero-copy and counts them.
    pub(crate) fn ensure_staging(&mut self, rec: usize) -> bool {
        if self.staging_failed {
            return false;
        }
        if self.staging_engine.is_none() {
            self.staging_engine = Some(resolve_staging_engine());
        }
        if self.staging[0] != 0 && self.staging_rec >= rec {
            return true;
        }
        for p in std::mem::take(&mut self.staging) {
            if p != 0 {
                laiath_kernels::gpu::raw_free_tracked(p as *mut u8, PREFILL_STAGING_SLOTS * self.staging_rec);
            }
        }
        let bytes = PREFILL_STAGING_SLOTS * rec;
        let a = laiath_kernels::gpu::raw_malloc_device_only(bytes);
        let b = laiath_kernels::gpu::raw_malloc_device_only(bytes);
        if a.is_null() || b.is_null() {
            for p in [a, b] {
                if !p.is_null() {
                    laiath_kernels::gpu::raw_free_tracked(p, bytes);
                }
            }
            self.staging_failed = true;
            eprintln!("[qwen4exp_moe] prefill staging alloc failed ({} bytes x2): host-tier experts read zero-copy", bytes);
            return false;
        }
        self.staging = [a as usize, b as usize];
        self.staging_rec = rec;
        true
    }

    /// Print the per-call gather echo (summed over layers) and reset the counters.
    pub(crate) fn echo_prefill_gather(&mut self) {
        let st = std::mem::take(&mut self.stats);
        let layer_pf = std::mem::take(&mut self.layer_pf);
        let pf_ms = std::mem::take(&mut self.pf_ms);
        // Call span end: the last layer's MoE has returned (its combine ended with `gpu.sync()`); the head is excluded.
        let call_ms = pf_ms.call_t0.map(|t| dur_ms(t.elapsed()));
        if st.layers == 0 {
            return;
        }
        if laiath_diag::ENABLED && (!layer_pf.is_empty() || !pf_ms.rows.is_empty()) {
            static CALL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let call = CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !layer_pf.is_empty() {
                eprintln!("{}", prefill_layer_line(call, &layer_pf));
            }
            if !pf_ms.rows.is_empty() {
                eprintln!("{}", prefill_layer_ms_line(call, &pf_ms.rows));
                if let Some(t) = call_ms {
                    eprintln!("{}", prefill_call_ms_line(call, pf_ms.m, t));
                }
            }
        }
        eprintln!(
            "[qwen4exp_moe] prefill gather vram={} staged={} zerocopy={} groups={} preload={} h2d_bytes={} meta_packed={} meta_fallback={}",
            st.vram, st.staged, st.zerocopy, st.groups, st.preload, st.h2d_bytes, st.meta_packed, st.meta_fallback
        );
    }

    /// `donor` = `Some((union, layout))`: `gu`, `down`, `gu_bf16` are non-owning views at the phase-B offsets of
    /// `layout` (WP9, C-B5); `None`: owned buffers.
    pub(crate) fn alloc(
        gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize, m_cap: usize,
        donor: Option<(&DeviceBuffer<u8>, &PfUnion)>,
    ) -> Result<Self> {
        anyhow::ensure!(
            k >= 1 && k <= LAIATH_TOPK_K_MAX,
            "qwen4exp prefill: n_experts_used {k} outside the device top-k range [1, {LAIATH_TOPK_K_MAX}]"
        );
        let mk = m_cap * k;
        let (gu, down, gu_bf16, donor_base) = match donor {
            Some((u, l)) => (
                union_view::<f32>(u, l.gu, mk * ffn)?,
                union_view::<f32>(u, l.down, mk * hidden)?,
                union_view::<u16>(u, l.gu_bf16, mk * ffn)?,
                u.as_ptr() as usize,
            ),
            None => (
                gpu.alloc::<f32>(mk * ffn)?,
                gpu.alloc::<f32>(mk * hidden)?,
                gpu.alloc::<u16>(mk * ffn)?,
                0,
            ),
        };
        Ok(Self {
            logits: gpu.alloc::<f32>(m_cap * n_experts)?,
            topk_idx: gpu.alloc::<i32>(mk)?,
            topk_w: gpu.alloc::<f32>(mk)?,
            packed: gpu.alloc::<u8>(28 * mk)?,
            chunks: gpu.alloc::<i32>(4 * mk)?,
            gu,
            down,
            sh_g: gpu.alloc::<f32>(m_cap * ffn)?,
            sh_u: gpu.alloc::<f32>(m_cap * ffn)?,
            sh_o: gpu.alloc::<f32>(m_cap * hidden)?,
            sh_s: gpu.alloc::<f32>(m_cap)?,
            x_bf16: gpu.alloc::<u16>(m_cap * hidden)?,
            gu_bf16,
            meta: gpu.alloc::<u8>(kd6_meta_capacity(n_experts, mk) + KD6_META_SLACK)?,
            n_experts,
            k,
            ffn,
            hidden,
            m_cap,
            donor_base,
            staging: [0; 2],
            staging_rec: 0,
            staging_failed: false,
            group: PREFILL_STAGING_SLOTS,
            preload: None,
            stats: GatherStats::default(),
            layer_pf: Vec::new(),
            pf_ms: PfMs::default(),
            plan_us: 0,
            meta_pin: laiath_kernels::gpu::HostBuffer::new(kd6_meta_capacity(n_experts, mk) + KD6_META_SLACK + 4 * mk)
                .ok(),
            meta_copy_pending: false,
            staging_engine: None,
        })
    }

    /// Plan-builder microseconds summed since the last call; resets the counter.
    pub(crate) fn take_plan_us(&mut self) -> u64 {
        std::mem::take(&mut self.plan_us)
    }

    /// Allocate on first use; re-allocate when a dimension differs or `m_cap` grows.
    pub fn ensure(
        slot: &mut Option<Self>, gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize,
        m_cap: usize, donor: Option<(&DeviceBuffer<u8>, &PfUnion)>,
    ) -> Result<()> {
        let want_base = donor.map_or(0, |(u, _)| u.as_ptr() as usize);
        if slot.as_ref().is_some_and(|s| {
            s.n_experts == n_experts
                && s.k == k
                && s.ffn == ffn
                && s.hidden == hidden
                && s.m_cap >= m_cap
                && s.donor_base == want_base
        }) {
            return Ok(());
        }
        *slot = Some(Self::alloc(gpu, n_experts, k, ffn, hidden, m_cap, donor)?);
        Ok(())
    }
}

/// Pair layout of a prefill chunk. `routes` = `route_top_k` per row in row order. Returns
/// (unique experts in first-seen order over j-major pairs, expert id per pair slot `p = j*m + t`,
/// weight per pair slot).
#[cfg_attr(not(test), allow(dead_code))] // WP11: `build_prefill_plan` replaced the call site; kept as the U1 reference
pub(crate) fn pair_layout(
    routes: &[(Vec<usize>, Vec<f32>)], k: usize,
) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let m = routes.len();
    let mut unique: Vec<usize> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut slot_expert = Vec::with_capacity(m * k);
    let mut slot_w = Vec::with_capacity(m * k);
    for j in 0..k {
        for (sel, wts) in routes {
            let e = sel[j];
            if seen.insert(e) {
                unique.push(e);
            }
            slot_expert.push(e);
            slot_w.push(wts[j]);
        }
    }
    (unique, slot_expert, slot_w)
}

/// P1: selection histogram of a plan's `slot_expert` as `(expert, count)` for every expert with count > 0
/// (ascending id). An id >= `n_experts` is skipped (the plan already validates ids, so no debug_assert here: U1 feeds an out-of-range id on purpose).
fn tally_heat(slot_expert: &[usize], n_experts: usize) -> Vec<(usize, u64)> {
    let mut counts = vec![0u64; n_experts];
    for &e in slot_expert {
        if e < n_experts {
            counts[e] += 1;
        }
    }
    counts.into_iter().enumerate().filter(|&(_, c)| c > 0).collect()
}

/// WP11 plan builder: the routing + pair layout of a chunk in one pass over the readback logits
/// (`m x n_experts`, row-major). Returns exactly what `route_top_k` per row + `pair_layout` return (DA-31):
/// k-slot insertion top-k instead of a full sort per row (ties to the lower index), flat weight/expert
/// arrays, and a flat `seen` table instead of a HashSet. A row holding a NaN takes the reference
/// `route_top_k` (its sort treats NaN as equal to everything, which the insertion scan does not model).
/// Test oracle only (`#[cfg(test)]`): the runtime route is the device top-k + `build_prefill_plan_from_topk`.
#[cfg(test)]
pub(crate) fn build_prefill_plan(
    logits: &[f32], m: usize, n_experts: usize, k: usize,
) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    build_prefill_plan_rows(logits, m, n_experts, k, PREFILL_PLAN_THREAD_ROWS)
}

/// PF9: rows per worker thread of the plan's top-k pass in the test oracle (0 = serial).
#[cfg(test)]
const PREFILL_PLAN_THREAD_ROWS: usize = 256;

/// Top-k + softmax of the rows `row0 ..` covered by `sel` / `wts` (`k` slots per row); one `top` scratch per call.
#[cfg(test)]
fn plan_rows(logits: &[f32], n_experts: usize, k: usize, row0: usize, sel: &mut [usize], wts: &mut [f32]) {
    let mut top: Vec<(f32, usize)> = vec![(0.0, 0); k];
    for (r, (s_row, w_row)) in sel.chunks_mut(k).zip(wts.chunks_mut(k)).enumerate() {
        let t = row0 + r;
        let row = &logits[t * n_experts..(t + 1) * n_experts];
        let mut cnt = 0usize;
        let mut nan = false;
        for (i, &v) in row.iter().enumerate() {
            if v.is_nan() {
                nan = true;
                break;
            }
            if cnt == k && !(v > top[k - 1].0) {
                continue;
            }
            if cnt < k {
                cnt += 1;
            }
            let mut pos = cnt - 1;
            while pos > 0 && v > top[pos - 1].0 {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = (v, i);
        }
        if nan {
            let (o, w) = route_top_k(row, k);
            s_row.copy_from_slice(&o);
            w_row.copy_from_slice(&w);
            continue;
        }
        let max = top[0].0;
        let mut sum = 0f32;
        for j in 0..k {
            s_row[j] = top[j].1;
            w_row[j] = (top[j].0 - max).exp();
            sum += w_row[j];
        }
        if sum > 0.0 {
            for v in w_row.iter_mut() {
                *v /= sum;
            }
        }
    }
}

/// `build_prefill_plan` with an explicit row threshold: threads = min(cores, m / thread_rows); 0 = serial.
#[cfg(test)]
fn build_prefill_plan_rows(
    logits: &[f32], m: usize, n_experts: usize, k: usize, thread_rows: usize,
) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    assert!(k >= 1 && k <= n_experts && logits.len() >= m * n_experts);
    let mut sel = vec![0usize; m * k];
    let mut wts = vec![0f32; m * k];
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = if thread_rows == 0 { 1 } else { cores.min(m / thread_rows) };
    if threads <= 1 {
        plan_rows(logits, n_experts, k, 0, &mut sel, &mut wts);
    } else {
        let rows_per = m.div_ceil(threads);
        std::thread::scope(|sc| {
            for (ci, (s_ch, w_ch)) in sel.chunks_mut(rows_per * k).zip(wts.chunks_mut(rows_per * k)).enumerate() {
                sc.spawn(move || plan_rows(logits, n_experts, k, ci * rows_per, s_ch, w_ch));
            }
        });
    }
    let ids: Vec<i32> = sel.iter().map(|&e| e as i32).collect();
    build_prefill_plan_from_topk(&ids, &wts, m, n_experts, k).expect("test-only plan from in-range host ids")
}

/// The plan from the device top-k rows (`ids` / `w`: `[m, k]` row-major, t-major, as `laiath_top_k_softmax_rows`
/// writes them): the j-major slot layout, `unique` = experts in first-seen order over that walk.
pub(crate) fn build_prefill_plan_from_topk(
    ids: &[i32], w: &[f32], m: usize, n_experts: usize, k: usize,
) -> anyhow::Result<(Vec<usize>, Vec<usize>, Vec<f32>)> {
    anyhow::ensure!(
        k >= 1 && ids.len() >= m * k && w.len() >= m * k,
        "device top-k readback too short: k={k} m={m} ids={} w={}",
        ids.len(),
        w.len()
    );
    let mut unique: Vec<usize> = Vec::new();
    let mut seen = vec![false; n_experts];
    let mut slot_expert = Vec::with_capacity(m * k);
    let mut slot_w = Vec::with_capacity(m * k);
    for j in 0..k {
        for t in 0..m {
            let p = t * k + j;
            let id = ids[p];
            anyhow::ensure!(
                id >= 0 && (id as usize) < n_experts,
                "device top-k id {id} at slot {p} outside [0, {n_experts})"
            );
            let e = id as usize;
            if !seen[e] {
                seen[e] = true;
                unique.push(e);
            }
            slot_expert.push(e);
            slot_w.push(w[t * k + j]);
        }
    }
    Ok((unique, slot_expert, slot_w))
}

/// The HEAD plan builder (`route_top_k` per row + `pair_layout`): reference of `build_prefill_plan` (U1).
#[cfg(test)]
fn build_prefill_plan_reference(
    logits: &[f32], m: usize, n_experts: usize, k: usize,
) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let routes: Vec<(Vec<usize>, Vec<f32>)> =
        (0..m).map(|t| route_top_k(&logits[t * n_experts..(t + 1) * n_experts], k)).collect();
    pair_layout(&routes, k)
}

/// KD-6 branch choice: `m > 1` runs the sorted-pair DPAS tiles, a 1-row chunk keeps the grouped GEMV path.
pub(crate) fn kd6_prefill_uses_dpas(m: usize) -> bool {
    m > 1
}

/// Preload only where the DPAS path consumes it (the GEMV path never depends on the staged copies).
fn preload_applies(m: usize, min_m: usize) -> bool {
    m >= min_m && kd6_prefill_uses_dpas(m)
}

/// Host tile split of KD-6 (§4).
pub(crate) const KD6_TILE: usize = 64;

/// Byte capacity of the `meta` buffer: `24 * n_experts + 4 * mk + 8 + 12 * max_tiles + 8 * mk`,
/// `max_tiles = n_experts + ceil(mk / 64)`.
fn kd6_meta_capacity(n_experts: usize, mk: usize) -> usize {
    let max_tiles = n_experts + mk.div_ceil(KD6_TILE);
    24 * n_experts + 4 * mk + 8 + 12 * max_tiles + 8 * mk
}

/// Expert-sorted tile layout of one chunk.
#[derive(Debug, PartialEq)]
pub(crate) struct Kd6Layout {
    /// `{slot, start, nt}` per tile, flattened.
    pub(crate) tiles: Vec<i32>,
    /// Row of x per sorted pair (`p % m`).
    pub(crate) tok_idx: Vec<i32>,
    /// Row of `down` per sorted pair (`p`, j-major).
    pub(crate) out_idx: Vec<i32>,
}

/// Stable counting sort of the pair slots by expert slot (index in `unique`), then 64-pair tiles per slot.
/// Only the pairs whose expert is in `unique` take part (a staged group covers a subset of the
/// experts); `out_idx` keeps the global pair index `p`, so groups write disjoint rows (C-B2).
pub(crate) fn kd6_layout(unique: &[usize], slot_expert: &[usize], m: usize) -> Kd6Layout {
    let slot_of: std::collections::HashMap<usize, usize> =
        unique.iter().enumerate().map(|(i, &e)| (e, i)).collect();
    let n_u = unique.len();
    let mut counts = vec![0usize; n_u];
    let member_p: Vec<usize> = (0..slot_expert.len()).filter(|&p| slot_of.contains_key(&slot_expert[p])).collect();
    let pair_slot: Vec<usize> = member_p.iter().map(|&p| slot_of[&slot_expert[p]]).collect();
    for &s in &pair_slot {
        counts[s] += 1;
    }
    let mut starts = vec![0usize; n_u];
    let mut acc = 0usize;
    for s in 0..n_u {
        starts[s] = acc;
        acc += counts[s];
    }
    let mut fill = starts.clone();
    let mut order = vec![0usize; pair_slot.len()];
    for (i, &s) in pair_slot.iter().enumerate() {
        order[fill[s]] = member_p[i];
        fill[s] += 1;
    }
    let mut tiles = Vec::new();
    for s in 0..n_u {
        let mut c = 0;
        while c < counts[s] {
            let nt = (counts[s] - c).min(KD6_TILE);
            tiles.extend_from_slice(&[s as i32, (starts[s] + c) as i32, nt as i32]);
            c += KD6_TILE;
        }
    }
    Kd6Layout {
        tiles,
        tok_idx: order.iter().map(|&p| (p % m) as i32).collect(),
        out_idx: order.iter().map(|&p| p as i32).collect(),
    }
}

/// PF9: the layouts of all `groups` (member expert lists) of one layer pass from one stable bucket of the pair
/// slots by expert id; element-wise equal to `groups.map(|g| kd6_layout(g, slot_expert, m))`.
pub(crate) fn kd6_layouts_bucketed(unique: &[usize], slot_expert: &[usize], m: usize, groups: &[Vec<usize>]) -> Vec<Kd6Layout> {
    let n_e = unique.iter().chain(slot_expert.iter()).copied().max().map_or(0, |e| e + 1);
    let mut starts = vec![0usize; n_e + 1];
    for &e in slot_expert {
        starts[e + 1] += 1;
    }
    for e in 0..n_e {
        starts[e + 1] += starts[e];
    }
    let mut fill = starts.clone();
    let mut bucket = vec![0u32; slot_expert.len()];
    for (p, &e) in slot_expert.iter().enumerate() {
        bucket[fill[e]] = p as u32;
        fill[e] += 1;
    }
    groups
        .iter()
        .map(|members| {
            let mut tiles = Vec::new();
            let mut tok_idx = Vec::new();
            let mut out_idx = Vec::new();
            for (s, &e) in members.iter().enumerate() {
                let pairs: &[u32] = if e < n_e { &bucket[starts[e]..starts[e + 1]] } else { &[] };
                let base = out_idx.len();
                let mut c = 0;
                while c < pairs.len() {
                    let nt = (pairs.len() - c).min(KD6_TILE);
                    tiles.extend_from_slice(&[s as i32, (base + c) as i32, nt as i32]);
                    c += KD6_TILE;
                }
                for &p in pairs {
                    tok_idx.push((p as usize % m) as i32);
                    out_idx.push(p as i32);
                }
            }
            Kd6Layout { tiles, tok_idx, out_idx }
        })
        .collect()
}

/// Byte offsets of the sections of the KD-6 meta staging buffer.
#[derive(Debug, PartialEq)]
pub(crate) struct Kd6Offsets {
    pub(crate) gate: usize,
    pub(crate) up: usize,
    pub(crate) down: usize,
    pub(crate) w: usize,
    pub(crate) tiles: usize,
    pub(crate) tok_idx: usize,
    pub(crate) out_idx: usize,
    pub(crate) len: usize,
}

/// `[gate n_u u64 | up n_u u64 | down n_u u64 | w mk f32 | pad to 8 | tiles 3*n_tiles i32 | tok_idx mk i32 | out_idx mk i32]`.
fn pack_kd6_meta(
    gate: &[u64], up: &[u64], down: &[u64], w: &[f32], lay: &Kd6Layout,
) -> (Vec<u8>, Kd6Offsets) {
    let n_u = gate.len();
    // `w` is the full pair weights, or empty for a staged group (its weights live in `s.packed`);
    // the pair arrays have the layout's own length.
    let mk = lay.tok_idx.len();
    debug_assert!(up.len() == n_u && down.len() == n_u);
    debug_assert!(lay.out_idx.len() == mk && (w.is_empty() || w.len() == mk));
    let w_off = 24 * n_u;
    let tiles_off = (w_off + 4 * w.len()).div_ceil(8) * 8;
    let tok_off = tiles_off + 4 * lay.tiles.len();
    let out_off = tok_off + 4 * mk;
    let len = out_off + 4 * mk;
    let mut v = Vec::with_capacity(len);
    for p in [gate, up, down] {
        for x in p {
            v.extend_from_slice(&x.to_ne_bytes());
        }
    }
    for x in w {
        v.extend_from_slice(&x.to_ne_bytes());
    }
    v.resize(tiles_off, 0);
    for x in lay.tiles.iter().chain(&lay.tok_idx).chain(&lay.out_idx) {
        v.extend_from_slice(&x.to_ne_bytes());
    }
    debug_assert_eq!(v.len(), len);
    let offs = Kd6Offsets {
        gate: 0,
        up: 8 * n_u,
        down: 16 * n_u,
        w: w_off,
        tiles: tiles_off,
        tok_idx: tok_off,
        out_idx: out_off,
        len,
    };
    (v, offs)
}

/// Inputs of one KD-6 group meta: record plane addresses per member and the tile layout.
pub(crate) struct Kd6Spec {
    pub(crate) gate: Vec<u64>,
    pub(crate) up: Vec<u64>,
    pub(crate) down: Vec<u64>,
    pub(crate) lay: Kd6Layout,
}

/// Meta inputs of a group (`members` = (expert, record base address)); `None` when the group has no tiles.
fn kd6_spec(members: &[(usize, u64)], offs: [u64; 3], slot_expert: &[usize], m: usize) -> Option<Kd6Spec> {
    let unique: Vec<usize> = members.iter().map(|&(e, _)| e).collect();
    let lay = kd6_layout(&unique, slot_expert, m);
    if lay.tiles.is_empty() {
        return None;
    }
    let plane = |o: u64| -> Vec<u64> { members.iter().map(|&(_, b)| b + o).collect() };
    Some(Kd6Spec { gate: plane(offs[0]), up: plane(offs[1]), down: plane(offs[2]), lay })
}

/// All group metas of one layer pass packed back to back (WP20): `buf[..meta_len]` goes to `s.meta`,
/// `buf[w_off..]` (the pair weights) to `s.packed`.
struct Kd6Packed {
    buf: Vec<u8>,
    /// Per spec: (byte offset of its region in `buf`, its section offsets), `None` for a skipped group.
    regions: Vec<Option<(usize, Kd6Offsets)>>,
    meta_len: usize,
    w_off: usize,
}

/// Pack `specs` (each at an 8 B aligned offset) then `w_bytes` at the tail. `None` (fallback) when the metas
/// exceed `meta_cap` or the whole pack exceeds `total_cap`.
pub(crate) fn pack_kd6_regions(specs: &[Option<Kd6Spec>], w_bytes: &[u8], meta_cap: usize, total_cap: usize) -> Option<Kd6Packed> {
    let mut buf: Vec<u8> = Vec::new();
    let mut regions = Vec::with_capacity(specs.len());
    for sp in specs {
        let Some(sp) = sp else {
            regions.push(None);
            continue;
        };
        let off = buf.len().div_ceil(8) * 8;
        let (bytes, offs) = pack_kd6_meta(&sp.gate, &sp.up, &sp.down, &[], &sp.lay);
        if off + bytes.len() > meta_cap {
            return None;
        }
        buf.resize(off, 0);
        buf.extend_from_slice(&bytes);
        regions.push(Some((off, offs)));
    }
    let meta_len = buf.len();
    let w_off = meta_len.div_ceil(8) * 8;
    if w_off + w_bytes.len() > total_cap {
        return None;
    }
    buf.resize(w_off, 0);
    buf.extend_from_slice(w_bytes);
    Some(Kd6Packed { buf, regions, meta_len, w_off })
}

// ---------------------------------------------------------------------------
// Table arm of prefill (C-B2, C-B3 rev. t103): Vram group in place, host-tier experts in groups of
// G <= 32 through two device staging sets, groups 0/1 preloaded before the layer's mixer.
// ---------------------------------------------------------------------------

/// `LAIATH_QWEN4EXP_PREFILL_PRELOAD_MIN_M` parse: a number is taken (`0` = always preload), unset or
/// junk gives the default 256.
fn parse_preload_min_m(v: Option<&str>) -> (usize, &'static str) {
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(n) => (n, "env"),
        None => (PRELOAD_MIN_M_DEFAULT, "default"),
    }
}

/// Floor on `m` for the preload. Source of the default (formula): a preloaded expert is useless when no
/// row routes to it; with `m` rows x k = 10 of E = 512 experts that probability is exp(-m*k/E), which is
/// <= 1% at m >= ln(100) * 512 / 10 = 236, so 256. Echoed once per boot.
pub(crate) fn preload_min_m() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let (n, src) = parse_preload_min_m(std::env::var("LAIATH_QWEN4EXP_PREFILL_PRELOAD_MIN_M").ok().as_deref());
        // The preload is consumed by the m >= 2 grouped GEMM only: clamp so it never overlaps m == 1.
        let n = n.max(2);
        eprintln!("[qwen4exp_moe] prefill preload min_m={n} source={src}");
        n
    })
}

/// C-B3 step 0: the routing-free preload set of a layer: the first `2 * g` host-tier expert ids (index
/// order), or none when `m < min_m`.
pub(crate) fn prefill_preload_plan(host_tier_ids: &[usize], g: usize, m: usize, min_m: usize) -> Vec<usize> {
    if m < min_m {
        return Vec::new();
    }
    host_tier_ids.iter().take(2 * g).copied().collect()
}

/// One staged group: the routed experts it computes, as (expert, slot in the group's staging set).
#[derive(Debug, Clone, PartialEq, Eq)]
struct StagedGroup {
    /// Copied before the mixer (groups 0 and 1 only); its slots are the position in the preload chunk.
    preloaded: bool,
    members: Vec<(usize, usize)>,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct GatherPlan {
    /// Vram and ZeroCopy experts, read in place: the first group.
    in_place: Vec<(usize, GatherSrc)>,
    groups: Vec<StagedGroup>,
}

use crate::model::expert_table::{plan_prefill_sources, GatherSrc};

/// Group the routed experts `unique` of one layer. `is_vram[e]` is the residency of expert `e`; `preload`
/// is the preloaded id list (empty = none: groups 0/1 are copied after the router); `stage_ok` false puts
/// every host-tier expert on the zero-copy path. A preloaded expert that is not routed has no member.
pub(crate) fn prefill_gather_groups(
    unique: &[usize], is_vram: &[bool], preload: &[usize], g: usize, stage_ok: bool,
) -> GatherPlan {
    let g = g.max(1);
    let mut routed: Vec<usize> = unique.to_vec();
    routed.sort_unstable();
    routed.dedup();
    let flags: Vec<bool> = routed.iter().map(|&e| is_vram[e]).collect();
    let srcs = plan_prefill_sources(&flags, if stage_ok { usize::MAX } else { 0 });
    let mut plan = GatherPlan::default();
    let mut host: Vec<usize> = Vec::new();
    for (&e, src) in routed.iter().zip(&srcs) {
        match src {
            GatherSrc::Staged(_) => host.push(e),
            other => plan.in_place.push((e, *other)),
        }
    }
    let mut rest: &[usize] = &host;
    let rest_owned: Vec<usize>;
    if !preload.is_empty() {
        for c in 0..2 {
            let lo = (c * g).min(preload.len());
            let hi = ((c + 1) * g).min(preload.len());
            let members = preload[lo..hi]
                .iter()
                .enumerate()
                .filter(|(_, e)| host.binary_search(*e).is_ok())
                .map(|(slot, &e)| (e, slot))
                .collect();
            plan.groups.push(StagedGroup { preloaded: true, members });
        }
        let pre: std::collections::HashSet<usize> = preload.iter().take(2 * g).copied().collect();
        rest_owned = host.iter().copied().filter(|e| !pre.contains(e)).collect();
        rest = &rest_owned;
    }
    for chunk in rest.chunks(g) {
        plan.groups.push(StagedGroup {
            preloaded: false,
            members: chunk.iter().enumerate().map(|(slot, &e)| (e, slot)).collect(),
        });
    }
    plan
}

/// Enqueue the H2D copy of one expert record into slot `slot` of the staging set at `set_base` on `eng`
/// (unset = the copy queue). `after_compute` (BCS only): the copy device-waits on every compute command
/// enqueued so far (WP-PF8 L2-4 (i), the WAR guard of the set it overwrites).
pub(crate) fn enqueue_staged_copy(
    eng: Option<StagingEngine>, after_compute: bool, set_base: usize, slot: usize, src_addr: usize, rec: usize,
) -> Result<()> {
    let dst = (set_base + slot * rec) as *mut u8;
    let rc = match eng {
        Some(StagingEngine::Bcs { .. }) => {
            laiath_kernels::gpu::raw_memcpy_h2d_bcs(dst, src_addr as *const u8, rec, after_compute)
        }
        _ => laiath_kernels::gpu::raw_memcpy_h2d_copy_queue(dst, src_addr as *const u8, rec),
    };
    check_rc("staging h2d", rc)
}

/// Per-layer source view of the table arm: record base per expert id and the plane offsets in a record.
pub(crate) struct TableGather<'a> {
    /// (is_vram, record base address) per expert id.
    pub(crate) src: &'a [(bool, usize)],
    pub(crate) offs: [u64; 3],
    pub(crate) rec: usize,
}

/// One KD-6 GEMM over a group (fallback path): uploads its own meta to the start of `s.meta` (blocking).
/// `members` = (expert, record base address).
fn run_kd6_group(
    s: &mut Qwen4ExpMoePrefillScratch, m: usize, gate_dtype: u32, offs: [u64; 3], members: &[(usize, u64)],
    slot_expert: &[usize],
) -> Result<()> {
    let Some(sp) = kd6_spec(members, offs, slot_expert, m) else {
        return Ok(());
    };
    let (meta_h, off) = pack_kd6_meta(&sp.gate, &sp.up, &sp.down, &[], &sp.lay);
    s.meta.copy_from_host(&meta_h)?;
    let mp = s.meta.as_ptr() as *const u8;
    launch_kd6(s, gate_dtype, sp.lay.tiles.len() / 3, mp, &off)
}

/// The two KD-6 kernels of one group; `mp` = device base of the group's meta region, `off` its section offsets.
fn launch_kd6(
    s: &mut Qwen4ExpMoePrefillScratch, gate_dtype: u32, n_tiles: usize, mp: *const u8, off: &Kd6Offsets,
) -> Result<()> {
    let (h_i, f_i) = (s.hidden as i32, s.ffn as i32);
    let gate_d = unsafe { mp.add(off.gate) } as *const *const u8;
    let up_d = unsafe { mp.add(off.up) } as *const *const u8;
    let down_d = unsafe { mp.add(off.down) } as *const *const u8;
    let tiles_d = unsafe { mp.add(off.tiles) } as *const i32;
    let tok_d = unsafe { mp.add(off.tok_idx) } as *const i32;
    let out_d = unsafe { mp.add(off.out_idx) } as *const i32;
    check_rc("gate_up_swiglu dpas", unsafe {
        k2::laiath_esimd_moe_gate_up_swiglu_iq_dpas(
            gate_dtype as i32, gate_d, up_d, tiles_d, n_tiles as i32, tok_d, s.x_bf16.as_ptr(),
            s.gu_bf16.as_mut_ptr(), f_i, h_i,
        )
    })?;
    check_rc("down q2_0 dpas", unsafe {
        k1::laiath_esimd_moe_down_q2_0_dpas(
            down_d, tiles_d, n_tiles as i32, s.gu_bf16.as_ptr(), out_d, s.down.as_mut_ptr(), h_i, f_i,
        )
    })?;
    kernel_tier_once("moe_gate_up_prefill", lookup_quant(gate_dtype).name, "dpas");
    kernel_tier_once("moe_down_prefill", "Q2_0", "dpas");
    Ok(())
}

/// One step of the staged-group loop (executed in order by `prefill_dpas_groups`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StageOp {
    Copy(usize),
    /// WP-PF8 mode c: BCS copy of group g that device-waits on the compute enqueued so far (GEMM g-2).
    CopyAfterCompute(usize),
    InPlace,
    Sync,
    Depend,
    Gemm(usize),
}

/// C-B3 rev. t113 order for `n` staged groups. Each `Depend` drains every copy enqueued since the
/// previous one, so a depend follows only the copies the next GEMM reads: one before the loop (the
/// preload, or copies 0/1) and one per group for copy g+1, which ran during GEMM g.
/// `device_wait` (WP-PF8 L2-3, mode c): no per-group `Sync`; copy g+2 is a `CopyAfterCompute` enqueued after
/// the `Depend` of g+1 (so it never joins GEMM g+1's barrier). `false` = today's sequence.
fn staged_schedule(n: usize, copy01_after_router: bool, device_wait: bool) -> Vec<StageOp> {
    let mut ops = Vec::new();
    if copy01_after_router {
        ops.extend((0..n.min(2)).map(StageOp::Copy));
    }
    ops.push(StageOp::InPlace);
    if n > 0 {
        ops.push(StageOp::Depend);
    }
    for gi in 0..n {
        ops.push(StageOp::Gemm(gi));
        if !device_wait {
            ops.push(StageOp::Sync);
        }
        if gi + 1 < n {
            ops.push(StageOp::Depend);
        }
        if gi + 2 < n {
            ops.push(if device_wait { StageOp::CopyAfterCompute(gi + 2) } else { StageOp::Copy(gi + 2) });
        }
    }
    ops
}

/// The DPAS routed part of the table arm (C-B2/C-B3 steps 1-2): fills `s.down` (rows keyed by the global
/// pair index) and returns the device pointer of the pair weights. `preload` is the id list whose copies
/// into sets 0/1 were already enqueued (empty: groups 0/1 are copied here, before the Vram GEMM).
/// Set g%2 is rewritten by copy g+2 only after GEMM g: on the BCS engine with a packed meta (WP-PF8 mode c)
/// the copy device-waits on a `g_queue` barrier enqueued after GEMM g; otherwise after the `gpu.sync()` that
/// ended GEMM g (copy queue, or the per-group meta fallback that rewrites the shared `s.meta`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_dpas_groups(
    s: &mut Qwen4ExpMoePrefillScratch, gpu: &GpuDevice, x: *const f32, m: usize, gate_dtype: u32,
    unique: &[usize], slot_expert: &[usize], slot_w: &[f32], tg: &TableGather, preload: &[usize], g: usize,
) -> Result<*const f32> {
    let (hidden, ffn, mk) = (s.hidden, s.ffn, slot_expert.len());
    let (xb, gub, db) = (m * hidden * 2, mk * ffn * 2, mk * hidden * 4);
    if ffn % 8 != 0 || hidden % 8 != 0 || hidden % 256 != 0 || ffn % 64 != 0
        || xb >= 1usize << 32 || gub >= 1usize << 32 || db >= 1usize << 32
    {
        bail!(
            "qwen4exp: KD-6 precondition failed: ffn={ffn} hidden={hidden} \
             m*hidden*2={xb} mk*ffn*2={gub} mk*hidden*4={db}"
        );
    }
    check_rc("x f32->bf16", unsafe {
        laiath_kernels::elementwise::laiath_f32_to_bf16(x, s.x_bf16.as_mut_ptr(), (m * hidden) as i32)
    })?;
    // Pair weights live in `s.packed` (the groups' meta carries no w section); the combine reads them.
    let w_bytes: Vec<u8> = slot_w.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let w_d = s.packed.as_ptr() as *const f32;

    let is_vram: Vec<bool> = tg.src.iter().map(|&(v, _)| v).collect();
    let need_stage = unique.iter().any(|&e| !is_vram[e]);
    let stage_ok = !need_stage || !preload.is_empty() || s.ensure_staging(tg.rec);
    let g = g.clamp(1, PREFILL_STAGING_SLOTS);
    let plan = prefill_gather_groups(unique, &is_vram, preload, g, stage_ok);
    let staging = s.staging;
    let n = plan.groups.len();

    // WP20: every group's meta is packed into one pinned buffer and uploaded once, before the schedule. Record
    // addresses are the ones the GEMMs use today (in-place: `tg.src`; staged: `staging[gi % 2] + slot * rec`).
    // Index 0 = the in-place group, 1 + gi = staged group gi.
    let mut group_members: Vec<Vec<(usize, u64)>> = Vec::with_capacity(n + 1);
    group_members.push(plan.in_place.iter().map(|&(e, _)| (e, tg.src[e].1 as u64)).collect());
    for (gi, grp) in plan.groups.iter().enumerate() {
        group_members.push(grp.members.iter().map(|&(e, slot)| (e, (staging[gi % 2] + slot * tg.rec) as u64)).collect());
    }
    let group_experts: Vec<Vec<usize>> = group_members.iter().map(|mem| mem.iter().map(|&(e, _)| e).collect()).collect();
    let layouts = kd6_layouts_bucketed(unique, slot_expert, m, &group_experts);
    let specs: Vec<Option<Kd6Spec>> = group_members
        .iter()
        .zip(layouts)
        .map(|(mem, lay)| {
            if mem.is_empty() || lay.tiles.is_empty() {
                return None;
            }
            let plane = |o: u64| -> Vec<u64> { mem.iter().map(|&(_, b)| b + o).collect() };
            Some(Kd6Spec { gate: plane(tg.offs[0]), up: plane(tg.offs[1]), down: plane(tg.offs[2]), lay })
        })
        .collect();
    #[allow(unused_mut)]
    let mut force_fallback = false;
    #[cfg(test)]
    {
        force_fallback = tests::FORCE_META_FALLBACK.with(|f| f.get());
    }
    let packed = match (&s.meta_pin, force_fallback) {
        (Some(pin), false) => {
            let meta_cap = s.meta.len();
            pack_kd6_regions(&specs, &w_bytes, meta_cap, pin.size())
        }
        _ => None,
    };
    let mut regions: Option<Vec<Option<(usize, Kd6Offsets)>>> = None;
    match packed {
        Some(pk) => {
            // WAR rule: `meta_pin` is rewritten here, so the previous pass's async copies out of it must have
            // completed. `moe_prefill` clears the flag after its blocking routing readback; a caller that did not
            // drain (two back-to-back calls) pays one sync. The flag is set before the first copy is enqueued, so an
            // early return after a copy may be in flight still leaves it set (next entry / `Drop` syncs).
            if s.meta_copy_pending {
                gpu.sync();
                s.meta_copy_pending = false;
            }
            let pin = s.meta_pin.as_ref().expect("meta_pin checked above");
            unsafe { pin.write(0, &pk.buf) };
            s.meta_copy_pending = true;
            pin.async_copy_to_device(s.meta.as_mut_ptr(), 0, pk.meta_len)?;
            if !w_bytes.is_empty() {
                pin.async_copy_to_device(s.packed.as_mut_ptr(), pk.w_off, w_bytes.len())?;
            }
            s.stats.meta_packed += 1;
            regions = Some(pk.regions);
        }
        None => {
            s.stats.meta_fallback += 1;
            s.packed.copy_from_host(&w_bytes)?;
        }
    }

    let mut h2d = 0usize;
    let eng = s.staging_engine;
    // WP-PF8: mode c only with the packed meta; the per-group fallback rewrites `s.meta` per group, keep its Sync.
    let device_wait = matches!(eng, Some(StagingEngine::Bcs { device_wait: true })) && regions.is_some();
    let pf_on = pf_ms_on();
    let mut copy_group = |gi: usize, set: usize, after_compute: bool| -> Result<()> {
        for (mi, &(e, slot)) in plan.groups[gi].members.iter().enumerate() {
            // One barrier per group: g_pf_copy_queue is in-order (gpu_runtime.cpp), so members 2..k follow member 1.
            enqueue_staged_copy(eng, after_compute && mi == 0, staging[set], slot, tg.src[e].1, tg.rec)?;
            h2d += tg.rec;
        }
        Ok(())
    };
    // The op order comes from `staged_schedule` (C-B3 rev. t113): each depend drains only the copy the
    // next GEMM reads, so copy g+1 overlaps GEMM g.
    for op in staged_schedule(n, preload.is_empty(), device_wait) {
        match op {
            StageOp::Copy(gi) => {
                if !plan.groups[gi].preloaded {
                    // WP-S1q42 (diag only): staged-copy submit time of this layer.
                    let t = pf_on.then(std::time::Instant::now);
                    copy_group(gi, gi % 2, false)?;
                    if let Some(t) = t {
                        s.pf_ms.stage += dur_ms(t.elapsed());
                    }
                }
            }
            StageOp::CopyAfterCompute(gi) => {
                if !plan.groups[gi].preloaded {
                    let t = pf_on.then(std::time::Instant::now);
                    copy_group(gi, gi % 2, true)?;
                    if let Some(t) = t {
                        s.pf_ms.stage += dur_ms(t.elapsed());
                    }
                }
            }
            StageOp::InPlace => {
                if !plan.in_place.is_empty() {
                    if let Some(rg) = &regions {
                        // Packed: each group reads its own region, so no sync for a shared `s.meta`.
                        if let (Some(sp), Some((off, offs))) = (&specs[0], &rg[0]) {
                            let mp = unsafe { s.meta.as_ptr().add(*off) };
                            launch_kd6(s, gate_dtype, sp.lay.tiles.len() / 3, mp, offs)?;
                        }
                    } else {
                        run_kd6_group(s, m, gate_dtype, tg.offs, &group_members[0], slot_expert)?;
                        if n > 0 {
                            gpu.sync(); // the group GEMMs below reuse `s.meta`
                        } // n == 0: the next reader is `prefill_combine` (same in-order queue, ends with its own sync)
                    }
                }
            }
            StageOp::Sync => gpu.sync(),
            StageOp::Depend => {
                #[cfg(test)]
                tests::DEPEND_HOOK.with(|h| {
                    if let Some(v) = h.borrow_mut().as_mut() {
                        v.push((
                            laiath_kernels::gpu::copy_events_pending(false),
                            laiath_kernels::gpu::copy_events_pending(true),
                        ));
                    }
                });
                check_rc("depend_on_copies", laiath_kernels::gpu::depend_on_copies())?;
            }
            StageOp::Gemm(gi) => {
                let members = &group_members[1 + gi];
                if !members.is_empty() {
                    if let Some(rg) = &regions {
                        if let (Some(sp), Some((off, offs))) = (&specs[1 + gi], &rg[1 + gi]) {
                            let mp = unsafe { s.meta.as_ptr().add(*off) };
                            launch_kd6(s, gate_dtype, sp.lay.tiles.len() / 3, mp, offs)?;
                        }
                    } else {
                        run_kd6_group(s, m, gate_dtype, tg.offs, members, slot_expert)?;
                    }
                }
            }
        }
    }
    let st = &mut s.stats;
    for &(_, src) in &plan.in_place {
        if src == GatherSrc::Vram {
            st.vram += 1;
        } else {
            st.zerocopy += 1;
        }
    }
    for grp in &plan.groups {
        st.staged += grp.members.len();
        if grp.preloaded {
            st.preload += grp.members.len();
        }
        st.groups += (!grp.members.is_empty()) as usize;
    }
    st.groups += (!plan.in_place.is_empty()) as usize;
    st.h2d_bytes += h2d;
    Ok(w_d)
}

/// Grouped GEMV routed part (`m == 1` or table off): pointer arrays per pair, K2 grouped + K1 scattered.
/// Returns the device pointer of the pair weights.
fn prefill_grouped(
    s: &mut Qwen4ExpMoePrefillScratch, x: *const f32, m: usize, gate_dtype: u32,
    by_expert: &std::collections::HashMap<usize, (u64, u64, u64)>, slot_expert: &[usize], slot_w: &[f32],
) -> Result<*const f32> {
    let mk = slot_expert.len();
    let (h_i, f_i) = (s.hidden as i32, s.ffn as i32);
    let mut gate_h = Vec::with_capacity(mk);
    let mut up_h = Vec::with_capacity(mk);
    let mut down_h = Vec::with_capacity(mk);
    let mut chunks_h = Vec::with_capacity(4 * mk);
    for (p, e) in slot_expert.iter().enumerate() {
        let (g, u, dn) = by_expert[e];
        gate_h.push(g);
        up_h.push(u);
        down_h.push(dn);
        let t = (p % m) as i32;
        chunks_h.extend_from_slice(&[p as i32, t, p as i32, 1]);
    }
    // D3: one H2D for ptrs + weights; chunks depend on m (p % m), so they stay per call.
    s.packed.copy_from_host(&pack_moe_ptrs(&gate_h, &up_h, &down_h, slot_w))?;
    s.chunks.copy_from_host(&chunks_h)?;
    let pk = s.packed.as_ptr() as *const u8;
    let gate_d = pk as *const *const u8;
    let up_d = unsafe { pk.add(8 * mk) } as *const *const u8;
    let down_d = unsafe { pk.add(16 * mk) } as *const *const u8;
    let w_d = unsafe { pk.add(24 * mk) } as *const f32;

    check_rc("gate_up_swiglu", unsafe {
        k2::laiath_esimd_moe_gate_up_swiglu_iq_grouped(
            gate_dtype as i32, gate_d, up_d, s.chunks.as_ptr(), mk as i32, x, s.gu.as_mut_ptr(), f_i, h_i,
        )
    })?;
    kernel_tier_once("moe_gate_up", lookup_quant(gate_dtype).name, "fast");
    check_rc("down q2_0", unsafe {
        k1::laiath_esimd_dequant_matvec_q2_0_scattered_m(
            down_d, s.gu.as_ptr(), s.down.as_mut_ptr(), h_i, f_i, 1, mk as i32,
        )
    })?;
    kernel_tier_once("moe_down", "Q2_0", "fast");
    Ok(w_d)
}

/// Zero `out`, add the k expert rows in j order, then `gpu.sync()` (slots / staging must not be reused
/// while the kernels still read them).
pub(crate) fn prefill_combine(
    out: *mut f32, s: &Qwen4ExpMoePrefillScratch, m: usize, k: usize, w_d: *const f32, gpu: &GpuDevice,
) -> Result<()> {
    let (m_i, h_i, hidden) = (m as i32, s.hidden as i32, s.hidden);
    check_rc("zero out", unsafe { elementwise::laiath_zero(out, (m * hidden) as i32) })?;
    for j in 0..k {
        check_rc("scaled_add expert", unsafe {
            elementwise::laiath_scaled_add_ptr_m(out, s.down.as_ptr().add(j * m * hidden), w_d.add(j * m), m_i, h_i)
        })?;
    }
    gpu.sync();
    Ok(())
}

/// Record base per expert id of `layer`, pinned on ring 0 (`release_prefill_pins` unpins).
pub(crate) fn snapshot_sources(
    pool: &mut crate::model::expert_host_pool::HostSoaPool, layer: usize,
) -> Result<Vec<(bool, usize)>> {
    use crate::model::expert_host_pool::ExpertSource;
    pool.snapshot_layer_sources(layer, 0)?
        .into_iter()
        .map(|e| match e {
            ExpertSource::Vram(p) => Ok((true, p as usize)),
            ExpertSource::Host(p) => Ok((false, p as usize)),
            ExpertSource::Ssd => bail!("qwen4exp layer {layer}: table mode has no SSD source"),
        })
        .collect()
}

pub(crate) fn table_offs(pool: &crate::model::expert_host_pool::HostSoaPool, layer: usize) -> Result<[u64; 3]> {
    let (_, o) = pool
        .table_planes_dev(layer)
        .ok_or_else(|| anyhow::anyhow!("qwen4exp layer {layer}: table has no 3-plane layout"))?;
    Ok(o)
}

/// C-B3 step 0, called before layer `layer_idx`'s mixer (layer-major path only): when `m >= min_m`, copy
/// the first 2*G host-tier experts of the layer (routing-free, index order) into staging sets 0 and 1.
/// Both sets are free: the previous layer's MoE ended with `gpu.sync()`. The snapshot and its pins stay
/// held until this layer's `moe_prefill`.
pub(crate) fn moe_prefill_preload(
    weights: &ModelWeights, layer_idx: usize, m: usize, s: &mut Qwen4ExpMoePrefillScratch, _gpu: &GpuDevice,
) -> Result<()> {
    // WP-S1q42 (diag only): the first stamp of a call, and the preload submit span of this layer.
    let t_pre = pf_ms_on().then(std::time::Instant::now);
    if let Some(t) = t_pre {
        s.pf_ms.call_t0.get_or_insert(t);
    }
    let r = moe_prefill_preload_impl(weights, layer_idx, m, s);
    if let Some(t) = t_pre {
        s.pf_ms.preload = dur_ms(t.elapsed());
    }
    r
}

fn moe_prefill_preload_impl(
    weights: &ModelWeights, layer_idx: usize, m: usize, s: &mut Qwen4ExpMoePrefillScratch,
) -> Result<()> {
    let min_m = preload_min_m();
    if !crate::model::expert_ssd_store::table_active() || !preload_applies(m, min_m) {
        return Ok(());
    }
    let moe = &weights.layers[layer_idx].moe;
    if !crate::model::expert_table::qwen4exp_layer_table_ok(moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype) {
        bail!(
            "qwen4exp layer {layer_idx}: table on but layer dtypes gate={} up={} down={} not table-uniform",
            moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype
        );
    }
    s.preload = None;
    let g = s.group.clamp(1, PREFILL_STAGING_SLOTS);
    weights.with_decode_ssd_pool(|pool| {
        if !pool.has_table() {
            return Ok(());
        }
        let rec = pool.tier_slot_bytes();
        if !s.ensure_staging(rec) {
            return Ok(());
        }
        let src = snapshot_sources(pool, layer_idx)?;
        let host_ids: Vec<usize> = (0..src.len()).filter(|&e| !src[e].0).collect();
        let ids = prefill_preload_plan(&host_ids, g, m, min_m);
        let r = enqueue_preload(s, &ids, g, &src, rec);
        if r.is_err() {
            pool.release_prefill_pins(layer_idx, 0, &[]);
        }
        r?;
        s.preload = Some(PreloadState { layer: layer_idx, g, ids, src });
        Ok(())
    })
}

/// Copy preload chunk c (`g` experts each) into staging set c, slot = position in the chunk.
pub(crate) fn enqueue_preload(
    s: &mut Qwen4ExpMoePrefillScratch, ids: &[usize], g: usize, src: &[(bool, usize)], rec: usize,
) -> Result<()> {
    for (i, &e) in ids.iter().enumerate() {
        // after_compute = false: the previous layer's combine ended with `gpu.sync()`, no GEMM reads the sets.
        enqueue_staged_copy(s.staging_engine, false, s.staging[i / g], i % g, src[e].1, rec)?;
        s.stats.h2d_bytes += rec;
    }
    Ok(())
}

/// Table arm of `moe_prefill`: sources from the table snapshot, no per-layer fetch (never `fetch_tiered`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_routed_table(
    pool: &mut crate::model::expert_host_pool::HostSoaPool, layer_idx: usize, x: *const f32, out: *mut f32,
    m: usize, s: &mut Qwen4ExpMoePrefillScratch, gpu: &GpuDevice, gate_dtype: u32, unique: &[usize],
    slot_expert: &[usize], slot_w: &[f32], k: usize,
) -> Result<()> {
    anyhow::ensure!(pool.has_table(), "qwen4exp layer {layer_idx}: table active but the pool has no table");
    let offs = table_offs(pool, layer_idx)?;
    let rec = pool.tier_slot_bytes();
    let (src, ids, g) = match s.preload.take().filter(|p| p.layer == layer_idx) {
        Some(p) => (p.src, p.ids, p.g),
        None => (snapshot_sources(pool, layer_idx)?, Vec::new(), s.group),
    };
    let (st0, pre_bytes) = (s.stats, ids.len() * rec);
    let t_tab = pf_ms_on().then(std::time::Instant::now);
    s.pf_ms.stage = 0.0;
    let res = (|| -> Result<()> {
        let tg = TableGather { src: &src, offs, rec };
        let w_d = if kd6_prefill_uses_dpas(m) {
            prefill_dpas_groups(s, gpu, x, m, gate_dtype, unique, slot_expert, slot_w, &tg, &ids, g)?
        } else {
            // m == 1: grouped GEMV on the in-place records (Vram, or a host record read zero-copy).
            let mut by_expert = std::collections::HashMap::with_capacity(unique.len());
            for &e in unique {
                let b = src[e].1 as u64;
                by_expert.insert(e, (b + offs[0], b + offs[1], b + offs[2]));
                if src[e].0 { s.stats.vram += 1 } else { s.stats.zerocopy += 1 }
            }
            prefill_grouped(s, x, m, gate_dtype, &by_expert, slot_expert, slot_w)?
        };
        prefill_combine(out, s, m, k, w_d, gpu)?;
        s.stats.layers += 1;
        Ok(())
    })();
    if laiath_diag::ENABLED && res.is_ok() {
        // Diag only, host counters (no device read): this layer's share of the call's gather stats.
        let st = s.stats;
        if s.layer_pf.len() <= layer_idx {
            s.layer_pf.resize(layer_idx + 1, [0; 8]);
        }
        let (evram, emiss) = classify_entries(slot_expert, &src);
        s.layer_pf[layer_idx] = [
            m * k, unique.len(), st.vram - st0.vram, st.staged - st0.staged, st.zerocopy - st0.zerocopy,
            st.h2d_bytes - st0.h2d_bytes + pre_bytes, evram, emiss,
        ];
    }
    pool.release_prefill_pins(layer_idx, 0, &[]);
    if let Some(t) = t_tab {
        // `compute` = the table arm (gather, KD-6 launches, combine submit) minus the in-loop staged copy submits.
        s.pf_ms.compute = (dur_ms(t.elapsed()) - s.pf_ms.stage).max(0.0);
    }
    res
}

/// One MoE chunk of `m` rows. `x` (m x hidden f32, device); `out` (m x hidden f32, device) is
/// overwritten. Per row the sum order j = 0..k-1 then the shared expert equals `moe_decode` (DA-19).
/// `dense_rows` (the default M_B, 2048): the router and shared-expert matvecs run in ascending chunks of at most that many rows
/// (C-B1); the routed experts run over all `m` rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_prefill(
    weights: &ModelWeights,
    layer_idx: usize,
    x: *const f32,
    out: *mut f32,
    m: usize,
    dense_rows: usize,
    s: &mut Qwen4ExpMoePrefillScratch,
    gpu: &GpuDevice,
) -> Result<()> {
    // WP-S1q42 (diag only): `total` = this layer's preload span + the whole `moe_prefill_impl` span (host, submit side).
    let t_layer = pf_ms_on().then(std::time::Instant::now);
    if let Some(t) = t_layer {
        s.pf_ms.call_t0.get_or_insert(t);
    }
    let r = moe_prefill_impl(weights, layer_idx, x, out, m, dense_rows, s, gpu, false);
    if let Some(t) = t_layer {
        let p = &mut s.pf_ms;
        let row = [p.route, p.stage + p.preload, p.compute, p.preload + dur_ms(t.elapsed()), p.pre_router, p.router];
        (p.preload, p.route, p.stage, p.compute, p.m) = (0.0, 0.0, 0.0, 0.0, m);
        (p.pre_router, p.router) = (0.0, 0.0);
        if r.is_ok() {
            if p.rows.len() <= layer_idx {
                p.rows.resize(layer_idx + 1, [0.0; 6]);
            }
            p.rows[layer_idx] = row;
        }
    }
    r
}

/// Test oracle (U2): HEAD's route, the full logits read back and the host plan, in place of the device top-k.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_prefill_host_oracle(
    weights: &ModelWeights,
    layer_idx: usize,
    x: *const f32,
    out: *mut f32,
    m: usize,
    dense_rows: usize,
    s: &mut Qwen4ExpMoePrefillScratch,
    gpu: &GpuDevice,
) -> Result<()> {
    moe_prefill_impl(weights, layer_idx, x, out, m, dense_rows, s, gpu, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_prefill_impl(
    weights: &ModelWeights,
    layer_idx: usize,
    x: *const f32,
    out: *mut f32,
    m: usize,
    dense_rows: usize,
    s: &mut Qwen4ExpMoePrefillScratch,
    gpu: &GpuDevice,
    host_oracle: bool,
) -> Result<()> {
    let moe = &weights.layers[layer_idx].moe;
    let n_experts = weights.n_experts;
    let k = weights.n_experts_used;
    let hidden = weights.hidden_size;
    let ffn = s.ffn;
    if moe.gate_inp.len() != n_experts * hidden {
        bail!(
            "qwen4exp layer {layer_idx}: gate_inp len {} != n_experts {n_experts} x hidden {hidden}",
            moe.gate_inp.len()
        );
    }
    if s.n_experts != n_experts || s.k != k || s.hidden != hidden || m > s.m_cap || m == 0 {
        bail!("qwen4exp layer {layer_idx}: MoE prefill scratch shape does not match the model or m={m}");
    }
    let (n_i, k_i, h_i, f_i, m_i) = (n_experts as i32, k as i32, hidden as i32, ffn as i32, m as i32);
    let mk = m * k;

    // K2-uniform (DA-25): a table-on layer whose dtypes are not table-uniform stops here, as `moe_decode`
    // does; it never enters the host arm below.
    let table_on = crate::model::expert_ssd_store::table_active();
    if table_on
        && !crate::model::expert_table::qwen4exp_layer_table_ok(
            moe.gate_exp_dtype,
            moe.up_exp_dtype,
            moe.down_exp_dtype,
        )
    {
        bail!(
            "qwen4exp layer {layer_idx}: table on but layer dtypes gate={} up={} down={} not table-uniform",
            moe.gate_exp_dtype,
            moe.up_exp_dtype,
            moe.down_exp_dtype
        );
    }

    // Router: batched f32 matvec, then the device top-k (below). Multi-row chunks take main's token x row
    // tiled entry (bit-identical to laiath_matvec_f32_batched, pf5_router_wsum_ult router_tiled_bitexact);
    // the untiled body cost ~12 ms per 2048-row chunk. A 1-row chunk keeps the old path.
    // WP-S1q57 (diag only): with `LAIATH_Q4E_PF_LAYER_MS=1`, a device sync before the router splits `route` into the
    // wait for the mixer/hc work (`pre_router_ms`, the sync span) and router + top-k + shexp + readback + plan
    // (`router_ms`, from after the sync to the end of `route`). This sync changes pipelining: the per-call totals
    // with it on are not the production totals.
    let t_router = if pf_ms_on() {
        let t0 = std::time::Instant::now();
        gpu.sync();
        s.pf_ms.pre_router = dur_ms(t0.elapsed());
        Some(std::time::Instant::now())
    } else {
        None
    };
    let lg = s.logits.as_mut_ptr();
    check_rc("router matvec", rows_chunked(m_i, dense_rows, |r0, n| unsafe {
        if n > 1 {
            return elementwise::laiath_matvec_f32_batched_tiled(
                moe.gate_inp.as_ptr(),
                x.add(r0 * hidden),
                lg.add(r0 * n_experts),
                n,
                n_i,
                h_i,
            );
        }
        utils::quant_matvec_batched_gq(
            0,
            moe.gate_inp.as_ptr() as *const u8,
            &None,
            x.add(r0 * hidden),
            lg.add(r0 * n_experts),
            n,
            n_i,
            h_i,
            utils::IQ_GEMM_GRAIN,
        )
    }))?;
    // Top-k + softmax on the device (the one route; stride = n_experts, the prefill logits carry no gate column),
    // then the shared expert queued ahead of the readback, then ids + weights (`m * k` each) to the host.
    let _ = host_oracle; // read only by the `#[cfg(test)]` oracle arm below
    #[cfg(test)]
    let oracle_plan = if host_oracle {
        prefill_shared_expert_launches(weights, layer_idx, x, m, dense_rows, s, gpu)?;
        let mut logits_host = vec![0f32; m * n_experts];
        s.logits.copy_to_host(&mut logits_host)?;
        Some(build_prefill_plan(&logits_host, m, n_experts, k))
    } else {
        None
    };
    #[cfg(not(test))]
    let oracle_plan: Option<(Vec<usize>, Vec<usize>, Vec<f32>)> = None;
    let (unique, slot_expert, slot_w) = match oracle_plan {
        Some(p) => {
            // Test oracle arm: `plan_us` is left untouched (it times the runtime host plan build only).
            s.meta_copy_pending = false;
            p
        }
        None => {
            check_rc("rows top_k_softmax", unsafe {
                ew::laiath_top_k_softmax_rows(
                    s.logits.as_ptr(), n_i, s.topk_idx.as_mut_ptr(), s.topk_w.as_mut_ptr(), n_i, k_i, m_i)
            })?;
            prefill_shared_expert_launches(weights, layer_idx, x, m, dense_rows, s, gpu)?;
            let mut ids_host = vec![0i32; mk];
            let mut w_host = vec![0f32; mk];
            // WP-S1q42 (diag only): `route` = top-k readback wait + host plan (the router, top-k and shared-expert
            // submits before it are in `total` only).
            let t_route = pf_ms_on().then(std::time::Instant::now);
            s.topk_idx.copy_to_host(&mut ids_host)?;
            s.topk_w.copy_to_host(&mut w_host)?;
            // WP20 WAR: these blocking readbacks are on the in-order queue, so the previous pass's async copies
            // out of `meta_pin` have completed.
            s.meta_copy_pending = false;
            // `plan_us` = host plan-build time only (not the router/top-k/shared-expert device time or the readback).
            let plan_t0 = std::time::Instant::now();
            let plan = build_prefill_plan_from_topk(&ids_host, &w_host, m, n_experts, k)
                .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: {e}"))?;
            s.plan_us += plan_t0.elapsed().as_micros() as u64;
            if let Some(t) = t_route {
                s.pf_ms.route = dur_ms(t.elapsed());
            }
            if let Some(t) = t_router {
                s.pf_ms.router = dur_ms(t.elapsed());
            }
            plan
        }
    };
    // P1 (DA-53): tally this chunk's selections into the prefill heat that `warm_start_decode_pool_from_heat` seeds from.
    if crate::model::expert_ssd_store::moe_ssd_enabled() {
        let tally = tally_heat(&slot_expert, n_experts);
        weights.with_prefill_expert_heat(|h| {
            for &(e, c) in &tally {
                h[layer_idx * n_experts + e].fetch_add(c, std::sync::atomic::Ordering::Relaxed);
            }
        });
    }

    let s_ref = &mut *s;
    weights
        .with_decode_ssd_pool(|pool| {
            if table_on {
                // C-B2: table gather; the preload (if any) was enqueued before this layer's mixer.
                let gate_dtype = moe.gate_exp_dtype;
                return prefill_routed_table(
                    pool, layer_idx, x, out, m, s_ref, gpu, gate_dtype, &unique, &slot_expert, &slot_w, k,
                );
            }
            pool.begin_batch();
            let mut by_expert: std::collections::HashMap<usize, (u64, u64, u64)> =
                std::collections::HashMap::with_capacity(unique.len());
            let mut gate_dtypes: Vec<u32> = Vec::with_capacity(unique.len());
            for &e in &unique {
                let d = pool.get_or_fetch_all(layer_idx, e)?;
                if d.gate_dtype != d.up_dtype || !GATE_UP_DTYPES.contains(&d.gate_dtype) {
                    bail!(
                        "qwen4exp layer {layer_idx} expert {e}: gate/up dtype {}/{} not in {{16,22,29}}",
                        d.gate_dtype,
                        d.up_dtype
                    );
                }
                if d.down_dtype != DOWN_DTYPE_Q2_0 {
                    bail!("qwen4exp layer {layer_idx} expert {e}: down dtype {} != 42 (Q2_0)", d.down_dtype);
                }
                gate_dtypes.push(d.gate_dtype);
                by_expert.insert(
                    e,
                    (
                        d.data as u64,
                        d.data as u64 + d.gate_len as u64,
                        d.data as u64 + (d.gate_len + d.up_len) as u64,
                    ),
                );
            }
            // dGPU 3-tier: the fetches above submit tier H2D copies on the out-of-order copy queue;
            // the compute queue must wait for them before the expert kernels read the slots.
            tier_copies_barrier(layer_idx)?;
            let gate_dtype = uniform_gate_dtype(gate_dtypes.iter().copied())
                .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: {e}"))?;
            let w_d: *const f32;
            if kd6_prefill_uses_dpas(m) {
                // KD-6 (hotspot P2/P4): sorted-pair DPAS tiles; see kd/KD-6-design.md
                // KD-6 §1 preconditions (FFI contract guards).
                let (xb, gub, db) = (m * hidden * 2, mk * ffn * 2, mk * hidden * 4);
                if ffn % 8 != 0
                    || hidden % 8 != 0
                    || hidden % 256 != 0
                    || ffn % 64 != 0
                    || xb >= 1usize << 32
                    || gub >= 1usize << 32
                    || db >= 1usize << 32
                {
                    bail!(
                        "qwen4exp layer {layer_idx}: KD-6 precondition failed: ffn={ffn} hidden={hidden} \
                         m*hidden*2={xb} mk*ffn*2={gub} mk*hidden*4={db}"
                    );
                }
                let lay = kd6_layout(&unique, &slot_expert, m);
                let n_tiles = lay.tiles.len() / 3;
                let (mut gate_h, mut up_h, mut down_h) = (
                    Vec::with_capacity(unique.len()),
                    Vec::with_capacity(unique.len()),
                    Vec::with_capacity(unique.len()),
                );
                for e in &unique {
                    let (g, u, dn) = by_expert[e];
                    gate_h.push(g);
                    up_h.push(u);
                    down_h.push(dn);
                }
                let (meta_h, off) = pack_kd6_meta(&gate_h, &up_h, &down_h, &slot_w, &lay);
                // D3: one H2D per chunk-layer.
                s_ref.meta.copy_from_host(&meta_h)?;
                let mp = s_ref.meta.as_ptr() as *const u8;
                let gate_d = unsafe { mp.add(off.gate) } as *const *const u8;
                let up_d = unsafe { mp.add(off.up) } as *const *const u8;
                let down_d = unsafe { mp.add(off.down) } as *const *const u8;
                w_d = unsafe { mp.add(off.w) } as *const f32;
                let tiles_d = unsafe { mp.add(off.tiles) } as *const i32;
                let tok_d = unsafe { mp.add(off.tok_idx) } as *const i32;
                let out_d = unsafe { mp.add(off.out_idx) } as *const i32;
                check_rc("x f32->bf16", unsafe {
                    laiath_kernels::elementwise::laiath_f32_to_bf16(x, s_ref.x_bf16.as_mut_ptr(), (m * hidden) as i32)
                })?;
                check_rc("gate_up_swiglu dpas", unsafe {
                    k2::laiath_esimd_moe_gate_up_swiglu_iq_dpas(
                        gate_dtype as i32,
                        gate_d,
                        up_d,
                        tiles_d,
                        n_tiles as i32,
                        tok_d,
                        s_ref.x_bf16.as_ptr(),
                        s_ref.gu_bf16.as_mut_ptr(),
                        f_i,
                        h_i,
                    )
                })?;
                check_rc("down q2_0 dpas", unsafe {
                    k1::laiath_esimd_moe_down_q2_0_dpas(
                        down_d,
                        tiles_d,
                        n_tiles as i32,
                        s_ref.gu_bf16.as_ptr(),
                        out_d,
                        s_ref.down.as_mut_ptr(),
                        h_i,
                        f_i,
                    )
                })?;
                kernel_tier_once("moe_gate_up_prefill", lookup_quant(gate_dtype).name, "dpas");
                kernel_tier_once("moe_down_prefill", "Q2_0", "dpas");
            } else {
                w_d = prefill_grouped(s_ref, x, m, gate_dtype, &by_expert, &slot_expert, &slot_w)?;
            }
            // Pool slots must not be evicted while the kernels still read them (sync inside).
            prefill_combine(out, s_ref, m, k, w_d, gpu)?;
            Ok(())
        })
        .map_err(|e| anyhow::anyhow!("qwen4exp layer {layer_idx}: tiered expert pool unavailable or failed: {e}"))?;

    // Shared expert: the five producer launches ran ahead of the readback; the add follows the routed combine.
    check_rc("shexp scaled_add", unsafe {
        elementwise::laiath_scaled_add_ptr_m(out, s.sh_o.as_ptr(), s.sh_s.as_ptr(), m_i, h_i)
    })?;
    Ok(())
}

/// Shared expert, batched: gate/up, swiglu, down into `sh_o`, gate logit into `sh_s`, sigmoid (queued before the
/// router readback of `moe_prefill`; the scaled add into `out` stays after `prefill_combine`).
pub(crate) fn prefill_shared_expert_launches(
    weights: &ModelWeights, layer_idx: usize, x: *const f32, m: usize, dense_rows: usize,
    s: &mut Qwen4ExpMoePrefillScratch, gpu: &GpuDevice,
) -> Result<()> {
    let moe = &weights.layers[layer_idx].moe;
    let (hidden, ffn) = (weights.hidden_size, s.ffn);
    let (h_i, f_i, m_i) = (hidden as i32, ffn as i32, m as i32);
    unsafe {
        let (shg, shu, sho, shs) = (s.sh_g.as_mut_ptr(), s.sh_u.as_mut_ptr(), s.sh_o.as_mut_ptr(), s.sh_s.as_mut_ptr());
        check_rc("shexp gate", rows_chunked(m_i, dense_rows, |r0, n| {
            shexp_matvec(
                gpu, moe.shexp_dtype, moe.gate_shexp.as_ptr(), &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
                x.add(r0 * hidden), shg.add(r0 * ffn), n, f_i, h_i,
            )
        }))?;
        check_rc("shexp up", rows_chunked(m_i, dense_rows, |r0, n| {
            shexp_matvec(
                gpu, moe.up_shexp_dtype, moe.up_shexp.as_ptr(), &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
                x.add(r0 * hidden), shu.add(r0 * ffn), n, f_i, h_i,
            )
        }))?;
        check_rc("shexp swiglu", {
            elementwise::laiath_esimd_swiglu(s.sh_g.as_ptr(), s.sh_u.as_ptr(), s.sh_g.as_mut_ptr(), m_i * f_i)
        })?;
        check_rc("shexp down", rows_chunked(m_i, dense_rows, |r0, n| {
            shexp_matvec(
                gpu,
                moe.down_shexp_dtype,
                moe.down_shexp.as_ptr(),
                &moe.down_shexp_soa,
                &moe.down_shexp_kq_soa,
                (shg as *const f32).add(r0 * ffn),
                sho.add(r0 * hidden),
                n,
                h_i,
                f_i,
            )
        }))?;
        check_rc("shexp gate_inp", rows_chunked(m_i, dense_rows, |r0, n| {
            utils::quant_matvec_batched_gq(
                0,
                moe.gate_inp_shexp.as_ptr() as *const u8,
                &None,
                x.add(r0 * hidden),
                shs.add(r0),
                n,
                1,
                h_i,
                utils::IQ_GEMM_GRAIN,
            )
        }))?;
        check_rc("shexp sigmoid", { elementwise::laiath_sigmoid(s.sh_s.as_ptr(), s.sh_s.as_mut_ptr(), m_i) })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// WP-S1q35f U1 (DA-105): flag off is `None` whatever the table state; on needs the table too.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4e_smoe_arg_table() {
        let lg = 0x10 as *const f32;
        for table_on in [false, true] {
            assert!(q4e_smoe_arg(false, table_on, lg, 8, 257).is_none(), "flag off, table_on={table_on}");
        }
        assert!(q4e_smoe_arg(true, false, lg, 8, 257).is_none());
        assert_eq!(q4e_smoe_arg(true, true, lg, 8, 257), Some((lg, 8, 257)));
        assert_eq!(q4e_smoe_arg(true, true, lg, 4, 256), Some((lg, 4, 256)));
    }

    /// WP-S1q35c U1 (DA-105): the prefetch runs only for (enabled, live, streaming) all true.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dgpu-moe-3tier,moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4e_prefetch_on_table() {
        for bits in 0u8..8 {
            let (en, live, st) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
            assert_eq!(q4e_prefetch_on(en, live, st), bits == 7, "en={en} live={live} streaming={st}");
        }
    }

    /// WP-S1q18 U1: the heat tally is the selection histogram of `slot_expert` (m=5, k=3, repeats, one id out of range).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_heat_tally_matches_plan() {
        let n_experts = 8usize;
        let slot_expert: Vec<usize> = vec![1, 3, 5, 1, 3, 7, 1, 2, 99, 3, 5, 7, 0, 1, 3];
        assert_eq!(slot_expert.len(), 5 * 3);
        let t = tally_heat(&slot_expert, n_experts);
        assert_eq!(t, vec![(0, 1), (1, 4), (2, 1), (3, 4), (5, 2), (7, 2)]);
        assert_eq!(t.iter().map(|&(_, c)| c).sum::<u64>(), 5 * 3 - 1, "sum == m*k minus the skipped id");
        assert!(tally_heat(&[], n_experts).is_empty(), "control: an empty plan tallies nothing");
        // Mutated input: dropping a selection changes the histogram (the assertion above is not vacuous).
        let mut mutated = slot_expert.clone();
        mutated.pop();
        assert_ne!(tally_heat(&mutated, n_experts), t);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_dense_rows_chunked() {
        // C-B1 (V18): the dense MoE matvecs of a T_L pass see the chunk-major M_B row chunks.
        let calls = |m: i32, c: usize| {
            let mut v = Vec::new();
            assert_eq!(rows_chunked(m, c, |r0, n| { v.push((r0, n)); 0 }), 0);
            v
        };
        assert_eq!(calls(4096, 2048), vec![(0, 2048), (2048, 2048)]);
        assert_eq!(calls(6144, 4096), vec![(0, 4096), (4096, 2048)]);
        assert_eq!(calls(5000, 2048), vec![(0, 2048), (2048, 2048), (4096, 904)]);
        assert_eq!(calls(653, 2048), vec![(0, 653)]);
        assert_eq!(calls(1, 2048), vec![(0, 1)]);
        // a non-zero rc stops at that chunk
        let mut n_calls = 0;
        assert_eq!(rows_chunked(4096, 1024, |r0, _| { n_calls += 1; if r0 == 1024 { -3 } else { 0 } }), -3);
        assert_eq!(n_calls, 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kd6_tile_layout() {
        // Synthetic routes: (m, k, expert chooser for (row t, rank j)).
        type Pick = fn(usize, usize) -> usize;
        let cases: [(usize, usize, Pick); 3] = [
            (2, 10, |_, j| j), // all rows pick the same 10 experts -> each slot has 2 pairs
            (7, 3, |t, j| (t + j) % 3),
            // 150-pair expert (expert 0 for rank 0 of every row up to 150) over m = 1024
            (1024, 10, |t, j| if j == 0 && t < 150 { 0 } else { 1 + (t * 7 + j * 13) % 40 }),
        ];
        for (m, k, pick) in cases {
            let routes: Vec<(Vec<usize>, Vec<f32>)> = (0..m)
                .map(|t| {
                    // distinct experts per row: rank j uses pick(t, j) unless it collides, then shift
                    let mut sel: Vec<usize> = Vec::new();
                    for j in 0..k {
                        let mut e = pick(t, j);
                        while sel.contains(&e) {
                            e += 100;
                        }
                        sel.push(e);
                    }
                    (sel, vec![1.0 / k as f32; k])
                })
                .collect();
            let (unique, slot_expert, _w) = pair_layout(&routes, k);
            let lay = kd6_layout(&unique, &slot_expert, m);
            let mk = m * k;
            assert_eq!(lay.tok_idx.len(), mk);
            assert_eq!(lay.out_idx.len(), mk);
            let mut seen = vec![false; mk];
            for &o in &lay.out_idx {
                assert!(!seen[o as usize], "out_idx not a permutation (m={m})");
                seen[o as usize] = true;
            }
            for i in 0..mk {
                assert_eq!(lay.tok_idx[i], lay.out_idx[i] % m as i32, "tok_idx i={i}");
            }
            let mut cover = vec![0u32; mk];
            for t in lay.tiles.chunks(3) {
                let (slot, start, nt) = (t[0] as usize, t[1] as usize, t[2] as usize);
                assert!((1..=64).contains(&nt), "nt={nt}");
                for i in start..start + nt {
                    cover[i] += 1;
                    let p = lay.out_idx[i] as usize;
                    assert_eq!(slot_expert[p], unique[slot], "tile crosses slots at i={i}");
                }
            }
            assert!(cover.iter().all(|&c| c == 1), "tiles must cover 0..mk once");
            // stable: within one slot the sorted p ascend
            for w in 0..mk - 1 {
                if slot_expert[lay.out_idx[w] as usize] == slot_expert[lay.out_idx[w + 1] as usize] {
                    assert!(lay.out_idx[w] < lay.out_idx[w + 1], "sort not stable at {w}");
                }
            }
            if m == 2 {
                assert_eq!(lay.tiles.len(), 3 * 10);
                assert_eq!(&lay.tiles[..3], &[0, 0, 2]);
            }
            if m == 1024 {
                // expert 0 has 150 pairs from rank 0: tiles 64/64/22 at slot 0
                assert_eq!(&lay.tiles[..9], &[0, 0, 64, 0, 64, 64, 0, 128, 22]);
            }
        }
        // all-one-expert, 20 pairs in one slot is a single {0,0,20} tile
        let l = kd6_layout(&[5], &[5; 20], 2);
        assert_eq!(l.tiles, vec![0, 0, 20]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pack_kd6_meta_layout() {
        let m = 1024usize;
        let k = 10usize;
        let mk = m * k;
        let n_experts = 512usize;
        // every expert used, spread so the tile count is the maximum-ish
        let routes: Vec<(Vec<usize>, Vec<f32>)> = (0..m)
            .map(|t| ((0..k).map(|j| (t * 10 + j) % n_experts).collect(), vec![0.1f32; k]))
            .collect();
        let (unique, slot_expert, slot_w) = pair_layout(&routes, k);
        let lay = kd6_layout(&unique, &slot_expert, m);
        let n_u = unique.len();
        let gate: Vec<u64> = (0..n_u as u64).map(|i| 0x1000_0000_0000 + i * 3).collect();
        let up: Vec<u64> = (0..n_u as u64).map(|i| 0x2000_0000_0000 + i * 5).collect();
        let down: Vec<u64> = (0..n_u as u64).map(|i| 0x3000_0000_0000 + i * 7).collect();
        let (b, o) = pack_kd6_meta(&gate, &up, &down, &slot_w, &lay);
        for off in [o.gate, o.up, o.down, o.w, o.tiles, o.tok_idx, o.out_idx] {
            assert_eq!(off % 8, 0, "offset {off} not 8-aligned");
        }
        assert_eq!(o.len, b.len());
        let u64_at = |off: usize| u64::from_ne_bytes(b[off..off + 8].try_into().unwrap());
        let f32_at = |off: usize| f32::from_ne_bytes(b[off..off + 4].try_into().unwrap());
        let i32_at = |off: usize| i32::from_ne_bytes(b[off..off + 4].try_into().unwrap());
        for i in [0, n_u / 2, n_u - 1] {
            assert_eq!(u64_at(o.gate + 8 * i), gate[i]);
            assert_eq!(u64_at(o.up + 8 * i), up[i]);
            assert_eq!(u64_at(o.down + 8 * i), down[i]);
        }
        for i in [0, mk / 2, mk - 1] {
            assert_eq!(f32_at(o.w + 4 * i), slot_w[i]);
            assert_eq!(i32_at(o.tok_idx + 4 * i), lay.tok_idx[i]);
            assert_eq!(i32_at(o.out_idx + 4 * i), lay.out_idx[i]);
        }
        for i in [0, lay.tiles.len() - 1] {
            assert_eq!(i32_at(o.tiles + 4 * i), lay.tiles[i]);
        }
        // never above the device capacity; here the capacity minus the fixed 8-byte pad slack
        // (4 * mk is a multiple of 8, so no alignment pad) is exact when n_u and n_tiles are the maxima.
        let cap = kd6_meta_capacity(n_experts, mk);
        assert!(b.len() <= cap, "{} > {cap}", b.len());
        let max_tiles = n_experts + mk.div_ceil(64);
        let at_max = 24 * n_experts + 4 * mk + 12 * max_tiles + 8 * mk;
        assert_eq!(cap, at_max + 8);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kd6_prefill_uses_dpas_branch() {
        assert!(!kd6_prefill_uses_dpas(1));
        assert!(kd6_prefill_uses_dpas(2));
        assert!(kd6_prefill_uses_dpas(1024));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn uniform_gate_dtype_rejects_mixed() {
        assert_eq!(uniform_gate_dtype([16u32, 16].into_iter()), Ok(16));
        let e = uniform_gate_dtype([16u32, 22].into_iter()).unwrap_err();
        assert!(e.contains("16") && e.contains("22"), "{e}");
        assert!(uniform_gate_dtype(std::iter::empty()).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_ptr_pack_layout() {
        for n in [10usize, 1024 * 10] {
            let gate: Vec<u64> = (0..n as u64).map(|i| 0x1000_0000_0000 + i * 3).collect();
            let up: Vec<u64> = (0..n as u64).map(|i| 0x2000_0000_0000 + i * 5).collect();
            let down: Vec<u64> = (0..n as u64).map(|i| 0x3000_0000_0000 + i * 7).collect();
            let w: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 1.5).collect();
            let b = pack_moe_ptrs(&gate, &up, &down, &w);
            assert_eq!(b.len(), 28 * n);
            let u64_at = |off: usize| u64::from_ne_bytes(b[off..off + 8].try_into().unwrap());
            let f32_at = |off: usize| f32::from_ne_bytes(b[off..off + 4].try_into().unwrap());
            for i in [0, n / 2, n - 1] {
                assert_eq!(u64_at(i * 8), gate[i], "gate n={n} i={i}");
                assert_eq!(u64_at(8 * n + i * 8), up[i], "up n={n} i={i}");
                assert_eq!(u64_at(16 * n + i * 8), down[i], "down n={n} i={i}");
                assert_eq!(f32_at(24 * n + i * 4), w[i], "w n={n} i={i}");
            }
            assert_eq!((24 * n) % 8, 0);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_chunks_pattern_once() {
        for k in [1usize, 10] {
            let mut old = Vec::with_capacity(4 * k);
            for i in 0..k as i32 {
                old.extend_from_slice(&[i, 0, i, 1]);
            }
            assert_eq!(decode_chunks_pattern(k), old, "k={k}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pair_layout_j_major() {
        // 3 rows, k = 2; experts 5 and 9 are shared between rows.
        let routes = vec![
            (vec![5usize, 9], vec![0.7f32, 0.3]),
            (vec![9usize, 5], vec![0.6f32, 0.4]),
            (vec![5usize, 2], vec![0.8f32, 0.2]),
        ];
        let (unique, slot_expert, slot_w) = pair_layout(&routes, 2);
        // slot j*3+t: rank 0 of rows 0..3, then rank 1 of rows 0..3.
        assert_eq!(slot_expert, vec![5, 9, 5, 9, 5, 2]);
        assert_eq!(slot_w, vec![0.7, 0.6, 0.8, 0.3, 0.4, 0.2]);
        assert_eq!(unique, vec![5, 9, 2], "first-seen order, no duplicates");
        for (t, (sel, wts)) in routes.iter().enumerate() {
            for j in 0..2 {
                assert_eq!(slot_expert[j * 3 + t], sel[j]);
                assert_eq!(slot_w[j * 3 + t], wts[j]);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn route_top_k_ties_and_renorm() {
        // 512 distinct logits, then a tie at the 10th place (indices 300 and 7 both 5.5).
        let mut logits: Vec<f32> = (0..512).map(|i| (i % 97) as f32 * 0.01).collect();
        for (r, i) in [11usize, 22, 33, 44, 55, 66, 77, 88, 99].iter().enumerate() {
            logits[*i] = 10.0 - r as f32; // 10..2, strictly descending
        }
        logits[300] = 1.5;
        logits[7] = 1.5; // tie for the 10th place; lower index 7 must win
        let (idx, w) = route_top_k(&logits, 10);
        assert_eq!(idx.len(), 10);
        assert_eq!(&idx[..9], &[11, 22, 33, 44, 55, 66, 77, 88, 99]);
        assert_eq!(idx[9], 7, "tie goes to the lower index");
        for p in idx.windows(2) {
            assert!(logits[p[0]] >= logits[p[1]], "descending order");
        }
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum {sum}");
        // Equals softmax over all 512 renormalised over the selected 10.
        let max = logits.iter().cloned().fold(f32::MIN, f32::max);
        let all: Vec<f64> = logits.iter().map(|&l| ((l - max) as f64).exp()).collect();
        let sel_sum: f64 = idx.iter().map(|&i| all[i]).sum();
        for (j, &i) in idx.iter().enumerate() {
            let want = all[i] / sel_sum;
            assert!((w[j] as f64 - want).abs() < 1e-6, "weight {j}: {} vs {want}", w[j]);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn shexp_q8_0_reads_soa_without_aos() {
        // blk.3 ffn_down_shexp shape (Q8_0, 2560 x 640). The loader empties the AOS view after the SOA
        // convert, so the helper must read the SOA views only: pass a null AOS pointer.
        const NROWS: usize = 2560;
        const NCOLS: usize = 640;
        let nb = NCOLS / 32;
        let gpu = GpuDevice::init().expect("shexp_q8_0_reads_soa_without_aos: GPU init failed");
        let d = 2f32.powi(-6); // fp16 0x2400
        let mut scales: Vec<u8> = Vec::with_capacity(NROWS * nb * 2);
        let mut values: Vec<u8> = Vec::with_capacity(NROWS * NCOLS);
        let mut w = vec![0f32; NROWS * NCOLS];
        for r in 0..NROWS {
            for b in 0..nb {
                scales.extend_from_slice(&0x2400u16.to_le_bytes());
                for i in 0..32 {
                    let q = ((r * 7 + b * 3 + i) % 15) as i32 - 7;
                    values.push(q as i8 as u8);
                    w[r * NCOLS + b * 32 + i] = d * q as f32;
                }
            }
        }
        let mut arena = laiath_kernels::gpu::DeviceArena::new(&gpu, scales.len() + values.len() + 256).unwrap();
        let sv = arena.alloc::<u8>(scales.len()).unwrap();
        sv.copy_from_host(&scales).unwrap();
        let vv = arena.alloc::<u8>(values.len()).unwrap();
        vv.copy_from_host(&values).unwrap();
        let soa = Some((sv.borrow_raw(), vv.borrow_raw()));
        let kq = Some(KQuantSoa::Q8_0 { scales: sv.borrow_raw(), values: vv.borrow_raw() });
        let aos = DeviceView::<u8>::empty();
        for m in [1usize, 3] {
            let x: Vec<f32> = (0..m * NCOLS).map(|j| ((j * 5) % 9) as f32 * 0.125 - 0.5).collect();
            let xd = gpu.alloc::<f32>(x.len()).unwrap();
            xd.copy_from_host(&x).unwrap();
            let od = gpu.alloc::<f32>(m * NROWS).unwrap();
            let rc = unsafe {
                shexp_matvec(
                    &gpu, 8, aos.as_ptr(), &soa, &kq, xd.as_ptr(), od.as_mut_ptr(),
                    m as i32, NROWS as i32, NCOLS as i32,
                )
            };
            assert_eq!(rc, 0, "m={m}");
            gpu.sync();
            let mut out = vec![0f32; m * NROWS];
            od.copy_to_host(&mut out).unwrap();
            for t in 0..m {
                for r in 0..NROWS {
                    let want: f32 = (0..NCOLS).map(|c| w[r * NCOLS + c] * x[t * NCOLS + c]).sum();
                    let got = out[t * NROWS + r];
                    assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "m={m} t={t} r={r}: {got} vs {want}");
                }
            }
        }
    }

    /// FIX8 U5: a device top-k id outside `[0, n_experts)` (or a short readback) is an Err, never a panic.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_plan_from_topk_rejects_bad_id() {
        let (m, n, k) = (3usize, 8usize, 2usize);
        let ids = [5i32, 2, 2, 7, 5, 0];
        let w = [0.6f32, 0.4, 0.7, 0.3, 0.55, 0.45];
        let (unique, slot_expert, slot_w) = build_prefill_plan_from_topk(&ids, &w, m, n, k).unwrap();
        assert_eq!(unique, vec![5, 2, 7, 0]);
        assert_eq!(slot_expert, vec![5, 2, 5, 2, 7, 0]);
        assert_eq!(slot_w, vec![0.6, 0.7, 0.55, 0.4, 0.3, 0.45]);
        // Positive controls: each bad input must fail.
        for (slot, bad) in [(1usize, 8i32), (4, -1)] {
            let mut b = ids;
            b[slot] = bad;
            let e = build_prefill_plan_from_topk(&b, &w, m, n, k).unwrap_err().to_string();
            assert!(e.contains(&format!("id {bad} at slot {slot}")), "message names id and slot: {e}");
        }
        assert!(build_prefill_plan_from_topk(&ids, &w[..5], m, n, k).is_err(), "short w must be Err");
    }

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn device_topk_matches_route_top_k() {
        const N: usize = 512;
        const K: usize = 10;
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut st = 12345u64;
        for _ in 0..64 {
            rows.push((0..N).map(|_| lcg_f32(&mut st)).collect());
        }
        // Ties at the k boundary (10th place shared by indices 300 and 7, 3 more shapes).
        for (a, b) in [(300usize, 7usize), (511, 0), (100, 101), (9, 400)] {
            let mut r: Vec<f32> = (0..N).map(|i| (i % 97) as f32 * 0.01).collect();
            for (j, i) in [11usize, 22, 33, 44, 55, 66, 77, 88, 99].iter().enumerate() {
                if *i != a && *i != b {
                    r[*i] = 10.0 - j as f32;
                }
            }
            r[a] = 1.5;
            r[b] = 1.5;
            rows.push(r);
        }
        // Largest values at sorted positions 8 and 9 (the old `top_val[8]` edge): indices 8 and 9 are the max.
        for (hi, lo) in [(8usize, 9usize), (9, 8)] {
            let mut r: Vec<f32> = (0..N).map(|i| (i % 7) as f32 * 0.01 - 1.0).collect();
            r[hi] = 9.0;
            r[lo] = 8.0;
            rows.push(r);
        }
        rows.push(vec![0.5; N]); // all equal: ids 0..9
        let gpu = GpuDevice::init().expect("device_topk_matches_route_top_k: GPU init failed");
        let lg = gpu.alloc::<f32>(N).unwrap();
        let ti = gpu.alloc::<i32>(K).unwrap();
        let tw = gpu.alloc::<f32>(K).unwrap();
        for (ri, r) in rows.iter().enumerate() {
            lg.copy_from_host(r).unwrap();
            let rc = unsafe { ew::laiath_top_k_softmax(lg.as_ptr(), ti.as_mut_ptr(), tw.as_mut_ptr(), N as i32, K as i32) };
            assert_eq!(rc, 0, "row {ri}");
            gpu.sync();
            let (mut gi, mut gw) = (vec![0i32; K], vec![0f32; K]);
            ti.copy_to_host(&mut gi).unwrap();
            tw.copy_to_host(&mut gw).unwrap();
            let (wi, ww) = route_top_k(r, K);
            let gi_u: Vec<usize> = gi.iter().map(|&v| v as usize).collect();
            assert_eq!(gi_u, wi, "row {ri}: ids/order");
            for j in 0..K {
                assert!((gw[j] - ww[j]).abs() <= 1e-6, "row {ri} w{j}: {} vs {}", gw[j], ww[j]);
            }
        }
        let last = rows.len() - 1;
        lg.copy_from_host(&rows[last]).unwrap();
        unsafe { ew::laiath_top_k_softmax(lg.as_ptr(), ti.as_mut_ptr(), tw.as_mut_ptr(), N as i32, K as i32) };
        gpu.sync();
        let mut gi = vec![0i32; K];
        ti.copy_to_host(&mut gi).unwrap();
        assert_eq!(gi, (0..K as i32).collect::<Vec<_>>(), "all-equal row selects ids 0..9");
    }

    /// Device top-k rows (stride = n) over `m` rows of `logits`, read back as `[m, k]` ids and weights.
    fn device_topk_rows(gpu: &GpuDevice, logits: &[f32], m: usize, n: usize, k: usize) -> (Vec<i32>, Vec<f32>) {
        let lg = gpu.alloc::<f32>(m * n).unwrap();
        let ti = gpu.alloc::<i32>(m * k).unwrap();
        let tw = gpu.alloc::<f32>(m * k).unwrap();
        lg.copy_from_host(&logits[..m * n]).unwrap();
        let rc = unsafe {
            ew::laiath_top_k_softmax_rows(lg.as_ptr(), n as i32, ti.as_mut_ptr(), tw.as_mut_ptr(), n as i32, k as i32, m as i32)
        };
        assert_eq!(rc, 0, "rows top_k_softmax m={m}");
        gpu.sync();
        let (mut gi, mut gw) = (vec![0i32; m * k], vec![0f32; m * k]);
        ti.copy_to_host(&mut gi).unwrap();
        tw.copy_to_host(&mut gw).unwrap();
        (gi, gw)
    }

    /// WP-S1q22 U1: the plan from the device top-k rows equals the host plan (ids, order, weights within 1e-6) on
    /// random rows, tie rows and an all-equal row at m = 2048 and 2049; one NaN row is compared and printed
    /// (no assert: the host and device NaN treatment differ); m-invariance: 4096 rows at once == 2049 + 2047.
    /// Controls: a changed id and a changed weight must fail the comparisons.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_plan_device_equals_host() {
        const N: usize = 512;
        const K: usize = 10;
        let gpu = GpuDevice::init().expect("prefill_plan_device_equals_host: GPU init failed");
        let mut st = 777u64;
        let mut all: Vec<f32> = Vec::with_capacity(4096 * N);
        for _ in 0..4096 * N {
            all.push(lcg_f32(&mut st));
        }
        // Tie rows (rows 100..104): the k-boundary tie shapes of `device_topk_matches_route_top_k`.
        for (ri, (a, b)) in [(300usize, 7usize), (511, 0), (100, 101), (9, 400)].into_iter().enumerate() {
            let r = &mut all[(100 + ri) * N..(101 + ri) * N];
            for (i, v) in r.iter_mut().enumerate() {
                *v = (i % 97) as f32 * 0.01;
            }
            for (j, i) in [11usize, 22, 33, 44, 55, 66, 77, 88, 99].iter().enumerate() {
                if *i != a && *i != b {
                    r[*i] = 10.0 - j as f32;
                }
            }
            r[a] = 1.5;
            r[b] = 1.5;
        }
        all[104 * N..105 * N].fill(0.5); // all equal: ids 0..9
        let mut cases = 0usize;
        for m in [2048usize, 2049] {
            let logits = &all[..m * N];
            let (gi, gw) = device_topk_rows(&gpu, logits, m, N, K);
            let dev = build_prefill_plan_from_topk(&gi, &gw, m, N, K).unwrap();
            let host = build_prefill_plan(logits, m, N, K);
            assert_eq!(dev.0, host.0, "m={m}: unique order");
            assert_eq!(dev.1, host.1, "m={m}: slot_expert");
            let max_dw = dev.2.iter().zip(&host.2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_dw <= 1e-6, "m={m}: slot_w max diff {max_dw}");
            // Positive controls: a changed id and a shifted weight must fail the same comparisons.
            let mut bad_i = gi.clone();
            bad_i[0] = (bad_i[0] + 1) % N as i32;
            let bad = build_prefill_plan_from_topk(&bad_i, &gw, m, N, K).unwrap();
            assert_ne!(bad.1, host.1, "control: a changed id must fail slot_expert equality");
            let mut bad_w = gw.clone();
            bad_w[0] += 1e-3;
            let badw = build_prefill_plan_from_topk(&gi, &bad_w, m, N, K).unwrap();
            let max_bad = badw.2.iter().zip(&host.2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_bad > 1e-6, "control: a shifted weight must exceed the 1e-6 bound");
            cases += 1;
        }
        // NaN row: printed only.
        let mut nan_logits: Vec<f32> = all[..8 * N].to_vec();
        nan_logits[3 * N + 5] = f32::NAN;
        let (ni, nw) = device_topk_rows(&gpu, &nan_logits, 8, N, K);
        let dev_n = build_prefill_plan_from_topk(&ni, &nw, 8, N, K).unwrap();
        let host_n = build_prefill_plan(&nan_logits, 8, N, K);
        let nan_same = (dev_n.0 == host_n.0 && dev_n.1 == host_n.1) as u8;
        // m-invariance: the same 4096 rows at m = 4096 vs m = 2049 + 2047.
        let (fi, fw) = device_topk_rows(&gpu, &all, 4096, N, K);
        let (ai, aw) = device_topk_rows(&gpu, &all[..2049 * N], 2049, N, K);
        let (bi, bw) = device_topk_rows(&gpu, &all[2049 * N..], 2047, N, K);
        let split_i: Vec<i32> = ai.iter().chain(&bi).copied().collect();
        let split_w: Vec<u32> = aw.iter().chain(&bw).map(|v| v.to_bits()).collect();
        let full_w: Vec<u32> = fw.iter().map(|v| v.to_bits()).collect();
        let split_ndiff =
            fi.iter().zip(&split_i).filter(|(a, b)| a != b).count() + full_w.iter().zip(&split_w).filter(|(a, b)| a != b).count();
        assert_eq!(split_ndiff, 0, "m-invariance: device ids/weights differ between m=4096 and 2049+2047");
        println!("RAN pf_plan_device cases={cases} nan_same={nan_same} split_ndiff={split_ndiff}");
    }

    /// WP-S1q22 U2: one real MoE layer, `moe_prefill` (device top-k route) against the `#[cfg(test)]` host oracle
    /// route on the same input: the plan ids/order are asserted equal; rel L2 of `out` and `max_dw` are REPORT.
    /// The oracle plan equals `build_prefill_plan_reference` bitwise (the oracle is HEAD's path).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn moe_prefill_device_topk_onoff() {
        use crate::model::forward::qwen4exp_rows::tests::load_trunk;
        let Some((gpu, weights)) = load_trunk() else { return };
        let (ne, k, hidden, ffn) = (weights.n_experts, weights.n_experts_used, weights.hidden_size, weights.intermediate_size);
        let layer = 3usize.min(weights.layers.len() - 1);
        let mut st = 4242u64;
        for m in [4096usize, 2049] {
            let xs: Vec<f32> = (0..m * hidden).map(|_| lcg_f32(&mut st) * 0.25).collect();
            let x = gpu.alloc::<f32>(m * hidden).unwrap();
            x.copy_from_host(&xs).unwrap();
            let mut s = Qwen4ExpMoePrefillScratch::alloc(&gpu, ne, k, ffn, hidden, m, None).unwrap();
            let out_dev = gpu.alloc::<f32>(m * hidden).unwrap();
            let out_host = gpu.alloc::<f32>(m * hidden).unwrap();
            moe_prefill(&weights, layer, x.as_ptr(), out_dev.as_mut_ptr(), m, 2048, &mut s, &gpu).expect("device route");
            gpu.sync();
            // The router logits and top-k of the device route are still in `s`.
            let mut logits = vec![0f32; m * ne];
            s.logits.copy_to_host(&mut logits).unwrap();
            let (mut gi, mut gw) = (vec![0i32; m * k], vec![0f32; m * k]);
            s.topk_idx.copy_to_host(&mut gi).unwrap();
            s.topk_w.copy_to_host(&mut gw).unwrap();
            moe_prefill_host_oracle(&weights, layer, x.as_ptr(), out_host.as_mut_ptr(), m, 2048, &mut s, &gpu)
                .expect("host oracle route");
            gpu.sync();
            let dev = build_prefill_plan_from_topk(&gi, &gw, m, ne, k).unwrap();
            let host = build_prefill_plan(&logits, m, ne, k);
            assert_eq!(dev.0, host.0, "m={m}: unique order");
            assert_eq!(dev.1, host.1, "m={m}: slot_expert");
            let max_dw = dev.2.iter().zip(&host.2).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let bits = |w: &[f32]| w.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let reference = build_prefill_plan_reference(&logits, m, ne, k);
            let off_ref_ndiff = (host.0 != reference.0) as usize
                + (host.1 != reference.1) as usize
                + (bits(&host.2) != bits(&reference.2)) as usize;
            assert_eq!(off_ref_ndiff, 0, "m={m}: host oracle plan differs from build_prefill_plan_reference");
            let (mut od, mut oh) = (vec![0f32; m * hidden], vec![0f32; m * hidden]);
            out_dev.copy_to_host(&mut od).unwrap();
            out_host.copy_to_host(&mut oh).unwrap();
            let num: f64 = od.iter().zip(&oh).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = oh.iter().map(|b| (*b as f64).powi(2)).sum();
            let rel_out = (num / den.max(1e-30)).sqrt();
            println!("RAN pf_device_topk_onoff m={m} ids_equal=1 rel_out={rel_out:e} max_dw={max_dw:e} off_ref_ndiff={off_ref_ndiff}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn combine_single_launch_matches_loop() {
        const K: usize = 10;
        const H: usize = 4096;
        let gpu = GpuDevice::init().expect("combine_single_launch_matches_loop: GPU init failed");
        let mut st = 777u64;
        for trial in 0..3 {
            let src: Vec<f32> = (0..K * H).map(|_| lcg_f32(&mut st)).collect();
            let w: Vec<f32> = (0..K).map(|_| lcg_f32(&mut st).abs() * 0.25).collect();
            let sd = gpu.alloc::<f32>(K * H).unwrap();
            sd.copy_from_host(&src).unwrap();
            let wd = gpu.alloc::<f32>(K).unwrap();
            wd.copy_from_host(&w).unwrap();
            let d_loop = gpu.alloc::<f32>(H).unwrap();
            let d_one = gpu.alloc::<f32>(H).unwrap();
            d_one.copy_from_host(&vec![f32::NAN; H]).unwrap(); // the combine must overwrite, not accumulate
            unsafe {
                assert_eq!(elementwise::laiath_zero(d_loop.as_mut_ptr(), H as i32), 0);
                for i in 0..K {
                    let rc = elementwise::laiath_scaled_add_ptr(
                        d_loop.as_mut_ptr(), sd.as_ptr().add(i * H), wd.as_ptr().add(i), H as i32,
                    );
                    assert_eq!(rc, 0);
                }
                let rc = ew::laiath_weighted_sum_rows(d_one.as_mut_ptr(), sd.as_ptr(), wd.as_ptr(), K as i32, H as i32);
                assert_eq!(rc, 0);
            }
            gpu.sync();
            let (mut a, mut b) = (vec![0f32; H], vec![0f32; H]);
            d_loop.copy_to_host(&mut a).unwrap();
            d_one.copy_to_host(&mut b).unwrap();
            for i in 0..H {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "trial {trial} elem {i}: {} vs {}", a[i], b[i]);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_arm_launch_budget() {
        // `expert_kernels` counts 3 launches (K2, K1, one combine) however many experts k selects:
        // the combine is not k launches. Router + top-k + resolve + those 3 + shared expert is the
        // per-layer budget. The shared counter is read as a delta (no other test calls it).
        let before = LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
        count_launches(3);
        let after = LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after >= before + 3);
        let per_layer = TABLE_ARM_ROUTED_LAUNCHES + SHEXP_LAUNCHES;
        assert!(per_layer <= 30, "table arm launches per MoE layer {per_layer} > 30");
    }

    // ---- WP7b: table gather groups, preload plan, staging WAR, m-invariance ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_gather_groups_cover() {
        // Mixed residency: expert e is Vram when e % 3 == 0; 100 experts, 90 routed (every expert but e % 10 == 7).
        let n = 100usize;
        let is_vram: Vec<bool> = (0..n).map(|e| e % 3 == 0).collect();
        let unique: Vec<usize> = (0..n).rev().filter(|e| e % 10 != 7).collect();
        let host_ids: Vec<usize> = (0..n).filter(|&e| !is_vram[e]).collect();
        let covers = |plan: &GatherPlan| -> bool {
            let mut seen = std::collections::HashMap::new();
            for &(e, _) in &plan.in_place {
                *seen.entry(e).or_insert(0) += 1;
            }
            for grp in &plan.groups {
                for &(e, _) in &grp.members {
                    *seen.entry(e).or_insert(0) += 1;
                }
            }
            seen.len() == unique.len() && unique.iter().all(|e| seen.get(e) == Some(&1))
        };
        for g in [32usize, 2, 5] {
            for pre in [vec![], super::prefill_preload_plan(&host_ids, g, 4096, 256)] {
                let plan = prefill_gather_groups(&unique, &is_vram, &pre, g, true);
                assert!(covers(&plan), "g={g} pre={}: every routed expert exactly once", pre.len());
                // Vram group in place; staged groups only hold host-tier experts, <= g each.
                assert!(plan.in_place.iter().all(|&(e, s)| is_vram[e] && s == GatherSrc::Vram));
                for (gi, grp) in plan.groups.iter().enumerate() {
                    assert!(grp.members.len() <= g, "group {gi} has {} > {g}", grp.members.len());
                    assert!(grp.members.iter().all(|&(e, slot)| !is_vram[e] && slot < g));
                    assert_eq!(grp.preloaded, !pre.is_empty() && gi < 2);
                    // a preloaded expert that is not routed gets no tile
                    assert!(grp.members.iter().all(|&(e, _)| e % 10 != 7));
                    if grp.preloaded {
                        for &(e, slot) in &grp.members {
                            assert_eq!(pre[gi * g + slot], e, "preloaded slot = position in the preload chunk");
                        }
                    }
                }
                if !pre.is_empty() {
                    assert!(plan.groups.len() >= 2);
                }
            }
        }
        // Staging unavailable: every host-tier expert is zero-copy, no staged group.
        let plan = prefill_gather_groups(&unique, &is_vram, &[], 32, false);
        assert!(plan.groups.is_empty() && covers(&plan));
        assert!(plan.in_place.iter().any(|&(_, s)| s == GatherSrc::ZeroCopy));
        // Positive control: a plan with one member dropped must fail the coverage check.
        let mut bad = prefill_gather_groups(&unique, &is_vram, &[], 32, true);
        bad.groups[0].members.pop();
        assert!(!covers(&bad), "coverage check must fail on a mutated plan");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_preload_plan() {
        let ids: Vec<usize> = (0..100).map(|i| i * 2 + 1).collect();
        let g = 32;
        let p = super::prefill_preload_plan(&ids, g, 4096, 256);
        assert_eq!(p, ids[..64].to_vec(), "first 2*G host ids in index order");
        let few = &ids[..10];
        assert_eq!(super::prefill_preload_plan(few, g, 4096, 256), few.to_vec(), "fewer than 2*G gives all");
        assert!(super::prefill_preload_plan(&ids, g, 255, 256).is_empty(), "m < min_m: no preload");
        assert_eq!(super::prefill_preload_plan(&ids, g, 256, 256).len(), 64, "m == min_m preloads");
        assert_eq!(super::prefill_preload_plan(&ids, g, 1, 0).len(), 64, "min_m 0 is always");
        // m gate: the GEMV path (m == 1) never consumes the preload.
        assert!(!super::preload_applies(1, 0) && !super::preload_applies(1, 1));
        assert!(super::preload_applies(2, 0) && super::preload_applies(256, 256));
        assert!(!super::preload_applies(255, 256));
        assert_eq!(parse_preload_min_m(None), (256, "default"));
        assert_eq!(parse_preload_min_m(Some("0")), (0, "env"));
        assert_eq!(parse_preload_min_m(Some("512")), (512, "env"));
        assert_eq!(parse_preload_min_m(Some("junk")), (256, "default"));
        // Positive control: the plan differs when m < min_m flips.
        assert_ne!(
            super::prefill_preload_plan(&ids, g, 255, 256),
            super::prefill_preload_plan(&ids, g, 256, 256)
        );
    }

    thread_local! {
        /// U2 hook: `Some(v)` records (copy_events_pending(false), copy_events_pending(true)) before each depend.
        pub(super) static DEPEND_HOOK: std::cell::RefCell<Option<Vec<(usize, usize)>>> =
            const { std::cell::RefCell::new(None) };
    }

    thread_local! {
        /// WP20 (RT-V7-11): forces `prefill_dpas_groups` onto the per-group meta fallback.
        pub(super) static FORCE_META_FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// WP20 U1 (DA-42): each packed region equals `pack_kd6_meta` of its group alone; 8 B aligned offsets; the pair
    /// weights at the tail; the total fits `kd6_meta_capacity + KD6_META_SLACK` at m 4096 with all 512 experts;
    /// an oversize pack returns the fallback (`None`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kd6_meta_packed_regions_equal() {
        let (ne, k, m) = (512usize, 10usize, 4096usize);
        let mk = m * k;
        // Every expert is used: pair p -> expert (7p + p / m) % 512 (7 is coprime to 512).
        let slot_expert: Vec<usize> = (0..mk).map(|p| (7 * p + p / m) % ne).collect();
        let mut sets: Vec<Vec<(usize, u64)>> = Vec::new();
        let ids: Vec<usize> = (0..ne).collect();
        sets.push(ids[..16].iter().map(|&e| (e, 0x1000_0000 + e as u64 * 4096)).collect()); // in-place
        for c in ids[16..].chunks(30) {
            sets.push(c.iter().map(|&e| (e, 0x2000_0000 + e as u64 * 4096)).collect());
        }
        assert_eq!(sets.len(), 18, "in-place + 17 staged groups");
        let offs = [0u64, 1000, 2000];
        let specs: Vec<Option<Kd6Spec>> = sets.iter().map(|s| kd6_spec(s, offs, &slot_expert, m)).collect();
        assert!(specs.iter().all(|s| s.is_some()));
        let w_bytes: Vec<u8> = (0..mk).flat_map(|i| (i as f32 * 0.5).to_ne_bytes()).collect();
        let meta_cap = kd6_meta_capacity(ne, mk) + KD6_META_SLACK;
        assert_eq!(kd6_meta_capacity(ne, mk), 517640);
        let pk = pack_kd6_regions(&specs, &w_bytes, meta_cap, meta_cap + 4 * mk).expect("fits");
        let mut end = 0usize;
        for (i, sp) in specs.iter().enumerate() {
            let sp = sp.as_ref().unwrap();
            let (off, offs_r) = pk.regions[i].as_ref().unwrap();
            let (alone, offs_a) = pack_kd6_meta(&sp.gate, &sp.up, &sp.down, &[], &sp.lay);
            assert_eq!(off % 8, 0, "region {i} offset 8-aligned");
            assert!(*off >= end, "region {i} overlaps the previous one");
            assert_eq!(offs_r, &offs_a, "region {i} section offsets");
            assert_eq!(&pk.buf[*off..*off + alone.len()], &alone[..], "region {i} bytes");
            end = off + alone.len();
        }
        assert!(pk.meta_len <= meta_cap && pk.meta_len == end);
        assert_eq!(pk.w_off % 8, 0);
        assert!(pk.w_off >= pk.meta_len);
        assert_eq!(&pk.buf[pk.w_off..], &w_bytes[..], "pair weights at the tail");
        // Positive control: a changed record address must change the region bytes.
        let mut bad = kd6_spec(&sets[1], offs, &slot_expert, m).unwrap();
        bad.gate[0] ^= 1;
        let (bad_bytes, _) = pack_kd6_meta(&bad.gate, &bad.up, &bad.down, &[], &bad.lay);
        let (o1, _) = pk.regions[1].as_ref().unwrap();
        assert_ne!(&pk.buf[*o1..*o1 + bad_bytes.len()], &bad_bytes[..], "control: mutated spec must differ");
        // Oversize: one byte short of the metas, or of the metas + weights, falls back.
        assert!(pack_kd6_regions(&specs, &w_bytes, pk.meta_len - 1, meta_cap + 4 * mk).is_none());
        assert!(pack_kd6_regions(&specs, &w_bytes, meta_cap, pk.w_off + w_bytes.len() - 1).is_none());
    }

    /// Two back-to-back `prefill_dpas_groups` calls with different groups and no readback between them (call A:
    /// 8 staged host-tier groups; call B: all in VRAM, n == 0 staged groups). Returns (A rows, B rows,
    /// (meta_packed, meta_fallback)). `force` = the per-group meta fallback.
    fn packed_pair_run(force: bool) -> (Vec<f32>, Vec<f32>, (usize, usize)) {
        let gpu = GpuDevice::init().expect("GpuDevice::init failed");
        let (ne, k, ffn, hidden, m, g) = (16usize, 4usize, 64usize, 256usize, 32usize, 2usize);
        let mut s = Qwen4ExpMoePrefillScratch::alloc(&gpu, ne, k, ffn, hidden, m, None).unwrap();
        assert!(s.meta_pin.is_some(), "meta_pin must be allocated");
        let (rec, offs) = synth_layout(ffn, hidden);
        let recs = synth_bytes(ne * rec, 7);
        let host = laiath_kernels::gpu::HostBuffer::new(ne * rec).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(recs.as_ptr(), host.as_mut_ptr(), recs.len()) };
        let dev = gpu.alloc::<u8>(ne * rec).unwrap();
        dev.copy_from_host(&recs).unwrap();
        let xd = gpu.alloc::<f32>(m * hidden).unwrap();
        xd.copy_from_host(&synth_x(m * hidden, 3)).unwrap();
        let mk = m * k;
        let routes_a: Vec<(Vec<usize>, Vec<f32>)> =
            (0..m).map(|t| ((0..k).map(|j| (4 * t + j) % ne).collect(), vec![1.0 / k as f32; k])).collect();
        let routes_b: Vec<(Vec<usize>, Vec<f32>)> =
            (0..m).map(|t| ((0..k).map(|j| (3 * t + 5 * j) % ne).collect(), vec![1.0 / k as f32; k])).collect();
        let (ua, sea, swa) = pair_layout(&routes_a, k);
        let (ub, seb, swb) = pair_layout(&routes_b, k);
        let src_h: Vec<(bool, usize)> = (0..ne).map(|e| (false, host.as_ptr() as usize + e * rec)).collect();
        let src_v: Vec<(bool, usize)> = (0..ne).map(|e| (true, dev.as_ptr() as usize + e * rec)).collect();
        let (tga, tgb) = (TableGather { src: &src_h, offs, rec }, TableGather { src: &src_v, offs, rec });
        let mut spare = gpu.alloc::<f32>(mk * hidden).unwrap();
        FORCE_META_FALLBACK.with(|f| f.set(force));
        prefill_dpas_groups(&mut s, &gpu, xd.as_ptr(), m, 16, &ua, &sea, &swa, &tga, &[], g).unwrap();
        assert_eq!(s.meta_copy_pending, !force, "async copies pending after a packed pass, none after the fallback");
        std::mem::swap(&mut s.down, &mut spare); // keep A's rows without a readback
        prefill_dpas_groups(&mut s, &gpu, xd.as_ptr(), m, 16, &ub, &seb, &swb, &tgb, &[], g).unwrap();
        FORCE_META_FALLBACK.with(|f| f.set(false));
        assert_eq!((s.stats.groups, s.stats.staged), (8 + 1, 16 + 0), "A: 8 staged groups, B: one in-place group");
        let b = read_down(&s, &gpu, mk);
        let mut a = vec![0f32; mk * hidden];
        spare.copy_to_host(&mut a).unwrap();
        (a, b, (s.stats.meta_packed, s.stats.meta_fallback))
    }

    /// WP20 U2 (DA-42, RT-V7-8): the packed path equals the forced fallback bit for bit, for two back-to-back
    /// calls with no readback between them (the second with n == 0 staged groups).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_prefill_packed_meta_matches_fallback() {
        let (pa, pb, pstats) = packed_pair_run(false);
        let (fa, fb, _) = packed_pair_run(true);
        assert_eq!(pstats, (2, 0), "both passes took the packed path");
        assert!(pa.iter().chain(&pb).all(|x| x.is_finite()));
        assert!(bits_eq(&pa, &fa), "call A: packed rows differ from the fallback rows");
        assert!(bits_eq(&pb, &fb), "call B: packed rows differ from the fallback rows");
        // Positive control: the two calls use different groups, so their rows differ.
        assert!(!bits_eq(&pa, &pb), "control: A and B rows must differ");
    }

    /// WP20 U4 (RT-V7-11): the forced overflow branch counts `meta_fallback` per layer pass, `meta_packed` = 0.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kd6_meta_fallback_forced() {
        let (fa, fb, fstats) = packed_pair_run(true);
        assert_eq!(fstats, (0, 2), "forced: meta_packed = 0, meta_fallback = layer passes");
        let (pa, pb, _) = packed_pair_run(false);
        assert!(bits_eq(&fa, &pa) && bits_eq(&fb, &pb), "fallback rows equal the packed rows");
    }

    /// Violations of C-B3 rev. t113 (a)-(e) in `ops` (empty = overlap order); `device_wait` = WP-PF8 mode c
    /// rules (f)-(i) replace (c).
    fn schedule_violations(ops: &[super::StageOp], n: usize, device_wait: bool) -> Vec<String> {
        use super::StageOp::*;
        let pos = |op: super::StageOp| ops.iter().position(|&o| o == op);
        // Position of the copy of group g, of either kind (`Copy*(g)`).
        let cpos = |g: usize| pos(Copy(g)).or_else(|| pos(CopyAfterCompute(g)));
        let dep = |lo: usize, hi: usize| ops[lo..hi].iter().any(|&o| o == Depend);
        let mut bad = Vec::new();
        if device_wait && ops.contains(&Sync) {
            bad.push("f: Sync in mode c".into());
        }
        if !device_wait && ops.iter().any(|o| matches!(o, CopyAfterCompute(_))) {
            bad.push("f: CopyAfterCompute outside mode c".into());
        }
        for g in 0..n {
            let gm = pos(Gemm(g)).unwrap();
            let from = cpos(g).unwrap_or(0);
            if !dep(from, gm) {
                bad.push(format!("a: no Depend between Copy*({g}) and Gemm({g})"));
            }
            // (b) copies 0/1 are covered by the single pre-loop Depend, so g >= 1 only.
            if g >= 1 && g + 1 < n {
                let c = cpos(g + 1).unwrap();
                if c < gm && dep(c, gm) {
                    bad.push(format!("b: Depend between Copy*({}) and Gemm({g})", g + 1));
                }
                if c >= gm {
                    bad.push(format!("e: Copy*({}) not before Gemm({g})", g + 1));
                }
            }
            if g + 2 < n && !device_wait {
                let sy = ops[gm..].iter().position(|&o| o == Sync).unwrap() + gm;
                if cpos(g + 2).unwrap() < sy {
                    bad.push(format!("c: Copy({}) before the Sync after Gemm({g})", g + 2));
                }
            }
            if g + 2 < n && device_wait {
                let Some(c) = pos(CopyAfterCompute(g + 2)) else {
                    bad.push(format!("g: copy {} is not a CopyAfterCompute", g + 2));
                    continue;
                };
                if c < gm {
                    bad.push(format!("h: CopyAfterCompute({}) before Gemm({g})", g + 2));
                } else if !dep(gm, c) {
                    // The Depend of g+1 must precede it, else copy g+2 joins GEMM g+1's barrier.
                    bad.push(format!("i: CopyAfterCompute({}) before the Depend after Gemm({g})", g + 2));
                }
            }
        }
        if n > 0 && ops[..pos(Gemm(0)).unwrap()].iter().filter(|&&o| o == Depend).count() != 1 {
            bad.push("d: not exactly one Depend before Gemm(0)".into());
        }
        bad
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn staged_schedule_overlap() {
        use super::StageOp::*;
        for n in [1usize, 2, 3, 8] {
            for after_router in [false, true] {
                for device_wait in [false, true] {
                    let ops = super::staged_schedule(n, after_router, device_wait);
                    let bad = schedule_violations(&ops, n, device_wait);
                    assert!(bad.is_empty(), "n={n} after_router={after_router} device_wait={device_wait}: {bad:?}");
                    assert_eq!(ops.iter().filter(|&&o| matches!(o, Gemm(_))).count(), n);
                }
                // WP-PF8: mode c = today's sequence with the Syncs dropped and Copy(g >= 2) -> CopyAfterCompute.
                let today = super::staged_schedule(n, after_router, false);
                let mapped: Vec<_> = today
                    .iter()
                    .filter(|&&o| o != Sync)
                    .map(|&o| match o {
                        Copy(g) if g >= 2 => CopyAfterCompute(g),
                        o => o,
                    })
                    .collect();
                assert_eq!(super::staged_schedule(n, after_router, true), mapped, "n={n} after_router={after_router}");
            }
        }
        // Today's sequence pinned literally (modes a/b unchanged by WP-PF8).
        assert_eq!(
            super::staged_schedule(3, true, false),
            vec![Copy(0), Copy(1), InPlace, Depend, Gemm(0), Sync, Depend, Copy(2), Gemm(1), Sync, Depend, Gemm(2), Sync]
        );
        // Mode c controls: a copy before the Depend of g+1 violates (i); today's order checked as mode c violates (f).
        let bad_c = vec![InPlace, Depend, Gemm(0), CopyAfterCompute(2), Depend, Gemm(1), Depend, Gemm(2)];
        let bad = schedule_violations(&bad_c, 3, true);
        assert!(bad.iter().any(|b| b.starts_with("i:")), "copy before the Depend must violate (i): {bad:?}");
        let bad = schedule_violations(&super::staged_schedule(3, true, false), 3, true);
        assert!(bad.iter().any(|b| b.starts_with("f:")), "a Sync in mode c must violate (f): {bad:?}");
        // Positive control: the t103 order (Depend at the top of every iteration) fails (b).
        let n = 8;
        let mut old = vec![Copy(0), Copy(1), InPlace];
        for gi in 0..n {
            old.push(Depend);
            old.push(Gemm(gi));
            old.push(Sync);
            if gi + 2 < n {
                old.push(Copy(gi + 2));
            }
        }
        let bad = schedule_violations(&old, n, false);
        assert!(bad.iter().any(|b| b.starts_with("b:")), "t103 order must violate (b): {bad:?}");
        // Fully serial order (each copy after the previous GEMM): violates (e).
        let mut serial = vec![Copy(0), Depend];
        for gi in 0..3usize {
            if gi > 0 {
                serial.push(Copy(gi));
                serial.push(Depend);
            }
            serial.push(Gemm(gi));
            serial.push(Sync);
        }
        let bad = schedule_violations(&serial, 3, false);
        assert!(!bad.is_empty() && bad.iter().any(|b| b.starts_with("e:")), "serial order must violate (e): {bad:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn staging_depend_pending() {
        let gpu = GpuDevice::init().expect("GpuDevice::init failed");
        let (ne, k, ffn, hidden, m, g) = (16usize, 4usize, 64usize, 256usize, 32usize, 2usize);
        let mut s = Qwen4ExpMoePrefillScratch::alloc(&gpu, ne, k, ffn, hidden, m, None).unwrap();
        let (rec, offs) = synth_layout(ffn, hidden);
        let recs = synth_bytes(ne * rec, 7);
        let host = laiath_kernels::gpu::HostBuffer::new(ne * rec).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(recs.as_ptr(), host.as_mut_ptr(), recs.len()) };
        let xd = gpu.alloc::<f32>(m * hidden).unwrap();
        xd.copy_from_host(&synth_x(m * hidden, 3)).unwrap();
        let routes: Vec<(Vec<usize>, Vec<f32>)> =
            (0..m).map(|t| ((0..k).map(|j| (4 * t + j) % ne).collect(), vec![1.0 / k as f32; k])).collect();
        let (unique, slot_expert, slot_w) = pair_layout(&routes, k);
        let mk = m * k;
        let zeros = vec![0f32; mk * hidden];
        let src_h: Vec<(bool, usize)> = (0..ne).map(|e| (false, host.as_ptr() as usize + e * rec)).collect();
        let preload: Vec<usize> = (0..2 * g).collect();
        // WP-PF8 L2-5: arm a = copy queue + Sync, arm b = BCS (mode c when PF8_DEVICE_WAIT); same pending vector,
        // bit-equal rows.
        let mut run_arm = |eng: super::StagingEngine| -> Vec<f32> {
            s.staging_engine = Some(eng);
            assert!(s.ensure_staging(rec));
            // Start with an empty pending list, then preload and run with the hook armed.
            assert_eq!(laiath_kernels::gpu::depend_on_copies(), 0);
            enqueue_preload(&mut s, &preload, g, &src_h, rec).unwrap();
            s.down.copy_from_host(&zeros).unwrap();
            let packed0 = s.stats.meta_packed;
            DEPEND_HOOK.with(|h| *h.borrow_mut() = Some(Vec::new()));
            let tgh = TableGather { src: &src_h, offs, rec };
            let r =
                prefill_dpas_groups(&mut s, &gpu, xd.as_ptr(), m, 16, &unique, &slot_expert, &slot_w, &tgh, &preload, g);
            let rec_pending = DEPEND_HOOK.with(|h| h.borrow_mut().take()).unwrap();
            r.unwrap();
            let rows = read_down(&s, &gpu, mk);
            let main: Vec<usize> = rec_pending.iter().map(|p| p.0).collect();
            let tiers: Vec<usize> = rec_pending.iter().map(|p| p.1).collect();
            assert_eq!(main, vec![4, 0, 2, 2, 2, 2, 2, 2], "{eng:?}: pending copies at each depend");
            assert!(tiers.iter().all(|&t| t == 0), "{eng:?}: no tier copy may join the barrier: {tiers:?}");
            assert_eq!(s.stats.meta_packed, packed0 + 1, "{eng:?}: packed meta (mode c needs it)");
            rows
        };
        let rows_a = run_arm(super::StagingEngine::CopyQueue("test"));
        match laiath_kernels::gpu::prefill_bcs_init() {
            Ok(b) => {
                let rows_b = run_arm(super::StagingEngine::Bcs { device_wait: super::PF8_DEVICE_WAIT });
                eprintln!("ARM bcs device_wait={} engines={} ran=1", super::PF8_DEVICE_WAIT as u8, b.engines);
                assert!(bits_eq(&rows_a, &rows_b), "BCS arm rows must equal the copy-queue arm bit-exactly");
            }
            Err(rc) => {
                eprintln!("SKIP-ARM bcs reason={}", if rc == -1 { "no_copy_ordinal" } else { "init_failed" });
            }
        }
    }

    /// Synthetic expert records `[gate IQ2_XXS | up | down Q2_0]` for ffn=64, hidden=256: (record bytes, plane offsets).
    fn synth_layout(ffn: usize, hidden: usize) -> (usize, [u64; 3]) {
        let gate = ffn * (hidden / 256) * lookup_quant(16).bytes_per_256.unwrap();
        let down = hidden * (ffn / 64) * 18; // Q2_0: 18 bytes per 64 elements
        (2 * gate + down, [0, gate as u64, 2 * gate as u64])
    }

    /// Small finite bytes (< 0x40: every f16 scale field is a small finite number).
    fn synth_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((x >> 33) as u8) & 0x3F
            })
            .collect()
    }

    fn synth_x(n: usize, seed: u64) -> Vec<f32> {
        synth_bytes(n, seed).into_iter().map(|b| (b as f32 - 32.0) / 32.0).collect()
    }

    fn read_down(s: &Qwen4ExpMoePrefillScratch, gpu: &GpuDevice, mk: usize) -> Vec<f32> {
        gpu.sync();
        let mut v = vec![0f32; mk * s.hidden];
        s.down.copy_to_host(&mut v).unwrap();
        v
    }

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn staging_war_no_overwrite() {
        let gpu = GpuDevice::init().expect("GpuDevice::init failed");
        let (ne, k, ffn, hidden, m, g) = (16usize, 4usize, 64usize, 256usize, 32usize, 2usize);
        let mut s = Qwen4ExpMoePrefillScratch::alloc(&gpu, ne, k, ffn, hidden, m, None).unwrap();
        let (rec, offs) = synth_layout(ffn, hidden);
        let recs = synth_bytes(ne * rec, 7);
        let host = laiath_kernels::gpu::HostBuffer::new(ne * rec).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(recs.as_ptr(), host.as_mut_ptr(), recs.len()) };
        let dev = gpu.alloc::<u8>(ne * rec).unwrap();
        dev.copy_from_host(&recs).unwrap();
        let xd = gpu.alloc::<f32>(m * hidden).unwrap();
        xd.copy_from_host(&synth_x(m * hidden, 3)).unwrap();
        // 16 routed experts: row t takes (4t + j) % 16.
        let routes: Vec<(Vec<usize>, Vec<f32>)> =
            (0..m).map(|t| ((0..k).map(|j| (4 * t + j) % ne).collect(), vec![1.0 / k as f32; k])).collect();
        let (unique, slot_expert, slot_w) = pair_layout(&routes, k);
        assert_eq!(unique.len(), 16);
        let mk = m * k;
        let zeros = vec![0f32; mk * hidden];

        // Reference: every expert read from VRAM, no staging.
        let src_v: Vec<(bool, usize)> = (0..ne).map(|e| (true, dev.as_ptr() as usize + e * rec)).collect();
        s.down.copy_from_host(&zeros).unwrap();
        let tg = TableGather { src: &src_v, offs, rec };
        prefill_dpas_groups(&mut s, &gpu, xd.as_ptr(), m, 16, &unique, &slot_expert, &slot_w, &tg, &[], g).unwrap();
        let reference = read_down(&s, &gpu, mk);
        assert_eq!(s.stats.groups, 1);
        s.stats = GatherStats::default();

        // Host tier: 8 groups of g = 2 through the 2 sets, groups 0/1 preloaded.
        let src_h: Vec<(bool, usize)> = (0..ne).map(|e| (false, host.as_ptr() as usize + e * rec)).collect();
        let preload: Vec<usize> = (0..2 * g).collect();
        assert!(s.ensure_staging(rec));
        enqueue_preload(&mut s, &preload, g, &src_h, rec).unwrap();
        s.down.copy_from_host(&zeros).unwrap();
        let tgh = TableGather { src: &src_h, offs, rec };
        prefill_dpas_groups(&mut s, &gpu, xd.as_ptr(), m, 16, &unique, &slot_expert, &slot_w, &tgh, &preload, g)
            .unwrap();
        let got = read_down(&s, &gpu, mk);
        assert_eq!((s.stats.groups, s.stats.staged, s.stats.preload), (8, 16, 4));
        assert!(bits_eq(&reference, &got), "staged groups must equal the all-VRAM rows bit-exactly");

        // Positive control: a changed expert byte must change the rows (the comparison is not vacuous).
        unsafe { *host.as_mut_ptr().add(5 * rec) ^= 0x07 };
        s.down.copy_from_host(&zeros).unwrap();
        enqueue_preload(&mut s, &preload, g, &src_h, rec).unwrap();
        prefill_dpas_groups(&mut s, &gpu, xd.as_ptr(), m, 16, &unique, &slot_expert, &slot_w, &tgh, &preload, g)
            .unwrap();
        assert!(!bits_eq(&reference, &read_down(&s, &gpu, mk)), "mutated expert must change the rows");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_prefill_rows_m_invariant() {
        let gpu = GpuDevice::init().expect("GpuDevice::init failed");
        let (ne, k, ffn, hidden) = (16usize, 4usize, 64usize, 256usize);
        let (m_small, m_big) = (2048usize, 4096usize);
        let mut s = Qwen4ExpMoePrefillScratch::alloc(&gpu, ne, k, ffn, hidden, m_big, None).unwrap();
        let (rec, offs) = synth_layout(ffn, hidden);
        let dev = gpu.alloc::<u8>(ne * rec).unwrap();
        dev.copy_from_host(&synth_bytes(ne * rec, 11)).unwrap();
        let xd = gpu.alloc::<f32>(m_big * hidden).unwrap();
        xd.copy_from_host(&synth_x(m_big * hidden, 5)).unwrap();
        let routes: Vec<(Vec<usize>, Vec<f32>)> = (0..m_big)
            .map(|t| ((0..k).map(|j| (t * 3 + j * 5) % ne).collect(), vec![1.0 / k as f32; k]))
            .collect();
        let src_v: Vec<(bool, usize)> = (0..ne).map(|e| (true, dev.as_ptr() as usize + e * rec)).collect();
        let tg = TableGather { src: &src_v, offs, rec };
        let mut run = |m: usize| -> Vec<f32> {
            let (unique, slot_expert, slot_w) = pair_layout(&routes[..m], k);
            prefill_dpas_groups(&mut s, &gpu, xd.as_ptr(), m, 16, &unique, &slot_expert, &slot_w, &tg, &[], 32)
                .unwrap();
            read_down(&s, &gpu, m * k)
        };
        let small = run(m_small);
        let big = run(m_big);
        let row = |v: &[f32], m: usize, j: usize, t: usize| v[(j * m + t) * hidden..(j * m + t + 1) * hidden].to_vec();
        let mut shifted_differs = false;
        for j in 0..k {
            for t in 0..m_small {
                assert!(
                    bits_eq(&row(&small, m_small, j, t), &row(&big, m_big, j, t)),
                    "row (j={j}, t={t}) differs between m=2048 and m=4096"
                );
                if t + 1 < m_small && !bits_eq(&row(&small, m_small, j, t), &row(&big, m_big, j, t + 1)) {
                    shifted_differs = true;
                }
            }
        }
        // Positive control: comparing against a neighbouring row must fail somewhere.
        assert!(shifted_differs, "row comparison is not vacuous");
    }

    /// WP9 U2 (C-B5, DA-26): `down` of a donor-view scratch (union pre-filled with 0xFF = NaN) is bit-equal to the
    /// owned scratch over all m*k rows. Control: the donor `down` lies inside the union range, the owned one does not.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_prefill_union_views_match_owned() {
        use super::super::qwen4exp_prefill::pf_union_layout;
        let gpu = GpuDevice::init().expect("GpuDevice::init failed");
        let (ne, k, ffn, hidden, m) = (16usize, 4usize, 64usize, 256usize, 300usize);
        let (rec, offs) = synth_layout(ffn, hidden);
        let dev = gpu.alloc::<u8>(ne * rec).unwrap();
        dev.copy_from_host(&synth_bytes(ne * rec, 11)).unwrap();
        let xd = gpu.alloc::<f32>(m * hidden).unwrap();
        xd.copy_from_host(&synth_x(m * hidden, 5)).unwrap();
        let routes: Vec<(Vec<usize>, Vec<f32>)> = (0..m)
            .map(|t| ((0..k).map(|j| (t * 3 + j * 5) % ne).collect(), vec![1.0 / k as f32; k]))
            .collect();
        let src_v: Vec<(bool, usize)> = (0..ne).map(|e| (true, dev.as_ptr() as usize + e * rec)).collect();
        let tg = TableGather { src: &src_v, offs, rec };
        let (unique, slot_expert, slot_w) = pair_layout(&routes, k);

        let layout = pf_union_layout(m, hidden, k, ffn);
        let union = gpu.alloc::<u8>(layout.bytes).unwrap();
        union.copy_from_host(&vec![0xFFu8; layout.bytes]).unwrap();
        let mut owned = Qwen4ExpMoePrefillScratch::alloc(&gpu, ne, k, ffn, hidden, m, None).unwrap();
        let mut view = Qwen4ExpMoePrefillScratch::alloc(&gpu, ne, k, ffn, hidden, m, Some((&union, &layout))).unwrap();
        for s in [&mut owned, &mut view] {
            prefill_dpas_groups(s, &gpu, xd.as_ptr(), m, 16, &unique, &slot_expert, &slot_w, &tg, &[], 32).unwrap();
        }
        let a = read_down(&owned, &gpu, m * k);
        let b = read_down(&view, &gpu, m * k);
        assert!(a.iter().all(|x| x.is_finite()), "owned reference must be finite");
        assert!(bits_eq(&a, &b), "donor-view down differs from the owned down");

        let (lo, hi) = (union.as_ptr() as usize, union.as_ptr() as usize + layout.bytes);
        let inside = |p: usize| p >= lo && p < hi;
        assert!(inside(view.down.as_ptr() as usize), "control: donor down must lie in the union");
        assert!(!inside(owned.down.as_ptr() as usize), "control: owned down must not lie in the union");
        assert_eq!(view.donor_base, lo);
        assert_eq!(owned.donor_base, 0);
    }

    /// WP11 U1 (DA-31): the new plan builder equals the HEAD builder (slot lists, gather order, combine order) on 64
    /// seeded cases; logits are quantized so ties occur, and one case per m carries a NaN row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_prefill_plan_matches_reference() {
        let (n_experts, k) = (512usize, 10usize);
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut checked = 0usize;
        for case in 0..64usize {
            let m = [1usize, 17, 2048, 4096][case % 4];
            // Quantize to 1/8 steps over a narrow range so ties inside a row are common.
            let mut logits: Vec<f32> =
                (0..m * n_experts).map(|_| ((next() % 64) as i32 - 32) as f32 / 8.0).collect();
            if case >= 60 {
                logits[(m / 2) * n_experts + 3] = f32::NAN;
            }
            let new = build_prefill_plan_rows(&logits, m, n_experts, k, PREFILL_PLAN_THREAD_ROWS);
            let serial = build_prefill_plan_rows(&logits, m, n_experts, k, 0);
            assert_eq!(new, serial, "case {case} m={m}: threaded == serial");
            let reference = build_prefill_plan_reference(&logits, m, n_experts, k);
            assert_eq!(new.0, reference.0, "case {case} m={m}: unique order");
            assert_eq!(new.1, reference.1, "case {case} m={m}: slot_expert");
            let bits = |w: &[f32]| w.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&new.2), bits(&reference.2), "case {case} m={m}: slot_w bits");
            // Gather plan under a random residency: same unique list gives the same groups.
            let is_vram: Vec<bool> = (0..n_experts).map(|_| next() % 3 == 0).collect();
            let g = 1 + (next() % 32) as usize;
            let (pn, pr) = (
                prefill_gather_groups(&new.0, &is_vram, &[], g, true),
                prefill_gather_groups(&reference.0, &is_vram, &[], g, true),
            );
            assert_eq!(pn, pr, "case {case} m={m}: gather plan");
            checked += 1;
            if case == 0 {
                // Positive control: a mutated plan (one slot changed) must fail the equality.
                let mut bad2 = new.1.clone();
                bad2[0] = (bad2[0] + 1) % n_experts;
                assert_ne!(bad2, reference.1, "control: a changed slot must fail the equality");
            }
        }
        plan_threads_check();
        assert_eq!(checked, 64);
    }

    /// PF9 U1 extension (C1): thread split vs serial vs reference at the threshold edges, with a NaN row and ties.
    fn plan_threads_check() {
        let (n_experts, k) = (512usize, 10usize);
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for &m in &[1usize, 255, 256, 4032, 4096] {
            let mut logits: Vec<f32> =
                (0..m * n_experts).map(|_| ((next() % 64) as i32 - 32) as f32 / 8.0).collect();
            logits[(m / 2) * n_experts + 3] = f32::NAN;
            let reference = build_prefill_plan_reference(&logits, m, n_experts, k);
            for rows in [0usize, PREFILL_PLAN_THREAD_ROWS, 1, 64] {
                let got = build_prefill_plan_rows(&logits, m, n_experts, k, rows);
                assert_eq!(got.0, reference.0, "m={m} rows={rows}: unique");
                assert_eq!(got.1, reference.1, "m={m} rows={rows}: slot_expert");
                let bits = |w: &[f32]| w.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got.2), bits(&reference.2), "m={m} rows={rows}: slot_w");
            }
        }
    }

    /// PF9 U2 (C2): the bucketed layouts equal the per-group `kd6_layout`.
    #[test]
    fn kd6_layouts_bucketed_equal() {
        let (n_experts, k) = (256usize, 10usize);
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for &m in &[2usize, 64, 4032] {
            // Skewed routing so some experts exceed one 64-pair tile.
            let slot_expert: Vec<usize> = (0..m * k)
                .map(|_| if next() % 4 == 0 { (next() % 8) as usize } else { (next() % n_experts as u64) as usize })
                .collect();
            let mut seen = vec![false; n_experts];
            let mut unique = Vec::new();
            for &e in &slot_expert {
                if !seen[e] {
                    seen[e] = true;
                    unique.push(e);
                }
            }
            let is_vram: Vec<bool> = (0..n_experts).map(|_| next() % 3 == 0).collect();
            let g = 1 + (next() % 32) as usize;
            let plan = prefill_gather_groups(&unique, &is_vram, &[], g, true);
            let mut groups: Vec<Vec<usize>> = vec![plan.in_place.iter().map(|&(e, _)| e).collect()];
            for grp in &plan.groups {
                groups.push(grp.members.iter().map(|&(e, _)| e).collect());
            }
            groups.push(Vec::new());
            groups.push(vec![unique[0]]);
            let got = kd6_layouts_bucketed(&unique, &slot_expert, m, &groups);
            assert_eq!(got.len(), groups.len());
            for (gi, grp) in groups.iter().enumerate() {
                assert_eq!(got[gi], kd6_layout(grp, &slot_expert, m), "m={m} group {gi}");
            }
            // Positive control: a mutated layout must differ.
            let mut bad = kd6_layouts_bucketed(&unique, &slot_expert, m, &groups[..1]);
            if let Some(x) = bad[0].out_idx.first_mut() {
                *x += 1;
                assert_ne!(bad[0], kd6_layout(&groups[0], &slot_expert, m), "control: mutated layout must differ");
            }
        }
    }

    const GATE_N: usize = 512;
    const GATE_H: usize = 2560;

    fn gate_host_vectors(seed: u64, shexp_scale: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut st = seed;
        let router: Vec<f32> = (0..GATE_N * GATE_H).map(|_| lcg_f32(&mut st) * 0.05).collect();
        let shexp: Vec<f32> = (0..GATE_H).map(|_| lcg_f32(&mut st) * 0.05 * shexp_scale).collect();
        let x: Vec<f32> = (0..GATE_H).map(|_| lcg_f32(&mut st)).collect();
        (router, shexp, x)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn shexp_gate_layout_views() {
        use crate::model::weights::{shexp_gate_contiguous, shexp_gate_readback_ok};
        let gpu = GpuDevice::init().expect("shexp_gate_layout_views: GPU init failed");
        let (router_h, shexp_h, _x) = gate_host_vectors(77, 1.0);
        let mut arena =
            laiath_kernels::gpu::DeviceArena::new(&gpu, (GATE_N + 1) * GATE_H * 4 + 4096).unwrap();
        let before = arena.used();
        let router = arena.alloc::<f32>(GATE_N * GATE_H).unwrap();
        router.copy_from_host(&router_h).unwrap();
        let shexp = arena.alloc::<f32>(GATE_H).unwrap();
        shexp.copy_from_host(&shexp_h).unwrap();
        assert_eq!(arena.used() - before, (GATE_N + 1) * GATE_H * 4, "arena advanced by 513 rows exactly");
        assert!(shexp_gate_contiguous(router.as_ptr(), shexp.as_ptr(), GATE_N, GATE_H));
        assert_eq!(shexp.as_ptr(), unsafe { router.as_ptr().add(GATE_N * GATE_H) });
        assert!(shexp_gate_readback_ok(router.as_ptr(), &router_h, &shexp_h, GATE_N, GATE_H), "513-row readback");
        // Positive controls: a flipped host bit and a non-contiguous pair must fail.
        let mut bad = shexp_h.clone();
        bad[GATE_H - 1] = f32::from_bits(bad[GATE_H - 1].to_bits() ^ 1);
        assert!(!shexp_gate_readback_ok(router.as_ptr(), &router_h, &bad, GATE_N, GATE_H), "control: flipped bit");
        let mut arena2 =
            laiath_kernels::gpu::DeviceArena::new(&gpu, (GATE_N + 1) * GATE_H * 4 + 4096).unwrap();
        let r2 = arena2.alloc::<f32>(GATE_N * GATE_H).unwrap();
        let _gap = arena2.alloc::<f32>(4).unwrap();
        let s2 = arena2.alloc::<f32>(GATE_H).unwrap();
        let contiguous = shexp_gate_contiguous(r2.as_ptr(), s2.as_ptr(), GATE_N, GATE_H);
        assert!(!contiguous, "control: a gap breaks contiguity");
        assert_eq!(shexp_gate_source((true, false), contiguous), "layout");
        assert_eq!(shexp_gate_source((true, false), true), "default");
        assert_eq!(shexp_gate_source((false, true), true), "env");
        assert_eq!(parse_shexp_gate_knob(None), (true, false));
        assert_eq!(parse_shexp_gate_knob(Some("0")), (false, true));
        assert_eq!(parse_shexp_gate_knob(Some("1")), (true, true));
    }

    /// Knob-off reference (512-row matvec + dot_sigmoid) and knob-on (513-row matvec + 1-element sigmoid).
    /// The matvec is the batched entry with M = 1, as in `moe_decode`.
    /// Returns (logits_off[512], sh_s_off, logits_on[513], sh_s_on).
    fn run_gate_arms(gpu: &GpuDevice, router_h: &[f32], shexp_h: &[f32], x_h: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
        let mut full: Vec<f32> = router_h.to_vec();
        full.extend_from_slice(shexp_h);
        let router = gpu.alloc::<f32>(full.len()).unwrap();
        router.copy_from_host(&full).unwrap();
        let x = gpu.alloc::<f32>(GATE_H).unwrap();
        x.copy_from_host(x_h).unwrap();
        let lg_off = gpu.alloc::<f32>(GATE_N + 1).unwrap();
        let lg_on = gpu.alloc::<f32>(GATE_N + 1).unwrap();
        let s_off = gpu.alloc::<f32>(1).unwrap();
        let s_on = gpu.alloc::<f32>(1).unwrap();
        unsafe {
            assert_eq!(
                elementwise::laiath_matvec_f32_batched(router.as_ptr(), x.as_ptr(), lg_off.as_mut_ptr(), 1, GATE_N as i32, GATE_H as i32),
                0
            );
            assert_eq!(
                elementwise::laiath_dot_sigmoid(
                    router.as_ptr().add(GATE_N * GATE_H), x.as_ptr(), s_off.as_mut_ptr(), GATE_H as i32
                ),
                0
            );
            assert_eq!(
                elementwise::laiath_matvec_f32_batched(
                    router.as_ptr(), x.as_ptr(), lg_on.as_mut_ptr(), 1, (GATE_N + 1) as i32, GATE_H as i32
                ),
                0
            );
            assert_eq!(
                elementwise::laiath_sigmoid(lg_on.as_ptr().add(GATE_N), s_on.as_mut_ptr(), 1),
                0
            );
        }
        gpu.sync();
        let (mut a, mut b) = (vec![0f32; GATE_N], vec![0f32; GATE_N + 1]);
        lg_off.copy_to_host(&mut a).unwrap();
        lg_on.copy_to_host(&mut b).unwrap();
        let (mut so, mut sn) = (vec![0f32; 1], vec![0f32; 1]);
        s_off.copy_to_host(&mut so).unwrap();
        s_on.copy_to_host(&mut sn).unwrap();
        (a, so[0], b, sn[0])
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn shexp_gate_router_row_bitwise() {
        const K: usize = 10;
        let gpu = GpuDevice::init().expect("shexp_gate_router_row_bitwise: GPU init failed");
        for seed in [1u64, 2, 3, 4] {
            let (router_h, shexp_h, x_h) = gate_host_vectors(seed, 0.1);
            let (off, s_off, on, s_on) = run_gate_arms(&gpu, &router_h, &shexp_h, &x_h);
            for r in 0..GATE_N {
                assert_eq!(off[r].to_bits(), on[r].to_bits(), "seed {seed} logit row {r}");
            }
            assert_eq!(s_off.to_bits(), s_on.to_bits(), "seed {seed} sh_s: {s_off} vs {s_on}");
            // top_k_softmax on the first n_experts of both buffers.
            let (mut idx, mut w) = (Vec::new(), Vec::new());
            for lg in [&off[..], &on[..GATE_N]] {
                let d = gpu.alloc::<f32>(GATE_N).unwrap();
                d.copy_from_host(lg).unwrap();
                let ti = gpu.alloc::<i32>(K).unwrap();
                let tw = gpu.alloc::<f32>(K).unwrap();
                let rc = unsafe { ew::laiath_top_k_softmax(d.as_ptr(), ti.as_mut_ptr(), tw.as_mut_ptr(), GATE_N as i32, K as i32) };
                assert_eq!(rc, 0);
                gpu.sync();
                let (mut gi, mut gw) = (vec![0i32; K], vec![0f32; K]);
                ti.copy_to_host(&mut gi).unwrap();
                tw.copy_to_host(&mut gw).unwrap();
                idx.push(gi);
                w.push(gw);
            }
            assert_eq!(idx[0], idx[1], "seed {seed} top-k ids");
            let wb: Vec<Vec<u32>> = w.iter().map(|v| v.iter().map(|f| f.to_bits()).collect()).collect();
            assert_eq!(wb[0], wb[1], "seed {seed} top-k weights");
        }
        // Positive control: a changed shared-gate element changes sh_s (small-scale gate, not saturated),
        // so the bit comparison above is not vacuous.
        let (router_h, shexp_h, x_h) = gate_host_vectors(1, 0.1);
        let (_, s_ref, _, _) = run_gate_arms(&gpu, &router_h, &shexp_h, &x_h);
        let mut shexp_bad = shexp_h.clone();
        shexp_bad[0] += 1.0;
        let (_, _, _, s_bad) = run_gate_arms(&gpu, &router_h, &shexp_bad, &x_h);
        assert_ne!(s_ref.to_bits(), s_bad.to_bits(), "control: a changed gate row must change sh_s");
    }

    /// The prefill router (`moe_prefill`, tiled entry per multi-row chunk) gives, row by row, the same bits as
    /// the decode router (`moe_decode`, batched entry with M = 1) at the served shape (512 x 2560) and at the
    /// chunk sizes the S4 prefill uses (2048 and a 1746-row tail).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_router_tiled_matches_decode_rows() {
        let gpu = GpuDevice::init().expect("prefill_router_tiled_matches_decode_rows: GPU init failed");
        let (router_h, _shexp, _x) = gate_host_vectors(11, 1.0);
        let router = gpu.alloc::<f32>(GATE_N * GATE_H).unwrap();
        router.copy_from_host(&router_h).unwrap();
        let mut st = 0x9E37_79B9u64;
        for m in [2048usize, 1746] {
            let x_h: Vec<f32> = (0..m * GATE_H).map(|_| lcg_f32(&mut st)).collect();
            let x = gpu.alloc::<f32>(m * GATE_H).unwrap();
            x.copy_from_host(&x_h).unwrap();
            let pre = gpu.alloc::<f32>(m * GATE_N).unwrap();
            let one = gpu.alloc::<f32>(GATE_N).unwrap();
            let rc = unsafe {
                elementwise::laiath_matvec_f32_batched_tiled(
                    router.as_ptr(), x.as_ptr(), pre.as_mut_ptr(), m as i32, GATE_N as i32, GATE_H as i32,
                )
            };
            assert_eq!(rc, 0, "tiled router rc at m={m}");
            gpu.sync();
            let mut pre_h = vec![0f32; m * GATE_N];
            pre.copy_to_host(&mut pre_h).unwrap();
            for t in [0usize, 1, m / 2, m - 1] {
                let rc = unsafe {
                    elementwise::laiath_matvec_f32_batched(
                        router.as_ptr(), x.as_ptr().add(t * GATE_H), one.as_mut_ptr(), 1, GATE_N as i32, GATE_H as i32,
                    )
                };
                assert_eq!(rc, 0);
                gpu.sync();
                let mut one_h = vec![0f32; GATE_N];
                one.copy_to_host(&mut one_h).unwrap();
                for r in 0..GATE_N {
                    assert_eq!(pre_h[t * GATE_N + r].to_bits(), one_h[r].to_bits(), "m={m} token {t} row {r}");
                }
            }
            // Positive control: a different token row gives different logits, so the bit comparison is not vacuous.
            assert_ne!(pre_h[..GATE_N], pre_h[GATE_N..2 * GATE_N], "control: rows 0 and 1 must differ at m={m}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn shexp_gate_router_row_host_arm() {
        const K: usize = 10;
        let gpu = GpuDevice::init().expect("shexp_gate_router_row_host_arm: GPU init failed");
        // Large shared-gate row: its logit dominates, so a 513-long host slice would select id 512.
        let (router_h, mut shexp_h, x_h) = gate_host_vectors(9, 1000.0);
        let (mut off, mut _s, mut on, _) = run_gate_arms(&gpu, &router_h, &shexp_h, &x_h);
        if on[GATE_N] < 0.0 {
            // the shared-gate logit must be large and positive to dominate top-k
            for v in shexp_h.iter_mut() { *v = -*v; }
            let r = run_gate_arms(&gpu, &router_h, &shexp_h, &x_h);
            off = r.0; _s = r.1; on = r.2;
        }
        // Host arm: the n_experts-long logits_host receives the first n_experts device logits.
        let lg = gpu.alloc::<f32>(GATE_N + 1).unwrap();
        lg.copy_from_host(&on).unwrap();
        let mut logits_host = vec![0f32; GATE_N];
        lg.copy_to_host(&mut logits_host).unwrap();
        let (idx_on, w_on) = route_top_k(&logits_host, K);
        let (idx_off, w_off) = route_top_k(&off, K);
        assert_eq!(idx_on, idx_off);
        assert_eq!(
            w_on.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            w_off.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        );
        assert!(idx_on.iter().all(|&e| e < GATE_N), "no expert id >= n_experts");
        // Control: routing over all 513 logits would pick the shared-gate logit as an expert.
        let (idx_bad, _) = route_top_k(&on, K);
        assert!(idx_bad.contains(&GATE_N), "control: 513-long routing selects id 512");
    }

}

#[cfg(test)]
mod q4e_prefill_layer_tests {
    use super::{classify_entries, prefill_layer_line};

    #[test]
    fn prefill_layer_line_format() {
        let rows = [[8, 3, 2, 1, 0, 4096, 6, 2], [8, 4, 4, 0, 0, 0, 8, 0]];
        assert_eq!(
            prefill_layer_line(5, &rows),
            "[q4e_prefill_layer] call=5 ent=[8,8] uniq=[3,4] vram=[2,4] staged=[1,0] zerocopy=[0,0] bytes=[4096,0] evram=[6,8] emiss=[2,0]"
        );
        // Positive control: swapping the evram/emiss columns changes the line.
        assert_ne!(
            prefill_layer_line(5, &rows),
            prefill_layer_line(5, &[[8, 3, 2, 1, 0, 4096, 2, 6], [8, 4, 4, 0, 0, 0, 0, 8]])
        );
    }

    #[test]
    fn prefill_layer_entry_classifier() {
        // Experts 0 and 2 resident, 1 not. Entries: 0,0,0,2,1 (resident 0 repeated).
        let src = [(true, 10), (false, 20), (true, 30)];
        let slot_expert = [0usize, 0, 0, 2, 1];
        let (evram, emiss) = classify_entries(&slot_expert, &src);
        assert_eq!((evram, emiss), (4, 1));
        assert_eq!(evram + emiss, slot_expert.len());
        // Positive control: unique-count (3) differs from entry-count (5); a unique-based count would give 2 resident.
        let mut u = slot_expert.to_vec();
        u.sort_unstable();
        u.dedup();
        assert_eq!(u.len(), 3);
        assert_ne!(u.iter().filter(|&&e| src[e].0).count(), evram);
    }
}

#[cfg(test)]
mod q4e_timing_tests {
    use super::{prefill_call_ms_line, prefill_layer_ms_line};

    #[test]
    fn q4e_timing_prefill_layer_ms_line_format() {
        let rows = [[1.0, 2.0, 3.0, 7.5, 0.5, 0.75], [0.25, 0.0, 4.0, 5.0, 1.5, 2.0]];
        assert_eq!(
            prefill_layer_ms_line(3, &rows),
            "[q4e_prefill_layer_ms] call=3 route=[1.000,0.250] stage=[2.000,0.000] compute=[3.000,4.000] total=[7.500,5.000] pre_router_ms=[0.500,1.500] router_ms=[0.750,2.000]"
        );
        // Positive control: a mutated column order would not match the fixed header order.
        assert_ne!(
            prefill_layer_ms_line(3, &[[2.0, 1.0, 3.0, 7.5, 0.0, 0.0]]),
            prefill_layer_ms_line(3, &[[1.0, 2.0, 3.0, 7.5, 0.0, 0.0]])
        );
    }

    #[test]
    fn q4e_timing_prefill_call_ms_line_format() {
        assert_eq!(prefill_call_ms_line(0, 2048, 123.4567), "[q4e_prefill_call_ms] call=0 m=2048 total=123.457");
    }
}
