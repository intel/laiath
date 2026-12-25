// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// MoE (Mixture of Experts) FFN layer forward pass.
//
// This is the canonical MoE impl -- extracted from forward.rs. Contains:
//   - moe_forward: GPU-resident expert weights (fast path, default + int4-pure)
//   - moe_forward_streaming: expert-cache with ExpertCache LRU (low-VRAM path)

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::GpuDevice;
#[cfg(feature = "sycl")]
use super::super::weights::{ModelWeights, MoeWeights};
#[cfg(feature = "sycl")]
use super::super::forward::ScratchBuffers;
#[cfg(feature = "sycl")]
use super::super::utils::{dequant_matvec_by_dtype_raw as dequant_matvec_by_dtype_raw_fn, moe_group_gemm_min_seq_len};

/// WP-DK1 decision echo input: first m=1 Q4_K shexp outcome of this process
/// (0 = not seen, 1 = merged launch, 2 = fallback to the two old launches).
#[cfg(feature = "sycl")]
pub(crate) static DK1_SHEXP_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether routed gate/up dtypes have a fused SOA-capable kernel arm
/// (Q4_0=2, Q4_K=12, Q5_K=13). When false, `moe_forward_qwen` falls to the
/// per-expert arm, which dereferences the routed AOS pointers directly and
/// therefore genuinely needs the AOS bytes loaded.
///
/// Must stay in sync with the `use_fused` gate below — it IS that gate, and
/// `weights::load_layer_prefill` reads it to decide whether a short prefill
/// chunk still has to pay the full non-pooled AOS reload.
///
/// Under MoE SSD-offload the Q4_0 arm is unreachable rather than
/// AOS-dependent: `convert_routed_soa_from_prefetched` (weights.rs) only
/// builds Q4_K/Q5_K routed SOA from the on-disk store and hard-errors on any
/// other gate/up dtype, so a Q4_0 routed model never reaches this dispatch
/// with an empty AOS.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn routed_gate_up_fused_ok(gate_dtype: u32, up_dtype: u32) -> bool {
    let is_fusable = |d: u32| d == 12 || d == 2 || d == 13;
    is_fusable(gate_dtype) && is_fusable(up_dtype)
}

/// Round 77: cached `LAIATH_MOE_SCATTER_V2` env probe — atomicless inverse-perm scatter.
/// Re-validation of R51B confirmed ~0.5-0.8s iter-2 wall improvement; default ON.
/// Set `LAIATH_MOE_SCATTER_V2=0` to revert to the legacy atomic scatter.
///
/// `pub(crate)`: also read by `scratch.rs::alloc_soa` to decide whether the
/// streaming-deferred grouped scatter needs `moe_g_down_bf16` sized to the
/// FULL `total_hits` (V2 on) or just the per-group cap (V2 off, legacy
/// per-group atomic scatter).
#[cfg(feature = "sycl")]
pub(crate) fn moe_scatter_v2_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("LAIATH_MOE_SCATTER_V2")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true)
    })
}

/// bf16 oneDNN router GEMM `logits[m, n] = in[m, k] @ gate_inp_bf16[n, k]^T`.
///
/// The router logits feed top-k, so a last-bit flip in this GEMM selects a
/// different expert. Under `LAIATH_PREFILL_ONEDNN_DETERMINISTIC` the bf16-input
/// GEMM goes through the deterministic primitive (`utils::onednn_bf16_bt_prefill`),
/// and with no bf16 input this returns `None` so the caller takes the f32
/// matvec router (there is no deterministic f32-input oneDNN variant).
#[cfg(feature = "sycl")]
unsafe fn router_bf16_onednn(
    in_bf16: Option<*const u16>, in_f32: *const f32, gate_bf16: *const u16,
    logits: *mut f32, m: i32, k: i32, n: i32,
) -> Option<i32> {
    match in_bf16 {
        Some(a) => Some(unsafe { super::super::utils::onednn_bf16_bt_prefill(a, gate_bf16, logits, m, k, n) }),
        None if super::super::utils::prefill_onednn_deterministic() => None,
        None => Some(unsafe {
            laiath_kernels::onednn::laiath_onednn_matmul_bf16_bt_f32in(in_f32, gate_bf16, logits, m, k, n)
        }),
    }
}

/// `LAIATH_MOE_PREFILL_PROF=1` (diagnostic only): synced per-stage timers in
/// `moe_forward_prefill_kquant_hybrid`.
#[cfg(feature = "sycl")]
fn moe_prefill_prof_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| laiath_diag::diag_env!("LAIATH_MOE_PREFILL_PROF").as_deref() == Ok("1"))
}

/// MoE expert-group streaming (LAIATH_MOE_EXPERT_STREAM, default ON).
///
/// The prefill MoE group-GEMM / kquant-hybrid paths stage `total_hits =
/// seq_len * n_used` gathered rows in the moe_g_in/gate/up/down_bf16 buffers.
/// At a 4096 chunk this is ~334 MB. Streaming processes experts in G groups,
/// each gathering only its own (~total_hits/G) rows into per-group-sized
/// buffers, and scatter-adds each group's contribution into moe_accum.
///
/// `moe_stream_group_rows()` returns the per-group row CAPACITY that the
/// staging buffers were allocated for in `alloc_soa` (forward.rs). It MUST
/// match the alloc_soa formula exactly, or the per-group gather will overflow
/// the buffer. A single expert receives at most `seq_len` token hits, so the
/// capacity is `max(ceil(total_hits/G), seq_len)` (+16 padding handled by the
/// caller / alloc_soa). When streaming is off (or G<=1), returns
/// `total_hits` so the loop degenerates to ONE group → byte-identical.
#[cfg(feature = "sycl")]
fn moe_stream_groups() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        let on = std::env::var("LAIATH_MOE_EXPERT_STREAM").ok().as_deref() != Some("0");
        if !on { return 1; }
        std::env::var("LAIATH_MOE_EXPERT_STREAM_GROUPS")
            .ok().and_then(|s| s.parse().ok()).filter(|&g| g >= 1).unwrap_or(8)
    })
}

/// Per-group row capacity matching the `alloc_soa` formula (sans the +16
/// padding, which the buffers already include). `total_hits = seq_len*n_used`.
#[cfg(feature = "sycl")]
fn moe_stream_group_rows(seq_len: usize, total_hits: usize) -> usize {
    let g = moe_stream_groups();
    if g <= 1 || seq_len < 65 {
        total_hits
    } else {
        std::cmp::max(total_hits.div_ceil(g), seq_len)
    }
}

/// #5 batched-offload-MoE: cached `LAIATH_OSCAR_BATCHED_OFFLOAD_MOE` probe.
/// When set to "1", the expert-offload streaming path (`moe_forward_streaming`)
/// replaces its per-expert micro-dispatch loop with ONE batched
/// `laiath_moe_fused_q4km_m` call over the 8 gathered SOA experts. Default OFF
/// (any other value / unset) until A/B-proven. Read once at first call.
#[cfg(feature = "sycl")]
fn batched_offload_moe_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("LAIATH_OSCAR_BATCHED_OFFLOAD_MOE").as_deref() == Ok("1")
    })
}

/// Task 07-18 (Qwen36_35B-A3B-pruned-v2 enable) path-proof logging.
///
/// Records, once per distinct `(gate, n_experts)` pair, whether one of the
/// three MoE dispatch gates (`fused_m_ok` / `q4km_routed_fused_ok` /
/// `batched_router_ok`) was taken. This lets a verification run PROVE from
/// stderr which dispatch path the reference (256-expert) vs pruned
/// (192-expert) model actually exercised, instead of inferring it from
/// source reading. One-shot per pair (not per forward pass / per layer) to
/// avoid flooding stderr on this hot path.
#[cfg(feature = "sycl")]
fn moe_log_gate_once(gate: &'static str, n_experts: usize, n_used: usize, seq_len: usize, taken: bool) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: std::sync::OnceLock<Mutex<HashSet<(&'static str, usize, bool)>>> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = seen.lock().unwrap();
    if seen.insert((gate, n_experts, taken)) {
        eprintln!(
            "[LAIATH][moe-path-proof] gate={gate} n_experts={n_experts} n_used={n_used} seq_len={seq_len} taken={taken}"
        );
    }
}

/// Task 07-24 (Qwen36-pruned-v2 MTP verify-path perf gap) per-layer gate diag.
///
/// Unlike `moe_log_gate_once` (which collapses across layers), this logs once
/// per distinct `layer_idx` so a single forward pass reveals WHICH layers trip
/// the `q4km_routed_fused_ok` gate and via WHICH of the three per-layer
/// sub-predicates. The three sub-predicates are weight-derived and static per
/// layer, so one line per layer is fully representative; deduping on
/// `layer_idx` bounds output to ~n_layers lines total (no per-decode-step
/// flooding). Instrumentation only -- does not affect dispatch.
#[cfg(feature = "sycl")]
fn moe_log_layer_diag(
    layer_idx: usize,
    routed_gate_soa_ok: bool,
    routed_up_soa_ok: bool,
    shexp_m_ok: bool,
    taken: bool,
) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: std::sync::OnceLock<Mutex<HashSet<usize>>> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = seen.lock().unwrap();
    if seen.insert(layer_idx) {
        if laiath_diag::diag_env_os!("LAIATH_DBG_MOE_LAYER").is_some() {
            eprintln!(
                "[LAIATH][MOE-LAYER-DIAG] layer={layer_idx} routed_gate_soa_ok={routed_gate_soa_ok} routed_up_soa_ok={routed_up_soa_ok} shexp_m_ok={shexp_m_ok} taken={taken}"
            );
        }
    }
}

/// MoE forward pass for one layer -- fully GPU-resident.
///
/// Only D->H transfer: top-k indices and weights (64 bytes).
/// All expert computation and accumulation stays on GPU.
///
/// `bf16_io_ok`: whether the fused MoE kernel's per-token bf16 I/O path
/// is enabled for seq_len > 1. Callers set this to true when scratch2_bf16
/// is populated for all M tokens (e.g. fast_batched_verify). Default-path
/// callers pass `false`.
#[cfg(feature = "sycl")]
pub(crate) fn moe_forward_qwen(
    moe: &MoeWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    _gpu: &GpuDevice,
    bf16_io_ok: bool,
    layer_idx: usize,
) -> Result<(), anyhow::Error> {
    // Set again below only when the per-token fused arm writes bf16 out only.
    crate::model::forward::qwen::phase_state::set_moe_bf16_out_ran(false);
    // MiniCPM5 (sigmoid + selection-bias router, K-quant AoS experts, ungated shared
    // expert): own path; the softmax router below is unchanged for every other arch.
    if weights.config.expert_gating_sigmoid {
        return moe_forward_minicpm5(moe, weights, buf, seq_len, _gpu, layer_idx);
    }

    // Suppress unused-variable warning on the default (non-int4-pure) path
    // where bf16_io_ok is only consumed inside #[cfg(feature = "int4-pure")] blocks.

    // normed_hidden is in buf.scratch2
    let normed_ptr = buf.scratch2.as_ptr();

    // Import the correct elementwise module at compile time.
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let hidden_size = weights.hidden_size;
    let n_experts = weights.n_experts;
    let n_used = weights.n_experts_used;
    let intermediate = weights.intermediate_size;

    // Per-expert byte sizes (dtype-aware). In Qwen3.6 Q4_K_M the gate/up/down
    // dtypes differ per-layer, so each row is computed from its own dtype.
    // Use the kernel registry (`bytes_per_256`) for block-quant sizing -- one
    // source of truth instead of a match arm sprinkled across call sites.
    let gate_exp_nrows = intermediate;        // 512
    let gate_exp_ncols = hidden_size;         // 2048
    let gate_exp_bytes = gate_exp_nrows * (gate_exp_ncols / 256)
        * super::super::kernels::bytes_per_256(moe.gate_exp_dtype);
    let up_exp_bytes = gate_exp_nrows * (gate_exp_ncols / 256)
        * super::super::kernels::bytes_per_256(moe.up_exp_dtype);
    let down_exp_nrows = hidden_size;         // 2048
    let down_exp_ncols = intermediate;        // 512
    let down_exp_bytes = down_exp_nrows * (down_exp_ncols / 256)
        * super::super::kernels::bytes_per_256(moe.down_exp_dtype);

    let shared_intermediate = weights.intermediate_size; // 512

    // Use the fused kernel whenever gate/up are fusable dtypes. Q4_K (12) or
    // Q4_0 (2) gate/up. The C-side fused kernel dispatches on gate_up_dtype and
    // down_dtype internally, so both dtype families work through the fused path
    // once their batched ESIMD kernels are in place. The per-expert fallback
    // below uses dtype-aware shared-expert calls, which is correct for both
    // Qwen3.5 (uniform Q4_K/Q5_K/Q8_0) and Qwen3.6 (mixed per-layer
    // Q4_K/Q6_K down + Q8_0/Q6_K shexp).
    // Fusable gate/up dtypes: Q4_0 (2), Q4_K (12), Q5_K (13). All three have a
    // SOA fused gate+up+SwiGLU kernel on the MoE routed-expert hot path.
    let use_fused = routed_gate_up_fused_ok(moe.gate_exp_dtype, moe.up_exp_dtype);

    // TEMP DIAGNOSTIC (D-1): resolve Scenario X vs Y — is the pruned model's
    // routed gate/up fusable (use_fused=true → single-submit fused path) or not
    // (use_fused=false → ~13-submit/token per-expert path). Logged once/process.
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[LAIATH][MOE-DIAG] n_experts={} use_fused={} gate_exp_dtype={} up_exp_dtype={} down_exp_dtype={}",
                n_experts, use_fused, moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype
            );
        }
    }

    // -----------------------------------------------------------------
    // int4-pure only: Prefill group-GEMM early return.
    // When seq_len is large enough AND all routed-expert dtypes are Q4_0
    // SOA, batch per-expert work via DPAS GEMM.
    // -----------------------------------------------------------------
    #[cfg(feature = "sycl")]
    {
        let q4_0_routed_all = moe.gate_exp_dtype == 2
            && moe.up_exp_dtype == 2
            && moe.down_exp_dtype == 2
            && moe.gate_exps_soa.is_some()
            && moe.up_exps_soa.is_some()
            && moe.down_exps_soa.is_some();
        if seq_len >= moe_group_gemm_min_seq_len() && q4_0_routed_all {
            return moe_forward_prefill_group_gemm_qwen(moe, weights, buf, seq_len, _gpu);
        }
    }

    // -----------------------------------------------------------------
    // K-quant Option A prefill hybrid (Q4_K / Q5_K routed gate+up+down).
    // Per-expert oneDNN dispatch for each active expert. Replaces the
    // per-token `laiath_moe_fused_q4km_m` kernel for prefill seq_len ≥ 65.
    //
    // Measured at seq_len=1348: Q4_K_M TTFT 17s→5.7s (−67%),
    //                           Q5_K_M TTFT 19s→5.9s (−69%).
    //
    // Default ON. Set LAIATH_KQUANT_MOE_OPTA=0 to fall back to the
    // per-token fused kernel.
    // -----------------------------------------------------------------
    #[cfg(feature = "sycl")]
    {
        let kquant_routed = (moe.gate_exp_dtype == 12 || moe.gate_exp_dtype == 13)
            && (moe.up_exp_dtype == 12 || moe.up_exp_dtype == 13);
        let opta_kquant_on = std::env::var("LAIATH_KQUANT_MOE_OPTA").ok().as_deref() != Some("0");
        if opta_kquant_on
            && seq_len >= moe_group_gemm_min_seq_len()
            && kquant_routed
        {
            match moe_forward_prefill_kquant_hybrid(moe, weights, buf, seq_len, _gpu, layer_idx) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    // Under MoE SSD-offload, `skip_routed_experts=true` means
                    // `moe.gate_exps` (and up/down) is genuinely empty AOS, so
                    // the only viable routed path is the SOA one.
                    //
                    // NOTE (check pass): the per-token fused arm below is NOT
                    // numerically unsafe here — `laiath_moe_fused_int4`
                    // dispatches on `have_q4k_soa` / `have_q5k_soa` /
                    // `have_q*k_down_soa` and never dereferences the AOS
                    // `gate_exps`/`up_exps`/`down_exps` pointers when those SOA
                    // views are populated, which `convert_layer_soa`'s
                    // `prefetched` arm guarantees (it hard-errors on any dtype
                    // without a SOA-only reader — weights.rs:1568/1577/1597).
                    // What the fall-through actually costs under SSD-offload is
                    // the prefill perf cliff the hybrid exists to avoid
                    // (measured 17s -> 5.7s TTFT at seq_len=1348), silently, on
                    // a path where the AOS bytes were deliberately not loaded.
                    // Fail loudly instead of degrading ~3x without a hard
                    // signal. See the check report: whether a hard error or a
                    // slow-but-correct fall-through is the right policy here is
                    // a product decision, not a correctness one.
                    if super::super::expert_ssd_store::moe_ssd_enabled() && moe.gate_exps.len() == 0 {
                        return Err(anyhow::anyhow!(
                            "moe-ssd-offload: kquant hybrid prefill failed and routed AOS is empty \
                             (skip_routed_experts=true) -- refusing to fall through to the per-token \
                             fused arm, which is correct but ~3x slower and would hide this failure: {e}"
                        ));
                    }
                    eprintln!("[LAIATH] kquant MoE Option A fell through: {e}. Using per-token fused.");
                    // fall through to the existing path below
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // int4-pure only: M-batched fused MoE (token x expert_slot x row grid).
    // -----------------------------------------------------------------
    #[cfg(feature = "sycl")]
    {
        let q4_0_routed_all = moe.gate_exp_dtype == 2
            && moe.up_exp_dtype == 2
            && moe.down_exp_dtype == 2
            && moe.gate_exps_soa.is_some()
            && moe.up_exps_soa.is_some()
            && moe.down_exps_soa.is_some();
        let fused_m_enabled =
            std::env::var("LAIATH_BATCHED_MOE_FUSED_M").ok().as_deref() != Some("0");
        let fused_m_ok = fused_m_enabled
            && seq_len > 1
            && bf16_io_ok
            && q4_0_routed_all
            && moe.shexp_dtype == 2
            && moe.gate_shexp_soa.is_some()
            && moe.up_shexp_soa.is_some()
            && moe.down_shexp_soa.is_some()
            && buf.scratch2_bf16.is_some()
            && buf.moe_accum_bf16.is_some()
            && n_experts == 256
            && n_used == 8;
        moe_log_gate_once("fused_m_ok", n_experts, n_used, seq_len, fused_m_ok);

        if fused_m_ok {
            let gi_bf_opt = moe.gate_inp_bf16.as_ref();
            let s2bf_opt = buf.scratch2_bf16.as_ref();
            if let (Some(gi_bf), Some(s2bf)) = (gi_bf_opt, s2bf_opt) {
                let rc = unsafe {
                    elementwise::laiath_esimd_matvec_bf16_m(
                        gi_bf.as_ptr(),
                        s2bf.as_ptr(),
                        buf.moe_g_logits.as_mut_ptr(),
                        n_experts as i32, hidden_size as i32, seq_len as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE fused_m bf16 router (multi-M) failed")); }
                let rc = unsafe {
                    elementwise::laiath_top_k_softmax_batched(
                        buf.moe_g_logits.as_ptr(),
                        buf.moe_g_topk_idx.as_mut_ptr(),
                        buf.moe_g_topk_wgt.as_mut_ptr(),
                        seq_len as i32, n_experts as i32, n_used as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE fused_m top-k (batched) failed")); }
            } else {
                let rc = unsafe {
                    elementwise::laiath_matvec_f32_batched(
                        moe.gate_inp.as_ptr() as *const f32,
                        normed_ptr,
                        buf.moe_g_logits.as_mut_ptr(),
                        seq_len as i32, n_experts as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE fused_m batched router failed")); }
                let rc = unsafe {
                    elementwise::laiath_top_k_softmax_batched(
                        buf.moe_g_logits.as_ptr(),
                        buf.moe_g_topk_idx.as_mut_ptr(),
                        buf.moe_g_topk_wgt.as_mut_ptr(),
                        seq_len as i32, n_experts as i32, n_used as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE fused_m batched top-k failed")); }
            }

            // SOA pointers (non-null asserted by q4_0_routed_all + SOA checks).
            let (ge_sc, ge_qs) = moe.gate_exps_soa.as_ref().map(|(s,q)| (s.as_ptr(), q.as_ptr())).unwrap();
            let (ue_sc, ue_qs) = moe.up_exps_soa.as_ref().map(|(s,q)| (s.as_ptr(), q.as_ptr())).unwrap();
            let (de_sc, de_qs) = moe.down_exps_soa.as_ref().map(|(s,q)| (s.as_ptr(), q.as_ptr())).unwrap();
            let (gs_sc, gs_qs) = moe.gate_shexp_soa.as_ref().map(|(s,q)| (s.as_ptr(), q.as_ptr())).unwrap();
            let (us_sc, us_qs) = moe.up_shexp_soa.as_ref().map(|(s,q)| (s.as_ptr(), q.as_ptr())).unwrap();
            let (ds_sc, ds_qs) = moe.down_shexp_soa.as_ref().map(|(s,q)| (s.as_ptr(), q.as_ptr())).unwrap();

            let s2bf = buf.scratch2_bf16.as_ref().unwrap();
            let acbf = buf.moe_accum_bf16.as_mut().unwrap();

            let rc = unsafe {
                elementwise::laiath_moe_fused_m(
                    ge_sc, ge_qs, ue_sc, ue_qs, de_sc, de_qs,
                    moe.gate_shexp.as_ptr(), moe.up_shexp.as_ptr(), moe.down_shexp.as_ptr(),
                    moe.gate_inp_shexp.as_ptr() as *const f32,
                    gs_sc, gs_qs, us_sc, us_qs, ds_sc, ds_qs,
                    s2bf.as_ptr(), acbf.as_mut_ptr(),
                    buf.moe_g_topk_idx.as_ptr() as *const i32,
                    buf.moe_g_topk_wgt.as_ptr(),
                    n_used as i32,
                    intermediate as i32, hidden_size as i32, shared_intermediate as i32,
                    moe.shexp_dtype as i32,
                    buf.shared_gate_out.as_mut_ptr(),
                    buf.shared_up_out.as_mut_ptr(),
                    buf.shared_act.as_mut_ptr(),
                    buf.shared_down.as_mut_ptr(),
                    buf.shared_gate_scalar.as_mut_ptr(),
                    seq_len as i32,
                )
            };
            if rc != 0 {
                // Fall through to per-token path on any failure.
                eprintln!("[LAIATH] moe_fused_m returned {rc}, falling back to per-token loop");
            } else {
                return Ok(());
            }
        }
    }

    // -----------------------------------------------------------------
    // int4-pure only: Multi-M fused MoE for Q4_K_M models.
    //
    // Active when:
    //   * fused_m_ok is false (not a Q4_0-pure model)
    //   * seq_len > 1 AND bf16_io_ok (verify path with bf16 I/O)
    //   * Q4_K SOA gate/up experts are populated
    //   * Q4_K or Q6_K SOA down experts are populated (or AOS fallback)
    //   * bf16 I/O buffers populated (scratch2_bf16 / moe_accum_bf16)
    //   * n_experts == 256 && n_used == 8 (standard Qwen3.6 MoE)
    //
    // Dispatches `laiath_moe_fused_q4km_m` + multi-M shexp kernels, matching
    // the OLD repo's verify-path trace exactly. Preserves the 97% accept rate
    // on Q4_K_M by dispatching the same kernel sequence validated in OLD.
    // Falls through to the per-token loop on kernel failure.
    // -----------------------------------------------------------------
    #[cfg(feature = "sycl")]
    {
        let fused_m_enabled =
            std::env::var("LAIATH_BATCHED_MOE_FUSED_M").ok().as_deref() != Some("0");
        // Routed gate/up SOA is either Q4_K (Q4_K_M) or Q5_K (Q5_K_M); at least
        // one of each pair must be populated for the fused multi-M path.
        let routed_gate_soa_ok = moe.gate_exps_q4k_soa.is_some()
            || moe.gate_exps_q5k_soa.is_some();
        let routed_up_soa_ok = moe.up_exps_q4k_soa.is_some()
            || moe.up_exps_q5k_soa.is_some();
        // The fused multi-M path only computes the shared expert when its
        // shexp dispatch supports the model's shexp dtype (Q8_0/8 or Q6_K/14).
        // For any other shexp dtype (e.g. Q4_K/12 on pruned-v2) the shexp
        // contribution would be silently dropped, so exclude this path from
        // the entry gate and fall through to the per-token loop, which
        // handles Q4_K shexp (and the independent down_shexp_dtype) correctly.
        let shexp_m_ok = match moe.shexp_dtype {
            8 => {
                matches!(&moe.gate_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q8_0 { .. }))
                && matches!(&moe.up_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q8_0 { .. }))
                && matches!(&moe.down_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q8_0 { .. }))
            }
            // Qwen3.6-pruned-v2: gate/up shexp are uniformly Q4_K; down_shexp is a
            // per-layer Q6_K/Q4_K mix (20 layers each, use_more_bits recipe). The
            // multi-M dispatch below pairs the Q4_K gate+up kernel with either the
            // Q6_K or Q4_K down kernel, selected per-layer on down_shexp_kq_soa.
            12 => {
                matches!(&moe.gate_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q4K { .. }))
                && matches!(&moe.up_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q4K { .. }))
                && matches!(&moe.down_shexp_kq_soa,
                            Some(super::super::weights::KQuantSoa::Q4K { .. })
                            | Some(super::super::weights::KQuantSoa::Q6K { .. }))
            }
            14 => {
                matches!(&moe.gate_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q6K { .. }))
                && matches!(&moe.up_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q6K { .. }))
                && matches!(&moe.down_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q6K { .. }))
            }
            _ => false,
        };
        let q4km_routed_fused_ok = fused_m_enabled
            && seq_len > 1
            && bf16_io_ok
            && buf.scratch2_bf16.is_some()
            && buf.moe_accum_bf16.is_some()
            && (n_experts == 256 || n_experts == 192 || n_experts == 144)
            && n_used == 8
            && routed_gate_soa_ok
            && routed_up_soa_ok
            && shexp_m_ok
            && moe.gate_inp_bf16.is_some();
        moe_log_gate_once("q4km_routed_fused_ok", n_experts, n_used, seq_len, q4km_routed_fused_ok);
        moe_log_layer_diag(layer_idx, routed_gate_soa_ok, routed_up_soa_ok, shexp_m_ok, q4km_routed_fused_ok);

        // R2R batch-invariance fix: the dtype set the decode-order
        // m-row MoE serves (Qwen3.6 UD-Q4_K_M: Q4_K gate/up SOA, Q5_K or Q6_K
        // down SOA, Q8_0 shexp SOA, 256 experts top-8: the seq=1 ESIMD router).
        if !q4km_routed_fused_ok && super::super::utils::decode_order_m_active() {
            super::super::utils::record_decode_order_decline(
                "moe_routed", "q4km_routed_fused_ok=false");
        }
        let decode_order_moe = q4km_routed_fused_ok && super::super::utils::decode_order_m_active() && {
            let ok = moe.gate_exp_dtype == 12 && moe.up_exp_dtype == 12
                && moe.gate_exps_q4k_soa.is_some() && moe.up_exps_q4k_soa.is_some()
                && ((moe.down_exp_dtype == 13 && moe.down_exps_q5k_soa.is_some())
                    || (moe.down_exp_dtype == 14 && moe.down_exps_q6k_soa.is_some()))
                && moe.shexp_dtype == 8 && moe.down_shexp_dtype == 8
                && n_experts == 256 && n_used == 8
                && hidden_size >= 2048 && hidden_size % 512 == 0;
            if !ok {
                super::super::utils::record_decode_order_decline(
                    "moe_routed",
                    &format!("gate_up={} down={} shexp={} n_experts={n_experts}",
                        moe.gate_exp_dtype, moe.down_exp_dtype, moe.shexp_dtype));
            }
            ok
        };
        if decode_order_moe {
            // Batched AR decode in the seq=1 decode order. Router: the m-row
            // bf16 matvec (the seq=1 `laiath_esimd_matvec_bf16` body per row),
            // then the m-row form of the seq=1 ESIMD top-k (same heap slot
            // order and softmax), then the m-row decode-order MoE (seq=1 routed
            // + Q8_0 shexp bodies). Any kernel rc != 0 is an Err (no fallback).
            use super::super::weights::KQuantSoa;
            let gi_bf = moe.gate_inp_bf16.as_ref().unwrap();
            let s2bf = buf.scratch2_bf16.as_ref().unwrap();
            let rc = unsafe {
                elementwise::laiath_esimd_matvec_bf16_m(
                    gi_bf.as_ptr(), s2bf.as_ptr(), buf.moe_g_logits.as_mut_ptr(),
                    n_experts as i32, hidden_size as i32, seq_len as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE decode-order router (m={seq_len}) failed rc={rc}")); }
            let rc = unsafe {
                elementwise::laiath_top_k_softmax_decode_order_m(
                    buf.moe_g_logits.as_ptr(),
                    buf.moe_g_topk_idx.as_mut_ptr(),
                    buf.moe_g_topk_wgt.as_mut_ptr(),
                    n_experts as i32, n_used as i32, seq_len as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE decode-order top-k (n_experts={n_experts}, m={seq_len}) failed rc={rc}")); }
            let q4 = |s: &Option<super::super::weights::Q4kSoaExperts>| s.as_ref()
                .map(|s| (s.d.as_ptr(), s.dmin.as_ptr(), s.scales.as_ptr(), s.qs.as_ptr()))
                .unwrap_or((std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()));
            let (g_d, g_dmin, g_sc, g_qs) = q4(&moe.gate_exps_q4k_soa);
            let (u_d, u_dmin, u_sc, u_qs) = q4(&moe.up_exps_q4k_soa);
            let (d5_d, d5_dmin, d5_sc, d5_qh, d5_qs) = moe.down_exps_q5k_soa.as_ref()
                .map(|s| (s.d.as_ptr(), s.dmin.as_ptr(), s.scales.as_ptr(), s.qh.as_ptr(), s.qs.as_ptr()))
                .unwrap_or((std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()));
            let (d6_ql, d6_qh, d6_sc, d6_d) = moe.down_exps_q6k_soa.as_ref()
                .map(|s| (s.ql.as_ptr(), s.qh.as_ptr(), s.scales.as_ptr(), s.d.as_ptr()))
                .unwrap_or((std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()));
            let q8 = |s: &Option<KQuantSoa>| match s {
                Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                _ => (std::ptr::null(), std::ptr::null()),
            };
            let (gs_sc, gs_v) = q8(&moe.gate_shexp_kq_soa);
            let (us_sc, us_v) = q8(&moe.up_shexp_kq_soa);
            let (ds_sc, ds_v) = q8(&moe.down_shexp_kq_soa);
            let acbf = buf.moe_accum_bf16.as_mut().unwrap();
            let rc = unsafe {
                elementwise::laiath_moe_fused_decode_order_m(
                    g_d, g_dmin, g_sc, g_qs, u_d, u_dmin, u_sc, u_qs,
                    d5_d, d5_dmin, d5_sc, d5_qh, d5_qs,
                    d6_ql, d6_qh, d6_sc, d6_d,
                    gs_sc, gs_v, us_sc, us_v, ds_sc, ds_v,
                    moe.gate_inp_shexp.as_ptr() as *const f32,
                    s2bf.as_ptr(), acbf.as_mut_ptr(),
                    buf.moe_g_topk_idx.as_ptr() as *const i32,
                    buf.moe_g_topk_wgt.as_ptr(),
                    n_used as i32, intermediate as i32, hidden_size as i32, shared_intermediate as i32,
                    moe.gate_exp_dtype as i32, moe.down_exp_dtype as i32, moe.shexp_dtype as i32,
                    seq_len as i32,
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "MoE decode-order m-row (gate_up={} down={} shexp={} m={seq_len}) failed rc={rc}: \
                     no decode-order form for this dtype set",
                    moe.gate_exp_dtype, moe.down_exp_dtype, moe.shexp_dtype));
            }
            return Ok(());
        }
        if q4km_routed_fused_ok {
            // Step 1: Batched router + top-k for all M tokens.
            let gi_bf = moe.gate_inp_bf16.as_ref().unwrap();
            let s2bf = buf.scratch2_bf16.as_ref().unwrap();
            let rc = unsafe {
                elementwise::laiath_esimd_matvec_bf16_m(
                    gi_bf.as_ptr(),
                    s2bf.as_ptr(),
                    buf.moe_g_logits.as_mut_ptr(),
                    n_experts as i32, hidden_size as i32, seq_len as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m bf16 router (multi-M) failed")); }
            let rc = unsafe {
                elementwise::laiath_top_k_softmax_batched(
                    buf.moe_g_logits.as_ptr(),
                    buf.moe_g_topk_idx.as_mut_ptr(),
                    buf.moe_g_topk_wgt.as_mut_ptr(),
                    seq_len as i32, n_experts as i32, n_used as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m top-k (batched) failed")); }

            // Step 2: Gather gate/up SOA pointers. Q4_K and Q5_K are mutually
            // exclusive per model; one tuple is all-null, the other is populated.
            let (ge_q4k_d, ge_q4k_dmin, ge_q4k_sc, ge_q4k_qs) =
                moe.gate_exps_q4k_soa.as_ref()
                    .map(|s| (s.d.as_ptr(), s.dmin.as_ptr(),
                              s.scales.as_ptr(), s.qs.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null(),
                                std::ptr::null(), std::ptr::null()));
            let (ue_q4k_d, ue_q4k_dmin, ue_q4k_sc, ue_q4k_qs) =
                moe.up_exps_q4k_soa.as_ref()
                    .map(|s| (s.d.as_ptr(), s.dmin.as_ptr(),
                              s.scales.as_ptr(), s.qs.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null(),
                                std::ptr::null(), std::ptr::null()));
            let (ge_q5k_d, ge_q5k_dmin, ge_q5k_sc, ge_q5k_qh, ge_q5k_qs) =
                moe.gate_exps_q5k_soa.as_ref()
                    .map(|s| (s.d.as_ptr(), s.dmin.as_ptr(),
                              s.scales.as_ptr(), s.qh.as_ptr(), s.qs.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null(),
                                std::ptr::null(), std::ptr::null(),
                                std::ptr::null()));
            let (ue_q5k_d, ue_q5k_dmin, ue_q5k_sc, ue_q5k_qh, ue_q5k_qs) =
                moe.up_exps_q5k_soa.as_ref()
                    .map(|s| (s.d.as_ptr(), s.dmin.as_ptr(),
                              s.scales.as_ptr(), s.qh.as_ptr(), s.qs.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null(),
                                std::ptr::null(), std::ptr::null(),
                                std::ptr::null()));

            // Down-proj: Q4_K SOA or Q6_K SOA or Q8_0 SOA or AOS (per-layer dtype).
            let (de_q4k_d, de_q4k_dmin, de_q4k_sc, de_q4k_qs) =
                moe.down_exps_q4k_soa.as_ref()
                    .map(|soa| (soa.d.as_ptr(), soa.dmin.as_ptr(),
                                soa.scales.as_ptr(), soa.qs.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null(),
                                std::ptr::null(), std::ptr::null()));
            let (de_q6k_ql, de_q6k_qh, de_q6k_sc, de_q6k_d) =
                moe.down_exps_q6k_soa.as_ref()
                    .map(|soa| (soa.ql.as_ptr(), soa.qh.as_ptr(),
                                soa.scales.as_ptr(), soa.d.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null(),
                                std::ptr::null(), std::ptr::null()));
            // Q8_0 SOA pointers for routed down experts (the 3 Q5_K_M Q8_0-down layers).
            let (de_q8_0_sc, de_q8_0_val) =
                moe.down_exps_q8_0_soa.as_ref()
                    .map(|soa| (soa.scales.as_ptr(), soa.values.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null()));
            // Q5_K SOA pointers for routed down experts (UD-Q4_K_M).
            let (de_q5k_d, de_q5k_dmin, de_q5k_sc, de_q5k_qh, de_q5k_qs) =
                moe.down_exps_q5k_soa.as_ref()
                    .map(|soa| (soa.d.as_ptr(), soa.dmin.as_ptr(),
                                soa.scales.as_ptr(), soa.qh.as_ptr(),
                                soa.qs.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null(),
                                std::ptr::null(), std::ptr::null(),
                                std::ptr::null()));

            let acbf = buf.moe_accum_bf16.as_mut().unwrap();

            let rc = unsafe {
                elementwise::laiath_moe_fused_q4km_m(
                    ge_q4k_d, ge_q4k_dmin, ge_q4k_sc, ge_q4k_qs,
                    ue_q4k_d, ue_q4k_dmin, ue_q4k_sc, ue_q4k_qs,
                    ge_q5k_d, ge_q5k_dmin, ge_q5k_sc, ge_q5k_qh, ge_q5k_qs,
                    ue_q5k_d, ue_q5k_dmin, ue_q5k_sc, ue_q5k_qh, ue_q5k_qs,
                    moe.down_exps.as_ptr(), down_exp_bytes as i64,
                    de_q4k_d, de_q4k_dmin, de_q4k_sc, de_q4k_qs,
                    de_q6k_ql, de_q6k_qh, de_q6k_sc, de_q6k_d,
                    de_q8_0_sc, de_q8_0_val,
                    de_q5k_d, de_q5k_dmin, de_q5k_sc, de_q5k_qh, de_q5k_qs,
                    s2bf.as_ptr(), acbf.as_mut_ptr(),
                    buf.moe_g_topk_idx.as_ptr() as *const i32,
                    buf.moe_g_topk_wgt.as_ptr(),
                    n_used as i32,
                    intermediate as i32, hidden_size as i32,
                    moe.gate_exp_dtype as i32,
                    moe.down_exp_dtype as i32,
                    seq_len as i32,
                )
            };
            if rc == 0 {
                // Routed experts done. Shared expert: dispatch multi-M _m
                // kernels for Q8_0 / Q6_K. Matches OLD forward_int4.rs:3230.
                let shexp_m_ok = match moe.shexp_dtype {
                    8 => {
                        matches!(&moe.gate_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q8_0 { .. }))
                        && matches!(&moe.up_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q8_0 { .. }))
                        && matches!(&moe.down_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q8_0 { .. }))
                    }
                    12 => {
                        matches!(&moe.gate_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q4K { .. }))
                        && matches!(&moe.up_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q4K { .. }))
                        && matches!(&moe.down_shexp_kq_soa,
                                    Some(super::super::weights::KQuantSoa::Q4K { .. })
                                    | Some(super::super::weights::KQuantSoa::Q6K { .. }))
                    }
                    14 => {
                        matches!(&moe.gate_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q6K { .. }))
                        && matches!(&moe.up_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q6K { .. }))
                        && matches!(&moe.down_shexp_kq_soa, Some(super::super::weights::KQuantSoa::Q6K { .. }))
                    }
                    _ => false,
                };

                if shexp_m_ok {
                    let s2bf_ptr = s2bf.as_ptr();
                    let acbf_ptr = acbf.as_mut_ptr();
                    // Reuse existing shared_* scratch instead of the oversized
                    // moe_g_gate (allocated at seq_len * n_used * intermediate,
                    // but shexp only needs seq_len * intermediate — 8x waste)
                    // and moe_g_weights (seq_len * n_used, but shexp_scalar is
                    // a single scalar per token). Drops ~130 MB at seq=8K.
                    let shexp_act_ptr = buf.shared_act.as_mut_ptr();
                    let shexp_scalar_ptr = buf.shared_gate_scalar.as_mut_ptr();

                    use super::super::weights::KQuantSoa;
                    match moe.shexp_dtype {
                        8 => {
                            let (gs_sc, gs_val) = match &moe.gate_shexp_kq_soa {
                                Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                                _ => unreachable!(),
                            };
                            let (us_sc, us_val) = match &moe.up_shexp_kq_soa {
                                Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                                _ => unreachable!(),
                            };
                            let (ds_sc, ds_val) = match &moe.down_shexp_kq_soa {
                                Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                                _ => unreachable!(),
                            };
                            let rc = unsafe {
                                laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(
                                    gs_sc, gs_val, us_sc, us_val,
                                    s2bf_ptr,
                                    shexp_act_ptr,
                                    moe.gate_inp_shexp.as_ptr() as *const f32,
                                    shexp_scalar_ptr,
                                    shared_intermediate as i32, hidden_size as i32, seq_len as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m shexp Q8_0 gate+up+swiglu+dot_sigmoid failed")); }
                            let rc = unsafe {
                                laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(
                                    ds_sc, ds_val,
                                    shexp_act_ptr as *const f32,
                                    acbf_ptr,
                                    shexp_scalar_ptr as *const f32,
                                    hidden_size as i32, shared_intermediate as i32, seq_len as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m shexp Q8_0 down+scaled_accum failed")); }
                        }
                        12 => {
                            // pruned-v2: Q4_K gate/up; down is per-layer Q6_K OR Q4_K (selected below).
                            let (g_d, g_dmin, g_sc, g_qs) = match &moe.gate_shexp_kq_soa {
                                Some(KQuantSoa::Q4K { d, dmin, scales, qs }) =>
                                    (d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr()),
                                _ => unreachable!(),
                            };
                            let (u_d, u_dmin, u_sc, u_qs) = match &moe.up_shexp_kq_soa {
                                Some(KQuantSoa::Q4K { d, dmin, scales, qs }) =>
                                    (d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr()),
                                _ => unreachable!(),
                            };
                            let rc = unsafe {
                                laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(
                                    g_d, g_dmin, g_sc, g_qs,
                                    u_d, u_dmin, u_sc, u_qs,
                                    s2bf_ptr,
                                    shexp_act_ptr,
                                    moe.gate_inp_shexp.as_ptr() as *const f32,
                                    shexp_scalar_ptr,
                                    shared_intermediate as i32, hidden_size as i32, seq_len as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m shexp Q4_K gate+up+swiglu+dot_sigmoid failed")); }
                            match &moe.down_shexp_kq_soa {
                                Some(KQuantSoa::Q6K { ql, qh, scales, d }) => {
                                    let rc = unsafe {
                                        laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
                                            ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                                            shexp_act_ptr as *const f32,
                                            acbf_ptr,
                                            shexp_scalar_ptr as *const f32,
                                            hidden_size as i32, shared_intermediate as i32, seq_len as i32,
                                        )
                                    };
                                    if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m shexp Q4_K/Q6_K down+scaled_accum failed")); }
                                }
                                Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => {
                                    let rc = unsafe {
                                        laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(
                                            d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                                            shexp_act_ptr as *const f32,
                                            acbf_ptr,
                                            shexp_scalar_ptr as *const f32,
                                            hidden_size as i32, shared_intermediate as i32, seq_len as i32,
                                        )
                                    };
                                    if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m shexp Q4_K down+scaled_accum failed")); }
                                }
                                _ => unreachable!(),
                            }
                        }
                        14 => {
                            let (g_ql, g_qh, g_sc, g_d) = match &moe.gate_shexp_kq_soa {
                                Some(KQuantSoa::Q6K { ql, qh, scales, d }) =>
                                    (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                                _ => unreachable!(),
                            };
                            let (u_ql, u_qh, u_sc, u_d) = match &moe.up_shexp_kq_soa {
                                Some(KQuantSoa::Q6K { ql, qh, scales, d }) =>
                                    (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                                _ => unreachable!(),
                            };
                            let (d_ql, d_qh, d_sc, d_d) = match &moe.down_shexp_kq_soa {
                                Some(KQuantSoa::Q6K { ql, qh, scales, d }) =>
                                    (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                                _ => unreachable!(),
                            };
                            let rc = unsafe {
                                laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(
                                    g_ql, g_qh, g_sc, g_d,
                                    u_ql, u_qh, u_sc, u_d,
                                    s2bf_ptr,
                                    shexp_act_ptr,
                                    moe.gate_inp_shexp.as_ptr() as *const f32,
                                    shexp_scalar_ptr,
                                    shared_intermediate as i32, hidden_size as i32, seq_len as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m shexp Q6_K gate+up+swiglu+dot_sigmoid failed")); }
                            let rc = unsafe {
                                laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
                                    d_ql, d_qh, d_sc, d_d,
                                    shexp_act_ptr as *const f32,
                                    acbf_ptr,
                                    shexp_scalar_ptr as *const f32,
                                    hidden_size as i32, shared_intermediate as i32, seq_len as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("MoE q4km_m shexp Q6_K down+scaled_accum failed")); }
                        }
                        _ => {}
                    }
                }
                return Ok(());
            } else {
                eprintln!("[LAIATH] moe_fused_q4km_m returned {rc}, falling back to per-token loop");
            }
        }
    }

    // -----------------------------------------------------------------
    // int4-pure only: Prefill/verify batched router + top-k.
    // -----------------------------------------------------------------
    // D2 (task 07-18): test-only override. Unlike `fused_m_ok` /
    // `q4km_routed_fused_ok` above, this predicate previously had no env
    // override, so a reference-model (256-expert) verification run could
    // never be forced onto the same "batched router + per-token fallback"
    // path the pruned (192-expert) model takes automatically (it fails the
    // `n_experts == 256` check below). Reuses the SAME
    // `LAIATH_BATCHED_MOE_FUSED_M` env var as the other two gates rather
    // than introducing a second flag: all three gates gate the same "M-
    // batched fused MoE" family and are meant to be disabled together for a
    // same-path comparison. Default (unset) == `true` == unchanged
    // production behavior; only `LAIATH_BATCHED_MOE_FUSED_M=0` forces this
    // (and the other two) to `false`.
    let batched_router_fused_m_enabled =
        std::env::var("LAIATH_BATCHED_MOE_FUSED_M").ok().as_deref() != Some("0");
    let batched_router_ok = batched_router_fused_m_enabled
        && seq_len > 1 && (n_experts == 256 || n_experts == 192 || n_experts == 144) && n_used == 8;
    moe_log_gate_once("batched_router_ok", n_experts, n_used, seq_len, batched_router_ok);

    {
        let verify_bf16_router_ok = batched_router_ok
            && bf16_io_ok
            && moe.gate_inp_bf16.is_some()
            && buf.scratch2_bf16.is_some();
        if verify_bf16_router_ok {
            let gi_bf = moe.gate_inp_bf16.as_ref().unwrap();
            let s2bf = buf.scratch2_bf16.as_ref().unwrap();
            let rc = unsafe {
                elementwise::laiath_esimd_matvec_bf16_m(
                    gi_bf.as_ptr(),
                    s2bf.as_ptr(),
                    buf.moe_g_logits.as_mut_ptr(),
                    n_experts as i32, hidden_size as i32, seq_len as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE verify bf16 router (multi-M) failed")); }
            let rc = unsafe {
                elementwise::laiath_top_k_softmax_batched(
                    buf.moe_g_logits.as_ptr(),
                    buf.moe_g_topk_idx.as_mut_ptr() as *mut i32,
                    buf.moe_g_topk_wgt.as_mut_ptr(),
                    seq_len as i32, n_experts as i32, n_used as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE verify top-k (batched) failed")); }
        } else if batched_router_ok {
            // Round-9 Phase 9A: when gate_inp_bf16 is populated AND seq_len
            // is large enough, dispatch the oneDNN bf16 router GEMM (XMX
            // bf16). Halves DRAM traffic on the dominant prefill cost
            // (router was 28.6% of prefill device time per Round-3 trace).
            // Disabled at runtime by setting LAIATH_BF16_ROUTER=0.
            let bf16_router_on = moe.gate_inp_bf16.is_some()
                && seq_len as i32 >= super::super::utils::ROUND9_BF16_BT_MIN_M
                && std::env::var("LAIATH_BF16_ROUTER").ok().as_deref() != Some("0");
            let mut router_done = false;
            if bf16_router_on {
                let gi_bf = moe.gate_inp_bf16.as_ref().unwrap();
                // Round-17: prefer the true bf16-input variant
                // (`_bf16_bt`) when scratch2_bf16 is populated — saves the
                // ~500 ms/iter f32→bf16 internal staging done by `_f32in`.
                // Lossless because scratch2_bf16 == high-16 of the
                // already-maybe_roundtrip'd f32 scratch2.
                let rc = unsafe {
                    router_bf16_onednn(
                        buf.scratch2_bf16.as_ref().map(|b| b.as_ptr() as *const u16),
                        normed_ptr,
                        gi_bf.as_ptr(),
                        buf.moe_g_logits.as_mut_ptr(),
                        seq_len as i32, hidden_size as i32, n_experts as i32,
                    )
                };
                match rc {
                    Some(0) => router_done = true,
                    Some(rc) => eprintln!("[LAIATH] router bf16 oneDNN rc={rc}, falling through to f32 batched"),
                    None => {}
                }
            }
            if !router_done {
                let rc = unsafe {
                    elementwise::laiath_matvec_f32_batched(
                        moe.gate_inp.as_ptr() as *const f32,
                        normed_ptr,
                        buf.moe_g_logits.as_mut_ptr(),
                        seq_len as i32, n_experts as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE prefill batched router failed")); }
            }
            let rc = unsafe {
                elementwise::laiath_top_k_softmax_batched(
                    buf.moe_g_logits.as_ptr(),
                    buf.moe_g_topk_idx.as_mut_ptr(),
                    buf.moe_g_topk_wgt.as_mut_ptr(),
                    seq_len as i32, n_experts as i32, n_used as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE prefill batched top-k failed")); }
        }
    }

    for t in 0..seq_len {
        let token_ptr = unsafe { normed_ptr.offset((t * hidden_size) as isize) };
        let accum_ptr = unsafe { buf.moe_accum.as_mut_ptr().offset((t * hidden_size) as isize) };

        // Per-token top-k indices/weights pointers. In batched-router mode
        // (int4-pure only) we point at slices of the pre-filled buffers;
        // otherwise we compute per-token router/topk below.
        let (topk_idx_ptr, topk_wgt_ptr) = if batched_router_ok {
            {
                unsafe {
                    (
                        buf.moe_g_topk_idx.as_ptr().offset((t * n_used) as isize) as *const i32,
                        buf.moe_g_topk_wgt.as_ptr().offset((t * n_used) as isize) as *const f32,
                    )
                }
            }
        } else {
            // Per-token router. int4-pure decode (seq=1) uses bf16 variants
            // when available; default path uses f32 only.
            let rc = {
                if seq_len == 1 {
                    if let (Some(s2bf), Some(gi_bf)) = (&buf.scratch2_bf16, &moe.gate_inp_bf16) {
                        let bf16_ptr = unsafe { s2bf.as_ptr().offset((t * hidden_size) as isize) };
                        unsafe {
                            elementwise::laiath_esimd_matvec_bf16(
                                gi_bf.as_ptr(), bf16_ptr,
                                buf.router_logits.as_mut_ptr(),
                                n_experts as i32, hidden_size as i32,
                            )
                        }
                    } else if let Some(ref s2bf) = buf.scratch2_bf16 {
                        let bf16_ptr = unsafe { s2bf.as_ptr().offset((t * hidden_size) as isize) };
                        unsafe {
                            elementwise::laiath_matvec_f32w_bf16in(
                                moe.gate_inp.as_ptr() as *const f32, bf16_ptr,
                                buf.router_logits.as_mut_ptr(),
                                n_experts as i32, hidden_size as i32,
                            )
                        }
                    } else {
                        unsafe {
                            elementwise::laiath_matvec_f32(
                                moe.gate_inp.as_ptr() as *const f32, token_ptr,
                                buf.router_logits.as_mut_ptr(),
                                n_experts as i32, hidden_size as i32,
                            )
                        }
                    }
                } else {
                    unsafe {
                        elementwise::laiath_matvec_f32(
                            moe.gate_inp.as_ptr() as *const f32, token_ptr,
                            buf.router_logits.as_mut_ptr(),
                            n_experts as i32, hidden_size as i32,
                        )
                    }
                }
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE router matvec failed")); }

            // GPU top-k + softmax
            let rc = unsafe {
                elementwise::laiath_top_k_softmax(
                    buf.router_logits.as_ptr(),
                    buf.top_k_indices.as_mut_ptr(),
                    buf.top_k_weights.as_mut_ptr(),
                    n_experts as i32, n_used as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE GPU top-k failed")); }
            (buf.top_k_indices.as_ptr() as *const i32, buf.top_k_weights.as_ptr() as *const f32)
        };

        // On the default path topk_idx_ptr/topk_wgt_ptr are unused
        // because the fused kernel reads top_k_indices/weights directly as
        // *const u8 (different pointer type). Suppress the warning.

        if use_fused {
            // Fused MoE kernel, no CPU sync. The fused kernel internally
            // dispatches on down_exp_dtype (Q4_K/Q5_K/Q6_K) and shexp_dtype
            // (Q8_0/Q6_K), so it covers Qwen3.5 (Q4_K/Q5_K/Q8_0) AND Qwen3.6
            // (mixed Q4_K/Q6_K down + Q8_0/Q6_K shexp per-layer).
            let rc = unsafe {
                // Shared-expert SOA pointers (null when not converted).
                let (g_sc, g_qs) = moe.gate_shexp_soa.as_ref()
                    .map(|(s, v)| (s.as_ptr(), v.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null()));
                let (u_sc, u_qs) = moe.up_shexp_soa.as_ref()
                    .map(|(s, v)| (s.as_ptr(), v.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null()));
                let (d_sc, d_qs) = moe.down_shexp_soa.as_ref()
                    .map(|(s, v)| (s.as_ptr(), v.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null()));
                // Routed-expert SOA pointers (null when not converted).
                let (ge_sc, ge_qs) = moe.gate_exps_soa.as_ref()
                    .map(|(s, v)| (s.as_ptr(), v.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null()));
                let (ue_sc, ue_qs) = moe.up_exps_soa.as_ref()
                    .map(|(s, v)| (s.as_ptr(), v.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null()));
                let (de_sc, de_qs) = moe.down_exps_soa.as_ref()
                    .map(|(s, v)| (s.as_ptr(), v.as_ptr()))
                    .unwrap_or((std::ptr::null(), std::ptr::null()));
                // Q4_K SOA pointers for gate/up experts (4-view each).
                // When non-null AND gate_up_dtype==Q4_K, the C-side fused kernel
                // dispatches the aligned SOA bf16in path.
                let (ge_q4k_d, ge_q4k_dmin, ge_q4k_sc, ge_q4k_qs) =
                    moe.gate_exps_q4k_soa.as_ref()
                        .map(|soa| (soa.d.as_ptr(), soa.dmin.as_ptr(),
                                    soa.scales.as_ptr(), soa.qs.as_ptr()))
                        .unwrap_or((std::ptr::null(), std::ptr::null(),
                                    std::ptr::null(), std::ptr::null()));
                let (ue_q4k_d, ue_q4k_dmin, ue_q4k_sc, ue_q4k_qs) =
                    moe.up_exps_q4k_soa.as_ref()
                        .map(|soa| (soa.d.as_ptr(), soa.dmin.as_ptr(),
                                    soa.scales.as_ptr(), soa.qs.as_ptr()))
                        .unwrap_or((std::ptr::null(), std::ptr::null(),
                                    std::ptr::null(), std::ptr::null()));
                // Q5_K SOA pointers for gate/up experts (5-view: d, dmin, scales, qh, qs).
                // Non-null when gate_up_dtype == Q5_K (Q5_K_M).
                let (ge_q5k_d, ge_q5k_dmin, ge_q5k_sc, ge_q5k_qh, ge_q5k_qs) =
                    moe.gate_exps_q5k_soa.as_ref()
                        .map(|soa| (soa.d.as_ptr(), soa.dmin.as_ptr(),
                                    soa.scales.as_ptr(), soa.qh.as_ptr(),
                                    soa.qs.as_ptr()))
                        .unwrap_or((std::ptr::null(), std::ptr::null(),
                                    std::ptr::null(), std::ptr::null(),
                                    std::ptr::null()));
                let (ue_q5k_d, ue_q5k_dmin, ue_q5k_sc, ue_q5k_qh, ue_q5k_qs) =
                    moe.up_exps_q5k_soa.as_ref()
                        .map(|soa| (soa.d.as_ptr(), soa.dmin.as_ptr(),
                                    soa.scales.as_ptr(), soa.qh.as_ptr(),
                                    soa.qs.as_ptr()))
                        .unwrap_or((std::ptr::null(), std::ptr::null(),
                                    std::ptr::null(), std::ptr::null(),
                                    std::ptr::null()));
                // Shexp Q8_0 SOA pointers (KQuantSoa::Q8_0 { scales, values }).
                use super::super::weights::KQuantSoa;
                let (gs_q8_sc, gs_q8_val) = match &moe.gate_shexp_kq_soa {
                    Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null()),
                };
                let (us_q8_sc, us_q8_val) = match &moe.up_shexp_kq_soa {
                    Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null()),
                };
                let (ds_q8_sc, ds_q8_val) = match &moe.down_shexp_kq_soa {
                    Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null()),
                };
                // Shexp Q6_K SOA pointers (KQuantSoa::Q6K { ql, qh, scales, d }).
                let (gs_q6k_ql, gs_q6k_qh, gs_q6k_sc, gs_q6k_d) = match &moe.gate_shexp_kq_soa {
                    Some(KQuantSoa::Q6K { ql, qh, scales, d }) => (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                };
                let (us_q6k_ql, us_q6k_qh, us_q6k_sc, us_q6k_d) = match &moe.up_shexp_kq_soa {
                    Some(KQuantSoa::Q6K { ql, qh, scales, d }) => (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                };
                let (ds_q6k_ql, ds_q6k_qh, ds_q6k_sc, ds_q6k_d) = match &moe.down_shexp_kq_soa {
                    Some(KQuantSoa::Q6K { ql, qh, scales, d }) => (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                };
                // Shexp Q4_K SOA pointers (KQuantSoa::Q4K { d, dmin, scales, qs }).
                // Non-null when shexp_dtype == Q4_K (Qwen3.6 pruned-v2). The Q4_K
                // shexp AOS handle is freed at load time (kq_arena drop), so the
                // fused kernel's Q4_K shexp branch reads these retained SOA planes.
                let (gs_q4k_d, gs_q4k_dmin, gs_q4k_sc, gs_q4k_qs) = match &moe.gate_shexp_kq_soa {
                    Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => (d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                };
                let (us_q4k_d, us_q4k_dmin, us_q4k_sc, us_q4k_qs) = match &moe.up_shexp_kq_soa {
                    Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => (d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                };
                let (ds_q4k_d, ds_q4k_dmin, ds_q4k_sc, ds_q4k_qs) = match &moe.down_shexp_kq_soa {
                    Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => (d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr()),
                    _ => (std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null()),
                };
                // Down-exps Q4_K SOA pointers (4-view: d, dmin, scales, qs).
                let (de_q4k_d, de_q4k_dmin, de_q4k_sc, de_q4k_qs) =
                    moe.down_exps_q4k_soa.as_ref()
                        .map(|soa| (soa.d.as_ptr(), soa.dmin.as_ptr(),
                                    soa.scales.as_ptr(), soa.qs.as_ptr()))
                        .unwrap_or((std::ptr::null(), std::ptr::null(),
                                    std::ptr::null(), std::ptr::null()));
                // Down-exps Q6_K SOA pointers (4-view: ql, qh, scales, d).
                let (de_q6k_ql, de_q6k_qh, de_q6k_sc, de_q6k_d) =
                    moe.down_exps_q6k_soa.as_ref()
                        .map(|soa| (soa.ql.as_ptr(), soa.qh.as_ptr(),
                                    soa.scales.as_ptr(), soa.d.as_ptr()))
                        .unwrap_or((std::ptr::null(), std::ptr::null(),
                                    std::ptr::null(), std::ptr::null()));
                // Down-exps Q8_0 SOA pointers (2-view: scales, values).
                let (de_q8_0_sc, de_q8_0_val) =
                    moe.down_exps_q8_0_soa.as_ref()
                        .map(|soa| (soa.scales.as_ptr(), soa.values.as_ptr()))
                        .unwrap_or((std::ptr::null(), std::ptr::null()));
                // Down-exps Q5_K SOA pointers (5-view: d, dmin, scales, qh, qs).
                // Non-null on UD-Q4_K_M (ffn_down_exps = Q5_K).
                let (de_q5k_d, de_q5k_dmin, de_q5k_sc, de_q5k_qh, de_q5k_qs) =
                    moe.down_exps_q5k_soa.as_ref()
                        .map(|soa| (soa.d.as_ptr(), soa.dmin.as_ptr(),
                                    soa.scales.as_ptr(), soa.qh.as_ptr(),
                                    soa.qs.as_ptr()))
                        .unwrap_or((std::ptr::null(), std::ptr::null(),
                                    std::ptr::null(), std::ptr::null(),
                                    std::ptr::null()));
                // int4-pure: 86-arg fused kernel with Q4_0/Q4_K/Q5_K/Q6_K/Q8_0 SOA + bf16 pointers.
                elementwise::laiath_moe_fused(
                    moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(), moe.down_exps.as_ptr(),
                    moe.gate_shexp.as_ptr(), moe.up_shexp.as_ptr(), moe.down_shexp.as_ptr(),
                    moe.gate_inp_shexp.as_ptr() as *const f32,
                    token_ptr, accum_ptr,
                    topk_idx_ptr, topk_wgt_ptr,
                    n_used as i32,
                    intermediate as i32, hidden_size as i32, shared_intermediate as i32,
                    gate_exp_bytes as i64, up_exp_bytes as i64, down_exp_bytes as i64,
                    buf.expert_gate.as_mut_ptr(), buf.expert_up.as_mut_ptr(),
                    buf.expert_act.as_mut_ptr(), buf.expert_down.as_mut_ptr(),
                    buf.shared_gate_out.as_mut_ptr(), buf.shared_up_out.as_mut_ptr(),
                    buf.shared_act.as_mut_ptr(), buf.shared_down.as_mut_ptr(),
                    buf.shared_gate_scalar.as_mut_ptr(),
                    moe.down_exp_dtype as i32,
                    moe.shexp_dtype as i32,
                    moe.gate_exp_dtype as i32,
                    // down_shexp's OWN dtype -- independent of shexp_dtype
                    // (pruned-v2 requantizes down_shexp to Q6_K while
                    // gate/up_shexp stay Q4_K; see weights.rs down_shexp_dtype).
                    moe.down_shexp_dtype as i32,
                    g_sc, g_qs, u_sc, u_qs, d_sc, d_qs,
                    ge_sc, ge_qs, ue_sc, ue_qs, de_sc, de_qs,
                    // Per-token bf16 activation I/O.
                    if seq_len == 1 || bf16_io_ok {
                        buf.scratch2_bf16.as_ref().map_or(std::ptr::null(),
                            |b| b.as_ptr().offset((t * hidden_size) as isize))
                    } else { std::ptr::null() },
                    if seq_len == 1 || bf16_io_ok {
                        buf.moe_accum_bf16.as_ref().map_or(std::ptr::null_mut(),
                            |b| b.as_mut_ptr().offset((t * hidden_size) as isize))
                    } else { std::ptr::null_mut() },
                    // Q4_K SOA pointers for gate/up experts.
                    ge_q4k_d, ge_q4k_dmin, ge_q4k_sc, ge_q4k_qs,
                    ue_q4k_d, ue_q4k_dmin, ue_q4k_sc, ue_q4k_qs,
                    // Q5_K SOA pointers for gate/up experts (5-view).
                    ge_q5k_d, ge_q5k_dmin, ge_q5k_sc, ge_q5k_qh, ge_q5k_qs,
                    ue_q5k_d, ue_q5k_dmin, ue_q5k_sc, ue_q5k_qh, ue_q5k_qs,
                    // Shexp Q8_0 SOA pointers (6 args).
                    gs_q8_sc, gs_q8_val,
                    us_q8_sc, us_q8_val,
                    ds_q8_sc, ds_q8_val,
                    // Shexp Q6_K SOA pointers (12 args).
                    gs_q6k_ql, gs_q6k_qh, gs_q6k_sc, gs_q6k_d,
                    us_q6k_ql, us_q6k_qh, us_q6k_sc, us_q6k_d,
                    ds_q6k_ql, ds_q6k_qh, ds_q6k_sc, ds_q6k_d,
                    // Down-exps Q4_K SOA pointers (4 args).
                    de_q4k_d, de_q4k_dmin, de_q4k_sc, de_q4k_qs,
                    // Down-exps Q6_K SOA pointers (4 args).
                    de_q6k_ql, de_q6k_qh, de_q6k_sc, de_q6k_d,
                    // Down-exps Q8_0 SOA pointers (2 args).
                    de_q8_0_sc, de_q8_0_val,
                    // Down-exps Q5_K SOA pointers (5 args).
                    de_q5k_d, de_q5k_dmin, de_q5k_sc, de_q5k_qh, de_q5k_qs,
                    // skip_shexp: 0 — shexp handled inside kernel for per-token path.
                    0,
                    // Shexp Q4_K SOA pointers (12 args: gate/up/down × d,dmin,scales,qs).
                    gs_q4k_d, gs_q4k_dmin, gs_q4k_sc, gs_q4k_qs,
                    us_q4k_d, us_q4k_dmin, us_q4k_sc, us_q4k_qs,
                    ds_q4k_d, ds_q4k_dmin, ds_q4k_sc, ds_q4k_qs,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE fused failed")); }
            if crate::model::forward::qwen::phase_state::moe_fused_bf16_out(
                seq_len, bf16_io_ok, buf.moe_accum_bf16.is_some())
            {
                crate::model::forward::qwen::phase_state::set_moe_bf16_out_ran(true);
            }
        } else {
            // Per-expert dispatch (dtype-aware, requires CPU sync for indices).
            // This arm dereferences the routed AOS pointers (moe.gate_exps /
            // up_exps / down_exps) directly below, so under SSD-offload with
            // AOS skipped (`skip_routed_experts=true`) it cannot run at all
            // for dtypes without a fused SOA arm. Fail loudly instead of
            // dereferencing an empty AOS buffer. See the precedent above
            // (kquant hybrid prefill fallback).
            if super::super::expert_ssd_store::moe_ssd_enabled() && moe.gate_exps.len() == 0 {
                return Err(anyhow::anyhow!(
                    "moe-ssd-offload: per-expert MoE arm requires routed AOS but it is empty \
                     (skip_routed_experts=true); gate/up dtype {}/{} has no fused SOA arm",
                    moe.gate_exp_dtype, moe.up_exp_dtype));
            }
            let mut top_indices_host = vec![0i32; n_used];
            let mut top_weights_host = vec![0.0f32; n_used];

            {
                if batched_router_ok {
                    let idx_slice_src = unsafe {
                        std::slice::from_raw_parts(topk_idx_ptr, n_used)
                    };
                    let wgt_slice_src = unsafe {
                        std::slice::from_raw_parts(topk_wgt_ptr, n_used)
                    };
                    let _ = idx_slice_src; let _ = wgt_slice_src;
                    let mut all_idx = vec![0i32; seq_len * n_used];
                    let mut all_wgt = vec![0.0f32; seq_len * n_used];
                    buf.moe_g_topk_idx.copy_to_host(&mut all_idx)?;
                    buf.moe_g_topk_wgt.copy_to_host(&mut all_wgt)?;
                    top_indices_host.copy_from_slice(&all_idx[t * n_used..(t + 1) * n_used]);
                    top_weights_host.copy_from_slice(&all_wgt[t * n_used..(t + 1) * n_used]);
                } else {
                    buf.top_k_indices.copy_to_host(&mut top_indices_host)?;
                    buf.top_k_weights.copy_to_host(&mut top_weights_host)?;
                }
            }

            // Zero accumulator for this token
            let zeros = vec![0.0f32; hidden_size];
            laiath_kernels::gpu::raw_memcpy_h2d(
                accum_ptr as *mut u8,
                zeros.as_ptr() as *const u8,
                hidden_size * 4,
            );

            for k in 0..n_used {
                let expert_idx = top_indices_host[k] as usize;
                let expert_weight = top_weights_host[k];

                // Compute expert weight pointer offsets
                let gate_ptr = unsafe { moe.gate_exps.as_ptr().offset((expert_idx * gate_exp_bytes) as isize) };
                let up_ptr = unsafe { moe.up_exps.as_ptr().offset((expert_idx * up_exp_bytes) as isize) };
                let down_ptr = unsafe { moe.down_exps.as_ptr().offset((expert_idx * down_exp_bytes) as isize) };

                // Gate projection (dtype-aware)
                let rc = unsafe {
                    dequant_matvec_by_dtype_raw_fn(
                        moe.gate_exp_dtype,
                        gate_ptr, token_ptr, buf.expert_gate.as_mut_ptr(),
                        gate_exp_nrows as i32, gate_exp_ncols as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert gate failed")); }

                // Up projection (dtype-aware)
                let rc = unsafe {
                    dequant_matvec_by_dtype_raw_fn(
                        moe.up_exp_dtype,
                        up_ptr, token_ptr, buf.expert_up.as_mut_ptr(),
                        gate_exp_nrows as i32, gate_exp_ncols as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert up failed")); }

                // SwiGLU
                let rc = unsafe {
                    elementwise::laiath_esimd_swiglu(
                        buf.expert_gate.as_ptr(), buf.expert_up.as_ptr(),
                        buf.expert_act.as_mut_ptr(), intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert SwiGLU failed")); }

                // Down projection (dtype-aware)
                let rc = unsafe {
                    dequant_matvec_by_dtype_raw_fn(
                        moe.down_exp_dtype,
                        down_ptr, buf.expert_act.as_ptr(), buf.expert_down.as_mut_ptr(),
                        down_exp_nrows as i32, down_exp_ncols as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert down failed")); }

                // Accumulate: moe_accum += weight * expert_down
                let rc = unsafe {
                    elementwise::laiath_scaled_add(
                        accum_ptr, buf.expert_down.as_ptr(),
                        expert_weight, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert accum failed")); }
            }

            // Shared expert (dtype-aware: handles Q8_0, Q6_K, Q4_0, etc.)
            let rc = unsafe {
                super::super::utils::quant_matvec(
                    moe.shexp_dtype,
                    moe.gate_shexp.as_ptr(), &moe.gate_shexp_soa,
                    token_ptr, buf.shared_gate_out.as_mut_ptr(),
                    shared_intermediate as i32, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("shared expert gate failed")); }

            let rc = unsafe {
                super::super::utils::quant_matvec(
                    moe.shexp_dtype,
                    moe.up_shexp.as_ptr(), &moe.up_shexp_soa,
                    token_ptr, buf.shared_up_out.as_mut_ptr(),
                    shared_intermediate as i32, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("shared expert up failed")); }

            let rc = unsafe {
                elementwise::laiath_esimd_swiglu(
                    buf.shared_gate_out.as_ptr(), buf.shared_up_out.as_ptr(),
                    buf.shared_act.as_mut_ptr(), shared_intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("shared expert SwiGLU failed")); }

            let rc = unsafe {
                super::super::utils::quant_matvec(
                    moe.shexp_dtype,
                    moe.down_shexp.as_ptr(), &moe.down_shexp_soa,
                    buf.shared_act.as_ptr(), buf.shared_down.as_mut_ptr(),
                    hidden_size as i32, shared_intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("shared expert down failed")); }

            // Shared expert gating: sigmoid(gate_inp_shexp @ x)
            let rc = unsafe {
                elementwise::laiath_matvec_f32(
                    moe.gate_inp_shexp.as_ptr() as *const f32, token_ptr,
                    buf.shared_gate_scalar.as_mut_ptr(),
                    1, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("shared expert gate_inp failed")); }
            let rc = unsafe {
                elementwise::laiath_esimd_sigmoid(
                    buf.shared_gate_scalar.as_ptr(), buf.shared_gate_scalar.as_mut_ptr(), 1,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("shared expert sigmoid failed")); }

            // accum += sigmoid_gate * shared_down
            let mut gate_val = [0.0f32; 1];
            buf.shared_gate_scalar.copy_to_host(&mut gate_val)?;
            let rc = unsafe {
                elementwise::laiath_scaled_add(
                    accum_ptr, buf.shared_down.as_ptr(),
                    gate_val[0], hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("shared expert accum failed")); }
        }

        // Resource-drain fix (task 07-18-qwen36-pruned-v2-enable): a model that
        // misses the fast-path gates (fused_m_ok / q4km_routed_fused_ok /
        // batched_router_ok all false) runs this per-token loop instead of the
        // batched multi-M fused path, issuing ~13 kernel submits per token. At
        // seq_len=25 that is ~325 in-flight Level-Zero command lists per layer,
        // which exhausts the L0 command-list pool mid-layer (UR_RESULT_ERROR_
        // OUT_OF_RESOURCES, error 40 — confirmed crashing at layer 1's first MoE
        // kernel). n_experts==192 (pruned Qwen3.6) now takes the batched path
        // same as the reference 256-expert
        // model, and never reaches here (the batched top-k kernel
        // laiath_top_k_softmax_batched serves n in {192,256}). Drain every N
        // tokens to bound the in-flight submit count.
        // N is env-tunable (LAIATH_MOE_DRAIN_N, default 8) so the drain-interval
        // ladder (N=8, N=1) can run without recompiling. Pure sync: no numeric
        // effect. seq_len==1 decode never triggers it ((0+1)%N != 0 for N>1;
        // N==1 would drain the single decode token, harmless).
        let drain_n: usize = std::env::var("LAIATH_MOE_DRAIN_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(8);
        let recycle_n: usize = std::env::var("LAIATH_MOE_RECYCLE_N")
            .ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(0);
        if recycle_n > 0 {
            if (t + 1) % recycle_n == 0 { _gpu.recycle_queue(); }
        } else if (t + 1) % drain_n == 0 {
            _gpu.sync();
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// KV-cache-aware prefill and decode step (Phase 3)
// ---------------------------------------------------------------------------

/// Prefill with KV cache: process all prompt tokens and populate the session KV state.
///
/// Like `forward()` but additionally:
///   - Stores FA K/V for each token in `session.fa_k` / `session.fa_v`
///   - Saves final GDN recurrent state to `session.gdn_states`
///   - Sets `session.pos = input_ids.len()`
///
/// Returns logits for the last token.
#[cfg(feature = "sycl")]
/// State for cross-layer predictive prefetch (Optimization 2) AND the
/// dedicated evict thread (tri-state-slot plan, P3). Both are per-step
/// (decode step / MTP verify round) worker threads created together here
/// since they share the same "token boundary" lifecycle hook: `new()` is
/// called once per step and `Drop` joins both workers, matching the
/// existing prefetch worker's already-established pattern.
///
/// A single persistent worker thread processes prefetch requests sent
/// through a channel — one `std::thread::spawn` per decode step instead
/// of one per layer (Fix 1). Completion is tracked via an `AtomicBool`
/// flag instead of a blocking `join()` at the next layer's top (Fix 2).
///
/// Sharded prefetch (tri-state-slot plan, P2): the worker now reads only a
/// partial (`LAIATH_SSD_POOL_PARTIAL_FRAC`) block into a `Candidate` slot
/// via `get_or_fetch_partial` instead of a full block. Before issuing new
/// prefetches, it reclaims any previous round's candidates that were never
/// promoted to `Occupied` (the prediction wasn't actually used) via
/// `HostSoaPool::reclaim_pending_candidates` — that tracking list lives on
/// the pool itself, not on this worker's local stack, specifically because
/// `SsdPrefetchState` is torn down and recreated every decode step/verify
/// round (see `new()`'s call sites): a worker-local list would permanently
/// leak the LAST prefetch of each step, since there is no "next" prefetch
/// within that worker instance to trigger its reclaim before teardown.
pub(crate) struct SsdPrefetchState {
    tx: Option<std::sync::mpsc::Sender<PrefetchWork>>,
    done: std::sync::Arc<std::sync::atomic::AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    evict_tx: Option<std::sync::mpsc::Sender<EvictWork>>,
    evict_done: std::sync::Arc<std::sync::atomic::AtomicBool>,
    evict_worker: Option<std::thread::JoinHandle<()>>,
}

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
struct PrefetchWork {
    next_layer: usize,
    candidates: Vec<usize>,
    p: usize,
    weights_addr: usize,
}

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
struct EvictWork {
    weights_addr: usize,
}

/// Backpressure drop-rate counters for `try_prefetch` (LAIATH_SSD_POOL_STATS
/// only — see its call site below): how often a layer's prediction is
/// silently dropped because the previous prefetch's SSD read (held under
/// `ModelWeights::decode_ssd_pool`'s lock) hasn't finished yet. A high
/// dropped/attempts ratio means prefetch is effectively covering far fewer
/// layers than the "once per layer" design intends — its SSD read is
/// routinely slower than one layer's compute window.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
static PREFETCH_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
static PREFETCH_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `(attempts, dropped)`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub fn prefetch_backpressure_stats() -> (u64, u64) {
    use std::sync::atomic::Ordering;
    (PREFETCH_ATTEMPTS.load(Ordering::Relaxed), PREFETCH_DROPPED.load(Ordering::Relaxed))
}

#[cfg(feature = "sycl")]
impl SsdPrefetchState {
    pub fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<PrefetchWork>();
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let done2 = done.clone();
        // Tracks the most recent prefetch's (layer, expert) candidates that
        // were issued as `Candidate` slots, so the NEXT prefetch call can
        // reclaim any that were never promoted to `Occupied` (guessed
        // wrong) before issuing new ones.
        let worker = std::thread::spawn(move || {
            super::super::expert_host_pool::mark_current_thread_as_ssd_bg();
            while let Ok(work) = rx.recv() {
                // SAFETY: same lifetime reasoning as the original per-layer
                // `thread::spawn` — `ModelWeights` lives in a process-global
                // `OnceLock<Arc<EngineState>>` never dropped.
                let weights_static: &'static ModelWeights =
                    unsafe { &*(work.weights_addr as *const ModelWeights) };
                // DA-5: per-expert unlocked prefetch only when the main path is unlocked
                // (so the legacy locked path never meets a prefetch-Pending slot);
                // otherwise the original locked body, unchanged. The eligibility
                // read shares the reclaim lock; the IO pool is resolved first so
                // IO=0 never evaluates it.
                let io_global = super::super::ssd_io_pool::SsdIoPool::global();
                let eligible = weights_static.with_decode_ssd_pool(|pool| {
                    pool.reclaim_pending_candidates();
                    Ok(io_global.is_some() && pool.unlocked_eligible())
                }).unwrap_or(false);
                let unlocked_io = if eligible { io_global } else { None };
                if let Some(io) = unlocked_io {
                    super::super::expert_host_pool::prefetch_layer_unlocked(
                        |f| weights_static.with_decode_ssd_pool(|p| f(p)),
                        io, work.next_layer, &work.candidates, work.p,
                    );
                } else {
                    let _ = weights_static.with_decode_ssd_pool(|pool| {
                        let mut count = 0usize;
                        for &e in &work.candidates {
                            if count >= work.p { break; }
                            if !pool.contains(work.next_layer, e) {
                                pool.get_or_fetch_partial(work.next_layer, e)?;
                                count += 1;
                            }
                        }
                        Ok(())
                    });
                }
                done2.store(true, std::sync::atomic::Ordering::Release);
            }
        });

        // Dedicated evict thread (P3): refills the pool's `free_list`
        // reserve from the worst-scored `Occupied` slots, off the decode
        // hot path. Triggered once per token boundary (right here, at
        // `SsdPrefetchState::new()` — see the call sites in
        // `weights.rs`/verify+decode step loops).
        let (evict_tx, evict_rx) = std::sync::mpsc::channel::<EvictWork>();
        let evict_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let evict_done2 = evict_done.clone();
        let evict_worker = std::thread::spawn(move || {
            super::super::expert_host_pool::mark_current_thread_as_ssd_evict();
            while let Ok(work) = evict_rx.recv() {
                let weights_static: &'static ModelWeights =
                    unsafe { &*(work.weights_addr as *const ModelWeights) };
                let _ = weights_static.with_decode_ssd_pool(|pool| {
                    pool.record_evict_thread_invoked();
                    pool.refill_free_reserve();
                    Ok(())
                });
                evict_done2.store(true, std::sync::atomic::Ordering::Release);
            }
        });

        Self {
            tx: Some(tx), done, worker: Some(worker),
            evict_tx: Some(evict_tx), evict_done, evict_worker: Some(evict_worker),
        }
    }

    /// Try to enqueue a prefetch. No-op if the previous request hasn't
    /// completed yet — the current layer's prediction is silently dropped
    /// rather than queuing behind a slow SSD read (back-pressure).
    pub fn try_prefetch(
        &self, next_layer: usize, candidates: &[usize], p: usize, weights_addr: usize,
    ) {
        use std::sync::atomic::Ordering;
        let stats_on = super::super::expert_ssd_store::ssd_pool_stats_enabled();
        if stats_on { PREFETCH_ATTEMPTS.fetch_add(1, Ordering::Relaxed); }
        if !self.done.load(Ordering::Acquire) {
            if stats_on { PREFETCH_DROPPED.fetch_add(1, Ordering::Relaxed); }
            return;
        }
        self.done.store(false, Ordering::Release);
        if let Some(ref tx) = self.tx {
            let _ = tx.send(PrefetchWork {
                next_layer,
                candidates: candidates.to_vec(),
                p,
                weights_addr,
            });
        }
    }

    /// Join the prefetch worker (waiting for any in-flight `try_prefetch` to
    /// finish writing its `Candidate` slots into the pool's
    /// `pending_candidates` list), then synchronously reclaim every entry in
    /// that list on the CALLER's thread. Call this right before a
    /// `SsdPrefetchState` goes out of scope: since a fresh instance (with a
    /// fresh worker) is spawned every decode step/verify-round, the worker's
    /// own next-round reclaim (at the top of the `rx.recv()` loop) never
    /// gets a chance to run for that step's LAST prefetch — there is no next
    /// round within that worker's lifetime. Without this, that last
    /// candidate leaks a pool slot forever (see plan doc's step-boundary
    /// teardown bug). Joining first (rather than reclaiming under the
    /// worker's `done` backpressure flag) avoids a race where the worker is
    /// still mid-flight and hasn't pushed its candidate yet.
    pub fn flush(&mut self, weights_addr: usize) {
        self.tx = None;
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        let weights_static: &ModelWeights = unsafe { &*(weights_addr as *const ModelWeights) };
        let _ = weights_static.with_decode_ssd_pool(|pool| {
            pool.reclaim_pending_candidates();
            Ok(())
        });
    }

    /// Fire an evict-reserve-refill request. No-op (dropped) if the
    /// previous request hasn't completed yet — same backpressure pattern as
    /// `try_prefetch`, non-blocking.
    pub fn try_evict(&self, weights_addr: usize) {
        use std::sync::atomic::Ordering;
        if !self.evict_done.load(Ordering::Acquire) {
            let weights_static: &ModelWeights = unsafe { &*(weights_addr as *const ModelWeights) };
            let _ = weights_static.with_decode_ssd_pool(|pool| {
                pool.record_evict_thread_skipped();
                Ok(())
            });
            return;
        }
        self.evict_done.store(false, Ordering::Release);
        if let Some(ref tx) = self.evict_tx {
            let _ = tx.send(EvictWork { weights_addr });
        }
    }

    /// Shut down both worker threads, waiting for any in-flight work.
    // No caller yet — SsdPrefetchState currently lives for the whole engine
    // process and its threads are abandoned at exit; kept as the intended
    // graceful-teardown API for whenever mid-process teardown is needed.
    #[allow(dead_code)]
    pub fn shutdown(&mut self) {
        self.tx = None;
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        self.evict_tx = None;
        if let Some(h) = self.evict_worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(feature = "sycl")]
impl Drop for SsdPrefetchState {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        self.evict_tx = None;
        if let Some(h) = self.evict_worker.take() {
            let _ = h.join();
        }
    }
}

/// Renormalize an SMOE routing-weight slice in place so it sums to 1.0.
///
/// `laiath_top_k_softmax_batched_smoe` softmaxes over its **16** survivors
/// (`element_wise_int4.cpp:1586-1594`), but only the top **8** of those are
/// actually routed to experts. Slicing the first 8 without renormalizing
/// leaves them summing to the top-8-of-16 softmax mass (~0.58-0.98 depending
/// on the router logit spread), which uniformly under-scales the entire MoE
/// block's contribution to the residual on the SMOE path only — the non-SMOE
/// path (`laiath_top_k_softmax_batched`) softmaxes over exactly its 8
/// survivors and sums to 1.0.
///
/// Softmax is subset-invariant under renormalization, so dividing the 8-slice
/// by its own sum reproduces the 8-way softmax **exactly**; this is a pure
/// magnitude correction and does not change the relative routing proportions.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn renorm_smoe_top_k_weights(w: &mut [f32]) {
    let s: f32 = w.iter().sum();
    if s > 0.0 {
        let inv = 1.0 / s;
        for v in w.iter_mut() {
            *v *= inv;
        }
    }
}

/// Pure gate for `moe_forward_streaming_qwen`'s `shexp_bf16_ok`: whether the
/// bf16-fused shared-expert kernels can run for `shexp_dtype`, given whether
/// the gate/up/down shexp SOA variants already match what that dtype's
/// kernel pair expects (caller does the per-dtype `matches!` checks, since
/// the required down variant set differs: Q4_K accepts Q4_K-or-Q6_K down,
/// Q8_0/Q6_K each require an exact match).
///
/// `ssd_mode` is a hard requirement, not just a dtype gate: on the non-SSD
/// streaming path, routed experts accumulate into f32 `buf.moe_accum`, but a
/// bf16-fused shared expert would divert its result into `moe_accum_bf16`,
/// which that path's caller never reads back -- silently dropping the
/// shared-expert contribution. So this is false whenever SSD-offload is off,
/// regardless of dtype.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn streaming_shexp_bf16_ok(
    shexp_dtype: u32,
    gate_match: bool,
    up_match: bool,
    down_match: bool,
    ssd_mode: bool,
) -> bool {
    ssd_mode && matches!(shexp_dtype, 8 | 12 | 14) && gate_match && up_match && down_match
}

/// Split the router's D2H index buffer into the router rows (`fi[..topk_len]`) and the
/// next-layer prediction tail (`fi[topk_len..topk_len+n_used]`, `None` if `fi` has no tail).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn split_router_and_pred(fi: &[i32], topk_len: usize, n_used: usize) -> (&[i32], Option<&[i32]>) {
    let router = &fi[..topk_len];
    let pred = if fi.len() >= topk_len + n_used { Some(&fi[topk_len..topk_len + n_used]) } else { None };
    (router, pred)
}

/// Launch the next layer's prediction matvec + top-k into the tail of `moe_g_topk_idx/wgt`
/// (offset `tail_off`). Must be called after the router top-k kernel (it overwrites
/// `router_logits`). Returns false if a launch failed (caller falls back to the separate path).
#[cfg(feature = "sycl")]
unsafe fn launch_pred_tail(
    next_moe: &MoeWeights,
    normed_ptr: *const f32,
    buf: &mut ScratchBuffers,
    tail_off: usize,
    n_experts: usize,
    hidden_size: usize,
    n_used: usize,
) -> bool {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    let rc = elementwise::laiath_matvec_f32(
        next_moe.gate_inp.as_ptr(), normed_ptr, buf.router_logits.as_mut_ptr(),
        n_experts as i32, hidden_size as i32,
    );
    if rc != 0 { return false; }
    let rc2 = elementwise::laiath_top_k_softmax(
        buf.router_logits.as_ptr(),
        buf.moe_g_topk_idx.as_mut_ptr().add(tail_off),
        buf.moe_g_topk_wgt.as_mut_ptr().add(tail_off),
        n_experts as i32, n_used as i32,
    );
    rc2 == 0
}

#[cfg(feature = "sycl")]
pub(crate) fn moe_forward_streaming_qwen(
    moe: &MoeWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    is_streaming_step: bool,
    _gpu: &GpuDevice,
    layer_idx: usize,
    expert_cache: &mut super::super::expert_cache::ExpertCache,
    prefetch: &mut Option<SsdPrefetchState>,
) -> Result<(), anyhow::Error> {
    let normed_ptr = buf.scratch2.as_ptr();

    // Import the correct elementwise module at compile time.
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let hidden_size = weights.hidden_size;
    let n_experts = weights.n_experts;
    let n_used = weights.n_experts_used;
    let intermediate = weights.intermediate_size;

    let gate_exp_nrows = intermediate;
    let gate_exp_ncols = hidden_size;
    let down_exp_nrows = hidden_size;
    let down_exp_ncols = intermediate;

    let shared_intermediate = weights.intermediate_size;

    // Whether the shared-expert bf16-fused path (below, ~line 1611) will run.
    // None of these conditions depend on `t`, so it's hoisted above the loop
    // and above the two D2H downloads immediately below: `normed_host`/
    // `gate_inp_shexp_host` are read ONLY by the `else` (non-bf16) shared-
    // expert branch (see `shared_gate_val` computation further down) — when
    // `shexp_bf16_ok` is true (the common case for this model's Q8_0/Q6_K
    // shexp dtypes), those two blocking D2H syncs (`copy_to_host`, each a
    // full `queue.wait()` per gpu_runtime.cpp) were pure dead work, paid on
    // every layer of every decode token for data nothing reads.
    // `is_streaming_step` also gates this: `prefill_streaming_qwen` (the
    // `false` caller) never populates `buf.scratch2_bf16`/`moe_accum_bf16`
    // before calling here, so without this term the buffer-presence +
    // dtype-match checks alone could spuriously pass (e.g. stale-but-
    // allocated buffers) and the fused bf16 shexp kernel would read
    // uninitialized data for Q8_0/Q6_K shexp models on that path.
    use super::super::weights::KQuantSoa;
    let (shexp_gate_match, shexp_up_match, shexp_down_match) = match moe.shexp_dtype {
        8 => (
            matches!(&moe.gate_shexp_kq_soa, Some(KQuantSoa::Q8_0 { .. })),
            matches!(&moe.up_shexp_kq_soa, Some(KQuantSoa::Q8_0 { .. })),
            matches!(&moe.down_shexp_kq_soa, Some(KQuantSoa::Q8_0 { .. })),
        ),
        // Qwen3.6-pruned-v2: gate/up shexp are uniformly Q4_K; down_shexp is a
        // per-layer Q6_K/Q4_K mix (20 layers each, use_more_bits recipe).
        12 => (
            matches!(&moe.gate_shexp_kq_soa, Some(KQuantSoa::Q4K { .. })),
            matches!(&moe.up_shexp_kq_soa, Some(KQuantSoa::Q4K { .. })),
            matches!(&moe.down_shexp_kq_soa,
                     Some(KQuantSoa::Q4K { .. }) | Some(KQuantSoa::Q6K { .. })),
        ),
        14 => (
            matches!(&moe.gate_shexp_kq_soa, Some(KQuantSoa::Q6K { .. })),
            matches!(&moe.up_shexp_kq_soa, Some(KQuantSoa::Q6K { .. })),
            matches!(&moe.down_shexp_kq_soa, Some(KQuantSoa::Q6K { .. })),
        ),
        _ => (false, false, false),
    };
    let shexp_bf16_ok = is_streaming_step
        && buf.scratch2_bf16.is_some()
        && buf.moe_accum_bf16.is_some()
        && streaming_shexp_bf16_ok(
            moe.shexp_dtype,
            shexp_gate_match, shexp_up_match, shexp_down_match,
            super::super::expert_ssd_store::moe_ssd_enabled(),
        );

    // Download normed hidden + shared-expert router weights ONCE — only
    // needed by the non-bf16 shared-expert fallback below.
    let mut normed_host = if shexp_bf16_ok { Vec::new() } else { vec![0.0f32; seq_len * hidden_size] };
    if !shexp_bf16_ok { buf.scratch2.copy_to_host(&mut normed_host)?; }

    let mut gate_inp_shexp_host = if shexp_bf16_ok { Vec::new() } else { vec![0.0f32; hidden_size] };
    if !shexp_bf16_ok { moe.gate_inp_shexp.copy_to_host(&mut gate_inp_shexp_host)?; }

    // SSD-offload path does not use WeightCache at all (experts come from
    // HostSoaPool), so `weight_cache` is only required on the non-SSD path.
    let weight_cache = if super::super::expert_ssd_store::moe_ssd_enabled() {
        None
    } else {
        Some(weights.weight_cache()
            .ok_or_else(|| anyhow::anyhow!("ExpertCache requires preloaded WeightCache"))?)
    };
    let gguf = weights.gguf();

    // Zero the GPU accumulator. In the bf16 path (shexp_bf16_ok), the downstream
    // verify code reads moe_accum_bf16 directly via fused_add_rms_norm_bf16,
    // so the f32 moe_accum zero is dead work. Only needed for the f32 path.
    if !shexp_bf16_ok {
        let rc = unsafe {
            elementwise::laiath_zero(
                buf.moe_accum.as_mut_ptr(), (seq_len * hidden_size) as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MoE accum zero failed")); }
    }

    // ─── Multi-token batched MoE path (MTP verify optimization) ───
    // When multiple tokens flow through SSD-offload MoE, batch router+top-k
    // across all tokens and dispatch one _scattered_m kernel call per stage
    // instead of per-token per-stage. Pool fetch (SSD I/O) stays per-(token,expert)
    // but collects ptr arrays cumulatively indexed by tok*n+batch.
    //
    // Hoist these loop-invariant conditionals so the multi-token gate can
    // branch early without entering the per-token loop.
    let ssd_mode = super::super::expert_ssd_store::moe_ssd_enabled();
    let batched = (ssd_mode || batched_offload_moe_enabled())
        && moe.gate_exp_dtype == 12
        && moe.up_exp_dtype == 12;
    let ssd_multi = ssd_mode && batched;
    // 10-20 CPU experts: the in-flight window of this call (begin below, join after the streaming shared expert). Any
    // early `?` / return between the two drops it: the guard waits (bounded), never combines and latches the path off.
    let mut cpu_win: Option<(super::super::cpu_expert::ActiveWindow, CpuLayerCtx)> = None;
    if ssd_multi {
        // Device-resident expert table (task 10-10-dgpu-smoe-perf, plan §3.4/§3.5): no host readback, no
        // per-layer pool fetch/upload; maintenance (A/B/C) runs once per decode/verify forward, at its
        // first streamed MoE layer, under the pool lock.
        let table_mode = super::super::expert_ssd_store::table_active();
        if table_mode && is_streaming_step {
            let cpu_rt = super::super::cpu_expert::rt();
            let maint_mark = cpu_rt.map(|r| r.cpu.maint_mark());
            weights.with_decode_ssd_pool(|pool| pool.table_maintain(layer_idx))?;
            if let (Some(r), Some(m)) = (cpu_rt, maint_mark) {
                r.maint_done(layer_idx, m);
            }
        }
        // ── Phase 1: Router + top_k for ALL tokens (batched) ────────
        // Ensure router_logits is large enough for [seq_len * n_experts]
        // (reallocate once; reused across layers — NOT per-layer alloc).
        let flat_len = seq_len * n_experts;
        let topk_len = seq_len * n_used;
        if buf.router_logits.len() < flat_len {
            buf.router_logits = _gpu.alloc::<f32>(flat_len)
                .map_err(|e| anyhow::anyhow!("router_logits resize({flat_len}): {e:?}"))?;
        }
        // Ensure topk buffers are large enough too.
        // G6: next-layer prediction rides the router's D2H (tail of n_used past the router rows).
        let want_pred = is_streaming_step
            && layer_idx + 1 < weights.n_layers
            && super::super::expert_ssd_store::ssd_pool_predict_prefetch_enabled()
            && !super::super::expert_ssd_store::dgpu_tiers_active()
            && prefetch.is_some();
        let mut pred_saved: Option<Vec<usize>> = None;
        let mut probe_pred_launched = false;
        let tail_len = if want_pred && !table_mode { n_used } else { 0 };
        if buf.moe_g_topk_idx.len() < topk_len + tail_len {
            buf.moe_g_topk_idx = _gpu.alloc::<i32>(topk_len + tail_len)
                .map_err(|e| anyhow::anyhow!("moe_g_topk_idx resize({topk_len}): {e:?}"))?;
        }
        if buf.moe_g_topk_wgt.len() < topk_len + tail_len {
            buf.moe_g_topk_wgt = _gpu.alloc::<f32>(topk_len + tail_len)
                .map_err(|e| anyhow::anyhow!("moe_g_topk_wgt resize({topk_len}): {e:?}"))?;
        }
        // Per-token GPU matvec → flat buffer, then ONE batched topk.
        let mut all_top_indices: Vec<Vec<usize>> = Vec::with_capacity(seq_len);
        let mut all_top_weights: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        let mut all_top64_indices: Vec<Vec<usize>> = Vec::with_capacity(seq_len);
        let mut all_top64_weights: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        // Router matvec: use bf16 input path (scratch2_bf16) for seq_len==1
        // (save ~25us vs f32 path). For seq_len>1, use the batched f32 path
        // (one kernel launch vs seq_len per-token launches).
        // WP-F2h (plan §17.11.4, DA-28/30): table-mode k=8 router with the predictor wanted. The dual kernels compute
        // layer L's routing AND layer L+1's prediction in the router launch (no `Predictor::launch`). Any hand-out /
        // launch failure falls back to the single router + single top-k below (RT-92; never `?` out, never skip the router).
        let pred_wanted = table_mode
            && super::super::expert_prefetch::predictor_wanted(
                is_streaming_step, table_mode, layer_idx, weights.n_layers,
                super::super::expert_ssd_store::table_prefetch_probe()
                    || super::super::expert_ssd_store::table_prefetch_enabled(),
            )
            && !super::super::expert_table::smoe_substitution_active(
                super::super::expert_ssd_store::legacy_smoe_enabled(), table_mode);
        let bf16_in = if seq_len == 1 { buf.scratch2_bf16.as_ref().map(|b| b.as_ptr()) } else { None };
        let pred_route = if pred_wanted {
            weights.with_decode_ssd_pool(|pool| Ok(pool.table_pred_route(true, seq_len, bf16_in.is_some())))?
        } else {
            super::super::expert_prefetch::PredRoute::None
        };
        let mut dual_done = false;
        if matches!(pred_route, super::super::expert_prefetch::PredRoute::DualBf16in | super::super::expert_prefetch::PredRoute::DualBatched) {
            let next_gate = weights.layers[layer_idx + 1].moe.gate_inp.as_ptr();
            let router_logits = buf.router_logits.as_mut_ptr();
            let (topk_idx, topk_wgt) = (buf.moe_g_topk_idx.as_mut_ptr(), buf.moe_g_topk_wgt.as_mut_ptr());
            dual_done = weights.with_decode_ssd_pool(|pool| {
                let outcome = super::super::expert_prefetch::try_dual(
                    || pool.table_pred_handout(seq_len, n_experts, n_used),
                    |&(p_logits, p_idx, p_wgt)| unsafe {
                        // out0/out1 never alias each other or the inputs (dual kernels use __restrict__).
                        let rc = match bf16_in {
                            Some(bf) if seq_len == 1 => elementwise::laiath_matvec_f32w_bf16in_dual(
                                moe.gate_inp.as_ptr(), next_gate, bf, router_logits, p_logits,
                                n_experts as i32, hidden_size as i32),
                            _ => elementwise::laiath_matvec_f32_batched_dual(
                                moe.gate_inp.as_ptr(), next_gate, normed_ptr, router_logits, p_logits,
                                seq_len as i32, n_experts as i32, hidden_size as i32),
                        };
                        if rc != 0 { return rc; }
                        elementwise::laiath_top_k_softmax_batched_dual(
                            router_logits, topk_idx, topk_wgt, p_logits, p_idx, p_wgt,
                            seq_len as i32, n_experts as i32, n_used as i32)
                    },
                );
                Ok(pool.table_pred_commit(layer_idx, pred_route, &outcome))
            }).unwrap_or(false);
        }
        if dual_done {
            // router logits + top-k (and the L+1 prediction) were produced by the dual launches above
        } else if seq_len == 1 {
            if let Some(ref s2bf) = buf.scratch2_bf16 {
                let bf16_ptr = s2bf.as_ptr();
                let rc = unsafe {
                    elementwise::laiath_matvec_f32w_bf16in(
                        moe.gate_inp.as_ptr(), bf16_ptr, buf.router_logits.as_mut_ptr(),
                        n_experts as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE GPU bf16 router failed")); }
            } else {
                let rc = unsafe {
                    elementwise::laiath_matvec_f32(
                        moe.gate_inp.as_ptr(), normed_ptr, buf.router_logits.as_mut_ptr(),
                        n_experts as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE GPU router failed")); }
            }
        } else {
            let rc = unsafe {
                elementwise::laiath_matvec_f32_batched(
                    moe.gate_inp.as_ptr(), normed_ptr, buf.router_logits.as_mut_ptr(),
                    seq_len as i32, n_experts as i32, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE GPU batched router failed")); }
        }
        // GPU batched top-k (k=16 SMOE or k=8 normal)
        // Legacy host top-16 SMOE: base `== "1"` gate; off in table mode (plan §3.4, §0e).
        let smoe_enabled = super::super::expert_table::smoe_substitution_active(
            super::super::expert_ssd_store::legacy_smoe_enabled(), table_mode);
        if smoe_enabled {
            let k16 = 16;
            let topk16 = seq_len * k16;
            let tail16 = if want_pred && !table_mode { n_used } else { 0 };
            if buf.moe_g_topk_idx.len() < topk16 + tail16 { buf.moe_g_topk_idx = _gpu.alloc::<i32>(topk16 + tail16).map_err(|e| anyhow::anyhow!("topk_idx {topk16}: {e:?}"))?; }
            if buf.moe_g_topk_wgt.len() < topk16 + tail16 { buf.moe_g_topk_wgt = _gpu.alloc::<f32>(topk16 + tail16).map_err(|e| anyhow::anyhow!("topk_wgt {topk16}: {e:?}"))?; }
            if buf.moe_g_topk_raw_smoe.as_ref().map_or(true, |b| b.len() < topk16) { buf.moe_g_topk_raw_smoe = Some(_gpu.alloc::<f32>(topk16).map_err(|e| anyhow::anyhow!("topk_raw {topk16}: {e:?}"))?); }
            let rc = unsafe {
                laiath_kernels::elementwise_q4_0::laiath_top_k_softmax_batched_smoe(
                    buf.router_logits.as_ptr(), buf.moe_g_topk_idx.as_mut_ptr(),
                    buf.moe_g_topk_wgt.as_mut_ptr(), buf.moe_g_topk_raw_smoe.as_ref().unwrap().as_mut_ptr(),
                    seq_len as i32, n_experts as i32)
            };
            if rc != 0 { return Err(anyhow::anyhow!("SMOE GPU top-16 failed")); }
            let pred_launched = want_pred && !table_mode
                && unsafe { launch_pred_tail(&weights.layers[layer_idx + 1].moe, normed_ptr, buf, topk16, n_experts, hidden_size, n_used) };
            // GPU sync once, then directly read USM shared memory (no D2H copy).
            // Saves ~600us per MoE layer by avoiding 3x implicit sync in copy_to_host.
            _gpu.sync();
            if pred_launched {
                let fi_all = unsafe { std::slice::from_raw_parts(buf.moe_g_topk_idx.as_ptr(), topk16 + n_used) };
                let (_, tail) = split_router_and_pred(fi_all, topk16, n_used);
                pred_saved = tail.map(|t| t.iter().map(|&i| i as usize).collect());
            }
            let fi = unsafe { std::slice::from_raw_parts(buf.moe_g_topk_idx.as_ptr(), topk16) };
            let fw = unsafe { std::slice::from_raw_parts(buf.moe_g_topk_wgt.as_ptr(), topk16) };
            let fr = unsafe { std::slice::from_raw_parts(buf.moe_g_topk_raw_smoe.as_ref().unwrap().as_ptr(), topk16) };
            for t in 0..seq_len { let b = t * k16;
                all_top_indices.push(fi[b..b+8].iter().map(|&i| i as usize).collect());
                // `fw` is a softmax over the kernel's 16 survivors, but only
                // the top 8 are routed. Renormalize so the weights sum to 1.0,
                // matching the non-SMOE 8-way path below (`:1745-1753`); see
                // `renorm_smoe_top_k_weights`.
                let mut w8 = fw[b..b+8].to_vec();
                renorm_smoe_top_k_weights(&mut w8);
                all_top_weights.push(w8);
                all_top64_indices.push(fi[b..b+16].iter().map(|&i| i as usize).collect());
                all_top64_weights.push(fr[b..b+16].to_vec());
            }
        } else {
            if !dual_done {
                let rc = unsafe { elementwise::laiath_top_k_softmax_batched(buf.router_logits.as_ptr(), buf.moe_g_topk_idx.as_mut_ptr(), buf.moe_g_topk_wgt.as_mut_ptr(), seq_len as i32, n_experts as i32, n_used as i32) };
                if rc != 0 { return Err(anyhow::anyhow!("GPU top-k failed")); }
            }
            // WP-0/WP-H (10-18 plan §3.2/§3.6): table-path next-layer predictor (prefetch or probe), then the side-queue
            // stage of layer L+1. Own buffers: the predictor never writes `router_logits` / `moe_g_topk_*` (the smoe
            // resolve below reads `router_logits`). (Table mode implies `smoe_enabled == false`, so this k=8 branch is
            // the only table-mode top-k.) The pool gates stage/patch again on its live overlay (DA-8).
            // WP-F2h: the dual route already holds the L+1 prediction (pred_last) -> stage only; the legacy route
            // (seq_len 1 without a bf16 copy) keeps the separate predictor launch; None/fallback: no predictor.
            if dual_done {
                probe_pred_launched = weights.with_decode_ssd_pool(|pool| {
                    pool.table_prefetch_stage(layer_idx, seq_len, n_used, is_streaming_step);
                    Ok(true)
                })?;
            } else if pred_route == super::super::expert_prefetch::PredRoute::Legacy {
                let next_gate = weights.layers[layer_idx + 1].moe.gate_inp.as_ptr();
                probe_pred_launched = weights.with_decode_ssd_pool(|pool| {
                    let ok = pool.table_prefetch_predict(next_gate, normed_ptr, bf16_in, seq_len, n_experts, hidden_size, n_used);
                    if ok {
                        pool.table_prefetch_stage(layer_idx, seq_len, n_used, is_streaming_step);
                    }
                    Ok(ok)
                })?;
            }
            let pred_launched = want_pred && !table_mode
                && unsafe { launch_pred_tail(&weights.layers[layer_idx + 1].moe, normed_ptr, buf, topk_len, n_experts, hidden_size, n_used) };
            if !table_mode {
            let copy_len = if pred_launched { topk_len + n_used } else { topk_len };
            let mut fi = vec![0i32; copy_len]; let mut fw = vec![0f32; topk_len];
            buf.moe_g_topk_idx.copy_to_host(&mut fi)?; buf.moe_g_topk_wgt.copy_to_host(&mut fw)?;
            if pred_launched {
                let (_, tail) = split_router_and_pred(&fi, topk_len, n_used);
                pred_saved = tail.map(|t| t.iter().map(|&i| i as usize).collect());
            }
            for t in 0..seq_len { let b = t * n_used;
                all_top_indices.push(fi[b..b+n_used].iter().map(|&i| i as usize).collect());
                all_top_weights.push(fw[b..b+n_used].to_vec());
            }
            }
        } // else block

        // ── Phase 2: Pool fetch + cumulative ptr arrays ─────────────
        if !table_mode {
            weights.with_decode_ssd_pool(|pool| { pool.begin_batch(); Ok(()) })?;
        }

        // uniform n_used across tokens (table mode: top-k stays on the device)
        let n = if table_mode { n_used } else { all_top_indices[0].len() };
        let n_total = seq_len * n;
        let mut gd: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut gdm: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut gsc: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut gqs: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut udv: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut udm: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut usc: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut uqs: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut dp0: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut dp1: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut dp2: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut dp3: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut dp4: Vec<*const u8> = Vec::with_capacity(n_total);
        let mut down_dtype: u32 = 0;

        // Pool fetch: per-token but flat ptr arrays [tok*n + batch]
        // SMOE: set top-k + top-16 context for substitute scanning
        if smoe_enabled {
            let top16 = 16usize;
            let mut flat_idx: Vec<usize> = Vec::with_capacity(seq_len * n_used);
            let mut flat_wgt: Vec<f32> = Vec::with_capacity(seq_len * n_used);
            let mut flat16_idx: Vec<usize> = Vec::with_capacity(seq_len * top16);
            let mut flat16_wgt: Vec<f32> = Vec::with_capacity(seq_len * top16);
            for t in 0..seq_len {
                flat_idx.extend_from_slice(&all_top_indices[t]);
                flat_wgt.extend_from_slice(&all_top_weights[t]);
                if !all_top64_indices.is_empty() {
                    flat16_idx.extend_from_slice(&all_top64_indices[t]);
                    flat16_wgt.extend_from_slice(&all_top64_weights[t]);
                }
            }
            weights.with_decode_ssd_pool(|pool| {
                pool.set_topk_context(&flat_idx, &flat_wgt, &flat16_idx, &flat16_wgt, seq_len);
                Ok(())
            })?;
        }
        // Per-expert plane-pointer pushes, shared by the unlocked and legacy fetch paths.
        let mut push_planes = |e: &super::super::expert_host_pool::CombinedExpertData| -> Result<(), anyhow::Error> {
            down_dtype = e.down_dtype;
            let base = e.data; let gl = e.gate_len; let ul = e.up_len;
            // Gate Q4_K planes
            let nb = gl / 144; let (d, dm, sc, _qs) = (nb*2, nb*2, nb*12, nb*128);
            gd.push(base); gdm.push(unsafe { base.add(d) });
            gsc.push(unsafe { base.add(d+dm) }); gqs.push(unsafe { base.add(d+dm+sc) });
            // Up Q4_K planes
            let up_base = unsafe { base.add(gl) };
            let nb = ul / 144; let (d, dm, sc, _qs) = (nb*2, nb*2, nb*12, nb*128);
            udv.push(up_base); udm.push(unsafe { up_base.add(d) });
            usc.push(unsafe { up_base.add(d+dm) }); uqs.push(unsafe { up_base.add(d+dm+sc) });
            // Down planes
            let down_base = unsafe { base.add(gl + ul) };
            match e.down_dtype {
                12 => { let nb = e.down_len / 144; let (a,b,c,_d) = (nb*2,nb*2,nb*12,nb*128);
                        dp0.push(down_base); dp1.push(unsafe { down_base.add(a) });
                        dp2.push(unsafe { down_base.add(a+b) }); dp3.push(unsafe { down_base.add(a+b+c) }); }
                13 => { let nb = e.down_len / 176; let (a,b,c,qh_sz,_qs_sz) = (nb*2,nb*2,nb*12,nb*32,nb*128);
                        dp0.push(down_base); dp1.push(unsafe { down_base.add(a) });
                        dp2.push(unsafe { down_base.add(a+b) }); dp3.push(unsafe { down_base.add(a+b+c) });
                        dp4.push(unsafe { down_base.add(a+b+c+qh_sz) }); }
                14 => { let nb = e.down_len / 210; let (ql_sz,qh_sz,sc_sz,_d_sz) = (nb*128,nb*64,nb*16,nb*2);
                        dp0.push(down_base); dp1.push(unsafe { down_base.add(ql_sz) });
                        dp2.push(unsafe { down_base.add(ql_sz+qh_sz) }); dp3.push(unsafe { down_base.add(ql_sz+qh_sz+sc_sz) }); }
                8  => { let nb = e.down_len / 34;
                        dp0.push(down_base); dp1.push(unsafe { down_base.add(nb*2) }); }
                _ => return Err(anyhow::anyhow!("down dtype {}", e.down_dtype)),
            }
            Ok(())
        };
        // C3: one claim/read/publish per layer when eligible (decode, verify and prefill all
        // reach here). DA-1: eviction safety relies on the router D2H/sync above (top-k copy_to_host /
        // _gpu.sync) happening before `begin_batch`; do not move `begin_batch` or drop that sync.
        let unlocked_io = if table_mode { None } else {
            match super::super::ssd_io_pool::SsdIoPool::global() {
                Some(io) if weights.with_decode_ssd_pool(|p| Ok(p.unlocked_eligible()))? => Some(io),
                _ => None,
            }
        };
        if let Some(io) = unlocked_io {
            let mut flat: Vec<usize> = Vec::with_capacity(seq_len * n);
            for t in 0..seq_len { flat.extend_from_slice(&all_top_indices[t]); }
            let smoe = if smoe_enabled { Some(0.35f32) } else { None };
            let es = super::super::ssd_io_pool::fetch_layer_unlocked(
                |f| weights.with_decode_ssd_pool(|p| f(p)), io, layer_idx, &flat, smoe)?;
            for e in es.iter() { push_planes(e)?; }
        } else {
        if !table_mode { super::super::ssd_io_pool::record_locked_layer(); }
        for t in 0..(if table_mode { 0 } else { seq_len }) {
            weights.with_decode_ssd_pool(|pool| {
                for &expert_idx in all_top_indices[t].iter() {
                    // SMOE substitution: try pool-resident substitute at α≤0.35
                    let actual_idx = if smoe_enabled {
                        pool.try_smoe_substitute(layer_idx, expert_idx, 0.35)
                            .unwrap_or(expert_idx)
                    } else {
                        expert_idx
                    };
                    let e = pool.get_or_fetch_all(layer_idx, actual_idx)?;
                    push_planes(&e)?;
                }
                Ok(())
            })?;
        }
        }

        // Cross-layer predictive prefetch (fires once, token-0 proxy). Issued after this
        // layer's own fetch so the next layer's read overlaps this layer's GPU work rather
        // than sharing the SSD with this layer's critical-path reads.
        if let Some(pred_indices) = pred_saved.take() {
            // G6: the prediction kernels ran next to the router and came back in its D2H.
            if let Some(pf) = prefetch {
                let p = super::super::expert_ssd_store::ssd_pool_predict_prefetch_p();
                let weights_addr = weights as *const ModelWeights as usize;
                pf.try_prefetch(layer_idx + 1, &pred_indices, p, weights_addr);
            }
        } else if want_pred {
            // Table mode, or the router-time launch failed: separate matvec/top-k/copy.
            let token_ptr = normed_ptr;
            let next_moe = &weights.layers[layer_idx + 1].moe;
            let rc = unsafe {
                elementwise::laiath_matvec_f32(
                    next_moe.gate_inp.as_ptr(), token_ptr, buf.router_logits.as_mut_ptr(),
                    n_experts as i32, hidden_size as i32,
                )
            };
            if rc == 0 {
                // GPU top-k + softmax for prefetch prediction (stays on
                // device; only indices D2H — weights not needed).
                let rc2 = unsafe {
                    elementwise::laiath_top_k_softmax(
                        buf.router_logits.as_ptr(),
                        buf.top_k_indices.as_mut_ptr(),
                        buf.top_k_weights.as_mut_ptr(),
                        n_experts as i32, n_used as i32,
                    )
                };
                if rc2 == 0 {
                    let mut pred_indices_host = vec![0i32; n_used];
                    if buf.top_k_indices.copy_to_host(&mut pred_indices_host).is_ok() {
                        let pred_indices: Vec<usize> = pred_indices_host.iter().map(|&i| i as usize).collect();
                        let next_layer = layer_idx + 1;
                        let p = super::super::expert_ssd_store::ssd_pool_predict_prefetch_p();
                        if let Some(pf) = prefetch {
                            let weights_addr = weights as *const ModelWeights as usize;
                            pf.try_prefetch(next_layer, &pred_indices, p, weights_addr);
                        }
                    }
                }
            }
        }

        // dGPU 3-tier: make the compute queue wait for this batch's tier copies (swaps / H2D
        // submitted back-to-back above, tagged list only; drained by the next `begin_batch`).
        if super::super::expert_ssd_store::dgpu_tiers_active() && !table_mode {
            let rc = laiath_kernels::gpu::depend_on_copies_tiers();
            if rc != 0 {
                return Err(anyhow::anyhow!("depend_on_copies_tiers failed (rc={rc})"));
            }
        }

        // ── Phase 3: Upload ptrs + batched _scattered_m kernels ────
        // Size the pointer scratch for THIS batch (up to 13 arrays x n_total ptrs): a fixed
        // 4 KiB overflowed for the mc=2 MTP K=2 verify batch (6 tokens x 8 experts x 12 x 8 B
        // = 4608 B) -> the last down-plane arrays read as 0 -> NULL+offset GPU page faults (V16).
        // Growing frees the old buffer only after a device drain (an earlier layer's kernels
        // read it asynchronously).
        // Table mode: the 13 plane arrays are resolved on the device from the expert table (no host
        // sync, no upload); `ptrs` is grow-only per call behind a device drain (RT-14).
        let (gd_dev, gdm_dev, gsc_dev, gqs_dev, ud_dev, udm_dev, usc_dev, uqs_dev, d0, d1, d2, d3, d4) = if table_mode {
            let r = weights.with_decode_ssd_pool(|pool| {
                // 10-16: decode/verify with substitution resolved on -> the smoe resolve variant (device-side
                // substitution of host-resident requests); prefill and substitution-off keep the base resolve.
                let smoe = super::super::expert_table::table_smoe_substitution_active(
                    super::super::expert_ssd_store::smoe_enabled(), table_mode, is_streaming_step,
                )
                .then(|| (buf.router_logits.as_ptr(), n_used, 0)); // stride 0 = n_experts (RT-450)
                pool.table_resolve(layer_idx, buf.moe_g_topk_idx.as_ptr(), n_total, smoe)
            })?;
            if is_streaming_step && super::super::expert_ssd_store::table_prefetch_probe() {
                let topk_ptr = buf.moe_g_topk_idx.as_ptr();
                weights.with_decode_ssd_pool(|pool| {
                    pool.table_probe_observe(layer_idx, n_total, n_used, topk_ptr, probe_pred_launched);
                    Ok(())
                })?;
            }
            // WP-H (10-18 plan §3.4): patch right after the resolve (after the probe's readback, which must see the
            // unpatched pointers). Re-points non-substituted host reads to their staged copy; resolve outputs stay as
            // the resolve wrote them (DA-4). Prefill and layer 0 are excluded by `patch_wanted`.
            if is_streaming_step && super::super::expert_ssd_store::table_prefetch_enabled() {
                let topk_ptr = buf.moe_g_topk_idx.as_ptr();
                weights.with_decode_ssd_pool(|pool| {
                    pool.table_prefetch_patch(layer_idx, n_total, topk_ptr, is_streaming_step);
                    Ok(())
                })?;
            }
            // 10-20 CPU experts, `begin` (plan §3.1 step 2): after the resolve + probe + prefetch patch, before the gate/up
            // launch. The export nulls the host-tier slots' planes in `r.planes` (in-order queue), so the GPU kernels
            // below skip them.
            if is_streaming_step {
                if let Some(rt) = super::super::cpu_expert::rt().filter(|rt| rt.mode() == super::super::cpu_expert::CpuMode::Table) {
                    let n_planes = r.planes.iter().filter(|p| !p.is_null()).count();
                    if n_planes > 0 && matches!(r.down_dtype, 13 | 14) && rt.cpu.layer_active(layer_idx) {
                        let ranges = weights.with_decode_ssd_pool(|pool| Ok(pool.cpu_export_ranges()))?;
                        let ptrs = r.planes[0] as *mut u64;
                        let w = rt.begin_window(&super::super::cpu_expert::BeginArgs {
                            ptrs, n_planes, n_total,
                            topk_idx: buf.moe_g_topk_idx.as_ptr(),
                            topk_wgt: buf.moe_g_topk_wgt.as_ptr(),
                            x: normed_ptr,
                            seq_len,
                            down_dtype: r.down_dtype,
                            ranges,
                        })?;
                        cpu_win = w.map(|w| (w, CpuLayerCtx { ptrs, n_planes, n_total, n, down_dtype: r.down_dtype }));
                    }
                }
            }
            down_dtype = r.down_dtype;
            let p = r.planes;
            (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12])
        } else {
        let scratch = expert_cache.ensure_scattered_ptr_scratch_bytes(
            super::super::expert_cache::scattered_ptr_scratch_bytes(n_total),
            || _gpu.sync(),
        );
        let ptr_bytes = n_total * 8;
        let mut off = 0usize;
        let mut upload = |v: &[*const u8]| -> *const *const u8 {
            if v.is_empty() { return std::ptr::null(); }
            let dst = unsafe { scratch.add(off) };
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, dst, ptr_bytes) };
            off += ptr_bytes;
            dst as *const *const u8
        };
        let gd_dev  = upload(&gd);  let gdm_dev = upload(&gdm);
        let gsc_dev = upload(&gsc); let gqs_dev = upload(&gqs);
        let ud_dev  = upload(&udv); let udm_dev = upload(&udm);
        let usc_dev = upload(&usc); let uqs_dev = upload(&uqs);
        let d0 = upload(&dp0); let d1 = upload(&dp1);
        let d2 = upload(&dp2); let d3 = upload(&dp3); let d4 = upload(&dp4);
        drop(upload);
        (gd_dev, gdm_dev, gsc_dev, gqs_dev, ud_dev, udm_dev, usc_dev, uqs_dev, d0, d1, d2, d3, d4)
        };

        // Scatter scratch for m*n expert-slots
        buf.ensure_moe_scattered_scratch(_gpu, n_total, intermediate, hidden_size)?;
        let act_ptr  = buf.moe_scattered_act_f32.as_ref().unwrap().as_mut_ptr();
        let act_cptr = buf.moe_scattered_act_f32.as_ref().unwrap().as_ptr();
        let down_ptr = buf.moe_scattered_down_f32.as_ref().unwrap().as_mut_ptr();
        let down_cptr = buf.moe_scattered_down_f32.as_ref().unwrap().as_ptr();

        // Gate+up+SwiGLU (single batched _scattered_m call)
        let rc = unsafe {
            laiath_kernels::dequant::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m(
                gd_dev, gdm_dev, gsc_dev, gqs_dev,
                ud_dev, udm_dev, usc_dev, uqs_dev,
                normed_ptr, act_ptr,
                intermediate as i32, hidden_size as i32, n as i32, seq_len as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MoE scattered gate+up+swiglu _m failed (rc={rc})")); }

        // Down projection (single batched _scattered_m call)
        let rc = unsafe {
            match down_dtype {
                12 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered_m(
                    d0, d1, d2, d3, act_cptr, down_ptr,
                    hidden_size as i32, intermediate as i32, n as i32, seq_len as i32),
                14 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(
                    d0, d1, d2, d3, act_cptr, down_ptr,
                    hidden_size as i32, intermediate as i32, n as i32, seq_len as i32),
                8 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered_m(
                    d0, d1, act_cptr, down_ptr,
                    hidden_size as i32, intermediate as i32, n as i32, seq_len as i32),
                13 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m(
                    d0, d1, d2, d3, d4, act_cptr, down_ptr,
                    hidden_size as i32, intermediate as i32, n as i32, seq_len as i32),
                _ => return Err(anyhow::anyhow!("down scattered_m: dtype {down_dtype}")),
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("MoE scattered down _m failed (rc={rc})")); }

        // Write top-k weights directly to USM (CPU-accessible shared memory).
        // Avoids copy_from_host H2D implicit sync stall (~3.5us per layer).
        if !table_mode {
        let mut flat_weights: Vec<f32> = Vec::with_capacity(seq_len * n);
        for w in &all_top_weights { flat_weights.extend_from_slice(w); }
        // Guard against a regressed/removed renormalization (e.g. the SMOE
        // slice at `renorm_smoe_top_k_weights` call site) silently shipping
        // un-normalized routing weights again: each per-token slice must sum
        // to ~1.0 before it reaches the accum kernel.
        debug_assert!(
            all_top_weights.iter().all(|w| (w.iter().sum::<f32>() - 1.0).abs() < 1e-3),
            "MoE routing weights must sum to ~1.0 per token"
        );
        let wgt_ptr = buf.moe_g_topk_wgt.as_mut_ptr();
        unsafe { std::ptr::copy_nonoverlapping(flat_weights.as_ptr(), wgt_ptr, flat_weights.len()); }
        }

        // Weighted bf16-accum (single batched _m call)
        if buf.moe_accum_bf16.is_none() {
            return Err(anyhow::anyhow!("MoE SSD-offload: moe_accum_bf16 not populated"));
        }
        let rc = unsafe {
            laiath_kernels::dequant::laiath_moe_scattered_weighted_accum_bf16_m(
                down_cptr,
                buf.moe_g_topk_wgt.as_ptr(),
                buf.moe_accum_bf16.as_ref().unwrap().as_mut_ptr(),
                hidden_size as i32, n as i32, seq_len as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MoE scattered weighted bf16-accum _m failed (rc={rc})")); }

        // DONE: moe_accum_bf16 stays in bf16 — downstream verify.rs already
        // reads it via fused_add_rms_norm_bf16. Saves 3x bf16->f32 copy + sync.

        // F32 shared expert: NOT supported in the multi-token batched path.
        // This model (Qwen3.6 Q4_K_M) uses shexp_bf16_ok=true for all layers,
        // so this branch is unreachable in practice. If a non-bf16 shexp model
        // is used with SSD MoE offload, the per-token fallback loop below
        // (the else branch) handles it correctly for seq_len==1 decode;
        // seq_len>1 would error here, which is acceptable since MTP verify
        // on a non-bf16-shexp model with SSD MoE offload is not a tested
        // combination.
        if !shexp_bf16_ok {
            return Err(anyhow::anyhow!(
                "MoE SSD multi-token path requires shexp_bf16_ok=true (unsupported shexp_dtype={})",
                moe.shexp_dtype
            ));
        }
    } else {
    for t in 0..seq_len {
        let token_ptr = unsafe { normed_ptr.offset((t * hidden_size) as isize) };
        let accum_ptr = unsafe { buf.moe_accum.as_mut_ptr().offset((t * hidden_size) as isize) };

        // 1. GPU router: logits = gate_inp @ hidden_token. int4-pure decode
        // (seq=1) uses bf16 variants when available; default path uses f32
        // only. Mirrors moe_forward_qwen's seq_len==1 precision selection
        // (moe_qwen.rs:671-710) — streaming decode is always seq_len==1 per
        // token, but this function is also used by prefill_streaming_qwen
        // with seq_len>1 (where scratch2_bf16 is not populated), so the same
        // seq_len==1 guard is required here.
        let rc = if seq_len == 1 {
            if let (Some(s2bf), Some(gi_bf)) = (&buf.scratch2_bf16, &moe.gate_inp_bf16) {
                let bf16_ptr = unsafe { s2bf.as_ptr().offset((t * hidden_size) as isize) };
                unsafe {
                    elementwise::laiath_esimd_matvec_bf16(
                        gi_bf.as_ptr(), bf16_ptr,
                        buf.router_logits.as_mut_ptr(),
                        n_experts as i32, hidden_size as i32,
                    )
                }
            } else if let Some(ref s2bf) = buf.scratch2_bf16 {
                let bf16_ptr = unsafe { s2bf.as_ptr().offset((t * hidden_size) as isize) };
                unsafe {
                    elementwise::laiath_matvec_f32w_bf16in(
                        moe.gate_inp.as_ptr() as *const f32, bf16_ptr,
                        buf.router_logits.as_mut_ptr(),
                        n_experts as i32, hidden_size as i32,
                    )
                }
            } else {
                unsafe {
                    elementwise::laiath_matvec_f32(
                        moe.gate_inp.as_ptr(), token_ptr, buf.router_logits.as_mut_ptr(),
                        n_experts as i32, hidden_size as i32,
                    )
                }
            }
        } else {
            unsafe {
                elementwise::laiath_matvec_f32(
                    moe.gate_inp.as_ptr(), token_ptr, buf.router_logits.as_mut_ptr(),
                    n_experts as i32, hidden_size as i32,
                )
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("MoE GPU router failed")); }

        // GPU top-k + softmax (ESIMD) — stays on device, only indices+weights D2H.
        // Saves ~1KB D2H per token vs D2H logits + CPU sort.
        let mut top_indices_host = vec![0i32; n_used];
        let mut top_weights_host = vec![0.0f32; n_used];
        let rc2 = unsafe {
            elementwise::laiath_top_k_softmax(
                buf.router_logits.as_ptr(),
                buf.top_k_indices.as_mut_ptr(),
                buf.top_k_weights.as_mut_ptr(),
                n_experts as i32, n_used as i32,
            )
        };
        if rc2 != 0 { return Err(anyhow::anyhow!("MoE GPU top-k failed")); }
        buf.top_k_indices.copy_to_host(&mut top_indices_host)?;
        buf.top_k_weights.copy_to_host(&mut top_weights_host)?;
        let top_indices: Vec<usize> = top_indices_host.iter().map(|&i| i as usize).collect();
        let top_weights: Vec<f32> = top_weights_host.clone();

        // #5 measurement: split the streaming-MoE cost into UPLOAD (prefetch
        // host->VRAM of the selected experts) vs COMPUTE (the gate/up/SwiGLU/
        // down GEMMs over the now-resident experts). Gated LAIATH_PROFILE_MOE=1.
        let prof_moe = laiath_diag::diag_env!("LAIATH_PROFILE_MOE").is_ok();
        let (h0, m0) = if prof_moe { expert_cache.snapshot() } else { (0, 0) };

        // 2a. MoE SSD-offload: fetch experts directly from USM-shared HostSoaPool.
        // No H2D copy — the USM pointer is valid from both CPU and GPU.
        // The scattered kernel reads the pool data directly.
        let ssd_mode = super::super::expert_ssd_store::moe_ssd_enabled();
        if ssd_mode {
            // The previous layer's predictive prefetch (if any) either already
            // completed (AtomicBool done flag) or is still running — the pool
            // Mutex naturally serializes `begin_batch` with the worker's
            // `with_decode_ssd_pool` acquisition, so no explicit join is needed.
            weights.with_decode_ssd_pool(|pool| {
                pool.begin_batch();
                Ok(())
            })?;
        } else {
            expert_cache.prefetch_async(layer_idx, &top_indices, weight_cache.unwrap(), gguf)?;
            expert_cache.sync_prefetch();
        }
        if prof_moe { _gpu.sync(); }
        let t_cmp0 = if prof_moe { Some(std::time::Instant::now()) } else { None };

        // 2b. Process the selected experts.
        //
        // #5 batched-offload-MoE: when LAIATH_OSCAR_BATCHED_OFFLOAD_MOE=1 AND
        // gate/up are Q4_K/Q5_K (the kernel's fusable set) AND the bf16 I/O
        // shadows exist, replace the per-expert micro-dispatch loop (40
        // dispatches/layer) with ONE `laiath_moe_fused_q4km_m` over the 8
        // experts that Task 1's `soa_run` just gathered contiguously into
        // device scratch (gate+up+swiglu+down+weighted-accum all batched).
        //
        // Accum reconciliation: the kernel reads bf16 input and writes a bf16
        // accumulator (`moe_accum_bf16`), exactly like the RESIDENT path
        // (`moe_forward`'s `_q4km_m` call). The streaming path's caller, by
        // contract, reads f32 `buf.moe_accum` (then re-syncs to bf16). So we
        // (a) feed `scratch2_bf16` (the fresh bf16 normed the caller already
        // synced) as `input_bf16`, (b) let the kernel WRITE the routed result
        // into `moe_accum_bf16` (the accum kernel is a pure `=` write, not
        // `+=`, so no pre-zero is needed), then (c) convert that token's bf16
        // slice back into f32 `moe_accum`. The shared expert below then runs
        // UNCHANGED in f32 and `+=`-accumulates into f32 `moe_accum`, so the
        // final f32 buffer matches what the per-expert loop would produce.
        // Gate/up gated to Q4_K (12) only: Task 1's `SoaExpertRun` carries the
        // gate/up Q4_K plane group (d/dmin/scales/qs) but NOT a `qh` plane, so
        // it cannot feed the kernel's Q5_K gate/up branch. UD-Q4_K_M routed
        // gate/up are Q4_K, so this covers the target model; any Q5_K gate/up
        // falls through to the per-expert loop. Down supports 12/13/14/8.
        // Gather-FREE batched-offload path (#5 follow-up). The per-token plane
        // *gather* was proved a net loss: on B390 UMA a single contiguous copy
        // of one layer's 8-expert SOA planes (13.5 MB) costs ~2.1 ms — more than
        // the 0.87 ms micro-dispatch baseline — because the gather is a
        // redundant read+write the compute doesn't pay. So instead of gathering,
        // we read each resident slot's SOA planes IN PLACE and replace the 5
        // micro-dispatches/expert (gate matvec, up matvec, swiglu, down matvec,
        // accum) with 3 (FUSED gate+up+swiglu, SOA down, accum): 40 → 24
        // dispatches/layer, zero copies. Spike `gather_free_perslot_fused_spike`
        // measured 1.39× on the exact kernels + scattered-slot layout wired here.
        //
        // Gated to gate/up Q4_K (12) + down Q4_K (12)/Q6_K (14) — the dtype set
        // with both a fused gate+up+swiglu SOA kernel and a SOA down-perbatch
        // kernel. Any other dtype falls through to the unchanged micro-dispatch
        // loop. Stays entirely in f32 (like that loop), so accumulation is
        // byte-comparable and no bf16 accum shadow is needed.
        // Only gate/up dtype is constrained (Q4_K=12) — the fused gate+up+SwiGLU
        // SOA kernel exists for Q4_K only. Down stays dtype-agnostic: SOA-down-
        // perbatch for the two dtypes that have it (12/14), else the SAME AOS
        // dtype-aware matvec the micro path uses (covers Q5_K=13/Q8_0=8). Either
        // down route is one dispatch reading the slot in place, so all offloaded
        // layers get the 5→3 dispatch reduction (fuse gate+up+swiglu), not just
        // the Q4_K/Q6_K-down minority.
        // MoE SSD-offload prototype: when LAIATH_MOE_SSD_ENABLE=1, VRAM cache
        // slots never receive an AOS H2D copy (`upload_expert_copy_queue_ssd`
        // writes only the SOA region), so `ExpertCache::get_expert`/`ExpertPtrs`
        // must never be called and the AOS-based micro-dispatch `else` branch
        // below must never run — the SOA-only dispatch below is MANDATORY,
        // not conditional on the unrelated `LAIATH_OSCAR_BATCHED_OFFLOAD_MOE`
        // flag. Gate/up have no SOA path for any dtype but Q4_K (this model's
        // gate/up are always Q4_K), so a non-Q4_K gate/up under SSD-offload
        // returns an explicit "unsupported" error rather than falling back to
        // AOS, per the "never AOS when SSD offload is ON" requirement.
        let ssd_mode = super::super::expert_ssd_store::moe_ssd_enabled();
        if ssd_mode && !(moe.gate_exp_dtype == 12 && moe.up_exp_dtype == 12) {
            return Err(anyhow::anyhow!(
                "MoE SSD-offload: gate/up dtype {}/{} has no SOA-only dispatch (Q4_K=12 only supported); refusing AOS fallback",
                moe.gate_exp_dtype, moe.up_exp_dtype
            ));
        }
        let batched = (ssd_mode || batched_offload_moe_enabled())
            && moe.gate_exp_dtype == 12
            && moe.up_exp_dtype == 12;

        if batched {
            let ssd_mode = super::super::expert_ssd_store::moe_ssd_enabled();
            if ssd_mode {
                let n = top_indices.len();
                let mut gd: Vec<*const u8> = Vec::with_capacity(n);
                let mut gdm: Vec<*const u8> = Vec::with_capacity(n);
                let mut gsc: Vec<*const u8> = Vec::with_capacity(n);
                let mut gqs: Vec<*const u8> = Vec::with_capacity(n);
                let mut udv: Vec<*const u8> = Vec::with_capacity(n);
                let mut udm: Vec<*const u8> = Vec::with_capacity(n);
                let mut usc: Vec<*const u8> = Vec::with_capacity(n);
                let mut uqs: Vec<*const u8> = Vec::with_capacity(n);
                let mut dp0: Vec<*const u8> = Vec::with_capacity(n);
                let mut dp1: Vec<*const u8> = Vec::with_capacity(n);
                let mut dp2: Vec<*const u8> = Vec::with_capacity(n);
                let mut dp3: Vec<*const u8> = Vec::with_capacity(n);
                let mut dp4: Vec<*const u8> = Vec::with_capacity(n);
                let mut down_dtype: u32 = 0;

                // Fine-grained SSD-path breakdown (gated on the existing
                // LAIATH_PROFILE_MOE flag). The pre-existing upload/compute
                // split above times `begin_batch()` as "upload" and lumps
                // the ENTIRE pool-fetch + pointer-array-build + kernel
                // dispatch into "compute" — not informative for isolating
                // host-pool overhead from kernel time. These three buckets
                // (fetch/ptrup/kernel) replace that ambiguity for ssd_mode.
                let t_fetch0 = if prof_moe { Some(std::time::Instant::now()) } else { None };
                let (ph0, pm0) = if prof_moe {
                    weights.with_decode_ssd_pool(|pool| Ok(pool.snapshot()))?
                } else { (0, 0) };

                weights.with_decode_ssd_pool(|pool| {
                    for &expert_idx in top_indices.iter() {
                        let e = pool.get_or_fetch_all(layer_idx, expert_idx)?;
                        down_dtype = e.down_dtype;
                        let base = e.data;
                        let gl = e.gate_len; let ul = e.up_len;
                        // Gate Q4_K planes
                        let nb = gl / 144; let (d, dm, sc, _qs) = (nb*2, nb*2, nb*12, nb*128);
                        gd.push(base); gdm.push(unsafe { base.add(d) });
                        gsc.push(unsafe { base.add(d+dm) }); gqs.push(unsafe { base.add(d+dm+sc) });
                        // Up Q4_K planes
                        let up_base = unsafe { base.add(gl) };
                        let nb = ul / 144; let (d, dm, sc, _qs) = (nb*2, nb*2, nb*12, nb*128);
                        udv.push(up_base); udm.push(unsafe { up_base.add(d) });
                        usc.push(unsafe { up_base.add(d+dm) }); uqs.push(unsafe { up_base.add(d+dm+sc) });
                        // Down planes
                        let down_base = unsafe { base.add(gl + ul) };
                        match e.down_dtype {
                            12 => { let nb = e.down_len / 144; let (a,b,c,_d) = (nb*2,nb*2,nb*12,nb*128);
                                    dp0.push(down_base); dp1.push(unsafe { down_base.add(a) });
                                    dp2.push(unsafe { down_base.add(a+b) }); dp3.push(unsafe { down_base.add(a+b+c) }); }
                            13 => { let nb = e.down_len / 176; let (a,b,c,qh_sz,_qs_sz) = (nb*2,nb*2,nb*12,nb*32,nb*128);
                                    dp0.push(down_base); dp1.push(unsafe { down_base.add(a) });
                                    dp2.push(unsafe { down_base.add(a+b) }); dp3.push(unsafe { down_base.add(a+b+c) });
                                    dp4.push(unsafe { down_base.add(a+b+c+qh_sz) }); }
                            14 => { let nb = e.down_len / 210; let (ql_sz,qh_sz,sc_sz,_d_sz) = (nb*128,nb*64,nb*16,nb*2);
                                    dp0.push(down_base); dp1.push(unsafe { down_base.add(ql_sz) });
                                    dp2.push(unsafe { down_base.add(ql_sz+qh_sz) }); dp3.push(unsafe { down_base.add(ql_sz+qh_sz+sc_sz) }); }
                            8  => { let nb = e.down_len / 34;
                                    dp0.push(down_base); dp1.push(unsafe { down_base.add(nb*2) }); }
                            _ => return Err(anyhow::anyhow!("down dtype {}", e.down_dtype)),
                        }
                    }
                    Ok(())
                })?;

                // Cross-layer predictive prefetch (Optimization 2,
                // `LAIATH_SSD_POOL_PREDICT_PREFETCH=1`): layer N's router
                // INPUT (`token_ptr`) fed through layer N+1's ACTUAL gate
                // weights approximates N+1's likely top-k (a proxy — N+1's
                // TRUE router input isn't available until N's full block,
                // including its own MoE, finishes). Of the predicted top-k,
                // prefetch the top P not already resident, on a background
                // thread, so it overlaps with THIS layer's own MoE compute
                // below rather than competing with this layer's real fetch
                // for SSD bandwidth (spawned only after the real fetch above
                // has released the pool lock). Fires once per layer per
                // streaming step — decode (seq_len==1, t is always 0) OR MTP
                // verify (seq_len==m_total>1) — using token 0's `token_ptr`
                // as the router-input proxy: verified tokens share one
                // continuation, so token 0 is a good proxy per the same
                // birthday-overlap reasoning already used elsewhere in this
                // codebase for MTP. Explicitly excluded for
                // `prefill_streaming_qwen` via `is_streaming_step=false`
                // (prefill passes seq_len>1 with is_streaming_step=false, so
                // this block never fires there).
                if t == 0
                    && is_streaming_step
                    && layer_idx + 1 < weights.n_layers
                    && super::super::expert_ssd_store::ssd_pool_predict_prefetch_enabled()
                {
                    let next_moe = &weights.layers[layer_idx + 1].moe;
                    let rc = unsafe {
                        elementwise::laiath_matvec_f32(
                            next_moe.gate_inp.as_ptr(), token_ptr, buf.router_logits.as_mut_ptr(),
                            n_experts as i32, hidden_size as i32,
                        )
                    };
                    if rc == 0 {
                        // GPU top-k + softmax for prefetch prediction.
                        let rc2 = unsafe {
                            elementwise::laiath_top_k_softmax(
                                buf.router_logits.as_ptr(),
                                buf.top_k_indices.as_mut_ptr(),
                                buf.top_k_weights.as_mut_ptr(),
                                n_experts as i32, n_used as i32,
                            )
                        };
                        if rc2 == 0 {
                            let mut pred_indices_host = vec![0i32; n_used];
                            if buf.top_k_indices.copy_to_host(&mut pred_indices_host).is_ok() {
                                let pred_indices: Vec<usize> = pred_indices_host.iter().map(|&i| i as usize).collect();
                                let next_layer = layer_idx + 1;
                                let p = super::super::expert_ssd_store::ssd_pool_predict_prefetch_p();
                                let candidates = pred_indices;
                                if let Some(pf) = prefetch {
                                    let weights_addr = weights as *const ModelWeights as usize;
                                    pf.try_prefetch(next_layer, &candidates, p, weights_addr);
                                }
                            }
                        }
                    }
                }

                let t_fetch = t_fetch0.map(|t| t.elapsed());
                let (ph1, pm1) = if prof_moe {
                    weights.with_decode_ssd_pool(|pool| Ok(pool.snapshot()))?
                } else { (0, 0) };
                let t_ptrup0 = if prof_moe { Some(std::time::Instant::now()) } else { None };

                // Write pointer arrays directly into `scratch` — it's
                // `raw_malloc_device`-backed, which on this UMA iGPU resolves
                // to `sycl::malloc_shared` (gpu_runtime.cpp's
                // `laiath_gpu_malloc_device`), i.e. CPU- and GPU-visible the
                // same as HostSoaPool's own pool entries. A plain host
                // memcpy is therefore already coherent for the kernels
                // launched immediately below (same thread, same in-order
                // queue, so the writes happen-before the kernel submission)
                // — no H2D copy-queue submission or `depend_on_copies()`
                // dependency edge is needed, unlike a `malloc_device`-only
                // (device-private) buffer.
                let scratch = expert_cache.ensure_scattered_ptr_scratch();
                let ptr_bytes = n * 8;
                let mut off = 0usize;
                let mut upload = |v: &[*const u8]| {
                    if v.is_empty() { return std::ptr::null(); }
                    let dst = unsafe { scratch.add(off) };
                    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, dst, ptr_bytes) };
                    off += ptr_bytes;
                    dst as *const *const u8
                };
                let gd_dev  = upload(&gd);  let gdm_dev = upload(&gdm);
                let gsc_dev = upload(&gsc); let gqs_dev = upload(&gqs);
                let ud_dev  = upload(&udv); let udm_dev = upload(&udm);
                let usc_dev = upload(&usc); let uqs_dev = upload(&uqs);
                let d0 = upload(&dp0); let d1 = upload(&dp1);
                let d2 = upload(&dp2); let d3 = upload(&dp3); let d4 = upload(&dp4);
                drop(upload);
                if prof_moe { _gpu.sync(); }
                let t_ptrup = t_ptrup0.map(|t| t.elapsed());
                let t_kernel0 = if prof_moe { Some(std::time::Instant::now()) } else { None };

                // Multi-expert scratch, correctly sized for `n` experts (fixes
                // a pre-existing OOB write/read: `buf.expert_act`/`expert_down`
                // are allocated for ONE expert only, but the scattered kernels
                // below write `n * {intermediate,hidden}` rows in one launch).
                buf.ensure_moe_scattered_scratch(_gpu, n, intermediate, hidden_size)?;
                let act_ptr  = buf.moe_scattered_act_f32.as_ref().unwrap().as_mut_ptr();
                let act_cptr = buf.moe_scattered_act_f32.as_ref().unwrap().as_ptr();
                let down_ptr = buf.moe_scattered_down_f32.as_ref().unwrap().as_mut_ptr();
                let down_cptr = buf.moe_scattered_down_f32.as_ref().unwrap().as_ptr();

                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
                        gd_dev, gdm_dev, gsc_dev, gqs_dev,
                        ud_dev, udm_dev, usc_dev, uqs_dev,
                        token_ptr, act_ptr,
                        intermediate as i32, hidden_size as i32, n as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE scattered gate+up+swiglu failed (rc={rc})")); }

                let rc = unsafe {
                    match down_dtype {
                        12 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered(
                            d0, d1, d2, d3, act_cptr, down_ptr,
                            hidden_size as i32, intermediate as i32, n as i32),
                        14 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered(
                            d0, d1, d2, d3, act_cptr, down_ptr,
                            hidden_size as i32, intermediate as i32, n as i32),
                        8 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered(
                            d0, d1, act_cptr, down_ptr,
                            hidden_size as i32, intermediate as i32, n as i32),
                        13 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered(
                            d0, d1, d2, d3, d4, act_cptr, down_ptr,
                            hidden_size as i32, intermediate as i32, n as i32),
                        _ => return Err(anyhow::anyhow!("down scattered: dtype {down_dtype}")),
                    }
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE scattered down failed (rc={rc})")); }

                // Weighted bf16-accumulate: baseline's
                // per-expert-round-then-bf16-accumulate schedule (SSD-offload
                // gap #1 fix — see laiath_moe_scattered_weighted_accum_bf16's
                // doc comment in esimd_moe_batched.cpp). Replaces the
                // f32-exact-sum-then-single-final-round approach
                // (`laiath_scaled_add` into f32 `buf.moe_accum`, later synced
                // to bf16 ONCE by the caller) with baseline's exact rounding
                // order: round each expert's f32 down-output to bf16
                // individually, then accumulate in bf16 arithmetic.
                //
                // Requires buf.moe_accum_bf16 (populated whenever
                // buf.scratch2_bf16 is, which the SSD-offload decode path
                // guarantees per decode.rs's moe_used_bf16 gate). Upload
                // top_weights to buf.top_k_weights (sized [n_experts_used]
                // f32, large enough for n <= n_experts_used) so the kernel
                // reads weights device-side.
                if buf.moe_accum_bf16.is_none() {
                    return Err(anyhow::anyhow!("MoE SSD-offload: moe_accum_bf16 not populated"));
                }
                let tw_ptr = buf.top_k_weights.as_mut_ptr();
                unsafe { std::ptr::copy_nonoverlapping(top_weights.as_ptr(), tw_ptr, top_weights.len()); }
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_moe_scattered_weighted_accum_bf16(
                        down_cptr,
                        buf.top_k_weights.as_ptr(),
                        buf.moe_accum_bf16.as_ref().unwrap().as_mut_ptr().offset((t * hidden_size) as isize),
                        hidden_size as i32, n as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE scattered weighted bf16-accumulate failed (rc={rc})")); }
                // bf16→f32 sync: only needed when the shared expert runs
                // in f32 (shexp_bf16_ok=false). In the bf16 path the
                // downstream verify.rs reads moe_accum_bf16 directly via
                // fused_add_rms_norm_bf16 — this copy is dead work there.
                if !shexp_bf16_ok {
                    let rc = unsafe {
                        elementwise::laiath_esimd_bf16_to_f32_copy(
                            buf.moe_accum_bf16.as_ref().unwrap().as_ptr().offset((t * hidden_size) as isize),
                            buf.moe_accum.as_mut_ptr().offset((t * hidden_size) as isize),
                            hidden_size as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("MoE scattered bf16->f32 sync failed (rc={rc})")); }
                }
                if prof_moe {
                    _gpu.sync();
                    let t_kernel = t_kernel0.unwrap().elapsed();
                    eprintln!(
                        "[PROFILE_MOE_SSD] layer={layer_idx} n={n} \
                         pool_fetch={:.3}ms ptr_upload={:.3}ms kernel={:.3}ms \
                         pool_hits+={} pool_misses+={} (fetch phase) | \
                         total_pool_hits={} total_pool_misses={}",
                        t_fetch.unwrap().as_secs_f64() * 1000.0,
                        t_ptrup.unwrap().as_secs_f64() * 1000.0,
                        t_kernel.as_secs_f64() * 1000.0,
                        ph1 - ph0, pm1 - pm0,
                        ph1, pm1,
                    );
                }
            } else {
                // Non-SSD batched-offload path (unchanged).
                buf.moe_g_topk_idx.copy_from_host(&[0i32])?;
                let idx0 = buf.moe_g_topk_idx.as_ptr() as *const i32;
                for (&expert_idx, &expert_weight) in top_indices.iter().zip(top_weights.iter()) {
                    let ptrs = Some(expert_cache.get_expert(layer_idx, expert_idx, weight_cache.unwrap(), gguf)?);
                    let run = expert_cache.soa_slot_planes(layer_idx, expert_idx as u32);

                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
                            run.gate_d, run.gate_dmin, run.gate_scales, run.gate_qs,
                            run.up_d, run.up_dmin, run.up_scales, run.up_qs,
                            idx0, token_ptr, buf.expert_act.as_mut_ptr(),
                            intermediate as i32, hidden_size as i32, 1,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("MoE fused gate+up+swiglu failed (rc={rc})")); }
                    let rc = unsafe {
                        match run.down_dtype {
                            12 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(
                                run.down_d, run.down_dmin, run.down_scales, run.down_qs,
                                idx0, buf.expert_act.as_ptr(), buf.expert_down.as_mut_ptr(),
                                hidden_size as i32, intermediate as i32, 1),
                            14 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(
                                run.down_ql, run.down_qh, run.down_scales, run.down_d,
                                idx0, buf.expert_act.as_ptr(), buf.expert_down.as_mut_ptr(),
                                hidden_size as i32, intermediate as i32, 1),
                            _other => dequant_matvec_by_dtype_raw_fn(
                                moe.down_exp_dtype, ptrs.unwrap().down,
                                buf.expert_act.as_ptr(), buf.expert_down.as_mut_ptr(),
                                down_exp_nrows as i32, down_exp_ncols as i32),
                        }
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("MoE down failed (rc={rc})")); }
                    let rc = unsafe { elementwise::laiath_scaled_add(accum_ptr, buf.expert_down.as_ptr(), expert_weight, hidden_size as i32) };
                    if rc != 0 { return Err(anyhow::anyhow!("MoE scaled_add failed (rc={rc})")); }
                }
            }
        } else {
            // Per-expert micro-dispatch loop (default path -- unchanged).
            // Unreachable when ssd_mode: `batched` is forced true whenever
            // ssd_mode is set (and we already returned Err above if gate/up
            // weren't Q4_K), so this AOS-only branch never executes under
            // SSD-offload.
            debug_assert!(!ssd_mode, "AOS micro-dispatch loop must never run under MoE SSD-offload");
            for (&expert_idx, &expert_weight) in top_indices.iter().zip(top_weights.iter()) {
                let ptrs = expert_cache.get_expert(layer_idx, expert_idx, weight_cache.unwrap(), gguf)?;

                // Gate projection (dtype-aware)
                let rc = unsafe {
                    dequant_matvec_by_dtype_raw_fn(
                        moe.gate_exp_dtype,
                        ptrs.gate, token_ptr, buf.expert_gate.as_mut_ptr(),
                        gate_exp_nrows as i32, gate_exp_ncols as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert gate failed")); }

                // Up projection (dtype-aware)
                let rc = unsafe {
                    dequant_matvec_by_dtype_raw_fn(
                        moe.up_exp_dtype,
                        ptrs.up, token_ptr, buf.expert_up.as_mut_ptr(),
                        gate_exp_nrows as i32, gate_exp_ncols as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert up failed")); }

                // SwiGLU
                let rc = unsafe {
                    elementwise::laiath_esimd_swiglu(
                        buf.expert_gate.as_ptr(), buf.expert_up.as_ptr(),
                        buf.expert_act.as_mut_ptr(), intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert SwiGLU failed")); }

                // Down projection (dtype-aware)
                let rc = unsafe {
                    dequant_matvec_by_dtype_raw_fn(
                        moe.down_exp_dtype,
                        ptrs.down, buf.expert_act.as_ptr(), buf.expert_down.as_mut_ptr(),
                        down_exp_nrows as i32, down_exp_ncols as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert down failed")); }

                // GPU-side accumulate: moe_accum[t] += weight * expert_down
                let rc = unsafe {
                    elementwise::laiath_scaled_add(
                        accum_ptr, buf.expert_down.as_ptr(),
                        expert_weight, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE expert accumulate failed")); }
            }
        }

        let t_upload: Option<std::time::Duration> = Some(std::time::Duration::ZERO); // no H2D with USM
        if prof_moe {
            _gpu.sync();
            let t_compute = t_cmp0.unwrap().elapsed();
            let (h1, m1) = expert_cache.snapshot();
            eprintln!("[PROFILE_MOE] layer={layer_idx} experts={} upload={:.2}ms compute={:.2}ms | hits+={} misses+={} (uploaded {} experts)",
                top_indices.len(),
                t_upload.unwrap().as_secs_f64() * 1000.0,
                t_compute.as_secs_f64() * 1000.0,
                h1 - h0, m1 - m0, m1 - m0);
        }

        // 3. Shared expert (dtype-aware). int4-pure routes K-quant shexp
        // through `quant_matvec_batched_soa_kq` with m=1 so the SOA
        // aosparity kernel is dispatched — matches the AOS scalar output
        // bit-for-bit and lets the shexp AOS arena be dropped.
        //
        // SSD-offload bf16-accumulate path: when bf16 shadow buffers are
        // live (moe_used_bf16-equivalent condition for this streaming
        // function — seq_len==1, scratch2_bf16 present, moe_accum_bf16
        // present), use baseline's fully-fused bf16-input shared-expert
        // kernels (element_wise_int4.cpp:3733-3865 /
        // laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_{q8_0,q6_k}_soa_bf16in_m
        // + laiath_esimd_moe_shexp_down_scaled_accum_{q8_0,q6_k}_soa_bf16_m,
        // already wired for the prefill q4km_m path above at line ~490).
        // This accumulates the shared-expert's scaled contribution directly
        // into moe_accum_bf16 in bf16 arithmetic, matching baseline's
        // rounding order (gap #3 fix). Falls back to the existing always-f32
        // path (unchanged) for any other configuration — scoped narrowly per
        // the "don't touch the legacy path" instruction.
        // `shexp_bf16_ok` is computed once above the loop (it doesn't depend
        // on `t`) — see the D2H-download-skip comment near the top of this
        // function.

        if !shexp_bf16_ok {
            let rc = unsafe {
                {
                    super::super::utils::quant_matvec_batched_soa_kq(
                        moe.shexp_dtype, moe.gate_shexp.as_ptr(),
                        &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
                        token_ptr, buf.shared_gate_out.as_mut_ptr(),
                        1, shared_intermediate as i32, hidden_size as i32, _gpu)
                }
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE shared gate failed")); }

            let rc = unsafe {
                {
                    super::super::utils::quant_matvec_batched_soa_kq(
                        moe.shexp_dtype, moe.up_shexp.as_ptr(),
                        &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
                        token_ptr, buf.shared_up_out.as_mut_ptr(),
                        1, shared_intermediate as i32, hidden_size as i32, _gpu)
                }
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE shared up failed")); }

            let rc = unsafe {
                elementwise::laiath_esimd_swiglu(
                    buf.shared_gate_out.as_ptr(), buf.shared_up_out.as_ptr(),
                    buf.shared_act.as_mut_ptr(), shared_intermediate as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE shared SwiGLU failed")); }

            let rc = unsafe {
                {
                    super::super::utils::quant_matvec_batched_soa_kq(
                        moe.down_shexp_dtype, moe.down_shexp.as_ptr(),
                        &moe.down_shexp_soa, &moe.down_shexp_kq_soa,
                        buf.shared_act.as_ptr(), buf.shared_down.as_mut_ptr(),
                        1, hidden_size as i32, shared_intermediate as i32, _gpu)
                }
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE shared down failed")); }

            // Shared expert gate: scalar sigmoid on CPU, then GPU accumulate.
            // `normed_host` is only populated (non-empty) in this `else`
            // branch (`shexp_bf16_ok == false`), so this slice is always
            // in-bounds here.
            let token_slice = &normed_host[t * hidden_size..(t + 1) * hidden_size];
            let mut shared_gate_val = 0.0_f64;
            for d in 0..hidden_size {
                shared_gate_val += gate_inp_shexp_host[d] as f64 * token_slice[d] as f64;
            }
            let shared_weight = (1.0 / (1.0 + (-shared_gate_val).exp())) as f32;

            let rc = unsafe {
                elementwise::laiath_scaled_add(
                    accum_ptr, buf.shared_down.as_ptr(),
                    shared_weight, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE shared accumulate failed")); }
        }
    }
    } // close else { ssd_multi conditional

    // Shared-expert bf16-fused path, hoisted OUTSIDE the per-token loop above:
    // the `_m` multi-row kernels (already wired for the resident group-gemm
    // path at ~line 463) process all `seq_len` rows in ONE dispatch, so this
    // must run once per layer rather than once per `t`. Mirrors the placement
    // of the `shexp_m_ok` block relative to its own (already-batched) caller.
    if shexp_bf16_ok {
        let s2bf_ptr = buf.scratch2_bf16.as_ref().unwrap().as_ptr();
        let acbf_ptr = buf.moe_accum_bf16.as_ref().unwrap().as_mut_ptr();
        let shexp_act_ptr = buf.shared_act.as_mut_ptr();
        let shexp_scalar_ptr = buf.shared_gate_scalar.as_mut_ptr();

        match moe.shexp_dtype {
            8 => {
                let (gs_sc, gs_val) = match &moe.gate_shexp_kq_soa {
                    Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                    _ => unreachable!(),
                };
                let (us_sc, us_val) = match &moe.up_shexp_kq_soa {
                    Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                    _ => unreachable!(),
                };
                let (ds_sc, ds_val) = match &moe.down_shexp_kq_soa {
                    Some(KQuantSoa::Q8_0 { scales, values }) => (scales.as_ptr(), values.as_ptr()),
                    _ => unreachable!(),
                };
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(
                        gs_sc, gs_val, us_sc, us_val,
                        s2bf_ptr,
                        shexp_act_ptr,
                        moe.gate_inp_shexp.as_ptr() as *const f32,
                        shexp_scalar_ptr,
                        shared_intermediate as i32, hidden_size as i32, seq_len as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE streaming shexp bf16 Q8_0 gate+up+swiglu+dot_sigmoid failed")); }
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(
                        ds_sc, ds_val,
                        shexp_act_ptr as *const f32,
                        acbf_ptr,
                        shexp_scalar_ptr as *const f32,
                        hidden_size as i32, shared_intermediate as i32, seq_len as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE streaming shexp bf16 Q8_0 down+scaled_accum failed")); }
            }
            12 => {
                // pruned-v2: Q4_K gate/up; down is per-layer Q6_K OR Q4_K (selected below).
                let (g_d, g_dmin, g_sc, g_qs) = match &moe.gate_shexp_kq_soa {
                    Some(KQuantSoa::Q4K { d, dmin, scales, qs }) =>
                        (d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr()),
                    _ => unreachable!(),
                };
                let (u_d, u_dmin, u_sc, u_qs) = match &moe.up_shexp_kq_soa {
                    Some(KQuantSoa::Q4K { d, dmin, scales, qs }) =>
                        (d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr()),
                    _ => unreachable!(),
                };
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(
                        g_d, g_dmin, g_sc, g_qs,
                        u_d, u_dmin, u_sc, u_qs,
                        s2bf_ptr,
                        shexp_act_ptr,
                        moe.gate_inp_shexp.as_ptr() as *const f32,
                        shexp_scalar_ptr,
                        shared_intermediate as i32, hidden_size as i32, seq_len as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE streaming shexp bf16 Q4_K gate+up+swiglu+dot_sigmoid failed")); }
                match &moe.down_shexp_kq_soa {
                    Some(KQuantSoa::Q6K { ql, qh, scales, d }) => {
                        let rc = unsafe {
                            laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
                                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                                shexp_act_ptr as *const f32,
                                acbf_ptr,
                                shexp_scalar_ptr as *const f32,
                                hidden_size as i32, shared_intermediate as i32, seq_len as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("MoE streaming shexp bf16 Q4_K/Q6_K down+scaled_accum failed")); }
                    }
                    Some(KQuantSoa::Q4K { d, dmin, scales, qs }) => {
                        let rc = unsafe {
                            laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(
                                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                                shexp_act_ptr as *const f32,
                                acbf_ptr,
                                shexp_scalar_ptr as *const f32,
                                hidden_size as i32, shared_intermediate as i32, seq_len as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("MoE streaming shexp bf16 Q4_K down+scaled_accum failed")); }
                    }
                    _ => unreachable!(),
                }
            }
            14 => {
                let (g_ql, g_qh, g_sc, g_d) = match &moe.gate_shexp_kq_soa {
                    Some(KQuantSoa::Q6K { ql, qh, scales, d }) =>
                        (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                    _ => unreachable!(),
                };
                let (u_ql, u_qh, u_sc, u_d) = match &moe.up_shexp_kq_soa {
                    Some(KQuantSoa::Q6K { ql, qh, scales, d }) =>
                        (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                    _ => unreachable!(),
                };
                let (d_ql, d_qh, d_sc, d_d) = match &moe.down_shexp_kq_soa {
                    Some(KQuantSoa::Q6K { ql, qh, scales, d }) =>
                        (ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr()),
                    _ => unreachable!(),
                };
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(
                        g_ql, g_qh, g_sc, g_d,
                        u_ql, u_qh, u_sc, u_d,
                        s2bf_ptr,
                        shexp_act_ptr,
                        moe.gate_inp_shexp.as_ptr() as *const f32,
                        shexp_scalar_ptr,
                        shared_intermediate as i32, hidden_size as i32, seq_len as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE streaming shexp bf16 Q6_K gate+up+swiglu+dot_sigmoid failed")); }
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
                        d_ql, d_qh, d_sc, d_d,
                        shexp_act_ptr as *const f32,
                        acbf_ptr,
                        shexp_scalar_ptr as *const f32,
                        hidden_size as i32, shared_intermediate as i32, seq_len as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("MoE streaming shexp bf16 Q6_K down+scaled_accum failed")); }
            }
            _ => unreachable!(),
        }
    }

    // 10-20 CPU experts, `join` (plan §3.1 step 5): after the streaming shared expert (the routed accum `=` and the shared
    // `+=` are enqueued), bounded wait for the pool, then the combine adds y into `moe_accum_bf16` (DA-9).
    if let Some((act, ctx)) = cpu_win.take() {
        let rt = super::super::cpu_expert::rt().ok_or_else(|| anyhow::anyhow!("cpu expert window without runtime"))?;
        let accum = buf.moe_accum_bf16.as_ref().ok_or_else(|| anyhow::anyhow!("cpu expert join: moe_accum_bf16 missing"))?.as_mut_ptr();
        let j = rt.join_wait(act)?;
        let verify = j.saved_ptrs.is_some() && j.n_slots > 0;
        let rows = seq_len * hidden_size;
        let mut a0 = vec![0u16; if verify { rows } else { 0 }];
        if verify {
            // A0 = GPU experts + shared expert, before the combine.
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            if laiath_kernels::gpu::raw_memcpy_d2h(a0.as_mut_ptr() as *mut u8, accum as *const u8, rows * 2) != 0 {
                return Err(anyhow::anyhow!("cpu expert verify: A0 readback failed"));
            }
        }
        // DIAG nocombine is honoured: the combine is not enqueued and finish accounts combine_skipped.
        let do_combine = rt.cpu.diag() != super::super::cpu_expert::CpuDiag::NoCombine;
        if do_combine {
            rt.combine(&j, accum)?;
        }
        if verify {
            cpu_verify_shadow(rt, &j, &ctx, buf, a0, accum, normed_ptr, seq_len, hidden_size, intermediate)?;
        }
        rt.finish(&j, super::super::expert_ssd_store::table_prefetch_enabled(), do_combine);
    }

    // moe_accum is now fully populated on GPU.
    Ok(())
}

#[cfg(feature = "sycl")]
/// Resolved-array facts of one layer call that the CPU-expert join needs after the table branch (10-20).
struct CpuLayerCtx {
    ptrs: *mut u64,
    n_planes: usize,
    n_total: usize,
    n: usize,
    down_dtype: u32,
}

#[cfg(feature = "sycl")]
/// `DIAG=verify` shadow compare (plan §3.8, DA-11): the CPU slots recomputed by the existing gate/up, down and accum
/// launches on the pre-export plane pointers (every other slot null), compared with what the combine added.
#[allow(clippy::too_many_arguments)]
fn cpu_verify_shadow(
    rt: &super::super::cpu_expert::CpuRt, j: &super::super::cpu_expert::Joined, ctx: &CpuLayerCtx, buf: &ScratchBuffers,
    a0: Vec<u16>, accum: *mut u16, normed_ptr: *const f32, seq_len: usize, hidden_size: usize, intermediate: usize,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::gpu::{raw_free_tracked, raw_malloc_device_only, raw_memcpy_d2h, raw_memcpy_h2d};
    let saved = j.saved_ptrs.as_ref().ok_or_else(|| anyhow::anyhow!("cpu expert verify: no pre-export pointers"))?;
    let (np, nt, rows) = (ctx.n_planes, ctx.n_total, seq_len * hidden_size);
    // A1 = after the combine; the export's nulling is visible in the resolved arrays now.
    unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    let mut a1 = vec![0u16; rows];
    let mut after = vec![0u64; np * nt];
    if raw_memcpy_d2h(a1.as_mut_ptr() as *mut u8, accum as *const u8, rows * 2) != 0
        || raw_memcpy_d2h(after.as_mut_ptr() as *mut u8, ctx.ptrs as *const u8, np * nt * 8) != 0
    {
        return Err(anyhow::anyhow!("cpu expert verify: A1 / pointer readback failed"));
    }
    // Inverse arrays: only the slots the export moved to the CPU keep their saved pointers.
    let mut inv = vec![0u64; np * nt];
    for s in 0..nt {
        if saved[s] != 0 && after[s] == 0 {
            for p in 0..np {
                inv[p * nt + s] = saved[p * nt + s];
            }
        }
    }
    let inv_dev = raw_malloc_device_only(np * nt * 8) as *mut u64;
    let g_dev = raw_malloc_device_only(rows * 2) as *mut u16;
    if inv_dev.is_null() || g_dev.is_null() {
        if !inv_dev.is_null() { raw_free_tracked(inv_dev as *mut u8, np * nt * 8); }
        if !g_dev.is_null() { raw_free_tracked(g_dev as *mut u8, rows * 2); }
        return Err(anyhow::anyhow!("cpu expert verify: scratch alloc failed"));
    }
    let res = (|| -> Result<Vec<u16>, anyhow::Error> {
        if raw_memcpy_h2d(inv_dev as *mut u8, inv.as_ptr() as *const u8, np * nt * 8) != 0 {
            return Err(anyhow::anyhow!("cpu expert verify: inverse array upload failed"));
        }
        let pl = |p: usize| -> *const *const u8 {
            if p < np { unsafe { inv_dev.add(p * nt) as *const *const u8 } } else { std::ptr::null() }
        };
        let (n, hs, im, m) = (ctx.n as i32, hidden_size as i32, intermediate as i32, seq_len as i32);
        let act_ptr = buf.moe_scattered_act_f32.as_ref().ok_or_else(|| anyhow::anyhow!("verify: act scratch"))?.as_mut_ptr();
        let down_ptr = buf.moe_scattered_down_f32.as_ref().ok_or_else(|| anyhow::anyhow!("verify: down scratch"))?.as_mut_ptr();
        let rc = unsafe {
            laiath_kernels::dequant::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m(
                pl(0), pl(1), pl(2), pl(3), pl(4), pl(5), pl(6), pl(7), normed_ptr, act_ptr, im, hs, n, m,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("verify gate+up shadow failed (rc={rc})")); }
        let rc = unsafe {
            match ctx.down_dtype {
                14 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(
                    pl(8), pl(9), pl(10), pl(11), act_ptr as *const f32, down_ptr, hs, im, n, m),
                13 => laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m(
                    pl(8), pl(9), pl(10), pl(11), pl(12), act_ptr as *const f32, down_ptr, hs, im, n, m),
                d => return Err(anyhow::anyhow!("verify: down dtype {d}")),
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("verify down shadow failed (rc={rc})")); }
        let rc = unsafe {
            laiath_kernels::dequant::laiath_moe_scattered_weighted_accum_bf16_m(
                down_ptr as *const f32, buf.moe_g_topk_wgt.as_ptr(), g_dev, hs, n, m,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("verify weighted accum shadow failed (rc={rc})")); }
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let mut g = vec![0u16; rows];
        if raw_memcpy_d2h(g.as_mut_ptr() as *mut u8, g_dev as *const u8, rows * 2) != 0 {
            return Err(anyhow::anyhow!("verify: G readback failed"));
        }
        Ok(g)
    })();
    raw_free_tracked(inv_dev as *mut u8, np * nt * 8);
    raw_free_tracked(g_dev as *mut u8, rows * 2);
    let g = res?;
    // `None` = the shadow of the CPU slots is all zero: count it as a failing call (rel 1).
    let (rel, aog) = super::super::cpu_expert::verify_rel(&a0, &a1, &g).unwrap_or((1.0, 0.0));
    rt.cpu.record_verify(seq_len as u32, rel, aog);
    rt.cpu.verify_done();
    Ok(())
}

// ---------------------------------------------------------------------------
// Phase B: MoE prefill group-GEMM.
//
// For each active routed expert e with m_e tokens hitting it:
//   1. gather   : g_io[m_e, hidden]         <- normed[tok_of_e, :]
//   2. DPAS gate: g_gate[m_e, intermediate] <- g_io x gate_exps_soa[e]
//   3. DPAS up  : g_up  [m_e, intermediate] <- g_io x up_exps_soa[e]
//   4. SwiGLU   : g_up[m_e * intermediate]  <- silu(g_gate) * g_up   (in-place)
//   5. DPAS down: g_io [m_e, hidden]        <- g_up x down_exps_soa[e]
//   6. scatter_add_weighted: moe_accum[tok_of_e, :] += w_e * g_io[:, :]
//
// Router + top-k run per-token to produce indices/weights (cheap f32 matvec).
// Shared expert uses the existing per-token path (small, not the bottleneck).
// ---------------------------------------------------------------------------
#[cfg(feature = "sycl")]
pub(crate) fn moe_forward_prefill_group_gemm_qwen(
    moe: &MoeWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    _gpu: &GpuDevice,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::{elementwise_q4_0 as elementwise, dequant_q4_0 as dequant};

    let hidden_size = weights.hidden_size;
    let n_experts = weights.n_experts;
    let n_used = weights.n_experts_used;
    let intermediate = weights.intermediate_size;
    let shared_intermediate = weights.intermediate_size;

    // SOA strides (per expert).
    let blocks_per_row_h = hidden_size / 32;        // ncols/32 for gate/up (ncols=hidden)
    let blocks_per_row_i = intermediate / 32;       // ncols/32 for down (ncols=intermediate)
    let gate_rows = intermediate;                   // gate: nrows=intermediate, ncols=hidden
    let down_rows = hidden_size;                    // down: nrows=hidden, ncols=intermediate
    let gate_sc_bytes_per_exp = gate_rows * blocks_per_row_h * 2;       // fp16
    let gate_qs_bytes_per_exp = gate_rows * blocks_per_row_h * 16;      // 16 qs bytes/blk
    let down_sc_bytes_per_exp = down_rows * blocks_per_row_i * 2;
    let down_qs_bytes_per_exp = down_rows * blocks_per_row_i * 16;

    let (ge_sc, ge_qs) = moe.gate_exps_soa.as_ref().unwrap();
    let (ue_sc, ue_qs) = moe.up_exps_soa.as_ref().unwrap();
    let (de_sc, de_qs) = moe.down_exps_soa.as_ref().unwrap();

    // ---------------------------------------------------------------------
    // 1. Batched router + top-k for all tokens. ONE launch each (vs seq_len
    //    separate submits). Saves ~40 us x seq_len of launch latency on top
    //    of the per-call D->H sync we already eliminated.
    // ---------------------------------------------------------------------
    let normed_ptr = buf.scratch2.as_ptr();
    // Round-9 Phase 9A: prefer the oneDNN bf16 router GEMM when seq_len is
    // large enough and gate_inp_bf16 is populated.
    let bf16_router_on = moe.gate_inp_bf16.is_some()
        && seq_len as i32 >= super::super::utils::ROUND9_BF16_BT_MIN_M
        && std::env::var("LAIATH_BF16_ROUTER").ok().as_deref() != Some("0");
    let mut router_done = false;
    if bf16_router_on {
        let gi_bf = moe.gate_inp_bf16.as_ref().unwrap();
        // Round-17: prefer true bf16-input (`_bf16_bt`) when scratch2_bf16
        // is populated. See moe_forward Round-17 comment.
        let rc = unsafe {
            router_bf16_onednn(
                buf.scratch2_bf16.as_ref().map(|b| b.as_ptr() as *const u16),
                normed_ptr,
                gi_bf.as_ptr(),
                buf.moe_g_logits.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, n_experts as i32,
            )
        };
        match rc {
            Some(0) => router_done = true,
            Some(rc) => eprintln!("[LAIATH] group-gemm router bf16 oneDNN rc={rc}, falling through to f32 batched"),
            None => {}
        }
    }
    if !router_done {
        let rc = unsafe {
            elementwise::laiath_matvec_f32_batched(
                moe.gate_inp.as_ptr() as *const f32,
                normed_ptr,
                buf.moe_g_logits.as_mut_ptr(),
                seq_len as i32, n_experts as i32, hidden_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MoE prefill batched router matvec failed")); }
    }

    let rc = unsafe {
        elementwise::laiath_top_k_softmax_batched(
            buf.moe_g_logits.as_ptr(),
            buf.moe_g_topk_idx.as_mut_ptr(),
            buf.moe_g_topk_wgt.as_mut_ptr(),
            seq_len as i32, n_experts as i32, n_used as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MoE prefill batched top-k failed")); }
    // Single bulk D->H sync for indices + weights.
    let mut all_indices = vec![0i32; seq_len * n_used];
    let mut all_weights = vec![0.0f32; seq_len * n_used];
    buf.moe_g_topk_idx.copy_to_host(&mut all_indices)?;
    buf.moe_g_topk_wgt.copy_to_host(&mut all_weights)?;

    // ---------------------------------------------------------------------
    // 2. Bucket tokens by expert. Build flat arrays sorted by expert:
    //      flat_tokidx[expert_offset[e] .. expert_offset[e]+m_e]  = token ids
    //      flat_weight[expert_offset[e] .. expert_offset[e]+m_e]  = router weights
    //    then upload BOTH flat arrays ONCE (instead of per-expert upload in the
    //    hot loop). Per-expert kernel calls use pointer offsets.
    // ---------------------------------------------------------------------
    let mut expert_counts = vec![0u32; n_experts];
    for v in &all_indices {
        expert_counts[*v as usize] += 1;
    }
    let mut expert_offset = vec![0u32; n_experts + 1];
    for e in 0..n_experts {
        expert_offset[e + 1] = expert_offset[e] + expert_counts[e];
    }
    let total_hits = expert_offset[n_experts] as usize;
    debug_assert_eq!(total_hits, seq_len * n_used);

    let mut flat_tokidx = vec![0i32; total_hits];
    let mut flat_weight = vec![0.0f32; total_hits];
    // Round-77: when LAIATH_MOE_SCATTER_V2=1, also build the inverse permutation
    // sorted by destination token. inv_perm[t, k] = pos in flat_tokidx where
    // token t's k-th contribution lives; inv_weight[t, k] = its router weight.
    let v2 = moe_scatter_v2_enabled();
    let mut inv_perm = if v2 { vec![0i32; seq_len * n_used] } else { Vec::new() };
    let mut inv_weight = if v2 { vec![0.0f32; seq_len * n_used] } else { Vec::new() };
    let mut write_pos = expert_offset.clone();
    for t in 0..seq_len {
        for k in 0..n_used {
            let e = all_indices[t * n_used + k] as usize;
            let w = all_weights[t * n_used + k];
            let pos = write_pos[e] as usize;
            flat_tokidx[pos] = t as i32;
            flat_weight[pos] = w;
            write_pos[e] += 1;
            if v2 {
                inv_perm[t * n_used + k] = pos as i32;
                inv_weight[t * n_used + k] = w;
            }
        }
    }

    // Upload flat arrays ONCE. Reuse moe_g_topk_idx/wgt (sized [seq_len *
    // n_used] = total_hits) for the per-expert-sorted token idx and router
    // weight. These are the permutation `perm[i] = token_idx` used by the
    // gather and scatter kernels below.
    buf.moe_g_topk_idx.copy_from_host(&flat_tokidx)?;
    buf.moe_g_topk_wgt.copy_from_host(&flat_weight)?;
    let perm_dev   = buf.moe_g_topk_idx.as_ptr();
    let weight_dev = buf.moe_g_topk_wgt.as_ptr();
    // R97e: persistent inv_perm/weight in buf.moe_g_inv_*. Was allocating
    // 2 fresh GPU buffers per MoE call before — wasteful at chunked
    // prefill (40 layers × 32 chunks = 2560 wasted allocs).
    if v2 {
        buf.moe_g_inv_perm.copy_from_host(&inv_perm)?;
        buf.moe_g_inv_weight.copy_from_host(&inv_weight)?;
    }
    // MoE expert-group streaming: partition experts into contiguous groups
    // whose cumulative hits fit the per-group staging-buffer row capacity.
    // Each group gathers/computes/scatters independently; moe_accum is zeroed
    // once and the atomic scatter-add accumulates each group's contribution.
    // Streaming off → ONE group covering all experts (byte-identical).
    let group_rows_cap = moe_stream_group_rows(seq_len, total_hits);
    let mut expert_groups: Vec<(usize, usize, usize)> = Vec::new(); // (e_start, e_end_excl, base_row)
    {
        let mut e = 0usize;
        while e < n_experts {
            let g_start = e;
            let base = expert_offset[e] as usize;
            while e < n_experts {
                let next_end = expert_offset[e + 1] as usize;
                if e > g_start && (next_end - base) > group_rows_cap { break; }
                e += 1;
            }
            expert_groups.push((g_start, e, base));
        }
    }

    // Zero moe_accum ONCE (was step 4 below; hoisted above the group loop).
    let rc = unsafe {
        elementwise::laiath_zero(buf.moe_accum.as_mut_ptr(), (seq_len * hidden_size) as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("MoE prefill zero accum failed")); }

    // ===================== PER-GROUP STREAMING LOOP =====================
    for &(g_e_start, g_e_end, group_base) in &expert_groups {
    let group_hits = (expert_offset[g_e_end] as usize) - group_base;
    if group_hits == 0 { continue; }
    let g_perm_dev   = unsafe { perm_dev.add(group_base) };
    let g_weight_dev = unsafe { weight_dev.add(group_base) };

    // ---------------------------------------------------------------------
    // 3. Build chunks[] on host (this group), splitting any expert-batch with
    //    nt>MAX_M into sub-chunks of <=MAX_M=16. t0 is rebased to group-local.
    // ---------------------------------------------------------------------
    // IMPORTANT: the LGRF kernel
    // (esimd_dpas_moe_ggemm_lgrf.cpp::laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf)
    // uses a 1D dispatch with M_TILE=16 per work-item and NO m_tiles
    // dimension — it processes exactly 16 token rows per chunk. Chunks with
    // nt>16 cause rows 16..nt to be LEFT UNWRITTEN (silent correctness bug
    // that collapses MTP accept to ~0 and degrades TTFT 3× via zeros in accum).
    //
    // Must match M_TILE in esimd_dpas_moe_ggemm_lgrf.cpp. The non-LGRF
    // counterpart kernel was removed as dead code (never called from Rust);
    // this LGRF kernel is the only surviving implementation, and it is
    // 1D-dispatch/M_TILE=16-only — there is no 256-chunk fallback to switch to.
    //
    // Verified via tests_ult/moe_lgrf_ggemm/ult_moe_lgrf.cpp: at MAX_M=256
    // only the first 16 rows of each chunk are correct; at MAX_M=16 all
    // rows are correct.
    const MAX_M_PER_CHUNK: u32 = 16;
    // Option A dispatch threshold: experts with nt > OPTA_ONEDNN_MIN_NT get
    // the per-expert oneDNN arm (bf16 × u4 + K-grouped fp16 scale + shared
    // zp=8, bf16 out). Smaller experts stay on the LGRF GGEMV path. Default
    // 64 per skill `variant-a-dispatch.md`. Override via LAIATH_MOE_OPTA_MIN_NT.
    let opta_min_nt: u32 = std::env::var("LAIATH_MOE_OPTA_MIN_NT")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let mut chunks: Vec<i32> = Vec::with_capacity(group_hits * 3);
    // Track large-nt experts to dispatch via oneDNN after the LGRF launch.
    // Each entry: (expert_id, t0_into_gathered_buffer, nt).
    let mut onednn_experts: Vec<(u32, u32, u32)> = Vec::new();
    for e in g_e_start..g_e_end {
        let nt = expert_counts[e];
        if nt == 0 { continue; }
        let base = expert_offset[e] - group_base as u32;
        if nt > opta_min_nt {
            // Option A: all nt tokens for this expert go to oneDNN in one call.
            onednn_experts.push((e as u32, base, nt));
        } else {
            // LGRF GGEMV path: split nt into ≤16-row chunks.
            let mut remaining = nt;
            let mut cursor = base;
            while remaining > 0 {
                let this = remaining.min(MAX_M_PER_CHUNK);
                chunks.push(e as i32);            // eid
                chunks.push(cursor as i32);       // t0 (into gathered buffer)
                chunks.push(this as i32);         // nt
                cursor += this;
                remaining -= this;
            }
        }
    }
    let num_chunks = (chunks.len() / 3) as i32;
    if num_chunks > 0 {
        buf.moe_g_chunks.copy_from_host(&chunks)?;
    }
    let chunks_dev = buf.moe_g_chunks.as_ptr();

    // ---------------------------------------------------------------------
    // 5. Gather this group's rows -> bf16 at local offset 0:
    //      moe_g_in_bf16[group_hits, hidden] = bf16(normed[perm[group_base+i], :])
    //    The LGRF GGEMV kernel consumes bf16 activation input natively.
    // ---------------------------------------------------------------------
    let rc = unsafe {
        dequant::laiath_gather_rows_f32_to_bf16(
            normed_ptr, g_perm_dev,
            buf.moe_g_in_bf16.as_mut_ptr(),
            group_hits as i32, hidden_size as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MoE prefill gather (bf16) failed")); }

    // ---------------------------------------------------------------------
    // 6. Per-projection GEMM dispatch. Two arms per Option A:
    //      a) LGRF GGEMV chunked (nt ≤ 64 bucket) — one launch per projection
    //         covering all small-nt experts at once.
    //      b) oneDNN per-expert (nt > 64) — separate launch per large-nt expert
    //         (bf16 × u4 + K-grouped fp16 scale + shared zp=8, bf16 out).
    //
    // At 2K prefill with E=256, topk=8, token routing Poisson tail puts a few
    // experts above nt=64; those get the oneDNN arm. Bulk of experts stay on
    // GGEMV.
    // ---------------------------------------------------------------------
    let _ = gate_sc_bytes_per_exp; let _ = gate_qs_bytes_per_exp;
    let _ = down_sc_bytes_per_exp; let _ = down_qs_bytes_per_exp;

    // Helper closure: run LGRF GGEMV for the small-nt bucket (if any) for one
    // projection, then run oneDNN per-expert for each large-nt expert.
    //
    // Args: (expert_scales, expert_qs, input_bf16, output_bf16, nrows, ncols).
    // nrows = projection output width (per expert), ncols = projection K.
    let run_projection_gemm = |sc_base: *const u8, qs_base: *const u8,
                               input_bf16: *const u16, output_bf16: *mut u16,
                               nrows: usize, ncols: usize,
                               label: &str|
      -> Result<(), anyhow::Error> {
        // Small-nt: LGRF GGEMV chunks (covers all nt ≤ opta_min_nt experts).
        if num_chunks > 0 {
            let rc = unsafe {
                dequant::laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf(
                    chunks_dev, num_chunks,
                    sc_base, qs_base,
                    input_bf16, output_bf16,
                    nrows as i32, ncols as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("MoE {label} LGRF GEMM failed (rc={rc})")); }
        }
        // Large-nt: per-expert oneDNN. Per-expert SOA weight slice offsets:
        //   scales: [N, K/32] fp16 per expert → stride_sc_u16 = nrows * (ncols/32)
        //   qs:     [N, K/2]  u8  per expert → stride_qs_u8  = nrows * (ncols/2)
        let stride_sc_u16 = nrows * (ncols / 32);
        let stride_qs_u8  = nrows * (ncols / 2);
        for &(eid, t0, nt) in &onednn_experts {
            let eid = eid as usize;
            let t0  = t0 as usize;
            let nt  = nt as usize;
            let sc_exp = unsafe { sc_base.add(eid * stride_sc_u16 * 2) } as *const u16;
            let qs_exp = unsafe { qs_base.add(eid * stride_qs_u8) };
            let in_exp  = unsafe { input_bf16.add(t0 * ncols) };
            let out_exp = unsafe { output_bf16.add(t0 * nrows) };
            let rc = unsafe {
                laiath_kernels::onednn::laiath_onednn_moe_expert_q4_0_bf16io(
                    sc_exp, qs_exp, in_exp, out_exp,
                    nt as i32, nrows as i32, ncols as i32)
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "MoE {label} oneDNN per-expert failed (rc={rc} eid={eid} nt={nt})"));
            }
        }
        Ok(())
    };

    // gate: in=moe_g_in_bf16 (hidden), out=moe_g_gate_bf16 (intermediate)
    run_projection_gemm(
        ge_sc.as_ptr(), ge_qs.as_ptr(),
        buf.moe_g_in_bf16.as_ptr(), buf.moe_g_gate_bf16.as_mut_ptr(),
        gate_rows, hidden_size, "gate")?;

    // up: in=moe_g_in_bf16 (hidden), out=moe_g_up_bf16 (intermediate)
    run_projection_gemm(
        ue_sc.as_ptr(), ue_qs.as_ptr(),
        buf.moe_g_in_bf16.as_ptr(), buf.moe_g_up_bf16.as_mut_ptr(),
        gate_rows, hidden_size, "up")?;

    // SwiGLU bf16 across ALL total_hits rows in one launch.
    //   dst(bf16) = silu(bf16(gate)) * bf16(up)
    let rc = unsafe {
        elementwise::laiath_swiglu_bf16(
            buf.moe_g_gate_bf16.as_ptr(),
            buf.moe_g_up_bf16.as_ptr(),
            buf.moe_g_up_bf16.as_mut_ptr(),
            (group_hits * intermediate) as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MoE prefill SwiGLU bf16 failed")); }

    // down: in=moe_g_up_bf16 (intermediate), out=moe_g_down_bf16 (hidden).
    // Round-97q: when V2 is on, DOWN output is written at its ABSOLUTE flat
    // row offset (group_base + group-local row), not group-local offset 0 —
    // moe_g_down_bf16 is sized for the full total_hits rows (scratch.rs) so
    // every group's contribution lands in its own disjoint slice. This defers
    // the scatter-add to ONE deterministic grouped call after the loop instead
    // of a per-group atomic scatter (whose accumulation order is
    // GPU-scheduling-dependent -> run-to-run non-determinism). When V2 is
    // off, keep the legacy group-local (offset-0) write matching the
    // per-group atomic scatter below.
    let down_out_ptr = if v2 {
        unsafe { buf.moe_g_down_bf16.as_mut_ptr().add(group_base * hidden_size) }
    } else {
        buf.moe_g_down_bf16.as_mut_ptr()
    };
    run_projection_gemm(
        de_sc.as_ptr(), de_qs.as_ptr(),
        buf.moe_g_up_bf16.as_ptr(), down_out_ptr,
        down_rows, intermediate, "down")?;

    // ---------------------------------------------------------------------
    // 7. Scatter-add: moe_accum[perm[i], :] += weight[i] * bf16->f32(down[i, :])
    //
    // V2 off: per-group ATOMIC scatter (nondeterministic accumulation order
    // across concurrently-scheduled groups/threads) — reads this group's
    // DOWN rows at their group-local offset (0..group_hits), matching the
    // group-local write above.
    //
    // V2 on: no per-group scatter here — deferred to ONE atomicless
    // inverse-perm grouped scatter after the loop (see below), now that every
    // group's DOWN rows live at their own disjoint absolute-offset slice of
    // the full-sized moe_g_down_bf16.
    // ---------------------------------------------------------------------
    if !v2 {
        let rc = unsafe {
            dequant::laiath_scatter_add_rows_weighted_bf16_to_f32(
                buf.moe_g_down_bf16.as_ptr(),
                g_perm_dev, g_weight_dev,
                buf.moe_accum.as_mut_ptr(),
                group_hits as i32, hidden_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MoE prefill scatter-add failed")); }
    }

    } // ===================== END PER-GROUP STREAMING LOOP =====================

    // Round-97q: deferred deterministic scatter-add for the V2 path. Each
    // group's DOWN GEMM wrote its rows into its own absolute-offset slice of
    // moe_g_down_bf16 above (group_base * hidden), so ONE grouped inverse-perm
    // scatter over the FULL total_hits now covers every group's contribution
    // in a single, atomicless, deterministic pass — moe_accum was already
    // zeroed above the loop, so the kernel's `=` write replaces the zero
    // (semantically equivalent to atomic `+= 0 + sum(...)`). Numerically
    // identical to the pre-existing single-group (v2_active) computation:
    // same kernel, same inv_perm/inv_weight, same moe_g_down_bf16 contents —
    // only the GEMM streams across groups now instead of running as one shot.
    if v2 {
        let rc = unsafe {
            dequant::laiath_scatter_add_rows_weighted_bf16_to_f32_grouped(
                buf.moe_g_down_bf16.as_ptr(),
                buf.moe_g_inv_perm.as_ptr(), buf.moe_g_inv_weight.as_ptr(),
                buf.moe_accum.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, n_used as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("MoE prefill scatter-add (grouped) failed")); }
    }

    // ---------------------------------------------------------------------
    // 4. Shared expert — FULL-BATCH dense GEMM.
    //
    // All `seq_len` tokens go through the SAME shared-expert weights, so this
    // is just three [seq_len, K]×[K, N] matmuls per layer. We dispatch through
    // `quant_matvec_batched_soa_kq` with m=seq_len, which for seq_len>64 routes
    // into the oneDNN M>64 prefill arm (dequant/nibble-shuffle into a shared
    // scratch, then bf16×u4 or bf16×bf16 or bf16×s8 depending on dtype).
    //
    // Replaces the previous per-token loop (seq_len×3 kernel launches + one
    // `laiath_scaled_add_ptr` per token). At seq_len=1348 that was 1348×4 =
    // 5392 launches per layer × 40 layers = 215K launches; the batched path
    // is 40 layers × 5 launches = 200 launches total.
    // ---------------------------------------------------------------------
    let m = seq_len as i32;
    let accum_ptr = buf.moe_accum.as_mut_ptr();

    // Round-19A.2: gate_shexp / up_shexp consume `normed_ptr` (= buf.scratch2),
    // which is mirrored in `buf.scratch2_bf16` by Round-17 sync_to_bf16 right
    // after the post-attn norm. Pass that shadow so the M>64 oneDNN dispatch
    // skips the per-call f32→bf16 staging. `down_shexp` consumes
    // `buf.shared_act` (post-SwiGLU) which has NO bf16 shadow yet — leave it
    // on the f32-in path (deferred to a later round if needed).
    let scratch2_bf16_in = buf.scratch2_bf16.as_ref().map(|b| b.as_ptr() as *const u16);

    // gate_shexp: [seq_len, hidden] × [hidden, shared_intermediate] → [seq_len, shared_intermediate]
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq_bf16in(
            moe.shexp_dtype, moe.gate_shexp.as_ptr(),
            &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
            scratch2_bf16_in,
            normed_ptr, buf.shared_gate_out.as_mut_ptr(),
            m, shared_intermediate as i32, hidden_size as i32, _gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("shared expert gate (batched) failed")); }

    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq_bf16in(
            moe.shexp_dtype, moe.up_shexp.as_ptr(),
            &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
            scratch2_bf16_in,
            normed_ptr, buf.shared_up_out.as_mut_ptr(),
            m, shared_intermediate as i32, hidden_size as i32, _gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("shared expert up (batched) failed")); }

    // SwiGLU over the full [seq_len, shared_intermediate] tensor in one launch.
    let rc = unsafe {
        elementwise::laiath_esimd_swiglu(
            buf.shared_gate_out.as_ptr(), buf.shared_up_out.as_ptr(),
            buf.shared_act.as_mut_ptr(),
            (seq_len * shared_intermediate) as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("shared expert SwiGLU failed")); }

    // down: [seq_len, shared_intermediate] × [shared_intermediate, hidden] → [seq_len, hidden]
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq(
            moe.down_shexp_dtype, moe.down_shexp.as_ptr(),
            &moe.down_shexp_soa, &moe.down_shexp_kq_soa,
            buf.shared_act.as_ptr(), buf.shared_down.as_mut_ptr(),
            m, hidden_size as i32, shared_intermediate as i32, _gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("shared expert down (batched) failed")); }

    // Batched sigmoid-gate: gate_inp_shexp [hidden] · normed[seq_len, hidden]
    // → [seq_len], then sigmoid over the full vector.
    let rc = unsafe {
        elementwise::laiath_matvec_f32_batched(
            moe.gate_inp_shexp.as_ptr() as *const f32, normed_ptr,
            buf.shared_gate_scalar.as_mut_ptr(),
            m, 1, hidden_size as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("shared expert gate_inp batched failed")); }
    let rc = unsafe {
        elementwise::laiath_esimd_sigmoid(
            buf.shared_gate_scalar.as_ptr(), buf.shared_gate_scalar.as_mut_ptr(),
            m,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("shared expert sigmoid batched failed")); }

    // One-launch weighted accumulate: moe_accum[t, :] += sigmoid_gate[t] * shared_down[t, :].
    let rc = unsafe {
        elementwise::laiath_scaled_add_ptr_m(
            accum_ptr, buf.shared_down.as_ptr(),
            buf.shared_gate_scalar.as_ptr(),
            m, hidden_size as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("shared expert scaled-add-ptr-m failed")); }

    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// K-quant Option A prefill hybrid.
//
// Per-expert oneDNN dispatch for Q4_K / Q5_K / Q6_K / Q8_0 routed MoE weights.
// Replaces the per-token `laiath_moe_fused_q4km_m` fused kernel for prefill.
//
// Flow per layer:
//   1. Batched router + top-k softmax (identical to Q4_0 group-gemm path).
//   2. CPU-side bucket tokens per expert (permutation arrays).
//   3. ONE gather: f32 normed → bf16 [total_hits, hidden] (moe_g_in_bf16).
//   4. For each active expert `e` with `nt > 0`:
//        4a. oneDNN gate: bf16[nt, hidden] × W_gate[hidden, intermediate]
//                                          → bf16[nt, intermediate] (moe_g_gate_bf16 @ t0)
//        4b. oneDNN up:   same, output → moe_g_up_bf16 @ t0
//        4c. SwiGLU bf16 over [nt, intermediate] → moe_g_up_bf16 @ t0
//        4d. oneDNN down: bf16[nt, intermediate] × W_down[intermediate, hidden]
//                                                → bf16[nt, hidden] (moe_g_down_bf16 @ t0)
//   5. ONE scatter-add with router weights: moe_accum[perm[i], :] += w[i] * down[i, :].
//   6. Shared expert: full-batch dense (same as Q4_0 path — routes through
//      `quant_matvec_batched_soa_kq` with m=seq_len).
//
// Weight layout (per expert): gate/up nrows=intermediate, ncols=hidden.
//                             down     nrows=hidden,       ncols=intermediate.
//
// Per-expert SOA offset math:
//   Q4_K/Q5_K:  d,dmin = nrows * (K/QK_K) * sizeof(fp16) bytes  [K=ncols]
//               scales = nrows * (K/QK_K) * 12 bytes
//               qs     = nrows * (K/QK_K) * 128 bytes
//               qh     = nrows * (K/QK_K) * 32 bytes   (Q5_K only)
//   Q6_K:       ql     = nrows * (K/QK_K) * 128 bytes
//               qh     = nrows * (K/QK_K) * 64 bytes
//               scales = nrows * (K/QK_K) * 16 bytes
//               d      = nrows * (K/QK_K) * sizeof(fp16) bytes
//   Q8_0:       scales = nrows * (K/QK8_0) * sizeof(fp16) bytes
//               values = nrows * K bytes
#[cfg(feature = "sycl")]
pub(crate) fn moe_forward_prefill_kquant_hybrid(
    moe: &MoeWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    _gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::{elementwise_q4_0 as elementwise, dequant_q4_0 as dequant};

    let hidden_size = weights.hidden_size;
    let n_experts = weights.n_experts;
    let n_used = weights.n_experts_used;
    let intermediate = weights.intermediate_size;
    let shared_intermediate = weights.intermediate_size;

    // Block-element constants matching the SOA layouts (docs at function head).
    const QK_K: usize = 256;
    const QK8_0: usize = 32;
    const FP16_SZ: usize = 2;

    let gate_rows = intermediate;
    let down_rows = hidden_size;

    // `LAIATH_MOE_PREFILL_PROF=1` (diagnostic, serializes the device): per-stage synced wall
    // times of this function, one `[moe-prof]` line per call.
    let mprof = moe_prefill_prof_enabled();
    let mut mp = [0u128; 7];
    if mprof { _gpu.sync(); }
    let mut mp_t = std::time::Instant::now();
    macro_rules! mpmark {
        ($i:expr) => {
            if mprof {
                _gpu.sync();
                let now = std::time::Instant::now();
                mp[$i] += (now - mp_t).as_micros();
                mp_t = now;
            }
        };
    }

    // --- 1. Batched router + top-k -----------------------------------
    let normed_ptr = buf.scratch2.as_ptr();
    // Round-9 Phase 9A: prefer the oneDNN bf16 router GEMM when seq_len is
    // large enough and gate_inp_bf16 is populated. Halves DRAM traffic on
    // the router (was 28.6% of Round-3 prefill device time). Disabled at
    // runtime via LAIATH_BF16_ROUTER=0.
    let bf16_router_on = moe.gate_inp_bf16.is_some()
        && seq_len as i32 >= super::super::utils::ROUND9_BF16_BT_MIN_M
        && std::env::var("LAIATH_BF16_ROUTER").ok().as_deref() != Some("0");
    let mut router_done = false;
    if bf16_router_on {
        let gi_bf = moe.gate_inp_bf16.as_ref().unwrap();
        // Round-17: prefer true bf16-input (`_bf16_bt`) when scratch2_bf16
        // is populated. See moe_forward Round-17 comment.
        let rc = unsafe {
            router_bf16_onednn(
                buf.scratch2_bf16.as_ref().map(|b| b.as_ptr() as *const u16),
                normed_ptr,
                gi_bf.as_ptr(),
                buf.moe_g_logits.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, n_experts as i32,
            )
        };
        match rc {
            Some(0) => router_done = true,
            Some(rc) => eprintln!("[LAIATH] kq-hybrid router bf16 oneDNN rc={rc}, falling through to f32 batched"),
            None => {}
        }
    }
    if !router_done {
        let rc = unsafe {
            elementwise::laiath_matvec_f32_batched(
                moe.gate_inp.as_ptr() as *const f32, normed_ptr,
                buf.moe_g_logits.as_mut_ptr(),
                seq_len as i32, n_experts as i32, hidden_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid router matvec failed")); }
    }
    let rc = unsafe {
        elementwise::laiath_top_k_softmax_batched(
            buf.moe_g_logits.as_ptr(),
            buf.moe_g_topk_idx.as_mut_ptr(),
            buf.moe_g_topk_wgt.as_mut_ptr(),
            seq_len as i32, n_experts as i32, n_used as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid top-k failed")); }

    // --- 2. CPU bucketing --------------------------------------------
    let mut all_indices = vec![0i32; seq_len * n_used];
    let mut all_weights = vec![0.0f32; seq_len * n_used];
    buf.moe_g_topk_idx.copy_to_host(&mut all_indices)?;
    buf.moe_g_topk_wgt.copy_to_host(&mut all_weights)?;
    mpmark!(0);
    let mut expert_counts = vec![0u32; n_experts];
    for v in &all_indices { expert_counts[*v as usize] += 1; }

    // MoE SSD-offload Task #6 heatmap: tally this chunk's per-expert
    // selection frequency so `generate.rs` can warm-seed decode's
    // `HostSoaPool` with the hottest experts once prefill finishes, instead
    // of starting it cold. Zero-cost when SSD-offload is off (heat stays
    // unallocated). `expert_counts` already IS that histogram for this
    // (layer, chunk) — no extra pass over `all_indices` needed.
    if crate::model::expert_ssd_store::moe_ssd_enabled() {
        weights.with_prefill_expert_heat(|heat| {
            let base = layer_idx * n_experts;
            for e in 0..n_experts {
                heat[base + e].fetch_add(expert_counts[e] as u64, std::sync::atomic::Ordering::Relaxed);
            }
        });
    }

    let mut expert_offset = vec![0u32; n_experts + 1];
    for e in 0..n_experts {
        expert_offset[e + 1] = expert_offset[e] + expert_counts[e];
    }
    let total_hits = expert_offset[n_experts] as usize;
    debug_assert_eq!(total_hits, seq_len * n_used);

    let mut flat_tokidx = vec![0i32; total_hits];
    let mut flat_weight = vec![0.0f32; total_hits];
    // Round-77 V2: optional inverse permutation, mirrors group-gemm path above.
    let v2 = moe_scatter_v2_enabled();
    let mut inv_perm = if v2 { vec![0i32; seq_len * n_used] } else { Vec::new() };
    let mut inv_weight = if v2 { vec![0.0f32; seq_len * n_used] } else { Vec::new() };
    let mut write_pos = expert_offset.clone();
    for t in 0..seq_len {
        for k in 0..n_used {
            let e = all_indices[t * n_used + k] as usize;
            let w = all_weights[t * n_used + k];
            let pos = write_pos[e] as usize;
            flat_tokidx[pos] = t as i32;
            flat_weight[pos] = w;
            write_pos[e] += 1;
            if v2 {
                inv_perm[t * n_used + k] = pos as i32;
                inv_weight[t * n_used + k] = w;
            }
        }
    }
    buf.moe_g_topk_idx.copy_from_host(&flat_tokidx)?;
    buf.moe_g_topk_wgt.copy_from_host(&flat_weight)?;
    let perm_dev   = buf.moe_g_topk_idx.as_ptr();
    let weight_dev = buf.moe_g_topk_wgt.as_ptr();
    // R97e: persistent inv_perm/weight in buf.moe_g_inv_*.
    if v2 {
        buf.moe_g_inv_perm.copy_from_host(&inv_perm)?;
        buf.moe_g_inv_weight.copy_from_host(&inv_weight)?;
    }
    // MoE expert-group streaming: partition experts into contiguous groups
    // whose cumulative token-hit count fits the per-group staging-buffer row
    // capacity (`group_rows_cap`). Each group is processed independently:
    // gather its rows → gate/up/down → swiglu → scatter-add. moe_accum is
    // zeroed ONCE below; the non-V2 atomic scatter-add accumulates each
    // group's contribution. When streaming is off the cap == total_hits, so
    // there is exactly ONE group covering all experts (byte-identical path).
    let group_rows_cap = moe_stream_group_rows(seq_len, total_hits);
    let mut expert_groups: Vec<(usize, usize, usize)> = Vec::new(); // (e_start, e_end_excl, base_row)
    {
        let mut e = 0usize;
        while e < n_experts {
            let g_start = e;
            let base = expert_offset[e] as usize;
            // Greedily add experts while the group stays within capacity.
            // A single expert may exceed the average target; capacity is
            // >= seq_len >= any single expert count, so it always fits alone.
            while e < n_experts {
                let next_end = expert_offset[e + 1] as usize;
                if e > g_start && (next_end - base) > group_rows_cap { break; }
                e += 1;
            }
            expert_groups.push((g_start, e, base));
        }
    }

    // --- 3. Zero accum (once) -----------------------------------------
    let rc = unsafe {
        elementwise::laiath_zero(buf.moe_accum.as_mut_ptr(), (seq_len * hidden_size) as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid zero accum failed")); }
    mpmark!(1);
    let mut mp_onednn = 0usize;

    // ===================== PER-GROUP STREAMING LOOP =====================
    for &(g_e_start, g_e_end, group_base) in &expert_groups {
    let group_hits = (expert_offset[g_e_end] as usize) - group_base;
    if group_hits == 0 { continue; }
    // Group-local device pointers into perm/weight (sorted-by-expert).
    let g_perm_dev   = unsafe { perm_dev.add(group_base) };
    let g_weight_dev = unsafe { weight_dev.add(group_base) };
    // Round-97q: V2 DOWN output lands at its ABSOLUTE flat row offset
    // (group_base + group-local row) in the full-sized moe_g_down_bf16, so
    // the deferred grouped scatter (after the loop) can read every group's
    // contribution from one deterministic, disjoint layout. V2 off keeps the
    // legacy group-local (offset-0) write for the per-group atomic scatter.
    let down_base: *mut u16 = if v2 {
        unsafe { buf.moe_g_down_bf16.as_mut_ptr().add(group_base * hidden_size) }
    } else {
        buf.moe_g_down_bf16.as_mut_ptr()
    };

    // --- 3. Gather this group's rows into local offset 0 ---------------
    let rc = unsafe {
        dequant::laiath_gather_rows_f32_to_bf16(
            normed_ptr, g_perm_dev,
            buf.moe_g_in_bf16.as_mut_ptr(),
            group_hits as i32, hidden_size as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid gather failed")); }
    mpmark!(2);

    // Helper: per-expert gate/up/down oneDNN call dispatched on routed dtype
    // (Q4_K=12, Q5_K=13). Returns a per-expert-call rc.
    //
    // Why this takes 4-tuples of raw *const u8: the MoeWeights struct has
    // distinct SOA typed fields per dtype (Q4kSoaExperts, Q5kSoaExperts, etc.).
    // We pre-offset to the per-expert slice at call site for maximum clarity.
    // Per-expert multi-M ESIMD kernels cap at m ≤ 15 (see
    // esimd_dequant_matvec.cpp). Loop in chunks of 15 when nt > 15.
    const GGEMV_M_MAX: i32 = 15;
    // Hybrid threshold: per skill Variant A — nt ≤ threshold per expert uses
    // GGEMV, nt > threshold uses per-expert oneDNN. Override via env var.
    //
    // R90 (post-R86 oneDNN 3.13): default lowered from 64 → 32 because
    // 3.13's per-expert matmul kernels at nt=32-64 are now competitive with
    // GGEMV (they weren't in 3.9.1). Sweep on WL-04 16K iter-2 wall:
    //   nt=32: 10.90s ✅ best, nt=64: 11.07s, nt=128: 11.67s.
    //
    // R97i: chunked-prefill seq_len ≤ 1024 sweep on WL-04:
    //   nt=12: 38.17s, nt=16: 33.34s ✅, nt=32: 36.50s, nt=48: 42.19s.
    //   At small chunks each expert sees few tokens; nt=16 better balances
    //   GGEMV (small launches) vs oneDNN (larger launches with fixed cost).
    //
    // R97o-p: with DPAS GGEMV (LAIATH_DPAS_GGEMV=1) for both Q4_K (gate/up)
    // AND Q5_K (down), the GGEMV path is much faster, so the crossover
    // moves up further. Sweep at chunked kq with full Q4K+Q5K DPAS:
    //   nt=16: 26.14s, nt=32: 22.25s, nt=48: 21.01s, nt=64: 20.59s ✅, nt=96: 21.49s.
    let dpas_ggemv_default_kq = std::env::var("LAIATH_DPAS_GGEMV").ok().as_deref() == Some("1");
    let kquant_opta_min_nt: i32 = std::env::var("LAIATH_KQUANT_MOE_OPTA_MIN_NT")
        .ok().and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            if seq_len <= 1024 {
                if dpas_ggemv_default_kq { 64 } else { 16 }
            } else { 32 }
        });

    let call_gate_up = |dtype: u32, eid: usize, nt: i32, input: *const u16, output: *mut u16,
                        nrows: usize, ncols: usize, is_gate: bool|
        -> Result<(), anyhow::Error> {
        let bpr = ncols / QK_K;
        // Q4_K / Q5_K SOA stride per expert (bytes).
        let stride_d_u8  = nrows * bpr * FP16_SZ;
        let stride_sc_u8 = nrows * bpr * 12;
        let stride_qs_u8 = nrows * bpr * 128;
        let stride_qh_q5 = nrows * bpr * 32;
        match dtype {
            12 => {
                // Q4_K
                let soa = if is_gate {
                    moe.gate_exps_q4k_soa.as_ref().ok_or_else(|| anyhow::anyhow!("no Q4K gate SOA"))?
                } else {
                    moe.up_exps_q4k_soa.as_ref().ok_or_else(|| anyhow::anyhow!("no Q4K up SOA"))?
                };
                let d  = unsafe { soa.d.as_ptr().add(eid * stride_d_u8) } as *const u8;
                let dm = unsafe { soa.dmin.as_ptr().add(eid * stride_d_u8) } as *const u8;
                let sc = unsafe { soa.scales.as_ptr().add(eid * stride_sc_u8) };
                let qs = unsafe { soa.qs.as_ptr().add(eid * stride_qs_u8) };
                if nt > kquant_opta_min_nt {
                    // oneDNN arm (outlier).
                    let rc = unsafe {
                        laiath_kernels::onednn::laiath_onednn_moe_expert_q4_k_bf16io(
                            d as *const u16, dm as *const u16, sc, qs,
                            input, output, nt, nrows as i32, ncols as i32)
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("moe_expert_q4_k oneDNN rc={rc}")); }
                } else {
                    // GGEMV arm (multi-M ESIMD, chunks of 15 rows).
                    let mut off = 0i32;
                    while off < nt {
                        let chunk = (nt - off).min(GGEMV_M_MAX);
                        let in_chunk = unsafe { input.add((off as usize) * ncols) };
                        let out_chunk = unsafe { output.add((off as usize) * nrows) };
                        let rc = unsafe {
                            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(
                                d, dm, sc, qs,
                                in_chunk, out_chunk,
                                nrows as i32, ncols as i32, chunk)
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("q4_k_soa_bf16io_m rc={rc} chunk={chunk}")); }
                        off += chunk;
                    }
                }
            }
            13 => {
                // Q5_K
                let soa = if is_gate {
                    moe.gate_exps_q5k_soa.as_ref().ok_or_else(|| anyhow::anyhow!("no Q5K gate SOA"))?
                } else {
                    moe.up_exps_q5k_soa.as_ref().ok_or_else(|| anyhow::anyhow!("no Q5K up SOA"))?
                };
                let d  = unsafe { soa.d.as_ptr().add(eid * stride_d_u8) } as *const u8;
                let dm = unsafe { soa.dmin.as_ptr().add(eid * stride_d_u8) } as *const u8;
                let sc = unsafe { soa.scales.as_ptr().add(eid * stride_sc_u8) };
                let qh = unsafe { soa.qh.as_ptr().add(eid * stride_qh_q5) };
                let qs = unsafe { soa.qs.as_ptr().add(eid * stride_qs_u8) };
                if nt > kquant_opta_min_nt {
                    let rc = unsafe {
                        laiath_kernels::onednn::laiath_onednn_moe_expert_q5_k_bf16io(
                            d as *const u16, dm as *const u16, sc, qh, qs,
                            input, output, nt, nrows as i32, ncols as i32)
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("moe_expert_q5_k oneDNN rc={rc}")); }
                } else {
                    let mut off = 0i32;
                    while off < nt {
                        let chunk = (nt - off).min(GGEMV_M_MAX);
                        let in_chunk = unsafe { input.add((off as usize) * ncols) };
                        let out_chunk = unsafe { output.add((off as usize) * nrows) };
                        let rc = unsafe {
                            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(
                                d, dm, sc, qh, qs,
                                in_chunk, out_chunk,
                                nrows as i32, ncols as i32, chunk)
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("q5_k_soa_bf16io_m rc={rc} chunk={chunk}")); }
                        off += chunk;
                    }
                }
            }
            other => return Err(anyhow::anyhow!("kq-hybrid gate/up dtype {other} not supported")),
        }
        Ok(())
    };

    let call_down = |eid: usize, nt: i32, input: *const u16, output: *mut u16,
                     nrows: usize, ncols: usize|
        -> Result<(), anyhow::Error> {
        let bpr_k = ncols / QK_K;
        let bpr_8 = ncols / QK8_0;
        // Try Q4_K, then Q5_K, then Q6_K, then Q8_0 SOA — whichever is populated
        // wins. Matches the fall-back order in the existing fused kernel's
        // down-expert dispatch (laiath_moe_fused_q4km_m).
        if let Some(soa) = moe.down_exps_q4k_soa.as_ref() {
            let stride_d  = nrows * bpr_k * FP16_SZ;
            let stride_sc = nrows * bpr_k * 12;
            let stride_qs = nrows * bpr_k * 128;
            let d  = unsafe { soa.d.as_ptr().add(eid * stride_d) } as *const u8;
            let dm = unsafe { soa.dmin.as_ptr().add(eid * stride_d) } as *const u8;
            let sc = unsafe { soa.scales.as_ptr().add(eid * stride_sc) };
            let qs = unsafe { soa.qs.as_ptr().add(eid * stride_qs) };
            if nt > kquant_opta_min_nt {
                let rc = unsafe {
                    laiath_kernels::onednn::laiath_onednn_moe_expert_q4_k_bf16io(
                        d as *const u16, dm as *const u16, sc, qs,
                        input, output, nt, nrows as i32, ncols as i32) };
                if rc != 0 { return Err(anyhow::anyhow!("moe_expert_q4_k (down) oneDNN rc={rc}")); }
            } else {
                let mut off = 0i32;
                while off < nt {
                    let chunk = (nt - off).min(GGEMV_M_MAX);
                    let in_c  = unsafe { input.add((off as usize) * ncols) };
                    let out_c = unsafe { output.add((off as usize) * nrows) };
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(
                            d, dm, sc, qs, in_c, out_c, nrows as i32, ncols as i32, chunk) };
                    if rc != 0 { return Err(anyhow::anyhow!("q4_k_soa_bf16io_m (down) rc={rc}")); }
                    off += chunk;
                }
            }
            return Ok(());
        }
        if let Some(soa) = moe.down_exps_q5k_soa.as_ref() {
            let stride_d  = nrows * bpr_k * FP16_SZ;
            let stride_sc = nrows * bpr_k * 12;
            let stride_qh = nrows * bpr_k * 32;
            let stride_qs = nrows * bpr_k * 128;
            let d  = unsafe { soa.d.as_ptr().add(eid * stride_d) } as *const u8;
            let dm = unsafe { soa.dmin.as_ptr().add(eid * stride_d) } as *const u8;
            let sc = unsafe { soa.scales.as_ptr().add(eid * stride_sc) };
            let qh = unsafe { soa.qh.as_ptr().add(eid * stride_qh) };
            let qs = unsafe { soa.qs.as_ptr().add(eid * stride_qs) };
            if nt > kquant_opta_min_nt {
                let rc = unsafe {
                    laiath_kernels::onednn::laiath_onednn_moe_expert_q5_k_bf16io(
                        d as *const u16, dm as *const u16, sc, qh, qs,
                        input, output, nt, nrows as i32, ncols as i32) };
                if rc != 0 { return Err(anyhow::anyhow!("moe_expert_q5_k (down) oneDNN rc={rc}")); }
            } else {
                let mut off = 0i32;
                while off < nt {
                    let chunk = (nt - off).min(GGEMV_M_MAX);
                    let in_c  = unsafe { input.add((off as usize) * ncols) };
                    let out_c = unsafe { output.add((off as usize) * nrows) };
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(
                            d, dm, sc, qh, qs, in_c, out_c, nrows as i32, ncols as i32, chunk) };
                    if rc != 0 { return Err(anyhow::anyhow!("q5_k_soa_bf16io_m (down) rc={rc}")); }
                    off += chunk;
                }
            }
            return Ok(());
        }
        if let Some(soa) = moe.down_exps_q6k_soa.as_ref() {
            let stride_ql = nrows * bpr_k * 128;
            let stride_qh = nrows * bpr_k * 64;
            let stride_sc = nrows * bpr_k * 16;
            let stride_d  = nrows * bpr_k * FP16_SZ;
            let ql = unsafe { soa.ql.as_ptr().add(eid * stride_ql) };
            let qh = unsafe { soa.qh.as_ptr().add(eid * stride_qh) };
            let sc_u8 = unsafe { soa.scales.as_ptr().add(eid * stride_sc) };
            let d_u8  = unsafe { soa.d.as_ptr().add(eid * stride_d) };
            if nt > kquant_opta_min_nt {
                let rc = unsafe {
                    laiath_kernels::onednn::laiath_onednn_moe_expert_q6_k_bf16io(
                        ql, qh, sc_u8 as *const i8, d_u8 as *const u16,
                        input, output, nt, nrows as i32, ncols as i32) };
                if rc != 0 { return Err(anyhow::anyhow!("moe_expert_q6_k (down) oneDNN rc={rc}")); }
            } else {
                let mut off = 0i32;
                while off < nt {
                    let chunk = (nt - off).min(GGEMV_M_MAX);
                    let in_c  = unsafe { input.add((off as usize) * ncols) };
                    let out_c = unsafe { output.add((off as usize) * nrows) };
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(
                            ql, qh, sc_u8, d_u8, in_c, out_c, nrows as i32, ncols as i32, chunk) };
                    if rc != 0 { return Err(anyhow::anyhow!("q6_k_soa_bf16io_m (down) rc={rc}")); }
                    off += chunk;
                }
            }
            return Ok(());
        }
        if let Some(soa) = moe.down_exps_q8_0_soa.as_ref() {
            let stride_sc = nrows * bpr_8 * FP16_SZ;
            let stride_v  = nrows * ncols;
            let sc_u8 = unsafe { soa.scales.as_ptr().add(eid * stride_sc) };
            let v_u8  = unsafe { soa.values.as_ptr().add(eid * stride_v) };
            if nt > kquant_opta_min_nt {
                let rc = unsafe {
                    laiath_kernels::onednn::laiath_onednn_moe_expert_q8_0_bf16io(
                        sc_u8 as *const u16, v_u8 as *const i8,
                        input, output, nt, nrows as i32, ncols as i32) };
                if rc != 0 { return Err(anyhow::anyhow!("moe_expert_q8_0 (down) oneDNN rc={rc}")); }
            } else {
                let mut off = 0i32;
                while off < nt {
                    let chunk = (nt - off).min(GGEMV_M_MAX);
                    let in_c  = unsafe { input.add((off as usize) * ncols) };
                    let out_c = unsafe { output.add((off as usize) * nrows) };
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(
                            sc_u8, v_u8, in_c, out_c, nrows as i32, ncols as i32, chunk) };
                    if rc != 0 { return Err(anyhow::anyhow!("q8_0_soa_bf16io_m (down) rc={rc}")); }
                    off += chunk;
                }
            }
            return Ok(());
        }
        Err(anyhow::anyhow!("kq-hybrid down: no SOA variant populated"))
    };

    // --- 4. Chunked gate/up/down dispatch ---------------------------
    //
    // For Q4_K gate/up/down (the common Q4_K_M case) AND nt ≤ 64 experts,
    // collect ALL per-expert chunks (split to ≤15 rows) into a single
    // int32 array on device and launch the chunked GGEMV kernel ONCE per
    // projection. For nt > 64 experts, keep the per-expert oneDNN arm
    // (the Option A hybrid).
    //
    // Motivation: unitrace showed 12K+ per-expert launches per forward
    // dominating K-quant MoE time. Collapsing to ~1 launch per projection
    // removes ~90% of launch overhead while preserving the 95%+ BW inner
    // kernel. Other K-quant dtypes (Q5_K/Q6_K/Q8_0) still take the
    // per-expert multi-M path until chunked FFIs land for them too.
    // Chunked gate/up GGEMV is supported for Q4_K (dtype=12) and Q5_K
    // (dtype=13); both share the same dispatch shape (per-expert ESIMD
    // multi-M) so the chunked kernel family can replace both.
    let chunked_gate_dtype = moe.gate_exp_dtype;
    let chunked_up_dtype   = moe.up_exp_dtype;
    let chunked_gateup_ok = (chunked_gate_dtype == 12 || chunked_gate_dtype == 13)
        && (chunked_up_dtype == 12 || chunked_up_dtype == 13)
        && chunked_gate_dtype == chunked_up_dtype   // gate/up share chunks list
        && std::env::var("LAIATH_KQUANT_MOE_CHUNKED").ok().as_deref() != Some("0");
    let chunked_q4k_ok = chunked_gateup_ok;   // kept as legacy alias
    // Chunked down GGEMV requires (a) down dtype is Q4_K (12) or Q5_K (13)
    // and (b) the down SOA arena populated. Down has its own SOA arena and
    // its own dispatch arm below; no need to match gate/up dtype.
    // Falls back to per-expert call_down (with its Q4/Q5/Q6/Q8 fallback
    // chain) when not satisfied.
    let chunked_down_ok = chunked_gateup_ok
        && (moe.down_exp_dtype == 12 || moe.down_exp_dtype == 13)
        && match moe.down_exp_dtype {
            12 => moe.down_exps_q4k_soa.is_some(),
            13 => moe.down_exps_q5k_soa.is_some(),
            _ => false,
        };

    // R97o: DPAS GGEMV path (LGRF, doubleGRF) when LAIATH_DPAS_GGEMV=1.
    // M_TILE=16 hardcoded in the kernel, so chunks are split at 16. When OFF,
    // R97m's 32-tier scalar GGEMV is used.
    let dpas_ggemv_on = std::env::var("LAIATH_DPAS_GGEMV").ok().as_deref() == Some("1");
    // Build GGEMV chunk list (shared across gate/up) and oneDNN outlier list.
    // R97m: chunked-prefill sweep showed kq=16 best at M_MAX=15 because
    // experts with nt=16..32 split into 2-3 chunks (poor weight-reuse). Now
    // that the kernel has an M_MAX=32 tier, allow per-chunk nt up to 32 in
    // chunked prefill — fewer chunks total → more BW amortization per launch.
    let ggemv_chunk_cap: i32 = if dpas_ggemv_on {
        16  // DPAS kernel M_TILE
    } else if seq_len <= 1024 {
        32
    } else {
        GGEMV_M_MAX
    };
    let mut ggemv_chunks: Vec<i32> = Vec::with_capacity((n_experts * 6) as usize);
    let mut onednn_experts: Vec<(u32, u32, u32)> = Vec::new();
    let mut max_ggemv_nt: i32 = 0;
    // Iterate only this group's experts; t0 is rebased to the group-local
    // buffer (gather wrote this group's rows at offset 0).
    for e in g_e_start..g_e_end {
        let nt = expert_counts[e] as i32;
        if nt <= 0 { continue; }
        let t0 = (expert_offset[e] as usize - group_base) as i32;
        if nt > kquant_opta_min_nt {
            onednn_experts.push((e as u32, t0 as u32, nt as u32));
        } else {
            // Split nt into chunks of ≤ ggemv_chunk_cap.
            let mut off = 0i32;
            while off < nt {
                let this = (nt - off).min(ggemv_chunk_cap);
                ggemv_chunks.push(e as i32);
                ggemv_chunks.push(t0 + off);
                ggemv_chunks.push(this);
                if this > max_ggemv_nt { max_ggemv_nt = this; }
                off += this;
            }
        }
    }

    if chunked_q4k_ok && !ggemv_chunks.is_empty() {
        // Upload chunks to device. Reuse moe_g_chunks (already sized for
        // n_experts * 3 in the group-GEMM path — ensure sized for this too).
        if buf.moe_g_chunks.len() < ggemv_chunks.len() {
            return Err(anyhow::anyhow!(
                "moe_g_chunks too small: need {} got {}",
                ggemv_chunks.len(), buf.moe_g_chunks.len()));
        }
        buf.moe_g_chunks.copy_from_host(&ggemv_chunks)?;
        let chunks_dev = buf.moe_g_chunks.as_ptr();
        let num_chunks_ggemv = (ggemv_chunks.len() / 3) as i32;

        // Launch chunked gate/up by dtype. The SOA has an extra qh for Q5_K.
        if chunked_gate_dtype == 12 {
            let ge_soa = moe.gate_exps_q4k_soa.as_ref()
                .ok_or_else(|| anyhow::anyhow!("chunked Q4K: no gate SOA"))?;
            let ue_soa = moe.up_exps_q4k_soa.as_ref()
                .ok_or_else(|| anyhow::anyhow!("chunked Q4K: no up SOA"))?;
            // R97o: DPAS GGEMV variant (LGRF doubleGRF) when on.
            if dpas_ggemv_on {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        ge_soa.d.as_ptr(), ge_soa.dmin.as_ptr(),
                        ge_soa.scales.as_ptr(), ge_soa.qs.as_ptr(),
                        buf.moe_g_in_bf16.as_ptr(),
                        buf.moe_g_gate_bf16.as_mut_ptr(),
                        gate_rows as i32, hidden_size as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("DPAS Q4K gate rc={rc}")); }
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        ue_soa.d.as_ptr(), ue_soa.dmin.as_ptr(),
                        ue_soa.scales.as_ptr(), ue_soa.qs.as_ptr(),
                        buf.moe_g_in_bf16.as_ptr(),
                        buf.moe_g_up_bf16.as_mut_ptr(),
                        gate_rows as i32, hidden_size as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("DPAS Q4K up rc={rc}")); }
            } else {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        ge_soa.d.as_ptr(), ge_soa.dmin.as_ptr(),
                        ge_soa.scales.as_ptr(), ge_soa.qs.as_ptr(),
                        buf.moe_g_in_bf16.as_ptr(),
                        buf.moe_g_gate_bf16.as_mut_ptr(),
                        gate_rows as i32, hidden_size as i32, max_ggemv_nt)
                };
                if rc != 0 { return Err(anyhow::anyhow!("chunked Q4K gate rc={rc}")); }
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        ue_soa.d.as_ptr(), ue_soa.dmin.as_ptr(),
                        ue_soa.scales.as_ptr(), ue_soa.qs.as_ptr(),
                        buf.moe_g_in_bf16.as_ptr(),
                        buf.moe_g_up_bf16.as_mut_ptr(),
                        gate_rows as i32, hidden_size as i32, max_ggemv_nt)
                };
                if rc != 0 { return Err(anyhow::anyhow!("chunked Q4K up rc={rc}")); }
            }
        } else {
            // Q5_K (dtype=13)
            let ge_soa = moe.gate_exps_q5k_soa.as_ref()
                .ok_or_else(|| anyhow::anyhow!("chunked Q5K: no gate SOA"))?;
            let ue_soa = moe.up_exps_q5k_soa.as_ref()
                .ok_or_else(|| anyhow::anyhow!("chunked Q5K: no up SOA"))?;
            // R97p: DPAS Q5_K variant when on.
            if dpas_ggemv_on {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        ge_soa.d.as_ptr(), ge_soa.dmin.as_ptr(),
                        ge_soa.scales.as_ptr(), ge_soa.qh.as_ptr(), ge_soa.qs.as_ptr(),
                        buf.moe_g_in_bf16.as_ptr(),
                        buf.moe_g_gate_bf16.as_mut_ptr(),
                        gate_rows as i32, hidden_size as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("DPAS Q5K gate rc={rc}")); }
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        ue_soa.d.as_ptr(), ue_soa.dmin.as_ptr(),
                        ue_soa.scales.as_ptr(), ue_soa.qh.as_ptr(), ue_soa.qs.as_ptr(),
                        buf.moe_g_in_bf16.as_ptr(),
                        buf.moe_g_up_bf16.as_mut_ptr(),
                        gate_rows as i32, hidden_size as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("DPAS Q5K up rc={rc}")); }
            } else {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        ge_soa.d.as_ptr(), ge_soa.dmin.as_ptr(),
                        ge_soa.scales.as_ptr(), ge_soa.qh.as_ptr(), ge_soa.qs.as_ptr(),
                        buf.moe_g_in_bf16.as_ptr(),
                        buf.moe_g_gate_bf16.as_mut_ptr(),
                        gate_rows as i32, hidden_size as i32, max_ggemv_nt)
                };
                if rc != 0 { return Err(anyhow::anyhow!("chunked Q5K gate rc={rc}")); }
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        ue_soa.d.as_ptr(), ue_soa.dmin.as_ptr(),
                        ue_soa.scales.as_ptr(), ue_soa.qh.as_ptr(), ue_soa.qs.as_ptr(),
                        buf.moe_g_in_bf16.as_ptr(),
                        buf.moe_g_up_bf16.as_mut_ptr(),
                        gate_rows as i32, hidden_size as i32, max_ggemv_nt)
                };
                if rc != 0 { return Err(anyhow::anyhow!("chunked Q5K up rc={rc}")); }
            }
        }
    }

    // Outlier per-expert oneDNN arm for nt > kquant_opta_min_nt.
    // Also: ALL experts fall through here when chunked_q4k_ok is false
    // (e.g. Q5_K_M model).
    let process_experts: Vec<(usize, i32, usize)> = if chunked_q4k_ok {
        onednn_experts.iter().map(|&(e, t0, nt)| (e as usize, nt as i32, t0 as usize)).collect()
    } else {
        (g_e_start..g_e_end).filter_map(|e| {
            let nt = expert_counts[e] as i32;
            if nt > 0 { Some((e, nt, expert_offset[e] as usize - group_base)) } else { None }
        }).collect()
    };

    // R97n: batched-dequant pre-pass for the oneDNN gate/up arm. Replaces
    // N separate dequant_q[4|5]k_to_bf16 launches (one per active expert,
    // run inline in laiath_onednn_moe_expert_q[4|5]_k_bf16io) with ONE
    // launch that pre-dequants ALL active experts' weights into a
    // contiguous bf16 scratch. Per unitrace at chunked-prefill (16K
    // chunk=512): dequant_q4k_to_bf16 had 169k launches → expected to
    // collapse to ~80 launches (40 layers × 32 chunks × 2 [gate+up]).
    // R97n: default OFF — measured at chunk=512 chunked prefill, the host
    // pointer-array setup + grouped-dequant launch overhead exceeds the
    // savings from amortizing 169k → 80 dequant launches. Inline dequant
    // (existing path) keeps weight-readback temporally local to its
    // matmul. Set LAIATH_MOE_BATCHED_DEQUANT=1 to enable for sweep/A-B.
    let batched_dequant_on = chunked_q4k_ok
        && std::env::var("LAIATH_MOE_BATCHED_DEQUANT").ok().as_deref() == Some("1")
        && !process_experts.is_empty();
    let n_active = process_experts.len();
    let predequanted_ok = batched_dequant_on
        && (moe.gate_exp_dtype == 12 || moe.gate_exp_dtype == 13)
        && moe.gate_exp_dtype == moe.up_exp_dtype
        && n_active <= buf.moe_g_dq_d_ptrs.len();
    // Per-expert bf16 weight stride (gate/up use [intermediate, hidden]).
    let bf16_per_expert_gu = intermediate * hidden_size;
    let scratch_needed_gu = n_active * bf16_per_expert_gu;
    // R97n LAZY: allocate the bf16 dequant scratch only when the path is taken.
    if predequanted_ok && (buf.moe_g_dq_scratch.is_none()
        || buf.moe_g_dq_scratch.as_ref().unwrap().len() < scratch_needed_gu)
    {
        buf.moe_g_dq_scratch = Some(_gpu.alloc::<u16>(scratch_needed_gu)?);
        buf.moe_g_dq_scratch_n_experts_cap = n_active;
    }
    let scratch_fits_gu = predequanted_ok
        && buf.moe_g_dq_scratch.as_ref().map_or(false, |s| scratch_needed_gu <= s.len());
    if predequanted_ok && scratch_fits_gu {
        // Build per-expert pointer arrays on host, upload, then call
        // grouped dequant once for gate, once for up.
        let bpr = hidden_size / QK_K;
        let stride_d_u8  = intermediate * bpr * FP16_SZ;
        let stride_sc_u8 = intermediate * bpr * 12;
        let stride_qs_u8 = intermediate * bpr * 128;
        let stride_qh_q5 = intermediate * bpr * 32;
        let mut d_ptrs    = Vec::<u64>::with_capacity(n_active);
        let mut dmin_ptrs = Vec::<u64>::with_capacity(n_active);
        let mut sc_ptrs   = Vec::<u64>::with_capacity(n_active);
        let mut qh_ptrs   = Vec::<u64>::with_capacity(n_active);
        let mut qs_ptrs   = Vec::<u64>::with_capacity(n_active);
        let mut out_ptrs  = Vec::<u64>::with_capacity(n_active);
        let scratch_base = buf.moe_g_dq_scratch.as_mut().unwrap().as_mut_ptr();
        // ---- Gate ----
        for (i, &(e, _nt, _t0)) in process_experts.iter().enumerate() {
            let out_p = unsafe { scratch_base.add(i * bf16_per_expert_gu) };
            out_ptrs.push(out_p as u64);
            match moe.gate_exp_dtype {
                12 => {
                    let soa = moe.gate_exps_q4k_soa.as_ref().ok_or_else(|| anyhow::anyhow!("no Q4K gate SOA"))?;
                    d_ptrs.push(unsafe { soa.d.as_ptr().add(e * stride_d_u8) } as u64);
                    dmin_ptrs.push(unsafe { soa.dmin.as_ptr().add(e * stride_d_u8) } as u64);
                    sc_ptrs.push(unsafe { soa.scales.as_ptr().add(e * stride_sc_u8) } as u64);
                    qs_ptrs.push(unsafe { soa.qs.as_ptr().add(e * stride_qs_u8) } as u64);
                }
                13 => {
                    let soa = moe.gate_exps_q5k_soa.as_ref().ok_or_else(|| anyhow::anyhow!("no Q5K gate SOA"))?;
                    d_ptrs.push(unsafe { soa.d.as_ptr().add(e * stride_d_u8) } as u64);
                    dmin_ptrs.push(unsafe { soa.dmin.as_ptr().add(e * stride_d_u8) } as u64);
                    sc_ptrs.push(unsafe { soa.scales.as_ptr().add(e * stride_sc_u8) } as u64);
                    qh_ptrs.push(unsafe { soa.qh.as_ptr().add(e * stride_qh_q5) } as u64);
                    qs_ptrs.push(unsafe { soa.qs.as_ptr().add(e * stride_qs_u8) } as u64);
                }
                _ => unreachable!(),
            }
        }
        buf.moe_g_dq_d_ptrs.copy_from_host(&d_ptrs)?;
        buf.moe_g_dq_dmin_ptrs.copy_from_host(&dmin_ptrs)?;
        buf.moe_g_dq_sc_ptrs.copy_from_host(&sc_ptrs)?;
        buf.moe_g_dq_qs_ptrs.copy_from_host(&qs_ptrs)?;
        buf.moe_g_dq_out_ptrs.copy_from_host(&out_ptrs)?;
        if moe.gate_exp_dtype == 13 {
            buf.moe_g_dq_qh_ptrs.copy_from_host(&qh_ptrs)?;
        }
        let rc = unsafe {
            match moe.gate_exp_dtype {
                12 => laiath_kernels::onednn::laiath_dequant_q4k_to_bf16_grouped(
                    buf.moe_g_dq_d_ptrs.as_ptr() as *const *const u16,
                    buf.moe_g_dq_dmin_ptrs.as_ptr() as *const *const u16,
                    buf.moe_g_dq_sc_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_qs_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_out_ptrs.as_ptr() as *const *mut u16,
                    n_active as i32, intermediate as i32, hidden_size as i32),
                13 => laiath_kernels::onednn::laiath_dequant_q5k_to_bf16_grouped(
                    buf.moe_g_dq_d_ptrs.as_ptr() as *const *const u16,
                    buf.moe_g_dq_dmin_ptrs.as_ptr() as *const *const u16,
                    buf.moe_g_dq_sc_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_qh_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_qs_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_out_ptrs.as_ptr() as *const *mut u16,
                    n_active as i32, intermediate as i32, hidden_size as i32),
                _ => -1,
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("R97n: batched gate dequant rc={rc}")); }

        // ---- Gate matmul (predequanted) ----
        for (i, (_e, nt, t0)) in process_experts.iter().enumerate() {
            let in_slice = unsafe { buf.moe_g_in_bf16.as_ptr().add(*t0 * hidden_size) };
            let gate_out = unsafe { buf.moe_g_gate_bf16.as_mut_ptr().add(*t0 * intermediate) };
            let w_p = unsafe { scratch_base.add(i * bf16_per_expert_gu) } as *const u16;
            let rc = unsafe {
                laiath_kernels::onednn::laiath_onednn_moe_expert_bf16_predequanted(
                    w_p, in_slice, gate_out,
                    *nt, intermediate as i32, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("R97n: predequanted gate rc={rc}")); }
        }

        // ---- Up: rebuild only the source pointers (out_ptrs reuse same scratch) ----
        d_ptrs.clear(); dmin_ptrs.clear(); sc_ptrs.clear(); qh_ptrs.clear(); qs_ptrs.clear();
        for &(e, _nt, _t0) in process_experts.iter() {
            match moe.up_exp_dtype {
                12 => {
                    let soa = moe.up_exps_q4k_soa.as_ref().ok_or_else(|| anyhow::anyhow!("no Q4K up SOA"))?;
                    d_ptrs.push(unsafe { soa.d.as_ptr().add(e * stride_d_u8) } as u64);
                    dmin_ptrs.push(unsafe { soa.dmin.as_ptr().add(e * stride_d_u8) } as u64);
                    sc_ptrs.push(unsafe { soa.scales.as_ptr().add(e * stride_sc_u8) } as u64);
                    qs_ptrs.push(unsafe { soa.qs.as_ptr().add(e * stride_qs_u8) } as u64);
                }
                13 => {
                    let soa = moe.up_exps_q5k_soa.as_ref().ok_or_else(|| anyhow::anyhow!("no Q5K up SOA"))?;
                    d_ptrs.push(unsafe { soa.d.as_ptr().add(e * stride_d_u8) } as u64);
                    dmin_ptrs.push(unsafe { soa.dmin.as_ptr().add(e * stride_d_u8) } as u64);
                    sc_ptrs.push(unsafe { soa.scales.as_ptr().add(e * stride_sc_u8) } as u64);
                    qh_ptrs.push(unsafe { soa.qh.as_ptr().add(e * stride_qh_q5) } as u64);
                    qs_ptrs.push(unsafe { soa.qs.as_ptr().add(e * stride_qs_u8) } as u64);
                }
                _ => unreachable!(),
            }
        }
        buf.moe_g_dq_d_ptrs.copy_from_host(&d_ptrs)?;
        buf.moe_g_dq_dmin_ptrs.copy_from_host(&dmin_ptrs)?;
        buf.moe_g_dq_sc_ptrs.copy_from_host(&sc_ptrs)?;
        buf.moe_g_dq_qs_ptrs.copy_from_host(&qs_ptrs)?;
        if moe.up_exp_dtype == 13 {
            buf.moe_g_dq_qh_ptrs.copy_from_host(&qh_ptrs)?;
        }
        let rc = unsafe {
            match moe.up_exp_dtype {
                12 => laiath_kernels::onednn::laiath_dequant_q4k_to_bf16_grouped(
                    buf.moe_g_dq_d_ptrs.as_ptr() as *const *const u16,
                    buf.moe_g_dq_dmin_ptrs.as_ptr() as *const *const u16,
                    buf.moe_g_dq_sc_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_qs_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_out_ptrs.as_ptr() as *const *mut u16,
                    n_active as i32, intermediate as i32, hidden_size as i32),
                13 => laiath_kernels::onednn::laiath_dequant_q5k_to_bf16_grouped(
                    buf.moe_g_dq_d_ptrs.as_ptr() as *const *const u16,
                    buf.moe_g_dq_dmin_ptrs.as_ptr() as *const *const u16,
                    buf.moe_g_dq_sc_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_qh_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_qs_ptrs.as_ptr() as *const *const u8,
                    buf.moe_g_dq_out_ptrs.as_ptr() as *const *mut u16,
                    n_active as i32, intermediate as i32, hidden_size as i32),
                _ => -1,
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("R97n: batched up dequant rc={rc}")); }

        for (i, (_e, nt, t0)) in process_experts.iter().enumerate() {
            let in_slice = unsafe { buf.moe_g_in_bf16.as_ptr().add(*t0 * hidden_size) };
            let up_out   = unsafe { buf.moe_g_up_bf16.as_mut_ptr().add(*t0 * intermediate) };
            let w_p = unsafe { scratch_base.add(i * bf16_per_expert_gu) } as *const u16;
            let rc = unsafe {
                laiath_kernels::onednn::laiath_onednn_moe_expert_bf16_predequanted(
                    w_p, in_slice, up_out,
                    *nt, intermediate as i32, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("R97n: predequanted up rc={rc}")); }
        }
    } else {
        // Fallback: original per-expert loop (inline dequant in oneDNN call).
        for (e, nt, t0) in &process_experts {
            let in_slice = unsafe { buf.moe_g_in_bf16.as_ptr().add(*t0 * hidden_size) };
            let gate_out = unsafe { buf.moe_g_gate_bf16.as_mut_ptr().add(*t0 * intermediate) };
            let up_out   = unsafe { buf.moe_g_up_bf16.as_mut_ptr().add(*t0 * intermediate) };
            call_gate_up(moe.gate_exp_dtype, *e, *nt, in_slice, gate_out, gate_rows, hidden_size, true)?;
            call_gate_up(moe.up_exp_dtype, *e, *nt, in_slice, up_out, gate_rows, hidden_size, false)?;
        }
    }

    mpmark!(3);
    mp_onednn += process_experts.len();
    // Single fused SwiGLU across ALL total_hits rows in one launch.
    // Layout is densely packed: expert e occupies rows [t0_e .. t0_e+nt_e)
    // contiguously over all active experts (total_hits = sum(nt_e)), so a
    // flat SwiGLU over total_hits * intermediate is equivalent to the
    // per-expert SwiGLU loop on each [nt, intermediate] slice.
    if group_hits > 0 {
        let rc = unsafe {
            elementwise::laiath_swiglu_bf16(
                buf.moe_g_gate_bf16.as_ptr(),
                buf.moe_g_up_bf16.as_ptr(),
                buf.moe_g_up_bf16.as_mut_ptr(),
                (group_hits * intermediate) as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid fused swiglu rc={rc}")); }
    }

    // Chunked down GGEMV for small-nt experts (mirrors gate/up). Reuses the
    // already-uploaded ggemv_chunks list on device. Down direction: nrows =
    // hidden_size, ncols = intermediate (transposed from gate/up). Kernel is
    // shape-parametric (Round 2 §1.6 audit) so the same chunked FFI works.
    if chunked_down_ok && !ggemv_chunks.is_empty() {
        let chunks_dev = buf.moe_g_chunks.as_ptr();
        let num_chunks_ggemv = (ggemv_chunks.len() / 3) as i32;
        if moe.down_exp_dtype == 12 {
            let de_soa = moe.down_exps_q4k_soa.as_ref()
                .ok_or_else(|| anyhow::anyhow!("chunked Q4K: no down SOA"))?;
            // R97o: DPAS Q4_K down variant.
            if dpas_ggemv_on {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        de_soa.d.as_ptr(), de_soa.dmin.as_ptr(),
                        de_soa.scales.as_ptr(), de_soa.qs.as_ptr(),
                        buf.moe_g_up_bf16.as_ptr(),
                        down_base,
                        down_rows as i32, intermediate as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("DPAS Q4K down rc={rc}")); }
            } else {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        de_soa.d.as_ptr(), de_soa.dmin.as_ptr(),
                        de_soa.scales.as_ptr(), de_soa.qs.as_ptr(),
                        buf.moe_g_up_bf16.as_ptr(),
                        down_base,
                        down_rows as i32, intermediate as i32, max_ggemv_nt)
                };
                if rc != 0 { return Err(anyhow::anyhow!("chunked Q4K down rc={rc}")); }
            }
        } else {
            // Q5_K (dtype=13)
            let de_soa = moe.down_exps_q5k_soa.as_ref()
                .ok_or_else(|| anyhow::anyhow!("chunked Q5K: no down SOA"))?;
            // R97p: DPAS Q5_K down variant.
            if dpas_ggemv_on {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        de_soa.d.as_ptr(), de_soa.dmin.as_ptr(),
                        de_soa.scales.as_ptr(), de_soa.qh.as_ptr(), de_soa.qs.as_ptr(),
                        buf.moe_g_up_bf16.as_ptr(),
                        down_base,
                        down_rows as i32, intermediate as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("DPAS Q5K down rc={rc}")); }
            } else {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(
                        chunks_dev as *const i32, num_chunks_ggemv,
                        de_soa.d.as_ptr(), de_soa.dmin.as_ptr(),
                        de_soa.scales.as_ptr(), de_soa.qh.as_ptr(), de_soa.qs.as_ptr(),
                        buf.moe_g_up_bf16.as_ptr(),
                        down_base,
                        down_rows as i32, intermediate as i32, max_ggemv_nt)
                };
                if rc != 0 { return Err(anyhow::anyhow!("chunked Q5K down rc={rc}")); }
            }
        }
    }

    // Outlier per-expert arm for down (mirrors gate/up at line ~2017).
    // When chunked_down_ok=true: only large-nt experts (onednn_experts).
    // When chunked_down_ok=false: ALL active experts via call_down (its
    // Q4/Q5/Q6/Q8 fallback chain handles dtype mismatch with gate/up).
    let down_process_experts: Vec<(usize, i32, usize)> = if chunked_down_ok {
        onednn_experts.iter().map(|&(e, t0, nt)| (e as usize, nt as i32, t0 as usize)).collect()
    } else {
        (g_e_start..g_e_end).filter_map(|e| {
            let nt = expert_counts[e] as i32;
            if nt > 0 { Some((e, nt, expert_offset[e] as usize - group_base)) } else { None }
        }).collect()
    };
    for (e, nt, t0) in &down_process_experts {
        let up_in    = unsafe { buf.moe_g_up_bf16.as_ptr().add(*t0 * intermediate) };
        let down_out = unsafe { down_base.add(*t0 * hidden_size) };
        call_down(*e, *nt, up_in, down_out, down_rows, intermediate)?;
    }
    mpmark!(4);

    // --- 5. Scatter-add (this group) ---------------------------------
    // Round-97q: V2 defers the atomicless inverse-perm scatter to ONE call
    // after the loop (below), now that every group's DOWN rows live at their
    // own disjoint absolute-offset slice of the full-sized moe_g_down_bf16
    // (written via `down_base` above). V2 off keeps the legacy per-group
    // ATOMIC scatter-add (nondeterministic accumulation order) reading this
    // group's DOWN rows at their group-local offset.
    if !v2 {
        let rc = unsafe {
            dequant::laiath_scatter_add_rows_weighted_bf16_to_f32(
                buf.moe_g_down_bf16.as_ptr(),
                g_perm_dev, g_weight_dev,
                buf.moe_accum.as_mut_ptr(),
                group_hits as i32, hidden_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid scatter-add failed")); }
    }

    } // ===================== END PER-GROUP STREAMING LOOP =====================

    // Round-97q: deferred deterministic scatter-add for the V2 path (mirrors
    // moe_forward_prefill_group_gemm_qwen). Each group's DOWN GEMM wrote its
    // rows into its own absolute-offset slice of moe_g_down_bf16 above
    // (group_base * hidden), so ONE grouped inverse-perm scatter over the
    // FULL total_hits now covers every group's contribution in a single,
    // atomicless, deterministic pass. moe_accum was already zeroed above the
    // loop, so the kernel's `=` write replaces the zero (semantically
    // equivalent to atomic `+= 0 + sum(...)`).
    if v2 {
        let rc = unsafe {
            dequant::laiath_scatter_add_rows_weighted_bf16_to_f32_grouped(
                buf.moe_g_down_bf16.as_ptr(),
                buf.moe_g_inv_perm.as_ptr(), buf.moe_g_inv_weight.as_ptr(),
                buf.moe_accum.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, n_used as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid scatter-add (grouped) failed")); }
    }
    mpmark!(5);

    // --- 6. Shared expert (full-batch dense) -------------------------
    // Copy of the Q4_0 path's shared-expert section — all 3 matvecs at m=seq_len
    // auto-route into the dense oneDNN M>64 arm.
    let m = seq_len as i32;
    let accum_ptr = buf.moe_accum.as_mut_ptr();
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq(
            moe.shexp_dtype, moe.gate_shexp.as_ptr(),
            &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
            normed_ptr, buf.shared_gate_out.as_mut_ptr(),
            m, shared_intermediate as i32, hidden_size as i32, _gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid shexp gate failed")); }
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq(
            moe.shexp_dtype, moe.up_shexp.as_ptr(),
            &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
            normed_ptr, buf.shared_up_out.as_mut_ptr(),
            m, shared_intermediate as i32, hidden_size as i32, _gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid shexp up failed")); }
    let rc = unsafe {
        elementwise::laiath_esimd_swiglu(
            buf.shared_gate_out.as_ptr(), buf.shared_up_out.as_ptr(),
            buf.shared_act.as_mut_ptr(),
            (seq_len * shared_intermediate) as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid shexp swiglu failed")); }
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq(
            moe.down_shexp_dtype, moe.down_shexp.as_ptr(),
            &moe.down_shexp_soa, &moe.down_shexp_kq_soa,
            buf.shared_act.as_ptr(), buf.shared_down.as_mut_ptr(),
            m, hidden_size as i32, shared_intermediate as i32, _gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid shexp down failed")); }
    let rc = unsafe {
        elementwise::laiath_matvec_f32_batched(
            moe.gate_inp_shexp.as_ptr() as *const f32, normed_ptr,
            buf.shared_gate_scalar.as_mut_ptr(),
            m, 1, hidden_size as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid shexp gate_inp failed")); }
    let rc = unsafe {
        elementwise::laiath_esimd_sigmoid(
            buf.shared_gate_scalar.as_ptr(), buf.shared_gate_scalar.as_mut_ptr(), m,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid shexp sigmoid failed")); }
    let rc = unsafe {
        elementwise::laiath_scaled_add_ptr_m(
            accum_ptr, buf.shared_down.as_ptr(),
            buf.shared_gate_scalar.as_ptr(),
            m, hidden_size as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("kq-hybrid shexp scaled-add-m failed")); }
    mpmark!(6);
    let _ = mp_t;
    if mprof {
        eprintln!(
            "[moe-prof] layer={layer_idx} seq={seq_len} groups={} onednn_experts={mp_onednn} router_us={} bucket_us={}              gather_rows_us={} gate_up_us={} down_us={} scatter_us={} shexp_us={}",
            expert_groups.len(), mp[0], mp[1], mp[2], mp[3], mp[4], mp[5], mp[6]
        );
    }

    Ok(())
}

/// CPU reference of the MiniCPM5 router for one row (the K2 kernel's contract):
/// `s = sigmoid(logit)`; the top-`k` experts are selected by `s + bias` (the bias
/// never reaches the weights); `weight = s_sel / (sum of the k selected s + 1e-20) * scale`.
/// Returns (expert ids, weights) sorted by descending selection score.
#[cfg(test)]
fn minicpm5_router_reference(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
    let s: Vec<f32> = logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    let mut order: Vec<usize> = (0..s.len()).collect();
    order.sort_by(|&a, &b| (s[b] + bias[b]).partial_cmp(&(s[a] + bias[a])).unwrap());
    order.truncate(k);
    let sum: f32 = order.iter().map(|&e| s[e]).sum::<f32>() + 1e-20;
    let w = order.iter().map(|&e| s[e] / sum * scale).collect();
    (order, w)
}

/// MiniCPM5 MoE layer: sigmoid router with a selection-only bias, top-16 of 160,
/// renormalised then multiplied by `expert_weights_scale`; Q3_K/Q4_K AoS routed
/// experts through the K-quant AoS kernels; an ungated shared expert is added.
/// Reads the normed hidden in `buf.scratch2`, writes `buf.moe_accum` [seq, hidden].
#[cfg(feature = "sycl")]
fn moe_forward_minicpm5(
    moe: &MoeWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::dequant as kq;

    // Tokens per expert-kernel launch; bounds the per-call scratch.
    const CHUNK: usize = 32;

    let hidden = weights.hidden_size;
    let n_experts = weights.n_experts;
    let n_used = weights.n_experts_used;
    let inter = weights.intermediate_size;
    let mc5_offload = super::super::expert_ssd_store::mc5_offload_enabled();
    let shared_inter = weights.config.moe.as_ref()
        .map(|m| m.shared_intermediate)
        .ok_or_else(|| anyhow::anyhow!("minicpm5 MoE layer without MoeConfig"))?;
    let bias = moe.exp_probs_b.as_ref()
        .ok_or_else(|| anyhow::anyhow!("minicpm5 MoE layer without exp_probs_b.bias"))?;
    let scale = weights.config.expert_weights_scale;

    let (gdt, udt, ddt) = (moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype);
    if gdt != udt || !matches!(gdt, 11 | 12) || !matches!(ddt, 11 | 12) {
        return Err(anyhow::anyhow!(
            "minicpm5 MoE: routed dtypes gate/up/down {gdt}/{udt}/{ddt} unsupported (Q3_K=11, Q4_K=12; gate==up)"));
    }
    let gate_stride = (inter * (hidden / 256) * super::super::kernels::bytes_per_256(gdt)) as i64;
    let up_stride = (inter * (hidden / 256) * super::super::kernels::bytes_per_256(udt)) as i64;
    let down_stride = (hidden * (inter / 256) * super::super::kernels::bytes_per_256(ddt)) as i64;

    let normed_ptr = buf.scratch2.as_ptr();

    // Router logits [seq, n_experts]. Below the tiled threshold (verify widths) each row runs
    // the decode kernel laiath_matvec_f32, so verify logits are bit-equal to sequential decode
    // (C-MINV): laiath_matvec_f32_batched reduces in another order and flips sigmoid weights.
    let rc = if seq_len < MC5_ROUTER_BATCHED_MIN_SEQ {
        let mut rc = 0;
        for t in 0..seq_len {
            rc = unsafe {
                elementwise::laiath_matvec_f32(
                    moe.gate_inp.as_ptr() as *const f32, normed_ptr.add(t * hidden),
                    buf.moe_g_logits.as_mut_ptr().add(t * n_experts), n_experts as i32, hidden as i32)
            };
            if rc != 0 { break; }
        }
        rc
    } else {
        unsafe {
            minicpm5_router_batched(
                moe.gate_inp.as_ptr() as *const f32, normed_ptr,
                buf.moe_g_logits.as_mut_ptr(), seq_len as i32, n_experts as i32, hidden as i32,
                pf5r_on())
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 MoE router matvec failed rc={rc}")); }

    // Sigmoid + selection bias top-k; weights come out renormalised and scaled.
    let rc = unsafe {
        elementwise::laiath_top_k_gating(
            buf.moe_g_logits.as_ptr(), bias.as_ptr() as *const f32,
            buf.moe_g_topk_idx.as_mut_ptr(), buf.moe_g_topk_wgt.as_mut_ptr(),
            seq_len as i32, n_experts as i32, n_used as i32,
            elementwise::TOP_K_GATING_SIGMOID_BIAS, scale)
    };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 MoE top-k gating failed rc={rc}")); }

    // Shared expert first (no gate): shared_down = down(swiglu(gate(x), up(x))) over all
    // tokens. It only reads the normed hidden, so running it before the routed experts
    // lets the per-chunk weighted sum below add it in the same launch.
    // K-quant shexp AOS lives in `_kq_source_arena`, freed after KQuantSoa
    // conversion (weights.rs `_kq_source_arena = None`), so the AOS views are
    // dangling or empty here: dispatch through the batched `*_shexp_kq_soa` path.
    // `_no_onednn` is used because the m > 64 oneDNN arm is not bit-stable.
    // WP-DK1 H2+K0: m=1 and gate/up Q4_K planes adjacent (weights.rs
    // `soa_convert_q4k_pair`): ONE [gate rows; up rows] launch into
    // shared_gate_out[0..2*inter]; swiglu then reads (p, p + inter). On any
    // miss (layout, capacity, rc != 0) the two old launches run: the same
    // fast kernel per row, so the output equals HEAD either way.
    let merged_rc = if seq_len == 1 && moe.shexp_dtype == 12
        && 2 * shared_inter <= buf.shared_gate_out.len()
    {
        use super::super::weights::KQuantSoa;
        let adj = |a: &laiath_kernels::gpu::DeviceView<u8>, b: &laiath_kernels::gpu::DeviceView<u8>| {
            a.len() == b.len() && a.as_ptr().wrapping_add(a.len()) == b.as_ptr()
        };
        match (&moe.gate_shexp_kq_soa, &moe.up_shexp_kq_soa) {
            (Some(KQuantSoa::Q4K { d: gd, dmin: gm, scales: gs, qs: gq }),
             Some(KQuantSoa::Q4K { d: ud, dmin: um, scales: us, qs: uq }))
                if adj(gd, ud) && adj(gm, um) && adj(gs, us) && adj(gq, uq) =>
            {
                Some(unsafe {
                    laiath_kernels::dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                        gd.as_ptr(), gm.as_ptr(), gs.as_ptr(), gq.as_ptr(),
                        normed_ptr, buf.shared_gate_out.as_mut_ptr(),
                        (2 * shared_inter) as i32, hidden as i32)
                })
            }
            _ => None,
        }
    } else { None };
    let merged = merged_rc == Some(0);
    if seq_len == 1 && moe.shexp_dtype == 12 {
        DK1_SHEXP_STATE.compare_exchange(0, if merged { 1 } else { 2 },
            std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed).ok();
    }
    // WP-PF4: one m-grid launch per site (bit-identical per token); on any miss
    // the per-token call below runs unchanged.
    if !merged {
    if !unsafe {
        super::super::utils::quant_matvec_mgrid_f32(
            super::super::utils::MgridSite::ShexpGate,
            moe.shexp_dtype, &moe.gate_shexp_kq_soa,
            normed_ptr, buf.shared_gate_out.as_mut_ptr(),
            shared_inter as i32, hidden as i32, seq_len as i32)
    } {
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq_no_onednn(
            moe.shexp_dtype, moe.gate_shexp.as_ptr(),
            &moe.gate_shexp_soa, &moe.gate_shexp_kq_soa,
            normed_ptr, buf.shared_gate_out.as_mut_ptr(),
            seq_len as i32, shared_inter as i32, hidden as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 shared expert gate failed rc={rc}")); }
    }
    if !unsafe {
        super::super::utils::quant_matvec_mgrid_f32(
            super::super::utils::MgridSite::ShexpUp,
            moe.shexp_dtype, &moe.up_shexp_kq_soa,
            normed_ptr, buf.shared_up_out.as_mut_ptr(),
            shared_inter as i32, hidden as i32, seq_len as i32)
    } {
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq_no_onednn(
            moe.shexp_dtype, moe.up_shexp.as_ptr(),
            &moe.up_shexp_soa, &moe.up_shexp_kq_soa,
            normed_ptr, buf.shared_up_out.as_mut_ptr(),
            seq_len as i32, shared_inter as i32, hidden as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 shared expert up failed rc={rc}")); }
    }
    }
    let up_ptr = if merged {
        unsafe { buf.shared_gate_out.as_ptr().add(shared_inter) }
    } else { buf.shared_up_out.as_ptr() };
    let rc = unsafe {
        elementwise::laiath_esimd_swiglu(
            buf.shared_gate_out.as_ptr(), up_ptr,
            buf.shared_act.as_mut_ptr(), (seq_len * shared_inter) as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 shared expert SwiGLU failed rc={rc}")); }
    if !unsafe {
        super::super::utils::quant_matvec_mgrid_f32(
            super::super::utils::MgridSite::ShexpDown,
            moe.down_shexp_dtype, &moe.down_shexp_kq_soa,
            buf.shared_act.as_ptr(), buf.shared_down.as_mut_ptr(),
            hidden as i32, shared_inter as i32, seq_len as i32)
    } {
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq_no_onednn(
            moe.down_shexp_dtype, moe.down_shexp.as_ptr(),
            &moe.down_shexp_soa, &moe.down_shexp_kq_soa,
            buf.shared_act.as_ptr(), buf.shared_down.as_mut_ptr(),
            seq_len as i32, hidden as i32, shared_inter as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 shared expert down failed rc={rc}")); }
    }

    // The weighted sum also writes the bf16 MoE mirror: the Qwen MoE path writes
    // `moe_accum_bf16` itself, and the decode / batched-decode / verify residual
    // (and cross-layer fuse) read it whenever the shadow exists.
    let accum_bf16_ptr = buf.moe_accum_bf16.as_ref()
        .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());

    // S1 quality WP3: expert offload resolves each row's experts to pool slots; the offload arm
    // itself takes the grouped DPAS kernels on the slot planes for prefill blocks (plan.md §22.4).
    if mc5_offload {
        let dims = Mc5GroupedDims {
            n_experts, n_used, inter, hidden, gate_stride, up_stride, down_stride,
        };
        return minicpm5_offload_routed(
            weights, buf, seq_len, gpu, layer_idx, &dims, (gdt, ddt), normed_ptr, accum_bf16_ptr);
    }

    // WP-PF1: expert-grouped DPAS prefill arm (Q3_K gate/up/down only). Router ids and
    // weights above are untouched; a -4 requirement miss falls through to the CHUNK arm.
    if minicpm5_grouped_ok(seq_len, moe_group_gemm_min_seq_len(), mc5_offload) && gdt == 11 && ddt == 11 {
        let dims = Mc5GroupedDims {
            n_experts, n_used, inter, hidden, gate_stride, up_stride, down_stride,
        };
        let done = minicpm5_grouped_accum(
            moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(), moe.down_exps.as_ptr(), &dims,
            &buf.moe_g_topk_idx, normed_ptr, &mut buf.moe_mc5_grouped, seq_len, gpu,
            buf.moe_g_topk_wgt.as_ptr(), buf.shared_down.as_ptr(),
            buf.moe_accum.as_mut_ptr(), accum_bf16_ptr, pf5w_on())?;
        if done {
            if moe_prefill_prof_enabled() {
                eprintln!("[moe-prefill] minicpm5 grouped m={seq_len}");
            }
            return Ok(());
        }
    }

    buf.ensure_moe_scattered_scratch(gpu, CHUNK * n_used, inter, hidden)?;
    let act_ptr = buf.moe_scattered_act_f32.as_ref().unwrap().as_mut_ptr();
    let down_ptr = buf.moe_scattered_down_f32.as_ref().unwrap().as_mut_ptr();

    let mut t0 = 0usize;
    while t0 < seq_len {
        let m = (seq_len - t0).min(CHUNK);
        let ids = unsafe { buf.moe_g_topk_idx.as_ptr().add(t0 * n_used) };
        let rc = unsafe {
            kq::laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
                moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(), ids,
                gate_stride, up_stride, n_experts as i32,
                normed_ptr.add(t0 * hidden), act_ptr,
                inter as i32, hidden as i32, n_used as i32, m as i32, gdt as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("minicpm5 MoE gate/up/swiglu failed rc={rc}")); }
        let rc = unsafe {
            kq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
                moe.down_exps.as_ptr(), ids, down_stride, n_experts as i32,
                act_ptr as *const f32, down_ptr,
                hidden as i32, inter as i32, (m * n_used) as i32, ddt as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("minicpm5 MoE down failed rc={rc}")); }
        // accum[t] = sum_j wgt[t, j] * down[t, j] (j ascending) + shared_down[t], and its
        // bf16 mirror, in one launch. The weights stay on device (no host round trip);
        // the f32 result is bit-identical to the former zero + n_used x scaled_add +
        // shared scaled_add sequence (same per-element expression and order).
        let rc = unsafe {
            elementwise::laiath_moe_weighted_sum_f32_m(
                down_ptr as *const f32,
                buf.moe_g_topk_wgt.as_ptr().add(t0 * n_used),
                buf.shared_down.as_ptr().add(t0 * hidden),
                buf.moe_accum.as_mut_ptr().add(t0 * hidden),
                if accum_bf16_ptr.is_null() { accum_bf16_ptr } else { accum_bf16_ptr.add(t0 * hidden) },
                m as i32, n_used as i32, hidden as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("minicpm5 MoE expert accum failed rc={rc}")); }
        // The in-order active queue orders the next chunk's writes of the scratch after this chunk's reads.
        t0 += m;
    }
    Ok(())
}

/// The grouped arm applies from `min_seq_len` tokens up (decode and short chunks keep the CHUNK arm).
#[cfg(any(feature = "sycl", test))]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn minicpm5_use_grouped(seq_len: usize, min_seq_len: usize) -> bool {
    seq_len >= min_seq_len
}

/// Offload follows `minicpm5_use_grouped` at the block seq_len inside `minicpm5_offload_routed`
/// (reverses D24/RT-29), so the flag no longer vetoes the arm.
#[cfg(any(feature = "sycl", test))]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn minicpm5_grouped_ok(seq_len: usize, min_seq_len: usize, _mc5_offload: bool) -> bool {
    minicpm5_use_grouped(seq_len, min_seq_len)
}

/// Split the rows of a `[rows, n_used]` expert-id table greedily, in order, into sub-chunks of
/// at most `max_rows` rows whose distinct-expert union is `<= n_slots`. Returns `(first_row, rows)`
/// pairs covering every row once. Err when a single row alone exceeds `n_slots`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn mc5_offload_split(
    ids: &[i32], n_used: usize, n_slots: usize, max_rows: usize,
) -> Result<Vec<(usize, usize)>, anyhow::Error> {
    let rows = ids.len() / n_used;
    let mut out = Vec::new();
    let mut union: std::collections::HashSet<i32> = std::collections::HashSet::new();
    let (mut start, mut count) = (0usize, 0usize);
    for r in 0..rows {
        let row = &ids[r * n_used..(r + 1) * n_used];
        let fresh = row.iter().copied().collect::<std::collections::HashSet<i32>>();
        if fresh.len() > n_slots {
            anyhow::bail!("minicpm5 offload: row {r} needs {} distinct experts > {n_slots} slots", fresh.len());
        }
        let added = fresh.iter().filter(|e| !union.contains(e)).count();
        if count > 0 && (count == max_rows || union.len() + added > n_slots) {
            out.push((start, count));
            union.clear();
            start = r;
            count = 0;
        }
        union.extend(fresh);
        count += 1;
    }
    if count > 0 {
        out.push((start, count));
    }
    Ok(out)
}

/// Offload arm of `moe_forward_minicpm5` (S1 quality WP3, plan.md §C-ARM): the router's real
/// top-k ids go to the host (one sync), rows are split into sub-chunks whose expert union fits the
/// block's slots, the pool makes them resident, the remapped slot ids go to a separate device
/// buffer (never `moe_g_topk_idx`, DA-13) and the unchanged AoS kernels run with base = slot plane,
/// n_experts = n_slots. Top-k weights are untouched.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn minicpm5_offload_routed(
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
    dims: &Mc5GroupedDims,
    dtypes: (u32, u32),
    normed_ptr: *const f32,
    accum_bf16_ptr: *mut u16,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::dequant as kq;

    let (gdt, ddt) = dtypes;
    let (hidden, inter, n_used) = (dims.hidden, dims.inter, dims.n_used);
    let chunk_rows = super::super::weights::MC5_OFFLOAD_CHUNK_ROWS;
    // Decided on the block seq_len (never the sub-chunk rows), same rule as the resident arm.
    let grouped = minicpm5_use_grouped(seq_len, moe_group_gemm_min_seq_len()) && gdt == 11 && ddt == 11;
    mc5_offload_grouped_echo(grouped);
    if grouped {
        MC5_OFFLOAD_GROUPED_BLOCKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    // The only D->H transfer: the block's real top-k ids (also the queue sync before eviction).
    let mut ids_host = vec![0i32; seq_len * n_used];
    buf.moe_g_topk_idx.copy_to_host(&mut ids_host)?;
    if let Some(bad) = ids_host.iter().find(|&&e| e < 0 || e as usize >= dims.n_experts) {
        return Err(anyhow::anyhow!("minicpm5 offload: router id {bad} outside 0..{}", dims.n_experts));
    }

    // Verify-route prefetch hook (WP3, plan.md C-VPF): opt-in; the m rows' norms and top-k go to the
    // pending buffer (never RowState); the prediction for block il+1 of row 0 is issued below, after
    // the pool lock is taken. Knob off: nothing here runs.
    let mut vpf_pred: Option<Vec<usize>> = None;
    if super::super::expert_prefetch::mc5_vpf_on()
        && super::super::expert_prefetch::mc5_in_verify()
        && super::super::expert_prefetch::mc5_verify_hook_begin(seq_len)
    {
        if n_used != crate::model::router_predictor::TOP_K {
            return Err(anyhow::anyhow!(
                "minicpm5 verify prefetch: n_experts_used {n_used} != predictor TOP_K {}",
                crate::model::router_predictor::TOP_K));
        }
        let mut norms = vec![0f32; seq_len * hidden];
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(
            norms.as_mut_ptr() as *mut u8, normed_ptr as *const u8, norms.len() * 4);
        if rc != 0 { return Err(anyhow::anyhow!("minicpm5 verify prefetch: norm D2H failed rc={rc}")); }
        vpf_pred = super::super::expert_prefetch::mc5_prefetch_with(|rt| rt.verify_record(layer_idx, &norms, &ids_host))
            .flatten()
            .map(|v| v.into_iter().map(|e| e as usize).collect());
    }

    buf.ensure_moe_scattered_scratch(gpu, chunk_rows * n_used, inter, hidden)?;
    let act_ptr = buf.moe_scattered_act_f32.as_ref().unwrap().as_mut_ptr();
    let down_ptr = buf.moe_scattered_down_f32.as_ref().unwrap().as_mut_ptr();

    let mut guard = weights.mc5_offload.lock()
        .map_err(|_| anyhow::anyhow!("minicpm5 offload: pool lock poisoned"))?;
    let st = guard.as_mut().ok_or_else(|| anyhow::anyhow!(
        "minicpm5 offload: LAIATH_MOE_SSD_ENABLE=1 but no slot pool was built at load"))?;
    if st.slot_ids_cap < chunk_rows * n_used {
        return Err(anyhow::anyhow!("minicpm5 offload: slot-id buffer too small"));
    }
    if let Some(ids) = vpf_pred.take() {
        st.pool.prefetch(layer_idx + 1, &ids)?;
        st.pool.note_verify_issued(ids.len() as u64);
    }
    let n_slots = st.pool.n_slots(layer_idx)?;
    let [gate_plane, up_plane, down_plane] = st.pool.planes(layer_idx)?;

    // Real top-k of this block (distinct, first-seen order) for the §C-COUNT bookkeeping; once,
    // at the start of the block's MoE, before `ensure_resident`.
    let real: Vec<usize> = super::super::expert_prefetch::mc5_distinct_experts(&ids_host);
    let in_verify = super::super::expert_prefetch::mc5_in_verify();
    let chunks = mc5_offload_split(&ids_host, n_used, n_slots, chunk_rows)?;
    st.pool.record_block_start(layer_idx, &real, seq_len == 1 || in_verify);
    st.pool.note_block(seq_len as u64, in_verify.then_some(chunks.len() as u64));
    if in_verify { st.pool.note_verify_experts(real.len() as u64); }

    for (k, &(t0, m)) in chunks.iter().enumerate() {
        let rows: Vec<usize> = ids_host[t0 * n_used..(t0 + m) * n_used].iter().map(|&e| e as usize).collect();
        if k > 0 {
            // Earlier sub-chunks' kernels read slots `ensure_resident` may now evict.
            gpu.sync();
        }
        let slot_ids = st.pool.ensure_resident(layer_idx, &rows)?;
        if slot_ids.len() != rows.len() || slot_ids.iter().any(|&s| s < 0 || s as usize >= n_slots) {
            return Err(anyhow::anyhow!("minicpm5 offload: layer {layer_idx} remap left a row id outside 0..{n_slots}"));
        }
        // Blocking H2D on the compute queue: ordered before the kernels below.
        let rc = laiath_kernels::gpu::raw_memcpy_h2d(
            st.slot_ids as *mut u8, slot_ids.as_ptr() as *const u8, slot_ids.len() * 4);
        if rc != 0 { return Err(anyhow::anyhow!("minicpm5 offload: slot-id upload failed rc={rc}")); }
        if grouped {
            // Bit-exact prefill (plan.md §22.4): the resident grouped DPAS arm on the slot planes.
            let sd = Mc5GroupedDims { n_experts: n_slots, ..*dims };
            let done = unsafe {
                minicpm5_grouped_accum_host(
                    gate_plane as *const u8, up_plane as *const u8, down_plane as *const u8, &sd,
                    &slot_ids, normed_ptr.add(t0 * hidden), &mut buf.moe_mc5_grouped, m, gpu,
                    buf.moe_g_topk_wgt.as_ptr().add(t0 * n_used),
                    buf.shared_down.as_ptr().add(t0 * hidden),
                    buf.moe_accum.as_mut_ptr().add(t0 * hidden),
                    if accum_bf16_ptr.is_null() { accum_bf16_ptr } else { accum_bf16_ptr.add(t0 * hidden) },
                    pf5w_on())?
            };
            if done {
                MC5_OFFLOAD_GROUPED_SUBCHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            }
            MC5_OFFLOAD_GROUPED_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            pf5_print_once(
                "mc5og_fb".to_string(),
                &format!("[LAIATH] MC5-OFFLOAD-GROUPED fallback layer={layer_idx} rows={m} rc=-4"));
        }
        let ids = st.slot_ids as *const i32;
        let rc = unsafe {
            kq::laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
                gate_plane as *const u8, up_plane as *const u8, ids,
                dims.gate_stride, dims.up_stride, n_slots as i32,
                normed_ptr.add(t0 * hidden), act_ptr,
                inter as i32, hidden as i32, n_used as i32, m as i32, gdt as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("minicpm5 offload gate/up/swiglu failed rc={rc}")); }
        let rc = unsafe {
            kq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
                down_plane as *const u8, ids, dims.down_stride, n_slots as i32,
                act_ptr as *const f32, down_ptr,
                hidden as i32, inter as i32, (m * n_used) as i32, ddt as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("minicpm5 offload down failed rc={rc}")); }
        let rc = unsafe {
            elementwise::laiath_moe_weighted_sum_f32_m(
                down_ptr as *const f32,
                buf.moe_g_topk_wgt.as_ptr().add(t0 * n_used),
                buf.shared_down.as_ptr().add(t0 * hidden),
                buf.moe_accum.as_mut_ptr().add(t0 * hidden),
                if accum_bf16_ptr.is_null() { accum_bf16_ptr } else { accum_bf16_ptr.add(t0 * hidden) },
                m as i32, n_used as i32, hidden as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("minicpm5 offload expert accum failed rc={rc}")); }
    }
    if grouped && layer_idx == weights.config.leading_dense_blocks {
        // Lowest MoE layer (blocks before `leading_dense_blocks` are dense FFN): one line per block.
        let o = std::sync::atomic::Ordering::Relaxed;
        eprintln!("{}", mc5_offload_grouped_counter_line(
            MC5_OFFLOAD_GROUPED_BLOCKS.load(o), MC5_OFFLOAD_GROUPED_SUBCHUNKS.load(o),
            MC5_OFFLOAD_GROUPED_FALLBACK.load(o)));
    }
    Ok(())
}

#[cfg(feature = "sycl")]
static MC5_OFFLOAD_GROUPED_BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "sycl")]
static MC5_OFFLOAD_GROUPED_SUBCHUNKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "sycl")]
static MC5_OFFLOAD_GROUPED_FALLBACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counter line of the offload grouped arm (plan.md §22.8; the V18/V19 evidence regex text).
#[cfg(any(feature = "sycl", test))]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn mc5_offload_grouped_counter_line(blocks: u64, subchunks: u64, fallback: u64) -> String {
    format!("[LAIATH] MC5-OFFLOAD-GROUPED blocks={blocks} subchunks={subchunks} fallback={fallback}")
}

/// Print the decision echo once per distinct `grouped` value per process.
#[cfg(feature = "sycl")]
fn mc5_offload_grouped_echo(grouped: bool) {
    static SEEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let bit = 1u8 << (grouped as u8);
    if SEEN.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit == 0 {
        eprintln!("[LAIATH] MC5-OFFLOAD-GROUPED on={} min_seq={}", grouped as u8, moe_group_gemm_min_seq_len());
    }
}

#[cfg(feature = "sycl")]
struct Mc5GroupedDims {
    n_experts: usize,
    n_used: usize,
    inter: usize,
    hidden: usize,
    gate_stride: i64,
    up_stride: i64,
    down_stride: i64,
}

/// Bucket the router ids by expert (stable in token order): returns
/// `(perm, inv_perm, expert_offset)` with `perm[sorted_row] = token`,
/// `inv_perm[token * n_used + slot] = sorted_row`.
#[cfg(feature = "sycl")]
fn minicpm5_group_rows(ids: &[i32], n_experts: usize, n_used: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let rows = ids.len();
    let mut offset = vec![0i32; n_experts + 1];
    for &e in ids { offset[e as usize + 1] += 1; }
    for e in 0..n_experts { offset[e + 1] += offset[e]; }
    let mut write = offset.clone();
    let mut perm = vec![0i32; rows];
    let mut inv_perm = vec![0i32; rows];
    for (i, &e) in ids.iter().enumerate() {
        let pos = write[e as usize] as usize;
        write[e as usize] += 1;
        perm[pos] = (i / n_used) as i32;
        inv_perm[i] = pos as i32;
    }
    (perm, inv_perm, offset)
}

/// Q3_K DPAS grouped GEMM for all `seq_len * n_used` (token, slot) rows of one chunk:
/// gather the normed rows by expert, gate+up+SwiGLU (bf16 out), down (f32 out), then
/// row-gather back to (token, slot) order. Returns a pointer to `[seq_len, n_used, hidden]`
/// f32 rows in `gs.down_rows`, or `None` when the kernel reports its requirements unmet
/// (rc -4; the caller falls back to the CHUNK arm).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn minicpm5_grouped_down_rows(
    gate: *const u8, up: *const u8, down: *const u8,
    d: &Mc5GroupedDims,
    ids_dev: &laiath_kernels::gpu::DeviceBuffer<i32>,
    normed: *const f32,
    gs: &mut super::super::scratch::Minicpm5GroupedScratch,
    seq_len: usize,
    gpu: &GpuDevice,
    unsort: bool,
) -> Result<Option<*const f32>, anyhow::Error> {
    let rows = seq_len * d.n_used;
    let mut ids = vec![0i32; rows];
    ids_dev.copy_to_host(&mut ids)?;
    minicpm5_grouped_down_rows_host(gate, up, down, d, &ids, normed, gs, seq_len, gpu, unsort)
}

/// Host-ids form of `minicpm5_grouped_down_rows` (the body after the ids D2H copy).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn minicpm5_grouped_down_rows_host(
    gate: *const u8, up: *const u8, down: *const u8,
    d: &Mc5GroupedDims,
    ids: &[i32],
    normed: *const f32,
    gs: &mut super::super::scratch::Minicpm5GroupedScratch,
    seq_len: usize,
    gpu: &GpuDevice,
    unsort: bool,
) -> Result<Option<*const f32>, anyhow::Error> {
    use laiath_kernels::dequant as kq;
    use laiath_kernels::dequant_q4_0 as dq;

    let rows = seq_len * d.n_used;
    let (perm, inv_perm, offset) = minicpm5_group_rows(ids, d.n_experts, d.n_used);
    gs.ensure(gpu, rows, d.n_experts, d.inter, d.hidden)?;
    gs.perm.as_ref().unwrap().copy_from_host(&perm)?;
    gs.inv_perm.as_ref().unwrap().copy_from_host(&inv_perm)?;
    gs.expert_offset.as_ref().unwrap().copy_from_host(&offset)?;
    let perm_p = gs.perm.as_ref().unwrap().as_ptr();
    let inv_p = gs.inv_perm.as_ref().unwrap().as_ptr();
    let off_p = gs.expert_offset.as_ref().unwrap().as_ptr();
    let in_p = gs.in_bf16.as_ref().unwrap().as_mut_ptr();
    let act_p = gs.act_bf16.as_ref().unwrap().as_mut_ptr();
    let dsorted_p = gs.down_sorted.as_ref().unwrap().as_mut_ptr();
    let drows_p = gs.down_rows.as_ref().unwrap().as_mut_ptr();

    let rc = unsafe { dq::laiath_gather_rows_f32_to_bf16(normed, perm_p, in_p, rows as i32, d.hidden as i32) };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 grouped gather failed rc={rc}")); }
    let rc = unsafe {
        kq::laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
            gate, up, d.gate_stride, d.up_stride, off_p, d.n_experts as i32,
            in_p as *const u16, act_p as *mut u8, 1,
            rows as i32, d.inter as i32, d.hidden as i32)
    };
    if rc == -4 { return Ok(None); }
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 grouped gate/up/swiglu failed rc={rc}")); }
    let rc = unsafe {
        kq::laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
            down, d.down_stride, off_p, d.n_experts as i32,
            act_p as *const u16, dsorted_p, rows as i32, d.hidden as i32, d.inter as i32)
    };
    if rc == -4 { return Ok(None); }
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 grouped down failed rc={rc}")); }
    // WP-PF5: without the un-sort the caller gets the sorted rows (`down_sorted`) and
    // reads them through `inv_perm`.
    if !unsort { return Ok(Some(dsorted_p as *const f32)); }
    minicpm5_unsort_rows(dsorted_p as *const f32, inv_p, drows_p, rows, d.hidden)?;
    Ok(Some(drows_p as *const f32))
}

/// Un-sort the f32 rows with the raw-16-bit row gather (an f32 row is 2 * hidden words).
#[cfg(feature = "sycl")]
fn minicpm5_unsort_rows(
    dsorted: *const f32, inv_p: *const i32, drows: *mut f32, rows: usize, hidden: usize,
) -> Result<(), anyhow::Error> {
    let rc = unsafe {
        laiath_kernels::dequant_q4_0::laiath_gather_rows_bf16(
            dsorted as *const u16, inv_p, drows as *mut u16, rows as i32, (2 * hidden) as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 grouped row un-sort failed rc={rc}")); }
    Ok(())
}

/// `LAIATH_MC5_PF5R_OFF=1` / `LAIATH_MC5_PF5W_OFF=1` turn the P5 router / row-index wsum off.
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
pub(crate) fn pf5_off_parse(s: Option<&str>) -> bool { s == Some("1") }

#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
fn pf5r_used_line() -> String { "[prefill-router] pf5r used".to_string() }
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
fn pf5r_fallback_line(rc: i32) -> String { format!("[prefill-router] pf5r fallback rc={rc}") }
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
fn pf5r_off_line() -> String { "[prefill-router] pf5r route=off reason=env".to_string() }
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
fn pf5w_used_line() -> String { "[prefill-wsum] pf5w used".to_string() }
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
fn pf5w_fallback_line(rc: i32) -> String { format!("[prefill-wsum] pf5w fallback rc={rc}") }
#[cfg(any(feature = "sycl", test))]
#[allow(dead_code)]
fn pf5w_off_line() -> String { "[prefill-wsum] pf5w route=off reason=env".to_string() }

#[cfg(feature = "sycl")]
fn pf5r_on() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        let off = pf5_off_parse(std::env::var("LAIATH_MC5_PF5R_OFF").ok().as_deref());
        if off { eprintln!("{}", pf5r_off_line()); }
        !off
    })
}

#[cfg(feature = "sycl")]
fn pf5w_on() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        let off = pf5_off_parse(std::env::var("LAIATH_MC5_PF5W_OFF").ok().as_deref());
        if off { eprintln!("{}", pf5w_off_line()); }
        !off
    })
}

/// Print `line` once per `key` for the process.
#[cfg(feature = "sycl")]
fn pf5_print_once(key: String, line: &str) {
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = std::sync::OnceLock::new();
    let set = SEEN.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let first = set.lock().map(|mut g| g.insert(key)).unwrap_or(false);
    if first { eprintln!("{line}"); }
}

/// Smallest seq_len whose MiniCPM5 router logits use the batched kernels; shorter runs (decode,
/// spec verify) call the decode kernel per row so their logits are M-invariant (C-MINV).
#[cfg(feature = "sycl")]
const MC5_ROUTER_BATCHED_MIN_SEQ: usize = 64;

/// Batched router matvec (seq_len >= 64). With `tiled` the tiled entry runs;
/// any non-zero rc falls back to today's call (the output is fully overwritten).
#[cfg(feature = "sycl")]
unsafe fn minicpm5_router_batched(
    w: *const f32, x: *const f32, out: *mut f32, seq_len: i32, n_experts: i32, hidden: i32, tiled: bool,
) -> i32 {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    if tiled && seq_len >= 64 {
        let rc = elementwise::laiath_matvec_f32_batched_tiled(w, x, out, seq_len, n_experts, hidden);
        if rc == 0 {
            pf5_print_once("ru".to_string(), &pf5r_used_line());
            return 0;
        }
        pf5_print_once(format!("rf {rc}"), &pf5r_fallback_line(rc));
    }
    elementwise::laiath_matvec_f32_batched(w, x, out, seq_len, n_experts, hidden)
}

/// Grouped arm through the weighted sum into `accum` (+ bf16 mirror). Returns false when the
/// grouped kernels report unmet requirements (caller runs the CHUNK arm). With `pf5w` the
/// un-sort gather is skipped and the sum reads the sorted rows through `inv_perm`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn minicpm5_grouped_accum(
    gate: *const u8, up: *const u8, down: *const u8,
    d: &Mc5GroupedDims,
    ids_dev: &laiath_kernels::gpu::DeviceBuffer<i32>,
    normed: *const f32,
    gs: &mut super::super::scratch::Minicpm5GroupedScratch,
    seq_len: usize,
    gpu: &GpuDevice,
    topk_wgt: *const f32, shared_down: *const f32,
    accum: *mut f32, accum_bf16: *mut u16,
    pf5w: bool,
) -> Result<bool, anyhow::Error> {
    let rows = seq_len * d.n_used;
    let mut ids = vec![0i32; rows];
    ids_dev.copy_to_host(&mut ids)?;
    minicpm5_grouped_accum_host(
        gate, up, down, d, &ids, normed, gs, seq_len, gpu, topk_wgt, shared_down, accum, accum_bf16, pf5w)
}

/// Host-ids form of `minicpm5_grouped_accum`: `ids` is the `[rows, n_used]` table of expert ids
/// (or slot ids, with `d.n_experts` = n_slots) already on the host; every pointer is already
/// offset by the caller to the first row.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn minicpm5_grouped_accum_host(
    gate: *const u8, up: *const u8, down: *const u8,
    d: &Mc5GroupedDims,
    ids: &[i32],
    normed: *const f32,
    gs: &mut super::super::scratch::Minicpm5GroupedScratch,
    seq_len: usize,
    gpu: &GpuDevice,
    topk_wgt: *const f32, shared_down: *const f32,
    accum: *mut f32, accum_bf16: *mut u16,
    pf5w: bool,
) -> Result<bool, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    let Some(mut rows_ptr) = minicpm5_grouped_down_rows_host(
        gate, up, down, d, ids, normed, gs, seq_len, gpu, !pf5w)? else { return Ok(false) };
    let (m, k, n) = (seq_len as i32, d.n_used as i32, d.hidden as i32);
    if pf5w {
        let inv_p = gs.inv_perm.as_ref().unwrap().as_ptr();
        let rc = unsafe {
            elementwise::laiath_moe_weighted_sum_f32_m_rows(
                rows_ptr, inv_p, topk_wgt, shared_down, accum, accum_bf16, m, k, n)
        };
        if rc == 0 {
            pf5_print_once("wu".to_string(), &pf5w_used_line());
            return Ok(true);
        }
        pf5_print_once(format!("wf {rc}"), &pf5w_fallback_line(rc));
        // Inputs are unchanged by the failed call: run the skipped un-sort, then today's sum.
        let drows_p = gs.down_rows.as_ref().unwrap().as_mut_ptr();
        minicpm5_unsort_rows(rows_ptr, inv_p, drows_p, seq_len * d.n_used, d.hidden)?;
        rows_ptr = drows_p as *const f32;
    }
    // Same expression and slot order as the CHUNK arm, over the whole chunk.
    let rc = unsafe {
        elementwise::laiath_moe_weighted_sum_f32_m(
            rows_ptr, topk_wgt, shared_down, accum, accum_bf16, m, k, n)
    };
    if rc != 0 { return Err(anyhow::anyhow!("minicpm5 MoE grouped expert accum failed rc={rc}")); }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::minicpm5_router_reference;
    use super::renorm_smoe_top_k_weights;
    use super::routed_gate_up_fused_ok;
    use super::streaming_shexp_bf16_ok;
    use super::split_router_and_pred;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_router_sigmoid_bias_reference() {
        let n = 160usize;
        let k = 16usize;
        let scale = 3.66f32;
        let logits: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 12.0).collect();
        let zero = vec![0.0f32; n];
        let (base_ids, base_w) = minicpm5_router_reference(&logits, &zero, k, scale);
        assert_eq!(base_ids.len(), k);
        let sum: f32 = base_w.iter().sum();
        assert!((sum - scale).abs() < 1e-4, "weights sum {sum} != {scale}");

        // A bias on the lowest-scoring expert flips it into the selection; the
        // weights stay unbiased: every weight is s_e / sum(s_sel) * scale.
        let lowest = (0..n).min_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap();
        assert!(!base_ids.contains(&lowest));
        let mut bias = vec![0.0f32; n];
        bias[lowest] = 10.0;
        let (ids, w) = minicpm5_router_reference(&logits, &bias, k, scale);
        assert!(ids.contains(&lowest), "bias must flip the selection");
        assert_ne!(ids, base_ids);
        let s = |e: usize| 1.0f32 / (1.0 + (-logits[e]).exp());
        let ssum: f32 = ids.iter().map(|&e| s(e)).sum::<f32>() + 1e-20;
        for (&e, &we) in ids.iter().zip(w.iter()) {
            assert!((we - s(e) / ssum * scale).abs() < 1e-5, "expert {e}: bias leaked into weight");
        }
        let sum: f32 = w.iter().sum();
        assert!((sum - scale).abs() < 1e-4, "weights sum {sum} != {scale}");
    }

    #[test]
    fn split_router_and_pred_tail() {
        let fi: Vec<i32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 90, 91, 92, 93, 94, 95, 96, 97];
        let (router, pred) = split_router_and_pred(&fi, 8, 8);
        assert_eq!(router, &fi[..8]);
        assert_eq!(pred.unwrap(), &fi[8..]);
        let (router, pred) = split_router_and_pred(&fi[..8], 8, 8);
        assert_eq!(router, &fi[..8]);
        assert!(pred.is_none());
    }

    // `laiath/crates/laiath-test-macros/docs/test-markers-schema.md:73,97` wl="ALL" rationale: pure
    // host-side arithmetic unit tests for the SMOE routing-weight slice,
    // narrowly exempted via a non-"none" `feature` token. No GPU, no model
    // load.

    /// CPU model of `laiath_top_k_softmax_batched_smoe`
    /// (`element_wise_int4.cpp:1567-1594`): iterative top-K by value
    /// (descending), then softmax over those K survivors only.
    fn top_k_softmax_cpu(logits: &[f32], k: usize) -> Vec<f32> {
        let mut v: Vec<f64> = logits.iter().map(|&x| x as f64).collect();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let top: Vec<f64> = v.into_iter().take(k).collect();
        let mx = top[0];
        let ex: Vec<f64> = top.iter().map(|&x| (x - mx).exp()).collect();
        let s: f64 = ex.iter().sum();
        ex.iter().map(|&e| (e / s) as f32).collect()
    }

    /// Deterministic pseudo-random router logits at a given spread.
    fn logits(n: usize, spread: f32, seed: u64) -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 11) as f32 / (1u64 << 53) as f32;
                (u - 0.5) * 2.0 * spread
            })
            .collect()
    }

    /// The routing weights the SMOE path feeds to
    /// `laiath_moe_scattered_weighted_accum_bf16_m` must sum to 1.0, exactly
    /// like the non-SMOE 8-way path's. Pre-fix this failed: the raw
    /// first-8-of-16 slice sums to the top-8-of-16 softmax mass (< 1.0),
    /// uniformly under-scaling the MoE block output on the SMOE path.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn smoe_top8_slice_sums_to_one_after_renorm() {
        for &n in &[144usize, 192, 256] {
            for &spread in &[0.5f32, 1.0, 2.0, 5.0] {
                for seed in 1u64..6 {
                    let l = logits(n, spread, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let w16 = top_k_softmax_cpu(&l, 16);
                    let raw_mass: f32 = w16[..8].iter().sum();
                    assert!(
                        raw_mass < 1.0,
                        "n={n} spread={spread} seed={seed}: top-8-of-16 mass \
                         {raw_mass} should be < 1.0 (this is the defect being fixed)"
                    );
                    let mut w8 = w16[..8].to_vec();
                    renorm_smoe_top_k_weights(&mut w8);
                    let s: f32 = w8.iter().sum();
                    assert!(
                        (s - 1.0).abs() < 1e-5,
                        "n={n} spread={spread} seed={seed}: renormalized sum {s} != 1.0"
                    );
                }
            }
        }
    }

    /// Softmax subset-invariance: the renormalized top-8-of-16 slice must be
    /// bit-close to the non-SMOE path's direct 8-way softmax
    /// (`laiath_top_k_softmax_batched`, `element_wise_int4.cpp:1496-1510`).
    /// This pins that the fix is a pure magnitude correction and does not
    /// change relative routing proportions.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn renormalized_smoe_weights_match_non_smoe_8way_softmax() {
        for &n in &[144usize, 192, 256] {
            for &spread in &[0.5f32, 2.0, 5.0] {
                for seed in 1u64..6 {
                    let l = logits(n, spread, seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
                    let mut w8 = top_k_softmax_cpu(&l, 16)[..8].to_vec();
                    renorm_smoe_top_k_weights(&mut w8);
                    let want = top_k_softmax_cpu(&l, 8);
                    for i in 0..8 {
                        assert!(
                            (w8[i] - want[i]).abs() < 1e-5,
                            "n={n} spread={spread} seed={seed} i={i}: \
                             renormalized {} != 8-way softmax {}",
                            w8[i], want[i]
                        );
                    }
                }
            }
        }
    }

    /// pruned-v2 (192-expert): shexp_dtype=12 with gate/up/down SOA all
    /// matching, under SSD-offload -> the new `12 =>` arm is usable. Covers
    /// both of pruned-v2's down flavors (Q4_K on 20 layers, Q6_K on the other
    /// 20) equally: the caller collapses "down variant is in this dtype's
    /// accepted set" to a single bool before calling, so the Q4_K-vs-Q6_K
    /// down-kernel selection itself is not observable here (it lives in the
    /// dispatch match, which needs a real SYCL build to exercise).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streaming_shexp_bf16_ok_prunedv2_q4k() {
        assert!(streaming_shexp_bf16_ok(12, true, true, true, true));
    }

    /// dtype allowlist: only 8/Q8_0, 12/Q4_K and 14/Q6_K have a bf16-fused
    /// shexp kernel pair, so every other shexp dtype must be rejected even
    /// when SSD-offload is on and the SOA variants happen to line up. This
    /// gate is the sole guard on the dispatch match's `_ => unreachable!()`
    /// arm -- widening it without adding a kernel pair would panic mid-decode.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streaming_shexp_bf16_ok_unsupported_dtype_always_false() {
        // 0=f32, 2=Q4_0, 13=Q5_K, 15=Q8_K: no bf16-fused shexp kernel pair.
        for &dtype in &[0u32, 2, 13, 15] {
            assert!(!streaming_shexp_bf16_ok(dtype, true, true, true, true));
            assert!(!streaming_shexp_bf16_ok(dtype, true, true, true, false));
        }
    }

    /// S1 quality WP3 (V03): every sub-chunk's expert union is `<= n_slots`, rows stay in order and
    /// are covered once. Positive control: a table whose single row needs more distinct experts than
    /// slots is rejected, and a naive "all rows in one chunk" split violates the bound.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_offload_split_union_le_slots() {
        let (n_used, n_slots, max_rows) = (4usize, 6usize, 3usize);
        let rows = 40usize;
        let mut ids = Vec::new();
        for r in 0..rows {
            for j in 0..n_used { ids.push(((r * 3 + j * 5) % 23) as i32); }
        }
        let parts = super::mc5_offload_split(&ids, n_used, n_slots, max_rows).unwrap();
        let mut next = 0usize;
        for &(s, m) in &parts {
            assert_eq!(s, next, "rows in order");
            assert!(m >= 1 && m <= max_rows);
            let u: std::collections::HashSet<i32> =
                ids[s * n_used..(s + m) * n_used].iter().copied().collect();
            assert!(u.len() <= n_slots, "union {} > {n_slots}", u.len());
            next = s + m;
        }
        assert_eq!(next, rows);
        // Positive control: the whole table as one chunk violates the bound the split enforces.
        let all: std::collections::HashSet<i32> = ids.iter().copied().collect();
        assert!(all.len() > n_slots);
        // Positive control 2: one row with more distinct experts than slots must error.
        assert!(super::mc5_offload_split(&[0, 1, 2, 3, 4, 5, 6], 7, n_slots, max_rows).is_err());
    }

    /// S1 quality WP2 (V02, §C-SPLIT): DSpark verify widths m = 1..=16 at n_used 16 and small slot
    /// counts. Seeded random tables keep every chunk union <= n_slots, contiguous and in order;
    /// disjoint rows at n_slots 24 force >= 2 chunks (eviction); a single row over n_slots errors.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_offload_split_verify_widths() {
        let (n_used, max_rows, n_experts) = (16usize, 32usize, 256u64);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for &n_slots in &[16usize, 24, 48] {
            for m in 1..=16usize {
                // Random table: n_used distinct ids per row.
                let mut ids = Vec::new();
                for _ in 0..m {
                    let mut row: Vec<i32> = Vec::new();
                    while row.len() < n_used {
                        let e = (next_rand() % n_experts) as i32;
                        if !row.contains(&e) { row.push(e); }
                    }
                    ids.extend(row);
                }
                let parts = super::mc5_offload_split(&ids, n_used, n_slots, max_rows).unwrap();
                let mut next = 0usize;
                for &(s, c) in &parts {
                    assert_eq!(s, next, "chunks contiguous and in row order (m={m}, slots={n_slots})");
                    assert!(c >= 1 && c <= max_rows);
                    let u: std::collections::HashSet<i32> =
                        ids[s * n_used..(s + c) * n_used].iter().copied().collect();
                    assert!(u.len() <= n_slots, "union {} > {n_slots} (m={m})", u.len());
                    next = s + c;
                }
                assert_eq!(next, m, "every row covered once (m={m}, slots={n_slots})");

                // Disjoint rows: row r owns ids 16r..16r+15, so no two rows share an expert.
                let dis: Vec<i32> = (0..(m * n_used) as i32).collect();
                let parts = super::mc5_offload_split(&dis, n_used, n_slots, max_rows).unwrap();
                let covered: usize = parts.iter().map(|&(_, c)| c).sum();
                assert_eq!(covered, m);
                if n_slots == 24 && m >= 2 {
                    assert!(parts.len() >= 2, "m={m} disjoint rows at 24 slots must split (eviction forced)");
                }
                if n_slots == 16 {
                    assert_eq!(parts.len(), m, "16 slots hold one disjoint row per chunk");
                }
            }
        }
        // Single row with more distinct ids than slots errors.
        let row: Vec<i32> = (0..16).collect();
        assert!(super::mc5_offload_split(&row, n_used, 15, max_rows).is_err());
    }

    /// Bit-exact prefill (plan.md §22): offload takes the grouped arm iff the block seq_len >= min,
    /// the same rule as resident.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_offload_grouped_follows_block_seq() {
        for s in [1usize, 64, 65, 1200, 4096] {
            assert_eq!(super::minicpm5_grouped_ok(s, 65, true), super::minicpm5_use_grouped(s, 65));
            assert_eq!(super::minicpm5_grouped_ok(s, 65, true), super::minicpm5_grouped_ok(s, 65, false));
        }
        for s in [1usize, 64] { assert!(!super::minicpm5_grouped_ok(s, 65, true)); }
        for s in [65usize, 1200, 4096] { assert!(super::minicpm5_grouped_ok(s, 65, true)); }
    }

    /// Contract 7: counter line text (the V18/V19 evidence regex text).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_offload_grouped_counter_line_format() {
        assert_eq!(
            super::mc5_offload_grouped_counter_line(3, 1500, 0),
            "[LAIATH] MC5-OFFLOAD-GROUPED blocks=3 subchunks=1500 fallback=0");
        assert_ne!(
            super::mc5_offload_grouped_counter_line(3, 1500, 1),
            "[LAIATH] MC5-OFFLOAD-GROUPED blocks=3 subchunks=1500 fallback=0");
    }

    /// Scope-guard regression: the same dtype/SOA match as above must be
    /// rejected when SSD-offload is off, since the non-SSD streaming path's
    /// routed experts accumulate into f32 `buf.moe_accum`, which never reads
    /// back the bf16-fused shared-expert's `moe_accum_bf16` write.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streaming_shexp_bf16_ok_prunedv2_false_when_ssd_off() {
        assert!(!streaming_shexp_bf16_ok(12, true, true, true, false));
    }

    /// 256-expert model (shexp_dtype=8/Q8_0 or 14/Q6_K): SSD-on is unchanged
    /// (true), but SSD-off now correctly returns false too -- this locks in
    /// the fixed latent bug (previously this combination's `shexp_bf16_ok`
    /// did not depend on ssd_mode at all, so it could be true here and
    /// silently drop the shared-expert contribution on the non-SSD path).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streaming_shexp_bf16_ok_256expert_gated_on_ssd_mode() {
        for &dtype in &[8u32, 14u32] {
            assert!(streaming_shexp_bf16_ok(dtype, true, true, true, true));
            assert!(!streaming_shexp_bf16_ok(dtype, true, true, true, false));
        }
    }

    /// Mismatched SOA (dtype=12 but down doesn't match Q4_K or Q6_K) must be
    /// rejected regardless of ssd_mode.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streaming_shexp_bf16_ok_mismatched_soa_always_false() {
        assert!(!streaming_shexp_bf16_ok(12, true, true, false, true));
        assert!(!streaming_shexp_bf16_ok(12, true, true, false, false));
    }

    /// The three routed gate/up dtypes with a fused SOA gate+up+SwiGLU arm
    /// (Q4_0=2, Q4_K=12, Q5_K=13) must report fusable for BOTH orderings of
    /// the pair. `weights::load_layer_prefill` reads this to skip the
    /// non-pooled AOS reload on short prefill chunks, so a false negative
    /// silently reinstates the sub-65-token prefill cliff this predicate was
    /// added to remove.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn routed_gate_up_fused_ok_fusable_dtypes() {
        for &g in &[2u32, 12, 13] {
            for &u in &[2u32, 12, 13] {
                assert!(routed_gate_up_fused_ok(g, u), "gate={g} up={u}");
            }
        }
    }

    /// A dtype with no fused SOA arm on EITHER side must report false: that
    /// is the only case where `moe_forward_qwen` reaches the per-expert
    /// dispatch arm, which dereferences the routed AOS pointers directly and
    /// so genuinely needs the AOS bytes loaded (and hard-errors under
    /// SSD-offload, where they are not).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn routed_gate_up_fused_ok_non_fusable_dtypes() {
        // 0=f32, 1=f16, 8=Q8_0, 14=Q6_K: no fused SOA gate/up arm.
        for &d in &[0u32, 1, 8, 14] {
            assert!(!routed_gate_up_fused_ok(d, d), "dtype={d}");
            // Mixed pair: one fusable side is not enough.
            assert!(!routed_gate_up_fused_ok(12, d), "gate=12 up={d}");
            assert!(!routed_gate_up_fused_ok(d, 12), "gate={d} up=12");
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_moe_env_probe_defaults_stable() {
        let v2_expected = std::env::var("LAIATH_MOE_SCATTER_V2")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true);
        assert_eq!(moe_scatter_v2_enabled(), v2_expected);
        assert_eq!(moe_scatter_v2_enabled(), v2_expected);
        let prof_expected = laiath_diag::diag_env!("LAIATH_MOE_PREFILL_PROF").as_deref() == Ok("1");
        assert_eq!(moe_prefill_prof_enabled(), prof_expected);
        assert_eq!(moe_prefill_prof_enabled(), prof_expected);
        let g = moe_stream_groups();
        assert!(g >= 1);
        assert_eq!(moe_stream_groups(), g);
        // seq_len < 65 always degenerates to one group of total_hits rows.
        assert_eq!(moe_stream_group_rows(8, 64), 64);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_batched_offload_moe_enabled_default() {
        let expected = std::env::var("LAIATH_OSCAR_BATCHED_OFFLOAD_MOE").as_deref() == Ok("1");
        assert_eq!(batched_offload_moe_enabled(), expected);
        assert_eq!(batched_offload_moe_enabled(), expected);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_prefetch_backpressure_stats_zero_baseline() {
        let (a, d) = prefetch_backpressure_stats();
        assert!(a <= PREFETCH_ATTEMPTS.load(Ordering::Relaxed));
        assert!(d <= a, "dropped ({d}) must not exceed attempts ({a})");
        if !super::super::super::expert_ssd_store::ssd_pool_stats_enabled() {
            assert_eq!((a, d), (0, 0));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_ssd_prefetch_state_new_shutdown_idempotent() {
        let mut st = SsdPrefetchState::new();
        assert!(st.tx.is_some() && st.worker.is_some());
        assert!(st.evict_tx.is_some() && st.evict_worker.is_some());
        assert!(st.done.load(Ordering::Acquire));
        assert!(st.evict_done.load(Ordering::Acquire));
        st.shutdown();
        assert!(st.tx.is_none() && st.worker.is_none());
        assert!(st.evict_tx.is_none() && st.evict_worker.is_none());
        st.shutdown();
        assert!(st.worker.is_none() && st.evict_worker.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_ssd_prefetch_state_try_prefetch_drop_path_counts() {
        let st = SsdPrefetchState::new();
        // Simulate an in-flight prefetch: the call must drop without enqueueing work.
        st.done.store(false, Ordering::Release);
        let (a0, d0) = prefetch_backpressure_stats();
        st.try_prefetch(1, &[0, 1, 2], 2, 0);
        let (a1, d1) = prefetch_backpressure_stats();
        assert!(!st.done.load(Ordering::Acquire), "dropped call must leave done=false");
        if super::super::super::expert_ssd_store::ssd_pool_stats_enabled() {
            assert!(a1 > a0 && d1 > d0);
        }
        st.done.store(true, Ordering::Release);
    }
}

/// WP-PF1 ULT (U1, U2): MiniCPM5 expert-grouped prefill arm vs the CHUNK=32 arm.
#[cfg(all(test, feature = "sycl"))]
mod minicpm5_grouped_tests {
    use super::*;
    use super::super::super::scratch::Minicpm5GroupedScratch;
    use laiath_kernels::gpu::DeviceBuffer;

    const HIDDEN: usize = 2048;
    const FFN: usize = 512;
    const N_EXP: usize = 160;
    const N_USED: usize = 16;
    const Q3K_BLK: usize = 110;
    const COS_GLOBAL: f64 = 0.9999;
    const COS_ROW: f64 = 0.999;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    }
    fn rnd_unit(s: &mut u64) -> f32 { ((lcg(s) >> 40) as f32) / ((1u64 << 24) as f32) }

    /// Random Q3_K AoS expert tensor [n_experts][nrows][ncols/256 blocks].
    fn make_weights(nrows: usize, ncols: usize, seed: u64) -> Vec<u8> {
        let n_blk = N_EXP * nrows * (ncols / 256);
        let mut out = Vec::with_capacity(n_blk * Q3K_BLK);
        let mut s = seed;
        for _ in 0..n_blk {
            for _ in 0..108 { out.push((lcg(&mut s) >> 33) as u8); }
            let d = half::f16::from_f32(0.0005 + rnd_unit(&mut s) * 0.002).to_bits();
            out.extend_from_slice(&d.to_le_bytes());
        }
        out
    }

    /// 16 distinct experts per token.
    fn make_ids(seq: usize, seed: u64) -> Vec<i32> {
        let mut s = seed;
        let mut ids = Vec::with_capacity(seq * N_USED);
        for _ in 0..seq {
            let mut pool: Vec<i32> = (0..N_EXP as i32).collect();
            for j in 0..N_USED {
                let r = j + (lcg(&mut s) >> 33) as usize % (N_EXP - j);
                pool.swap(j, r);
                ids.push(pool[j]);
            }
        }
        ids
    }

    fn h2d<T: Copy>(gpu: &GpuDevice, h: &[T]) -> DeviceBuffer<T> {
        let d = gpu.alloc::<T>(h.len()).unwrap();
        d.copy_from_host(h).unwrap();
        d
    }

    struct Fixture {
        gpu: GpuDevice,
        gate: DeviceBuffer<u8>,
        up: DeviceBuffer<u8>,
        down: DeviceBuffer<u8>,
        dims: Mc5GroupedDims,
    }

    fn fixture() -> Fixture {
        let gpu = GpuDevice::init().expect("gpu");
        let gate = h2d(&gpu, &make_weights(FFN, HIDDEN, 0x71A1));
        let up = h2d(&gpu, &make_weights(FFN, HIDDEN, 0x71A2));
        let down = h2d(&gpu, &make_weights(HIDDEN, FFN, 0x71A3));
        let dims = Mc5GroupedDims {
            n_experts: N_EXP, n_used: N_USED, inter: FFN, hidden: HIDDEN,
            gate_stride: (FFN * (HIDDEN / 256) * Q3K_BLK) as i64,
            up_stride: (FFN * (HIDDEN / 256) * Q3K_BLK) as i64,
            down_stride: (HIDDEN * (FFN / 256) * Q3K_BLK) as i64,
        };
        Fixture { gpu, gate, up, down, dims }
    }

    struct Case { ids: Vec<i32>, ids_dev: DeviceBuffer<i32>, normed: DeviceBuffer<f32>, seq: usize }

    fn case(f: &Fixture, seq: usize, seed: u64) -> Case {
        let ids = make_ids(seq, seed);
        let mut s = seed ^ 0x9E37;
        let x: Vec<f32> = (0..seq * HIDDEN).map(|_| rnd_unit(&mut s) * 2.0 - 1.0).collect();
        Case { ids_dev: h2d(&f.gpu, &ids), normed: h2d(&f.gpu, &x), ids, seq }
    }

    fn grouped(f: &Fixture, c: &Case, gs: &mut Minicpm5GroupedScratch) -> Vec<f32> {
        let p = minicpm5_grouped_down_rows(
            f.gate.as_ptr(), f.up.as_ptr(), f.down.as_ptr(), &f.dims,
            &c.ids_dev, c.normed.as_ptr(), gs, c.seq, &f.gpu, true)
            .expect("grouped arm").expect("grouped arm reported requirements unmet (-4)");
        f.gpu.sync();
        assert_eq!(p, gs.down_rows.as_ref().unwrap().as_ptr());
        let mut out = vec![0f32; c.seq * N_USED * HIDDEN];
        gs.down_rows.as_ref().unwrap().copy_to_host(&mut out).unwrap();
        out
    }

    /// The CHUNK=32 arm's kernels, down rows [seq * n_used, hidden].
    fn chunk32_reference(f: &Fixture, c: &Case) -> Vec<f32> {
        use laiath_kernels::dequant as kq;
        const CHUNK: usize = 32;
        let act = f.gpu.alloc::<f32>(CHUNK * N_USED * FFN).unwrap();
        let down = f.gpu.alloc::<f32>(c.seq * N_USED * HIDDEN).unwrap();
        let mut t0 = 0;
        while t0 < c.seq {
            let m = (c.seq - t0).min(CHUNK);
            let ids = unsafe { c.ids_dev.as_ptr().add(t0 * N_USED) };
            let rc = unsafe {
                kq::laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
                    f.gate.as_ptr(), f.up.as_ptr(), ids, f.dims.gate_stride, f.dims.up_stride,
                    N_EXP as i32, c.normed.as_ptr().add(t0 * HIDDEN), act.as_mut_ptr(),
                    FFN as i32, HIDDEN as i32, N_USED as i32, m as i32, 11)
            };
            assert_eq!(rc, 0);
            let rc = unsafe {
                kq::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
                    f.down.as_ptr(), ids, f.dims.down_stride, N_EXP as i32,
                    act.as_ptr(), down.as_mut_ptr().add(t0 * N_USED * HIDDEN),
                    HIDDEN as i32, FFN as i32, (m * N_USED) as i32, 11)
            };
            assert_eq!(rc, 0);
            t0 += m;
        }
        f.gpu.sync();
        let mut out = vec![0f32; c.seq * N_USED * HIDDEN];
        down.copy_to_host(&mut out).unwrap();
        out
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (*x as f64, *y as f64);
            ab += x * y; aa += x * x; bb += y * y;
        }
        if aa == 0.0 && bb == 0.0 { return 1.0; }
        ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
    }

    /// (global cos, min per-row cos, worst row)
    fn stats(a: &[f32], b: &[f32]) -> (f64, f64, usize) {
        assert_eq!(a.len(), b.len());
        let (mut worst, mut wrow) = (2f64, 0usize);
        for r in 0..a.len() / HIDDEN {
            let c = cosine(&a[r * HIDDEN..(r + 1) * HIDDEN], &b[r * HIDDEN..(r + 1) * HIDDEN]);
            if c < worst { worst = c; wrow = r; }
        }
        (cosine(a, b), worst, wrow)
    }

    fn assert_match(name: &str, g: &[f32], r: &[f32]) {
        assert!(g.iter().all(|v| v.is_finite()), "{name}: non-finite grouped output");
        let (global, worst, row) = stats(g, r);
        println!("[{name}] rows={} global_cos={global:.8} min_row_cos={worst:.8} (worst row {row}: token {}, slot {})",
                 g.len() / HIDDEN, row / N_USED, row % N_USED);
        assert!(global >= COS_GLOBAL, "{name}: global cos {global} < {COS_GLOBAL}");
        assert!(worst >= COS_ROW, "{name}: row {row} cos {worst} < {COS_ROW}");
    }

    #[test]
    fn minicpm5_grouped_host_grouping_invariants() {
        let seq = 512;
        let ids = make_ids(seq, 0x5151);
        let (perm, inv_perm, off) = minicpm5_group_rows(&ids, N_EXP, N_USED);
        assert_eq!(off[0], 0);
        assert_eq!(off[N_EXP] as usize, seq * N_USED);
        assert!(off.windows(2).all(|w| w[0] <= w[1]), "expert_offset not monotone");
        for i in 0..seq * N_USED {
            assert_eq!(perm[inv_perm[i] as usize] as usize, i / N_USED, "perm[inv_perm[{i}]] != token");
        }
        // Every sorted row of expert e belongs to a token whose router ids contain e.
        for e in 0..N_EXP {
            for pos in off[e] as usize..off[e + 1] as usize {
                let t = perm[pos] as usize;
                assert!(ids[t * N_USED..(t + 1) * N_USED].contains(&(e as i32)), "row {pos} token {t} lacks expert {e}");
            }
        }
        let mut seen = vec![false; seq * N_USED];
        for &p in &inv_perm { assert!(!seen[p as usize], "inv_perm not a permutation"); seen[p as usize] = true; }
        // Negative control: one swapped perm entry must break the round trip.
        let mut bad = perm.clone();
        bad.swap(0, seq * N_USED - 1);
        let broken = (0..seq * N_USED).filter(|&i| bad[inv_perm[i] as usize] as usize != i / N_USED).count();
        assert!(broken > 0, "negative control: swapped perm entry went undetected");
        assert!(minicpm5_use_grouped(65, 65) && !minicpm5_use_grouped(64, 65));
    }

    #[test]
    fn minicpm5_grouped_u1_matches_chunk32_seq512() {
        let _g = gpu_serial();
        let f = fixture();
        let c = case(&f, 512, 0xA512);
        let mut gs = Minicpm5GroupedScratch::default();
        let g = grouped(&f, &c, &mut gs);
        let r = chunk32_reference(&f, &c);
        assert_match("seq512", &g, &r);
        // Negative control: rows 0 and 1 (different experts) swapped, as one swapped
        // inv_perm entry would do, must fail the per-row assertion.
        let mut bad = g.clone();
        for j in 0..HIDDEN { bad.swap(j, HIDDEN + j); }
        assert!(c.ids[0] != c.ids[1]);
        let (_, worst, row) = stats(&bad, &r);
        println!("[negative control] swapped rows 0/1: min_row_cos={worst:.6} (row {row})");
        assert!(worst < COS_ROW, "negative control did not fail the per-row check");
    }

    #[test]
    fn minicpm5_grouped_u1_boundary_rows_64_65() {
        let _g = gpu_serial();
        let f = fixture();
        let mut gs = Minicpm5GroupedScratch::default();
        for seq in [64usize, 65] {
            let c = case(&f, seq, 0xB000 + seq as u64);
            let g = grouped(&f, &c, &mut gs);
            let r = chunk32_reference(&f, &c);
            assert_match(&format!("seq{seq}"), &g, &r);
        }
    }

    #[test]
    fn minicpm5_grouped_u2_r2r_bit_identical() {
        let _g = gpu_serial();
        let f = fixture();
        let c = case(&f, 512, 0xC512);
        let mut gs = Minicpm5GroupedScratch::default();
        let a = grouped(&f, &c, &mut gs);
        let b = grouped(&f, &c, &mut gs);
        let same = a.iter().zip(&b).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
        println!("[r2r] {same}/{} f32 bit-identical", a.len());
        assert_eq!(same, a.len(), "grouped arm is not run-to-run bit-identical");
    }

    /// WP-PF5 U2: the wired grouped arm with pf5r/pf5w forced on equals forced off bit for bit
    /// (router logits, `moe_accum`, bf16 mirror). Direct rc checks keep the on side from
    /// silently falling back; a flipped bit must be counted by the comparison.
    #[test]
    fn minicpm5_grouped_pf5_bitexact() {
        let _g = gpu_serial();
        use laiath_kernels::elementwise_q4_0 as ew;
        let f = fixture();
        let gpu = &f.gpu;
        let diff32 = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let diff16 = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();
        let mut s = 0xF5F5u64;
        let gate_inp: Vec<f32> = (0..N_EXP * HIDDEN).map(|_| rnd_unit(&mut s) * 0.2 - 0.1).collect();
        let gate_d = h2d(gpu, &gate_inp);
        let mut gs = Minicpm5GroupedScratch::default();
        let mut total_bad = 0usize;
        for m in [65usize, 512] {
            let c = case(&f, m, 0xD500 + m as u64);
            // Router.
            let sent = vec![7.0f32; m * N_EXP];
            let (r_on, r_off) = (h2d(gpu, &sent), h2d(gpu, &sent));
            let rc = unsafe {
                ew::laiath_matvec_f32_batched_tiled(gate_d.as_ptr(), c.normed.as_ptr(), r_on.as_mut_ptr(), m as i32, N_EXP as i32, HIDDEN as i32)
            };
            assert_eq!(rc, 0, "tiled router rc m={m}");
            unsafe {
                assert_eq!(minicpm5_router_batched(gate_d.as_ptr(), c.normed.as_ptr(), r_off.as_mut_ptr(), m as i32, N_EXP as i32, HIDDEN as i32, false), 0);
            }
            let r_wired = h2d(gpu, &sent);
            unsafe {
                assert_eq!(minicpm5_router_batched(gate_d.as_ptr(), c.normed.as_ptr(), r_wired.as_mut_ptr(), m as i32, N_EXP as i32, HIDDEN as i32, true), 0);
            }
            gpu.sync();
            let (mut ha, mut hb, mut hc) = (vec![0f32; m * N_EXP], vec![0f32; m * N_EXP], vec![0f32; m * N_EXP]);
            r_on.copy_to_host(&mut ha).unwrap();
            r_off.copy_to_host(&mut hb).unwrap();
            r_wired.copy_to_host(&mut hc).unwrap();
            let bad = diff32(&ha, &hb) + diff32(&hc, &hb);
            println!("[pf5-bitexact] router m={m}: differing floats {bad}");
            total_bad += bad;
            // Positive control: one flipped bit is counted.
            let mut flipped = hb.clone();
            flipped[0] = f32::from_bits(flipped[0].to_bits() ^ 1);
            assert_eq!(diff32(&flipped, &hb), 1, "positive control (router)");

            // Weighted sum through the grouped arm.
            let wgt: Vec<f32> = (0..m * N_USED).map(|_| rnd_unit(&mut s) * 0.1).collect();
            let sh: Vec<f32> = (0..m * HIDDEN).map(|_| rnd_unit(&mut s) - 0.5).collect();
            let (wd, shd) = (h2d(gpu, &wgt), h2d(gpu, &sh));
            let mut outs: Vec<(Vec<f32>, Vec<u16>)> = Vec::new();
            for pf5w in [true, false] {
                let acc = h2d(gpu, &vec![7.0f32; m * HIDDEN]);
                let bf = h2d(gpu, &vec![0xBEEFu16; m * HIDDEN]);
                let done = minicpm5_grouped_accum(
                    f.gate.as_ptr(), f.up.as_ptr(), f.down.as_ptr(), &f.dims, &c.ids_dev,
                    c.normed.as_ptr(), &mut gs, m, gpu, wd.as_ptr(), shd.as_ptr(),
                    acc.as_mut_ptr(), bf.as_mut_ptr(), pf5w).expect("grouped accum");
                assert!(done, "grouped arm reported requirements unmet");
                gpu.sync();
                let (mut a, mut b) = (vec![0f32; m * HIDDEN], vec![0u16; m * HIDDEN]);
                acc.copy_to_host(&mut a).unwrap();
                bf.copy_to_host(&mut b).unwrap();
                outs.push((a, b));
                if pf5w {
                    // The rows entry itself must succeed (not the fallback).
                    let ds = minicpm5_grouped_down_rows(
                        f.gate.as_ptr(), f.up.as_ptr(), f.down.as_ptr(), &f.dims, &c.ids_dev,
                        c.normed.as_ptr(), &mut gs, m, gpu, false).unwrap().unwrap();
                    let acc2 = h2d(gpu, &vec![7.0f32; m * HIDDEN]);
                    let rc = unsafe {
                        ew::laiath_moe_weighted_sum_f32_m_rows(
                            ds, gs.inv_perm.as_ref().unwrap().as_ptr(), wd.as_ptr(), shd.as_ptr(),
                            acc2.as_mut_ptr(), std::ptr::null_mut(), m as i32, N_USED as i32, HIDDEN as i32)
                    };
                    assert_eq!(rc, 0, "rows wsum rc m={m}");
                }
            }
            let bad_a = diff32(&outs[0].0, &outs[1].0);
            let bad_b = diff16(&outs[0].1, &outs[1].1);
            println!("[pf5-bitexact] wsum m={m}: moe_accum diff {bad_a}, bf16 mirror diff {bad_b}");
            total_bad += bad_a + bad_b;
            let mut flipped = outs[1].0.clone();
            flipped[3] = f32::from_bits(flipped[3].to_bits() ^ 1);
            assert_eq!(diff32(&flipped, &outs[1].0), 1, "positive control (wsum)");
        }
        assert_eq!(total_bad, 0, "pf5 on/off outputs differ");
    }

    // ---- WP-BITEXACT1 gate (plan.md §22.2/§22.3) ----
    // Row grouping (A whole block vs D 32-row sub-chunks) and expert layout (B slot plane in
    // first-seen order, B' LRU-permuted slot plane with garbage in unused slots) must not change
    // a single output bit of the grouped Q3_K DPAS arm.

    const BX_SLOTS: usize = 96;

    #[derive(Clone, Copy, PartialEq)]
    enum Layout { Resident, Slot, SlotPerm }

    /// Router ids with 3 hot experts (0, 1, 2) in about half of the tokens each; every token
    /// has 16 distinct experts.
    fn make_ids_skewed(seq: usize, seed: u64) -> Vec<i32> {
        let mut s = seed;
        let mut ids = Vec::with_capacity(seq * N_USED);
        for _ in 0..seq {
            let mut row: Vec<i32> = Vec::with_capacity(N_USED);
            for hot in 0..3i32 {
                if (lcg(&mut s) >> 40) & 1 == 1 { row.push(hot); }
            }
            let mut pool: Vec<i32> = (0..N_EXP as i32).filter(|e| !row.contains(e)).collect();
            let mut j = 0;
            while row.len() < N_USED {
                let r = j + (lcg(&mut s) >> 33) as usize % (pool.len() - j);
                pool.swap(j, r);
                row.push(pool[j]);
                j += 1;
            }
            ids.extend_from_slice(&row);
        }
        ids
    }

    fn case_ids(f: &Fixture, ids: Vec<i32>, seq: usize, seed: u64) -> Case {
        let mut s = seed ^ 0x9E37;
        let x: Vec<f32> = (0..seq * HIDDEN).map(|_| rnd_unit(&mut s) * 2.0 - 1.0).collect();
        Case { ids_dev: h2d(&f.gpu, &ids), normed: h2d(&f.gpu, &x), ids, seq }
    }

    struct Plane { gate: DeviceBuffer<u8>, up: DeviceBuffer<u8>, down: DeviceBuffer<u8> }

    fn copy_slot(f: &Fixture, p: &Plane, slot: usize, e: usize) {
        let (gs, us, ds) = (f.dims.gate_stride as usize, f.dims.up_stride as usize, f.dims.down_stride as usize);
        for (dst, src, stride) in [(&p.gate, &f.gate, gs), (&p.up, &f.up, us), (&p.down, &f.down, ds)] {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    dst.as_mut_ptr().add(slot * stride), src.as_ptr().add(e * stride), stride as i64)
            };
            assert_eq!(rc, 0, "slot copy rc");
        }
    }

    /// Slot plane `BX_SLOTS * stride` per projection. With `garbage` every slot holds the bytes of
    /// a real expert (non-zero, stale as after `ensure_resident`), else zeros.
    fn make_plane(f: &Fixture, garbage: bool) -> Plane {
        let n = |stride: i64| BX_SLOTS * stride as usize;
        let p = Plane {
            gate: f.gpu.alloc::<u8>(n(f.dims.gate_stride)).unwrap(),
            up: f.gpu.alloc::<u8>(n(f.dims.up_stride)).unwrap(),
            down: f.gpu.alloc::<u8>(n(f.dims.down_stride)).unwrap(),
        };
        if garbage {
            for s in 0..BX_SLOTS { copy_slot(f, &p, s, (s * 37 + 11) % N_EXP); }
        } else {
            for b in [&p.gate, &p.up, &p.down] { b.copy_from_host(&vec![0u8; b.len()]).unwrap(); }
        }
        f.gpu.sync();
        p
    }

    struct BxOut { down: Vec<f32>, acc: Vec<f32>, bf: Vec<u16>, nonid: usize, nsub: usize }

    /// One arm over `chunks` (first_row, rows): each chunk is one grouped call. `accum` None runs
    /// `minicpm5_grouped_down_rows` (unsorted rows are read back); Some(pf5w) runs
    /// `minicpm5_grouped_accum` into one accumulator, offset per chunk.
    fn run_arm(f: &Fixture, c: &Case, name: &str, layout: Layout, chunks: &[(usize, usize)],
               accum: Option<bool>, seed: u64) -> BxOut {
        let gpu = &f.gpu;
        let plane = if layout == Layout::Resident { None } else { Some(make_plane(f, layout == Layout::SlotPerm)) };
        let mut s = seed ^ 0xA5A5;
        let wgt: Vec<f32> = (0..c.seq * N_USED).map(|_| rnd_unit(&mut s) * 0.1).collect();
        let sh: Vec<f32> = (0..c.seq * HIDDEN).map(|_| rnd_unit(&mut s) - 0.5).collect();
        let (wd, shd) = (h2d(gpu, &wgt), h2d(gpu, &sh));
        let acc = h2d(gpu, &vec![7.0f32; c.seq * HIDDEN]);
        let bf = h2d(gpu, &vec![0xBEEFu16; c.seq * HIDDEN]);
        let mut gs = Minicpm5GroupedScratch::default();
        let mut down = vec![0f32; if accum.is_none() { c.seq * N_USED * HIDDEN } else { 0 }];
        let (mut nonid, mut sub_i) = (0usize, 0u64);
        for &(t0, m) in chunks {
            let ids = &c.ids[t0 * N_USED..(t0 + m) * N_USED];
            let (ids_dev, dims, gate, up, dwn);
            if let Some(p) = &plane {
                // Distinct experts in first-seen order; slot = first-seen index (Slot) or a
                // seeded permutation entry (SlotPerm, new permutation per chunk).
                let mut seen: Vec<i32> = Vec::new();
                for &e in ids { if !seen.contains(&e) { seen.push(e); } }
                assert!(seen.len() <= BX_SLOTS, "{name} chunk {sub_i}: union {} > slots", seen.len());
                let mut slots: Vec<usize> = (0..BX_SLOTS).collect();
                if layout == Layout::SlotPerm {
                    let mut ps = (seed + sub_i).wrapping_mul(0x9E3779B97F4A7C15) ^ 0x1234_5678;
                    lcg(&mut ps);
                    for i in (1..BX_SLOTS).rev() {
                        let j = (lcg(&mut ps) >> 33) as usize % (i + 1);
                        slots.swap(i, j);
                    }
                    if (0..seen.len()).any(|j| slots[j] != j) { nonid += 1; }
                }
                for (j, &e) in seen.iter().enumerate() { copy_slot(f, p, slots[j], e as usize); }
                gpu.sync();
                let remap: Vec<i32> = ids.iter()
                    .map(|e| slots[seen.iter().position(|x| x == e).unwrap()] as i32).collect();
                ids_dev = h2d(gpu, &remap);
                dims = Mc5GroupedDims { n_experts: BX_SLOTS, ..f.dims };
                (gate, up, dwn) = (p.gate.as_ptr(), p.up.as_ptr(), p.down.as_ptr());
            } else {
                ids_dev = h2d(gpu, ids);
                dims = Mc5GroupedDims { ..f.dims };
                (gate, up, dwn) = (f.gate.as_ptr(), f.up.as_ptr(), f.down.as_ptr());
            }
            let normed = unsafe { c.normed.as_ptr().add(t0 * HIDDEN) };
            match accum {
                None => {
                    let p = minicpm5_grouped_down_rows(gate, up, dwn, &dims, &ids_dev, normed, &mut gs, m, gpu, true)
                        .expect("grouped arm")
                        .unwrap_or_else(|| panic!("{name} chunk {sub_i}: grouped arm returned None (-4)"));
                    gpu.sync();
                    assert_eq!(p, gs.down_rows.as_ref().unwrap().as_ptr());
                    // The scratch is grow-only: read the whole buffer, keep this chunk's rows.
                    let rows_buf = gs.down_rows.as_ref().unwrap();
                    let mut full = vec![0f32; rows_buf.len()];
                    rows_buf.copy_to_host(&mut full).unwrap();
                    down[t0 * N_USED * HIDDEN..(t0 + m) * N_USED * HIDDEN]
                        .copy_from_slice(&full[..m * N_USED * HIDDEN]);
                }
                Some(pf5w) => {
                    let done = unsafe {
                        minicpm5_grouped_accum(
                            gate, up, dwn, &dims, &ids_dev, normed, &mut gs, m, gpu,
                            wd.as_ptr().add(t0 * N_USED), shd.as_ptr().add(t0 * HIDDEN),
                            acc.as_mut_ptr().add(t0 * HIDDEN), bf.as_mut_ptr().add(t0 * HIDDEN), pf5w)
                    }.expect("grouped accum");
                    assert!(done, "{name} chunk {sub_i}: grouped accum returned unmet (-4)");
                    gpu.sync();
                }
            }
            let inp = gs.in_bf16.as_ref().unwrap().as_ptr() as usize;
            assert_eq!(inp % 64, 0, "{name} chunk {sub_i}: in_bf16 not 64-byte aligned");
            sub_i += 1;
        }
        gpu.sync();
        let (mut a, mut b) = (vec![0f32; c.seq * HIDDEN], vec![0u16; c.seq * HIDDEN]);
        if accum.is_some() {
            acc.copy_to_host(&mut a).unwrap();
            bf.copy_to_host(&mut b).unwrap();
        }
        BxOut { down, acc: a, bf: b, nonid, nsub: chunks.len() }
    }

    fn bx_diff32(a: &[f32], b: &[f32]) -> usize { a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() }
    fn bx_diff16(a: &[u16], b: &[u16]) -> usize { a.iter().zip(b).filter(|(x, y)| x != y).count() }

    /// Gate for one sequence. `perm` false: arms AD and AB; true: arm AB2 (LRU-permuted plane).
    fn bitexact_gate(f: &Fixture, c: &Case, perm: bool) {
        let seq = c.seq;
        let chunks = mc5_offload_split(&c.ids, N_USED, BX_SLOTS, 32).unwrap();
        assert!(chunks.iter().all(|&(_, m)| m <= 32));
        let whole = [(0usize, seq)];
        let seed = 0xB17E0000 + seq as u64;
        let a = run_arm(f, c, "A", Layout::Resident, &whole, None, seed);
        assert!(a.down.iter().any(|v| v.to_bits() != 0), "A down_rows all zero");
        let cos = cosine(&a.down, &chunk32_reference(f, c));
        assert!(cos > 0.999, "A vs chunk32 reference cosine {cos}");
        let rows = seq * N_USED;
        let mut bad: Vec<String> = Vec::new();
        let mut check = |arm: &str, pf: &str, mism: usize, rows: usize| {
            println!("BITEXACT-GATE arm={arm} seq={seq} pf5w={pf} mismatches={mism} rows={rows}");
            if mism != 0 { bad.push(format!("GATE-FAIL arm={arm} seq={seq} pf5w={pf} mismatches={mism}")); }
        };
        if !perm {
            let d = run_arm(f, c, "D", Layout::Resident, &chunks, None, seed);
            check("AD", "-", bx_diff32(&a.down, &d.down), rows);
        }
        let (lay, arm) = if perm { (Layout::SlotPerm, "AB2") } else { (Layout::Slot, "AB") };
        let b = run_arm(f, c, arm, lay, &chunks, None, seed);
        check(arm, "-", bx_diff32(&a.down, &b.down), rows);
        if perm {
            println!("BITEXACT-GATE-PERM seq={seq} subchunks={} nonidentity={}", b.nsub, b.nonid);
            assert!(b.nonid > 0, "slot permutation was a no-op");
        }
        for pf5w in [true, false] {
            let a2 = run_arm(f, c, "A", Layout::Resident, &whole, Some(pf5w), seed);
            let b2 = run_arm(f, c, arm, lay, &chunks, Some(pf5w), seed);
            check(arm, if pf5w { "1" } else { "0" },
                  bx_diff32(&a2.acc, &b2.acc) + bx_diff16(&a2.bf, &b2.bf), seq);
        }
        assert!(bad.is_empty(), "{}", bad.join("; "));
    }

    /// Serialize the GPU-heavy gate tests: parallel fixtures exhaust UMA alloc (AllocFailed / memcpy failed).
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
        L.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn minicpm5_grouped_rowgroup_bitexact_2048_skewed() {
        let _g = gpu_serial();
        let f = fixture();
        let ids = make_ids_skewed(2048, 0x2048);
        let mut cnt = vec![0usize; N_EXP];
        for &e in &ids { cnt[e as usize] += 1; }
        assert!(cnt.iter().filter(|&&n| n > 256).count() >= 3, "skew too weak: {:?}", &cnt[..4]);
        let c = case_ids(&f, ids, 2048, 0x2048);
        bitexact_gate(&f, &c, false);
    }

    #[test]
    fn minicpm5_grouped_rowgroup_bitexact_4096() {
        let _g = gpu_serial();
        let f = fixture();
        let c = case(&f, 4096, 0x4096);
        bitexact_gate(&f, &c, false);
    }

    #[test]
    fn minicpm5_grouped_rowgroup_bitexact_slotperm() {
        let _g = gpu_serial();
        let f = fixture();
        let c1 = case_ids(&f, make_ids_skewed(2048, 0x2048), 2048, 0x2048);
        let c2 = case(&f, 4096, 0x4096);
        bitexact_gate(&f, &c1, true);
        bitexact_gate(&f, &c2, true);
    }

    #[test]
    fn minicpm5_grouped_rowgroup_comparator_control() {
        let _g = gpu_serial();
        let f = fixture();
        let c = case(&f, 512, 0xC0DE);
        let chunks = [(0usize, 512usize)];
        let a = run_arm(&f, &c, "A", Layout::Resident, &chunks, None, 1);
        assert!(a.down.iter().any(|v| v.to_bits() != 0));
        let mut flipped = a.down.clone();
        flipped[5] = f32::from_bits(flipped[5].to_bits() ^ 1);
        let n = bx_diff32(&a.down, &flipped);
        println!("BITEXACT-GATE arm=AD seq=512 pf5w=- mismatches={n} rows={} (control)", 512 * N_USED);
        assert_eq!(n, 1, "positive control must count exactly one mismatch");
        assert_eq!(bx_diff16(&[1u16, 0, 0, 0], &[0u16; 4]), 1, "positive control (bf16)");
    }

    /// WP-BITEXACT2 U2: the host-ids form equals the device-ids form, byte for byte (seq 2048).
    #[test]
    fn minicpm5_offload_grouped_host_matches_dev() {
        let _g = gpu_serial();
        let f = fixture();
        let c = case(&f, 2048, 0x2048_0B);
        let mut gs_dev = Minicpm5GroupedScratch::default();
        let dev = grouped(&f, &c, &mut gs_dev);
        assert!(dev.iter().any(|v| v.to_bits() != 0), "device-form down_rows all zero");
        let mut gs_host = Minicpm5GroupedScratch::default();
        let p = minicpm5_grouped_down_rows_host(
            f.gate.as_ptr(), f.up.as_ptr(), f.down.as_ptr(), &f.dims,
            &c.ids, c.normed.as_ptr(), &mut gs_host, c.seq, &f.gpu, true)
            .expect("host form").expect("host form reported -4");
        f.gpu.sync();
        assert_eq!(p, gs_host.down_rows.as_ref().unwrap().as_ptr());
        let mut host = vec![0f32; c.seq * N_USED * HIDDEN];
        gs_host.down_rows.as_ref().unwrap().copy_to_host(&mut host).unwrap();
        assert_eq!(bx_diff32(&dev, &host), 0, "host-ids form differs from device-ids form");
        // Positive control: a flipped bit is counted.
        let mut flipped = host.clone();
        flipped[3] = f32::from_bits(flipped[3].to_bits() ^ 1);
        assert_eq!(bx_diff32(&dev, &flipped), 1);
    }

    /// Non-zero K-quant SOA planes (WP-PF4 U2): quant planes from lcg bytes, f16 scale planes
    /// (`d`, `dmin`) drawn in [1e-3, 1e-2] with low mantissa bits set (RT-40). Every plane is
    /// nrows*ncols bytes (more than any kernel reads); both paths read the same planes.
    fn kq_rand(
        arena: &mut laiath_kernels::gpu::DeviceArena, dtype: u32, nrows: usize, ncols: usize, seed: u64,
    ) -> Option<crate::model::weights::KQuantSoa> {
        use crate::model::weights::KQuantSoa;
        let n = nrows * ncols;
        let mut s = seed;
        let bytes = |arena: &mut laiath_kernels::gpu::DeviceArena, s: &mut u64| {
            let h: Vec<u8> = (0..n).map(|_| (lcg(s) >> 33) as u8).collect();
            let v = arena.alloc::<u8>(n).expect("arena alloc");
            v.copy_from_host(&h).expect("h2d");
            v
        };
        let f16s = |arena: &mut laiath_kernels::gpu::DeviceArena, s: &mut u64| {
            let mut h = Vec::with_capacity(n);
            while h.len() < n {
                let v = 1e-3 + rnd_unit(s) * 9e-3;
                let bits = half::f16::from_f32(v).to_bits() | 0x7;
                h.extend_from_slice(&bits.to_le_bytes());
            }
            h.truncate(n);
            let v = arena.alloc::<u8>(n).expect("arena alloc");
            v.copy_from_host(&h).expect("h2d");
            v
        };
        match dtype {
            12 => Some(KQuantSoa::Q4K {
                d: f16s(arena, &mut s), dmin: f16s(arena, &mut s),
                scales: bytes(arena, &mut s), qs: bytes(arena, &mut s),
            }),
            14 => Some(KQuantSoa::Q6K {
                ql: bytes(arena, &mut s), qh: bytes(arena, &mut s),
                scales: bytes(arena, &mut s), d: f16s(arena, &mut s),
            }),
            _ => panic!("kq_rand: dtype {dtype}"),
        }
    }

    /// WP-PF4 U2: `quant_matvec_mgrid_f32` equals the per-token `_no_onednn` loop bit for bit at
    /// every shexp / dense-down site shape, and every miss reason leaves the output untouched.
    #[test]
    fn minicpm5_grouped_shexp_mgrid_bitexact() {
        let _g = gpu_serial();
        use crate::model::utils::{mgrid_try, quant_matvec_batched_soa_kq_no_onednn, quant_matvec_mgrid_f32, MgridMiss, MgridSite};
        use crate::model::weights::KQuantSoa;
        let gpu = GpuDevice::init().expect("gpu");
        let mut arena = laiath_kernels::gpu::DeviceArena::new(&gpu, 1 << 28).expect("arena");
        // (site, dtype, nrows, ncols, sensitivity control)
        let rows: [(MgridSite, u32, usize, usize, bool); 5] = [
            (MgridSite::ShexpGate, 12, 512, 2048, true),
            (MgridSite::ShexpDown, 12, 2048, 512, true),
            (MgridSite::ShexpDown, 14, 2048, 512, true),
            (MgridSite::DenseDown, 14, 2048, 8192, false),
            (MgridSite::ShexpUp, 12, 512, 2048, false),
        ];
        let mut bad_total = 0usize;
        for (ri, &(site, dtype, nrows, ncols, sens)) in rows.iter().enumerate() {
            let kq = kq_rand(&mut arena, dtype, nrows, ncols, 0x9F40 + ri as u64);
            for m in [65usize, 512] {
                let mut s = 0x5EED ^ (ri as u64 * 131 + m as u64);
                let x: Vec<f32> = (0..m * ncols).map(|_| rnd_unit(&mut s) * 2.0 - 1.0).collect();
                let xin = h2d(&gpu, &x);
                let sent = vec![7.0f32; m * nrows];
                let out_a = h2d(&gpu, &sent);
                let out_b = h2d(&gpu, &sent);
                let ok = unsafe {
                    quant_matvec_mgrid_f32(site, dtype, &kq, xin.as_ptr(), out_a.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
                };
                assert!(ok, "mgrid helper missed site={site:?} dtype={dtype} m={m}");
                let rc = unsafe {
                    quant_matvec_batched_soa_kq_no_onednn(
                        dtype, std::ptr::null(), &None, &kq, xin.as_ptr(), out_b.as_mut_ptr(),
                        m as i32, nrows as i32, ncols as i32, &gpu)
                };
                assert_eq!(rc, 0, "per-token reference rc");
                gpu.sync();
                let mut ha = vec![0f32; m * nrows];
                let mut hb = vec![0f32; m * nrows];
                out_a.copy_to_host(&mut ha).unwrap();
                out_b.copy_to_host(&mut hb).unwrap();
                let bad = ha.iter().zip(&hb).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                println!("[mgrid-bitexact] site={site:?} dtype={dtype} {nrows}x{ncols} m={m}: differing floats {bad}/{}", ha.len());
                bad_total += bad;
                if sens && m == 65 {
                    // Sensitivity control: the same m=1 util on a 4-byte-offset input copy runs a
                    // different kernel order; it must differ from the aligned m=1 output.
                    let mut xo = vec![0f32; ncols + 1];
                    xo[1..].copy_from_slice(&x[..ncols]);
                    let xo_d = h2d(&gpu, &xo);
                    let o1 = h2d(&gpu, &vec![7.0f32; nrows]);
                    let o2 = h2d(&gpu, &vec![7.0f32; nrows]);
                    unsafe {
                        assert_eq!(quant_matvec_batched_soa_kq_no_onednn(
                            dtype, std::ptr::null(), &None, &kq, xin.as_ptr(), o1.as_mut_ptr(), 1, nrows as i32, ncols as i32, &gpu), 0);
                        assert_eq!(quant_matvec_batched_soa_kq_no_onednn(
                            dtype, std::ptr::null(), &None, &kq, xo_d.as_ptr().add(1), o2.as_mut_ptr(), 1, nrows as i32, ncols as i32, &gpu), 0);
                    }
                    gpu.sync();
                    let mut h1 = vec![0f32; nrows];
                    let mut h2 = vec![0f32; nrows];
                    o1.copy_to_host(&mut h1).unwrap();
                    o2.copy_to_host(&mut h2).unwrap();
                    let diff = h1.iter().zip(&h2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    println!("[mgrid-sensitivity] shape={nrows}x{ncols} dtype={dtype}: offset-vs-aligned m=1 differing floats {diff}");
                    if diff == 0 {
                        println!("SENSITIVITY-FAIL shape={nrows}x{ncols}");
                        panic!("SENSITIVITY-FAIL shape={nrows}x{ncols}");
                    }
                }
            }
        }
        assert_eq!(bad_total, 0, "m-grid output differs from the per-token loop");

        // Miss rows: reason and an untouched output buffer.
        let (nrows, ncols, m) = (512usize, 2048usize, 65usize);
        let kq4 = kq_rand(&mut arena, 12, nrows, ncols, 0xA1);
        let kq6 = kq_rand(&mut arena, 14, nrows, ncols, 0xA2);
        let x: Vec<f32> = (0..m * ncols).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect();
        let xin = h2d(&gpu, &x);
        let out = h2d(&gpu, &vec![7.0f32; m * nrows]);
        let cases: [(&str, u32, &Option<KQuantSoa>, usize, MgridMiss); 4] = [
            ("q8_0 dtype", 8, &kq4, m, MgridMiss::Dtype),
            ("kq_soa none", 12, &None, m, MgridMiss::KqSoa),
            ("q6k soa with dtype 12", 12, &kq6, m, MgridMiss::KqSoa),
            ("m=1", 12, &kq4, 1, MgridMiss::M),
        ];
        for (what, dtype, kq, mm, want) in cases {
            let r = unsafe {
                mgrid_try(MgridSite::ShexpGate, dtype, kq, xin.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32, mm as i32)
            };
            assert_eq!(r, Err(want), "miss row {what}");
            gpu.sync();
            let mut h = vec![0f32; m * nrows];
            out.copy_to_host(&mut h).unwrap();
            assert!(h.iter().all(|v| *v == 7.0), "miss row {what} wrote the output");
        }
    }

    /// S1P WP-PERF1 U1: the MiniCPM5 verify attention sites (m 2..=4) equal the per-token
    /// `_no_onednn` loop bit for bit; a q6k shape the m-grid kernel rejects misses with Rc(-2)
    /// and leaves the output untouched.
    #[test]
    fn minicpm5_verify_attn_mgrid_bitexact() {
        let _g = gpu_serial();
        use crate::model::utils::{mgrid_try, quant_matvec_batched_soa_kq_no_onednn, MgridMiss, MgridSite};
        let gpu = GpuDevice::init().expect("gpu");
        let mut arena = laiath_kernels::gpu::DeviceArena::new(&gpu, 1 << 28).expect("arena");
        let rows: [(MgridSite, u32, usize, usize); 6] = [
            (MgridSite::AttnQ, 12, 4096, 2048),
            (MgridSite::AttnGate, 12, 4096, 2048),
            (MgridSite::AttnK, 12, 256, 2048),
            (MgridSite::AttnV, 14, 256, 2048),
            (MgridSite::AttnV, 12, 256, 2048),
            (MgridSite::AttnO, 12, 2048, 4096),
        ];
        let mut bad_total = 0usize;
        for (ri, &(site, dtype, nrows, ncols)) in rows.iter().enumerate() {
            let kq = kq_rand(&mut arena, dtype, nrows, ncols, 0x5A10 + ri as u64);
            for m in [2usize, 3, 4] {
                let mut s = 0xA77E ^ (ri as u64 * 131 + m as u64);
                let x: Vec<f32> = (0..m * ncols).map(|_| rnd_unit(&mut s) * 2.0 - 1.0).collect();
                let xin = h2d(&gpu, &x);
                let sent = vec![7.0f32; m * nrows];
                let out_a = h2d(&gpu, &sent);
                let out_b = h2d(&gpu, &sent);
                let r = unsafe {
                    mgrid_try(site, dtype, &kq, xin.as_ptr(), out_a.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
                };
                assert_eq!(r, Ok(()), "mgrid missed site={site:?} dtype={dtype} m={m}");
                let rc = unsafe {
                    quant_matvec_batched_soa_kq_no_onednn(
                        dtype, std::ptr::null(), &None, &kq, xin.as_ptr(), out_b.as_mut_ptr(),
                        m as i32, nrows as i32, ncols as i32, &gpu)
                };
                assert_eq!(rc, 0, "per-token reference rc");
                gpu.sync();
                let mut ha = vec![0f32; m * nrows];
                let mut hb = vec![0f32; m * nrows];
                out_a.copy_to_host(&mut ha).unwrap();
                out_b.copy_to_host(&mut hb).unwrap();
                let bad = ha.iter().zip(&hb).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                println!("[verify-mgrid-bitexact] site={site:?} dtype={dtype} {nrows}x{ncols} m={m}: differing floats {bad}/{}", ha.len());
                bad_total += bad;
            }
        }
        assert_eq!(bad_total, 0, "verify m-grid output differs from the per-token loop");

        // q6k shape miss: the kernel rejects it (Rc(-2)) and writes nothing.
        let (nrows, ncols, m) = (4096usize, 2048usize, 4usize);
        let kq6 = kq_rand(&mut arena, 14, nrows, ncols, 0xB6);
        let x: Vec<f32> = (0..m * ncols).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect();
        let xin = h2d(&gpu, &x);
        let out = h2d(&gpu, &vec![7.0f32; m * nrows]);
        let r = unsafe {
            mgrid_try(MgridSite::AttnQ, 14, &kq6, xin.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
        };
        assert_eq!(r, Err(MgridMiss::Rc(-2)), "q6k 4096x2048 miss row");
        gpu.sync();
        let mut h = vec![0f32; m * nrows];
        out.copy_to_host(&mut h).unwrap();
        assert!(h.iter().all(|v| *v == 7.0), "q6k miss row wrote the output");
    }
}

#[cfg(test)]
mod pf5_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf5_off_parse_and_lines_cases() {
        assert!(!pf5_off_parse(None));
        assert!(pf5_off_parse(Some("1")));
        assert!(!pf5_off_parse(Some("0")));
        assert_eq!(pf5r_used_line(), "[prefill-router] pf5r used");
        assert_eq!(pf5r_fallback_line(-3), "[prefill-router] pf5r fallback rc=-3");
        assert_eq!(pf5r_off_line(), "[prefill-router] pf5r route=off reason=env");
        assert_eq!(pf5w_used_line(), "[prefill-wsum] pf5w used");
        assert_eq!(pf5w_fallback_line(-3), "[prefill-wsum] pf5w fallback rc=-3");
        assert_eq!(pf5w_off_line(), "[prefill-wsum] pf5w route=off reason=env");
        assert!(pf5r_used_line().starts_with("[prefill-router] pf5r used"));
        assert!(pf5w_used_line().starts_with("[prefill-wsum] pf5w used"));
        assert!(!pf5r_fallback_line(-3).starts_with("[prefill-router] pf5r used"));
        assert!(!pf5w_fallback_line(-3).starts_with("[prefill-wsum] pf5w used"));
    }
}
