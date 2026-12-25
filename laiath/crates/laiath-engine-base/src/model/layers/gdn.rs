// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// GDN (Gated DeltaNet) attention layer forward pass.
//
// This is the canonical GDN impl — extracted from forward.rs. Handles both
// prefill (multi-token) and decode (single-token).
//
// Data flow:
//   normed_hidden -> 4 parallel projections (QKV, alpha, beta, gate)
//   -> conv1d -> SiLU -> split/expand Q/K/V
//   -> gate compute + beta sigmoid
//   -> GDN recurrence
//   -> RMSNorm -> SwiGLU output gating -> output projection

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::GpuDevice;
#[cfg(feature = "sycl")]
use super::super::weights::GdnWeights;
#[cfg(feature = "sycl")]
use super::super::weights::ModelWeights;
#[cfg(feature = "sycl")]
use super::super::forward::{ScratchBuffers, quant_matvec, quant_matvec_batched};

#[cfg(feature = "sycl")]
use super::super::utils::{
    has_bf16_matvec, has_bf16_matvec_input, has_kquant_bf16io,
    quant_matvec_bf16, quant_matvec_bf16_m,
    quant_matvec_kquant_bf16io, quant_matvec_bf16io_kq_m,
    quant_matvec_bf16in_kq_m,
    quant_matvec_batched_soa_kq_bf16in,
    quant_matvec_batched_with_bf16_weight,
};
#[cfg(feature = "sycl")]
use super::super::bf16_act;

/// Download `n` elements of `Elem` (f32 or bf16-as-u16) from device to host
/// and widen to f32 (mirrors the byte-level trick in
/// `debug::trace_paged_k_bf16`), since `save_npy` only writes f32. Never
/// writes anything back to any device buffer, so it cannot alias/overrun a
/// donor allocation the way a device-side f32-staging write into a
/// bf16-sized scratch buffer would (see the ADR-007 Phase 4 GDN dump
/// corruption bug: writing f32 into a buffer overlay-aliased for bf16 is a
/// ~2x overrun that silently clobbers live carrier state).
///
/// Also does a cheap zero-check: if every widened element is exactly 0.0,
/// prints a loud stderr warning so a dead/corrupted dump can never pass as
/// clean silently.
#[cfg(feature = "sycl")]
fn gdn_dump_widen_f32<Elem: Copy>(
    ptr: *const Elem,
    n: usize,
    layer_idx: usize,
    name: &str,
) -> Option<Vec<f32>> {
    let elem_size = std::mem::size_of::<Elem>();
    let mut raw = vec![0u8; n * elem_size];
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(raw.as_mut_ptr(), ptr as *const u8, (n * elem_size) as i64)
    };
    if rc != 0 {
        eprintln!("[gdn-dump/{name}] L{layer_idx} d2h rc={rc}");
        return None;
    }
    let host: Vec<f32> = match elem_size {
        4 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        2 => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        _ => { eprintln!("[gdn-dump/{name}] unsupported elem_size={elem_size}"); return None; }
    };
    let max_abs = host.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if max_abs == 0.0 {
        eprintln!("[gdn-dump] WARNING: {name} for layer {layer_idx} is all-zero — dump is likely corrupted or the tensor was never populated");
    }
    Some(host)
}

/// ADR-007 Phase 4 bring-up (T2): dump the raw per-head Q/K/V arrays
/// immediately after the GDN split/expand step, gated on
/// `LAIATH_DUMP_GDN_RAW=<dir>`. Shape `[seq, n_v_heads, s_k]`. Generic over
/// `Elem` (f32 for the f32 prefill path, bf16-as-u16 for the bf16 prefill
/// path) — callers pass pointers to whichever buffers hold the live values
/// for the path that just ran; this function only ever reads device memory
/// (via `gdn_dump_widen_f32`'s d2h copy) and never stages/writes anything
/// into a device buffer, so it cannot alias/overrun another live tensor.
#[cfg(feature = "sycl")]
fn dump_gdn_raw<Elem: Copy>(
    gpu: &GpuDevice,
    q_ptr: *const Elem,
    k_ptr: *const Elem,
    v_ptr: *const Elem,
    seq_len: usize,
    n_v_heads: usize,
    s_k: usize,
    layer_idx: usize,
) {
    let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_GDN_RAW") else { return; };
    std::fs::create_dir_all(&dir).ok();
    gpu.sync();
    let n = seq_len * n_v_heads * s_k;
    let shape = [seq_len, n_v_heads, s_k];
    let dir = std::path::Path::new(&dir);
    if let Some(q) = gdn_dump_widen_f32(q_ptr, n, layer_idx, "q_exp") {
        crate::model::utils::save_npy(&dir.join(format!("layer_{layer_idx:02}_q_exp.npy")), &q, &shape);
    }
    if let Some(k) = gdn_dump_widen_f32(k_ptr, n, layer_idx, "k_exp") {
        crate::model::utils::save_npy(&dir.join(format!("layer_{layer_idx:02}_k_exp.npy")), &k, &shape);
    }
    if let Some(v) = gdn_dump_widen_f32(v_ptr, n, layer_idx, "v") {
        crate::model::utils::save_npy(&dir.join(format!("layer_{layer_idx:02}_v.npy")), &v, &shape);
    }
}

/// ADR-007 Phase 4 bring-up (L1/L2 bisection): dump a single GDN sub-stage
/// buffer (recurrence output / post-norm+SwiGLU output / gate) as an
/// `[seq_len, v_dim]` npy, gated on `LAIATH_DUMP_GDN_RAW=<dir>` (same dir as
/// `dump_gdn_raw`) and restricted to layers 0-2 to bound the fixture count.
/// Generic over `P::Elem` (f32 or bf16-as-u16).
#[cfg(feature = "sycl")]
fn dump_gdn_stage<Elem: Copy>(
    gpu: &GpuDevice,
    ptr: *const Elem,
    n: usize,
    seq_len: usize,
    v_dim: usize,
    layer_idx: usize,
    name: &str,
) {
    if layer_idx > 2 { return; }
    let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_GDN_RAW") else { return; };
    std::fs::create_dir_all(&dir).ok();
    gpu.sync();
    let Some(host) = gdn_dump_widen_f32(ptr, n, layer_idx, name) else { return; };
    let dir = std::path::Path::new(&dir);
    let shape = [seq_len, v_dim];
    crate::model::utils::save_npy(&dir.join(format!("layer_{layer_idx:02}_{name}.npy")), &host, &shape);
}

#[cfg(feature = "sycl")]
pub mod gdn_profile {
    //! Per-substage profiler for the prefill gdn_forward path.
    //! Enabled by env LAIATH_PROFILE_GDN_SUBSTEPS=1. Atomic counters so the
    //! caller can dump cumulative us across all GDN layers for one prefill.
    use std::sync::atomic::{AtomicU64, Ordering};

    pub struct Bucket { pub us: AtomicU64 }
    impl Bucket {
        pub const fn new() -> Self { Self { us: AtomicU64::new(0) } }
        pub fn add(&self, us: u64) { self.us.fetch_add(us, Ordering::Relaxed); }
        pub fn take(&self) -> u64 { self.us.swap(0, Ordering::Relaxed) }
    }

    pub static QKV_PROJ:     Bucket = Bucket::new();
    pub static ALPHA_PROJ:   Bucket = Bucket::new();
    pub static BETA_PROJ:    Bucket = Bucket::new();
    pub static GATE_PROJ:    Bucket = Bucket::new();
    pub static TRANSPOSE:    Bucket = Bucket::new();
    pub static CONV1D:       Bucket = Bucket::new();
    pub static SILU:         Bucket = Bucket::new();
    pub static SPLIT_EXPAND: Bucket = Bucket::new();
    pub static POST_ALPHA_GATE: Bucket = Bucket::new();
    pub static POST_BETA_SIG:   Bucket = Bucket::new();
    pub static POST_RECURRENCE: Bucket = Bucket::new();
    pub static POST_RMSNORM:    Bucket = Bucket::new();
    pub static POST_SWIGLU:     Bucket = Bucket::new();
    pub static OUT_PROJ:        Bucket = Bucket::new();

    pub fn enabled() -> bool {
        laiath_diag::diag_env!("LAIATH_PROFILE_GDN_SUBSTEPS").map(|v| v == "1").unwrap_or(false)
    }

    pub fn reset_all() {
        for b in [&QKV_PROJ, &ALPHA_PROJ, &BETA_PROJ, &GATE_PROJ,
                  &TRANSPOSE, &CONV1D, &SILU, &SPLIT_EXPAND,
                  &POST_ALPHA_GATE, &POST_BETA_SIG, &POST_RECURRENCE,
                  &POST_RMSNORM, &POST_SWIGLU, &OUT_PROJ] {
            b.take();
        }
    }

    pub fn dump(n_gdn_layers: u64) {
        let n = n_gdn_layers.max(1);
        let mean = |b: &Bucket| b.us.load(Ordering::Relaxed) as f64 / n as f64 / 1e3;
        let sum  = |b: &Bucket| b.us.load(Ordering::Relaxed) as f64 / 1e6;
        eprintln!("[PROFILE_GDN_SUBSTEPS] across {} GDN layers (sum / mean-per-layer):", n);
        let rows: [(&str, &Bucket); 14] = [
            ("1. QKV proj            ", &QKV_PROJ),
            ("2. alpha proj          ", &ALPHA_PROJ),
            ("3. beta proj           ", &BETA_PROJ),
            ("4. gate proj           ", &GATE_PROJ),
            ("5. transpose seq->chf  ", &TRANSPOSE),
            ("6. conv1d depthwise    ", &CONV1D),
            ("7. SiLU in-place       ", &SILU),
            ("8. qkv_split_expand_seq", &SPLIT_EXPAND),
            ("9a. post alpha-gate    ", &POST_ALPHA_GATE),
            ("9b. post beta-sigmoid  ", &POST_BETA_SIG),
            ("9c. GDN recurrent scan ", &POST_RECURRENCE),
            ("9d. GDN RMSNorm        ", &POST_RMSNORM),
            ("9e. SwiGLU gating      ", &POST_SWIGLU),
            ("10. output proj        ", &OUT_PROJ),
        ];
        let mut total = 0.0f64;
        for (name, b) in rows.iter() {
            let s = sum(b); let m = mean(b);
            total += s;
            eprintln!("  {name}: {:>7.3}s  /  {:7.2} ms", s, m);
        }
        eprintln!("  --- GDN sub-step sum     : {:>7.3}s", total);
    }
}

/// qwen4exp prefill: IQ4_NL / IQ3_S / IQ4_XS projections at chunk m go through the batched
/// `quant_matvec_batched` (oneDNN GEMM arm) instead of the per-token loop that
/// `quant_matvec_batched_soa_kq` falls into for IQ dtypes (WP3b, hotspots P1/P5).
#[inline]
pub(crate) fn iq_gemm_route_arch(
    arch: crate::model::config::ModelArch,
    dtype: u32,
    m: usize,
) -> bool {
    arch == crate::model::config::ModelArch::Qwen4Exp
        && crate::model::utils::iq_arm_take(
            dtype,
            m as i32,
            crate::model::utils::iq_grain_for(arch),
        )
}

#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn iq_gemm_route(weights: &ModelWeights, dtype: u32, m: usize) -> bool {
    iq_gemm_route_arch(weights.config.arch_tag(), dtype, m)
}

#[cfg(test)]
mod tests {
    use super::iq_gemm_route_arch;
    use crate::model::config::ModelArch;
    use crate::model::utils::{iq_grain_for, IQ_GEMM_GRAIN};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn iq_gemm_route_arch_grain() {
        for d in [20u32, 21, 23] {
            for m in [2usize, 33, 2048] {
                assert!(iq_gemm_route_arch(ModelArch::Qwen4Exp, d, m), "d={d} m={m}");
            }
            assert!(!iq_gemm_route_arch(ModelArch::Qwen4Exp, d, 1), "d={d} m=1");
        }
        for d in [30u32, 14, 8] {
            assert!(!iq_gemm_route_arch(ModelArch::Qwen4Exp, d, 2), "d={d}");
        }
        assert!(!iq_gemm_route_arch(ModelArch::Qwen35Moe, 23, 2));
        assert_eq!(iq_grain_for(ModelArch::Qwen4Exp), IQ_GEMM_GRAIN);
        assert_eq!(iq_grain_for(ModelArch::Qwen35Moe), 0);
    }
}

/// `prism.hadamard.gdn_v_grouped` of the loaded model (the `ssm_out` input permutation flag).
#[cfg(feature = "sycl")]
fn h_grouped(weights: &ModelWeights) -> bool {
    weights.config.hadamard.as_ref().map_or(false, |h| h.gdn_v_grouped)
}

/// 12-10 S1 item D1 gate: the fused GDN rms_norm + swiglu + grouped ssm_out rotate runs on
/// the plain prefill route (m > 64, not row-invariant multi-m) of a rotated, `gdn_v_grouped`
/// model with a `v_dim` sign vector and the kernel's perm shape (hd 128, hd*nk*rep = v_dim),
/// and only while no debug reader of the skipped `gdn_out` is on (LAIATH_LAYER_TRACE,
/// LAIATH_DUMP_GDN_RAW). `LAIATH_FUSED_GDN_OUT=0` disables it (A/B timing escape hatch).
#[cfg(feature = "sycl")]
fn gdn_out_fold_on(weights: &ModelWeights, seq_len: usize, v_dim: usize, s_v: usize, n_qk: usize, n_v: usize) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| {
        std::env::var("LAIATH_FUSED_GDN_OUT").map(|v| v == "0").unwrap_or(false)
            || laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() == Some("1")
            || laiath_diag::diag_env!("LAIATH_DUMP_GDN_RAW").is_ok()
    });
    !off
        && seq_len > 64
        && !crate::model::utils::row_invariant_multi_m()
        && h_grouped(weights)
        && s_v == 128
        && n_qk > 0
        && n_v % n_qk == 0
        && s_v * n_v == v_dim
        && weights.hadamard.as_ref().is_some_and(|h| h.signs_for(v_dim).is_some())
}

#[cfg(feature = "sycl")]
pub(crate) fn gdn_forward(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
    conv_state: Option<&mut [f32]>,
    gpu_resident_state: bool,
    // P2.1-b-tail (2026-05-08): when true, the batched conv1d branch
    // (seq_len > 1) uses `laiath_conv1d_depthwise_with_state`, reading
    // the last `kernel_size-1` history taps from `buf.conv_state_gpu`
    // and writing the new suffix tail back at the end. Required for
    // radix-hit suffix replay (`prefill_from_pos`) to produce a
    // continuation of the entry's pre-snapshot conv history. All other
    // callers (cold prefill, MTP verify, decode fallback) pass `false`
    // to preserve the legacy zero-pad behavior.
    use_conv_history: bool,
    // bf16 main4 residual carrier: when true, the bf16-prefill o_proj skips its
    // bf16→f32 sync_from_bf16(attn_out) because the caller's residual add reads
    // attn_out_bf16 directly. Set only by prefill_from_pos under the residual
    // gate; all other callers pass false (they consume f32 attn_out).
    skip_attn_out_f32_sync: bool,
    // Liveness signal for `buf.scratch_bf16`: true iff the caller actually
    // populated the bf16 shadow (via bf16_act::sync_to_bf16 or an equivalent
    // bf16-out RMSNorm) for THIS call's normed input, as opposed to the
    // shadow buffer merely being *allocated* (`.is_some()`) but stale/zeroed.
    // `bf16_prefill_ok` below ANDs this in so a caller that skips the sync
    // (e.g. a bring-up path that never wired it) falls back to the f32 GDN
    // path instead of silently reading zeros. Callers that sync scratch_bf16
    // immediately before this call pass true; callers that don't must pass
    // false.
    scratch_bf16_live: bool,
) -> Result<(), anyhow::Error> {
    // normed_hidden is in buf.scratch (written by RMSNorm in the caller)
    // Extract raw pointer before any mutable borrows — safe because GPU pointers don't alias.
    let normed_ptr = buf.scratch.as_ptr();

    // Reset the bf16-prefill signal: only the bf16 prefill branch below sets it
    // true (when it populates conv_state_new itself). Every f32 / decode path
    // leaves it false so the cold-prefill caller runs its normal f32 save.
    #[cfg(feature = "sycl")]
    crate::model::forward::qwen::phase_state::set_gdn_bf16_prefill_ran(false);
    // Same reset for the fused f32 prep signal (set only by the forward/no-state
    // branch below when the fused kernel wrote conv_state_new itself).
    #[cfg(feature = "sycl")]
    crate::model::forward::qwen::phase_state::set_gdn_prep_fused_saved_conv(false);

    use laiath_kernels::elementwise;

    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();

    // === BF16 GDN decode path (int4-pure only) ===
    // When all bf16 shadow buffers exist and the layer dtype supports bf16,
    // use native bf16 kernels for ALL internal GDN ops. This eliminates the
    // f32<->bf16 conversion overhead and halves activation bandwidth.
    #[cfg(feature = "sycl")]
    {
        use laiath_kernels::elementwise_q4_0 as elementwise_q4;

        let use_bf16_gdn = buf.qkv_bf16.is_some()
            && gdn.attn_qkv_dtype == 2
            && gpu_resident_state
            && seq_len == 1;

        if use_bf16_gdn {
            // bf16 shadow buffers guaranteed to be Some by the guard above.
            // Capture raw pointers for the projection code that stays inline.
            // Steps 5-11 (conv/split/gate/sigmoid/recurrence/norm/swiglu) access
            // bf16 buffers via the GdnPrecision trait — no refs held across those
            // calls, avoiding borrow conflicts with &mut buf.
            let scratch_bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
            let qkv_bf16_ptr = buf.qkv_bf16.as_ref().unwrap().as_mut_ptr();
            let alpha_bf16_ptr = buf.alpha_bf16.as_ref().unwrap().as_mut_ptr();
            let beta_bf16_ptr = buf.beta_bf16.as_ref().unwrap().as_mut_ptr();
            let gate_bf16_ptr = buf.gate_bf16.as_ref().unwrap().as_mut_ptr();

            // 1-4. QKV / gate / alpha / beta projections.
            //
            // Fast path: when all 4 projections are Q4_0 SOA (the Q4_0-pure Qwen3.6
            // model), dispatch all 4 as a single fused kernel launch. This eliminates
            // 3 kernel launch overheads and keeps the shared bf16 input (~4KB at
            // hidden_size=2048) L1-cached across the entire 12352-row workload.
            //
            // Fallback: when any projection is not Q4_0 SOA (e.g. Qwen3.5 with
            // mixed F32 alpha/beta), run the 4 kernels separately. Behavior is
            // identical to the pre-fusion path.
            #[allow(clippy::let_and_return)]
            let all_q4_0_soa = std::env::var("LAIATH_GDN_FUSED_4PROJ")
                .map(|v| v == "1")
                .unwrap_or(false)
                && gdn.attn_qkv_dtype == 2 && gdn.attn_qkv_soa.is_some()
                && gdn.attn_gate_dtype == 2 && gdn.attn_gate_soa.is_some()
                && gdn.ssm_alpha_dtype == 2 && gdn.ssm_alpha_soa.is_some()
                && gdn.ssm_beta_dtype == 2 && gdn.ssm_beta_soa.is_some();

            if all_q4_0_soa {
                // Safety: *_soa.is_some() checked above.
                let (qkv_sc,   qkv_qs)   = gdn.attn_qkv_soa.as_ref().unwrap();
                let (gate_sc,  gate_qs)  = gdn.attn_gate_soa.as_ref().unwrap();
                let (alpha_sc, alpha_qs) = gdn.ssm_alpha_soa.as_ref().unwrap();
                let (beta_sc,  beta_qs)  = gdn.ssm_beta_soa.as_ref().unwrap();
                let rc = unsafe {
                    elementwise_q4::laiath_fused_gdn_4proj_q4_0_bf16(
                        qkv_sc.as_ptr(),   qkv_qs.as_ptr(),   qkv_dim as i32,     qkv_bf16_ptr,
                        gate_sc.as_ptr(),  gate_qs.as_ptr(),  v_dim as i32,       gate_bf16_ptr,
                        alpha_sc.as_ptr(), alpha_qs.as_ptr(), n_v_heads as i32,   alpha_bf16_ptr,
                        beta_sc.as_ptr(),  beta_qs.as_ptr(),  n_v_heads as i32,   beta_bf16_ptr,
                        scratch_bf16_ptr,  hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("GDN bf16 fused 4-projection failed")); }
            } else {
                // 1. QKV projection: scratch_bf16 -> qkv_bf16 (bf16 in, bf16 out)
                let rc = unsafe {
                    quant_matvec_bf16(gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa,
                        scratch_bf16_ptr, qkv_bf16_ptr, qkv_dim as i32, hidden_size as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("GDN bf16 QKV projection failed")); }

                // 2+3. Alpha + Beta projections.
                // T6-β: fused f32-weight α+β path. On Qwen3.6 both ssm_alpha
                // and ssm_beta are f32 (dtype=0) at [n_v_heads, hidden_size],
                // so one kernel launch handles both with shared bf16 input
                // and separate weight / output pointers. Falls back to the
                // per-projection loops when either dtype differs.
                let ab_fused_ok = gdn.ssm_alpha_dtype == 0 && gdn.ssm_beta_dtype == 0;
                let rc = if ab_fused_ok {
                    unsafe {
                        elementwise_q4::laiath_matvec_f32w_bf16io_m_ab_fused1(
                            gdn.ssm_alpha.as_ptr() as *const f32,
                            gdn.ssm_beta.as_ptr()  as *const f32,
                            scratch_bf16_ptr,
                            alpha_bf16_ptr, beta_bf16_ptr,
                            n_v_heads as i32, hidden_size as i32, 1,
                        )
                    }
                } else {
                    // Fallback: per-projection dispatch (same as pre-T6-β).
                    let rc_a = if gdn.ssm_alpha_dtype == 0 {
                        unsafe {
                            elementwise_q4::laiath_matvec_f32w_bf16io(
                                gdn.ssm_alpha.as_ptr() as *const f32, scratch_bf16_ptr,
                                alpha_bf16_ptr,
                                n_v_heads as i32, hidden_size as i32,
                            )
                        }
                    } else if has_bf16_matvec(gdn.ssm_alpha_dtype) {
                        unsafe {
                            quant_matvec_bf16(gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa,
                                scratch_bf16_ptr, alpha_bf16_ptr,
                                n_v_heads as i32, hidden_size as i32)
                        }
                    } else {
                        let rc = unsafe {
                            quant_matvec(gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa,
                                normed_ptr, buf.alpha.as_mut_ptr(), n_v_heads as i32, hidden_size as i32)
                        };
                        if rc == 0 {
                            let ab = buf.alpha_bf16.as_ref().unwrap();
                            bf16_act::f32_to_bf16(&buf.alpha, ab, seq_len * n_v_heads);
                        }
                        rc
                    };
                    if rc_a != 0 { return Err(anyhow::anyhow!("GDN bf16 alpha projection failed")); }

                    let rc_b = if gdn.ssm_beta_dtype == 0 {
                        unsafe {
                            elementwise_q4::laiath_matvec_f32w_bf16io(
                                gdn.ssm_beta.as_ptr() as *const f32, scratch_bf16_ptr,
                                beta_bf16_ptr,
                                n_v_heads as i32, hidden_size as i32,
                            )
                        }
                    } else if has_bf16_matvec(gdn.ssm_beta_dtype) {
                        unsafe {
                            quant_matvec_bf16(gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa,
                                scratch_bf16_ptr, beta_bf16_ptr,
                                n_v_heads as i32, hidden_size as i32)
                        }
                    } else {
                        let rc = unsafe {
                            quant_matvec(gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa,
                                normed_ptr, buf.beta.as_mut_ptr(), n_v_heads as i32, hidden_size as i32)
                        };
                        if rc == 0 {
                            let bb = buf.beta_bf16.as_ref().unwrap();
                            bf16_act::f32_to_bf16(&buf.beta, bb, seq_len * n_v_heads);
                        }
                        rc
                    };
                    rc_b
                };
                if rc != 0 { return Err(anyhow::anyhow!("GDN bf16 alpha+beta projection failed")); }

                // 4. Gate projection: Q4_0 dtype -> bf16 matvec (scratch_bf16 -> gate_bf16)
                let rc = if has_bf16_matvec(gdn.attn_gate_dtype) {
                    unsafe {
                        quant_matvec_bf16(gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa,
                            scratch_bf16_ptr, gate_bf16_ptr, v_dim as i32, hidden_size as i32)
                    }
                } else {
                    // Fallback: f32 matvec + convert
                    let rc = unsafe {
                        quant_matvec(gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa,
                            normed_ptr, buf.gate.as_mut_ptr(), v_dim as i32, hidden_size as i32)
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("GDN bf16 gate projection (f32) failed")); }
                    let gb = buf.gate_bf16.as_ref().unwrap();
                    bf16_act::f32_to_bf16(&buf.gate, gb, v_dim);
                    0
                };
                if rc != 0 { return Err(anyhow::anyhow!("GDN bf16 gate projection failed")); }
            }

            // BARRIER: all 4 projections must complete before conv1d/gate/sigmoid

            // 5-6. Conv1d decode + QKV split+expand (bf16) via shared pipeline.
            {
                use super::precision::Bf16;
                gdn_conv_decode::<Bf16>(gdn, buf, n_qk_heads, n_v_heads, s_k, qkv_dim)?;
            }

            // 7-11. Gate/sigmoid/recurrence/norm/swiglu (bf16) via shared pipeline.
            // f32 recurrent carrier: this legacy decode path carries the live
            // GDN state in the f32 `buf.gdn_state` (swapped from gc.gdn_states /
            // copied from host), so prefer the f32-state kernel — no per-token
            // bf16 truncation of the [128,128] accumulator.
            {
                use super::precision::Bf16;
                gdn_post_conv::<Bf16>(gdn, buf, seq_len, n_qk_heads, n_v_heads, s_k, s_v, v_dim, layer_idx, None, None, true, gpu, false, false)?;
            }

            // 12. Output projection: bf16->bf16 when Q4_0 SOA, else bf16in->f32 + sync.
            if has_bf16_matvec(gdn.ssm_out_dtype) {
                let gdn_out_bf16 = buf.gdn_out_bf16.as_ref().unwrap();
                let attn_out_bf16_buf = buf.attn_out_bf16.as_ref().unwrap();
                let rc = unsafe {
                    quant_matvec_bf16(gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                        gdn_out_bf16.as_ptr(), attn_out_bf16_buf.as_mut_ptr(),
                        hidden_size as i32, v_dim as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("GDN bf16 output projection failed")); }
                // First layer (layer_idx==0): the caller's residual add uses f32
                // because bf16_hidden_valid hasn't been set yet. Sync back.
                if layer_idx == 0 {
                    bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, hidden_size);
                }
            } else {
                let gdn_out_bf16 = buf.gdn_out_bf16.as_ref().unwrap();
                bf16_act::bf16_to_f32(gdn_out_bf16, &buf.gdn_out, v_dim);
                let rc = unsafe {
                    quant_matvec(gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                        buf.gdn_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                        hidden_size as i32, v_dim as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("GDN bf16 output projection failed")); }
                bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden_size);
            }

            return Ok(());
        }
    }
    // === End BF16 GDN decode path ===

    // === BF16 GDN PREFILL path (seq_len > 1) ===
    // Routes the prefill conv-chain + projections through bf16 so the GDN
    // activation donors can be sized at bf16 width (alloc_soa). Gated
    // LAIATH_GDN_PREFILL_BF16 (default OFF); =1 → bf16 GDN prefill.
    //
    // DEFAULT OFF — two reasons:
    //  1. KERNEL BLOCKER (routes to kernel-design-impl): the WIP bf16 seq>1
    //     conv-chain kernels (laiath_esimd_transpose_seq_chfirst_bf16 /
    //     _qkv_split_expand_seq_bf16, both with a 64-element SLM/EPT fast path)
    //     produce NaN for seq_len > 64 while being correct (~5e-3 vs f32) for
    //     seq_len <= 64. Verified: prompt_len=24 → parity 5.4e-3 PASS;
    //     prompt_len=117/413 → attn_out all-NaN from L0. The conv1d/silu
    //     (no tiling) are fine; the transpose/split 64-tile fast path is the
    //     suspect. Until fixed, =1 is unsafe for real prefills (seq>64).
    //  2. Even once the kernel is fixed, Stage-1-alone is net-negative
    //     (+94MB / +24% prefill at 32K) because the f32 donors are NOT yet
    //     resized to bf16 width (needs Stage 3 alloc_soa + Stage 2 FA bf16 to
    //     un-pin them) AND it adds per-chunk f32<->bf16 state round-trips.
    //
    // The wiring here is verified correct at seq<=64 (the f32-out + sync_to_bf16
    // projection path; bf16-out oneDNN FFIs are themselves buggy and gated
    // behind LAIATH_GDN_PREFILL_BF16OUT=1 — see step 1/2). Kept default-OFF so
    // the tree is byte-identical to the f32 path until the kernel fix + full
    // bf16 prefill rearchitecture (GDN+FA+residual+alloc_soa+MTP) is measured
    // ≤500MB with parity. Set =1 (+ a kernel fix) to exercise the bf16 path.
    #[cfg(feature = "sycl")]
    {
        let gate_on = std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0");
        let kernel_size = gdn_cfg.conv_kernel;
        let conv_pad = kernel_size - 1;
        // Conv branch this call would take in the f32 path below. The f32
        // `else` forward path (gdn.rs ~647) is selected only when
        // conv_state.is_none() (all conv_state.is_some() cases are caught by
        // the earlier branches) AND not the seq==1 decode case. Inside it the
        // f32 path further branches on use_conv_history (zero-pad vs
        // device-state) — and on a SHORT use_conv_history window (seq<conv_pad)
        // it takes a CPU host fallback. We bf16-handle:
        //   * forward / zero-pad: conv_state.none, !use_conv_history, seq>1
        //   * device-state replay: conv_state.none, use_conv_history, seq>=conv_pad
        // The short replay window (use_conv_history && seq<conv_pad) is rare
        // (radix divergence of 1-2 tokens) and stays on the f32 CPU fallback.
        let is_forward_nostate = conv_state.is_none()
            && seq_len > 1
            && !use_conv_history;
        let is_history_replay = conv_state.is_none()
            && gpu_resident_state
            && use_conv_history
            && seq_len >= conv_pad
            && seq_len > 1;
        let conv_branch_ok = is_forward_nostate || is_history_replay;

        let bf16_prefill_ok = gate_on
            && seq_len > 1
            && scratch_bf16_live
            && buf.qkv_bf16.is_some()
            && buf.qkv_conv_bf16.is_some()
            && buf.scratch_bf16.is_some()
            && buf.gate_bf16.is_some()
            && buf.alpha_bf16.is_some()
            && buf.beta_bf16.is_some()
            && buf.q_expanded_bf16.is_some()
            && buf.k_expanded_bf16.is_some()
            && buf.gdn_out_bf16.is_some()
            && buf.attn_out_bf16.is_some()
            && buf.gdn_state_bf16.is_some()
            && buf.conv_state_gpu_bf16.is_some()
            // projections must have a bf16-out dispatch (K-quant/Q8_0 via kq_soa)
            && has_kquant_bf16io(gdn.attn_qkv_dtype, &gdn.attn_qkv_kq_soa)
            && has_kquant_bf16io(gdn.attn_gate_dtype, &gdn.attn_gate_kq_soa)
            // alpha/beta must be f32 raw weights (Qwen3.6) for the f32w_bf16io_m path
            && gdn.ssm_alpha_dtype == 0
            && gdn.ssm_beta_dtype == 0
            && conv_branch_ok;

        if bf16_prefill_ok {
            // need_qkv_conv_f32: the f32 qkv_conv (pre-conv channels-first) is
            // only read by the caller's `laiath_gdn_save_conv_state` to seed
            // decode conv history — and ONLY when the caller is NOT using a
            // resident gpu_cache (gpu_resident_state == false: prefill_with_cache,
            // and prefill_from_pos's gpu_cache.is_none() sub-path). With a
            // resident cache (the 32K chunked path, gpu_resident_state == true),
            // the conv tail is carried IN-KERNEL via conv_state_gpu's writeback,
            // so the f32 qkv_conv is never read. Gating the
            // `qkv_conv_bf16 → qkv_conv` reconstruction on this flag removes a
            // seq*qkv_dim (=33M elem at 4096) f32 conversion PER GDN-layer PER
            // chunk (240 calls / 8-chunk 32K) — the dominant TTFT regression.
            let need_qkv_conv_f32 = !gpu_resident_state;
            // Stage A: bf16 GDN state carrier. Active only on the resident-cache
            // chunked path (gpu_resident_state) where the caller (prefill_from_pos)
            // swaps the per-session bf16 state (gc.gdn_states_bf16 /
            // gdn_conv_states_bf16) into buf.gdn_state_bf16 / conv_state_gpu_bf16
            // and syncs bf16→f32 once per layer for snapshot validity. When the
            // caller does NOT do the bf16 swap (env opt-out), the helper keeps the
            // f32-carrier round-trips. Default ON; opt out LAIATH_GDN_BF16_STATE=0.
            let state_carrier_is_bf16 = gpu_resident_state
                && std::env::var("LAIATH_GDN_BF16_STATE").ok().as_deref() == Some("1");
            gdn_forward_prefill_bf16(
                gdn, buf, seq_len, n_qk_heads, n_v_heads, s_k, s_v,
                qkv_dim, v_dim, hidden_size, kernel_size, layer_idx,
                is_history_replay, need_qkv_conv_f32, state_carrier_is_bf16,
                skip_attn_out_f32_sync, gpu,
            )?;
            // Signal that the bf16 GDN prefill path ran for this layer. Two
            // consumers: (1) the cold-prefill caller (prefill_with_cache), which
            // uses it to SKIP its f32 conv save because the bf16 path already
            // populated conv_state_new via save_conv_state_bf16 — valid because
            // that caller always runs with need_qkv_conv_f32 == true (gpu_resident
            // _state == false), so bf16-ran implies conv_state_new was populated;
            // (2) the chunked resident caller (prefill_from_pos), whose bf16
            // residual carrier reads attn_out_bf16 (the live producer) only when
            // this bf16 path ran — else attn_out_bf16 is stale and it falls back
            // to the f32 attn_out. Reporting the raw "bf16 ran" fact (true here,
            // reset false at entry / on the f32 path) serves both without
            // conflating in the need_qkv_conv_f32 flag.
            crate::model::forward::qwen::phase_state::set_gdn_bf16_prefill_ran(true);
            return Ok(());
        }
    }
    // === End BF16 GDN PREFILL path ===

    // === Out-of-order queue: submit independent projections in parallel ===
    // All read from normed (scratch), write to different buffers → no dependency.
    let prof = gdn_profile::enabled();

    // Qwen4Moe chunked prefill: stage the normed input to bf16 ONCE (RNE, laiath_esimd_f32_to_bf16_copy) for
    // the four input projections. Their f32-input oneDNN arm (m > 64, Q8_0 / K-quant SOA) stages the same RNE
    // bf16 copy internally per call and runs the same primitive as the bf16-input arm, so this only removes 3
    // of the 4 staging passes; numerics are unchanged. LAIATH_GDN_CHUNKED_STAGE1=0 -> per-projection staging.
    let scratch_bf16_live = scratch_bf16_live || {
        let stage1 = gdn_chunked_q4m_ok(weights, seq_len, conv_state.is_none(), gpu_resident_state, use_conv_history,
                                        n_qk_heads, n_v_heads, s_k, s_v, gdn_cfg.conv_kernel)
            && seq_len > 64
            && buf.scratch_bf16.is_some()
            && gdn.attn_qkv_kq_soa.is_some() && gdn.attn_gate_kq_soa.is_some()
            && gdn.ssm_alpha_kq_soa.is_some() && gdn.ssm_beta_kq_soa.is_some()
            && std::env::var("LAIATH_GDN_CHUNKED_STAGE1").ok().as_deref() != Some("0");
        // The qwen4moe prefill hc mix may already have written the same RNE bf16 copy (`scratch_bf16_fresh`).
        let fresh = std::mem::replace(&mut buf.scratch_bf16_fresh, false);
        if stage1 && !fresh {
            bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, seq_len * hidden_size);
        }
        stage1
    };
    buf.scratch_bf16_fresh = false;

    // 1. QKV projection — dtype-aware (Qwen3.5: Q8_0 SOA path; Qwen3.6: Q6_K packed path).
    // int4-pure: prefer SOA bf16-in routing when kq_soa is populated and
    // bf16 activations are on (buf.scratch is already bf16-rounded via
    // `bf16_act::maybe_roundtrip`, so f32→bf16 repack is lossless).
    // Round-19A.2: pass scratch_bf16 (post-attn-norm bf16 shadow) so the
    // oneDNN GEMM uses the bf16-input variant — saves the per-call
    // f32→bf16 staging inside the FFI. Same shadow is consumed by
    // alpha/beta below (Round-17 wiring).
    // Only a LIVE shadow (caller synced it for this call's normed input) may be
    // read; an allocated-but-stale shadow falls back to the f32-in arms.
    let scratch_bf16_qkv = buf.scratch_bf16.as_ref().filter(|_| scratch_bf16_live).map(|b| b.as_ptr() as *const u16);
    // C-ROT: attn_qkv + attn_gate share one rotated copy of the attn-norm output (R5120);
    // ssm_alpha / ssm_beta keep reading the unrotated `normed_ptr`. A dtype-143 weight has
    // no bf16-input arm, so these `_bf16in` sites read this f32 `input` (C-K2 / RT-44).
    let rot_in_ptr = match weights.hadamard.as_ref() {
        Some(h) => super::dense_mlp::rotate_into_scratch(h, buf, normed_ptr, seq_len, hidden_size, None, gpu)?,
        None => normed_ptr,
    };
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = unsafe {
        if iq_gemm_route(weights, gdn.attn_qkv_dtype, seq_len) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa,
                rot_in_ptr, buf.qkv.as_mut_ptr(),
                seq_len as i32, qkv_dim as i32, hidden_size as i32,
                crate::model::utils::iq_grain_for(weights.config.arch_tag()))
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(),
                &gdn.attn_qkv_soa, &gdn.attn_qkv_kq_soa,
                scratch_bf16_qkv,
                rot_in_ptr, buf.qkv.as_mut_ptr(),
                seq_len as i32, qkv_dim as i32, hidden_size as i32, gpu,
                crate::model::utils::iq_grain_for(weights.config.arch_tag()))
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN QKV projection failed")); }
    if prof { gpu.sync(); gdn_profile::QKV_PROJ.add(t0.unwrap().elapsed().as_micros() as u64); }
    if laiath_diag::diag_env!("LAIATH_DBG_NANCHECK").is_ok() {
        gpu.sync();
        let mut h = vec![0.0f32; seq_len * qkv_dim];
        buf.qkv.copy_to_host(&mut h).ok();
        eprintln!("[nancheck] il={layer_idx} after_qkv nan={} dtype={}", h.iter().any(|x| x.is_nan()), gdn.attn_qkv_dtype);
    }

    // 7+8. Alpha + Beta projection (Round-71: fused when LAIATH_GDN_AB_FUSED=1).
    // Round-9 Phase 9B: prefer the bf16 oneDNN path when ssm_alpha_bf16 is
    // populated AND seq_len is large enough to amortize the dispatch.
    // Set LAIATH_BF16_GDN_AB=0 to disable the bf16 weight (also skips the
    // weight conversion at load time — see weights.rs Round-9 finalize).
    let bf16_gdn_ab_runtime = std::env::var("LAIATH_BF16_GDN_AB").ok().as_deref() != Some("0");
    let scratch_bf16_in = buf.scratch_bf16.as_ref().filter(|_| scratch_bf16_live).map(|b| b.as_ptr() as *const u16);

    // Round-71 fused α+β path: ONE N=64 matmul replaces TWO N=32 matmuls.
    let ab_fused_enabled = std::env::var("LAIATH_GDN_AB_FUSED")
        .map(|v| v == "1")
        .unwrap_or(false);
    let use_fused = ab_fused_enabled
        && bf16_gdn_ab_runtime
        && gdn.ssm_alphabeta_bf16.is_some()
        && scratch_bf16_in.is_some()
        && seq_len as i32 >= super::super::utils::ROUND9_BF16_BT_MIN_M;
    // qwen4exp decode: alpha / beta, conv .. gated norm in ONE launch (gdn_q4e_core, bit-equal to the chain).
    let q4e_core = seq_len == 1 && gpu_resident_state && conv_state.is_none() && !prof
        && super::gdn_q4e_core::core_ok(gdn, weights, buf, 1);

    if q4e_core {
        // alpha / beta are computed inside the fused core (below).
    } else if use_fused {
        // Fused path: ONE matmul [seq_len, hidden] × [2*n_v_heads, hidden]^T → [seq_len, 2*n_v_heads].
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        let alphabeta_bf16 = gdn.ssm_alphabeta_bf16.as_ref().unwrap();
        let n_out = 2 * n_v_heads;
        // Fused output is [seq_len, 2*n_v_heads]; reuse scratch2 (safe: unused here).
        let fused_out_ptr = buf.scratch2.as_mut_ptr();
        let rc = unsafe {
            super::super::utils::onednn_bf16_bt_prefill(
                scratch_bf16_in.unwrap(),
                alphabeta_bf16.as_ptr(),
                fused_out_ptr,
                seq_len as i32,
                hidden_size as i32,
                n_out as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN α+β fused projection failed")); }
        // Split output: α = fused_out[:, 0..n_v_heads], β = fused_out[:, n_v_heads..2*n_v_heads].
        unsafe {
            laiath_kernels::elementwise::laiath_split_cols_f32(
                fused_out_ptr,
                buf.alpha.as_mut_ptr(),
                buf.beta.as_mut_ptr(),
                seq_len as i32,
                n_v_heads as i32,
            );
        }
        if prof {
            gpu.sync();
            let elapsed = t0.unwrap().elapsed().as_micros() as u64;
            gdn_profile::ALPHA_PROJ.add(elapsed / 2);
            gdn_profile::BETA_PROJ.add(elapsed / 2);
        }
    } else {
        // Legacy separate α/β projections.
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        let alpha_bf16_w = if bf16_gdn_ab_runtime {
            gdn.ssm_alpha_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
        } else { None };
        let rc = unsafe {
            if gdn.ssm_alpha_kq_soa.is_some() {
                // #992: pruned-v2 K-quants ssm_alpha (Q4_K) — the generic
                // AOS matvec fallback in quant_matvec_batched_with_bf16_weight_io
                // produced NaN for this tensor; route through the same
                // kq_soa-aware dispatcher already proven correct for
                // attn_qkv/attn_gate above.
                super::super::utils::quant_matvec_batched_soa_kq_bf16in_g(
                    gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa, &gdn.ssm_alpha_kq_soa,
                    scratch_bf16_in, normed_ptr, buf.alpha.as_mut_ptr(),
                    seq_len as i32, n_v_heads as i32, hidden_size as i32, gpu,
                    crate::model::utils::iq_grain_for(weights.config.arch_tag()))
            } else {
                super::super::utils::quant_matvec_batched_with_bf16_weight_io_g(
                    gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa,
                    alpha_bf16_w, scratch_bf16_in,
                    normed_ptr, buf.alpha.as_mut_ptr(),
                    seq_len as i32, n_v_heads as i32, hidden_size as i32,
                    crate::model::utils::iq_grain_for(weights.config.arch_tag()))
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN alpha projection failed")); }
        if prof { gpu.sync(); gdn_profile::ALPHA_PROJ.add(t0.unwrap().elapsed().as_micros() as u64); }
        if laiath_diag::diag_env!("LAIATH_DBG_NANCHECK").is_ok() {
            gpu.sync();
            let mut h = vec![0.0f32; seq_len * n_v_heads];
            buf.alpha.copy_to_host(&mut h).ok();
            eprintln!("[nancheck] il={layer_idx} after_alpha nan={} dtype={} bf16w_some={}", h.iter().any(|x| x.is_nan()), gdn.ssm_alpha_dtype, alpha_bf16_w.is_some());
        }

        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        let beta_bf16_w = if bf16_gdn_ab_runtime {
            gdn.ssm_beta_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
        } else { None };
        let rc = unsafe {
            if gdn.ssm_beta_kq_soa.is_some() {
                super::super::utils::quant_matvec_batched_soa_kq_bf16in_g(
                    gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa, &gdn.ssm_beta_kq_soa,
                    scratch_bf16_in, normed_ptr, buf.beta.as_mut_ptr(),
                    seq_len as i32, n_v_heads as i32, hidden_size as i32, gpu,
                    crate::model::utils::iq_grain_for(weights.config.arch_tag()))
            } else {
                super::super::utils::quant_matvec_batched_with_bf16_weight_io_g(
                    gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa,
                    beta_bf16_w, scratch_bf16_in,
                    normed_ptr, buf.beta.as_mut_ptr(),
                    seq_len as i32, n_v_heads as i32, hidden_size as i32,
                    crate::model::utils::iq_grain_for(weights.config.arch_tag()))
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN beta projection failed")); }
        if prof { gpu.sync(); gdn_profile::BETA_PROJ.add(t0.unwrap().elapsed().as_micros() as u64); }
        if laiath_diag::diag_env!("LAIATH_DBG_NANCHECK").is_ok() {
            gpu.sync();
            let mut h = vec![0.0f32; seq_len * n_v_heads];
            buf.beta.copy_to_host(&mut h).ok();
            eprintln!("[nancheck] il={layer_idx} after_beta nan={} dtype={}", h.iter().any(|x| x.is_nan()), gdn.ssm_beta_dtype);
        }
    }

    // 9. Gate (z) projection — dtype-aware (Qwen3.5: Q8_0; Qwen3.6: Q4_K / Phase 2)
    // Round-19A.2: same scratch_bf16 shadow as QKV/alpha/beta above.
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    // rot_in_ptr is unchanged since the QKV GEMM read it at the same m/k (alpha/beta write
    // alpha/beta/scratch2 only): let the PTQ1_0 K2 entry reuse its bf16 X stage.
    let z_reuse = gdn.attn_qkv_dtype == 143 && gdn.attn_gate_dtype == 143;
    let z_call = || unsafe {
        if iq_gemm_route(weights, gdn.attn_gate_dtype, seq_len) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa,
                rot_in_ptr, buf.gate.as_mut_ptr(),
                seq_len as i32, v_dim as i32, hidden_size as i32,
                crate::model::utils::iq_grain_for(weights.config.arch_tag()))
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(),
                &gdn.attn_gate_soa, &gdn.attn_gate_kq_soa,
                scratch_bf16_qkv,
                rot_in_ptr, buf.gate.as_mut_ptr(),
                seq_len as i32, v_dim as i32, hidden_size as i32, gpu,
                crate::model::utils::iq_grain_for(weights.config.arch_tag()))
        }
    };
    let rc = if z_reuse { crate::model::utils::with_ptq1_0_x_reuse(z_call) } else { z_call() };
    if rc != 0 { return Err(anyhow::anyhow!("GDN gate projection failed")); }
    if prof { gpu.sync(); gdn_profile::GATE_PROJ.add(t0.unwrap().elapsed().as_micros() as u64); }
    if laiath_diag::diag_env!("LAIATH_DBG_NANCHECK").is_ok() {
        gpu.sync();
        let mut h = vec![0.0f32; seq_len * v_dim];
        buf.gate.copy_to_host(&mut h).ok();
        eprintln!("[nancheck] il={layer_idx} after_gate nan={} dtype={}", h.iter().any(|x| x.is_nan()), gdn.attn_gate_dtype);
    }

    // BARRIER: all 4 projections must complete before conv1d/gate/sigmoid

    // Qwen4Moe prefill: the whole post-projection chain (conv1d+state, SiLU, split, q/k L2 norm, gates, gated
    // delta rule, RMSNorm * sigmoid(z)) in ONE chunked-XMX launch (sycl/esimd_qwen4moe_gdn_prefill.cpp), writing
    // the ssm_out input directly in bf16 when that GEMM rounds its f32 input to bf16 anyway. Needs the resident
    // conv history (use_conv_history) and the f32 state in buf.gdn_state. LAIATH_GDN_CHUNKED=0 -> old chain.
    if gdn_chunked_q4m_ok(weights, seq_len, conv_state.is_none(), gpu_resident_state, use_conv_history,
                          n_qk_heads, n_v_heads, s_k, s_v, gdn_cfg.conv_kernel) {
        return gdn_prefill_chunked_q4m(gdn, weights, buf, seq_len, gpu, hidden_size, v_dim, prof);
    }

    let kernel_size = gdn_cfg.conv_kernel;
    let conv_pad = kernel_size - 1;
    let v_dim = n_v_heads * s_v;   // 4096

    // Conv1d: two paths depending on whether we have history
    if q4e_core {
        let (x, qkv, gate, out) = (normed_ptr, buf.qkv.as_ptr(), buf.gate.as_ptr(), buf.gdn_out.as_mut_ptr());
        super::gdn_q4e_core::core_rows(gdn, weights, buf, gpu, 1, x, qkv, gate, out, &[])?;
    } else if (conv_state.is_some() || gpu_resident_state) && seq_len == 1 {
        // === GPU decode path (seq=1): fused conv1d+SiLU + QKV split+expand ===
        use super::precision::F32;

        if !gpu_resident_state {
            // Upload conv state to GPU (only if not already resident)
            let state = conv_state.as_deref().unwrap();
            buf.conv_state_gpu.copy_from_host(state)?;
        }

        gdn_conv_decode::<F32>(gdn, buf, n_qk_heads, n_v_heads, s_k, qkv_dim)?;

        if !gpu_resident_state {
            // conv_decode swapped state; undo so we can copy the new state to host
            std::mem::swap(&mut buf.conv_state_gpu, &mut buf.conv_state_new);
            let state = conv_state.unwrap();
            buf.conv_state_new.copy_to_host(state)?;
        }
    } else if conv_state.is_some() && seq_len >= conv_pad {
        // === GPU decode path for seq >= conv_pad with stale conv_state ===
        // Replaces the legacy CPU conv1d + transpose + split + expand
        // (4 host vec allocs, ~qkv_dim*seq*kernel_size FMAs on CPU,
        // 1 D2H + 3 H2D round-trips). The on-device equivalent reuses
        // existing kernels:
        //   1. esimd_transpose_seq_chfirst_f32: [seq, qkv_dim] -> [qkv_dim, seq]
        //   2. conv1d_depthwise_with_state: causal conv + state writeback
        //   3. esimd_silu: in-place SiLU
        //   4. qkv_split_expand_seq: split Q/K/V + GQA expand
        // One H2D (host conv_state -> device) + one D2H (updated state ->
        // host) total — and the conv math runs on the GPU.

        // Step 1: transpose [seq, qkv_dim] -> [qkv_dim, seq] on device.
        let rc = unsafe {
            elementwise::laiath_esimd_transpose_seq_chfirst_f32(
                buf.qkv.as_ptr(), buf.qkv_conv.as_mut_ptr(),
                seq_len as i32, qkv_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN CPU-fallback transpose rc={rc}")); }

        // Step 2: upload host conv_state to a fresh device buffer.
        let conv_state_dev = gpu.alloc::<f32>(qkv_dim * conv_pad)?;
        conv_state_dev.copy_from_host(conv_state.as_deref().unwrap())?;

        // Step 3: causal conv1d. Reads `qkv_conv` and `conv_state_dev`
        // (left history), writes to `qkv` (alias-safe — qkv was
        // consumed by the transpose above), writes-back the last
        // `conv_pad` columns of qkv_conv into conv_state_dev.
        let rc = unsafe {
            elementwise::laiath_conv1d_depthwise_with_state(
                buf.qkv_conv.as_ptr(), gdn.ssm_conv1d.as_ptr(),
                buf.qkv.as_mut_ptr(),
                qkv_dim as i32, seq_len as i32, kernel_size as i32,
                conv_state_dev.as_mut_ptr(), 1,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("GDN CPU-fallback conv1d_with_state rc={rc}"));
        }

        // Step 4: in-place SiLU on the conv output.
        let rc = unsafe {
            elementwise::laiath_esimd_silu(
                buf.qkv.as_ptr(), buf.qkv.as_mut_ptr(),
                (qkv_dim * seq_len) as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN CPU-fallback silu rc={rc}")); }

        // Step 5: D2H the updated state back into the host slice.
        conv_state_dev.copy_to_host(conv_state.unwrap())?;

        // Step 6: split + GQA expand on device (same kernel as #9).
        let rc = unsafe {
            elementwise::laiath_qkv_split_expand_seq(
                buf.qkv.as_ptr(),
                buf.q_expanded.as_mut_ptr(),
                buf.k_expanded.as_mut_ptr(),
                buf.gdn_out.as_mut_ptr(),
                seq_len as i32,
                n_qk_heads as i32,
                n_v_heads as i32,
                s_k as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("GDN CPU-fallback qkv_split_expand rc={rc}"));
        }
    } else if conv_state.is_some() {
        // === CPU decode path: seq_len < conv_pad ===
        // The on-device `laiath_conv1d_depthwise_with_state` requires
        // `seq_len >= hist_len` (kernel_size - 1) for its writeback
        // pass. For seq_len ∈ {2} on Qwen3.6 (conv_pad=3), the CPU
        // fallback below stays. This is rare (only m=2 spec-decode
        // verify), so the host-vec round-trip cost is bounded.
        let mut qkv_host = vec![0.0f32; seq_len * qkv_dim];
        buf.qkv.copy_to_host(&mut qkv_host)?;

        let mut qkv_transposed = vec![0.0f32; qkv_dim * seq_len];
        for t in 0..seq_len {
            for c in 0..qkv_dim {
                qkv_transposed[c * seq_len + t] = qkv_host[t * qkv_dim + c];
            }
        }

        let state = conv_state.as_deref().unwrap();
        let total = conv_pad + seq_len;
        let mut padded = vec![0.0f32; qkv_dim * total];
        for c in 0..qkv_dim {
            padded[c * total..c * total + conv_pad]
                .copy_from_slice(&state[c * conv_pad..(c + 1) * conv_pad]);
            for t in 0..seq_len {
                padded[c * total + conv_pad + t] = qkv_transposed[c * seq_len + t];
            }
        }

        let mut conv_weights_host = vec![0.0f32; qkv_dim * kernel_size];
        gdn.ssm_conv1d.copy_to_host(&mut conv_weights_host)?;

        let mut conv_out = vec![0.0f32; qkv_dim * seq_len];
        for c in 0..qkv_dim {
            for t in 0..seq_len {
                let out_t = conv_pad + t;
                let mut acc = 0.0f32;
                for k in 0..kernel_size {
                    let src_t = out_t + 1 + k - kernel_size;
                    acc += conv_weights_host[c * kernel_size + k] * padded[c * total + src_t];
                }
                conv_out[c * seq_len + t] = acc;
            }
        }
        for val in conv_out.iter_mut() { *val = *val / (1.0 + (-*val).exp()); }

        let state = conv_state.unwrap();
        // seq_len < conv_pad branch only.
        for c in 0..qkv_dim {
            let base = c * conv_pad;
            for t in 0..conv_pad - seq_len { state[base + t] = state[base + seq_len + t]; }
            for t in 0..seq_len { state[base + conv_pad - seq_len + t] = qkv_transposed[c * seq_len + t]; }
        }

        // Split+expand via on-device kernel (same as #9 path).
        let conv_out_dev = gpu.alloc::<f32>(qkv_dim * seq_len)?;
        conv_out_dev.copy_from_host(&conv_out)?;
        let rc = unsafe {
            elementwise::laiath_qkv_split_expand_seq(
                conv_out_dev.as_ptr(),
                buf.q_expanded.as_mut_ptr(),
                buf.k_expanded.as_mut_ptr(),
                buf.gdn_out.as_mut_ptr(),
                seq_len as i32,
                n_qk_heads as i32,
                n_v_heads as i32,
                s_k as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "GDN seq<conv_pad fallback: laiath_qkv_split_expand_seq rc={rc}"
            ));
        }
    } else {
        // === Forward/no-state path: fully on-GPU (d3300adc port) ===
        //
        //   (1) GPU transpose: buf.qkv [seq, qkv_dim] -> buf.qkv_conv [qkv_dim, seq]
        //   (2) out-of-place GPU conv1d (buf.qkv_conv -> buf.qkv)
        //   (3) in-place GPU SiLU on buf.qkv ([qkv_dim, seq])
        //   (4) batched GPU split+expand: reads channels-first buf.qkv and
        //       writes seq-major q/k_expanded + gdn_out(V).
        //
        // Replaces the previous D->H + CPU transpose + H->D + D->H + CPU
        // split+expand + 3 H->D round-trips (~48M CPU ops / layer at seq=2K,
        // ~6 round-trips × qkv_dim*seq f32 = 215 MB / layer at seq=26K).
        //
        // Fused prep (default on, kernel_optimizer r7): ONE launch
        // `laiath_esimd_gdn_prep_f32` reads seq-major buf.qkv and does
        // conv1d + SiLU + split/expand into q/k_expanded + gdn_out, bit-exact
        // with steps (1)-(4). It also writes the new conv history: in place
        // into buf.conv_state_gpu when use_conv_history (same as the
        // `_with_state` conv), else into buf.conv_state_new (what the callers'
        // `laiath_gdn_save_conv_state` would write from qkv_conv; in the
        // history case the new tail is also copied into conv_state_new), and
        // signals the callers to skip that save, because qkv_conv is not
        // filled. It applies only to the default reshape mode
        // (v2), kernel_size 4, seq_len >= conv_pad and s_v == s_k; rc 1 means
        // unsupported shape and runs the chain. LAIATH_GDN_PREP_FUSED=0 forces
        // the chain (A/B switch).
        static RESHAPE_MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        static FUSED_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let reshape_mode: u32 = *RESHAPE_MODE.get_or_init(|| {
            std::env::var("LAIATH_GDN_ESIMD_RESHAPE")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(2)
        });
        let fused_enabled = *FUSED_ENABLED.get_or_init(|| {
            std::env::var("LAIATH_GDN_PREP_FUSED").map(|v| v != "0").unwrap_or(true)
        });
        let mut fused_done = false;
        if fused_enabled && reshape_mode == 2 && kernel_size == 4 && seq_len >= conv_pad && s_v == s_k {
            let t0 = if prof { Some(std::time::Instant::now()) } else { None };
            let (state_ptr, has_state) = if use_conv_history {
                (buf.conv_state_gpu.as_mut_ptr(), 1)
            } else {
                (buf.conv_state_new.as_mut_ptr(), 0)
            };
            let rc = unsafe {
                elementwise::laiath_esimd_gdn_prep_f32(
                    buf.qkv.as_ptr(), gdn.ssm_conv1d.as_ptr(), state_ptr, has_state,
                    buf.q_expanded.as_mut_ptr(), buf.k_expanded.as_mut_ptr(),
                    buf.gdn_out.as_mut_ptr(),
                    seq_len as i32, qkv_dim as i32, n_qk_heads as i32, n_v_heads as i32,
                    s_k as i32, kernel_size as i32,
                )
            };
            if rc < 0 {
                // All argument checks precede the first conv_state write in the
                // kernel launch, so a failure leaves no partial write: fall back.
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| eprintln!("[laiath] WARN: GDN fused prep failed rc={rc}; using unfused chain"));
            }
            if rc == 0 {
                fused_done = true;
                if use_conv_history {
                    // The new tail is in conv_state_gpu; mirror it into
                    // conv_state_new (what the callers' save would produce
                    // from qkv_conv) so every save site can skip uniformly.
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                            buf.conv_state_new.as_mut_ptr() as *mut u8,
                            buf.conv_state_gpu.as_ptr() as *const u8,
                            (qkv_dim * conv_pad * std::mem::size_of::<f32>()) as i64,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("GDN fused prep conv_state copy failed")); }
                }
                crate::model::forward::qwen::phase_state::set_gdn_prep_fused_saved_conv(true);
                if prof { gpu.sync(); gdn_profile::CONV1D.add(t0.unwrap().elapsed().as_micros() as u64); }
            }
        }
        if !fused_done {
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        // Default is ESIMD v2 (SLM-tiled transpose for both step 5 and step 8):
        // 2.45x faster prefill under iGPU memory pressure vs the naive kernels.
        // Override with LAIATH_GDN_ESIMD_RESHAPE={0: naive, 1: v1 scatter, 2: v2 SLM}.
        let use_esimd_reshape = reshape_mode > 0;
        let rc = if use_esimd_reshape {
            unsafe {
                elementwise::laiath_esimd_transpose_seq_chfirst_f32(
                    buf.qkv.as_ptr(), buf.qkv_conv.as_mut_ptr(),
                    seq_len as i32, qkv_dim as i32,
                )
            }
        } else {
            unsafe {
                elementwise::laiath_transpose_seq_chfirst_f32(
                    buf.qkv.as_ptr(), buf.qkv_conv.as_mut_ptr(),
                    seq_len as i32, qkv_dim as i32,
                )
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN pre-conv transpose failed")); }
        if prof { gpu.sync(); gdn_profile::TRANSPOSE.add(t0.unwrap().elapsed().as_micros() as u64); }

        // conv1d depthwise MUST NOT be called in-place: `kernel_conv1d_depthwise`
        // reads `input[c*seq_len + src_t]` for src_t in [t-k+1, t], and if the
        // output alias is the same buffer, a thread computing position `t-1` may
        // write its conv result before thread `t` reads position `t-1`. Different
        // thread scheduling → different reads → non-deterministic GDN output.
        // This was the root cause of Qwen3.6's early-EOS logit noise (memory
        // `qwen36-early-eos-bug.md`). Use `buf.qkv` as the conv output since its
        // original contents were already transposed into `qkv_conv` above and
        // aren't read again until the next layer.
        //
        // P2.1-b-tail: only `prefill_from_pos` (radix-hit suffix replay)
        // sets `use_conv_history=true`. All other callers keep the
        // legacy zero-pad behavior to avoid perturbing paths that have
        // not been validated against the new kernel (e.g. MTP
        // speculative verify, top-level decode fallback).
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        let rc = if use_conv_history && seq_len < conv_pad {
            // #494 fix (2026-06-02): the on-device `..._with_state` kernel
            // requires `seq_len >= hist_len` (= conv_pad = kernel_size-1) for
            // its writeback pass. A radix-hit suffix replay (`prefill_from_pos`)
            // can produce a SHORT replay window (e.g. seq_len=2 on Qwen3.6,
            // conv_pad=3) when the warm prompt diverges only a couple tokens
            // past the snapshot boundary. The GPU kernel rejects that with
            // `seq_len=2 < hist_len=3 not supported`, which surfaced as
            // `GDN conv1d failed` → prefill failure → empty/CapacityExhausted
            // response under sustained multi-turn radix load (issue #494).
            //
            // Mirror the host-`conv_state` short-seq CPU fallback (the
            // `seq_len < conv_pad` branch above), but source the left history
            // from the DEVICE-resident `buf.conv_state_gpu` (where the replay
            // path stages it) instead of a host `conv_state` slice. Produce
            // RAW conv output into `buf.qkv` (no SiLU here — the GPU SiLU just
            // below handles it uniformly), and write the new conv tail back
            // into `buf.conv_state_gpu` so the next chunk continues correctly.
            //
            // `buf.qkv_conv` holds the channels-first [qkv_dim, seq_len] input
            // (produced by the transpose above). Round-trip is bounded: this
            // only fires on short radix-hit replay windows.
            let mut input_chfirst = vec![0.0f32; qkv_dim * seq_len];
            buf.qkv_conv.copy_to_host(&mut input_chfirst)?;
            let mut state_host = vec![0.0f32; qkv_dim * conv_pad];
            buf.conv_state_gpu.copy_to_host(&mut state_host)?;
            let mut conv_weights_host = vec![0.0f32; qkv_dim * kernel_size];
            gdn.ssm_conv1d.copy_to_host(&mut conv_weights_host)?;

            // Left-pad each channel with its `conv_pad` history taps, then the
            // `seq_len` new positions.
            let total = conv_pad + seq_len;
            let mut padded = vec![0.0f32; qkv_dim * total];
            for c in 0..qkv_dim {
                padded[c * total..c * total + conv_pad]
                    .copy_from_slice(&state_host[c * conv_pad..(c + 1) * conv_pad]);
                for t in 0..seq_len {
                    padded[c * total + conv_pad + t] = input_chfirst[c * seq_len + t];
                }
            }

            // Causal depthwise conv → RAW output [qkv_dim, seq_len].
            let mut conv_out = vec![0.0f32; qkv_dim * seq_len];
            for c in 0..qkv_dim {
                for t in 0..seq_len {
                    let out_t = conv_pad + t;
                    let mut acc = 0.0f32;
                    for k in 0..kernel_size {
                        let src_t = out_t + 1 + k - kernel_size;
                        acc += conv_weights_host[c * kernel_size + k]
                            * padded[c * total + src_t];
                    }
                    conv_out[c * seq_len + t] = acc;
                }
            }
            buf.qkv.copy_from_host(&conv_out)?;

            // Update device conv_state: shift in the new tail. For
            // seq_len < conv_pad the new state keeps `conv_pad-seq_len` of the
            // old tail followed by all `seq_len` new inputs (same as the host
            // fallback's `seq_len < conv_pad` writeback).
            for c in 0..qkv_dim {
                let base = c * conv_pad;
                for t in 0..conv_pad - seq_len {
                    state_host[base + t] = state_host[base + seq_len + t];
                }
                for t in 0..seq_len {
                    state_host[base + conv_pad - seq_len + t] = input_chfirst[c * seq_len + t];
                }
            }
            buf.conv_state_gpu.copy_from_host(&state_host)?;
            0 // success
        } else if use_conv_history {
            unsafe {
                elementwise::laiath_conv1d_depthwise_with_state(
                    buf.qkv_conv.as_ptr(), gdn.ssm_conv1d.as_ptr(), buf.qkv.as_mut_ptr(),
                    qkv_dim as i32, seq_len as i32, kernel_size as i32,
                    buf.conv_state_gpu.as_mut_ptr(), 1,
                )
            }
        } else {
            unsafe {
                elementwise::laiath_conv1d_depthwise(
                    buf.qkv_conv.as_ptr(), gdn.ssm_conv1d.as_ptr(), buf.qkv.as_mut_ptr(),
                    qkv_dim as i32, seq_len as i32, kernel_size as i32,
                )
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN conv1d failed")); }
        if prof { gpu.sync(); gdn_profile::CONV1D.add(t0.unwrap().elapsed().as_micros() as u64); }

        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        let rc = unsafe {
            elementwise::laiath_esimd_silu(
                buf.qkv.as_ptr(), buf.qkv.as_mut_ptr(),
                (qkv_dim * seq_len) as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN SiLU failed")); }
        if prof { gpu.sync(); gdn_profile::SILU.add(t0.unwrap().elapsed().as_micros() as u64); }

        // Batched GPU split+expand: reads channels-first [qkv_dim, seq] from
        // buf.qkv, writes seq-major [seq, n_v, s_k] for q/k_expanded and
        // [seq, v_dim] for gdn_out (V). Assumes s_v == s_k (holds for
        // Qwen3.5/3.6); if that ever changes the kernel needs a separate V
        // fill pass.
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        // LAIATH_GDN_ESIMD_RESHAPE={0: naive, 1: v1 block_load+scatter,
        // 2: v2 SLM-tiled transpose}. Default is v2 (13x faster than v1 on
        // this step, measured on PTL iGPU under 32 GB / 27.7 GB GFX budget).
        // (reshape_mode is read above, before the fused-prep check.)
        let rc = match reshape_mode {
            2 => unsafe {
                elementwise::laiath_esimd_qkv_split_expand_seq_v2(
                    buf.qkv.as_ptr(),
                    buf.q_expanded.as_mut_ptr(),
                    buf.k_expanded.as_mut_ptr(),
                    buf.gdn_out.as_mut_ptr(),
                    seq_len as i32, n_qk_heads as i32, n_v_heads as i32, s_k as i32,
                )
            },
            1 => unsafe {
                elementwise::laiath_esimd_qkv_split_expand_seq(
                    buf.qkv.as_ptr(),
                    buf.q_expanded.as_mut_ptr(),
                    buf.k_expanded.as_mut_ptr(),
                    buf.gdn_out.as_mut_ptr(),
                    seq_len as i32, n_qk_heads as i32, n_v_heads as i32, s_k as i32,
                )
            },
            _ => unsafe {
                elementwise::laiath_qkv_split_expand_seq(
                    buf.qkv.as_ptr(),
                    buf.q_expanded.as_mut_ptr(),
                    buf.k_expanded.as_mut_ptr(),
                    buf.gdn_out.as_mut_ptr(),
                    seq_len as i32, n_qk_heads as i32, n_v_heads as i32, s_k as i32,
                )
            },
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN qkv_split_expand_seq failed")); }
        if prof { gpu.sync(); gdn_profile::SPLIT_EXPAND.add(t0.unwrap().elapsed().as_micros() as u64); }
        } // !fused_done
        dump_gdn_raw(
            gpu,
            buf.q_expanded.as_ptr(), buf.k_expanded.as_ptr(), buf.gdn_out.as_ptr(),
            seq_len, n_v_heads, s_k, layer_idx);
    }

    // Steps 7–12: gate/sigmoid/recurrence/norm/swiglu via shared pipeline.
    // F32 precision carries state f32 natively (gated_delta_net); the bf16-io
    // f32-state kernel is not applicable, so prefer_f32_state=false.
    let sigmoid_gate = matches!(weights.config.arch_tag(),
        crate::model::config::ModelArch::Qwen4Exp | crate::model::config::ModelArch::Qwen4Moe);
    let fold_out = !sigmoid_gate && gdn_out_fold_on(weights, seq_len, v_dim, s_v, n_qk_heads, n_v_heads);
    if !q4e_core {
        use super::precision::F32;
        gdn_post_conv_ex::<F32>(gdn, buf, seq_len, n_qk_heads, n_v_heads, s_k, s_v, v_dim, layer_idx, None, None, false, gpu, prof,
            sigmoid_gate, fold_out)?;
    }

    // 12-10 S1 item D1 fold (see `gdn_out_fold_on`): rot = rotate_perm(rms_norm(norm_buf) *
    // ssm_norm * silu(gate)) in one launch (+ the ssm_out PTQ1_0 bf16 X stage). rc != 0 runs
    // the unfused norm+swiglu into `gdn_out`, then the chain rotate below.
    let mut folded_out_in: Option<*const f32> = None;
    if fold_out {
        let h = weights.hadamard.as_ref().expect("gdn_out_fold_on checked hadamard");
        buf.ensure_rot(gpu, seq_len, v_dim)?;
        let rot = buf.rot.as_ref().expect("rot ensured").as_mut_ptr();
        super::dense_mlp::clear_prerotated(); // this launch overwrites `rot`
        let stage = if gdn.ssm_out_dtype == 143 && !iq_gemm_route(weights, gdn.ssm_out_dtype, seq_len) {
            crate::model::utils::ptq1_0_stage_block(rot, seq_len, hidden_size, v_dim)
        } else {
            None
        };
        let rc = unsafe {
            h.gdn_norm_swiglu_rotate_into(
                buf.norm_buf.as_ptr(), gdn.ssm_norm.as_ptr(), buf.gate.as_ptr(),
                rot, stage.map_or(std::ptr::null_mut(), |s| s.0),
                seq_len, v_dim, (s_v, n_qk_heads, n_v_heads / n_qk_heads), 1e-6,
            )
        };
        if rc == 0 {
            if let Some((xb, arena_gen)) = stage {
                crate::model::utils::seed_ptq1_0_stage(rot, seq_len, v_dim, xb, arena_gen);
            }
            folded_out_in = Some(rot as *const f32);
        } else {
            use super::precision::{F32, GdnPrecision};
            let rc = unsafe {
                F32::rms_norm_swiglu(
                    F32::norm_buf_ptr(buf), gdn.ssm_norm.as_ptr(),
                    F32::gate_ptr(buf), F32::gdn_out_mut_ptr(buf),
                    (seq_len * n_v_heads) as i32, s_v as i32, 1e-6,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("GDN norm+swiglu failed")); }
        }
    }

    // 13. Output projection: [seq, 4096] → [seq, hidden]
    // ssm_out dtype varies per-layer in Qwen3.6 Q4_K_M (Q8_0 in blk.0 but Q4_K from blk.4+).
    // C-ROT: ssm_out input R6144 with the `gdn_v_grouped` permutation (hd = head_v_dim,
    // nk = n_qk_heads, rep = n_v_heads / n_qk_heads; Bonsai 128 / 16 / 3), copy-then-rotate.
    let out_in_ptr = match (folded_out_in, weights.hadamard.as_ref()) {
        (Some(p), _) => p,
        (None, Some(h)) => {
            let perm = if h_grouped(weights) { Some((s_v, n_qk_heads, n_v_heads / n_qk_heads)) } else { None };
            let src = buf.gdn_out.as_ptr();
            super::dense_mlp::rotate_into_scratch(h, buf, src, seq_len, v_dim, perm, gpu)?
        }
        (None, None) => buf.gdn_out.as_ptr(),
    };
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = unsafe {
        if iq_gemm_route(weights, gdn.ssm_out_dtype, seq_len) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                out_in_ptr, buf.attn_out.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, v_dim as i32,
                crate::model::utils::iq_grain_for(weights.config.arch_tag()))
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_g(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(),
                &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa,
                out_in_ptr, buf.attn_out.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, v_dim as i32, gpu,
                crate::model::utils::iq_grain_for(weights.config.arch_tag()))
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN output projection failed")); }
    if prof { gpu.sync(); gdn_profile::OUT_PROJ.add(t0.unwrap().elapsed().as_micros() as u64); }

    Ok(())
}

/// True when `gdn_forward(gdn, weights, buf, 1, gpu, il, None, true, _, true)` (one decode row, resident state)
/// takes the f32 decode branch whose middle `gdn_decode_mid_f32` repeats: no bf16 GDN decode path (Q4_0 only),
/// no Hadamard rotation, no GDN profiling. A caller that splits the projections out of the decode body
/// (qwen4exp verify rows) checks this first and runs `gdn_forward` per row otherwise.
#[cfg(feature = "sycl")]
pub(crate) fn gdn_decode_split_ok(gdn: &GdnWeights, weights: &ModelWeights, buf: &ScratchBuffers) -> bool {
    !(buf.qkv_bf16.is_some() && gdn.attn_qkv_dtype == 2) && weights.hadamard.is_none() && !gdn_profile::enabled()
}

/// The middle of the f32 decode branch of `gdn_forward` (seq_len 1, `gpu_resident_state`, no host conv state):
/// from `buf.qkv` / `buf.alpha` / `buf.beta` / `buf.gate` (the four input projections of one row, written by
/// the caller) to `buf.gdn_out` (the `ssm_out` input), advancing `buf.conv_state_gpu` and `buf.gdn_state`.
/// Same launches in the same order as `gdn_forward` between its step 4 and step 13 (`gdn_conv_decode::<F32>`,
/// then `gdn_post_conv::<F32>`), and the same per-call flag resets. Only valid when `gdn_decode_split_ok`.
#[cfg(feature = "sycl")]
pub(crate) fn gdn_decode_mid_f32(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<(), anyhow::Error> {
    use super::precision::F32;
    crate::model::forward::qwen::phase_state::set_gdn_bf16_prefill_ran(false);
    crate::model::forward::qwen::phase_state::set_gdn_prep_fused_saved_conv(false);
    buf.scratch_bf16_fresh = false;
    let gdn_cfg = weights.config.gdn();
    let (n_qk_heads, n_v_heads, s_k, s_v) = (gdn_cfg.n_qk_heads, gdn_cfg.n_v_heads, gdn_cfg.s_k, gdn_cfg.s_v);
    gdn_conv_decode::<F32>(gdn, buf, n_qk_heads, n_v_heads, s_k, gdn_cfg.qkv_dim())?;
    gdn_post_conv::<F32>(gdn, buf, 1, n_qk_heads, n_v_heads, s_k, s_v, n_v_heads * s_v, layer_idx, None, None, false, gpu, false,
        matches!(weights.config.arch_tag(),
            crate::model::config::ModelArch::Qwen4Exp | crate::model::config::ModelArch::Qwen4Moe))
}

/// Whether the qwen4moe chunked GDN prefill core takes this call (see `gdn_prefill_chunked_q4m`).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn gdn_chunked_q4m_ok(
    weights: &ModelWeights, seq_len: usize, no_host_conv_state: bool, gpu_resident_state: bool,
    use_conv_history: bool, n_qk_heads: usize, n_v_heads: usize, s_k: usize, s_v: usize, conv_kernel: usize,
) -> bool {
    let (nqk, nv, sk) = laiath_kernels::qwen4moe::GDN_PREFILL_CHUNKED_SHAPE;
    let min_m = std::env::var("LAIATH_GDN_CHUNKED_MIN_M").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2);
    weights.config.arch_tag() == crate::model::config::ModelArch::Qwen4Moe
        && seq_len >= min_m.max(2)
        && no_host_conv_state
        && gpu_resident_state
        && use_conv_history
        && (n_qk_heads, n_v_heads, s_k, s_v, conv_kernel) == (nqk, nv, sk, sk, 4)
        && std::env::var("LAIATH_GDN_CHUNKED").ok().as_deref() != Some("0")
}

/// The ssm_out GEMM on a bf16 input, through the SAME oneDNN primitive the f32-input dispatcher
/// (`quant_matvec_batched_soa_kq_g`, m > 64 oneDNN arm) would pick for this weight: that arm stages its f32
/// input as `(bf16)x` (RNE) and runs a bf16 x {bf16, s8} matmul, so feeding RNE-bf16 rows directly is
/// numerically identical and skips the staging pass. `None` when the f32 dispatcher would take any other arm
/// (Q4_0 / grain / no oneDNN / gated off): the caller then keeps the f32 input.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_bf16in_same_primitive(
    dtype: u32,
    soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
    kq_soa: &Option<super::super::weights::KQuantSoa>,
    input_bf16: *const u16, output: *mut f32, m: i32, nrows: i32, ncols: i32, grain: i32,
) -> Option<i32> {
    use super::super::weights::KQuantSoa;
    use laiath_kernels::onednn as dnn;
    let on = |k: &str| std::env::var(k).ok().as_deref() != Some("0");
    if !(m > 64
        && !super::super::utils::row_invariant_multi_m()
        && !super::super::utils::kq_grain_arm(dtype, m, grain)
        && on("LAIATH_PREFILL_M64_ONEDNN"))
    {
        return None;
    }
    if dtype == 8 && kq_soa.is_none() {
        let (sc, va) = soa.as_ref()?;
        if !on("LAIATH_PREFILL_M64_ONEDNN_Q8_0_SOA") { return None; }
        return Some(unsafe { dnn::laiath_onednn_prefill_dense_q8_0(
            sc.as_ptr() as *const u16, va.as_ptr() as *const i8, input_bf16, output, m, nrows, ncols, 0) });
    }
    Some(unsafe { match (dtype, kq_soa.as_ref()?) {
        (12, KQuantSoa::Q4K { d, dmin, scales, qs }) if on("LAIATH_PREFILL_M64_ONEDNN_Q4K") =>
            dnn::laiath_onednn_prefill_dense_q4_k(d.as_ptr() as *const u16, dmin.as_ptr() as *const u16,
                scales.as_ptr(), qs.as_ptr(), input_bf16, output, m, nrows, ncols),
        (13, KQuantSoa::Q5K { d, dmin, scales, qh, qs }) if on("LAIATH_PREFILL_M64_ONEDNN_Q5K") =>
            dnn::laiath_onednn_prefill_dense_q5_k(d.as_ptr() as *const u16, dmin.as_ptr() as *const u16,
                scales.as_ptr(), qh.as_ptr(), qs.as_ptr(), input_bf16, output, m, nrows, ncols),
        (14, KQuantSoa::Q6K { ql, qh, scales, d }) if on("LAIATH_PREFILL_M64_ONEDNN_Q6K") =>
            dnn::laiath_onednn_prefill_dense_q6_k(ql.as_ptr(), qh.as_ptr(), scales.as_ptr() as *const i8,
                d.as_ptr() as *const u16, input_bf16, output, m, nrows, ncols, 0),
        (8, KQuantSoa::Q8_0 { scales, values }) if on("LAIATH_PREFILL_M64_ONEDNN_Q8_0") =>
            dnn::laiath_onednn_prefill_dense_q8_0(scales.as_ptr() as *const u16, values.as_ptr() as *const i8,
                input_bf16, output, m, nrows, ncols, 0),
        _ => return None,
    } })
}

/// qwen4moe prefill GDN after the input projections: `laiath_qwen4moe_gdn_prefill_chunked` (conv1d with the
/// resident history buf.conv_state_gpu, written back; f32 state buf.gdn_state in place) then ssm_out. The
/// mixer output goes to the ssm_out GEMM as RNE bf16 (stored in buf.gdn_out's memory) when
/// `gemm_bf16in_same_primitive` applies, else as f32 in buf.gdn_out through the usual f32 dispatcher.
/// LAIATH_GDN_CHUNKED_OUT_F32=1 forces the f32 hand-off (A/B check of the bf16 hand-off).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn gdn_prefill_chunked_q4m(
    gdn: &GdnWeights, weights: &ModelWeights, buf: &mut ScratchBuffers, seq_len: usize, gpu: &GpuDevice,
    hidden_size: usize, v_dim: usize, prof: bool,
) -> Result<(), anyhow::Error> {
    let m = seq_len as i32;
    let (nqk, nv, sk) = laiath_kernels::qwen4moe::GDN_PREFILL_CHUNKED_SHAPE;
    let grain = crate::model::utils::iq_grain_for(weights.config.arch_tag());
    let force_f32 = laiath_diag::diag_env!("LAIATH_GDN_CHUNKED_OUT_F32").ok().as_deref() == Some("1");
    let on = |k: &str| std::env::var(k).ok().as_deref() != Some("0");
    // bf16 hand-off iff gemm_bf16in_same_primitive will take this weight (decided before the core so it
    // writes only the representation that is consumed)
    let dt = gdn.ssm_out_dtype;
    let bf16_ok = !force_f32
        && !iq_gemm_route(weights, dt, seq_len)
        && m > 64
        && !super::super::utils::row_invariant_multi_m()
        && !super::super::utils::kq_grain_arm(dt, m, grain)
        && on("LAIATH_PREFILL_M64_ONEDNN")
        && match (dt, gdn.ssm_out_kq_soa.as_ref()) {
            (8, None) => gdn.ssm_out_soa.is_some() && on("LAIATH_PREFILL_M64_ONEDNN_Q8_0_SOA"),
            (12, Some(super::super::weights::KQuantSoa::Q4K { .. })) => on("LAIATH_PREFILL_M64_ONEDNN_Q4K"),
            (13, Some(super::super::weights::KQuantSoa::Q5K { .. })) => on("LAIATH_PREFILL_M64_ONEDNN_Q5K"),
            (14, Some(super::super::weights::KQuantSoa::Q6K { .. })) => on("LAIATH_PREFILL_M64_ONEDNN_Q6K"),
            (8, Some(super::super::weights::KQuantSoa::Q8_0 { .. })) => on("LAIATH_PREFILL_M64_ONEDNN_Q8_0"),
            _ => false,
        };
    let out_f32 = buf.gdn_out.as_mut_ptr();
    let out_bf16 = out_f32 as *mut u16;  // m * v_dim u16 inside the m * v_dim f32 buffer
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = unsafe {
        laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_prefill_chunked(
            buf.qkv.as_ptr(), buf.alpha.as_ptr(), buf.beta.as_ptr(), buf.gate.as_ptr(),
            gdn.ssm_conv1d.as_ptr(), buf.conv_state_gpu.as_mut_ptr(),
            gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(), gdn.ssm_norm.as_ptr(),
            buf.gdn_state.as_mut_ptr(),
            if bf16_ok { out_bf16 } else { std::ptr::null_mut() },
            if bf16_ok { std::ptr::null_mut() } else { out_f32 },
            m, nqk as i32, nv as i32, sk as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("qwen4moe_gdn_prefill_chunked rc={rc} m={m}")); }
    if prof { gpu.sync(); gdn_profile::POST_RECURRENCE.add(t0.unwrap().elapsed().as_micros() as u64); }

    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = if bf16_ok {
        unsafe { gemm_bf16in_same_primitive(
            dt, &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa, out_bf16 as *const u16,
            buf.attn_out.as_mut_ptr(), m, hidden_size as i32, v_dim as i32, grain) }
            .ok_or_else(|| anyhow::anyhow!("qwen4moe_gdn_prefill_chunked: no bf16 ssm_out arm (dtype {dt})"))?
    } else {
        unsafe {
            if iq_gemm_route(weights, dt, seq_len) {
                crate::model::utils::quant_matvec_batched_gq(
                    dt, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                    buf.gdn_out.as_ptr(), buf.attn_out.as_mut_ptr(), m, hidden_size as i32, v_dim as i32, grain)
            } else {
                crate::model::utils::quant_matvec_batched_soa_kq_g(
                    dt, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa,
                    buf.gdn_out.as_ptr(), buf.attn_out.as_mut_ptr(), m, hidden_size as i32, v_dim as i32, gpu, grain)
            }
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN output projection failed (chunked path) rc={rc}")); }
    if prof { gpu.sync(); gdn_profile::OUT_PROJ.add(t0.unwrap().elapsed().as_micros() as u64); }
    Ok(())
}

/// BF16 GDN PREFILL (seq_len > 1) conv-chain + projections.
///
/// Mirror of the f32 `gdn_forward` seq>1 path, but every activation is bf16:
///   1-4. projections → qkv_bf16 / gate_bf16 / alpha_bf16 / beta_bf16
///   5. transpose [seq, qkv_dim] → [qkv_dim, seq]  (qkv_bf16 → qkv_conv_bf16)
///   6. depthwise conv1d (causal, k=4)             (qkv_conv_bf16 → qkv_bf16)
///   7. in-place SiLU                              (qkv_bf16)
///   8. split + GQA expand                         (qkv_bf16 → q/k_expanded/gdn_out _bf16)
///   9-13. gate/sigmoid/recurrence/norm/swiglu     (gdn_post_conv::<Bf16>)
///   14. output projection bf16-in → f32-out → sync_to_bf16(attn_out)
///
/// CONSISTENCY contract (the 9pp accept bug): every producer writes a bf16
/// shadow, every consumer reads the SAME bf16 shadow. The o_proj writes f32
/// attn_out (so the caller's residual/maybe_roundtrip reads f32) AND
/// sync_to_bf16(attn_out_bf16) so the bf16 shadow stays in lockstep.
///
/// `is_history_replay`: when true (radix-hit suffix replay, start_pos>0), the
/// conv reads the prior chunk's tail from buf.conv_state_gpu (f32) — converted
/// into conv_state_gpu_bf16 here — and writes the new tail back to both the
/// bf16 and f32 conv-state buffers so the next chunk continues correctly.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn gdn_forward_prefill_bf16(
    gdn: &GdnWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    n_qk_heads: usize,
    n_v_heads: usize,
    s_k: usize,
    s_v: usize,
    qkv_dim: usize,
    v_dim: usize,
    hidden_size: usize,
    kernel_size: usize,
    layer_idx: usize,
    is_history_replay: bool,
    need_qkv_conv_f32: bool,
    state_carrier_is_bf16: bool,
    skip_attn_out_f32_sync: bool,
    gpu: &GpuDevice,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise;
    use super::super::utils::quant_matvec_batched_soa_kq_bf16out;

    let conv_pad = kernel_size - 1;
    let m = seq_len as i32;

    // f32-input fallback safety: under Stage-3 norm-direct (forward.rs:5840),
    // RMSNorm writes ONLY the bf16 scratch shadow — the f32 `buf.scratch` may
    // be stale. The projection f32-out fallback (m <= 64) reads f32 input, so
    // reconstruct f32 scratch from the bf16 shadow ONCE on first fallback. This
    // gives the SAME bf16-rounded normed input the bf16-direct path consumes.
    let mut f32_scratch_ready = false;

    // Raw pointers captured once (GPU pointers don't alias; the borrow_bytes
    // aliases are non-owning and stable across the kernel calls below).
    let scratch_bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
    let qkv_bf16_ptr      = buf.qkv_bf16.as_ref().unwrap().as_mut_ptr();
    let qkv_conv_bf16_ptr = buf.qkv_conv_bf16.as_ref().unwrap().as_mut_ptr();
    let gate_bf16_ptr     = buf.gate_bf16.as_ref().unwrap().as_mut_ptr();
    let alpha_bf16_ptr    = buf.alpha_bf16.as_ref().unwrap().as_mut_ptr();
    let beta_bf16_ptr     = buf.beta_bf16.as_ref().unwrap().as_mut_ptr();
    let q_expanded_bf16_ptr = buf.q_expanded_bf16.as_ref().unwrap().as_mut_ptr();
    let k_expanded_bf16_ptr = buf.k_expanded_bf16.as_ref().unwrap().as_mut_ptr();
    let gdn_out_bf16_ptr  = buf.gdn_out_bf16.as_ref().unwrap().as_mut_ptr();

    // bf16-OUT oneDNN dense projection (now via the FIXED dedicated
    // PGQ_BF16_BF16_OUT descriptor). Default ON within the bf16-prefill gate:
    //  * It writes the projection result straight to the bf16 shadow (qkv_bf16
    //    / gate_bf16) — no f32 intermediate buffer (buf.qkv / buf.gate stay
    //    untouched), which is BOTH lower peak memory (the f32-out fallback
    //    materializes a seq*v_dim f32 gate = 64MB transient that, at chunk=4096
    //    on a 26GB iGPU with ~890MB headroom, tipped the q8_0 oneDNN GEMM into
    //    UR_RESULT_ERROR_OUT_OF_RESOURCES → 503) AND consistent (oneDNN
    //    accumulates f32, truncates ONCE to bf16 == the f32-out + sync path).
    //  * Verified by kernel-design-impl: bit-exact vs f32 at seq{65,117,413,4096}
    //    after the PGQ_BF16_BF16_OUT fix (was PGQ_MOE_BF16_BF16, which diverged).
    // It only engages at m > 64 (covered K-quant/Q8_0); m <= 64 returns -1 and
    // takes the f32-out + sync fallback below (small partial chunks).
    //
    // DEFAULT-OFF (opt-in via LAIATH_GDN_PREFILL_BF16OUT=1): bf16-OUT projections
    // round qkv/gate/attn_out to bf16, but the pure-Q4_0 MTP draft head's o_proj
    // can ONLY do f32-out (Q4_0 has no bf16-out GEMM), and decode/verify (m<=15)
    // never takes the m>64 bf16-out branch. So bf16-out main-prefill diverges from
    // the f32-out MTP-draft/verify state -> MTP accept drops ~5pp (perf-sweep 32K:
    // 0.95->0.90). This is a main/MTP representation-consistency mismatch, NOT a
    // precision bug (per-layer dump confirms bf16-out matches gold f32 BETTER than
    // f32-out-with-bf16-compute). Mirrors the FA o_proj fix (attention.rs). Keep
    // f32-out by default so main-prefill stays consistent with the f32-out MTP/decode
    // o_proj; opt-in only with the bf16 residual carrier where the memory win applies.
    // NOTE: the GDN o_proj (step 14 below) is UNCONDITIONALLY bf16-out — it is
    // accept-NEUTRAL (verified: committed state has GDN o_proj bf16-out + FA o_proj
    // f32-out and perf-sweep 32K accept 0.988/0.973 == f32 baseline). Only the FA
    // o_proj was accept-sensitive (it writes the residual the MTP draft consumes via
    // a path the f32-out MTP/verify mismatches); GDN o_proj's attn_out feeds the same
    // residual but its bf16 rounding evidently stays consistent with decode/MTP.
    // QKV + gate projection bf16-OUT is ACCEPT-NEUTRAL (default ON): qkv_bf16 / gate_bf16
    // feed ONLY the internal GDN conv-chain (transpose→conv1d→expand→swiglu), never the
    // snapshotted recurrent state or attn_out that the MTP draft/verify consume. So unlike
    // the o_proj (which IS accept-sensitive and stays f32-out), routing qkv/gate bf16-OUT
    // changes nothing the draft sees — it just SKIPS the per-layer f32-out + sync_to_bf16
    // round-trip (2 syncs × seq × {qkv_dim, v_dim} per GDN layer × chunks — a measured
    // prefill-TTFT cost). The conv-chain reads the SAME bf16 values either way (sync target
    // vs direct write). Opt out with LAIATH_GDN_PREFILL_QKVGATE_BF16OUT=0.
    let try_qkvgate_bf16out = std::env::var("LAIATH_GDN_PREFILL_QKVGATE_BF16OUT")
        .ok().as_deref() != Some("0");

    // Issue #841 root-cause fix-attempt #1 (targeted, 2026-07-07): route ONLY
    // GDN's own QKV projection through the non-oneDNN "aosparity" kernel
    // (laiath_dequant_matvec_q{4,5,6}_k_soa_aosparity /
    // laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd -- see utils.rs
    // quant_matvec_batched_soa_kq's doc comment: "bit-identical to the AOS
    // scalar kernel ... same warp reduction order", NOT device-JIT-tuned like
    // oneDNN's GEMM). LAIATH_LAYER_TRACE sub-stage bisection localized the
    // PTL-vs-local divergence to exactly this call site
    // (gdn_bf16_post_qkv_proj, the first GDN-specific op on input already
    // proven bit-identical up to L3). The blanket LAIATH_PREFILL_M64_ONEDNN=0
    // gate was tried first and REJECTED: it also disables FA's own bf16
    // projection (shared gate), which has no working fallback for multi-chunk
    // prefill continuation and hard-fails ("FA bf16 Q+gate projection rc=-1")
    // -- this env var only touches GDN's QKV call site, FA is untouched.
    let force_gdn_qkv_aosparity = laiath_diag::diag_env!("LAIATH_GDN_QKV_FORCE_AOSPARITY").ok().as_deref() == Some("1");
    // Round-2 (ADR): opt-in vector-accumulate variant of the Q8_0 AOS-parity
    // kernel (shorter per-block critical path — one FMA vs a 5-level reduce
    // tree). Only meaningful when FORCE_AOSPARITY is also set; A/B + instant
    // rollback knob. Default off keeps round-1's scalar-accumulate kernel.
    let use_aosparity_vecacc = laiath_diag::diag_env!("LAIATH_AOSPARITY_VECACC").ok().as_deref() == Some("1");
    let mut gdn_qkv_aosparity_done = false;
    if force_gdn_qkv_aosparity {
        if !f32_scratch_ready {
            bf16_act::bf16_to_f32(
                buf.scratch_bf16.as_ref().unwrap(), &buf.scratch, seq_len * hidden_size);
            f32_scratch_ready = true;
        }
        if let Some(kq) = &gdn.attn_qkv_kq_soa {
            // BUG FIX (2026-07-07): originally wrote into buf.qkv.as_mut_ptr()
            // as "obviously safe scratch space" -- WRONG. Under the active
            // Stage-3 bf16 overlay (LAIATH_GDN_PREFILL_BF16, default ON;
            // confirmed active here via the elem_size=2 traces), buf.qkv's
            // f32 allocation is deliberately SHRUNK to just host
            // qkv_conv_bf16 as an alias (scratch.rs:723,
            // qkv_own_bf16 = (seq_len*qkv_dim*2).div_ceil(4) elements --
            // ~HALF the size of a full seq_len*qkv_dim f32 array). Writing a
            // full-size f32 array there is a ~2x buffer overflow, corrupting
            // adjacent GPU memory -- this, not "GDN recurrent-state
            // sensitivity", was the actual cause of the total/immediate
            // generation corruption seen in the full BFCL run. Use a
            // dedicated temporary allocation instead, sized exactly right,
            // so there is no aliasing risk.
            let qkv_scratch = gpu.alloc::<f32>(seq_len * qkv_dim)?;
            let scratch_ptr = buf.scratch.as_ptr();
            let qkv_out_ptr = qkv_scratch.as_mut_ptr();
            let rc_aos: i32 = unsafe {
                match (gdn.attn_qkv_dtype, kq) {
                    (12, super::super::weights::KQuantSoa::Q4K { d, dmin, scales, qs }) => {
                        let mut rc_total = 0;
                        for t in 0..seq_len {
                            let ip = scratch_ptr.add(t * hidden_size);
                            let op = qkv_out_ptr.add(t * qkv_dim);
                            let rc = laiath_kernels::dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                                ip, op, qkv_dim as i32, hidden_size as i32);
                            if rc != 0 { rc_total = rc; break; }
                        }
                        rc_total
                    }
                    (13, super::super::weights::KQuantSoa::Q5K { d, dmin, scales, qh, qs }) => {
                        let mut rc_total = 0;
                        for t in 0..seq_len {
                            let ip = scratch_ptr.add(t * hidden_size);
                            let op = qkv_out_ptr.add(t * qkv_dim);
                            let rc = laiath_kernels::dequant::laiath_dequant_matvec_q5_k_soa_aosparity(
                                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qh.as_ptr(), qs.as_ptr(),
                                ip, op, qkv_dim as i32, hidden_size as i32);
                            if rc != 0 { rc_total = rc; break; }
                        }
                        rc_total
                    }
                    (14, super::super::weights::KQuantSoa::Q6K { ql, qh, scales, d }) => {
                        let mut rc_total = 0;
                        for t in 0..seq_len {
                            let ip = scratch_ptr.add(t * hidden_size);
                            let op = qkv_out_ptr.add(t * qkv_dim);
                            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                                ip, op, qkv_dim as i32, hidden_size as i32);
                            if rc != 0 { rc_total = rc; break; }
                        }
                        rc_total
                    }
                    (8, super::super::weights::KQuantSoa::Q8_0 { scales, values }) => {
                        // Batched AOS-parity: ONE launch reads each weight block
                        // once and fans it out (FMA) across all seq_len tokens,
                        // replacing the per-token for-loop that re-read the full
                        // ~8.5 MB weight matrix every token. Bit-identical to the
                        // M=1 kernel called seq_len times (verified byte-for-byte
                        // in q8_0_aosparity_m_equiv_test for seq_len in
                        // {1,8,16,32,48,64} and TM tiles {1,2,4,8,16}), so #893's
                        // device-independent reduction guarantee is preserved.
                        // scratch [seq_len, hidden] = [m, ncols]; qkv_out
                        // [seq_len, qkv_dim] = [m, nrows] — layouts already match.
                        if use_aosparity_vecacc {
                            // Round-2 vector-accumulate variant (opt-in). Same
                            // batched layout/contract as round-1's kernel, only
                            // the per-block accumulation differs.
                            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(
                                scales.as_ptr(), values.as_ptr(),
                                scratch_ptr, qkv_out_ptr,
                                qkv_dim as i32, hidden_size as i32, seq_len as i32)
                        } else {
                            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(
                                scales.as_ptr(), values.as_ptr(),
                                scratch_ptr, qkv_out_ptr,
                                qkv_dim as i32, hidden_size as i32, seq_len as i32)
                        }
                    }
                    _ => -1, // dtype not covered -> fall through to normal dispatch below
                }
            };
            if rc_aos == 0 {
                bf16_act::sync_to_bf16(&qkv_scratch, &buf.qkv_bf16, seq_len * qkv_dim);
                gdn_qkv_aosparity_done = true;
            }
        }
    }

    // 1. QKV projection: scratch_bf16 → qkv_bf16 (f32-out + sync, or bf16out — default ON).
    let rc = if gdn_qkv_aosparity_done {
        0
    } else if try_qkvgate_bf16out {
        unsafe {
            quant_matvec_batched_soa_kq_bf16out(
                gdn.attn_qkv_dtype, &gdn.attn_qkv_kq_soa,
                scratch_bf16_ptr, qkv_bf16_ptr, m, qkv_dim as i32, hidden_size as i32)
        }
    } else { -1 };
    if rc != 0 {
        if !f32_scratch_ready {
            bf16_act::bf16_to_f32(
                buf.scratch_bf16.as_ref().unwrap(), &buf.scratch, seq_len * hidden_size);
            f32_scratch_ready = true;
        }
        let rc = unsafe {
            quant_matvec_batched_soa_kq_bf16in(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(),
                &gdn.attn_qkv_soa, &gdn.attn_qkv_kq_soa,
                Some(scratch_bf16_ptr),
                buf.scratch.as_ptr(), buf.qkv.as_mut_ptr(),
                m, qkv_dim as i32, hidden_size as i32, gpu)
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill QKV projection (f32 fallback) rc={rc}")); }
        bf16_act::sync_to_bf16(&buf.qkv, &buf.qkv_bf16, seq_len * qkv_dim);
    }

    // DEBUG (2026-07-07): the full-conversation A/B with LAIATH_GDN_QKV_
    // FORCE_AOSPARITY=1 produced degenerate/repeated-token generation on
    // BOTH PTL and local -- not just cross-device numerical noise, something
    // is actually wrong with that path. This common check runs regardless of
    // which of the 3 branches above populated qkv_bf16 (aosparity / bf16out /
    // bf16in-fallback), so the SAME code can sanity-check either scenario
    // across two separate local runs (one with the force flag on, one off)
    // for a same-device, same-kernel-family comparison.
    if laiath_diag::diag_env!("LAIATH_DBG_GDN_QKV_AOSPARITY").ok().as_deref() == Some("1") {
        gpu.sync();
        let n = seq_len * qkv_dim;
        let mut host_u16 = vec![0u16; n];
        if buf.qkv_bf16.as_ref().unwrap().copy_to_host(&mut host_u16).is_ok() {
            let host: Vec<f32> = host_u16.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            let n_nan = host.iter().filter(|v| v.is_nan()).count();
            let n_inf = host.iter().filter(|v| v.is_infinite()).count();
            let max_abs = host.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let sum_sq: f64 = host.iter().map(|&v| (v as f64) * (v as f64)).sum();
            eprintln!(
                "[dbg-gdn-qkv] L={layer_idx} aosparity={gdn_qkv_aosparity_done} seq_len={seq_len} qkv_dim={qkv_dim} \
                 n_nan={n_nan} n_inf={n_inf} max_abs={max_abs:.6} L2={:.6} first8={:?}",
                sum_sq.sqrt(), &host[..8.min(n)]
            );
        }
    }

    // 2. Gate projection: scratch_bf16 → gate_bf16 (bf16out — default ON, accept-neutral).
    let rc = if try_qkvgate_bf16out {
        unsafe {
            quant_matvec_batched_soa_kq_bf16out(
                gdn.attn_gate_dtype, &gdn.attn_gate_kq_soa,
                scratch_bf16_ptr, gate_bf16_ptr, m, v_dim as i32, hidden_size as i32)
        }
    } else { -1 };
    if rc != 0 {
        if !f32_scratch_ready {
            bf16_act::bf16_to_f32(
                buf.scratch_bf16.as_ref().unwrap(), &buf.scratch, seq_len * hidden_size);
        }
        let rc = unsafe {
            quant_matvec_batched_soa_kq_bf16in(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(),
                &gdn.attn_gate_soa, &gdn.attn_gate_kq_soa,
                Some(scratch_bf16_ptr),
                buf.scratch.as_ptr(), buf.gate.as_mut_ptr(),
                m, v_dim as i32, hidden_size as i32, gpu)
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill gate projection (f32 fallback) rc={rc}")); }
        bf16_act::sync_to_bf16(&buf.gate, &buf.gate_bf16, seq_len * v_dim);
    }

    // 3+4. Alpha + Beta (f32 raw weights, bf16-in → bf16-out, fused multi-M).
    if laiath_diag::diag_env!("LAIATH_DBG_NANCHECK").is_ok() {
        eprintln!(
            "[nancheck-ab] il={layer_idx} ssm_alpha_ptr={:?} ssm_beta_ptr={:?} same_ptr={} \
             alpha_out_ptr={:?} beta_out_ptr={:?} same_out_ptr={} n_v_heads={n_v_heads} hidden_size={hidden_size} m={m}",
            gdn.ssm_alpha.as_ptr(), gdn.ssm_beta.as_ptr(),
            gdn.ssm_alpha.as_ptr() == gdn.ssm_beta.as_ptr(),
            alpha_bf16_ptr, beta_bf16_ptr, alpha_bf16_ptr == beta_bf16_ptr,
        );
        // ADR-007 Phase 4 root cause (2026-08-17, kernel-design-impl): the
        // all-zero α/β output is NOT a kernel bug — `laiath_matvec_f32w_bf16io
        // _m_ab` is verified correct at this exact shape (nrows=48, ncols=5120,
        // m=64, the non-multiple-of-2048 scalar fallback) by
        // `laiath-kernels/tests/gdn_f32w_bf16io_harness.rs::
        // correctness_f32w_bf16io_m_ab_qwen38_shape`. The INPUT is zero:
        // `forward_qwen` (forward/qwen/prefill.rs:151-158) writes the
        // top-of-layer attn RMSNorm result only into the f32 `buf.scratch` and
        // never populates the `buf.scratch_bf16` shadow, while `bf16_prefill_ok`
        // below gates on `buf.scratch_bf16.is_some()` (existence, not liveness).
        // QKV and gate outputs are all-zero too, for the same reason.
        gpu.sync();
        let n_in = seq_len * hidden_size;
        let mut inp = vec![0u16; n_in];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                inp.as_mut_ptr() as *mut u8, scratch_bf16_ptr as *const u8, (n_in * 2) as i64);
        }
        eprintln!("[nancheck-ab] il={layer_idx} INPUT scratch_bf16 nonzero={}/{n_in}",
            inp.iter().filter(|&&x| x != 0).count());
    }
    // plan.md C-AB-PREFILL: bit-identical to fused1 (V47), tiled for prefill rows.
    let rc = unsafe {
        laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m_ab_prefill(
            gdn.ssm_alpha.as_ptr() as *const f32,
            gdn.ssm_beta.as_ptr()  as *const f32,
            scratch_bf16_ptr,
            alpha_bf16_ptr, beta_bf16_ptr,
            n_v_heads as i32, hidden_size as i32, m)
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill alpha+beta projection (ab_prefill) rc={rc}")); }
    if laiath_diag::diag_env!("LAIATH_DBG_NANCHECK").is_ok() {
        gpu.sync();
        let n = (n_v_heads * seq_len) as usize;
        let mut a_h = vec![0u16; n];
        let mut b_h = vec![0u16; n];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(a_h.as_mut_ptr() as *mut u8, alpha_bf16_ptr as *const u8, (n*2) as i64);
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(b_h.as_mut_ptr() as *mut u8, beta_bf16_ptr as *const u8, (n*2) as i64);
        }
        let a_f: Vec<f32> = a_h.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect();
        let b_f: Vec<f32> = b_h.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect();
        eprintln!("[nancheck-ab] il={layer_idx} alpha_first4={:?} beta_first4={:?} bytes_equal={}",
            &a_f[..4.min(n)], &b_f[..4.min(n)], a_h == b_h);
    }

    // Issue #841 PTL-vs-local sub-stage bisection: all 4 projections
    // (QKV/gate/alpha/beta) done -- trace before the conv chain runs.
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, qkv_bf16_ptr as *const u16, qkv_dim * seq_len, layer_idx, "gdn_bf16_post_qkv_proj");
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, gate_bf16_ptr as *const u16, v_dim * seq_len, layer_idx, "gdn_bf16_post_gate_proj");
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, alpha_bf16_ptr as *const u16, n_v_heads * seq_len, layer_idx, "gdn_bf16_post_alpha_proj");
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, beta_bf16_ptr as *const u16, n_v_heads * seq_len, layer_idx, "gdn_bf16_post_beta_proj");

    // Coarse per-substep timing for the bf16 conv-chain (env
    // LAIATH_PROFILE_GDN_SUBSTEPS=1) — accumulates into the existing profiler
    // buckets so `dump()` reports them. Each call gpu.sync()s, so only enable
    // for profiling.
    let prof = gdn_profile::enabled();

    // 5. Transpose [seq, qkv_dim] → [qkv_dim, seq]  (qkv_bf16 → qkv_conv_bf16).
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = unsafe {
        elementwise::laiath_esimd_transpose_seq_chfirst_bf16(
            qkv_bf16_ptr as *const u16, qkv_conv_bf16_ptr, m, qkv_dim as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill transpose rc={rc}")); }
    if prof { gpu.sync(); gdn_profile::TRANSPOSE.add(t0.unwrap().elapsed().as_micros() as u64); }

    // 6. Depthwise causal conv1d (qkv_conv_bf16 → qkv_bf16, out-of-place).
    //    History replay: stage the f32 conv tail into the bf16 state buffer,
    //    run with conv_states != null, then propagate the updated bf16 tail
    //    back to f32 conv_state_gpu (the cross-chunk carrier).
    let t0_conv = if prof { Some(std::time::Instant::now()) } else { None };
    if is_history_replay {
        // Stage A: bf16 carrier → conv_state_gpu_bf16 already holds the prior
        // chunk's tail (the caller swaps the bf16 per-session conv state in/out),
        // so skip the f32→bf16 stage-in and the bf16→f32 propagate. The kernel
        // reads + writes conv_state_gpu_bf16 directly. f32-carrier path keeps the
        // round-trips.
        if !state_carrier_is_bf16 {
            bf16_act::f32_to_bf16(
                &buf.conv_state_gpu,
                buf.conv_state_gpu_bf16.as_ref().unwrap(),
                qkv_dim * conv_pad);
        }
        let conv_state_bf16_ptr = buf.conv_state_gpu_bf16.as_ref().unwrap().as_mut_ptr();
        let rc = unsafe {
            elementwise::laiath_conv1d_depthwise_bf16(
                qkv_conv_bf16_ptr as *const u16, gdn.ssm_conv1d.as_ptr(),
                qkv_bf16_ptr, qkv_dim as i32, m, kernel_size as i32,
                conv_state_bf16_ptr, 1)
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill conv1d (history) rc={rc}")); }
        if !state_carrier_is_bf16 {
            // Propagate updated bf16 tail back to the f32 cross-chunk carrier.
            bf16_act::bf16_to_f32(
                buf.conv_state_gpu_bf16.as_ref().unwrap(),
                &buf.conv_state_gpu,
                qkv_dim * conv_pad);
        }
    } else {
        // No-state forward path: zero left-pad (conv_states = null).
        let rc = unsafe {
            elementwise::laiath_conv1d_depthwise_bf16(
                qkv_conv_bf16_ptr as *const u16, gdn.ssm_conv1d.as_ptr(),
                qkv_bf16_ptr, qkv_dim as i32, m, kernel_size as i32,
                std::ptr::null_mut(), 0)
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill conv1d rc={rc}")); }
    }

    if prof { gpu.sync(); gdn_profile::CONV1D.add(t0_conv.unwrap().elapsed().as_micros() as u64); }

    // 7. In-place SiLU on the conv output (qkv_bf16, flat [qkv_dim*seq]).
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = unsafe {
        elementwise::laiath_esimd_silu_bf16(
            qkv_bf16_ptr as *const u16, qkv_bf16_ptr, (qkv_dim * seq_len) as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill SiLU rc={rc}")); }
    if prof { gpu.sync(); gdn_profile::SILU.add(t0.unwrap().elapsed().as_micros() as u64); }

    // 8. Split + GQA expand (qkv_bf16 [qkv_dim, seq] → q/k_expanded + gdn_out).
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = unsafe {
        elementwise::laiath_esimd_qkv_split_expand_seq_bf16(
            qkv_bf16_ptr as *const u16,
            q_expanded_bf16_ptr, k_expanded_bf16_ptr, gdn_out_bf16_ptr,
            m, n_qk_heads as i32, n_v_heads as i32, s_k as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill split_expand rc={rc}")); }
    if prof { gpu.sync(); gdn_profile::SPLIT_EXPAND.add(t0.unwrap().elapsed().as_micros() as u64); }

    // ADR-007 Phase 4 bring-up (T2): dump the live bf16 carriers directly.
    // Previously this staged the bf16 carriers into the f32
    // q_expanded/k_expanded/gdn_out scratch buffers via device-side
    // bf16_to_f32 writes so dump_gdn_raw could write a uniform npy format
    // across both the f32 and bf16 prefill paths — but those f32 buffers are
    // overlay-aliased to bf16-width donor regions (gate_bf16/q_expanded_bf16/
    // k_expanded_bf16, see scratch.rs's bf16 overlay map), so an f32-sized
    // write there is a ~2x overrun that silently clobbered live carrier
    // state. dump_gdn_raw is now generic over the element type and reads
    // straight off the device (d2h + host-side widen, no device writes), so
    // pass the bf16 pointers directly instead of re-staging them as f32.
    if laiath_diag::diag_env!("LAIATH_DUMP_GDN_RAW").is_ok() {
        dump_gdn_raw(
            gpu,
            q_expanded_bf16_ptr as *const u16, k_expanded_bf16_ptr as *const u16, gdn_out_bf16_ptr as *const u16,
            seq_len, n_v_heads, s_k, layer_idx);
    }

    // Issue #841 PTL-vs-local sub-stage bisection: conv1d+SiLU+split/expand
    // done -- these are the direct inputs gdn_post_conv consumes (gate+sigmoid
    // + recurrence + rmsnorm+swiglu traces are inside that shared function).
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, q_expanded_bf16_ptr as *const u16, n_v_heads * s_k * seq_len, layer_idx, "gdn_bf16_post_split_q");
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, k_expanded_bf16_ptr as *const u16, n_v_heads * s_k * seq_len, layer_idx, "gdn_bf16_post_split_k");
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, gdn_out_bf16_ptr as *const u16, v_dim * seq_len, layer_idx, "gdn_bf16_post_split_v");

    // 9-13. gate/sigmoid/recurrence/norm/swiglu — bf16 shared pipeline.
    //
    // GDN recurrent-state continuity: the cross-chunk carrier is the f32
    // buf.gdn_state (swapped in/out of gc.gdn_states by the prefill caller).
    //
    // f32 recurrent carrier (#819): in the default path (state_carrier_is_bf16
    // == false) the recurrence now reads/writes the f32 buf.gdn_state DIRECTLY
    // via the f32-state kernel — no f32↔bf16 round-trip at the chunk boundary.
    // That round-trip was pure precision loss on the [128,128] accumulator and
    // compounded with token count (the long-context Qwen3.6 GDN divergence).
    //
    // The bf16-state carrier opt-in (state_carrier_is_bf16 == true, only under
    // LAIATH_GDN_BF16_STATE=1 on the resident-cache 32K chunked path) keeps the
    // legacy bf16-carrier recurrence: the caller already swapped the live
    // per-session bf16 state into buf.gdn_state_bf16, so we must NOT read the
    // (stale) f32 buf.gdn_state. prefer_f32_state = !state_carrier_is_bf16.
    {
        use super::precision::Bf16;
        gdn_post_conv::<Bf16>(gdn, buf, seq_len, n_qk_heads, n_v_heads, s_k, s_v, v_dim, layer_idx, None, None, !state_carrier_is_bf16, gpu, false, false)?;
    }

    // 14. Output projection: gdn_out_bf16 [seq, v_dim] → attn_out_bf16 [seq,
    //     hidden] via the bf16-OUT GEMM (PGQ_BF16_BF16_OUT, f32-accumulate /
    //     truncate-once). Then sync_from_bf16(attn_out_bf16 → attn_out f32) so
    //     the f32 residual consumer reads the SAME bf16-rounded value
    //     (consistency contract). Going bf16-OUT (vs the old bf16-in → f32-out)
    //     (a) makes ALL GDN GEMM outputs bf16 per directive, and (b) removes the
    //     seq*v_dim f32 gdn_out transient + the f32-out q8_0 oneDNN scratch that
    //     OOM'd at chunk=4096 on the ~990MB-headroom iGPU. m<=64 / uncovered
    //     dtype → f32-out + sync fallback below.
    let gdn_out_bf16_cptr = buf.gdn_out_bf16.as_ref().unwrap().as_ptr();
    let attn_out_bf16_mptr = buf.attn_out_bf16.as_ref().unwrap().as_mut_ptr();
    let rc = unsafe {
        super::super::utils::quant_matvec_batched_soa_kq_bf16out(
            gdn.ssm_out_dtype, &gdn.ssm_out_kq_soa,
            gdn_out_bf16_cptr, attn_out_bf16_mptr,
            m, hidden_size as i32, v_dim as i32)
    };
    if rc == 0 {
        // bf16-out succeeded: propagate to f32 attn_out for the residual add.
        // bf16 main4 residual carrier: when the caller's residual add is the
        // bf16-fused `laiath_fused_add_rms_norm_bf16` reading attn_out_bf16
        // DIRECTLY (skip_attn_out_f32_sync=true, set only by prefill_from_pos
        // under LAIATH_GDN_PREFILL_BF16_RESIDUAL), the seq*hidden bf16→f32
        // sync_from_bf16 here is dead — and it is THE per-layer GDN o_proj
        // conversion that regresses prefill TTFT. Other callers (prefill_with_
        // cache, MTP verify, decode) keep the f32 attn_out consumer, so they
        // pass false and the sync runs. attn_out_bf16 is always the producer.
        if !skip_attn_out_f32_sync {
            bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, seq_len * hidden_size);
        }
    } else {
        // Fallback (m<=64 or uncovered dtype): bf16-in → f32-out + sync_to_bf16.
        bf16_act::bf16_to_f32(
            buf.gdn_out_bf16.as_ref().unwrap(), &buf.gdn_out, seq_len * v_dim);
        let rc = unsafe {
            super::super::utils::quant_matvec_batched_soa_kq_bf16in(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(),
                &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa,
                Some(gdn_out_bf16_cptr),
                buf.gdn_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                m, hidden_size as i32, v_dim as i32, gpu)
        };
        if rc != 0 { return Err(anyhow::anyhow!("GDN bf16-prefill output projection rc={rc}")); }
        bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, seq_len * hidden_size);
    }

    // Conv-state save support: the cold-prefill caller (`prefill_with_cache`
    // and `prefill_from_pos` when gpu_cache.is_none()) reads buf.qkv_conv
    // (f32, channels-first [qkv_dim, seq] PRE-conv) via
    // `laiath_gdn_save_conv_state` to seed decode's conv1d history. The bf16
    // path produced the pre-conv channels-first values in qkv_conv_bf16 (the
    // transpose target), not the f32 qkv_conv. Convert them back here so the
    // caller's save reads correct (bf16-rounded) values.
    //
    // Ordering safety: under the bf16 overlay the f32 qkv_conv buffer hosts
    // qkv_bf16 (lower) + norm_buf_bf16 (upper). Both are DEAD at this point
    // (qkv_bf16 consumed by the transpose; norm_buf_bf16 consumed by the
    // recurrence → swiglu → o_proj above), so overwriting qkv_conv f32 is
    // safe. qkv_conv_bf16 aliases the f32 `qkv` donor (untouched after the
    // conv read it), so the source is intact.
    //
    // SKIPPED when need_qkv_conv_f32 == false (resident gpu_cache / 32K chunked
    // path): the caller carries conv history in-kernel via conv_state_gpu and
    // never reads f32 qkv_conv, so this conversion is pure waste.
    //
    // When need_qkv_conv_f32 == true (cold prefill_with_cache / gpu_cache.none):
    // the ONLY consumer of the f32 qkv_conv is `laiath_gdn_save_conv_state`,
    // which reads just the LAST `conv_pad` (=3) columns of the [qkv_dim, seq]
    // buffer to seed decode conv1d history. Reconstructing the FULL
    // seq*qkv_dim slab to f32 here (4096*qkv_dim) just to read 3*qkv_dim of it
    // was the dominant bf16 prefill-TTFT regression (~1365× over-conversion,
    // 30 GDN layers × 8 chunks at 32K). Instead, write the 3-column conv state
    // DIRECTLY from the bf16 qkv_conv_bf16 (same [qkv_dim, seq] layout) into
    // conv_state_new via the bf16-input save kernel, and signal the caller to
    // SKIP its now-redundant f32 save. conv_state_new is f32 (decode state).
    if need_qkv_conv_f32 {
        let rc = unsafe {
            elementwise::laiath_gdn_save_conv_state_bf16(
                buf.qkv_conv_bf16.as_ref().unwrap().as_ptr(),
                buf.conv_state_new.as_mut_ptr(),
                qkv_dim as i32, seq_len as i32, conv_pad as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("GDN bf16-prefill save_conv_state_bf16 rc={rc}"));
        }
    }
    let _ = layer_idx;

    Ok(())
}

// === Unified GDN decode pipeline (precision-polymorphic) ===

/// Opt-in replay-IO mode for `gdn_forward_batched_decode` (verify, m >= 2).
/// q/k/v/g/beta are caller-owned per-layer buffers written directly by the
/// producers; the recurrence reads `buf.gdn_state` (unmodified) and writes the
/// final f32 state to `state_out`, with no per-token state snapshots.
#[allow(dead_code)]
pub(crate) struct GdnReplayIo {
    pub state_out: *mut f32,
    pub q: *mut u16,
    pub k: *mut u16,
    pub v: *mut u16,
    pub g: *mut u16,
    pub beta: *mut u16,
}

/// Verify mega-fuse toggle (default ON; opt out via `LAIATH_VERIFY_MEGAFUSE=0`).
pub(crate) fn verify_megafuse_enabled() -> bool {
    std::env::var("LAIATH_VERIFY_MEGAFUSE").ok().as_deref() != Some("0")
}

/// Step 9 of the GDN pipeline: dispatch the recurrence kernel, preferring the
/// f32-state carrier (#819) to eliminate per-token bf16 truncation of the
/// [128,128] recurrent accumulator. Shared by `gdn_post_conv` and
/// `gdn_post_conv_no_gate` so the branchy fallback logic lives in one place.
///
///   * `state_snapshot_f32 = Some`  → f32-carrier VERIFY kernel (recurrent
///     state + per-token snapshots f32); rc == -1 is an Err (no bf16 fallback).
///   * `state_snapshot = Some` (f32 snap None) → legacy bf16-carrier verify.
///   * no snapshot + `prefer_f32_state` → f32-state decode/prefill kernel
///     reading `buf.gdn_state` directly; rc == -1 is an Err (no bf16 fallback).
///   * no snapshot + `!prefer_f32_state` → legacy bf16-state kernel (the
///     prefill bf16-carrier opt-in, live state in `buf.gdn_state_bf16`).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn gdn_recurrence_dispatch<P: super::precision::GdnPrecision>(
    buf: &mut ScratchBuffers,
    state_snapshot: Option<*mut P::Elem>,
    state_snapshot_f32: Option<*mut f32>,
    replay_io: Option<&GdnReplayIo>,
    prefer_f32_state: bool,
    seq_len: usize,
    n_v_heads: usize,
    n_qk_heads: usize,
    s_k: usize,
    s_v: usize,
    scale: f32,
) -> Result<i32, anyhow::Error> {
    if let Some(io) = replay_io {
        // Replay-IO: caller-owned q/k/v/g/beta, state_in = buf.gdn_state (not
        // modified), final state -> io.state_out, no per-token snapshots.
        // Never falls back to another kernel (different numerics).
        let rc = unsafe {
            P::gated_delta_net_verify_f32state_io(
                io.q as *const P::Elem, io.k as *const P::Elem, io.v as *const P::Elem,
                io.g as *const P::Elem, io.beta as *const P::Elem,
                buf.gdn_state.as_ptr(), io.state_out, std::ptr::null_mut(),
                P::norm_buf_mut_ptr(buf),
                seq_len as i32, n_v_heads as i32, n_qk_heads as i32,
                s_k as i32, s_v as i32, scale,
            )
        };
        if rc == -1 {
            return Err(anyhow::anyhow!("gated_delta_net_verify_f32state_io unavailable (rc == -1)"));
        }
        return Ok(rc);
    }
    if state_snapshot.is_some() || state_snapshot_f32.is_some() {
        // f32-state verify kernel (#819 parity): recurrent carrier + snapshots
        // stay f32, matching AR decode/prefill. When the f32 snapshot buffer is
        // wired, rc == -1 is an Err (no bf16-carrier fallback on the f32 path);
        // the bf16-carrier verify runs only when no f32 snapshot is wired.
        let rc_f32 = if let Some(snap_f32) = state_snapshot_f32 {
            unsafe {
                P::gated_delta_net_verify_f32state(
                    P::q_expanded_ptr(buf), P::k_expanded_ptr(buf), P::gdn_out_ptr(buf),
                    P::alpha_ptr(buf), P::beta_ptr(buf),
                    buf.gdn_state.as_mut_ptr(), snap_f32, P::norm_buf_mut_ptr(buf),
                    seq_len as i32, n_v_heads as i32, n_qk_heads as i32,
                    s_k as i32, s_v as i32, scale,
                )
            }
        } else {
            -1
        };
        if let Some(rc) = crate::model::session_cache::gdn_f32_carrier_rc(
            rc_f32, state_snapshot_f32.is_some(), "gated_delta_net_verify_f32state",
        )? {
            return Ok(rc);
        }
        // Opt-in bf16-carrier verify (LAIATH_GDN_VERIFY_F32STATE=0): only reached
        // with no f32 snapshot, so the bf16 snapshot pointer must be present.
        let snap = state_snapshot.ok_or_else(|| anyhow::anyhow!(
            "gated_delta_net_verify bf16-carrier path requires state_snapshot bf16 pointer"))?;
        Ok(unsafe {
            P::gated_delta_net_verify(
                P::q_expanded_ptr(buf), P::k_expanded_ptr(buf), P::gdn_out_ptr(buf),
                P::alpha_ptr(buf), P::beta_ptr(buf),
                P::gdn_state_mut_ptr(buf), snap, P::norm_buf_mut_ptr(buf),
                seq_len as i32, n_v_heads as i32, n_qk_heads as i32,
                s_k as i32, s_v as i32, scale,
            )
        })
    } else {
        // No-snapshot (decode / prefill) recurrence. Prefer the f32-state kernel
        // to avoid bf16 state truncation. `prefer_f32_state == false` keeps the
        // legacy bf16-carrier kernel (prefill LAIATH_GDN_BF16_STATE=1 opt-in).
        let rc_f32 = if prefer_f32_state {
            unsafe {
                P::gated_delta_net_f32state(
                    P::q_expanded_ptr(buf), P::k_expanded_ptr(buf), P::gdn_out_ptr(buf),
                    P::alpha_ptr(buf), P::beta_ptr(buf),
                    buf.gdn_state.as_mut_ptr(), P::norm_buf_mut_ptr(buf),
                    seq_len as i32, n_v_heads as i32, n_qk_heads as i32,
                    s_k as i32, s_v as i32, scale,
                )
            }
        } else {
            -1
        };
        if let Some(rc) = crate::model::session_cache::gdn_f32_carrier_rc(
            rc_f32, prefer_f32_state, "gated_delta_net_f32state",
        )? {
            return Ok(rc);
        }
        Ok(unsafe {
            P::gated_delta_net(
                P::q_expanded_ptr(buf), P::k_expanded_ptr(buf), P::gdn_out_ptr(buf),
                P::alpha_ptr(buf), P::beta_ptr(buf),
                P::gdn_state_mut_ptr(buf), P::norm_buf_mut_ptr(buf),
                seq_len as i32, n_v_heads as i32, n_qk_heads as i32,
                s_k as i32, s_v as i32, scale,
            )
        })
    }
}

/// Steps 7–11 of the GDN forward pass (gate/sigmoid/recurrence/norm/swiglu),
/// unified across f32 and bf16 via compile-time monomorphization.
///
/// Covers the post-conv portion shared by ALL code paths (decode seq=1,
/// prefill, batched decode/verify). Projections (1-4), conv1d+split (5-6),
/// and output projection (13) are handled by the caller.
///
/// `state_snapshot`: when `Some(ptr)`, uses the verify variant of the GDN
/// recurrence that writes per-token state snapshots for speculative-decode
/// rollback. Only meaningful for Bf16 batched verify; F32 callers pass None.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn gdn_post_conv<P: super::precision::GdnPrecision>(
    gdn: &super::super::weights::GdnWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    n_qk_heads: usize,
    n_v_heads: usize,
    s_k: usize,
    s_v: usize,
    v_dim: usize,
    layer_idx: usize,
    state_snapshot: Option<*mut P::Elem>,
    state_snapshot_f32: Option<*mut f32>,
    prefer_f32_state: bool,
    gpu: &GpuDevice,
    prof: bool,
    sigmoid_gate: bool,
) -> Result<(), anyhow::Error> {
    gdn_post_conv_ex::<P>(gdn, buf, seq_len, n_qk_heads, n_v_heads, s_k, s_v, v_dim, layer_idx,
        state_snapshot, state_snapshot_f32, prefer_f32_state, gpu, prof, sigmoid_gate, false)
}

/// `gdn_post_conv` with `skip_norm_swiglu`: when true, steps 10+11 (rms_norm + swiglu into
/// `gdn_out`) and their trace/dump readers are skipped; the caller (12-10 S1 item D1, F32
/// prefill) computes them fused with the ssm_out input rotate from `norm_buf` / `gate`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn gdn_post_conv_ex<P: super::precision::GdnPrecision>(
    gdn: &super::super::weights::GdnWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    n_qk_heads: usize,
    n_v_heads: usize,
    s_k: usize,
    s_v: usize,
    v_dim: usize,
    // Issue #841 PTL-vs-local sub-stage bisection: which model layer this call
    // is processing, purely for the trace_raw_hash label below (LAIATH_LAYER_
    // TRACE=1). Not used for any behavioral branch.
    layer_idx: usize,
    state_snapshot: Option<*mut P::Elem>,
    // #819 parity: f32 per-token GDN state snapshot pointer. When Some (verify
    // branch), the recurrence uses the f32-carrier verify kernel (matching AR)
    // and writes f32 snapshots here. None keeps the legacy bf16-carrier verify.
    state_snapshot_f32: Option<*mut f32>,
    // When true, the no-snapshot (decode/prefill) recurrence prefers the f32-
    // state kernel reading `buf.gdn_state` directly (eliminating per-token bf16
    // truncation). False keeps the legacy bf16-carrier kernel reading the bf16
    // shadow — used by the prefill bf16-state opt-in (LAIATH_GDN_BF16_STATE=1),
    // where the live carrier is `buf.gdn_state_bf16`.
    prefer_f32_state: bool,
    gpu: &GpuDevice,
    prof: bool,
    // qwen4exp (DA-18): the output gate is sigmoid, not silu. False for every other arch.
    sigmoid_gate: bool,
    skip_norm_swiglu: bool,
) -> Result<(), anyhow::Error> {
    // 7+8. Alpha gate + Beta sigmoid (Fuse A partial: one kernel launch on bf16).
    // Independent outputs but same grid size (seq_len * n_v_heads).
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let total = (seq_len * n_v_heads) as i32;
    let rc = if seq_len > 1 && crate::model::utils::decode_order_m_active() {
        // DecodeOrderM (batched rot verify): the flat sigmoid's vector-chunk /
        // scalar-tail split depends on a row's offset in seq_len*n_v, so its
        // bits differ from the seq=1 decode. gdn_gate is per-element; the beta
        // sigmoid runs per row so each row equals the m=1 decode bitwise.
        let rc = unsafe {
            P::gdn_gate(P::alpha_ptr(buf), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(),
                P::alpha_mut_ptr(buf), total, n_v_heads as i32)
        };
        if rc != 0 { rc } else {
            unsafe { P::sigmoid_rows(P::beta_ptr(buf), P::beta_mut_ptr(buf),
                seq_len as i32, n_v_heads as i32) }
        }
    } else {
        unsafe {
            P::gdn_gate_sigmoid(
                P::alpha_ptr(buf), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(),
                P::alpha_mut_ptr(buf), total,
                P::beta_ptr(buf), P::beta_mut_ptr(buf), total,
                n_v_heads as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN gate+sigmoid fused failed")); }
    if prof { gpu.sync(); gdn_profile::POST_ALPHA_GATE.add(t0.unwrap().elapsed().as_micros() as u64); }
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, P::alpha_ptr(buf), seq_len * n_v_heads, layer_idx, "gdn_post_gate_alpha");
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, P::beta_ptr(buf), seq_len * n_v_heads, layer_idx, "gdn_post_sigmoid_beta");

    // 9. GDN recurrence (verify variant writes per-token state snapshots)
    let scale = 1.0 / (s_k as f32).sqrt();
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = gdn_recurrence_dispatch::<P>(
        buf, state_snapshot, state_snapshot_f32, None, prefer_f32_state,
        seq_len, n_v_heads, n_qk_heads, s_k, s_v, scale,
    )?;
    if rc != 0 { return Err(anyhow::anyhow!("GDN recurrence failed")); }
    if prof { gpu.sync(); gdn_profile::POST_RECURRENCE.add(t0.unwrap().elapsed().as_micros() as u64); }
    // ADR-007 Phase 4 L1/L2 bisection fix: the recurrence kernels write their
    // output to `dst` = P::norm_buf_mut_ptr(buf) (see gdn_recurrence_dispatch
    // above); P::gdn_out_ptr(buf) at this point still holds the V input
    // (unwritten by the recurrence), so the old trace here was mislabeled.
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, P::norm_buf_ptr(buf), seq_len * v_dim, layer_idx, "gdn_recurrence_out");
    dump_gdn_stage(gpu, P::norm_buf_ptr(buf), seq_len * v_dim, seq_len, v_dim, layer_idx, "recurrence_out");
    // buf.gdn_state is the f32 recurrent-state carrier regardless of P
    // (#819 f32-state carrier) -- always meaningful to compare directly.
    crate::model::forward::qwen::debug::trace_state_f32(gpu, &buf.gdn_state, buf.gdn_state.len().min(32), layer_idx, "gdn_post_recurrence_state");
    if skip_norm_swiglu {
        return Ok(());
    }

    // 10+11. RMSNorm + SwiGLU (Fuse B: one kernel launch on bf16 path).
    // bf16 precision uses laiath_rms_norm_swiglu_bf16_gdn. f32 fallback calls
    // rms_norm then swiglu (default trait impl).
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = if sigmoid_gate {
        let nrows = seq_len * n_v_heads;
        let rc = unsafe {
            P::rms_norm(
                P::norm_buf_ptr(buf), gdn.ssm_norm.as_ptr(), P::gdn_out_mut_ptr(buf),
                nrows as i32, s_v as i32, 1e-6,
            )
        };
        if rc != 0 {
            rc
        } else {
            unsafe { P::sigmoid_gate_mul(P::gate_ptr(buf) as *mut P::Elem, P::gdn_out_mut_ptr(buf), nrows * s_v) }
        }
    } else {
        unsafe {
            P::rms_norm_swiglu(
                P::norm_buf_ptr(buf), gdn.ssm_norm.as_ptr(),
                P::gate_ptr(buf), P::gdn_out_mut_ptr(buf),
                (seq_len * n_v_heads) as i32, s_v as i32, 1e-6,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN norm+swiglu failed")); }
    if prof { gpu.sync(); gdn_profile::POST_SWIGLU.add(t0.unwrap().elapsed().as_micros() as u64); }
    crate::model::forward::qwen::debug::trace_raw_hash(gpu, P::gdn_out_ptr(buf), seq_len * v_dim, layer_idx, "gdn_post_swiglu_out");
    dump_gdn_stage(gpu, P::gdn_out_ptr(buf), seq_len * v_dim, seq_len, v_dim, layer_idx, "post_swiglu_out");
    // z gate (SwiGLU gate input) — currently unverified upstream in the L1/L2
    // diagnosis; dumped alongside recurrence/post-swiglu for the 3-way split.
    dump_gdn_stage(gpu, P::gate_ptr(buf), seq_len * v_dim, seq_len, v_dim, layer_idx, "gate");

    Ok(())
}

/// Variant of `gdn_post_conv` that SKIPS steps 7+8 (gate + beta_sigmoid).
/// Used by the Mega-fuse Stage 2 path where those are already computed by the
/// fused conv1d+split+gate+sigmoid kernel.
#[cfg(feature = "sycl")]
fn gdn_post_conv_no_gate<P: super::precision::GdnPrecision>(
    gdn: &super::super::weights::GdnWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    n_qk_heads: usize,
    n_v_heads: usize,
    s_k: usize,
    s_v: usize,
    _v_dim: usize,
    state_snapshot: Option<*mut P::Elem>,
    state_snapshot_f32: Option<*mut f32>,
    replay_io: Option<&GdnReplayIo>,
    prefer_f32_state: bool,
    gpu: &GpuDevice,
    prof: bool,
) -> Result<(), anyhow::Error> {
    // Step 9: GDN recurrence (gate + beta already written by the fuse).
    let scale = 1.0 / (s_k as f32).sqrt();
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = gdn_recurrence_dispatch::<P>(
        buf, state_snapshot, state_snapshot_f32, replay_io, prefer_f32_state,
        seq_len, n_v_heads, n_qk_heads, s_k, s_v, scale,
    )?;
    if rc != 0 { return Err(anyhow::anyhow!("GDN recurrence failed")); }
    if prof { gpu.sync(); gdn_profile::POST_RECURRENCE.add(t0.unwrap().elapsed().as_micros() as u64); }

    // Step 10+11: RMSNorm + SwiGLU (Fuse B — kept separate per user's task #2).
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let rc = unsafe {
        P::rms_norm_swiglu(
            P::norm_buf_ptr(buf), gdn.ssm_norm.as_ptr(),
            P::gate_ptr(buf), P::gdn_out_mut_ptr(buf),
            (seq_len * n_v_heads) as i32, s_v as i32, 1e-6,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN norm+swiglu failed")); }
    if prof { gpu.sync(); gdn_profile::POST_SWIGLU.add(t0.unwrap().elapsed().as_micros() as u64); }

    Ok(())
}

/// Steps 5–6 of GDN decode (conv1d + split), precision-polymorphic.
/// Only valid for gpu_resident_state == true, seq_len == 1.
#[cfg(feature = "sycl")]
fn gdn_conv_decode<P: super::precision::GdnPrecision>(
    gdn: &super::super::weights::GdnWeights,
    buf: &mut ScratchBuffers,
    n_qk_heads: usize,
    n_v_heads: usize,
    s_k: usize,
    qkv_dim: usize,
) -> Result<(), anyhow::Error> {
    // Mega-fuse Stage 1: conv1d_decode_silu + qkv_split_expand in one kernel.
    // bf16 precision has a fused override (1 launch instead of 3). The f32
    // fallback runs the default trait impl (2 launches, same as before).
    //
    // NOTE: After this fused call, the fused kernel has written
    // `conv_state_new`. The `swap_conv_state` below still applies so that
    // `conv_state` holds the advanced state for the next decode step —
    // exactly matching the non-fused sequence.
    let rc = unsafe {
        P::conv1d_silu_split_expand(
            P::conv_state_ptr(buf),
            P::qkv_ptr(buf),
            gdn.ssm_conv1d.as_ptr(),
            P::conv_out_mut_ptr(buf),
            P::conv_state_new_mut_ptr(buf),
            P::q_expanded_mut_ptr(buf),
            P::k_expanded_mut_ptr(buf),
            P::gdn_out_mut_ptr(buf),
            n_qk_heads as i32, n_v_heads as i32, s_k as i32, qkv_dim as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("GDN conv1d+split_expand (fused) failed")); }
    P::swap_conv_state(buf);
    Ok(())
}

/// Multi-token GDN decode helper for `fast_batched_verify`. ACTIVE.
///
/// **bf16 fast path for M > 1**: mirrors the decode_step_fast bf16 GDN
/// pipeline (bf16 projections, bf16 conv1d_decode_silu, bf16 gate/sigmoid,
/// bf16 esimd_gdn recurrence, bf16 norm, bf16 swiglu) so the batched verify
/// produces the same numerical output as M sequential single-token steps.
///
/// Kernels without seq>1 variants (`laiath_conv1d_decode_silu_bf16`,
/// `laiath_qkv_split_expand_bf16`) are called in a tight inner M loop
/// passing per-token pointer offsets into the shared M-row scratch buffers.
/// Everything else (projections, gate, sigmoid, recurrence, norm, swiglu,
/// output proj) is one kernel call per layer taking seq_len = M.
///
/// Input:  buf.scratch_bf16 = normed hidden [M, hidden_size] (bf16).
/// Output: buf.attn_out_bf16 = GDN output [M, hidden_size] (bf16).
/// Side effects: advances buf.conv_state_gpu_bf16 + buf.gdn_state_bf16 by M.
///
/// Preconditions: all bf16 shadow buffers allocated (caller ensures
/// `LAIATH_BF16_ACT=1`); gdn.attn_qkv_dtype == 2 (Q4_0); SOA buffers
/// converted for every projection weight in this layer.
#[cfg(feature = "sycl")]
/// Batched-decode GDN forward (AR fast path and verify multi-M path).
///
/// `propagate_to_f32`: when `true`, the bf16-out path propagates
/// `attn_out_bf16 -> attn_out` (f32) at the end via `bf16_act::sync_from_bf16`
/// so f32 consumers (residual fallback, layer-0 seed) see the bf16-rounded
/// result. When `false`, the caller asserts that no f32 consumer of `attn_out`
/// will run before the next writer (AR steady-state where the post-attn-norm
/// uses `laiath_fused_add_rms_norm_bf16` reading `attn_out_bf16` directly).
/// Saves one `bf16_to_f32_copy` kernel launch per GDN layer per AR step
/// (~30 launches/round on Qwen3.6).
pub(crate) fn gdn_forward_batched_decode(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    _gpu: &GpuDevice,
    _layer_idx: usize,
    // `(bf16 state snapshot, conv state snapshot)`. `Some` marks this as a
    // verify call and REQUIRES the conv snapshot — `rollback_gdn_to_committed`
    // restores conv from it unconditionally. ADR-018 Change A: the bf16 state
    // snapshot is separately optional, since it is only allocated when the
    // f32-carrier verify kernel is unavailable.
    pertok_snapshots: Option<(Option<*mut u16>, *mut u16)>,
    // #819 parity: f32 per-token GDN state snapshot pointer. When Some, the
    // verify recurrence uses the f32-carrier kernel (matching AR) and writes
    // f32 snapshots here; rollback restores from the f32 shadow. None keeps the
    // legacy bf16-carrier verify path.
    state_pertok_f32: Option<*mut f32>,
    // Opt-in replay-IO mode (see `GdnReplayIo`). None = byte-identical legacy behaviour.
    replay_io: Option<&GdnReplayIo>,
    propagate_to_f32: bool,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    if replay_io.is_some() {
        if state_pertok_f32.is_some() {
            return Err(anyhow::anyhow!("gdn replay_io requires state_pertok_f32 == None"));
        }
        if pertok_snapshots.is_none() {
            return Err(anyhow::anyhow!("gdn replay_io requires pertok_snapshots (conv snapshots) == Some"));
        }
        if m < 2 {
            return Err(anyhow::anyhow!("gdn replay_io requires m >= 2 (got {m})"));
        }
        if !verify_megafuse_enabled() {
            return Err(anyhow::anyhow!("gdn replay_io requires LAIATH_VERIFY_MEGAFUSE != 0"));
        }
    }

    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();

    // bf16 fast path requires the bf16 shadow buffers — guaranteed by the
    // caller under LAIATH_BF16_ACT=1. Fall back to f32 path if any required
    // shadow is missing (shouldn't happen with bf16_act enabled).
    // QKV / gate projections must have a bf16-in kernel available. Q4_0 via
    // legacy 2-view SOA OR K-quant (Q4_K/Q5_K/Q6_K/Q8_0) via kq_soa — matches
    // old-repo Q4_K_M AR predicate.
    let qkv_bf16_dispatch_ok = has_bf16_matvec_input(
        gdn.attn_qkv_dtype, &gdn.attn_qkv_soa, &gdn.attn_qkv_kq_soa,
    );
    let gate_bf16_dispatch_ok = has_bf16_matvec_input(
        gdn.attn_gate_dtype, &gdn.attn_gate_soa, &gdn.attn_gate_kq_soa,
    );
    let bf16_ok = buf.scratch_bf16.is_some()
        && buf.qkv_bf16.is_some()
        && buf.q_expanded_bf16.is_some()
        && buf.k_expanded_bf16.is_some()
        && buf.alpha_bf16.is_some()
        && buf.beta_bf16.is_some()
        && buf.gate_bf16.is_some()
        && buf.gdn_out_bf16.is_some()
        && buf.norm_buf_bf16.is_some()
        && buf.gdn_state_bf16.is_some()
        && buf.conv_state_gpu_bf16.is_some()
        && buf.conv_state_new_bf16.is_some()
        && buf.attn_out_bf16.is_some()
        && qkv_bf16_dispatch_ok
        && gate_bf16_dispatch_ok;

    if !bf16_ok {
        // The f32 fallback takes no snapshot pointers, so a verify call routed
        // here would silently produce no per-token snapshots while
        // `rollback_gdn_to_committed` still restores from them — garbage state,
        // not a visible error. Refuse instead.
        if pertok_snapshots.is_some() || state_pertok_f32.is_some() || replay_io.is_some() {
            return Err(anyhow::anyhow!(
                "gdn_forward_batched_decode: verify call (per-token snapshots requested) cannot \
                 use the f32 fallback — it writes no snapshots and rollback would restore \
                 uninitialized state"
            ));
        }
        return gdn_forward_batched_decode_f32_fallback(
            gdn, weights, buf, m, _gpu, _layer_idx,
        );
    }

    // Raw pointers captured once — these remain valid across the std::mem::swap
    // calls below (the DeviceBuffer wraps a raw USM pointer; swapping the Rust
    // wrappers only exchanges ownership of the same underlying pointers).
    let scratch_bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
    let qkv_bf16_ptr = buf.qkv_bf16.as_ref().unwrap().as_mut_ptr();
    // Replay-IO mode: q/k/alpha/beta producers write the caller-owned buffers
    // directly; V goes to `v_in_ptr` (megafuse V slot only) while
    // `gdn_out_bf16_ptr` stays on buf.gdn_out_bf16 (swiglu output -> ssm_out).
    let q_expanded_bf16_ptr = replay_io.map(|io| io.q)
        .unwrap_or_else(|| buf.q_expanded_bf16.as_ref().unwrap().as_mut_ptr());
    let k_expanded_bf16_ptr = replay_io.map(|io| io.k)
        .unwrap_or_else(|| buf.k_expanded_bf16.as_ref().unwrap().as_mut_ptr());
    let alpha_bf16_ptr = replay_io.map(|io| io.g)
        .unwrap_or_else(|| buf.alpha_bf16.as_ref().unwrap().as_mut_ptr());
    let beta_bf16_ptr = replay_io.map(|io| io.beta)
        .unwrap_or_else(|| buf.beta_bf16.as_ref().unwrap().as_mut_ptr());
    let gate_bf16_mptr = buf.gate_bf16.as_ref().unwrap().as_mut_ptr();
    let gdn_out_bf16_ptr = buf.gdn_out_bf16.as_ref().unwrap().as_mut_ptr();
    let v_in_ptr = replay_io.map(|io| io.v).unwrap_or(gdn_out_bf16_ptr);
    let gdn_out_bf16_cptr = buf.gdn_out_bf16.as_ref().unwrap().as_ptr();
    let attn_out_bf16_ptr = buf.attn_out_bf16.as_ref().unwrap().as_mut_ptr();

    // 1-4. bf16 projections over M tokens.
    //
    // Design A phase-2: for Q4_0 SOA weights AND 2 <= M <= 15, use the
    // multi-M GEMV variants that load weight ONCE per kernel launch and fan
    // out M activation dot products. Per-(row, m) math is bit-identical to
    // the seq=1 M-loop (same reduction order). For M=1 we still use the
    // seq=1 kernel to avoid the unused inner-loop overhead.
    //
    // Kernels covered by the multi-M path (per user request — close M separate
    // calls for projections and share weights across tokens):
    //   * GDN QKV projection           (bf16-in, bf16-out, [M, qkv_dim])
    //   * GDN gate projection          (bf16-in, bf16-out, [M, v_dim])
    //   * GDN alpha / beta             (stay per-token: nrows=n_v_heads is
    //     tiny and caller-side f32w_bf16io fallback is already OK)
    //   * GDN output projection        (wired below in section 11)
    //   * FA Q+gate / K / V            (wired in fa_forward_kv_only_batched)
    //
    // If the multi-M FFI returns nonzero (dtype unsupported, oversize M,
    // misaligned ncols) we fall through to the per-token seq=1 loop below.
    // Multi-M dispatch enabled by default; opt out with LAIATH_MULTI_M_GEMV=0.
    // Loads weight ONCE per kernel launch and fans out M activation dot
    // products. Wins for spec-decode verify (M=2..15) by cutting kernel
    // launches and amortizing weight bandwidth. Supports Q4_0 (via legacy
    // 2-view SOA) and K-quant (via KQuantSoa).
    let enable_mm = std::env::var("LAIATH_MULTI_M_GEMV").ok().as_deref() != Some("0");
    // K-quant gate raised 15->32: quant_matvec_bf16in_kq_m handles m up to 32
    // (DPAS-first for Q8_0/Q6_K m>15, balanced SOA split otherwise — see
    // utils.rs). Q4_0 SOA path (dequant_matvec_q4_0_soa_bf16_m) stays capped
    // at 15; separate paused task — gated independently below via use_multi_m_q4_0.
    let use_multi_m = enable_mm && m >= 2 && m <= 32;
    let use_multi_m_q4_0 = enable_mm && m >= 2 && m <= 15;
    let qkv_done_multi_m = if gdn.attn_qkv_kq_soa.is_some()
        && has_kquant_bf16io(gdn.attn_qkv_dtype, &gdn.attn_qkv_kq_soa)
        && use_multi_m
    {
        // QKV [M, hidden_size] → [M, qkv_dim]. For K-quant multi-M we route
        // through the bf16-in/f32-out kernel (+ explicit sync_to_bf16) to
        // match OLD rounding: bf16-in/bf16-out multi-M accumulates differently
        // and costs ~9pp MTP accept on Q4_K_M. OLD parity: forward_int4.rs:6293,6333.
        let qkv_f32_ptr = buf.qkv.as_mut_ptr();
        let rc = unsafe {
            quant_matvec_bf16in_kq_m(
                gdn.attn_qkv_dtype, &gdn.attn_qkv_kq_soa,
                scratch_bf16_ptr, qkv_f32_ptr,
                qkv_dim as i32, hidden_size as i32, m as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN QKV (multi-M kq) failed")); }
        bf16_act::sync_to_bf16(&buf.qkv, &buf.qkv_bf16, m * qkv_dim);
        true
    } else if gdn.attn_qkv_dtype == 2 && gdn.attn_qkv_soa.is_some() && use_multi_m_q4_0 {
        let rc = unsafe {
            quant_matvec_bf16_m(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa,
                scratch_bf16_ptr, qkv_bf16_ptr,
                qkv_dim as i32, hidden_size as i32, m as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN QKV (multi-M) failed")); }
        true
    } else { false };

    let gate_done_multi_m = if gdn.attn_gate_kq_soa.is_some()
        && has_kquant_bf16io(gdn.attn_gate_dtype, &gdn.attn_gate_kq_soa)
        && use_multi_m
    {
        // Gate [M, hidden_size] → [M, v_dim]. K-quant multi-M: use bf16-in/f32-out
        // + sync_to_bf16 for OLD rounding parity. See QKV note above.
        let gate_f32_ptr = buf.gate.as_mut_ptr();
        let rc = unsafe {
            quant_matvec_bf16in_kq_m(
                gdn.attn_gate_dtype, &gdn.attn_gate_kq_soa,
                scratch_bf16_ptr, gate_f32_ptr,
                v_dim as i32, hidden_size as i32, m as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN gate (multi-M kq) failed")); }
        bf16_act::sync_to_bf16(&buf.gate, &buf.gate_bf16, m * v_dim);
        true
    } else if gdn.attn_gate_dtype == 2 && gdn.attn_gate_soa.is_some() && use_multi_m_q4_0 {
        let (gate_sc, gate_qs) = gdn.attn_gate_soa.as_ref().unwrap();
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(
                gate_sc.as_ptr(), gate_qs.as_ptr(),
                scratch_bf16_ptr, gate_bf16_mptr,
                v_dim as i32, hidden_size as i32, m as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN gate (multi-M) failed")); }
        true
    } else { false };

    // Per-token fallback — only for projections that didn't take multi-M.
    if !qkv_done_multi_m {
        for t in 0..m {
            let off_h = (t * hidden_size) as isize;
            let off_qkv = (t * qkv_dim) as isize;
            // Dispatch Q4_0 (2-view) vs K-quant (kq_soa).
            if gdn.attn_qkv_kq_soa.is_some() && has_kquant_bf16io(gdn.attn_qkv_dtype, &gdn.attn_qkv_kq_soa) {
                let rc = unsafe {
                    quant_matvec_kquant_bf16io(
                        gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(),
                        &gdn.attn_qkv_kq_soa,
                        scratch_bf16_ptr.offset(off_h),
                        qkv_bf16_ptr.offset(off_qkv),
                        qkv_dim as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN QKV tok {t} (kq) failed")); }
            } else {
                let rc = unsafe {
                    quant_matvec_bf16(
                        gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa,
                        scratch_bf16_ptr.offset(off_h),
                        qkv_bf16_ptr.offset(off_qkv),
                        qkv_dim as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN QKV tok {t} failed")); }
            }
        }
    }

    if !gate_done_multi_m {
        for t in 0..m {
            let off_h = (t * hidden_size) as isize;
            let off_v = (t * v_dim) as isize;
            if gdn.attn_gate_kq_soa.is_some() && has_kquant_bf16io(gdn.attn_gate_dtype, &gdn.attn_gate_kq_soa) {
                let rc = unsafe {
                    quant_matvec_kquant_bf16io(
                        gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(),
                        &gdn.attn_gate_kq_soa,
                        scratch_bf16_ptr.offset(off_h),
                        gate_bf16_mptr.offset(off_v),
                        v_dim as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN gate tok {t} (kq) failed")); }
            } else if let Some((gate_sc, gate_qs)) = gdn.attn_gate_soa.as_ref() {
                let rc = unsafe {
                    laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q4_0_soa_bf16(
                        gate_sc.as_ptr(), gate_qs.as_ptr(),
                        scratch_bf16_ptr.offset(off_h),
                        gate_bf16_mptr.offset(off_v),
                        v_dim as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN gate tok {t} failed")); }
            } else {
                return Err(anyhow::anyhow!("batched bf16 GDN gate tok {t}: no dispatch path"));
            }
        }
    }

    // Alpha + Beta projections over all M tokens.
    // T6-β: fused multi-M path when both dtypes are f32 (raw weight). One
    // kernel launch covers both α and β with shared bf16 input and separate
    // weight/output pointers. Fallback to per-projection loops on mixed
    // quantized paths (preserves the accept-rate-critical rounding behavior
    // documented in the original per-token loop).
    let ab_fused_ok = gdn.ssm_alpha_dtype == 0 && gdn.ssm_beta_dtype == 0;
    if ab_fused_ok {
        let rc = unsafe {
            elementwise::laiath_matvec_f32w_bf16io_m_ab_fused1(
                gdn.ssm_alpha.as_ptr() as *const f32,
                gdn.ssm_beta.as_ptr()  as *const f32,
                scratch_bf16_ptr,
                alpha_bf16_ptr, beta_bf16_ptr,
                n_v_heads as i32, hidden_size as i32, m as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN α+β fused (multi-M) failed")); }
    } else {
        // Quantized α/β path: per-projection multi-M GEMV at M∈[2,15]. The
        // _m kernel processes M rows in one launch (weight streamed ONCE),
        // bit-identical per-(row,m) math to the seq=1 loop. Falls back to
        // the seq=1 per-token loop when multi-M is disabled, M=1, or the
        // dtype has no _m variant (quant_matvec_bf16_m returns -1).
        let alpha_mm = use_multi_m && unsafe {
            quant_matvec_bf16_m(
                gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa,
                scratch_bf16_ptr, alpha_bf16_ptr,
                n_v_heads as i32, hidden_size as i32, m as i32,
            )
        } == 0;
        let rc = if alpha_mm {
            0
        } else if gdn.ssm_alpha_kq_soa.is_some() && has_kquant_bf16io(gdn.ssm_alpha_dtype, &gdn.ssm_alpha_kq_soa) {
            // #992: pruned-v2 K-quants ssm_alpha (Q4_K) — mirrors the
            // attn_qkv/attn_gate kq_soa per-token dispatch above.
            let mm_rc = if use_multi_m {
                unsafe {
                    quant_matvec_bf16io_kq_m(
                        gdn.ssm_alpha_dtype, &gdn.ssm_alpha_kq_soa,
                        scratch_bf16_ptr, alpha_bf16_ptr,
                        n_v_heads as i32, hidden_size as i32, m as i32,
                    )
                }
            } else {
                -1
            };
            let mut rc_acc = mm_rc;
            if mm_rc != 0 {
                rc_acc = 0;
                for t in 0..m {
                    let off_h = (t * hidden_size) as isize;
                    let off_heads = (t * n_v_heads) as isize;
                    rc_acc = unsafe {
                        quant_matvec_kquant_bf16io(
                            gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(),
                            &gdn.ssm_alpha_kq_soa,
                            scratch_bf16_ptr.offset(off_h),
                            alpha_bf16_ptr.offset(off_heads),
                            n_v_heads as i32, hidden_size as i32,
                        )
                    };
                    if rc_acc != 0 { break; }
                }
            }
            rc_acc
        } else if has_bf16_matvec(gdn.ssm_alpha_dtype) {
            let mut rc_acc = 0;
            for t in 0..m {
                let off_h = (t * hidden_size) as isize;
                let off_heads = (t * n_v_heads) as isize;
                rc_acc = unsafe {
                    quant_matvec_bf16(
                        gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa,
                        scratch_bf16_ptr.offset(off_h),
                        alpha_bf16_ptr.offset(off_heads),
                        n_v_heads as i32, hidden_size as i32,
                    )
                };
                if rc_acc != 0 { break; }
            }
            rc_acc
        } else {
            return Err(anyhow::anyhow!("batched bf16 GDN alpha dtype unsupported"));
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN alpha (multi-M) failed")); }

        let beta_mm = use_multi_m && unsafe {
            quant_matvec_bf16_m(
                gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa,
                scratch_bf16_ptr, beta_bf16_ptr,
                n_v_heads as i32, hidden_size as i32, m as i32,
            )
        } == 0;
        let rc = if beta_mm {
            0
        } else if gdn.ssm_beta_kq_soa.is_some() && has_kquant_bf16io(gdn.ssm_beta_dtype, &gdn.ssm_beta_kq_soa) {
            // #992: pruned-v2 K-quants ssm_beta (Q4_K) — mirrors the
            // attn_qkv/attn_gate kq_soa per-token dispatch above.
            let mm_rc = if use_multi_m {
                unsafe {
                    quant_matvec_bf16io_kq_m(
                        gdn.ssm_beta_dtype, &gdn.ssm_beta_kq_soa,
                        scratch_bf16_ptr, beta_bf16_ptr,
                        n_v_heads as i32, hidden_size as i32, m as i32,
                    )
                }
            } else {
                -1
            };
            let mut rc_acc = mm_rc;
            if mm_rc != 0 {
                rc_acc = 0;
                for t in 0..m {
                    let off_h = (t * hidden_size) as isize;
                    let off_heads = (t * n_v_heads) as isize;
                    rc_acc = unsafe {
                        quant_matvec_kquant_bf16io(
                            gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(),
                            &gdn.ssm_beta_kq_soa,
                            scratch_bf16_ptr.offset(off_h),
                            beta_bf16_ptr.offset(off_heads),
                            n_v_heads as i32, hidden_size as i32,
                        )
                    };
                    if rc_acc != 0 { break; }
                }
            }
            rc_acc
        } else if has_bf16_matvec(gdn.ssm_beta_dtype) {
            let mut rc_acc = 0;
            for t in 0..m {
                let off_h = (t * hidden_size) as isize;
                let off_heads = (t * n_v_heads) as isize;
                rc_acc = unsafe {
                    quant_matvec_bf16(
                        gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa,
                        scratch_bf16_ptr.offset(off_h),
                        beta_bf16_ptr.offset(off_heads),
                        n_v_heads as i32, hidden_size as i32,
                    )
                };
                if rc_acc != 0 { break; }
            }
            rc_acc
        } else {
            return Err(anyhow::anyhow!("batched bf16 GDN beta dtype unsupported"));
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN beta (multi-M) failed")); }
    }

    // 5. Conv1d+SiLU.
    //    - Verify path (pertok_snapshots=Some): ONE launch processes M
    //      tokens and emits per-token state snapshots so speculative-decode
    //      rollback can restore state with a D→D memcpy.
    //    - Non-verify path: tight M-loop on the single-token kernel,
    //      ping-pong state via conv_state_gpu_bf16 ↔ conv_state_new_bf16.
    let mut cur_conv = buf.conv_state_gpu_bf16.take()
        .expect("conv_state_gpu_bf16 must be allocated");
    let mut nxt_conv = buf.conv_state_new_bf16.take()
        .expect("conv_state_new_bf16 must be allocated");
    // Verify mega-fuse Stage 2 toggle (default ON; opt out via LAIATH_VERIFY_MEGAFUSE=0).
    // Combines conv1d_silu + qkv_split_expand + gate + beta_sigmoid into ONE
    // kernel launch over M tokens, with per-token conv-state snapshots for
    // rollback. Mirrors AR M=1 mega-fuse Stage 2. When this fires, post_conv
    // must take the no_gate path (gate/sigmoid already in fused kernel) and
    // the legacy qkv_split_expand_bf16_m must be skipped.
    let verify_megafuse_on = pertok_snapshots.is_some() && verify_megafuse_enabled();
    let mut megafuse_done = false;
    if let Some((_state_snap, conv_snap)) = pertok_snapshots {
        if verify_megafuse_on {
            let rc = unsafe {
                elementwise::laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m(
                    cur_conv.as_ptr(),
                    qkv_bf16_ptr,
                    gdn.ssm_conv1d.as_ptr(),
                    nxt_conv.as_mut_ptr(),
                    conv_snap,
                    q_expanded_bf16_ptr,
                    k_expanded_bf16_ptr,
                    v_in_ptr,
                    alpha_bf16_ptr, gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(),
                    alpha_bf16_ptr,
                    beta_bf16_ptr, beta_bf16_ptr,
                    n_qk_heads as i32, n_v_heads as i32, s_k as i32, m as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN Stage 2 verify_m fused failed")); }
            std::mem::swap(&mut cur_conv, &mut nxt_conv);
            megafuse_done = true;
        } else {
            // Legacy 3-launch verify path.
            let rc = unsafe {
                elementwise::laiath_conv1d_decode_silu_bf16_verify_m(
                    cur_conv.as_ptr(),
                    qkv_bf16_ptr,
                    gdn.ssm_conv1d.as_ptr(),
                    qkv_bf16_ptr,
                    nxt_conv.as_mut_ptr(),
                    conv_snap,
                    qkv_dim as i32,
                    m as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN conv1d verify_m failed")); }
            std::mem::swap(&mut cur_conv, &mut nxt_conv);
        }
    } else if m == 1 {
        // Mega-fuse Stage 2 (M=1 AR decode): conv1d_silu + split+expand +
        // gate + beta_sigmoid all in ONE kernel submit. Replaces 4 launches
        // (conv1d + 2 qkv_split_expand lambdas + gdn_gate_sigmoid) with 1.
        //
        // After this call:
        //   * qkv_bf16 is NOT written (fused kernel routes silu output directly
        //     to q_expanded / k_expanded / gdn_out).
        //   * alpha_bf16/beta_bf16 are OVERWRITTEN in place with gate_out/beta_out
        //     so gdn_post_conv's P::gdn_gate_sigmoid becomes a no-op.
        //   * cur_conv still holds the prev state pointer; nxt_conv gets the new.
        let rc = unsafe {
            elementwise::laiath_conv1d_silu_split_gate_sigmoid_bf16(
                cur_conv.as_ptr(),
                qkv_bf16_ptr,                                // conv input
                gdn.ssm_conv1d.as_ptr(),
                nxt_conv.as_mut_ptr(),                       // new conv state
                q_expanded_bf16_ptr,
                k_expanded_bf16_ptr,
                gdn_out_bf16_ptr,                            // = V slot
                alpha_bf16_ptr,  gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(),
                alpha_bf16_ptr,                              // in-place gate
                beta_bf16_ptr, beta_bf16_ptr,                // in-place sigmoid
                n_qk_heads as i32, n_v_heads as i32, s_k as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN Stage 2 fused failed")); }
        std::mem::swap(&mut cur_conv, &mut nxt_conv);
    } else {
        for t in 0..m {
            let qkv_ptr_t = unsafe { qkv_bf16_ptr.offset((t * qkv_dim) as isize) };
            let out_ptr_t = unsafe { qkv_bf16_ptr.offset((t * qkv_dim) as isize) };
            let rc = unsafe {
                elementwise::laiath_conv1d_decode_silu_bf16(
                    cur_conv.as_ptr(),
                    qkv_ptr_t,
                    gdn.ssm_conv1d.as_ptr(),
                    out_ptr_t,
                    nxt_conv.as_mut_ptr(),
                    qkv_dim as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN conv1d tok {t} failed")); }
            std::mem::swap(&mut cur_conv, &mut nxt_conv);
        }
    }
    // Restore both conv-state buffers to the scratch. `cur_conv` now holds the
    // FINAL state after M tokens.
    buf.conv_state_gpu_bf16 = Some(cur_conv);
    buf.conv_state_new_bf16 = Some(nxt_conv);

    if m == 1 || megafuse_done {
        // Mega-fuse already wrote q_expanded/k_expanded/v AND gate/beta.
        // Run Steps 9-11 only (skip gate/sigmoid).
        // f32 recurrent carrier (#819): the caller carries the live GDN state in
        // the f32 buf.gdn_state, so prefer the f32-state kernel. In the verify
        // (Some snapshot) case, state_pertok_f32 routes to the f32-carrier verify
        // kernel that also emits f32 per-token snapshots.
        let state_snap = pertok_snapshots.and_then(|(s, _)| s);
        gdn_post_conv_no_gate::<super::precision::Bf16>(
            gdn, buf, m, n_qk_heads, n_v_heads, s_k, s_v, v_dim, state_snap, state_pertok_f32, replay_io, true, _gpu, false,
        )?;
    } else {
        // 6. QKV split+expand: ONE launch over M tokens (2D grid in the kernel).
        let rc = unsafe {
            elementwise::laiath_qkv_split_expand_bf16_m(
                qkv_bf16_ptr, q_expanded_bf16_ptr, k_expanded_bf16_ptr, gdn_out_bf16_ptr,
                n_qk_heads as i32, n_v_heads as i32, s_k as i32, m as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN split_m failed")); }

        // 7–11. Gate/sigmoid/recurrence/norm/swiglu — shared with single-token path.
        let state_snap = pertok_snapshots.and_then(|(s, _)| s);
        gdn_post_conv::<super::precision::Bf16>(
            gdn, buf, m, n_qk_heads, n_v_heads, s_k, s_v, v_dim, _layer_idx, state_snap, state_pertok_f32, true, _gpu, false, false,
        )?;
    }

    // 11. Output projection [M, v_dim] → [M, hidden_size]. Q4_0 SOA at
    //     2 <= M <= 15 uses the multi-M bf16-in/bf16-out GEMV. K-quant
    //     (kq_soa) multi-M uses the bf16-in/f32-out kernel + sync_to_bf16
    //     to match OLD rounding (bf16-io multi-M costs ~9pp MTP accept on
    //     Q4_K_M). OLD parity: forward_int4.rs:6595,6602,6609.
    let ssm_out_has_kq_bf16io = has_kquant_bf16io(gdn.ssm_out_dtype, &gdn.ssm_out_kq_soa);
    if has_bf16_matvec(gdn.ssm_out_dtype) || ssm_out_has_kq_bf16io {
        // K-quant gate raised 15->32: quant_matvec_bf16in_kq_m handles m up to
        // 32 for this deep-K shape (nrows=hidden_size, ncols=v_dim=4096) too —
        // its ncols<=2048 DPAS shape-gate excludes deep-K from the DPAS arm,
        // so this falls through to the balanced SOA split at m>15, still a
        // correctness-safe single logical dispatch. Q4_0 SOA path stays
        // capped at 15; separate paused task.
        let use_mm_out = enable_mm && m >= 2 && m <= 32;
        let use_mm_out_q4_0 = enable_mm && m >= 2 && m <= 15;
        // Track whether the multi-M path wrote the f32 buffer directly
        // (bf16-in/f32-out) vs. the bf16 shadow (bf16-in/bf16-out). This
        // decides which direction to sync afterwards.
        let mut multi_m_wrote_f32 = false;
        let did_multi_m = if ssm_out_has_kq_bf16io && use_mm_out {
            let attn_out_f32_ptr = buf.attn_out.as_mut_ptr();
            let rc = unsafe {
                quant_matvec_bf16in_kq_m(
                    gdn.ssm_out_dtype, &gdn.ssm_out_kq_soa,
                    gdn_out_bf16_cptr, attn_out_f32_ptr,
                    hidden_size as i32, v_dim as i32, m as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN out proj (multi-M kq) failed")); }
            multi_m_wrote_f32 = true;
            true
        } else if gdn.ssm_out_dtype == 2 && gdn.ssm_out_soa.is_some() && use_mm_out_q4_0 {
            let rc = unsafe {
                quant_matvec_bf16_m(
                    gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                    gdn_out_bf16_cptr, attn_out_bf16_ptr,
                    hidden_size as i32, v_dim as i32, m as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN out proj (multi-M) failed")); }
            true
        } else { false };
        if !did_multi_m {
            for t in 0..m {
                if ssm_out_has_kq_bf16io {
                    let rc = unsafe {
                        quant_matvec_kquant_bf16io(
                            gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(),
                            &gdn.ssm_out_kq_soa,
                            gdn_out_bf16_cptr.offset((t * v_dim) as isize),
                            attn_out_bf16_ptr.offset((t * hidden_size) as isize),
                            hidden_size as i32, v_dim as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN out proj tok {t} (kq) failed")); }
                } else {
                    let rc = unsafe {
                        quant_matvec_bf16(
                            gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                            gdn_out_bf16_cptr.offset((t * v_dim) as isize),
                            attn_out_bf16_ptr.offset((t * hidden_size) as isize),
                            hidden_size as i32, v_dim as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN out proj tok {t} failed")); }
                }
            }
        }
        if multi_m_wrote_f32 {
            // bf16in multi-M wrote f32. Populate the bf16 shadow, then
            // round-trip f32 <- bf16 so the f32 view holds the bf16-rounded
            // value. OLD parity: forward_int4.rs:6301-6325 (f32_to_bf16_copy
            // then sync_from_bf16). Skipping the round-trip drops MTP accept
            // from 88% -> 75% on Q4_K_M because downstream FA Q/K/V bf16in
            // projections (which read bf16 scratch) diverge from caller's
            // f32 attn_out view used in residual path dispatch decisions.
            bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, m * hidden_size);
            bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, m * hidden_size);
        } else {
            // bf16-out kernels (Q4_0 multi-M or per-token paths) wrote bf16;
            // sync to f32 so the next-layer residual fallback and the LM-head
            // tail can read f32 when needed. Gated: AR steady-state callers
            // (bf16_hidden_valid && hidden_bf16 && scratch2_bf16 all set) pass
            // `propagate_to_f32 = false` because the post-attn-norm uses
            // `laiath_fused_add_rms_norm_bf16` reading `attn_out_bf16`
            // directly. Saves 1 kernel launch per GDN layer per AR step.
            if propagate_to_f32 {
                bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, m * hidden_size);
            }
        }
    } else {
        // Non-Q4_0 output dtype: convert gdn_out bf16 → f32, run f32 matvec
        // batched, then sync to attn_out_bf16.
        let gdn_out_bf16_ref = buf.gdn_out_bf16.as_ref().unwrap();
        bf16_act::bf16_to_f32(gdn_out_bf16_ref, &buf.gdn_out, m * v_dim);
        let rc = unsafe {
            quant_matvec_batched(gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                buf.gdn_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                m as i32, hidden_size as i32, v_dim as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched bf16 GDN out proj f32 failed")); }
        bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, m * hidden_size);
    }

    Ok(())
}

/// GDN forward for N independent sessions, ONE token per session.
///
/// Used by the continuous-batching N-session decode path. Each session
/// has its own conv state and GDN recurrent state in independently
/// allocated USM buffers. We pass arrays of base pointers to the new
/// `_batch_n` mega-fuse and recurrence kernels; activation buffers are
/// stored in the shared `[N, ...]` scratch (caller has already done
/// the QKV/gate/alpha/beta projections at M=N).
///
/// Inputs (already populated in `buf` at M=N by the caller):
///   * `qkv_bf16` [N, qkv_dim]   — QKV projection output
///   * `gate_bf16` [N, v_dim]    — gate projection output (unused here;
///                                 gate_in==alpha for the mega-fuse)
///   * `alpha_bf16` [N, n_v_heads] — alpha projection output
///   * `beta_bf16`  [N, n_v_heads] — beta projection output
///
/// Per-session state buffers:
///   * `conv_states` [N] each → [qkv_dim, 3] bf16 (read + written)
///   * `gdn_states`  [N] each → [n_v_heads, s_v, s_k] f32 (read + written;
///                   FIX7 2a-c1b: the f32 recurrent carrier, the same state the
///                   solo decode and the fused verify carry; the bf16 shadow is
///                   left stale, `gdn_bf16_state_stale`)
///
/// Output: `attn_out_bf16` [N, hidden_size] (output projection done by
/// caller at M=N using existing batched GEMV).
///
/// After this function returns, `buf.norm_buf_bf16` holds the per-session
/// pre-norm GDN output [N, n_v_heads, s_v] which the caller feeds into
/// rms_norm + swiglu + output_projection.
#[cfg(feature = "sycl")]
pub(crate) fn gdn_forward_batched_n_sessions(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    // Device-side ptr-array views, each pointing at the [N] slice for THIS
    // GDN layer. Caller (forward.rs::batched_decode_n_sessions) builds the
    // flat [n_gdn × N] arrays once at the top of the forward pass and
    // passes `base.as_ptr().add(gdn_idx * n)` here — eliminates the per-
    // layer 3 × 32 B H2D that used to dominate CB decode (~55 ms / round
    // on LNL iGPU; see CB hotspot trace 20260520_190637).
    conv_state_dev_layer: *const u64,
    conv_new_state_dev_layer: *const u64,
    gdn_state_dev_layer: *const u64,
    // FIX7 2a-c1b: [N] f32 recurrent-state pointers (bundle block 5) and the
    // per-session seq_q[N] = 1 / cumsum[N+1] = 0..N arrays.
    gdn_state_f32_dev_layer: *const u64,
    seq_q_dev: *const i32,
    cumsum_dev: *const i32,
    n: usize,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let _hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let v_dim = gdn_cfg.v_dim();

    assert!(n >= 2, "use M=1 path for single session");

    let qkv_bf16_ptr = buf.qkv_bf16.as_ref().unwrap().as_ptr();
    let q_expanded_bf16_ptr = buf.q_expanded_bf16.as_ref().unwrap().as_mut_ptr();
    let k_expanded_bf16_ptr = buf.k_expanded_bf16.as_ref().unwrap().as_mut_ptr();
    let alpha_bf16_ptr = buf.alpha_bf16.as_ref().unwrap().as_mut_ptr();
    let beta_bf16_ptr = buf.beta_bf16.as_ref().unwrap().as_mut_ptr();
    let gdn_out_bf16_ptr = buf.gdn_out_bf16.as_ref().unwrap().as_mut_ptr();
    let norm_buf_bf16_ptr = buf.norm_buf_bf16.as_ref().unwrap().as_mut_ptr();

    // Step 1: BATCH-N mega-fuse (conv1d + silu + split + gate + sigmoid).
    // Reads state_ptrs[i] from device USM, writes new_state_ptrs[i] per session.
    let rc = unsafe {
        elementwise::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n(
            conv_state_dev_layer as *const *const u16,
            qkv_bf16_ptr,
            gdn.ssm_conv1d.as_ptr(),
            conv_new_state_dev_layer as *const *mut u16,
            q_expanded_bf16_ptr, k_expanded_bf16_ptr, gdn_out_bf16_ptr,
            alpha_bf16_ptr, gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(),
            alpha_bf16_ptr,    // gate_out (in-place)
            beta_bf16_ptr, beta_bf16_ptr,  // beta_in -> beta_out (in-place)
            n_qk_heads as i32, n_v_heads as i32, s_k as i32, n as i32,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched-N GDN mega-fuse failed (rc={rc})"));
    }

    // Step 2: BATCH-N GDN recurrence, f32 carrier (FIX7 2a-c1b; user rule:
    // the GDN recurrent state is f32 on every default path). Reuses the
    // f32-carrier verify kernel at seq_q = 1 with a NULL per-token snapshot
    // array (no snapshot store): one launch for N sessions, per-(session,
    // head) op sequence of the solo `_f32state` step (FAMILY_BITS gdn_ar_f32,
    // tests/gpu_gdn_f32_family_bits_test.rs). No bf16-carrier fallback:
    // rc != 0 (incl. -1 = unavailable) is an error.
    let _ = gdn_state_dev_layer;
    let scale = 1.0_f32 / (s_k as f32).sqrt();
    let rc = unsafe {
        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(
            q_expanded_bf16_ptr,
            k_expanded_bf16_ptr,
            gdn_out_bf16_ptr,
            alpha_bf16_ptr,
            beta_bf16_ptr,
            gdn_state_f32_dev_layer as *const *mut f32,
            std::ptr::null(),
            norm_buf_bf16_ptr,
            seq_q_dev, cumsum_dev,
            n as i32, n_v_heads as i32, n_qk_heads as i32,
            s_k as i32, s_v as i32, scale,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched-N GDN f32-carrier recurrence failed (rc={rc})"));
    }

    // Step 3: RMSNorm + SwiGLU.
    //
    // Kernel signature (`bf16_gdn_kernels.cpp::laiath_rms_norm_swiglu_bf16_gdn`):
    //
    //   gate: [nrows, ncols] bf16
    //
    // i.e. `gate` is the GATE PROJECTION output (`buf.gate_bf16`, shape
    // `[seq_len, v_dim] = [seq_len, n_v_heads * s_v]` so it has the
    // `nrows*ncols` element count the kernel iterates over). NOT the SSM α
    // scalar (`alpha_bf16`, shape `[seq_len, n_v_heads]` — only `1/s_v` of
    // the size the kernel reads). The single-session path
    // (`gdn_post_conv*` → `P::rms_norm_swiglu`) correctly passes
    // `P::gate_ptr(buf)` which resolves to `buf.gate_bf16`.
    //
    // The batched-N path was passing `alpha_bf16_ptr` here, which made the
    // kernel read `s_v=128`× past the end of the buffer — the
    // out-of-bounds region happened to hold near-zero stale memory, which
    // multiplied each post-recurrence row through SwiGLU's `silu(g) * v`
    // and produced gdn_out values ~1000× too small. This propagated as
    // wrong logits at every decode step and silent gibberish output for
    // every WL-09 / multi-session inference run since CB Phase 3 landed
    // on `cb`, on both bartowski and UD weights.
    //
    // Detected by `cb_batch_n_ud_equiv_test.rs` (4 batched sessions vs 1
    // solo session on the same prompt). The kernel-level GDN batch tests
    // did not catch this because they test the
    // kernel directly with caller-provided gate buffers of correct size.
    let gate_bf16_ptr = buf.gate_bf16.as_ref()
        .expect("gate_bf16 must be allocated for batched-N GDN")
        .as_ptr();
    let rc = unsafe {
        elementwise::laiath_rms_norm_swiglu_bf16_gdn(
            norm_buf_bf16_ptr,
            gdn.ssm_norm.as_ptr(),
            gate_bf16_ptr,
            gdn_out_bf16_ptr,
            (n * n_v_heads) as i32, s_v as i32, 1e-6_f32,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched-N GDN rms_swiglu failed (rc={rc})"));
    }

    let _ = v_dim;
    Ok(())
}

/// f32 fallback for `gdn_forward_batched_decode` when bf16 shadows aren't
/// available (LAIATH_BF16_ACT=0 or non-Q4_0 projection dtypes). Retained for
/// correctness; the bf16 path is always preferred when shadows exist.
#[cfg(feature = "sycl")]
fn gdn_forward_batched_decode_f32_fallback(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    _gpu: &GpuDevice,
    _layer_idx: usize,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();

    let normed_ptr = buf.scratch.as_ptr();

    let rc = unsafe {
        quant_matvec_batched(gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa,
            normed_ptr, buf.qkv.as_mut_ptr(),
            m as i32, qkv_dim as i32, hidden_size as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched f32 GDN QKV proj failed")); }
    // Round-9 Phase 9B: same bf16-weight oneDNN path as the prefill site above.
    let bf16_gdn_ab_runtime = std::env::var("LAIATH_BF16_GDN_AB").ok().as_deref() != Some("0");
    let alpha_bf16_w = if bf16_gdn_ab_runtime {
        gdn.ssm_alpha_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
    } else { None };
    let rc = unsafe {
        quant_matvec_batched_with_bf16_weight(
            gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa,
            alpha_bf16_w,
            normed_ptr, buf.alpha.as_mut_ptr(),
            m as i32, n_v_heads as i32, hidden_size as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched f32 GDN alpha proj failed")); }
    let beta_bf16_w = if bf16_gdn_ab_runtime {
        gdn.ssm_beta_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
    } else { None };
    let rc = unsafe {
        quant_matvec_batched_with_bf16_weight(
            gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa,
            beta_bf16_w,
            normed_ptr, buf.beta.as_mut_ptr(),
            m as i32, n_v_heads as i32, hidden_size as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched f32 GDN beta proj failed")); }
    let rc = unsafe {
        quant_matvec_batched(gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa,
            normed_ptr, buf.gate.as_mut_ptr(),
            m as i32, v_dim as i32, hidden_size as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched f32 GDN gate proj failed")); }

    for t in 0..m {
        let qkv_ptr_t = unsafe { buf.qkv.as_ptr().offset((t * qkv_dim) as isize) };
        let out_ptr_t = unsafe { buf.qkv_conv.as_mut_ptr().offset((t * qkv_dim) as isize) };
        let rc = unsafe {
            elementwise::laiath_conv1d_decode_silu(
                buf.conv_state_gpu.as_ptr(), qkv_ptr_t, gdn.ssm_conv1d.as_ptr(),
                out_ptr_t, buf.conv_state_new.as_mut_ptr(), qkv_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched f32 GDN conv1d tok {t} failed")); }
        std::mem::swap(&mut buf.conv_state_gpu, &mut buf.conv_state_new);
    }

    for t in 0..m {
        let qkv_src = unsafe { buf.qkv_conv.as_ptr().offset((t * qkv_dim) as isize) };
        let q_dst = unsafe { buf.q_expanded.as_mut_ptr().offset((t * n_v_heads * s_k) as isize) };
        let k_dst = unsafe { buf.k_expanded.as_mut_ptr().offset((t * n_v_heads * s_k) as isize) };
        let v_dst = unsafe { buf.gdn_out.as_mut_ptr().offset((t * n_v_heads * s_v) as isize) };
        let rc = unsafe {
            elementwise::laiath_qkv_split_expand(
                qkv_src, q_dst, k_dst, v_dst,
                n_qk_heads as i32, n_v_heads as i32, s_k as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched f32 GDN split tok {t} failed")); }
    }

    // Steps 7–11 (gate/sigmoid/recurrence/norm/swiglu) via shared pipeline.
    {
        use super::precision::F32;
        gdn_post_conv::<F32>(gdn, buf, m, n_qk_heads, n_v_heads, s_k, s_v, v_dim, _layer_idx, None, None, false, _gpu, false, false)?;
    }

    let rc = unsafe {
        quant_matvec_batched(gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
            buf.gdn_out.as_ptr(), buf.attn_out.as_mut_ptr(),
            m as i32, hidden_size as i32, v_dim as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched f32 GDN output projection failed")); }
    Ok(())
}


/// C-PCONV: batched M-row GDN layer for a Hadamard-rotated trunk (type-143
/// projections, no bf16-in arm). Mirrors the seq=1 decode site (`gdn_forward`,
/// qkv/gate rotated copy, alpha/beta on the unrotated normed input, per-token
/// conv, grouped-permutation ssm_out rotation) so each row equals the decode
/// row. Writes the f32 per-token GDN state rows to `state_pertok_f32` (via the
/// C-GDNV verify kernel inside `gdn_post_conv::<F32>`) and the f32 per-token
/// conv rows to `conv_pertok_f32` (row stride conv_sz); `buf.conv_state_gpu`
/// ends at row m-1 (the all-accept state).
#[cfg(feature = "sycl")]
pub(crate) fn gdn_forward_batched_decode_rot(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
    state_pertok_f32: *mut f32,
    conv_pertok_f32: *mut f32,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let h = weights.hadamard.as_ref().ok_or_else(|| anyhow::anyhow!(
        "gdn_forward_batched_decode_rot requires a Hadamard-rotated model"))?;
    if m == 0 { return Ok(()); }

    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();
    let conv_sz = buf.conv_state_gpu.len();

    let normed_ptr = buf.scratch.as_ptr();
    // qkv + gate share one rotated copy; alpha/beta keep the unrotated input.
    let rot_in_ptr = super::dense_mlp::rotate_into_scratch(h, buf, normed_ptr, m, hidden_size, None, gpu)?;
    let grain = crate::model::utils::iq_grain_for(weights.config.arch_tag());

    let rc = unsafe {
        if iq_gemm_route(weights, gdn.attn_qkv_dtype, m) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa,
                rot_in_ptr, buf.qkv.as_mut_ptr(),
                m as i32, qkv_dim as i32, hidden_size as i32, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(),
                &gdn.attn_qkv_soa, &gdn.attn_qkv_kq_soa,
                None,
                rot_in_ptr, buf.qkv.as_mut_ptr(),
                m as i32, qkv_dim as i32, hidden_size as i32, gpu, grain)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot batched GDN QKV projection failed")); }

    // Legacy separate alpha/beta (same gate as the decode site), unrotated input.
    let bf16_gdn_ab_runtime = std::env::var("LAIATH_BF16_GDN_AB").ok().as_deref() != Some("0");
    let alpha_bf16_w = if bf16_gdn_ab_runtime {
        gdn.ssm_alpha_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
    } else { None };
    // DecodeOrderM: alpha/beta run one row at a time (m = 1), the call the seq=1
    // decode makes. An F32 ssm_alpha/beta at m > 1 takes laiath_matvec_f32_batched
    // (utils.rs quant_matvec_batched_g, dtype 0), whose summation order differs from
    // the m = 1 K-split laiath_matvec_f32, so batched rows were not bit-equal to decode.
    let rc = unsafe {
        if gdn.ssm_alpha_kq_soa.is_some() {
            super::super::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa, &gdn.ssm_alpha_kq_soa,
                None, normed_ptr, buf.alpha.as_mut_ptr(),
                m as i32, n_v_heads as i32, hidden_size as i32, gpu, grain)
        } else {
            let mut rc = 0;
            for t in 0..m {
                rc = super::super::utils::quant_matvec_batched_with_bf16_weight_io_g(
                    gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa,
                    alpha_bf16_w, None,
                    normed_ptr.add(t * hidden_size), buf.alpha.as_mut_ptr().add(t * n_v_heads),
                    1, n_v_heads as i32, hidden_size as i32, grain);
                if rc != 0 { break; }
            }
            rc
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot batched GDN alpha projection failed")); }
    let beta_bf16_w = if bf16_gdn_ab_runtime {
        gdn.ssm_beta_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
    } else { None };
    let rc = unsafe {
        if gdn.ssm_beta_kq_soa.is_some() {
            super::super::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa, &gdn.ssm_beta_kq_soa,
                None, normed_ptr, buf.beta.as_mut_ptr(),
                m as i32, n_v_heads as i32, hidden_size as i32, gpu, grain)
        } else {
            let mut rc = 0;
            for t in 0..m {
                rc = super::super::utils::quant_matvec_batched_with_bf16_weight_io_g(
                    gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa,
                    beta_bf16_w, None,
                    normed_ptr.add(t * hidden_size), buf.beta.as_mut_ptr().add(t * n_v_heads),
                    1, n_v_heads as i32, hidden_size as i32, grain);
                if rc != 0 { break; }
            }
            rc
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot batched GDN beta projection failed")); }

    let rc = unsafe {
        if iq_gemm_route(weights, gdn.attn_gate_dtype, m) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa,
                rot_in_ptr, buf.gate.as_mut_ptr(),
                m as i32, v_dim as i32, hidden_size as i32, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(),
                &gdn.attn_gate_soa, &gdn.attn_gate_kq_soa,
                None,
                rot_in_ptr, buf.gate.as_mut_ptr(),
                m as i32, v_dim as i32, hidden_size as i32, gpu, grain)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot batched GDN gate projection failed")); }

    // Per-token conv: row t-1 (or the live conv state for t == 0) -> row t.
    for t in 0..m {
        let qkv_ptr_t = unsafe { buf.qkv.as_ptr().offset((t * qkv_dim) as isize) };
        let out_ptr_t = unsafe { buf.qkv_conv.as_mut_ptr().offset((t * qkv_dim) as isize) };
        let src_state = if t == 0 {
            buf.conv_state_gpu.as_ptr()
        } else {
            unsafe { conv_pertok_f32.add((t - 1) * conv_sz) as *const f32 }
        };
        let dst_state = unsafe { conv_pertok_f32.add(t * conv_sz) };
        let rc = unsafe {
            elementwise::laiath_conv1d_decode_silu(
                src_state, qkv_ptr_t, gdn.ssm_conv1d.as_ptr(),
                out_ptr_t, dst_state, qkv_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("rot batched GDN conv1d tok {t} failed")); }
    }
    // The live conv state ends at row m-1 (the all-accept state).
    unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
            buf.conv_state_gpu.as_mut_ptr() as *mut u8,
            conv_pertok_f32.add((m - 1) * conv_sz) as *const u8,
            (conv_sz * 4) as i64,
        );
    }

    for t in 0..m {
        let qkv_src = unsafe { buf.qkv_conv.as_ptr().offset((t * qkv_dim) as isize) };
        let q_dst = unsafe { buf.q_expanded.as_mut_ptr().offset((t * n_v_heads * s_k) as isize) };
        let k_dst = unsafe { buf.k_expanded.as_mut_ptr().offset((t * n_v_heads * s_k) as isize) };
        let v_dst = unsafe { buf.gdn_out.as_mut_ptr().offset((t * n_v_heads * s_v) as isize) };
        let rc = unsafe {
            elementwise::laiath_qkv_split_expand(
                qkv_src, q_dst, k_dst, v_dst,
                n_qk_heads as i32, n_v_heads as i32, s_k as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("rot batched GDN split tok {t} failed")); }
    }

    {
        use super::precision::F32;
        gdn_post_conv::<F32>(gdn, buf, m, n_qk_heads, n_v_heads, s_k, s_v, v_dim, layer_idx,
            None, Some(state_pertok_f32), false, gpu, false,
            matches!(weights.config.arch_tag(),
                crate::model::config::ModelArch::Qwen4Exp | crate::model::config::ModelArch::Qwen4Moe))?;
    }

    // ssm_out: grouped-permutation rotation of a copy of gdn_out (decode site).
    let perm = if h_grouped(weights) { Some((s_v, n_qk_heads, n_v_heads / n_qk_heads)) } else { None };
    let src = buf.gdn_out.as_ptr();
    let out_in_ptr = super::dense_mlp::rotate_into_scratch(h, buf, src, m, v_dim, perm, gpu)?;
    let rc = unsafe {
        if iq_gemm_route(weights, gdn.ssm_out_dtype, m) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                out_in_ptr, buf.attn_out.as_mut_ptr(),
                m as i32, hidden_size as i32, v_dim as i32, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_g(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(),
                &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa,
                out_in_ptr, buf.attn_out.as_mut_ptr(),
                m as i32, hidden_size as i32, v_dim as i32, gpu, grain)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot batched GDN output projection failed")); }
    // The verify caller's post-attn residual (layers >= 1, bf16 shadow valid)
    // reads `attn_out_bf16` via `laiath_fused_add_rms_norm_bf16`; this route
    // writes only f32 `attn_out`, so publish the bf16 shadow (decode site parity).
    bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, m * hidden_size);
    Ok(())
}

/// Device-side ragged batch description for `gdn_forward_batched_n_m_rot` (C-ROTF GDN half).
/// Rows are session-major: session `b` owns rows `[cumsum[b], cumsum[b] + seq_q[b])`.
/// Every pointer is device (USM) memory built by the caller once per forward.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub(crate) struct RotGdnBatch {
    /// sum of seq_q over sessions.
    pub rows: usize,
    pub batch_n: usize,
    /// max seq_q (tally only).
    pub max_m: usize,
    /// device `int[batch_n]`.
    pub seq_q: *const i32,
    /// device `int[batch_n + 1]`, `cumsum[0] = 0`.
    pub cumsum: *const i32,
    /// device `float*[batch_n]` -> this layer's live GDN state `[n_v_heads,128,128]` f32 (updated in place).
    pub state_ptrs: *const *mut f32,
    /// device `float*[batch_n]` -> this layer's live conv window `[qkv_dim,3]` f32 (updated in place).
    pub conv_ptrs: *const *mut f32,
    /// nullable (AR mode): per-token GDN state snapshot bases, `GdnPertokPool` slot rows.
    pub state_snap_ptrs: *const *mut f32,
    /// nullable (AR mode): per-row conv window snapshot bases, `GdnPertokPool` slot rows.
    pub conv_snap_ptrs: *const *mut f32,
    /// `LAIATH_GDN_LIVE_ROW` verify: use the skip-final recurrence entry (the final state of every
    /// session lives only in its snapshot row `seq_q - 1`; `state_ptrs[b]` may alias one of its rows).
    pub skip_final: bool,
    /// `LAIATH_GDN_DEFERRED_REPLAY` verify: use the replay entry (no per-token state snapshots;
    /// `state_snap_ptrs` is null). Takes precedence over `skip_final`.
    pub replay: Option<RotGdnReplay>,
}

/// Device arrays of the deferred-replay recurrence launch (see `gdn_verify_f32_batch_n_replay`).
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub(crate) struct RotGdnReplay {
    /// device `float*[batch_n]` -> this layer's committed rows of the last round (0 where `pend_n == 0`).
    pub pend_in: *const *const f32,
    /// device `float*[batch_n]` -> this layer's capture rows of this round (the other parity).
    pub pend_out: *const *mut f32,
    /// device `int[batch_n]`: committed rows to replay per session.
    pub pend_n: *const i32,
}

/// C-ROTF GDN layer at N sessions x M tokens for a Hadamard-rotated trunk. Generalises
/// `gdn_forward_batched_decode_rot` to `rows = sum M_s` rows of one batched forward:
/// the rotated qkv/gate copy and the grouped-permutation ssm_out rotate run at `rows`,
/// the conv runs as ONE KB2 launch (`laiath_conv1d_decode_silu_batch_n`) and the recurrence
/// as ONE KB1 launch (`laiath_esimd_gated_delta_net_verify_f32_batch_n`) over all sessions.
/// AR mode passes null snapshot pointers in `batch`; verify mode passes the pool rows.
/// Input `buf.scratch` = normed hidden `[rows, hidden]`; output `buf.attn_out` (+ bf16 shadow).
/// `launch_note(op, batch_n, seq_q)` is called once per KB launch (op = "gdn_conv", "gdn_rec") so
/// the caller can bump its C-LAUNCH tally.
#[cfg(feature = "sycl")]
pub(crate) fn gdn_forward_batched_n_m_rot(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    batch: &RotGdnBatch,
    gpu: &GpuDevice,
    layer_idx: usize,
    launch_note: &mut dyn FnMut(&'static str, usize, usize),
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use super::precision::{F32, GdnPrecision};

    let h = weights.hadamard.as_ref().ok_or_else(|| anyhow::anyhow!(
        "gdn_forward_batched_n_m_rot requires a Hadamard-rotated model"))?;
    let m = batch.rows;
    if m == 0 || batch.batch_n == 0 { return Ok(()); }

    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();

    let normed_ptr = buf.scratch.as_ptr();
    // qkv + gate share one rotated copy; alpha/beta keep the unrotated input.
    let rot_in_ptr = super::dense_mlp::rotate_into_scratch(h, buf, normed_ptr, m, hidden_size, None, gpu)?;
    let grain = crate::model::utils::iq_grain_for(weights.config.arch_tag());

    let rc = unsafe {
        if iq_gemm_route(weights, gdn.attn_qkv_dtype, m) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa,
                rot_in_ptr, buf.qkv.as_mut_ptr(),
                m as i32, qkv_dim as i32, hidden_size as i32, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(),
                &gdn.attn_qkv_soa, &gdn.attn_qkv_kq_soa,
                None,
                rot_in_ptr, buf.qkv.as_mut_ptr(),
                m as i32, qkv_dim as i32, hidden_size as i32, gpu, grain)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN QKV projection failed")); }

    // alpha/beta on the unrotated input, one row at a time when no kq_soa route exists
    // (DecodeOrderM: each row must equal the m = 1 decode call; same as the solo rot route).
    let bf16_gdn_ab_runtime = std::env::var("LAIATH_BF16_GDN_AB").ok().as_deref() != Some("0");
    let alpha_bf16_w = if bf16_gdn_ab_runtime {
        gdn.ssm_alpha_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
    } else { None };
    // One launch for both F32 alpha and beta (same input); bit-equal to the two m launches below.
    // rc != 0 falls back to the two separate calls.
    let ab_fused = m <= 16 && gdn.ssm_alpha_dtype == 0 && gdn.ssm_beta_dtype == 0
        && gdn.ssm_alpha_kq_soa.is_none() && gdn.ssm_beta_kq_soa.is_none()
        && unsafe {
            elementwise::laiath_matvec_f32_m2(
                gdn.ssm_alpha.as_ptr() as *const f32, gdn.ssm_beta.as_ptr() as *const f32, normed_ptr,
                buf.alpha.as_mut_ptr(), buf.beta.as_mut_ptr(),
                m as i32, n_v_heads as i32, hidden_size as i32)
        } == 0;
    let rc = unsafe {
        if ab_fused {
            0
        } else if gdn.ssm_alpha_kq_soa.is_some() {
            super::super::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa, &gdn.ssm_alpha_kq_soa,
                None, normed_ptr, buf.alpha.as_mut_ptr(),
                m as i32, n_v_heads as i32, hidden_size as i32, gpu, grain)
        } else if gdn.ssm_alpha_dtype == 0 {
            // KB5: F32 alpha, one row-invariant launch (row t bit-equal to the m = 1 laiath_matvec_f32).
            elementwise::laiath_matvec_f32_m(gdn.ssm_alpha.as_ptr() as *const f32, normed_ptr,
                buf.alpha.as_mut_ptr(), m as i32, n_v_heads as i32, hidden_size as i32)
        } else {
            let mut rc = 0;
            for t in 0..m {
                rc = super::super::utils::quant_matvec_batched_with_bf16_weight_io_g(
                    gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa,
                    alpha_bf16_w, None,
                    normed_ptr.add(t * hidden_size), buf.alpha.as_mut_ptr().add(t * n_v_heads),
                    1, n_v_heads as i32, hidden_size as i32, grain);
                if rc != 0 { break; }
            }
            rc
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN alpha projection failed")); }
    let beta_bf16_w = if bf16_gdn_ab_runtime {
        gdn.ssm_beta_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
    } else { None };
    let rc = unsafe {
        if ab_fused {
            0
        } else if gdn.ssm_beta_kq_soa.is_some() {
            super::super::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa, &gdn.ssm_beta_kq_soa,
                None, normed_ptr, buf.beta.as_mut_ptr(),
                m as i32, n_v_heads as i32, hidden_size as i32, gpu, grain)
        } else if gdn.ssm_beta_dtype == 0 {
            // KB5: F32 beta, one row-invariant launch (row t bit-equal to the m = 1 laiath_matvec_f32).
            elementwise::laiath_matvec_f32_m(gdn.ssm_beta.as_ptr() as *const f32, normed_ptr,
                buf.beta.as_mut_ptr(), m as i32, n_v_heads as i32, hidden_size as i32)
        } else {
            let mut rc = 0;
            for t in 0..m {
                rc = super::super::utils::quant_matvec_batched_with_bf16_weight_io_g(
                    gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa,
                    beta_bf16_w, None,
                    normed_ptr.add(t * hidden_size), buf.beta.as_mut_ptr().add(t * n_v_heads),
                    1, n_v_heads as i32, hidden_size as i32, grain);
                if rc != 0 { break; }
            }
            rc
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN beta projection failed")); }

    let rc = unsafe {
        if iq_gemm_route(weights, gdn.attn_gate_dtype, m) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa,
                rot_in_ptr, buf.gate.as_mut_ptr(),
                m as i32, v_dim as i32, hidden_size as i32, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(),
                &gdn.attn_gate_soa, &gdn.attn_gate_kq_soa,
                None,
                rot_in_ptr, buf.gate.as_mut_ptr(),
                m as i32, v_dim as i32, hidden_size as i32, gpu, grain)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN gate projection failed")); }

    // KB2: one batched conv launch. Each session's window advances through its own rows and ends
    // at its final window in the live state (replaces the solo route's d2d copy of row m-1).
    let rc = unsafe {
        elementwise::laiath_conv1d_decode_silu_batch_n(
            batch.conv_ptrs, batch.conv_snap_ptrs,
            buf.qkv.as_ptr(), gdn.ssm_conv1d.as_ptr(), buf.qkv_conv.as_mut_ptr(),
            batch.seq_q, batch.cumsum, batch.batch_n as i32, qkv_dim as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN conv1d batch_n failed (rc={rc})")); }
    launch_note("gdn_conv", batch.batch_n, batch.max_m);

    // KB4: split + expand for all rows in ONE launch (pure copy, bit-equal to the solo kernel per row).
    debug_assert_eq!(s_v, s_k);
    let rc = unsafe {
        elementwise::laiath_qkv_split_expand_m(
            buf.qkv_conv.as_ptr(), buf.q_expanded.as_mut_ptr(), buf.k_expanded.as_mut_ptr(),
            buf.gdn_out.as_mut_ptr(), n_qk_heads as i32, n_v_heads as i32, s_k as i32, m as i32)
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN split_expand_m failed (rc={rc})")); }

    // Steps 7+8: alpha gate + beta sigmoid (same selection as gdn_post_conv_ex).
    let total = (m * n_v_heads) as i32;
    let rc = if m > 1 && crate::model::utils::decode_order_m_active() {
        let rc = unsafe {
            F32::gdn_gate(F32::alpha_ptr(buf), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(),
                F32::alpha_mut_ptr(buf), total, n_v_heads as i32)
        };
        if rc != 0 { rc } else {
            unsafe { F32::sigmoid_rows(F32::beta_ptr(buf), F32::beta_mut_ptr(buf),
                m as i32, n_v_heads as i32) }
        }
    } else {
        unsafe {
            F32::gdn_gate_sigmoid(
                F32::alpha_ptr(buf), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(),
                F32::alpha_mut_ptr(buf), total,
                F32::beta_ptr(buf), F32::beta_mut_ptr(buf), total,
                n_v_heads as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN gate+sigmoid failed")); }

    // Step 9, KB1: one batched recurrence launch over all sessions and heads.
    let scale = 1.0 / (s_k as f32).sqrt();
    let rc = unsafe {
        if let Some(r) = batch.replay {
            laiath_kernels::gated_delta_net::gdn_verify_f32_batch_n_replay(
                F32::q_expanded_ptr(buf), F32::k_expanded_ptr(buf), F32::gdn_out_ptr(buf),
                F32::alpha_ptr(buf), F32::beta_ptr(buf),
                batch.state_ptrs, r.pend_in, r.pend_n, r.pend_out, F32::norm_buf_mut_ptr(buf),
                batch.seq_q, batch.cumsum, batch.batch_n as i32,
                n_v_heads as i32, n_qk_heads as i32, s_k as i32, s_v as i32, scale,
                batch.rows, None)
        } else if batch.skip_final {
            laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_verify_f32_batch_n_skipfinal(
                F32::q_expanded_ptr(buf), F32::k_expanded_ptr(buf), F32::gdn_out_ptr(buf),
                F32::alpha_ptr(buf), F32::beta_ptr(buf),
                batch.state_ptrs, batch.state_snap_ptrs, F32::norm_buf_mut_ptr(buf),
                batch.seq_q, batch.cumsum, batch.batch_n as i32,
                n_v_heads as i32, n_qk_heads as i32, s_k as i32, s_v as i32, scale)
        } else {
            laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_verify_f32_batch_n(
                F32::q_expanded_ptr(buf), F32::k_expanded_ptr(buf), F32::gdn_out_ptr(buf),
                F32::alpha_ptr(buf), F32::beta_ptr(buf),
                batch.state_ptrs, batch.state_snap_ptrs, F32::norm_buf_mut_ptr(buf),
                batch.seq_q, batch.cumsum, batch.batch_n as i32,
                n_v_heads as i32, n_qk_heads as i32, s_k as i32, s_v as i32, scale)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN verify_f32 batch_n failed (rc={rc})")); }
    launch_note("gdn_rec", batch.batch_n, batch.max_m);

    // Steps 10+11: RMSNorm + SwiGLU (sigmoid gate for qwen4exp/moe only, as the solo route).
    let sigmoid_gate = matches!(weights.config.arch_tag(),
        crate::model::config::ModelArch::Qwen4Exp | crate::model::config::ModelArch::Qwen4Moe);
    let rc = if sigmoid_gate {
        let nrows = m * n_v_heads;
        let rc = unsafe {
            F32::rms_norm(F32::norm_buf_ptr(buf), gdn.ssm_norm.as_ptr(), F32::gdn_out_mut_ptr(buf),
                nrows as i32, s_v as i32, 1e-6)
        };
        if rc != 0 { rc } else {
            unsafe { F32::sigmoid_gate_mul(F32::gate_ptr(buf) as *mut <F32 as GdnPrecision>::Elem,
                F32::gdn_out_mut_ptr(buf), nrows * s_v) }
        }
    } else {
        unsafe {
            F32::rms_norm_swiglu(
                F32::norm_buf_ptr(buf), gdn.ssm_norm.as_ptr(),
                F32::gate_ptr(buf), F32::gdn_out_mut_ptr(buf),
                (m * n_v_heads) as i32, s_v as i32, 1e-6)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN norm+swiglu failed (layer {layer_idx})")); }

    // ssm_out: grouped-permutation rotation of a copy of gdn_out (decode site).
    let perm = if h_grouped(weights) { Some((s_v, n_qk_heads, n_v_heads / n_qk_heads)) } else { None };
    let src = buf.gdn_out.as_ptr();
    let out_in_ptr = super::dense_mlp::rotate_into_scratch(h, buf, src, m, v_dim, perm, gpu)?;
    let rc = unsafe {
        if iq_gemm_route(weights, gdn.ssm_out_dtype, m) {
            crate::model::utils::quant_matvec_batched_gq(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                out_in_ptr, buf.attn_out.as_mut_ptr(),
                m as i32, hidden_size as i32, v_dim as i32, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_g(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(),
                &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa,
                out_in_ptr, buf.attn_out.as_mut_ptr(),
                m as i32, hidden_size as i32, v_dim as i32, gpu, grain)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("rot n_m GDN output projection failed")); }
    // No attn_out f32->bf16 mirror here: the only caller (batched_rot.rs step 3) reads f32
    // `attn_out` through the f32add add+norm entries, which write `attn_out_bf16` themselves.
    Ok(())
}


#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::gdn_profile::{self, Bucket};

    #[test]
    fn wp22a1_gdn_profile_bucket_add_take_roundtrip() {
        // Local instance: add accumulates, take returns the sum and zeroes.
        let b = Bucket::new();
        assert_eq!(b.take(), 0);
        b.add(5);
        b.add(7);
        assert_eq!(b.take(), 12);
        assert_eq!(b.take(), 0);
    }

    #[test]
    fn wp22a1_gdn_profile_reset_all_zeroes_buckets() {
        gdn_profile::QKV_PROJ.add(3);
        gdn_profile::OUT_PROJ.add(4);
        gdn_profile::reset_all();
        assert_eq!(gdn_profile::QKV_PROJ.take(), 0);
        assert_eq!(gdn_profile::OUT_PROJ.take(), 0);
    }

    #[test]
    fn wp22a1_gdn_profile_enabled_follows_env() {
        // env is read per call: set and restore in this test.
        let prev = laiath_diag::diag_env!("LAIATH_PROFILE_GDN_SUBSTEPS").ok();
        unsafe { std::env::set_var("LAIATH_PROFILE_GDN_SUBSTEPS", "1") };
        let on = gdn_profile::enabled();
        unsafe { std::env::set_var("LAIATH_PROFILE_GDN_SUBSTEPS", "0") };
        let off = gdn_profile::enabled();
        match prev {
            Some(v) => unsafe { std::env::set_var("LAIATH_PROFILE_GDN_SUBSTEPS", v) },
            None => unsafe { std::env::remove_var("LAIATH_PROFILE_GDN_SUBSTEPS") },
        }
        assert!(on);
        assert!(!off);
    }
}
