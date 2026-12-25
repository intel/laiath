// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FA (Full Attention) layer forward pass.
//
// This is the canonical FA impl -- extracted from forward.rs. Contains:
//   - fa_forward: full prefill path (multi-token, writes K/V into buf.fa_k/fa_v)
//   - fa_forward_kv_only: decode path projections (single-token)
//   - fa_apply_gate_and_out: sigmoid gate + output projection (shared tail)
//   - fa_forward_kv_only_batched: batched verify projections (int4-pure only)
//   - fa_decode_sdp_with_paging: decode SDP dispatch ladder (bf16 ESIMD → chunked → scalar → f32 fallback)

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::GpuDevice;
#[cfg(feature = "sycl")]
use super::super::weights::FaWeights;
#[cfg(feature = "sycl")]
use super::super::weights::ModelWeights;
#[cfg(feature = "sycl")]
use super::super::weights::KQuantSoa;
#[cfg(feature = "sycl")]
use super::super::forward::{ScratchBuffers, quant_matvec};

#[cfg(feature = "sycl")]
use super::super::utils::{
    quant_matvec_bf16in, quant_matvec_bf16in_m,
    quant_matvec_kquant_bf16io, quant_matvec_bf16in_kq_m, quant_matvec_bf16io_kq_m,
    quant_matvec_bf16in_kv_fused_m,
    has_bf16_matvec_input, has_kquant_bf16io,
    quant_matvec_batched_soa_kq, quant_matvec_batched_soa_kq_bf16in,
    quant_matvec_batched_soa_kq_bf16in_g,
};
#[cfg(feature = "sycl")]
use super::super::bf16_act;

/// Single-row f32-input matvec for the decode projections. A converted K-quant / Q8_0 tensor
/// (`kq_soa` Some) is read through its SOA views: the loader frees its AOS arena and empties the
/// AOS view (weights.rs `kq_droppable_non_moe`), so the AOS `quant_matvec` would read freed memory
/// (qwen4exp blk.3 attn_k Q6_K next to an IQ4_XS attn_q: DEVICE_LOST on the first decode step).
/// Every other dtype keeps the AOS `quant_matvec` route.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_matvec_f32(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
    kq_soa: &Option<KQuantSoa>,
    input: *const f32,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
    gpu: &GpuDevice,
) -> i32 {
    if kq_soa.is_some() {
        quant_matvec_batched_soa_kq(dtype, packed, soa, kq_soa, input, output, 1, nrows, ncols, gpu)
    } else {
        quant_matvec(dtype, packed, soa, input, output, nrows, ncols)
    }
}

/// True when the FA o_proj takes `fa_proj_batched`: `seq_len > 32`, or `grain > 0 && seq_len > 1`
/// (C-GRAIN-ALL, qwen4exp). Pure.
#[allow(dead_code)]
#[inline]
pub(crate) fn fa_oproj_grain_route(grain: i32, seq_len: usize) -> bool {
    seq_len > 32 || (grain > 0 && seq_len > 1)
}

/// Multi-row FA projection. qwen4exp IQ4_NL / IQ3_S / IQ4_XS at chunk m take the oneDNN GEMM arm of
/// `quant_matvec_batched` (same route as the GDN projections, gdn.rs `iq_gemm_route`):
/// `quant_matvec_batched_soa_kq*` has no IQ arm and runs a per-token matvec loop (DBG-1).
/// Every other dtype / arch keeps `quant_matvec_batched_soa_kq_bf16in`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
unsafe fn fa_proj_batched(
    weights: &ModelWeights,
    dtype: u32,
    packed: *const u8,
    soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
    kq_soa: &Option<KQuantSoa>,
    input_bf16: Option<*const u16>,
    input: *const f32,
    output: *mut f32,
    m: i32,
    nrows: i32,
    ncols: i32,
    gpu: &GpuDevice,
) -> i32 {
    let grain = super::super::utils::iq_grain_for(weights.config.arch_tag());
    // qwen4exp BF16 weights (the MTP head's FA q/k/v, WP-S1q19d K/V pass) at m > 1 take the fixed-grain BF16
    // GEMM of `quant_matvec_batched_g`; the `_soa_kq` dispatcher below has no BF16 arm and would loop per token.
    if super::gdn::iq_gemm_route(weights, dtype, m as usize) || super::super::utils::bf16_grain_arm(dtype, m, grain) {
        super::super::utils::quant_matvec_batched_gq(dtype, packed, soa, input, output, m, nrows, ncols, grain)
    } else {
        quant_matvec_batched_soa_kq_bf16in_g(dtype, packed, soa, kq_soa, input_bf16, input, output, m, nrows, ncols, gpu,
            grain)
    }
}

/// WP-DK1 decision echo input: set once the m=1 K2 fused gate-apply ran.
#[cfg(feature = "sycl")]
pub(crate) static DK1_K2_FUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// WP-DK2 decision echo inputs (values at the last m=1 decode token that
/// reached the item): QGKV 0 = not taken, 1 = merged launch, 2 = fell back.
#[cfg(feature = "sycl")]
pub(crate) static DK2_QGKV_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(feature = "sycl")]
pub(crate) static DK2_ROPEKV_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "sycl")]
pub(crate) static DK2_GATE2_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// WP-DK2 ROPEKV: device pointers of the DK1 n=1 K/V write bundle for the
/// current FA layer (set by decode.rs before `fa_forward_kv_only`, consumed
/// by `fa_qkv_rope_minicpm5`, which then writes K/V into the paged pool).
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub(crate) struct Dk2KvCtx {
    pub k: *const u64,
    pub v: *const u64,
    pub bt: *const u64,
    pub pos: *const u64,
    pub nblk: *const u64,
    pub page_size: i32,
}

#[cfg(feature = "sycl")]
thread_local! {
    /// Set by decode.rs for one layer; taken by `fa_qkv_rope_minicpm5`.
    pub(crate) static DK2_ROPEKV_CTX: std::cell::Cell<Option<Dk2KvCtx>> = const { std::cell::Cell::new(None) };
    /// Set when the rope kernel also wrote K/V (decode.rs then skips its write).
    pub(crate) static DK2_ROPEKV_DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// WP-DK2 GATE2: raw gate projection pointer for the m=1 decode SDP call
    /// (null = not requested); set/cleared by decode.rs around the SDP call.
    pub(crate) static DK2_GATE_PTR: std::cell::Cell<*const f32> = const { std::cell::Cell::new(std::ptr::null()) };
    /// Set by the SDP ladder when the `_gated` entry wrote sigmoid(gate)*out
    /// into `fa_out`; consumed by `fa_apply_gate_and_out_qwen`.
    pub(crate) static DK2_GATE_DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One Q4_K SoA segment for the merged m=1 projection launch (None unless the
/// weight is a `KQuantSoa::Q4K` of dtype 12).
#[cfg(feature = "sycl")]
fn dk2_q4k_seg(
    dtype: u32, kq: &Option<KQuantSoa>, out: *mut f32, rows: usize,
) -> Option<laiath_kernels::dequant::LaiathQ4kSeg> {
    match kq {
        Some(KQuantSoa::Q4K { d, dmin, scales, qs }) if dtype == 12 => {
            Some(laiath_kernels::dequant::LaiathQ4kSeg {
                d: d.as_ptr(), dmin: dmin.as_ptr(), sc: scales.as_ptr(), qs: qs.as_ptr(),
                out, rows: rows as i32,
            })
        }
        _ => None,
    }
}

/// WP-DK2 QGKV: Q, gate, K (and V when Q4_K) in one launch. Returns the number
/// of segments launched (3 or 4), or 0 when the precondition fails or the
/// entry rejects (nothing launched; the caller runs the HEAD calls).
#[cfg(feature = "sycl")]
fn dk2_qgkv(
    fa: &FaWeights, buf: &mut ScratchBuffers, q_dim: usize, kv_dim: usize,
    hidden_size: usize, input: *const f32,
) -> usize {
    use std::sync::atomic::Ordering;
    let gate_ok = fa.attn_gate.is_some();
    let q = dk2_q4k_seg(fa.attn_q_dtype, &fa.attn_q_kq_soa, buf.fa_q.as_mut_ptr(), q_dim);
    let g = dk2_q4k_seg(fa.attn_gate_dtype, &fa.attn_gate_kq_soa, buf.fa_gate.as_mut_ptr(), q_dim);
    let k = dk2_q4k_seg(fa.attn_k_dtype, &fa.attn_k_kq_soa, buf.fa_k.as_mut_ptr(), kv_dim);
    let (true, Some(q), Some(g), Some(k)) = (gate_ok, q, g, k) else { return 0 };
    let mut segs = [q, g, k, k];
    let mut n = 3usize;
    if let Some(v) = dk2_q4k_seg(fa.attn_v_dtype, &fa.attn_v_kq_soa, buf.fa_v.as_mut_ptr(), kv_dim) {
        segs[3] = v;
        n = 4;
    }
    let rc = unsafe {
        laiath_kernels::dequant::laiath_dequant_matvec_q4_k_soa_m1_seg(
            segs.as_ptr(), n as i32, input, hidden_size as i32)
    };
    if rc != 0 {
        DK2_QGKV_STATE.store(2, Ordering::Relaxed);
        return 0;
    }
    if DK2_QGKV_STATE.load(Ordering::Relaxed) == 0 { DK2_QGKV_STATE.store(1, Ordering::Relaxed); }
    n
}

/// Records, once per distinct `(arm, taken)` pair, whether a FA decode-time
/// fused K/V dtype arm (`LAIATH_FA_KV_FUSED`-gated) was actually dispatched.
/// Mirrors `moe_log_gate_once` (moe_qwen.rs:97) so an E2E run can PROVE from
/// stderr which fused-K/V arm fired instead of inferring it from source.
#[cfg(feature = "sycl")]
fn fa_kv_fuse_log_gate_once(arm: &'static str, taken: bool) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: std::sync::OnceLock<Mutex<HashSet<(&'static str, bool)>>> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = seen.lock().unwrap();
    if seen.insert((arm, taken)) {
        eprintln!("[LAIATH][fa-kv-fuse-path-proof] arm={arm} taken={taken}");
    }
}

/// `LAIATH_FA_KV_2LAUNCH_FALLBACK` — rollback lever for the
/// `fa_forward_kv_only_batched` multi-M K/V fallback fix. Default ON (1).
///
/// ON  (default): when the fused K+V multi-M kernel DECLINES, K and V retry via
///                the 2-launch `quant_matvec_bf16in_kq_m` reference, so at m>15
///                they take the wide-DPAS arm (as Q+gate already does) and the
///                already-computed Q+gate result is kept.
/// OFF (`=0`)   : restores the pre-fix behavior — a fused decline cascades ALL
///                THREE projections into the per-token single-row loop,
///                discarding the successful Q+gate. Kept so the fix can be A/B'd
///                or rolled back at runtime without a rebuild.
///
/// Read once and cached: this sits on the per-layer decode hot path (25x/round
/// in DFlash2's case), same reason `utils.rs::dpas_ggemv_m32_enabled` caches.
#[cfg(feature = "sycl")]
#[inline]
fn kv_2launch_fallback_enabled() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| laiath_diag::diag_env!("LAIATH_FA_KV_2LAUNCH_FALLBACK").ok().as_deref() != Some("0"))
}

// ---------------------------------------------------------------------------
// DropKV oracle dump hooks (task 10-20-dropkv-ar-27b, plan.md §C-1). Prefill
// only, env-gated, read once. LAIATH_DUMP_FA_K -> K, LAIATH_DUMP_FA_V -> V and
// a (SDP output before the gate), LAIATH_DUMP_FA_Q -> Q; LAIATH_DUMP_FA_TAIL
// rows (default 64) for the q/a tail files. Files per FA layer L, chunk start s:
//   L{L:02}_c{s:06}_{k,v}.npy f32 [chunk_len, n_kv, hd]
//   L{L:02}_c{s:06}_{q,a}_tail.npy f32 [r, n_heads, hd], r = min(TAIL, chunk_len)
// plus meta.json (rewritten per chunk).
// ---------------------------------------------------------------------------
#[cfg(feature = "sycl")]
pub(crate) struct FaDumpCfg {
    k: Option<std::path::PathBuf>,
    v: Option<std::path::PathBuf>,
    q: Option<std::path::PathBuf>,
    tail: usize,
}

#[cfg(feature = "sycl")]
impl FaDumpCfg {
    pub(crate) fn k_or_v(&self) -> bool { self.k.is_some() || self.v.is_some() }
    pub(crate) fn q_on(&self) -> bool { self.q.is_some() }
    pub(crate) fn v_on(&self) -> bool { self.v.is_some() }
}

#[cfg(feature = "sycl")]
pub(crate) fn fa_dump_cfg()-> &'static FaDumpCfg {
    static CFG: std::sync::OnceLock<FaDumpCfg> = std::sync::OnceLock::new();
    CFG.get_or_init(|| {
        let d = |r: Result<String, std::env::VarError>| r.ok().filter(|s| !s.is_empty()).map(std::path::PathBuf::from);
        FaDumpCfg {
            k: d(laiath_diag::diag_env!("LAIATH_DUMP_FA_K")),
            v: d(laiath_diag::diag_env!("LAIATH_DUMP_FA_V")),
            q: d(laiath_diag::diag_env!("LAIATH_DUMP_FA_Q")),
            tail: laiath_diag::diag_env!("LAIATH_DUMP_FA_TAIL").ok().and_then(|s| s.parse().ok())
                .filter(|&t: &usize| t > 0).unwrap_or(64),
        }
    })
}

#[cfg(feature = "sycl")]
thread_local! {
    /// True when the last `fa_forward_kv_only_qwen` produced bf16 `fa_q` (the arm's own flag).
    pub(crate) static FA_Q_BF16: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// True when the last `fa_prefill_sdp_hd256_paged` wrote bf16 into `fa_out` (the arm's own flag).
    pub(crate) static FA_OUT_BF16: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// D2H `n` elements starting at element `off`, widening bf16 (u16) to f32 when `bf16`.
#[cfg(feature = "sycl")]
fn fa_dump_read(gpu: &GpuDevice, ptr: *const f32, off: usize, n: usize, bf16: bool) -> Vec<f32> {
    gpu.sync();
    if bf16 {
        let mut raw = vec![0u16; n];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                raw.as_mut_ptr() as *mut u8, (ptr as *const u16).add(off) as *const u8, (n * 2) as i64);
        }
        raw.into_iter().map(|u| f32::from_bits((u as u32) << 16)).collect()
    } else {
        let mut h = vec![0.0f32; n];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                h.as_mut_ptr() as *mut u8, ptr.add(off) as *const u8, (n * 4) as i64);
        }
        h
    }
}

#[cfg(feature = "sycl")]
fn fa_dump_meta(dir: &std::path::Path, weights: &ModelWeights, n_tokens: usize) {
    std::fs::create_dir_all(dir).ok();
    let fa_layers: Vec<String> = weights.layer_types.iter().enumerate()
        .filter(|(_, t)| **t == super::super::weights::LayerType::FullAttention)
        .map(|(i, _)| i.to_string()).collect();
    let meta = format!(
        "{{\"n_tokens\": {}, \"fa_layers\": [{}], \"n_heads\": {}, \"n_kv\": {}, \"head_dim\": {}, \"scale\": {}}}\n",
        n_tokens, fa_layers.join(", "), weights.n_heads, weights.n_kv_heads, weights.head_dim,
        1.0 / (weights.head_dim as f32).sqrt());
    std::fs::write(dir.join("meta.json"), meta).ok();
}

/// K and V (f32 `fa_k`/`fa_v`, as the paged write reads them) for one chunk.
#[cfg(feature = "sycl")]
pub(crate) fn dump_fa_kv(
    gpu: &GpuDevice, weights: &ModelWeights, buf: &ScratchBuffers,
    layer: usize, start: usize, chunk_len: usize,
) {
    let cfg = fa_dump_cfg();
    let n = chunk_len * weights.n_kv_heads * weights.head_dim;
    let shape = [chunk_len, weights.n_kv_heads, weights.head_dim];
    for (dir, b, kind) in [(&cfg.k, &buf.fa_k, "k"), (&cfg.v, &buf.fa_v, "v")] {
        let Some(dir) = dir else { continue };
        fa_dump_meta(dir, weights, start + chunk_len);
        let h = fa_dump_read(gpu, b.as_ptr(), 0, n, false);
        crate::model::utils::save_npy(
            &dir.join(format!("L{layer:02}_c{start:06}_{kind}.npy")), &h, &shape);
        eprintln!("DUMP_FA layer={layer} chunk={start} kind={kind} rows={chunk_len}");
    }
}

/// Tail rows of Q (SDP input, kind "q") or a (SDP output before the gate, kind "a").
/// `bf16` = the dtype flag of the arm that produced the buffer.
#[cfg(feature = "sycl")]
pub(crate) fn dump_fa_tail(
    gpu: &GpuDevice, weights: &ModelWeights, buf: &ScratchBuffers,
    layer: usize, start: usize, chunk_len: usize, kind: &str, bf16: bool,
) {
    let cfg = fa_dump_cfg();
    let (dir, b) = match kind {
        "q" => (&cfg.q, &buf.fa_q),
        _ => (&cfg.v, &buf.fa_out),
    };
    let Some(dir) = dir else { return };
    fa_dump_meta(dir, weights, start + chunk_len);
    let r = cfg.tail.min(chunk_len);
    let row = weights.n_heads * weights.head_dim;
    let h = fa_dump_read(gpu, b.as_ptr(), (chunk_len - r) * row, r * row, bf16);
    crate::model::utils::save_npy(
        &dir.join(format!("L{layer:02}_c{start:06}_{kind}_tail.npy")), &h,
        &[r, weights.n_heads, weights.head_dim]);
    eprintln!("DUMP_FA layer={layer} chunk={start} kind={kind} rows={r}");
}

/// Paged KV context for the chunk-0 attention arm (WP-PF4A): raw per-layer
/// pool pointers and the layer's block table, built by `prefill_with_cache_qwen`
/// only for MiniCPM5 plain-bf16 paged prefill.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub(crate) struct FaPaged0 {
    pub k_dst: *mut u16,
    pub v_dst: *mut u16,
    pub block_table: *const i32,
    pub page_size: i32,
    pub blocks_per_session: i32,
    pub fa_rank: i32,
}

/// `LAIATH_MC5_PF4A_OFF` parse: `1` = chunk-0 paged arm off; unset or other = on.
#[cfg(feature = "sycl")]
pub(crate) fn pf4a_off_parse(s: Option<&str>) -> bool {
    matches!(s, Some("1"))
}

#[cfg(feature = "sycl")]
fn pf4a_gate_on() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| {
        let off = pf4a_off_parse(std::env::var("LAIATH_MC5_PF4A_OFF").ok().as_deref());
        eprintln!(
            "[prefill-attn] pf4a chunk0 route={}",
            if off { "off reason=env" } else { "paged" }
        );
        off
    });
    !off
}

#[cfg(feature = "sycl")]
pub(crate) fn fa_forward_qwen(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
    pre_gate_tap: Option<(&mut crate::model::session_cache::DropKvRing, usize)>,
    paged0: Option<FaPaged0>,
) -> Result<(), anyhow::Error> {
    // normed_hidden is in buf.scratch
    let normed_ptr = buf.scratch.as_ptr();
    // C-ROT: q/k/v share one rotated copy of the attn-norm output (R5120); `buf.scratch`
    // stays unrotated. The `_bf16in` sites read `rot` through their f32 `input` argument
    // (a dtype-143 weight falls through to the f32 path, C-K2 / RT-44).
    let normed_ptr = match weights.hadamard.as_ref() {
        Some(h) if fa.attn_gate.is_none() => {
            super::dense_mlp::rotate_into_scratch(h, buf, normed_ptr, seq_len, weights.hidden_size, None, gpu)?
        }
        _ => normed_ptr,
    };

    // Elementwise module: default path uses `elementwise` (mergeback symbols),
    // int4-pure uses `elementwise_q4_0` (qwen symbols). Both export identical
    // function signatures.
    use laiath_kernels::elementwise_q4_0 as elementwise;

    use laiath_kernels::attention;

    let hidden_size = weights.hidden_size;
    let n_heads = weights.n_heads;     // 16
    let n_kv = weights.n_kv_heads;     // 2
    let head_dim = weights.head_dim;   // 256
    let qg_dim = n_heads * head_dim * 2; // 8192

    // MiniCPM5 (separate attn_gate projection, no QK-norm, NEOX rope over
    // all head_dim): steps 1-7 are replaced by one helper. fa_q / fa_k /
    // fa_v / fa_gate come out in the layout the SDP and the gate tail below
    // already consume. The f32 normed hidden in buf.scratch is authoritative
    // on this prefill path, so no bf16 -> f32 resync.
    if fa.attn_gate.is_some() {
        fa_qkv_rope_minicpm5(fa, weights, buf, seq_len, gpu, false)?;
    } else {
    // 1. Q+gate projection: hidden -> [seq, 8192]. For seq_len >= threshold
    // and Q4_0 SOA weights, one batched DPAS GEMM replaces the M-loop GEMV
    // (~2-3x speedup on the ULT). int4-pure: K-quants route through SOA
    // bf16-in path (input is already bf16-rounded, so repack is lossless).
    // Round-19A.2: pass scratch_bf16 (post-attn-norm bf16 shadow, populated
    // by Round-17 sync_to_bf16) so the M>64 oneDNN dispatch uses the
    // bf16-input prefill_dense FFI directly — saves the per-FFI-call f32→bf16
    // staging that the `_f32in` variants perform.
    let scratch_bf16_in = buf.scratch_bf16.as_ref().map(|b| b.as_ptr() as *const u16);
    let rc = unsafe {
        {
            fa_proj_batched(weights,
                fa.attn_q_dtype, fa.attn_q.as_ptr(),
                &fa.attn_q_soa, &fa.attn_q_kq_soa,
                scratch_bf16_in,
                normed_ptr, buf.fa_q_gate.as_mut_ptr(),
                seq_len as i32, qg_dim as i32, hidden_size as i32, gpu)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA Q+gate projection failed")); }

    // 2. Split Q and gate from interleaved layout on GPU.
    // Layout per token: [Q(head_dim) Gate(head_dim)] × n_heads.
    // The flat head count `seq_len * n_heads` is bit-identical to the previous
    // host loop (each (t, h) pair maps 1:1 to a flat head index — see
    // fa_forward_kv_only / fa_forward_kv_only_batched call sites).
    let rc = unsafe {
        elementwise::laiath_interleaved_split(
            buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(),
            (seq_len * n_heads) as i32, head_dim as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA Q/gate interleaved split failed")); }

    // 3. K projection: hidden -> [seq, 2, 256] (batched)
    // Default path: K/V are always Q8_0. int4-pure: dtype varies per model.
    // Round-19A.2: same scratch_bf16 shadow as Q+gate above.
    let k_dtype = fa.attn_k_dtype;
    let k_dim = n_kv * head_dim; // 512
    let rc = unsafe {
        {
            fa_proj_batched(weights,
                k_dtype, fa.attn_k.as_ptr(),
                &fa.attn_k_soa, &fa.attn_k_kq_soa,
                scratch_bf16_in,
                normed_ptr, buf.fa_k.as_mut_ptr(),
                seq_len as i32, k_dim as i32, hidden_size as i32, gpu)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA K projection failed")); }

    // 4. V projection: hidden -> [seq, 2, 256] (batched)
    let v_dtype = fa.attn_v_dtype;
    let v_dim = n_kv * head_dim; // 512
    let rc = unsafe {
        {
            fa_proj_batched(weights,
                v_dtype, fa.attn_v.as_ptr(),
                &fa.attn_v_soa, &fa.attn_v_kq_soa,
                scratch_bf16_in,
                normed_ptr, buf.fa_v.as_mut_ptr(),
                seq_len as i32, v_dim as i32, hidden_size as i32, gpu)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA V projection failed")); }

    // 5. RMSNorm Q per-head: treat [seq*n_heads, head_dim] with attn_q_norm [head_dim]
    // Q norm: nrows={seq_len * n_heads}, ncols={head_dim}
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.fa_q.as_mut_ptr(),
            (seq_len * n_heads) as i32, head_dim as i32, 1e-6,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA Q norm failed")); }

    // 6. RMSNorm K per-head: treat [seq*n_kv, head_dim]
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.fa_k.as_mut_ptr(),
            (seq_len * n_kv) as i32, head_dim as i32, 1e-6,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA K norm failed")); }

    // 7. RoPE on Q and K. fa_forward only runs on FullAttention layers
    // (Qwen3.5/3.6 hybrid), so we read the FA-arm RoPE params unconditionally.
    // Gemma 4's SlidingWindow layers go through `gemma4_attn_forward_with_idx`, which
    // selects `rope.for_layer(LayerType::SlidingWindow)` instead.
    let rope_fa = weights.config.rope.fa;
    let n_rot = rope_fa.dim_count as i32;
    let theta_base = rope_fa.theta_base;

    // RoPE Q: n_tokens={seq_len}, n_heads={n_heads}, head_dim={head_dim}, n_rot={n_rot}
    //
    // M-RoPE (Phase 5e, image-support epic): `buf.positions` is row-major by
    // axis (`[T seq..., H seq..., W seq...]`, 3*seq_len i32s total) and
    // `buf.mrope_section` is the device `[T,H,W]` frequency-slot split
    // constant (`QWEN35_VL_MROPE_SECTION` by default). With no image present
    // `compute_mrope_position_ids(None)` fills all 3 axes identically, so
    // this is bit-identical to the old 1D RoPE for text-only requests.
    let rc = unsafe {
        elementwise::laiath_rope_neox_mrope(
            buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
            seq_len as i32, n_heads as i32, head_dim as i32, n_rot, theta_base,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA Q RoPE failed")); }

    // Same M-RoPE integration as the Q RoPE call above — see comment there.
    let rc = unsafe {
        elementwise::laiath_rope_neox_mrope(
            buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
            seq_len as i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA K RoPE failed")); }
    }

    // OSCAR Q capture (#528 task #134): if enabled, append this FA layer's
    // post-RoPE Q for offline rotation calibration (R_K needs the query
    // covariance; R_V needs the score-weighted V covariance w=K(QᵀQ)K). No-op
    // otherwise. Captured AFTER RoPE so Q matches the K/V the cache stores.
    super::super::oscar_g2::maybe_capture_q(gpu, &buf.fa_q, seq_len)?;

    // OSCAR G2 measurement hook (#528): if a G2 context is installed on this
    // thread, degrade post-RoPE K/V in place with the verified CPU-reference
    // OSCAR roundtrip (rotate->INT2->unrotate) for this FA layer, so attention
    // below consumes exactly what the OSCAR cache would store. No-op otherwise.
    super::super::oscar_g2::maybe_apply(gpu, &buf.fa_k, &buf.fa_v, seq_len)?;

    // 8. GQA Attention (prefill: seq_q == seq_k, q_start_pos == 0).
    //
    // - seq_len > 256 && head_dim == 256 && !LAIATH_FORCE_SCALAR_SDP:
    //   bf16 HD=256 causal kernel (new; unblocks long prefill).
    // - 64 <= seq_len <= 256: DPAS/XMX kernel (fast, but register-score-cap 256).
    // - otherwise: SLM-based scalar kernel (MAX_SEQ_LEN=4096 cap).
    //
    // The DPAS kernel silently writes out of bounds beyond 256, and the scalar
    // kernel hard-caps at 4096, so routing > 256 && HD==256 through the bf16
    // kernel is required for long prefill correctness.
    let scale = 1.0 / (head_dim as f32).sqrt();
    // Bidirectional-prompt models (`ModelConfig::prompt_bidirectional`) always take the
    // bf16 HD=256 kernel with the causal mask off (the DPAS / scalar tiers below are
    // causal-only), and refuse to run if that kernel is unavailable.
    let bidirectional = weights.config.prompt_bidirectional;
    if bidirectional && (head_dim != 256 || laiath_diag::diag_env!("LAIATH_FORCE_SCALAR_SDP").is_ok()) {
        return Err(anyhow::anyhow!(
            "bidirectional prompt attention needs the bf16 HD=256 SDP kernel (head_dim={head_dim})"));
    }
    let use_bf16_hd256 = (seq_len > 256 || bidirectional)
        && head_dim == 256
        && laiath_diag::diag_env!("LAIATH_FORCE_SCALAR_SDP").is_err();
    // 12-10 S1 item D2: on the bf16 HD256 arm, fold bf16->f32 + sigmoid + gate mul + the
    // o_proj input rotate (+ its bf16 X stage) into one launch reading fa_obf16 / fa_gate.
    // fa_out and fa_gate are then not written; every reader of them between SDP and o_proj
    // (DropKV pre-gate tap, FA q/v dumps, LAIATH_DUMP_FA_GATE) disables the fold.
    let fold_fa_out = use_bf16_hd256
        && fa_out_fold_on(weights, seq_len, n_heads * head_dim)
        && pre_gate_tap.is_none()
        && !fa_dump_cfg().q_on()
        && !fa_dump_cfg().v_on()
        && laiath_diag::diag_env!("LAIATH_DUMP_FA_GATE").is_err();
    let rc = if use_bf16_hd256 {
        // Lazily allocate bf16 scratch (idempotent, shared across FA layers).
        buf.ensure_fa_bf16(gpu, seq_len, weights)?;
        // Convert Q/K/V f32 -> bf16 into buf.fa_*bf16. Use the real
        // `laiath_kernels::elementwise` module unconditionally here (the local
        // `elementwise` alias may point at `elementwise_q4_0` on the int4-pure
        // path, which doesn't carry the bf16 round-trip helpers).
        unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_q.as_ptr(),
                buf.fa_qbf16.as_ref().unwrap().as_mut_ptr(),
                (seq_len * n_heads * head_dim) as i32,
            );
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_k.as_ptr(),
                buf.fa_kbf16.as_ref().unwrap().as_mut_ptr(),
                (seq_len * n_kv * head_dim) as i32,
            );
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_v.as_ptr(),
                buf.fa_vbf16.as_ref().unwrap().as_mut_ptr(),
                (seq_len * n_kv * head_dim) as i32,
            );
        }
        // Run the new bf16 HD=256 causal kernel.
        let rc = unsafe {
            attention::laiath_esimd_sdp_hd256_bf16_causal(
                buf.fa_qbf16.as_ref().unwrap().as_ptr(),
                buf.fa_kbf16.as_ref().unwrap().as_ptr(),
                buf.fa_vbf16.as_ref().unwrap().as_ptr(),
                buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
                buf.fa_obf16.as_ref().unwrap().as_mut_ptr(),
                seq_len as i32, seq_len as i32,
                n_heads as i32, n_kv as i32,
                if bidirectional { 0 } else { 1 }, /* is_causal */
            )
        };
        if rc == 0 && !fold_fa_out {
            // Convert O bf16 -> f32 back into fa_out.
            unsafe {
                laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                    buf.fa_obf16.as_ref().unwrap().as_ptr(),
                    buf.fa_out.as_mut_ptr(),
                    (seq_len * n_heads * head_dim) as i32,
                );
            }
        }
        rc
    } else if seq_len >= 64 {
        // WP-PF4A: chunk 0 through the paged DPAS hd128 kernel (K/V written
        // to the pool first). Any failure falls back to the non-paged kernel.
        let mut paged_rc: Option<i32> = None;
        let mut paged_fail: Option<String> = None;
        if let Some(p) = paged0 {
            if pf4a_gate_on() {
                let kv_stride = (n_kv * head_dim) as i32;
                let (rc_k, rc_v) = unsafe {
                    let rc_k = elementwise::laiath_kv_write_pos_bf16_paged_m(
                        p.k_dst, p.block_table, 0, p.blocks_per_session, p.page_size,
                        0, kv_stride, seq_len as i32, buf.fa_k.as_ptr(),
                    );
                    let rc_v = if rc_k == 0 {
                        elementwise::laiath_kv_write_pos_bf16_paged_m(
                            p.v_dst, p.block_table, 0, p.blocks_per_session, p.page_size,
                            0, kv_stride, seq_len as i32, buf.fa_v.as_ptr(),
                        )
                    } else { rc_k };
                    (rc_k, rc_v)
                };
                if rc_k != 0 || rc_v != 0 {
                    paged_fail = Some(format!("{}", if rc_k != 0 { rc_k } else { rc_v }));
                } else {
                    let r = fa_prefill_dpas_paged(
                        buf.fa_q.as_ptr(), buf.fa_out.as_mut_ptr(),
                        seq_len, seq_len, 0, n_heads, n_kv, head_dim, scale,
                        p.k_dst as *const u16, p.v_dst as *const u16,
                        p.block_table, p.page_size, p.fa_rank, true, true,
                    );
                    match r {
                        Some(0) => {
                            paged_rc = Some(0);
                            static USED_ONCE: std::sync::Once = std::sync::Once::new();
                            USED_ONCE.call_once(|| {
                                eprintln!("[prefill-attn] pf4a chunk0 used seq={seq_len}");
                            });
                        }
                        Some(rc) => paged_fail = Some(format!("{rc}")),
                        None => paged_fail = Some("none".to_string()),
                    }
                }
            }
        }
        if let Some(rc) = paged_fail {
            static FB_ONCE: std::sync::Once = std::sync::Once::new();
            FB_ONCE.call_once(|| {
                eprintln!("[prefill-attn] pf4a fallback rc={rc}");
            });
        }
        if paged_rc == Some(0) {
            0
        } else {
        unsafe {
            attention::laiath_gqa_attention_prefill_dpas(
                buf.fa_q.as_ptr(), buf.fa_k.as_ptr(), buf.fa_v.as_ptr(),
                buf.fa_out.as_mut_ptr(),
                seq_len as i32, seq_len as i32,
                n_heads as i32, n_kv as i32, head_dim as i32,
                scale, 0,
            )
        }
        }
    } else {
        unsafe {
            attention::laiath_gqa_attention(
                buf.fa_q.as_ptr(), buf.fa_k.as_ptr(), buf.fa_v.as_ptr(),
                buf.fa_out.as_mut_ptr(),
                seq_len as i32, seq_len as i32,
                n_heads as i32, n_kv as i32, head_dim as i32,
                scale, 0,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA GQA attention failed")); }

    // 12-10 S1 item D2 fold (see `fold_fa_out`): rot = rotate(sigmoid(gate) * f32(o_bf16)).
    // rc != 0 converts O to f32 and runs the chain below unchanged.
    let folded_o_in: Option<*const f32> = if fold_fa_out {
        let o_dim = n_heads * head_dim;
        let h = weights.hadamard.as_ref().expect("fa_out_fold_on checked hadamard");
        buf.ensure_rot(gpu, seq_len, o_dim)?;
        let rot = buf.rot.as_ref().expect("rot ensured").as_mut_ptr();
        super::dense_mlp::clear_prerotated(); // this launch overwrites `rot`
        let stage = if fa.attn_output_dtype == 143 {
            super::super::utils::ptq1_0_stage_block(rot, seq_len, hidden_size, o_dim)
        } else {
            None
        };
        let rc = unsafe {
            h.fa_gate_rotate_into(
                buf.fa_obf16.as_ref().unwrap().as_ptr(),
                buf.fa_gate.as_ptr(),
                rot,
                stage.map_or(std::ptr::null_mut(), |s| s.0),
                seq_len,
                o_dim,
            )
        };
        if rc == 0 {
            if let Some((xb, arena_gen)) = stage {
                super::super::utils::seed_ptq1_0_stage(rot, seq_len, o_dim, xb, arena_gen);
            }
            Some(rot as *const f32)
        } else {
            unsafe {
                laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                    buf.fa_obf16.as_ref().unwrap().as_ptr(),
                    buf.fa_out.as_mut_ptr(),
                    (seq_len * o_dim) as i32,
                );
            }
            None
        }
    } else {
        None
    };

    let o_in_ptr = match folded_o_in {
        Some(p) => p,
        None => fa_gate_rotate_chain(weights, buf, seq_len, gpu, layer_idx, pre_gate_tap)?,
    };
    let rc = unsafe {
        {
            fa_proj_batched(weights,
                fa.attn_output_dtype, fa.attn_output.as_ptr(),
                &fa.attn_output_soa, &fa.attn_output_kq_soa, None,
                o_in_ptr, buf.attn_out.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, (n_heads * head_dim) as i32, gpu)
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA output projection failed")); }

    Ok(())
}

/// 12-10 S1 item D2 gate: the FA output fold runs on the plain prefill route (m > 64, not
/// row-invariant multi-m) of a rotated model with an `o_dim` sign vector.
/// `LAIATH_FUSED_FA_OUT=0` disables it (A/B timing escape hatch).
#[cfg(feature = "sycl")]
fn fa_out_fold_on(weights: &ModelWeights, seq_len: usize, o_dim: usize) -> bool {
    static OPT_OUT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let opt_out = *OPT_OUT.get_or_init(|| std::env::var("LAIATH_FUSED_FA_OUT").map(|v| v == "0").unwrap_or(false));
    !opt_out
        && seq_len > 64
        && !super::super::utils::row_invariant_multi_m()
        && weights.hadamard.as_ref().is_some_and(|h| h.signs_for(o_dim).is_some())
}

/// The unfused FA prefill tail from the SDP output in `fa_out` (f32) to the o_proj input:
/// DropKV pre-gate tap, FA q/v dumps, sigmoid(gate) * fa_out, LAIATH_DUMP_FA_GATE, and the
/// o_proj input rotate. Returns the o_proj input pointer.
#[cfg(feature = "sycl")]
fn fa_gate_rotate_chain(
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
    pre_gate_tap: Option<(&mut crate::model::session_cache::DropKvRing, usize)>,
) -> Result<*const f32, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    let (n_heads, head_dim) = (weights.n_heads, weights.head_dim);
    // DropKV tap (cold chunk, f32): Q (SDP input) and a (SDP out, pre-gate).
    if let Some((ring, rank)) = pre_gate_tap {
        ring.push_rows(
            rank, buf.fa_q.as_ptr() as *const u8, false,
            buf.fa_out.as_ptr() as *const u8, false, seq_len)?;
    }

    // DropKV oracle dump (cold chunk, all f32): Q (SDP input) and a (SDP out, pre-gate).
    {
        let c = fa_dump_cfg();
        if c.q.is_some() { dump_fa_tail(gpu, weights, buf, layer_idx, 0, seq_len, "q", false); }
        if c.v.is_some() { dump_fa_tail(gpu, weights, buf, layer_idx, 0, seq_len, "a", false); }
    }

    // 9. Apply gate: sigmoid(gate) * attn_out
    let total_fa = seq_len * n_heads * head_dim;
    let rc = unsafe {
        elementwise::laiath_esimd_sigmoid(
            buf.fa_gate.as_ptr(), buf.fa_gate.as_mut_ptr(),
            total_fa as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA gate sigmoid failed")); }

    let rc = unsafe {
        elementwise::laiath_esimd_mul(
            buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), buf.fa_out.as_mut_ptr(),
            total_fa as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA gate mul failed")); }

    // ADR-007 Phase 4 bring-up (T2), stage 5: dump the post-gate,
    // pre-o_proj tensor. This is the site the ADR calls out as the one
    // that isolates whether the gate activation itself (sigmoid vs the
    // model's declared "swish") is correct, since comparing only the
    // post-o_proj tensor can't distinguish a gate-activation bug from an
    // o_proj bug.
    if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_FA_GATE") {
        std::fs::create_dir_all(&dir).ok();
        gpu.sync();
        let mut h = vec![0.0f32; total_fa];
        buf.fa_out.copy_to_host(&mut h).ok();
        crate::model::utils::save_npy(
            &std::path::Path::new(&dir).join(format!("layer_{layer_idx:02}_fa_post_gate.npy")),
            &h,
            &[seq_len, n_heads, head_dim],
        );
    }

    // 10. Output projection: [seq, 16*256=4096] -> [seq, hidden] (batched)
    let o_dim = n_heads * head_dim; // 4096
    // C-ROT: attn_output input R6144 (copy-then-rotate; `fa_out` stays unrotated).
    let o_in_ptr = match weights.hadamard.as_ref() {
        Some(h) => {
            let src = buf.fa_out.as_ptr();
            super::dense_mlp::rotate_into_scratch(h, buf, src, seq_len, o_dim, None, gpu)?
        }
        None => buf.fa_out.as_ptr(),
    };
    Ok(o_in_ptr)
}

/// MiniCPM5 attention front half (32 Q / 2 KV / head_dim 128): separate
/// `attn_q` and `attn_gate` projections (no interleaved Q+gate split), no
/// QK-norm, NEOX rope over `dim_count` (= head_dim) dims. Fills buf.fa_q
/// (post-rope), buf.fa_k (post-rope), buf.fa_v, and buf.fa_gate (raw gate
/// projection, `[seq, n_heads * head_dim]`; the caller's gate tail applies
/// `sigmoid` then multiplies into `fa_out`).
///
/// `attn_gate` uses its SOA shadow (`attn_gate_soa` / `attn_gate_kq_soa`) via
/// the same SOA k-quant dispatch as Q/K/V (AOS bytes may be dropped).
///
/// `resync_f32`: the decode / chunked-prefill callers keep only the bf16
/// post-norm shadow current (`fa_can_bf16in`), while the gate GEMV reads f32,
/// so the f32 scratch is rebuilt from the shadow first (no-op without a
/// shadow).
#[cfg(feature = "sycl")]
fn fa_qkv_rope_minicpm5(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    resync_f32: bool,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let hidden_size = weights.hidden_size;
    let n_heads = weights.n_heads;
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;

    // WP-DK1 K1: decode's fused add+norm already wrote the widened f32 into
    // `scratch` (flag set only by decode.rs, consumed here); else resync.
    if resync_f32 && !std::mem::take(&mut buf.dk1_scratch_f32_fresh) {
        bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, seq_len * hidden_size);
    }
    let normed_ptr = buf.scratch.as_ptr();
    let scratch_bf16_in = buf.scratch_bf16.as_ref().map(|b| b.as_ptr() as *const u16);

    // WP-DK2 QGKV (m=1 only): the Q / gate / K (/ V) matvecs as one launch;
    // 0 = not taken (HEAD calls below), 3 = Q,gate,K done, 4 = all four done.
    // The ROPEKV context is taken here so it can never leak to another caller.
    let dk2 = crate::model::forward::qwen::decode::dk2_off();
    let dk2_ctx = DK2_ROPEKV_CTX.with(|c| c.take());
    let qgkv_n = if seq_len == 1 && !dk2.qgkv && hidden_size == 2048 {
        dk2_qgkv(fa, buf, q_dim, kv_dim, hidden_size, normed_ptr)
    } else {
        0
    };

    // S1P WP-PERF1: DSpark verify (m 2..=4) takes one m-grid launch per projection on the f32
    // normed input (bit-identical to the per-token rows); a miss runs today's call unchanged.
    let verify_mgrid = crate::model::expert_prefetch::mc5_in_verify() && (2..=4).contains(&seq_len);
    let mg = |site: crate::model::utils::MgridSite, dtype: u32,
              kq: &Option<crate::model::weights::KQuantSoa>, out: *mut f32, nrows: usize| -> bool {
        verify_mgrid && unsafe {
            crate::model::utils::quant_matvec_mgrid_f32(
                site, dtype, kq, normed_ptr, out, nrows as i32, hidden_size as i32, seq_len as i32)
        }
    };

    if qgkv_n == 0 {
    if !mg(crate::model::utils::MgridSite::AttnQ, fa.attn_q_dtype, &fa.attn_q_kq_soa,
           buf.fa_q.as_mut_ptr(), q_dim) {
    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, &fa.attn_q_kq_soa,
            scratch_bf16_in, normed_ptr, buf.fa_q.as_mut_ptr(),
            seq_len as i32, q_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("MiniCPM5 FA Q projection failed rc={rc}")); }
    }

    let gate_w = fa.attn_gate.as_ref()
        .ok_or_else(|| anyhow::anyhow!("MiniCPM5 FA layer has no attn_gate"))?;
    // SOA batched path (raw view is empty once a shadow exists; never read it).
    if !mg(crate::model::utils::MgridSite::AttnGate, fa.attn_gate_dtype, &fa.attn_gate_kq_soa,
           buf.fa_gate.as_mut_ptr(), q_dim) {
    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_gate_dtype, gate_w.as_ptr(), &fa.attn_gate_soa, &fa.attn_gate_kq_soa,
            scratch_bf16_in, normed_ptr, buf.fa_gate.as_mut_ptr(),
            seq_len as i32, q_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("MiniCPM5 FA gate projection failed rc={rc}")); }
    }

    if !mg(crate::model::utils::MgridSite::AttnK, fa.attn_k_dtype, &fa.attn_k_kq_soa,
           buf.fa_k.as_mut_ptr(), kv_dim) {
    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa, &fa.attn_k_kq_soa,
            scratch_bf16_in, normed_ptr, buf.fa_k.as_mut_ptr(),
            seq_len as i32, kv_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("MiniCPM5 FA K projection failed rc={rc}")); }
    }
    }

    if qgkv_n != 4 {
    if !mg(crate::model::utils::MgridSite::AttnV, fa.attn_v_dtype, &fa.attn_v_kq_soa,
           buf.fa_v.as_mut_ptr(), kv_dim) {
    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa, &fa.attn_v_kq_soa,
            scratch_bf16_in, normed_ptr, buf.fa_v.as_mut_ptr(),
            seq_len as i32, kv_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("MiniCPM5 FA V projection failed rc={rc}")); }
    }
    }

    // No QK-norm: rope straight on the projections.
    let rope_fa = weights.config.rope.fa;
    let n_rot = rope_fa.dim_count as i32;
    let theta_base = rope_fa.theta_base;
    // WP-DK2 ROPEKV (m=1, decode ctx present): rope + paged K/V write in one
    // launch (decode.rs then skips its own write); else HEAD rope below.
    if let Some(ctx) = dk2_ctx {
        if seq_len == 1 && n_rot == head_dim as i32 {
            let rc = unsafe {
                elementwise::laiath_rope_neox_mrope_qk_kvw(
                    buf.fa_q.as_mut_ptr(), buf.fa_k.as_mut_ptr(), buf.fa_v.as_ptr(),
                    buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                    n_heads as i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
                    ctx.k, ctx.v, ctx.bt, ctx.pos, ctx.nblk, ctx.page_size, kv_dim as i32,
                )
            };
            if rc == 0 {
                DK2_ROPEKV_DONE.with(|c| c.set(true));
                DK2_ROPEKV_USED.store(true, std::sync::atomic::Ordering::Relaxed);
                return Ok(());
            }
        }
    }
    // Q and K rope in one launch (bit-identical to rope(Q) then rope(K)).
    let rc = unsafe {
        elementwise::laiath_rope_neox_mrope_qk(
            buf.fa_q.as_mut_ptr(), buf.fa_k.as_mut_ptr(),
            buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
            seq_len as i32, n_heads as i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("MiniCPM5 FA Q/K RoPE failed rc={rc}")); }
    Ok(())
}

// ---------------------------------------------------------------------------
// FA helpers: compute Q/K/V only, and gate+output projection separately.
// Used by decode_step to interleave KV cache append with attention.
// ---------------------------------------------------------------------------

/// Compute Q, K, V (and gate) for `seq_len` tokens.
/// Populates buf.fa_q (Q after norm+RoPE), buf.fa_k (K after norm+RoPE),
/// buf.fa_v (V), buf.fa_gate (split gate).
/// Does NOT run attention.
/// Requires buf.scratch = normed hidden state (from attn_norm).
/// Requires buf.positions = position IDs for this token range.
#[cfg(feature = "sycl")]
pub(crate) fn fa_forward_kv_only_qwen(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    // Suppress unused-variable warning on default path where gpu is unused.
    let _ = gpu;

    let normed_ptr = buf.scratch.as_ptr();
    // CRITICAL: use the caller-supplied `seq_len` (the true token count for
    // this chunk/step), NOT `buf.fa_q.len() / (n_heads*head_dim)`. On the
    // chunked-prefill path the persistent `chunked_scratch` is allocated ONCE
    // for the LARGE first chunk (e.g. 512) and REUSED for the small final chunk
    // (e.g. 64) — so `fa_q.len()` reports 512 even when only 64 tokens are
    // live. Inferring 512 there (a) processes 448 rows of stale `buf.scratch`
    // and (b) trips the `seq_len_buf > 64` bf16 Q-side gate below, writing BF16
    // Q while the SDP / gate-apply (which correctly use new_len=64, so their
    // own `> 64` gates are false) read it as f32 → garbage on the small chunk
    // (the rows-32..63 FA divergence). All three FA gates must read the SAME
    // length; this parameter is that single source.
    let seq_len_buf = seq_len;
    // DropKV oracle dump: record the arm's own dtype flags (reset per call).
    FA_Q_BF16.with(|c| c.set(false));
    FA_OUT_BF16.with(|c| c.set(false));

    // MiniCPM5: separate attn_gate, no QK-norm, NEOX rope over all head_dim.
    // f32 Q / gate / K / V (FA_Q_BF16 stays false). The bf16 shadow is the
    // truth on the decode path, so the helper resyncs f32 scratch from it.
    if fa.attn_gate.is_some() {
        return fa_qkv_rope_minicpm5(fa, weights, buf, seq_len, gpu, true);
    }

    // C-ROT: q/k/v share one rotated copy of the attn-norm output (R5120). A dtype-143
    // weight has no bf16-input arm (`use_bf16in` false), so every site below reads this f32.
    let normed_ptr = match weights.hadamard.as_ref() {
        Some(h) => super::dense_mlp::rotate_into_scratch(h, buf, normed_ptr, seq_len, weights.hidden_size, None, gpu)?,
        None => normed_ptr,
    };
    let hidden_size = weights.hidden_size;
    let n_heads = weights.n_heads;
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let qg_dim = n_heads * head_dim * 2;
    let k_dim = n_kv * head_dim;
    let v_dim = n_kv * head_dim;

    // --- Projection path ---
    // Multi-token (chunked prefill): batched DPAS GEMM for all projections
    // to match fa_forward's precision. Single-token (decode): per-token
    // scalar path (bf16in when available, fused K/V when eligible).
    let use_bf16in = buf.scratch_bf16.is_some()
        && has_bf16_matvec_input(fa.attn_q_dtype, &fa.attn_q_soa, &fa.attn_q_kq_soa)
        && has_bf16_matvec_input(fa.attn_k_dtype, &fa.attn_k_soa, &fa.attn_k_kq_soa)
        && has_bf16_matvec_input(fa.attn_v_dtype, &fa.attn_v_soa, &fa.attn_v_kq_soa);

    {
        // R97l: when scratch_bf16 is populated (post-attn-norm bf16 shadow,
        // synced by the caller — prefill_from_pos:4051 / prefill_with_cache:3251),
        // prefer the bf16-in oneDNN path. This is what fa_forward (full prefill)
        // already does. Saves one f32→bf16 internal staging per oneDNN call.
        // Trace evidence: f32_to_bf16_copy launched 163883× in chunked vs 393×
        // in non-chunked at 16K — most of those came from these 3 projections
        // (Q+gate, K, V) running f32-in instead of bf16-in.
        let scratch_bf16_kv = buf.scratch_bf16.as_ref().map(|b| b.as_ptr() as *const u16);

        // === STAGE 2: FA prefill bf16 Q-side (gated LAIATH_GDN_PREFILL_BF16) ===
        // Produces bf16 fa_q (consumed by the rerouted contiguous bf16io SDP in
        // forward.rs) and bf16 fa_gate (consumed by the bf16 gate-apply). K/V
        // stay f32 (paged KV-write reads f32; fa_k/fa_v are tiny owning allocs,
        // no GDN-donor pin). Gated on the bf16io SDP eligibility (head_dim==256,
        // n_rot==64 fast path, K-quant Q). Only at seq>64 (chunk prefill); the
        // m<=64 final/partial chunk takes the f32 path below. CRITICAL: this
        // `> 64` boundary MUST match the `fa_bf16 = ... && new_len > 64` gates
        // in fa_prefill_sdp_hd256_paged and fa_apply_gate_and_out_qwen — the
        // whole bf16 FA prefill machinery (bf16 Q-side here + bf16 SDP +
        // bf16 gate-apply/o_proj) is one consistent unit. At new_len==64 the
        // bf16 gate-apply/o_proj path corrupts the back half of the chunk
        // (rows 32..63), so new_len<=64 runs the proven-correct full-f32 path.
        let fa_bf16_prefill = std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0")
            && seq_len_buf > 64
            && head_dim == 256
            && (weights.config.rope.fa.dim_count as i32) == 64
            && buf.scratch_bf16.is_some()
            && has_kquant_bf16io(fa.attn_q_dtype, &fa.attn_q_kq_soa);
        if fa_bf16_prefill {
            // Q+gate bf16-out → fa_q_gate (reinterpreted bf16). m>64 dense GEMM.
            let rc = unsafe {
                super::super::utils::quant_matvec_batched_soa_kq_bf16out(
                    fa.attn_q_dtype, &fa.attn_q_kq_soa,
                    scratch_bf16_kv.unwrap(), buf.fa_q_gate.as_mut_ptr() as *mut u16,
                    seq_len_buf as i32, qg_dim as i32, hidden_size as i32)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA bf16 Q+gate projection rc={rc}")); }
            // Split bf16 Q+gate → bf16 fa_q / fa_gate (0-ULP movement).
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_interleaved_split_bf16(
                    buf.fa_q_gate.as_ptr() as *const u16,
                    buf.fa_q.as_mut_ptr() as *mut u16,
                    buf.fa_gate.as_mut_ptr() as *mut u16,
                    (seq_len_buf * n_heads) as i32, head_dim as i32)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA bf16 interleaved_split rc={rc}")); }
            // K + V projections → f32 (paged KV-write reads f32). bf16-in oneDNN.
            let rc = unsafe {
                super::super::utils::quant_matvec_batched_soa_kq_bf16in(
                    fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa, &fa.attn_k_kq_soa,
                    scratch_bf16_kv, normed_ptr, buf.fa_k.as_mut_ptr(),
                    seq_len_buf as i32, k_dim as i32, hidden_size as i32, gpu)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA bf16-path K projection failed")); }
            let rc = unsafe {
                super::super::utils::quant_matvec_batched_soa_kq_bf16in(
                    fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa, &fa.attn_v_kq_soa,
                    scratch_bf16_kv, normed_ptr, buf.fa_v.as_mut_ptr(),
                    seq_len_buf as i32, v_dim as i32, hidden_size as i32, gpu)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA bf16-path V projection failed")); }
            // RMSNorm+RoPE: Q bf16 (→ bf16 SDP), K f32 (→ f32 KV-write).
            //
            // M-RoPE (Phase 5e, image-support epic): see the
            // `laiath_rope_neox_mrope` call site near the top of this file
            // for the full note.
            let rope_fa = weights.config.rope.fa;
            let n_rot = rope_fa.dim_count as i32;
            let theta_base = rope_fa.theta_base;
            let rc = unsafe {
                elementwise::laiath_rms_norm_rope_neox_per_head_mrope_bf16(
                    buf.fa_q.as_ptr() as *const u16, fa.attn_q_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                    buf.fa_q.as_mut_ptr() as *mut u16,
                    seq_len_buf as i32, n_heads as i32, head_dim as i32, n_rot, theta_base, 1e-6)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA bf16 Q rms+rope rc={rc}")); }
            let rc = unsafe {
                elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
                    buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                    buf.fa_k.as_mut_ptr(),
                    seq_len_buf as i32, n_kv as i32, head_dim as i32, n_rot, theta_base, 1e-6)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA bf16-path K rms+rope failed")); }
            FA_Q_BF16.with(|c| c.set(true));
            return Ok(());
        }

        // 1. Q+gate projection
        if seq_len_buf > 1 {
            let rc = unsafe {
                fa_proj_batched(weights,
                    fa.attn_q_dtype, fa.attn_q.as_ptr(),
                    &fa.attn_q_soa, &fa.attn_q_kq_soa,
                    scratch_bf16_kv,
                    normed_ptr, buf.fa_q_gate.as_mut_ptr(),
                    seq_len_buf as i32, qg_dim as i32, hidden_size as i32, gpu)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA KV-only Q+gate projection failed")); }
        } else {
            let output_ptr = buf.fa_q_gate.as_mut_ptr();
            let rc = if use_bf16in {
                let bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
                unsafe {
                    quant_matvec_bf16in(fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa,
                        &fa.attn_q_kq_soa,
                        bf16_ptr, output_ptr, qg_dim as i32, hidden_size as i32)
                }
            } else {
                unsafe {
                    decode_matvec_f32(fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, &fa.attn_q_kq_soa,
                        normed_ptr, output_ptr, qg_dim as i32, hidden_size as i32, gpu)
                }
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA KV-only Q+gate projection failed")); }
        }

        // 2. Split Q and gate on GPU (interleaved -> separate)
        let rc = unsafe {
            elementwise::laiath_interleaved_split(
                buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(),
                (seq_len_buf * n_heads) as i32, head_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FA Q/gate interleaved split failed")); }

        // 3+4. K + V projections. R97l: also bf16-in.
        if seq_len_buf > 1 {
            // Batched K projection
            let rc = unsafe {
                fa_proj_batched(weights,
                    fa.attn_k_dtype, fa.attn_k.as_ptr(),
                    &fa.attn_k_soa, &fa.attn_k_kq_soa,
                    scratch_bf16_kv,
                    normed_ptr, buf.fa_k.as_mut_ptr(),
                    seq_len_buf as i32, k_dim as i32, hidden_size as i32, gpu)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA KV-only K projection failed")); }

            // Batched V projection
            let rc = unsafe {
                fa_proj_batched(weights,
                    fa.attn_v_dtype, fa.attn_v.as_ptr(),
                    &fa.attn_v_soa, &fa.attn_v_kq_soa,
                    scratch_bf16_kv,
                    normed_ptr, buf.fa_v.as_mut_ptr(),
                    seq_len_buf as i32, v_dim as i32, hidden_size as i32, gpu)
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA KV-only V projection failed")); }
        } else {
            // Single-token decode: fused K/V when eligible. Default ON; set
            // LAIATH_FA_KV_FUSED=0 to force the unfused 2-launch fallback
            // below (A/B diagnosis only — see attn_k/v fusion audit task #11).
            // FIX11 (DA-24): the pair predicate is shared with the
            // RowInvariantMultiM m-row arm of `fa_forward_kv_only_batched`.
            use super::super::utils::{fa_kv_decode_pair, kq_kind, KvPair};
            let kv_fused_enabled = std::env::var("LAIATH_FA_KV_FUSED").ok().as_deref() != Some("0");
            let kv_pair = fa_kv_decode_pair(
                kv_fused_enabled, use_bf16in, fa.attn_k_dtype, fa.attn_v_dtype,
                fa.attn_k_soa.is_some(), fa.attn_v_soa.is_some(),
                kq_kind(&fa.attn_k_kq_soa), kq_kind(&fa.attn_v_kq_soa), k_dim, v_dim);
            let kv_fuse_q8_q8_ok = kv_pair == Some(KvPair::Q8_0Q8_0);
            let kv_fuse_q4k_q4k_ok = kv_pair == Some(KvPair::Q4KQ4K);
            let kv_fuse_q4k_q6k_ok = kv_pair == Some(KvPair::Q4KQ6K);

            fa_kv_fuse_log_gate_once("q8_0_q8_0", kv_fuse_q8_q8_ok);
            fa_kv_fuse_log_gate_once("q4_k_q4_k", kv_fuse_q4k_q4k_ok);
            fa_kv_fuse_log_gate_once("q4_k_q6_k", kv_fuse_q4k_q6k_ok);

            if kv_fuse_q8_q8_ok {
                let (k_scales_v, k_values_v) = fa.attn_k_soa.as_ref().unwrap();
                let (v_scales_v, v_values_v) = fa.attn_v_soa.as_ref().unwrap();
                let bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
                        k_scales_v.as_ptr(), k_values_v.as_ptr(),
                        v_scales_v.as_ptr(), v_values_v.as_ptr(),
                        bf16_ptr, buf.fa_k.as_mut_ptr(), buf.fa_v.as_mut_ptr(),
                        k_dim as i32, hidden_size as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("FA KV fused projection failed rc={rc}")); }
            } else if kv_fuse_q4k_q4k_ok {
                let (Some(KQuantSoa::Q4K { d: k_d, dmin: k_dmin, scales: k_scales, qs: k_qs }),
                     Some(KQuantSoa::Q4K { d: v_d, dmin: v_dmin, scales: v_scales, qs: v_qs }))
                    = (&fa.attn_k_kq_soa, &fa.attn_v_kq_soa) else { unreachable!() };
                let bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
                        k_d.as_ptr(), k_dmin.as_ptr(), k_scales.as_ptr(), k_qs.as_ptr(),
                        v_d.as_ptr(), v_dmin.as_ptr(), v_scales.as_ptr(), v_qs.as_ptr(),
                        bf16_ptr, buf.fa_k.as_mut_ptr(), buf.fa_v.as_mut_ptr(),
                        k_dim as i32, hidden_size as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("FA KV fused Q4_K/Q4_K projection failed rc={rc}")); }
            } else if kv_fuse_q4k_q6k_ok {
                let (Some(KQuantSoa::Q4K { d: k_d, dmin: k_dmin, scales: k_scales, qs: k_qs }),
                     Some(KQuantSoa::Q6K { ql: v_ql, qh: v_qh, scales: v_scales, d: v_d }))
                    = (&fa.attn_k_kq_soa, &fa.attn_v_kq_soa) else { unreachable!() };
                let bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
                        k_d.as_ptr(), k_dmin.as_ptr(), k_scales.as_ptr(), k_qs.as_ptr(),
                        v_ql.as_ptr(), v_qh.as_ptr(), v_scales.as_ptr(), v_d.as_ptr(),
                        bf16_ptr, buf.fa_k.as_mut_ptr(), buf.fa_v.as_mut_ptr(),
                        k_dim as i32, hidden_size as i32)
                };
                if rc != 0 { return Err(anyhow::anyhow!("FA KV fused Q4_K/Q6_K projection failed rc={rc}")); }
            } else {
                // Fallback: separate K then V.
                let output_ptr = buf.fa_k.as_mut_ptr();
                let rc = if use_bf16in {
                    let bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
                    unsafe {
                        quant_matvec_bf16in(fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa,
                            &fa.attn_k_kq_soa,
                            bf16_ptr, output_ptr, k_dim as i32, hidden_size as i32)
                    }
                } else {
                    unsafe {
                        decode_matvec_f32(fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa, &fa.attn_k_kq_soa,
                            normed_ptr, output_ptr, k_dim as i32, hidden_size as i32, gpu)
                    }
                };
                if rc != 0 { return Err(anyhow::anyhow!("FA KV-only K projection failed")); }

                let output_ptr = buf.fa_v.as_mut_ptr();
                let rc = if use_bf16in {
                    let bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
                    unsafe {
                        quant_matvec_bf16in(fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa,
                            &fa.attn_v_kq_soa,
                            bf16_ptr, output_ptr, v_dim as i32, hidden_size as i32)
                    }
                } else {
                    unsafe {
                        decode_matvec_f32(fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa, &fa.attn_v_kq_soa,
                            normed_ptr, output_ptr, v_dim as i32, hidden_size as i32, gpu)
                    }
                };
                if rc != 0 { return Err(anyhow::anyhow!("FA KV-only V projection failed")); }
            }
        }
    }

    // --- Default path: Q8_0 K/V projections, quant_matvec for Q+gate ---
    //
    // Task 3 ESIMD fuse: rms_norm + rope_neox per-head → ONE kernel (4→2
    // launches on FA decode). ULT: 1.69× kernel speedup on production shape
    // (n_tokens=1, head_dim=256, n_rot=64).

    // fa_forward_kv_only runs only on FullAttention layers; read the FA arm.
    let rope_fa = weights.config.rope.fa;
    let n_rot = rope_fa.dim_count as i32;
    let theta_base = rope_fa.theta_base;

    // 5+7. Fused RMSNorm+RoPE for Q.
    //
    // M-RoPE (Phase 5e, image-support epic): see the
    // `laiath_rope_neox_mrope` call site near the top of this file for the
    // full note.
    let rc = unsafe {
        elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
            buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
            buf.fa_q.as_mut_ptr(),
            seq_len_buf as i32, n_heads as i32, head_dim as i32, n_rot, theta_base, 1e-6,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA KV-only Q rms+rope fused failed")); }

    // 6+8. Fused RMSNorm+RoPE for K.
    let rc = unsafe {
        elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
            buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
            buf.fa_k.as_mut_ptr(),
            seq_len_buf as i32, n_kv as i32, head_dim as i32, n_rot, theta_base, 1e-6,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA KV-only K rms+rope fused failed")); }

    Ok(())
}

/// Apply gate and output projection after attention.
/// Input:  buf.fa_out (attention output [seq_len, n_heads, head_dim])
///         buf.fa_gate (from fa_forward_kv_only)
/// Output: buf.attn_out [seq_len, hidden] (f32) AND/OR buf.attn_out_bf16 (bf16)
///
/// Returns `Ok(tier_a_bf16io)` where `tier_a_bf16io == true` means the Tier A
/// K-quant bf16io fast path fired: `attn_out_bf16` is authoritative and f32
/// `attn_out` was NOT updated. Callers that only consume `attn_out_bf16`
/// (bf16 steady-state path) can skip the post-call `sync_to_bf16` and avoid
/// the redundant bf16→f32→bf16 round-trip. Callers that still need f32
/// `attn_out` must sync it themselves via `bf16_act::sync_from_bf16`.
///
/// `propagate_to_f32`: when `true`, the Tier A K-quant bf16io path will
/// propagate `attn_out_bf16 -> attn_out` (f32) at the end via
/// `bf16_act::sync_from_bf16` so f32 consumers downstream (residual fallback,
/// LM head, prefill add) see the bf16-rounded result. When `false`, the
/// caller asserts that no f32 consumer of `attn_out` will run before the next
/// writer of `attn_out` (e.g. AR steady-state where `bf16_hidden_valid` is
/// set and `hidden_bf16` / `scratch2_bf16` are present, so the post-attn-norm
/// uses `laiath_fused_add_rms_norm_bf16` reading `attn_out_bf16`). In debug
/// builds the f32 buffer is poisoned with NaN so any leaked consumer fails
/// loudly. Saves one `bf16_to_f32_copy` kernel launch per FA layer per AR
/// step (~10 launches/round on Qwen3.6).
#[cfg(feature = "sycl")]
pub(crate) fn fa_apply_gate_and_out_qwen(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    _gpu: &GpuDevice,
    propagate_to_f32: bool,
) -> Result<bool, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let n_heads = weights.n_heads;
    let head_dim = weights.head_dim;
    let hidden_size = weights.hidden_size;
    let o_dim = n_heads * head_dim;
    let total = seq_len * o_dim;

    // === STAGE 2: FA prefill bf16 gate-apply + output-proj (gated) ===
    // When gated AND seq_len>64 (chunk prefill), fa_gate + fa_out hold bf16
    // (from fa_forward_kv_only's bf16 split + the rerouted bf16 SDP output).
    // Fuse sigmoid(fa_gate)*fa_out → fa_out in ONE bf16 launch (in-place), then
    // the bf16-OUT batched output projection writes attn_out_bf16 DIRECTLY
    // (mirrors the GDN o_proj at line ~364). Returns Ok(true): attn_out_bf16 is
    // authoritative — every GEMM output (incl. FA + GDN o_proj) is now bf16, so
    // the residual carrier reads attn_out_bf16 and the f32 attn_out is fully
    // dead under the carrier gate. m>64 (this branch) always has a bf16-out
    // K-quant/Q8_0 dispatch; uncovered dtype returns -1 → f32 fallback below
    // writes f32 attn_out + sync_to_bf16 (consistency).
    let fa_bf16 = std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0");
    // FA o_proj bf16-OUT. Default OFF within the bf16 prefill gate: the
    // bf16-OUT FA o_proj rounds attn_out to bf16 before it enters the
    // prefill residual/hidden that the MTP draft consumes (`all_hidden`).
    // The MTP draft head is pure Q4_0 → its o_proj is ALWAYS f32-out
    // (quant_matvec_batched_soa_kq_bf16out returns -1 for Q4_0), and the
    // decode/verify FA o_proj (m<=15) takes the Tier-A/f32 path, not this
    // m>64 bf16-out path. So main-prefill bf16-out diverges from the MTP +
    // verify f32-out o_proj, dropping perf-sweep 32K accept ~7-20pp
    // (measured: f32-out thr/unthr 0.97/0.97 vs bf16-out 0.78/0.91). This is
    // a representation-consistency mismatch that is FUNDAMENTAL to the pure
    // Q4_0 MTP head, not an implementation bug — the gate-apply + o_proj
    // kernels read correct bf16 data (verified via raw-u16 dumps). f32-out
    // costs NO extra activation memory at this config: the f32 `attn_out`
    // buffer is allocated regardless unless the bf16 residual carrier
    // (LAIATH_GDN_PREFILL_BF16_RESIDUAL=1, also default-OFF) is active.
    // Opt IN with LAIATH_FA_OPROJ_BF16OUT=1 (e.g. when the full bf16 residual
    // carrier is on and the memory win is needed) for A/B diagnosis.
    let fa_oproj_bf16out = std::env::var("LAIATH_FA_OPROJ_BF16OUT").ok().as_deref() == Some("1");

    // FA bf16 gate-apply + o_proj. CRITICAL: this branch must engage whenever the
    // FA bf16 Q-side ran (fa_forward_kv_only's `fa_bf16_prefill`, gated on the SAME
    // LAIATH_GDN_PREFILL_BF16 + seq>64 + head_dim==256 condition) — because in that
    // case fa_gate/fa_out hold BF16 data, and the f32 gate-apply below would read
    // them as f32 → garbage. The o_proj OUTPUT dtype is a SEPARATE choice:
    //   - bf16-OUT (LAIATH_FA_OPROJ_BF16OUT=1): writes attn_out_bf16 (memory win,
    //     but inconsistent with the f32-out MTP/decode o_proj → accept drop; opt-in).
    //   - bf16-in → f32-OUT (default): writes f32 attn_out, accept-safe (matches the
    //     Q4_0 MTP + decode f32-out o_proj). The FA bf16 Q-side / donor-shrink still
    //     applies, so this is compatible with FADONOR (the donors stay bf16-width;
    //     only the o_proj's OUTPUT is f32, and attn_out f32 stays live — sized full
    //     in alloc_soa via attn_out_dead_f32=false when bf16out is off).
    // `!row_invariant_multi_m()`: a RowInvariantMultiM verify (S3 KD fused
    // N x M verify, m_total up to 128) reaches here with f32 fa_gate/fa_out
    // from `fa_forward_kv_only_batched`, never the bf16 prefill Q-side, so this
    // bf16-reading branch must not engage for it at seq_len > 64.
    if fa_bf16 && seq_len > 64 && head_dim == 256 && buf.attn_out_bf16.is_some()
        && weights.hadamard.is_none()
        && !super::super::utils::row_invariant_multi_m()
    {
        let rc = unsafe {
            elementwise::laiath_fa_gate_apply_bf16(
                buf.fa_gate.as_ptr() as *const u16,
                buf.fa_out.as_ptr() as *const u16,
                buf.fa_out.as_mut_ptr() as *mut u16,
                total as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FA bf16 gate-apply rc={rc}")); }

        if fa_oproj_bf16out {
            // bf16-OUT o_proj (opt-in): attn_out_bf16 authoritative.
            let attn_out_bf16_ptr = buf.attn_out_bf16.as_ref().unwrap().as_mut_ptr();
            let rc = unsafe {
                super::super::utils::quant_matvec_batched_soa_kq_bf16out(
                    fa.attn_output_dtype, &fa.attn_output_kq_soa,
                    buf.fa_out.as_ptr() as *const u16, attn_out_bf16_ptr,
                    seq_len as i32, hidden_size as i32, o_dim as i32,
                )
            };
            if rc == 0 {
                if propagate_to_f32 {
                    bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, seq_len * hidden_size);
                }
                return Ok(true);
            }
            // rc=-1 falls through to the f32-out path below.
        }
        // bf16-in → f32-OUT o_proj (DEFAULT, accept-safe): reads bf16 fa_out,
        // writes f32 attn_out, then sync_to_bf16 keeps the bf16 shadow in lockstep
        // (so the residual carrier / bf16 consumers still work). This is the
        // accept-safe path that ALSO supports the FA bf16 Q-side + FADONOR.
        let rc = unsafe {
            super::super::utils::quant_matvec_batched_soa_kq_bf16in(
                fa.attn_output_dtype, fa.attn_output.as_ptr(),
                &fa.attn_output_soa, &fa.attn_output_kq_soa,
                Some(buf.fa_out.as_ptr() as *const u16),
                buf.fa_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, o_dim as i32, _gpu,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FA bf16 output projection rc={rc}")); }
        bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, seq_len * hidden_size);
        return Ok(true);
    }

    // WP-DK1 K2: m=1 decode, Tier A bf16io eligible and no f32 `fa_out` reader:
    // sigmoid_mul writes bf16 straight into gate_bf16 (replaces sigmoid_mul +
    // f32_to_bf16_copy). The Tier A per-token loop below skips its own convert.
    // WP-DK2 GATE2: the m=1 SDP `_gated` entry already wrote
    // sigmoid(gate) * out into `fa_out`; the sigmoid_mul below is skipped.
    let gate2_done = DK2_GATE_DONE.with(|c| c.take()) && fa.attn_gate.is_some() && seq_len == 1;
    let k2_fused = fa.attn_gate.is_some()
        && seq_len == 1
        && !gate2_done
        && buf.dk1_k2
        && has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa)
        && buf.attn_out_bf16.is_some()
        && buf.gate_bf16.as_ref().map_or(false, |b| b.len() >= o_dim);
    if k2_fused {
        DK1_K2_FUSED.store(true, std::sync::atomic::Ordering::Relaxed);
        let rc = unsafe {
            elementwise::laiath_esimd_sigmoid_mul_bf16out(
                buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(),
                buf.gate_bf16.as_ref().unwrap().as_mut_ptr(), total as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FA gate sigmoid-mul bf16out failed rc={rc}")); }
    } else if gate2_done {
        DK2_GATE2_USED.store(true, std::sync::atomic::Ordering::Relaxed);
    } else if fa.attn_gate.is_some() {
        // MiniCPM5 (separate attn_gate): sigmoid(gate) * attn_out in one launch.
        // fa_gate keeps the raw projection; nothing below reads it.
        let rc = unsafe {
            elementwise::laiath_esimd_sigmoid_mul(
                buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), buf.fa_out.as_mut_ptr(), total as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FA gate sigmoid-mul failed rc={rc}")); }
    } else {
    // sigmoid(gate)
    let rc = unsafe {
        elementwise::laiath_esimd_sigmoid(
            buf.fa_gate.as_ptr(), buf.fa_gate.as_mut_ptr(), total as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA gate sigmoid failed")); }

    // gate * attn_out
    let rc = unsafe {
        elementwise::laiath_esimd_mul(
            buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), buf.fa_out.as_mut_ptr(), total as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("FA gate mul failed")); }
    }

    // C-ROT: dtype-143 attn_output input R6144. `fa_out` is f32 here (the bf16 Q-side never
    // runs for 143); copy-then-rotate, then the f32 batched entry (K1 loop / K2). The
    // bf16 / Tier A paths below have no 143 arm.
    if let Some(h) = weights.hadamard.as_ref() {
        let src = buf.fa_out.as_ptr();
        let rot = super::dense_mlp::rotate_into_scratch(h, buf, src, seq_len, o_dim, None, _gpu)?;
        let rc = unsafe {
            super::super::utils::quant_matvec_batched_soa_kq(
                fa.attn_output_dtype, fa.attn_output.as_ptr(),
                &fa.attn_output_soa, &fa.attn_output_kq_soa,
                rot, buf.attn_out.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, o_dim as i32, _gpu,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FA output projection (rotated) failed rc={rc}")); }
        return Ok(false);
    }

    // R97j Tier 0 — large-seq batched oneDNN matmul path (chunked prefill).
    // Gate raised 15->32 (Bug #A/#B follow-up): Tier A (bf16io, below) and the
    // bf16-in fast path now handle seq_len up to 32 via a DPAS-first multi-M
    // kernel (quant_matvec_bf16io_kq_m / quant_matvec_bf16in_kq_m). Tier 0's
    // own `quant_matvec_batched_soa_kq` has NO fast path for Q8_0/K-quants at
    // m<=64 (see utils.rs: the m>64 oneDNN arm doesn't apply, so it falls to a
    // raw `for t in 0..m` per-token loop) — at verify's m_total (2..=32) this
    // silently regressed to the exact per-token pattern Bug #A/#B eliminate
    // elsewhere, since `seq_len > 15` let verify's m=18..32 batches reach this
    // block BEFORE Tier A ever got a chance. Confirmed via trace: at
    // m_total=18 (b=6 sessions), 180 per-token
    // `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd` calls/round
    // (18 tokens x 10 FA layers) were firing here, and the new Tier A DPAS
    // bf16io kernel (Bug #B) never got exercised. At chunk_size=512 (chunked
    // prefill) seq_len=512 still correctly falls through to this block's
    // oneDNN matmul. Mirror the dispatch in fa_forward:266-272
    // (quant_matvec_batched_soa_kq).
    //
    // Returns Ok(false) — buf.attn_out (f32) is authoritative; caller does
    // its own sync_to_bf16 if it needs the bf16 shadow.
    // Cap 32, or ROW_INVARIANT_MAX_M inside a RowInvariantMultiM verify scope
    // (S3 KD): there Tier A below serves the whole m_total in one launch.
    // FIX16-K: the RI cap is i32::MAX (was 128), so inside RI this oneDNN
    // branch is never taken (and its m > 64 arm is RI-gated off in utils.rs).
    let mm_cap = super::super::utils::multi_m_dispatch_cap();
    // C-GRAIN-ALL (qwen4exp): at grain > 0 every m > 1 call takes the grain route (see
    // `fa_oproj_grain_route`, whose `seq_len > 32` arm is `seq_len > mm_cap` here).
    let oproj_grain = super::super::utils::iq_grain_for(weights.config.arch_tag());
    if seq_len > mm_cap || (oproj_grain > 0 && seq_len > 1) {
        let rc = unsafe {
            fa_proj_batched(weights,
                fa.attn_output_dtype, fa.attn_output.as_ptr(),
                &fa.attn_output_soa, &fa.attn_output_kq_soa, None,
                buf.fa_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, o_dim as i32, _gpu,
            )
        };
        if rc == 0 {
            return Ok(false);
        }
        if oproj_grain > 0 {
            return Err(anyhow::anyhow!("FA o_proj grain rc={rc}"));
        }
        // rc != 0 at grain 0: fall through to existing Tier A / bf16in / per-token paths.
    }

    // Tier A — K-quant bf16io fast path (int4-pure): when attn_output is a
    // K-quant variant with a bf16-in/bf16-out kernel AND attn_out_bf16 shadow
    // is present, convert fa_out f32 -> bf16 into gate_bf16 (reused scratch,
    // free after the gate sigmoid+mul above), then dispatch the bf16io GEMV
    // writing directly to attn_out_bf16. This eliminates the f32 intermediate
    // path entirely. We return `Ok(true)` to signal the caller that
    // `attn_out_bf16` is authoritative — the caller can skip the post-call
    // `sync_to_bf16` and, in bf16-steady-state paths (e.g. fast_batched_verify
    // after layer 0), can consume `attn_out_bf16` directly without a
    // redundant bf16->f32->bf16 round-trip. Callers that still need f32
    // `attn_out` must `bf16_act::sync_from_bf16` themselves when `true`.
    // Source: OLD forward_int4.rs:2724-2778 (bf16io branch, Result<bool>).
    {
        let use_bf16io = has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa)
            && buf.attn_out_bf16.is_some()
            && buf.gate_bf16.as_ref().map_or(false, |b| b.len() >= seq_len * o_dim);

        if use_bf16io {
            let gate_bf16_buf = buf.gate_bf16.as_ref().unwrap();

            // Multi-M fast path (verify): 2..=32 tokens with a K-quant SOA.
            // OLD parity: forward_int4.rs:2741 uses bf16io_kq_m here (bf16-in/bf16-out),
            // NOT bf16in_kq_m. The Tier A path writes directly to attn_out_bf16
            // and then sync_from_bf16 propagates the rounded result back to f32
            // for f32 consumers. This matches OLD rounding exactly.
            // Gate raised 15->32: quant_matvec_bf16io_kq_m now has a DPAS-first
            // arm for m>15 (Q8_0, reusing the validated f32-accumulate DPAS
            // compute path + bf16 store matching the SOA kernel's rounding
            // convention exactly), falling back to a balanced SOA split for
            // other dtypes/shapes — see utils.rs.
            if seq_len >= 2 && seq_len <= mm_cap && fa.attn_output_kq_soa.is_some() {
                let attn_out_bf16_buf = buf.attn_out_bf16.as_ref().unwrap();
                let rc = unsafe {
                    elementwise::laiath_esimd_f32_to_bf16_copy(
                        buf.fa_out.as_ptr(), gate_bf16_buf.as_mut_ptr(),
                        (seq_len * o_dim) as i32,
                    )
                };
                if rc == 0 {
                    let mm_rc = unsafe {
                        quant_matvec_bf16io_kq_m(
                            fa.attn_output_dtype, &fa.attn_output_kq_soa,
                            gate_bf16_buf.as_ptr(), attn_out_bf16_buf.as_mut_ptr(),
                            hidden_size as i32, o_dim as i32, seq_len as i32,
                        )
                    };
                    if mm_rc == 0 {
                        // Propagate bf16 -> f32 to match OLD line 2748
                        // (sync_from_bf16 after Tier A multi-M success).
                        // Gated: skip when caller asserts no f32 consumer of
                        // attn_out runs before the next writer (AR steady-state
                        // bf16 fast path).
                        if propagate_to_f32 {
                            bf16_act::sync_from_bf16(
                                &buf.attn_out_bf16, &buf.attn_out, seq_len * hidden_size,
                            );
                        }
                        return Ok(true);
                    }
                }
            }

            // Per-token fallback (M=1 or multi-M unavailable).
            let attn_out_bf16_buf = buf.attn_out_bf16.as_ref().unwrap();
            for t in 0..seq_len {
                let fa_out_f32 = unsafe { buf.fa_out.as_ptr().offset((t * o_dim) as isize) };
                let fa_out_bf16 = unsafe { gate_bf16_buf.as_mut_ptr().offset((t * o_dim) as isize) };
                let out_bf16 = unsafe { attn_out_bf16_buf.as_mut_ptr().offset((t * hidden_size) as isize) };
                let rc = if k2_fused { 0 } else { unsafe {
                    elementwise::laiath_esimd_f32_to_bf16_copy(
                        fa_out_f32, fa_out_bf16, o_dim as i32,
                    )
                } };
                if rc != 0 { return Err(anyhow::anyhow!("FA attn_output bf16io: f32->bf16 convert failed")); }
                let rc = unsafe {
                    quant_matvec_kquant_bf16io(
                        fa.attn_output_dtype, fa.attn_output.as_ptr(),
                        &fa.attn_output_kq_soa,
                        fa_out_bf16 as *const u16, out_bf16,
                        hidden_size as i32, o_dim as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("FA attn_output bf16io GEMV failed")); }
            }
            // Match OLD forward_int4.rs:2776: propagate bf16 -> f32 so f32
            // consumers downstream (caller's !bf16_hidden_valid branch, LM head)
            // read the same rounded values as the bf16 path. Gated: AR
            // steady-state callers (bf16_hidden_valid && hidden_bf16 &&
            // scratch2_bf16 all set) pass `propagate_to_f32 = false` because
            // the post-attn-norm uses `laiath_fused_add_rms_norm_bf16` reading
            // `attn_out_bf16` directly — the f32 attn_out is never read until
            // it's overwritten in the next FA layer's gate-and-out call.
            // Saves 1 kernel launch per FA layer per AR step.
            if propagate_to_f32 {
                bf16_act::sync_from_bf16(
                    &buf.attn_out_bf16, &buf.attn_out, seq_len * hidden_size,
                );
            }
            return Ok(true);
        }
    }

    // bf16-in fast path (int4-pure): when attn_output weights have a bf16-in
    // kernel AND the bf16 scratch (gate_bf16) is large enough to hold fa_out,
    // batch-convert fa_out f32 -> bf16 once, then dispatch the bf16-in GEMV
    // per-token. This eliminates the f32-input weight read cost on AR decode
    // (seq=1) while preserving MTP accept rate (no multi-M path — verify has
    // its own batched variant). Caller's sync_to_bf16 handles the bf16 shadow.
    // Source: OLD forward_int4.rs:2785-2840 (bf16in branch, seq=1 loop only).
    {
        let use_bf16in = has_bf16_matvec_input(fa.attn_output_dtype, &fa.attn_output_soa, &fa.attn_output_kq_soa)
            && buf.gate_bf16.as_ref().map_or(false, |b| b.len() >= seq_len * o_dim);

        if use_bf16in {
            let gate_bf16_buf = buf.gate_bf16.as_ref().unwrap();

            // Batch-convert ALL tokens' fa_out f32 -> bf16 in one call.
            let rc = unsafe {
                elementwise::laiath_esimd_f32_to_bf16_copy(
                    buf.fa_out.as_ptr(), gate_bf16_buf.as_mut_ptr(), (seq_len * o_dim) as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("FA attn_output bf16in: batch f32->bf16 convert failed")); }

            // Multi-M fast path (verify): K-quant SOA uses quant_matvec_bf16in_kq_m,
            // which handles seq_len up to 32 (DPAS-first for Q8_0/Q6_K m>15,
            // balanced SOA split otherwise — see utils.rs). Q4_0 SOA
            // (quant_matvec_bf16in_m) stays capped at 15; separate paused task.
            // Weight streams once, M activation rows fan out in-kernel. Matches
            // OLD forward_int4.rs:2799-2819.
            let enable_mm = std::env::var("LAIATH_MULTI_M_GEMV").ok().as_deref() != Some("0");
            let mm_rc = if fa.attn_output_kq_soa.is_some() && enable_mm && seq_len >= 2 && seq_len <= mm_cap {
                unsafe {
                    super::super::utils::quant_matvec_bf16in_kq_m(
                        fa.attn_output_dtype, &fa.attn_output_kq_soa,
                        gate_bf16_buf.as_ptr(), buf.attn_out.as_mut_ptr(),
                        hidden_size as i32, o_dim as i32, seq_len as i32,
                    )
                }
            } else if fa.attn_output_dtype == 2 && fa.attn_output_soa.is_some()
                && enable_mm && seq_len >= 2 && seq_len <= 15 {
                unsafe {
                    quant_matvec_bf16in_m(
                        fa.attn_output_dtype, fa.attn_output.as_ptr(),
                        &fa.attn_output_soa,
                        gate_bf16_buf.as_ptr(), buf.attn_out.as_mut_ptr(),
                        hidden_size as i32, o_dim as i32, seq_len as i32,
                    )
                }
            } else { -1 };

            if mm_rc == 0 {
                // multi-M success; f32 attn_out populated, caller handles sync_to_bf16.
                return Ok(false);
            }
            // Fall through to per-token loop on multi-M miss/failure.

            for t in 0..seq_len {
                let fa_out_bf16 = unsafe { gate_bf16_buf.as_ptr().offset((t * o_dim) as isize) };
                let out_f32 = unsafe { buf.attn_out.as_mut_ptr().offset((t * hidden_size) as isize) };

                let rc = unsafe {
                    quant_matvec_bf16in(
                        fa.attn_output_dtype, fa.attn_output.as_ptr(),
                        &fa.attn_output_soa,
                        &fa.attn_output_kq_soa,
                        fa_out_bf16, out_f32,
                        hidden_size as i32, o_dim as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("FA attn_output bf16in GEMV failed")); }
            }

            // f32 attn_out populated; caller must sync_to_bf16 if bf16 shadow needed.
            return Ok(false);
        }
    }

    // Output projection. Per-token seq=1 GEMV loop is the only path that
    // preserves MTP accept rate -- both bf16 multi-M and f32 DPAS-GEMM
    // (sub-M_TILE) produced a catastrophic accept regression (97% -> 1%).
    // Keeping f32 seq=1 math is required for verify numerical match with
    // the MTP draft; the 4 extra kernel launches cost ~15 us/layer which
    // is under the amortization noise floor at M<=4.
    //
    // K-quant o_proj with an SOA shadow: the AOS bytes are freed after SOA
    // conversion (weights.rs `_kq_source_arena = None`), so the raw pointer
    // must never be read. Reached when gate_bf16 cannot hold fa_out (non-GDN
    // archs size it `seq * 1`, e.g. MiniCPM5 decode). At m <= 64 the SOA
    // dispatcher runs the per-token aosparity kernels (same math as AOS).
    if fa.attn_output_kq_soa.is_some() {
        // S1P WP-PERF1: MiniCPM5 DSpark verify (m 2..=4): one m-grid launch, bit-identical to the
        // per-token rows; any miss leaves the call below unchanged.
        if fa.attn_gate.is_some()
            && crate::model::expert_prefetch::mc5_in_verify()
            && (2..=4).contains(&seq_len)
            && unsafe {
                super::super::utils::quant_matvec_mgrid_f32(
                    super::super::utils::MgridSite::AttnO,
                    fa.attn_output_dtype, &fa.attn_output_kq_soa,
                    buf.fa_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                    hidden_size as i32, o_dim as i32, seq_len as i32)
            }
        {
            return Ok(false);
        }
        let rc = unsafe {
            super::super::utils::quant_matvec_batched_soa_kq(
                fa.attn_output_dtype, fa.attn_output.as_ptr(),
                &fa.attn_output_soa, &fa.attn_output_kq_soa,
                buf.fa_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, o_dim as i32, _gpu,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FA output projection (kq SOA) failed rc={rc}")); }
        return Ok(false);
    }
    for t in 0..seq_len {
        let input_ptr = unsafe { buf.fa_out.as_ptr().offset((t * o_dim) as isize) };
        let output_ptr = unsafe { buf.attn_out.as_mut_ptr().offset((t * hidden_size) as isize) };
        let rc = unsafe {
            decode_matvec_f32(fa.attn_output_dtype, fa.attn_output.as_ptr(), &fa.attn_output_soa, &fa.attn_output_kq_soa,
                input_ptr, output_ptr, hidden_size as i32, o_dim as i32, _gpu)
        };
        if rc != 0 { return Err(anyhow::anyhow!("FA output projection failed")); }
    }

    Ok(false)
}

/// Batched FA KV-only projection for verify (int4-pure path).
///
/// Mirrors `fa_forward_kv_only` (single-token decode path) but uses
/// `quant_matvec_batched` for the three projections so DPAS GEMM amortizes
/// weight load across M rows when dtype+shape allow (threshold: M >= 16
/// currently; below threshold falls back to per-token GEMV loop -- still
/// inside a single helper call, not a decode-step loop).
#[cfg(feature = "sycl")]
pub(crate) fn fa_forward_kv_only_batched(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    _gpu: &GpuDevice,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use super::super::utils::quant_matvec_batched as quant_matvec_batched_soa;

    // MiniCPM5: same helper as the single-token path (m rows at once).
    if fa.attn_gate.is_some() {
        return fa_qkv_rope_minicpm5(fa, weights, buf, m, _gpu, true);
    }

    let hidden_size = weights.hidden_size;
    let n_heads = weights.n_heads;
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let qg_dim = n_heads * head_dim * 2;
    let k_dim = n_kv * head_dim;
    let v_dim = n_kv * head_dim;

    let normed_ptr = buf.scratch.as_ptr();
    // C-ROT (as `fa_forward_kv_only_qwen`): q/k/v read one rotated copy of the M
    // attn-norm rows. A dtype-143 weight has no bf16-input arm, so the f32-in
    // sites below are the readers.
    let normed_ptr = match weights.hadamard.as_ref() {
        Some(h) => super::dense_mlp::rotate_into_scratch(h, buf, normed_ptr, m, hidden_size, None, _gpu)?,
        None => normed_ptr,
    };

    // Match decode_step_fast's fa_forward_kv_only numerical behavior: when
    // scratch_bf16 is valid AND all Q/K/V projection dtypes have bf16-in
    // kernels, read directly from scratch_bf16 via quant_matvec_bf16in.
    // Otherwise fall back to f32-in quant_matvec_batched. Both paths are
    // mathematically equivalent (bf16-rounded input either way), but we
    // prefer bf16-in to avoid drift if the f32 scratch ever diverges from
    // its bf16 shadow.
    let use_bf16in = buf.scratch_bf16.is_some()
        && has_bf16_matvec_input(fa.attn_q_dtype, &fa.attn_q_soa, &fa.attn_q_kq_soa)
        && has_bf16_matvec_input(fa.attn_k_dtype, &fa.attn_k_soa, &fa.attn_k_kq_soa)
        && has_bf16_matvec_input(fa.attn_v_dtype, &fa.attn_v_soa, &fa.attn_v_kq_soa);

    if use_bf16in {
        let bf16_base = buf.scratch_bf16.as_ref().unwrap().as_ptr();
        // Design A phase-2: when 2 <= M <= 15, use the multi-M GEMV. Weight
        // is loaded once per kernel launch; M activation rows fan out inside
        // the kernel. Per-(row, m) math bit-identical to seq=1 M-loop. For
        // M=1 we use seq=1 to avoid 15-way loop unroll overhead in the
        // multi-M template.
        //
        // Two multi-M fast paths (all-or-nothing per OLD forward_int4.rs:6556-6615):
        //   * Q4_0 (dtype==2, legacy SOA)   -> quant_matvec_bf16in_m for Q+K+V
        //   * K-quant (kq_soa populated)    -> quant_matvec_bf16in_kq_m for Q+K+V
        // If any K-quant projection returns nonzero, ALL three fall back to
        // the per-token bf16in loop (OLD semantics). Required by
        // mtp-verify-draft-close-loop-opt Invariant 1: MTP verify uses multi-M
        // exclusively for every FA projection, including K-quants.
        let enable_mm = std::env::var("LAIATH_MULTI_M_GEMV").ok().as_deref() != Some("0");
        let use_mm_q4_0 = enable_mm && m >= 2 && m <= 15
            && fa.attn_q_dtype == 2 && fa.attn_k_dtype == 2 && fa.attn_v_dtype == 2;
        // K-quant (Q8_0/Q6_K/Q4_K/Q5_K) multi-M gate raised 15->32: callee
        // quant_matvec_bf16in_kq_m already handles m up to 32 (DPAS-first for
        // Q8_0/Q6_K m>15, balanced SOA split otherwise) — see utils.rs. Q4_0
        // (use_mm_q4_0 above) stays capped at 15; separate paused task.
        // Cap 32, or ROW_INVARIANT_MAX_M inside a RowInvariantMultiM verify
        // scope (S3 KD: one grid-split launch per projection for any m_total;
        // FIX16-K: i32::MAX, was 128).
        let ri = super::super::utils::row_invariant_multi_m();
        let try_mm_kq = enable_mm && m >= 2 && m <= super::super::utils::multi_m_dispatch_cap() && !use_mm_q4_0;
        let mut mm_ok = false;
        // Set when the multi-M Q+gate projection already succeeded, so the
        // last-resort per-token loop below does not recompute (and discard) it.
        let mut q_done = false;
        if super::super::utils::kv_decode_order_active() {
            // FIX11 RI arm (DA-24): K/V in the 1-row decode reduction order for
            // every m >= 1 (FIX16-K: no upper bound, was 128; m=1 included, RT-161). Sits
            // before the `try_mm_kq` / m>=2 gate; any rc != 0 is Err (no 2-launch
            // retry, no per-token loop, RT-160). Q+gate as today: the m-row launch
            // of today's arm, and at m=1 the one 1-row call today's loop made.
            use super::super::utils::{
                fa_kv_decode_pair, kq_kind, kv_rc_result, kv_route, KvRoute,
                quant_matvec_bf16in_kv_decode_order_m,
            };
            let all_q4_0 = fa.attn_q_dtype == 2 && fa.attn_k_dtype == 2 && fa.attn_v_dtype == 2;
            // m-row SOA launch of one projection: legacy Q4_0 m-row, else the K-quant m-row.
            let soa_m = |dtype: u32, packed: *const u8,
                         soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
                         kq: &Option<KQuantSoa>, out: *mut f32, nrows: usize| -> i32 {
                if dtype == 2 && all_q4_0 {
                    if super::super::utils::decode_order_m_active() {
                        super::super::utils::record_decode_order_decline(
                            "fa_qkv_q4_0_m", "no decode-order m-row Q4_0 form");
                    }
                    unsafe { quant_matvec_bf16in_m(dtype, packed, soa, bf16_base, out,
                        nrows as i32, hidden_size as i32, m as i32) }
                } else {
                    unsafe { quant_matvec_bf16in_kq_m(dtype, kq, bf16_base, out,
                        nrows as i32, hidden_size as i32, m as i32) }
                }
            };
            let q_rc = if m == 1 {
                unsafe {
                    quant_matvec_bf16in(fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa,
                        &fa.attn_q_kq_soa, bf16_base, buf.fa_q_gate.as_mut_ptr(),
                        qg_dim as i32, hidden_size as i32)
                }
            } else {
                soa_m(fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, &fa.attn_q_kq_soa,
                    buf.fa_q_gate.as_mut_ptr(), qg_dim)
            };
            if q_rc != 0 {
                return Err(anyhow::anyhow!("batched FA Q+gate (RowInvariantMultiM, m={m}) failed rc={q_rc}"));
            }
            let kv_fused_enabled = std::env::var("LAIATH_FA_KV_FUSED").ok().as_deref() != Some("0");
            let kv_pair = fa_kv_decode_pair(
                kv_fused_enabled, use_bf16in, fa.attn_k_dtype, fa.attn_v_dtype,
                fa.attn_k_soa.is_some(), fa.attn_v_soa.is_some(),
                kq_kind(&fa.attn_k_kq_soa), kq_kind(&fa.attn_v_kq_soa), k_dim, v_dim);
            let route = kv_route(true, kv_pair, m);
            let kv_rc = match route {
                KvRoute::DecodeOrderM(p) => unsafe {
                    quant_matvec_bf16in_kv_decode_order_m(
                        p, &fa.attn_k_soa, &fa.attn_v_soa, &fa.attn_k_kq_soa, &fa.attn_v_kq_soa,
                        bf16_base, buf.fa_k.as_mut_ptr(), buf.fa_v.as_mut_ptr(),
                        k_dim as i32, hidden_size as i32, m as i32)
                },
                KvRoute::SoaM2Launch => {
                    let k_rc = soa_m(fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa,
                        &fa.attn_k_kq_soa, buf.fa_k.as_mut_ptr(), k_dim);
                    if k_rc != 0 { k_rc } else {
                        soa_m(fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa,
                            &fa.attn_v_kq_soa, buf.fa_v.as_mut_ptr(), v_dim)
                    }
                }
                KvRoute::Legacy => unreachable!("kv_route(active=true) never returns Legacy"),
            };
            kv_rc_result(route, kv_rc).map_err(|e| anyhow::anyhow!("{e} m={m}"))?;
            mm_ok = true;
        } else if use_mm_q4_0 {
            let rc = unsafe {
                quant_matvec_bf16in_m(
                    fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa,
                    bf16_base, buf.fa_q_gate.as_mut_ptr(),
                    qg_dim as i32, hidden_size as i32, m as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched FA Q+gate bf16in (multi-M) failed")); }
            let rc = unsafe {
                quant_matvec_bf16in_m(
                    fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa,
                    bf16_base, buf.fa_k.as_mut_ptr(),
                    k_dim as i32, hidden_size as i32, m as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched FA K bf16in (multi-M) failed")); }
            let rc = unsafe {
                quant_matvec_bf16in_m(
                    fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa,
                    bf16_base, buf.fa_v.as_mut_ptr(),
                    v_dim as i32, hidden_size as i32, m as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched FA V bf16in (multi-M) failed")); }
            mm_ok = true;
        } else if try_mm_kq {
            // K-quant multi-M: Q+gate via bf16in_kq_m, then K/V via the fused
            // kernel when it accepts, else via the 2-launch bf16in_kq_m
            // reference. Only if the 2-launch reference ALSO fails (unsupported
            // dtype/SOA) does the per-token loop below run.
            let q_rc = unsafe {
                quant_matvec_bf16in_kq_m(
                    fa.attn_q_dtype, &fa.attn_q_kq_soa,
                    bf16_base, buf.fa_q_gate.as_mut_ptr(),
                    qg_dim as i32, hidden_size as i32, m as i32,
                )
            };
            // Fused K+V multi-M launch (design-doc field 5): one submit
            // replaces the separate K then V `quant_matvec_bf16in_kq_m` calls
            // when eligible. Default ON; LAIATH_FA_KV_FUSED_M=0 forces the
            // old 2-launch path (mirrors the seq=1 LAIATH_FA_KV_FUSED gate).
            // Off inside a RowInvariantMultiM scope (S3 KD): the fused kernel
            // accepts m_total <= 8 only for some dtype pairs, so whether it
            // fires would depend on the co-batch width; the 2-launch reference
            // is bit-identical to it (that is its acceptance gate) and its
            // launch count is constant.
            let kv_fused_m_enabled = !ri
                && std::env::var("LAIATH_FA_KV_FUSED_M").ok().as_deref() != Some("0");
            // Try the fused K+V launch FIRST (unchanged: it owns the real
            // m<=15 / N=1 win, utils.rs PERF note). It DECLINES with -1 rather
            // than failing in three documented cases (utils.rs
            // `quant_matvec_bf16in_kv_fused_m`): (a) the correctness gate --
            // the 2-launch reference would take a DPAS arm and the SOA-exact
            // fused kernel would diverge from it; (b) the (Q8_0,Q8_0) m==2 perf
            // heuristic; (c) an unsupported (k_dtype, v_dtype) pair. In ALL
            // three the documented intent is "the caller falls back to the
            // existing 2-LAUNCH path", not to the per-token loop.
            let mut kv_rc: i32 = -1;
            if q_rc == 0 && kv_fused_m_enabled {
                kv_rc = unsafe {
                    quant_matvec_bf16in_kv_fused_m(
                        fa.attn_k_dtype, &fa.attn_k_kq_soa,
                        fa.attn_v_dtype, &fa.attn_v_kq_soa,
                        bf16_base, buf.fa_k.as_mut_ptr(), buf.fa_v.as_mut_ptr(),
                        k_dim as i32, hidden_size as i32, m as i32,
                    )
                };
            }
            if q_rc == 0 && kv_rc != 0 && kv_2launch_fallback_enabled() {
                // 2-launch reference: the SAME `quant_matvec_bf16in_kq_m` that
                // Q+gate just used successfully, so at m>15 K and V take the
                // wide-DPAS arm too (one dispatch each, weight streamed once)
                // instead of m single-row SOA dispatches per projection.
                //
                // Case (a) above fires for EVERY m>15, i.e. every N>=2
                // co-batched DFlash2 round; routing it to the per-token loop
                // was discarding the already-computed wide-DPAS Q+gate result
                // and re-doing all three projections one row at a time.
                let k_rc = unsafe {
                    quant_matvec_bf16in_kq_m(
                        fa.attn_k_dtype, &fa.attn_k_kq_soa,
                        bf16_base, buf.fa_k.as_mut_ptr(),
                        k_dim as i32, hidden_size as i32, m as i32,
                    )
                };
                kv_rc = if k_rc != 0 { k_rc } else {
                    unsafe {
                        quant_matvec_bf16in_kq_m(
                            fa.attn_v_dtype, &fa.attn_v_kq_soa,
                            bf16_base, buf.fa_v.as_mut_ptr(),
                            v_dim as i32, hidden_size as i32, m as i32,
                        )
                    }
                };
            }
            // Only when even the 2-launch reference is ineligible (unsupported
            // dtype/SOA -- not reachable at DFlash2 production shapes) does the
            // per-token loop below run.
            q_done = q_rc == 0 && kv_2launch_fallback_enabled();
            mm_ok = q_rc == 0 && kv_rc == 0;
        }
        if !mm_ok {
            // Per-token bf16-in matvec is single-row; loop M times per projection
            // with per-token pointer offsets. Weight SOA streams once per projection.
            if !q_done {
                for t in 0..m {
                    let in_ptr = unsafe { bf16_base.offset((t * hidden_size) as isize) };
                    let rc = unsafe {
                        quant_matvec_bf16in(
                            fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa,
                            &fa.attn_q_kq_soa,
                            in_ptr,
                            buf.fa_q_gate.as_mut_ptr().offset((t * qg_dim) as isize),
                            qg_dim as i32, hidden_size as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched FA Q+gate bf16in tok {t} failed")); }
                }
            }
            for t in 0..m {
                let in_ptr = unsafe { bf16_base.offset((t * hidden_size) as isize) };
                let rc = unsafe {
                    quant_matvec_bf16in(
                        fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa,
                        &fa.attn_k_kq_soa,
                        in_ptr,
                        buf.fa_k.as_mut_ptr().offset((t * k_dim) as isize),
                        k_dim as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched FA K bf16in tok {t} failed")); }
            }
            for t in 0..m {
                let in_ptr = unsafe { bf16_base.offset((t * hidden_size) as isize) };
                let rc = unsafe {
                    quant_matvec_bf16in(
                        fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa,
                        &fa.attn_v_kq_soa,
                        in_ptr,
                        buf.fa_v.as_mut_ptr().offset((t * v_dim) as isize),
                        v_dim as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched FA V bf16in tok {t} failed")); }
            }
        }
    } else {
        // f32-in fallback for non-Q4_0 dtypes or when scratch_bf16 isn't
        // allocated. Single batched call per projection.
        let rc = unsafe {
            quant_matvec_batched_soa(fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa,
                normed_ptr, buf.fa_q_gate.as_mut_ptr(),
                m as i32, qg_dim as i32, hidden_size as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA Q+gate failed")); }
        let rc = unsafe {
            quant_matvec_batched_soa(fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa,
                normed_ptr, buf.fa_k.as_mut_ptr(),
                m as i32, k_dim as i32, hidden_size as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA K failed")); }
        let rc = unsafe {
            quant_matvec_batched_soa(fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa,
                normed_ptr, buf.fa_v.as_mut_ptr(),
                m as i32, v_dim as i32, hidden_size as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA V failed")); }
    }

    // Interleaved split (runs after Q+gate regardless of in-dtype).
    let rc = unsafe {
        elementwise::laiath_interleaved_split(
            buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(),
            (m * n_heads) as i32, head_dim as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched FA Q/gate split failed")); }

    // 5+7 / 6+8. Fused RMSNorm+RoPE per-head (Task 3 fuse, M-aware kernel).
    // Replaces (rms_norm + rope_neox)×2 with ONE launch each for Q and K.
    // Same fuse wired into AR fa_forward_kv_only at attention.rs:430-448.
    // Kernel hard-codes head_dim=256 + n_rot=64 (Qwen3.6 shape); falls back
    // to the 2-kernel sequence on shape mismatch.
    // Batched FA path runs on FullAttention layers only; read the FA arm.
    //
    // M-RoPE (Phase 5e, image-support epic): all `buf.positions.as_ptr()`
    // uses in both branches below (fused and 2-kernel fallback) now go
    // through the `_mrope` kernel variants + `buf.mrope_section` — see the
    // `laiath_rope_neox_mrope` call site near the top of this file for the
    // full note.
    let rope_fa = weights.config.rope.fa;
    let n_rot = rope_fa.dim_count as i32;
    let theta_base = rope_fa.theta_base;
    let q_fused_ok = head_dim == 256 && n_rot == 64;
    if q_fused_ok {
        let rc = unsafe {
            elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
                buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                buf.fa_q.as_mut_ptr(),
                m as i32, n_heads as i32, head_dim as i32, n_rot, theta_base, 1e-6,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA Q rms+rope fused failed")); }
        let rc = unsafe {
            elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
                buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                buf.fa_k.as_mut_ptr(),
                m as i32, n_kv as i32, head_dim as i32, n_rot, theta_base, 1e-6,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA K rms+rope fused failed")); }
    } else {
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.fa_q.as_mut_ptr(),
                (m * n_heads) as i32, head_dim as i32, 1e-6,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA Q norm failed")); }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.fa_k.as_mut_ptr(),
                (m * n_kv) as i32, head_dim as i32, 1e-6,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA K norm failed")); }
        let rc = unsafe {
            elementwise::laiath_rope_neox_mrope(
                buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                m as i32, n_heads as i32, head_dim as i32, n_rot, theta_base,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA Q RoPE failed")); }
        let rc = unsafe {
            elementwise::laiath_rope_neox_mrope(
                buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                m as i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched FA K RoPE failed")); }
    }

    Ok(())
}

/// Chunked-prefill paged SDP HD=256 dispatch.
///
/// Routes the bf16io HD=256 prefill kernel for `prefill_from_pos` (chunks
/// 2..N where `kv_len > q_len`). The kernel's `causal_offset = kv_len - q_len`
/// gives full attention to historical KV [0..start_pos) and causal masking
/// within the current chunk [start_pos..start_pos+q_len).
///
/// Falls back to the caller's decode-style SDP if the shape is ineligible
/// (HD != 256, or gpu doesn't have bf16 scratch).
///
/// Returns true if the prefill kernel was used (caller should skip its
/// fallback dispatch); false to signal "shape ineligible — please call
/// `fa_decode_sdp_with_paging` instead".
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_prefill_sdp_hd256_paged(
    buf: &mut ScratchBuffers,
    weights: &ModelWeights,
    gpu: &GpuDevice,
    new_len: usize,
    total_seq_k: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    kv_pool_k: *const u16,
    kv_pool_v: *const u16,
    block_table: *const i32,
    page_size: i32,
    n_blocks_per_session: i32,
    fa_layer_rank: i32,
    // True PHYSICAL pool block count (2026-07 OOB-read fix). Distinct from
    // `n_blocks_per_session` (the per-session LOGICAL block-table bound,
    // still correctly used for the kernel's `_pi` clamp). This is
    // `SharedKvBacking::blocks_for(fa_layer_rank)` — the actual size of the
    // shared GLOBAL KV pool slab, which under cross-session pressure can
    // hand a session physical block ids >= n_blocks_per_session. Using
    // n_blocks_per_session here for the kernel's 2D-surface HEIGHT (instead
    // of just the logical page-index bound) caused an OOB paged K/V read
    // that silently zeroed out attention over the affected KV chunk.
    total_pool_blocks: i32,
) -> Result<bool, anyhow::Error> {
    use laiath_kernels::attention;
    // R95 disable kill-switch for A/B correctness testing.
    if std::env::var("LAIATH_DISABLE_R95_PREFILL_HD256").is_ok() {
        if weights.config.prompt_bidirectional {
            return Err(anyhow::anyhow!(
                "LAIATH_DISABLE_R95_PREFILL_HD256 is unsupported for bidirectional-prompt models \
                 (the fallback SDP is causal-only)"));
        }
        return Ok(false);
    }
    // Only the HD=256 bf16io paged kernel is wired here.
    if head_dim != 256 {
        if weights.config.prompt_bidirectional {
            return Err(anyhow::anyhow!(
                "bidirectional prompt attention is only wired for head_dim=256 (got {head_dim})"));
        }
        return Ok(false);
    }
    // Bidirectional-prompt models (`ModelConfig::prompt_bidirectional`): every
    // prompt token must see the WHOLE prompt, which only holds for a single
    // whole-prompt call (no history, no later chunk). Refuse anything else
    // loudly instead of silently serving a causal-ish chunk. The decode-style
    // multiq fallback below is causal-only, so these models also take this
    // kernel for every `new_len` (it rounds the Q tile up, so tiny prompts work).
    let bidirectional = weights.config.prompt_bidirectional;
    if bidirectional && new_len != total_seq_k {
        return Err(anyhow::anyhow!(
            "bidirectional prompt attention needs a whole-prompt single-shot prefill \
             (new_len={new_len}, total_seq_k={total_seq_k}); chunked or prefix-reused prefill is unsupported \
             for this model"
        ));
    }
    // The decode-style multiq SDP handles the truly-small chunk; this prefill
    // kernel covers new_len >= 64.
    if new_len < 64 && !bidirectional {
        return Ok(false);
    }
    // Lazily allocate Q/O bf16 scratch sized for this chunk.
    buf.ensure_fa_bf16(gpu, new_len, weights)?;

    // STAGE 2: when LAIATH_GDN_PREFILL_BF16=1 AND new_len > 64,
    // fa_forward_kv_only already wrote BF16 Q into buf.fa_q (reinterpreted).
    // Skip the internal f32→bf16 convert (which would read bf16-bytes-as-f32 →
    // garbage, the "1 1 1 1" bug) and feed the bf16 fa_q directly to the paged
    // bf16io kernel. When OFF, the byte-identical f32→bf16 convert path runs.
    //
    // CRITICAL: `&& new_len > 64`. fa_forward_kv_only's bf16 Q-side is gated on
    // `seq_len_buf > 64` (attention_qwen.rs:356); at new_len == 64 it produces
    // *f32* Q. Without this `> 64` here, the env flag alone (default ON) would
    // make us reinterpret that f32 Q as bf16 → garbage Q, and the bf16
    // gate-apply/o_proj path then corrupts the back half of a 64-row chunk
    // (rows 32..63 — the small-final-chunk FA divergence). With `> 64`, the
    // new_len == 64 chunk takes the f32→bf16-convert SDP + f32 gate-apply,
    // matching the proven-correct LAIATH_GDN_PREFILL_BF16=0 path exactly.
    // (The flat-cache SDP branch in forward.rs gates on the same `new_len > 64`.)
    // `FA_Q_BF16`: the Q-side also needs a kquant bf16io Q projection
    // (`has_kquant_bf16io`), which type 143 / Hadamard models lack, so their
    // `fa_q` stays f32 even at new_len > 64; reinterpret only real bf16 Q.
    let fa_bf16 = std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0")
        && new_len > 64
        && FA_Q_BF16.with(|c| c.get());
    let q_in_bf16: *const u16 = if fa_bf16 {
        buf.fa_q.as_ptr() as *const u16
    } else {
        unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_q.as_ptr(),
                buf.fa_qbf16.as_ref().unwrap().as_mut_ptr(),
                (new_len * n_heads * head_dim) as i32,
            );
        }
        buf.fa_qbf16.as_ref().unwrap().as_ptr()
    };

    // Output target: bf16 directly into fa_out (gated, reinterpreted) so the
    // bf16 gate-apply consumes it with no round-trip; else the dedicated
    // fa_obf16 staging (then bf16→f32 below).
    let o_out_bf16: *mut u16 = if fa_bf16 {
        buf.fa_out.as_mut_ptr() as *mut u16
    } else {
        buf.fa_obf16.as_ref().unwrap().as_mut_ptr()
    };

    // Call paged bf16io kernel: q_len = new_len, kv_len = total_seq_k.
    // The kernel internally computes causal_offset = kv_len - q_len = start_pos
    // and masks Q row i against KV[0 .. start_pos+i] (full hist + causal new).
    let rc = unsafe {
        attention::laiath_esimd_sdp_hd256_bf16io_causal_paged(
            q_in_bf16,
            o_out_bf16,
            buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
            new_len as i32,
            total_seq_k as i32,
            n_heads as i32,
            n_kv as i32,
            if bidirectional { 0 } else { 1 }, /* is_causal */
            kv_pool_k,
            kv_pool_v,
            block_table,
            page_size,
            n_blocks_per_session,
            fa_layer_rank,
            total_pool_blocks,
        )
    };
    if rc != 0 {
        return Ok(false);
    }

    // When gated, the SDP wrote bf16 directly into fa_out (consumed bf16 by the
    // gate-apply). When OFF, convert fa_obf16 → fa_out f32 for the f32 gate-apply.
    if !fa_bf16 {
        unsafe {
            laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                buf.fa_obf16.as_ref().unwrap().as_ptr(),
                buf.fa_out.as_mut_ptr(),
                (new_len * n_heads * head_dim) as i32,
            );
        }
    }
    FA_OUT_BF16.with(|c| c.set(fa_bf16));
    Ok(true)
}

/// Pure route decision of `fa_prefill_dpas_paged` (no env read, no sycl gate).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn prefill_dpas_paged_route(
    env: Option<&str>,
    arch_default_on: bool,
    new_len: usize,
    head_dim: usize,
    n_heads: usize,
    n_kv: usize,
    page_size: i32,
    total_seq_k: usize,
    max_seq_k: usize,
) -> bool {
    if total_seq_k > max_seq_k {
        return false;
    }
    if head_dim == 256 || head_dim > 256 || head_dim % 16 != 0
        || new_len < 64
        || n_kv == 0 || n_heads % n_kv != 0
        || page_size < 16
    {
        return false;
    }
    match env {
        Some("0") => false,
        Some("1") => true,
        _ => arch_default_on && head_dim == 128 && n_heads / n_kv == 16 && page_size == 64,
    }
}

/// Pure route decision of the above-cap row-split HP launches (round LS, WP-LS-A): true only
/// past the seq_k cap, for the shapes the HP hd128 kernel itself serves (hd128, page 64, GQA 16),
/// and when the regular route would accept the shape with no cap.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn prefill_dpas_paged_longseq_route(
    env: Option<&str>,
    env_longseq: Option<&str>,
    arch_default_on: bool,
    new_len: usize,
    head_dim: usize,
    n_heads: usize,
    n_kv: usize,
    page_size: i32,
    total_seq_k: usize,
    max_seq_k: usize,
) -> bool {
    total_seq_k > max_seq_k
        && env_longseq != Some("0")
        && head_dim == 128
        && page_size == 64
        && n_kv != 0
        && n_heads == 16 * n_kv
        && prefill_dpas_paged_route(
            env, arch_default_on, new_len, head_dim, n_heads, n_kv, page_size, total_seq_k, usize::MAX,
        )
}

/// Rows per HP launch: largest power of two r with r * seq_k <= pairs_budget (1 when none), at
/// least 16, at most `new_len` rounded up to 16. Always a multiple of 16.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn hp_split_rows(new_len: usize, seq_k: usize, pairs_budget: usize) -> usize {
    let mut r = 1usize;
    while seq_k > 0 && r.saturating_mul(2).saturating_mul(seq_k) <= pairs_budget {
        r *= 2;
    }
    if seq_k > 0 && r.saturating_mul(seq_k) > pairs_budget {
        r = 1;
    }
    r = r.max(16);
    r.min(new_len.div_ceil(16) * 16)
}

/// Chunked-prefill paged DPAS attention for head_dim <= 256 other than the
/// HD=256 SDP arm (e.g. MiniCPM5 head_dim 128), chunks 2..N of `prefill_from_pos`.
///
/// f32 Q `[new_len, n_heads*head_dim]` in, f32 O `[new_len, n_heads*head_dim]`
/// out (same layout `fa_decode_sdp_with_paging` writes), bf16 paged K/V pools
/// already per-layer (`fa_layer_rank` is ignored by the kernel).
///
/// Returns `None` when the shape is ineligible (caller keeps the decode-style
/// fallback), else `Some(rc)` from the kernel launch (`rc != 0`: caller falls back).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_prefill_dpas_paged(
    q: *const f32,
    out: *mut f32,
    new_len: usize,
    total_seq_k: usize,
    start_pos: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    kv_pool_k: *const u16,
    kv_pool_v: *const u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
    arch_default_on: bool,
    hp_chunk0: bool,
) -> Option<i32> {
    if head_dim == 256 || head_dim > 256 || head_dim % 16 != 0
        || new_len < 64
        || n_kv == 0 || n_heads % n_kv != 0
        || page_size < 16
        || kv_pool_k.is_null() || kv_pool_v.is_null() || block_table.is_null()
    {
        return None;
    }
    // doubleGRF hd128 paged DPAS flash-prefill kernel
    // (sdp_gqa_prefill_paged_hd128_lgrf.cpp). Default-on for MiniCPM5
    // (`arch_default_on`, hd128 / GQA 16 / page 64); other archs only with
    // LAIATH_PREFILL_DPAS_PAGED=1, opt-out with LAIATH_PREFILL_DPAS_PAGED=0.
    // Capped at seq_k <= LAIATH_PREFILL_DPAS_PAGED_MAX_SEQ_K (default 32768):
    // the fp16 P*V accumulator is normalised only at the end and grows about
    // seq_k x |v|, fp16 max is 65504. Beyond the cap the multiq route runs.
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    static MAX_SEQ_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let env = ENV
        .get_or_init(|| std::env::var("LAIATH_PREFILL_DPAS_PAGED").ok())
        .as_deref();
    let max_seq_k = *MAX_SEQ_K.get_or_init(|| {
        match std::env::var("LAIATH_PREFILL_DPAS_PAGED_MAX_SEQ_K") {
            Err(_) => 32768,
            Ok(s) => match s.trim().parse::<usize>() {
                Ok(v) if v > 0 => v,
                _ => {
                    eprintln!(
                        "[prefill-attn] LAIATH_PREFILL_DPAS_PAGED_MAX_SEQ_K={s:?} unparsable or 0, using 32768"
                    );
                    32768
                }
            },
        }
    });
    if !prefill_dpas_paged_route(
        env, arch_default_on, new_len, head_dim, n_heads, n_kv, page_size, total_seq_k, max_seq_k,
    ) {
        // Round LS: past the cap, shapes the HP hd128 kernel serves run in row-split launches.
        static ENV_LONGSEQ: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        static HP_SPLIT_PAIRS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let env_longseq = ENV_LONGSEQ
            .get_or_init(|| std::env::var("LAIATH_PREFILL_DPAS_PAGED_LONGSEQ").ok())
            .as_deref();
        if prefill_dpas_paged_longseq_route(
            env, env_longseq, arch_default_on, new_len, head_dim, n_heads, n_kv, page_size,
            total_seq_k, max_seq_k,
        ) {
            let pairs_budget = *HP_SPLIT_PAIRS.get_or_init(|| {
                match std::env::var("LAIATH_PREFILL_DPAS_PAGED_HP_SPLIT_PAIRS") {
                    Err(_) => 134217728,
                    Ok(s) => match s.trim().parse::<usize>() {
                        Ok(v) if v > 0 => v,
                        _ => {
                            eprintln!(
                                "[prefill-attn] LAIATH_PREFILL_DPAS_PAGED_HP_SPLIT_PAIRS={s:?} unparsable or 0, using 134217728"
                            );
                            134217728
                        }
                    },
                }
            });
            let r = hp_split_rows(new_len, total_seq_k, pairs_budget);
            let rc = unsafe {
                laiath_kernels::attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp_rows(
                    q, out,
                    new_len as i32, total_seq_k as i32,
                    n_heads as i32, n_kv as i32, head_dim as i32,
                    scale, start_pos as i32,
                    kv_pool_k, kv_pool_v, block_table,
                    page_size, fa_layer_rank,
                    r as i32,
                )
            };
            if rc == 0 {
                static LS_ONCE: std::sync::Once = std::sync::Once::new();
                LS_ONCE.call_once(|| {
                    eprintln!(
                        "[prefill-attn] dpas_paged seq_k={total_seq_k} > max_seq_k={max_seq_k} route=hp_longseq used rows_per_launch={r} n_launch={}",
                        new_len.div_ceil(r)
                    );
                });
            }
            return Some(rc);
        }
        if total_seq_k > max_seq_k {
            static CAP_ONCE: std::sync::Once = std::sync::Once::new();
            CAP_ONCE.call_once(|| {
                eprintln!(
                    "[prefill-attn] dpas_paged seq_k={total_seq_k} > max_seq_k={max_seq_k} fallback multiq"
                );
            });
        }
        return None;
    }
    static ON_ONCE: std::sync::Once = std::sync::Once::new();
    ON_ONCE.call_once(|| {
        let reason = if matches!(env, Some("1")) { "env" } else { "arch-default" };
        eprintln!("[prefill-attn] dpas_paged route=on reason={reason} max_seq_k={max_seq_k}");
    });
    // WP-PF4A chunk-0 arm: high-precision hd128 variant (f32 P*V accumulator, bf16 hi+lo Q);
    // -1 (shape not served) keeps the regular kernel below.
    if hp_chunk0 {
        let rc = unsafe {
            laiath_kernels::attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
                q, out,
                new_len as i32, total_seq_k as i32,
                n_heads as i32, n_kv as i32, head_dim as i32,
                scale, start_pos as i32,
                kv_pool_k, kv_pool_v, block_table,
                page_size, fa_layer_rank,
            )
        };
        if rc != -1 {
            return Some(rc);
        }
    }
    let rc = unsafe {
        laiath_kernels::attention::laiath_gqa_attention_prefill_dpas_bf16_paged(
            q, out,
            new_len as i32, total_seq_k as i32,
            n_heads as i32, n_kv as i32, head_dim as i32,
            scale, start_pos as i32,
            kv_pool_k, kv_pool_v, block_table,
            page_size, fa_layer_rank,
        )
    };
    Some(rc)
}

/// Report which FA-decode dispatch tier served a call.
///
/// Two behaviours:
///   * `LAIATH_TRACE_FA_TIER=1` → print EVERY distinct
///     (tier, seq_q, shape) combination once. This is the kernel-identity
///     gate: it proves a given (model shape, verify width) lands on the fast
///     v2_lgrf path rather than silently degrading.
///   * Always (unconditionally, once per process) → warn if the scalar
///     Tier-3/per-token path ever fires. Those tiers are correctness-only
///     fallbacks measured at ~43 ms/call vs ~338 µs for the fast paged
///     kernel — a ~100× cliff that must never be silent. A DSpark
///     `--dspark-block-size 7` verify (seq_q=8) on Qwen3.8-27B FA (24/4/256)
///     hit exactly this and cost ~50% of every verify round.
pub(crate) fn fa_tier_report(tier: u8, seq_q: usize, n_heads: usize, n_kv: usize, head_dim: usize) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::sync::OnceLock;

    static TRACE: OnceLock<bool> = OnceLock::new();
    static SEEN: OnceLock<Mutex<HashSet<(u8, usize, usize, usize, usize)>>> = OnceLock::new();

    let trace = *TRACE.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_TRACE_FA_TIER").map(|v| v == "1").unwrap_or(false)
    });
    // Slow tiers (3 = per-token loop, 4 = scalar all-at-once) always report.
    let slow = tier >= 3;
    if !trace && !slow {
        return;
    }
    let key = (tier, seq_q, n_heads, n_kv, head_dim);
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    if let Ok(mut s) = seen.lock() {
        if !s.insert(key) {
            return;
        }
    }
    let name = match tier {
        0 => "tier0 v2_lgrf_paged (fast)",
        1 => "tier1 v1_chunked_paged (fast)",
        2 => "tier2 v2_lgrf_paged micro-batched x4 (fast)",
        3 => "tier3a per-token decode_paged loop (SLOW)",
        4 => "tier3b laiath_gqa_attention_bf16_kv_paged scalar (VERY SLOW)",
        _ => "unknown",
    };
    let msg = format!(
        "[fa-tier] seq_q={seq_q} n_heads={n_heads} n_kv={n_kv} head_dim={head_dim} -> {name}"
    );
    if slow {
        eprintln!("{msg}  <-- correctness-only fallback; expect ~100x slowdown");
    } else {
        eprintln!("{msg}");
    }
}

/// Paged-aware decode SDP dispatch (P2.2-d).
///
/// Routes every kernel call through the `_paged` symbol family (P2.2-c) with
/// `kv_pool_k/v` pointing at the current FA layer's pre-offset pool slice
/// (Option X reader convention — the kernel does NOT consume `fa_layer_rank`).
///
/// Scheduler / driver call sites (`decode_step_impl`, `fast_batched_verify`,
/// radix-hit `from_radix_hit` path in Phase 2.6+) pick this entry directly and
/// supply paged context.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_decode_sdp_with_paging(
    q_ptr: *const f32,
    _kv_k_bf16: *const u16,
    _kv_v_bf16: *const u16,
    kv_k_f32: *const f32,
    kv_v_f32: *const f32,
    out_ptr: *mut f32,
    sdp_part_out: *mut f32,
    sdp_part_max: *mut f32,
    sdp_part_lse: *mut f32,
    kv_is_bf16: bool,
    seq_q: usize,
    seq_k: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    pos_start: usize,
    kv_pool_k: *const u16,
    kv_pool_v: *const u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
    // Sliding-window length for Gemma 4 SWA layers. 0 = no windowing
    // (causal-only, existing Qwen behavior). > 0 = K/V positions older
    // than `q_pos - window_len + 1` are masked out (logical -INF) by
    // the kernel.
    window_len: i32,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::attention;

    let n_h = n_heads as i32;
    let n_k = n_kv as i32;
    let h_d = head_dim as i32;
    let sk = seq_k as i32;
    let sq = seq_q as i32;
    let ps = pos_start as i32;
    let stride = n_heads * head_dim;

    if kv_is_bf16 {
        // Tier 0: v2 LGRF unified qlen=1..4 kernel (Qwen3.6 FA shape, HD=256,
        // n_q=16, n_kv=2). Covers the paged (radix-attention) path.
        // Shares softmax order across draft (qlen=1) and verify (qlen=2..4) so
        // MTP accept rate is preserved. ~1.3× over v1 chunked from K/V prefetch
        // + doubleGRF-packed qhpt. Power-of-2 cs ∈ {128,256,512,1024} matches
        // v2's dispatch table and keeps chunk_num ≤ 64.
        let mut used_multiq = false;
        // Which dispatch tier actually served this call. 0=Tier0 v2_lgrf,
        // 1=Tier1 v1 chunked, 2=Tier2 micro-batched v2_lgrf, 3=per-token loop,
        // 4=Tier3 scalar fallback. Reported below — see `fa_tier_report`.
        let mut fa_tier: u8 = u8::MAX;
        // Shapes the Tier-2 micro-batched v2_lgrf path below serves.
        let tier2_shape = (n_heads == 16 && n_kv == 2 && (head_dim == 256 || head_dim == 512))
            || (n_heads == 24 && n_kv == 4 && head_dim == 256)
            || (n_heads == 32 && n_kv == 2 && head_dim == 128);
        // A multi-row call whose rows straddle a cs-ladder threshold (e.g. row 0
        // attends 4096 tokens, the last row 4099): one call picks the LAST row's
        // cs, so the earlier rows attend with a different chunk decomposition
        // than their own seq_q=1 decode and the verify row stops matching AR
        // (DSpark 4k first divergence, debug-graph-7 exp-1/exp-2). Such a call
        // goes through Tier 2, which splits its micro-batches at the threshold.
        // HD=512 stays on Tier 0: its Tier-2 qhpt mapping differs from Tier 0's.
        let cs_straddle = tier2_shape && head_dim != 512 && seq_q >= 2 && window_len <= 0
            && v2_lgrf_decode_cs((pos_start + 1) as i32, n_heads, n_kv, head_dim)
                != v2_lgrf_decode_cs((pos_start + seq_q) as i32, n_heads, n_kv, head_dim);
        // Production shapes admitted by Tier 0 v2_lgrf:
        //   (HD=256, n_kv=2): Qwen 3.6 FA — seq_q ∈ [1,4] (plain AR + MTP).
        //   (HD=512, n_kv=2): Gemma 4 FA — seq_q ∈ [1,4] (plain AR + MTP verify).
        //   (HD=256, n_kv=8): Gemma 4 SWA — seq_q ∈ [1,4] (plain AR + MTP verify;
        //                     window_len>0 enables the kernel's per-axis SWA-band
        //                     mask at sdp_decode_multiq_v2_lgrf.cpp:297-324).
        // #668: Gemma 4 FA/SWA now admit seq_q=2..4 (MTP verify) so the fused
        // M-token verify takes the SAME online-softmax kernel as the seq_q=1
        // decode — making row j of the verify bit-identical to the seq_q=1
        // decode of that row (the lossless spec-decode contract, S-024 K-F3/I2).
        // The kernel rejects HD/n_kv combinations outside this set
        // (sdp_decode_multiq_v2_lgrf.cpp:811-819); Rust gate mirrors it.
        let v2_lgrf_eligible =
            seq_q >= 1 && seq_q <= 4 && !cs_straddle
            && (
                (n_heads == 16 && (
                    (n_kv == 2 && head_dim == 256)
                    || (n_kv == 2 && head_dim == 512)
                    || (n_kv == 8 && head_dim == 256)))
                // Qwen3.8-27B FA: 24 Q / 4 KV / HD=256, GQA ratio 6.
                || (n_heads == 24 && n_kv == 4 && head_dim == 256)
                // MiniCPM5 FA: 32 Q / 2 KV / HD=128, GQA ratio 16.
                || (n_heads == 32 && n_kv == 2 && head_dim == 128)
            );
        if v2_lgrf_eligible {
            let attend_len = (pos_start + seq_q) as i32;
            // CS ladder updated 2026-05-28 from FAST sweep
            // (`tq_cs_threshold_sweep` in
            // tests/gpu_turboquant_paged_sdp_ult.rs). The bf16 v2_lgrf
            // dispatch table now includes cs=2048 entries for QLEN=1..4
            // production qhpt (see sycl/sdp_decode_multiq_v2_lgrf.cpp).
            //
            // #1359 cs=4096 top tier. PERF-NEUTRALITY CONTRACT: every
            // attend_len <= 131072 selects EXACTLY the cs it selected before
            // (the old `else { 2048 }` arm is now `else if attend_len <=
            // 131072 { 2048 }`), so dispatch below the old ceiling is
            // bit-identical — same kernel, same qhpt, same cs, same chunk
            // count. The 4096 arm is reachable only at attend_len > 131072,
            // which used to be a hard `chunk_num > 64` decline.
            //
            // cs_max is shape-gated because only the (24,4,HD=256) GQA-6
            // ladder ships cs=4096 dispatch entries
            // (sdp_decode_multiq_v2_lgrf.cpp). Every other admitted shape keeps
            // 2048 past 131072 and therefore keeps declining at the `chunk_num
            // <= 64` check below — byte-identical to today, and notably WITHOUT
            // spending a wasted FFI round-trip into a kernel that would have
            // returned rc=1 for a missing table entry.
            let cs_v2 = v2_lgrf_decode_cs(attend_len, n_heads, n_kv, head_dim);
            // The kernel launches only the IN-WINDOW chunks for SWA layers
            // (window_len > 0): chunks entirely below `attend_len - seq_q -
            // window_len + 1` contribute exp(-FLT_MAX)=0 and are skipped via
            // `chunk_base` (sdp_decode_multiq_v2_lgrf.cpp). So the launched
            // (and phase-2-reduced) chunk count for SWA is bounded by the
            // window, NOT the full context — context-independent. Mirror that
            // here so the kernel's `chunk_num <= 64` guard reflects the LAUNCH
            // count: a windowed SWA layer never exceeds ~ceil(window/cs)+1
            // chunks even at 32K+, where the full-context count would blow past
            // 64 and force the (much slower) per-token fallback.
            let chunk_num = if window_len > 0 {
                let wg_kv_lo_min = attend_len - sq - window_len + 1;
                let chunk_base = if wg_kv_lo_min > 0 { wg_kv_lo_min / cs_v2 } else { 0 };
                (attend_len + cs_v2 - 1) / cs_v2 - chunk_base
            } else {
                (attend_len + cs_v2 - 1) / cs_v2
            };
            if chunk_num <= 64 {
                // qhpt selection by shape:
                //   HD=512  (Gemma 4 FA, AR + MTP verify): qhpt=2 — caps
                //                             doubleGRF live state below ~16 KB
                //                             and divides Q_AXIS=QLEN*8 for all
                //                             QLEN∈[1,4].
                //   HD=256/n_kv=8 (Gemma 4 SWA, AR + MTP verify): qhpt=2 —
                //                             divides Q_AXIS=QLEN*2 for all
                //                             QLEN∈[1,4] (Qwen-style hot-path
                //                             axis mapping).
                //   HD=256/n_kv=2 (Qwen FA):  Qwen's production qhpt mapping
                //                             across QLEN=1..4.
                let qhpt = if head_dim == 512 {
                    2
                } else if n_kv == 8 {
                    2
                } else {
                    match seq_q { 1 => 2, 2 => 4, 3 => 6, 4 => 4, _ => 2 }
                };
                // WP-DK2 GATE2: m=1 MiniCPM5 decode asks (via DK2_GATE_PTR) for
                // the `_gated` entry; rc != 0 launches nothing and the plain
                // entry below runs as at HEAD.
                let gate2_ptr = if seq_q == 1 { DK2_GATE_PTR.with(|c| c.get()) } else { std::ptr::null() };
                let mut rc = 1;
                if !gate2_ptr.is_null() {
                    rc = unsafe {
                        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(
                            q_ptr, out_ptr,
                            sdp_part_out, sdp_part_max, sdp_part_lse,
                            sq, sk, n_h, n_k, h_d, scale, ps,
                            qhpt, cs_v2, cs_v2,
                            kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
                            window_len, gate2_ptr,
                        )
                    };
                    if rc == 0 { DK2_GATE_DONE.with(|c| c.set(true)); }
                }
                if rc != 0 {
                    rc = unsafe {
                        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                            q_ptr, out_ptr,
                            sdp_part_out, sdp_part_max, sdp_part_lse,
                            sq, sk, n_h, n_k, h_d, scale, ps,
                            qhpt, cs_v2, cs_v2,
                            kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
                            window_len,
                        )
                    };
                }
                if rc == 0 { used_multiq = true; fa_tier = 0; }
            }
        }
        // Tier 1: v1 multi-Q chunked (amortizes K/V read across 2-4 queries).
        // Used when v2 LGRF is disabled / shape-ineligible or rc!=0.
        if !used_multiq && !cs_straddle && seq_q >= 2 && seq_q <= 4 {
            let attend_len = (pos_start + seq_q) as i32;
            let cs = if attend_len <= 512 {
                64
            } else {
                std::cmp::max(128, ((attend_len + 63) / 64 + 15) & !15)
            };
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged(
                    q_ptr, out_ptr,
                    sdp_part_out, sdp_part_max, sdp_part_lse,
                    sq, sk, n_h, n_k, h_d, scale, ps, cs,
                    kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
                    window_len,
                )
            };
            if rc == 0 { used_multiq = true; fa_tier = 1; }
        }

        // Tier 2: multi-Q batched attention for seq_q > 4 (chunked
        // prefill). Processes queries in groups of 4 using the v2 LGRF
        // kernel (which handles causal_offset = pos_start internally).
        // Falls through to per-token loop on kernel failure.
        //
        // HD=256 (Qwen 3.6 FA) and HD=512 (Gemma 4 FA, n_kv=2) are both
        // admitted. The HD=512 arm is the flash-attention prefill path that
        // replaces the O(seq_k) oneDNN gather scratch (gemma4 §4e/P5(a)): the
        // v2_lgrf kernel reads paged KV per-block in chunks, never
        // materializing the full seq_k KV. The kernel already supports HD=512
        // n_kv=2 for seq_q<=4 (today's decode/MTP-verify path); here we just
        // micro-batch the prefill chunk's seq_q into groups of 4.
        // GQA-6 (Qwen3.8-27B: n_heads=24, n_kv=4, HD=256) is also admitted.
        // Two independent motivations converged on the identical condition:
        //   - chunked prefill: without it, a tail prefill chunk with
        //     4 < new_len < 64 (skipped by the prefill kernel's
        //     `new_len >= 64` floor) falls to the per-token loop, which
        //     USED to reject heads_per_kv != 8 and then land on the scalar
        //     fallback's hard INT4_MAX_SEQ_LEN=16384 cap -> hard error past
        //     16K context. As of #1359 Part 2 the per-token loop accepts any
        //     heads_per_kv (esimd_attention_int4.cpp), so GQA-6 now has a real
        //     length-unbounded net there; keeping this tier is still the
        //     PERF-correct answer (the per-token path re-reads K/V once per
        //     q_head, i.e. 6x the KV traffic at GQA-6), it is just no longer
        //     the only thing standing between GQA-6 and a hard error.
        //   - DSpark verify: without it, a DSpark `--dspark-block-size 7`
        //     round (seq_q=8) fell through Tier 0 (QLEN<=4 only), Tier 1
        //     (seq_q<=4 only), this tier (16/2 only) and the per-token
        //     loop, landing on the naive Tier-3 scalar
        //     `laiath_gqa_attention_bf16_kv_paged` at ~43 ms/call x 16 FA
        //     layers = ~50% of the whole verify round (vs 338 us/call for
        //     the AR seq_q=1 fast path). Micro-batching seq_q=8 into 2x
        //     QLEN=4 v2_lgrf calls needs NO new SYCL: the (HEADQ=24,
        //     HD=256, NKV=4) ladder already ships QLEN=1..4 x qhpt
        //     {2,4,6,4} x cs {128..2048} (sdp_decode_multiq_v2_lgrf.cpp:1266-1285),
        //     plus the #1359 cs=4096 rows immediately after that block
        //     (same qhpt mapping) which raise the ceiling to 64*4096=262144.
        // MiniCPM5 FA 32/2/HD=128 is in `tier2_shape`: ratio-16 ladder QLEN=1..4
        // x qhpt {2,4,6,4} x cs {128..4096} (sdp_decode_multiq_v2_lgrf.cpp).
        if !used_multiq && (seq_q > 4 || cs_straddle) && tier2_shape {
            let mut all_ok = true;
            let mut qi_off = 0usize;
            while qi_off < seq_q && all_ok {
                let mut batch = (seq_q - qi_off).min(4);
                let batch_pos_start = pos_start + qi_off;
                // Every row of a micro-batch must pick the cs of its own seq_q=1
                // decode: end the batch before a row whose cs differs from the
                // first row's (a ladder threshold falls inside the batch).
                let cs_first = v2_lgrf_decode_cs((batch_pos_start + 1) as i32, n_heads, n_kv, head_dim);
                while batch > 1
                    && v2_lgrf_decode_cs((batch_pos_start + batch) as i32, n_heads, n_kv, head_dim) != cs_first
                {
                    batch -= 1;
                }
                let attend_len = (batch_pos_start + batch) as i32;
                // Same CS ladder as the Tier-0 seq_q=1 decode
                // (`v2_lgrf_decode_cs`, including #1359's shape-gated cs=4096
                // top tier), and uniform over the batch: a batched verify row
                // attends with the chunk decomposition of the seq_q=1 decode of
                // that same row (the lossless spec-decode contract).
                let cs_v2 = v2_lgrf_decode_cs(attend_len, n_heads, n_kv, head_dim);
                let chunk_num = (attend_len + cs_v2 - 1) / cs_v2;
                // Ladder ceiling. GQA-6 now reaches 64*4096 = 262144 (#1359);
                // other shapes still stop at 64*2048 = 131072. Past its own
                // ceiling a shape bails here. GQA-6 is no longer stranded when
                // that happens: the per-token Tier-3 fallback below accepts
                // arbitrary heads_per_kv as of #1359 Part 2, so the landing is
                // the (slow but length-unbounded) chunked per-token path rather
                // than the scalar path's INT4_MAX_SEQ_LEN=16384 wall.
                if chunk_num > 64 { all_ok = false; break; }
                // qhpt selection. Q_AXIS = batch * (n_heads/n_kv):
                //   16/2 -> batch*8 (8/16/24/32); 24/4 -> batch*6 (6/12/18/24).
                // qhpt must divide Q_AXIS (kernel static_assert,
                // sdp_decode_multiq_v2_lgrf.cpp:85) AND match a dispatch-table
                // entry, else the kernel returns rc!=0 and the loop falls
                // through to the per-token path below — which for GQA-6 is NOT
                // a safe landing (same INT4_MAX_SEQ_LEN wall as the chunk_num
                // note above), so its table coverage must stay exhaustive.
                //   HD=256, (16,2) Qwen 3.6: unchanged production mapping.
                //   HD=256, (24,4) GQA-6: same mapping; qhpt {2,4,6,4} divide
                //     Q_AXIS {6,12,18,24}, and the ratio-6 dispatch table has
                //     all four at every cs in the ladder above
                //     (sdp_decode_multiq_v2_lgrf.cpp:1266-1285).
                //   HD=512 (Gemma4 FA): qhpt capped <=4 (doubleGRF register
                //     pressure at HD=512). Dispatch entries (cpp:1067-1121):
                //       batch=1 Q_AXIS=8  -> qhpt {1,2,4}, use 2
                //       batch=2 Q_AXIS=16 -> qhpt {2,4},   use 4
                //       batch=3 Q_AXIS=24 -> qhpt {2,3},   use 3 (no (512,3,4))
                //       batch=4 Q_AXIS=32 -> qhpt {2,4},   use 4
                let qhpt = if head_dim == 512 {
                    match batch { 1 => 2, 2 => 4, 3 => 3, 4 => 4, _ => 2 }
                } else {
                    // Shared by 16/2 and 24/4 at HD=256: {2,4,6,4} divides both
                    // batch*8 (2|8, 4|16, 6|24, 4|32) and batch*6 (2|6, 4|12,
                    // 6|18, 4|24), and both have matching dispatch entries.
                    match batch { 1 => 2, 2 => 4, 3 => 6, 4 => 4, _ => 2 }
                };
                let qi = unsafe { q_ptr.offset((qi_off * stride) as isize) };
                let oi = unsafe { out_ptr.offset((qi_off * stride) as isize) };
                let rc = unsafe {
                    attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                        qi, oi,
                        sdp_part_out, sdp_part_max, sdp_part_lse,
                        batch as i32, sk, n_h, n_k, h_d, scale, batch_pos_start as i32,
                        qhpt, cs_v2, cs_v2,
                        kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
                        window_len,
                    )
                };
                if rc != 0 { all_ok = false; break; }
                qi_off += batch;
            }
            if all_ok { used_multiq = true; fa_tier = 2; }
        }

        if !used_multiq {
            fa_tier = 3;
            for i in 0..seq_q {
                let abs_pos = (pos_start + i) as i32;
                let attend_len = abs_pos + 1;
                let qi = unsafe { q_ptr.offset((i * stride) as isize) };
                let oi = unsafe { out_ptr.offset((i * stride) as isize) };

                let rc = if attend_len <= 512 {
                    unsafe {
                        attention::laiath_esimd_gqa_attention_bf16_kv_decode_paged(
                            qi, oi,
                            1, attend_len, n_h, n_k, h_d, scale, abs_pos,
                            kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
                            window_len,
                        )
                    }
                } else {
                    let cs = std::cmp::max(128, ((attend_len + 63) / 64 + 15) & !15);
                    unsafe {
                        attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(
                            qi, oi,
                            sdp_part_out, sdp_part_max, sdp_part_lse,
                            1, attend_len, n_h, n_k, h_d, scale, abs_pos, cs,
                            kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
                            window_len,
                        )
                    }
                };

                if rc != 0 {
                    // Tier 3: scalar bf16 KV fallback (all tokens at once).
                    fa_tier = 4;
                    let rc2 = unsafe {
                        attention::laiath_gqa_attention_bf16_kv_paged(
                            q_ptr, out_ptr,
                            sq, sk, n_h, n_k, h_d, scale, ps,
                            kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
                            window_len,
                        )
                    };
                    if rc2 != 0 {
                        // Carry the shape/length that actually failed. The
                        // bare message used to be the only signal for the
                        // `attend_len > 64*2048` ladder cliff documented at
                        // the Tier-2 `chunk_num > 64` bail above, which cost
                        // a full debugging session to localize.
                        //
                        // #1359: that specific cliff no longer reaches here
                        // for GQA-6. Its ladder ceiling moved to 64*4096, and
                        // past even that the per-token tier above now accepts
                        // any heads_per_kv, so a long-context GQA-6 call lands
                        // there (slowly) instead of falling through to this
                        // scalar path. Shapes WITHOUT a cs=4096 row still stop
                        // at 64*2048. So `attend_len` in this message is no
                        // longer self-explaining — read it together with
                        // `n_heads`/`n_kv` to know which ceiling was crossed,
                        // and note the likelier causes now are the scalar
                        // path's own INT4_MAX_SEQ_LEN=16384 cap or a shape
                        // (head_dim / GQA ratio) no tier admits at all.
                        return Err(anyhow::anyhow!(
                            "FA decode SDP bf16 failed (all tiers declined: seq_q={seq_q} \
                             seq_k={seq_k} pos_start={pos_start} attend_len={} n_heads={n_heads} \
                             n_kv={n_kv} head_dim={head_dim} window_len={window_len})",
                            pos_start + seq_q,
                        ));
                    }
                    break;
                }
            }
        }
        fa_tier_report(fa_tier, seq_q, n_heads, n_kv, head_dim);
    } else {
        // f32 KV: paged not supported (f32 path is dead on the serving path
        // under BF16_ACT=1; kept for non-hot legacy callers that pass
        // `kv_is_bf16=false`). Ignore paged params in this branch.
        let _ = (kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank);
        let rc = unsafe {
            attention::laiath_gqa_attention(
                q_ptr, kv_k_f32, kv_v_f32, out_ptr,
                sq, sk, n_h, n_k, h_d, scale, ps,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("FA decode SDP f32 failed"));
        }
    }

    Ok(())
}

/// Shapes whose v2_lgrf dispatch table ships cs=4096 rows (ceiling 64*4096 =
/// 262144): Qwen3.8 24/4/HD=256 (#1359) and MiniCPM5 32/2/HD=128
/// (sdp_decode_multiq_v2_lgrf.cpp). Every other shape tops out at cs=2048.
#[inline]
pub(crate) fn v2_lgrf_cs4096_shape(n_heads: usize, n_kv: usize, head_dim: usize) -> bool {
    (n_heads == 24 && n_kv == 4 && head_dim == 256)
        || (n_heads == 32 && n_kv == 2 && head_dim == 128)
}

/// Tier-0 v2_lgrf chunk size of the seq=1 decode SDP for `attend_len`
/// (`fa_decode_sdp_with_paging`). Shared with the R2R N-session decode-order
/// SDP so a batched row picks the cs its own solo decode picks.
#[inline]
pub(crate) fn v2_lgrf_decode_cs(attend_len: i32, n_heads: usize, n_kv: usize, head_dim: usize) -> i32 {
    let cs_max = if v2_lgrf_cs4096_shape(n_heads, n_kv, head_dim) { 4096 } else { 2048 };
    if attend_len <= 4096 { 128 }
    else if attend_len <= 8192 { 256 }
    else if attend_len <= 24000 { 512 }
    else if attend_len <= 48000 { 1024 }
    else if attend_len <= 131072 { 2048 }
    else { cs_max }
}

/// Shapes the R2R N-session decode-order SDP serves: the Tier-0 seq_q=1 shapes
/// of `fa_decode_sdp_with_paging` whose qhpt is 2 at HD=256 (Qwen3.6 16/2,
/// Qwen3.8 24/4).
#[inline]
pub(crate) fn decode_order_sdp_shape_ok(n_heads: usize, n_kv: usize, head_dim: usize) -> bool {
    head_dim == 256 && ((n_heads == 16 && n_kv == 2) || (n_heads == 24 && n_kv == 4))
}

/// Per-session tier split of the N-session decode-order SDP. `cs[i] > 0` is the
/// Tier-0 v2_lgrf cs, `cs[i] < 0` is `-(Tier-3 chunked_paged cs)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DecodeOrderSdpSplit {
    pub cs: Vec<i32>,
    pub max_chunk_t0: i32,
    pub max_chunk_t3: i32,
}

/// Pure tier choice + cs of `decode_order_sdp_nsess`: the same choice as the
/// seq_q=1 solo decode (`fa_decode_sdp_with_paging`): Tier 0 v2_lgrf when its
/// chunk count is <= 64, else the Tier-3 per-token chunked_paged kernel with
/// its own cs formula (attend_len > 64*128 > 512 there, so the solo call never
/// takes `_decode_paged`).
pub(crate) fn decode_order_sdp_split(
    attend_lens: &[i32],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    part_session_stride: usize,
) -> anyhow::Result<DecodeOrderSdpSplit> {
    let mut cs_arr = vec![0i32; attend_lens.len()];
    let mut max_chunk_t0 = 0i32;
    let mut max_chunk_t3 = 0i32;
    for (i, &attend_len) in attend_lens.iter().enumerate() {
        if attend_len <= 0 {
            return Err(anyhow::anyhow!(
                "decode_order_sdp_nsess: session {i} attend_len={attend_len}"));
        }
        let cs0 = v2_lgrf_decode_cs(attend_len, n_heads, n_kv, head_dim);
        let chunk0 = (attend_len + cs0 - 1) / cs0;
        if chunk0 <= 64 {
            max_chunk_t0 = max_chunk_t0.max(chunk0);
            cs_arr[i] = cs0;
        } else {
            let cs3 = std::cmp::max(128, ((attend_len + 63) / 64 + 15) & !15);
            let chunk3 = (attend_len + cs3 - 1) / cs3;
            if chunk3 > 64 {
                return Err(anyhow::anyhow!(
                    "decode_order_sdp_nsess: session {i} attend_len={attend_len} Tier-3 cs={cs3} \
                     chunk_num={chunk3} > 64"));
            }
            max_chunk_t3 = max_chunk_t3.max(chunk3);
            cs_arr[i] = -cs3;
        }
    }
    let max_chunk_num = max_chunk_t0.max(max_chunk_t3);
    if (max_chunk_num as i64) * (n_heads as i64) > part_session_stride as i64 {
        return Err(anyhow::anyhow!(
            "decode_order_sdp_nsess: part_* bound exceeded (max_chunk_num={max_chunk_num} \
             n_heads={n_heads} part_session_stride={part_session_stride})"));
    }
    Ok(DecodeOrderSdpSplit { cs: cs_arr, max_chunk_t0, max_chunk_t3 })
}

/// R2R batch-invariance fix: N-session SDP for the batched AR
/// decode in the seq=1 decode order. Session i's `fa_out` row is bit-equal to
/// `fa_decode_sdp_with_paging` (seq_q=1) on session i alone, for both tiers
/// that solo call takes: Tier 0 (v2_lgrf, chunk count <= 64 at
/// `v2_lgrf_decode_cs`) and Tier 3 (chunked_paged past that range, FIX1). At
/// most one phase-1 + phase-2 launch pair per tier group, never per session;
/// own block table, no shared-prefix cascade. Any decline is an Err (no
/// per-session fallback).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_order_sdp_nsess(
    buf: &mut ScratchBuffers,
    q_ptr: *const f32,
    out_ptr: *mut f32,
    sessions: &[CascadeTailSession],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    part_session_stride: i32,
    page_size: i32,
    fa_idx: usize,
) -> Result<(), anyhow::Error> {
    let n = sessions.len();
    if n == 0 || n > buf.cascade_part_regions || n > buf.cascade_tail_attend.len() {
        return Err(anyhow::anyhow!(
            "decode_order_sdp_nsess: n={n} exceeds part regions {} / ptr arrays {}",
            buf.cascade_part_regions, buf.cascade_tail_attend.len()));
    }
    let attend_arr: Vec<i32> = sessions.iter().map(|s| s.attend_len).collect();
    let split = decode_order_sdp_split(
        &attend_arr, n_heads, n_kv, head_dim, part_session_stride.max(0) as usize)
        .map_err(|e| anyhow::anyhow!("{e} (fa_idx={fa_idx})"))?;
    sdp_nsess_launch(
        buf, q_ptr, out_ptr, sessions, &split, n_heads, n_kv, head_dim, scale,
        part_session_stride, page_size, fa_idx, /*rows_per_group*/ 1)
}

/// Pure capacity rule of the N-session SDP launch over `n_p` (pseudo-)sessions
/// (C-VOSDP 4, DA-35): every pointer/attend/cs array holds `n_p` entries and
/// the part buffers hold `n_p * part_session_stride` slots (`out`: times
/// `head_dim`). A short scratch is an Err, never a clamp (N is never capped).
/// `array_len` = the shortest of the five `cascade_tail_*` arrays,
/// `part_max_lse_len` = the shorter of `sdp_part_max` / `sdp_part_lse`.
pub(crate) fn vosdp_capacity(
    n_p: usize,
    part_session_stride: usize,
    head_dim: usize,
    array_len: usize,
    part_out_len: usize,
    part_max_lse_len: usize,
) -> Result<(), String> {
    let slots = n_p.saturating_mul(part_session_stride);
    if n_p == 0 {
        return Err("sdp_nsess: zero (pseudo-)sessions".to_string());
    }
    if n_p > array_len {
        return Err(format!(
            "sdp_nsess: n_p={n_p} exceeds the cascade_tail pointer arrays ({array_len} entries)"));
    }
    if slots > part_max_lse_len {
        return Err(format!(
            "sdp_nsess: n_p={n_p} * part_session_stride={part_session_stride} = {slots} \
             exceeds sdp_part_max/lse ({part_max_lse_len} slots)"));
    }
    if slots.saturating_mul(head_dim) > part_out_len {
        return Err(format!(
            "sdp_nsess: n_p={n_p} * part_session_stride={part_session_stride} * head_dim={head_dim} \
             exceeds sdp_part_out ({part_out_len} slots)"));
    }
    Ok(())
}

/// `vosdp_capacity` over a live scratch (the launch check and the verify
/// scratch realloc key share it).
#[cfg(feature = "sycl")]
pub(crate) fn scratch_vosdp_capacity(
    buf: &ScratchBuffers,
    n_p: usize,
    part_session_stride: usize,
    head_dim: usize,
) -> Result<(), String> {
    let array_len = buf.cascade_tail_k_ptrs.len()
        .min(buf.cascade_tail_v_ptrs.len())
        .min(buf.cascade_tail_bt_ptrs.len())
        .min(buf.cascade_tail_attend.len())
        .min(buf.cascade_tail_chunkn.len());
    vosdp_capacity(
        n_p, part_session_stride, head_dim, array_len,
        buf.sdp_part_out.len(), buf.sdp_part_max.len().min(buf.sdp_part_lse.len()))
}

/// Marshalling + the (at most two) launches of the N-session SDP over
/// `sessions` with the signed cs of `split`: one Tier-0 `v2_lgrf_paged_nsess`
/// launch and one Tier-3 `chunked_paged_nsess` launch when such rows exist,
/// never per session. Session p keeps part_* region p and `out` row p.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdp_nsess_launch(
    buf: &mut ScratchBuffers,
    q_ptr: *const f32,
    out_ptr: *mut f32,
    sessions: &[CascadeTailSession],
    split: &DecodeOrderSdpSplit,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    part_session_stride: i32,
    page_size: i32,
    fa_idx: usize,
    rows_per_group: usize,
) -> Result<(), anyhow::Error> {
    let n = sessions.len();
    if split.cs.len() != n {
        return Err(anyhow::anyhow!(
            "sdp_nsess_launch: cs rows {} != sessions {n} (fa_idx={fa_idx})", split.cs.len()));
    }
    scratch_vosdp_capacity(buf, n, part_session_stride.max(0) as usize, head_dim)
        .map_err(|e| anyhow::anyhow!("{e} (fa_idx={fa_idx})"))?;
    let mut k_ptrs = vec![0u64; n];
    let mut v_ptrs = vec![0u64; n];
    let mut bt_ptrs = vec![0u64; n];
    let mut attend_arr = vec![0i32; n];
    // Signed per-session cs, shared by both kernels: > 0 = Tier-0 v2_lgrf cs
    // (served by the v2_lgrf nsess kernel), < 0 = -(Tier-3 chunked_paged cs)
    // (served by the chunked_paged nsess kernel). Each kernel skips the other
    // tier's sessions, so session i keeps part_* region i and fa_out row i.
    for (i, s) in sessions.iter().enumerate() {
        k_ptrs[i] = s.k_ptr;
        v_ptrs[i] = s.v_ptr;
        bt_ptrs[i] = s.bt_ptr;
        attend_arr[i] = s.attend_len;
    }
    buf.cascade_tail_k_ptrs.copy_from_host(&k_ptrs)?;
    buf.cascade_tail_v_ptrs.copy_from_host(&v_ptrs)?;
    buf.cascade_tail_bt_ptrs.copy_from_host(&bt_ptrs)?;
    buf.cascade_tail_attend.copy_from_host(&attend_arr)?;
    // The chunk-count array of the cascade tail carries the signed per-session cs here.
    buf.cascade_tail_chunkn.copy_from_host(&split.cs)?;
    // Grouped-rows form: R = rows_per_group only when every group of R rows shares
    // k/v/bt pointers and cs and n % R == 0, else 1 (bitwise equal to the old call).
    let r_eff: i32 = {
        let r = rows_per_group;
        if (2..=4).contains(&r) && n % r == 0 {
            let shared = (0..n / r).all(|g| {
                let lead = g * r;
                (1..r).all(|j| {
                    let s = &sessions[lead + j];
                    let l = &sessions[lead];
                    s.k_ptr == l.k_ptr && s.v_ptr == l.v_ptr && s.bt_ptr == l.bt_ptr
                        && split.cs[lead + j] == split.cs[lead]
                })
            });
            if shared { r as i32 } else { 1 }
        } else {
            1
        }
    };
    let (kp, vp, bp) = (
        buf.cascade_tail_k_ptrs.as_ptr() as *const u64,
        buf.cascade_tail_v_ptrs.as_ptr() as *const u64,
        buf.cascade_tail_bt_ptrs.as_ptr() as *const u64);
    let (ap, cp) = (buf.cascade_tail_attend.as_ptr(), buf.cascade_tail_chunkn.as_ptr());
    sdp_nsess_launch_dev(
        buf, q_ptr, out_ptr, kp, vp, bp, ap, cp,
        n, split.max_chunk_t0, split.max_chunk_t3, r_eff,
        n_heads, n_kv, head_dim, scale, part_session_stride, page_size, fa_idx)
}

/// Launch half of [`sdp_nsess_launch`] over device-resident pointer / attend / cs arrays of
/// `n` entries (WP-S1p16: the batched rotated path keeps them in its per-verify buffers).
/// Part-buffer capacity is checked here with `array_len = n`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdp_nsess_launch_dev(
    buf: &mut ScratchBuffers,
    q_ptr: *const f32,
    out_ptr: *mut f32,
    k_ptrs: *const u64,
    v_ptrs: *const u64,
    bt_ptrs: *const u64,
    attend: *const i32,
    cs: *const i32,
    n: usize,
    max_chunk_t0: i32,
    max_chunk_t3: i32,
    r_eff: i32,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    part_session_stride: i32,
    page_size: i32,
    fa_idx: usize,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::attention as kattn;
    vosdp_capacity(
        n, part_session_stride.max(0) as usize, head_dim, n,
        buf.sdp_part_out.len(), buf.sdp_part_max.len().min(buf.sdp_part_lse.len()))
        .map_err(|e| anyhow::anyhow!("{e} (fa_idx={fa_idx})"))?;
    // At most one launch pair per tier group (never per session).
    if max_chunk_t0 > 0 {
        let rc = unsafe {
            kattn::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows(
                q_ptr, out_ptr,
                buf.sdp_part_out.as_mut_ptr(), buf.sdp_part_max.as_mut_ptr(), buf.sdp_part_lse.as_mut_ptr(),
                part_session_stride,
                n as i32, n_heads as i32, n_kv as i32, head_dim as i32,
                scale, r_eff, max_chunk_t0,
                k_ptrs as *const *const u16,
                v_ptrs as *const *const u16,
                bt_ptrs as *const *const i32,
                attend,
                cs,
                page_size,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "decode_order_sdp_nsess Tier-0 rc={rc} (n={n} max_chunk_num={max_chunk_t0} fa_idx={fa_idx})"));
        }
    }
    if max_chunk_t3 > 0 {
        let rc = unsafe {
            kattn::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess(
                q_ptr, out_ptr,
                buf.sdp_part_out.as_mut_ptr(), buf.sdp_part_max.as_mut_ptr(), buf.sdp_part_lse.as_mut_ptr(),
                part_session_stride,
                n as i32, n_heads as i32, n_kv as i32, head_dim as i32,
                scale, max_chunk_t3,
                k_ptrs as *const *const u16,
                v_ptrs as *const *const u16,
                bt_ptrs as *const *const i32,
                attend,
                cs,
                page_size,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "decode_order_sdp_nsess Tier-3 rc={rc} (n={n} max_chunk_num={max_chunk_t3} fa_idx={fa_idx})"));
        }
    }
    Ok(())
}

/// Pure tier split of the fused verify SDP over n*m pseudo-sessions (C-VOSDP 3
/// as amended): bit-equal to solo verify `fa_decode_sdp_with_paging(seq_q = m)`.
/// Pseudo order p = i*m + j. Tier 0 runs 4-row batches from row 0 with ONE cs
/// per batch (`v2_lgrf_decode_cs` of the batch-end attend, `pos_i + min(4b+4, m)`).
/// Past the Tier-0 ceiling (some batch with ceil(e_b / cs_b) > 64): m = 1 ->
/// the row gets -cs3(attend); m > 4 -> every row of the session -cs3
/// (all-or-nothing, also when an earlier batch fits); m in 2..=4 -> Err (solo
/// takes Tier-1 multiq_chunked_paged, no nsess form; unreachable behind
/// `dspine_verify_ctx_gate`).
pub(crate) fn verify_order_sdp_split(
    pos: &[usize],
    m: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    part_session_stride: usize,
) -> anyhow::Result<DecodeOrderSdpSplit> {
    if m == 0 {
        return Err(anyhow::anyhow!("verify_order_sdp_split: m == 0"));
    }
    let mut cs_arr = vec![0i32; pos.len() * m];
    let mut max_chunk_t0 = 0i32;
    let mut max_chunk_t3 = 0i32;
    for (i, &p) in pos.iter().enumerate() {
        let n_batches = (m + 3) / 4;
        let mut batch_cs: Vec<i32> = Vec::with_capacity(n_batches);
        let mut fits = true;
        for b in 0..n_batches {
            let e_b = p + (4 * b + 4).min(m);
            if e_b > i32::MAX as usize {
                return Err(anyhow::anyhow!(
                    "verify_order_sdp_split: session {i} attend {e_b} overflows i32"));
            }
            let cs_b = v2_lgrf_decode_cs(e_b as i32, n_heads, n_kv, head_dim);
            if (e_b as i32 + cs_b - 1) / cs_b > 64 {
                fits = false;
                break;
            }
            batch_cs.push(cs_b);
        }
        if fits {
            for j in 0..m {
                let attend = (p + j + 1) as i32;
                let cs_b = batch_cs[j / 4];
                cs_arr[i * m + j] = cs_b;
                max_chunk_t0 = max_chunk_t0.max((attend + cs_b - 1) / cs_b);
            }
        } else {
            if (2..=4).contains(&m) {
                return Err(anyhow::anyhow!(
                    "verify_order_sdp_split: session {i} pos={p} m={m} is past the Tier-0 chunk \
                     ceiling and solo verify takes Tier-1 multiq_chunked_paged (no nsess form); \
                     refused at init by dspine_verify_ctx_gate (--max-ctx / --dspine-width >= 5)"));
            }
            for j in 0..m {
                let attend = (p + j + 1) as i32;
                let cs3 = std::cmp::max(128, ((attend + 63) / 64 + 15) & !15);
                let chunk3 = (attend + cs3 - 1) / cs3;
                if chunk3 > 64 {
                    return Err(anyhow::anyhow!(
                        "verify_order_sdp_split: session {i} row {j} attend_len={attend} Tier-3 \
                         cs={cs3} chunk_num={chunk3} > 64"));
                }
                max_chunk_t3 = max_chunk_t3.max(chunk3);
                cs_arr[i * m + j] = -cs3;
            }
        }
    }
    let max_chunk_num = max_chunk_t0.max(max_chunk_t3);
    if (max_chunk_num as i64) * (n_heads as i64) > part_session_stride as i64 {
        return Err(anyhow::anyhow!(
            "verify_order_sdp_split: part_* bound exceeded (max_chunk_num={max_chunk_num} \
             n_heads={n_heads} part_session_stride={part_session_stride})"));
    }
    Ok(DecodeOrderSdpSplit { cs: cs_arr, max_chunk_t0, max_chunk_t3 })
}

/// Fused verify SDP for the RowInvariantMultiM batch path: ONE phase-1 + phase-2
/// launch pair per tier group over the n*m pseudo-sessions `sessions` (p = i*m + j,
/// attend = pos_i + j + 1), bit-equal per row to solo verify (C-VOSDP). Every Err
/// propagates: no DPAS-tail, per-session or solo fallback.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_order_sdp_nsess(
    buf: &mut ScratchBuffers,
    q_ptr: *const f32,
    out_ptr: *mut f32,
    sessions: &[CascadeTailSession],
    pos: &[usize],
    m: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f32,
    part_session_stride: i32,
    page_size: i32,
    fa_idx: usize,
) -> Result<(), anyhow::Error> {
    if sessions.len() != pos.len() * m {
        return Err(anyhow::anyhow!(
            "verify_order_sdp_nsess: {} pseudo-sessions != {} sessions * m={m} (fa_idx={fa_idx})",
            sessions.len(), pos.len()));
    }
    let split = verify_order_sdp_split(
        pos, m, n_heads, n_kv, head_dim, part_session_stride.max(0) as usize)
        .map_err(|e| anyhow::anyhow!("{e} (fa_idx={fa_idx})"))?;
    let rows_per_group = if (1..=4).contains(&m) { m } else { 1 };
    sdp_nsess_launch(
        buf, q_ptr, out_ptr, sessions, &split, n_heads, n_kv, head_dim, scale,
        part_session_stride, page_size, fa_idx, rows_per_group)
}

/// Host plan of the ragged-M fused verify SDP (WP-S1p16): everything the launch needs that
/// depends only on `pos` and `ms` (layer-invariant), so a caller computes it once per verify.
/// `attend[p] = pos_i + j + 1` (session-major, p = sum(ms[..i]) + j); `split.cs` is the
/// per-session `verify_order_sdp_split(&[pos_i], ms[i])` concatenated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RaggedSdpPlan {
    pub split: DecodeOrderSdpSplit,
    pub attend: Vec<i32>,
    pub r_eff: i32,
}

/// Plan of the ragged-M form of [`verify_order_sdp_nsess`] (WP-S1q2b): session
/// `i` contributes `ms[i]` consecutive pseudo-sessions. Every Err propagates; no fallback.
pub(crate) fn verify_order_sdp_ragged_plan(
    pos: &[usize],
    ms: &[usize],
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    part_session_stride: usize,
) -> anyhow::Result<RaggedSdpPlan> {
    if pos.len() != ms.len() {
        return Err(anyhow::anyhow!(
            "verify_order_sdp_ragged_plan: {} positions != {} sessions", pos.len(), ms.len()));
    }
    let total: usize = ms.iter().sum();
    let mut cs: Vec<i32> = Vec::with_capacity(total);
    let mut attend: Vec<i32> = Vec::with_capacity(total);
    let mut max_chunk_t0 = 0i32;
    let mut max_chunk_t3 = 0i32;
    for (i, (&p, &m)) in pos.iter().zip(ms.iter()).enumerate() {
        let sp = verify_order_sdp_split(&[p], m, n_heads, n_kv, head_dim, part_session_stride)
            .map_err(|e| anyhow::anyhow!("{e} (session {i})"))?;
        cs.extend_from_slice(&sp.cs);
        max_chunk_t0 = max_chunk_t0.max(sp.max_chunk_t0);
        max_chunk_t3 = max_chunk_t3.max(sp.max_chunk_t3);
        for j in 0..m {
            attend.push((p + j + 1) as i32);
        }
    }
    // Grouped rows: the largest R in {4,3,2} dividing every ms[i]. Groups of R rows are
    // session-major and R divides every ms[i], so a group never crosses a session: its rows
    // always share k/v/bt, and only cs equality can differ. total % R == 0 holds as well.
    let r = [4usize, 3, 2].into_iter()
        .find(|&r| ms.iter().all(|&m| m % r == 0))
        .unwrap_or(1);
    let r_eff: i32 = if r >= 2 && total % r == 0
        && (0..total / r).all(|g| (1..r).all(|j| cs[g * r + j] == cs[g * r]))
    {
        r as i32
    } else {
        1
    };
    Ok(RaggedSdpPlan {
        split: DecodeOrderSdpSplit { cs, max_chunk_t0, max_chunk_t3 },
        attend,
        r_eff,
    })
}

/// Validated FA shapes for the batched/cascade DPAS decode kernel family
/// (`laiath_esimd_cascade_shared_prefix_sdp_lgrf`,
/// `laiath_esimd_cascade_tail_phase1_nsess_lgrf`, and their compile-time
/// dispatch tables in `sdp_cascade_shared_lgrf.cpp`). Only these two
/// `(n_q_heads, n_kv_heads)` pairs at `head_dim == 256` have a validated
/// `MTILE` tiling — an unvalidated shape must fall back to the per-session
/// `fa_decode_sdp_with_paging` path rather than silently mis-tile.
/// See 2026-08-20-qwen38-gqa6-cascade-batch-decode-kernel-design §5.1/§8-3.
#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn cascade_dpas_shape_ok(n_heads: usize, n_kv: usize, head_dim: usize) -> bool {
    head_dim == 256 && ((n_heads == 16 && n_kv == 2) || (n_heads == 24 && n_kv == 4))
}

/// Loud, once-per-call-site warning when a validated cascade-DPAS shape
/// still falls through to the per-session `fa_decode_sdp_with_paging`
/// fallback. For a validated shape this path should be unreachable in
/// steady state (the batched/cascade DPAS kernels should have handled it)
/// — reaching it anyway signals a regression (e.g. a session unexpectedly
/// not bf16-paged) that would otherwise silently degrade performance.
#[cfg(feature = "sycl")]
pub(crate) fn warn_once_cascade_fallback(site: &'static str, n_heads: usize, n_kv: usize, head_dim: usize) {
    if !cascade_dpas_shape_ok(n_heads, n_kv, head_dim) {
        return;
    }
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: std::sync::OnceLock<Mutex<HashSet<&'static str>>> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = seen.lock().unwrap();
    if seen.insert(site) {
        tracing::warn!(
            "[LAIATH][cascade-fallback-regression] {site}: validated cascade-DPAS shape \
             (n_heads={n_heads} n_kv={n_kv} head_dim={head_dim}) fell through to the \
             per-session fa_decode_sdp_with_paging fallback — expected zero steady-state \
             fallback for this shape (see GQA-6 batch/cascade decode design doc §5.3)"
        );
    }
}

/// Per-session device-pointer inputs for the N-session-batched cascade tail
/// phase1 kernel.
#[cfg(feature = "sycl")]
pub(crate) struct CascadeTailSession {
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub bt_ptr: u64,
    pub attend_len: i32,
}

/// Shared array-marshalling + dispatch for
/// `laiath_esimd_cascade_tail_phase1_nsess_lgrf` + per-session
/// `laiath_esimd_cascade_phase2_merge_lgrf`. Lifted out of `verify.rs`
/// (originally hand-rolled per call site) so `batched_decode.rs`'s new AR
/// batched-tail wiring reuses the exact same pointer-array setup instead of
/// a second hand-written copy — the design doc flags a second copy as the
/// most likely source of a new OOB bug.
///
/// `kv_start`/`chunk_base` are 0/0 for the plain "whole sequence as tail"
/// case, or `shared_len`/`chunk_num_shared` when called after the cascade
/// shared-prefix stage. `fa_out_base` is the pooled `[n_sessions*m, n_heads,
/// head_dim]` output buffer; session `i`'s slice starts at row `i*m`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cascade_tail_phase1_nsess_and_merge(
    buf: &mut ScratchBuffers,
    q_ptr: *const f32,
    fa_out_base: *mut f32,
    sessions: &[CascadeTailSession],
    m: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    fa_scale: f32,
    kv_start: i32,
    chunk_base: i32,
    cs_tail: i32,
    part_session_stride: i32,
    fa_idx: usize,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::attention as kattn;
    let n = sessions.len();

    let mut k_ptrs = vec![0u64; n];
    let mut v_ptrs = vec![0u64; n];
    let mut bt_ptrs = vec![0u64; n];
    let mut attend_arr = vec![0i32; n];
    let mut chunkn_arr = vec![0i32; n];
    let mut max_chunk_num = 0usize;
    for (i, s) in sessions.iter().enumerate() {
        let chunk_num_i = ((s.attend_len - kv_start).max(0) as usize).div_ceil(cs_tail as usize);
        if chunk_num_i > max_chunk_num { max_chunk_num = chunk_num_i; }
        k_ptrs[i] = s.k_ptr;
        v_ptrs[i] = s.v_ptr;
        bt_ptrs[i] = s.bt_ptr;
        attend_arr[i] = s.attend_len;
        chunkn_arr[i] = chunk_num_i as i32;
    }

    // §5.6 guard tightening: the true `part_*` OOB bound (design doc §4.3),
    // pre-existing and 2x too loose for GQA-8 too — tighten it here for
    // both validated shapes while this call site is being re-opened.
    let bound = (chunk_base as i64 + max_chunk_num as i64) * (m as i64) * (n_heads as i64);
    if bound > part_session_stride as i64 {
        return Err(anyhow::anyhow!(
            "cascade_tail_phase1_nsess: part_* bound exceeded (chunk_base={chunk_base} \
             max_chunk_num={max_chunk_num} seq_q={m} n_heads={n_heads} \
             part_session_stride={part_session_stride} fa_idx={fa_idx})"
        ));
    }

    buf.cascade_tail_k_ptrs.copy_from_host(&k_ptrs)?;
    buf.cascade_tail_v_ptrs.copy_from_host(&v_ptrs)?;
    buf.cascade_tail_bt_ptrs.copy_from_host(&bt_ptrs)?;
    buf.cascade_tail_attend.copy_from_host(&attend_arr)?;
    buf.cascade_tail_chunkn.copy_from_host(&chunkn_arr)?;

    let part_out = buf.sdp_part_out.as_mut_ptr();
    let part_max = buf.sdp_part_max.as_mut_ptr();
    let part_lse = buf.sdp_part_lse.as_mut_ptr();

    let rc = unsafe {
        kattn::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
            q_ptr,
            part_out, part_max, part_lse,
            part_session_stride,
            n as i32, m as i32, n_heads as i32, n_kv as i32, head_dim as i32,
            fa_scale,
            kv_start, chunk_base, cs_tail, max_chunk_num as i32,
            attend_arr[0], // N=1 scalar attend_len (unused for N>=2)
            buf.cascade_tail_k_ptrs.as_ptr() as *const *const u16,
            buf.cascade_tail_v_ptrs.as_ptr() as *const *const u16,
            buf.cascade_tail_bt_ptrs.as_ptr() as *const *const i32,
            buf.cascade_tail_attend.as_ptr(),
            buf.cascade_tail_chunkn.as_ptr(),
            64,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!(
            "cascade_tail_phase1_nsess_lgrf rc={rc} (n={n} m={m} cs={cs_tail} \
             max_chunk_num={max_chunk_num} fa_idx={fa_idx})"
        ));
    }

    // Phase2: ONE N-session merge launch (S3 KD; was one
    // `laiath_esimd_cascade_phase2_merge_lgrf` per session). Session i merges
    // `chunk_base + chunkn_arr[i]` partials of its region (same per-row math);
    // `cascade_tail_chunkn` already holds chunkn_arr (uploaded above).
    let rc = unsafe {
        kattn::laiath_esimd_cascade_phase2_merge_nsess_lgrf(
            part_out as *const f32, part_max as *const f32, part_lse as *const f32,
            part_session_stride,
            fa_out_base,
            n as i32, m as i32, n_heads as i32, head_dim as i32,
            chunk_base, buf.cascade_tail_chunkn.as_ptr(),
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!(
            "cascade_phase2_merge_nsess rc={rc} (n={n} m={m} chunk_base={chunk_base} \
             max_chunk_num={max_chunk_num} fa_idx={fa_idx})"
        ));
    }
    Ok(())
}

/// Shared-prefix cascade dispatch (`laiath_esimd_cascade_shared_prefix_sdp_lgrf`),
/// with the same §5.6 `part_*` OOB bound check as
/// [`cascade_tail_phase1_nsess_and_merge`]. `shared_k`/`shared_v`/`shared_bt`
/// come from session 0 (the radix-deduped shared prefix maps to identical
/// physical blocks across all sessions in the batch).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cascade_shared_prefix_sdp(
    buf: &mut ScratchBuffers,
    q_ptr: *const f32,
    n_sessions: usize,
    m: usize,
    shared_len: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
    fa_scale: f32,
    cs_shared: usize,
    shared_k: *const u16,
    shared_v: *const u16,
    shared_bt: *const i32,
    part_session_stride: i32,
    fa_idx: usize,
) -> Result<(), anyhow::Error> {
    use laiath_kernels::attention as kattn;

    let chunk_num_shared = shared_len.div_ceil(cs_shared);
    let bound = (chunk_num_shared as i64) * (m as i64) * (n_heads as i64);
    if bound > part_session_stride as i64 {
        return Err(anyhow::anyhow!(
            "cascade_shared_prefix_sdp: part_* bound exceeded (chunk_num_shared={chunk_num_shared} \
             seq_q={m} n_heads={n_heads} part_session_stride={part_session_stride} fa_idx={fa_idx})"
        ));
    }

    let part_out = buf.sdp_part_out.as_mut_ptr();
    let part_max = buf.sdp_part_max.as_mut_ptr();
    let part_lse = buf.sdp_part_lse.as_mut_ptr();
    let rc = unsafe {
        kattn::laiath_esimd_cascade_shared_prefix_sdp_lgrf(
            q_ptr,
            part_out, part_max, part_lse,
            part_session_stride,
            n_sessions as i32, m as i32, shared_len as i32,
            n_heads as i32, n_kv as i32, head_dim as i32,
            fa_scale, cs_shared as i32,
            shared_k, shared_v, shared_bt,
            64, fa_idx as i32,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!(
            "cascade_shared_prefix_sdp rc={rc} (n={n_sessions} m={m} S={shared_len} fa_idx={fa_idx})"
        ));
    }
    Ok(())
}

/// Longest common physical-block prefix across all sessions' `fa_idx`-th
/// block table, floored to a `cs_shared` (and `page_size`) multiple. Shared
/// by `verify.rs`'s MTP cascade eligibility check and (new) `batched_decode.rs`'s
/// AR cascade eligibility check — see design doc §1.3/§5.3.
///
/// `all_bf16_paged` must already be established by the caller (this function
/// does not itself check KV format/paging eligibility).
#[cfg(feature = "sycl")]
pub(crate) fn cascade_common_block_prefix(
    block_tables: &[&Vec<i32>],
    min_pos: usize,
    page_size: usize,
    cs_shared: usize,
) -> usize {
    let n = block_tables.len();
    if n == 0 { return 0; }
    let mut common_blocks = block_tables[0].len();
    for bti in block_tables.iter().skip(1) {
        let lim = common_blocks.min(bti.len());
        let mut k = 0usize;
        while k < lim && block_tables[0][k] == bti[k] { k += 1; }
        common_blocks = k;
        if common_blocks == 0 { break; }
    }
    let common_pos = (common_blocks * page_size).min(min_pos);
    (common_pos / cs_shared) * cs_shared
}

/// B3 guard: is it safe to activate the shared-prefix cascade across these
/// sessions' KV backings? The cascade (`cascade_active` in verify.rs /
/// mtp_qwen.rs) reads session 0's backing for the whole shared range and
/// assumes every co-batched session's backing IS THE SAME underlying
/// allocation (today's engine-wide MTP `shared_fa_kv_backing`). Matching
/// block-table entries across sessions is NOT sufficient proof of that: a
/// per-session-private backing (e.g. DFlash2's
/// `GpuSessionCache::from_session_standalone`) can have trivially-identical
/// (identity) block tables while pointing at entirely different physical
/// buffers, which would make the cascade path silently broadcast session
/// 0's KV data into every other session.
///
/// `ptrs[i]` is session `i`'s raw backing pointer for the FA layer under
/// test (`None` if the session has no backing at all for this layer).
/// Fails closed (returns `false`) on any `None` or any pointer mismatch —
/// never fails open.
pub(crate) fn cascade_backings_shared<T>(ptrs: &[Option<*mut T>]) -> bool {
    match ptrs.first() {
        Some(Some(p0)) => ptrs.iter().all(|p| *p == Some(*p0)),
        _ => false,
    }
}

#[cfg(test)]
mod oproj_grain_route_tests {
    use super::fa_oproj_grain_route;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn fa_oproj_grain_route_table() {
        for m in 2..=32usize {
            assert!(fa_oproj_grain_route(256, m), "g=256 m={m}");
            assert!(!fa_oproj_grain_route(0, m), "g=0 m={m}");
        }
        assert!(!fa_oproj_grain_route(256, 1));
        assert!(fa_oproj_grain_route(0, 33));
        assert!(fa_oproj_grain_route(256, 33));
    }
}

#[cfg(test)]
mod cascade_backings_shared_tests {
    use super::cascade_backings_shared;

    #[test]
    fn shared_backing_across_sessions_activates() {
        // MTP case: all sessions point at the same engine-wide backing.
        let mut buf = [0u16; 4];
        let p = buf.as_mut_ptr();
        let ptrs: Vec<Option<*mut u16>> = vec![Some(p), Some(p), Some(p)];
        assert!(cascade_backings_shared(&ptrs));
    }

    #[test]
    fn private_backings_with_identity_block_tables_disable_cascade() {
        // DFlash2 case: distinct private backings per session (identity
        // block tables would make the old block-id-equality check pass,
        // but the pointers differ) — must fail closed.
        let mut a = [0u16; 4];
        let mut b = [0u16; 4];
        let mut c = [0u16; 4];
        let ptrs: Vec<Option<*mut u16>> = vec![
            Some(a.as_mut_ptr()),
            Some(b.as_mut_ptr()),
            Some(c.as_mut_ptr()),
        ];
        assert!(!cascade_backings_shared(&ptrs));
    }

    #[test]
    fn missing_backing_disables_cascade() {
        let mut buf = [0u16; 4];
        let p = buf.as_mut_ptr();
        let ptrs: Vec<Option<*mut u16>> = vec![Some(p), None];
        assert!(!cascade_backings_shared(&ptrs));
    }

    #[test]
    fn empty_disables_cascade() {
        let ptrs: Vec<Option<*mut u16>> = vec![];
        assert!(!cascade_backings_shared(&ptrs));
    }
}

#[cfg(test)]
mod decode_order_sdp_split_tests {
    use super::{decode_order_sdp_split, vosdp_capacity, verify_order_sdp_split,
                verify_order_sdp_ragged_plan};

    /// WP-S1p16 U1: the plan equals the per-layer arrays and launch args of the old path.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn verify_order_sdp_ragged_plan_rows() {
        let (nh, nkv, hd) = (24usize, 4usize, 256usize);
        let stride = 64 * nh;
        let ms_sets: [&[usize]; 4] = [&[3, 3, 3, 3], &[1, 4, 2], &[1, 1], &[5, 8]];
        let mut cases: Vec<(Vec<usize>, &[usize])> = Vec::new();
        for ms in ms_sets {
            for base in [[200usize, 5000, 70000, 1000], [0, 1, 262_144 + 100, 3]] {
                cases.push((base[..ms.len()].to_vec(), ms));
            }
        }
        // Tier-3-reaching cases whose plans succeed (Tier-3 row has m == 1 or m > 4).
        cases.push((vec![262_144 + 100, 270_000], &[5, 8]));
        cases.push((vec![262_144 + 100, 200], &[1, 8]));
        cases.push((vec![200, 262_144 + 100, 5000], &[8, 1, 5]));
        cases.push((vec![262_144 + 100, 3], &[1, 1]));
        let (mut n_plans, mut n_t3, mut n_neg, mut n_reff) = (0usize, 0usize, 0usize, 0usize);
        for (pos, ms) in cases {
            {
                // Tier-3 rows need m == 1 or m > 4; skip combos the split refuses.
                let plan = match verify_order_sdp_ragged_plan(&pos, ms, nh, nkv, hd, stride) {
                    Ok(p) => p,
                    Err(_) => {
                        assert!(pos.iter().zip(ms).any(|(&p, &m)| p > 262_144 && (2..=4).contains(&m)));
                        continue;
                    }
                };
                let (mut cs, mut t0, mut t3) = (Vec::new(), 0i32, 0i32);
                let mut attend = Vec::new();
                for (&p, &m) in pos.iter().zip(ms) {
                    let sp = verify_order_sdp_split(&[p], m, nh, nkv, hd, stride).unwrap();
                    cs.extend_from_slice(&sp.cs);
                    t0 = t0.max(sp.max_chunk_t0);
                    t3 = t3.max(sp.max_chunk_t3);
                    for j in 0..m { attend.push((p + j + 1) as i32); }
                }
                assert_eq!(plan.split.cs, cs);
                assert_eq!(plan.split.max_chunk_t0, t0);
                assert_eq!(plan.split.max_chunk_t3, t3);
                assert_eq!(plan.attend, attend);
                // Old rule (sdp_nsess_launch) on synthetic sessions with distinct per-session k/v/bt.
                let n = cs.len();
                let mut sess = Vec::new();
                for (i, &m) in ms.iter().enumerate() {
                    for _ in 0..m { sess.push((100 + i as u64, 200 + i as u64, 300 + i as u64)); }
                }
                let r = [4usize, 3, 2].into_iter().find(|&r| ms.iter().all(|&m| m % r == 0)).unwrap_or(1);
                let old: i32 = if (2..=4).contains(&r) && n % r == 0 {
                    let shared = (0..n / r).all(|g| (1..r).all(|j|
                        sess[g * r + j] == sess[g * r] && cs[g * r + j] == cs[g * r]));
                    if shared { r as i32 } else { 1 }
                } else { 1 };
                assert_eq!(plan.r_eff, old, "ms={ms:?} pos={pos:?}");
                n_plans += 1;
                if plan.split.max_chunk_t3 > 0 { n_t3 += 1; }
                if plan.split.cs.iter().any(|&c| c < 0) { n_neg += 1; }
                if plan.r_eff > 1 { n_reff += 1; }
            }
        }
        eprintln!("RAGGEDPLAN plans={n_plans} t3={n_t3} neg_cs={n_neg} reff_gt1={n_reff}");
        assert!(n_t3 >= 3, "too few plans with a Tier-3 row: {n_t3}");
        assert!(n_neg >= 1, "no plan had a negative (Tier-3) cs entry");
        assert!(n_reff >= 1, "no plan had r_eff > 1");
        // Positive control: the plan must follow row order and Tier-3 cs; a plan built with
        // the sessions' pos swapped must differ.
        let a = verify_order_sdp_ragged_plan(&[262_144 + 100, 270_000], &[5, 8], nh, nkv, hd, stride).unwrap();
        let swapped = verify_order_sdp_ragged_plan(&[270_000, 262_144 + 100], &[5, 8], nh, nkv, hd, stride).unwrap();
        assert_ne!(a.split.cs, swapped.split.cs);
        assert_ne!(a.attend, swapped.attend);
    }

    // Literals come from the solo formulas: Tier-0 `v2_lgrf_decode_cs` ladder
    // (128/256/512/1024/2048, then 2048 or 4096 for 24/4) and the Tier-3
    // `max(128, ((len+63)/64 + 15) & !15)` cs.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_order_sdp_split_16_2_boundaries() {
        let s = decode_order_sdp_split(&[200, 131072, 131073, 140000], 16, 2, 256, 256 * 4 * 16).unwrap();
        assert_eq!(s.cs, vec![128, 2048, -2064, -2192]);
        assert_eq!(s.max_chunk_t0, 64);
        assert_eq!(s.max_chunk_t3, 64);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_order_sdp_split_24_4_boundaries() {
        let s = decode_order_sdp_split(&[200, 262144, 262145, 270000], 24, 4, 256, 256 * 4 * 24).unwrap();
        assert_eq!(s.cs, vec![128, 4096, -4112, -4224]);
        assert_eq!(s.max_chunk_t0, 64);
        assert_eq!(s.max_chunk_t3, 64);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_order_sdp_split_single_tier_batches() {
        let t0 = decode_order_sdp_split(&[200, 5000], 16, 2, 256, 256 * 4 * 16).unwrap();
        assert_eq!(t0.max_chunk_t3, 0);
        assert!(t0.max_chunk_t0 > 0);
        let t3 = decode_order_sdp_split(&[140000], 16, 2, 256, 256 * 4 * 16).unwrap();
        assert_eq!(t3.max_chunk_t0, 0);
        assert!(t3.max_chunk_t3 > 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_order_sdp_split_err_paths() {
        assert!(decode_order_sdp_split(&[200, 0], 16, 2, 256, 256 * 4 * 16).is_err());
        // 64-chunk session needs 64 * 16 = 1024 part slots; 1023 must fail.
        assert!(decode_order_sdp_split(&[140000], 16, 2, 256, 64 * 16 - 1).is_err());
        assert!(decode_order_sdp_split(&[140000], 16, 2, 256, 64 * 16).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn verify_order_sdp_split_rows() {
        let stride = 64 * 24;
        // RT-249: pos 4090, m 8 -> batch 0 e = 4094 (cs 128), batch 1 e = 4098 (cs 256).
        let v = verify_order_sdp_split(&[4090], 8, 24, 4, 256, stride).unwrap();
        assert_eq!(v.cs, vec![128, 128, 128, 128, 256, 256, 256, 256]);
        assert_eq!(v.max_chunk_t0, 32); // row 3: attend 4094 / 128
        assert_eq!(v.max_chunk_t3, 0);
        for r in 0..8usize {
            let attend = (4090 + r + 1) as i32;
            let d = decode_order_sdp_split(&[attend], 24, 4, 256, stride).unwrap();
            if r == 4 || r == 5 {
                assert_ne!(v.cs[r], d.cs[0], "row {r}");
            } else {
                assert_eq!(v.cs[r], d.cs[0], "row {r}");
            }
        }
        // Pseudo order p = i*m + j.
        let two = verify_order_sdp_split(&[40, 4090], 8, 24, 4, 256, stride).unwrap();
        assert_eq!(two.cs.len(), 16);
        assert_eq!(&two.cs[..8], &[128; 8]);
        assert_eq!(&two.cs[8..], &v.cs[..]);
        // m sweep at short and 2100 lengths: one cs per batch, all 128 (e_b <= 4096).
        for &m in &[1usize, 4, 5, 8, 16] {
            for &p in &[40usize, 2100] {
                let s = verify_order_sdp_split(&[p], m, 16, 2, 256, 64 * 16).unwrap();
                assert_eq!(s.cs, vec![128; m], "m {m} pos {p}");
                assert_eq!(s.max_chunk_t0, ((p + m + 127) / 128) as i32);
                assert_eq!(s.max_chunk_t3, 0);
            }
        }
        // Past the ceiling at m 8 (24/4: ceiling attend 262144): all rows -cs3.
        let past = verify_order_sdp_split(&[262_144 + 100], 8, 24, 4, 256, stride).unwrap();
        assert!(past.cs.iter().all(|&c| c < 0));
        assert_eq!(past.max_chunk_t0, 0);
        assert!(past.max_chunk_t3 > 0);
        // RT-255: pos 262138 m 8: batch 0 fits (e 262142), batch 1 bails (e 262146).
        let rt255 = verify_order_sdp_split(&[262_138], 8, 24, 4, 256, stride).unwrap();
        assert_eq!(rt255.cs, vec![-4096, -4096, -4096, -4096, -4096, -4096, -4112, -4112]);
        assert_eq!(rt255.max_chunk_t0, 0);
        assert_eq!(rt255.max_chunk_t3, 64);
        // RT-250: m 1 past the ceiling -> -cs3; m 2 and m 4 -> Err naming the init gate.
        let m1 = verify_order_sdp_split(&[262_144], 1, 24, 4, 256, stride).unwrap();
        assert_eq!(m1.cs, vec![-4112]);
        for &m in &[2usize, 4] {
            let e = verify_order_sdp_split(&[262_144], m, 24, 4, 256, stride).unwrap_err();
            assert!(e.to_string().contains("dspine_verify_ctx_gate"), "m {m}: {e}");
        }
        // Chunk bound: 2 chunks * 16 heads = 32 > stride 16.
        assert!(verify_order_sdp_split(&[200], 4, 16, 2, 256, 16).is_err());
        assert!(verify_order_sdp_split(&[200], 4, 16, 2, 256, 32).is_ok());
        // i32 overflow and m == 0 are Errs.
        assert!(verify_order_sdp_split(&[i32::MAX as usize], 1, 24, 4, 256, stride).is_err());
        assert!(verify_order_sdp_split(&[10], 0, 24, 4, 256, stride).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vosdp_capacity_rows() {
        use crate::model::scratch::{sdp_array_len, sdp_part_slots};
        let (nh, hd) = (24usize, 256usize);
        let stride = 64 * nh;
        // n 17 m 16 on the verify scratch sizing (seq_len = m_total = 272).
        let (n, m) = (17usize, 16usize);
        let arr = sdp_array_len(n, n * m, true);
        let slots = sdp_part_slots(n, n * m, nh, true);
        assert_eq!(arr, 272);
        assert!(vosdp_capacity(n * m, stride, hd, arr, slots * hd, slots).is_ok());
        // One short array or part buffer is an Err, never a clamp.
        assert!(vosdp_capacity(n * m, stride, hd, arr - 1, slots * hd, slots).is_err());
        assert!(vosdp_capacity(n * m, stride, hd, arr, slots * hd, slots - 1).is_err());
        assert!(vosdp_capacity(n * m, stride, hd, arr, slots * hd - 1, slots).is_err());
        assert!(vosdp_capacity(0, stride, hd, arr, slots * hd, slots).is_err());
        // A decode-built scratch (arrays n, today's part sizing) fails for m_total > n.
        let d_arr = sdp_array_len(n, n, false);
        let d_slots = sdp_part_slots(n, n, nh, false);
        assert_eq!(d_arr, n);
        assert!(vosdp_capacity(n, stride, hd, d_arr, d_slots * hd, d_slots).is_ok());
        assert!(vosdp_capacity(n * m, stride, hd, d_arr, d_slots * hd, d_slots).is_err());
        // m <= 16: the verify part sizing equals today's; m = 32 grows past it.
        assert_eq!(slots, d_slots);
        assert!(sdp_part_slots(n, n * 32, nh, true) > d_slots);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::decode_order_sdp_shape_ok;
    #[cfg(feature = "sycl")]
    use super::{cascade_common_block_prefix, warn_once_cascade_fallback};

    // Oracle: the shape set is the one named in the fn doc (Qwen3.6 16/2, Qwen3.8 24/4 at HD=256);
    // same literals as `decode_order_sdp_split_tests` above.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22a1_decode_order_sdp_shape_ok_accepts_only_validated_shapes() {
        assert!(decode_order_sdp_shape_ok(16, 2, 256));
        assert!(decode_order_sdp_shape_ok(24, 4, 256));
        assert!(!decode_order_sdp_shape_ok(16, 2, 128));
        assert!(!decode_order_sdp_shape_ok(24, 2, 256));
        assert!(!decode_order_sdp_shape_ok(8, 8, 256));
    }

    // Unvalidated shape returns before the process-global SEEN set is touched (W2-GLOBAL).
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22a1_warn_once_cascade_fallback_unvalidated_shape_returns() {
        warn_once_cascade_fallback("wp22a1_site", 8, 8, 128);
        warn_once_cascade_fallback("wp22a1_site", 16, 2, 128);
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22a1_cascade_common_block_prefix_floors_to_cs_shared() {
        // Oracle: floor(min(common_blocks*page_size, min_pos) / cs_shared) * cs_shared by construction.
        let empty: [&Vec<i32>; 0] = [];
        assert_eq!(cascade_common_block_prefix(&empty, 100, 16, 32), 0);
        let a = vec![1, 2, 3, 4];
        assert_eq!(cascade_common_block_prefix(&[&a], 100, 16, 32), 64);
        let b = vec![1, 2, 3, 9];
        assert_eq!(cascade_common_block_prefix(&[&a, &b], 100, 16, 32), 32);
        let c = vec![6, 2, 3, 4];
        assert_eq!(cascade_common_block_prefix(&[&a, &c], 100, 16, 32), 0);
        assert_eq!(cascade_common_block_prefix(&[&a, &a], 20, 16, 32), 0);
        let d = vec![1, 2];
        assert_eq!(cascade_common_block_prefix(&[&a, &d], 100, 16, 32), 32);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::{decode_order_sdp_split, v2_lgrf_decode_cs};
    #[cfg(feature = "sycl")]
    use super::cascade_dpas_shape_ok;

    // Oracle: the cs ladder of `v2_lgrf_decode_cs` fixes each boundary by construction.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28f1_v2_lgrf_decode_cs_ladder_and_cs_max() {
        assert_eq!(v2_lgrf_decode_cs(4096, 16, 2, 256), 128);
        assert_eq!(v2_lgrf_decode_cs(4097, 16, 2, 256), 256);
        assert_eq!(v2_lgrf_decode_cs(8192, 16, 2, 256), 256);
        assert_eq!(v2_lgrf_decode_cs(8193, 16, 2, 256), 512);
        assert_eq!(v2_lgrf_decode_cs(24000, 16, 2, 256), 512);
        assert_eq!(v2_lgrf_decode_cs(24001, 16, 2, 256), 1024);
        assert_eq!(v2_lgrf_decode_cs(48000, 16, 2, 256), 1024);
        assert_eq!(v2_lgrf_decode_cs(48001, 16, 2, 256), 2048);
        assert_eq!(v2_lgrf_decode_cs(131072, 16, 2, 256), 2048);
        assert_eq!(v2_lgrf_decode_cs(131073, 16, 2, 256), 2048);
        assert_eq!(v2_lgrf_decode_cs(131073, 24, 4, 256), 4096);
        assert_eq!(v2_lgrf_decode_cs(131073, 24, 4, 128), 2048);
    }

    // Oracle: Tier-3 cs = max(128, round-up-16(ceil(len/64))) = 2192 for len 140000 (hand-computed).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28f1_decode_order_sdp_split_tiers_and_errors() {
        let r = decode_order_sdp_split(&[100, 140000], 16, 2, 256, 64 * 16).unwrap();
        assert_eq!(r.cs, vec![128, -2192]);
        assert_eq!(r.max_chunk_t0, 1);
        assert_eq!(r.max_chunk_t3, 64);
        // non-positive attend_len is rejected
        assert!(decode_order_sdp_split(&[100, 0], 16, 2, 256, 1024).is_err());
        assert!(decode_order_sdp_split(&[-5], 16, 2, 256, 1024).is_err());
        // part_* bound: chunk 1 * 16 heads vs stride 15 (err) and 16 (ok)
        assert!(decode_order_sdp_split(&[100], 16, 2, 256, 15).is_err());
        assert!(decode_order_sdp_split(&[100], 16, 2, 256, 16).is_ok());
    }

    // Oracle: same shape set as the fn doc (16/2, 24/4 at HD=256).
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28f1_cascade_dpas_shape_ok_accepts_only_validated_shapes() {
        assert!(cascade_dpas_shape_ok(16, 2, 256));
        assert!(cascade_dpas_shape_ok(24, 4, 256));
        assert!(!cascade_dpas_shape_ok(16, 2, 128));
        assert!(!cascade_dpas_shape_ok(24, 2, 256));
        assert!(!cascade_dpas_shape_ok(16, 4, 256));
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "sycl")]
    #[test]
    fn pf4a_off_parse_cases() {
        assert!(!super::pf4a_off_parse(None));
        assert!(super::pf4a_off_parse(Some("1")));
        assert!(!super::pf4a_off_parse(Some("0")));
    }

    // CPU reference of one minicpm5 attention head: NEOX rope over 128 dims, no QK-norm,
    // output multiplied by sigmoid(gate). Single key position, so softmax weight is 1 and
    // the head output is the (roped-independent) V row; the Q/K path is checked via the
    // rope dot product at distinct positions.
    const HD: usize = 128;

    fn rope_neox(x: &[f32], pos: f32, theta: f32) -> Vec<f32> {
        let half = HD / 2;
        let mut out = x.to_vec();
        for i in 0..half {
            let f = pos * theta.powf(-(2.0 * i as f32) / HD as f32);
            let (s, c) = f.sin_cos();
            out[i] = x[i] * c - x[i + half] * s;
            out[i + half] = x[i] * s + x[i + half] * c;
        }
        out
    }

    fn rms_norm(x: &[f32]) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let r = 1.0 / (ms + 1e-6).sqrt();
        x.iter().map(|v| v * r).collect()
    }

    fn head_out(q: &[f32], ks: &[Vec<f32>], vs: &[Vec<f32>], gate: &[f32], qk_norm: bool) -> Vec<f32> {
        let qpos = (ks.len() - 1) as f32;
        let theta = 5.0e6_f32;
        let q = if qk_norm { rms_norm(q) } else { q.to_vec() };
        let qr = rope_neox(&q, qpos, theta);
        let scale = 1.0 / (HD as f32).sqrt();
        let mut sc: Vec<f32> = ks
            .iter()
            .enumerate()
            .map(|(p, k)| {
                let k = if qk_norm { rms_norm(k) } else { k.clone() };
                let kr = rope_neox(&k, p as f32, theta);
                qr.iter().zip(&kr).map(|(a, b)| a * b).sum::<f32>() * scale
            })
            .collect();
        let m = sc.iter().cloned().fold(f32::MIN, f32::max);
        let mut z = 0.0;
        for s in sc.iter_mut() {
            *s = (*s - m).exp();
            z += *s;
        }
        let mut o = vec![0.0f32; HD];
        for (w, v) in sc.iter().zip(vs) {
            for d in 0..HD {
                o[d] += w / z * v[d];
            }
        }
        o.iter().zip(gate).map(|(a, g)| a / (1.0 + (-g).exp())).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_gate_no_qknorm_reference() {
        let mk = |seed: usize| -> Vec<f32> {
            (0..HD).map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) * 0.37).collect()
        };
        let q = mk(1);
        let ks: Vec<Vec<f32>> = (0..4).map(|p| mk(2 + p)).collect();
        let vs: Vec<Vec<f32>> = (0..4).map(|p| mk(9 + p)).collect();
        let gate: Vec<f32> = (0..HD).map(|i| (i as f32 - 64.0) * 0.1).collect();

        // rope at position 0 is the identity; pos 1 rotates dim pair (0, 64) by exactly 1 rad.
        let x = mk(5);
        assert_eq!(rope_neox(&x, 0.0, 5.0e6), x);
        let r = rope_neox(&x, 1.0, 5.0e6);
        let (s, c) = 1.0f32.sin_cos();
        assert!((r[0] - (x[0] * c - x[64] * s)).abs() < 1e-5);
        assert!((r[64] - (x[0] * s + x[64] * c)).abs() < 1e-5);

        // Gated output: the attention output is scaled by sigmoid(gate) element-wise.
        let ungated = head_out(&q, &ks, &vs, &vec![f32::INFINITY; HD], false);
        let gated = head_out(&q, &ks, &vs, &gate, false);
        for d in 0..HD {
            let sg = 1.0 / (1.0 + (-gate[d]).exp());
            assert!((gated[d] - ungated[d] * sg).abs() < 1e-4, "gate mismatch at {d}");
        }

        // Positive control: applying a QK RMS-norm (the qwen path) must change the result.
        // Small-magnitude Q/K keep the un-normed softmax soft; at the raw scale both arms
        // saturate onto the same key and the control cannot discriminate.
        let small = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| x * 0.05).collect() };
        let qs = small(&q);
        let kss: Vec<Vec<f32>> = ks.iter().map(|k| small(k)).collect();
        let plain = head_out(&qs, &kss, &vs, &gate, false);
        let normed = head_out(&qs, &kss, &vs, &gate, true);
        let max_diff = plain.iter().zip(&normed).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff > 1e-3, "QK-norm mutation did not change output: {max_diff}");
    }

    #[test]
    fn prefill_dpas_paged_route_table() {
        use super::prefill_dpas_paged_route as r;
        const CAP: usize = 32768;
        // (env, arch_default_on, new_len, hd, n_heads, n_kv, page, seq_k, expected)
        let cases: &[(Option<&str>, bool, usize, usize, usize, usize, i32, usize, bool)] = &[
            (None, true, 512, 128, 32, 2, 64, 8192, true),
            (None, true, 512, 128, 32, 2, 64, 32768, true),
            (None, true, 512, 128, 32, 2, 64, 32769, false),
            (None, true, 512, 128, 32, 2, 64, 65536, false),
            (Some("0"), true, 512, 128, 32, 2, 64, 8192, false),
            (None, false, 512, 128, 32, 2, 64, 8192, false),
            (Some("1"), false, 512, 64, 16, 4, 16, 8192, true),
            (Some("1"), true, 512, 128, 32, 2, 64, 65536, false),
            (Some("bogus"), true, 512, 128, 32, 2, 64, 8192, true),
            (Some("bogus"), false, 512, 128, 32, 2, 64, 8192, false),
            (None, true, 512, 128, 32, 2, 16, 8192, false),
            (None, true, 63, 128, 32, 2, 64, 8192, false),
            (Some("1"), true, 63, 128, 32, 2, 64, 8192, false),
        ];
        for (i, &(env, arch, nl, hd, nh, nkv, pg, sk, want)) in cases.iter().enumerate() {
            assert_eq!(r(env, arch, nl, hd, nh, nkv, pg, sk, CAP), want, "case {i}");
        }
    }

    #[test]
    fn prefill_dpas_paged_longseq_route_table() {
        use super::prefill_dpas_paged_longseq_route as r;
        const CAP: usize = 32768;
        // (env, env_longseq, arch, new_len, hd, n_heads, n_kv, page, seq_k, expected)
        #[allow(clippy::type_complexity)]
        let cases: &[(Option<&str>, Option<&str>, bool, usize, usize, usize, usize, i32, usize, bool)] = &[
            (None, None, true, 512, 128, 32, 2, 64, 32768, false),
            (None, None, true, 512, 128, 32, 2, 64, 32769, true),
            (None, Some("0"), true, 512, 128, 32, 2, 64, 65536, false),
            (Some("0"), None, true, 512, 128, 32, 2, 64, 65536, false),
            (None, None, false, 512, 128, 32, 2, 64, 65536, false),
            (None, None, true, 512, 128, 32, 2, 16, 65536, false),
            (None, None, true, 63, 128, 32, 2, 64, 65536, false),
            (Some("1"), None, false, 512, 64, 16, 4, 16, 65536, false),
            (None, None, true, 512, 128, 16, 2, 64, 65536, false),
            (None, None, true, 512, 128, 32, 2, 64, 262144, true),
        ];
        for (i, &(env, el, arch, nl, hd, nh, nkv, pg, sk, want)) in cases.iter().enumerate() {
            assert_eq!(r(env, el, arch, nl, hd, nh, nkv, pg, sk, CAP), want, "case {i}");
        }
    }

    #[test]
    fn hp_split_rows_table() {
        use super::hp_split_rows as h;
        const B: usize = 134217728;
        let cases: &[(usize, usize, usize, usize)] = &[
            (2048, 65536, B, 2048),
            (2048, 131072, B, 1024),
            (2048, 262144, B, 512),
            (512, 262144, B, 512),
            (1510, 262144, B, 512),
            (1750, 65536, B, 1760),
            (100, 262144, B, 112),
            (2048, B * 4, B, 16),
        ];
        for (i, &(nl, sk, b, want)) in cases.iter().enumerate() {
            let got = h(nl, sk, b);
            assert_eq!(got, want, "case {i}");
            assert_eq!(got % 16, 0, "case {i} not a multiple of 16");
        }
    }
}
