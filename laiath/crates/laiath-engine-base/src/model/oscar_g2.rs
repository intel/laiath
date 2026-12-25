// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OSCAR G2 measurement hook (issue #528, gate G2).
//!
//! End-to-end logit fidelity for OSCAR INT2 KV needs the model run twice — once
//! with native KV, once with KV degraded exactly as the OSCAR cache would
//! degrade it (`rotate → INT2 → dequant → unrotate`). In prefill, K and V are
//! computed and consumed by attention *inside* `fa_forward` (post-RoPE), so
//! there is no seam in `prefill_streaming` to intercept them. This module
//! provides a thread-local context that `fa_forward` consults right before
//! attention: when set, it pulls `fa_k`/`fa_v` to the host, applies the
//! verified CPU-reference OSCAR roundtrip per (token, kv-head) vector with the
//! layer's rotation, and writes the degraded K/V back. When unset (the
//! default) it is a no-op, so the normal inference path is untouched and the
//! four `fa_forward` call sites need no signature change.
//!
//! This is a MEASUREMENT harness, not the production kernel: it uses the f64
//! reference (`reference::oscar::oscar_roundtrip_f64`) that G0 validated, so a
//! G2 pass/fail reflects the published OSCAR math, not a kernel reimplementation.
//!
//! The context maps `fa_forward` call order to FA layer id: `prefill_streaming`
//! calls `fa_forward` exactly once per FA layer in ascending layer order, so
//! the Nth call in a prefill is `fa_layer_ids[N]`. Call `reset_counter()` before
//! each prefill.

#[cfg(feature = "sycl")]
use std::cell::RefCell;

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

/// Per-layer rotations + geometry for the G2 roundtrip. Rotations are stored as
/// row-major `Vec<Vec<f64>>` (the form `reference::oscar::apply_rotation_*`
/// consumes), keyed by FA layer id.
#[cfg(feature = "sycl")]
pub struct OscarG2Ctx {
    pub head_dim: usize,
    pub n_kv_heads: usize,
    /// Sorted FA layer ids, in `fa_forward` call order.
    pub fa_layer_ids: Vec<u32>,
    pub rot_k: std::collections::BTreeMap<u32, Vec<Vec<f64>>>,
    pub rot_v: std::collections::BTreeMap<u32, Vec<Vec<f64>>>,
    /// INT2 group size along head-dim (`group_size >= head_dim` + clip 1.0 =
    /// the offline whole-row quantizer). Serving default is 128.
    pub group_size: usize,
    /// Clip ratios for K and V (1.0 = no clip = offline path).
    pub clip_k: f64,
    pub clip_v: f64,
    /// OSCAR sink+window protection: positions in `[0, sink)` (attention sink)
    /// and `[seq_len - window, seq_len)` (recent window) are kept in BF16 (left
    /// untouched); only the middle is INT2-degraded. Paper config S=64, R=256
    /// for the 2.28-effective-bit scheme. `sink=0, window=0` = degrade all
    /// positions (pure INT2). At seq_len <= sink+window, NOTHING is degraded.
    pub sink: usize,
    pub window: usize,
    /// Advances once per `fa_forward` call; indexes `fa_layer_ids`.
    call_idx: usize,
}

#[cfg(feature = "sycl")]
impl OscarG2Ctx {
    /// Offline-faithful context: whole-row INT2, no clip (matches
    /// `compute_kv_rotation.py`).
    pub fn new(
        head_dim: usize,
        n_kv_heads: usize,
        fa_layer_ids: Vec<u32>,
        rot_k: std::collections::BTreeMap<u32, Vec<Vec<f64>>>,
        rot_v: std::collections::BTreeMap<u32, Vec<Vec<f64>>>,
    ) -> Self {
        Self {
            head_dim, n_kv_heads, fa_layer_ids, rot_k, rot_v,
            group_size: usize::MAX, clip_k: 1.0, clip_v: 1.0, sink: 0, window: 0, call_idx: 0,
        }
    }

    /// Serving-approx context: grouped + clipped INT2 (SGLang deploy config).
    /// `sink`/`window` enable the BF16 sink+recent-window protection
    /// (paper S=64, R=256); pass 0,0 to degrade all positions.
    #[allow(clippy::too_many_arguments)]
    pub fn new_serving(
        head_dim: usize,
        n_kv_heads: usize,
        fa_layer_ids: Vec<u32>,
        rot_k: std::collections::BTreeMap<u32, Vec<Vec<f64>>>,
        rot_v: std::collections::BTreeMap<u32, Vec<Vec<f64>>>,
        group_size: usize,
        clip_k: f64,
        clip_v: f64,
        sink: usize,
        window: usize,
    ) -> Self {
        Self {
            head_dim, n_kv_heads, fa_layer_ids, rot_k, rot_v,
            group_size, clip_k, clip_v, sink, window, call_idx: 0,
        }
    }
}

#[cfg(feature = "sycl")]
thread_local! {
    static G2_CTX: RefCell<Option<OscarG2Ctx>> = const { RefCell::new(None) };
}

/// Per-thread Q-capture state for OSCAR rotation calibration (#528 task #134).
/// OSCAR's `R_K` needs the QUERY covariance and `R_V` the score-weighted V
/// covariance `w[t]=Kₜ(QᵀQ)Kₜᵀ` — both require post-RoPE Q, which is consumed
/// inside `fa_forward` and never stored in the session. When a capture dir is
/// installed, the FA hook appends each FA layer's post-RoPE Q to
/// `<dir>/layer_<il>_q.f32` (call-order -> FA layer id, same mapping the dump
/// driver uses). Independent of the G2 roundtrip ctx; either, both, or neither
/// may be active.
#[cfg(feature = "sycl")]
struct QCapture {
    dir: String,
    fa_layer_ids: Vec<u32>,
    n_heads: usize,
    head_dim: usize,
    call_idx: usize,
}

#[cfg(feature = "sycl")]
thread_local! {
    static Q_CAP: RefCell<Option<QCapture>> = const { RefCell::new(None) };
}

/// Enable post-RoPE Q capture to `<dir>/layer_<il>_q.f32` for the FA layers in
/// `fa_layer_ids` (call order). Resets the internal counter.
#[cfg(feature = "sycl")]
pub fn set_q_capture(dir: String, fa_layer_ids: Vec<u32>, n_heads: usize, head_dim: usize) {
    Q_CAP.with(|c| {
        *c.borrow_mut() = Some(QCapture { dir, fa_layer_ids, n_heads, head_dim, call_idx: 0 });
    });
}

/// Disable Q capture.
#[cfg(feature = "sycl")]
pub fn clear_q_capture() {
    Q_CAP.with(|c| *c.borrow_mut() = None);
}

/// If Q capture is active, append this FA layer's post-RoPE Q
/// (`[seq_len, n_heads*head_dim]` f32) to its shard and advance the counter.
/// Called from `fa_forward` after Q RoPE. No-op otherwise.
#[cfg(feature = "sycl")]
pub fn maybe_capture_q(
    gpu: &GpuDevice,
    fa_q: &DeviceBuffer<f32>,
    seq_len: usize,
) -> Result<(), anyhow::Error> {
    use std::io::Write;
    Q_CAP.with(|c| -> Result<(), anyhow::Error> {
        let mut guard = c.borrow_mut();
        let cap = match guard.as_mut() {
            Some(cap) => cap,
            None => return Ok(()),
        };
        let idx = cap.call_idx;
        cap.call_idx += 1;
        let Some(&layer_id) = cap.fa_layer_ids.get(idx) else { return Ok(()) };

        gpu.sync();
        let n = seq_len * cap.n_heads * cap.head_dim;
        let mut host = vec![0.0f32; n];
        fa_q.copy_to_host(&mut host)?;
        let mut bytes = Vec::with_capacity(n * 4);
        for v in &host { bytes.extend_from_slice(&v.to_le_bytes()); }
        let path = std::path::Path::new(&cap.dir).join(format!("layer_{layer_id}_q.f32"));
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        f.write_all(&bytes)?;
        Ok(())
    })
}

/// Install the G2 context for this thread (enables the roundtrip in `fa_forward`).
#[cfg(feature = "sycl")]
pub fn set_ctx(ctx: OscarG2Ctx) {
    G2_CTX.with(|c| *c.borrow_mut() = Some(ctx));
}

/// Remove the G2 context (restores the no-op default).
#[cfg(feature = "sycl")]
pub fn clear_ctx() {
    G2_CTX.with(|c| *c.borrow_mut() = None);
}

/// Reset the per-prefill `fa_forward` call counter to 0. Call before each
/// `prefill_streaming` so call order maps to FA layer ids correctly.
#[cfg(feature = "sycl")]
pub fn reset_counter() {
    G2_CTX.with(|c| {
        if let Some(ctx) = c.borrow_mut().as_mut() {
            ctx.call_idx = 0;
        }
    });
}

/// True iff a G2 context is installed on this thread.
#[cfg(feature = "sycl")]
pub fn is_active() -> bool {
    G2_CTX.with(|c| c.borrow().is_some())
}

/// If a G2 context is active, degrade `fa_k`/`fa_v` in place with the OSCAR
/// roundtrip for the current FA layer, then advance the call counter. No-op
/// when no context is installed. `seq_len` tokens, `n_kv_heads * head_dim`
/// floats per token per buffer.
///
/// Called from `fa_forward` AFTER RoPE and BEFORE attention.
#[cfg(feature = "sycl")]
pub fn maybe_apply(
    gpu: &GpuDevice,
    fa_k: &DeviceBuffer<f32>,
    fa_v: &DeviceBuffer<f32>,
    seq_len: usize,
) -> Result<(), anyhow::Error> {
    use laiath_model::reference::oscar as ref_oscar;

    G2_CTX.with(|c| -> Result<(), anyhow::Error> {
        let mut guard = c.borrow_mut();
        let ctx = match guard.as_mut() {
            Some(ctx) => ctx,
            None => return Ok(()),
        };
        let d = ctx.head_dim;
        let stride = ctx.n_kv_heads * d;
        let idx = ctx.call_idx;
        ctx.call_idx += 1;

        // Map call order -> FA layer id. If we run past the known FA layers
        // (shouldn't happen in a normal prefill) just skip degradation.
        let Some(&layer_id) = ctx.fa_layer_ids.get(idx) else {
            return Ok(());
        };
        let (Some(rk), Some(rv)) = (ctx.rot_k.get(&layer_id), ctx.rot_v.get(&layer_id)) else {
            return Ok(()); // no rotation for this layer — leave KV untouched
        };

        gpu.sync();
        let n = seq_len * stride;
        let mut k_host = vec![0.0f32; n];
        let mut v_host = vec![0.0f32; n];
        fa_k.copy_to_host(&mut k_host)?;
        fa_v.copy_to_host(&mut v_host)?;

        let gs = ctx.group_size;
        // OSCAR sink+window: keep [0,sink) and [seq-window,seq) in BF16; only
        // INT2-degrade the middle. degrade_lo..degrade_hi is the INT2 range.
        let degrade_lo = ctx.sink.min(seq_len);
        let degrade_hi = seq_len.saturating_sub(ctx.window).max(degrade_lo);
        let roundtrip = |host: &mut [f32], rot: &[Vec<f64>], clip: f64| {
            for t in degrade_lo..degrade_hi {
                for h in 0..ctx.n_kv_heads {
                    let base = t * stride + h * d;
                    let vec: Vec<f64> = (0..d).map(|i| host[base + i] as f64).collect();
                    // group_size >= d && clip == 1.0 reduces exactly to the
                    // offline whole-row roundtrip (asserted in reference tests).
                    let recon = ref_oscar::oscar_roundtrip_grouped_clipped_f64(&vec, rot, gs, clip);
                    for i in 0..d {
                        host[base + i] = recon[i] as f32;
                    }
                }
            }
        };
        roundtrip(&mut k_host, rk, ctx.clip_k);
        roundtrip(&mut v_host, rv, ctx.clip_v);

        fa_k.copy_from_host(&k_host)?;
        fa_v.copy_from_host(&v_host)?;
        Ok(())
    })
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use std::collections::BTreeMap;

    /// `GpuDevice` drop shuts the process-wide runtime down: GPU tests of this module run one at a time.
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn identity(d: usize) -> Vec<Vec<f64>> {
        (0..d).map(|i| (0..d).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect()
    }

    fn rots(layer: u32, d: usize) -> BTreeMap<u32, Vec<Vec<f64>>> {
        let mut m = BTreeMap::new();
        m.insert(layer, identity(d));
        m
    }

    fn call_idx() -> usize {
        G2_CTX.with(|c| c.borrow().as_ref().expect("ctx installed").call_idx)
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn oscar_g2_ctx_ctor_defaults() {
        let a = OscarG2Ctx::new(4, 2, vec![0, 3], rots(0, 4), rots(0, 4));
        assert_eq!((a.head_dim, a.n_kv_heads), (4, 2));
        assert_eq!(a.fa_layer_ids, vec![0, 3]);
        assert_eq!(a.group_size, usize::MAX);
        assert_eq!((a.clip_k, a.clip_v), (1.0, 1.0));
        assert_eq!((a.sink, a.window, a.call_idx), (0, 0, 0));
        let b = OscarG2Ctx::new_serving(8, 1, vec![5], rots(5, 8), rots(5, 8), 128, 0.9, 0.8, 64, 256);
        assert_eq!((b.head_dim, b.n_kv_heads), (8, 1));
        assert_eq!(b.fa_layer_ids, vec![5]);
        assert_eq!(b.group_size, 128);
        assert_eq!((b.clip_k, b.clip_v), (0.9, 0.8));
        assert_eq!((b.sink, b.window, b.call_idx), (64, 256, 0));
        assert!(b.rot_k.contains_key(&5) && b.rot_v.contains_key(&5));
    }

    #[laiath_test_macros::laiath_test(
        wl="WL-04", suite="none", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn oscar_g2_ctx_lifecycle() {
        clear_ctx();
        assert!(!is_active());
        reset_counter(); // no ctx: no-op
        assert!(!is_active());
        set_ctx(OscarG2Ctx::new(4, 1, vec![0], rots(0, 4), rots(0, 4)));
        assert!(is_active());
        G2_CTX.with(|c| c.borrow_mut().as_mut().unwrap().call_idx = 3);
        assert_eq!(call_idx(), 3);
        reset_counter();
        assert_eq!(call_idx(), 0);
        clear_ctx();
        assert!(!is_active());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn oscar_g2_q_capture_writes_shard() {
        let _serial = gpu_serial();
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let dir = std::env::temp_dir().join(format!("laiath_oscar_qcap_{}", std::process::id()));
        // The shard is opened in append mode and PIDs are reused: start from an empty dir.
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let (seq, n_heads, head_dim) = (3usize, 2usize, 4usize);
        let n = seq * n_heads * head_dim;
        let host: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 3.0).collect();
        let buf = gpu.alloc::<f32>(n).expect("alloc");
        buf.copy_from_host(&host).expect("h2d");

        set_q_capture(dir.to_string_lossy().into_owned(), vec![7], n_heads, head_dim);
        maybe_capture_q(&gpu, &buf, seq).expect("capture 0");
        let shard = dir.join("layer_7_q.f32");
        let want: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(std::fs::read(&shard).expect("shard"), want);
        // index past fa_layer_ids: nothing written
        maybe_capture_q(&gpu, &buf, seq).expect("capture 1");
        assert_eq!(std::fs::read(&shard).unwrap().len(), want.len());
        clear_q_capture();
        maybe_capture_q(&gpu, &buf, seq).expect("capture after clear");
        assert_eq!(std::fs::read(&shard).unwrap().len(), want.len());
        let _ = std::fs::remove_dir_all(&dir);
        drop(buf);
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn oscar_g2_maybe_apply_degrades_middle() {
        let _serial = gpu_serial();
        let gpu = GpuDevice::init().expect("GpuDevice::init() failed: test requires a real GPU");
        let (seq, d) = (5usize, 4usize);
        let k_host: Vec<f32> = (0..seq * d).map(|i| ((i as f32) * 0.83).sin() * 1.7 + 0.1).collect();
        let v_host: Vec<f32> = (0..seq * d).map(|i| ((i as f32) * 0.51).cos() * 2.3 - 0.2).collect();
        let dk = gpu.alloc::<f32>(seq * d).expect("alloc k");
        let dv = gpu.alloc::<f32>(seq * d).expect("alloc v");
        dk.copy_from_host(&k_host).expect("h2d k");
        dv.copy_from_host(&v_host).expect("h2d v");

        set_ctx(OscarG2Ctx::new_serving(d, 1, vec![0], rots(0, d), rots(0, d), 4, 1.0, 1.0, 1, 1));
        maybe_apply(&gpu, &dk, &dv, seq).expect("apply");
        assert_eq!(call_idx(), 1);
        let rot = identity(d);
        let expect = |src: &[f32]| -> Vec<f32> {
            let mut out = src.to_vec();
            for t in 1..4 {
                let row: Vec<f64> = src[t * d..(t + 1) * d].iter().map(|x| *x as f64).collect();
                let rec = laiath_model::reference::oscar::oscar_roundtrip_grouped_clipped_f64(&row, &rot, 4, 1.0);
                for i in 0..d {
                    out[t * d + i] = rec[i] as f32;
                }
            }
            out
        };
        let mut gk = vec![0f32; seq * d];
        let mut gv = vec![0f32; seq * d];
        dk.copy_to_host(&mut gk).expect("d2h k");
        dv.copy_to_host(&mut gv).expect("d2h v");
        assert_eq!(gk, expect(&k_host));
        assert_eq!(gv, expect(&v_host));
        assert_eq!(&gk[..d], &k_host[..d]);
        assert_eq!(&gk[4 * d..], &k_host[4 * d..]);

        // call past fa_layer_ids: buffers untouched
        maybe_apply(&gpu, &dk, &dv, seq).expect("apply past layers");
        assert_eq!(call_idx(), 2);
        let mut gk2 = vec![0f32; seq * d];
        dk.copy_to_host(&mut gk2).expect("d2h k2");
        assert_eq!(gk2, gk);
        clear_ctx();
        drop((dk, dv));
        drop(gpu);
    }
}
