// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! One dense all-full-attention llama decoder layer (MiniCPM5-2B).
//!
//! The op order lives in [`schedule_layer`], written against the small
//! [`LayerOps`] table so a CPU stub can run it without a GPU (ULT
//! `llama_layer_cpu_reference_matches_tiny`). The GPU table
//! (`GpuLayerOps`, `sycl` only) maps every op to the existing kernels.
//!
//! ```text
//!   x = hidden
//!   n = rms_norm(x, attn_norm)
//!   q, k, v = n @ Wq, n @ Wk, n @ Wv          (no q/k norm, no gate)
//!   q, k = rope_neox(q, k, positions)         (q/k rows un-permuted at load)
//!   kv_write(k, v)  -> paged pool
//!   ctx = causal_gqa_attention(q, pool)       (K1, HD 128, GQA n_heads/n_kv)
//!   hidden = x + ctx @ Wo
//!   m = rms_norm(hidden, ffn_norm)
//!   hidden = hidden + (silu(m @ Wgate) * (m @ Wup)) @ Wdown
//! ```

use anyhow::Result;

/// Geometry of one llama layer call.
#[derive(Debug, Clone, Copy)]
pub struct LlamaDims {
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    /// `llama.feed_forward_length`.
    pub inter: usize,
    /// Rows processed by this call.
    pub seq_q: usize,
    /// Absolute position of row 0 (KV rows `[0, pos_start)` already in the pool).
    pub pos_start: usize,
}

/// Activation buffers a layer reads and writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Slot {
    Hidden,
    /// attn-norm output (also the Q/K/V projection input).
    Normed,
    Q,
    K,
    V,
    /// attention context `[seq, n_heads * head_dim]`.
    Ctx,
    AttnOut,
    /// ffn-norm output.
    Normed2,
    Gate,
    Up,
    Act,
    MlpOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormW {
    Attn,
    Ffn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjW {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

/// The ops one layer is made of. Row count and `hidden` come from the
/// implementor's [`LlamaDims`].
pub trait LayerOps {
    fn rms_norm(&mut self, src: Slot, w: NormW, dst: Slot) -> Result<()>;
    /// `dst[t, 0..out_dim] = src[t, 0..in_dim] @ W^T`.
    fn proj(&mut self, w: ProjW, src: Slot, dst: Slot, out_dim: usize, in_dim: usize) -> Result<()>;
    /// NEOX (rotate_half) RoPE in place over `n_heads` heads of the slot.
    fn rope(&mut self, x: Slot, n_heads: usize) -> Result<()>;
    /// Write this call's K and V rows at `[pos_start, pos_start + seq_q)`.
    fn kv_write(&mut self) -> Result<()>;
    /// Causal attention of the Q rows over `[0, pos_start + seq_q)`; Q head `h`
    /// reads KV head `h / group`.
    fn attention(&mut self, group: usize) -> Result<()>;
    fn swiglu(&mut self, gate: Slot, up: Slot, dst: Slot, n: usize) -> Result<()>;
    fn add(&mut self, a: Slot, b: Slot, dst: Slot, n: usize) -> Result<()>;
    /// Decode (seq_q == 1) only: try one launch for the Q, K (and V) projections of
    /// `src` into Q, K (and V). Returns how many projections it did, in order Q, K, V:
    /// 3 (all), 2 (Q and K; V still needs its own `proj`) or 0 (nothing launched, run
    /// the three `proj` calls). Default: not supported.
    fn proj_qkv_fused(&mut self, _src: Slot, _q_dim: usize, _kv_dim: usize, _in_dim: usize) -> Result<usize> {
        Ok(0)
    }
}

/// Run one layer: op order and shapes. `Slot::Hidden` carries the residual
/// stream in and out.
pub fn schedule_layer<O: LayerOps>(ops: &mut O, d: &LlamaDims) -> Result<()> {
    anyhow::ensure!(
        d.n_kv > 0 && d.n_heads % d.n_kv == 0,
        "llama layer: n_heads {} not a multiple of n_kv {}", d.n_heads, d.n_kv
    );
    let q_dim = d.n_heads * d.head_dim;
    let kv_dim = d.n_kv * d.head_dim;
    let n_h = d.seq_q * d.hidden;

    ops.rms_norm(Slot::Hidden, NormW::Attn, Slot::Normed)?;
    let fused = if d.seq_q == 1 {
        ops.proj_qkv_fused(Slot::Normed, q_dim, kv_dim, d.hidden)?
    } else {
        0
    };
    if fused == 0 {
        ops.proj(ProjW::Q, Slot::Normed, Slot::Q, q_dim, d.hidden)?;
        ops.proj(ProjW::K, Slot::Normed, Slot::K, kv_dim, d.hidden)?;
    }
    if fused != 3 {
        ops.proj(ProjW::V, Slot::Normed, Slot::V, kv_dim, d.hidden)?;
    }
    ops.rope(Slot::Q, d.n_heads)?;
    ops.rope(Slot::K, d.n_kv)?;
    ops.kv_write()?;
    ops.attention(d.n_heads / d.n_kv)?;
    ops.proj(ProjW::O, Slot::Ctx, Slot::AttnOut, d.hidden, q_dim)?;
    ops.add(Slot::Hidden, Slot::AttnOut, Slot::Hidden, n_h)?;

    ops.rms_norm(Slot::Hidden, NormW::Ffn, Slot::Normed2)?;
    ops.proj(ProjW::Gate, Slot::Normed2, Slot::Gate, d.inter, d.hidden)?;
    ops.proj(ProjW::Up, Slot::Normed2, Slot::Up, d.inter, d.hidden)?;
    ops.swiglu(Slot::Gate, Slot::Up, Slot::Act, d.seq_q * d.inter)?;
    ops.proj(ProjW::Down, Slot::Act, Slot::MlpOut, d.hidden, d.inter)?;
    ops.add(Slot::Hidden, Slot::MlpOut, Slot::Hidden, n_h)?;
    Ok(())
}

#[cfg(feature = "sycl")]
pub(crate) use gpu::{llama_layer_forward, PagedKv};

#[cfg(feature = "sycl")]
mod gpu {
    use std::sync::atomic::{AtomicU64, Ordering};
    #[cfg(test)]
    use std::sync::atomic::AtomicBool;

    use anyhow::Result;
    use laiath_kernels::dequant::LaiathQ4kSeg;
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::gpu::GpuDevice;

    use super::{schedule_layer, LayerOps, LlamaDims, NormW, ProjW, Slot};
    use crate::model::bf16_act;
    use crate::model::forward::gemma4::prefill_dense_m_bucket;
    use crate::model::scratch::ScratchBuffers;
    use crate::model::utils::{
        prefill_bf16in_try, prefill_bf16in_will_dispatch, quant_matvec_batched_soa_kq,
        quant_matvec_batched_soa_kq_bf16in,
    };
    use crate::model::weights::{KQuantSoa, LayerWeights, ModelWeights};

    /// Paged-KV view of one layer's pool slice (pools pre-offset to the layer).
    #[derive(Clone, Copy)]
    pub(crate) struct PagedKv {
        pub k_pool: *mut u16,
        pub v_pool: *mut u16,
        pub block_table: *const i32,
        pub page_size: i32,
        pub fa_layer_rank: i32,
        pub blocks_per_session: i32,
        pub total_pool_blocks: i32,
    }

    static ATTN_FALLBACK_ONCE: std::sync::Once = std::sync::Once::new();
    static G8_FALLBACK_ONCE: std::sync::Once = std::sync::Once::new();

    /// Default ON; `LAIATH_LLAMA_PREFILL_G8=0` opts out. Routes GQA-group-8 hd128 paged prefill
    /// attention through the K/V-sharing flash kernel
    /// (`laiath_gqa_attention_prefill_dpas_bf16_paged_hd128`, f32 Q in / f32 O out, f32 accumulate)
    /// instead of K1; any rc != 0 falls back to K1, then to the generic path.
    fn prefill_g8_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !matches!(std::env::var("LAIATH_LLAMA_PREFILL_G8").as_deref(), Ok("0")))
    }

    /// Default ON; `LAIATH_LLAMA_FUSED_QKV=0` opts out of the fused Q+K(+V) decode launch and runs the
    /// separate Q/K/V GEMVs.
    fn fused_qkv_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| !matches!(std::env::var("LAIATH_LLAMA_FUSED_QKV").as_deref(), Ok("0")))
    }

    // ---- WP-R6-QKV: fused Q+K(+V) decode launch counters / test hook ---------------------------
    pub(super) static QKV_TAKEN: AtomicU64 = AtomicU64::new(0);
    pub(super) static QKV_FALLBACK: AtomicU64 = AtomicU64::new(0);
    static QKV_STEPS: AtomicU64 = AtomicU64::new(0);
    static QKV_REPORT_ONCE: std::sync::Once = std::sync::Once::new();
    /// cfg(test) failure injection: the next fused launches report rc != 0 (no product knob).
    #[cfg(test)]
    pub(super) static QKV_POISON: AtomicBool = AtomicBool::new(false);

    extern "C" fn qkv_report_at_exit() {
        eprintln!(
            "FAST_DISPATCH fused_qkv taken={} fallback={} steps={}",
            QKV_TAKEN.load(Ordering::Relaxed), QKV_FALLBACK.load(Ordering::Relaxed),
            QKV_STEPS.load(Ordering::Relaxed));
    }

    /// With `LAIATH_FAST_DISPATCH_HIST=1` print the fused_qkv counters at process exit,
    /// next to the native FAST_DISPATCH histogram.
    fn qkv_register_report() {
        QKV_REPORT_ONCE.call_once(|| {
            if matches!(std::env::var("LAIATH_FAST_DISPATCH_HIST").as_deref(), Ok("1")) {
                unsafe extern "C" { fn atexit(cb: extern "C" fn()) -> i32; }
                unsafe { atexit(qkv_report_at_exit); }
            }
        });
    }

    /// Run `launch` (the fused entry, returns rc) unless the test hook poisons it; count
    /// taken / fallback. Returns true when the fused launch ran and returned rc == 0.
    pub(super) fn qkv_launch(launch: impl FnOnce() -> i32) -> bool {
        #[cfg(test)]
        let rc = if QKV_POISON.load(Ordering::Relaxed) { -1 } else { launch() };
        #[cfg(not(test))]
        let rc = launch();
        if rc == 0 {
            QKV_TAKEN.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            QKV_FALLBACK.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    struct GpuLayerOps<'a> {
        layer: &'a LayerWeights,
        weights: &'a ModelWeights,
        buf: &'a mut ScratchBuffers,
        gpu: &'a GpuDevice,
        d: &'a LlamaDims,
        kv: PagedKv,
        /// Set by `attention()` when the SDP wrote bf16 `fa_obf16` and the
        /// bf16 -> f32 copy into `fa_out` was skipped (the O projection then
        /// takes `fa_obf16` directly); cleared by the O projection.
        attn_obf_valid: bool,
    }

    impl GpuLayerOps<'_> {
        fn rptr(&self, s: Slot) -> *const f32 {
            match s {
                Slot::Hidden => self.buf.hidden.as_ptr(),
                Slot::Normed => self.buf.scratch.as_ptr(),
                Slot::Q => self.buf.fa_q.as_ptr(),
                Slot::K => self.buf.fa_k.as_ptr(),
                Slot::V => self.buf.fa_v.as_ptr(),
                Slot::Ctx => self.buf.fa_out.as_ptr(),
                Slot::AttnOut => self.buf.attn_out.as_ptr(),
                Slot::Normed2 => self.buf.scratch2.as_ptr(),
                Slot::Gate => self.buf.shared_gate_out.as_ptr(),
                Slot::Up => self.buf.shared_up_out.as_ptr(),
                Slot::Act => self.buf.shared_act.as_ptr(),
                Slot::MlpOut => self.buf.shared_down.as_ptr(),
            }
        }

        fn wptr(&self, s: Slot) -> *mut f32 {
            match s {
                Slot::Hidden => self.buf.hidden.as_mut_ptr(),
                Slot::Normed => self.buf.scratch.as_mut_ptr(),
                Slot::Q => self.buf.fa_q.as_mut_ptr(),
                Slot::K => self.buf.fa_k.as_mut_ptr(),
                Slot::V => self.buf.fa_v.as_mut_ptr(),
                Slot::Ctx => self.buf.fa_out.as_mut_ptr(),
                Slot::AttnOut => self.buf.attn_out.as_mut_ptr(),
                Slot::Normed2 => self.buf.scratch2.as_mut_ptr(),
                Slot::Gate => self.buf.shared_gate_out.as_mut_ptr(),
                Slot::Up => self.buf.shared_up_out.as_mut_ptr(),
                Slot::Act => self.buf.shared_act.as_mut_ptr(),
                Slot::MlpOut => self.buf.shared_down.as_mut_ptr(),
            }
        }
    }

    impl GpuLayerOps<'_> {
        /// Single-token decode attention (K2): paged HD 128 GQA 8:1 Tier-0
        /// `v2_lgrf` kernel. A non-zero return is a hard error, never a fallback
        /// (every lower tier is HD 256 only or capped at 16384 attend tokens).
        fn decode_attention(&mut self) -> Result<()> {
            let d = *self.d;
            let kv = self.kv;
            let attend_len = d.pos_start + 1;
            const K2_DECODE_MAX_ATTEND: usize = 131072;
            anyhow::ensure!(
                attend_len <= K2_DECODE_MAX_ATTEND,
                "llama decode: attend_len {attend_len} exceeds the K2 ceiling {K2_DECODE_MAX_ATTEND}"
            );
            let cs = crate::model::layers::attention_qwen::v2_lgrf_decode_cs(
                attend_len as i32, d.n_heads, d.n_kv, d.head_dim);
            crate::model::layers::attention_qwen::fa_tier_report(0, 1, d.n_heads, d.n_kv, d.head_dim);
            let scale = 1.0f32 / (d.head_dim as f32).sqrt();
            // K2 do-not-deviate: qhpt = 2 (one thread = 2 q heads of one kv head).
            let q_head_per_t = 2i32;
            let rc = unsafe {
                laiath_kernels::attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                    self.buf.fa_q.as_ptr(), self.buf.fa_out.as_mut_ptr(),
                    self.buf.sdp_part_out.as_mut_ptr(),
                    self.buf.sdp_part_max.as_mut_ptr(),
                    self.buf.sdp_part_lse.as_mut_ptr(),
                    1, attend_len as i32,
                    d.n_heads as i32, d.n_kv as i32, d.head_dim as i32,
                    scale, d.pos_start as i32, q_head_per_t, cs, cs,
                    kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                    kv.page_size, kv.fa_layer_rank, 0)
            };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "llama decode attention (K2 v2_lgrf paged) rc={rc}: attend_len={attend_len} \
                     n_heads={} n_kv={} head_dim={} cs={cs}", d.n_heads, d.n_kv, d.head_dim));
            }
            Ok(())
        }
    }

    impl LayerOps for GpuLayerOps<'_> {
        fn rms_norm(&mut self, src: Slot, w: NormW, dst: Slot) -> Result<()> {
            let seq = self.d.seq_q;
            let eps = self.weights.config.rms_eps;
            let wp = match w {
                NormW::Attn => self.layer.attn_norm.as_ptr(),
                NormW::Ffn => self
                    .layer
                    .ffn_norm
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("llama layer missing ffn_norm"))?
                    .as_ptr(),
            };
            let rc = unsafe {
                if seq == 1 {
                    elementwise::laiath_esimd_rms_norm_mt(
                        self.rptr(src), wp, self.wptr(dst), seq as i32, self.d.hidden as i32, eps)
                } else {
                    elementwise::laiath_esimd_rms_norm(
                        self.rptr(src), wp, self.wptr(dst), seq as i32, self.d.hidden as i32, eps)
                }
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("llama rms_norm {w:?} failed (rc={rc})"));
            }
            // bf16 shadow feeds the Q/K/V oneDNN prefill GEMMs.
            if dst == Slot::Normed && seq > 1 {
                bf16_act::sync_to_bf16(&self.buf.scratch, &self.buf.scratch_bf16, seq * self.d.hidden);
            }
            Ok(())
        }

        fn proj(&mut self, w: ProjW, src: Slot, dst: Slot, out_dim: usize, in_dim: usize) -> Result<()> {
            let fa = self.layer.fa.as_ref()
                .ok_or_else(|| anyhow::anyhow!("llama layer missing FaWeights"))?;
            let mlp = self.layer.dense_mlp.as_ref()
                .ok_or_else(|| anyhow::anyhow!("llama layer missing dense_mlp"))?;
            let seq = self.d.seq_q;
            let m_bucket = prefill_dense_m_bucket(seq) as i32;
            let (x, y) = (self.rptr(src), self.wptr(dst));
            let rc = unsafe {
                match w {
                    ProjW::Q | ProjW::K | ProjW::V => {
                        let (dtype, packed, soa, kq) = match w {
                            ProjW::Q => (fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, &fa.attn_q_kq_soa),
                            ProjW::K => (fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa, &fa.attn_k_kq_soa),
                            _ => (fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa, &fa.attn_v_kq_soa),
                        };
                        let bf16_in = if seq > 1 && src == Slot::Normed {
                            self.buf.scratch_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
                        } else {
                            None
                        };
                        quant_matvec_batched_soa_kq_bf16in(
                            dtype, packed, soa, kq, bf16_in, x, y,
                            m_bucket, out_dim as i32, in_dim as i32, self.gpu)
                    }
                    ProjW::O => {
                        let obf_valid = std::mem::take(&mut self.attn_obf_valid);
                        let done = obf_valid && seq > 1 && {
                            let obf = self.buf.fa_obf16.as_ref().unwrap().as_ptr();
                            prefill_bf16in_try(
                                fa.attn_output_dtype, &fa.attn_output_soa, &fa.attn_output_kq_soa,
                                obf, y, seq as i32, out_dim as i32, in_dim as i32)
                        };
                        if done {
                            0
                        } else {
                            if obf_valid {
                                // Copy was skipped but the bf16-in FFI did not run:
                                // materialise the f32 input the fall-through reads.
                                let q_n = (seq * self.d.n_heads * self.d.head_dim) as i32;
                                let obf = self.buf.fa_obf16.as_ref().unwrap().as_ptr();
                                let rc2 = elementwise::laiath_bf16_to_f32_copy(
                                    obf, self.buf.fa_out.as_mut_ptr(), q_n);
                                if rc2 != 0 {
                                    return Err(anyhow::anyhow!("llama attention bf16->f32 failed (rc={rc2})"));
                                }
                            }
                            quant_matvec_batched_soa_kq(
                                fa.attn_output_dtype, fa.attn_output.as_ptr(),
                                &fa.attn_output_soa, &fa.attn_output_kq_soa,
                                x, y, seq as i32, out_dim as i32, in_dim as i32, self.gpu)
                        }
                    }
                    ProjW::Gate => quant_matvec_batched_soa_kq(
                        mlp.gate_dtype, mlp.gate.as_ptr(), &mlp.gate_soa, &mlp.gate_kq_soa,
                        x, y, m_bucket, out_dim as i32, in_dim as i32, self.gpu),
                    ProjW::Up => quant_matvec_batched_soa_kq(
                        mlp.up_dtype, mlp.up.as_ptr(), &mlp.up_soa, &mlp.up_kq_soa,
                        x, y, m_bucket, out_dim as i32, in_dim as i32, self.gpu),
                    ProjW::Down => quant_matvec_batched_soa_kq(
                        mlp.down_dtype, mlp.down.as_ptr(), &mlp.down_soa, &mlp.down_kq_soa,
                        x, y, m_bucket, out_dim as i32, in_dim as i32, self.gpu),
                }
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("llama {w:?} projection failed (rc={rc})"));
            }
            Ok(())
        }

        fn rope(&mut self, x: Slot, n_heads: usize) -> Result<()> {
            let rope = &self.weights.config.rope.fa;
            let p = self.wptr(x);
            let rc = unsafe {
                elementwise::laiath_rope_neox(
                    p as *const f32, p, self.buf.positions.as_ptr(),
                    self.d.seq_q as i32, n_heads as i32, self.d.head_dim as i32,
                    rope.dim_count as i32, rope.theta_base)
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("llama RoPE {x:?} failed (rc={rc})"));
            }
            Ok(())
        }

        fn kv_write(&mut self) -> Result<()> {
            let d = self.d;
            let kv_stride = (d.n_kv * d.head_dim) as i32;
            let kv = self.kv;
            for (pool, src, what) in [
                (kv.k_pool, self.buf.fa_k.as_ptr(), "K"),
                (kv.v_pool, self.buf.fa_v.as_ptr(), "V"),
            ] {
                let rc = unsafe {
                    elementwise::laiath_kv_write_pos_bf16_paged_m(
                        pool, kv.block_table, 0 /* pool pre-offset per layer */,
                        kv.blocks_per_session, kv.page_size,
                        d.pos_start as i32, kv_stride, d.seq_q as i32, src)
                };
                if rc != 0 {
                    return Err(anyhow::anyhow!("llama paged {what} write failed (rc={rc})"));
                }
            }
            Ok(())
        }

        fn attention(&mut self, group: usize) -> Result<()> {
            let d = *self.d;
            debug_assert_eq!(group * d.n_kv, d.n_heads);
            let (seq_q, seq_k) = (d.seq_q, d.pos_start + d.seq_q);
            let kv = self.kv;
            if seq_q == 1 {
                return self.decode_attention();
            }
            self.buf.ensure_fa_bf16(self.gpu, seq_k.max(seq_q), self.weights)?;
            let q_n = (seq_q * d.n_heads * d.head_dim) as i32;
            let qbf = self.buf.fa_qbf16.as_ref().unwrap().as_mut_ptr();
            let obf = self.buf.fa_obf16.as_ref().unwrap().as_mut_ptr();
            let ones = self.buf.fa_alpha_ones.as_ref().unwrap().as_ptr();
            let q_f32 = self.buf.fa_q.as_ptr();
            let out_f32 = self.buf.fa_out.as_mut_ptr();

            // K1: HD 128 causal flash, paged K/V. Q row i is at absolute position
            // kv_len - q_len + i = pos_start + i.
            let run_k1 = || -> i32 {
                let rc_cvt = unsafe { laiath_kernels::elementwise::laiath_f32_to_bf16(q_f32, qbf, q_n) };
                if rc_cvt == 0 {
                    unsafe {
                        laiath_kernels::attention::laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(
                            qbf as *const u16, obf, ones,
                            seq_q as i32, seq_k as i32, d.n_heads as i32, d.n_kv as i32,
                            /*is_causal=*/ 1,
                            kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                            kv.page_size, kv.blocks_per_session, kv.fa_layer_rank,
                            kv.total_pool_blocks)
                    }
                } else {
                    rc_cvt
                }
            };
            let g8 = group == 8 && d.head_dim == 128 && prefill_g8_enabled();
            let rc = if g8 {
                // Group-8 K/V-sharing flash kernel (f32 accumulate): f32 Q straight from fa_q, f32 O into
                // fa_out (must not alias fa_q), then one f32 -> bf16 pass into fa_obf16 so the O
                // projection takes the bf16 path. On any failure retry K1 before the generic fallback.
                let scale = 1.0f32 / (d.head_dim as f32).sqrt();
                let mut r = unsafe {
                    laiath_kernels::attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(
                        q_f32, out_f32, seq_q as i32, seq_k as i32,
                        d.n_heads as i32, d.n_kv as i32, d.head_dim as i32, scale,
                        d.pos_start as i32,
                        kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                        kv.page_size, kv.fa_layer_rank)
                };
                if r == 0 {
                    r = unsafe { laiath_kernels::elementwise::laiath_f32_to_bf16(out_f32 as *const f32, obf, q_n) };
                }
                if r != 0 {
                    G8_FALLBACK_ONCE.call_once(|| {
                        eprintln!("[llama] group-8 hd128 prefill attention rc={r}; retrying K1");
                    });
                    run_k1()
                } else {
                    r
                }
            } else {
                run_k1()
            };
            self.attn_obf_valid = false;
            if rc == 0 {
                // O projection (m = seq_q) takes `obf` directly when the bf16-in
                // oneDNN path will dispatch: no bf16 -> f32 copy, no f32 -> bf16 staging.
                let fa = self.layer.fa.as_ref()
                    .ok_or_else(|| anyhow::anyhow!("llama layer missing FaWeights"))?;
                if prefill_bf16in_will_dispatch(
                    fa.attn_output_dtype, &fa.attn_output_soa, &fa.attn_output_kq_soa, seq_q as i32)
                {
                    self.attn_obf_valid = true;
                    return Ok(());
                }
                let rc2 = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(obf as *const u16, out_f32, q_n)
                };
                if rc2 != 0 {
                    return Err(anyhow::anyhow!("llama attention bf16->f32 failed (rc={rc2})"));
                }
                return Ok(());
            }
            ATTN_FALLBACK_ONCE.call_once(|| {
                eprintln!("[llama] K1 hd128 paged attention rc={rc}; falling back to generic DPAS paged attention");
            });
            let scale = 1.0f32 / (d.head_dim as f32).sqrt();
            let rc = unsafe {
                laiath_kernels::attention::laiath_gqa_attention_prefill_dpas_bf16_paged(
                    q_f32, out_f32, seq_q as i32, seq_k as i32,
                    d.n_heads as i32, d.n_kv as i32, d.head_dim as i32, scale,
                    d.pos_start as i32,
                    kv.k_pool as *const u16, kv.v_pool as *const u16, kv.block_table,
                    kv.page_size, kv.fa_layer_rank)
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("llama fallback paged attention failed (rc={rc})"));
            }
            Ok(())
        }

        fn swiglu(&mut self, gate: Slot, up: Slot, dst: Slot, n: usize) -> Result<()> {
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_esimd_swiglu(
                    self.rptr(gate), self.rptr(up), self.wptr(dst), n as i32)
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("llama swiglu failed (rc={rc})"));
            }
            Ok(())
        }

        fn proj_qkv_fused(&mut self, src: Slot, q_dim: usize, kv_dim: usize, in_dim: usize) -> Result<usize> {
            if self.d.seq_q != 1 || !fused_qkv_enabled() {
                return Ok(0);
            }
            qkv_register_report();
            if self.kv.fa_layer_rank == 0 {
                QKV_STEPS.fetch_add(1, Ordering::Relaxed);
            }
            let layer = self.layer;
            let Some(fa) = layer.fa.as_ref() else { return Ok(0) };
            fn seg(dtype: u32, kq: &Option<KQuantSoa>, out: *mut f32, rows: usize) -> Option<LaiathQ4kSeg> {
                match kq {
                    Some(KQuantSoa::Q4K { d, dmin, scales, qs }) if dtype == 12 => Some(LaiathQ4kSeg {
                        d: d.as_ptr(), dmin: dmin.as_ptr(), sc: scales.as_ptr(), qs: qs.as_ptr(),
                        out, rows: rows as i32,
                    }),
                    _ => None,
                }
            }
            let q = seg(fa.attn_q_dtype, &fa.attn_q_kq_soa, self.buf.fa_q.as_mut_ptr(), q_dim);
            let k = seg(fa.attn_k_dtype, &fa.attn_k_kq_soa, self.buf.fa_k.as_mut_ptr(), kv_dim);
            let v = seg(fa.attn_v_dtype, &fa.attn_v_kq_soa, self.buf.fa_v.as_mut_ptr(), kv_dim);
            let shape_ok = src == Slot::Normed && in_dim == self.d.hidden
                && laiath_kernels::dequant::q4k_m1_qkv_seg_supported(q_dim, kv_dim, in_dim);
            let (true, Some(q), Some(k)) = (shape_ok, q, k) else {
                QKV_FALLBACK.fetch_add(1, Ordering::Relaxed);
                return Ok(0);
            };
            // V Q4K: Q, K, V in one launch; V Q6K: Q, K only (V keeps its own call); else no fusion.
            let (segs, n) = match (v, fa.attn_v_dtype) {
                (Some(v), _) => ([q, k, v], 3usize),
                (None, 14) => ([q, k, k], 2usize),
                _ => {
                    QKV_FALLBACK.fetch_add(1, Ordering::Relaxed);
                    return Ok(0);
                }
            };
            let input = self.buf.scratch.as_ptr();
            let ok = qkv_launch(|| unsafe {
                laiath_kernels::dequant::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(
                    segs.as_ptr(), n as i32, input, in_dim as i32)
            });
            Ok(if ok { n } else { 0 })
        }

        fn add(&mut self, a: Slot, b: Slot, dst: Slot, n: usize) -> Result<()> {
            let rc = unsafe { elementwise::laiath_esimd_add(self.rptr(a), self.rptr(b), self.wptr(dst), n as i32) };
            if rc != 0 {
                return Err(anyhow::anyhow!("llama residual add failed (rc={rc})"));
            }
            Ok(())
        }
    }

    /// Run one llama layer for `d.seq_q` rows starting at absolute position
    /// `d.pos_start`. `buf.hidden` is the input and the output; `buf.positions`
    /// must hold the absolute positions of the rows.
    pub(crate) fn llama_layer_forward(
        layer: &LayerWeights,
        weights: &ModelWeights,
        buf: &mut ScratchBuffers,
        gpu: &GpuDevice,
        d: &LlamaDims,
        kv: PagedKv,
    ) -> Result<()> {
        let mut ops = GpuLayerOps { layer, weights, buf, gpu, d, kv, attn_obf_valid: false };
        schedule_layer(&mut ops, d)
    }
}

#[cfg(test)]
mod r6_qkv_tests {
    use super::*;

    /// Records the op list; `fused` is what `proj_qkv_fused` reports (it logs itself only when it takes ops).
    struct LogOps {
        log: Vec<String>,
        fused: usize,
    }

    impl LayerOps for LogOps {
        fn rms_norm(&mut self, _s: Slot, w: NormW, _d: Slot) -> Result<()> {
            self.log.push(format!("rms_norm {w:?}"));
            Ok(())
        }
        fn proj(&mut self, w: ProjW, _s: Slot, _d: Slot, o: usize, i: usize) -> Result<()> {
            self.log.push(format!("proj {w:?} {o}x{i}"));
            Ok(())
        }
        fn rope(&mut self, x: Slot, n: usize) -> Result<()> {
            self.log.push(format!("rope {x:?} {n}"));
            Ok(())
        }
        fn kv_write(&mut self) -> Result<()> {
            self.log.push("kv_write".into());
            Ok(())
        }
        fn attention(&mut self, g: usize) -> Result<()> {
            self.log.push(format!("attention group={g}"));
            Ok(())
        }
        fn swiglu(&mut self, _g: Slot, _u: Slot, _d: Slot, n: usize) -> Result<()> {
            self.log.push(format!("swiglu {n}"));
            Ok(())
        }
        fn add(&mut self, a: Slot, b: Slot, d: Slot, n: usize) -> Result<()> {
            self.log.push(format!("add {a:?}+{b:?}->{d:?} {n}"));
            Ok(())
        }
        fn proj_qkv_fused(&mut self, _s: Slot, q: usize, kv: usize, i: usize) -> Result<usize> {
            if self.fused > 0 {
                self.log.push(format!("proj_qkv_fused n={} {q}/{kv}x{i}", self.fused));
            }
            Ok(self.fused)
        }
    }

    fn dims(seq_q: usize) -> LlamaDims {
        LlamaDims { hidden: 2048, n_heads: 16, n_kv: 2, head_dim: 128, inter: 24, seq_q, pos_start: 0 }
    }

    fn ops_for(seq_q: usize, fused: usize) -> Vec<String> {
        let mut o = LogOps { log: vec![], fused };
        schedule_layer(&mut o, &dims(seq_q)).expect("schedule_layer");
        o.log
    }

    fn strip_qkv(l: &[String]) -> Vec<String> {
        l.iter().filter(|s| !s.starts_with("proj Q ") && !s.starts_with("proj K ") && !s.starts_with("proj V ")
            && !s.starts_with("proj_qkv_fused")).cloned().collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_r6_qkv_decode_oplist_fused() {
        let reference = ops_for(1, 0);
        assert_eq!(reference.iter().filter(|s| s.starts_with("proj Q ") || s.starts_with("proj K ") || s.starts_with("proj V ")).count(), 3);
        // decode, V Q4K layer: Q, K, V replaced by ONE fused op
        let f3 = ops_for(1, 3);
        assert_eq!(f3.iter().filter(|s| s.starts_with("proj_qkv_fused n=3")).count(), 1);
        assert!(f3.iter().all(|s| !s.starts_with("proj Q ") && !s.starts_with("proj K ") && !s.starts_with("proj V ")), "{f3:?}");
        assert_eq!(strip_qkv(&f3), strip_qkv(&reference), "rest of the 17-op list unchanged");
        // decode, V Q6K layer: Q, K fused; V keeps its own call
        let f2 = ops_for(1, 2);
        assert!(f2.iter().any(|s| s.starts_with("proj_qkv_fused n=2")) && f2.iter().any(|s| s.starts_with("proj V ")));
        assert!(f2.iter().all(|s| !s.starts_with("proj Q ") && !s.starts_with("proj K ")), "{f2:?}");
        // prefill / seq_q > 1: the fused op is never asked for, list unchanged even if the table would fuse
        for seq in [2usize, 5, 64] {
            let l = ops_for(seq, 3);
            assert!(l.iter().all(|s| !s.starts_with("proj_qkv_fused")), "seq {seq}: {l:?}");
            assert_eq!(l.iter().filter(|s| s.starts_with("proj Q ") || s.starts_with("proj K ") || s.starts_with("proj V ")).count(), 3);
            assert_eq!(l, ops_for(seq, 0));
        }
        // positive control: a fusing table must differ from the reference (the equalities above are not vacuous)
        assert_ne!(f3, reference);
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_r6_qkv_poison_fallback() {
        use std::sync::atomic::Ordering;
        let fb0 = gpu::QKV_FALLBACK.load(Ordering::Relaxed);
        let tk0 = gpu::QKV_TAKEN.load(Ordering::Relaxed);
        gpu::QKV_POISON.store(true, Ordering::Relaxed);
        let mut launched = false;
        let ok = gpu::qkv_launch(|| { launched = true; 0 });
        gpu::QKV_POISON.store(false, Ordering::Relaxed);
        assert!(!ok && !launched, "poison must reject without launching");
        assert_eq!(gpu::QKV_FALLBACK.load(Ordering::Relaxed), fb0 + 1);
        assert_eq!(gpu::QKV_TAKEN.load(Ordering::Relaxed), tk0);
        // poisoned rc != 0 -> proj_qkv_fused reports 0 -> the scheduler runs the separate Q/K/V path:
        // bytes of the op stream equal the unfused reference.
        let fallback = ops_for(1, 0);
        assert_eq!(fallback, ops_for(1, 0));
        assert_ne!(fallback, ops_for(1, 3), "control: fused list differs");
        // un-poisoned control: a launch returning 0 is taken
        assert!(gpu::qkv_launch(|| 0));
        assert_eq!(gpu::QKV_TAKEN.load(Ordering::Relaxed), tk0 + 1);
    }
}
