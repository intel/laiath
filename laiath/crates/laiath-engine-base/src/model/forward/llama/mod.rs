// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Llama-arch (dense, all full attention; MiniCPM5-2B) forward driver.
//!
//! Peer of `forward/gemma4`: the three Gemma 4 dispatch points in
//! `forward/qwen/prefill.rs` (`forward_qwen`, `prefill_with_cache_qwen`,
//! `prefill_from_pos_qwen`) return into this module when
//! `arch_dispatch::is_llama(weights)`; the Qwen hot path is untouched
//!.
//!
//! - `layer.rs`   - one dense-FA layer: op order (`schedule_layer`, CPU-testable)
//!                  and its GPU op table.
//! - `prefill.rs` - embed -> layers -> final norm -> lm_head, paged KV write.

pub mod layer;

#[cfg(feature = "sycl")]
pub mod prefill;

#[cfg(feature = "sycl")]
pub mod decode;

#[cfg(feature = "sycl")]
pub use decode::decode_step_llama;
#[cfg(feature = "sycl")]
pub use prefill::{forward_llama_prefill, prefill_from_pos_llama, prefill_with_cache_llama};

/// Capability error for the entry points llama does not serve in S1
/// (batched decode, verify, MTP): never falls through to the Qwen path.
pub fn llama_capability_error(entry: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "{entry}: unsupported for arch llama (stage S1: single session, no MTP, no batched decode or verify)"
    )
}

/// Chunk-scratch plan for one prefill call. `None`: reuse the cached buffer.
/// `Some(cap)`: allocate a new buffer of `cap` rows (`bucket(new_len)`), and `cap`
/// becomes the recorded capacity as is. Never max it with the old tag: an error
/// drops the taken buffer and leaves the old tag behind, so the old tag describes
/// no live buffer (PR #181 review).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn chunk_scratch_plan(
    cached: bool,
    tagged_cap: usize,
    new_len: usize,
    bucket: impl Fn(usize) -> usize,
) -> Option<usize> {
    if cached && tagged_cap >= new_len {
        None
    } else {
        Some(bucket(new_len))
    }
}

/// Take the cached chunk scratch or allocate a replacement. A too-small cached
/// buffer is freed (slot cleared, tag 0) before `alloc`; the tag is set to the new
/// capacity only after a successful alloc, so an error leaves no stale tag.
/// The caller puts the buffer back into `slot` after use.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn take_or_alloc_chunk_scratch<T, E>(
    slot: &mut Option<T>,
    tag: &mut usize,
    new_len: usize,
    bucket: impl Fn(usize) -> usize,
    alloc: impl FnOnce(usize) -> Result<T, E>,
) -> Result<T, E> {
    // `None` plan means a cached buffer is large enough; if the slot is
    // somehow empty, fall through to a fresh allocation instead of panicking.
    if chunk_scratch_plan(slot.is_some(), *tag, new_len, &bucket).is_none() {
        if let Some(b) = slot.take() {
            return Ok(b);
        }
    }
    let alloc_len = bucket(new_len);
    *slot = None;
    *tag = 0;
    let b = alloc(alloc_len)?;
    *tag = alloc_len;
    Ok(b)
}

#[cfg(test)]
mod scratch_plan_tests {
    use super::{chunk_scratch_plan, take_or_alloc_chunk_scratch};

    /// Failed 512-row call (alloc error), then 16 rows, then 256 rows: the
    /// 256-row call must allocate, never reuse the 16-row buffer.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chunk_scratch_tag_tracks_live_buffer_after_error() {
        let bucket = |n: usize| n.next_power_of_two().max(16);
        // The "buffer" is its row capacity; the slot holds it between calls.
        let mut slot: Option<usize> = None;
        let mut tag = 0usize;
        let mut allocs: Vec<usize> = Vec::new();
        // Failing alloc for a 512-row request.
        let r = take_or_alloc_chunk_scratch(&mut slot, &mut tag, 512, bucket, |cap| {
            allocs.push(cap);
            Err::<usize, &str>("oom")
        });
        assert!(r.is_err());
        assert_eq!((slot, tag), (None, 0), "error leaves no stale tag");
        let b = take_or_alloc_chunk_scratch(&mut slot, &mut tag, 16, bucket, |cap| {
            allocs.push(cap);
            Ok::<usize, &str>(cap)
        }).unwrap();
        slot = Some(b);
        assert_eq!(tag, 16, "tag equals the live buffer's capacity");
        let b = take_or_alloc_chunk_scratch(&mut slot, &mut tag, 256, bucket, |cap| {
            allocs.push(cap);
            Ok::<usize, &str>(cap)
        }).unwrap();
        assert_eq!((tag, b), (256, 256));
        assert_eq!(allocs, vec![512, 16, 256], "the 256 call allocates");
        // Positive control: the old monotone tag would claim 512 for the 16-row buffer.
        assert_eq!(chunk_scratch_plan(true, 512, 256, bucket), None);
        assert_eq!(chunk_scratch_plan(true, 256, 256, bucket), None);
        assert_eq!(chunk_scratch_plan(false, 512, 256, bucket), Some(256));
    }
}

#[cfg(test)]
mod q6k_lm_head_role_tests {
    /// The Q6_K <8,1> lm_head config is keyed on a caller role, not a vocab size: every caller defaults to
    /// `Q6kM1Role::Default` (flags 0). Source scan of every crate's `src/`: the `LlamaLmHead` role is passed only by the
    /// llama lm_head sites (this module's `decode.rs` and `prefill.rs`, one each), and the flagged `_ex` entry / the raw flag
    /// appear only where they are defined (laiath-kernels `dequant.rs`) or forwarded from a role (engine-base `utils.rs`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q6k_lm_head_role_only_at_llama_lm_head_sites() {
        use laiath_kernels::dequant::Q6kM1Role;
        assert_eq!(Q6kM1Role::default().flags(), 0, "default Q6K m=1 role must not set the lm_head flag");
        let crates = laiath_test_meta::manifest_dir!().parent().expect("crates dir").to_path_buf();
        fn walk(d: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() { walk(&p, out); } else if p.extension().is_some_and(|x| x == "rs") { out.push(p); }
            }
        }
        let mut files = Vec::new();
        for c in std::fs::read_dir(&crates).unwrap().flatten() {
            let src = c.path().join("src");
            if src.is_dir() { walk(&src, &mut files); }
        }
        assert!(files.len() > 50, "source scan found too few files ({}) under {}", files.len(), crates.display());
        let rel = |p: &std::path::Path| p.strip_prefix(&crates).unwrap().to_string_lossy().replace('\\', "/");
        let (mut role_sites, mut ex_sites) = (Vec::new(), Vec::new());
        for f in &files {
            // code lines only (doc and line comments may name the symbols)
            let s: String = std::fs::read_to_string(f).unwrap().lines()
                .filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("
");
            let r = rel(f);
            if r == "laiath-engine-base/src/model/forward/llama/mod.rs" { continue; }   // this test names the symbols
            let n_role = s.matches("Q6kM1Role::LlamaLmHead").count();
            if n_role > 0 { role_sites.push((r.clone(), n_role)); }
            if s.contains("q6_k_soa_aosparity_ex(") || s.contains("Q6K_M1_FLAG_LM_HEAD") { ex_sites.push(r); }
        }
        role_sites.sort();
        ex_sites.sort();
        // dequant.rs defines the role (its `flags` match arm and its own unit test name LlamaLmHead).
        assert_eq!(role_sites, vec![
            ("laiath-engine-base/src/model/forward/llama/decode.rs".to_string(), 1),
            ("laiath-engine-base/src/model/forward/llama/prefill.rs".to_string(), 1),
            ("laiath-kernels/src/dequant.rs".to_string(), 2),
        ], "LlamaLmHead role passed outside the llama lm_head sites");
        assert_eq!(ex_sites, vec![
            "laiath-engine-base/src/model/utils.rs".to_string(),
            "laiath-kernels/src/dequant.rs".to_string(),
        ], "flagged Q6K entry or raw lm_head flag used outside its definition / role forwarder");
        println!("Q6K_LM_HEAD_ROLE sites={role_sites:?} ex={ex_sites:?} files_scanned={}", files.len());
    }
}

#[cfg(test)]
mod tests {
    use super::layer::{schedule_layer, LayerOps, LlamaDims, NormW, ProjW, Slot};
    use anyhow::Result;
    use std::collections::HashMap;

    const EPS: f32 = 1e-5;
    const THETA: f32 = 10000.0;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((self.0 >> 33) as u32) as f32 / (1u64 << 31) as f32) - 0.5
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    struct W {
        attn_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    fn make_weights(d: &LlamaDims) -> W {
        let mut r = Rng(7);
        let (q, kv) = (d.n_heads * d.head_dim, d.n_kv * d.head_dim);
        W {
            attn_norm: r.vec(d.hidden, 1.0).iter().map(|x| 1.0 + x).collect(),
            ffn_norm: r.vec(d.hidden, 1.0).iter().map(|x| 1.0 + x).collect(),
            wq: r.vec(q * d.hidden, 1.0),
            wk: r.vec(kv * d.hidden, 1.0),
            wv: r.vec(kv * d.hidden, 1.0),
            wo: r.vec(d.hidden * q, 1.0),
            gate: r.vec(d.inter * d.hidden, 1.0),
            up: r.vec(d.inter * d.hidden, 1.0),
            down: r.vec(d.hidden * d.inter, 1.0),
        }
    }

    // ---- independent monolithic reference (per token, explicit loops) ------

    fn ref_rms(x: &[f32], w: &[f32]) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let s = 1.0 / (ms + EPS).sqrt();
        x.iter().zip(w).map(|(v, g)| v * s * g).collect()
    }

    fn ref_mv(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
        let n = x.len();
        (0..out).map(|o| (0..n).map(|i| w[o * n + i] * x[i]).sum()).collect()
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

    fn ref_layer(x: &[f32], w: &W, d: &LlamaDims) -> Vec<f32> {
        let (hd, nh, nkv) = (d.head_dim, d.n_heads, d.n_kv);
        let mut q = vec![];
        let mut k = vec![];
        let mut v = vec![];
        for t in 0..d.seq_q {
            let n = ref_rms(&x[t * d.hidden..(t + 1) * d.hidden], &w.attn_norm);
            let mut qt = ref_mv(&w.wq, &n, nh * hd);
            let mut kt = ref_mv(&w.wk, &n, nkv * hd);
            for h in 0..nh {
                ref_rope(&mut qt[h * hd..(h + 1) * hd], t);
            }
            for h in 0..nkv {
                ref_rope(&mut kt[h * hd..(h + 1) * hd], t);
            }
            q.push(qt);
            k.push(kt);
            v.push(ref_mv(&w.wv, &n, nkv * hd));
        }
        let mut out = vec![];
        for t in 0..d.seq_q {
            let mut ctx = vec![0f32; nh * hd];
            for h in 0..nh {
                let kvh = h * nkv / nh; // GQA: q head h -> kv head
                let sc: Vec<f32> = (0..=t)
                    .map(|j| {
                        (0..hd).map(|e| q[t][h * hd + e] * k[j][kvh * hd + e]).sum::<f32>()
                            / (hd as f32).sqrt()
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                let z: f32 = ex.iter().sum();
                for (j, e) in ex.iter().enumerate() {
                    for c in 0..hd {
                        ctx[h * hd + c] += e / z * v[j][kvh * hd + c];
                    }
                }
            }
            let o = ref_mv(&w.wo, &ctx, d.hidden);
            let h1: Vec<f32> = (0..d.hidden).map(|i| x[t * d.hidden + i] + o[i]).collect();
            let m = ref_rms(&h1, &w.ffn_norm);
            let g = ref_mv(&w.gate, &m, d.inter);
            let u = ref_mv(&w.up, &m, d.inter);
            let act: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let dn = ref_mv(&w.down, &act, d.hidden);
            out.extend((0..d.hidden).map(|i| h1[i] + dn[i]));
        }
        out
    }

    // ---- CPU op table the scheduler runs against ---------------------------

    struct CpuOps<'a> {
        w: &'a W,
        d: LlamaDims,
        slots: HashMap<Slot, Vec<f32>>,
        kc: Vec<f32>,
        vc: Vec<f32>,
        log: Vec<String>,
        /// mutation: adjacent-pair RoPE instead of rotate_half.
        rope_adjacent: bool,
        /// mutation: interleaved GQA mapping (h % n_kv) instead of h / group.
        gqa_interleaved: bool,
    }

    impl<'a> CpuOps<'a> {
        fn new(w: &'a W, d: LlamaDims, hidden: Vec<f32>) -> Self {
            let mut slots = HashMap::new();
            slots.insert(Slot::Hidden, hidden);
            Self {
                w, d, slots, kc: vec![], vc: vec![], log: vec![],
                rope_adjacent: false, gqa_interleaved: false,
            }
        }
        fn get(&self, s: Slot) -> &Vec<f32> {
            self.slots.get(&s).unwrap_or_else(|| panic!("slot {s:?} read before write"))
        }
    }

    impl LayerOps for CpuOps<'_> {
        fn rms_norm(&mut self, src: Slot, w: NormW, dst: Slot) -> Result<()> {
            self.log.push(format!("rms_norm {w:?}"));
            let g = if w == NormW::Attn { &self.w.attn_norm } else { &self.w.ffn_norm };
            let x = self.get(src);
            let y: Vec<f32> = x.chunks(self.d.hidden).flat_map(|r| ref_rms(r, g)).collect();
            self.slots.insert(dst, y);
            Ok(())
        }

        fn proj(&mut self, w: ProjW, src: Slot, dst: Slot, out_dim: usize, in_dim: usize) -> Result<()> {
            self.log.push(format!("proj {w:?} {out_dim}x{in_dim}"));
            let m = match w {
                ProjW::Q => &self.w.wq,
                ProjW::K => &self.w.wk,
                ProjW::V => &self.w.wv,
                ProjW::O => &self.w.wo,
                ProjW::Gate => &self.w.gate,
                ProjW::Up => &self.w.up,
                ProjW::Down => &self.w.down,
            };
            let y: Vec<f32> = self.get(src).chunks(in_dim).flat_map(|r| ref_mv(m, r, out_dim)).collect();
            self.slots.insert(dst, y);
            Ok(())
        }

        fn rope(&mut self, x: Slot, n_heads: usize) -> Result<()> {
            self.log.push(format!("rope {x:?} {n_heads}"));
            let hd = self.d.head_dim;
            let mut v = self.get(x).clone();
            for t in 0..self.d.seq_q {
                let pos = (self.d.pos_start + t) as f32;
                for h in 0..n_heads {
                    let base = (t * n_heads + h) * hd;
                    for i in 0..hd / 2 {
                        let (ia, ib) = if self.rope_adjacent { (2 * i, 2 * i + 1) } else { (i, i + hd / 2) };
                        let ang = pos * THETA.powf(-(2.0 * i as f32) / hd as f32);
                        let (s, c) = ang.sin_cos();
                        let (a, b) = (v[base + ia], v[base + ib]);
                        v[base + ia] = a * c - b * s;
                        v[base + ib] = b * c + a * s;
                    }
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

        fn attention(&mut self, group: usize) -> Result<()> {
            self.log.push(format!("attention group={group}"));
            let d = self.d;
            let kvw = d.n_kv * d.head_dim;
            let q = self.get(Slot::Q).clone();
            let mut ctx = vec![0f32; d.seq_q * d.n_heads * d.head_dim];
            for t in 0..d.seq_q {
                let n_k = d.pos_start + t + 1;
                for h in 0..d.n_heads {
                    let kvh = if self.gqa_interleaved { h % d.n_kv } else { h / group };
                    let qh = &q[(t * d.n_heads + h) * d.head_dim..][..d.head_dim];
                    let sc: Vec<f32> = (0..n_k)
                        .map(|j| {
                            let kh = &self.kc[j * kvw + kvh * d.head_dim..][..d.head_dim];
                            qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() / (d.head_dim as f32).sqrt()
                        })
                        .collect();
                    let m = sc.iter().cloned().fold(f32::MIN, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
                    let z: f32 = ex.iter().sum();
                    for (j, e) in ex.iter().enumerate() {
                        for c in 0..d.head_dim {
                            ctx[(t * d.n_heads + h) * d.head_dim + c] += e / z * self.vc[j * kvw + kvh * d.head_dim + c];
                        }
                    }
                }
            }
            self.slots.insert(Slot::Ctx, ctx);
            Ok(())
        }

        fn swiglu(&mut self, gate: Slot, up: Slot, dst: Slot, n: usize) -> Result<()> {
            self.log.push(format!("swiglu {n}"));
            let y: Vec<f32> = self.get(gate).iter().zip(self.get(up)).take(n)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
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

    fn tiny() -> LlamaDims {
        LlamaDims { hidden: 16, n_heads: 4, n_kv: 2, head_dim: 8, inter: 24, seq_q: 5, pos_start: 0 }
    }

    fn run(w: &W, d: &LlamaDims, x: &[f32], adjacent: bool, interleaved: bool) -> (Vec<f32>, Vec<String>) {
        let mut ops = CpuOps::new(w, *d, x.to_vec());
        ops.rope_adjacent = adjacent;
        ops.gqa_interleaved = interleaved;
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
    fn llama_layer_cpu_reference_matches_tiny() {
        let d = tiny();
        let w = make_weights(&d);
        let x = Rng(99).vec(d.seq_q * d.hidden, 2.0);
        let want = ref_layer(&x, &w, &d);

        let (got, log) = run(&w, &d, &x, false, false);
        let diff = max_diff(&got, &want);
        assert!(diff < 1e-4, "scheduled layer != reference, max diff {diff}");

        // Op order and shapes (q_dim 32, kv_dim 16, hidden 16, inter 24, n = 5*16).
        let expect = [
            "rms_norm Attn", "proj Q 32x16", "proj K 16x16", "proj V 16x16",
            "rope Q 4", "rope K 2", "kv_write", "attention group=2",
            "proj O 16x32", "add Hidden+AttnOut->Hidden 80",
            "rms_norm Ffn", "proj Gate 24x16", "proj Up 24x16", "swiglu 120",
            "proj Down 16x24", "add Hidden+MlpOut->Hidden 80",
        ];
        assert_eq!(log, expect, "op order / shapes");

        // Positive controls: each mutation must change the output, so the
        // equality above cannot hold for a wrong RoPE pair layout or GQA map.
        let (adj, _) = run(&w, &d, &x, true, false);
        let d_adj = max_diff(&adj, &want);
        assert!(d_adj > 1e-3, "adjacent-pair RoPE control not detected (diff {d_adj})");
        let (il, _) = run(&w, &d, &x, false, true);
        let d_il = max_diff(&il, &want);
        assert!(d_il > 1e-3, "interleaved GQA control not detected (diff {d_il})");
        println!("LLAMA-LAYER-CPU diff={diff:.2e} rope_ctrl={d_adj:.3} gqa_ctrl={d_il:.3}");
    }
}
