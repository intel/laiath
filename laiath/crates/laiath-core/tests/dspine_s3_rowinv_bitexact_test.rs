// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FIX7 2a-c1b (U6): the batched-N AR decode on the f32 GDN carrier.
//!
//! * `ar_batched_eq_solo_bits`: N in 2..=5 batched AR steps teacher-forced with
//!   each session's own solo `decode_step` chain; prints
//!   `AR_BATCHED_LOGITS n=<k> steps=8 rows_differ=<k> first=<..> max_abs=<d>`
//!   (data, not asserted: the attention / GEMV families are not row-invariant yet).
//! * `ar_batched_then_solo_bits`: k batched AR steps, then one solo `decode_step`
//!   on session 0. Asserts the hand-off: the f32 recurrent state the solo step
//!   reads (after its `flush_gdn_f32_shadow`) is bit-equal to the f32 state the
//!   batched rounds left (no bf16 truncation), and the conv f32 mirror equals the
//!   bf16 conv widened; prints `AR_THEN_SOLO state_differ=<k>` (asserted 0) and
//!   `AR_THEN_SOLO_CHAIN state_differ=<k>` vs a pure solo chain (data).
//!
//! Gate: `LAIATH_TEST_GPU=1` and `LAIATH_TEST_QWEN_GGUF`, else prints `SKIP:`.
#![cfg(feature = "sycl")]

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    batched_decode_n_sessions_qwen, decode_step, prefill_with_cache_qwen, GpuSessionCache,
};
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

const BASE: &str = "Here is a list of animals with facts. Summarize the list, then rewrite each fact as a short Rust doc comment. ";
const LENS: [usize; 5] = [40, 300, 2100, 600, 1200];
const STEPS: usize = 8;

fn prompt_tokens(tok: &Tokenizer, len: usize) -> Vec<u32> {
    let mut text = String::new();
    let mut i = 0usize;
    loop {
        let ids = tok.apply_chat_template(&[ChatMessage::user(&text)], true, Some(false));
        if ids.len() >= len {
            let tail = 12usize.min(len / 2);
            let mut out = ids[..len - tail].to_vec();
            out.extend_from_slice(&ids[ids.len() - tail..]);
            return out;
        }
        let add = ((len - ids.len()) / 40).max(1);
        for _ in 0..add {
            i += 1;
            text.push_str(&format!("{i}. Animal{} - fact number {i}. {BASE}\n", (b'A' + (i % 26) as u8) as char));
        }
    }
}

struct Md { gpu: GpuDevice, w: ModelWeights, eos: u32, tok: Tokenizer }

fn load() -> Option<Md> {
    if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
        println!("SKIP: LAIATH_TEST_GPU != 1");
        return None;
    }
    let Ok(path) = std::env::var("LAIATH_TEST_QWEN_GGUF") else {
        println!("SKIP: LAIATH_TEST_QWEN_GGUF unset");
        return None;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("tok");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("soa");
    let eos = tok.eos_token_id;
    Some(Md { gpu, w, eos, tok })
}

fn prefill(md: &Md, p: &[u32], extra: usize) -> (Session, GpuSessionCache, u32) {
    let w = &md.w;
    let mc = p.len() + extra;
    let mut s = Session::new_paged(&w.layer_types, w.n_kv_heads, w.head_dim, mc, w.config.gdn_geometry());
    let mut c = GpuSessionCache::from_session_standalone(&s, w, &md.gpu).expect("cache");
    if let Some(coord) = c.coord.clone() { c.allocate_paged_blocks(&coord, mc).expect("blocks"); }
    let mut emb: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    let pre = prefill_with_cache_qwen(w, p, &mut s, &md.gpu, Some(&mut c), Vec::new(), &mut emb).expect("prefill");
    let f = argmax(&pre.logits);
    (s, c, f)
}

/// Solo decode chain: tokens t[0..steps+1], logits L[j] = decode_step(t[j]).
fn chain(md: &Md, p: &[u32], steps: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let (mut s, mut c, f) = prefill(md, p, steps + 80);
    let mut t = vec![f];
    let mut l = Vec::new();
    for _ in 0..steps {
        let r = decode_step(&md.w, *t.last().unwrap(), &mut s, &md.gpu, Some(&mut c), None).expect("decode_step");
        let nx = r.next_token.unwrap_or_else(|| argmax(&r.logits));
        l.push(r.logits);
        t.push(nx);
    }
    (t, l)
}

fn logits_dev(c: &GpuSessionCache, rows: usize, vocab: usize) -> Vec<f32> {
    let b = c.verify_logits_batch.as_ref().expect("verify_logits_batch");
    let mut v = vec![0f32; b.size_bytes() / 4];
    b.copy_to_host(&mut v).expect("d2h logits");
    v.truncate(rows * vocab);
    v
}

fn f32_states(c: &GpuSessionCache) -> Vec<Vec<u32>> {
    c.gdn_states.iter().map(|b| {
        let mut v = vec![0f32; b.len()];
        b.copy_to_host(&mut v).expect("d2h state");
        v.iter().map(|x| x.to_bits()).collect()
    }).collect()
}

fn f32_conv(c: &GpuSessionCache) -> Vec<Vec<u32>> {
    c.gdn_conv_states.iter().map(|b| {
        let mut v = vec![0f32; b.len()];
        b.copy_to_host(&mut v).expect("d2h conv");
        v.iter().map(|x| x.to_bits()).collect()
    }).collect()
}

fn bf16_conv_widened(c: &GpuSessionCache) -> Vec<Vec<u32>> {
    c.gdn_conv_states_bf16.iter().map(|b| {
        let mut v = vec![0u16; b.len()];
        b.copy_to_host(&mut v).expect("d2h conv bf16");
        v.iter().map(|&h| (h as u32) << 16).collect()
    }).collect()
}

fn layers_differ(a: &[Vec<u32>], b: &[Vec<u32>]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn batched_step(md: &Md, own: &mut [(Session, GpuSessionCache)], toks: &[u32]) {
    let n = own.len();
    let mut sr: Vec<&mut Session> = Vec::new();
    let mut cr: Vec<&mut GpuSessionCache> = Vec::new();
    for (s, c) in own.iter_mut() { sr.push(s); cr.push(c); }
    batched_decode_n_sessions_qwen(&md.w, toks, &mut sr, &mut cr, &md.gpu, md.eos, &vec![false; n]).expect("batched");
    md.gpu.sync();
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ar_batched_eq_solo_bits() {
    let Some(md) = load() else { return };
    let v = md.w.vocab_size;
    let prompts: Vec<Vec<u32>> = LENS.iter().map(|&l| prompt_tokens(&md.tok, l)).collect();
    let chains: Vec<(Vec<u32>, Vec<Vec<f32>>)> = prompts.iter().map(|p| chain(&md, p, STEPS)).collect();
    for n in 2..=5usize {
        let mut own: Vec<(Session, GpuSessionCache)> =
            (0..n).map(|i| { let (s, c, _) = prefill(&md, &prompts[i], 80); (s, c) }).collect();
        let mut rows_differ = 0usize;
        let mut first: Option<(usize, usize)> = None;
        let mut max_abs = 0f32;
        for step in 0..STEPS {
            let toks: Vec<u32> = (0..n).map(|i| chains[i].0[step]).collect();
            batched_step(&md, &mut own, &toks);
            let lg = logits_dev(&own[0].1, n, v);
            for i in 0..n {
                let row = &lg[i * v..(i + 1) * v];
                let rf = &chains[i].1[step];
                let mut eq = true;
                for (x, y) in row.iter().zip(rf) {
                    if x.to_bits() != y.to_bits() { eq = false; }
                    max_abs = max_abs.max((x - y).abs());
                }
                if !eq { rows_differ += 1; if first.is_none() { first = Some((step, i)); } }
            }
        }
        println!("AR_BATCHED_LOGITS n={n} steps={STEPS} rows_differ={rows_differ} first={first:?} max_abs={max_abs:.6} carrier=f32");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ar_batched_then_solo_bits() {
    let Some(md) = load() else { return };
    let k = 4usize;
    let n = 2usize;
    let prompts: Vec<Vec<u32>> = LENS[..n].iter().map(|&l| prompt_tokens(&md.tok, l)).collect();
    let chains: Vec<(Vec<u32>, Vec<Vec<f32>>)> = prompts.iter().map(|p| chain(&md, p, k + 1)).collect();

    // Pure solo chain of k+1 steps on session 0: reference f32 GDN state (data only).
    let solo_ref = {
        let (mut s, mut c, _) = prefill(&md, &prompts[0], 80);
        for j in 0..=k {
            decode_step(&md.w, chains[0].0[j], &mut s, &md.gpu, Some(&mut c), None).expect("solo");
        }
        md.gpu.sync();
        f32_states(&c)
    };

    let mut own: Vec<(Session, GpuSessionCache)> =
        (0..n).map(|i| { let (s, c, _) = prefill(&md, &prompts[i], 80); (s, c) }).collect();
    for step in 0..k {
        let toks: Vec<u32> = (0..n).map(|i| chains[i].0[step]).collect();
        batched_step(&md, &mut own, &toks);
    }
    let c0 = &mut own[0].1;
    assert!(c0.gdn_f32_shadow_dirty && c0.gdn_bf16_state_stale,
        "batched AR round must leave (dirty, stale) = (true, true)");
    let left = f32_states(c0);
    // The hand-off the solo decode_step performs first (decode.rs flush).
    c0.flush_gdn_f32_shadow();
    md.gpu.sync();
    let read = f32_states(c0);
    let state_differ = layers_differ(&left, &read);
    let conv_differ = layers_differ(&f32_conv(c0), &bf16_conv_widened(c0));
    assert!(!c0.gdn_f32_shadow_dirty && !c0.gdn_bf16_state_stale, "flush clears both flags");
    // The solo step itself runs on the carried f32 state.
    {
        let (s0, c0) = &mut own[0];
        decode_step(&md.w, chains[0].0[k], s0, &md.gpu, Some(c0), None).expect("solo after batched");
        md.gpu.sync();
    }
    let chain_differ = layers_differ(&f32_states(&own[0].1), &solo_ref);
    println!("AR_THEN_SOLO k={k} n={n} state_differ={state_differ} conv_differ={conv_differ}");
    println!("AR_THEN_SOLO_CHAIN k={k} n={n} state_differ={chain_differ} layers={}", solo_ref.len());
    assert_eq!(state_differ, 0, "solo step must read the f32 state the batched rounds left");
    assert_eq!(conv_differ, 0, "conv f32 mirror must equal the bf16 conv after the flush");
}

// ---------------------------------------------------------------------------
// FIX7 2a-c2 (U4): attention S1/S2 discriminator. The frozen v2_lgrf paged
// kernel at QLEN=4 (qhpt 4, the solo-verify / micro-batched-x4 form) against
// 4 single-row QLEN=1 launches with decode's reference arguments (qhpt 2,
// sp_blk = chunk = ladder cs), Qwen3.8-27B FA shape (24 Q / 4 KV / HD 256),
// paged bf16 K/V with the engine page size (64, lib.rs:1790) and a scrambled
// block table, so every 128/512 chunk spans a page boundary. Same synthetic
// Q/K/V on both sides. Prints `MULTIQ_Q4_BITS` per attend (data, never
// asserted); a nonzero row prints `ROW_DIFF` lines.
// ---------------------------------------------------------------------------
mod multiq_disc {
    use laiath_kernels::attention;
    use laiath_kernels::gpu::GpuDevice;

    pub const HD: usize = 256;
    pub const NQ: usize = 24;
    pub const NKV: usize = 4;
    pub const PS: usize = 64;

    pub struct Lcg(pub u64);
    impl Lcg {
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        pub fn f(&mut self) -> f32 {
            let u1 = (self.next() as f64) / (u64::MAX as f64) + 1e-12;
            let u2 = (self.next() as f64) / (u64::MAX as f64);
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos() * 0.5) as f32
        }
    }
    pub fn bf16(x: f32) -> u16 {
        half::bf16::from_f32(x).to_bits()
    }

    pub struct Kv {
        pub k: Vec<u16>,
        pub v: Vec<u16>,
        pub bt: Vec<i32>,
        pub pool_pos: usize,
    }
    pub fn make_kv(n_pos: usize, seed: u64) -> Kv {
        let (mut rk, mut rv, mut rb) = (Lcg(seed), Lcg(seed ^ 0x5555_5555), Lcg(seed ^ 0xDEAD_BEEF));
        let nb = n_pos.div_ceil(PS);
        let pool_pos = nb * PS;
        let per = NKV * HD;
        let mut bt: Vec<i32> = (0..nb as i32).collect();
        for i in (1..nb).rev() {
            let j = (rb.next() as usize) % (i + 1);
            bt.swap(i, j);
        }
        let (mut k, mut v) = (vec![0u16; pool_pos * per], vec![0u16; pool_pos * per]);
        for pos in 0..n_pos {
            let pp = bt[pos / PS] as usize * PS + pos % PS;
            for i in 0..per {
                k[pp * per + i] = bf16(rk.f());
                v[pp * per + i] = bf16(rv.f());
            }
        }
        Kv { k, v, bt, pool_pos }
    }
    pub fn cs_ladder(attend: i32) -> i32 {
        // attention_qwen.rs:1883-1888
        if attend <= 4096 { 128 } else if attend <= 8192 { 256 } else if attend <= 24000 { 512 }
        else if attend <= 48000 { 1024 } else { 2048 }
    }
    /// One launch with the engine's argument mapping (attention_qwen.rs:1924-1932).
    pub fn launch(gpu: &GpuDevice, q: &[f32], kv: &Kv, sq: usize, pos_start: i32, qhpt: i32, cs: i32) -> Vec<f32> {
        let sz = sq * NQ * HD;
        let d_q = gpu.alloc::<f32>(sz).unwrap();
        d_q.copy_from_host(q).unwrap();
        let d_k = gpu.alloc::<u16>(kv.k.len()).unwrap();
        d_k.copy_from_host(&kv.k).unwrap();
        let d_v = gpu.alloc::<u16>(kv.v.len()).unwrap();
        d_v.copy_from_host(&kv.v).unwrap();
        let d_bt = gpu.alloc::<i32>(kv.bt.len()).unwrap();
        d_bt.copy_from_host(&kv.bt).unwrap();
        let d_out = gpu.alloc::<f32>(sz).unwrap();
        let chunks = ((pos_start + sq as i32 + cs - 1) / cs) as usize;
        assert!(chunks <= 64);
        let d_po = gpu.alloc::<f32>(chunks * sz).unwrap();
        let d_pm = gpu.alloc::<f32>(chunks * sq * NQ).unwrap();
        let d_pl = gpu.alloc::<f32>(chunks * sq * NQ).unwrap();
        let scale = 1.0f32 / (HD as f32).sqrt();
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                sq as i32, kv.pool_pos as i32, NQ as i32, NKV as i32, HD as i32, scale, pos_start,
                qhpt, cs, cs, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PS as i32, 0, 0,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "v2_lgrf_paged rc={rc} sq={sq} pos_start={pos_start} qhpt={qhpt} cs={cs}");
        let mut out = vec![0f32; sz];
        d_out.copy_to_host(&mut out).unwrap();
        out
    }
}

#[test]
fn multiq_qlen4_eq_qlen1_bits() {
    use multiq_disc::*;
    if std::env::var("LAIATH_TEST_GPU").ok().as_deref() != Some("1") {
        println!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let gpu = GpuDevice::init().expect("GPU init failed");
    let row = NQ * HD;
    let mut total = 0usize;
    // (base pos, groups): attend 41..44 (cs 128) and 9001..9016 in four QLEN=4 groups (cs 512).
    for &(base, groups) in &[(40i32, 1usize), (9000i32, 4usize)] {
        let n_pos = base as usize + 4 * groups;
        let kv = make_kv(n_pos, 0x2AC2_0000 ^ base as u64);
        let mut rq = Lcg(0x51A5_0000 ^ base as u64);
        let q: Vec<f32> = (0..4 * groups * row).map(|_| rq.f()).collect();
        for g in 0..groups {
            let ps = base + 4 * g as i32;
            let qg = &q[g * 4 * row..(g + 1) * 4 * row];
            let cs4 = cs_ladder(ps + 4);
            let multi = launch(&gpu, qg, &kv, 4, ps, 4, cs4);
            for i in 0..4 {
                let a = ps + i as i32 + 1;
                let cs1 = cs_ladder(a);
                let single = launch(&gpu, &qg[i * row..(i + 1) * row], &kv, 1, ps + i as i32, 2, cs1);
                let m = &multi[i * row..(i + 1) * row];
                let mut heads = 0usize;
                let mut elems = 0usize;
                let mut max_abs = 0f32;
                for h in 0..NQ {
                    let mut first: Option<usize> = None;
                    let mut ne = 0usize;
                    for d in 0..HD {
                        let (x, y) = (single[h * HD + d], m[h * HD + d]);
                        if x.to_bits() != y.to_bits() {
                            ne += 1;
                            max_abs = max_abs.max((x - y).abs());
                            first.get_or_insert(d);
                        }
                    }
                    if ne > 0 {
                        heads += 1;
                        elems += ne;
                        let d = first.unwrap();
                        println!(
                            "ROW_DIFF attend={a} head={h} kv_head={} elems={ne} first_d={d} q1=0x{:08x} q4=0x{:08x}",
                            h / (NQ / NKV), single[h * HD + d].to_bits(), m[h * HD + d].to_bits()
                        );
                    }
                }
                total += heads;
                println!(
                    "MULTIQ_Q4_BITS attend={a} ref=qhpt2_spb_eq_cs rows_differ={heads} elems_differ={elems} max_abs={max_abs:.6} cs_q4={cs4} cs_q1={cs1} q4_row={i} pos_start_q4={ps}"
                );
            }
        }
    }
    println!("MULTIQ_Q4_BITS_TOTAL head_rows_differ={total}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
