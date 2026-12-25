// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpine S2 device parity binary (plan C-GPU-PARITY, testset case V20).
//!
//! One binary holds the parity tests of the three kernel-routing items of
//! `.laiath/tasks/11-09-dspine-qwen38-27b-s2-quality/plan.md` (KA draft
//! attention, KB bridge / tables / refinement, KC target verify). Each test
//! runs only with `LAIATH_TEST_GPU=1` and prints `SKIP: <reason>` when none of
//! its rows ran. Env: `LAIATH_TEST_QWEN_GGUF` (target), `LAIATH_TEST_DSPINE_GGUF`
//! (draft).
//!
//! Run (V20):
//!   cd laiath && LAIATH_TEST_GPU=1 LAIATH_TEST_QWEN_GGUF=<target gguf> \
//!     cargo test --release --features sycl -p laiath-core \
//!     --test dspine_s2_gpu_parity_test -- <names> --exact --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    decode_step, decode_step_fast, fast_batched_verify_qwen, prefill_with_cache_qwen,
    GpuSessionCache,
};
use laiath_core::model::gdn_pertok_pool::GdnPertokPool;
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::utils::RowInvariantMultiM;
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

fn gpu_enabled() -> bool {
    std::env::var("LAIATH_TEST_GPU").ok().as_deref() == Some("1")
}

// ---------------------------------------------------------------------------
// KC — target verify at m = 4/8/12/16 equals the chained AR decode (RT-1).
// ---------------------------------------------------------------------------

/// Verify widths the DSpine engine accepts (`--dspine-width`, plan C-ABI).
const KC_WIDTHS: [usize; 4] = [4, 8, 12, 16];
/// Chain length: the widest verify (16) needs 16 fed tokens + its bonus.
const KC_CHAIN: usize = 16 + 1;
const KC_PROMPT: &str =
    "Write a short Python function that returns the n-th Fibonacci number, then explain how it works.";

fn top2(logits: &[f32]) -> ((u32, f32), (u32, f32)) {
    let (mut a, mut b) = ((0u32, f32::NEG_INFINITY), (0u32, f32::NEG_INFINITY));
    for (i, &x) in logits.iter().enumerate() {
        if x > a.1 {
            b = a;
            a = (i as u32, x);
        } else if x > b.1 {
            b = (i as u32, x);
        }
    }
    (a, b)
}

/// KC: one `fast_batched_verify_qwen` (run under the same `RowInvariantMultiM`
/// scope as `dspine_verify_step`) at width m over the model's own greedy
/// chain must predict exactly the chain (`next_tokens[i] == chain[i+1]` for
/// every i < m, bonus row included), each m from a fresh prefill. The chain is
/// 16 chained `decode_step_fast` calls; a second chain through `decode_step`
/// (same decode body, logits copied to host) supplies the reference logits for
/// `max_logit_delta` (max |verify - decode| over all rows and vocab) and the
/// AR-side `min_top2_margin`; its tokens must equal the fast chain.
/// Tolerance: token equality is exact; the logit delta is reported, not gated.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen_verify_decode_chain_m4_m8_m12_m16() {
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let Ok(path) = std::env::var("LAIATH_TEST_QWEN_GGUF") else {
        eprintln!("SKIP: LAIATH_TEST_QWEN_GGUF not set");
        return;
    };

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
    // Builds the K-quant SOA shadows (incl. the Q6_K `output_kq_soa` the
    // multi-M LM head reads), as the engine init does.
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let vocab = weights.vocab_size;
    let eos = tokenizer.eos_token_id;

    let prompt = tokenizer.apply_chat_template(&[ChatMessage::user(KC_PROMPT)], true, Some(false));
    let prompt_len = prompt.len();
    let max_context = prompt_len + KC_CHAIN + 16;
    eprintln!(
        "[kc] gguf={path} device={} prompt_len={prompt_len} vocab={vocab} n_heads={} n_kv={} head_dim={} output_dtype={}",
        gpu.device_name(), weights.n_heads, weights.n_kv_heads, weights.head_dim, weights.output_dtype,
    );

    let layer_types = weights.layer_types.clone();
    let prefill_fresh = || -> (Session, GpuSessionCache, u32) {
        let mut sess = Session::new_paged(
            &layer_types, weights.n_kv_heads, weights.head_dim, max_context,
            weights.config.gdn_geometry(),
        );
        let mut cache = GpuSessionCache::from_session_standalone(&sess, &weights, &gpu)
            .expect("from_session_standalone");
        // Blocks for the whole chain up front: the device block table is the
        // identity, so no position aliases block 0.
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, max_context).expect("allocate_paged_blocks");
        }
        let mut emb: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
        let pre = prefill_with_cache_qwen(
            &weights, &prompt, &mut sess, &gpu, Some(&mut cache), Vec::new(), &mut emb,
        ).expect("prefill");
        let first = argmax(&pre.logits);
        (sess, cache, first)
    };

    // Chain A: the AR fast path (what N=1 greedy serves without spec).
    let (mut sess, mut cache, first) = prefill_fresh();
    let mut chain = vec![first];
    for _ in 1..KC_CHAIN {
        let r = decode_step_fast(
            &weights, *chain.last().unwrap(), &mut sess, &gpu, Some(&mut cache),
            eos, /*mask_eos=*/ false, /*want_hidden=*/ false,
        ).expect("decode_step_fast");
        chain.push(r.next_token);
    }
    drop((sess, cache));
    eprintln!("[kc] chain={chain:?}");
    eprintln!("[kc] chain_text={:?}", tokenizer.decode(&chain));

    // Chain B: same decode body with logits to host. Row i = logits after
    // feeding chain[i] (predicts chain[i+1]).
    let (mut sess, mut cache, first_b) = prefill_fresh();
    assert_eq!(first_b, first, "prefill argmax differs between two fresh prefills");
    let mut ref_logits: Vec<Vec<f32>> = Vec::with_capacity(KC_CHAIN - 1);
    for i in 0..KC_CHAIN - 1 {
        let r = decode_step(&weights, chain[i], &mut sess, &gpu, Some(&mut cache), None)
            .expect("decode_step");
        let tok = r.next_token.unwrap_or_else(|| argmax(&r.logits));
        assert_eq!(
            tok, chain[i + 1],
            "decode_step and decode_step_fast disagree at chain index {}", i + 1,
        );
        ref_logits.push(r.logits);
    }
    drop((sess, cache));
    let ar_margins: Vec<f32> = ref_logits.iter().map(|l| { let (a, b) = top2(l); a.1 - b.1 }).collect();
    eprintln!("[kc] ar_top2_margins={:?}", ar_margins.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>());

    let mut failed: Vec<usize> = Vec::new();
    for &m in &KC_WIDTHS {
        let (mut sess, mut cache, first_m) = prefill_fresh();
        assert_eq!(first_m, first, "prefill argmax differs between two fresh prefills");
        let mut pool = GdnPertokPool::new(1);
        // The scope `dspine_verify_step` holds (inert for m <= 15).
        let ri = RowInvariantMultiM::enter();
        let res = fast_batched_verify_qwen(
            &weights, &chain[..m], &mut sess, &gpu, &mut cache, &mut pool, 0,
            eos, /*mask_eos=*/ false, /*want_hidden=*/ false,
        ).expect("fast_batched_verify_qwen");
        drop(ri);
        let mut vlog = vec![0.0f32; m * vocab];
        cache.verify_logits_batch.as_ref().expect("verify_logits_batch")
            .copy_to_host(&mut vlog).expect("verify logits d2h");

        let mut max_delta = 0.0f32;
        let mut nonfinite = 0usize;
        let mut first_div: Option<usize> = None;
        for i in 0..m {
            let row = &vlog[i * vocab..(i + 1) * vocab];
            for (x, y) in row.iter().zip(ref_logits[i].iter()) {
                if !x.is_finite() { nonfinite += 1; continue; }
                max_delta = max_delta.max((x - y).abs());
            }
            if res.next_tokens[i] != chain[i + 1] && first_div.is_none() {
                first_div = Some(i);
            }
        }
        let min_margin = ar_margins[..m].iter().cloned().fold(f32::INFINITY, f32::min);
        let equal = first_div.is_none() && nonfinite == 0;
        println!(
            "VERIFY_CHAIN m={m} equal={} max_logit_delta={max_delta:.4} min_top2_margin={min_margin:.4}",
            equal as u8,
        );
        eprintln!("[kc] m={m} verify_next={:?} nonfinite={nonfinite}", res.next_tokens);
        if let Some(i) = first_div {
            let row = &vlog[i * vocab..(i + 1) * vocab];
            let (va, vb) = top2(row);
            let (aa, ab) = top2(&ref_logits[i]);
            println!(
                "VERIFY_CHAIN_DIVERGE m={m} row={i} ar={} verify={} ar_top2=({},{:.4}),({},{:.4}) ar_margin={:.4} \
                 verify_top2=({},{:.4}),({},{:.4}) verify_margin={:.4}",
                chain[i + 1], res.next_tokens[i], aa.0, aa.1, ab.0, ab.1, aa.1 - ab.1,
                va.0, va.1, vb.0, vb.1, va.1 - vb.1,
            );
        }
        if !equal { failed.push(m); }
    }
    assert!(failed.is_empty(), "verify != decode chain at m={failed:?}");
}

// ---------------------------------------------------------------------------
// KB — D23 device layout, bridge write, TG/TSV tables, refinement scorer.
// Contract + tolerances: .laiath/tasks/11-09-dspine-qwen38-27b-s2-quality/
// kernel/KB-design.md section 5. Oracle: spec_decode::dspine_ref (C-REF).
// ---------------------------------------------------------------------------
mod kb {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::PathBuf;

    use laiath_core::model::gguf::GgufFile;
    use laiath_kernels::dspine as kd;
    use laiath_kernels::gpu::{laiath_gpu_memcpy_d2h, DeviceBuffer, GpuDevice};
    use laiath_model::reference::dequant::{dequantize_q4_k, dequantize_q6_k};

    pub const H: usize = 5120;
    pub const C: usize = 1024;
    pub const R: usize = 512;
    pub const V: usize = 248_320;
    pub const T: usize = 16;
    pub const L: usize = 5;
    pub const K: usize = kd::DSPINE_REFINE_K;
    pub const MASK_ID: u32 = 248_070;
    pub const BRIDGE_EPS: f32 = 1e-6;
    pub const CHUNK: usize = 8192;

    pub fn bf(x: f32) -> f32 {
        half::bf16::from_f32(x).to_f32()
    }
    pub fn bfu(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    pub fn env_path(key: &str) -> Option<PathBuf> {
        let p = PathBuf::from(std::env::var(key).ok()?);
        p.exists().then_some(p)
    }

    /// Raw bytes + dtype of one GGUF tensor.
    pub fn tensor_bytes(g: &GgufFile, f: &mut File, name: &str) -> (Vec<u8>, u32) {
        let info = g.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
        let n: u64 = info.dims.iter().product();
        let size = match info.dtype {
            0 => n * 4,
            30 => n * 2,
            12 => n / 256 * 144,
            14 => n / 256 * 210,
            d => panic!("tensor {name}: dtype {d} not handled by the KB test reader"),
        };
        let off = g.tensor_data_offset(info);
        f.seek(SeekFrom::Start(off)).expect("seek");
        let mut buf = vec![0u8; size as usize];
        f.read_exact(&mut buf).expect("read tensor");
        (buf, info.dtype)
    }
    pub fn as_u16(b: &[u8]) -> Vec<u16> {
        b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
    pub fn as_f32(b: &[u8], dtype: u32) -> Vec<f32> {
        match dtype {
            0 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            30 => as_u16(b).into_iter().map(bfu).collect(),
            d => panic!("as_f32: dtype {d}"),
        }
    }
    pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let d = gpu.alloc::<T>(v.len()).expect("alloc");
        d.copy_from_host(v).expect("h2d");
        d
    }
    pub fn down<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        d.copy_to_host(&mut v).expect("d2h");
        v
    }
    /// D2H `n` elements starting at element `off` of a device buffer.
    pub fn down_at<T: Copy + Default>(d: &DeviceBuffer<T>, off: usize, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        let sz = std::mem::size_of::<T>();
        let rc = unsafe {
            laiath_gpu_memcpy_d2h(v.as_mut_ptr() as *mut u8, (d.as_ptr() as *const u8).add(off * sz), (n * sz) as i64)
        };
        assert_eq!(rc, 0, "d2h at offset");
        v
    }

    /// Host f32 of one codebook row (Q4_K AOS dequant in f64 cast to f32, or BF16).
    pub fn codebook_row_host(bytes: &[u8], dtype: u32, id: usize) -> Vec<f32> {
        match dtype {
            12 => {
                let rb = C / 256 * 144;
                let row = &bytes[id * rb..(id + 1) * rb];
                let mut out = Vec::with_capacity(C);
                let mut tmp = [0f64; 256];
                for blk in row.chunks_exact(144) {
                    dequantize_q4_k(blk, &mut tmp);
                    out.extend(tmp.iter().map(|&x| x as f32));
                }
                out
            }
            30 => as_u16(&bytes[id * C * 2..(id + 1) * C * 2]).into_iter().map(bfu).collect(),
            d => panic!("codebook dtype {d}"),
        }
    }
    /// Host f32 of one Q6_K head row (AOS bytes), the KB "head row" (exact product, one rounding).
    pub fn head_row_host(aos: &[u8], id: usize) -> Vec<f32> {
        let rb = H / 256 * 210;
        let mut out = Vec::with_capacity(H);
        let mut tmp = [0f64; 256];
        for blk in aos[id * rb..(id + 1) * rb].chunks_exact(210) {
            dequantize_q6_k(blk, &mut tmp);
            out.extend(tmp.iter().map(|&x| x as f32));
        }
        out
    }

    /// The draft bridge tensors in the D23 layout (KB-design.md section 1),
    /// uploaded by this test from the GGUF bytes, plus host copies for C-REF.
    pub struct D23 {
        pub read: Vec<DeviceBuffer<u16>>,
        pub write: Vec<DeviceBuffer<u16>>,
        pub packed_w: DeviceBuffer<u16>,
        pub gate_b: DeviceBuffer<f32>,
        pub codebook: DeviceBuffer<u8>,
        pub cb_dtype: u32,
        pub next_norm: Vec<DeviceBuffer<f32>>,
        pub h_read: Vec<Vec<u16>>,
        pub h_write: Vec<Vec<u16>>,
        pub h_packed: Vec<u16>,
        pub h_gate_b: Vec<f32>,
        pub h_cb: Vec<u8>,
        pub h_next_norm: Vec<Vec<f32>>,
        pub rms_eps: f32,
    }

    pub fn load_d23(gpu: &GpuDevice, path: &PathBuf) -> D23 {
        let g = GgufFile::open(path).expect("open draft gguf");
        let mut f = File::open(path).expect("open draft file");
        let rms_eps = g.get_f32("dflash.attention.layer_norm_rms_epsilon").expect("rms eps");
        let mut h_read = Vec::new();
        let mut h_write = Vec::new();
        let mut h_next_norm = Vec::new();
        for l in 0..L {
            let (b, dt) = tensor_bytes(&g, &mut f, &format!("blk.{l}.dspine_read.weight"));
            assert_eq!(dt, 30);
            h_read.push(as_u16(&b));
            let (b, dt) = tensor_bytes(&g, &mut f, &format!("blk.{l}.dspine_write.weight"));
            assert_eq!(dt, 30);
            h_write.push(as_u16(&b));
            let nn = if l + 1 < L { format!("blk.{}.attn_norm.weight", l + 1) } else { "output_norm.weight".into() };
            let (b, dt) = tensor_bytes(&g, &mut f, &nn);
            h_next_norm.push(as_f32(&b, dt));
        }
        let mut h_packed = Vec::with_capacity(3 * R * C);
        for name in ["dspine_gate.weight", "dspine_pred_gate.weight", "dspine_prev.weight"] {
            let (b, dt) = tensor_bytes(&g, &mut f, name);
            assert_eq!(dt, 30);
            h_packed.extend(as_u16(&b));
        }
        assert_eq!(h_packed.len(), 3 * R * C);
        let (b, dt) = tensor_bytes(&g, &mut f, "dspine_gate.bias");
        let h_gate_b = as_f32(&b, dt);
        let (h_cb, cb_dtype) = tensor_bytes(&g, &mut f, "dspine_codebook.weight");
        D23 {
            read: h_read.iter().map(|v| up(gpu, v)).collect(),
            write: h_write.iter().map(|v| up(gpu, v)).collect(),
            packed_w: up(gpu, &h_packed),
            gate_b: up(gpu, &h_gate_b),
            codebook: up(gpu, &h_cb),
            cb_dtype,
            next_norm: h_next_norm.iter().map(|v| up(gpu, v)).collect(),
            h_read,
            h_write,
            h_packed,
            h_gate_b,
            h_cb,
            h_next_norm,
            rms_eps,
        }
    }

    /// Target `output.weight` (Q6_K): AOS host bytes + SOA device planes.
    pub struct Head {
        pub aos: Vec<u8>,
        pub ql: DeviceBuffer<u8>,
        pub qh: DeviceBuffer<u8>,
        pub sc: DeviceBuffer<u8>,
        pub d: DeviceBuffer<u8>,
    }
    pub fn load_head(gpu: &GpuDevice, path: &PathBuf) -> Head {
        let g = GgufFile::open(path).expect("open target gguf");
        let mut f = File::open(path).expect("open target file");
        let (aos, dt) = tensor_bytes(&g, &mut f, "output.weight");
        assert_eq!(dt, 14, "target output.weight must be Q6_K");
        let (ql, qh, sc, d) = laiath_core::model::weights::split_q6k_to_soa(&aos);
        Head { ql: up(gpu, &ql), qh: up(gpu, &qh), sc: up(gpu, &sc), d: up(gpu, &d), aos }
    }

    /// Deterministic pseudo-hidden rows (xorshift, per-row scale 0.5..4.5).
    pub fn pseudo_rows(seed: u64, t: usize) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v = Vec::with_capacity(t * H);
        for row in 0..t {
            let scale = 0.5 + (row % 9) as f32 * 0.5;
            for _ in 0..H {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = (s >> 40) as f32 / (1u64 << 24) as f32; // [0,1)
                v.push((u * 2.0 - 1.0) * scale);
            }
        }
        v
    }

    /// Device buffers of one bridge write.
    pub struct DevBridge {
        pub raw: DeviceBuffer<f32>,
        pub rms: DeviceBuffer<f32>,
        pub packed: DeviceBuffer<f32>,
        pub out: DeviceBuffer<f32>,
        pub normed: DeviceBuffer<u16>,
        pub anchor_code: DeviceBuffer<u16>,
        pub x: DeviceBuffer<f32>,
        pub scratch: DeviceBuffer<u8>,
    }
    pub fn dev_bridge_alloc(gpu: &GpuDevice) -> DevBridge {
        let sb = kd::laiath_dspine_bridge_scratch_bytes(T as i32, H as i32, C as i32, R as i32);
        assert!(sb > 0);
        DevBridge {
            raw: gpu.alloc(T * H).unwrap(),
            rms: gpu.alloc(T).unwrap(),
            packed: gpu.alloc(T * 3 * R).unwrap(),
            out: gpu.alloc(T * H).unwrap(),
            normed: gpu.alloc(T * H).unwrap(),
            anchor_code: gpu.alloc(C).unwrap(),
            x: gpu.alloc(T * H).unwrap(),
            scratch: gpu.alloc(sb).unwrap(),
        }
    }
    pub fn dev_bridge_run(gpu: &GpuDevice, w: &D23, b: &DevBridge, l: usize, x: &[f32], anchor: u32) {
        b.x.copy_from_host(x).unwrap();
        let rc = unsafe {
            kd::laiath_dspine_codebook_rows_bf16(
                w.codebook.as_ptr(), w.cb_dtype as i32, anchor as i32, 1, C as i32, (C as f32).sqrt(),
                b.anchor_code.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "codebook_rows_bf16 rc");
        let rc = unsafe {
            kd::laiath_dspine_bridge_write(
                b.x.as_ptr(), w.read[l].as_ptr(), b.anchor_code.as_ptr(), w.packed_w.as_ptr(),
                w.gate_b.as_ptr(), w.write[l].as_ptr(), w.next_norm[l].as_ptr(), w.rms_eps, BRIDGE_EPS,
                T as i32, H as i32, C as i32, R as i32,
                b.raw.as_mut_ptr(), b.rms.as_mut_ptr(), b.packed.as_mut_ptr(), b.out.as_mut_ptr(),
                b.normed.as_mut_ptr(), b.scratch.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "bridge_write rc");
        gpu.sync();
    }

    /// Diagnostic twin of `dspine_bridge_ref` with every bf16 rounding point of
    /// `dspine_mlx/bridge.py:104-163`, incl. the bf16 outputs of the read GEMM
    /// (:116-118) and the write GEMM (:147-149) (MLX bf16 @ bf16 -> bf16).
    /// Returns (raw, rms, packed, out, normed).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn bridge_upstream(
        x: &[f32], read_w: &[f32], anchor_code: &[f32], packed_w: &[f32], gate_b: &[f32], write_w: &[f32],
        next_norm_w: &[f32], rms_eps: f32, bridge_eps: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let sqrt_c = (C as f32).sqrt();
        let f: Vec<f32> = x.iter().map(|&v| bf(v)).collect();
        let mut rms = vec![0f32; T];
        let mut codes = vec![0f32; T * C];
        for t in 0..T {
            let row = &f[t * H..(t + 1) * H];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / H as f32;
            rms[t] = ms.max(f32::MIN_POSITIVE).sqrt();
            let nz: Vec<f32> = row.iter().map(|&v| bf(v / (rms[t] + bridge_eps))).collect();
            let p: Vec<f32> = (0..C).map(|c| bf((0..H).map(|h| nz[h] * read_w[c * H + h]).sum::<f32>())).collect();
            let pn = p.iter().map(|v| v * v).sum::<f32>().sqrt();
            for c in 0..C {
                codes[t * C + c] = if t == 0 { bf(sqrt_c * anchor_code[c]) } else { bf(sqrt_c * p[c] / (pn + bridge_eps)) };
            }
        }
        let mut packed = vec![0f32; T * 3 * R];
        for t in 0..T {
            for j in 0..3 * R {
                packed[t * 3 * R + j] = bf((0..C).map(|c| codes[t * C + c] * packed_w[j * C + c]).sum::<f32>());
            }
        }
        let mut msg = vec![0f32; T * R];
        for t in 1..T {
            for r in 0..R {
                let a = packed[t * 3 * R + r] + packed[(t - 1) * 3 * R + R + r] + gate_b[r];
                msg[t * R + r] = bf(1.0 / (1.0 + (-a).exp()) * packed[(t - 1) * 3 * R + 2 * R + r]);
            }
        }
        let mut out = vec![0f32; T * H];
        let mut normed = vec![0f32; T * H];
        for t in 0..T {
            for h in 0..H {
                let d = bf((0..R).map(|r| msg[t * R + r] * write_w[h * R + r]).sum::<f32>());
                out[t * H + h] = bf(f[t * H + h] + (rms[t] * d) * if t == 0 { 0.0 } else { 1.0 });
            }
            let xr = &out[t * H..(t + 1) * H];
            let inv = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / H as f32 + rms_eps).sqrt();
            for h in 0..H {
                normed[t * H + h] = bf(bf(xr[h] * inv) * next_norm_w[h]);
            }
        }
        (f, rms, packed, out, normed)
    }

    /// Stage-isolated GEMM tolerance: max |dev - host| / row RMS (f32 summation order).
    pub const GEMM_ROW_TOL: f32 = 1e-4;
    /// End-to-end bridge tolerance vs C-REF: relative L2 per tensor (KB-design.md section 5).
    pub const E2E_REL_L2: f32 = 1e-2;
    pub fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (num / den.max(f64::MIN_POSITIVE)).sqrt() as f32
    }

    pub fn ulp_bf16(x: f32) -> f32 {
        let a = x.abs();
        if a < f32::MIN_POSITIVE {
            return f32::MIN_POSITIVE;
        }
        2f32.powi(a.log2().floor() as i32 - 7)
    }

    /// bf16-valued tensor check, KB-design.md section 5. Returns the summary line or the failure.
    pub fn check_bf16(
        name: &str, dev: &[f32], refv: &[f32], cols: usize, ulps: f32, rowmax_frac: f32, max_off_frac: f64,
    ) -> Result<String, String> {
        assert_eq!(dev.len(), refv.len(), "{name}: length");
        let (mut off, mut bad, mut worst) = (0usize, 0usize, 0f32);
        for (rd, rr) in dev.chunks(cols).zip(refv.chunks(cols)) {
            let rowmax = rr.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (&d, &r) in rd.iter().zip(rr) {
                if d.to_bits() != r.to_bits() && d != r {
                    off += 1;
                }
                // ulp of the larger magnitude: a 1-ulp flip across a binade edge is 1 ulp, not 2.
                let tol = ulps * ulp_bf16(r.abs().max(d.abs()).max(rowmax * rowmax_frac));
                let e = (d - r).abs();
                if !(e <= tol) {
                    bad += 1;
                }
                if tol > 0.0 {
                    worst = worst.max(e / tol);
                }
            }
        }
        let frac = off as f64 / dev.len() as f64;
        let line = format!("{name} n={} off={off} ({:.4}%) bad={bad} worst_tol_ratio={worst:.3}", dev.len(), frac * 100.0);
        if bad == 0 && frac <= max_off_frac { Ok(line) } else { Err(line) }
    }
}

/// KB(1): the D23 device layout read back equals the GGUF (RT-21). Rows: the
/// codebook row reader (`laiath_dspine_codebook_rows_bf16`, scale 1) on 64
/// sampled ids vs the host dequant (bit-exact); and, once WP1 lands the D23
/// loader, every `DSpineWeights` bridge tensor read back vs the GGUF bytes.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dspine_device_layout_roundtrip() {
    use kb::*;
    use laiath_kernels::dspine as kd;
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let Some(dpath) = env_path("LAIATH_TEST_DSPINE_GGUF") else {
        eprintln!("SKIP: LAIATH_TEST_DSPINE_GGUF unset or missing");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let w = load_d23(&gpu, &dpath);
    let mut ids: Vec<usize> = vec![0, 1, 255, 256, 8191, 8192, MASK_ID as usize, V - 1];
    ids.extend((0..56).map(|i| (i * 4421 + 977) % V));
    let out = gpu.alloc::<u16>(C).unwrap();
    let mut mism = 0usize;
    for &id in &ids {
        let rc = unsafe {
            kd::laiath_dspine_codebook_rows_bf16(w.codebook.as_ptr(), w.cb_dtype as i32, id as i32, 1, C as i32, 1.0, out.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        gpu.sync();
        let dev = down(&out, C);
        let host = codebook_row_host(&w.h_cb, w.cb_dtype, id);
        mism += dev.iter().zip(&host).filter(|(d, h)| **d != half::bf16::from_f32(**h).to_bits()).count();
    }
    println!("KB_LAYOUT codebook_rows dtype={} rows={} mismatches={mism}", w.cb_dtype, ids.len());
    assert_eq!(mism, 0, "codebook row reader != host dequant");
    layout_wp1_rows(&gpu, &dpath, &w);
}

/// WP1 part of KB(1): the engine loader's D23 buffers.
fn layout_wp1_rows(gpu: &GpuDevice, dpath: &std::path::Path, w: &kb::D23) {
    use kb::*;
    use laiath_core::model::weights_dspine::DSpineWeights;
    let dw = DSpineWeights::load(dpath, V, gpu).expect("DSpineWeights::load");
    for l in 0..L {
        assert_eq!(down(&dw.layers[l].read, C * H), w.h_read[l], "layer {l} read");
        assert_eq!(down(&dw.layers[l].write, H * R), w.h_write[l], "layer {l} write");
    }
    assert_eq!(down(&dw.packed_w, 3 * R * C), w.h_packed, "packed_w");
    assert_eq!(down(&dw.gate_b, R), w.h_gate_b, "gate_b");
    assert_eq!(dw.codebook.dtype(), w.cb_dtype, "codebook dtype");
    let cb_len = w.h_cb.len();
    let mut cb = vec![0u8; cb_len];
    let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(cb.as_mut_ptr(), dw.codebook.as_ptr(), cb_len as i64) };
    assert_eq!(rc, 0);
    assert!(cb == w.h_cb, "codebook bytes");
    println!("KB_LAYOUT wp1=1 layers={L} device_bytes={}", dw.device_bytes());
}

/// KB(2): device bridge write of each of the 5 layers vs `dspine_bridge_ref`
/// on the real draft weights (RT-23). Input rows are deterministic pseudo
/// hidden states; anchor = a real token id.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dspine_bridge_parity_vs_ref() {
    use kb::*;
    use laiath_core::spec_decode::dspine_ref::{dspine_bridge_ref, BridgeDims};
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let Some(dpath) = env_path("LAIATH_TEST_DSPINE_GGUF") else {
        eprintln!("SKIP: LAIATH_TEST_DSPINE_GGUF unset or missing");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let w = load_d23(&gpu, &dpath);
    let b = dev_bridge_alloc(&gpu);
    let h_packed_f: Vec<f32> = w.h_packed.iter().map(|&u| bfu(u)).collect();
    let mut fails = Vec::new();
    for l in 0..L {
        let anchor = [9707u32, 151_643, 220, 13, 248_045][l];
        let x = pseudo_rows(1000 + l as u64, T);
        dev_bridge_run(&gpu, &w, &b, l, &x, anchor);
        let read_f: Vec<f32> = w.h_read[l].iter().map(|&u| bfu(u)).collect();
        let write_f: Vec<f32> = w.h_write[l].iter().map(|&u| bfu(u)).collect();
        let anchor_code = codebook_row_host(&w.h_cb, w.cb_dtype, anchor as usize);
        let r = dspine_bridge_ref(
            &x, &read_f, &anchor_code, &h_packed_f, &w.h_gate_b, &write_f, &w.h_next_norm[l],
            w.rms_eps, BRIDGE_EPS, BridgeDims { t: T, h: H, c: C, r: R },
        );
        let d_rms = down(&b.rms, T);
        let rms_rel = d_rms.iter().zip(&r.stash.rms).map(|(d, e)| ((d - e) / e).abs()).fold(0f32, f32::max);
        let d_raw = down(&b.raw, T * H);
        let d_pk = down(&b.packed, T * 3 * R);
        let d_out = down(&b.out, T * H);
        let normed: Vec<f32> = down(&b.normed, T * H).into_iter().map(bfu).collect();

        // (A) Stage-isolated: each device stage vs the host op applied to the device's own
        // inputs (scratch layout of laiath_dspine_bridge_write, KB-design.md section 2).
        let sc: Vec<u8> = down(&b.scratch, 278_528 + T * H * 4);
        let u16s = |o: usize, n: usize| -> Vec<f32> { (0..n).map(|i| bfu(u16::from_le_bytes([sc[o + 2 * i], sc[o + 2 * i + 1]]))).collect() };
        let f32s = |o: usize, n: usize| -> Vec<f32> { (0..n).map(|i| f32::from_le_bytes(sc[o + 4 * i..o + 4 * i + 4].try_into().unwrap())).collect() };
        let (d_nz, d_proj, d_codes, d_msg, d_delta) =
            (u16s(0, T * H), f32s(163_840, T * C), u16s(229_376, T * C), u16s(262_144, T * R), f32s(278_528, T * H));
        let neq = |a: &[f32], bb: &[f32]| a.iter().zip(bb).filter(|(p, q)| p != q).count();
        let h_raw: Vec<f32> = x.iter().map(|&v| bf(v)).collect();
        let h_nz: Vec<f32> = (0..T * H).map(|i| bf(d_raw[i] / (d_rms[i / H] + BRIDGE_EPS))).collect();
        let h_proj: Vec<f32> = (0..T * C).map(|i| { let (t, c) = (i / C, i % C); (0..H).map(|h| d_nz[t * H + h] * read_f[c * H + h]).sum::<f32>() }).collect();
        let mut h_codes = vec![0f32; T * C];
        for t in 0..T {
            let p: Vec<f32> = (0..C).map(|c| bf(d_proj[t * C + c])).collect();
            let pn = p.iter().map(|v| v * v).sum::<f32>().sqrt();
            for c in 0..C {
                h_codes[t * C + c] = if t == 0 { bf((C as f32).sqrt() * anchor_code[c]) } else { bf((C as f32).sqrt() * p[c] / (pn + BRIDGE_EPS)) };
            }
        }
        let h_pk: Vec<f32> = (0..T * 3 * R).map(|i| { let (t, j) = (i / (3 * R), i % (3 * R)); bf((0..C).map(|c| d_codes[t * C + c] * h_packed_f[j * C + c]).sum::<f32>()) }).collect();
        let mut h_msg = vec![0f32; T * R];
        for t in 1..T {
            for rr in 0..R {
                let a = d_pk[t * 3 * R + rr] + d_pk[(t - 1) * 3 * R + R + rr] + w.h_gate_b[rr];
                h_msg[t * R + rr] = bf(1.0 / (1.0 + (-a).exp()) * d_pk[(t - 1) * 3 * R + 2 * R + rr]);
            }
        }
        let h_delta: Vec<f32> = (0..T * H).map(|i| { let (t, h) = (i / H, i % H); (0..R).map(|rr| d_msg[t * R + rr] * write_f[h * R + rr]).sum::<f32>() }).collect();
        let h_out: Vec<f32> = (0..T * H).map(|i| { let t = i / H; bf(d_raw[i] + (d_rms[t] * bf(d_delta[i])) * if t == 0 { 0.0 } else { 1.0 }) }).collect();
        let mut h_normed = vec![0f32; T * H];
        for t in 0..T {
            let xr = &d_out[t * H..(t + 1) * H];
            let inv = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / H as f32 + w.rms_eps).sqrt();
            for h in 0..H {
                h_normed[t * H + h] = bf(bf(xr[h] * inv) * w.h_next_norm[l][h]);
            }
        }
        // GEMM stages: max |dev - host| relative to the row RMS of the host result.
        let gemm_err = |d: &[f32], hh: &[f32], cols: usize| -> f32 {
            d.chunks(cols).zip(hh.chunks(cols)).map(|(dr, hr)| {
                let rms = (hr.iter().map(|v| v * v).sum::<f32>() / cols as f32).sqrt().max(f32::MIN_POSITIVE);
                dr.iter().zip(hr).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max) / rms
            }).fold(0f32, f32::max)
        };
        let (proj_e, delta_e) = (gemm_err(&d_proj, &h_proj, C), gemm_err(&d_delta, &h_delta, H));
        let exact = [neq(&d_raw, &h_raw), neq(&d_nz, &h_nz), neq(&d_codes, &h_codes), neq(&d_msg, &h_msg)];
        // Floors at rowmax/256 (cancellation in raw + rms*d makes tiny elements). packed: GEMM
        // output rounding; out: device fma contraction of raw + rms*d (one rounding fewer);
        // normed: device sqrt/div (fast fp model).
        let pk_iso = check_bf16("packed_iso", &d_pk, &h_pk, 3 * R, 1.0, 1.0 / 256.0, 0.001);
        let out_iso = check_bf16("out_iso", &d_out, &h_out, H, 1.0, 1.0 / 256.0, 0.0001);
        let nrm_iso = check_bf16("normed_iso", &normed, &h_normed, H, 2.0, 1.0 / 256.0, 0.005);
        let iso_ok = exact.iter().all(|&n| n == 0) && pk_iso.is_ok() && out_iso.is_ok() && nrm_iso.is_ok()
            && proj_e <= GEMM_ROW_TOL && delta_e <= GEMM_ROW_TOL && rms_rel <= 1e-5;
        let s = |c: &Result<String, String>| match c { Ok(v) | Err(v) => v.clone() };
        println!(
            "KB_BRIDGE_STAGE layer={l} ok={} raw/nz/codes/msg_mismatch={exact:?} proj_rowerr={proj_e:.2e} delta_rowerr={delta_e:.2e} rms_rel={rms_rel:.2e} {} | {} | {}",
            iso_ok as u8, s(&pk_iso), s(&out_iso), s(&nrm_iso),
        );

        // (B) End to end vs C-REF: relative L2 per tensor (bf16 rounding-point flips cascade
        // through 6 rounding points, so element equality is not the contract).
        let e2e = [
            ("packed", rel_l2(&d_pk, &r.stash.packed)),
            ("out", rel_l2(&d_out, &r.out)),
            ("normed", rel_l2(&normed, &r.normed)),
        ];
        let e2e_ok = e2e.iter().all(|(_, v)| *v <= E2E_REL_L2);
        println!(
            "KB_BRIDGE layer={l} ok={} e2e_rel_l2 packed={:.3e} out={:.3e} normed={:.3e} (tol {E2E_REL_L2:.0e})",
            (iso_ok && e2e_ok) as u8, e2e[0].1, e2e[1].1, e2e[2].1,
        );
        if std::env::var("LAIATH_KB_UPSTREAM_DIAG").ok().as_deref() == Some("1") {
            let (_, _, up_pk, up_out, up_nrm) = bridge_upstream(
                &x, &read_f, &anchor_code, &h_packed_f, &w.h_gate_b, &write_f, &w.h_next_norm[l], w.rms_eps, BRIDGE_EPS,
            );
            println!(
                "KB_BRIDGE_UPSTREAM layer={l} dev_vs_up packed={:.3e} out={:.3e} normed={:.3e} | ref_vs_up packed={:.3e} out={:.3e} normed={:.3e}",
                rel_l2(&d_pk, &up_pk), rel_l2(&d_out, &up_out), rel_l2(&normed, &up_nrm),
                rel_l2(&r.stash.packed, &up_pk), rel_l2(&r.out, &up_out), rel_l2(&r.normed, &up_nrm),
            );
        }
        if !(iso_ok && e2e_ok) {
            fails.push(l);
        }
    }
    assert!(fails.is_empty(), "bridge parity failed at layers {fails:?}");
}

/// KB(3): full TG/TSV build on device vs `dspine_tables_ref` on 64 sampled
/// rows (chunk edges, mask id, first/last id) (RT-26).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dspine_tables_parity_vs_ref() {
    use kb::*;
    use laiath_core::spec_decode::dspine_ref::dspine_tables_ref;
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let (Some(dpath), Some(tpath)) = (env_path("LAIATH_TEST_DSPINE_GGUF"), env_path("LAIATH_TEST_QWEN_GGUF")) else {
        eprintln!("SKIP: LAIATH_TEST_DSPINE_GGUF / LAIATH_TEST_QWEN_GGUF unset or missing");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let w = load_d23(&gpu, &dpath);
    let head = load_head(&gpu, &tpath);
    let (tg, tsv) = build_tables(&gpu, &w, &head);

    let mut ids: Vec<usize> = vec![0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK - 1, MASK_ID as usize, V - 1];
    ids.extend((0..56).map(|i| (i * 4421 + 977) % V));
    let n = ids.len();
    let head_rows: Vec<f32> = ids.iter().flat_map(|&id| head_row_host(&head.aos, id)).collect();
    let cb_rows: Vec<f32> = ids.iter().flat_map(|&id| codebook_row_host(&w.h_cb, w.cb_dtype, id)).collect();
    let write_f: Vec<f32> = w.h_write[L - 1].iter().map(|&u| bfu(u)).collect();
    let pv_f: Vec<f32> = w.h_packed[R * C..].iter().map(|&u| bfu(u)).collect();
    let (rtg, rtsv) = dspine_tables_ref(&head_rows, &w.h_next_norm[L - 1], &write_f, &pv_f, &cb_rows, n, H, R, C);
    let dtg: Vec<f32> = ids.iter().flat_map(|&id| down_at(&tg, id * R, R)).map(bfu).collect();
    let dtsv: Vec<f32> = ids.iter().flat_map(|&id| down_at(&tsv, id * 2 * R, 2 * R)).map(bfu).collect();
    let c1 = check_bf16("tg", &dtg, &rtg, R, 1.0, 1.0 / 1024.0 * 128.0, 0.01);
    let c2 = check_bf16("tsv", &dtsv, &rtsv, 2 * R, 1.0, 1.0 / 1024.0 * 128.0, 0.01);
    let ok = c1.is_ok() && c2.is_ok();
    let s = |c: &Result<String, String>| match c { Ok(s) | Err(s) => s.clone() };
    println!("KB_TABLES rows={n} ok={} {} | {}", ok as u8, s(&c1), s(&c2));
    assert!(ok, "tables parity failed");
}

/// Builds the full TG / TSV on device (chunk 8192), prints the build time.
fn build_tables(
    gpu: &GpuDevice, w: &kb::D23, head: &kb::Head,
) -> (laiath_kernels::gpu::DeviceBuffer<u16>, laiath_kernels::gpu::DeviceBuffer<u16>) {
    use kb::*;
    use laiath_kernels::dspine as kd;
    let tg = gpu.alloc::<u16>(V * R).unwrap();
    let tsv = gpu.alloc::<u16>(V * 2 * R).unwrap();
    let sb = kd::laiath_dspine_tables_scratch_bytes(CHUNK as i32, H as i32, C as i32, R as i32);
    let scratch = gpu.alloc::<u8>(sb).unwrap();
    let t0 = std::time::Instant::now();
    let rc = unsafe {
        kd::laiath_dspine_build_tables(
            head.ql.as_ptr(), head.qh.as_ptr(), head.sc.as_ptr() as *const i8, head.d.as_ptr() as *const u16,
            w.next_norm[L - 1].as_ptr(), w.write[L - 1].as_ptr(), w.packed_w.as_ptr().add(R * C),
            w.codebook.as_ptr(), w.cb_dtype as i32,
            V as i32, H as i32, C as i32, R as i32, CHUNK as i32,
            tg.as_mut_ptr(), tsv.as_mut_ptr(), scratch.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0, "build_tables rc");
    gpu.sync();
    println!("KB_TABLES_BUILD ms={} scratch_bytes={sb}", t0.elapsed().as_millis());
    (tg, tsv)
}

/// KB(4): device refinement scorer + host chain vs `dspine_refine_ref` on 4
/// blocks (RT-27). Per block: the layer-4 bridge on device gives the stash and
/// the final normed rows; their logits through the real Q6_K head give the
/// top-16 candidates (ascending ids); TG/TSV are the device-built tables.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dspine_refine_parity_vs_ref() {
    use kb::*;
    use laiath_core::spec_decode::dspine_ref::dspine_refine_ref;
    use laiath_kernels::dspine as kd;
    use laiath_kernels::onednn;
    if !gpu_enabled() {
        eprintln!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let (Some(dpath), Some(tpath)) = (env_path("LAIATH_TEST_DSPINE_GGUF"), env_path("LAIATH_TEST_QWEN_GGUF")) else {
        eprintln!("SKIP: LAIATH_TEST_DSPINE_GGUF / LAIATH_TEST_QWEN_GGUF unset or missing");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let w = load_d23(&gpu, &dpath);
    let head = load_head(&gpu, &tpath);
    let (tg, tsv) = build_tables(&gpu, &w, &head);
    let b = dev_bridge_alloc(&gpu);
    let n = T - 1;
    let bpr = H / 256;
    let deq = gpu.alloc::<u16>(CHUNK * H).unwrap();
    let logits = gpu.alloc::<f32>(n * CHUNK).unwrap();
    let cand_d = gpu.alloc::<i32>(n * K).unwrap();
    let idx_d = gpu.alloc::<i32>(n * K).unwrap();
    let score_d = gpu.alloc::<f32>(n * K * K).unwrap();

    let mut picks_total = 0usize;
    let mut mismatches = 0usize;
    let mut hard_fail = false;
    for blk in 0..4u64 {
        let anchor = [9707u32, 151_643, 1_000, 77_777][blk as usize];
        let x = pseudo_rows(5000 + blk, T);
        dev_bridge_run(&gpu, &w, &b, L - 1, &x, anchor);

        // Logits of rows 1..T through the Q6_K head, chunked; host top-16 per row.
        let mut top: Vec<Vec<(f32, u32)>> = vec![Vec::new(); n];
        let mut start = 0usize;
        while start < V {
            let m = (V - start).min(CHUNK);
            let rc = unsafe {
                onednn::laiath_dequant_q6k_to_bf16(
                    head.ql.as_ptr().add(start * bpr * 128), head.qh.as_ptr().add(start * bpr * 64),
                    (head.sc.as_ptr() as *const i8).add(start * bpr * 16), (head.d.as_ptr() as *const u16).add(start * bpr),
                    deq.as_mut_ptr(), m as i32, H as i32,
                )
            };
            assert_eq!(rc, 0);
            let rc = unsafe {
                onednn::laiath_onednn_matmul_bf16_batched_bt_det(
                    b.normed.as_ptr().add(H), deq.as_ptr(), logits.as_mut_ptr(), 1, n as i32, H as i32, m as i32,
                )
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let lg = down(&logits, n * m);
            for i in 0..n {
                let t = &mut top[i];
                for j in 0..m {
                    t.push((lg[i * m + j], (start + j) as u32));
                }
                t.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                t.truncate(K);
            }
            start += m;
        }
        let mut cand: Vec<u32> = Vec::with_capacity(n * K);
        for t in &top {
            let mut ids: Vec<u32> = t.iter().map(|p| p.1).collect();
            ids.sort_unstable();
            cand.extend(ids);
        }
        cand_d.copy_from_host(&cand.iter().map(|&c| c as i32).collect::<Vec<_>>()).unwrap();
        let rc = unsafe {
            kd::laiath_dspine_refine_idx(
                b.raw.as_ptr(), b.rms.as_ptr(), b.packed.as_ptr(), T as i32, cand_d.as_ptr(), anchor as i32,
                head.ql.as_ptr(), head.qh.as_ptr(), head.sc.as_ptr() as *const i8, head.d.as_ptr() as *const u16,
                w.next_norm[L - 1].as_ptr(), tg.as_ptr(), tsv.as_ptr(), w.gate_b.as_ptr(),
                H as i32, R as i32, V as i32, idx_d.as_mut_ptr(), score_d.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "refine_idx rc");
        gpu.sync();
        let idx = down(&idx_d, n * K);
        let scores = down(&score_d, n * K * K);
        let dev_pick = kd::dspine_chain(&idx, &cand, K);

        // Reference on compact tables (ids remapped monotonically: order and ties preserved).
        let mut uniq: Vec<u32> = cand.iter().copied().chain(std::iter::once(anchor)).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let pos = |id: u32| uniq.binary_search(&id).unwrap() as u32;
        let tg_c: Vec<f32> = uniq.iter().flat_map(|&id| down_at(&tg, id as usize * R, R)).map(bfu).collect();
        let tsv_c: Vec<f32> = uniq.iter().flat_map(|&id| down_at(&tsv, id as usize * 2 * R, 2 * R)).map(bfu).collect();
        let cand_c: Vec<u32> = cand.iter().map(|&c| pos(c)).collect();
        let hrows: Vec<f32> = cand.iter().flat_map(|&c| head_row_host(&head.aos, c as usize)).collect();
        let raw_h = down(&b.raw, T * H);
        let rms_h = down(&b.rms, T);
        let pk_h = down(&b.packed, T * 3 * R);
        let q: Vec<f32> = (1..T).flat_map(|t| pk_h[t * 3 * R..t * 3 * R + R].to_vec()).collect();
        let ref_c = dspine_refine_ref(
            &raw_h[H..], &rms_h[1..], &q, &cand_c, &hrows, &w.h_next_norm[L - 1], &tg_c, &tsv_c, &w.h_gate_b,
            pos(anchor), K, R, L - 1, L,
        )
        .expect("dspine_refine_ref");
        let ref_pick: Vec<u32> = ref_c.iter().map(|&p| uniq[p as usize]).collect();
        picks_total += n;
        if let Some(i) = (0..n).find(|&i| dev_pick[i] != ref_pick[i]) {
            mismatches += 1;
            // Device margin at the diverging decision: sender = previous device pick slot.
            let sender = if i == 0 { 0 } else { cand[(i - 1) * K..i * K].iter().position(|&c| c == dev_pick[i - 1]).unwrap() };
            let row = &scores[(i * K + sender) * K..(i * K + sender + 1) * K];
            let jd = cand[i * K..(i + 1) * K].iter().position(|&c| c == dev_pick[i]).unwrap();
            let jr = cand[i * K..(i + 1) * K].iter().position(|&c| c == ref_pick[i]).unwrap_or(jd);
            let smax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            let margin = (row[jd] - row[jr]).abs();
            let near_tie = margin <= 1e-4 * smax;
            println!("REFINE_NEAR_TIE blk={blk} row={i} dev={} ref={} margin={margin:.3e} smax={smax:.3e} accepted={}",
                dev_pick[i], ref_pick[i], near_tie as u8);
            if !near_tie {
                hard_fail = true;
            }
        }
        println!("KB_REFINE blk={blk} anchor={anchor} picks={:?} equal={}", dev_pick, (dev_pick == ref_pick) as u8);
    }
    println!("KB_REFINE_SUM picks={picks_total} diverged_blocks={mismatches}");
    assert!(!hard_fail && mismatches <= 1, "refine parity failed");
}

// ---------------------------------------------------------------------------
// KA — block-causal draft attention (`laiath_gqa_attention_noncausal_ct`,
// causal_tail = block width).
//
// Production chain (WP3 `dspine_forward`): n_kv-head BF16 K/V cache ->
// `laiath_repeat_kv_bf16` x2 -> `laiath_gqa_attention_noncausal_ct(..,
// causal_tail = T)`. Runs that chain on synthetic BF16 tensors at the draft
// dims (gguf-analysis.md: heads 32/8, head dim 128, block 16) and compares
// block rows 0/7/15 of every head against an f64 CPU reference in which row i
// sees context rows [0, ctx) + block rows 0..=i. Shape rows: ctx 100 / 8191 /
// 8192 / 9000.
//
// Tolerance: max |gpu - ref| < 5e-3 and max |gpu - ref| / max |ref| < 5e-3,
// the gate of `laiath-kernels/tests/gpu_attention_noncausal_test.rs` (one
// BF16 rounding of the softmax output between two f32-accumulating GEMMs).
//
// Positive proof the mask is engaged: block V rows carry a +2.0 bias, so the
// unmasked answer for row 0 differs from the masked one; the GPU row 0 must be
// within tolerance of the masked reference AND farther than 10x its measured
// masked error (and > 1e-3) from the unmasked one.
//
// Sentinel guard (DFlash2 unchanged): `_ct(.., causal_tail = 0)` is
// bit-identical to `laiath_gqa_attention_noncausal`; invalid tails return -2.
// ---------------------------------------------------------------------------

mod ka {
    pub const NH: usize = 32;
    pub const NKV: usize = 8;
    pub const HD: usize = 128;
    pub const T: usize = 16;
    pub const CTX: &[usize] = &[100, 8191, 8192, 9000];
    pub const ROWS: &[usize] = &[0, 7, 15];
    pub const TOL_ABS: f32 = 5e-3;
    pub const TOL_REL: f32 = 5e-3;
    pub const BLOCK_V_BIAS: f32 = 2.0;

    pub fn to_bf16(x: f32) -> u16 {
        let bits = x.to_bits();
        let bias = 0x7FFF + ((bits >> 16) & 1);
        (bits.wrapping_add(bias) >> 16) as u16
    }

    pub fn from_bf16(x: u16) -> f32 {
        f32::from_bits((x as u32) << 16)
    }

    /// xorshift64 Box-Muller N(0, 0.5^2), BF16-rounded.
    pub fn synth_bf16(n: usize, seed: u64) -> Vec<u16> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next_u = move || -> f64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64).max(1e-12)
        };
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let r = (-2.0 * next_u().ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * next_u();
            out.push(to_bf16((r * th.cos() * 0.5) as f32));
            if out.len() < n {
                out.push(to_bf16((r * th.sin() * 0.5) as f32));
            }
        }
        out
    }

    /// f64 reference for one (head, block row). `q`: [NH, T, HD]; `k`/`v`:
    /// [NKV, seq_k, HD] (unexpanded). `visible` = leading K/V rows attended.
    #[allow(clippy::too_many_arguments)]
    pub fn ref_row(
        q: &[u16], k: &[u16], v: &[u16], seq_k: usize, h: usize, row: usize, visible: usize,
        scale: f64,
    ) -> Vec<f64> {
        let kvh = h / (NH / NKV);
        let qv: Vec<f64> = (0..HD).map(|d| from_bf16(q[(h * T + row) * HD + d]) as f64).collect();
        let mut sc = vec![0f64; visible];
        let mut mx = f64::NEG_INFINITY;
        for (j, s) in sc.iter_mut().enumerate() {
            let base = (kvh * seq_k + j) * HD;
            let mut dot = 0f64;
            for d in 0..HD {
                dot += qv[d] * from_bf16(k[base + d]) as f64;
            }
            *s = dot * scale;
            if *s > mx {
                mx = *s;
            }
        }
        let mut den = 0f64;
        for s in sc.iter_mut() {
            *s = (*s - mx).exp();
            den += *s;
        }
        let mut out = vec![0f64; HD];
        for (j, p) in sc.iter().enumerate() {
            let base = (kvh * seq_k + j) * HD;
            for d in 0..HD {
                out[d] += p * from_bf16(v[base + d]) as f64;
            }
        }
        for o in out.iter_mut() {
            *o /= den;
        }
        out
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dspine_attn_block_causal_parity() {
    use ka::*;
    use laiath_kernels::{attention, elementwise};

    if !gpu_enabled() {
        println!("SKIP: LAIATH_TEST_GPU != 1");
        return;
    }
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(e) => {
            println!("SKIP: GPU init failed: {e:?}");
            return;
        }
    };
    println!("Device: {}", gpu.device_name());
    let scale = 1.0f32 / (HD as f32).sqrt();
    let mut rows_run = 0usize;

    for &ctx in CTX {
        let seq_k = ctx + T;
        let seed = 0xD5_0000 + ctx as u64;
        let q = synth_bf16(NH * T * HD, seed);
        let k = synth_bf16(NKV * seq_k * HD, seed + 1);
        let mut v = synth_bf16(NKV * seq_k * HD, seed + 2);
        for h in 0..NKV {
            for j in ctx..seq_k {
                for d in 0..HD {
                    let i = (h * seq_k + j) * HD + d;
                    v[i] = to_bf16(from_bf16(v[i]) + BLOCK_V_BIAS);
                }
            }
        }

        let d_q = gpu.alloc::<u16>(q.len()).expect("alloc q");
        let d_k = gpu.alloc::<u16>(k.len()).expect("alloc k");
        let d_v = gpu.alloc::<u16>(v.len()).expect("alloc v");
        let d_ke = gpu.alloc::<u16>(NH * seq_k * HD).expect("alloc k_exp");
        let d_ve = gpu.alloc::<u16>(NH * seq_k * HD).expect("alloc v_exp");
        let n_out = NH * T * HD;
        let d_bc = gpu.alloc::<f32>(n_out).expect("alloc out bc");
        let d_nc = gpu.alloc::<f32>(n_out).expect("alloc out nc");
        let d_old = gpu.alloc::<f32>(n_out).expect("alloc out old");
        d_q.copy_from_host(&q).expect("h2d q");
        d_k.copy_from_host(&k).expect("h2d k");
        d_v.copy_from_host(&v).expect("h2d v");

        let (sk, nh, nkv, hd, t) = (seq_k as i32, NH as i32, NKV as i32, HD as i32, T as i32);
        unsafe {
            assert_eq!(elementwise::laiath_repeat_kv_bf16(
                d_k.as_ptr(), d_ke.as_mut_ptr(), nkv, nh, sk, hd, sk * hd), 0, "repeat k");
            assert_eq!(elementwise::laiath_repeat_kv_bf16(
                d_v.as_ptr(), d_ve.as_mut_ptr(), nkv, nh, sk, hd, sk * hd), 0, "repeat v");
            assert_eq!(attention::laiath_gqa_attention_noncausal_ct(
                d_q.as_ptr(), d_ke.as_ptr(), d_ve.as_ptr(), d_bc.as_mut_ptr(),
                t, sk, nh, nkv, hd, scale, t), 0, "ct block-causal ctx={ctx}");
            assert_eq!(attention::laiath_gqa_attention_noncausal_ct(
                d_q.as_ptr(), d_ke.as_ptr(), d_ve.as_ptr(), d_nc.as_mut_ptr(),
                t, sk, nh, nkv, hd, scale, 0), 0, "ct sentinel ctx={ctx}");
            assert_eq!(attention::laiath_gqa_attention_noncausal(
                d_q.as_ptr(), d_ke.as_ptr(), d_ve.as_ptr(), d_old.as_mut_ptr(),
                t, sk, nh, nkv, hd, scale), 0, "noncausal ctx={ctx}");
        }
        let mut bc = vec![0f32; n_out];
        let mut nc = vec![0f32; n_out];
        let mut old = vec![0f32; n_out];
        d_bc.copy_to_host(&mut bc).expect("d2h bc");
        d_nc.copy_to_host(&mut nc).expect("d2h nc");
        d_old.copy_to_host(&mut old).expect("d2h old");

        let sentinel_diff = nc.iter().zip(&old).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(sentinel_diff, 0,
            "ctx={ctx}: causal_tail=0 differs from laiath_gqa_attention_noncausal in {sentinel_diff} elems");

        let mut max_err = 0f32;
        let mut peak = 0f32;
        let mut min_unmasked_gap = f32::INFINITY;
        for &row in ROWS {
            for h in 0..NH {
                let r = ref_row(&q, &k, &v, seq_k, h, row, ctx + row + 1, scale as f64);
                let base = (h * T + row) * HD;
                for d in 0..HD {
                    max_err = max_err.max((bc[base + d] - r[d] as f32).abs());
                    peak = peak.max((r[d] as f32).abs());
                }
                if row == 0 {
                    let ru = ref_row(&q, &k, &v, seq_k, h, row, seq_k, scale as f64);
                    let gap = (0..HD).map(|d| (bc[base + d] - ru[d] as f32).abs()).fold(0f32, f32::max);
                    min_unmasked_gap = min_unmasked_gap.min(gap);
                }
            }
            rows_run += 1;
        }
        let rel = max_err / peak.max(1e-12);
        println!(
            "KA_PARITY ctx={ctx} seq_k={seq_k} rows=0,7,15 heads={NH} max_abs={max_err:.3e} \
             rel={rel:.3e} peak={peak:.3e} row0_gap_vs_unmasked={min_unmasked_gap:.3e} sentinel_bitexact=1"
        );
        assert!(max_err < TOL_ABS && rel < TOL_REL,
            "ctx={ctx}: max_abs {max_err:.3e} / rel {rel:.3e} exceeds {TOL_ABS:.0e}/{TOL_REL:.0e}");
        // The excluded block rows shift row 0 by ~15/seq_k * BLOCK_V_BIAS
        // (~3.3e-3 at ctx 9000), so the engagement bound is relative to the
        // measured masked error, with an absolute floor above BF16 noise.
        assert!(min_unmasked_gap > 10.0 * max_err && min_unmasked_gap > 1e-3,
            "ctx={ctx}: row 0 is within {min_unmasked_gap:.3e} of the UNMASKED reference \
             (masked err {max_err:.3e}): mask not engaged");

        // One draft layer's attention chain (repeat_kv x2 + attention), warm.
        const REPS: usize = 5;
        gpu.sync();
        let t0 = std::time::Instant::now();
        for _ in 0..REPS {
            unsafe {
                elementwise::laiath_repeat_kv_bf16(d_k.as_ptr(), d_ke.as_mut_ptr(), nkv, nh, sk, hd, sk * hd);
                elementwise::laiath_repeat_kv_bf16(d_v.as_ptr(), d_ve.as_mut_ptr(), nkv, nh, sk, hd, sk * hd);
                attention::laiath_gqa_attention_noncausal_ct(
                    d_q.as_ptr(), d_ke.as_ptr(), d_ve.as_ptr(), d_bc.as_mut_ptr(),
                    t, sk, nh, nkv, hd, scale, t);
            }
        }
        gpu.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / REPS as f64;
        println!("KA_TIMING ctx={ctx} layer_attn_chain_ms={ms:.3}");
    }

    let d_q = gpu.alloc::<u16>(NH * T * HD).expect("alloc q");
    let d_kv = gpu.alloc::<u16>(NH * 24 * HD).expect("alloc kv");
    let d_o = gpu.alloc::<f32>(NH * T * HD).expect("alloc o");
    let (nh, nkv, hd, t) = (NH as i32, NKV as i32, HD as i32, T as i32);
    let rc_partial = unsafe { attention::laiath_gqa_attention_noncausal_ct(
        d_q.as_ptr(), d_kv.as_ptr(), d_kv.as_ptr(), d_o.as_mut_ptr(), t, t + 8, nh, nkv, hd, scale, 5) };
    let rc_short = unsafe { attention::laiath_gqa_attention_noncausal_ct(
        d_q.as_ptr(), d_kv.as_ptr(), d_kv.as_ptr(), d_o.as_mut_ptr(), t, 8, nh, nkv, hd, scale, t) };
    assert_eq!(rc_partial, -2, "causal_tail=5 with seq_q=16 must be rejected");
    assert_eq!(rc_short, -2, "causal_tail=seq_q > seq_k must be rejected");

    assert_eq!(rows_run, CTX.len() * ROWS.len());
    println!("KA_PARITY_DONE ctx_rows={} block_rows={} invalid_tail_rc=-2", CTX.len(), ROWS.len());
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
