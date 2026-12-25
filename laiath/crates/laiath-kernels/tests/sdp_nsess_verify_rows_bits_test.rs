// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FIX18-K U1 (S3 quality, C-VOSDP, plan.md `### t234 amendments` + `### Red-team
//! disposition (delta, t234)`): launch-level bits proof that ONE N-session
//! decode-order SDP launch over n*m pseudo-sessions reproduces the solo verify
//! SDP rows bit for bit.
//!
//! Reference, per session i (a port of `fa_decode_sdp_with_paging`, bf16 paged,
//! window 0, seq_q = m, pos_start = pos_i; attention_qwen.rs:1907-2160):
//!   * m <= 4, Tier 0: one `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
//!     (QLEN = m, qhpt {1:2, 2:4, 3:6, 4:4}, cs = v2 cs of pos_i + m) when its chunk count is <= 64;
//!   * m > 4, Tier 2: the 4-row batch loop (one multiq launch per batch, qhpt by batch,
//!     cs of the batch-end attend, `batch_pos_start`); any batch past 64 chunks bails;
//!   * Tier 3 (m = 1 past Tier 0, or an m > 4 bail): per row `..._decode_chunked_paged`
//!     with cs3 = max(128, ((attend + 63) / 64 + 15) & !15).
//!     Tier 1 (m in 2..4 past Tier 0) has no nsess form and is never generated (C-VOSDP 3 Err).
//!     Candidate: ONE `laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess` (and ONE
//!     `..._chunked_paged_nsess` when Tier-3 rows exist) over the pseudo-sessions p = i*m + j,
//!     attend pos_i + j + 1, signed cs from this file's copy of the C-VOSDP 3 (amended) rule,
//!     part stride 64 * n_heads.
//!
//! Every out element is compared by `to_bits()`. Both out buffers are pre-filled with two
//! different NaN payloads (RT-252) and every FFI rc is asserted 0. Launch counts of the
//! candidate come from the kernel trace this test turns on itself.
//!
//! Run (box, single-threaded: the trace env is process-global):
//!   cd laiath && cargo test --release --features sycl -p laiath-kernels \
//!     --test sdp_nsess_verify_rows_bits_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const NQ: usize = 24;
const NKV: usize = 4;
const HD: usize = 256;
const PAGE: usize = 64;
const ROW: usize = NQ * HD;
/// Physical pool pages (16384 positions); logical pages past it alias (RT: pool stays small).
const POOL_PAGES: usize = 256;
/// Block-table length per session: covers attend 268800 > the largest attend here (262154).
const TABLE_PAGES: usize = 4200;
/// C-VOSDP 5: pseudo-session part stride = 64 chunks x n_heads.
const STRIDE: usize = 64 * NQ;
/// Reference solo part buffers: 64 chunks x QLEN 4 x n_heads.
const REF_PARTS: usize = 64 * 4 * NQ;
const N_SESS: usize = 17;
const M_SET: [usize; 8] = [1, 2, 3, 4, 5, 7, 8, 16];
const SCALE: f32 = 0.0625; // 1/sqrt(256)
const REF_NAN: u32 = 0x7fc0_0a11;
const CAND_NAN: u32 = 0x7fc0_0b22;
const T0_SYM: &str = "laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess";
const T3_SYM: &str = "laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess";

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f(&mut self) -> f32 {
        (((self.next() >> 40) as f32) / 16_777_216.0 - 0.5) * 0.5
    }
}

fn bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

fn fnv(v: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Copy of `v2_lgrf_decode_cs` (attention_qwen.rs:2222) at (24, 4, 256): cs_max 4096.
fn v2_cs(attend: i32) -> i32 {
    if attend <= 4096 { 128 }
    else if attend <= 8192 { 256 }
    else if attend <= 24000 { 512 }
    else if attend <= 48000 { 1024 }
    else if attend <= 131072 { 2048 }
    else { 4096 }
}

/// Tier-3 chunked_paged cs (attention_qwen.rs:2145, :2275).
fn cs3(attend: i32) -> i32 {
    std::cmp::max(128, ((attend + 63) / 64 + 15) & !15)
}

fn ceil_div(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}

/// `fa_decode_sdp_with_paging` qhpt at HD 256, n_kv 4 (attention_qwen.rs:1975, :2107).
fn qhpt(qlen: usize) -> i32 {
    match qlen { 1 => 2, 2 => 4, 3 => 6, 4 => 4, _ => unreachable!("qlen {qlen}") }
}

/// Test copy of the C-VOSDP 3 (amended) rule: signed cs per verify row of one session.
/// > 0 = Tier-0 v2 cs of the row's 4-row batch end, < 0 = -(Tier-3 cs3 of the row's own attend).
fn vosdp_cs(pos: i32, m: usize) -> Vec<i32> {
    let nb = m.div_ceil(4);
    let batch_cs: Vec<(i32, bool)> = (0..nb)
        .map(|b| {
            let e = pos + (4 * b + 4).min(m) as i32;
            let cs = v2_cs(e);
            (cs, ceil_div(e, cs) <= 64)
        })
        .collect();
    if batch_cs.iter().all(|&(_, ok)| ok) {
        return (0..m).map(|r| batch_cs[r / 4].0).collect();
    }
    assert!(m == 1 || m > 4, "C-VOSDP 3: m={m} past the Tier-0 ceiling is an Err (not generated)");
    (0..m)
        .map(|r| {
            let a = pos + r as i32 + 1;
            let c = cs3(a);
            assert!(ceil_div(a, c) <= 64, "C-VOSDP 3: chunk3 > 64 at attend {a}");
            -c
        })
        .collect()
}

/// 17 verify positions per m: 40, 2100, and the ladder edges E placed inside a 4-row
/// batch (row j attend = E, row j+1 attend = E+1): j = 0 and j = min(m,4)-2 (row (a) 128
/// straddle, (b) 4096, (c) 8192, plus 24000/48000/131072; for m > 4 the j = jmax variants of
/// 48000 / 131072 are replaced by the V20 sessions 4090 and 123). m = 1 takes attend E and E+1.
/// Tier-3 rows (e)/(f): m = 1 at pos 262144; m > 4 at pos 262143, 262144-1-jmax, 262138.
fn positions(m: usize) -> Vec<i32> {
    let edges = [128, 4096, 8192, 24000, 48000, 131072];
    let mut v: Vec<i32> = vec![40, 2100];
    let push = |v: &mut Vec<i32>, p: i32| {
        if !v.contains(&p) {
            v.push(p);
        }
    };
    if m == 1 {
        for e in edges.iter().copied().chain([262144]) {
            push(&mut v, e - 1);
            push(&mut v, e);
        }
    } else {
        let jmax = (m.min(4) - 2) as i32;
        for (k, e) in edges.into_iter().enumerate() {
            push(&mut v, e - 1);
            // m > 4: the j = jmax variants of the 48000 / 131072 edges give way to the V20
            // sessions (RT-251): pos 4090 (batch 0 cs 128, batch 1 cs 256) and pos 123
            // (128 straddle inside batch 1: row 4 attend 128 runs one chunk fewer).
            let alt = if m > 4 && k >= 4 { [4090, 123][k - 4] } else if jmax > 0 { e - 1 - jmax } else { e - 2 };
            push(&mut v, alt);
        }
        if m > 4 {
            push(&mut v, 262143);
            push(&mut v, 262143 - jmax);
            push(&mut v, 262138);
        }
    }
    for p in [300, 1000, 5000, 9999, 30000] {
        if v.len() >= N_SESS {
            break;
        }
        push(&mut v, p);
    }
    assert_eq!(v.len(), N_SESS, "m={m}: {} positions", v.len());
    v
}

struct Fx {
    gpu: GpuDevice,
    d_k: DeviceBuffer<u16>,
    d_v: DeviceBuffer<u16>,
    tables: Vec<DeviceBuffer<i32>>,
}

fn fixture() -> Fx {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let n = POOL_PAGES * PAGE * NKV * HD;
    let mut rk = Lcg(0x1234_5678);
    let mut rv = Lcg(0x1234_5678 ^ 0x5555_5555);
    let k: Vec<u16> = (0..n).map(|_| bf16(rk.f())).collect();
    let v: Vec<u16> = (0..n).map(|_| bf16(rv.f())).collect();
    let d_k = gpu.alloc::<u16>(n).unwrap();
    d_k.copy_from_host(&k).unwrap();
    let d_v = gpu.alloc::<u16>(n).unwrap();
    d_v.copy_from_host(&v).unwrap();
    // Per-session scrambled table over the pool; logical page p -> perm_s[p % POOL_PAGES].
    let tables = (0..N_SESS)
        .map(|s| {
            let mut r = Lcg(0x100 + s as u64);
            let mut perm: Vec<i32> = (0..POOL_PAGES as i32).collect();
            for i in (1..POOL_PAGES).rev() {
                let j = (r.next() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let bt: Vec<i32> = (0..TABLE_PAGES).map(|p| perm[p % POOL_PAGES]).collect();
            let d = gpu.alloc::<i32>(TABLE_PAGES).unwrap();
            d.copy_from_host(&bt).unwrap();
            d
        })
        .collect();
    Fx { gpu, d_k, d_v, tables }
}

fn nan_fill(buf: &DeviceBuffer<f32>, n: usize, bits: u32) {
    buf.copy_from_host(&vec![f32::from_bits(bits); n]).unwrap();
}

// ---------------------------------------------------------------- trace

struct Trace {
    path: std::path::PathBuf,
}
impl Trace {
    fn len(&self) -> u64 {
        laiath_kernels::trace::flush();
        std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }
    fn count(&self, from: u64, sym: &str) -> usize {
        laiath_kernels::trace::flush();
        let b = std::fs::read(&self.path).expect("read trace");
        let tail = String::from_utf8_lossy(&b[from as usize..]);
        let key = format!("\"name\":\"{sym}\"");
        tail.lines().filter(|l| l.contains(&key)).count()
    }
}

// ---------------------------------------------------------------- reference

struct RefOut {
    out: Vec<f32>,
    tier: u8,
    cs_rows: Vec<i32>,
}

/// Solo verify SDP of one session (seq_q = m at pos), routed as `fa_decode_sdp_with_paging`.
fn solo_verify(fx: &Fx, q: &[f32], m: usize, pos: i32, s: usize) -> RefOut {
    let gpu = &fx.gpu;
    let (kp, vp, bt) = (fx.d_k.as_ptr(), fx.d_v.as_ptr(), fx.tables[s].as_ptr());
    let d_q = gpu.alloc::<f32>(m * ROW).unwrap();
    d_q.copy_from_host(q).unwrap();
    let d_o = gpu.alloc::<f32>(m * ROW).unwrap();
    nan_fill(&d_o, m * ROW, REF_NAN);
    let d_po = gpu.alloc::<f32>(REF_PARTS * HD).unwrap();
    let d_pm = gpu.alloc::<f32>(REF_PARTS).unwrap();
    let d_pl = gpu.alloc::<f32>(REF_PARTS).unwrap();
    let seq_k = pos + m as i32;
    let mut cs_rows = vec![0i32; m];
    let mut used = false;
    let mut tier = u8::MAX;
    if m <= 4 {
        let attend = pos + m as i32;
        let cs = v2_cs(attend);
        if ceil_div(attend, cs) <= 64 {
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                    d_q.as_ptr(), d_o.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                    m as i32, seq_k, NQ as i32, NKV as i32, HD as i32, SCALE, pos,
                    qhpt(m), cs, cs, kp, vp, bt, PAGE as i32, 0, 0,
                )
            };
            assert_eq!(rc, 0, "ref Tier-0 multiq rc={rc} m={m} pos={pos} cs={cs}");
            used = true;
            tier = 0;
            cs_rows.iter_mut().for_each(|c| *c = cs);
        }
    }
    assert!(used || !(2..=4).contains(&m), "ref: Tier 1 reached (m={m} pos={pos}); not generated");
    if !used && m > 4 {
        let mut all_ok = true;
        let mut off = 0usize;
        while off < m {
            let batch = (m - off).min(4);
            let bps = pos + off as i32;
            let attend = bps + batch as i32;
            let cs = v2_cs(attend);
            if ceil_div(attend, cs) > 64 {
                all_ok = false;
                break;
            }
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                    d_q.as_ptr().add(off * ROW), d_o.as_mut_ptr().add(off * ROW),
                    d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                    batch as i32, seq_k, NQ as i32, NKV as i32, HD as i32, SCALE, bps,
                    qhpt(batch), cs, cs, kp, vp, bt, PAGE as i32, 0, 0,
                )
            };
            assert_eq!(rc, 0, "ref Tier-2 multiq rc={rc} m={m} pos={pos} off={off} cs={cs}");
            cs_rows[off..off + batch].iter_mut().for_each(|c| *c = cs);
            off += batch;
        }
        if all_ok {
            used = true;
            tier = 2;
        }
    }
    if !used {
        tier = 3;
        for i in 0..m {
            let abs_pos = pos + i as i32;
            let attend = abs_pos + 1;
            assert!(attend > 512, "ref Tier 3 at attend {attend} <= 512 (decode_paged) not generated");
            let cs = cs3(attend);
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(
                    d_q.as_ptr().add(i * ROW), d_o.as_mut_ptr().add(i * ROW),
                    d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                    1, attend, NQ as i32, NKV as i32, HD as i32, SCALE, abs_pos, cs,
                    kp, vp, bt, PAGE as i32, 0, 0,
                )
            };
            assert_eq!(rc, 0, "ref Tier-3 chunked_paged rc={rc} pos={pos} row={i} cs={cs}");
            cs_rows[i] = -cs;
        }
    }
    gpu.sync();
    let mut out = vec![0f32; m * ROW];
    d_o.copy_to_host(&mut out).unwrap();
    RefOut { out, tier, cs_rows }
}

// ---------------------------------------------------------------- candidate

struct CandOut {
    out: Vec<f32>,
    cs: Vec<i32>,
    t0: usize,
    t3: usize,
}

fn candidate(fx: &Fx, tr: &Trace, pos: &[i32], m: usize, q_all: &[f32]) -> CandOut {
    let gpu = &fx.gpu;
    let n_p = pos.len() * m;
    let mut attend = Vec::with_capacity(n_p);
    let mut cs = Vec::with_capacity(n_p);
    let mut btp = Vec::with_capacity(n_p);
    for (i, &p) in pos.iter().enumerate() {
        let c = vosdp_cs(p, m);
        for (j, &cj) in c.iter().enumerate() {
            attend.push(p + j as i32 + 1);
            cs.push(cj);
            btp.push(fx.tables[i].as_ptr() as u64);
        }
    }
    let max_t0 = (0..n_p).filter(|&p| cs[p] > 0).map(|p| ceil_div(attend[p], cs[p])).max().unwrap_or(0);
    let max_t3 = (0..n_p).filter(|&p| cs[p] < 0).map(|p| ceil_div(attend[p], -cs[p])).max().unwrap_or(0);
    let kp = vec![fx.d_k.as_ptr() as u64; n_p];
    let vp = vec![fx.d_v.as_ptr() as u64; n_p];
    let d_kp = gpu.alloc::<u64>(n_p).unwrap();
    d_kp.copy_from_host(&kp).unwrap();
    let d_vp = gpu.alloc::<u64>(n_p).unwrap();
    d_vp.copy_from_host(&vp).unwrap();
    let d_btp = gpu.alloc::<u64>(n_p).unwrap();
    d_btp.copy_from_host(&btp).unwrap();
    let d_att = gpu.alloc::<i32>(n_p).unwrap();
    d_att.copy_from_host(&attend).unwrap();
    let d_cs = gpu.alloc::<i32>(n_p).unwrap();
    d_cs.copy_from_host(&cs).unwrap();
    let d_q = gpu.alloc::<f32>(n_p * ROW).unwrap();
    d_q.copy_from_host(q_all).unwrap();
    let d_o = gpu.alloc::<f32>(n_p * ROW).unwrap();
    nan_fill(&d_o, n_p * ROW, CAND_NAN);
    let d_po = gpu.alloc::<f32>(n_p * STRIDE * HD).unwrap();
    let d_pm = gpu.alloc::<f32>(n_p * STRIDE).unwrap();
    let d_pl = gpu.alloc::<f32>(n_p * STRIDE).unwrap();
    gpu.sync();
    let off = tr.len();
    if max_t0 > 0 {
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
                d_q.as_ptr(), d_o.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                STRIDE as i32, n_p as i32, NQ as i32, NKV as i32, HD as i32, SCALE, 2, max_t0,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_btp.as_ptr() as *const *const i32, d_att.as_ptr(), d_cs.as_ptr(), PAGE as i32,
            )
        };
        assert_eq!(rc, 0, "cand v2_lgrf nsess rc={rc} m={m} n_p={n_p} max_t0={max_t0}");
    }
    if max_t3 > 0 {
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess(
                d_q.as_ptr(), d_o.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                STRIDE as i32, n_p as i32, NQ as i32, NKV as i32, HD as i32, SCALE, max_t3,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_btp.as_ptr() as *const *const i32, d_att.as_ptr(), d_cs.as_ptr(), PAGE as i32,
            )
        };
        assert_eq!(rc, 0, "cand chunked_paged nsess rc={rc} m={m} n_p={n_p} max_t3={max_t3}");
    }
    gpu.sync();
    let t0 = tr.count(off, T0_SYM);
    let t3 = tr.count(off, T3_SYM);
    let mut out = vec![0f32; n_p * ROW];
    d_o.copy_to_host(&mut out).unwrap();
    CandOut { out, cs, t0, t3 }
}

// ---------------------------------------------------------------- test

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sdp_nsess_verify_rows_bits() {
    // Trace on before the first kernel call (enabled() caches at first use).
    let dir = std::env::temp_dir().join(format!("vosdp_bits_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("trace.jsonl");
    // SAFETY: single-threaded test (--test-threads=1); set before any reader.
    unsafe {
        std::env::set_var("LAIATH_TRACE_KERNELS", "1");
        std::env::set_var("LAIATH_TRACE_FILE", &path);
    }
    assert!(laiath_kernels::trace::enabled(), "kernel trace did not turn on");
    let tr = Trace { path };
    let fx = fixture();

    let mut fails = 0usize;
    for (mi, &m) in M_SET.iter().enumerate() {
        let pos = positions(m);
        // Distinct f32 q rows per (session, row): one stream per m, session-major rows.
        let mut rq = Lcg(0xA5A5_0000 + mi as u64 * 0x1_0000);
        let q_all: Vec<f32> = (0..N_SESS * m * ROW).map(|_| rq.f()).collect();

        let refs: Vec<RefOut> = (0..N_SESS)
            .map(|i| solo_verify(&fx, &q_all[i * m * ROW..(i + 1) * m * ROW], m, pos[i], i))
            .collect();
        let cand = candidate(&fx, &tr, &pos, m, &q_all);

        let (mut differ, mut sentinel, mut cs_mismatch) = (0usize, 0usize, 0usize);
        let (mut straddle, mut cs_edge, mut t3_rows) = (0usize, 0usize, 0usize);
        for i in 0..N_SESS {
            let r = &refs[i];
            println!(
                "VOSDP_SESS m={m} session={i} pos={} tier={} cs_rows={:?}",
                pos[i], r.tier, r.cs_rows
            );
            for j in 0..m {
                let p = i * m + j;
                let a = pos[i] + j as i32 + 1;
                let c_ref = r.cs_rows[j];
                let c_cand = cand.cs[p];
                if c_ref != c_cand {
                    cs_mismatch += 1;
                    println!("VOSDP_CS_MISMATCH m={m} session={i} row={j} attend={a} cs_ref={c_ref} cs_cand={c_cand}");
                }
                if c_cand > 0 {
                    let e = pos[i] + ((j / 4) * 4 + 4).min(m) as i32;
                    if ceil_div(a, c_cand) < ceil_div(e, c_cand) {
                        straddle += 1;
                    }
                    if c_cand != v2_cs(a) {
                        cs_edge += 1;
                    }
                } else {
                    t3_rows += 1;
                }
                let rr = &r.out[j * ROW..(j + 1) * ROW];
                let cr = &cand.out[p * ROW..(p + 1) * ROW];
                sentinel += rr.iter().filter(|x| x.to_bits() == REF_NAN).count();
                sentinel += cr.iter().filter(|x| x.to_bits() == CAND_NAN).count();
                if rr.iter().zip(cr).any(|(x, y)| x.to_bits() != y.to_bits()) {
                    differ += 1;
                    let max_abs = rr.iter().zip(cr).map(|(x, y)| (x - y).abs()).fold(0f32, |acc, d| {
                        if d.is_nan() || acc.is_nan() { f32::NAN } else { acc.max(d) }
                    });
                    println!(
                        "VOSDP_DIFF m={m} session={i} row={j} attend={a} cs_ref={c_ref} cs_cand={c_cand} max_abs={max_abs:e}"
                    );
                }
            }
        }
        let rows = N_SESS * m;
        let want_t3 = usize::from(t3_rows > 0);
        println!(
            "VOSDP_COVER m={m} straddle128_or_edge_rows={straddle} cs_edge_rows={cs_edge} tier3_rows={t3_rows} cs_mismatch={cs_mismatch}"
        );
        println!("VOSDP_HASH m={m} cand_bits_hash={:016x}", fnv(&cand.out));
        println!(
            "VOSDP_BITS rows={rows} differ={differ} launches_t0={} launches_t3={} sentinel_left={sentinel} m={m}",
            cand.t0, cand.t3
        );
        // Coverage: every m >= 2 holds a row that runs fewer chunks than its batch (C-VOSDP 6)
        // and a row whose decode cs differs from its batch cs; m in {1, 5, 7, 8, 16} holds Tier-3 rows.
        let cover_ok = (m < 2 || (straddle > 0 && cs_edge > 0)) && (!matches!(m, 1 | 5 | 7 | 8 | 16) || t3_rows > 0);
        if differ != 0 || sentinel != 0 || cs_mismatch != 0 || cand.t0 != 1 || cand.t3 != want_t3 || !cover_ok {
            println!("VOSDP_FAIL m={m} cover_ok={}", cover_ok as i32);
            fails += 1;
        }
    }
    assert_eq!(fails, 0, "sdp_nsess_verify_rows_bits: {fails} m value(s) failed");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
