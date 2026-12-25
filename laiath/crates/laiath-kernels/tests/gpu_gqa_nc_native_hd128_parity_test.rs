// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpark GQA-NATIVE non-causal attention parity + OOB harness, head_dim 128
//! (`laiath_esimd_gqa_nc_native_hd128`, `sycl/sdp_gqa_noncausal_native_hd128_lgrf.cpp`;
//! MiniCPM5 DSpark draft: n_q 32, n_kv 2, group 16, seq_q 1..=8).
//!
//! Uses the PRODUCTION strided K/V layout (the `dflash.rs` ctx cache):
//! `[n_kv, cache_rows, 128]` bf16, `kv_head_stride = cache_rows*128`, the
//! window `[ws, ws+seq_k)` addressed by offsetting the base pointer `ws*128`.
//! Every K/V element OUTSIDE the window is a bf16 NaN, and dst is pre-filled
//! with NaN: an out-of-window read (under-read, read past row seq_k-1 into the
//! next head / past the allocation's tail on kv head 1) or an unwritten dst
//! element shows up as a non-finite output.
//!
//! Gates per case (same tolerance rationale as
//! `dflash2_gqa_noncausal_nsess_parity_test.rs`: both paths cast softmax P to
//! bf16 before P.V):
//!   G1 output all finite (OOB / coverage).
//!   G2 vs the chain it replaces (`laiath_repeat_kv_bf16` x2 +
//!      `laiath_gqa_attention_noncausal`, called exactly as dflash.rs's fallback):
//!      rel = max_abs/|ref|_inf <= 5e-3, cossim >= 0.9999.
//!   G3 vs an f64 CPU reference on the same bf16 inputs (same gate).
//!   G4 run-to-run bit-identical (second launch into a NaN-filled dst).
//!   G5 shapes the scratch cannot hold (rows > 128, group*seq_q <= 8) return nonzero.
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gpu_gqa_nc_native_hd128_parity_test -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;

const HD: usize = 128;
const N_KV: usize = 2;
const N_Q: usize = 32;
const COSSIM_GATE: f32 = 0.9999;
const REL_GATE: f32 = 5e-3;
const BF16_NAN: u16 = 0x7FC0;

// cargo runs the tests of one binary on parallel threads; two tests sharing the one GPU queue
// (GpuDevice init/shutdown, oneDNN, the kernel's static scratch) collide (h2d MemcpyFailed,
// a corrupted chain output). Serialize them so the file is green with or without --test-threads=1.
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next_u64() as f64) / (u64::MAX as f64) + 1e-12;
        let u2 = (self.next_u64() as f64) / (u64::MAX as f64);
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}
fn bf(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn unbf(x: u16) -> f32 { f32::from_bits((x as u32) << 16) }

fn cossim(a: &[f32], b: &[f32]) -> f32 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += *x as f64 * *y as f64;
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    (d / (na.sqrt() * nb.sqrt()).max(1e-30)) as f32
}
fn gate(label: &str, reference: &[f32], got: &[f32]) -> bool {
    let mut max_abs = 0f32;
    for (r, g) in reference.iter().zip(got) { max_abs = max_abs.max((r - g).abs()); }
    let peak = reference.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
    let rel = max_abs / peak;
    let cs = cossim(reference, got);
    let pass = rel <= REL_GATE && cs >= COSSIM_GATE;
    println!(
        "    [{label}] {} max_abs={max_abs:.3e} rel={rel:.3e} cossim={cs:.7}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}

/// f64 reference: q [n_q, seq_q, hd], kv window rows read through the strided layout.
fn cpu_ref(q: &[u16], k: &[u16], v: &[u16], seq_q: usize, seq_k: usize, ws: usize,
           kvs: usize, scale: f32) -> Vec<f32> {
    let group = N_Q / N_KV;
    let mut out = vec![0f32; N_Q * seq_q * HD];
    let mut s = vec![0f64; seq_k];
    for h in 0..N_Q {
        let kvh = h / group;
        let kb = kvh * kvs + ws * HD;
        for i in 0..seq_q {
            let qr = &q[(h * seq_q + i) * HD..][..HD];
            let mut mx = f64::NEG_INFINITY;
            for j in 0..seq_k {
                let kr = &k[kb + j * HD..][..HD];
                let mut acc = 0f64;
                for d in 0..HD { acc += unbf(qr[d]) as f64 * unbf(kr[d]) as f64; }
                s[j] = acc * scale as f64;
                mx = mx.max(s[j]);
            }
            let mut den = 0f64;
            for j in 0..seq_k { s[j] = (s[j] - mx).exp(); den += s[j]; }
            let o = &mut out[(h * seq_q + i) * HD..][..HD];
            let mut acc = vec![0f64; HD];
            for j in 0..seq_k {
                let vr = &v[kb + j * HD..][..HD];
                let p = s[j] / den;
                for d in 0..HD { acc[d] += p * unbf(vr[d]) as f64; }
            }
            for d in 0..HD { o[d] = acc[d] as f32; }
        }
    }
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gqa_nc_native_hd128_strided_parity_vs_chain_and_f64() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const ROWS: usize = 12296; // production cache_rows -> kv_head_stride 1573888
    const KVS: usize = ROWS * HD;
    let scale = 1.0f32 / (HD as f32).sqrt();

    // (seq_q, seq_k, ws, q_amp, cpu_ref?)
    let cases: [(usize, usize, usize, f32, bool); 13] = [
        (7, 6045, ROWS - 6045, 1.0, true),  // ctx 6038 shape, window ends at allocation end
        (7, 3482, 1000, 4.0, true),         // ctx 3475 shape, NaN rows after the window
        (8, 12296, 0, 1.0, false),          // full cache, rows 128
        (8, 129, ROWS - 129, 4.0, true),
        (8, 37, 100, 8.0, true),
        (8, 8, ROWS - 8, 4.0, true),
        (1, 8, 9, 1.0, true),               // rows 16, one 16-token tail group
        (1, 37, ROWS - 37, 4.0, true),
        (1, 6045, 3, 4.0, true),
        (2, 1, 9, 1.0, true),               // seq_k 1
        (3, 129, 7, 4.0, true),
        (5, 1000, 500, 4.0, true),
        (6, 4097, ROWS - 4097, 4.0, true),
    ];
    let mut all_pass = true;
    let mut rng = Lcg(0x5eed_d5a7);
    let kv_n = N_KV * KVS;
    let d_k = gpu.alloc::<u16>(kv_n).expect("alloc k"); // exact size
    let d_v = gpu.alloc::<u16>(kv_n).expect("alloc v");
    for &(seq_q, seq_k, ws, q_amp, do_cpu) in cases.iter() {
        assert!(ws + seq_k <= ROWS);
        println!("  case seq_q={seq_q} seq_k={seq_k} ws={ws} q_amp={q_amp}");
        let mut k = vec![BF16_NAN; kv_n];
        let mut v = vec![BF16_NAN; kv_n];
        for h in 0..N_KV {
            for j in ws..ws + seq_k {
                for d in 0..HD {
                    k[h * KVS + j * HD + d] = bf(rng.normal());
                    v[h * KVS + j * HD + d] = bf(rng.normal());
                }
            }
        }
        let n_out = N_Q * seq_q * HD;
        let q: Vec<u16> = (0..n_out).map(|_| bf(rng.normal() * q_amp)).collect();
        d_k.copy_from_host(&k).expect("h2d k");
        d_v.copy_from_host(&v).expect("h2d v");
        let d_q = gpu.alloc::<u16>(n_out).expect("alloc q");
        d_q.copy_from_host(&q).expect("h2d q");
        let d_nat = gpu.alloc::<f32>(n_out).expect("alloc nat");
        d_nat.copy_from_host(&vec![f32::NAN; n_out]).expect("nan fill");
        let off = ws * HD;

        let rc = unsafe {
            attention::laiath_esimd_gqa_nc_native_hd128(
                d_q.as_ptr(), d_k.as_ptr().add(off), d_v.as_ptr().add(off), d_nat.as_mut_ptr(),
                seq_q as i32, seq_k as i32, N_Q as i32, N_KV as i32, HD as i32, scale, KVS as i64,
            )
        };
        assert_eq!(rc, 0, "native rc={rc}");
        gpu.sync();
        let mut nat = vec![0f32; n_out];
        d_nat.copy_to_host(&mut nat).expect("d2h nat");
        let nonfinite = nat.iter().filter(|x| !x.is_finite()).count();
        println!("    [G1 finite] {} nonfinite={nonfinite}/{n_out}",
                 if nonfinite == 0 { "PASS" } else { "FAIL" });
        all_pass &= nonfinite == 0;

        let d_nat2 = gpu.alloc::<f32>(n_out).expect("alloc nat2");
        d_nat2.copy_from_host(&vec![f32::NAN; n_out]).expect("nan fill 2");
        let rc2 = unsafe {
            attention::laiath_esimd_gqa_nc_native_hd128(
                d_q.as_ptr(), d_k.as_ptr().add(off), d_v.as_ptr().add(off), d_nat2.as_mut_ptr(),
                seq_q as i32, seq_k as i32, N_Q as i32, N_KV as i32, HD as i32, scale, KVS as i64,
            )
        };
        assert_eq!(rc2, 0, "native rc2={rc2}");
        gpu.sync();
        let mut nat2 = vec![0f32; n_out];
        d_nat2.copy_to_host(&mut nat2).expect("d2h nat2");
        let same = nat.iter().zip(&nat2).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("    [G4 run-to-run] {}", if same { "PASS bit-identical" } else { "FAIL" });
        all_pass &= same;

        // Old chain, exactly as the dflash.rs fallback calls it.
        let exp_n = N_Q * seq_k * HD;
        let d_kx = gpu.alloc::<u16>(exp_n).expect("alloc k_exp");
        let d_vx = gpu.alloc::<u16>(exp_n).expect("alloc v_exp");
        let d_old = gpu.alloc::<f32>(n_out).expect("alloc old");
        unsafe {
            assert_eq!(elementwise::laiath_repeat_kv_bf16(d_k.as_ptr().add(off), d_kx.as_mut_ptr(),
                N_KV as i32, N_Q as i32, seq_k as i32, HD as i32, KVS as i32), 0);
            assert_eq!(elementwise::laiath_repeat_kv_bf16(d_v.as_ptr().add(off), d_vx.as_mut_ptr(),
                N_KV as i32, N_Q as i32, seq_k as i32, HD as i32, KVS as i32), 0);
            assert_eq!(attention::laiath_gqa_attention_noncausal(d_q.as_ptr(), d_kx.as_ptr(),
                d_vx.as_ptr(), d_old.as_mut_ptr(), seq_q as i32, seq_k as i32, N_Q as i32,
                N_KV as i32, HD as i32, scale), 0);
        }
        gpu.sync();
        let mut old = vec![0f32; n_out];
        d_old.copy_to_host(&mut old).expect("d2h old");
        all_pass &= gate("G2 vs repeat_kv+oneDNN", &old, &nat);

        if do_cpu {
            let r = cpu_ref(&q, &k, &v, seq_q, seq_k, ws, KVS, scale);
            all_pass &= gate("G3 vs f64 CPU", &r, &nat);
            gate("info: old chain vs f64 CPU", &r, &old);
        }
    }

    // G5: shapes the scratch / tiling cannot hold must be refused (no work submitted).
    let d_q = gpu.alloc::<u16>(N_Q * 9 * HD).expect("alloc q g5");
    let d_o = gpu.alloc::<f32>(N_Q * 9 * HD).expect("alloc o g5");
    for &(sq, nq, nkv) in &[(9usize, N_Q, N_KV), (1, 4, 2), (0, N_Q, N_KV)] {
        let rc = unsafe {
            attention::laiath_esimd_gqa_nc_native_hd128(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_o.as_mut_ptr(),
                sq as i32, 64, nq as i32, nkv as i32, HD as i32, scale, KVS as i64,
            )
        };
        let ok = rc != 0;
        println!("  [G5 refuse seq_q={sq} n_q={nq} n_kv={nkv}] {} rc={rc}", if ok { "PASS" } else { "FAIL" });
        all_pass &= ok;
    }
    let rc = unsafe {
        attention::laiath_esimd_gqa_nc_native_hd128(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_o.as_mut_ptr(),
            1, 64, N_Q as i32, N_KV as i32, 256, scale, KVS as i64,
        )
    };
    println!("  [G5 refuse head_dim=256] {} rc={rc}", if rc != 0 { "PASS" } else { "FAIL" });
    all_pass &= rc != 0;
    gpu.sync();

    assert!(all_pass, "gqa_nc_native_hd128 parity FAILED (see per-case lines)");
    println!("*** PASS (laiath_esimd_gqa_nc_native_hd128 strided parity) ***");
}

/// f64 reference for an arbitrary head split (Inkling DSpark draft: 24 q / 8 kv).
fn cpu_ref_nh(q: &[u16], k: &[u16], v: &[u16], seq_q: usize, seq_k: usize, ws: usize,
              kvs: usize, scale: f32, n_q: usize, n_kv: usize) -> Vec<f32> {
    let group = n_q / n_kv;
    let mut out = vec![0f32; n_q * seq_q * HD];
    let mut s = vec![0f64; seq_k];
    for h in 0..n_q {
        let kb = (h / group) * kvs + ws * HD;
        for i in 0..seq_q {
            let qr = &q[(h * seq_q + i) * HD..][..HD];
            let mut mx = f64::NEG_INFINITY;
            for j in 0..seq_k {
                let kr = &k[kb + j * HD..][..HD];
                let mut acc = 0f64;
                for d in 0..HD { acc += unbf(qr[d]) as f64 * unbf(kr[d]) as f64; }
                s[j] = acc * scale as f64;
                mx = mx.max(s[j]);
            }
            let mut den = 0f64;
            for j in 0..seq_k { s[j] = (s[j] - mx).exp(); den += s[j]; }
            let mut acc = vec![0f64; HD];
            for j in 0..seq_k {
                let vr = &v[kb + j * HD..][..HD];
                let p = s[j] / den;
                for d in 0..HD { acc[d] += p * unbf(vr[d]) as f64; }
            }
            for d in 0..HD { out[(h * seq_q + i) * HD + d] = acc[d] as f32; }
        }
    }
    out
}

/// Inkling DSpark draft shape: 24 q / 8 kv heads (group 3), hd 128, seq_q 1..=8, strided cache with the
/// SWA window as a pointer offset (`ws*128`), NaN outside the window.
/// G1 finite, G2 vs repeat_kv+noncausal chain, G3 vs f64 CPU, G4 bit-identical.
/// The kernel refuses only a single-thread work-group: nthr = ceil(group*seq_q / 8) == 1 needs JM = 8 image
/// loads per thread (`jm_need` in sdp_gqa_noncausal_native_hd128_lgrf.cpp, `else return 1`), so
/// group*seq_q <= 8 (seq_q 1..=2) must be refused (nonzero rc, the caller then takes the exact
/// repeat_kv + noncausal fallback); every other seq_q (3..=8, rows 9..24) runs and must pass G1-G4.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dflash2,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gqa_nc_native_hd128_24_8_seqq_1_to_8_parity() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    const NQ: usize = 24;
    const NKV: usize = 8;
    const ROWS: usize = 8216;
    const KVS: usize = ROWS * HD;
    let gpu = GpuDevice::init().expect("GPU init");
    let scale = 1.0f32 / (HD as f32).sqrt();
    let mut all_pass = true;
    let mut rng = Lcg(0x24_08_d5a7);
    let kv_n = NKV * KVS;
    let d_k = gpu.alloc::<u16>(kv_n).expect("alloc k");
    let d_v = gpu.alloc::<u16>(kv_n).expect("alloc v");
    // (seq_k, ws): SWA-like window of 1024+8 at the end, short ctx, full-ish ctx.
    for &(seq_k, ws) in &[(1032usize, ROWS - 1032), (37, 100), (4105, 3)] {
        let mut k = vec![BF16_NAN; kv_n];
        let mut v = vec![BF16_NAN; kv_n];
        for h in 0..NKV {
            for j in ws..ws + seq_k {
                for d in 0..HD {
                    k[h * KVS + j * HD + d] = bf(rng.normal());
                    v[h * KVS + j * HD + d] = bf(rng.normal());
                }
            }
        }
        d_k.copy_from_host(&k).expect("h2d k");
        d_v.copy_from_host(&v).expect("h2d v");
        let off = ws * HD;
        for seq_q in 1..=8usize {
            println!("  case 24/8 seq_q={seq_q} seq_k={seq_k} ws={ws}");
            let n_out = NQ * seq_q * HD;
            let q: Vec<u16> = (0..n_out).map(|_| bf(rng.normal() * 2.0)).collect();
            let d_q = gpu.alloc::<u16>(n_out).expect("alloc q");
            d_q.copy_from_host(&q).expect("h2d q");
            let run = |d_dst: &laiath_kernels::gpu::DeviceBuffer<f32>| unsafe {
                attention::laiath_esimd_gqa_nc_native_hd128(
                    d_q.as_ptr(), d_k.as_ptr().add(off), d_v.as_ptr().add(off), d_dst.as_mut_ptr(),
                    seq_q as i32, seq_k as i32, NQ as i32, NKV as i32, HD as i32, scale, KVS as i64,
                )
            };
            let d_nat = gpu.alloc::<f32>(n_out).expect("alloc nat");
            d_nat.copy_from_host(&vec![f32::NAN; n_out]).expect("nan fill");
            let rc = run(&d_nat);
            gpu.sync();
            if (NQ / NKV) * seq_q <= 8 {
                println!("    [refuse group*seq_q<=8] {} rc={rc}", if rc != 0 { "PASS" } else { "FAIL" });
                all_pass &= rc != 0;
                continue;
            }
            assert_eq!(rc, 0, "native 24/8 seq_q={seq_q} rc={rc}");
            let mut nat = vec![0f32; n_out];
            d_nat.copy_to_host(&mut nat).expect("d2h nat");
            let nonfinite = nat.iter().filter(|x| !x.is_finite()).count();
            println!("    [G1 finite] {} nonfinite={nonfinite}/{n_out}", if nonfinite == 0 { "PASS" } else { "FAIL" });
            all_pass &= nonfinite == 0;

            let d_nat2 = gpu.alloc::<f32>(n_out).expect("alloc nat2");
            d_nat2.copy_from_host(&vec![f32::NAN; n_out]).expect("nan fill 2");
            assert_eq!(run(&d_nat2), 0);
            gpu.sync();
            let mut nat2 = vec![0f32; n_out];
            d_nat2.copy_to_host(&mut nat2).expect("d2h nat2");
            let same = nat.iter().zip(&nat2).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("    [G4 run-to-run] {}", if same { "PASS bit-identical" } else { "FAIL" });
            all_pass &= same;

            let exp_n = NQ * seq_k * HD;
            let d_kx = gpu.alloc::<u16>(exp_n).expect("alloc k_exp");
            let d_vx = gpu.alloc::<u16>(exp_n).expect("alloc v_exp");
            let d_old = gpu.alloc::<f32>(n_out).expect("alloc old");
            unsafe {
                assert_eq!(elementwise::laiath_repeat_kv_bf16(d_k.as_ptr().add(off), d_kx.as_mut_ptr(),
                    NKV as i32, NQ as i32, seq_k as i32, HD as i32, KVS as i32), 0);
                assert_eq!(elementwise::laiath_repeat_kv_bf16(d_v.as_ptr().add(off), d_vx.as_mut_ptr(),
                    NKV as i32, NQ as i32, seq_k as i32, HD as i32, KVS as i32), 0);
                assert_eq!(attention::laiath_gqa_attention_noncausal(d_q.as_ptr(), d_kx.as_ptr(),
                    d_vx.as_ptr(), d_old.as_mut_ptr(), seq_q as i32, seq_k as i32, NQ as i32,
                    NKV as i32, HD as i32, scale), 0);
            }
            gpu.sync();
            let mut old = vec![0f32; n_out];
            d_old.copy_to_host(&mut old).expect("d2h old");
            all_pass &= gate("G2 vs repeat_kv+oneDNN", &old, &nat);
            let r = cpu_ref_nh(&q, &k, &v, seq_q, seq_k, ws, KVS, scale, NQ, NKV);
            all_pass &= gate("G3 vs f64 CPU", &r, &nat);
        }
    }
    assert!(all_pass, "gqa_nc_native_hd128 24/8 parity FAILED (see per-case lines)");
    println!("*** PASS (24/8 native hd128 parity) ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
