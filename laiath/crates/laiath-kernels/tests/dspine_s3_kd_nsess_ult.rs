// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! S3 KD kernel ULT: the N-session entries added for the DSpine fused N x M verify
//! (`.laiath/tasks/11-09-dspine-qwen38-27b-s3-quality/plan.md`, Kernel routing KD).
//!
//!   * `kd_tail_phase1_runtime_qlen_vs_cpu` — `laiath_esimd_cascade_tail_phase1_nsess_lgrf`
//!     at seq_q 9/12/16 (the runtime-QLEN (24,4) instantiation) + the N-session
//!     phase2 merge vs a scalar f32 causal-attention oracle, cosine >= 0.9999 per
//!     session, ragged attend lengths, scrambled block tables.
//!   * `kd_phase2_merge_nsess_bitwise` — `laiath_esimd_cascade_phase2_merge_nsess_lgrf`
//!     equals one `laiath_esimd_cascade_phase2_merge_lgrf` per session BIT FOR BIT
//!     (seq_q 2 and 8, compile-time tail partials).
//!   * `kd_kv_write_nsess_bitwise` — `laiath_kv_write_pos_bf16_paged_m_nsess` writes
//!     the same pool bytes as 2n `laiath_kv_write_pos_bf16_paged_m` calls, and skips
//!     a row past the session's block count (OOB guard) without touching the pool.
//!   * `kd_argmax_sessmask_vs_per_session` — `laiath_argmax_f32_m_sessmask` equals one
//!     `laiath_argmax_f32_m` per session with mixed EOS masks.
//!   * `kd_f32_to_bf16_copy_nptr_bitwise` — `laiath_esimd_f32_to_bf16_copy_nptr`
//!     equals n `laiath_esimd_f32_to_bf16_copy` calls (incl. a ragged tail).
//!
//! Run:
//!   cargo test -p laiath-kernels --release --features sycl --test dspine_s3_kd_nsess_ult \
//!     -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const HD: usize = 256;
const NQ: usize = 24;
const NKV: usize = 4;
const PAGE: usize = 64;
const MAX_CHUNK_TOTAL: usize = 256;
const CASCADE_VERIFY_M: usize = 4;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}
fn bf16f(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).unwrap();
    d.copy_from_host(v).unwrap();
    d
}
fn down<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    d.copy_to_host(&mut v).unwrap();
    v
}

fn cossim(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(f64::MIN_POSITIVE)
}

/// Scrambled block table of `n` blocks (a permutation), deterministic.
fn block_table(n: usize, seed: u64) -> Vec<i32> {
    let mut v: Vec<i32> = (0..n as i32).collect();
    let mut s = seed | 1;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = (s >> 33) as usize % (i + 1);
        v.swap(i, j);
    }
    v
}

struct Sess {
    attend: usize,
    k: Vec<u16>, // pool [n_blocks*PAGE, NKV*HD]
    v: Vec<u16>,
    bt: Vec<i32>,
}

fn make_sess(attend: usize, seed: u64) -> Sess {
    let n_blocks = attend.div_ceil(PAGE) + 1;
    let mut r = Lcg(seed);
    let rows = n_blocks * PAGE;
    let k: Vec<u16> = (0..rows * NKV * HD).map(|_| bf16(r.next())).collect();
    let v: Vec<u16> = (0..rows * NKV * HD).map(|_| bf16(r.next())).collect();
    Sess { attend, k, v, bt: block_table(n_blocks, seed ^ 0x9E37) }
}

/// Scalar f32 causal attention for one session: query row qi (absolute position
/// attend - qlen + qi) attends keys [0, attend - qlen + qi]. Q f32 [qlen, NQ, HD].
fn cpu_causal(s: &Sess, q: &[f32], qlen: usize, scale: f32) -> Vec<f32> {
    let qpk = NQ / NKV;
    let history = s.attend - qlen;
    let row_of = |pos: usize| -> usize { s.bt[pos / PAGE] as usize * PAGE + pos % PAGE };
    let mut out = vec![0f32; qlen * NQ * HD];
    for qi in 0..qlen {
        let last = history + qi;
        for qh in 0..NQ {
            let kvh = qh / qpk;
            let qv = &q[(qi * NQ + qh) * HD..(qi * NQ + qh + 1) * HD];
            let mut sc = Vec::with_capacity(last + 1);
            for p in 0..=last {
                let r = row_of(p);
                let kr = &s.k[(r * NKV + kvh) * HD..(r * NKV + kvh + 1) * HD];
                let d: f32 = qv.iter().zip(kr).map(|(&a, &b)| a * bf16f(b)).sum();
                sc.push(d * scale);
            }
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let w: Vec<f32> = sc.iter().map(|&x| (x - mx).exp()).collect();
            let den: f32 = w.iter().sum();
            let o = &mut out[(qi * NQ + qh) * HD..(qi * NQ + qh + 1) * HD];
            for (p, &wp) in w.iter().enumerate() {
                let r = row_of(p);
                let vr = &s.v[(r * NKV + kvh) * HD..(r * NKV + kvh + 1) * HD];
                for d in 0..HD {
                    o[d] += wp * bf16f(vr[d]);
                }
            }
            for x in o.iter_mut() {
                *x /= den;
            }
        }
    }
    out
}

/// Runs tail phase1 (kv_start 0) over `sess` at `qlen` / `cs` and the N-session
/// merge into a pooled [n*qlen, NQ, HD] output. Returns (output, phase1 part buffers).
fn run_tail(gpu: &GpuDevice, sess: &[Sess], q: &[f32], qlen: usize, cs: usize, scale: f32)
    -> (Vec<f32>, DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<f32>, Vec<i32>, i32)
{
    let n = sess.len();
    let stride = (MAX_CHUNK_TOTAL * CASCADE_VERIFY_M * NQ) as i32;
    let kd: Vec<DeviceBuffer<u16>> = sess.iter().map(|s| up(gpu, &s.k)).collect();
    let vd: Vec<DeviceBuffer<u16>> = sess.iter().map(|s| up(gpu, &s.v)).collect();
    let btd: Vec<DeviceBuffer<i32>> = sess.iter().map(|s| up(gpu, &s.bt)).collect();
    let kp = up(gpu, &kd.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let vp = up(gpu, &vd.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let bp = up(gpu, &btd.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let attend: Vec<i32> = sess.iter().map(|s| s.attend as i32).collect();
    let chunkn: Vec<i32> = sess.iter().map(|s| s.attend.div_ceil(cs) as i32).collect();
    let max_chunk = *chunkn.iter().max().unwrap();
    let ad = up(gpu, &attend);
    let cd = up(gpu, &chunkn);
    let qd = up(gpu, q);
    let po = gpu.alloc::<f32>(n * stride as usize * HD).unwrap();
    let pm = gpu.alloc::<f32>(n * stride as usize).unwrap();
    let pl = gpu.alloc::<f32>(n * stride as usize).unwrap();
    let out = gpu.alloc::<f32>(n * qlen * NQ * HD).unwrap();
    let rc = unsafe {
        attention::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
            qd.as_ptr(), po.as_mut_ptr(), pm.as_mut_ptr(), pl.as_mut_ptr(), stride,
            n as i32, qlen as i32, NQ as i32, NKV as i32, HD as i32, scale,
            0, 0, cs as i32, max_chunk, if n == 1 { attend[0] } else { 0 },
            kp.as_ptr() as *const *const u16, vp.as_ptr() as *const *const u16,
            bp.as_ptr() as *const *const i32, ad.as_ptr(), cd.as_ptr(), PAGE as i32,
        )
    };
    assert_eq!(rc, 0, "tail_phase1_nsess rc (n={n} qlen={qlen} cs={cs})");
    let rc = unsafe {
        attention::laiath_esimd_cascade_phase2_merge_nsess_lgrf(
            po.as_ptr(), pm.as_ptr(), pl.as_ptr(), stride, out.as_mut_ptr(),
            n as i32, qlen as i32, NQ as i32, HD as i32, 0, cd.as_ptr(),
        )
    };
    assert_eq!(rc, 0, "phase2_merge_nsess rc");
    gpu.sync();
    let o = down(&out, n * qlen * NQ * HD);
    drop((kd, vd, btd, kp, vp, bp, ad, cd, qd, out));
    (o, po, pm, pl, chunkn, stride)
}

fn make_q(n: usize, qlen: usize, seed: u64) -> Vec<f32> {
    let mut r = Lcg(seed);
    (0..n * qlen * NQ * HD).map(|_| r.next()).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd_tail_phase1_runtime_qlen_vs_cpu() {
    let gpu = GpuDevice::init().expect("GPU init");
    let scale = 1.0 / (HD as f32).sqrt();
    let mut worst = 1.0f64;
    for &qlen in &[9usize, 12, 16] {
        for &cs in &[128usize, 256] {
            // Ragged attend lengths incl. a page edge and a non-multiple of cs.
            let lens = [qlen + 3, 300, 1024, 1500];
            let sess: Vec<Sess> = lens.iter().enumerate().map(|(i, &a)| make_sess(a, 11 + i as u64 * 7 + qlen as u64)).collect();
            let q = make_q(sess.len(), qlen, 5 + qlen as u64);
            let (out, ..) = run_tail(&gpu, &sess, &q, qlen, cs, scale);
            for (i, s) in sess.iter().enumerate() {
                let qs = &q[i * qlen * NQ * HD..(i + 1) * qlen * NQ * HD];
                let refv = cpu_causal(s, qs, qlen, scale);
                let dv = &out[i * qlen * NQ * HD..(i + 1) * qlen * NQ * HD];
                let nonfinite = dv.iter().filter(|x| !x.is_finite()).count();
                let c = cossim(dv, &refv);
                worst = worst.min(c);
                println!("KD_TAIL qlen={qlen} cs={cs} session={i} attend={} cos={c:.7} nonfinite={nonfinite}", s.attend);
                assert_eq!(nonfinite, 0);
                assert!(c >= 0.9999, "tail runtime-QLEN qlen={qlen} cs={cs} s{i}: cos {c} < 0.9999");
            }
        }
    }
    println!("KD_TAIL_OK worst_cos={worst:.7}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd_phase2_merge_nsess_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    let scale = 1.0 / (HD as f32).sqrt();
    for &qlen in &[2usize, 8] {
        let lens = [700usize, 130, 2000];
        let sess: Vec<Sess> = lens.iter().enumerate().map(|(i, &a)| make_sess(a, 101 + i as u64)).collect();
        let q = make_q(sess.len(), qlen, 77);
        let (out_nsess, po, pm, pl, chunkn, stride) = run_tail(&gpu, &sess, &q, qlen, 128, scale);
        let mut diff = 0usize;
        for i in 0..sess.len() {
            let dst = gpu.alloc::<f32>(qlen * NQ * HD).unwrap();
            let off = i * stride as usize;
            let rc = unsafe {
                attention::laiath_esimd_cascade_phase2_merge_lgrf(
                    po.as_ptr().add(off * HD), pm.as_ptr().add(off), pl.as_ptr().add(off),
                    dst.as_mut_ptr(), qlen as i32, NQ as i32, HD as i32, chunkn[i],
                )
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let d = down(&dst, qlen * NQ * HD);
            let b = &out_nsess[i * qlen * NQ * HD..(i + 1) * qlen * NQ * HD];
            diff += d.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        }
        println!("KD_MERGE qlen={qlen} sessions={} differing_bits={diff}", sess.len());
        assert_eq!(diff, 0, "nsess merge != per-session merge (qlen={qlen})");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd_kv_write_nsess_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    let kv_stride = NKV * HD;
    let m = 16usize;
    // (pos, n_blocks) per session; session 2 writes 3 rows past its last block
    // (pos + m - 1 crosses n_blocks*PAGE) -> those rows must be skipped.
    let sess: [(usize, usize); 3] = [(40, 2), (300, 6), (180, 3)];
    let n = sess.len();
    let mut r = Lcg(9);
    let k_src: Vec<f32> = (0..n * m * kv_stride).map(|_| r.next() * 3.0).collect();
    let v_src: Vec<f32> = (0..n * m * kv_stride).map(|_| r.next() * 3.0).collect();
    let fill = 0x7E57u16;
    let mk = |nb: usize| vec![fill; nb * PAGE * kv_stride];
    let bts: Vec<Vec<i32>> = sess.iter().enumerate().map(|(i, &(_, nb))| block_table(nb, 31 + i as u64)).collect();
    let ks = up(&gpu, &k_src);
    let vs = up(&gpu, &v_src);
    // Reference leg: per session, two paged_m calls (in-bounds rows only).
    let mut ref_k = Vec::new();
    let mut ref_v = Vec::new();
    for (i, &(pos, nb)) in sess.iter().enumerate() {
        let kp = up(&gpu, &mk(nb));
        let vp = up(&gpu, &mk(nb));
        let bt = up(&gpu, &bts[i]);
        let rows_ok = (nb * PAGE).saturating_sub(pos).min(m);
        unsafe {
            assert_eq!(ew::laiath_kv_write_pos_bf16_paged_m(kp.as_mut_ptr(), bt.as_ptr(), 0, nb as i32, PAGE as i32,
                pos as i32, kv_stride as i32, rows_ok as i32, ks.as_ptr().add(i * m * kv_stride)), 0);
            assert_eq!(ew::laiath_kv_write_pos_bf16_paged_m(vp.as_mut_ptr(), bt.as_ptr(), 0, nb as i32, PAGE as i32,
                pos as i32, kv_stride as i32, rows_ok as i32, vs.as_ptr().add(i * m * kv_stride)), 0);
        }
        gpu.sync();
        ref_k.push(down(&kp, nb * PAGE * kv_stride));
        ref_v.push(down(&vp, nb * PAGE * kv_stride));
    }
    // N-session leg.
    let kps: Vec<DeviceBuffer<u16>> = sess.iter().map(|&(_, nb)| up(&gpu, &mk(nb))).collect();
    let vps: Vec<DeviceBuffer<u16>> = sess.iter().map(|&(_, nb)| up(&gpu, &mk(nb))).collect();
    let btd: Vec<DeviceBuffer<i32>> = bts.iter().map(|b| up(&gpu, b)).collect();
    let ka = up(&gpu, &kps.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let va = up(&gpu, &vps.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let ba = up(&gpu, &btd.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let pa = up(&gpu, &sess.iter().map(|s| s.0 as u64).collect::<Vec<_>>());
    let na = up(&gpu, &sess.iter().map(|s| s.1 as u64).collect::<Vec<_>>());
    let rc = unsafe {
        ew::laiath_kv_write_pos_bf16_paged_m_nsess(ka.as_ptr(), va.as_ptr(), ba.as_ptr(), pa.as_ptr(), na.as_ptr(),
            n as i32, PAGE as i32, kv_stride as i32, m as i32, ks.as_ptr(), vs.as_ptr())
    };
    assert_eq!(rc, 0);
    gpu.sync();
    let mut diff = 0usize;
    for (i, &(_, nb)) in sess.iter().enumerate() {
        let k = down(&kps[i], nb * PAGE * kv_stride);
        let v = down(&vps[i], nb * PAGE * kv_stride);
        diff += k.iter().zip(&ref_k[i]).filter(|(a, b)| a != b).count();
        diff += v.iter().zip(&ref_v[i]).filter(|(a, b)| a != b).count();
    }
    println!("KD_KVW sessions={n} m={m} differing_u16={diff} (session 2 has 3 out-of-block rows skipped)");
    assert_eq!(diff, 0, "nsess KV write != per-session writes");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd_argmax_sessmask_vs_per_session() {
    let gpu = GpuDevice::init().expect("GPU init");
    let vocab = 248_320usize;
    let eos = 248_046i32;
    let (n, m) = (4usize, 16usize);
    let mut r = Lcg(3);
    let mut logits: Vec<f32> = (0..n * m * vocab).map(|_| r.next()).collect();
    // Make EOS the true max on every row so masking decides the answer.
    for row in 0..n * m {
        logits[row * vocab + eos as usize] = 10.0;
        logits[row * vocab + (row * 37 % 1000)] = 9.0;
    }
    let ld = up(&gpu, &logits);
    let masks = [true, false, true, false];
    let mut want = Vec::new();
    for i in 0..n {
        let o = gpu.alloc::<i32>(m).unwrap();
        unsafe {
            assert_eq!(ew::laiath_argmax_f32_m(ld.as_ptr().add(i * m * vocab), vocab as i32, eos, masks[i] as i32, o.as_mut_ptr(), m as i32), 0);
        }
        gpu.sync();
        want.extend(down(&o, m));
    }
    let bits: u64 = masks.iter().enumerate().fold(0, |a, (i, &f)| if f { a | 1 << i } else { a });
    let o = gpu.alloc::<i32>(n * m).unwrap();
    unsafe {
        assert_eq!(ew::laiath_argmax_f32_m_sessmask(ld.as_ptr(), vocab as i32, eos, bits, m as i32, o.as_mut_ptr(), (n * m) as i32), 0);
    }
    gpu.sync();
    let got = down(&o, n * m);
    let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    println!("KD_ARGMAX rows={} mask_bits={bits:#x} differing={diff}", n * m);
    assert_eq!(diff, 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd_f32_to_bf16_copy_nptr_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n_elems = 786_432 + 37; // GDN state + a ragged tail
    let arrays = 4usize;
    let mut r = Lcg(21);
    let srcs: Vec<DeviceBuffer<f32>> = (0..arrays).map(|_| up(&gpu, &(0..n_elems).map(|_| r.next() * 5.0).collect::<Vec<_>>())).collect();
    let dst_ref: Vec<DeviceBuffer<u16>> = (0..arrays).map(|_| gpu.alloc::<u16>(n_elems).unwrap()).collect();
    let dst_n: Vec<DeviceBuffer<u16>> = (0..arrays).map(|_| gpu.alloc::<u16>(n_elems).unwrap()).collect();
    for a in 0..arrays {
        unsafe { assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(srcs[a].as_ptr(), dst_ref[a].as_mut_ptr(), n_elems as i32), 0) };
    }
    let sp = up(&gpu, &srcs.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    let dp = up(&gpu, &dst_n.iter().map(|d| d.as_ptr() as u64).collect::<Vec<_>>());
    unsafe { assert_eq!(ew::laiath_esimd_f32_to_bf16_copy_nptr(sp.as_ptr(), dp.as_ptr(), arrays as i32, n_elems as i32), 0) };
    gpu.sync();
    let mut diff = 0usize;
    for a in 0..arrays {
        let x = down(&dst_ref[a], n_elems);
        let y = down(&dst_n[a], n_elems);
        diff += x.iter().zip(&y).filter(|(p, q)| p != q).count();
    }
    println!("KD_COPY arrays={arrays} n={n_elems} differing={diff}");
    assert_eq!(diff, 0);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
