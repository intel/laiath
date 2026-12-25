// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FIX7 2a-c1a: bitwise family test for the GDN f32-carrier batch-N kernels
//! and the conv1d mega-fuse batch-N kernels against their solo references.
//!
//! Prints one `FAMILY_BITS op=<op> n=<k> m=<k> rows_differ=<k> state_differ=<k>`
//! line per (op, n, m) and asserts every count is 0 (the user rule: the GDN
//! recurrent state is f32 and a co-batched session equals its solo chain).
//!
//! * gdn_ar_f32: `_batch_n_m_verify_f32state` at seq_q = 1 with a NULL
//!   `state_per_tok_ptrs` (AR sentinel), N sessions x 8 steps, vs N solo
//!   `_bf16_f32state` (n_tokens = 1) chains. rows = dst rows (session, step,
//!   head) that differ; state = f32 state words that differ after every step.
//! * gdn_verify_f32: `_batch_n_m_verify_f32state` with seq_q = m (1 or 16, and
//!   a ragged m mix), snapshots on, vs the solo chain; state counts the
//!   per-token snapshots and the final state.
//! * conv_ar: `conv1d_silu_split_gate_sigmoid_bf16_batch_n` x 8 steps vs N
//!   solo `conv1d_silu_split_gate_sigmoid_bf16` chains.
//! * conv_verify: `_batch_n_m_verify` with seq_q = m vs the solo chain.
//!
//! Shape: Qwen3.8-27B GDN (48 v heads, 16 qk heads, s_k = s_v = 128).
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test gpu_gdn_f32_family_bits_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gated_delta_net as gdn;
use laiath_kernels::gpu::{GpuDevice, DeviceBuffer};

const NV: usize = 48;
const NQK: usize = 16;
const SK: usize = 128;
const HSZ: usize = SK * SK;
const STATE: usize = NV * HSZ;
const TOK: usize = NV * SK;
const QKV: usize = 2 * NQK * SK + NV * SK;

fn bf(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}

/// Deterministic pseudo-random in [-1, 1).
fn rnd(seed: u64, i: u64) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 31;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 29;
    ((x >> 40) as f32) / ((1u64 << 23) as f32) - 1.0
}

fn up<T: Copy + Default>(gpu: &GpuDevice, h: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len().max(1)).unwrap();
    if !h.is_empty() {
        d.copy_from_host(h).unwrap();
    }
    d
}

fn down<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    d.copy_to_host(&mut h).unwrap();
    h
}

fn ptrs<T: Copy>(bufs: &[DeviceBuffer<T>]) -> Vec<u64> {
    bufs.iter().map(|b| b.as_ptr() as u64).collect()
}

/// Per-token GDN inputs for (session s, token t): q, k, v [NV*SK], g, beta [NV].
struct GdnTok {
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
    g: Vec<u16>,
    beta: Vec<u16>,
}

fn gdn_tok(s: usize, t: usize) -> GdnTok {
    let seed = (s as u64) * 1000 + t as u64 + 1;
    GdnTok {
        q: (0..TOK).map(|i| bf(rnd(seed, i as u64) * 0.5)).collect(),
        k: (0..TOK).map(|i| bf(rnd(seed + 77, i as u64) * 0.5)).collect(),
        v: (0..TOK).map(|i| bf(rnd(seed + 99, i as u64))).collect(),
        g: (0..NV).map(|i| bf(-0.05 - 0.3 * (rnd(seed + 5, i as u64) + 1.0))).collect(),
        beta: (0..NV).map(|i| bf(0.5 + 0.45 * rnd(seed + 6, i as u64))).collect(),
    }
}

fn init_state(s: usize) -> Vec<f32> {
    (0..STATE).map(|i| rnd(5000 + s as u64, i as u64) * 0.05).collect()
}

/// Solo chain: one `_bf16_f32state` call per token. Returns (dst per token,
/// state after each token).
fn gdn_solo_chain(gpu: &GpuDevice, s: usize, m: usize, t0: usize) -> (Vec<Vec<u16>>, Vec<Vec<f32>>) {
    let d_state = up(gpu, &init_state(s));
    let scale = 1.0 / (SK as f32).sqrt();
    let mut dsts = Vec::new();
    let mut states = Vec::new();
    for t in 0..m {
        let x = gdn_tok(s, t0 + t);
        let (dq, dk, dv, dg, db) = (up(gpu, &x.q), up(gpu, &x.k), up(gpu, &x.v), up(gpu, &x.g), up(gpu, &x.beta));
        let dd = gpu.alloc::<u16>(TOK).unwrap();
        let rc = unsafe {
            gdn::laiath_esimd_gated_delta_net_bf16_f32state(
                dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(),
                d_state.as_mut_ptr(), dd.as_mut_ptr(),
                1, NV as i32, NQK as i32, SK as i32, SK as i32, scale)
        };
        assert_eq!(rc, 0, "solo _bf16_f32state rc");
        dsts.push(down(&dd, TOK));
        states.push(down(&d_state, STATE));
    }
    (dsts, states)
}

fn row_diff(a: &[u16], b: &[u16]) -> usize {
    a.chunks(SK).zip(b.chunks(SK)).filter(|(x, y)| x != y).count()
}

fn state_diff(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// One batched `_batch_n_m_verify_f32state` call over sessions with `seq` tokens
/// each, starting at token index `t0` of every session's stream. `snap` false =
/// null state_per_tok_ptrs (AR sentinel). Returns (dst [M_total*TOK],
/// snapshots per session, final states).
fn gdn_batched(
    gpu: &GpuDevice,
    d_states: &[DeviceBuffer<f32>],
    seq: &[usize],
    t0: usize,
    snap: bool,
) -> (Vec<u16>, Vec<Vec<f32>>) {
    let n = seq.len();
    let total: usize = seq.iter().sum();
    let (mut q, mut k, mut v, mut g, mut beta) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (s, &m) in seq.iter().enumerate() {
        for t in 0..m {
            let x = gdn_tok(s, t0 + t);
            q.extend_from_slice(&x.q);
            k.extend_from_slice(&x.k);
            v.extend_from_slice(&x.v);
            g.extend_from_slice(&x.g);
            beta.extend_from_slice(&x.beta);
        }
    }
    let mut cum = vec![0i32];
    for &m in seq {
        cum.push(cum.last().unwrap() + m as i32);
    }
    let seq_i: Vec<i32> = seq.iter().map(|&m| m as i32).collect();
    let (dq, dk, dv, dg, db) = (up(gpu, &q), up(gpu, &k), up(gpu, &v), up(gpu, &g), up(gpu, &beta));
    let dd = gpu.alloc::<u16>(total * TOK).unwrap();
    let d_sp = up(gpu, &ptrs(d_states));
    let snaps: Vec<DeviceBuffer<f32>> = if snap {
        seq.iter().map(|&m| gpu.alloc::<f32>(m * STATE).unwrap()).collect()
    } else {
        Vec::new()
    };
    let d_pp = up(gpu, &ptrs(&snaps));
    let (d_seq, d_cum) = (up(gpu, &seq_i), up(gpu, &cum));
    let pp: *const *mut f32 = if snap { d_pp.as_ptr() as *const *mut f32 } else { std::ptr::null() };
    let rc = unsafe {
        gdn::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(
            dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(),
            d_sp.as_ptr() as *const *mut f32, pp, dd.as_mut_ptr(),
            d_seq.as_ptr(), d_cum.as_ptr(), n as i32,
            NV as i32, NQK as i32, SK as i32, SK as i32, 1.0 / (SK as f32).sqrt())
    };
    assert_eq!(rc, 0, "batched _f32state rc");
    let snaps_h = snaps.iter().zip(seq).map(|(b, &m)| down(b, m * STATE)).collect();
    (down(&dd, total * TOK), snaps_h)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_family_bits() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut bad = 0usize;
    const STEPS: usize = 8;

    // gdn_ar_f32: N x 8 AR steps, one batched launch per step, null snapshot sentinel.
    for n in [2usize, 3, 4, 5] {
        let refs: Vec<_> = (0..n).map(|s| gdn_solo_chain(&gpu, s, STEPS, 0)).collect();
        let d_states: Vec<DeviceBuffer<f32>> = (0..n).map(|s| up(&gpu, &init_state(s))).collect();
        let (mut rows, mut st) = (0usize, 0usize);
        for step in 0..STEPS {
            let (dst, _) = gdn_batched(&gpu, &d_states, &vec![1; n], step, false);
            for s in 0..n {
                rows += row_diff(&dst[s * TOK..(s + 1) * TOK], &refs[s].0[step]);
                st += state_diff(&down(&d_states[s], STATE), &refs[s].1[step]);
            }
        }
        println!("FAMILY_BITS op=gdn_ar_f32 n={n} m=1 rows_differ={rows} state_differ={st}");
        bad += rows + st;
    }

    // gdn_verify_f32: seq_q m in {1, 16} and a ragged mix, snapshots on.
    for n in [2usize, 3, 4, 5] {
        let shapes: Vec<(String, Vec<usize>)> = vec![
            ("1".into(), vec![1; n]),
            ("16".into(), vec![16; n]),
            ("ragged".into(), (0..n).map(|s| [16, 1, 9, 3, 16][s]).collect()),
        ];
        for (label, seq) in shapes {
            let d_states: Vec<DeviceBuffer<f32>> = (0..n).map(|s| up(&gpu, &init_state(s))).collect();
            let (dst, snaps) = gdn_batched(&gpu, &d_states, &seq, 0, true);
            let (mut rows, mut st) = (0usize, 0usize);
            let mut off = 0usize;
            for (s, &m) in seq.iter().enumerate() {
                let (rd, rs) = gdn_solo_chain(&gpu, s, m, 0);
                for t in 0..m {
                    rows += row_diff(&dst[(off + t) * TOK..(off + t + 1) * TOK], &rd[t]);
                    st += state_diff(&snaps[s][t * STATE..(t + 1) * STATE], &rs[t]);
                }
                st += state_diff(&down(&d_states[s], STATE), &rs[m - 1]);
                off += m;
            }
            println!("FAMILY_BITS op=gdn_verify_f32 n={n} m={label} rows_differ={rows} state_differ={st}");
            bad += rows + st;
        }
    }
    assert_eq!(bad, 0, "gdn family not bit-equal to the solo f32 chain");
}

/// Per-token conv inputs for (session s, token t): qkv [QKV], alpha, beta_in [NV].
fn conv_tok(s: usize, t: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let seed = 90_000 + (s as u64) * 1000 + t as u64;
    (
        (0..QKV).map(|i| bf(rnd(seed, i as u64) * 2.0)).collect(),
        (0..NV).map(|i| bf(rnd(seed + 1, i as u64) * 3.0)).collect(),
        (0..NV).map(|i| bf(rnd(seed + 2, i as u64) * 3.0)).collect(),
    )
}

fn conv_init(s: usize) -> Vec<u16> {
    (0..QKV * 3).map(|i| bf(rnd(70_000 + s as u64, i as u64))).collect()
}

/// Outputs of one token: q_exp, k_exp, v [TOK each], gate, beta_out [NV each].
type ConvOut = [Vec<u16>; 5];

struct ConvShared {
    w: DeviceBuffer<f32>,
    a: DeviceBuffer<f32>,
    dt: DeviceBuffer<f32>,
}

fn conv_shared(gpu: &GpuDevice) -> ConvShared {
    let w: Vec<f32> = (0..QKV * 4).map(|i| rnd(31, i as u64) * 0.5).collect();
    let a: Vec<f32> = (0..NV).map(|i| -(rnd(32, i as u64) + 1.5)).collect();
    let dt: Vec<f32> = (0..NV).map(|i| rnd(33, i as u64)).collect();
    ConvShared { w: up(gpu, &w), a: up(gpu, &a), dt: up(gpu, &dt) }
}

/// Solo chain of `conv1d_silu_split_gate_sigmoid_bf16`. Returns (outputs per
/// token, conv state after each token).
fn conv_solo_chain(gpu: &GpuDevice, sh: &ConvShared, s: usize, m: usize, t0: usize) -> (Vec<ConvOut>, Vec<Vec<u16>>) {
    let mut st = up(gpu, &conv_init(s));
    let mut outs = Vec::new();
    let mut states = Vec::new();
    for t in 0..m {
        let (x, al, bi) = conv_tok(s, t0 + t);
        let (dx, dal, dbi) = (up(gpu, &x), up(gpu, &al), up(gpu, &bi));
        let ns = gpu.alloc::<u16>(QKV * 3).unwrap();
        let (qe, ke, ve) = (gpu.alloc::<u16>(TOK).unwrap(), gpu.alloc::<u16>(TOK).unwrap(), gpu.alloc::<u16>(TOK).unwrap());
        let (go, bo) = (gpu.alloc::<u16>(NV).unwrap(), gpu.alloc::<u16>(NV).unwrap());
        let rc = unsafe {
            ew::laiath_conv1d_silu_split_gate_sigmoid_bf16(
                st.as_ptr(), dx.as_ptr(), sh.w.as_ptr(), ns.as_mut_ptr(),
                qe.as_mut_ptr(), ke.as_mut_ptr(), ve.as_mut_ptr(),
                dal.as_ptr(), sh.a.as_ptr(), sh.dt.as_ptr(), go.as_mut_ptr(),
                dbi.as_ptr(), bo.as_mut_ptr(), NQK as i32, NV as i32, SK as i32)
        };
        assert_eq!(rc, 0, "solo conv rc");
        outs.push([down(&qe, TOK), down(&ke, TOK), down(&ve, TOK), down(&go, NV), down(&bo, NV)]);
        states.push(down(&ns, QKV * 3));
        st = ns;
    }
    (outs, states)
}

fn out_diff(got: &[&[u16]; 5], want: &ConvOut) -> usize {
    (0..5)
        .map(|i| {
            let w = if i < 3 { SK } else { NV };
            got[i].chunks(w).zip(want[i].chunks(w)).filter(|(a, b)| a != b).count()
        })
        .sum()
}

fn u16_diff(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn conv_family_bits() {
    let gpu = GpuDevice::init().expect("GPU init");
    let sh = conv_shared(&gpu);
    let mut bad = 0usize;
    const STEPS: usize = 8;

    // conv_ar: `_batch_n` per step, ping-pong per-session state buffers.
    for n in [2usize, 3, 4, 5] {
        let refs: Vec<_> = (0..n).map(|s| conv_solo_chain(&gpu, &sh, s, STEPS, 0)).collect();
        let mut cur: Vec<DeviceBuffer<u16>> = (0..n).map(|s| up(&gpu, &conv_init(s))).collect();
        let (mut rows, mut st) = (0usize, 0usize);
        for step in 0..STEPS {
            let (mut x, mut al, mut bi) = (Vec::new(), Vec::new(), Vec::new());
            for s in 0..n {
                let (a, b, c) = conv_tok(s, step);
                x.extend_from_slice(&a);
                al.extend_from_slice(&b);
                bi.extend_from_slice(&c);
            }
            let (dx, dal, dbi) = (up(&gpu, &x), up(&gpu, &al), up(&gpu, &bi));
            let nxt: Vec<DeviceBuffer<u16>> = (0..n).map(|_| gpu.alloc::<u16>(QKV * 3).unwrap()).collect();
            let (d_cur, d_nxt) = (up(&gpu, &ptrs(&cur)), up(&gpu, &ptrs(&nxt)));
            let (qe, ke, ve) = (gpu.alloc::<u16>(n * TOK).unwrap(), gpu.alloc::<u16>(n * TOK).unwrap(), gpu.alloc::<u16>(n * TOK).unwrap());
            let (go, bo) = (gpu.alloc::<u16>(n * NV).unwrap(), gpu.alloc::<u16>(n * NV).unwrap());
            let rc = unsafe {
                ew::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n(
                    d_cur.as_ptr() as *const *const u16, dx.as_ptr(), sh.w.as_ptr(),
                    d_nxt.as_ptr() as *const *mut u16,
                    qe.as_mut_ptr(), ke.as_mut_ptr(), ve.as_mut_ptr(),
                    dal.as_ptr(), sh.a.as_ptr(), sh.dt.as_ptr(), go.as_mut_ptr(),
                    dbi.as_ptr(), bo.as_mut_ptr(), NQK as i32, NV as i32, SK as i32, n as i32)
            };
            assert_eq!(rc, 0, "conv batch_n rc");
            let (hq, hk, hv, hg, hb) = (down(&qe, n * TOK), down(&ke, n * TOK), down(&ve, n * TOK), down(&go, n * NV), down(&bo, n * NV));
            for s in 0..n {
                let (a, b) = (s * TOK, (s + 1) * TOK);
                let got: [&[u16]; 5] = [&hq[a..b], &hk[a..b], &hv[a..b], &hg[s * NV..(s + 1) * NV], &hb[s * NV..(s + 1) * NV]];
                rows += out_diff(&got, &refs[s].0[step]);
                st += u16_diff(&down(&nxt[s], QKV * 3), &refs[s].1[step]);
            }
            cur = nxt;
        }
        println!("FAMILY_BITS op=conv_ar n={n} m=1 rows_differ={rows} state_differ={st}");
        bad += rows + st;
    }

    // conv_verify: `_batch_n_m_verify` with seq_q m, snapshots on.
    for n in [2usize, 3, 4, 5] {
        let shapes: Vec<(String, Vec<usize>)> = vec![
            ("1".into(), vec![1; n]),
            ("16".into(), vec![16; n]),
            ("ragged".into(), (0..n).map(|s| [16, 1, 9, 3, 16][s]).collect()),
        ];
        for (label, seq) in shapes {
            let total: usize = seq.iter().sum();
            let (mut x, mut al, mut bi) = (Vec::new(), Vec::new(), Vec::new());
            for (s, &m) in seq.iter().enumerate() {
                for t in 0..m {
                    let (a, b, c) = conv_tok(s, t);
                    x.extend_from_slice(&a);
                    al.extend_from_slice(&b);
                    bi.extend_from_slice(&c);
                }
            }
            let mut cum = vec![0i32];
            for &m in &seq {
                cum.push(cum.last().unwrap() + m as i32);
            }
            let seq_i: Vec<i32> = seq.iter().map(|&m| m as i32).collect();
            let (dx, dal, dbi) = (up(&gpu, &x), up(&gpu, &al), up(&gpu, &bi));
            let cur: Vec<DeviceBuffer<u16>> = (0..n).map(|s| up(&gpu, &conv_init(s))).collect();
            let nxt: Vec<DeviceBuffer<u16>> = (0..n).map(|_| gpu.alloc::<u16>(QKV * 3).unwrap()).collect();
            let snp: Vec<DeviceBuffer<u16>> = seq.iter().map(|&m| gpu.alloc::<u16>(m * QKV * 3).unwrap()).collect();
            let (d_cur, d_nxt, d_snp) = (up(&gpu, &ptrs(&cur)), up(&gpu, &ptrs(&nxt)), up(&gpu, &ptrs(&snp)));
            let (d_seq, d_cum) = (up(&gpu, &seq_i), up(&gpu, &cum));
            let (qe, ke, ve) = (gpu.alloc::<u16>(total * TOK).unwrap(), gpu.alloc::<u16>(total * TOK).unwrap(), gpu.alloc::<u16>(total * TOK).unwrap());
            let (go, bo) = (gpu.alloc::<u16>(total * NV).unwrap(), gpu.alloc::<u16>(total * NV).unwrap());
            let rc = unsafe {
                ew::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify(
                    d_cur.as_ptr() as *const *const u16, dx.as_ptr(), sh.w.as_ptr(),
                    d_nxt.as_ptr() as *const *mut u16, d_snp.as_ptr() as *const *mut u16,
                    qe.as_mut_ptr(), ke.as_mut_ptr(), ve.as_mut_ptr(),
                    dal.as_ptr(), sh.a.as_ptr(), sh.dt.as_ptr(), go.as_mut_ptr(),
                    dbi.as_ptr(), bo.as_mut_ptr(), d_seq.as_ptr(), d_cum.as_ptr(),
                    NQK as i32, NV as i32, SK as i32, n as i32)
            };
            assert_eq!(rc, 0, "conv batch_n_m_verify rc");
            let (hq, hk, hv, hg, hb) = (down(&qe, total * TOK), down(&ke, total * TOK), down(&ve, total * TOK), down(&go, total * NV), down(&bo, total * NV));
            let (mut rows, mut st) = (0usize, 0usize);
            let mut off = 0usize;
            for (s, &m) in seq.iter().enumerate() {
                let (ro, rs) = conv_solo_chain(&gpu, &sh, s, m, 0);
                let hs = down(&snp[s], m * QKV * 3);
                for t in 0..m {
                    let r = off + t;
                    let (a, b) = (r * TOK, (r + 1) * TOK);
                    let got: [&[u16]; 5] = [&hq[a..b], &hk[a..b], &hv[a..b], &hg[r * NV..(r + 1) * NV], &hb[r * NV..(r + 1) * NV]];
                    rows += out_diff(&got, &ro[t]);
                    st += u16_diff(&hs[t * QKV * 3..(t + 1) * QKV * 3], &rs[t]);
                }
                st += u16_diff(&down(&nxt[s], QKV * 3), &rs[m - 1]);
                off += m;
            }
            println!("FAMILY_BITS op=conv_verify n={n} m={label} rows_differ={rows} state_differ={st}");
            bad += rows + st;
        }
    }
    assert_eq!(bad, 0, "conv family not bit-equal to the solo chain");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
