// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Math-equivalence test for the f32-carrier GDN VERIFY kernel (#819 parity).
//!
//! `laiath_esimd_gated_delta_net_bf16_verify_f32state` runs M verify tokens in
//! ONE kernel launch, carrying the [128,128] recurrent state in f32 across the
//! chunk (no per-token bf16 truncation) and emitting an f32 per-token snapshot.
//!
//! The reference is the AR decode path: M sequential `_bf16_f32state` calls
//! (m=1 each), carrying the SAME f32 state across calls. This is exactly the
//! golden-sequential-AR relationship that MTP verify must reproduce. After
//! #819 the AR path is f32-carrier; the verify kernel must match it bit-for-bit:
//!   * dst[t] byte-identical to AR's token-t output,
//!   * final state byte-identical to AR's state after M tokens,
//!   * snapshot[t] byte-identical to AR's state after committing token t.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   cargo test -p laiath-kernels --features sycl --release \
//!       --test gpu_gdn_verify_f32state_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gated_delta_net;
use laiath_kernels::gpu::GpuDevice;

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding_bias = 0x7FFFu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[test]
fn test_gpu_gdn_verify_f32state_matches_ar() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const N_HEADS: usize = 32;
    const N_QK_HEADS: usize = 16;
    const S_K: usize = 128;
    const S_V: usize = 128;
    const M: usize = 5; // verify tokens (k+1 for k=4)
    let scale = 1.0 / (S_K as f32).sqrt();

    let qkv_per_token = N_HEADS * S_K;
    let v_per_token = N_HEADS * S_V;
    let state_sz = N_HEADS * S_K * S_V;

    // Inputs, seeded deterministically.
    let mut q = vec![0u16; M * qkv_per_token];
    let mut k = vec![0u16; M * qkv_per_token];
    let mut v = vec![0u16; M * v_per_token];
    let mut g = vec![0u16; M * N_HEADS];
    let mut beta = vec![0u16; M * N_HEADS];
    for t in 0..M {
        for i in 0..qkv_per_token {
            q[t * qkv_per_token + i] = f32_to_bf16(((i as f32) * 0.01 + t as f32 * 0.07).sin() * 0.1);
            k[t * qkv_per_token + i] = f32_to_bf16(((i as f32) * 0.013 + t as f32 * 0.05).cos() * 0.1);
        }
        for i in 0..v_per_token {
            v[t * v_per_token + i] = f32_to_bf16(((i as f32) * 0.007 + t as f32 * 0.03).sin());
        }
        for i in 0..N_HEADS {
            g[t * N_HEADS + i] = f32_to_bf16(-0.1 - t as f32 * 0.001);
            beta[t * N_HEADS + i] = f32_to_bf16(0.5 + t as f32 * 0.002);
        }
    }
    // f32 initial state (AR carries f32).
    let init_state_f32: Vec<f32> = (0..state_sz)
        .map(|i| ((i as f32) * 0.001).sin() * 0.01)
        .collect();

    // ---- Reference: M sequential _bf16_f32state calls (m=1), f32 carry. ----
    let mut ar_state = init_state_f32.clone();
    let mut ar_dst = vec![0u16; M * v_per_token];
    // AR state after committing each token t (the snapshot the verify kernel must match).
    let mut ar_state_per_tok = vec![0f32; M * state_sz];

    let d_state_ar = gpu.alloc::<f32>(state_sz).unwrap();
    d_state_ar.copy_from_host(&ar_state).unwrap();
    for t in 0..M {
        let d_q = gpu.alloc::<u16>(qkv_per_token).unwrap();
        let d_k = gpu.alloc::<u16>(qkv_per_token).unwrap();
        let d_v = gpu.alloc::<u16>(v_per_token).unwrap();
        let d_g = gpu.alloc::<u16>(N_HEADS).unwrap();
        let d_beta = gpu.alloc::<u16>(N_HEADS).unwrap();
        let d_dst = gpu.alloc::<u16>(v_per_token).unwrap();
        d_q.copy_from_host(&q[t * qkv_per_token..(t + 1) * qkv_per_token]).unwrap();
        d_k.copy_from_host(&k[t * qkv_per_token..(t + 1) * qkv_per_token]).unwrap();
        d_v.copy_from_host(&v[t * v_per_token..(t + 1) * v_per_token]).unwrap();
        d_g.copy_from_host(&g[t * N_HEADS..(t + 1) * N_HEADS]).unwrap();
        d_beta.copy_from_host(&beta[t * N_HEADS..(t + 1) * N_HEADS]).unwrap();

        let rc = unsafe {
            gated_delta_net::laiath_esimd_gated_delta_net_bf16_f32state(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
                d_state_ar.as_mut_ptr(), d_dst.as_mut_ptr(),
                1, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale,
            )
        };
        assert_eq!(rc, 0, "AR _bf16_f32state failed at t={t}");

        let mut tmp_dst = vec![0u16; v_per_token];
        d_dst.copy_to_host(&mut tmp_dst).unwrap();
        ar_dst[t * v_per_token..(t + 1) * v_per_token].copy_from_slice(&tmp_dst);
        // Snapshot the AR f32 state after committing token t.
        d_state_ar.copy_to_host(&mut ar_state).unwrap();
        ar_state_per_tok[t * state_sz..(t + 1) * state_sz].copy_from_slice(&ar_state);
    }

    // ---- Test: ONE _verify_f32state call over M tokens. ----
    let d_q = gpu.alloc::<u16>(M * qkv_per_token).unwrap();
    let d_k = gpu.alloc::<u16>(M * qkv_per_token).unwrap();
    let d_v = gpu.alloc::<u16>(M * v_per_token).unwrap();
    let d_g = gpu.alloc::<u16>(M * N_HEADS).unwrap();
    let d_beta = gpu.alloc::<u16>(M * N_HEADS).unwrap();
    let d_state = gpu.alloc::<f32>(state_sz).unwrap();
    let d_pertok = gpu.alloc::<f32>(M * state_sz).unwrap();
    let d_dst = gpu.alloc::<u16>(M * v_per_token).unwrap();
    d_q.copy_from_host(&q).unwrap();
    d_k.copy_from_host(&k).unwrap();
    d_v.copy_from_host(&v).unwrap();
    d_g.copy_from_host(&g).unwrap();
    d_beta.copy_from_host(&beta).unwrap();
    d_state.copy_from_host(&init_state_f32).unwrap();

    let rc = unsafe {
        gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
            d_state.as_mut_ptr(), d_pertok.as_mut_ptr(), d_dst.as_mut_ptr(),
            M as i32, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale,
        )
    };
    assert_eq!(rc, 0, "_verify_f32state kernel failed");

    let mut test_dst = vec![0u16; M * v_per_token];
    d_dst.copy_to_host(&mut test_dst).unwrap();
    let mut test_state = vec![0f32; state_sz];
    d_state.copy_to_host(&mut test_state).unwrap();
    let mut test_pertok = vec![0f32; M * state_sz];
    d_pertok.copy_to_host(&mut test_pertok).unwrap();

    // dst byte-identical.
    let dst_diffs = (0..ar_dst.len()).filter(|&i| ar_dst[i] != test_dst[i]).count();
    // final state byte-identical to AR after M tokens.
    let final_diffs = (0..state_sz).filter(|&i| ar_state[i].to_bits() != test_state[i].to_bits()).count();
    // each snapshot byte-identical to AR state after that token.
    let snap_diffs = (0..M * state_sz)
        .filter(|&i| ar_state_per_tok[i].to_bits() != test_pertok[i].to_bits())
        .count();

    println!("M={M}  dst_diffs={dst_diffs}/{}  final_state_diffs={final_diffs}/{state_sz}  snapshot_diffs={snap_diffs}/{}",
        ar_dst.len(), M * state_sz);

    assert_eq!(dst_diffs, 0, "verify_f32state dst diverges from sequential AR f32-state");
    assert_eq!(final_diffs, 0, "verify_f32state final state diverges from sequential AR f32-state");
    assert_eq!(snap_diffs, 0, "verify_f32state per-token snapshot diverges from sequential AR f32-state");
    println!("[gdn-verify-f32state] PASS — bit-identical to M sequential _bf16_f32state (AR) calls");
}

// ---------------------------------------------------------------------------
// WP-P5a: `_verify_f32state_io` (separate state_in/state_out, nullable
// state_per_tok). Oracle = the legacy in-place snapshot-on kernel (itself
// proven bit-identical to sequential AR above).
//   * io snapshot-on (state_in != state_out)  == legacy (state, snapshots, dst)
//   * io no-snapshot final state / dst         == legacy final state / dst
//   * state_in untouched when state_out != state_in
//   * replay n_tokens=c+1 in place, no-snapshot, from the pre-state:
//       state == legacy snapshot[c], dst rows 0..=c == legacy dst rows 0..=c
// Grid: production shape N_HEADS 32, 128x128, M in {2, 6, 16}.
// ---------------------------------------------------------------------------

struct GdnInputs {
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
    g: Vec<u16>,
    beta: Vec<u16>,
    init_state: Vec<f32>,
}

fn gdn_inputs(m: usize, n_heads: usize, s_k: usize, s_v: usize) -> GdnInputs {
    let qkv_per_token = n_heads * s_k;
    let v_per_token = n_heads * s_v;
    let mut q = vec![0u16; m * qkv_per_token];
    let mut k = vec![0u16; m * qkv_per_token];
    let mut v = vec![0u16; m * v_per_token];
    let mut g = vec![0u16; m * n_heads];
    let mut beta = vec![0u16; m * n_heads];
    for t in 0..m {
        for i in 0..qkv_per_token {
            q[t * qkv_per_token + i] = f32_to_bf16(((i as f32) * 0.01 + t as f32 * 0.07).sin() * 0.1);
            k[t * qkv_per_token + i] = f32_to_bf16(((i as f32) * 0.013 + t as f32 * 0.05).cos() * 0.1);
        }
        for i in 0..v_per_token {
            v[t * v_per_token + i] = f32_to_bf16(((i as f32) * 0.007 + t as f32 * 0.03).sin());
        }
        for i in 0..n_heads {
            g[t * n_heads + i] = f32_to_bf16(-0.1 - t as f32 * 0.001);
            beta[t * n_heads + i] = f32_to_bf16(0.5 + t as f32 * 0.002);
        }
    }
    let init_state = (0..n_heads * s_k * s_v)
        .map(|i| ((i as f32) * 0.001).sin() * 0.01)
        .collect();
    GdnInputs { q, k, v, g, beta, init_state }
}

fn f32_bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn test_gpu_gdn_verify_f32state_io_nosnap_and_replay() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const N_HEADS: usize = 32;
    const N_QK_HEADS: usize = 16;
    const S_K: usize = 128;
    const S_V: usize = 128;
    let scale = 1.0 / (S_K as f32).sqrt();
    let v_per_token = N_HEADS * S_V;
    let state_sz = N_HEADS * S_K * S_V;

    for &m in &[2usize, 6, 16] {
        let inp = gdn_inputs(m, N_HEADS, S_K, S_V);
        let d_q = gpu.alloc::<u16>(inp.q.len()).unwrap();
        let d_k = gpu.alloc::<u16>(inp.k.len()).unwrap();
        let d_v = gpu.alloc::<u16>(inp.v.len()).unwrap();
        let d_g = gpu.alloc::<u16>(inp.g.len()).unwrap();
        let d_beta = gpu.alloc::<u16>(inp.beta.len()).unwrap();
        d_q.copy_from_host(&inp.q).unwrap();
        d_k.copy_from_host(&inp.k).unwrap();
        d_v.copy_from_host(&inp.v).unwrap();
        d_g.copy_from_host(&inp.g).unwrap();
        d_beta.copy_from_host(&inp.beta).unwrap();

        // ---- Oracle: legacy in-place snapshot-on kernel. ----
        let d_state_a = gpu.alloc::<f32>(state_sz).unwrap();
        let d_pertok_a = gpu.alloc::<f32>(m * state_sz).unwrap();
        let d_dst_a = gpu.alloc::<u16>(m * v_per_token).unwrap();
        d_state_a.copy_from_host(&inp.init_state).unwrap();
        let rc = unsafe {
            gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
                d_state_a.as_mut_ptr(), d_pertok_a.as_mut_ptr(), d_dst_a.as_mut_ptr(),
                m as i32, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale,
            )
        };
        assert_eq!(rc, 0, "legacy verify_f32state failed M={m}");
        let mut a_state = vec![0f32; state_sz];
        let mut a_pertok = vec![0f32; m * state_sz];
        let mut a_dst = vec![0u16; m * v_per_token];
        d_state_a.copy_to_host(&mut a_state).unwrap();
        d_pertok_a.copy_to_host(&mut a_pertok).unwrap();
        d_dst_a.copy_to_host(&mut a_dst).unwrap();

        // ---- io, snapshot ON, state_in != state_out. ----
        let d_in = gpu.alloc::<f32>(state_sz).unwrap();
        let d_out = gpu.alloc::<f32>(state_sz).unwrap();
        let d_pertok_b = gpu.alloc::<f32>(m * state_sz).unwrap();
        let d_dst_b = gpu.alloc::<u16>(m * v_per_token).unwrap();
        d_in.copy_from_host(&inp.init_state).unwrap();
        let rc = unsafe {
            gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(), d_pertok_b.as_mut_ptr(), d_dst_b.as_mut_ptr(),
                m as i32, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale,
            )
        };
        assert_eq!(rc, 0, "io snap-on failed M={m}");
        let mut b_state = vec![0f32; state_sz];
        let mut b_pertok = vec![0f32; m * state_sz];
        let mut b_dst = vec![0u16; m * v_per_token];
        let mut b_in = vec![0f32; state_sz];
        d_out.copy_to_host(&mut b_state).unwrap();
        d_pertok_b.copy_to_host(&mut b_pertok).unwrap();
        d_dst_b.copy_to_host(&mut b_dst).unwrap();
        d_in.copy_to_host(&mut b_in).unwrap();
        let snapio_ok = f32_bits_eq(&b_state, &a_state)
            && f32_bits_eq(&b_pertok, &a_pertok)
            && b_dst == a_dst
            && f32_bits_eq(&b_in, &inp.init_state);

        // ---- io, snapshot OFF (null), state_in != state_out. ----
        let d_out_c = gpu.alloc::<f32>(state_sz).unwrap();
        let d_dst_c = gpu.alloc::<u16>(m * v_per_token).unwrap();
        let rc = unsafe {
            gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
                d_in.as_ptr(), d_out_c.as_mut_ptr(), std::ptr::null_mut(), d_dst_c.as_mut_ptr(),
                m as i32, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale,
            )
        };
        assert_eq!(rc, 0, "io no-snap failed M={m}");
        let mut c_state = vec![0f32; state_sz];
        let mut c_dst = vec![0u16; m * v_per_token];
        let mut c_in = vec![0f32; state_sz];
        d_out_c.copy_to_host(&mut c_state).unwrap();
        d_dst_c.copy_to_host(&mut c_dst).unwrap();
        d_in.copy_to_host(&mut c_in).unwrap();
        let nosnap_ok = f32_bits_eq(&c_state, &a_state)
            && c_dst == a_dst
            && f32_bits_eq(&c_in, &inp.init_state);

        // ---- Replay n_tokens=c+1, in place, no snapshot, scratch dst. ----
        let d_rs = gpu.alloc::<f32>(state_sz).unwrap();
        let d_rdst = gpu.alloc::<u16>(m * v_per_token).unwrap();
        let mut c_ok = 0usize;
        for c in 0..m {
            d_rs.copy_from_host(&inp.init_state).unwrap();
            let rc = unsafe {
                gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
                    d_rs.as_ptr(), d_rs.as_mut_ptr(), std::ptr::null_mut(), d_rdst.as_mut_ptr(),
                    (c + 1) as i32, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale,
                )
            };
            assert_eq!(rc, 0, "replay failed M={m} c={c}");
            let mut r_state = vec![0f32; state_sz];
            let mut r_dst = vec![0u16; m * v_per_token];
            d_rs.copy_to_host(&mut r_state).unwrap();
            d_rdst.copy_to_host(&mut r_dst).unwrap();
            let n_dst = (c + 1) * v_per_token;
            let st_ok = f32_bits_eq(&r_state, &a_pertok[c * state_sz..(c + 1) * state_sz]);
            let dst_ok = r_dst[..n_dst] == a_dst[..n_dst];
            if st_ok && dst_ok {
                c_ok += 1;
            } else {
                println!("  replay mismatch M={m} c={c} state_ok={st_ok} dst_ok={dst_ok}");
            }
        }

        println!("GDN_REPLAY M={m} c_ok={c_ok}/{m} nosnap_ok={} snapio_ok={}",
            nosnap_ok as u8, snapio_ok as u8);
        assert!(snapio_ok, "io snap-on != legacy at M={m}");
        assert!(nosnap_ok, "io no-snap final/dst != legacy at M={m}");
        assert_eq!(c_ok, m, "replay != snapshot[c] at M={m}");
    }
    println!("[gdn-verify-f32state-io] PASS — no-snap == snap, replay(c+1) == snapshot[c]");
}

/// Microbench at production shape, M=6. Rotates over L=30 distinct state /
/// snapshot buffers (one per GDN layer, like a real verify round) so the
/// 2 MiB/layer state does not stay LLC-resident between launches.
#[test]
fn bench_gpu_gdn_verify_f32state_io_us() {
    let gpu = GpuDevice::init().expect("GPU init");
    const N_HEADS: usize = 32;
    const N_QK_HEADS: usize = 16;
    const S_K: usize = 128;
    const S_V: usize = 128;
    const M: usize = 6;
    const L: usize = 30;
    const ITERS: usize = 20;
    let scale = 1.0 / (S_K as f32).sqrt();
    let v_per_token = N_HEADS * S_V;
    let state_sz = N_HEADS * S_K * S_V;

    let inp = gdn_inputs(M, N_HEADS, S_K, S_V);
    let d_q = gpu.alloc::<u16>(inp.q.len()).unwrap();
    let d_k = gpu.alloc::<u16>(inp.k.len()).unwrap();
    let d_v = gpu.alloc::<u16>(inp.v.len()).unwrap();
    let d_g = gpu.alloc::<u16>(inp.g.len()).unwrap();
    let d_beta = gpu.alloc::<u16>(inp.beta.len()).unwrap();
    d_q.copy_from_host(&inp.q).unwrap();
    d_k.copy_from_host(&inp.k).unwrap();
    d_v.copy_from_host(&inp.v).unwrap();
    d_g.copy_from_host(&inp.g).unwrap();
    d_beta.copy_from_host(&inp.beta).unwrap();
    let states: Vec<_> = (0..L).map(|_| {
        let d = gpu.alloc::<f32>(state_sz).unwrap();
        d.copy_from_host(&inp.init_state).unwrap();
        d
    }).collect();
    let pertoks: Vec<_> = (0..L).map(|_| gpu.alloc::<f32>(M * state_sz).unwrap()).collect();
    let d_dst = gpu.alloc::<u16>(M * v_per_token).unwrap();

    // mode 0 = legacy snap (in place), 1 = io no-snap (in place), 2 = replay c=2.
    let run = |mode: usize| -> f64 {
        let launch = |l: usize| unsafe {
            let rc = match mode {
                0 => gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
                    states[l].as_mut_ptr(), pertoks[l].as_mut_ptr(), d_dst.as_mut_ptr(),
                    M as i32, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale),
                _ => {
                    let n = if mode == 1 { M } else { 3 };
                    gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
                        d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
                        states[l].as_ptr(), states[l].as_mut_ptr(), std::ptr::null_mut(), d_dst.as_mut_ptr(),
                        n as i32, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale)
                }
            };
            assert_eq!(rc, 0);
        };
        for l in 0..L { launch(l); }
        gpu.sync();
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS { for l in 0..L { launch(l); } }
        gpu.sync();
        t0.elapsed().as_secs_f64() * 1e6 / (ITERS * L) as f64
    };
    // Order snap first, then repeat to expose drift.
    let snap = run(0);
    let nosnap = run(1);
    let replay = run(2);
    let snap2 = run(0);
    let nosnap2 = run(1);
    println!("GDN_VERIFY_US snap={snap:.1} nosnap={nosnap:.1} replay_c2={replay:.1}  (repeat: snap={snap2:.1} nosnap={nosnap2:.1}; per launch, M={M}, L={L} rotating layers)");
    println!("GDN_VERIFY_RATIO nosnap/snap={:.3}", nosnap.min(nosnap2) / snap.min(snap2));
}

/// N-session batched f32-carrier verify == per-session sequential AR f32-state.
///
/// `_batch_n_m_verify_f32state` runs N sessions × M tokens in ONE launch,
/// carrying each session's [128,128] recurrent state f32 (no bf16 truncation)
/// and emitting f32 per-token snapshots per session. Each session must be
/// byte-identical to M sequential `_bf16_f32state` (m=1) AR calls with that
/// session's own inputs + initial state — the same oracle as the single-session
/// test, replicated per session. This proves the N-session batch-verify carrier
/// (the 4th path) matches AR exactly.
#[test]
fn test_gpu_gdn_batch_n_m_verify_f32state_matches_ar() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    const N_HEADS: usize = 32;
    const N_QK_HEADS: usize = 16;
    const S_K: usize = 128;
    const S_V: usize = 128;
    const N: usize = 4; // concurrent sessions
    const M: usize = 5; // verify tokens per session (uniform)
    let scale = 1.0 / (S_K as f32).sqrt();

    let qkv_per_token = N_HEADS * S_K;
    let v_per_token = N_HEADS * S_V;
    let state_sz = N_HEADS * S_K * S_V;
    let m_total = N * M;

    // Per-session inputs, seeded deterministically with a per-session offset.
    let mut q = vec![0u16; m_total * qkv_per_token];
    let mut k = vec![0u16; m_total * qkv_per_token];
    let mut v = vec![0u16; m_total * v_per_token];
    let mut g = vec![0u16; m_total * N_HEADS];
    let mut beta = vec![0u16; m_total * N_HEADS];
    let mut init_state: Vec<Vec<f32>> = Vec::with_capacity(N);
    for b in 0..N {
        let so = b as f32 * 0.123;
        for t in 0..M {
            let row = b * M + t;
            for i in 0..qkv_per_token {
                q[row * qkv_per_token + i] =
                    f32_to_bf16(((i as f32) * 0.01 + t as f32 * 0.07 + so).sin() * 0.1);
                k[row * qkv_per_token + i] =
                    f32_to_bf16(((i as f32) * 0.013 + t as f32 * 0.05 + so).cos() * 0.1);
            }
            for i in 0..v_per_token {
                v[row * v_per_token + i] =
                    f32_to_bf16(((i as f32) * 0.007 + t as f32 * 0.03 + so).sin());
            }
            for i in 0..N_HEADS {
                g[row * N_HEADS + i] = f32_to_bf16(-0.1 - t as f32 * 0.001 - so * 0.01);
                beta[row * N_HEADS + i] = f32_to_bf16(0.5 + t as f32 * 0.002 + so * 0.01);
            }
        }
        init_state.push(
            (0..state_sz)
                .map(|i| ((i as f32) * 0.001 + so).sin() * 0.01)
                .collect(),
        );
    }

    // ---- Reference: per session, M sequential _bf16_f32state (m=1) calls. ----
    let mut ar_dst = vec![0u16; m_total * v_per_token];
    let mut ar_final_state: Vec<Vec<f32>> = Vec::with_capacity(N);
    let mut ar_pertok: Vec<Vec<f32>> = Vec::with_capacity(N); // [N] → [M*state_sz]
    for b in 0..N {
        let mut ar_state = init_state[b].clone();
        let mut pertok = vec![0f32; M * state_sz];
        let d_state_ar = gpu.alloc::<f32>(state_sz).unwrap();
        d_state_ar.copy_from_host(&ar_state).unwrap();
        for t in 0..M {
            let row = b * M + t;
            let d_q = gpu.alloc::<u16>(qkv_per_token).unwrap();
            let d_k = gpu.alloc::<u16>(qkv_per_token).unwrap();
            let d_v = gpu.alloc::<u16>(v_per_token).unwrap();
            let d_g = gpu.alloc::<u16>(N_HEADS).unwrap();
            let d_beta = gpu.alloc::<u16>(N_HEADS).unwrap();
            let d_dst = gpu.alloc::<u16>(v_per_token).unwrap();
            d_q.copy_from_host(&q[row * qkv_per_token..(row + 1) * qkv_per_token]).unwrap();
            d_k.copy_from_host(&k[row * qkv_per_token..(row + 1) * qkv_per_token]).unwrap();
            d_v.copy_from_host(&v[row * v_per_token..(row + 1) * v_per_token]).unwrap();
            d_g.copy_from_host(&g[row * N_HEADS..(row + 1) * N_HEADS]).unwrap();
            d_beta.copy_from_host(&beta[row * N_HEADS..(row + 1) * N_HEADS]).unwrap();
            let rc = unsafe {
                gated_delta_net::laiath_esimd_gated_delta_net_bf16_f32state(
                    d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
                    d_state_ar.as_mut_ptr(), d_dst.as_mut_ptr(),
                    1, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale,
                )
            };
            assert_eq!(rc, 0, "AR _bf16_f32state failed at b={b} t={t}");
            let mut tmp_dst = vec![0u16; v_per_token];
            d_dst.copy_to_host(&mut tmp_dst).unwrap();
            ar_dst[row * v_per_token..(row + 1) * v_per_token].copy_from_slice(&tmp_dst);
            d_state_ar.copy_to_host(&mut ar_state).unwrap();
            pertok[t * state_sz..(t + 1) * state_sz].copy_from_slice(&ar_state);
        }
        ar_final_state.push(ar_state);
        ar_pertok.push(pertok);
    }

    // ---- Test: ONE _batch_n_m_verify_f32state call over N sessions × M. ----
    let d_q = gpu.alloc::<u16>(m_total * qkv_per_token).unwrap();
    let d_k = gpu.alloc::<u16>(m_total * qkv_per_token).unwrap();
    let d_v = gpu.alloc::<u16>(m_total * v_per_token).unwrap();
    let d_g = gpu.alloc::<u16>(m_total * N_HEADS).unwrap();
    let d_beta = gpu.alloc::<u16>(m_total * N_HEADS).unwrap();
    let d_dst = gpu.alloc::<u16>(m_total * v_per_token).unwrap();
    d_q.copy_from_host(&q).unwrap();
    d_k.copy_from_host(&k).unwrap();
    d_v.copy_from_host(&v).unwrap();
    d_g.copy_from_host(&g).unwrap();
    d_beta.copy_from_host(&beta).unwrap();

    // Per-session f32 state + per-token snapshot buffers; arrays of device ptrs.
    let mut state_bufs = Vec::with_capacity(N);
    let mut pertok_bufs = Vec::with_capacity(N);
    let mut state_ptrs = vec![0u64; N];
    let mut pertok_ptrs = vec![0u64; N];
    for b in 0..N {
        let ds = gpu.alloc::<f32>(state_sz).unwrap();
        ds.copy_from_host(&init_state[b]).unwrap();
        let dp = gpu.alloc::<f32>(M * state_sz).unwrap();
        state_ptrs[b] = ds.as_mut_ptr() as u64;
        pertok_ptrs[b] = dp.as_mut_ptr() as u64;
        state_bufs.push(ds);
        pertok_bufs.push(dp);
    }
    let d_state_ptrs = gpu.alloc::<u64>(N).unwrap();
    let d_pertok_ptrs = gpu.alloc::<u64>(N).unwrap();
    d_state_ptrs.copy_from_host(&state_ptrs).unwrap();
    d_pertok_ptrs.copy_from_host(&pertok_ptrs).unwrap();

    let seq_q: Vec<i32> = vec![M as i32; N];
    let mut cumsum: Vec<i32> = Vec::with_capacity(N + 1);
    cumsum.push(0);
    for b in 0..N {
        cumsum.push(cumsum[b] + M as i32);
    }
    let d_seq_q = gpu.alloc::<i32>(N).unwrap();
    let d_cumsum = gpu.alloc::<i32>(N + 1).unwrap();
    d_seq_q.copy_from_host(&seq_q).unwrap();
    d_cumsum.copy_from_host(&cumsum).unwrap();

    let rc = unsafe {
        gated_delta_net::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(
            d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_g.as_ptr(), d_beta.as_ptr(),
            d_state_ptrs.as_ptr() as *const *mut f32,
            d_pertok_ptrs.as_ptr() as *const *mut f32,
            d_dst.as_mut_ptr(),
            d_seq_q.as_ptr(), d_cumsum.as_ptr(),
            N as i32, N_HEADS as i32, N_QK_HEADS as i32, S_K as i32, S_V as i32, scale,
        )
    };
    assert_eq!(rc, 0, "_batch_n_m_verify_f32state kernel failed");

    let mut test_dst = vec![0u16; m_total * v_per_token];
    d_dst.copy_to_host(&mut test_dst).unwrap();
    let dst_diffs = (0..ar_dst.len()).filter(|&i| ar_dst[i] != test_dst[i]).count();

    let mut total_final_diffs = 0usize;
    let mut total_snap_diffs = 0usize;
    for b in 0..N {
        let mut test_state = vec![0f32; state_sz];
        state_bufs[b].copy_to_host(&mut test_state).unwrap();
        let mut test_pertok = vec![0f32; M * state_sz];
        pertok_bufs[b].copy_to_host(&mut test_pertok).unwrap();
        total_final_diffs += (0..state_sz)
            .filter(|&i| ar_final_state[b][i].to_bits() != test_state[i].to_bits())
            .count();
        total_snap_diffs += (0..M * state_sz)
            .filter(|&i| ar_pertok[b][i].to_bits() != test_pertok[i].to_bits())
            .count();
    }

    println!("N={N} M={M}  dst_diffs={dst_diffs}/{}  final_state_diffs={total_final_diffs}  snapshot_diffs={total_snap_diffs}",
        ar_dst.len());

    assert_eq!(dst_diffs, 0, "batch_n_m_verify_f32state dst diverges from per-session sequential AR");
    assert_eq!(total_final_diffs, 0, "batch_n_m_verify_f32state final state diverges from per-session AR");
    assert_eq!(total_snap_diffs, 0, "batch_n_m_verify_f32state per-token snapshot diverges from per-session AR");
    println!("[gdn-batch-n-m-verify-f32state] PASS — each session bit-identical to M sequential AR f32-state calls");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
