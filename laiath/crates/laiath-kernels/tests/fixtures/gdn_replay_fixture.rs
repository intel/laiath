// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// t309 shared fixture: deferred-replay GDN entry
// (`laiath_esimd_gated_delta_net_verify_f32_batch_n_replay`,
// .laiath/tasks/12-12-bonsai27b-batch-decode/kernel-design/gdn-deferred-replay.md 5 / 6).
//
// Included (`include!`) inside a `mod` of gpu_gdn_replay_bits_test.rs,
// pytorch_reference_test.rs and gpu_r2r_determinism_test.rs.
//
// Oracle = the plain batched entry (`_verify_f32_batch_n`, MODE NORMAL) with per-token
// snapshots. Every check is BITWISE: the replay entry runs the same `gdn_tok_step` on exact
// f32 copies of the raw inputs, so replayed state, dst and capture must equal the oracle bits.

use laiath_kernels::gated_delta_net as gdn;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

pub const NV: usize = 48;
pub const NQK: usize = 16;
pub const D: usize = 128;
pub const TOK: usize = NV * D;
pub const ST: usize = TOK * D;
/// Floats per packed replay row (`[q|k|v|g|beta]`, padded to 16 floats).
pub const ROW: usize = gdn::gdn_replay_row_floats(NV);
/// Meaningful (non-padding) floats per packed row.
pub const ROW_DATA: usize = 3 * TOK + 2 * NV;

pub fn scale() -> f32 {
    1.0f32 / (D as f32).sqrt()
}

pub struct Rng(pub u64);
impl Rng {
    pub fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f32) as usize).min(n.saturating_sub(1))
    }
}

/// Raw inputs of one verify round (session-major rows, as the batched entry expects).
pub struct RoundIn {
    pub seq: Vec<usize>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub g: Vec<f32>,
    pub beta: Vec<f32>,
}

pub fn cumsum(seq: &[usize]) -> Vec<i32> {
    let mut c = vec![0i32; seq.len() + 1];
    for (i, &m) in seq.iter().enumerate() {
        c[i + 1] = c[i] + m as i32;
    }
    c
}

pub fn round_inputs(seq: &[usize], seed: u64) -> RoundIn {
    let rows: usize = seq.iter().sum();
    let mut r = Rng(0x5233_0900 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    RoundIn {
        seq: seq.to_vec(),
        q: (0..rows * TOK).map(|_| 2.0 * r.unit() - 1.0).collect(),
        k: (0..rows * TOK).map(|_| 2.0 * r.unit() - 1.0).collect(),
        v: (0..rows * TOK).map(|_| 4.0 * r.unit() - 2.0).collect(),
        g: (0..rows * NV).map(|_| -2.0 * r.unit()).collect(),
        beta: (0..rows * NV).map(|_| 0.05 + 0.9 * r.unit()).collect(),
    }
}

pub fn states0(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut r = Rng(0x5354_3000 ^ seed);
    (0..n).map(|_| (0..ST).map(|_| 0.2 * r.unit() - 0.1).collect()).collect()
}

/// Host packing of global row `t` of `inp` (the layout the kernel capture writes).
pub fn pack_row(inp: &RoundIn, t: usize) -> Vec<f32> {
    let mut row = Vec::with_capacity(ROW_DATA);
    row.extend_from_slice(&inp.q[t * TOK..(t + 1) * TOK]);
    row.extend_from_slice(&inp.k[t * TOK..(t + 1) * TOK]);
    row.extend_from_slice(&inp.v[t * TOK..(t + 1) * TOK]);
    row.extend_from_slice(&inp.g[t * NV..(t + 1) * NV]);
    row.extend_from_slice(&inp.beta[t * NV..(t + 1) * NV]);
    row
}

pub fn upload<T: Copy>(gpu: &GpuDevice, h: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len().max(1)).expect("alloc");
    if !h.is_empty() {
        d.copy_from_host(h).expect("h2d");
    }
    d
}

pub fn ptr_array(gpu: &GpuDevice, p: &[u64]) -> DeviceBuffer<u64> {
    upload(gpu, p)
}

pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub fn read<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); d.len()];
    d.copy_to_host(&mut h).expect("d2h");
    h.truncate(n);
    h
}

fn first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// Device copy of one round.
pub struct DevRound {
    pub seq: Vec<usize>,
    pub total: usize,
    pub d_q: DeviceBuffer<f32>,
    pub d_k: DeviceBuffer<f32>,
    pub d_v: DeviceBuffer<f32>,
    pub d_g: DeviceBuffer<f32>,
    pub d_b: DeviceBuffer<f32>,
    pub d_seq: DeviceBuffer<i32>,
    pub d_cum: DeviceBuffer<i32>,
}

pub fn upload_round(gpu: &GpuDevice, inp: &RoundIn) -> DevRound {
    let seq_i: Vec<i32> = inp.seq.iter().map(|&m| m as i32).collect();
    DevRound {
        seq: inp.seq.clone(),
        total: inp.seq.iter().sum(),
        d_q: upload(gpu, &inp.q),
        d_k: upload(gpu, &inp.k),
        d_v: upload(gpu, &inp.v),
        d_g: upload(gpu, &inp.g),
        d_b: upload(gpu, &inp.beta),
        d_seq: upload(gpu, &seq_i),
        d_cum: upload(gpu, &cumsum(&inp.seq)),
    }
}

/// Oracle output of one round: dst bits and per-session per-token state snapshot bits.
pub struct Oracle {
    pub dst: Vec<u32>,
    pub snaps: Vec<Vec<Vec<u32>>>,
}

/// Plain batched entry (MODE NORMAL) from `starts`, with snapshots for every session.
pub fn oracle(gpu: &GpuDevice, r: &DevRound, starts: &[Vec<f32>]) -> Oracle {
    let n = r.seq.len();
    let cap = (*r.seq.iter().max().unwrap_or(&1)).max(1);
    let mut hs = vec![0f32; n * ST];
    for b in 0..n {
        hs[b * ST..(b + 1) * ST].copy_from_slice(&starts[b]);
    }
    let d_state = upload(gpu, &hs);
    let d_pool = upload(gpu, &vec![f32::NAN; n * cap * ST]);
    let d_dst = upload(gpu, &vec![f32::NAN; r.total.max(1) * TOK]);
    let sp: Vec<u64> = (0..n).map(|b| unsafe { d_state.as_mut_ptr().add(b * ST) } as u64).collect();
    let pp: Vec<u64> = (0..n).map(|b| unsafe { d_pool.as_mut_ptr().add(b * cap * ST) } as u64).collect();
    let d_sp = ptr_array(gpu, &sp);
    let d_pp = ptr_array(gpu, &pp);
    let rc = unsafe {
        gdn::laiath_esimd_gated_delta_net_verify_f32_batch_n(
            r.d_q.as_ptr(), r.d_k.as_ptr(), r.d_v.as_ptr(), r.d_g.as_ptr(), r.d_b.as_ptr(),
            d_sp.as_ptr() as *const *mut f32, d_pp.as_ptr() as *const *mut f32, d_dst.as_mut_ptr(),
            r.d_seq.as_ptr(), r.d_cum.as_ptr(),
            n as i32, NV as i32, NQK as i32, D as i32, D as i32, scale())
    };
    assert_eq!(rc, 0, "oracle batch_n rc={rc}");
    gpu.sync();
    let pool = read(&d_pool, n * cap * ST);
    let snaps = (0..n)
        .map(|b| (0..r.seq[b]).map(|j| bits(&pool[(b * cap + j) * ST..(b * cap + j + 1) * ST])).collect())
        .collect();
    Oracle { dst: bits(&read(&d_dst, r.total * TOK)), snaps }
}

/// Device side of the replay entry: per-session states + two parity pend buffers.
pub struct ReplayRig {
    pub n: usize,
    pub cap: usize,
    pub d_state: DeviceBuffer<f32>,
    pub d_pend: [DeviceBuffer<f32>; 2],
    /// `h_arr[x][b]` = host copy of the pointer to session b's slot in pend buffer x.
    pub h_arr: [Vec<u64>; 2],
    pub d_arr: [DeviceBuffer<u64>; 2],
    pub d_state_arr: DeviceBuffer<u64>,
    pub d_dst: DeviceBuffer<f32>,
}

impl ReplayRig {
    /// `n` sessions, pend row capacity `cap` per session. Session b lives in slot n-1-b
    /// (reversed) so the pointer arrays, not the session order, must select the buffers.
    pub fn new(gpu: &GpuDevice, n: usize, cap: usize) -> Self {
        let d_state = gpu.alloc::<f32>(n * ST).expect("alloc state");
        let d_pend = [
            upload(gpu, &vec![f32::NAN; n * cap * ROW]),
            upload(gpu, &vec![f32::NAN; n * cap * ROW]),
        ];
        let slot = |b: usize| n - 1 - b;
        let h_arr: [Vec<u64>; 2] = [0, 1].map(|x| {
            (0..n).map(|b| unsafe { d_pend[x].as_mut_ptr().add(slot(b) * cap * ROW) } as u64).collect()
        });
        let d_arr = [ptr_array(gpu, &h_arr[0]), ptr_array(gpu, &h_arr[1])];
        let sp: Vec<u64> = (0..n).map(|b| unsafe { d_state.as_mut_ptr().add(slot(b) * ST) } as u64).collect();
        let d_state_arr = ptr_array(gpu, &sp);
        let d_dst = upload(gpu, &vec![f32::NAN; n * cap * TOK]);
        ReplayRig { n, cap, d_state, d_pend, h_arr, d_arr, d_state_arr, d_dst }
    }

    pub fn set_states(&self, st: &[Vec<f32>]) {
        let mut h = vec![0f32; self.n * ST];
        for b in 0..self.n {
            let s = self.n - 1 - b;
            h[s * ST..(s + 1) * ST].copy_from_slice(&st[b]);
        }
        self.d_state.copy_from_host(&h).expect("h2d state");
    }

    pub fn states(&self) -> Vec<Vec<u32>> {
        let h = read(&self.d_state, self.n * ST);
        (0..self.n).map(|b| {
            let s = self.n - 1 - b;
            bits(&h[s * ST..(s + 1) * ST])
        }).collect()
    }

    pub fn poison_pend(&self, x: usize) {
        self.d_pend[x].copy_from_host(&vec![f32::NAN; self.d_pend[x].len()]).expect("poison pend");
    }

    /// Captured rows of session b in pend buffer x (meaningful floats only).
    pub fn pend_rows(&self, x: usize, b: usize, rows: usize) -> Vec<Vec<u32>> {
        let h = read(&self.d_pend[x], self.n * self.cap * ROW);
        let base = (self.n - 1 - b) * self.cap * ROW;
        (0..rows).map(|j| bits(&h[base + j * ROW..base + j * ROW + ROW_DATA])).collect()
    }

    /// One replay launch at `parity` (pend_in = buffer `parity`, pend_out = buffer
    /// `1 - parity`). `pend_n` = device pend counts (None = null); `capture` false passes a
    /// null pend_out array; `dst` false passes a null dst. Returns rc (synced).
    pub fn launch(&self, gpu: &GpuDevice, r: &DevRound, parity: usize, pend_n: Option<&DeviceBuffer<i32>>,
                  capture: bool, dst: bool) -> i32 {
        let pin = self.d_arr[parity].as_ptr() as *const *const f32;
        let pout = if capture { self.d_arr[1 - parity].as_ptr() as *const *mut f32 } else { std::ptr::null() };
        let pn = pend_n.map(|p| p.as_ptr()).unwrap_or(std::ptr::null());
        let host_pend = if capture { Some((&self.h_arr[parity][..], &self.h_arr[1 - parity][..])) } else { None };
        let d = if dst { self.d_dst.as_mut_ptr() } else { std::ptr::null_mut() };
        let rc = unsafe {
            gdn::gdn_verify_f32_batch_n_replay(
                r.d_q.as_ptr(), r.d_k.as_ptr(), r.d_v.as_ptr(), r.d_g.as_ptr(), r.d_b.as_ptr(),
                self.d_state_arr.as_ptr() as *const *mut f32, pin, pn, pout, d,
                r.d_seq.as_ptr(), r.d_cum.as_ptr(),
                self.n as i32, NV as i32, NQK as i32, D as i32, D as i32, scale(),
                r.total, host_pend)
        };
        gpu.sync();
        rc
    }
}

/// Zero-row round of `n` sessions (materialize launch).
pub fn zero_round(gpu: &GpuDevice, n: usize) -> DevRound {
    upload_round(gpu, &round_inputs(&vec![0usize; n], 0))
}

fn check_capture(tag: &str, rig: &ReplayRig, x: usize, inp: &RoundIn) {
    let cum = cumsum(&inp.seq);
    for (b, &m) in inp.seq.iter().enumerate() {
        let got = rig.pend_rows(x, b, m);
        for j in 0..m {
            let want = bits(&pack_row(inp, cum[b] as usize + j));
            if let Some(i) = first_diff(&got[j], &want) {
                panic!("{tag}: capture session {b} row {j} differs at float {i}: {:#x} vs raw {:#x}", got[j][i], want[i]);
            }
        }
    }
}

fn check_dst(tag: &str, got: &[u32], want: &[u32]) {
    if let Some(i) = first_diff(got, want) {
        panic!("{tag}: dst differs at row {} head {} v {}: {} vs oracle {}",
               i / TOK, (i % TOK) / D, i % D, f32::from_bits(got[i]), f32::from_bits(want[i]));
    }
}

fn check_state(tag: &str, b: usize, got: &[u32], want: &[u32]) {
    if let Some(i) = first_diff(got, want) {
        panic!("{tag}: session {b} state differs at {i} (head {} row {} col {}): {} vs oracle {}",
               i / (D * D), (i / D) % D, i % D, f32::from_bits(got[i]), f32::from_bits(want[i]));
    }
}

/// Counts of the bitwise checks one case made.
#[derive(Default, Debug)]
pub struct CaseReport {
    pub launches: usize,
    pub p_vectors: usize,
}

/// Design 5 (a)-(d) for one (round r = `seq0`, round r+1 = `seq1`) pair. Panics on any bit
/// difference; returns the check counts.
pub fn check_case(gpu: &GpuDevice, seq0: &[usize], seq1: &[usize], seed: u64) -> CaseReport {
    assert_eq!(seq0.len(), seq1.len());
    let n = seq0.len();
    let tag0 = format!("seq0={seq0:?} seq1={seq1:?}");
    let in0 = round_inputs(seq0, seed);
    let in1 = round_inputs(seq1, seed ^ 0xA5A5);
    let s0 = states0(n, seed);
    let dr0 = upload_round(gpu, &in0);
    let dr1 = upload_round(gpu, &in1);
    let drz = zero_round(gpu, n);
    let or0 = oracle(gpu, &dr0, &s0);
    let cap = seq0.iter().chain(seq1).copied().max().unwrap_or(1).max(1);
    let rig = ReplayRig::new(gpu, n, cap);
    let s0_bits: Vec<Vec<u32>> = s0.iter().map(|s| bits(s)).collect();
    let mut rep = CaseReport::default();

    // (a) pend_n = 0 (device zeros) and pend_n = null: dst == oracle, state untouched,
    //     capture (parity 0 -> pend buffer 1) == packed raw round-r rows.
    let d_zero = upload(gpu, &vec![0i32; n]);
    for (label, pn) in [("pend_n=0", Some(&d_zero)), ("pend_n=null", None)] {
        rig.set_states(&s0);
        rig.poison_pend(1);
        rig.d_dst.copy_from_host(&vec![f32::NAN; rig.d_dst.len()]).expect("poison dst");
        let rc = rig.launch(gpu, &dr0, 0, pn, true, true);
        assert_eq!(rc, 0, "(a) {label} rc={rc} {tag0}");
        rep.launches += 1;
        let tag = format!("(a) {label} {tag0}");
        check_dst(&tag, &bits(&read(&rig.d_dst, dr0.total * TOK)), &or0.dst);
        for (b, st) in rig.states().iter().enumerate() {
            check_state(&tag, b, st, &s0_bits[b]);
        }
        check_capture(&tag, &rig, 1, &in0);
    }
    // pend buffer 1 now holds the round-r capture.

    // (b) sweep P_b: uniform p (clamped to seq0[b]) plus one mixed vector.
    let pmax = seq0.iter().copied().max().unwrap_or(0);
    let mut pvecs: Vec<Vec<usize>> = (0..=pmax).map(|p| seq0.iter().map(|&m| p.min(m)).collect()).collect();
    let mixed: Vec<usize> = seq0.iter().enumerate().map(|(b, &m)| (b * 2 + 1) % (m + 1)).collect();
    if !pvecs.contains(&mixed) {
        pvecs.push(mixed);
    }
    for pv in &pvecs {
        let tag = format!("(b) P={pv:?} {tag0}");
        let starts: Vec<Vec<f32>> = (0..n)
            .map(|b| if pv[b] == 0 { s0[b].clone() } else {
                or0.snaps[b][pv[b] - 1].iter().map(|&x| f32::from_bits(x)).collect()
            })
            .collect();
        let starts_bits: Vec<Vec<u32>> = starts.iter().map(|s| bits(s)).collect();
        let or1 = oracle(gpu, &dr1, &starts);
        let pn: Vec<i32> = pv.iter().map(|&p| p as i32).collect();
        let d_pn = upload(gpu, &pn);
        rig.set_states(&s0);
        rig.poison_pend(0);
        rig.d_dst.copy_from_host(&vec![f32::NAN; rig.d_dst.len()]).expect("poison dst");
        let rc = rig.launch(gpu, &dr1, 1, Some(&d_pn), true, true);
        assert_eq!(rc, 0, "{tag} rc={rc}");
        rep.launches += 1;
        check_dst(&tag, &bits(&read(&rig.d_dst, dr1.total * TOK)), &or1.dst);
        for (b, st) in rig.states().iter().enumerate() {
            check_state(&tag, b, st, &starts_bits[b]);
        }
        check_capture(&tag, &rig, 0, &in1);

        // (c) materialize the round r+1 capture (buffer 0): seq_q = 0, dst null, no capture.
        let tagc = format!("(c) P={pv:?} {tag0}");
        let want_fin: Vec<Vec<u32>> = (0..n)
            .map(|b| if seq1[b] == 0 { starts_bits[b].clone() } else { or1.snaps[b][seq1[b] - 1].clone() })
            .collect();
        let pn1: Vec<i32> = seq1.iter().map(|&m| m as i32).collect();
        let d_pn1 = upload(gpu, &pn1);
        let rc = rig.launch(gpu, &drz, 0, Some(&d_pn1), false, false);
        assert_eq!(rc, 0, "{tagc} rc={rc}");
        rep.launches += 1;
        for (b, st) in rig.states().iter().enumerate() {
            check_state(&tagc, b, st, &want_fin[b]);
        }

        // (d) K-mat-layer: 6 "layers" (batch entries) each replaying session l%n's capture
        //     from its post-(b) state in ONE launch; each must equal (c).
        let tagd = format!("(d) P={pv:?} {tag0}");
        let nl = 6usize;
        let mut hl = vec![0f32; nl * ST];
        for l in 0..nl {
            hl[l * ST..(l + 1) * ST].copy_from_slice(&starts[l % n]);
        }
        let d_lst = upload(gpu, &hl);
        let lsp: Vec<u64> = (0..nl).map(|l| unsafe { d_lst.as_mut_ptr().add(l * ST) } as u64).collect();
        let lpin: Vec<u64> = (0..nl).map(|l| rig.h_arr[0][l % n]).collect();
        let lpn: Vec<i32> = (0..nl).map(|l| seq1[l % n] as i32).collect();
        let d_lsp = ptr_array(gpu, &lsp);
        let d_lpin = ptr_array(gpu, &lpin);
        let d_lpn = upload(gpu, &lpn);
        let d_lseq = upload(gpu, &vec![0i32; nl]);
        let d_lcum = upload(gpu, &vec![0i32; nl + 1]);
        let rc = unsafe {
            gdn::gdn_verify_f32_batch_n_replay(
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                d_lsp.as_ptr() as *const *mut f32, d_lpin.as_ptr() as *const *const f32, d_lpn.as_ptr(),
                std::ptr::null(), std::ptr::null_mut(), d_lseq.as_ptr(), d_lcum.as_ptr(),
                nl as i32, NV as i32, NQK as i32, D as i32, D as i32, scale(), 0, None)
        };
        assert_eq!(rc, 0, "{tagd} rc={rc}");
        gpu.sync();
        rep.launches += 1;
        let hl_out = read(&d_lst, nl * ST);
        for l in 0..nl {
            check_state(&tagd, l, &bits(&hl_out[l * ST..(l + 1) * ST]), &want_fin[l % n]);
        }
        rep.p_vectors += 1;
    }
    rep
}

/// The three design-5 seq_q configurations (batch 4).
pub const CASES: [[usize; 4]; 3] = [[3, 3, 3, 3], [1, 4, 2, 3], [4, 0, 2, 1]];

/// Design 6 R2R workload: 8 verify rounds over 4 sessions with alternating parity and seeded
/// random accepts, then one materialize. Buffers persist across `run` calls (residue kept).
pub struct R2rSetup {
    pub rig: ReplayRig,
    pub rounds: Vec<DevRound>,
    pub pend_n: Vec<DeviceBuffer<i32>>,
    pub fin_pend_n: DeviceBuffer<i32>,
    pub fin_parity: usize,
    pub zero: DevRound,
    pub s0: Vec<Vec<f32>>,
}

impl R2rSetup {
    pub fn new(gpu: &GpuDevice, seed: u64) -> Self {
        let n = 4usize;
        let n_rounds = 8usize;
        let cap = 4usize;
        let mut r = Rng(0x5232_5200 ^ seed);
        let mut rounds = Vec::new();
        let mut pend_n = Vec::new();
        let mut prev = vec![0usize; n];
        for i in 0..n_rounds {
            let seq: Vec<usize> = (0..n).map(|_| r.below(cap + 1)).collect();
            // accepted rows of the previous round (0 for round 0).
            let acc: Vec<i32> = prev.iter().map(|&m| r.below(m + 1) as i32).collect();
            rounds.push(upload_round(gpu, &round_inputs(&seq, seed.wrapping_add(i as u64))));
            pend_n.push(upload(gpu, &acc));
            prev = seq;
        }
        let fin: Vec<i32> = prev.iter().map(|&m| r.below(m + 1) as i32).collect();
        R2rSetup {
            rig: ReplayRig::new(gpu, n, cap),
            rounds,
            pend_n,
            fin_pend_n: upload(gpu, &fin),
            fin_parity: n_rounds % 2,
            zero: zero_round(gpu, n),
            s0: states0(n, seed),
        }
    }

    /// One full workload; returns dst of every round + final states + both pend buffers.
    pub fn run(&self, gpu: &GpuDevice) -> Vec<u8> {
        self.rig.set_states(&self.s0);
        let mut out: Vec<u8> = Vec::new();
        for (i, rd) in self.rounds.iter().enumerate() {
            let rc = self.rig.launch(gpu, rd, i % 2, Some(&self.pend_n[i]), true, true);
            assert_eq!(rc, 0, "r2r round {i} rc={rc}");
            for x in read(&self.rig.d_dst, rd.total * TOK) {
                out.extend_from_slice(&x.to_bits().to_le_bytes());
            }
        }
        let rc = self.rig.launch(gpu, &self.zero, self.fin_parity, Some(&self.fin_pend_n), false, false);
        assert_eq!(rc, 0, "r2r materialize rc={rc}");
        for st in self.rig.states() {
            for x in st {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        for x in 0..2 {
            for f in read(&self.rig.d_pend[x], self.rig.d_pend[x].len()) {
                out.extend_from_slice(&f.to_bits().to_le_bytes());
            }
        }
        out
    }
}
