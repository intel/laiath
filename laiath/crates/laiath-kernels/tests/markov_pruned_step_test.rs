// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-P16b: `laiath_markov_pruned_argmax` vs the reference three-launch markov
//! step (`laiath_esimd_matvec_bf16` -> `laiath_scaled_add(1.0)` ->
//! `laiath_argmax_f32_m`, dspark.rs markov loop). Contract: the int32 id is
//! identical on 100 % of steps, and `base_row` is not modified.
//!
//! Setup: vocab 248144 x rank 256, the real `dspark.markov_head.w1/w2` from the
//! DSpark draft GGUF (`LAIATH_P16_DRAFT_GGUF`, default: the MiniCPM-V-4.7 draft
//! used by WP-P16a) and 300 real steps from the WP-P16a head dumps
//! (`LAIATH_P16_DUMP`, default: the task's runs/p16-dump). Falls back to random
//! bf16 (per-row scale spread) + random base rows when either is missing.
//! Adversarial rows: winner outside top-20(base), mass exact ties (base = C -
//! bias), constant row + zero h (all-row tie), duplicated max, all -inf row,
//! synthetic tail vocabs (1, 31, 1000, 16385, 37123), forced dense (cap=0)
//! and cap=1.
//!
//! Prints `MARKOV_PRUNE step_us_p50=<x> step_us_p95=<y> full_us=<z> fallback=<n>`
//! (`fallback` = steps whose |C| exceeds 16384, i.e. where a capped design
//! would have fallen back; this kernel has no cliff, see ffi.h).
//!
//! Run (GPU; LAIATH_GPU_EXEC=local + oneAPI PATH):
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test markov_pruned_step_test -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

const RANK: usize = 256;
const CAP: i32 = 16384;
const W1_NAME: &str = "dspark.markov_head.w1.weight";
const W2_NAME: &str = "dspark.markov_head.w2.weight";
const DEFAULT_GGUF: &str = "MiniCPM-V-4.7/MiniCPM-V-4.7-35B-A3B-DSpark-bf16.gguf";
const TASK_DUMP: &str =
    "../../../.laiath/tasks/10-09-minicpm-v4_7-35b-a3b-dspark-enable/runs/p16-dump";

// ---------------------------------------------------------------------------
// host helpers
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.unit().max(1e-7);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// ||w2_v||_2 per row, f64 accumulate, rounded to f32 (WP-P16c contract).
fn row_norms(w2: &[u16], vocab: usize) -> Vec<f32> {
    (0..vocab)
        .map(|v| {
            let s: f64 = w2[v * RANK..(v + 1) * RANK]
                .iter()
                .map(|&b| {
                    let x = bf16_to_f32(b) as f64;
                    x * x
                })
                .sum();
            s.sqrt() as f32
        })
        .collect()
}

fn top20(base: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..base.len()).collect();
    idx.sort_by(|&a, &b| base[b].partial_cmp(&base[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(20);
    idx
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((q / 100.0) * (v.len() - 1) as f64).round() as usize;
    v[i]
}

fn read_f32_file(p: &Path) -> Option<Vec<f32>> {
    let bytes = std::fs::read(p).ok()?;
    Some(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Loads (w1, w2, vocab) bf16 from the draft GGUF, or None.
fn load_head(path: &str) -> Option<(Vec<u16>, Vec<u16>, usize)> {
    if !Path::new(path).exists() {
        return None;
    }
    let g = laiath_model::gguf::GgufFile::open(path).ok()?;
    let mut f = std::fs::File::open(path).ok()?;
    let mut read = |name: &str| -> Option<Vec<u16>> {
        let info = g.tensor_info(name)?;
        assert_eq!(info.dtype, 30, "{name} must be BF16");
        let n = info.n_elements as usize;
        let mut bytes = vec![0u8; n * 2];
        f.seek(SeekFrom::Start(g.tensor_data_offset(info))).ok()?;
        f.read_exact(&mut bytes).ok()?;
        Some(bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    };
    let w1 = read(W1_NAME)?;
    let w2 = read(W2_NAME)?;
    assert_eq!(w1.len(), w2.len());
    assert_eq!(w2.len() % RANK, 0);
    let vocab = w2.len() / RANK;
    Some((w1, w2, vocab))
}

struct Step {
    tag: String,
    base: Vec<f32>,
    prev: usize,
    dumped_id: Option<i32>,
}

/// Up to `per_dir` steps from each dump dir: base row, prev id (= the step's
/// input token, block_ids_final[k]) and the id the run actually drafted.
fn load_dump_steps(root: &Path, vocab: usize, per_dir: usize) -> Vec<Step> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else { return out };
    let mut dirs: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    for d in dirs {
        let mut rounds: Vec<u32> = std::fs::read_dir(&d)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.strip_suffix("_round_meta.txt")
                    .and_then(|r| r.strip_prefix('r'))
                    .and_then(|r| r.parse().ok())
            })
            .collect();
        rounds.sort();
        let mut taken = 0;
        'r: for r in rounds {
            let meta = std::fs::read_to_string(d.join(format!("r{r}_round_meta.txt"))).unwrap_or_default();
            let Some(line) = meta.lines().find(|l| l.starts_with("block_ids_final=")) else { continue };
            let ids: Vec<i64> = line
                .trim_start_matches("block_ids_final=")
                .trim_matches(|c| c == '[' || c == ']')
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            for k in 0..5usize {
                if k + 1 >= ids.len() {
                    break;
                }
                let Some(base) = read_f32_file(&d.join(format!("r{r}_step{k}_base_logits.bin"))) else { continue };
                if base.len() != vocab {
                    continue;
                }
                out.push(Step {
                    tag: format!("{}/r{r}/k{k}", d.file_name().unwrap().to_string_lossy()),
                    base,
                    prev: ids[k] as usize,
                    dumped_id: Some(ids[k + 1] as i32),
                });
                taken += 1;
                if taken >= per_dir {
                    break 'r;
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// device harness
// ---------------------------------------------------------------------------

struct Dev {
    vocab: usize,
    w1: DeviceBuffer<u16>,
    w2: DeviceBuffer<u16>,
    bound: DeviceBuffer<f32>,
    base: DeviceBuffer<f32>,
    work: DeviceBuffer<f32>,
    bias: DeviceBuffer<f32>,
    out: DeviceBuffer<i32>,
    scratch: DeviceBuffer<u8>,
    hzero: DeviceBuffer<u16>,
}

impl Dev {
    fn new(gpu: &GpuDevice, w1: &[u16], w2: &[u16], vocab: usize) -> Dev {
        let bound_h = row_norms(w2, vocab);
        let sb = ew::laiath_markov_pruned_scratch_bytes(vocab as i32, CAP);
        assert!(sb > 0);
        let d = Dev {
            vocab,
            w1: gpu.alloc::<u16>(w1.len()).unwrap(),
            w2: gpu.alloc::<u16>(w2.len()).unwrap(),
            bound: gpu.alloc::<f32>(vocab).unwrap(),
            base: gpu.alloc::<f32>(vocab).unwrap(),
            work: gpu.alloc::<f32>(vocab).unwrap(),
            bias: gpu.alloc::<f32>(vocab).unwrap(),
            out: gpu.alloc::<i32>(4).unwrap(),
            scratch: gpu.alloc::<u8>(sb).unwrap(),
            hzero: gpu.alloc::<u16>(RANK).unwrap(),
        };
        d.w1.copy_from_host(w1).unwrap();
        d.w2.copy_from_host(w2).unwrap();
        d.bound.copy_from_host(&bound_h).unwrap();
        d.hzero.copy_from_host(&[0u16; RANK]).unwrap();
        d
    }
    fn h_ptr(&self, prev: usize) -> *const u16 {
        assert!(prev < self.w1.len() / RANK);
        unsafe { self.w1.as_ptr().add(prev * RANK) }
    }
    fn set_base(&self, base: &[f32]) {
        self.base.copy_from_host(base).unwrap();
    }
    /// Reference three-launch step on a copy of base; returns (id, bias).
    fn reference(&self, h: *const u16, want_bias: bool) -> (i32, Option<Vec<f32>>) {
        let n = self.vocab as i32;
        unsafe {
            assert_eq!(ew::laiath_esimd_matvec_bf16(self.w2.as_ptr(), h, self.bias.as_mut_ptr(), n, RANK as i32), 0);
            assert_eq!(
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    self.work.as_mut_ptr() as *mut u8,
                    self.base.as_ptr() as *const u8,
                    (self.vocab * 4) as i64
                ),
                0
            );
            assert_eq!(ew::laiath_scaled_add(self.work.as_mut_ptr(), self.bias.as_ptr(), 1.0, n), 0);
            assert_eq!(ew::laiath_argmax_f32_m(self.work.as_ptr(), n, 0, 0, self.out.as_mut_ptr().add(1), 1), 0);
        }
        let mut o = [0i32; 4];
        self.out.copy_to_host(&mut o).unwrap();
        let bias = want_bias.then(|| {
            let mut b = vec![0f32; self.vocab];
            self.bias.copy_to_host(&mut b).unwrap();
            b
        });
        (o[1], bias)
    }
    /// Pruned step; returns (id, |C| rows evaluated, dense flag).
    fn pruned(&self, h: *const u16, cap: i32) -> (i32, u32, u32) {
        let rc = unsafe {
            ew::laiath_markov_pruned_argmax(
                self.base.as_ptr(), self.w2.as_ptr(), self.bound.as_ptr(), h,
                self.vocab as i32, RANK as i32, 0, cap, self.out.as_mut_ptr(), self.scratch.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "laiath_markov_pruned_argmax rc={rc}");
        let mut o = [0i32; 4];
        self.out.copy_to_host(&mut o).unwrap();
        let mut hdr = vec![0u8; self.scratch.len()];
        self.scratch.copy_to_host(&mut hdr).unwrap();
        let w = |i: usize| u32::from_le_bytes([hdr[4 * i], hdr[4 * i + 1], hdr[4 * i + 2], hdr[4 * i + 3]]);
        (o[0], w(4), w(3))
    }
    fn base_unchanged(&self, base: &[f32]) -> bool {
        let mut b = vec![0f32; self.vocab];
        self.base.copy_to_host(&mut b).unwrap();
        b.iter().zip(base).all(|(x, y)| x.to_bits() == y.to_bits())
    }
    fn time_pruned(&self, gpu: &GpuDevice, h: *const u16, reps: usize) -> f64 {
        let go = || unsafe {
            ew::laiath_markov_pruned_argmax(
                self.base.as_ptr(), self.w2.as_ptr(), self.bound.as_ptr(), h,
                self.vocab as i32, RANK as i32, 0, CAP, self.out.as_mut_ptr(), self.scratch.as_mut_ptr(),
            )
        };
        go();
        gpu.sync();
        let t = Instant::now();
        for _ in 0..reps {
            go();
        }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e6 / reps as f64
    }
    fn time_reference(&self, gpu: &GpuDevice, h: *const u16, reps: usize) -> f64 {
        let n = self.vocab as i32;
        let go = || unsafe {
            ew::laiath_esimd_matvec_bf16(self.w2.as_ptr(), h, self.bias.as_mut_ptr(), n, RANK as i32);
            ew::laiath_scaled_add(self.work.as_mut_ptr(), self.bias.as_ptr(), 1.0, n);
            ew::laiath_argmax_f32_m(self.work.as_ptr(), n, 0, 0, self.out.as_mut_ptr().add(1), 1);
        };
        go();
        gpu.sync();
        let t = Instant::now();
        for _ in 0..reps {
            go();
        }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e6 / reps as f64
    }
}

/// Compare reference vs pruned (cap=CAP, cap=1, cap=0) on the current base.
fn check_case(d: &Dev, base: &[f32], h: *const u16, tag: &str, fails: &mut Vec<String>) -> (i32, u32, u32) {
    d.set_base(base);
    let (r, _) = d.reference(h, false);
    let (p, ncand, dense) = d.pruned(h, CAP);
    let (p1, _, _) = d.pruned(h, 1);
    let (p0, nfull, dense0) = d.pruned(h, 0);
    if p != r || p1 != r || p0 != r {
        fails.push(format!("{tag}: ref={r} pruned={p} cap1={p1} dense={p0} |C|={ncand}"));
    }
    if dense0 != 1 || nfull as usize != d.vocab {
        fails.push(format!("{tag}: cap=0 not dense (flag={dense0} rows={nfull})"));
    }
    if !d.base_unchanged(base) {
        fails.push(format!("{tag}: base_row modified"));
    }
    (r, ncand, dense)
}

fn random_head(vocab: usize, seed: u64) -> (Vec<u16>, Vec<u16>) {
    let mut rng = Rng(seed);
    let mut w2 = vec![0u16; vocab * RANK];
    for v in 0..vocab {
        let s = 0.002 + 0.05 * rng.unit() * rng.unit();
        for j in 0..RANK {
            w2[v * RANK + j] = f32_to_bf16(rng.normal() * s);
        }
    }
    let w1: Vec<u16> = (0..vocab * RANK).map(|_| f32_to_bf16(rng.normal() * 0.6)).collect();
    (w1, w2)
}

fn random_base(vocab: usize, rng: &mut Rng) -> Vec<f32> {
    (0..vocab).map(|_| rng.normal() * 3.0 + 2.0).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU + ~260 MB draft head; run with --ignored (WP-P16b)"]
fn markov_pruned_step_test() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let gguf = std::env::var("LAIATH_P16_DRAFT_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF));
    let dump = std::env::var("LAIATH_P16_DUMP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::manifest_dir!().join(TASK_DUMP));

    let (w1, w2, vocab, real) = match load_head(&gguf) {
        Some((w1, w2, v)) => (w1, w2, v, true),
        None => {
            let (w1, w2) = random_head(248144, 0x5eed_1234);
            (w1, w2, 248144, false)
        }
    };
    println!("MARKOV_PRUNE_SETUP head={} vocab={vocab} rank={RANK} gguf={gguf}", if real { "real" } else { "random" });
    let d = Dev::new(&gpu, &w1, &w2, vocab);

    let mut steps = if real { load_dump_steps(&dump, vocab, 100) } else { Vec::new() };
    let n_real = steps.len();
    let mut rng = Rng(0xabcdef12345);
    while steps.len() < 300 {
        let i = steps.len();
        steps.push(Step { tag: format!("rand{i}"), base: random_base(vocab, &mut rng), prev: (rng.next() as usize) % vocab, dumped_id: None });
    }
    println!("MARKOV_PRUNE_SETUP steps={} real_dump_steps={n_real} dump={}", steps.len(), dump.display());

    let mut fails = Vec::new();
    let mut ncands = Vec::new();
    let mut dumped_match = 0usize;
    let mut dumped_total = 0usize;
    let mut n_dense = 0usize;
    for s in &steps {
        let h = d.h_ptr(s.prev);
        let (r, nc, dense) = check_case(&d, &s.base, h, &s.tag, &mut fails);
        ncands.push(nc as f64);
        n_dense += dense as usize;
        if let Some(e) = s.dumped_id {
            dumped_total += 1;
            dumped_match += (e == r) as usize;
        }
    }
    println!("MARKOV_PRUNE_STEPS checked={} id_mismatch={} dense_steps={n_dense} ref_vs_dumped_draft={dumped_match}/{dumped_total}",
        steps.len(), fails.len());

    // ---- adversarial on the production head --------------------------------
    let mut adv = 0usize;
    // A: winner outside top-20(base).
    for s in steps.iter().take(12) {
        let h = d.h_ptr(s.prev);
        d.set_base(&s.base);
        let (_, bias) = d.reference(h, true);
        let bias = bias.unwrap();
        let m = s.base.iter().zip(&bias).map(|(b, x)| b + x).fold(f32::NEG_INFINITY, f32::max);
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| bias[b].partial_cmp(&bias[a]).unwrap());
        let mut done = false;
        for &w in order.iter().take(64) {
            let mut b2 = s.base.clone();
            b2[w] = m + 1.0 - bias[w];
            if top20(&b2).contains(&w) {
                continue;
            }
            let (r, _, _) = check_case(&d, &b2, h, &format!("{}:out-of-top20 w={w}", s.tag), &mut fails);
            if r as usize != w {
                fails.push(format!("{}: out-of-top20 construction did not make w={w} win (ref={r})", s.tag));
            }
            adv += 1;
            done = true;
            break;
        }
        if !done {
            println!("  note: {} no out-of-top20 construction found", s.tag);
        }
    }
    // A2: crafted w2 row (P16a selftest construction): row w (rank 100 by
    //     base, outside top-20) is replaced by alpha*h so its bias lifts it
    //     past the max; bound updated for that row; restored afterwards.
    for s in steps.iter().skip(12).take(12) {
        let h = d.h_ptr(s.prev);
        d.set_base(&s.base);
        let (_, bias) = d.reference(h, true);
        let bias = bias.unwrap();
        let m = s.base.iter().zip(&bias).map(|(b, x)| b + x).fold(f32::NEG_INFINITY, f32::max);
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| s.base[b].partial_cmp(&s.base[a]).unwrap());
        let w = order[100];
        let hrow = &w1[s.prev * RANK..(s.prev + 1) * RANK];
        let hh: f32 = hrow.iter().map(|&b| bf16_to_f32(b) * bf16_to_f32(b)).sum();
        if hh <= 0.0 {
            continue;
        }
        let alpha = (m - s.base[w] + 1.0) / hh;
        let crafted: Vec<u16> = hrow.iter().map(|&b| f32_to_bf16(alpha * bf16_to_f32(b))).collect();
        let cnorm = row_norms(&crafted, 1)[0];
        let put_row = |row: &[u16], nrm: f32| unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                d.w2.as_mut_ptr().add(w * RANK) as *mut u8, row.as_ptr() as *const u8, (RANK * 2) as i64);
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d(
                d.bound.as_mut_ptr().add(w) as *mut u8, &nrm as *const f32 as *const u8, 4);
        };
        put_row(&crafted, cnorm);
        let (r, _, _) = check_case(&d, &s.base, h, &format!("{}:crafted-row w={w}", s.tag), &mut fails);
        if r as usize != w || top20(&s.base).contains(&w) {
            fails.push(format!("{}: crafted row w={w} did not win from outside top-20 (ref={r})", s.tag));
        }
        put_row(&w2[w * RANK..(w + 1) * RANK], row_norms(&w2[w * RANK..(w + 1) * RANK], 1)[0]);
        adv += 1;
    }
    // B: mass exact ties: base = C - bias on a row subset, others far below.
    for (si, s) in steps.iter().take(12).enumerate() {
        let h = d.h_ptr(s.prev);
        d.set_base(&s.base);
        let (_, bias) = d.reference(h, true);
        let bias = bias.unwrap();
        let stride = [1usize, 7, 61, 997][si % 4];
        let mut b2: Vec<f32> = s.base.iter().map(|x| x - 1000.0).collect();
        let c = 5.0f32 + si as f32 * 0.37;
        for v in (si % stride..vocab).step_by(stride) {
            b2[v] = c - bias[v];
        }
        check_case(&d, &b2, h, &format!("{}:ties stride={stride}", s.tag), &mut fails);
        adv += 1;
    }
    // C: constant row with zero h (every row ties at the max -> id 0) and a
    //    duplicated max (lowest index wins).
    {
        let b2 = vec![1.25f32; vocab];
        let (r, _, _) = check_case(&d, &b2, d.hzero.as_ptr(), "const+hzero", &mut fails);
        if r != 0 {
            fails.push(format!("const+hzero: ref={r}, expected 0"));
        }
        let mut b3 = steps[0].base.clone();
        let mx = b3.iter().cloned().fold(f32::NEG_INFINITY, f32::max) + 50.0;
        b3[vocab - 3] = mx;
        b3[777] = mx;
        b3[vocab / 2] = mx;
        let (r, _, _) = check_case(&d, &b3, d.hzero.as_ptr(), "dup-max+hzero", &mut fails);
        if r != 777 {
            fails.push(format!("dup-max+hzero: ref={r}, expected 777"));
        }
        let b4 = vec![f32::NEG_INFINITY; vocab];
        let (r, _, dense) = check_case(&d, &b4, d.h_ptr(steps[0].prev), "all-neg-inf", &mut fails);
        if r != 0 || dense != 1 {
            fails.push(format!("all-neg-inf: ref={r} dense={dense}, expected 0 / dense"));
        }
        adv += 3;
    }
    println!("MARKOV_PRUNE_ADVERSARIAL cases={adv}");

    // ---- synthetic tail vocabs --------------------------------------------
    for (i, &v) in [1usize, 31, 1000, 16385, 37123].iter().enumerate() {
        let (sw1, sw2) = random_head(v, 77 + i as u64);
        let sd = Dev::new(&gpu, &sw1, &sw2, v);
        let mut r2 = Rng(991 + i as u64);
        for t in 0..6 {
            let b = random_base(v, &mut r2);
            let prev = (r2.next() as usize) % v;
            check_case(&sd, &b, sd.h_ptr(prev), &format!("tail v={v} t={t}"), &mut fails);
        }
    }
    println!("MARKOV_PRUNE_TAILS vocabs=[1,31,1000,16385,37123] x6");

    // ---- microbench ---------------------------------------------------------
    let reps = 10;
    let mut step_us = Vec::new();
    let mut full_us = Vec::new();
    for (i, s) in steps.iter().enumerate() {
        let h = d.h_ptr(s.prev);
        d.set_base(&s.base);
        step_us.push(d.time_pruned(&gpu, h, reps));
        if i % 10 == 0 {
            full_us.push(d.time_reference(&gpu, h, reps));
        }
    }
    // Cold-cache estimate: (64 MiB d2d evict + step + sync) - (evict + sync),
    // summed over all steps.
    let fa = gpu.alloc::<u8>(64 << 20).unwrap();
    let fb = gpu.alloc::<u8>(64 << 20).unwrap();
    let evict = || unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(fb.as_mut_ptr(), fa.as_ptr(), (64 << 20) as i64);
    };
    let (mut with_step, mut without) = (0f64, 0f64);
    for s in &steps {
        let h = d.h_ptr(s.prev);
        d.set_base(&s.base);
        evict();
        gpu.sync();
        let t = Instant::now();
        evict();
        gpu.sync();
        without += t.elapsed().as_secs_f64();
        let t = Instant::now();
        evict();
        unsafe {
            ew::laiath_markov_pruned_argmax(
                d.base.as_ptr(), d.w2.as_ptr(), d.bound.as_ptr(), h, vocab as i32, RANK as i32, 0, CAP,
                d.out.as_mut_ptr(), d.scratch.as_mut_ptr());
        }
        gpu.sync();
        with_step += t.elapsed().as_secs_f64();
    }
    let cold_us = (with_step - without) * 1e6 / steps.len() as f64;
    println!("MARKOV_PRUNE_COLD step_us_mean={cold_us:.1} (evict-subtracted, {} steps)", steps.len());
    let fallback = ncands.iter().filter(|&&c| c > CAP as f64).count();
    let (c50, c95) = (pct(&mut ncands.clone(), 50.0), pct(&mut ncands.clone(), 95.0));
    let mut real_us: Vec<f64> = step_us[..n_real].to_vec();
    println!("MARKOV_PRUNE_CAND p50={c50:.0} p95={c95:.0} max={:.0} real_step_us_p50={:.1} real_step_us_p95={:.1}",
        pct(&mut ncands.clone(), 100.0), pct(&mut real_us, 50.0), pct(&mut real_us.clone(), 95.0));
    println!("MARKOV_PRUNE step_us_p50={:.1} step_us_p95={:.1} full_us={:.1} fallback={fallback}",
        pct(&mut step_us.clone(), 50.0), pct(&mut step_us, 95.0), pct(&mut full_us, 50.0));

    for f in fails.iter().take(40) {
        println!("  FAIL {f}");
    }
    assert!(fails.is_empty(), "{} markov_pruned mismatches", fails.len());
    println!("*** PASS (markov_pruned_step_test) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
