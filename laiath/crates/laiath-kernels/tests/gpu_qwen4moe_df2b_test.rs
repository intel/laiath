// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! 12-11 S2 (ragged DFlash2 verify on B70): the shared kernel test file of KR-K1 (`paths/S2/kernel-routing.md`).
//! KR-K1c lands it; KR-K1a / KR-K1b append their rows to `df2b_rrow_bitident` and `df2b_budget` (KR-K1b: module
//! `dense` = gpu_qwen4moe_df2b_dense_test.rs, FA Q+gate/K/V + o, GDN in-proj, LM head R-row entries).
//!
//! `df2b_sess_bitident_ns8`: the reused `_sess` kernels at n_s 6..8 rows per session (the raised caps
//! `GDN_CORE_SESS_ROWS_PER_SESS_MAX` / `BATCH_ATTN_SESS_ROWS_MAX` 5 -> 8, `PLE_MIX_SNAP_MAX` 4 -> 7), alone and in
//! mixed tables: `gdn_core1_rows_lazy_sess`, `idx_attn_mrow2_sess`, `fa_verify_glue_sess`, `ple_mix_rows_snap_sess`,
//! each vs the solo entry on each session's rows alone, bitwise (helpers in the KB4 / KB5 / KB6 test files).
//!
//! `df2b_rrow_bitident`: the new R-row entries, every R in 1..=32 and the tables N=1 {1}, N=1 {8}, N=4 {1,1,1,1},
//! {8,8,2,3}, 4x4, 4x8: `laiath_qwen4moe_hc_mix_rrow_q8` (hc_mixer / hc_ffn / hc_head modes) and
//! `laiath_ple_mix_rrow_f32`; ONE submission per call, rows bitwise equal to the solo entries, rows >= R untouched,
//! refusals without a submission. KR-K1a: the MoE entries `laiath_qwen4moe_moe_{q4k,iq4xs,q5k}_rrow_dgpu` and
//! `laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu` (`moe::df2b_rrow_check`): every R in 1..=32 bitwise equal to the m = 1 call
//! per row, the same tables vs the solo verify per session, rows >= R untouched, a fixed submission count per route
//! band (at most 4), refusals without a submission.
//!
//! `df2b_budget`: the S2-B table (`paths/S2/plan.md` "S2-B"), warm back-to-back us on this card, every row with its
//! solo x N measured in the same run (rule (a), x 1.10 for the reused `_sess` kernels) and, where S2-B gives one, the
//! absolute budget (B16 = 4x4, B32 = 4x8, B1 = N=1 {1}). One line per row
//! `DF2B-BUDGET op=<op> table=<t> R=<r> t_us=<t> solo_us=<s> rule_a_us=<s x f> band=1.05 abs_us=<b|-> abs_ok=<0|1|->
//! (abs report-only) ok=<0|1>`, then the report-only P2 design-target lines `DF2B-P2 ...` (d-df2-osp1-design-target).
//! Gate (d-df2-t463-s2b-budget-treatment): ok = rule (a) within the 5 % noise band (`t <= s x f x 1.05`); the absolute
//! budgets are design targets (report-only `abs_ok`); the test fails if any row has ok=0.
//!
//! `df2b_r2r_rrow`: the two R-row entries twice from the same inputs, bitwise equal (`tests/r2r_util.rs`); KR-K1a:
//! the four MoE R-row entries at R 6 / 11 / 21 / 32 likewise. KR-K1a adds to `df2b_budget` the MoE rows (rule (a),
//! factor 1.0) with the gate lines `KR-K1A-MOE dtype= table= r= t_us= budget_us=<sum solo> ratio= ok=` and the
//! report-only `KR-K1A-MOE-PERF ... basis=warm-b2b` lines.
//!
//! Needs a GPU and `LAIATH_Q4M_GGUF` (the first GGUF shard; fails otherwise, never self-skips). Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_df2b_test -- --include-ignored <name> --exact --nocapture --test-threads=1

#![cfg(feature = "sycl")]
#![allow(dead_code)]

#[path = "gpu_qwen4moe_batch_attn_test.rs"]
mod attn;
#[path = "gpu_qwen4moe_batch_gdn_test.rs"]
mod gdn;
#[path = "gpu_qwen4moe_batch_hc_test.rs"]
mod hc;
#[path = "gpu_qwen4moe_batch_ple_test.rs"]
mod ple;
// KR-K1a: the MoE R-row helpers live next to the batch MoE fixture (real layers 19 / 4 / 35, synthetic MTP block).
#[path = "gpu_qwen4moe_batch_moe_test.rs"]
mod moe;
// KR-K1b: the dense R-row entries (FA Q+gate/K/V + o, GDN in-proj, LM head).
#[path = "gpu_qwen4moe_df2b_dense_test.rs"]
mod dense;

use std::sync::Mutex;

use laiath_kernels::gpu::GpuDevice;
use laiath_model::gguf::GgufFile;
use laiath_test_macros::laiath_test;

/// The tests share the process-wide submit counter and the GPU: one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn gguf() -> GgufFile {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    GgufFile::open(&path).expect("open gguf")
}

/// Warm back-to-back time of one call (us): rc of the first call must be 0; 5 warm-ups, then 7 reps of 20
/// back-to-back calls with one sync each; the median rep's mean.
fn tm_b2b(gpu: &GpuDevice, f: &mut dyn FnMut() -> i32) -> f64 {
    let rc = f();
    gpu.sync();
    assert_eq!(rc, 0, "timed call rc");
    for _ in 0..5 {
        f();
    }
    gpu.sync();
    let mut reps: Vec<f64> = (0..7)
        .map(|_| {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                f();
            }
            gpu.sync();
            t.elapsed().as_secs_f64() * 1e6 / 20.0
        })
        .collect();
    reps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    reps[3]
}

/// Noise band on rule (a) (d-df2-t460-delegated-rows-noise, d-df2-t463-s2b-budget-treatment): a row passes when
/// `t <= solo x factor x 1.05`.
const NOISE_BAND: f64 = 1.05;

/// One S2-B row: `t` vs rule (a) (`solo x factor`, within [`NOISE_BAND`]) — the gate — and the optional absolute
/// budget, a design target printed report-only (`abs_ok=`, d-df2-t463-s2b-budget-treatment).
struct Row {
    op: &'static str,
    table: String,
    r: usize,
    t: f64,
    solo: f64,
    factor: f64,
    abs: Option<f64>,
}
impl Row {
    fn ok(&self) -> bool {
        self.t <= self.solo * self.factor * NOISE_BAND
    }
    fn print(&self) {
        let abs = self.abs.map_or("-".to_string(), |b| format!("{b:.1}"));
        let abs_ok = self.abs.map_or("-".to_string(), |b| ((self.t <= b) as i32).to_string());
        println!("DF2B-BUDGET op={} table={} R={} t_us={:.2} solo_us={:.2} rule_a_us={:.2} band={NOISE_BAND} \
                  abs_us={abs} abs_ok={abs_ok} (abs report-only) ok={}", self.op, self.table, self.r, self.t, self.solo,
                 self.solo * self.factor, self.ok() as i32);
    }
}

fn label(ns: &[usize]) -> String {
    if ns.len() > 1 && ns.iter().all(|&n| n == ns[0]) {
        format!("{}x{}", ns.len(), ns[0])
    } else {
        format!("N{}{:?}", ns.len(), ns).replace(' ', "")
    }
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn df2b_sess_bitident_ns8() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // DFlash2 contract: the exact qwen4moe verify kernels, as a DFlash2 server runs them (d-rebase-rule9-knobs);
    // first, before any fixture touches a kernel (each knob is read once per process).
    laiath_kernels::qwen4moe::q4m_request_exact_verify();
    let g = gguf();
    let gpu = GpuDevice::init().expect("GPU init");
    gdn::df2b_ns8_check(&gpu);
    attn::df2b_ns8_check(&g, &gpu);
    ple::df2b_ns8_check(&gpu);
    println!("*** PASS df2b_sess_bitident_ns8 ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn df2b_rrow_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // DFlash2 contract: the exact qwen4moe verify kernels, as a DFlash2 server runs them (d-rebase-rule9-knobs);
    // first, before any fixture touches a kernel (each knob is read once per process).
    laiath_kernels::qwen4moe::q4m_request_exact_verify();
    hc::df2b_rrow_check();
    moe::df2b_rrow_check(); // KR-K1a (its fixture owns and drops its own GpuDevice, as hc's)
    let gpu = GpuDevice::init().expect("GPU init");
    ple::df2b_rrow_check(&gpu);
    dense::df2b_rrow_check(&gpu);
    println!("*** PASS df2b_rrow_bitident ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn df2b_r2r_rrow() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // DFlash2 contract: the exact qwen4moe verify kernels, as a DFlash2 server runs them (d-rebase-rule9-knobs);
    // first, before any fixture touches a kernel (each knob is read once per process).
    laiath_kernels::qwen4moe::q4m_request_exact_verify();
    hc::df2b_rrow_r2r();
    moe::df2b_rrow_r2r(); // KR-K1a
    let gpu = GpuDevice::init().expect("GPU init");
    ple::df2b_rrow_r2r(&gpu);
    dense::df2b_rrow_r2r(&gpu);
    println!("*** PASS df2b_r2r_rrow ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn df2b_budget() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // DFlash2 contract: the exact qwen4moe verify kernels, as a DFlash2 server runs them (d-rebase-rule9-knobs);
    // first, before any fixture touches a kernel (each knob is read once per process).
    laiath_kernels::qwen4moe::q4m_request_exact_verify();
    let g = gguf();
    let mut rows: Vec<Row> = Vec::new();
    // S2-B absolute budgets (B16, B32, B1) of the KR-K1c R-row kernels; rule (a) factor 1.0.
    let shapes: [(&[usize], usize); 3] = [(&[4, 4, 4, 4], 0), (&[8, 8, 8, 8], 1), (&[1], 2)];
    // hc first: its fixture owns (and on drop shuts down) its own GpuDevice.
    for (ns, bi) in shapes {
        let r: usize = ns.iter().sum();
        let (t, solo) = hc::df2b_rrow_time(ns, tm_b2b);
        rows.push(Row { op: "hc_mix_rrow", table: label(ns), r, t, solo, factor: 1.0, abs: Some([61.0, 117.0, 19.3][bi]) });
    }
    // KR-K1a MoE R-row rows: S2-B rule (a) factor 1.0 (no absolute budget); then the P2 points (report only). Its
    // fixture owns and drops its own GpuDevice, as hc's.
    let moe_tables: [&[usize]; 6] = [&[4, 4, 4, 4], &[8, 8, 8, 8], &[1], &[8], &[1, 1, 1, 1], &[8, 8, 2, 3]];
    let moe_rows = moe::df2b_rrow_time(&moe_tables, tm_b2b);
    for m in &moe_rows {
        let op = Box::leak(format!("moe_{}_rrow", m.dtype).into_boxed_str());
        rows.push(Row { op, table: label(&m.table), r: m.r, t: m.t, solo: m.solo, factor: 1.0, abs: None });
    }
    // P2 points: prose N=2 R 6, prose N=4 R 12, code N=2 R 9, code N=4 R 18 (kernel-routing.md "Recorded t458").
    let p2_tables: [&[usize]; 4] = [&[3, 3], &[3, 3, 3, 3], &[5, 4], &[5, 5, 4, 4]];
    let moe_p2 = moe::df2b_rrow_time(&p2_tables, tm_b2b);
    let gpu = GpuDevice::init().expect("GPU init");
    let mut tm = |f: &mut dyn FnMut() -> i32| tm_b2b(&gpu, f);
    for (ns, bi) in shapes {
        let r: usize = ns.iter().sum();
        let (t, solo) = ple::df2b_rrow_time(&gpu, ns, &mut tm);
        rows.push(Row { op: "ple_mix_rrow", table: label(ns), r, t, solo, factor: 1.0, abs: Some([46.3, 93.7, 10.1][bi]) });
    }
    // Reused `_sess` kernels at n_s 6 and 8: rule (a) x 1.10.
    for ns in [[6usize; 4], [8usize; 4]] {
        let r: usize = ns.iter().sum();
        let (t, solo) = gdn::df2b_ns8_time(&gpu, &ns, &mut tm);
        rows.push(Row { op: "gdn_core1_rows_lazy_sess", table: label(&ns), r, t, solo, factor: 1.10, abs: None });
        for (op, t, solo) in attn::df2b_ns8_time(&g, &gpu, &ns, &mut tm) {
            rows.push(Row { op, table: label(&ns), r, t, solo, factor: 1.10, abs: None });
        }
    }
    // KR-K1b dense R-row rows (S2-B rule (a) factor 1.0 + their absolute budgets).
    for (op, table, r, t, solo, abs) in dense::df2b_budget_rows(&gpu) {
        rows.push(Row { op: Box::leak(op.into_boxed_str()), table, r, t, solo, factor: 1.0, abs });
    }
    for row in &rows {
        row.print();
    }
    // Report only (d-df2-osp1-design-target): P2 design targets ("S2-PERF (t455)" P2) next to the warm numbers.
    for row in rows.iter().filter(|r| r.op == "hc_mix_rrow") {
        println!("DF2B-P2 op=hc_mix_rrow table={} R={} t_us_warm={:.2} p2_budget_us={:.1} (14 + 1.5 R per launch) \
                  report-only: warm back-to-back, not comparable 1:1 to served P2 budgets (P2b: warm understates served \
                  time by ~35%)", row.table, row.r, row.t, 14.0 + 1.5 * row.r as f64);
    }
    for row in rows.iter().filter(|r| r.op == "ple_mix_rrow") {
        println!("DF2B-P2 op=ple_mix_rrow table={} R={} t_us_warm={:.2} p2_budget=row 'other (PLE, glue, casts)' 0.2-0.3 \
                  ms per round, no per-launch figure; report-only: warm back-to-back, not comparable 1:1 to served P2 \
                  budgets (P2b: ~35%)", row.table, row.r, row.t);
    }
    dense::df2b_p2_lines(&gpu);
    // KR-K1a gate lines (kernel-routing.md "KR-K1a": main reads them; any ok=0 reopens OS-1).
    for m in &moe_rows {
        let ratio = m.t / m.solo;
        println!("KR-K1A-MOE dtype={} table={} r={} t_us={:.2} budget_us={:.2} ratio={ratio:.3} ok={}", m.dtype,
                 label(&m.table), m.r, m.t, m.solo, (m.t <= m.solo * NOISE_BAND) as i32);
    }
    // KR-K1a P2 report lines: per layer, the P2 MoE budget (0.185 + U x 0.0787) GB per round at 0.75 of 591 GB/s
    // split evenly over the 40 MoE layers (q4k 24, q5k 8, iq4xs 8 of 40), U = this call's expert union; the MTP
    // block has no P2 MoE share (listed with budget '-').
    for m in &moe_p2 {
        let budget = (0.185 + m.u as f64 * 0.0787) * 1e9 / 40.0 / (0.75 * 591e9) * 1e6;
        if m.dtype == "mtp_q5k" {
            println!("KR-K1A-MOE-PERF dtype={} table={} r={} t_us={:.2} budget_us=- ratio=- U={} basis=warm-b2b",
                     m.dtype, label(&m.table), m.r, m.t, m.u);
        } else {
            println!("KR-K1A-MOE-PERF dtype={} table={} r={} t_us={:.2} budget_us={budget:.1} ratio={:.3} U={} \
                      basis=warm-b2b", m.dtype, label(&m.table), m.r, m.t, m.t / budget, m.u);
        }
    }
    println!("KR-K1A-MOE-PERF note: warm back-to-back microbench numbers on the KR-K1a fixture (real layers 19 / 4 / 35, \
              its own expert union), report only: not comparable 1:1 with the served-round P2 budgets, which P2b puts \
              ~35% below in-serving time; the served comparison is the S2/perf P3 profile");
    let bad: Vec<String> = rows.iter().filter(|r| !r.ok()).map(|r| format!("{} {}", r.op, r.table)).collect();
    assert!(bad.is_empty(), "S2-B budget missed: {bad:?}");
    println!("*** PASS df2b_budget ({} rows) ***", rows.len());
}
