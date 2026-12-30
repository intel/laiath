// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// LAIATH kernel dispatch tracer.
//
// Instrumentation is a zero-cost no-op when disabled: `enabled()` is read
// exactly once via OnceLock, so the hot path is a single relaxed load.
//
// Enable by setting env vars at process start:
//   LAIATH_TRACE_KERNELS=1   — turn on recording
//   LAIATH_TRACE_FILE=<path> — output JSONL path (default kernel-trace.jsonl)
//
// Output is one JSON object per line:
//   {"name","cat","in","out","grf","shape","ts","dur","round"}
//
// Round counter bumps on laiath_argmax_f32 (AR) / laiath_argmax_f32_m (MTP
// verify) completion. Events before the bump belong to that round; events
// after belong to the next.

use std::cell::Cell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static ENABLED: OnceLock<bool> = OnceLock::new();
static SYNC_ENABLED: OnceLock<bool> = OnceLock::new();
static T_ORIGIN: OnceLock<Instant> = OnceLock::new();
static WRITER: OnceLock<Mutex<BufWriter<File>>> = OnceLock::new();
/// Resolved output path for the JSONL (from LAIATH_TRACE_FILE or default).
/// Captured so the atexit hook knows where to read the JSONL back and where
/// to write the sibling `.tree.txt`.
static JSONL_PATH: OnceLock<String> = OnceLock::new();
static ROUND: AtomicU64 = AtomicU64::new(0);
static NEXT_SPAN_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    // Current call-stack depth for this thread. `span!` increments on entry,
    // decrements on Drop. Kernel events are stamped with this depth so a
    // downstream viewer can indent them under the enclosing span.
    static DEPTH: Cell<u32> = const { Cell::new(0) };

    // G2 (perf-visibility #606): the current ForwardType tag, set by the
    // forward entry fns (prefill / decode / verify / mtp_*). Carries the
    // `(entry-fn, batch, m)` key (e.g. "chunk_prefill_fwd|b=1|m=4096") so the
    // triage can segment the HOST trace into per-forward-type tables — round-0
    // (prefill) is one undifferentiated blob otherwise. Empty = unknown/legacy.
    // The device-side counterpart is the marker kernel (emitted separately on
    // the in-order queue); both come from the same forward entry call site.
    static FWD_TYPE: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// G2: set the current ForwardType tag for trace events on this thread.
/// `tag` is the `(entry-fn, batch, m)` key, e.g. "chunk_prefill_fwd|b=1|m=4096".
/// Cheap no-op when tracing is disabled. Use the RAII [`FwdScope`] so a
/// forward's tag does not leak into the next one.
#[inline]
pub fn set_fwd_type(tag: &str) {
    if !enabled() { return; }
    FWD_TYPE.with(|f| { let mut s = f.borrow_mut(); s.clear(); s.push_str(tag); });
}


/// Read the current ForwardType tag (empty if unset).
#[inline]
pub fn current_fwd_type() -> String {
    FWD_TYPE.with(|f| f.borrow().clone())
}

/// RAII scope that sets the ForwardType tag on construction and restores the
/// previous tag on drop — so nested forwards (e.g. an MTP draft inside a decode
/// round) restore the enclosing tag rather than clearing it.
pub struct FwdScope(String);
impl FwdScope {
    #[inline]
    pub fn new(tag: &str) -> Self {
        let prev = current_fwd_type();
        set_fwd_type(tag);
        FwdScope(prev)
    }
}
impl Drop for FwdScope {
    #[inline]
    fn drop(&mut self) {
        if enabled() {
            FWD_TYPE.with(|f| { let mut s = f.borrow_mut(); s.clear(); s.push_str(&self.0); });
        }
    }
}

/// Whether tracing is enabled. Read once, cached.
#[inline]
pub fn enabled() -> bool {
    g_spin();
    *ENABLED.get_or_init(|| {
        matches!(
            laiath_diag::diag_env!("LAIATH_TRACE_KERNELS").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        )
    })
}

/// Nanoseconds since the first call (process start + first trace).
#[inline]
pub fn now_ns() -> u64 {
    T_ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// When LAIATH_TRACE_SYNC=1, force a `gpu.sync()` between kernel
/// submission and end-timestamp so the recorded `dur` includes
/// device execution time (host trace becomes a device-time approximation).
/// Without this, `dur` is just the C-side launch time (sub-microsecond
/// for async submits), which underestimates real GPU work and hides
/// per-kernel cost differences in pipeline-deep code.
#[inline]
pub fn sync_enabled() -> bool {
    *SYNC_ENABLED.get_or_init(|| {
        matches!(
            laiath_diag::diag_env!("LAIATH_TRACE_SYNC").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        )
    })
}

/// Sync the active SYCL queue, if LAIATH_TRACE_SYNC is on. Cheap if
/// the queue is empty. Used by trace-instrumented FFI wrappers between
/// the kernel call and the end timestamp to materialize device time
/// into the recorded `dur` field.
#[inline]
pub fn sync_if_enabled() {
    #[cfg(feature = "sycl")]
    if sync_enabled() {
        unsafe { let _ = crate::gpu::laiath_gpu_sync(); }
    }
}

// t359 diagnostic (LAIATH_VERIFY_EVENT_PROF=1, needs LAIATH_TRACE_KERNELS=1 and LAIATH_QUEUE_PROFILING=1):
// every traced wrapper also records the device event of the last command it submitted (no host sync); at each
// round-closing argmax (or qwen4moe lm_head rows) the round's events are waited once and written as `host_ts name submit start end` lines
// (device ns) to LAIATH_VERIFY_EVENT_PROF_FILE (default kernel-devtime.txt). Default off: one cached load.
// Measured on B70 (t359): the in-order queue's last event carries start == end (~0.1 us), so only `end` (command
// completion) is meaningful; per-kernel device time = end - end of the previous marked command.
static PROF_ENABLED: OnceLock<bool> = OnceLock::new();
static PROF_FILE: OnceLock<std::ffi::CString> = OnceLock::new();

#[cfg(feature = "sycl")]
mod prof_raw {
    unsafe extern "C" {
        pub fn laiath_prof_mark(name: *const u8, len: i32, host_ts: u64);
        pub fn laiath_prof_dump(path: *const std::ffi::c_char) -> i32;
    }
}

#[inline]
fn prof_enabled() -> bool {
    *PROF_ENABLED.get_or_init(|| matches!(laiath_diag::diag_env!("LAIATH_VERIFY_EVENT_PROF").as_deref(), Ok("1")))
}

#[inline]
fn prof_mark(_name: &'static str, _t0_ns: u64, _round_end: bool) {
    #[cfg(feature = "sycl")]
    if prof_enabled() {
        unsafe { prof_raw::laiath_prof_mark(_name.as_ptr(), _name.len() as i32, _t0_ns) };
        if _round_end {
            let p = PROF_FILE.get_or_init(|| {
                let s = laiath_diag::diag_env!("LAIATH_VERIFY_EVENT_PROF_FILE").unwrap_or_else(|_| "kernel-devtime.txt".into());
                std::ffi::CString::new(s).unwrap_or_default()
            });
            unsafe { let _ = prof_raw::laiath_prof_dump(p.as_ptr()); }
        }
    }
}

/// Bump the round counter. Returns the NEW round id.
pub fn bump_round() -> u64 {
    ROUND.fetch_add(1, Ordering::Relaxed) + 1
}

/// Current round id. Events emitted now are tagged with this.
#[inline]
pub fn current_round() -> u64 {
    ROUND.load(Ordering::Relaxed)
}

/// Classify the kernel by name heuristics. Keep in sync with the
/// comparison script's mapping.
pub fn classify(name: &str) -> &'static str {
    // Order matters: more specific before less specific.
    if name.contains("dpas_ggemm") { "moe_gemm" }
    else if name.contains("dpas_gemm") { "gemm" }
    else if name.contains("moe_fused") || name.contains("moe_gate_up") || name.contains("moe_down") || name.contains("moe") { "moe" }
    // oneDNN dense matmul (prefill projections / lm_head GEMM) — MUST come before
    // the `mul` rule below (matMUL contains "mul" → was mis-bucketed as elementwise,
    // hiding the prefill GEMM from the roofline). prefill_dense_* and matmul_* are
    // the weight-BW-bound prefill GEMMs.
    else if name.contains("matmul") || name.contains("prefill_dense") || name.contains("dpas_dequant") { "gemm" }
    else if name.contains("matvec") { "gemv" }
    else if name.contains("argmax") { "argmax" }
    else if name.contains("rms_norm") { "norm" }
    else if name.contains("rope") { "rope" }
    else if name.contains("gated_delta_net") { "gdn" }
    else if name.contains("conv1d") { "conv1d" }
    else if name.contains("gqa_attention") || name.contains("attention") || name.contains("sdp") { "attn" }
    else if name.contains("kv_write") { "kv_write" }
    else if name.contains("swiglu") || name.contains("silu") || name.contains("sigmoid") { "activation" }
    else if name.contains("softmax") { "softmax" }
    else if name.contains("softplus") { "activation" }
    else if name.contains("topk") { "topk" }
    else if name.contains("scatter_add") { "scatter" }
    else if name.contains("gather_row") || name.contains("gather") { "gather" }
    else if name.contains("scaled_add") || name.contains("add_bf16") || name.contains("_add") || name.contains("mul") { "elementwise" }
    else if name.contains("dot_sigmoid") || name.contains("dot_") { "reduction" }
    else if name.contains("to_bf16") || name.contains("to_f32") || name.contains("roundtrip") { "dtype_convert" }
    else if name.contains("zero") { "fill" }
    else if name.contains("transpose") { "transpose" }
    else if name.contains("memcpy") { "memcpy" }
    else if name.contains("repeat_kv") { "repeat" }
    else if name.contains("gpu_") || name.contains("depends_on") { "runtime" }
    else { "other" }
}

/// doubleGRF detection (the _lgrf DLL variant lives in its own file).
#[inline]
pub fn grf_mode(name: &str) -> &'static str {
    if name.contains("_lgrf") { "double" } else { "standard" }
}

fn writer() -> &'static Mutex<BufWriter<File>> {
    WRITER.get_or_init(|| {
        let path = laiath_diag::diag_env!("LAIATH_TRACE_FILE")
            .unwrap_or_else(|_| "kernel-trace.jsonl".to_string());
        let f = File::create(&path)
            .unwrap_or_else(|e| panic!("LAIATH_TRACE: cannot open {path}: {e}"));
        // Remember the path so the atexit hook can read the JSONL back and
        // render a sibling `.tree.txt` (human-readable indented view).
        let _ = JSONL_PATH.set(path);
        // 1 MB buffer is big enough to avoid thrashing writes; we register a
        // process-exit flush hook so the tail of a run can't be lost.
        let mut bw = BufWriter::with_capacity(1 << 20, f);
        // First line: wall-clock origin so external tools (xe_fault.py) can
        // map `ts` (ns since T_ORIGIN) to CLOCK_REALTIME. now_ns() initializes
        // T_ORIGIN, then SystemTime::now() is read back to back.
        let mono = now_ns();
        let epoch_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            .saturating_sub(mono);
        let _ = writeln!(
            bw,
            r#"{{"ph":"M","name":"trace_origin","epoch_ns":{epoch_ns},"pid":{}}}"#,
            std::process::id()
        );
        let w = Mutex::new(bw);
        register_exit_flush();
        w
    })
}

// Best-effort flush on graceful process exit. Rust doesn't guarantee the
// order of static drops relative to atexit handlers; we register an atexit
// that grabs the WRITER lock, flushes, and then renders the sibling
// `.tree.txt` view. Losing the tail = losing span E events, which makes the
// indented view look wrong, so this matters.
fn register_exit_flush() {
    extern "C" fn on_exit() {
        flush();
        // Tree render is best-effort — skip silently if the JSONL path was
        // never recorded (should not happen in practice) or if the render
        // itself fails (e.g. disk full). The JSONL itself is already safe.
        if let Some(jsonl) = JSONL_PATH.get() {
            let tree = sibling_with_extension(jsonl, ".tree.txt");
            let _ = render_tree(jsonl, &tree);
        }
    }
    // SAFETY: libc::atexit is safe to call; our handler only touches a
    // OnceLock-wrapped Mutex and a File. If either is already dropped, the
    // handler noops gracefully.
    unsafe {
        // Use the libc crate if available; else fall back to the Windows
        // CRT symbol directly.
        #[cfg(target_env = "msvc")]
        unsafe extern "C" { fn atexit(cb: extern "C" fn()) -> i32; }
        #[cfg(target_env = "gnu")]
        unsafe extern "C" { fn atexit(cb: extern "C" fn()) -> i32; }
        #[cfg(any(target_env = "msvc", target_env = "gnu"))]
        {
            let _ = atexit(on_exit);
        }
    }
}

/// Replace the final `.jsonl` (or add) with the given suffix.
/// `foo/bar.jsonl` + `.tree.txt` → `foo/bar.tree.txt`.
fn sibling_with_extension(path: &str, new_ext: &str) -> String {
    if let Some(stripped) = path.strip_suffix(".jsonl") {
        format!("{stripped}{new_ext}")
    } else {
        format!("{path}{new_ext}")
    }
}

/// Current stack depth on this thread.
#[inline]
pub fn depth() -> u32 {
    DEPTH.with(|d| d.get())
}

/// Record a single kernel event. Called from the auto-generated wrappers.
///
/// `in_dtype` / `out_dtype` are comma-joined short type names inferred from
/// the Rust pointer params (`f32`, `u8`, `u16`, `i32`, …). `shape` is a
/// free-form string of the scalar dispatch dims (e.g. "nrows=2048 ncols=8192").
///
/// The event's `depth` field reflects the enclosing `span!` stack at the
/// time the kernel was submitted — deepest span in the viewer corresponds
/// to the kernel submission.
pub fn record(
    name: &'static str,
    in_dtype: &'static str,
    out_dtype: &'static str,
    shape: &str,
    t0_ns: u64,
    dur_ns: u64,
) {
    if !enabled() {
        return;
    }
    let cat = classify(name);
    let grf = grf_mode(name);
    let round = current_round();
    let d = depth();
    let fwd = current_fwd_type(); // G2: per-forward-type segmentation tag
    // argmax closes a round — bump AFTER writing this event so the argmax
    // itself is attributed to the round it terminates.
    let bump_after = name == "laiath_argmax_f32" || name == "laiath_argmax_f32_m"
        || name == "laiath_argmax_f32_m_sessmask";
    prof_mark(name, t0_ns, bump_after || name == "laiath_qwen4moe_lm_head_rows_q8_0" || name == "laiath_qwen4moe_lm_head_rows_q8_0_dpas");
    if let Ok(mut w) = writer().lock() {
        // Manual JSON emit — avoids bringing in serde_json for this crate.
        // Field order is stable so downstream tools can parse without a
        // full JSON parser if they want to. `fwd` is the G2 ForwardType tag
        // (empty when unset / legacy captures).
        let _ = writeln!(
            w,
            r#"{{"ph":"X","name":"{name}","cat":"{cat}","in":"{in_dtype}","out":"{out_dtype}","grf":"{grf}","shape":"{shape}","ts":{t0_ns},"dur":{dur_ns},"round":{round},"fwd":"{fwd}","depth":{d}}}"#
        );
    }
    if bump_after {
        bump_round();
    }
}

// ----------------------------------------------------------------------------
// Call-scope spans (indented higher-layer trace)
// ----------------------------------------------------------------------------

/// RAII guard: on drop, emits a `span_exit` event with duration, and
/// decrements the depth counter. Do not construct directly — use
/// [`span`] or the `span!` macro.
pub struct Span {
    name: &'static str,
    args: String,
    id: u64,
    t0_ns: u64,
    depth_at_enter: u32,
}

impl Span {
    /// Enter a scope. Emits a `span_enter` event, increments depth, and
    /// returns a guard that emits `span_exit` + duration when dropped.
    ///
    /// `args` is a free-form string (e.g. `"k=3 round=17"`) rendered as-is.
    /// Zero cost when tracing is disabled — returns an inert guard whose
    /// Drop is also a no-op.
    pub fn enter(name: &'static str, args: String) -> Self {
        if !enabled() {
            return Self { name, args: String::new(), id: 0, t0_ns: 0, depth_at_enter: 0 };
        }
        let id = NEXT_SPAN_ID.fetch_add(1, Ordering::Relaxed);
        let t0_ns = now_ns();
        let depth_at_enter = depth();
        DEPTH.with(|d| d.set(depth_at_enter + 1));
        let round = current_round();
        if let Ok(mut w) = writer().lock() {
            let _ = writeln!(
                w,
                r#"{{"ph":"B","name":"{name}","args":"{args}","id":{id},"ts":{t0_ns},"round":{round},"depth":{depth_at_enter}}}"#,
            );
        }
        Self { name, args, id, t0_ns, depth_at_enter }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if !enabled() || self.id == 0 {
            return;
        }
        let t1_ns = now_ns();
        let dur_ns = t1_ns - self.t0_ns;
        DEPTH.with(|d| d.set(self.depth_at_enter));
        let round = current_round();
        if let Ok(mut w) = writer().lock() {
            let _ = writeln!(
                w,
                r#"{{"ph":"E","name":"{name}","args":"{args}","id":{id},"ts":{ts},"dur":{dur},"round":{round},"depth":{depth}}}"#,
                name = self.name,
                args = self.args,
                id = self.id,
                ts = t1_ns,
                dur = dur_ns,
                round = round,
                depth = self.depth_at_enter,
            );
        }
    }
}

/// Open a scope with no args (common case).
pub fn span(name: &'static str) -> Span {
    Span::enter(name, String::new())
}

/// Open a scope with formatted args. Accepts the same syntax as `format!`.
#[macro_export]
macro_rules! trace_span {
    ($name:expr) => {
        $crate::trace::Span::enter($name, String::new())
    };
    ($name:expr, $($arg:tt)*) => {
        $crate::trace::Span::enter($name, format!($($arg)*))
    };
}

/// Flush the writer. Call before process exit for complete output.
pub fn flush() {
    if let Some(m) = WRITER.get() {
        if let Ok(mut w) = m.lock() {
            let _ = w.flush();
        }
    }
}

// ----------------------------------------------------------------------------
// In-process tree renderer: reads back the JSONL after flush and writes a
// sibling `.tree.txt` in the indented human-readable view.
// ----------------------------------------------------------------------------

/// Read `jsonl_path` and write the indented tree to `tree_path`.
/// Returns Err if either file can't be opened; intermediate parse errors
/// are swallowed so a malformed tail line doesn't kill the whole render.
fn render_tree(jsonl_path: &str, tree_path: &str) -> std::io::Result<()> {
    use std::io::{BufRead, BufReader};
    let inp = File::open(jsonl_path)?;
    let r = BufReader::new(inp);
    let out = File::create(tree_path)?;
    let mut w = BufWriter::new(out);

    // Parse + render streaming — the event format is write-ordered so we
    // preserve order naturally. Only primitives to extract: ph, name, args,
    // depth, dur, shape, grf. Everything else is ignored.
    for line in r.lines() {
        let line = match line {
            Ok(s) => s,
            Err(_) => continue,
        };
        if line.is_empty() { continue; }
        if let Some(ev) = parse_event(&line) {
            let mut indent = String::new();
            for _ in 0..ev.depth {
                indent.push(' ');
                indent.push(' ');
            }
            match ev.ph {
                'B' => {
                    let _ = writeln!(w, "{indent}>>> {}({})", ev.name, ev.args);
                }
                'E' => {
                    let _ = writeln!(w, "{indent}<<< {}  dur={}", ev.name, fmt_dur(ev.dur));
                }
                'X' => {
                    let grf_tag = if ev.grf == "double" { " [lgrf]" } else { "" };
                    let _ = writeln!(w, "{indent}. {:<60} {:<45} dur={:>8}{}",
                                     truncate(ev.name, 60),
                                     truncate(&ev.shape, 45),
                                     fmt_dur(ev.dur),
                                     grf_tag);
                }
                _ => {}
            }
        }
    }
    let _ = w.flush();
    Ok(())
}

struct Event<'a> {
    ph: char,
    name: &'a str,
    args: String,
    shape: String,
    grf: &'a str,
    dur: u64,
    depth: u32,
}

/// Parse one JSONL line into Event. The writer emits a fixed-order, fixed-
/// shape record so we can extract fields by string search instead of pulling
/// in a full JSON dep. Returns None on any malformation.
fn parse_event(line: &str) -> Option<Event<'_>> {
    // ph is always the first field: {"ph":"X",...  or  {"ph":"B",... / "E",...
    let ph_start = line.find(r#""ph":""#)? + 6;
    let ph = line.as_bytes().get(ph_start).copied()? as char;
    let name = extract_str(line, r#""name":""#)?;
    let args = extract_str_owned(line, r#""args":""#).unwrap_or_default();
    let shape = extract_str_owned(line, r#""shape":""#).unwrap_or_default();
    let grf = extract_str(line, r#""grf":""#).unwrap_or("standard");
    // dur / depth are absent on `B` events; default to 0.
    let dur = extract_u64(line, r#""dur":"#).unwrap_or(0);
    let depth = extract_u64(line, r#""depth":"#).unwrap_or(0) as u32;
    Some(Event { ph, name, args, shape, grf, dur, depth })
}

fn extract_str<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let start = line.find(key)? + key.len();
    let rest = &line[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn extract_str_owned(line: &str, key: &str) -> Option<String> {
    extract_str(line, key).map(|s| s.to_string())
}

fn extract_u64(line: &str, key: &str) -> Option<u64> {
    let start = line.find(key)? + key.len();
    let rest = &line[start..];
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    if end == 0 { return None; }
    rest[..end].parse().ok()
}

fn fmt_dur(dur_ns: u64) -> String {
    if dur_ns < 1_000 {
        format!("{dur_ns}ns")
    } else if dur_ns < 1_000_000 {
        format!("{:.1}us", dur_ns as f64 / 1e3)
    } else if dur_ns < 1_000_000_000 {
        format!("{:.2}ms", dur_ns as f64 / 1e6)
    } else {
        format!("{:.3}s", dur_ns as f64 / 1e9)
    }
}

fn truncate(s: &str, max: usize) -> &str {
    if s.len() <= max { s } else { &s[..max] }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn uniq_tmp(tag: &str, ext: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("laiath_cov_trace_{}_{}{}", tag, std::process::id(), ext))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_classify_and_grf_table() {
        let table: &[(&str, &str)] = &[
            ("dpas_ggemm_x", "moe_gemm"), ("dpas_gemm_x", "gemm"),
            ("moe_fused_x", "moe"), ("moe_gate_up_x", "moe"), ("moe_down_x", "moe"), ("moe_x", "moe"),
            ("matmul_x", "gemm"), ("prefill_dense_x", "gemm"), ("dpas_dequant_x", "gemm"),
            ("matvec_x", "gemv"), ("argmax_x", "argmax"), ("rms_norm_x", "norm"), ("rope_x", "rope"),
            ("gated_delta_net_x", "gdn"), ("conv1d_x", "conv1d"),
            ("gqa_attention_x", "attn"), ("attention_x", "attn"), ("sdp_x", "attn"),
            ("kv_write_x", "kv_write"),
            ("swiglu_x", "activation"), ("silu_x", "activation"), ("sigmoid_x", "activation"),
            ("softplus_x", "activation"), ("softmax_x", "softmax"), ("topk_x", "topk"),
            ("scatter_add_x", "scatter"), ("gather_row_x", "gather"), ("gather_x", "gather"),
            ("scaled_add_x", "elementwise"), ("add_bf16_x", "elementwise"), ("a_add", "elementwise"),
            ("mul_x", "elementwise"),
            ("dot_sigmoid_x", "activation"), ("dot_x", "reduction"),
            ("to_bf16_x", "dtype_convert"), ("to_f32_x", "dtype_convert"), ("roundtrip_x", "dtype_convert"),
            ("zero_x", "fill"), ("transpose_x", "transpose"), ("memcpy_x", "memcpy"),
            ("repeat_kv_x", "repeat"), ("gpu_x", "runtime"), ("depends_on_x", "runtime"),
            ("zzz", "other"),
        ];
        for (name, want) in table {
            assert_eq!(classify(name), *want, "classify({name})");
        }
        assert_eq!(grf_mode("x_lgrf"), "double");
        assert_eq!(grf_mode("x"), "standard");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_round_counter_depth_and_clock() {
        let a = current_round();
        let b = bump_round();
        assert!(b > a, "bump_round returns a newer id");
        assert!(current_round() >= b);
        assert_eq!(depth(), 0);
        let t1 = now_ns();
        let t2 = now_ns();
        assert!(t2 >= t1);
        let want = matches!(
            laiath_diag::diag_env!("LAIATH_TRACE_SYNC").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        );
        assert_eq!(sync_enabled(), want);
        sync_if_enabled();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_sibling_with_extension_cases() {
        assert_eq!(sibling_with_extension("foo/bar.jsonl", ".tree.txt"), "foo/bar.tree.txt");
        assert_eq!(sibling_with_extension("x.log", ".tree.txt"), "x.log.tree.txt");
        assert_eq!(sibling_with_extension("a.jsonl.jsonl", ".t"), "a.jsonl.t");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_parse_event_and_extractors() {
        let x = r#"{"ph":"X","name":"k1","cat":"gemm","in":"f32","out":"f32","grf":"double","shape":"n=1","ts":1,"dur":42,"round":0,"fwd":"","depth":3}"#;
        let ev = parse_event(x).expect("X parses");
        assert_eq!(ev.ph, 'X');
        assert_eq!(ev.name, "k1");
        assert_eq!(ev.shape, "n=1");
        assert_eq!(ev.grf, "double");
        assert_eq!(ev.dur, 42);
        assert_eq!(ev.depth, 3);
        assert_eq!(ev.args, "");

        let b = r#"{"ph":"B","name":"outer","args":"k=2","id":1,"ts":5,"round":0,"depth":1}"#;
        let ev = parse_event(b).expect("B parses");
        assert_eq!(ev.ph, 'B');
        assert_eq!(ev.args, "k=2");
        assert_eq!(ev.dur, 0);
        assert_eq!(ev.shape, "");
        assert_eq!(ev.grf, "standard");
        assert_eq!(ev.depth, 1);

        let e = r#"{"ph":"E","name":"outer","args":"k=2","id":1,"ts":9,"dur":4,"round":0,"depth":1}"#;
        let ev = parse_event(e).expect("E parses");
        assert_eq!(ev.ph, 'E');
        assert_eq!(ev.dur, 4);

        assert!(parse_event("").is_none());
        assert!(parse_event(r#"{"ph":"X","cat":"c"}"#).is_none());
        assert!(parse_event(r#"{"ph":""#).is_none());

        assert_eq!(extract_str(r#"a"k":"v""#, r#""k":""#), Some("v"));
        assert_eq!(extract_str("nothing", r#""k":""#), None);
        assert_eq!(extract_str(r#""k":"unterminated"#, r#""k":""#), None);
        assert_eq!(extract_str_owned(r#""k":"v""#, r#""k":""#), Some("v".to_string()));
        assert_eq!(extract_str_owned("nothing", r#""k":""#), None);
        assert_eq!(extract_u64(r#""dur":x"#, r#""dur":"#), None);
        assert_eq!(extract_u64("nothing", r#""dur":"#), None);
        assert_eq!(extract_u64(r#""dur":12x"#, r#""dur":"#), Some(12));
        assert_eq!(extract_u64(r#""dur":7"#, r#""dur":"#), Some(7));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_fmt_dur_truncate_boundaries() {
        assert_eq!(fmt_dur(999), "999ns");
        assert_eq!(fmt_dur(1_000), "1.0us");
        assert_eq!(fmt_dur(1_500_000), "1.50ms");
        assert_eq!(fmt_dur(2_000_000_000), "2.000s");
        assert_eq!(truncate("abcdef", 3), "abc");
        assert_eq!(truncate("ab", 3), "ab");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_render_tree_file_roundtrip() {
        let jsonl = uniq_tmp("rt", ".jsonl");
        let tree = uniq_tmp("rt", ".tree.txt");
        let body = concat!(
            r#"{"ph":"B","name":"outer","args":"k=2","id":1,"ts":5,"round":0,"depth":0}"#, "\n",
            r#"{"ph":"X","name":"kern_lgrf","cat":"c","in":"f32","out":"f32","grf":"double","shape":"n=1","ts":6,"dur":5,"round":0,"fwd":"","depth":1}"#, "\n",
            r#"{"ph":"X","name":"kern_std","cat":"c","in":"f32","out":"f32","grf":"standard","shape":"n=2","ts":7,"dur":6,"round":0,"fwd":"","depth":1}"#, "\n",
            "\n",
            "garbage line\n",
            r#"{"ph":"Z","name":"weird","depth":0}"#, "\n",
            r#"{"ph":"E","name":"outer","args":"k=2","id":1,"ts":9,"dur":1500,"round":0,"depth":0}"#, "\n",
        );
        std::fs::write(&jsonl, body).expect("write jsonl");
        render_tree(jsonl.to_str().unwrap(), tree.to_str().unwrap()).expect("render ok");
        let text = std::fs::read_to_string(&tree).expect("read tree");
        assert!(text.contains(">>> outer(k=2)"), "{text}");
        assert!(text.contains("<<< outer  dur=1.5us"), "{text}");
        assert!(text.contains(". kern_lgrf"), "{text}");
        assert!(text.contains("[lgrf]"), "{text}");
        assert!(text.contains("  . kern_std"), "{text}");
        assert!(!text.contains("weird"), "{text}");

        let missing = uniq_tmp("missing_nonexistent", ".jsonl");
        assert!(render_tree(missing.to_str().unwrap(), tree.to_str().unwrap()).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_origin_line_epoch_and_tree_tolerates_it() {
        // Reproduce the writer's origin computation, then check the line shape.
        let mono = now_ns();
        let epoch_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 - mono;
        let line = format!(
            r#"{{"ph":"M","name":"trace_origin","epoch_ns":{epoch_ns},"pid":{}}}"#,
            std::process::id()
        );
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
        let ph = extract_str(&line, r#""ph":""#).expect("ph");
        assert_eq!(ph, "M");
        let got = extract_u64(&line, r#""epoch_ns":"#).expect("epoch_ns");
        assert!(got.abs_diff(now) < 5_000_000_000, "epoch_ns {got} vs now {now}");

        let jsonl = uniq_tmp("origin", ".jsonl");
        let tree = uniq_tmp("origin", ".tree.txt");
        let body = format!(
            "{line}\n{}\n{}\n",
            r#"{"ph":"B","name":"outer","args":"k=2","id":1,"ts":5,"round":0,"depth":0}"#,
            r#"{"ph":"E","name":"outer","args":"k=2","id":1,"ts":9,"dur":1500,"round":0,"depth":0}"#,
        );
        std::fs::write(&jsonl, body).expect("write jsonl");
        render_tree(jsonl.to_str().unwrap(), tree.to_str().unwrap()).expect("render ok");
        let text = std::fs::read_to_string(&tree).expect("read tree");
        assert!(text.contains(">>> outer(k=2)"), "{text}");
        assert!(!text.contains("trace_origin"), "{text}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_enabled_child_process_emits_jsonl_and_tree() {
        let jsonl = uniq_tmp("child", ".jsonl");
        let tree = uniq_tmp("child", ".tree.txt");
        let exe = std::env::current_exe().expect("current_exe");
        // Bounded by construction: one spawn; the child body returns at once
        // unless LAIATH_COV_TRACE_CHILD is set, and it never spawns.
        let output = std::process::Command::new(exe)
            .args([
                "trace::cov_tests::cov_trace_enabled_child_body",
                "--exact", "--nocapture", "--test-threads=1",
            ])
            .env("LAIATH_TRACE_KERNELS", "1")
            .env("LAIATH_TRACE_FILE", &jsonl)
            .env("LAIATH_COV_TRACE_CHILD", "1")
            .output()
            .expect("spawn child");
        assert!(
            output.status.success(),
            "child failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let text = std::fs::read_to_string(&jsonl).expect("child jsonl");
        let first = text.lines().next().unwrap_or("");
        assert!(first.starts_with(r#"{"ph":"M","name":"trace_origin","epoch_ns":"#), "{first}");
        assert!(text.contains(r#""ph":"B""#), "{text}");
        assert!(text.contains(r#""ph":"X""#), "{text}");
        assert!(text.contains(r#""ph":"E""#), "{text}");
        assert!(text.contains(r#""fwd":"cov|b=1|m=2""#), "{text}");
        assert!(text.contains(r#""name":"laiath_argmax_f32""#), "{text}");
        let tree_text = std::fs::read_to_string(&tree).expect("child tree.txt from atexit");
        assert!(tree_text.contains(">>> "), "{tree_text}");
    }

    /// Child half of the test above: returns at once unless spawned by it.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_trace_enabled_child_body() {
        if std::env::var("LAIATH_COV_TRACE_CHILD").is_err() {
            return;
        }
        assert!(enabled());
        {
            let _outer = FwdScope::new("cov|b=1|m=2");
            assert_eq!(current_fwd_type(), "cov|b=1|m=2");
            {
                let _inner = FwdScope::new("inner|b=1|m=1");
                assert_eq!(current_fwd_type(), "inner|b=1|m=1");
            }
            assert_eq!(current_fwd_type(), "cov|b=1|m=2");
            let before = current_round();
            record("laiath_argmax_f32", "f32", "u32", "n=1", now_ns(), 5);
            assert_eq!(current_round(), before + 1);
            {
                let _s = span("outer");
                let _t = Span::enter("inner", "k=1".into());
                assert_eq!(depth(), 2);
            }
            assert_eq!(depth(), 0);
        }
        assert_eq!(current_fwd_type(), "");
        flush();
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w3 {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    fn drain<R: Read + Send + 'static>(mut r: R, buf: Arc<Mutex<Vec<u8>>>) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let mut chunk = [0u8; 4096];
            while let Ok(n) = r.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                buf.lock().unwrap().extend_from_slice(&chunk[..n]);
            }
        })
    }

    fn tail40(out: &Arc<Mutex<Vec<u8>>>, err: &Arc<Mutex<Vec<u8>>>) -> String {
        let mut s = String::from_utf8_lossy(&out.lock().unwrap()).into_owned();
        s.push_str(&String::from_utf8_lossy(&err.lock().unwrap()));
        let lines: Vec<&str> = s.lines().collect();
        lines[lines.len().saturating_sub(40)..].join("\n")
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28a_trace_on_rerun_of_kernel_cov_tests() {
        if std::env::var_os("QPC_TRACE_CHILD").is_some() {
            return;
        }
        let exe = std::env::current_exe().expect("current_exe");
        let trace_file = std::env::temp_dir()
            .join(format!("wp28a-trace-{}.jsonl", std::process::id()));
        let tree_file = trace_file.with_extension("tree.txt");
        let mut child = Command::new(exe)
            .args(["--test-threads=1", "--skip", "wp28a_"])
            .env("QPC_TRACE_CHILD", "1")
            .env("LAIATH_TRACE_KERNELS", "1")
            .env("LAIATH_TRACE_SYNC", "1")
            .env("LAIATH_USM_TRACE", "1")
            .env("LAIATH_TRACE_FILE", &trace_file)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn trace child");
        let out = Arc::new(Mutex::new(Vec::new()));
        let err = Arc::new(Mutex::new(Vec::new()));
        let h1 = drain(child.stdout.take().unwrap(), out.clone());
        let h2 = drain(child.stderr.take().unwrap(), err.clone());
        let start = Instant::now();
        let status = loop {
            if let Some(st) = child.try_wait().expect("try_wait") {
                break st;
            }
            if start.elapsed() >= Duration::from_secs(1000) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("trace child timed out after 1000s; tail:\n{}", tail40(&out, &err));
            }
            std::thread::sleep(Duration::from_secs(1));
        };
        let _ = h1.join();
        let _ = h2.join();
        assert!(status.success(), "trace child failed ({status}); tail:\n{}", tail40(&out, &err));
        let body = std::fs::read_to_string(&trace_file).expect("trace file written by child");
        assert!(
            body.lines().any(|l| l.starts_with('{')),
            "trace file has no JSONL record"
        );
        let _ = std::fs::remove_file(&trace_file);
        let _ = std::fs::remove_file(&tree_file);
    }
}

/// q4m_dec G host-sensitivity probe (diagnostic, default off): `LAIATH_G_SPIN_NS=<ns>` busy-waits that long in every
/// traced kernel wrapper call (each wrapper calls [`enabled`] first) while the engine phase set by [`g_set_phase`]
/// is in the mask `LAIATH_G_SPIN_PHASE` (bit 0 draft, bit 1 verify; default 3). The slope of round time over the
/// added host time per phase is the critical fraction of that phase's launch path.
static G_PHASE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static G_SPIN: OnceLock<(u64, u32)> = OnceLock::new();

/// Engine phase for the spin probe: 0 none, 1 draft, 2 verify.
pub fn g_set_phase(p: u32) {
    G_PHASE.store(p, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn g_spin() {
    let (ns, mask) = *G_SPIN.get_or_init(|| {
        let ns = laiath_diag::diag_env!("LAIATH_G_SPIN_NS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        let mask = laiath_diag::diag_env!("LAIATH_G_SPIN_PHASE").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(3);
        (ns, mask)
    });
    if ns == 0 {
        return;
    }
    let ph = G_PHASE.load(std::sync::atomic::Ordering::Relaxed);
    if ph == 0 || (mask >> (ph - 1)) & 1 == 0 {
        return;
    }
    let t0 = Instant::now();
    while (t0.elapsed().as_nanos() as u64) < ns {
        std::hint::spin_loop();
    }
}
