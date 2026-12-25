// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! One-sequence driver (plan.md §4.3): a worker thread owns the device, requests
//! are served FIFO and never interleaved, each handle has its own event channel.
//!
//! The device sits behind [`DeviceEval`] so the driver can be tested with a fake
//! (device errors, ordering and chunking cannot be forced on the real device).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use abi_stable::nonexhaustive_enum::NonExhaustive;
use abi_stable::std_types::{ROption, RString, RVec};

use laiath_engine_abi::{
    EngineError, EngineErrorKindVariant, REngineHandle, RFeatureTrace, RFinishReasonVariant,
    RLogLevel, ROutcome, RPollOutcome, RPollOutcomeVariant, RTokenEvent, RTokenEventVariant,
};
use laiath_sampling::{apply_penalties, argmax, sample_top_p_with_rand, xorshift64_f32};

use crate::device::{DeviceError, DeviceInfo, NpuDevice, LND_EDEVICE, LND_EPOISONED};
use crate::npu_log;

/// Env knob: prefill chunk upper bound (default 512), parsed once.
pub const ENV_PREFILL_CHUNK: &str = "LAIATH_NPU_PREFILL_CHUNK";
const DEFAULT_PREFILL_CHUNK: usize = 512;

pub const POISONED_MESSAGE: &str =
    "NPU engine: device is poisoned after an earlier error; restart laiath-api";

/// Device operations the driver needs (the real one is [`NpuDevice`]).
pub trait DeviceEval: Send {
    fn info(&self) -> DeviceInfo;
    fn reset(&mut self) -> Result<(), DeviceError>;
    fn eval(&mut self, tokens: &[u32], pos: usize, logits: &mut [f32]) -> Result<(), DeviceError>;
}

impl DeviceEval for NpuDevice {
    fn info(&self) -> DeviceInfo {
        NpuDevice::info(self).unwrap_or(DeviceInfo {
            vocab: 0,
            n_ctx: 0,
            max_prefill_tokens: 0,
            n_sources: 0,
            arch: String::new(),
            device: String::new(),
        })
    }
    fn reset(&mut self) -> Result<(), DeviceError> {
        NpuDevice::reset(self)
    }
    fn eval(&mut self, tokens: &[u32], pos: usize, logits: &mut [f32]) -> Result<(), DeviceError> {
        NpuDevice::eval(self, tokens, pos, logits)
    }
}

/// Token <-> text services of the tokenizer (the real one is laiath-model's).
pub trait TokenText: Send + Sync {
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8>;
    fn is_eos(&self, id: u32) -> bool;
}

impl TokenText for laiath_model::tokenizer::Tokenizer {
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        laiath_model::tokenizer::Tokenizer::decode_bytes(self, ids)
    }
    fn is_eos(&self, id: u32) -> bool {
        self.is_eos_like(id)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
}

/// A validated request ready for the queue.
#[derive(Debug, Clone)]
pub struct JobSpec {
    pub prompt: Vec<u32>,
    pub max_tokens: u32,
    pub stop: Vec<String>,
    pub sampling: Sampling,
    /// Epoch milliseconds.
    pub deadline_ms: Option<u64>,
}

struct Queued {
    spec: JobSpec,
    tx: Sender<RPollOutcome>,
    cancel: Arc<AtomicBool>,
}

struct HandleEntry {
    rx: Mutex<Receiver<RPollOutcome>>,
    cancel: Arc<AtomicBool>,
}

pub struct Driver {
    queue: Mutex<Sender<Queued>>,
    handles: Mutex<HashMap<REngineHandle, Arc<HandleEntry>>>,
    next: AtomicU64,
}

/// `LAIATH_NPU_PREFILL_CHUNK`, parsed once; default 512.
pub fn prefill_chunk_env() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var(ENV_PREFILL_CHUNK)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_PREFILL_CHUNK)
    })
}

fn engine_err(kind: EngineErrorKindVariant, msg: impl Into<String>) -> EngineError {
    EngineError { kind: NonExhaustive::new(kind), message: RString::from(msg.into()), source: ROption::RNone }
}

impl Driver {
    /// Start the worker. `env_chunk` is the `LAIATH_NPU_PREFILL_CHUNK` value
    /// (pass [`prefill_chunk_env`] in production).
    pub fn start(
        dev: Box<dyn DeviceEval>,
        text: Arc<dyn TokenText>,
        env_chunk: usize,
    ) -> Result<Driver, String> {
        let info = dev.info();
        let max_prefill = if info.max_prefill_tokens == 0 {
            usize::MAX
        } else {
            info.max_prefill_tokens as usize
        };
        let chunk = max_prefill.min(env_chunk).max(1);
        let vocab = info.vocab as usize;
        let (tx, rx) = channel::<Queued>();
        std::thread::Builder::new()
            .name("laiath-npu-driver".into())
            .spawn(move || worker(dev, text, rx, vocab, chunk))
            .map_err(|e| format!("NPU engine: cannot start driver thread: {e}"))?;
        Ok(Driver { queue: Mutex::new(tx), handles: Mutex::new(HashMap::new()), next: AtomicU64::new(1) })
    }

    /// Enqueue a request (FIFO) and return its handle.
    pub fn submit(&self, spec: JobSpec) -> Result<REngineHandle, EngineError> {
        let (tx, rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let handle = self.next.fetch_add(1, Ordering::SeqCst);
        let entry = Arc::new(HandleEntry { rx: Mutex::new(rx), cancel: cancel.clone() });
        self.handles
            .lock()
            .map_err(|_| crate::error_internal("handle table poisoned"))?
            .insert(handle, entry);
        let sent = self
            .queue
            .lock()
            .map_err(|_| crate::error_internal("queue lock poisoned"))?
            .send(Queued { spec, tx, cancel });
        if sent.is_err() {
            if let Ok(mut h) = self.handles.lock() {
                h.remove(&handle);
            }
            return Err(crate::error_internal("NPU engine: driver thread stopped"));
        }
        Ok(handle)
    }

    fn entry(&self, handle: REngineHandle) -> Result<Arc<HandleEntry>, EngineError> {
        self.handles
            .lock()
            .map_err(|_| crate::error_internal("handle table poisoned"))?
            .get(&handle)
            .cloned()
            .ok_or_else(|| engine_err(EngineErrorKindVariant::InvalidHandle, format!("invalid handle {handle}")))
    }

    /// `deadline_ms`: 0 = non-blocking, `u32::MAX` = wait forever, N = N ms.
    pub fn poll(&self, handle: REngineHandle, deadline_ms: u32) -> Result<RPollOutcome, EngineError> {
        let entry = self.entry(handle)?;
        let timeout = || NonExhaustive::new(RPollOutcomeVariant::Timeout);
        let got = {
            let rx = entry.rx.lock().map_err(|_| crate::error_internal("event channel poisoned"))?;
            if deadline_ms == 0 {
                match rx.try_recv() {
                    Ok(o) => Ok(o),
                    Err(TryRecvError::Empty) => return Ok(timeout()),
                    Err(TryRecvError::Disconnected) => Err(()),
                }
            } else if deadline_ms == u32::MAX {
                rx.recv().map_err(|_| ())
            } else {
                match rx.recv_timeout(Duration::from_millis(u64::from(deadline_ms))) {
                    Ok(o) => Ok(o),
                    Err(RecvTimeoutError::Timeout) => return Ok(timeout()),
                    Err(RecvTimeoutError::Disconnected) => Err(()),
                }
            }
        };
        let outcome = match got {
            Ok(o) => o,
            Err(()) => done(RFinishReasonVariant::Error, &Stats::default(), 0, Some("NPU engine: driver stopped".into())),
        };
        if matches!(outcome.as_enum(), Ok(RPollOutcomeVariant::Done(_))) {
            if let Ok(mut h) = self.handles.lock() {
                h.remove(&handle);
            }
        }
        Ok(outcome)
    }

    /// Idempotent; observed once per token (and before a queued job starts).
    pub fn cancel(&self, handle: REngineHandle) -> Result<(), EngineError> {
        if let Ok(e) = self.entry(handle) {
            e.cancel.store(true, Ordering::SeqCst);
        }
        Ok(())
    }

    /// Cancels and forgets the handle; never fails.
    pub fn close(&self, handle: REngineHandle) {
        let removed = self.handles.lock().ok().and_then(|mut h| h.remove(&handle));
        if let Some(e) = removed {
            e.cancel.store(true, Ordering::SeqCst);
        }
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone, Copy)]
struct Stats {
    completion_tokens: u32,
    prefill_ms: u32,
    decode_ms: u32,
    ttft_ms: u32,
}

fn done(reason: RFinishReasonVariant, st: &Stats, prompt_tokens: u32, detail: Option<String>) -> RPollOutcome {
    let outcome = ROutcome {
        completion_tokens: st.completion_tokens,
        prompt_tokens,
        prefill_ms: st.prefill_ms,
        decode_ms: st.decode_ms,
        ttft_ms: st.ttft_ms,
        finish_reason: NonExhaustive::new(reason),
        histograms: RVec::new(),
        feature_trace: RFeatureTrace::default(),
        cache_events: RVec::new(),
        actual_prefill_tokens: prompt_tokens,
        error_detail: match detail {
            Some(d) => ROption::RSome(RString::from(d)),
            None => ROption::RNone,
        },
        session_slot: 0,
    };
    NonExhaustive::new(RPollOutcomeVariant::Done(outcome))
}

fn event(ev: RTokenEventVariant) -> RPollOutcome {
    NonExhaustive::new(RPollOutcomeVariant::Event(NonExhaustive::new(ev) as RTokenEvent))
}

fn worker(
    mut dev: Box<dyn DeviceEval>,
    text: Arc<dyn TokenText>,
    rx: Receiver<Queued>,
    vocab: usize,
    chunk: usize,
) {
    let mut poisoned = false;
    for job in rx {
        let prompt_tokens = job.spec.prompt.len() as u32;
        if job.cancel.load(Ordering::SeqCst) {
            let _ = job.tx.send(done(RFinishReasonVariant::Cancelled, &Stats::default(), prompt_tokens, None));
            continue;
        }
        if job.spec.prompt.is_empty() {
            let _ = job.tx.send(done(
                RFinishReasonVariant::InvalidRequest,
                &Stats::default(),
                0,
                Some("NPU engine: empty prompt".to_string()),
            ));
            continue;
        }
        if poisoned {
            let _ = job.tx.send(done(
                RFinishReasonVariant::Error,
                &Stats::default(),
                prompt_tokens,
                Some(POISONED_MESSAGE.to_string()),
            ));
            continue;
        }
        let mut st = Stats::default();
        let msg = match run_job(dev.as_mut(), text.as_ref(), &job, vocab, chunk, &mut st) {
            Ok(end) => done(end, &st, prompt_tokens, None),
            Err(e) => {
                if e.code == LND_EDEVICE || e.code == LND_EPOISONED {
                    poisoned = true;
                }
                npu_log(RLogLevel::Error, &format!("NPU engine: device error: {e}"));
                done(
                    RFinishReasonVariant::Error,
                    &st,
                    prompt_tokens,
                    Some(format!("NPU engine: device error: {}", e.msg)),
                )
            }
        };
        let _ = job.tx.send(msg);
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Complete UTF-8 prefix of `pending` as text; an incomplete tail stays buffered
/// (dropped as U+FFFD when `flush`), invalid bytes become U+FFFD.
fn take_valid_utf8(pending: &mut Vec<u8>, flush: bool) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let v = e.valid_up_to();
                out.push_str(&String::from_utf8_lossy(&pending[..v]));
                match e.error_len() {
                    Some(n) => {
                        out.push('\u{FFFD}');
                        pending.drain(..v + n);
                    }
                    None => {
                        pending.drain(..v);
                        if flush {
                            out.push('\u{FFFD}');
                            pending.clear();
                        }
                        break;
                    }
                }
            }
        }
    }
    out
}

/// Stop-string matcher: holds back the suffix that could still start a stop string.
struct StopFilter {
    stops: Vec<String>,
    buf: String,
}

impl StopFilter {
    fn new(stops: &[String]) -> Self {
        StopFilter { stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(), buf: String::new() }
    }

    /// Returns (text safe to emit, stop string hit).
    fn push(&mut self, s: &str) -> (String, bool) {
        self.buf.push_str(s);
        if self.stops.is_empty() {
            return (std::mem::take(&mut self.buf), false);
        }
        if let Some(i) = self.stops.iter().filter_map(|st| self.buf.find(st.as_str())).min() {
            let out = self.buf[..i].to_string();
            self.buf.clear();
            return (out, true);
        }
        let mut hold = 0usize;
        for st in &self.stops {
            let max = (st.len() - 1).min(self.buf.len());
            for l in (1..=max).rev() {
                let start = self.buf.len() - l;
                if self.buf.is_char_boundary(start) && st.as_bytes().starts_with(&self.buf.as_bytes()[start..]) {
                    hold = hold.max(l);
                    break;
                }
            }
        }
        let cut = self.buf.len() - hold;
        let out = self.buf[..cut].to_string();
        self.buf.drain(..cut);
        (out, false)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

/// Deadline moment block, same grammar as `laiath-engine-base/src/moment.rs`:
/// DEADLINE-MISS line first, then MOMENT / MOMENT-ROW / MOMENT-END, written with
/// one `write_all` on the locked stderr.
fn deadline_miss(site: &str, detail: &str, rows: Vec<String>) {
    use std::io::Write;
    let one_line = |s: &str| s.replace(['\n', '\r'], " ");
    let pid = std::process::id();
    let mut out = format!("[laiath] DEADLINE-MISS site={site} pid={pid} {}\n", one_line(detail).trim());
    out.push_str(&format!("[laiath] MOMENT site={site} pid={pid} status=ok rows={}\n", rows.len()));
    for r in &rows {
        out.push_str(&format!("[laiath] MOMENT-ROW site={site} pid={pid} {}\n", one_line(r)));
    }
    out.push_str(&format!("[laiath] MOMENT-END site={site} pid={pid}\n"));
    #[cfg(test)]
    MOMENT_CAPTURE.lock().unwrap_or_else(|e| e.into_inner()).push(out.clone());
    let stderr = std::io::stderr();
    let mut lock = stderr.lock();
    let _ = lock.write_all(out.as_bytes());
}

#[cfg(test)]
static MOMENT_CAPTURE: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn rng_seed(seed: Option<u64>) -> u64 {
    let s = seed.unwrap_or_else(|| {
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
    });
    if s == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        s
    }
}

/// Serve one request on the device. `Err` = device failure (the caller poisons
/// on `LND_EDEVICE` / `LND_EPOISONED`).
fn run_job(
    dev: &mut dyn DeviceEval,
    text: &dyn TokenText,
    job: &Queued,
    vocab: usize,
    chunk: usize,
    st: &mut Stats,
) -> Result<RFinishReasonVariant, DeviceError> {
    let spec = &job.spec;
    let prompt_tokens = spec.prompt.len() as u32;
    dev.reset()?;
    let t0 = Instant::now();
    let mut logits = vec![0f32; vocab];
    let mut pos = 0usize;
    // Chunk k is evaluated at the sum of earlier chunk lengths; only the last
    // chunk's logits are sampled.
    for ch in spec.prompt.chunks(chunk) {
        if job.cancel.load(Ordering::SeqCst) {
            return Ok(RFinishReasonVariant::Cancelled);
        }
        let tc = Instant::now();
        dev.eval(ch, pos, &mut logits)?;
        pos += ch.len();
        npu_log(RLogLevel::Info, &format!("npu prefill chunk n={} ms={}", ch.len(), tc.elapsed().as_millis()));
    }
    st.prefill_ms = t0.elapsed().as_millis() as u32;
    if job.tx.send(event(RTokenEventVariant::PrefillDone { prompt_tokens })).is_err() {
        return Ok(RFinishReasonVariant::Cancelled);
    }

    let sp = spec.sampling;
    let top_p = if sp.top_p > 0.0 { sp.top_p } else { 1.0 };
    let mut rng = rng_seed(sp.seed);
    let mut generated: Vec<u32> = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut filter = StopFilter::new(&spec.stop);
    let td = Instant::now();
    let finish;
    let mut stop_hit = false;
    loop {
        if job.cancel.load(Ordering::SeqCst) {
            st.decode_ms = td.elapsed().as_millis() as u32;
            return Ok(RFinishReasonVariant::Cancelled);
        }
        if let Some(d) = spec.deadline_ms {
            let now = now_epoch_ms();
            if now >= d {
                // Rows are read before the return changes any state.
                deadline_miss(
                    "driver.deadline",
                    &format!("deadline_ms={d} now_ms={now}"),
                    vec![format!(
                        "phase=decode pos={pos} prompt_tokens={prompt_tokens} completion_tokens={}",
                        st.completion_tokens
                    )],
                );
                st.decode_ms = td.elapsed().as_millis() as u32;
                return Ok(RFinishReasonVariant::Cancelled);
            }
        }
        let tok = if sp.temperature <= 0.0 {
            argmax(&logits)
        } else {
            if sp.presence_penalty != 0.0 || sp.frequency_penalty != 0.0 {
                apply_penalties(&mut logits, &generated, sp.presence_penalty, sp.frequency_penalty);
            }
            let (ns, r) = xorshift64_f32(rng);
            rng = ns;
            sample_top_p_with_rand(&logits, sp.temperature, top_p, sp.top_k as usize, r)
        };
        if text.is_eos(tok) {
            finish = RFinishReasonVariant::Stop;
            break;
        }
        generated.push(tok);
        st.completion_tokens += 1;
        if st.completion_tokens == 1 {
            st.ttft_ms = t0.elapsed().as_millis() as u32;
        }
        pending.extend_from_slice(&text.decode_bytes(&[tok]));
        let piece = take_valid_utf8(&mut pending, false);
        let (out, hit) = filter.push(&piece);
        if !out.is_empty() && job.tx.send(event(RTokenEventVariant::Content(RString::from(out)))).is_err() {
            return Ok(RFinishReasonVariant::Cancelled);
        }
        if hit {
            stop_hit = true;
            finish = RFinishReasonVariant::Stop;
            break;
        }
        if st.completion_tokens >= job.spec.max_tokens {
            finish = RFinishReasonVariant::Length;
            break;
        }
        dev.eval(&[tok], pos, &mut logits)?;
        pos += 1;
    }
    if !stop_hit {
        // Flush what the stop filter / UTF-8 buffer still hold (after a stop-string
        // hit the held text is the stop string itself and is dropped).
        let mut rest = filter.flush();
        rest.push_str(&take_valid_utf8(&mut pending, true));
        if !rest.is_empty() {
            let _ = job.tx.send(event(RTokenEventVariant::Content(RString::from(rest))));
        }
    }
    st.decode_ms = td.elapsed().as_millis() as u32;
    Ok(finish)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::LND_EDEVICE;
    use laiath_engine_abi::RPollOutcomeVariant as PV;

    const EOS: u32 = 15;

    struct FakeText;
    impl TokenText for FakeText {
        fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
            ids.iter().flat_map(|i| format!("<{i}>").into_bytes()).collect()
        }
        fn is_eos(&self, id: u32) -> bool {
            id == EOS
        }
    }

    struct Fake {
        log: Arc<Mutex<Vec<String>>>,
        calls: usize,
        /// token the fake makes the argmax on every eval
        token: u32,
        fail_at_eval: Option<usize>,
        gate: Option<Receiver<()>>,
    }

    impl Fake {
        fn new(log: Arc<Mutex<Vec<String>>>, token: u32) -> Self {
            Fake { log, calls: 0, token, fail_at_eval: None, gate: None }
        }
    }

    impl DeviceEval for Fake {
        fn info(&self) -> DeviceInfo {
            DeviceInfo {
                vocab: 16,
                n_ctx: 4096,
                max_prefill_tokens: 512,
                n_sources: 0,
                arch: "fake".into(),
                device: "fake".into(),
            }
        }
        fn reset(&mut self) -> Result<(), DeviceError> {
            self.log.lock().unwrap().push("reset".into());
            Ok(())
        }
        fn eval(&mut self, tokens: &[u32], pos: usize, logits: &mut [f32]) -> Result<(), DeviceError> {
            if let Some(g) = self.gate.take() {
                let _ = g.recv(); // the test sends or drops the sender: bounded
            }
            let idx = self.calls;
            self.calls += 1;
            if self.fail_at_eval == Some(idx) {
                return Err(DeviceError { code: LND_EDEVICE, msg: "boom".into() });
            }
            self.log.lock().unwrap().push(format!("eval {}@{}", tokens.len(), pos));
            logits.fill(0.0);
            logits[self.token as usize] = 1.0;
            Ok(())
        }
    }

    fn spec(n: usize, max_tokens: u32) -> JobSpec {
        JobSpec {
            prompt: (0..n as u32).map(|i| i % 10).collect(),
            max_tokens,
            stop: Vec::new(),
            sampling: Sampling::default(),
            deadline_ms: None,
        }
    }

    /// (content text, prefill-done count, outcome finish text, error detail, completion tokens)
    fn drain(d: &Driver, h: REngineHandle) -> (String, usize, String, Option<String>, u32) {
        let mut text = String::new();
        let mut prefill = 0;
        for _ in 0..1000 {
            let o = ok(d.poll(h, 5000));
            match o.as_enum() {
                Ok(PV::Event(ev)) => match ev.as_enum() {
                    Ok(RTokenEventVariant::Content(s)) => text.push_str(s.as_str()),
                    Ok(RTokenEventVariant::PrefillDone { .. }) => prefill += 1,
                    _ => {}
                },
                Ok(PV::Timeout) => panic!("poll timed out"),
                Ok(PV::Done(out)) => {
                    let fin = out.finish_reason.as_enum().map(|v| format!("{v:?}")).unwrap_or_else(|_| "?".into());
                    let det = out.error_detail.clone().into_option().map(|s| s.to_string());
                    return (text, prefill, fin, det, out.completion_tokens);
                }
                _ => panic!("unknown poll variant"),
            }
        }
        panic!("no terminal event");
    }

    fn ok<T>(r: Result<T, EngineError>) -> T {
        r.unwrap_or_else(|e| panic!("engine error: {}", e.message))
    }

    fn start(fake: Fake) -> Driver {
        Driver::start(Box::new(fake), Arc::new(FakeText), 512).expect("start")
    }

    #[test]
    fn fifo_no_interleave() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let d = start(Fake::new(log.clone(), 3));
        let a = ok(d.submit(spec(3, 2)));
        let b = ok(d.submit(spec(5, 2)));
        let (ta, pa, fa, _, _) = drain(&d, a);
        let (_, _, fb, _, _) = drain(&d, b);
        assert_eq!((fa.as_str(), fb.as_str()), ("Length", "Length"));
        assert_eq!(pa, 1);
        assert_eq!(ta, "<3><3>");
        assert_eq!(
            *log.lock().unwrap(),
            vec!["reset", "eval 3@0", "eval 1@3", "reset", "eval 5@0", "eval 1@5"]
        );
    }

    #[test]
    fn device_error_poisons() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut f = Fake::new(log.clone(), 3);
        f.fail_at_eval = Some(1);
        let d = start(f);
        let a = ok(d.submit(spec(3, 4)));
        let (_, _, fa, da, _) = drain(&d, a);
        assert_eq!(fa, "Error");
        assert_eq!(da.as_deref(), Some("NPU engine: device error: boom"));
        let before = log.lock().unwrap().len();
        let b = ok(d.submit(spec(3, 4)));
        let (_, _, fb, db, _) = drain(&d, b);
        assert_eq!(fb, "Error");
        assert_eq!(db.as_deref(), Some(POISONED_MESSAGE));
        assert_eq!(log.lock().unwrap().len(), before, "no reset/eval after poison");
        // A finished handle is invalid.
        assert!(d.poll(b, 0).is_err());
    }

    #[test]
    fn prefill_chunks() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let d = start(Fake::new(log.clone(), 3));
        let h = ok(d.submit(spec(1100, 2)));
        let (_, _, f, _, n) = drain(&d, h);
        assert_eq!((f.as_str(), n), ("Length", 2));
        assert_eq!(
            *log.lock().unwrap(),
            vec!["reset", "eval 512@0", "eval 512@512", "eval 76@1024", "eval 1@1100"]
        );
    }

    #[test]
    fn cancel_queued() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (gate_tx, gate_rx) = channel();
        let mut f = Fake::new(log.clone(), 3);
        f.gate = Some(gate_rx);
        let d = start(f);
        let a = ok(d.submit(spec(3, 1)));
        let b = ok(d.submit(spec(7, 1)));
        ok(d.cancel(b));
        assert!(gate_tx.send(()).is_ok(), "send failed: receiver dropped");
        let (_, _, fa, _, _) = drain(&d, a);
        let (_, _, fb, _, nb) = drain(&d, b);
        assert_eq!(fa, "Length");
        assert_eq!((fb.as_str(), nb), ("Cancelled", 0));
        assert_eq!(*log.lock().unwrap(), vec!["reset", "eval 3@0"], "cancelled request never evaluated");
    }

    static MOMENT_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn deadline_emits_moment() {
        let _g = MOMENT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        MOMENT_CAPTURE.lock().unwrap().clear();
        let log = Arc::new(Mutex::new(Vec::new()));
        let d = start(Fake::new(log.clone(), 3));
        let mut s = spec(3, 8);
        s.deadline_ms = Some(0);
        let h = ok(d.submit(s));
        let (_, _, fin, _, _) = drain(&d, h);
        assert_eq!(fin, "Cancelled");
        let blocks = MOMENT_CAPTURE.lock().unwrap().clone();
        assert_eq!(blocks.len(), 1, "one block: {blocks:?}");
        let b = &blocks[0];
        assert!(b.starts_with("[laiath] DEADLINE-MISS site=driver.deadline"), "{b}");
        assert!(b.contains("status=ok rows=1"), "{b}");
        assert!(b.contains("phase=decode pos=3 prompt_tokens=3 completion_tokens=0"), "{b}");
        assert!(b.trim_end().lines().last().unwrap().contains("MOMENT-END site=driver.deadline"), "{b}");
    }

    #[test]
    fn cancel_alone_emits_nothing() {
        let _g = MOMENT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        MOMENT_CAPTURE.lock().unwrap().clear();
        let log = Arc::new(Mutex::new(Vec::new()));
        let (gate_tx, gate_rx) = channel();
        let mut f = Fake::new(log.clone(), 3);
        f.gate = Some(gate_rx);
        let d = start(f);
        let a = ok(d.submit(spec(3, 8)));
        ok(d.cancel(a));
        assert!(gate_tx.send(()).is_ok(), "send failed: receiver dropped");
        let (_, _, fin, _, _) = drain(&d, a);
        assert_eq!(fin, "Cancelled");
        assert!(MOMENT_CAPTURE.lock().unwrap().is_empty(), "cancel is not an expiry");
    }

    #[test]
    fn stops_on_eos() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let d = start(Fake::new(log.clone(), EOS));
        let h = ok(d.submit(spec(2, 8)));
        let (t, _, f, _, n) = drain(&d, h);
        assert_eq!((t.as_str(), f.as_str(), n), ("", "Stop", 0));
    }

    #[test]
    fn stop_string_and_utf8_helpers() {
        let mut f = StopFilter::new(&["END".to_string()]);
        assert_eq!(f.push("ab E"), ("ab ".to_string(), false));
        assert_eq!(f.push("ND tail"), (String::new(), true));
        let mut p = vec![0xE4, 0xBD];
        assert_eq!(take_valid_utf8(&mut p, false), "");
        p.push(0xA0);
        assert_eq!(take_valid_utf8(&mut p, false), "\u{4F60}");
        assert!(p.is_empty());
    }
}
