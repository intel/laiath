// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Structured logging initializer (Structured JSON Logs spec — K-086 (deleted, no replacement, issue #1177)).
//!
//! Default behaviour preserves the historical `tracing_subscriber::fmt()`
//! stdout text output so existing consumers (perf-regression CI greps,
//! benchmark harnesses, developer terminals) keep working unchanged.
//! Callers opt in to the JSON path by passing `LogFormat::Json` and,
//! optionally, a `log_dir` — in which case the same JSON layer is
//! mounted on stdout **and** on a daily-rotating file under that dir.
//!
//! The JSON layer flattens structured event fields AND active-span
//! fields into the top-level event object
//! (`block_id`, `size`, `decode_step`, etc. appear as siblings of
//! `level`/`target`/`timestamp`), a convention formerly documented at
//! `.laiath/spec/backend/logging-guidelines.md` (deleted, no
//! replacement, issue #1180) and K-086 (deleted, no replacement,
//! issue #1177) for the LAIATH-specific event vocabulary.

use std::path::PathBuf;
use std::sync::Arc;

use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::layer::{Layer as _, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{fmt, EnvFilter};

use crate::metrics::ServerMetrics;
use crate::metrics_layer::MetricsLayer;

/// Output format for tracing events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    /// Historical text output (the `tracing_subscriber::fmt()` default).
    Text,
    /// JSON-per-line output per the structured-logs spec.
    Json,
}

impl LogFormat {
    /// Parse `"text"` / `"json"` (case-insensitive). Unknown values map
    /// to `Text` so bad env/CLI input doesn't break the server.
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "json" => LogFormat::Json,
            _ => LogFormat::Text,
        }
    }
}

/// Configuration passed to [`init_logging`].
#[derive(Debug, Clone)]
pub struct LoggingConfig {
    /// Stdout format. Default `Text`.
    pub format: LogFormat,
    /// When `Some` AND `format == Json`, also write a daily-rotated
    /// JSON file into this directory via `tracing-appender`.
    /// Ignored for `Text` format so text-consumers don't get surprise
    /// JSON files.
    pub log_dir: Option<PathBuf>,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            format: LogFormat::Text,
            log_dir: None,
        }
    }
}

impl LoggingConfig {
    /// Build a config from string-ish CLI inputs (e.g. clap `String`).
    pub fn from_cli(format: &str, log_dir: Option<PathBuf>) -> Self {
        Self {
            format: LogFormat::from_str_lossy(format),
            log_dir,
        }
    }
}

/// Bounded, drop-on-full (lossy), off-thread stdout writer.
///
/// The stdout sink used to be a *blocking* `fmt::layer()` writer that
/// wrote inline on the caller's thread. Because the single shared
/// engine-driver thread emits `tracing` events on its hot decode path,
/// a stalled stdout (disk/AV contention) would hard-block that thread
/// in `NtWriteFile` and wedge every concurrently-batched session at
/// once (issue #964). Routing stdout through `tracing_appender`'s
/// background worker moves the write off the hot path.
///
/// The buffer is deliberately **bounded** and **lossy**: under a stuck
/// sink the worker drops log lines rather than growing without bound —
/// an unbounded queue would trade the wedge for an RSS collapse.
fn non_blocking_stdout() -> (tracing_appender::non_blocking::NonBlocking, WorkerGuard) {
    tracing_appender::non_blocking::NonBlockingBuilder::default()
        .lossy(true)
        .buffered_lines_limit(8192)
        .finish(std::io::stdout())
}

/// Build the global `EnvFilter` from a `RUST_LOG` spec (`None` / an
/// unparseable value falls back to `info`, the historical default).
///
/// The engine-cdylib log bridge re-emits every forwarded engine-side event
/// under the FIXED target [`crate::log_sink::BRIDGE_TARGET`], carrying the
/// real module path on a `real_target` FIELD that no `EnvFilter` directive
/// can match on. So a crate-scoped directive naming the ORIGINATING crate
/// (`RUST_LOG=laiath_cache=trace`) matched nothing and every bridged TRACE
/// event was silently dropped, while `laiath_engine=info` merely
/// prefix-matched the bridge target and clamped it to INFO — that is why
/// engine-side `trace!` events (host-KV-tier demote/restore, radix
/// spill/restore, ...) never reached production logs even with `RUST_LOG`
/// asking for them.
///
/// Fix: open the bridge target at TRACE here and let
/// [`crate::log_sink::sink_with_filter`] make the real decision against the
/// REAL target (it parses the same `RUST_LOG` spec). One filtering point,
/// and it sees the target the operator actually named.
pub(crate) fn build_env_filter(rust_log: Option<&str>) -> EnvFilter {
    let base = match rust_log {
        Some(spec) => EnvFilter::try_new(spec).unwrap_or_else(|_| EnvFilter::new("info")),
        None => EnvFilter::new("info"),
    };
    base.add_directive(
        format!("{}=trace", crate::log_sink::BRIDGE_TARGET)
            .parse()
            .expect("static bridge-target directive parses"),
    )
}

/// Initialize the process-wide tracing subscriber.
///
/// Returns the `WorkerGuard`s for every off-thread writer that was
/// mounted (always at least the non-blocking stdout writer, plus the
/// rolling-file writer on the JSON+`log_dir` path). The caller MUST
/// keep the returned value alive for the lifetime of the process:
/// dropping a guard flushes pending log lines and stops that background
/// writer thread.
///
/// When `metrics` is `Some`, a [`MetricsLayer`] is mounted on the
/// registry (wrapped in a per-layer `Targets` filter that opens TRACE
/// for `laiath_cache::memory` regardless of `RUST_LOG`). This is the
/// PR-5 wiring for K-086 (deleted, no replacement, issue #1177) KV-block audit events into `ServerMetrics`.
/// When `metrics` is `None`, no metrics layer is installed and behavior
/// is byte-for-byte identical to the pre-PR-5 subscriber.
pub fn init_logging(
    config: LoggingConfig,
    metrics: Option<Arc<ServerMetrics>>,
) -> Vec<WorkerGuard> {
    // Honour RUST_LOG on every path.
    let env_filter = build_env_filter(std::env::var("RUST_LOG").ok().as_deref());

    // PR-5 (unified-memory-tracking): K-086 (deleted, no replacement, issue #1177) KV-block audit events. When
    // a metrics handle is provided, mount the layer with its per-layer
    // `Targets` filter so the TRACE-level K-086 (deleted, no replacement, issue #1177) events are observed even
    // when the global filter is `info`. The layer itself is no-op (the
    // `Layer<S>` impl bails on metadata target mismatch) when global
    // tracing fires events from other targets, so installing it is free
    // on the hot path of unrelated `trace!`/`debug!`/`info!` callsites.
    //
    // The wrapping has to happen at the call site (rather than via a
    // pre-built `Filtered<L, F, S>` helper) because `Targets`
    // implements `Filter<S>` for a specific subscriber type, and we
    // can only fix that `S` once we know the full layer chain we're
    // composing it onto.
    let metrics_filter = || crate::metrics_layer::k086_targets_filter();

    match config.format {
        LogFormat::Text => {
            // PR-4 (unified-memory-tracking): route the text path through
            // `registry().with(env_filter).with(fmt_layer)` so it shares
            // the same subscriber shape as the JSON path below. This is
            // the prerequisite for PR-5 to mount `MetricsLayer` on the
            // subscriber. Observable output is unchanged — both the old
            // `tracing_subscriber::fmt()` builder and `fmt::layer()`
            // default to the same text format + ANSI auto-detect.
            // The stdout writer is now the bounded, off-thread
            // `non_blocking_stdout()` (issue #964) instead of the inline
            // blocking stdout writer.
            let (nb_stdout, stdout_guard) = non_blocking_stdout();
            let fmt_layer = fmt::layer().with_writer(nb_stdout);
            let metrics_layer = metrics.as_ref().map(|m| {
                MetricsLayer::new(m.clone()).with_filter(metrics_filter())
            });
            tracing_subscriber::registry()
                .with(env_filter)
                .with(fmt_layer)
                .with(metrics_layer)
                .try_init()
                .ok();
            vec![stdout_guard]
        }
        LogFormat::Json => {
            // Bounded, off-thread stdout writer (issue #964). Built per
            // branch because each `NonBlocking` writer is consumed by the
            // layer it backs.
            let (nb_stdout, stdout_guard) = non_blocking_stdout();
            let stdout_layer = fmt::layer()
                .json()
                .flatten_event(true)
                .with_current_span(true)
                .with_span_list(false)
                .with_target(true)
                .with_writer(nb_stdout);

            match config.log_dir {
                None => {
                    let metrics_layer = metrics.as_ref().map(|m| {
                        MetricsLayer::new(m.clone()).with_filter(metrics_filter())
                    });
                    tracing_subscriber::registry()
                        .with(env_filter)
                        .with(stdout_layer)
                        .with(metrics_layer)
                        .try_init()
                        .ok();
                    vec![stdout_guard]
                }
                Some(dir) => {
                    // Daily rotation — retention/purging is an ops
                    // concern (see spec §"Explicitly NOT in scope").
                    let appender = tracing_appender::rolling::daily(
                        dir,
                        "laiath.log",
                    );
                    let (nb_writer, guard) =
                        tracing_appender::non_blocking(appender);

                    let file_layer = fmt::layer()
                        .json()
                        .flatten_event(true)
                        .with_current_span(true)
                        .with_span_list(false)
                        .with_target(true)
                        .with_writer(nb_writer);

                    let metrics_layer = metrics.as_ref().map(|m| {
                        MetricsLayer::new(m.clone()).with_filter(metrics_filter())
                    });
                    tracing_subscriber::registry()
                        .with(env_filter)
                        .with(stdout_layer)
                        .with(file_layer)
                        .with(metrics_layer)
                        .try_init()
                        .ok();
                    vec![stdout_guard, guard]
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use std::io;
    use tracing_subscriber::fmt::MakeWriter;

    /// In-memory writer so unit tests can inspect emitted bytes
    /// without racing on a global stdout capture. Cheap and Sync.
    #[derive(Clone, Default)]
    struct BufferWriter(Arc<Mutex<Vec<u8>>>);

    impl BufferWriter {
        fn contents(&self) -> String {
            String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
        }
    }

    impl io::Write for BufferWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> MakeWriter<'a> for BufferWriter {
        type Writer = BufferWriter;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    #[test]
    fn log_format_from_str_is_case_insensitive() {
        assert_eq!(LogFormat::from_str_lossy("json"), LogFormat::Json);
        assert_eq!(LogFormat::from_str_lossy("JSON"), LogFormat::Json);
        assert_eq!(LogFormat::from_str_lossy("Json"), LogFormat::Json);
        assert_eq!(LogFormat::from_str_lossy("text"), LogFormat::Text);
        assert_eq!(LogFormat::from_str_lossy("bogus"), LogFormat::Text);
    }

    /// JSON layer emits a parseable object with flattened event fields.
    /// We drive a local subscriber (not the global one) so this test
    /// is independent of whatever the rest of the test binary has
    /// initialised.
    #[test]
    fn json_layer_emits_parseable_objects_with_flattened_fields() {
        let buf = BufferWriter::default();
        let layer = fmt::layer()
            .json()
            .flatten_event(true)
            .with_current_span(false)
            .with_span_list(false)
            .with_writer(buf.clone());

        let subscriber = tracing_subscriber::registry().with(layer);

        tracing::subscriber::with_default(subscriber, || {
            tracing::info!(
                event = "memory_snapshot",
                total_allocated_mb = 123u64,
                free_blocks = 42u64,
                "snapshot"
            );
        });

        let text = buf.contents();
        assert!(!text.is_empty(), "JSON layer wrote no bytes");
        // One event per line — parse the first.
        let first_line = text.lines().next().expect("at least one line");
        let v: serde_json::Value =
            serde_json::from_str(first_line)
                .unwrap_or_else(|e| panic!("line must be JSON: {e}: {first_line}"));
        // `flatten_event(true)` lifts the event fields to the top level.
        assert_eq!(v["event"], "memory_snapshot", "got: {first_line}");
        assert_eq!(v["total_allocated_mb"], 123);
        assert_eq!(v["free_blocks"], 42);
        // Level should be INFO.
        assert_eq!(v["level"], "INFO");
    }

    /// Text layer produces non-JSON output. Best-effort: the first
    /// byte of a `fmt::layer()` text line is a timestamp digit or ANSI
    /// escape, never `{`. This is the check the spec calls out in
    /// Unit 4.
    #[test]
    fn text_layer_does_not_start_with_json_brace() {
        let buf = BufferWriter::default();
        let layer = fmt::layer()
            .with_ansi(false)
            .with_writer(buf.clone());

        let subscriber = tracing_subscriber::registry().with(layer);
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!("plain text line");
        });

        let text = buf.contents();
        assert!(!text.is_empty(), "text layer wrote no bytes");
        assert!(
            !text.trim_start().starts_with('{'),
            "text layer unexpectedly looks like JSON: {text:?}"
        );
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24d1_logging_config_default_is_text_without_dir() {
        let c = LoggingConfig::default();
        assert_eq!(c.format, LogFormat::Text);
        assert!(c.log_dir.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24d1_build_env_filter_falls_back_to_info_on_bad_spec() {
        // Same builder the existing tests use; an unparseable level hits the unwrap_or_else fallback.
        let f = build_env_filter(Some("info,foo=notalevel")).to_string();
        assert!(!f.contains("notalevel"), "{f}");
        assert!(f.contains("info"), "{f}");
        assert!(f.contains(crate::log_sink::BRIDGE_TARGET), "{f}");
    }
}
