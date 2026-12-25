// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-side re-emission of tracing events forwarded across the FFI from
//! the engine cdylib's `ForwardingSubscriber`
//! (`laiath_engine::log_bridge`). See
//! `laiath_engine_abi::root::EngineRoot::engine_set_log_callback` for the
//! full root-cause rationale (why the engine cdylib's own `tracing`
//! events were silently dropped, and why the previous fix attempt —
//! transplanting the host's `Dispatch` — was unsound).
//!
//! ## Target re-emission strategy (option (c) — fixed bridge target)
//!
//! Re-emitting a `tracing` event with the exact ORIGINAL (dynamic) target
//! string requires either:
//!
//! - (a) interning each distinct engine-side target as `'static` and
//!   building a `tracing_core::Metadata`/`Callsite` per distinct target,
//!   reused across calls — but `Metadata`/`Callsite` also require a
//!   `&'static` `field::FieldSet` (`&'static [&'static str]`), and the set
//!   of field NAMES on a forwarded event is itself dynamic (each call site
//!   has different fields) — so a single reusable `Callsite` per target
//!   cannot cover every event that target ever emits without `Box::leak`ing
//!   a fresh `Metadata`/`FieldSet` per call, which is unacceptable on a hot
//!   path (K-086 (deleted, no replacement -- see issue #1177) `block_alloc`/`block_free` events fire on every KV block
//!   alloc/free).
//! - (b) matching on a small fixed set of known `target:` literals and
//!   dispatching through the matching `tracing::info!(target: "...", ...)`
//!   macro arm — investigated, but the actual engine-side call sites
//!   (grepped across laiath-engine/-base/-cache) resolve to 15 DISTINCT
//!   `module_path!()` targets (none of the ~267 call sites pass an
//!   explicit `target:` override), which would require 15 targets × 5
//!   levels = up to 75 mechanical match arms — technically enumerable but
//!   not the "small fixed set" the design doc anticipated, and any new
//!   engine-side module added later would silently fall through to a
//!   default arm rather than failing loudly.
//!
//! Both (a) and (b) were judged genuinely infeasible/impractical for a
//! generic, forward-compatible bridge (see design doc escalation). This
//! implementation uses (c): re-emit with a FIXED `target =
//! "laiath_engine_bridge"` and carry the real target as an extra
//! `real_target` field. [`crate::metrics_layer::MetricsLayer`] is updated
//! (see that module) to also match on `real_target` when the literal
//! target doesn't match `laiath_cache::memory`, so the K-086 (deleted, no replacement -- see issue #1177) KV-block
//! metrics fidelity constraint (typed `ref_count_before` field + target
//! identification) is preserved. This is verified end-to-end by
//! `metrics_layer::tests::real_target_field_is_bridged_to_k086_metrics`
//! and the live `/v1/metrics` before/after check in the task verification.

use std::sync::OnceLock;

use abi_stable::std_types::{RSlice, RStr};
use laiath_engine_abi::{RLogField, RLogFieldValueVariant, RLogLevel};
use tracing::Level;
use tracing_subscriber::filter::Targets;

/// Fixed target every re-emitted engine-bridge event carries. The real
/// engine-side target string rides the `real_target` field instead (see
/// module docs for why).
pub const BRIDGE_TARGET: &str = "laiath_engine_bridge";

/// `RUST_LOG` re-parsed as a target/level matcher used to filter forwarded
/// events by their REAL (engine-side) target before re-emission.
///
/// Rewriting the target to [`BRIDGE_TARGET`] means the host `EnvFilter`
/// can only ever see `laiath_engine_bridge` — so an operator directive
/// naming the ORIGINATING crate (`RUST_LOG=laiath_cache=trace`) matched
/// nothing and every bridged TRACE event was dropped, while
/// `laiath_engine=info` prefix-matched the bridge target and clamped it
/// to INFO. That silently hid every engine-side `trace!` event (host-KV-tier
/// demote/restore, radix spill/restore, ...) from production logs. The
/// filtering decision therefore has to be made HERE, where the real target
/// is still known; [`crate::logging::init_logging`] opens
/// `laiath_engine_bridge` at TRACE in the global filter so this decision is
/// the authoritative one (no double filtering — matching what
/// `laiath_engine::log_bridge`'s module docs already intended).
///
/// A `RUST_LOG` value that `Targets` cannot parse (e.g. `EnvFilter`-only
/// span/field directives) falls back to INFO, mirroring
/// `init_logging`'s own `EnvFilter::new("info")` default.
fn bridge_filter() -> &'static Targets {
    static FILTER: OnceLock<Targets> = OnceLock::new();
    FILTER.get_or_init(|| bridge_filter_from(std::env::var("RUST_LOG").ok().as_deref()))
}

/// Pure `RUST_LOG`-spec → [`Targets`] conversion behind [`bridge_filter`]
/// (split out so tests can exercise a given spec without mutating process
/// env / racing the `OnceLock`).
pub(crate) fn bridge_filter_from(spec: Option<&str>) -> Targets {
    spec.and_then(|s| s.parse::<Targets>().ok())
        .unwrap_or_else(|| Targets::new().with_default(Level::INFO))
}

/// `extern "C" fn` registered with the engine cdylib via
/// `engine_set_log_callback`. Re-emits the forwarded event into this
/// process's own (already correctly initialized) `tracing` subscriber.
///
/// Every non-message field on the original event is forwarded verbatim
/// under its original name via `tracing::field::valuable`-free structured
/// logging (`tracing::info!(name = value, ...)` requires compile-time
/// field names, so instead we build a small `Vec<(&str, ...)>` and record
/// through a manual `Visit`-free path: `tracing`'s `field!` machinery
/// needs static field names, so we fall back to formatting each
/// `(name, value)` pair into the message text as `key=value` pairs
/// PLUS a single dedicated `real_target` field via the fixed macro
/// call — see the per-level match below).
pub extern "C" fn engine_log_sink(
    level: RLogLevel,
    target: RStr<'_>,
    message: RStr<'_>,
    fields: RSlice<'_, RLogField>,
) {
    sink_with_filter(bridge_filter(), level, target, message, fields)
}

/// [`engine_log_sink`]'s body with the real-target filter injected, so
/// tests can pin a `RUST_LOG` spec without touching process env.
pub(crate) fn sink_with_filter(
    filter: &Targets,
    level: RLogLevel,
    target: RStr<'_>,
    message: RStr<'_>,
    fields: RSlice<'_, RLogField>,
) {
    let real_target = target.as_str();
    let message = message.as_str();

    // Filter by the REAL engine-side target while we still know it (see
    // `bridge_filter`). Without this the host `EnvFilter` only ever sees
    // `BRIDGE_TARGET` and no crate-scoped `RUST_LOG` directive can express
    // "engine-side laiath_cache events at trace".
    let tracing_level = match level {
        RLogLevel::Error => Level::ERROR,
        RLogLevel::Warn => Level::WARN,
        RLogLevel::Info => Level::INFO,
        RLogLevel::Debug => Level::DEBUG,
        RLogLevel::Trace => Level::TRACE,
    };
    if !filter.would_enable(real_target, &tracing_level) {
        return;
    }

    // Render every forwarded field as `name=value` text appended to the
    // message. `MetricsLayer` does NOT rely on this rendered tail — it
    // reads the typed `ref_count_before` field directly (see below) — this
    // text form exists purely for human-readable log lines.
    let mut rendered = String::new();
    for f in fields.iter() {
        if !rendered.is_empty() {
            rendered.push(' ');
        }
        let value_str = match f.value.as_enum() {
            Ok(RLogFieldValueVariant::Bool(b)) => b.to_string(),
            Ok(RLogFieldValueVariant::I64(i)) => i.to_string(),
            Ok(RLogFieldValueVariant::U64(u)) => u.to_string(),
            Ok(RLogFieldValueVariant::F64(v)) => v.to_string(),
            Ok(RLogFieldValueVariant::Str(s)) => s.as_str().to_string(),
            Ok(_) => "<unknown-variant>".to_string(),
            Err(_) => "<non-exhaustive>".to_string(),
        };
        rendered.push_str(f.name.as_str());
        rendered.push('=');
        rendered.push_str(&value_str);
    }

    // K-086 (deleted, no replacement -- see issue #1177) fidelity: forward the one typed field `MetricsLayer` actually
    // needs (`ref_count_before`) as a real typed `u64` field on the
    // re-emitted event, not just baked into `rendered` text — this is what
    // lets `MetricsLayer`'s `Visit::record_u64` pick it up unchanged.
    let ref_count_before: u64 = fields
        .iter()
        .find(|f| f.name.as_str() == "ref_count_before")
        .and_then(|f| match f.value.as_enum() {
            Ok(RLogFieldValueVariant::U64(u)) => Some(*u),
            Ok(RLogFieldValueVariant::I64(i)) if *i >= 0 => Some(*i as u64),
            _ => None,
        })
        .unwrap_or(0);
    let event_name: &str = fields
        .iter()
        .find(|f| f.name.as_str() == "event")
        .and_then(|f| match f.value.as_enum() {
            Ok(RLogFieldValueVariant::Str(s)) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("");

    // Decode-batching / prefill-radix-replay fidelity: same treatment as
    // `ref_count_before` above — `MetricsLayer` needs these as real typed
    // fields (not just baked into `rendered` text) to update the counters
    // documented in `metrics.rs` (`record_decode_batch` /
    // `record_prefill_chunk`). Defaults are chosen so an event that omits
    // a field (i.e. isn't of that kind) can't accidentally look like a
    // zero-batch or zero-token sample: `MetricsLayer` only reads these when
    // `event` matches the specific event names that always set them.
    let batch_size: u64 = fields
        .iter()
        .find(|f| f.name.as_str() == "batch_size")
        .and_then(|f| match f.value.as_enum() {
            Ok(RLogFieldValueVariant::U64(u)) => Some(*u),
            Ok(RLogFieldValueVariant::I64(i)) if *i >= 0 => Some(*i as u64),
            _ => None,
        })
        .unwrap_or(0);
    let was_radix_replay: bool = fields
        .iter()
        .find(|f| f.name.as_str() == "was_radix_replay")
        .and_then(|f| match f.value.as_enum() {
            Ok(RLogFieldValueVariant::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    let n_prefilled: u64 = fields
        .iter()
        .find(|f| f.name.as_str() == "n_prefilled")
        .and_then(|f| match f.value.as_enum() {
            Ok(RLogFieldValueVariant::U64(u)) => Some(*u),
            Ok(RLogFieldValueVariant::I64(i)) if *i >= 0 => Some(*i as u64),
            _ => None,
        })
        .unwrap_or(0);
    // Issue #1417 S9: `vit_cache_lookup`'s `hit` field — same typed-field
    // treatment as `was_radix_replay` above, needed by `MetricsLayer`'s
    // `record_bool` to read it unchanged across the bridge.
    let hit: bool = fields
        .iter()
        .find(|f| f.name.as_str() == "hit")
        .and_then(|f| match f.value.as_enum() {
            Ok(RLogFieldValueVariant::Bool(b)) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);

    macro_rules! emit {
        ($lvl:ident) => {
            tracing::$lvl!(
                target: BRIDGE_TARGET,
                real_target = real_target,
                event = event_name,
                ref_count_before = ref_count_before,
                batch_size = batch_size,
                was_radix_replay = was_radix_replay,
                n_prefilled = n_prefilled,
                hit = hit,
                fields = rendered.as_str(),
                "{}",
                message,
            )
        };
    }

    match level {
        RLogLevel::Error => emit!(error),
        RLogLevel::Warn => emit!(warn),
        RLogLevel::Info => emit!(info),
        RLogLevel::Debug => emit!(debug),
        RLogLevel::Trace => emit!(trace),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi_stable::nonexhaustive_enum::NonExhaustive;
    use tracing_subscriber::layer::{Layer as _, SubscriberExt};
    use std::io;
    use std::sync::{Arc, Mutex};

    /// Capturing `MakeWriter` for the visibility tests below.
    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Capture {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Capture {
        type Writer = Capture;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    /// Push one forwarded engine-side event through the production
    /// re-emission path under the production subscriber shape
    /// (`logging::build_env_filter` + `registry().with(env_filter)
    /// .with(fmt::layer())`, mirroring `logging::init_logging`'s text path),
    /// with `rust_log` standing in for the `RUST_LOG` env var. Returns the
    /// captured log text.
    fn bridged_event_output(
        rust_log: &str,
        level: RLogLevel,
        real_target: &str,
        event: &str,
    ) -> String {
        let cap = Capture::default();
        let subscriber = tracing_subscriber::registry()
            .with(crate::logging::build_env_filter(Some(rust_log)))
            .with(tracing_subscriber::fmt::layer().with_writer(cap.clone()));

        tracing::subscriber::with_default(subscriber, || {
            let fields = vec![
                RLogField {
                    name: "event".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::Str(event.into())),
                },
                RLogField {
                    name: "kv_bytes".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::U64(4096)),
                },
            ];
            sink_with_filter(
                &bridge_filter_from(Some(rust_log)),
                level,
                RStr::from(real_target),
                RStr::from("host tier activity"),
                RSlice::from(fields.as_slice()),
            );
        });

        String::from_utf8(cap.0.lock().unwrap().clone()).unwrap()
    }

    /// Regression for the host-KV-tier observability gap recorded in
    /// `docs/architecture/adr-host-kv-tier.md`: the `RUST_LOG` an operator
    /// naturally reaches for (naming the ORIGINATING crate) must surface the
    /// engine-side host-tier `trace!` events. Before the fix this captured
    /// an empty string, because the bridge rewrites the target to
    /// `laiath_engine_bridge` and `laiath_cache=trace` matched nothing.
    #[test]
    fn host_tier_trace_events_visible_with_crate_scoped_rust_log() {
        for event in ["radix_kv_host_demote", "radix_kv_restore"] {
            let out = bridged_event_output(
                "laiath_cache=trace,laiath_engine=info",
                RLogLevel::Trace,
                "laiath_cache::radix",
                event,
            );
            assert!(
                out.contains(event),
                "RUST_LOG=laiath_cache=trace must surface {event}; captured: {out:?}"
            );
            assert!(
                out.contains("laiath_cache::radix"),
                "the real engine-side target must ride along as a field; captured: {out:?}"
            );
        }
    }

    /// The other half of the contract: a target/level the operator did NOT
    /// ask for must stay filtered out (no blanket "open the bridge at
    /// TRACE" flood of hot-path engine events).
    #[test]
    fn unrequested_engine_trace_events_stay_filtered() {
        let out = bridged_event_output(
            "laiath_cache=trace,laiath_engine=info",
            RLogLevel::Trace,
            "laiath_engine::state",
            "block_alloc",
        );
        assert!(
            out.is_empty(),
            "laiath_engine=info must not leak engine-side TRACE events; captured: {out:?}"
        );
    }

    /// The narrow, operator-recommended directive (module path, not whole
    /// crate) must work too: host-tier events on, K-086 hot-path
    /// `laiath_cache::memory` block events off.
    #[test]
    fn module_path_scoped_directive_selects_only_that_module() {
        let on = bridged_event_output(
            "laiath_cache::radix=trace",
            RLogLevel::Trace,
            "laiath_cache::radix",
            "radix_kv_host_demote",
        );
        assert!(on.contains("radix_kv_host_demote"), "captured: {on:?}");

        let off = bridged_event_output(
            "laiath_cache::radix=trace",
            RLogLevel::Trace,
            "laiath_cache::memory",
            "block_alloc",
        );
        assert!(
            off.is_empty(),
            "laiath_cache::radix=trace must not open the hot-path memory \
             events; captured: {off:?}"
        );
    }

    /// Control: bridged INFO events were already visible (the bridge target
    /// prefix-matches a `laiath_engine=info` directive) — pins down that it
    /// was specifically the TRACE level that got clamped, and proves the fix
    /// did not regress the level that worked.
    #[test]
    fn bridged_info_events_remain_visible() {
        let out = bridged_event_output(
            "laiath_cache=trace,laiath_engine=info",
            RLogLevel::Info,
            "laiath_cache::radix",
            "kv_demote_host_promoted",
        );
        assert!(out.contains("kv_demote_host_promoted"), "captured: {out:?}");
    }

    /// End-to-end: feed a synthetic K-086 (deleted, no replacement -- see issue #1177) `block_free`-shaped event through
    /// `engine_log_sink` with a `MetricsLayer` mounted on a real
    /// `tracing_subscriber::registry()`, and assert the KV-block metrics
    /// counters move — the concrete regression test for the load-bearing
    /// metrics-fidelity constraint (typed `ref_count_before` + target
    /// identification must survive the bridge).
    #[test]
    fn engine_log_sink_preserves_k086_metrics_fidelity() {
        let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
        let layer = crate::metrics_layer::MetricsLayer::new(metrics.clone())
            .with_filter(crate::metrics_layer::k086_targets_filter());
        let subscriber = tracing_subscriber::registry().with(layer);

        let before_free = metrics.kv_block_free_total();
        let before_reclaim = metrics.kv_block_reclaim_total();

        tracing::subscriber::with_default(subscriber, || {
            let fields = vec![
                RLogField {
                    name: "event".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::Str("block_free".into())),
                },
                RLogField {
                    name: "ref_count_before".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::U64(1)),
                },
            ];
            // TRACE-level event: pass an explicit `RUST_LOG=…=trace`-shaped
            // filter, since the real-target filter now drops bridged TRACE
            // events unless `RUST_LOG` asks for them.
            sink_with_filter(
                &bridge_filter_from(Some("laiath_cache=trace")),
                RLogLevel::Trace,
                RStr::from("laiath_cache::memory"),
                RStr::from("block freed"),
                RSlice::from(fields.as_slice()),
            );
        });

        assert_eq!(
            metrics.kv_block_free_total(),
            before_free + 1,
            "kv_block_free_total must increment after bridging a block_free event"
        );
        assert_eq!(
            metrics.kv_block_reclaim_total(),
            before_reclaim + 1,
            "kv_block_reclaim_total must increment when ref_count_before == 1 \
             (typed field must survive the bridge, not just a formatted string)"
        );
    }

    /// A non-K-086 (deleted, no replacement -- see issue #1177) target must NOT be picked up by `MetricsLayer` even
    /// though it shares the fixed bridge target — proves the `real_target`
    /// discriminator (not the literal `target`) gates the match.
    #[test]
    fn engine_log_sink_does_not_leak_into_metrics_for_other_targets() {
        let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
        let layer = crate::metrics_layer::MetricsLayer::new(metrics.clone())
            .with_filter(crate::metrics_layer::k086_targets_filter());
        let subscriber = tracing_subscriber::registry().with(layer);

        let before_alloc = metrics.kv_block_alloc_total();

        tracing::subscriber::with_default(subscriber, || {
            let fields = vec![RLogField {
                name: "event".into(),
                value: NonExhaustive::new(RLogFieldValueVariant::Str("block_alloc".into())),
            }];
            engine_log_sink(
                RLogLevel::Info,
                RStr::from("laiath_engine::state"),
                RStr::from("radix prefix-cache disabled for this request"),
                RSlice::from(fields.as_slice()),
            );
        });

        assert_eq!(
            metrics.kv_block_alloc_total(),
            before_alloc,
            "an event whose real_target is NOT laiath_cache::memory must not be \
             mistaken for a K-086 (deleted, no replacement -- see issue #1177) event"
        );
    }

    /// End-to-end: a synthetic `mtp_batched_verify_wall` event (the real
    /// decode-batching producer, `laiath-engine/src/state.rs` right before
    /// `batched_verify_n_sessions_m`) must survive the bridge with its
    /// `batch_size` field intact and update `ServerMetrics`'s decode
    /// counters — the regression test for the fix that found `batch_size`
    /// was previously only baked into the human-readable `rendered` text,
    /// never forwarded as a typed field `MetricsLayer` could read.
    #[test]
    fn engine_log_sink_forwards_decode_batch_size() {
        let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
        let layer = crate::metrics_layer::MetricsLayer::new(metrics.clone())
            .with_filter(crate::metrics_layer::k086_targets_filter());
        let subscriber = tracing_subscriber::registry().with(layer);

        let before_total = metrics.decode_steps_total();
        let before_solo = metrics.decode_steps_solo();
        let before_sum = metrics.decode_batch_size_sum();

        tracing::subscriber::with_default(subscriber, || {
            let fields = vec![
                RLogField {
                    name: "event".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::Str(
                        "mtp_batched_verify_wall".into(),
                    )),
                },
                RLogField {
                    name: "batch_size".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::U64(3)),
                },
            ];
            engine_log_sink(
                RLogLevel::Info,
                RStr::from("laiath_engine::state"),
                RStr::from("mtp verify batch"),
                RSlice::from(fields.as_slice()),
            );
        });

        assert_eq!(metrics.decode_steps_total(), before_total + 1);
        assert_eq!(
            metrics.decode_steps_solo(),
            before_solo,
            "batch_size=3 must NOT be counted as a solo decode step"
        );
        assert_eq!(
            metrics.decode_batch_size_sum(),
            before_sum + 3,
            "batch_size must survive the bridge as a typed field, not just \
             appear in the rendered text tail"
        );
    }

    /// Same bridge-fidelity check for `prefill_chunk_wall`'s
    /// `was_radix_replay` (bool) and `n_prefilled` (u64) fields.
    #[test]
    fn engine_log_sink_forwards_prefill_chunk_fields() {
        let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
        let layer = crate::metrics_layer::MetricsLayer::new(metrics.clone())
            .with_filter(crate::metrics_layer::k086_targets_filter());
        let subscriber = tracing_subscriber::registry().with(layer);

        let before_replay_events = metrics.prefill_radix_replay_events();
        let before_replay_tokens = metrics.prefill_radix_replay_tokens();
        let before_normal_events = metrics.prefill_normal_chunk_events();

        tracing::subscriber::with_default(subscriber, || {
            let fields = vec![
                RLogField {
                    name: "event".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::Str(
                        "prefill_chunk_wall".into(),
                    )),
                },
                RLogField {
                    name: "was_radix_replay".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::Bool(true)),
                },
                RLogField {
                    name: "n_prefilled".into(),
                    value: NonExhaustive::new(RLogFieldValueVariant::U64(34657)),
                },
            ];
            engine_log_sink(
                RLogLevel::Info,
                RStr::from("laiath_engine::state"),
                RStr::from("prefill chunk"),
                RSlice::from(fields.as_slice()),
            );
        });

        assert_eq!(
            metrics.prefill_radix_replay_events(),
            before_replay_events + 1,
            "was_radix_replay=true must be counted as a replay, not a normal chunk"
        );
        assert_eq!(
            metrics.prefill_radix_replay_tokens(),
            before_replay_tokens + 34657,
            "n_prefilled must survive the bridge as a typed u64 field"
        );
        assert_eq!(
            metrics.prefill_normal_chunk_events(),
            before_normal_events,
            "a radix-replay event must not also be counted as a normal chunk"
        );
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use abi_stable::nonexhaustive_enum::NonExhaustive;
    use std::io;
    use std::sync::{Arc, Mutex};
    use tracing_subscriber::layer::SubscriberExt;

    #[derive(Clone, Default)]
    struct Wp28m2Capture(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Wp28m2Capture {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Wp28m2Capture {
        type Writer = Wp28m2Capture;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    fn wp28m2_field(name: &str, v: RLogFieldValueVariant) -> RLogField {
        RLogField { name: name.into(), value: NonExhaustive::new(v) }
    }

    /// Run the sink with the given filter and fields under a plain fmt subscriber; return the captured text.
    fn wp28m2_run(filter: &Targets, level: RLogLevel, target: &str, fields: Vec<RLogField>) -> String {
        let cap = Wp28m2Capture::default();
        let subscriber = tracing_subscriber::registry()
            .with(tracing_subscriber::fmt::layer().with_ansi(false).with_writer(cap.clone()));
        tracing::subscriber::with_default(subscriber, || {
            sink_with_filter(filter, level, RStr::from(target), RStr::from("msg body"), RSlice::from(fields.as_slice()));
        });
        String::from_utf8(cap.0.lock().unwrap().clone()).unwrap()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_sink_emits_at_every_level() {
        let all = Targets::new().with_default(Level::TRACE);
        for (lvl, name) in [
            (RLogLevel::Error, "ERROR"),
            (RLogLevel::Warn, "WARN"),
            (RLogLevel::Info, "INFO"),
            (RLogLevel::Debug, "DEBUG"),
            (RLogLevel::Trace, "TRACE"),
        ] {
            let out = wp28m2_run(&all, lvl, "laiath_engine::x", vec![]);
            assert!(out.contains(name), "{name} missing in {out}");
            assert!(out.contains("msg body"));
            assert!(out.contains("real_target=\"laiath_engine::x\""), "{out}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_sink_filter_drops_below_level() {
        let warn_only = Targets::new().with_default(Level::WARN);
        assert_eq!(wp28m2_run(&warn_only, RLogLevel::Info, "t", vec![]), "");
        assert!(!wp28m2_run(&warn_only, RLogLevel::Error, "t", vec![]).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_sink_renders_every_field_value_kind() {
        let all = Targets::new().with_default(Level::TRACE);
        let fields = vec![
            wp28m2_field("flag", RLogFieldValueVariant::Bool(true)),
            wp28m2_field("neg", RLogFieldValueVariant::I64(-3)),
            wp28m2_field("count", RLogFieldValueVariant::U64(7)),
            wp28m2_field("ratio", RLogFieldValueVariant::F64(1.5)),
            wp28m2_field("word", RLogFieldValueVariant::Str("hello".into())),
        ];
        let out = wp28m2_run(&all, RLogLevel::Info, "t", fields);
        assert!(out.contains("fields=\"flag=true neg=-3 count=7 ratio=1.5 word=hello\""), "{out}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_sink_typed_fields_from_signed_and_mistyped_values() {
        let all = Targets::new().with_default(Level::TRACE);
        // non-negative I64 is accepted for the u64 fields, a negative one falls back to 0
        let out = wp28m2_run(
            &all,
            RLogLevel::Info,
            "t",
            vec![
                wp28m2_field("ref_count_before", RLogFieldValueVariant::I64(9)),
                wp28m2_field("batch_size", RLogFieldValueVariant::I64(4)),
                wp28m2_field("n_prefilled", RLogFieldValueVariant::I64(-1)),
                wp28m2_field("hit", RLogFieldValueVariant::Bool(true)),
                wp28m2_field("was_radix_replay", RLogFieldValueVariant::Bool(true)),
                wp28m2_field("event", RLogFieldValueVariant::Str("ev1".into())),
            ],
        );
        assert!(out.contains("ref_count_before=9"), "{out}");
        assert!(out.contains("batch_size=4"), "{out}");
        assert!(out.contains("n_prefilled=0"), "{out}");
        assert!(out.contains("hit=true"), "{out}");
        assert!(out.contains("was_radix_replay=true"), "{out}");
        assert!(out.contains("event=\"ev1\""), "{out}");
        // the same names with the wrong value type fall back to the defaults
        let out = wp28m2_run(
            &all,
            RLogLevel::Info,
            "t",
            vec![
                wp28m2_field("ref_count_before", RLogFieldValueVariant::Str("5".into())),
                wp28m2_field("batch_size", RLogFieldValueVariant::Bool(true)),
                wp28m2_field("n_prefilled", RLogFieldValueVariant::F64(2.0)),
                wp28m2_field("hit", RLogFieldValueVariant::U64(1)),
                wp28m2_field("was_radix_replay", RLogFieldValueVariant::U64(1)),
                wp28m2_field("event", RLogFieldValueVariant::U64(1)),
            ],
        );
        assert!(out.contains("ref_count_before=0"), "{out}");
        assert!(out.contains("batch_size=0"), "{out}");
        assert!(out.contains("n_prefilled=0"), "{out}");
        assert!(out.contains("hit=false"), "{out}");
        assert!(out.contains("was_radix_replay=false"), "{out}");
        assert!(out.contains("event=\"\""), "{out}");
    }
}
