// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `ForwardingSubscriber` — the engine cdylib's LOCAL `tracing::Subscriber`
//! that forwards every event as plain data through an `extern "C"` callback
//! to the host process, instead of the (proven unsound) v0.18 approach of
//! transplanting the host's `tracing::Dispatch` handle across the FFI.
//!
//! See `laiath_engine_abi::root::EngineRoot::engine_set_log_callback` for
//! the full root-cause rationale and `laiath-api::log_sink` for the
//! host-side re-emission consumer.
//!
//! ## No span support
//!
//! Zero `tracing::info_span!`/`#[instrument]`/`Span::current` usage exists
//! across `laiath-engine`/`laiath-engine-base`/`laiath-model`/`laiath-cache`
//! (confirmed via grep before writing this module) — the crate's own
//! "spans" concept (e.g. `laiath-kernels/src/trace.rs` `trace_span!`) is an
//! unrelated Chrome-trace mechanism, not `tracing` spans. Flat events-only
//! is therefore correct for v1; the span methods below are no-op stubs.
//!
//! ## Filtering
//!
//! `enabled()` always returns `true` — filtering is left entirely to the
//! host side, avoiding double-filtering surprises. Note the host decides in
//! `laiath-api::log_sink` (which re-parses `RUST_LOG` into a `Targets`
//! matcher and applies it to the REAL engine-side target), NOT in the host's
//! global `EnvFilter`: the bridge rewrites every event's target to the fixed
//! `laiath_engine_bridge`, so the global `EnvFilter` can no longer see which
//! engine-side crate/module an event came from.
//! This crosses the FFI for every event including the TRACE-level
//! `block_alloc`/`block_free` K-086 (deleted, no replacement, issue #1177) hot-path events; if that FFI-call
//! overhead becomes a measured problem, a v2 could pass the host's
//! configured max level across at registration time and filter locally
//! before crossing the boundary. Deferred for v1 per the design doc.

use std::sync::OnceLock;

use abi_stable::nonexhaustive_enum::NonExhaustive;
use abi_stable::std_types::{RSlice, RStr};
use laiath_engine_abi::{RLogField, RLogFieldValueVariant, RLogLevel, REngineLogCallback};
use tracing::field::{Field, Visit};
use tracing::span;

/// Process-global callback registered via `engine_set_log_callback`. Set
/// once at startup, read on every subsequent tracing event.
static LOG_CALLBACK: OnceLock<REngineLogCallback> = OnceLock::new();

/// Register the host's log callback. Idempotent-ish: a second call is
/// silently ignored (the `OnceLock` keeps the first registration), matching
/// the "called once at startup" calling discipline documented on the ABI
/// verb.
pub fn set_callback(cb: REngineLogCallback) {
    let _ = LOG_CALLBACK.set(cb);
}

/// Install [`ForwardingSubscriber`] as this cdylib's global `tracing`
/// dispatcher. Safe to call multiple times — `set_global_default` failing
/// on a second call is non-fatal (mirrors the old dispatch-transplant
/// code's `let _ =` discard).
pub fn install_subscriber() {
    let _ = tracing::dispatcher::set_global_default(tracing::Dispatch::new(
        ForwardingSubscriber,
    ));
}

/// A `tracing::Subscriber` that forwards every event to the host process
/// via the registered [`REngineLogCallback`], and does nothing for spans
/// (no span support needed — see module docs).
pub struct ForwardingSubscriber;

impl tracing::Subscriber for ForwardingSubscriber {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        // Filtering is delegated entirely to the host's EnvFilter; see
        // module docs for the rationale and the v2 deferral note.
        true
    }

    fn new_span(&self, _span: &span::Attributes<'_>) -> span::Id {
        // No span support (v1) — return a dummy, never-reused id.
        span::Id::from_u64(1)
    }

    fn record(&self, _span: &span::Id, _values: &span::Record<'_>) {}

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let Some(cb) = LOG_CALLBACK.get() else {
            // No host callback registered (e.g. running standalone tests,
            // or `engine_set_log_callback` was never called) — drop.
            return;
        };

        let metadata = event.metadata();
        let level = match *metadata.level() {
            tracing::Level::ERROR => RLogLevel::Error,
            tracing::Level::WARN => RLogLevel::Warn,
            tracing::Level::INFO => RLogLevel::Info,
            tracing::Level::DEBUG => RLogLevel::Debug,
            tracing::Level::TRACE => RLogLevel::Trace,
        };
        let target = metadata.target();

        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);

        let message = visitor.message.unwrap_or_default();
        let fields: Vec<RLogField> = visitor.fields;

        (cb.callback)(
            level,
            RStr::from(target),
            RStr::from(message.as_str()),
            RSlice::from(fields.as_slice()),
        );
    }

    fn enter(&self, _span: &span::Id) {}

    fn exit(&self, _span: &span::Id) {}
}

/// Field visitor that extracts the implicit `message` field (the macro's
/// trailing format-string argument, when present) separately from every
/// other field, preserving typed values for the latter — mirrors
/// `crates/laiath-api/src/metrics_layer.rs`'s `K086Visitor` pattern, but
/// generic over every field rather than two hardcoded names (this bridge
/// forwards ALL fields, not just the K-086 (deleted, no replacement, issue #1177) ones; `MetricsLayer` re-derives
/// its own typed lookup host-side from the forwarded `RLogField`s).
#[derive(Default)]
struct FieldVisitor {
    message: Option<String>,
    fields: Vec<RLogField>,
}

impl FieldVisitor {
    fn push(&mut self, name: &'static str, value: RLogFieldValueVariant) {
        self.fields.push(RLogField {
            name: name.into(),
            value: NonExhaustive::new(value),
        });
    }
}

impl Visit for FieldVisitor {
    fn record_bool(&mut self, field: &Field, value: bool) {
        self.push(field.name(), RLogFieldValueVariant::Bool(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.push(field.name(), RLogFieldValueVariant::I64(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.push(field.name(), RLogFieldValueVariant::U64(value));
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.push(field.name(), RLogFieldValueVariant::F64(value));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
            return;
        }
        self.push(field.name(), RLogFieldValueVariant::Str(value.into()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        // The macro's trailing format-string argument (e.g.
        // `tracing::info!(event = "x", "human message {y}")`) arrives here
        // as the implicit `"message"` field via `fmt::Arguments`'s `Debug`
        // impl (which just renders the already-formatted text, so no extra
        // quoting to strip — unlike `MetricsLayer::K086Visitor`'s `event`
        // fallback, which strips `&str`'s `Debug` quoting).
        if field.name() == "message" {
            self.message = Some(format!("{value:?}"));
            return;
        }
        self.push(
            field.name(),
            RLogFieldValueVariant::Str(format!("{value:?}").into()),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Debug, Clone, PartialEq)]
    enum TestValue {
        Bool(bool),
        I64(i64),
        U64(u64),
        F64(f64),
        Str(String),
    }

    #[derive(Debug, Clone, PartialEq)]
    struct Captured {
        level: u8,
        target: String,
        message: String,
        fields: Vec<(String, TestValue)>,
    }

    static CAPTURED: Mutex<Vec<Captured>> = Mutex::new(Vec::new());

    extern "C" fn test_callback(
        level: RLogLevel,
        target: RStr<'_>,
        message: RStr<'_>,
        fields: RSlice<'_, RLogField>,
    ) {
        let owned_fields = fields
            .iter()
            .map(|f| {
                let name = f.name.as_str().to_string();
                let value = match f.value.as_enum() {
                    Ok(v) => match v {
                        RLogFieldValueVariant::Bool(b) => TestValue::Bool(*b),
                        RLogFieldValueVariant::I64(i) => TestValue::I64(*i),
                        RLogFieldValueVariant::U64(u) => TestValue::U64(*u),
                        RLogFieldValueVariant::F64(fl) => TestValue::F64(*fl),
                        RLogFieldValueVariant::Str(s) => TestValue::Str(s.as_str().to_string()),
                        _ => TestValue::Str("<unknown-variant>".to_string()),
                    },
                    Err(_) => TestValue::Str("<non-exhaustive>".to_string()),
                };
                (name, value)
            })
            .collect();
        CAPTURED.lock().unwrap().push(Captured {
            level: level as u8,
            target: target.as_str().to_string(),
            message: message.as_str().to_string(),
            fields: owned_fields,
        });
    }

    /// Fires a real event through a real `ForwardingSubscriber` (scoped via
    /// `tracing::subscriber::with_default`, not the process-global
    /// dispatcher, so this test is independent of other tests / the
    /// `install_subscriber` global) and asserts level/target/typed-fields
    /// all arrive correctly — in particular that a `u64` field arrives as
    /// `TestValue::U64(..)`, not stringified.
    #[test]
    fn forwards_level_target_and_typed_fields() {
        CAPTURED.lock().unwrap().clear();
        set_callback(REngineLogCallback {
            callback: test_callback,
        });

        tracing::subscriber::with_default(ForwardingSubscriber, || {
            tracing::info!(
                target: "some::target",
                event = "radix_disabled",
                reason = "x",
                n = 3u64,
                "radix prefix-cache disabled for this request",
            );
        });

        let captured = CAPTURED.lock().unwrap();
        let entry = captured
            .iter()
            .find(|c| c.target == "some::target")
            .expect("event with target \"some::target\" was forwarded");

        assert_eq!(entry.level, RLogLevel::Info as u8);
        assert_eq!(entry.message, "radix prefix-cache disabled for this request");
        assert!(
            entry.fields.contains(&("event".to_string(), TestValue::Str("radix_disabled".to_string()))),
            "fields: {:?}",
            entry.fields,
        );
        assert!(
            entry.fields.contains(&("reason".to_string(), TestValue::Str("x".to_string()))),
            "fields: {:?}",
            entry.fields,
        );
        assert!(
            entry.fields.contains(&("n".to_string(), TestValue::U64(3))),
            "n must arrive as a typed U64(3), not a stringified value — fields: {:?}",
            entry.fields,
        );
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Local subscriber (no process global, no `LOG_CALLBACK`): runs the real
    /// `FieldVisitor` over each event and records the typed i64 fields.
    struct Probe {
        i64s: Arc<Mutex<Vec<(String, i64)>>>,
    }

    impl tracing::Subscriber for Probe {
        fn enabled(&self, _m: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _s: &span::Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }
        fn record(&self, _s: &span::Id, _v: &span::Record<'_>) {}
        fn record_follows_from(&self, _s: &span::Id, _f: &span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut v = FieldVisitor::default();
            event.record(&mut v);
            let mut out = self.i64s.lock().unwrap();
            for f in &v.fields {
                if let Ok(RLogFieldValueVariant::I64(i)) = f.value.as_enum() {
                    out.push((f.name.as_str().to_string(), *i));
                }
            }
        }
        fn enter(&self, _s: &span::Id) {}
        fn exit(&self, _s: &span::Id) {}
    }

    /// Span stubs of `ForwardingSubscriber` are no-ops that return the fixed
    /// id 1 (value fixed by construction, log_bridge.rs:78).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25a_forwarding_subscriber_span_stubs_fixed_id() {
        tracing::subscriber::with_default(ForwardingSubscriber, || {
            let a = tracing::info_span!("wp25a_a", x = tracing::field::Empty);
            let b = tracing::info_span!("wp25a_b");
            a.record("x", 5i64);
            a.follows_from(&b);
            drop(a.enter());
            assert_eq!(a.id(), Some(span::Id::from_u64(1)));
            assert_eq!(b.id(), Some(span::Id::from_u64(1)));
        });
    }

    /// `FieldVisitor::record_i64` yields a typed `I64` field (not stringified).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp25a_field_visitor_records_i64_typed() {
        let i64s = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(Probe { i64s: i64s.clone() }, || {
            tracing::info!(neg = -5i64, "wp25a i64 event");
        });
        let got = i64s.lock().unwrap();
        assert_eq!(*got, vec![("neg".to_string(), -5i64)]);
    }
}
