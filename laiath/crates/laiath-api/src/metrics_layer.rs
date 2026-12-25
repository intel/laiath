// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `MetricsLayer` — `tracing_subscriber::Layer` that aggregates K-086 (deleted, no replacement, issue #1177)
//! `block_alloc` / `block_free` events into [`ServerMetrics`] counters.
//!
//! ## What it observes
//!
//! The K-086 (deleted, no replacement, issue #1177) producer at `laiath-cache/src/memory.rs:121-126,174-180`
//! emits `tracing::trace!` events with `target = "laiath_cache::memory"`
//! and one of two `event` field values:
//!
//! - `block_alloc` — emitted on every `BlockPool::alloc`. Increments
//!   `ServerMetrics::kv_block_alloc_total`.
//! - `block_free` with field `ref_count_before: u32` — emitted on every
//!   `BlockPool::free`. Increments `kv_block_free_total`; also increments
//!   `kv_block_reclaim_total` when `ref_count_before == 1` (the block
//!   actually returned to the pool's free list).
//!
//! ## Filter contract
//!
//! K-086 (deleted, no replacement, issue #1177) events are `TRACE`. The default global `EnvFilter` derived from
//! `RUST_LOG=info` would drop them, so `with_k086_filter` wraps this
//! layer in a per-layer `Targets` filter that opens the level for
//! `laiath_cache::memory` to `TRACE` regardless of the global filter.
//!
//! The layer itself also performs an O(1) metadata target check inside
//! `enabled` / `on_event` so that, when mounted without the helper
//! filter, it still bails cheaply on every non-K-086 (deleted, no replacement, issue #1177) event (it never
//! allocates a visitor for events it does not care about).
//!
//! ## Engine-cdylib bridge fallback (`real_target`)
//!
//! K-086 (deleted, no replacement, issue #1177) events originating INSIDE the engine cdylib
//! (`laiath-cache/src/memory.rs`, statically linked into
//! `laiath_engine_*.dll`) cannot cross the FFI with their real
//! `target()` intact without leaking metadata per event (see
//! `laiath-api::log_sink` module docs for the full investigation). The
//! bridge (`log_sink::engine_log_sink`) instead re-emits with a literal
//! `target = "laiath_engine_bridge"` and carries the real target on a
//! `real_target` field. `enabled` / `on_event` below therefore ALSO match
//! when `metadata.target() == log_sink::BRIDGE_TARGET` and the event's
//! `real_target` field equals [`K086_TARGET`], preserving the metrics
//! fidelity constraint end-to-end.

use std::sync::Arc;

use tracing::field::{Field, Visit};
use tracing::{Event, Metadata, Subscriber};
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::LookupSpan;

use crate::metrics::ServerMetrics;

/// Target string emitted by `BlockPool::alloc` / `free` via
/// `module_path!()`. The K-086 (deleted, no replacement, issue #1177) producer lives in the `memory` module of
/// the `laiath_cache` crate.
const K086_TARGET: &str = "laiath_cache::memory";

/// Build the per-layer `Targets` filter that opens TRACE for the K-086 (deleted, no replacement, issue #1177)
/// producer's target. Designed to be paired with [`MetricsLayer`] via
/// `MetricsLayer::new(m).with_filter(k086_targets_filter())`. Exposed
/// as a free function (rather than as a method on `MetricsLayer`) so
/// the resulting `Filter<S>`'s subscriber-type parameter is inferred
/// at the call site against the full layered stack rather than fixed
/// when the layer itself is built.
pub fn k086_targets_filter() -> Targets {
    Targets::new()
        .with_target(K086_TARGET, tracing::Level::TRACE)
        .with_target(crate::log_sink::BRIDGE_TARGET, tracing::Level::TRACE)
}

/// A `tracing_subscriber::Layer` that mirrors K-086 (deleted, no replacement, issue #1177) KV-block audit
/// events into [`ServerMetrics`].
///
/// Mount it on the global subscriber via `with_k086_filter` so that the
/// layer-local `Targets` filter forces TRACE for `laiath_cache::memory`
/// without disturbing the rest of the process's log levels.
pub struct MetricsLayer {
    metrics: Arc<ServerMetrics>,
}

impl MetricsLayer {
    /// Construct a new layer feeding `metrics`.
    ///
    /// Mount it on the global subscriber paired with
    /// [`k086_targets_filter`] so the TRACE-level K-086 (deleted, no replacement, issue #1177) events are
    /// observed even when `RUST_LOG=info`:
    ///
    /// ```ignore
    /// use tracing_subscriber::prelude::*;
    /// let layer = MetricsLayer::new(metrics)
    ///     .with_filter(crate::metrics_layer::k086_targets_filter());
    /// tracing_subscriber::registry()
    ///     .with(env_filter)
    ///     .with(fmt_layer)
    ///     .with(layer)
    ///     .init();
    /// ```
    pub fn new(metrics: Arc<ServerMetrics>) -> Self {
        Self { metrics }
    }
}

/// Field visitor that extracts `event: &str` and `ref_count_before: u64`
/// from a K-086 (deleted, no replacement, issue #1177) event payload, plus
/// the decode-batching / prefill-chunk fields (`batch_size`,
/// `was_radix_replay`, `n_prefilled`) added for the multi-session
/// concurrency investigation (see the counters' doc comments in
/// `metrics.rs`). Only the fields we care about; all others are skipped
/// via the no-op default `Visit` impl.
#[derive(Default)]
struct K086Visitor {
    event: Option<String>,
    ref_count_before: Option<u64>,
    /// Set only on bridged events (see module docs) — the engine-side
    /// `target()` before it was rewritten to `log_sink::BRIDGE_TARGET`.
    real_target: Option<String>,
    /// `mtp_batched_verify_wall` / `decode_batch_wall`: number of sessions
    /// co-batched into this decode step.
    batch_size: Option<u64>,
    /// `prefill_chunk_wall`: whether this was a warm-radix-hit single-shot
    /// replay (`true`) or a normal chunked-prefill step (`false`).
    was_radix_replay: Option<bool>,
    /// `prefill_chunk_wall`: tokens prefilled by this event (chunk size, or
    /// the full replayed length for a radix replay).
    n_prefilled: Option<u64>,
    /// Issue #1417 S9: `vit_cache_lookup`'s `hit` field — whether the
    /// Track-A process-level `VitOutputCache::get_or_reserve` consult hit.
    hit: Option<bool>,
}

impl Visit for K086Visitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "event" {
            self.event = Some(value.to_string());
        } else if field.name() == "real_target" {
            self.real_target = Some(value.to_string());
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "ref_count_before" => self.ref_count_before = Some(value),
            "batch_size" => self.batch_size = Some(value),
            "n_prefilled" => self.n_prefilled = Some(value),
            _ => {}
        }
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        // The producer types `ref_count_before` as `u32`; under
        // `tracing::trace!(..., ref_count_before = prev, ...)` the
        // serializer routes through `record_u64`. Cover the signed
        // path defensively in case a caller logs as `i32`/`i64`.
        if field.name() == "ref_count_before" && value >= 0 {
            self.ref_count_before = Some(value as u64);
        }
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        if field.name() == "was_radix_replay" {
            self.was_radix_replay = Some(value);
        } else if field.name() == "hit" {
            self.hit = Some(value);
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        // `event` is a `&'static str` in the producer; tracing routes
        // it through `record_str`. The fallback handles the case where
        // a future caller uses `event = format!(...)` — the field would
        // arrive via Debug. Strip the surrounding quotes added by the
        // Debug impl of `&str`.
        if field.name() == "event" && self.event.is_none() {
            let s = format!("{value:?}");
            let trimmed = s.trim_matches('"').to_string();
            self.event = Some(trimmed);
        }
    }
}

impl<S> Layer<S> for MetricsLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn enabled(&self, metadata: &Metadata<'_>, _ctx: Context<'_, S>) -> bool {
        // Cheap O(1) target gate: anything that is not the K-086 (deleted, no replacement, issue #1177) producer
        // (in-process OR bridged from the engine cdylib, see module docs)
        // is dropped before we allocate the visitor. The outer `Targets`
        // filter (when applied via `with_k086_filter`) already guarantees
        // this in practice, but being defensive here keeps the layer
        // correct when mounted without the helper.
        let target = metadata.target();
        target == K086_TARGET || target == crate::log_sink::BRIDGE_TARGET
    }

    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        // Belt-and-braces: same target check as `enabled`. Some
        // subscribers may call `on_event` without consulting `enabled`
        // (e.g. when a `Filter` is composed externally), so we re-check.
        let target = event.metadata().target();
        if target != K086_TARGET && target != crate::log_sink::BRIDGE_TARGET {
            return;
        }
        let mut visitor = K086Visitor::default();
        event.record(&mut visitor);

        // Decode-batching / prefill-radix-replay events (see doc comments
        // on the counters in `metrics.rs`). These originate from
        // `laiath-engine/src/state.rs`, NOT from the K-086 producer, so
        // they do not carry `real_target == K086_TARGET` — dispatch on
        // event name first, before the K-086-specific real_target gate
        // below applies to `block_alloc`/`block_free`.
        match visitor.event.as_deref() {
            Some("mtp_batched_verify_wall") | Some("decode_batch_wall") => {
                if let Some(batch_size) = visitor.batch_size {
                    self.metrics.record_decode_batch(batch_size);
                }
                return;
            }
            Some("prefill_chunk_wall") => {
                if let Some(n_prefilled) = visitor.n_prefilled {
                    self.metrics.record_prefill_chunk(
                        visitor.was_radix_replay.unwrap_or(false),
                        n_prefilled,
                    );
                }
                return;
            }
            // Issue #1417 S9: Track-A ViT-output-cache consult (see
            // `pending_vits_for_images` in `laiath-engine/src/state.rs`).
            Some("vit_cache_lookup") => {
                if let Some(hit) = visitor.hit {
                    self.metrics.record_vit_cache_lookup(hit);
                }
                return;
            }
            // Issue #1417 S9: Track B S6 observability event — a radix-hit
            // replay window would have landed mid an image's synthetic-id
            // segment. No extra fields needed; every occurrence counts.
            Some("radix_image_guard_fired") => {
                self.metrics.record_radix_image_guard_fired();
                return;
            }
            _ => {}
        }

        // Bridged event: the literal target is the fixed bridge target, so
        // the REAL origin must match K086_TARGET via the `real_target`
        // field instead (see module docs on the bridge fallback).
        if target == crate::log_sink::BRIDGE_TARGET
            && visitor.real_target.as_deref() != Some(K086_TARGET)
        {
            return;
        }
        match visitor.event.as_deref() {
            Some("block_alloc") => self.metrics.record_kv_block_alloc(),
            Some("block_free") => {
                // Default to 0 if a future caller omits the field — that
                // is documented as "decrement of a shared block" rather
                // than a reclaim, so we use `0` (not `1`) to avoid
                // accidentally counting orphan events as reclaims.
                let rcb = visitor.ref_count_before.unwrap_or(0);
                self.metrics.record_kv_block_free(rcb);
            }
            _ => {
                // Some other event on the same target — ignore.
            }
        }
    }
}


#[cfg(test)]
mod cov_tests {
    use super::*;
    use tracing_subscriber::layer::SubscriberExt;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24d1_record_i64_ref_count_before_sets_reclaim() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let subscriber = tracing_subscriber::registry().with(MetricsLayer::new(metrics.clone()));
        tracing::subscriber::with_default(subscriber, || {
            // i64-typed field routes through `record_i64`: positive value is taken (1 => reclaim).
            tracing::trace!(target: "laiath_cache::memory", event = "block_free", ref_count_before = 1i64);
            // Negative value is ignored, so the block_free defaults to ref_count_before 0 (no reclaim).
            tracing::trace!(target: "laiath_cache::memory", event = "block_free", ref_count_before = -5i64);
        });
        assert_eq!(metrics.kv_block_free_total(), 2);
        assert_eq!(metrics.kv_block_reclaim_total(), 1);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use tracing_subscriber::layer::SubscriberExt;

    fn wp28m2_with_layer(f: impl FnOnce()) -> Arc<ServerMetrics> {
        let metrics = Arc::new(ServerMetrics::new(None));
        let subscriber = tracing_subscriber::registry().with(MetricsLayer::new(metrics.clone()));
        tracing::subscriber::with_default(subscriber, f);
        metrics
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_decode_batch_events_need_batch_size() {
        let m = wp28m2_with_layer(|| {
            tracing::trace!(target: "laiath_engine_bridge", event = "decode_batch_wall", batch_size = 3u64);
            tracing::trace!(target: "laiath_engine_bridge", event = "mtp_batched_verify_wall", batch_size = 1u64);
            // no batch_size field: the event is consumed and counts nothing
            tracing::trace!(target: "laiath_engine_bridge", event = "decode_batch_wall");
        });
        assert_eq!(m.decode_steps_total(), 2);
        assert_eq!(m.decode_batch_size_sum(), 4);
        assert_eq!(m.decode_steps_solo(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_prefill_chunk_events_default_and_missing_fields() {
        let m = wp28m2_with_layer(|| {
            // was_radix_replay absent: counted as a normal chunk
            tracing::trace!(target: "laiath_engine_bridge", event = "prefill_chunk_wall", n_prefilled = 128u64);
            tracing::trace!(
                target: "laiath_engine_bridge", event = "prefill_chunk_wall",
                n_prefilled = 40u64, was_radix_replay = true
            );
            // n_prefilled absent: nothing is counted
            tracing::trace!(target: "laiath_engine_bridge", event = "prefill_chunk_wall", was_radix_replay = true);
        });
        assert_eq!(m.prefill_normal_chunk_events(), 1);
        assert_eq!(m.prefill_normal_chunk_tokens(), 128);
        assert_eq!(m.prefill_radix_replay_events(), 1);
        assert_eq!(m.prefill_radix_replay_tokens(), 40);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_vit_cache_and_radix_guard_events() {
        let m = wp28m2_with_layer(|| {
            tracing::trace!(target: "laiath_engine_bridge", event = "vit_cache_lookup", hit = true);
            tracing::trace!(target: "laiath_engine_bridge", event = "vit_cache_lookup", hit = false);
            tracing::trace!(target: "laiath_engine_bridge", event = "vit_cache_lookup", hit = false);
            // no hit field: nothing counted
            tracing::trace!(target: "laiath_engine_bridge", event = "vit_cache_lookup");
            tracing::trace!(target: "laiath_engine_bridge", event = "radix_image_guard_fired");
            tracing::trace!(target: "laiath_engine_bridge", event = "radix_image_guard_fired");
        });
        assert_eq!(m.vit_cache_hit_total(), 1);
        assert_eq!(m.vit_cache_miss_total(), 2);
        assert_eq!(m.radix_image_guard_fired_total(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_bridged_events_gate_on_real_target() {
        let m = wp28m2_with_layer(|| {
            // bridged from another crate: dropped
            tracing::trace!(target: "laiath_engine_bridge", real_target = "laiath_engine::other", event = "block_alloc");
            // bridge target without a real_target field: dropped
            tracing::trace!(target: "laiath_engine_bridge", event = "block_alloc");
            // bridged from the K-086 producer: counted
            tracing::trace!(target: "laiath_engine_bridge", real_target = "laiath_cache::memory", event = "block_alloc");
            // block_free without ref_count_before defaults to 0: a free but not a reclaim
            tracing::trace!(target: "laiath_cache::memory", event = "block_free");
            // unknown event on the producer target: ignored
            tracing::trace!(target: "laiath_cache::memory", event = "block_resize");
            // event delivered through Debug (record_debug) is parsed the same way
            tracing::trace!(target: "laiath_cache::memory", event = ?"block_alloc");
            // a non-event bool field on the producer target does not disturb the event
            tracing::trace!(target: "laiath_cache::memory", event = "block_alloc", unrelated = true);
        });
        assert_eq!(m.kv_block_alloc_total(), 3);
        assert_eq!(m.kv_block_free_total(), 1);
        assert_eq!(m.kv_block_reclaim_total(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28m2_unrelated_target_is_not_enabled() {
        let m = wp28m2_with_layer(|| {
            tracing::trace!(target: "some_other_crate", event = "block_alloc");
        });
        assert_eq!(m.kv_block_alloc_total(), 0);
    }
}
