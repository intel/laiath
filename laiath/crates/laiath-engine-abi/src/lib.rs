// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! laiath-engine-abi — stable ABI bridge between `laiath-api.exe` and
//! every `laiath_engine_*.dll`.
//!
//! This crate is intentionally minimal: it carries only the cross-FFI
//! type definitions and the `EngineRoot` RootModule trait. Computation
//! lives in `laiath-engine-base` (rlib, statically linked into each
//! engine cdylib). See:
//!
//! - `docs/architecture/authoritative-architecture.md` §3.10 "Engine DLL boundary" (added in same commit as α-5).
//! - DT-003 "laiath-engine-base rlib Static Duplication".
//! - `.laiath/tasks/05-02-api-engine-split/research-plan.md`
//!   (decisions D-1 .. D-8, ADR-1 / ADR-2 / ADR-3).
//!
//! ## Invariants
//!
//! - **Every public enum is `NonExhaustive<E>`-wrapped.** Adding a
//!   variant later is then a *minor* ABI bump (older binaries on the
//!   other side of the FFI fall through the default arm). Wrapping a
//!   bare enum after release is itself a major break, hence day-1
//!   adoption (ADR-2).
//! - **No allocator crossing.** `RVec` / `RString` / `RBoxError`
//!   carry their allocator vtable and are dropped on the side that
//!   allocated them. Engine implementations must NOT hand out borrowed
//!   slices that outlive the call.
//! - **Every FFI export wraps `catch_engine_panic`** (see
//!   [`root::catch_engine_panic`]). A panic becomes
//!   `EngineError { kind: EngineInternal, .. }`; aborting the process
//!   is forbidden.
//!
//! ## Naming convention
//!
//! For every public non-exhaustive enum the inner `#[repr(u8)]` enum
//! carries the suffix `Variant` (e.g. `RRoleVariant`); the public
//! alias drops the suffix and wraps it in `NonExhaustiveFor<...>`
//! (e.g. `pub type RRole = NonExhaustiveFor<RRoleVariant>`). API and
//! engine code SHOULD construct values via the auto-generated
//! `Foo_NE(..)` constructors emitted by `#[sabi(with_constructor)]`,
//! or `NonExhaustive::new(FooVariant::Bar)` for the manual form.
//!
//! Currently α-2 lands the type set; the `EngineRoot` RootModule
//! trait + FFI exports land in α-3 (see `mod root`).

#![forbid(unsafe_op_in_unsafe_fn)]
#![deny(rust_2018_idioms)]
// `abi_stable_derive` v0.11 expands `#[derive(StableAbi)]` into an
// anonymous-const block whose generated `impl InterfaceType` for the
// per-enum `*_Interface` storage types lives nested inside that const.
// Rust 1.84 flags those as `non_local_definitions`. The fix is in
// `abi_stable_derive` itself; until we upgrade that workspace dep we
// suppress at the crate level — every public enum here uses
// `WithNonExhaustive` so every one of them generates this pattern.
#![allow(non_local_definitions)]

use abi_stable::{
    nonexhaustive_enum::NonExhaustiveFor,
    std_types::{RBoxError, ROption, RSlice, RStr, RString, RVec},
    StableAbi,
};

/// ABI semantic version surfaced through `EngineRootRef::VERSION_STRINGS`
/// at load time (D-6, ADR-2). Decoupled from `CARGO_PKG_VERSION` so that
/// the surface version moves only when the ABI surface itself moves.
/// Bumped by the rules in research-plan.md §2.2.
///
/// Keep this string in lockstep with `root::EngineRootRef`'s
/// `VERSION_STRINGS` constant.
///
/// v0.6: extended `RVramTagEntry` with 4 cumulative fields; extended
/// `RVramSnapshot` with 4 host_pinned cumulative fields.
/// v0.7.0: MAJOR — USM↔SSD tier-cache removal (#509).
/// v0.7.1: additive `RTokenEventVariant::ContentLogprob` + `RTopLogprob`
/// for streaming logprobs (#512). No layout change to existing variants.
/// v0.7.2: additive `bytes: RVec<u8>` field on
/// `RTokenEventVariant::ContentLogprob` — carries this token's raw bytes so
/// the API exe can emit OpenAI-faithful per-token logprobs for multi-token
/// (byte-fallback) glyphs (#532 Item A). Field add only; no new variant.
/// v0.8.0: minor — appended `engine_tq_metrics_snapshot` verb +
/// `RTqMetricsSnapshot` (#527). last_prefix_field relocated onto it.
/// v0.10.0: minor — `RFeatureTrace` appended four GPU frequency
/// telemetry fields (`peak_gpu_freq_mhz`, `min_gpu_freq_mhz`,
/// `gpu_freq_throttle_mask`, `gpu_freq_buckets: [u32; 7]`). Sourced
/// from the new `laiath_kernels::sysman` Level Zero Sysman wrapper
/// (Windows-only platform gate). Default OFF; opt in at runtime via
/// `LAIATH_SYSMAN=1` env var or `POST /v1/admin/sysman/enable`. New
/// ABI verbs `engine_sysman_set_enabled`, `engine_sysman_status` for
/// runtime opt-in. No removed fields; existing `RFeatureTrace`
/// layout up to `sys_decode_tokens` is byte-for-byte unchanged.
/// v0.9.0: minor — appended `engine_radix_snapshot` verb + `RRadixSnapshot`
/// (#520). last_prefix_field relocated onto the new verb.
/// v0.11.0: minor — `RFeatureTrace` appended `m3_batched_draft_steps: u32`
/// for the batched-MTP-draft kernel-path observability counter. New ABI
/// field, no removed/changed fields; existing `RFeatureTrace` layout
/// through `gpu_freq_buckets` is byte-for-byte unchanged.
/// v0.12.0: minor (#580) — additive `RFinishReasonVariant::Error` +
/// `ROutcome.error_detail: ROption<RString>` (RPollOutcome storage 32→40
/// words). Surfaces a failed decode/prefill step's cause instead of
/// swallowing it; no removed/changed fields.
/// v0.13.0: minor — `RVramSnapshot.per_tag` grew `[RVramTagEntry; 6]` →
/// `[..; 7]` to carry the new `vram_tracker::Tag::Scratch` bucket
/// (per-forward-pass scratch attribution). Layout change to a StableAbi
/// array field; producer (engine.dll) + consumer (api.exe) rebuild in
/// lockstep from one `cargo build`, so no cross-version load occurs.
/// Also appended `engine_offload_snapshot` verb + `ROffloadSnapshot`
/// (NVMe offload counters spills/restores/budget-evictions for /v1/stats +
/// offload e2e assertions). Additive vtable verb, no removed/changed fields.
/// v0.14.0: minor — `RFeatureTrace` appended six sysman MEMORY telemetry
/// fields (`mem_sys_used_mb`, `mem_sys_total_mb`, `mem_bw_read_delta`,
/// `mem_bw_write_delta`, `mem_bw_max_bytes_per_s`, `mem_bw_elapsed_us`).
/// Sourced from the new `laiath_kernels::sysman::memory_state` Level Zero
/// Sysman wrapper (`zesMemoryGetState` + `zesMemoryGetBandwidth`),
/// Windows-only, same `LAIATH_SYSMAN` runtime gate as the frequency
/// fields. `RPollOutcomeVariant` NonExhaustive storage bumped 40 → 48
/// usize to fit the +40B `RFeatureTrace`. No removed fields; existing
/// layout through `m3_batched_draft_steps` is byte-for-byte unchanged.
/// v0.15.0: minor — appended `engine_gpu_bw_profile` verb + `RGpuBwProfile`
/// struct (`last_prefix_field` relocated from `engine_offload_snapshot` onto
/// it). On-demand GPU memory-bandwidth profiling via the new
/// `laiath_kernels::zet` Level Zero Tools/Metrics (OA/MDAPI) wrapper —
/// captures the bandwidth `zes` cannot read on LNL iGPU. Surfaced API-side
/// at `POST /v1/admin/gpu/bw-profile`. Additive vtable verb; no removed
/// fields.
/// v0.16.0: minor — additive `RFinishReasonVariant::InvalidRequest`. The
/// engine emits it when a request is rejected at context-window admission
/// (explicit `max_tokens` + prompt exceeds `max_ctx`); the api maps it to a
/// 400 `invalid_request_error` (human reason on `ROutcome.error_detail`).
/// New enum variant only — fits the existing `size = [u8; 4]` non-exhaustive
/// storage, so no layout change; no removed/changed fields.
/// v0.17.0: minor — `REngineConfig` appended `gguf_mmproj_path:
/// ROption<RString>` (optional vision-tower/mmproj GGUF path, Qwen3.5/3.6-VL
/// vision support Phase 2). Layout change to a plain `#[repr(C)]` struct
/// (not NonExhaustive-wrapped, same as v0.13.0's `RVramSnapshot` precedent);
/// producer (engine.dll) + consumer (api.exe) rebuild in lockstep from one
/// `cargo build`, so no cross-version load occurs. `RNone` leaves vision
/// support disabled (text-only, no regression).
/// v0.18.0: minor — `EngineRoot` gains `engine_set_tracing_dispatch`
/// (`last_prefix_field` moved here from `engine_gpu_bw_profile`). Fixes a
/// live-verified bug: the engine cdylib's own `tracing-core` global
/// dispatcher was never initialized (only the api exe's statically-linked
/// copy was, via `tracing_subscriber::registry().try_init()`), so every
/// `tracing::info!/warn!/error!` call inside `laiath-engine` was silently
/// discarded. The api exe now passes its live `tracing::Dispatch` handle
/// (`Arc`-based, cheaply cloneable) across the FFI once at startup; the
/// engine calls `tracing::dispatcher::set_global_default` with that same
/// handle so both `tracing-core` copies route to one subscriber. Guarded by
/// a runtime `tracing-core` version-string handshake (both binaries must
/// resolve the exact same pinned version — see the workspace root
/// `Cargo.toml` `tracing-core = "=0.1.36"` pin) since the `Dispatch`
/// transmute is only sound for an identical `tracing-core` build. Additive
/// vtable verb, `Option`-accessor (`#[sabi(missing_field(option))]`) so an
/// older engine cdylib built before this field existed doesn't panic the
/// api exe. No removed/changed fields.
///
/// v0.19.0: MAJOR — `engine_set_tracing_dispatch` REMOVED and replaced with
/// `engine_set_log_callback`. The v0.18.0 approach (transplanting the host's
/// `tracing::Dispatch` across the FFI) was proven UNSOUND: the transplanted
/// `dyn Subscriber` fat pointer's vtable resolves against the host exe's own
/// statically-linked `tracing-subscriber` image, which the cdylib's
/// independently-linked copy cannot correctly dispatch through — live-verified
/// to not work. The replacement installs a LOCAL `Subscriber`
/// (`laiath_engine::log_bridge::ForwardingSubscriber`, defined and compiled
/// entirely inside the cdylib — sound, unlike transplanting one from the
/// host) that forwards each event through a plain-data `extern "C"` callback
/// (`REngineLogCallback`) to the host, which re-emits into its own
/// already-working subscriber. New types: `RLogLevel`, `RLogFieldValue`
/// (NonExhaustive-wrapped per ADR-2), `RLogField`, `REngineLogCallback`.
/// `TRACING_CORE_VERSION` removed (the version handshake it existed for is
/// gone — a plain-data callback has no vtable/ABI-layout hazard to guard
/// against). This is a field-removal (major) break, but per this crate's own
/// documented convention (see e.g. v0.13.0 / v0.17.0 notes above), api.exe +
/// engine.dll are always rebuilt in lockstep from one `cargo build`, so
/// removing+replacing the field in the same lockstep build is acceptable —
/// no cross-version load of mismatched binaries ever occurs in practice.
///
/// v0.20.0: minor — `EngineRoot` gains `engine_debug_dump` (`last_prefix_field`
/// moved here from `engine_set_log_callback`); new `RDebugDump` struct. On-
/// demand structured dump of engine-internal state (radix tree shape, GDN
/// snapshot ladder, KV pool occupancy, scheduler state) that previously only
/// existed behind `LAIATH_GDN_TRACE=1` `eprintln!` to stderr (foreknowledge +
/// restart required, no file capture, no request correlation). The payload is
/// a `payload_json: RString` — deliberately a JSON string, not a typed FFI
/// struct: the dump's shape (tree-node lists, GDN ladder, pending-reservation
/// table) is inherently variable and per-field, so a typed `#[repr(C)]`
/// struct would force an ABI bump every time a new dump field is added.
/// Surfaced API-side at `GET /v1/admin/debug/dump?level=summary|full` and via
/// a periodic `--debug-dump-file` JSONL dumper. Additive vtable verb; no
/// removed/changed fields.
///
/// v0.21.0: minor — RFeatureTrace gains decode_bytes_per_token (ADR-007 §2.6)
/// and `m5_mtp_step0_survived` / `m5_mtp_step1_survived` (ADR-008 R6
/// per-draft-step accept-rate discriminator, +8B). Both appends land before
/// the zero-length `reserved` marker, so every pre-existing field offset is
/// byte-for-byte unchanged; `RPollOutcomeVariant` storage (`[usize; 48]` =
/// 384B) still fits.
///
/// v0.22.0: minor — `EngineRoot` gains `engine_cache_control` (`last_prefix_field`
/// moved here from `engine_debug_dump`); new `RCacheControl`
/// (`NonExhaustive`-wrapped `RCacheControlVariant`) + `RCacheControlOutcome`
/// types. Surfaces the Wave C session-aware cache-lifecycle verbs
/// (`docs/architecture/session-aware-cache-lifecycle.md` D14) across the FFI
/// boundary: `open_cache_session`, `set_session_priority`, `pin_session`,
/// `demote_session`, `release_session`. `RCacheControlOutcome.payload_json`
/// is a verb-specific JSON report, deliberately a JSON string rather than a
/// typed struct — same rationale as `RDebugDump::payload_json` (v0.20.0):
/// the per-verb outcome shape is inherently variable, so typing it would
/// force an ABI bump every time an outcome field is added. Additive vtable
/// verb; no removed/changed fields.
///
/// v0.23.0: minor — `EngineRoot` gains `engine_scheduler_snapshot`
/// (`last_prefix_field` moved here from `engine_cache_control`); new
/// `RSchedulerSnapshot` type (issue #1470, MS6 metrics-parity). Surfaces
/// live scheduler queue depth / running-request count and KV block-pool
/// occupancy — data that already existed inside `laiath-runtime::Scheduler`
/// / `laiath-cache::BlockPool` but had no cross-cdylib path to `/v1/metrics`.
/// Same cross-cdylib motivation and zero-filled-default-on-uninit contract
/// as `engine_radix_snapshot` (v0.9.0). Additive vtable verb; no
/// removed/changed fields.
/// v0.24.0: minor — `RCacheControlVariant::PinSession` gains `device_only:
/// bool` (`docs/architecture/adr-pin-device-only.md` §6). `false` on any
/// caller/serialized request built against an older ABI reproduces the
/// exact pre-v0.24 `PinMode::FastHierarchy` behavior — this is a
/// field-addition to an EXISTING fixed-shape variant (not a new
/// `NonExhaustive` variant), so callers must be rebuilt against this ABI
/// rather than relying on the enum's non-exhaustive-forward-compat path.
/// v0.25.0: minor — `RFeatureTrace` appends `m2_radix_kv_matched_tokens: u32`
/// and `m1_state_tier: u8` (reuse tier / KV-vs-state matched-token split).
/// Append-only; both are 0 from an older engine.
/// v0.26.0: minor — `RFeatureTrace` appends `m1_gdn_snapshot_policy: u8` and
/// `m1_gdn_snapshot_policy_src: u8` (resolved GDN snapshot policy + its source).
/// Append-only; both are 0 (not reported) from an older engine.
/// v0.27.0: breaking — `RFeatureTrace` drops `m4_triattention: u8` (the
/// experimental TriAttention KV-eviction feature was removed; the field was
/// always `0`). Struct size is unchanged (the byte sat in the padding before
/// `m5_mtp_drafted: u32`), but the abi_stable layout differs, so API exe and
/// engine DLL must be rebuilt together.
/// v0.28.0: minor — `RFeatureTrace` appends `hint_tier_requested_code: u8`,
/// `hint_tier_applied_code: u8`, `hint_p3_degraded_total: u64`,
/// `pin_budget_bytes: u64`, `pinned_bytes: u64`; `RCacheControlVariant` appends
/// `PlanHint { plan_id, tier, scope }`. `RPollOutcomeVariant` storage grew 48 ->
/// 56 words (layout change): API exe and engine DLL must be rebuilt together; an
/// older engine is refused.
/// v0.29.0: minor — `RFeatureTrace` appends `tokenize_us: u64`,
/// `tokenize_reused_tokens: u64`, `prompt_ids_hash: u64` (tokenize-reuse
/// metrics). Append-only; all 0 from an older engine. No vtable change.
/// v0.30.0: minor — `REngineConfig` appends `dspine_draft_path` (after
/// `dflash2_draft_path`); layout change: API exe and engine DLL must be rebuilt together.
/// v0.31.0: minor — `REngineConfig` appends `dspine_width` (after `dspine_draft_path`);
/// layout change: API exe and engine DLL must be rebuilt together.
/// v0.32.0: minor — `RFeatureTrace` appends `prefill_forwards: u32` and
/// `prefill_group_fwd_id: u64` (batched-prefill forward carrier). Append-only
/// after the v0.29 tokenize fields; both are 0 from an older engine. `RPollOutcomeVariant` storage
/// grows 56 -> 64 words (layout change): API exe and engine DLL must be rebuilt together.
/// v0.33.0: minor — `RRoleVariant` appends `Developer` (OpenAI `developer` role).
/// NonExhaustive append; an older engine sees an unknown role. No layout or vtable change.
/// v0.34.0: minor — `EngineRoot` appends `engine_diagnostics_enabled` (the engine's
/// `diagnostics` feature); vtable append, API exe and engine DLL rebuilt together.
/// 0.35.0: RMessage appends reasoning_content.
/// 0.36.0: `RContentPartVariant` appends `VideoFrames` (NonExhaustive append; no layout change).
/// 0.37.0: layout change — `REngineRequest` appends `priority`, `REngineConfig` appends
/// `priority_scheduling`, `RSchedulerSnapshot` appends preemption/priority metric fields;
/// API exe and engine DLL must be rebuilt together.
/// 0.38.0: layout change — `RFeatureTrace` appends `route` and `route_reason` (NUL-padded UTF-8: the
/// request's speculation route and its reason, qwen4moe only); `RPollOutcomeVariant` storage grows
/// 64 -> 72 words. API exe and engine DLL must be rebuilt together.
pub const ENGINE_ABI_VERSION: &str = "0.38.0";

// =============================================================================
// === Roles & content =========================================================
// =============================================================================

/// Role of a single chat-history message. Mirrors OpenAI
/// `chat.completions` `role` and Anthropic `messages.role`.
///
/// The API exe normalizes wire-format role strings into this enum
/// before crossing the FFI; engines never parse role text.
///
/// # Forward-compat
///
/// New roles (e.g. a future `Developer` role) can be added in a
/// minor ABI bump. Older engines will see the value as the
/// non-exhaustive default.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[sabi(kind(WithNonExhaustive(
    size = [u8; 4],
    traits(Debug, Clone, PartialEq, Eq, Hash),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RRoleVariant {
    /// `system` — global instructions / persona.
    System,
    /// `user` — end-user turn.
    User,
    /// `assistant` — model turn (may carry tool calls).
    Assistant,
    /// `tool` — tool / function-call result returned to the model.
    Tool,
    /// `developer` — OpenAI developer-instruction turn. Appended variant
    /// (non-exhaustive, no layout change): an engine that does not know it
    /// reads it as unknown and falls back to `user`.
    Developer,
}

/// Public, non-exhaustive alias for [`RRoleVariant`].
pub type RRole = NonExhaustiveFor<RRoleVariant>;

/// One content part inside a multi-modal `RMessage`. OpenAI calls
/// these "content parts" (chat.completions content array); Anthropic
/// calls them "blocks" inside `messages.content`.
///
/// Today the API exe collapses single-string content into a single
/// `Text` part; future multi-modal surfaces add image / audio /
/// tool-result variants without an ABI break.
///
/// # Variants
///
/// - `Text` — plain UTF-8 text.
/// - `ImageUrl` — reference to a remote (or `data:`) image URL.
///   `detail` is the OpenAI-style `low|high|auto` hint when present.
/// - `ImageBytes` — inline image bytes. `mime` is the IANA media type
///   (e.g. `image/png`). The receiving side owns the buffer.
/// - `Audio` — inline audio bytes (e.g. `audio/wav`).
/// - `ToolResultText` — Anthropic-style `tool_result` block carrying
///   plain text. (OpenAI uses a separate `role: "tool"` message; both
///   normalize through this part on the engine side.)
/// - `ToolResultImage` — Anthropic-style `tool_result` block carrying
///   an inline image.
/// - `VideoFrames` — a video as an ordered list of already-extracted
///   encoded frame images (each element is one image file's bytes) plus
///   `fps`, `frames_indices` and `total_num_frames` metadata.
///
/// # Forward-compat
///
/// Future surfaces (e.g. video, structured embeddings) get new
/// variants in a minor bump.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
#[sabi(kind(WithNonExhaustive(
    size = [usize; 12],
    traits(Debug, Clone, PartialEq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RContentPartVariant {
    /// Plain UTF-8 text.
    Text(RString),
    /// Image referenced by URL (https / data:).
    ImageUrl {
        /// Fully-qualified URL.
        url: RString,
        /// OpenAI `detail` hint: `low|high|auto`. None = engine default.
        detail: ROption<RString>,
    },
    /// Inline image bytes.
    ImageBytes {
        /// IANA media type, e.g. `image/png`.
        mime: RString,
        /// Raw bytes.
        bytes: RVec<u8>,
    },
    /// Inline audio bytes.
    Audio {
        /// IANA media type, e.g. `audio/wav`.
        mime: RString,
        /// Raw bytes.
        bytes: RVec<u8>,
    },
    /// Anthropic-style `tool_result` carrying text.
    ToolResultText(RString),
    /// Anthropic-style `tool_result` carrying an image.
    ToolResultImage {
        /// IANA media type.
        mime: RString,
        /// Raw bytes.
        bytes: RVec<u8>,
    },
    /// Video as an ordered frame list (appended in ABI 0.36.0).
    VideoFrames {
        /// Encoded image bytes of each frame, in order.
        frames: RVec<RVec<u8>>,
        /// Source frame rate of the video.
        fps: f64,
        /// Source-video index of each supplied frame.
        frames_indices: RVec<u32>,
        /// Frame count of the source video.
        total_num_frames: u32,
    },
}

/// Public, non-exhaustive alias for [`RContentPartVariant`].
pub type RContentPart = NonExhaustiveFor<RContentPartVariant>;

// =============================================================================
// === Tools ===================================================================
// =============================================================================

/// A complete (non-streaming) function-call. Mirrors OpenAI
/// `tool_calls[].function`.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq, Eq)]
pub struct RFunctionCall {
    /// Function identifier as registered in `RToolSpec::name`.
    pub name: RString,
    /// JSON-encoded arguments object (per OpenAI spec — always a string).
    pub arguments_json: RString,
}

/// Streaming partial of `RFunctionCall`. Either field may be `None`
/// in any given chunk; the API exe accumulates them client-side.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq, Eq)]
pub struct RFunctionCallDelta {
    /// Function name fragment (typically only present in the first
    /// chunk that opens a new tool call).
    pub name: ROption<RString>,
    /// Argument-string fragment, concatenated by the receiver.
    pub arguments: ROption<RString>,
}

/// One assistant-emitted tool call in its complete form. Mirrors
/// OpenAI `tool_calls[]` entries.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq, Eq)]
pub struct RToolCall {
    /// Stable identifier echoed back by the client in a follow-up
    /// `role: "tool"` message.
    pub id: RString,
    /// OpenAI `type` field — currently always `"function"`. Carried as
    /// a string for forward-compat (e.g. `"code_interpreter"`).
    pub kind: RString,
    /// Function name + JSON-encoded arguments.
    pub function: RFunctionCall,
}

/// Streaming delta for a single tool call. Mirrors OpenAI
/// `delta.tool_calls[]` items.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq, Eq)]
pub struct RToolCallDelta {
    /// Index into the assistant's tool-call array. Stable for the
    /// lifetime of the response.
    pub index: u32,
    /// Tool-call id (typically only set on the first delta).
    pub id: ROption<RString>,
    /// `type` field (typically only set on the first delta).
    pub kind: ROption<RString>,
    /// Function-call delta.
    pub function: ROption<RFunctionCallDelta>,
}

/// One tool definition handed to the engine (chat-template input).
/// Mirrors OpenAI `tools[].function` and Anthropic `tools[]`.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq, Eq)]
pub struct RToolSpec {
    /// Function identifier (must be unique within the request).
    pub name: RString,
    /// Human-readable description rendered into the chat template.
    pub description: ROption<RString>,
    /// JSON-Schema document for the function's `parameters` object,
    /// serialized as a JSON string.
    pub parameters_json_schema: RString,
    /// JSON-Schema document for the function's `response` object (BFCL /
    /// OpenAI-completions-style tool defs carry this alongside
    /// `parameters`), serialized as a JSON string. Empty when the client
    /// didn't supply one. Carried on the ABI but not read by the engine,
    /// and not rendered into the chat template (llama.cpp does not either).
    pub response_json_schema: RString,
}

/// OpenAI `tool_choice` field (D-4 hybrid: typed core).
///
/// - `None` — model may not call any tool.
/// - `Auto` — model chooses (default when `tools` set).
/// - `Required` — model MUST call at least one tool.
/// - `Function { name }` — model MUST call the named tool.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, PartialEq, Eq)]
#[sabi(kind(WithNonExhaustive(
    size = [usize; 6],
    traits(Debug, Clone, PartialEq, Eq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RToolChoiceVariant {
    /// `"none"`.
    None,
    /// `"auto"`.
    Auto,
    /// `"required"`.
    Required,
    /// `{"type":"function","function":{"name":"..."}}`.
    Function {
        /// Required function name.
        name: RString,
    },
}

/// Public, non-exhaustive alias for [`RToolChoiceVariant`].
pub type RToolChoice = NonExhaustiveFor<RToolChoiceVariant>;

// =============================================================================
// === Sampler / Request =======================================================
// =============================================================================

/// OpenAI `response_format` field (structured outputs).
///
/// - `None` — no constraint (engine free-form).
/// - `Text` — `{"type":"text"}` no-op.
/// - `JsonObject` — `{"type":"json_object"}` (output must be valid JSON).
/// - `JsonSchema` — `{"type":"json_schema",...}` schema-constrained.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
#[sabi(kind(WithNonExhaustive(
    size = [usize; 12],
    traits(Debug, Clone, PartialEq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RResponseFormatVariant {
    /// Field absent on the wire — engine free to format output.
    None,
    /// `{"type":"text"}`.
    Text,
    /// `{"type":"json_object"}`.
    JsonObject,
    /// `{"type":"json_schema","json_schema":{...}}`.
    JsonSchema {
        /// Schema name (informational).
        name: RString,
        /// JSON-Schema document, serialized as a JSON string.
        schema_json: RString,
        /// Whether the schema is enforced strictly (OpenAI `strict: true`).
        strict: bool,
    },
}

/// Public, non-exhaustive alias for [`RResponseFormatVariant`].
pub type RResponseFormat = NonExhaustiveFor<RResponseFormatVariant>;

/// Mirostat sampling configuration. Carried for forward-compat;
/// today's engines may treat any value as `Off` until the sampler
/// gains Mirostat support.
///
/// `tau` is the target perplexity; `eta` is the learning rate.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, Copy, PartialEq)]
#[sabi(kind(WithNonExhaustive(
    size = [u64; 4],
    traits(Debug, Clone, PartialEq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RMirostatVariant {
    /// Mirostat disabled (default).
    Off,
    /// Mirostat v1 (original 2020 paper).
    V1 {
        /// Target perplexity.
        tau: f32,
        /// Learning rate.
        eta: f32,
    },
    /// Mirostat v2 (simplified 2021 variant).
    V2 {
        /// Target perplexity.
        tau: f32,
        /// Learning rate.
        eta: f32,
    },
}

/// Public, non-exhaustive alias for [`RMirostatVariant`].
pub type RMirostat = NonExhaustiveFor<RMirostatVariant>;

/// Forward-compat extension value. Type-tagged scalar carried in
/// `REngineRequest::extras` (D-4 hybrid: untyped tail per ADR-1).
///
/// New surfaces with one-off engine-specific knobs (e.g. an OpenVINO
/// `device_priority`, an SGLang `radix_cache_id`) push entries here
/// rather than waiting for an ABI bump.
///
/// Note: the awkward double-`Variant` suffix is intentional — the
/// public alias is `RKvVariant` (the *kind* of value), with
/// `RKvVariantVariant` being the inner enum.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
#[sabi(kind(WithNonExhaustive(
    size = [usize; 6],
    traits(Debug, Clone, PartialEq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RKvVariantVariant {
    /// Boolean flag.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Double-precision float.
    Float(f64),
    /// UTF-8 string.
    String(RString),
    /// Pre-serialized JSON document (string-encoded).
    Json(RString),
}

/// Public, non-exhaustive alias for [`RKvVariantVariant`].
pub type RKvVariant = NonExhaustiveFor<RKvVariantVariant>;

/// Convenience alias: an [`RKv`]'s `value` field type.
pub type RKvValue = RKvVariant;

/// One key-value entry in [`REngineRequest::extras`].
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
pub struct RKv {
    /// Lower-snake-case identifier; engine-namespaced where ambiguous
    /// (e.g. `openvino.device_priority`).
    pub key: RString,
    /// Type-tagged value.
    pub value: RKvValue,
}

// =============================================================================
// === Tracing log bridge (ABI v0.19) ==========================================
// =============================================================================
//
// See `laiath_engine::log_bridge` for the `ForwardingSubscriber` that
// produces these values, and `laiath-api::logging`/`log_sink` for the
// host-side consumer. Design: `docs/architecture/authoritative-architecture.md` §3.10 follow-up — the engine cdylib's
// own `tracing-core` global dispatcher was never initialized, so every
// `tracing::info!/warn!/error!/debug!/trace!` call inside `laiath-engine`
// (and its statically-linked `laiath-engine-base`/`laiath-model`/
// `laiath-cache` deps) was silently discarded. Rather than transplanting the
// host's `Dispatch` (proven unsound — vtable resolves against the wrong
// `tracing-subscriber` image), the cdylib installs a LOCAL `Subscriber` that
// forwards each event as plain data through this callback.

/// Event severity, mirroring `tracing::Level`. `#[repr(u8)]`, ordered from
/// most to least severe (matches `tracing::Level`'s own `Ord` — lower
/// numeric value = more severe).
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, Copy, PartialEq, Eq)]
pub enum RLogLevel {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
    Trace = 4,
}

/// Type-tagged field value carried in one [`RLogField`]. Mirrors
/// `tracing::field::Visit`'s primitive callback set; `record_debug` /
/// `record_display` (anything without a dedicated typed callback) collapse
/// to `Str` via `format!("{value:?}")` at the producer.
///
/// `NonExhaustive`-wrapped per ADR-2 (every public enum crossing this FFI
/// must be day-1 forward-compatible).
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
#[sabi(kind(WithNonExhaustive(
    size = [usize; 6],
    traits(Debug, Clone, PartialEq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RLogFieldValueVariant {
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(RString),
}

/// Public, non-exhaustive alias for [`RLogFieldValueVariant`].
pub type RLogFieldValue = NonExhaustiveFor<RLogFieldValueVariant>;

/// One named field on a forwarded tracing event. `name` is the field's
/// `tracing::field::Field::name()` (a `'static` string in practice, but
/// carried owned here since it crosses the FFI as plain data).
///
/// The K-086 (deleted, no replacement, issue #1177) `MetricsLayer` (`crates/laiath-api/src/metrics_layer.rs`)
/// consumes these for `laiath_cache::memory`'s `block_alloc`/`block_free`
/// events, matching on `event` (a `Str` value) and reading `ref_count_before`
/// as a typed `U64` — the bridge MUST preserve the typed value, not a
/// pre-formatted string, or KV-block metrics silently break.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
pub struct RLogField {
    pub name: RString,
    pub value: RLogFieldValue,
}

/// Extern-C callback the api exe registers via `engine_set_log_callback` so
/// the engine cdylib's local `Subscriber` (`ForwardingSubscriber`) can
/// forward each `tracing` event back to the host process's own,
/// already-working subscriber.
///
/// `target` and `message` are borrowed (`RStr`) for the duration of the call
/// only — the callee MUST NOT retain them past the call. `message` is the
/// event's formatted message (the macro's trailing format-string argument,
/// e.g. `tracing::info!(event = "x", "human readable message")`); it is
/// empty when the call site supplied no format string. `fields` carries
/// every OTHER (non-message) field on the event, with typed values
/// preserved (see [`RLogField`]).
///
/// Wrapped in a `#[repr(C)]` newtype (rather than a bare `extern "C" fn`
/// struct field) so it has a distinct type identity at the `EngineRoot`
/// call boundary, mirroring how other single-purpose FFI value types in
/// this crate are named structs rather than bare primitives.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy)]
pub struct REngineLogCallback {
    pub callback: extern "C" fn(
        level: RLogLevel,
        target: RStr<'_>,
        message: RStr<'_>,
        fields: RSlice<'_, RLogField>,
    ),
}

/// One alternative `(token, token_id, logprob)` candidate in a token's top-`k`
/// log-probability list (issue #512). The engine detokenizes `token` (it owns
/// the tokenizer; the DLL-path API exe does not), mirroring how the chosen
/// token's text is already produced engine-side.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
pub struct RTopLogprob {
    /// Decoded text of the candidate token.
    pub token: RString,
    /// Candidate token id.
    pub token_id: u32,
    /// `logit - logsumexp` (natural log).
    pub logprob: f32,
}

/// One chat-history message. Mirrors OpenAI `chat.completions.messages[]`
/// after surface-layer normalization.
///
/// Multi-modal content always travels as a `RVec<RContentPart>`; the
/// API exe wraps single-string OpenAI `content` into a one-element
/// `vec![Text(s)]` before crossing the FFI.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
pub struct RMessage {
    /// `system` / `user` / `assistant` / `tool`.
    pub role: RRole,
    /// Multi-part content. Empty content is encoded as a single
    /// `Text(RString::new())`; a JSON `null` (or absent) content is encoded
    /// as an empty vector.
    pub content: RVec<RContentPart>,
    /// Present on assistant turns that carry tool calls.
    pub tool_calls: ROption<RVec<RToolCall>>,
    /// Present on `role: "tool"` follow-up messages — references the
    /// `RToolCall::id` it answers.
    pub tool_call_id: ROption<RString>,
    /// Optional speaker name (some clients set this on tool messages).
    pub name: ROption<RString>,
    /// Prior-turn reasoning the client sent, verbatim. `RNone` when absent,
    /// JSON null, or folded into `content` (minicpm5).
    pub reasoning_content: ROption<RString>,
}

/// Engine-input request. Built by every API surface (OpenAI,
/// Anthropic, future GenAI) before crossing the FFI.
///
/// See research-plan.md §2.1 for field-by-field rationale.
///
/// # Field policy
///
/// Field-carrying ≠ field-honoring. Some fields are *carried* through
/// `REngineRequest` for forward compatibility but the engine may not
/// act on them yet (e.g. `presence_penalty`, `frequency_penalty`).
/// The engine MUST silently ignore unknown values rather than error.
///
/// # Defaults
///
/// `0.0` / `0` is the "use engine default" sentinel for sampler
/// fields where the surface didn't supply a value. The API exe is
/// responsible for filling in surface-specific defaults *before* the
/// FFI hop, so the engine sees the resolved value.
#[repr(C)]
#[derive(StableAbi, Debug, Clone)]
pub struct REngineRequest {
    /// Sticky session id for tiered-cache lookup. Empty string =
    /// no session (every request is a cold prefill).
    pub session_id: RString,
    /// Chat history. Validation lives at the API surface (Anthropic
    /// enforces strict alternation, OpenAI is lax).
    pub messages: RVec<RMessage>,
    /// Hard upper bound on completion tokens.
    pub max_tokens: u32,
    /// Stop strings. Engine-honoring deferred to Phase 2 (Policy P2).
    pub stop: RVec<RString>,
    /// PRNG seed. None = engine picks a fresh one.
    pub seed: ROption<u64>,
    /// Wall-clock deadline in milliseconds since epoch. None = none.
    /// Engine MUST observe this at least once per generated token.
    pub deadline_ms: ROption<u64>,
    /// Sampling temperature.
    pub temperature: f32,
    /// Top-p / nucleus cutoff.
    pub top_p: f32,
    /// Top-k truncation. `0` = unbounded.
    pub top_k: u32,
    /// Min-p cutoff.
    pub min_p: f32,
    /// Repetition penalty (multiplicative).
    pub repeat_penalty: f32,
    /// Window size for repetition penalty (last-N tokens).
    pub repeat_last_n: u32,
    /// Presence penalty (carried; engine honoring may be deferred).
    pub presence_penalty: f32,
    /// Frequency penalty (carried; engine honoring may be deferred).
    pub frequency_penalty: f32,
    /// Mirostat sampler configuration.
    pub mirostat: RMirostat,
    /// Function/tool definitions injected into the chat template.
    pub tools: RVec<RToolSpec>,
    /// Tool-selection strategy.
    pub tool_choice: RToolChoice,
    /// Structured-output enforcement.
    pub response_format: RResponseFormat,
    /// Forward-compat untyped tail (D-4 hybrid / ADR-1). Engine MUST
    /// silently ignore unknown keys.
    pub extras: RVec<RKv>,
    /// v0.37.0: scheduling priority level 0 (high), 1 (normal), 2 (low); lower is
    /// served first. Honoured only when `REngineConfig.priority_scheduling` is set;
    /// the engine clamps values above 2 to 2.
    pub priority: u8,
}

/// Process-global engine configuration. Passed once via `engine_init`
/// after `RootModule::load_from_file`, before any `engine_open` call
/// (ADR-1=A v0.3 — added in δ-3 commit 4.1). The cdylib instantiates
/// scheduler / cache / pool / GPU / model state from this struct and
/// shares it across all subsequent open handles.
///
/// # Why a separate struct (not stuffed into `REngineRequest::extras`)
///
/// Per-process configuration is conceptually different from per-request
/// data: it is allocated once, never freed, and frozen for the cdylib's
/// lifetime. A typed struct catches missing/wrong fields at compile time
/// (and at the abi_stable handshake when the loader rejects pre-v0.3
/// cdylibs). The alternative — riding `extras: RVec<RKv>` — would have
/// kept the ABI at v0.2 but defers all validation to runtime stringly
/// typed lookups on the hot path.
///
/// # Calling discipline
///
/// - The api exe MUST call `engine_init` exactly once per loaded
///   `EngineRootRef`, before any `engine_open` call.
/// - A second `engine_init` with a different `gguf_path` returns
///   `EngineError { kind: ModelAlreadyInitialized, .. }`. Calling it
///   again with the SAME path is allowed (idempotent — useful for
///   robustness across hypothetical loader retries).
/// - A construction failure inside the engine returns
///   `EngineError { kind: EngineInitFailed, message: <reason>, .. }`.
#[repr(C)]
#[derive(StableAbi, Debug, Clone)]
pub struct REngineConfig {
    /// Path to the GGUF model file. Required.
    pub gguf_path: RString,
    /// Optional path to the MTP head GGUF for speculative decoding.
    /// `None` disables MTP for this engine.
    pub gguf_mtp_path: ROption<RString>,
    /// ADR-008 (DSpark) — optional path to the DSpark draft model (a
    /// directory, or a direct `.gguf`/`.safetensors` file — see
    /// `DFlashWeights::load`'s dispatch). `None` disables DSpark
    /// speculative decoding for this engine. Mutually exclusive with
    /// `gguf_mtp_path` / an embedded NextN head — rejected at
    /// `EngineState::from_config` as `ConfigUnsupported`.
    pub dspark_draft_path: ROption<RString>,
    /// ADR-009 (DFlash2) — optional path to the DFlash2 draft checkpoint (a
    /// `general.architecture = "dflash"` GGUF). `None` disables DFlash2
    /// speculative decoding for this engine. Mutually exclusive with
    /// `dspark_draft_path` / `gguf_mtp_path` / an embedded NextN head, and
    /// only supported on the dense `ModelArch::Qwen35Dense` arch — all
    /// refused loudly at `EngineState::from_config`.
    pub dflash2_draft_path: ROption<RString>,
    /// DSpine draft checkpoint (GGUF, arch `dflash`, causal, no selector). `None`
    /// disables DSpine. Mutually exclusive with MTP / DSpark / DFlash2 and only
    /// supported on `ModelArch::Qwen35Dense` — refused loudly at
    /// `EngineState::from_config` (`DSPINE_REFUSED ...`).
    pub dspine_draft_path: ROption<RString>,
    /// DSpine verify width (S2): 0 = default 16; 4, 8, 12, 16 valid, any other value is
    /// refused at `EngineState::from_config` when a DSpine draft is set.
    pub dspine_width: u32,
    /// Optional path to the vision-tower (mmproj) GGUF. `None` disables
    /// vision support for this engine (text-only, no regression).
    pub gguf_mmproj_path: ROption<RString>,
    /// Maximum context length in tokens.
    pub max_ctx: u32,
    /// Maximum number of concurrent requests the engine should support.
    /// Drives scheduler `max_batch_size` + block-pool sizing.
    pub max_concurrent: u32,
    /// Forward-compat untyped tail. Reserved for future config keys
    /// (e.g. expert-cache toggles, per-engine tuning) without an ABI
    /// bump. Engine MUST silently ignore unknown keys.
    pub extras: RVec<RKv>,
    /// v0.37.0: request priority scheduling (`--priority-scheduling`). When
    /// false (default) scheduling is FIFO and `REngineRequest.priority` is ignored.
    pub priority_scheduling: bool,
}

// =============================================================================
// === Streaming events / outcomes =============================================
// =============================================================================

/// Why generation stopped. Mirrors OpenAI `finish_reason` and
/// Anthropic `stop_reason`, with surface-side normalization at the
/// boundary.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, Copy, PartialEq, Eq)]
#[sabi(kind(WithNonExhaustive(
    size = [u8; 4],
    traits(Debug, Clone, PartialEq, Eq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RFinishReasonVariant {
    /// Natural stop (EOS token, stop string, end-of-turn).
    Stop,
    /// Hit `max_tokens`.
    Length,
    /// Output blocked by content policy / safety filter.
    ContentFilter,
    /// Generation ended in a tool call (OpenAI `tool_calls`).
    ToolCalls,
    /// Engine observed a `engine_cancel` (D-5) or deadline.
    Cancelled,
    /// Engine could not allocate the KV/GDN resources to run the request
    /// (pool exhausted after reactive eviction). This is an ERROR outcome,
    /// NOT a generation stop reason — the request produced no usable output.
    /// The api MUST surface it as a 503-class capacity error, never as a
    /// successful (empty) completion. Added 2026-06-02 (#494 follow-up):
    /// before this, such failures defaulted to `Length` with 0 tokens and
    /// were silently reported as successful max-token completions.
    CapacityExhausted,
    /// A decode/prefill step failed (#580). The request did NOT complete
    /// normally — distinguishes a real engine failure from a `Length`
    /// truncation. The cause string is carried out-of-band in the slot's
    /// error field / metrics; this variant only marks the terminal state.
    Error,
    /// The request was rejected at admission as malformed (e.g. explicit
    /// `max_tokens` + prompt exceeds the server `max_ctx`). The request
    /// produced NO output and was never enqueued/decoded. The api MUST
    /// surface this as a 400 `invalid_request_error`, never as a
    /// successful completion. The human-readable reason rides
    /// `ROutcome.error_detail`. Added 2026-06 (context-window admission).
    InvalidRequest,
}

/// Public, non-exhaustive alias for [`RFinishReasonVariant`].
pub type RFinishReason = NonExhaustiveFor<RFinishReasonVariant>;

/// One streaming output event from the engine to the API exe.
///
/// Mirrors today's in-process `crate::engine::TokenEvent` (see
/// `crates/laiath-api/src/engine.rs:57-68`).
///
/// # Pull-model
///
/// Per D-1 / research-plan.md §3.4, events cross the FFI via a
/// pull-based `engine_poll_event` call, not a callback. The engine
/// buffers events internally; the API exe drains them.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
#[sabi(kind(WithNonExhaustive(
    size = [usize; 26],
    traits(Debug, Clone, PartialEq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RTokenEventVariant {
    /// Regular assistant content (routed to `delta.content`).
    Content(RString),
    /// Chain-of-thought content (routed to `delta.reasoning_content`).
    Reasoning(RString),
    /// Assistant content WITH per-token log-probabilities (issue #512).
    /// Emitted IN PLACE OF [`Content`] for logprobs-enabled slots — the text
    /// still crosses the FFI exactly once and the API exe maps it to
    /// `delta.content` identically, additionally attaching the OpenAI
    /// `logprobs.content[]` object. Older API exes that do not recognize this
    /// variant fall through to the non-exhaustive default (logprobs dropped,
    /// no crash). `top` is the descending top-k alternatives (empty if k=0).
    ContentLogprob {
        /// The decoded text for this token (routed to `delta.content`).
        /// May be `""` for a partial byte-fallback token that does not yet
        /// complete a valid UTF-8 prefix.
        text: RString,
        /// The chosen token's id.
        token_id: u32,
        /// The chosen token's `logit - logsumexp` (natural log).
        logprob: f32,
        /// Descending top-k alternatives `(token_id, logprob)`.
        top: RVec<RTopLogprob>,
        /// This token's raw decoded bytes. The API exe has no tokenizer, so
        /// it carries these to the OpenAI wire (`logprobs.content[].bytes`)
        /// and uses them to reconstruct multi-token (byte-fallback) glyphs.
        bytes: RVec<u8>,
    },
    /// Tool-call delta (routed to `delta.tool_calls[]`).
    ToolCall(RToolCallDelta),
    /// Emitted once, immediately after prefill completes. Carries the
    /// real prompt token count so the Anthropic streaming handler can
    /// delay `message_start` until the authoritative count is known.
    PrefillDone {
        /// Tokenized prompt length (including any tool-template tokens).
        prompt_tokens: u32,
    },
}

/// Public, non-exhaustive alias for [`RTokenEventVariant`].
pub type RTokenEvent = NonExhaustiveFor<RTokenEventVariant>;

/// Single bucket of a TTFT/ITL latency histogram. Mirrors the bucketed
/// shape of today's in-process `HistogramSnapshot` (see
/// `crates/laiath-api/src/engine_metrics.rs:70-82` for the source-of-truth
/// percentile-snapshot type, and `crates/laiath-api/src/metrics.rs:179-190`
/// for the legacy serializable variant). Buckets are emitted with the
/// upper-bound (in ms) and the count of samples that landed at-or-below
/// that bound — this lets the api re-aggregate without round-tripping
/// the underlying hdrhistogram across the FFI.
///
/// (Added in δ-3 commit 3.1, ABI v0.2 per ADR-4=A.)
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy)]
pub struct RHistogramBucket {
    /// Upper bound of this bucket in milliseconds (inclusive).
    pub upper_bound_ms: u64,
    /// Number of samples observed in this bucket.
    pub count: u64,
}

/// Aggregate per-request feature-trace (M1..M6 activation flags).
/// Mirrors today's in-process `FeatureTrace` at
/// `crates/laiath-api/src/engine.rs:74-93` (M1 hit-tier, M5 MTP
/// drafted/accepted counts, M6 grammar-mask compute count). `Option<u8>`
/// / `Option<u32>` from the in-process source are flattened here using
/// sentinel encodings (see field docs) so the struct stays `repr(C)` and
/// allocation-free.
///
/// (Added in δ-3 commit 3.1, ABI v0.2 per ADR-4=A. ABI v0.3 appended
/// MTP cycle-timing + radix prefix-cache hit telemetry — see field docs.
/// ABI v0.4 appended per-request memory peak telemetry — see
/// `mem_peak_*` field docs. ABI v0.10 appended GPU frequency
/// telemetry — see `peak_gpu_freq_mhz` / `min_gpu_freq_mhz` /
/// `gpu_freq_throttle_mask`.)
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy, Default)]
pub struct RFeatureTrace {
    /// M1: KV entry source tier, `0` none / `4` GPU / `5` host / `6` NVMe,
    /// nonzero only on radix reuse.
    pub m1_hit_tier: u8,
    /// M3: GPU batched kernel processed multiple requests in one
    /// dispatch (today always `0`, mirroring engine.rs:80-81).
    pub m3_batched_gpu: u8,
    /// M6: grammar-constrained decoding was active for this request
    /// (mirrors engine.rs:89-90).
    pub m6_grammar_active: u8,
    /// M5: draft tokens proposed by MTP. `u32::MAX` encodes the
    /// in-process `Option<u32>::None` case (engine.rs:85-86) — i.e.
    /// MTP was disabled for this request.
    pub m5_mtp_drafted: u32,
    /// M5: draft tokens accepted after verification. Same `u32::MAX`
    /// = MTP-disabled sentinel as `m5_mtp_drafted` (engine.rs:87-88).
    pub m5_mtp_accepted: u32,
    /// M6: number of tokens where the grammar mask was applied
    /// (mirrors engine.rs:91-92).
    pub m6_grammar_constrained: u32,
    /// M3: number of decode steps for this request that ran through the
    /// batched-N kernel path (`batched_decode_n_sessions` in
    /// `forward.rs:~3870`). Set by the engine driver (`state.rs` decode
    /// dispatch). Compared against `m3_decode_steps_total` to compute
    /// the fraction of decode steps that were batched: if both are
    /// non-zero AND `batched > 0`, continuous-batching truly fired for
    /// this request. If `batched == 0` while `total > 0`, the request's
    /// decode steps all ran solo (origin path), regardless of what
    /// `--max-concurrent` was set to.
    pub m3_batched_decode_steps: u32,
    /// M3: total decode steps for this request (batched + sequential).
    /// Equal to the per-request decode-step count.
    pub m3_decode_steps_total: u32,
    /// Number of `run_prefill_chunk` calls for this request — i.e. how
    /// many chunks the scheduler split the prompt into. `1` = single-shot
    /// cold prefill (or warm-radix replay, which is also 1-shot).
    /// `> 1` = chunked prefill fired (long prompt split per
    /// `prefill_chunk_size`, default 512 in `scheduler.rs:302`).
    /// Surfaces M2-adjacent visibility for chunked-prefill enable
    /// without requiring a feature_gates round-trip.
    pub prefill_chunk_count: u32,
    /// M5 (ABI v0.3): total wall-clock ms spent in MTP draft passes for
    /// this request. Sum across all draft cycles. `0` when MTP didn't fire.
    pub m5_draft_ms_total: u32,
    /// M5 (ABI v0.3): total wall-clock ms spent in MTP verify (main-model)
    /// passes for this request. Sum across all verify cycles. `0` when
    /// MTP didn't fire.
    pub m5_verify_ms_total: u32,
    /// M5 (ABI v0.3): number of complete draft+verify cycles run for this
    /// request. `0` when MTP didn't fire. = `ceil(m5_mtp_drafted / k)`
    /// for non-cancelled requests, but the engine reports it directly so
    /// consumers don't need to reverse-derive `k`.
    pub m5_cycles: u32,
    /// M2 (ABI v0.3): this request hit the radix prefix tree (a snapshot
    /// was reused). `0` = miss / radix disabled, `1` = hit.
    pub m2_radix_hit: u8,
    /// M2 (ABI v0.3): number of prompt tokens that were reused from the
    /// radix snapshot (i.e. `snap_pos` in state.rs). `0` when no hit.
    /// Subset of `prompt_len`.
    pub m2_radix_matched_tokens: u32,
    /// M2 (ABI v0.3): number of prompt tokens replayed from the snapshot
    /// point through the rest of the prompt. = `prompt_len -
    /// m2_radix_matched_tokens` when hit, `0` when miss. (Same as
    /// `actual_prefill_tokens` for radix-hit requests; carried separately
    /// so consumers don't have to know the derivation.)
    pub m2_radix_replayed_tokens: u32,
    /// Memory (ABI v0.4): per-request peak host RSS in MB. Sampled at
    /// finalize. The engine has no way to attribute exact bytes to a single
    /// request on a shared engine, so this is the *process-wide* RSS
    /// observed during the request's lifetime (start → end). Useful as a
    /// regression canary.
    pub mem_peak_host_rss_mb: u32,
    /// Memory (ABI v0.4): per-request peak USM / device-allocator
    /// high-water mark in MB. On Intel iGPU UMA this is the same physical
    /// pool as host RSS but tracked separately by the engine's USM
    /// allocator (only the bytes the engine itself allocated, not the OS
    /// / Python process side).
    pub mem_peak_device_mb: u32,
    /// Memory (ABI v0.4): peak KV cache bytes observed during the
    /// request's lifetime, in MB. Currently always 0 — paged-pool
    /// occupancy is not yet exposed via a cheap atomic on `BlockPool`.
    /// The previous tier-2 LRU contributor was removed in ABI v0.7.
    /// Wire when `BlockPool` grows a `live_bytes()` atomic counter.
    pub mem_peak_kv_mb: u32,
    /// Memory (ABI v0.4): GDN linear-attention recurrent state size for
    /// the active model in MB. Constant per model (30 GDN layers ×
    /// per-layer state). Reported here for end-to-end accounting
    /// completeness rather than to catch growth.
    pub mem_gdn_state_mb: u32,
    /// 2026-05-26 (ABI v0.5) — System-level decode wall-clock during
    /// this request's decode phase, in microseconds. Equals the
    /// union of GPU-busy time across ALL concurrent sessions while
    /// this request was decode-active. When N sessions ride a single
    /// batched kernel call, that call's wall-clock counts ONCE
    /// here. Pair with `sys_decode_tokens` to compute system TPS:
    /// `decode_tps_sys = sys_decode_tokens / (sys_decode_active_us /
    /// 1e6)`. Distinct from per-request `decode_ms` which is this
    /// slot's own active-decode time only.
    pub sys_decode_active_us: u64,
    /// 2026-05-26 (ABI v0.5) — Sum of decode tokens emitted across
    /// ALL concurrent sessions during this request's decode phase.
    /// Pairs with `sys_decode_active_us` to compute system TPS.
    /// Drafts (speculative pre-verify tokens) are excluded; only
    /// verified-accepted tokens count.
    pub sys_decode_tokens: u64,
    /// Frequency (ABI v0.10): per-request peak GPU clock observed by
    /// the sysman frequency sampler in MHz. `0` when sysman is disabled
    /// (default OFF; non-Windows; runtime toggle off; or no samples
    /// landed) — treat `0` as "no observation" rather than 0 MHz. See
    /// `laiath_kernels::sysman::frequency` for source semantics.
    pub peak_gpu_freq_mhz: u32,
    /// Frequency (ABI v0.10): per-request minimum GPU clock observed.
    /// Same 0-as-sentinel convention as `peak_gpu_freq_mhz`.
    pub min_gpu_freq_mhz: u32,
    /// Frequency (ABI v0.10): bitwise-OR of every `throttleReasons`
    /// mask seen during the request. Non-zero ⇒ at least one sample
    /// observed a throttle reason; bits decode per the L0 sysman spec
    /// (`zes_freq_throttle_reason_flags_t`).
    pub gpu_freq_throttle_mask: u32,
    /// Frequency (ABI v0.10): per-request GPU frequency histogram
    /// counts. Each entry is the number of 50 ms sampler ticks where
    /// the GPU domain's `actual` clock landed in that bucket. Bucket
    /// boundaries (inclusive lower, exclusive upper, MHz):
    ///   `[0, 500, 800, 1100, 1400, 1700, 2000, ∞)`
    /// (matches `laiath_engine::engine_mem_sampler::GPU_FREQ_BUCKET_LOWERS_MHZ`).
    /// All zeros if sysman was disabled the whole request. Sum × 50 ms
    /// ≈ request wall time; useful for "what fraction of decode was at
    /// low clock?" diagnostics.
    pub gpu_freq_buckets: [u32; 7],
    /// 2026-06-02 (ABI v0.11): number of MTP draft phases this request
    /// participated in via the new batched dispatch path
    /// (`step_spec_draft_batched`). Set by the engine driver. The
    /// non-batched fall-through (per-session `step_spec_draft` loop)
    /// does NOT bump this counter — it stays `0` for those requests.
    /// Mirrors the `m3_batched_decode_steps` semantics for verify-on,
    /// batched-draft-on slots: `m3_batched_draft_steps > 0` proves the
    /// new kernel path actually fired for this slot.
    pub m3_batched_draft_steps: u32,
    /// Memory (ABI v0.14): per-request peak system-wide GPU memory USED
    /// in MB, from the sysman `zesMemoryGetState` sampler (Windows-only).
    /// `0` when sysman is disabled (default OFF; non-Windows; runtime
    /// toggle off; or the device exposes no memory module). Validated on
    /// LNL iGPU (2026-06-17): the shared UMA pool IS enumerated and
    /// reports state. Cross-process view: includes other processes' GPU
    /// allocations, distinct from `mem_peak_device_mb` (LAIATH's own USM
    /// tracker). Treat `0` as "no observation".
    pub mem_sys_used_mb: u32,
    /// Memory (ABI v0.14): system-wide GPU memory TOTAL in MB
    /// (Σmodule.size). Effectively constant per device; carried for
    /// used/total context. `0` == no observation.
    pub mem_sys_total_mb: u32,
    /// Memory bandwidth (ABI v0.14): rollover-aware sum of the sysman
    /// read-counter delta over the request, in the counter's native unit
    /// (bytes OR 32-byte transactions — driver dependent; see
    /// `laiath_kernels::sysman::memory_state`). `0` when memory
    /// bandwidth is unavailable / sysman disabled. Pair with
    /// `mem_bw_elapsed_us` to derive an average rate.
    pub mem_bw_read_delta: u64,
    /// Memory bandwidth (ABI v0.14): rollover-aware sum of the sysman
    /// write-counter delta over the request. Same unit/caveats as
    /// `mem_bw_read_delta`.
    pub mem_bw_write_delta: u64,
    /// Memory bandwidth (ABI v0.14): last observed `maxBandwidth` in
    /// bytes/sec across the request. `0` == no observation. Lets a
    /// consumer compute bandwidth utilisation:
    /// `(read+write) / (max_bytes_per_s * elapsed_us / 1e6)`.
    pub mem_bw_max_bytes_per_s: u64,
    /// Memory bandwidth (ABI v0.14): total microseconds the read/write
    /// deltas accumulated over (Σ per-tick Δtimestamp from
    /// `zes_mem_bandwidth_t`). `0` == no observation. NOT request wall
    /// time — only the span covered by successful consecutive bandwidth
    /// reads.
    pub mem_bw_elapsed_us: u64,
    /// SSD MoE (ABI v0.15): number of expert lookups that were satisfied
    /// from the host-side pool cache (hit). `0` when SSD pool is disabled.
    pub ssd_expert_hits: u64,
    /// SSD MoE (ABI v0.15): number of expert lookups that missed the pool
    /// and required an SSD read (includes weighted partial misses). `0`
    /// when SSD pool is disabled.
    pub ssd_expert_misses: u64,
    /// ADR-007 §2.6 (ABI v0.21): bytes the decode path must move to emit one
    /// token for the loaded model at this session's context length —
    /// resident weight bytes + FA KV read + GDN state read/write. Deterministic
    /// from the model config + context; the denominator for
    /// `decode_bw_util_pct`. `0` = not computed (KV is not bf16, where the
    /// linear per-element byte formula does not hold).
    pub decode_bytes_per_token: u64,
    /// M5 (ADR-008 R6): number of MTP verify rounds where draft step 0
    /// (the first draft token) survived (per-round `accepted >= 1`).
    /// `u32::MAX` = MTP-disabled sentinel, same convention as
    /// `m5_mtp_drafted`/`m5_mtp_accepted`. Gives a step-0 survival count
    /// independent of the aggregate `m5_mtp_accepted` sum. NOTE: the
    /// round-count denominator is NOT reliably available on this struct —
    /// `m5_cycles` is bumped only by the single-session scheduler verify
    /// (`state.rs` `step_spec_verify`), and stays `0` on both the legacy
    /// MTP bypass and the batched/concurrent verify (`step_spec_verify_batched`).
    /// Use the `mtp_step_accept_rate` tracing event (which carries
    /// `rounds_total`) for a rate, or the self-contained
    /// `step1_survived / step0_survived` ratio below.
    pub m5_mtp_step0_survived: u32,
    /// M5 (ADR-008 R6): number of MTP verify rounds where draft step 1
    /// (the second draft token, k=2 draft depth only) survived (per-round
    /// `accepted >= 2`). Same `u32::MAX` sentinel convention. Pair with
    /// `m5_mtp_step0_survived` to compute step-1 survival rate =
    /// `step1_survived / step0_survived`, isolating step-1-specific
    /// defects from an aggregate accept rate that can't distinguish them.
    pub m5_mtp_step1_survived: u32,
    /// SSD MoE (ABI v0.15): recent miss rate over the last ≤512 fetches,
    /// in basis points (e.g. 79 = 0.79%). `0` when pool disabled / no data.
    /// Reserved for future per-request feature flags. MUST be
    /// zeroed by the engine. Retained as zero-length marker so the
    /// struct stays append-only-extensible without an immediate ABI
    /// bump.
    pub reserved: [u32; 0],
    /// ABI v0.25: radix KV-entry admission matched length
    /// (`MatchResult.matched_len`); `>= m2_radix_matched_tokens`. Reported even
    /// when no snapshot is reused (not gated on the tier fields); `0` only
    /// when no entry matched.
    pub m2_radix_kv_matched_tokens: u32,
    /// ABI v0.25: source tier of the recurrent state reused on a radix hit
    /// (GDN snapshot / Gemma4 SWA window); same codes as `m1_hit_tier`:
    /// `0` none / `4` GPU / `5` host / `6` NVMe.
    pub m1_state_tier: u8,
    /// ABI v0.26: GDN snapshot policy the request resolved: `0` not reported
    /// (older engine) / `1` GEOMETRIC / `2` RECENT / `3` UNIFORM_PREFIX. Also
    /// reported on non-GDN models, where it is the selected but inert policy.
    pub m1_gdn_snapshot_policy: u8,
    /// ABI v0.26: where the policy came from: `0` not reported / `1`
    /// server_default / `2` evict_policy / `3` topology.
    pub m1_gdn_snapshot_policy_src: u8,
    /// ABI v0.28: placement-hint tier the request asked for: `0` no hint, else
    /// tier + 1 (tier 0..=3).
    pub hint_tier_requested_code: u8,
    /// ABI v0.28: placement-hint tier actually applied (same encoding; may be
    /// lower than requested after a p=3 degrade).
    pub hint_tier_applied_code: u8,
    /// ABI v0.28: cumulative count of p=3 hints degraded to p=2 (pin budget
    /// refused or a path node not pinnable).
    pub hint_p3_degraded_total: u64,
    /// ABI v0.28: configured p=3 pin budget in bytes.
    pub pin_budget_bytes: u64,
    /// ABI v0.28: bytes currently pinned by p=3 hints.
    pub pinned_bytes: u64,
    /// ABI v0.29: wall time of the rendered-text -> token-ids step, microseconds.
    pub tokenize_us: u64,
    /// ABI v0.29: prompt tokens taken from the tokenizer reuse table (0 = full encode).
    pub tokenize_reused_tokens: u64,
    /// ABI v0.29: hash of the final prompt token ids (0 = not computed).
    pub prompt_ids_hash: u64,
    /// ABI v0.32: number of prefill forward passes that served this request
    /// (`0` from an older engine or when none ran).
    pub prefill_forwards: u32,
    /// ABI v0.32: id of the batched-prefill group forward this request took
    /// part in; `0` = not part of a group.
    pub prefill_group_fwd_id: u64,
    /// ABI v0.38: route the request took (`spec`, `ar`, `df2_batch`), NUL-padded UTF-8; all zero = not reported
    /// (every model but qwen4moe, or an older engine). Read it with [`route_str`].
    pub route: [u8; 16],
    /// ABI v0.38: why (`ok`, `images`, `grammar`, `igpu_no_ragged`, ...), NUL-padded, cut at 24 bytes.
    pub route_reason: [u8; 24],
}

/// Pack `s` into a NUL-padded buffer of `N` bytes, cut at a char boundary.
pub fn pack_route_str<const N: usize>(s: &str) -> [u8; N] {
    let mut end = s.len().min(N);
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = [0u8; N];
    out[..end].copy_from_slice(&s.as_bytes()[..end]);
    out
}

/// The text of a NUL-padded route buffer; `None` when empty (not reported).
pub fn route_str(b: &[u8]) -> Option<String> {
    let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    if n == 0 {
        None
    } else {
        Some(String::from_utf8_lossy(&b[..n]).into_owned())
    }
}

/// Snapshot of TurboQuant kernel counters returned by
/// `engine_tq_metrics_snapshot`. Mirrors the tuple returned by
/// `laiath_kernels::turboquant::tq_metrics_snapshot()` but as a
/// named `#[repr(C)]` struct suitable for cross-cdylib transport.
///
/// Added in ABI v0.8. Extended with `compress_ns` / `decompress_ns`
/// trace-gated latency accumulators (only non-zero when
/// `LAIATH_TRACE_KERNELS=1`).
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy, Default)]
pub struct RTqMetricsSnapshot {
    pub compress_calls: u64,
    pub decompress_calls: u64,
    pub compress_tokens: u64,
    pub decompress_tokens: u64,
    /// Cumulative nanoseconds spent in TQ compress kernels (trace-gated).
    pub compress_ns: u64,
    /// Cumulative nanoseconds spent in TQ decompress kernels (trace-gated).
    pub decompress_ns: u64,
}

/// One per-tag VRAM entry returned by `engine_vram_snapshot`.
///
/// Mirrors a single row of `laiath_kernels::vram_tracker::snapshot_by_tag()`
/// `(Tag, usize, usize, u64)` — `Tag` is normalized to a `u8` index in
/// `Tag::ALL` declaration order (0=Weights, 1=Kv, 2=Gdn, 3=Mtp,
/// 4=ExpertCache, 5=Other). The api side does NOT consume `tag_index`
/// for routing (the array order is the contract); it is carried for
/// audit / defensive validation.
///
/// Added in v0.5 (cross-cdylib `/v1/metrics` wiring).
/// Extended in v0.6: added `cum_alloc_bytes`, `cum_free_bytes`,
/// `alloc_events`, `free_events` lifetime cumulative fields.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy, Default)]
pub struct RVramTagEntry {
    pub tag_index: u8,
    pub _pad: [u8; 7],
    pub current_bytes: u64,
    pub peak_bytes: u64,
    pub live_allocs: u64,
    /// Added in v0.6: lifetime cumulative bytes allocated for this tag.
    pub cum_alloc_bytes: u64,
    /// Added in v0.6: lifetime cumulative bytes freed for this tag.
    pub cum_free_bytes: u64,
    /// Added in v0.6: lifetime cumulative alloc invocations for this tag.
    pub alloc_events: u64,
    /// Added in v0.6: lifetime cumulative free invocations for this tag.
    pub free_events: u64,
}

/// Engine-side VRAM tracker snapshot surfaced via `engine_vram_snapshot`.
///
/// Why this exists: `laiath-kernels::vram_tracker` is statically linked
/// into BOTH `laiath-api.exe` and `laiath_engine.dll`. The two binaries
/// each carry a separate `static TRACKER` instance; api-side
/// `vram_tracker::snapshot_by_tag()` reads the api-side copy which is
/// never written (the engine cdylib does all the allocs). This ABI verb
/// lets `/v1/metrics` pull the *engine-side* tracker state across the
/// cdylib boundary. DT-003 documents the per-cdylib duplication;
/// this verb is the documented escape hatch.
///
/// `per_tag` is in `Tag::ALL` declaration order. `total_*` is the sum
/// across the device tags (matches the legacy flat `laiath_vram_bytes`
/// gauge so it can be sourced from here too). Host-pinned counters are
/// segregated from device VRAM by the producer-side tracker.
///
/// `_reserved` MUST be zeroed by the engine and ignored by the api.
/// Future per-snapshot fields land here without an ABI bump.
///
/// Added in v0.5. Extended in v0.6: added 4 host_pinned cumulative fields.
/// v0.13.0: `per_tag` grew 6 → 7 (appended `Tag::Scratch`). This is a
/// layout change to a `StableAbi` array field — api.exe and engine.dll
/// MUST be rebuilt in lockstep (they are: one `cargo build` produces both).
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy, Default)]
pub struct RVramSnapshot {
    pub per_tag: [RVramTagEntry; 7],
    pub total_current_bytes: u64,
    pub total_peak_bytes: u64,
    pub host_pinned_current_bytes: u64,
    pub host_pinned_peak_bytes: u64,
    pub host_pinned_live_allocs: u64,
    /// Added in v0.6: lifetime cumulative pinned-host bytes allocated.
    pub host_pinned_cum_alloc_bytes: u64,
    /// Added in v0.6: lifetime cumulative pinned-host bytes freed.
    pub host_pinned_cum_free_bytes: u64,
    /// Added in v0.6: lifetime cumulative pinned-host alloc invocations.
    pub host_pinned_alloc_events: u64,
    /// Added in v0.6: lifetime cumulative pinned-host free invocations.
    pub host_pinned_free_events: u64,
    pub _reserved: [u64; 4],
}

/// Engine-side `RadixTree` metrics snapshot surfaced via the ABI v0.9
/// `engine_radix_snapshot` verb (issue #520).
///
/// Why this exists: the radix prefix-cache counters live inside
/// `laiath_engine`/`laiath-cache`, statically linked into the engine
/// `cdylib`. The api side cannot read them directly — same cross-cdylib
/// dead-instance trap that motivated `RVramSnapshot` (DT-003).
/// `/v1/stats` pulls this snapshot across the boundary.
///
/// Counter caliber (issue #520, caliber A — count by ACTUAL KV reuse):
/// `prefix_match_hits` = full reuse, `prefix_match_partial` = partial
/// reuse, `prefix_match_misses` = no match OR hollow hit (0 blocks
/// reused). #hits and #partial are mutually exclusive ⇒ `hit_rate ≤ 1`.
/// These are DISTINCT from the legacy raw `prefix_hits/misses` atoms
/// (which count a hollow hit as a hit) and are not carried here.
///
/// Recorded once per radix-eligible client request, at admission time
/// (on the final, post-KV-restore match result) — NOT once per internal
/// `match_prefix_and_lock` lookup. A single request may look up the tree
/// multiple times internally (scheduler relookup, mid-flight per-chunk
/// share, NVMe-tier restore re-match); only the admission-time
/// classification call counts. See `RadixTree::record_match_classification`.
///
/// `tree_nodes` / `active_references` / `pinned_nodes` are read-time
/// tree-walk gauges; they are sampled independently of the atomic
/// counters, so the snapshot is NOT a coherent atomic point-in-time
/// view (eventually-consistent observability).
///
/// `_reserved` MUST be zeroed by the engine and ignored by the api.
/// Future fields land here without an ABI bump.
///
/// Added in v0.9 (issue #520 radix-metrics-expose).
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy, Default)]
pub struct RRadixSnapshot {
    /// Caliber-A full-reuse hit count.
    pub prefix_match_hits: u64,
    /// Caliber-A partial-reuse count.
    pub prefix_match_partial: u64,
    /// Caliber-A miss count (no match OR hollow hit).
    pub prefix_match_misses: u64,
    /// Cumulative KV-cache bytes saved by prefix reuse (#8).
    pub kv_memory_saved_bytes: u64,
    /// Cumulative resource-bearing leaf evictions (#9).
    pub evictions: u64,
    /// Lock-ref eviction violations (#10) — structurally always 0.
    pub lock_ref_violations: u64,
    /// Total radix-tree byte footprint (#7).
    pub total_bytes: u64,
    /// KV-tier byte footprint contribution (#7).
    pub kv_bytes: u64,
    /// GDN-tier byte footprint contribution (#7).
    pub gdn_bytes: u64,
    /// Read-time tree node count (#6).
    pub tree_nodes: u64,
    /// Read-time sum of per-node `lock_ref` (#11).
    pub active_references: u64,
    /// Read-time pinned-entry count (#12).
    pub pinned_nodes: u64,
    pub _reserved: [u64; 4],
}

/// Number of queue-wait histogram buckets carried by `RSchedulerSnapshot`.
/// MUST match `laiath_runtime::scheduler::QUEUE_WAIT_BUCKETS_MS.len()` — the
/// api-side emitter zips `queue_wait_bucket_counts` against its own copy of
/// that boundary list (both lists are the vLLM `REQUEST_LATENCY_BUCKETS`
/// family and must be kept in sync by hand across the three crates).
pub const SCHEDULER_QUEUE_WAIT_BUCKETS: usize = 21;

/// Live scheduler + KV block-pool occupancy snapshot, surfaced via the ABI
/// v0.23 `engine_scheduler_snapshot` verb (issue #1470, MS6 metrics-parity).
///
/// Why this exists: `laiath-runtime::Scheduler` already tracks queue depth
/// (`queue_len()`), running-request count (`active_count() - queue_len()`),
/// and — via this snapshot — queue-wait-time buckets; `laiath-cache::BlockPool`
/// already tracks free/total block counts. None of it reached `/v1/metrics`
/// because both live inside the engine cdylib with no cross-cdylib path to
/// the api exe (same trap as `RRadixSnapshot` / `RVramSnapshot`,
/// DT-003).
///
/// `queue_depth` / `running_requests` / `kv_used_blocks` / `kv_total_blocks`
/// are read-time gauges, sampled independently of the queue-wait histogram —
/// eventually-consistent observability, not a coherent atomic point-in-time
/// view (same convention as `RRadixSnapshot`).
///
/// `_reserved` MUST be zeroed by the engine and ignored by the api.
/// Added in v0.23.0 (issue #1470).
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy)]
pub struct RSchedulerSnapshot {
    /// Requests currently waiting in the prefill queue (`Scheduler::queue_len()`).
    pub queue_depth: u64,
    /// Requests currently prefilling/decoding/speculating
    /// (`Scheduler::active_count() - queue_len()`).
    pub running_requests: u64,
    /// KV block-pool blocks currently in use (`total - free_count()`).
    pub kv_used_blocks: u64,
    /// KV block-pool total capacity (`BlockPool::total_blocks()`).
    pub kv_total_blocks: u64,
    /// Exclusive per-bucket queue-wait-time counts (milliseconds boundaries,
    /// see `SCHEDULER_QUEUE_WAIT_BUCKETS`). The api converts these to
    /// Prometheus's cumulative `_bucket{le=}` form.
    pub queue_wait_bucket_counts: [u64; SCHEDULER_QUEUE_WAIT_BUCKETS],
    /// Sum of all recorded queue-wait durations, in milliseconds.
    pub queue_wait_sum_ms: u64,
    /// Count of queue-wait observations (denominator for `queue_wait_sum_ms`).
    pub queue_wait_count: u64,
    /// v0.37.0: preemptions caused by batch-slot pressure (lifetime total).
    pub preemptions_slot_total: u64,
    /// v0.37.0: preemptions caused by KV/state-pool exhaustion (lifetime total).
    pub preemptions_kv_total: u64,
    /// v0.37.0: exclusive buckets for 0, 1, 2, 3, 4, >=5 preemptions per
    /// request, observed at request removal.
    pub request_preemptions_bucket_counts: [u64; 6],
    /// v0.37.0: tokens replayed on resume of preempted requests (lifetime total).
    pub resume_replayed_tokens_total: u64,
    /// v0.37.0: resume counts by restore tier: 0 device, 1 host, 2 disk, 3 recompute.
    pub resume_tier_counts: [u64; 4],
    /// v0.37.0: GDN snapshot captures refused at preemption (lifetime total).
    pub snapshot_capture_refused_total: u64,
    /// v0.37.0: per-priority-level queue-wait buckets (index = level 0, 1, 2;
    /// same boundaries as `queue_wait_bucket_counts`).
    pub queue_wait_by_priority_bucket_counts: [[u64; SCHEDULER_QUEUE_WAIT_BUCKETS]; 3],
    /// v0.37.0: per-level queue-wait sum in milliseconds.
    pub queue_wait_by_priority_sum_ms: [u64; 3],
    /// v0.37.0: per-level queue-wait observation count.
    pub queue_wait_by_priority_count: [u64; 3],
    /// v0.37.0: sum of per-request preemption counts (observed at removal).
    pub request_preemptions_sum: u64,
    pub _reserved: [u64; 4],
}

impl Default for RSchedulerSnapshot {
    fn default() -> Self {
        Self {
            queue_depth: 0,
            running_requests: 0,
            kv_used_blocks: 0,
            kv_total_blocks: 0,
            queue_wait_bucket_counts: [0u64; SCHEDULER_QUEUE_WAIT_BUCKETS],
            queue_wait_sum_ms: 0,
            queue_wait_count: 0,
            preemptions_slot_total: 0,
            preemptions_kv_total: 0,
            request_preemptions_bucket_counts: [0u64; 6],
            resume_replayed_tokens_total: 0,
            resume_tier_counts: [0u64; 4],
            snapshot_capture_refused_total: 0,
            queue_wait_by_priority_bucket_counts: [[0u64; SCHEDULER_QUEUE_WAIT_BUCKETS]; 3],
            queue_wait_by_priority_sum_ms: [0u64; 3],
            queue_wait_by_priority_count: [0u64; 3],
            request_preemptions_sum: 0,
            _reserved: [0u64; 4],
        }
    }
}

/// NVMe offload counters snapshot — mirrors `OffloadStats`
/// (`laiath-engine-base/src/model/disk_backing.rs`). All lifetime totals
/// from the L4 `DiskBackingStore`. Zeroed (Default) when offload is disabled
/// (`offload_store == None`). Sampled independently of the radix snapshot;
/// eventually-consistent observability, not a coherent atomic point-in-time.
///
/// `_reserved` MUST be zeroed by the engine and ignored by the api.
/// Added in v0.13.0 (offload-stats-expose).
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy, Default)]
pub struct ROffloadSnapshot {
    /// Spill requests ENQUEUED (the spill path fired). Not durability.
    pub spills: u64,
    /// Spills durably written to disk by the writer thread (<= spills).
    pub spill_writes_ok: u64,
    /// Successful restores read back from disk (or served from pending).
    pub restores_ok: u64,
    /// Restore attempts that MISSED (unknown/evicted id → cold recompute).
    pub restore_misses: u64,
    /// Objects unlinked (disk_release or budget eviction).
    pub unlinks: u64,
    /// Objects currently live on disk (gauge).
    pub live_on_disk: u64,
    /// Objects evicted by the NVMe budget LRU (§6.3).
    pub budget_evictions: u64,
    /// Total bytes durably on disk (gauge).
    pub bytes_on_disk: u64,
    pub _reserved: [u64; 4],
}

/// Sysman runtime-toggle status. Returned by
/// `engine_sysman_set_enabled` and `engine_sysman_status` — the API
/// surface for opting into / out of the GPU frequency sampler at
/// runtime without restarting the engine.
///
/// `enabled` is the value of the `SYSMAN_ENABLED` AtomicBool after
/// the call; `initialised` is `true` iff `SysmanContext::new` has
/// completed at least once during this process's lifetime
/// (initialisation is one-way — see the lifecycle note in
/// `engine_mem_sampler.rs`).
///
/// Added in v0.10.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy, Default)]
pub struct RSysmanStatus {
    pub enabled: bool,
    pub initialised: bool,
    pub _pad: [u8; 6],
    pub _reserved: [u64; 4],
}

/// GPU memory-bandwidth profile from the `zet` (Level Zero
/// Tools/Metrics) OA/MDAPI sampler — see
/// `laiath_kernels::zet::profile_memory_bandwidth`. Returned by the
/// `engine_gpu_bw_profile` verb (API `POST /v1/admin/gpu/bw-profile`).
///
/// This is an ON-DEMAND, OA-exclusive profiling pass (the streamer owns
/// the OA unit for its window), NOT the always-on `sysman` sidecar. It
/// captures the memory bandwidth that `zes` (`zesMemoryGetBandwidth`)
/// cannot expose on the LNL iGPU.
///
/// `read_gbps` / `write_gbps` are GB/s, averaged across every OA report
/// in the window (driver-computed `GPU_MEMORY_BYTE_*_RATE`; no
/// ×32/rollover bookkeeping). `read_bytes` / `write_bytes` are the raw
/// byte counters summed over the window (0 if the group doesn't carry
/// them). `reports` is the OA report count — `0` means the window
/// yielded nothing (treat the rates as "no observation"). `ok` is false
/// when the profiling pass failed (no GPU, tools layer absent, OA busy);
/// the `error` string then carries the cause.
///
/// Added in ABI v0.15.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Default)]
pub struct RGpuBwProfile {
    pub ok: bool,
    pub _pad: [u8; 3],
    pub reports: u32,
    pub read_gbps: f64,
    pub write_gbps: f64,
    pub read_bytes: u64,
    pub write_bytes: u64,
    /// Microseconds the profiling window actually spanned (the requested
    /// window; the streamer samples continuously across it).
    pub window_us: u64,
    /// Metric group used (e.g. "MemoryProfile"). Empty on failure.
    pub group: RString,
    /// Failure cause when `ok == false`; `RNone` on success.
    pub error: ROption<RString>,
    pub _reserved: [u64; 2],
}

/// On-demand structured dump of engine-internal state (radix tree shape,
/// GDN snapshot ladder, KV pool occupancy, scheduler state) — returned by
/// the `engine_debug_dump` verb. Surfaced API-side at
/// `GET /v1/admin/debug/dump?level=summary|full` and via the periodic
/// `--debug-dump-file` JSONL dumper.
///
/// `payload_json` is a JSON string, NOT a typed FFI struct — deliberate
/// (`.laiath/tasks/07-30-soak-stress-observability/prd.md` §5.5): the
/// dump's shape (tree-node lists, GDN ladder, pending-reservation table) is
/// inherently variable/per-field, so a typed `#[repr(C)]` struct would force
/// an ABI bump every time a new dump field is added. The api parses it back
/// into a `serde_json::Value` (or passes it through raw) rather than
/// re-typing it.
///
/// `schema_version` is the JSON payload's own schema version (independent
/// of `ENGINE_ABI_VERSION`), bumped when the shape of `payload_json`
/// changes in a way a consumer needs to detect.
///
/// Added in ABI v0.20.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Default)]
pub struct RDebugDump {
    pub schema_version: u32,
    pub _pad: [u8; 4],
    pub payload_json: RString,
    pub _reserved: [u64; 4],
}

// =============================================================================
// === Cache session control (ABI v0.22) =======================================
// =============================================================================

/// The five Wave C session-aware cache-lifecycle verbs — see
/// `docs/architecture/session-aware-cache-lifecycle.md` D14. Dispatched by
/// the `engine_cache_control` verb; `laiath-engine`'s `cache_session_verbs`
/// module owns the actual `laiath-cache::RadixTree` translation for each.
///
/// `NonExhaustive`-wrapped per ADR-2 (every public enum crossing this FFI
/// must be day-1 forward-compatible) — see `RKvVariantVariant` for the
/// precedent this mirrors (`with_constructor`, `size = [usize; 6]`).
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, PartialEq)]
#[sabi(kind(WithNonExhaustive(
    size = [usize; 6],
    traits(Debug, Clone, PartialEq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum RCacheControlVariant {
    /// Opens a new cache session and returns its opaque handle. Needs no
    /// path / request-scoping up front — a session starts empty; paths are
    /// bound to it later, per-request, via the `engine.cache_session`
    /// extras key (see `cache_session_verbs::attach_path`'s callers). The
    /// registry this opens against is radix-independent, so this verb
    /// succeeds even when the radix backend is off.
    OpenCacheSession {
        /// Initial session priority (a raw, unclamped high-water mark —
        /// the registry itself is D9-gated against knowing
        /// `PrefixMeta::PRIO_HIGH`; clamping happens engine-side at the
        /// `cache_session_verbs` seam, not here).
        priority: u32,
        /// Optional pin TTL applied by a later `PinSession` call that
        /// itself omits an explicit `ttl_ms`. `RNone` means "use the
        /// engine's default session TTL".
        pin_ttl_ms: ROption<u64>,
    },
    /// Raises a session's stored priority (max, never lowers — mirrors
    /// `RadixTree::acquire_session_ref`'s own `fetch_max` semantics) and
    /// re-asserts it onto every path the session currently holds.
    SetSessionPriority {
        /// Session handle from a prior `OpenCacheSession` (this is
        /// `CacheSessionHandle`'s own `u64` space — a distinct handle
        /// domain from `REngineHandle`, which identifies per-request
        /// generation handles, not cache sessions).
        handle: u64,
        priority: u32,
    },
    /// Pins every path the session currently holds against reactive
    /// eviction, subject to the tree's pin budget.
    PinSession {
        handle: u64,
        /// `RNone` means "use the session's own stored `pin_ttl` (set at
        /// `OpenCacheSession`), or the engine default if that was also
        /// unset".
        ttl_ms: ROption<u64>,
        /// Added in ABI v0.24 (`docs/architecture/adr-pin-device-only.md`
        /// §6). `false` (the default for any caller built against an older
        /// ABI/serialized request) is `PinMode::FastHierarchy` — today's
        /// only historical behavior, byte-identical to pre-v0.24: the entry
        /// may live in device VRAM or pinned host RAM, never SSD. `true` is
        /// `PinMode::DeviceOnly` — a hard pin that also vetoes T1
        /// (device -> host demote), so the entry never leaves VRAM while
        /// pinned; refused with `NotResident` if the entry isn't currently
        /// `Tier::Resident`.
        device_only: bool,
    },
    /// Demotes every path the session currently holds to the NVMe tier
    /// (best-effort — pinned or already-tier-mismatched paths are
    /// reported, not forced). Does not release the session or its paths.
    DemoteSession { handle: u64 },
    /// Closes the session, releasing its paths' session-refs (and
    /// unpinning/demoting them if this was the last reference — see
    /// `cache_session_verbs::drain_pending_cleanup`).
    ReleaseSession { handle: u64 },
    /// Added in ABI v0.28: apply a placement-hint tier to the paths bound to
    /// `plan_id`. `tier` 0..=3 (evict / normal / high / pin); `scope` 0 GLOBAL,
    /// 1 SESSION.
    PlanHint {
        plan_id: RString,
        tier: u8,
        scope: u8,
    },
}

/// Public, non-exhaustive alias for [`RCacheControlVariant`].
pub type RCacheControl = NonExhaustiveFor<RCacheControlVariant>;

/// Verb-specific outcome of an `engine_cache_control` call.
///
/// `payload_json` carries a per-verb JSON report (e.g.
/// `{"verb":"pin_session","outcome":"pinned","pinned":3,"refreshed":1,"skipped":0}`)
/// rather than a typed `#[repr(C)]` field set — deliberately, for the same
/// reason as `RDebugDump::payload_json` (v0.20.0): these reports are
/// inherently variable/growing (five different verbs, each with its own
/// outcome shape), so typing them here would force an ABI bump every time a
/// report field is added or a new outcome variant appears.
///
/// `schema_version` is the JSON payload's own schema version (independent of
/// `ENGINE_ABI_VERSION`), bumped when the shape of `payload_json` changes in
/// a way a consumer needs to detect.
///
/// Added in ABI v0.22.
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Default)]
pub struct RCacheControlOutcome {
    pub schema_version: u32,
    pub _pad: [u8; 4],
    /// `CacheSessionHandle`'s raw `u64` value — a distinct handle space from
    /// `REngineHandle`. `0` on any outcome that did not resolve to (or
    /// create) a real session (e.g. `not_found`, `registry_saturated`).
    pub handle: u64,
    pub payload_json: RString,
    pub _reserved: [u64; 4],
}

/// Per-event tier-cache observation. Mirrors the call-shape of today's
/// in-process `ServerMetrics::record_cache_event(tier, hit)` at
/// `crates/laiath-api/src/metrics.rs:287-309` (called from
/// `crates/laiath-api/src/engine.rs:593-619`). One `RCacheEvent` per
/// `record_cache_event` call site; the api re-plays them into its
/// `ServerMetrics` after `engine_close`.
///
/// (Added in δ-3 commit 3.1, ABI v0.2 per ADR-4=A.)
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy)]
pub struct RCacheEvent {
    /// Cache event id. The only emitted value is `4` = radix prefix-cache
    /// lookup event; it is an event id and has nothing to do with the
    /// offload tiers (GPU/host/NVMe) reported in `RFeatureTrace::m1_hit_tier`.
    /// Values 1..=3 are reserved/unused.
    pub tier: u8,
    /// `0` = miss, `1` = hit.
    pub hit: u8,
    /// Padding for future per-event fields. MUST be zeroed.
    pub _pad: u16,
}

/// Final-usage / finish-reason record returned once `engine_poll_event`
/// drains.
///
/// Mirrors today's in-process `crate::engine::Outcome` (see
/// `crates/laiath-api/src/engine.rs:110-132`).
///
/// # v0.2 fields (added in δ-3 commit 3.1, ADR-4=A)
///
/// - `histograms` — `RVec<RHistogramBucket>` mirroring the engine-side
///   TTFT/ITL latency histograms today exposed via
///   `EngineMetrics::snapshot()` (`crates/laiath-api/src/engine_metrics.rs:45-60`)
///   and the legacy `ServerMetrics::snapshot_histograms()` shape
///   (`crates/laiath-api/src/metrics.rs:179-190`).
/// - `feature_trace` — aggregate `RFeatureTrace` mirroring
///   `crates/laiath-api/src/engine.rs:74-93` (M1..M6 activation).
/// - `cache_events` — `RVec<RCacheEvent>` mirroring the per-request
///   `ServerMetrics::record_cache_event(tier, hit)` calls at
///   `crates/laiath-api/src/metrics.rs:287-309`. The api replays these
///   into its own `ServerMetrics` after `engine_close`.
///
/// Pre-existing third-party `laiath_engine_*.dll` cdylibs built against
/// pre-δ-3 ABI v0.1 are REJECTED at load time post-this-PR by
/// `abi_stable::RootModule::load_from_file`'s minor-version handshake
/// (`dll.minor >= api.minor`) — rebuild required.
#[repr(C)]
#[derive(StableAbi, Debug, Clone)]
pub struct ROutcome {
    /// Tokens generated by the engine (excluding prompt).
    pub completion_tokens: u32,
    /// Tokens in the resolved prompt (post chat-template, post tokenizer).
    pub prompt_tokens: u32,
    /// Wall-clock prefill time in milliseconds.
    pub prefill_ms: u32,
    /// Wall-clock decode time in milliseconds.
    pub decode_ms: u32,
    /// Time-to-first-token in milliseconds (server-side).
    pub ttft_ms: u32,
    /// Why generation stopped.
    pub finish_reason: RFinishReason,
    /// (NEW v0.2) TTFT/ITL latency histograms for this request — bucketed
    /// snapshot the api re-aggregates into its process-wide metrics.
    pub histograms: RVec<RHistogramBucket>,
    /// (NEW v0.2) Aggregate per-request feature-trace (M1..M6 activation).
    pub feature_trace: RFeatureTrace,
    /// (NEW v0.2) Per-event tier-cache observations replayed into the
    /// api's `ServerMetrics` after `engine_close`.
    pub cache_events: RVec<RCacheEvent>,
    /// (NEW v0.3.1) Tokens the engine actually ran through prefill.
    /// oMLX accounting: `prompt_tokens - radix_reused_prefix`. When the
    /// radix prefix-cache fast path fires (handle_open found a hit with
    /// a usable GDN snapshot at `snap_pos`), this is the suffix length
    /// the engine replayed via `prefill_from_pos`; otherwise equals
    /// `prompt_tokens`. The api surfaces this as
    /// `laiath_metrics.actual_prefill_tokens` so clients can detect
    /// prefix reuse without guessing from TTFT ratios.
    pub actual_prefill_tokens: u32,
    /// (#580) Cause string when `finish_reason == Error` — the decode/prefill
    /// step's `anyhow::Error` message, surfaced instead of swallowed by
    /// `map_err(|_| ())`. `RNone` on normal completion.
    pub error_detail: ROption<RString>,
    /// Scheduler concurrent-slot index (0-based) assigned to this request.
    /// Multi-turn requests sharing the same concurrent slot (via radix
    /// KV reuse) report the same index. Used by --request-log to group
    /// turns into swimlane rows without client cooperation.
    pub session_slot: u32,
}

/// Outcome of a single `engine_poll_event(handle)` call.
///
/// Per research-plan.md §3.4, the API exe loops on this enum until
/// it sees `Done(outcome)`; `Timeout` lets the API service its own
/// I/O without blocking the engine thread (D-5 cancel observation).
#[repr(u8)]
#[derive(StableAbi, Debug, Clone)]
#[sabi(kind(WithNonExhaustive(
    // ABI v0.10 bumped 28 → 32 to accommodate `RFeatureTrace`'s new
    // `gpu_freq_buckets: [u32; 7]` (28 bytes) appended in v0.10. The
    // NonExhaustive enum's storage is the max-sized variant; growing
    // it is a minor (forward-compat) bump because older API exes that
    // only know `28` will still load DLLs reporting `32` (extra
    // storage is opaque payload).
    // ABI v0.12 (#580) bumped 32 → 40: `ROutcome` gained
    // `error_detail: ROption<RString>` (+40B), pushing RPollOutcomeVariant
    // to 296B (> 256B = 32 words). 40 words = 320B leaves headroom.
    // ABI v0.14 bumped 40 → 48: `RFeatureTrace` gained six sysman memory
    // fields (mem_sys_used/total_mb + 4 bandwidth u64s = +40B), pushing
    // RPollOutcomeVariant to 336B (> 320B = 40 words). 48 words = 384B.
    // ABI v0.28 bumped 48 → 56: `RFeatureTrace` gained placement-hint fields
    // (+32B incl. padding), pushing RPollOutcomeVariant to 416B (> 384B).
    // 56 words = 448B.
    // The tokenize fields (v0.29) and the v0.32 `prefill_forwards` + `prefill_group_fwd_id` grew RPollOutcomeVariant
    // to 456B (> 448B = 56 words). ABI v0.32 bumped 56 -> 64 words = 512B (layout change). The test
    // `feature_trace_prefill_forward_fields` (laiath-engine/src/prefill_group.rs) asserts
    // `size_of::<RPollOutcomeVariant>() <= 64 words`.
    // ABI v0.38 bumped 64 -> 72 words = 576B: `RFeatureTrace` gained `route` + `route_reason` (+40B).
    size = [usize; 72],
    traits(Debug, Clone),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
#[allow(clippy::large_enum_variant)] // ABI-stable enum; boxing a variant would change the FFI layout
pub enum RPollOutcomeVariant {
    /// One streaming event is available; consume and poll again.
    Event(RTokenEvent),
    /// No event ready within the polling window; the API exe SHOULD
    /// retry (after observing client-disconnect, deadline, etc.).
    Timeout,
    /// Generation has finished. No further events will arrive on
    /// this handle; the handle MUST be closed via the engine's
    /// per-handle drop.
    Done(ROutcome),
}

/// Public, non-exhaustive alias for [`RPollOutcomeVariant`].
pub type RPollOutcome = NonExhaustiveFor<RPollOutcomeVariant>;

// =============================================================================
// === Errors ==================================================================
// =============================================================================

/// Coarse error class for FFI-returned errors. The API exe maps
/// these onto its `ApiError` taxonomy / HTTP status codes.
#[repr(u8)]
#[derive(StableAbi, Debug, Clone, Copy, PartialEq, Eq)]
#[sabi(kind(WithNonExhaustive(
    size = [u8; 4],
    traits(Debug, Clone, PartialEq, Eq),
)))]
#[sabi(with_constructor)]
#[non_exhaustive]
pub enum EngineErrorKindVariant {
    /// Caller passed an invalid / closed `REngineHandle`.
    InvalidHandle,
    /// Caller passed an out-of-range / malformed argument
    /// (e.g. negative `max_tokens`).
    InvalidArg,
    /// Engine could not allocate (host or device).
    OutOfMemory,
    /// Engine observed a cancel before / during execution. The API
    /// exe typically maps this onto a graceful client-disconnect, not
    /// an HTTP 500.
    Cancelled,
    /// Engine-internal failure (panic-converted, kernel error,
    /// assertion). Generally a 500.
    EngineInternal,
    /// Model-loading failure (bad GGUF, missing tokenizer, mismatched
    /// quant). Generally a 503 at startup.
    ModelLoad,
    /// ABI-version handshake refused the engine. The API exe SHOULD
    /// log and exit; this is unrecoverable.
    AbiSkew,
    /// `engine_init` was called twice with a different `gguf_path`. The
    /// cdylib only supports one model per process; the api exe MUST
    /// load a separate cdylib instance to serve a second model. Added
    /// in ABI v0.3 (δ-3 commit 4.1).
    ModelAlreadyInitialized,
    /// Engine-side initialization (`engine_init`) failed before any
    /// `engine_open` was attempted. The `message` field carries the
    /// underlying construction error (GGUF open, GPU init, model
    /// weights load, scheduler/cache construction). Added in ABI v0.3
    /// (δ-3 commit 4.1).
    EngineInitFailed,
}

/// Public, non-exhaustive alias for [`EngineErrorKindVariant`].
pub type EngineErrorKind = NonExhaustiveFor<EngineErrorKindVariant>;

/// Error type returned by every `EngineRoot` method. Mirrors the
/// `RBoxError` carry pattern used by `abi_stable` itself, but adds a
/// coarse `kind` discriminant so the API exe can branch without
/// downcasting an opaque error.
#[repr(C)]
#[derive(StableAbi, Debug)]
pub struct EngineError {
    /// Coarse class — the API exe branches on this.
    pub kind: EngineErrorKind,
    /// Human-readable message (English; logged, not user-facing).
    pub message: RString,
    /// Underlying boxed cause, when one exists. `None` for
    /// engine-synthesized errors (e.g. `InvalidHandle`).
    pub source: ROption<RBoxError>,
}

// =============================================================================
// === Forward-compat extras ===================================================
// =============================================================================

/// Per-engine close / shutdown statistics. Returned by the engine's
/// graceful-shutdown FFI (lands in α-3 alongside `EngineRoot`).
#[repr(C)]
#[derive(StableAbi, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineCloseStats {
    /// Number of in-flight sessions that were flushed (vs dropped) at
    /// shutdown.
    pub flushed_sessions: u32,
}

// =============================================================================
// === α-3 hooks (kept last to minimise merge conflicts with α-2) ==============
// =============================================================================

// α-3: EngineRoot RootModule trait + catch_engine_panic helper.
// Kept as the very last lines of this file to minimise merge conflicts
// with α-2's parallel edits to the type definitions above.
pub mod root;
pub use root::*;

// =============================================================================
// === α-4 — NonExhaustive enforcement (compile-time gate, ADR-2) ==============
// =============================================================================
//
// Every PUBLIC enum exported from `laiath-engine-abi` MUST be a
// `NonExhaustive<…>` wrapper (research-plan §2.2 / ADR-2). Wrapping a
// bare enum after release is itself a major ABI break, so the gate
// catches a forgotten wrapper at COMPILE time, not at PR review.
//
// How it works:
//
// - Sealed trait `enforce::IsNonExhaustive` is implemented ONLY for
//   `abi_stable::nonexhaustive_enum::NonExhaustive<_, _, _>`.
// - The const block at the bottom calls a `_assert_ne::<T>()` helper
//   bounded by that trait, once for every public enum alias.
// - Adding a new public enum alias without adding it to the list
//   passes (the new enum has no assertion). To guarantee NEW enums
//   are caught, run the doc-test `compile_fail_bare_enum` at PR time
//   AND add the new alias to the list — both. Reviewers gate on the
//   list growing in lockstep with public enum aliases.
//
// Limitation: the gate cannot enumerate "every public enum" at
// compile time without proc-macro / build.rs introspection. The
// list-based assertion + the compile_fail doc-test together are
// the agreed minimum.
//
// To audit:
//
//     # Confirm every alias in the list still compiles.
//     cargo build -p laiath-engine-abi
//
//     # Demonstrate a bare enum cannot pass the gate (negative test).
//     cargo test -p laiath-engine-abi --doc enforce
//
#[doc(hidden)]
pub mod enforce {
    /// Sealed marker trait — implemented only for
    /// `abi_stable::nonexhaustive_enum::NonExhaustive<_, _, _>`.
    pub trait IsNonExhaustive: sealed::Sealed {}
    impl<T, S, I> IsNonExhaustive
        for ::abi_stable::nonexhaustive_enum::NonExhaustive<T, S, I>
    {
    }

    /// Compile-time assertion: instantiating this for type `T`
    /// requires `T: IsNonExhaustive` ⇒ `T` is a `NonExhaustive<…>`.
    ///
    /// Negative test (a bare enum cannot satisfy the gate):
    ///
    /// ```compile_fail
    /// pub enum BareEnum { A, B }
    /// laiath_engine_abi::enforce::_assert_ne::<BareEnum>();
    /// ```
    ///
    /// Positive test (each shipped public alias passes):
    ///
    /// ```
    /// laiath_engine_abi::enforce::_assert_ne::<laiath_engine_abi::RRole>();
    /// laiath_engine_abi::enforce::_assert_ne::<laiath_engine_abi::RTokenEvent>();
    /// ```
    pub fn _assert_ne<T: IsNonExhaustive>() {}

    mod sealed {
        pub trait Sealed {}
        impl<T, S, I> Sealed
            for ::abi_stable::nonexhaustive_enum::NonExhaustive<T, S, I>
        {
        }
    }
}

#[allow(dead_code)]
const _NONEXHAUSTIVE_ENFORCEMENT: fn() = || {
    // EVERY public enum alias goes here. ADR-2 mandates day-1
    // NonExhaustive wrapping; adding an enum without adding it to
    // this list bypasses the gate (manual review still catches it,
    // but this gate gives compile-time defense in depth).
    //
    // ROutcome and EngineError are STRUCTS, not enums — they don't
    // belong here. RKv is a struct (its `value: RKvVariant` field
    // is the enum part).
    enforce::_assert_ne::<RRole>();
    enforce::_assert_ne::<RContentPart>();
    enforce::_assert_ne::<RToolChoice>();
    enforce::_assert_ne::<RResponseFormat>();
    enforce::_assert_ne::<RMirostat>();
    enforce::_assert_ne::<RKvVariant>();
    enforce::_assert_ne::<RFinishReason>();
    enforce::_assert_ne::<RTokenEvent>();
    enforce::_assert_ne::<RPollOutcome>();
    enforce::_assert_ne::<EngineErrorKind>();
    enforce::_assert_ne::<RLogFieldValue>();
    enforce::_assert_ne::<RCacheControl>();
};

#[cfg(test)]
mod tests {
    use super::*;
    use abi_stable::nonexhaustive_enum::NonExhaustive;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_frames_round_trip() {
        let part: RContentPart = NonExhaustive::new(RContentPartVariant::VideoFrames {
            frames: RVec::from(vec![RVec::from(vec![1u8, 2, 3]), RVec::from(vec![4u8, 5])]),
            fps: 29.97,
            frames_indices: RVec::from(vec![0u32, 7]),
            total_num_frames: 120,
        });
        match part.as_enum() {
            Ok(RContentPartVariant::VideoFrames { frames, fps, frames_indices, total_num_frames }) => {
                assert_eq!(frames.len(), 2);
                assert_eq!(frames[0].as_slice(), &[1u8, 2, 3]);
                assert_eq!(frames[1].as_slice(), &[4u8, 5]);
                assert_eq!(*fps, 29.97);
                assert_eq!(frames_indices.as_slice(), &[0u32, 7]);
                assert_eq!(*total_num_frames, 120);
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }
}
