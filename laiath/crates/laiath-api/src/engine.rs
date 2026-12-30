// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Engine dispatcher: a thin HTTP adapter dispatching through
//! `EngineRootRef` to a loaded `laiath_engine_*.dll`.
//!
//! Handlers submit `Job`s via a `std::sync::mpsc::Sender<Job>`. Per-job
//! outputs return on a bounded `tokio::sync::mpsc::Sender<TokenEvent>`
//! (streamed tokens, capacity [`TOK_CHANNEL_CAPACITY`]) plus a
//! `tokio::sync::oneshot::Sender<Outcome>`
//! (final usage + finish reason).
//!
//! Invariants (see `.laiath/tasks/04-18-openai-api-support/plan.md`):
//! - `Session` per-request; radix prefix tree for KV reuse across requests.
//! - `</think>` detection (ADR-4): performed ENGINE-SIDE (issue #514), where
//!   the token ids and per-slot UTF-8 buffering live. The engine resolves
//!   `tokenizer.token_id("</think>")` at admission, splits output before the
//!   boundary into `RTokenEventVariant::Reasoning` and after into `Content`
//!   (token-id fast path drops the boundary token's text; 16-char
//!   text-rolling-window fallback when the vocab lacks a single-token
//!   `</think>`). The api forwards the request `thinking` flag as the
//!   `engine.thinking` extras KV (`merge_request_extras`) and maps the
//!   engine's `Reasoning` events to `delta.reasoning_content`. The api-side
//!   `think_detect.rs` copy is now orphaned (deletion horizon: follow-up).
//! - Streaming output runs through `Utf8Flusher` so BPE byte splits across
//!   tokens don't surface as U+FFFD mojibake (ADR-6).
//! - `FinishReason::Cancelled` on `tok_tx.is_closed()` between decode steps.

use std::sync::Arc;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use tokio::sync::{mpsc::Sender, oneshot};

use crate::engine_metrics::EngineMetrics;
use crate::engine_request::EngineRequest;
use crate::error::ApiError;
use crate::protocol::openai::schema::{FinishReason, ModelCard};

// ---------------------------------------------------------------------------
// Public Job protocol
// ---------------------------------------------------------------------------

/// Bounded capacity for the per-request token channel (F4). A slow client
/// that stops draining `tok_rx` fills this buffer; the producer
/// (`drive_request`) then sees `TrySendError::Full`. `Full` is treated as
/// transient back-pressure, NOT an immediate cancel: the producer applies a
/// bounded grace window (see `forward_or_cancel`) — retrying the send across
/// short async backoffs while the consumer drains — and only cancels if the
/// channel is STILL full after the full window (or the
/// receiver was dropped meanwhile). This avoids spuriously cancelling a
/// back-pressured-but-alive consumer (WL-11: co-batched sessions filling their
/// channels in lockstep) while keeping host-RSS bounded at ~4096 TokenEvents.
/// Doubles as the F3 disconnect-stop bound: on client disconnect axum drops
/// `tok_rx`, so the producer sees `Closed` and cancels promptly.
pub const TOK_CHANNEL_CAPACITY: usize = 4096;

/// One unit of output from the engine to the handler.
#[derive(Debug)]
pub enum TokenEvent {
    /// A chunk of regular assistant content (routed to `delta.content`).
    Content(String),
    /// A content chunk WITH per-token log-probabilities (#512). Routed to
    /// `delta.content` exactly like [`Content`], additionally carrying the
    /// chosen token's logprob and the top-k alternatives (already detokenized
    /// to text by the consumer). Emitted in place of `Content` when the
    /// request enabled `logprobs`.
    ContentLogprob {
        text: String,
        token_id: u32,
        logprob: f32,
        /// Top-k alternatives as `(token_text, token_id, logprob)`.
        top: Vec<(String, u32, f32)>,
        /// This token's raw decoded bytes (#532 Item A). Authoritative for the
        /// OpenAI `logprobs.content[].bytes` field and for reconstructing
        /// multi-token (byte-fallback) glyphs; `text` may be `""` for a partial
        /// byte-fallback token.
        bytes: Vec<u8>,
    },
    /// A chunk of chain-of-thought content (routed to `delta.reasoning_content`).
    Reasoning(String),
    /// A complete or partial tool-call delta (routed to `delta.tool_calls[]`).
    ToolCall(crate::protocol::openai::schema::ToolCallDelta),
    /// Emitted once, immediately after prefill completes. Carries the real
    /// prompt token count so the Anthropic streaming handler can delay
    /// `message_start` until the authoritative count is known (RT2a).
    PrefillDone { prompt_tokens: u32 },
}

/// Per-request feature activation trace. Each field records whether
/// a specific feature's code path was exercised during this request.
/// Serialized into `laiath_metrics.features` in the API response.
#[derive(Clone, Debug, serde::Serialize)]
pub struct FeatureTrace {
    /// M1: KV source tier of the radix reuse: `None` (0) = no reuse,
    /// 4 = GPU, 5 = host RAM, 6 = NVMe (1-3 reserved).
    pub m1_hit_tier: Option<u8>,
    /// M1 (ABI v0.25): same encoding as `m1_hit_tier`, for the recurrent-state
    /// source (GDN snapshot, or the Gemma4 SWA window); `None` (0) = no state reuse.
    pub m1_state_tier: Option<u8>,
    /// M1: Which tiers this request's session was stored to on completion.
    /// Always empty after ABI v0.7 — preserved on the wire for backward
    /// compatibility with consumers that JSON-decode the field.
    pub m1_stored_tiers: Vec<u8>,
    /// M3: True when GPU batched kernel processed multiple requests in one dispatch.
    /// Convenience alias for `m3_batched_decode_steps > 0` — kept for
    /// back-compat with consumers that just want a yes/no.
    pub m3_batched_gpu: bool,
    /// M3: number of decode steps for this request that ran through the
    /// batched-N kernel path (`batched_decode_n_sessions`). Compared
    /// against `m3_decode_steps_total` to compute the batched fraction.
    /// `0` means no decode step took the batched path for this request,
    /// regardless of the server's `--max-concurrent` setting.
    pub m3_batched_decode_steps: u32,
    /// M3: total decode steps for this request (batched + sequential
    /// fallbacks). Equal to per-request decode-step count.
    pub m3_decode_steps_total: u32,
    /// M3 (ABI v0.11): number of MTP draft phases this request
    /// participated in via `step_spec_draft_batched`. `0` means the
    /// per-session `step_spec_draft` fall-through served this request,
    /// regardless of `--max-concurrent`. Surfaced so observers can
    /// prove the new batched-draft kernel path actually fired.
    pub m3_batched_draft_steps: u32,
    /// Number of `run_prefill_chunk` calls — `>1` ⇒ chunked prefill
    /// fired (long prompt split into `prefill_chunk_size` chunks).
    pub prefill_chunk_count: u32,
    /// M5: Draft tokens proposed by MTP (None if MTP disabled).
    pub m5_mtp_drafted: Option<u32>,
    /// M5: Draft tokens accepted after verification.
    pub m5_mtp_accepted: Option<u32>,
    /// M5 (ADR-008 R6): Verify rounds where draft step 0 survived
    /// (`accepted >= 1`). `None` if MTP disabled. Qwen MTP only — always
    /// `None`/0 for Gemma 4 MTP slots.
    pub m5_mtp_step0_survived: Option<u32>,
    /// M5 (ADR-008 R6): Verify rounds where draft step 1 survived
    /// (`accepted >= 2`, k=2 draft depth only). `None` if MTP disabled.
    pub m5_mtp_step1_survived: Option<u32>,
    /// M6: Whether grammar-constrained decoding was active.
    pub m6_grammar_active: bool,
    /// M6: Number of tokens where grammar mask was applied.
    pub m6_grammar_constrained: u32,
    /// M5 (ABI v0.3): Total wall-clock ms spent in MTP draft passes.
    pub m5_draft_ms_total: Option<u32>,
    /// M5 (ABI v0.3): Total wall-clock ms spent in MTP verify passes.
    pub m5_verify_ms_total: Option<u32>,
    /// M5 (ABI v0.3): Number of complete draft+verify cycles.
    pub m5_cycles: Option<u32>,
    /// M2 (ABI v0.3): Whether radix prefix tree was hit.
    pub m2_radix_hit: Option<bool>,
    /// M2 (ABI v0.3): Tokens reused from radix snapshot.
    pub m2_radix_matched_tokens: Option<u32>,
    /// M2 (ABI v0.25): radix KV-entry admission matched length
    /// (`MatchResult.matched_len`); `>= m2_radix_matched_tokens`. Reported even
    /// when no snapshot is reused (not gated on the tier fields); 0 only when
    /// no entry matched.
    pub m2_radix_kv_matched_tokens: Option<u32>,
    /// M2 (ABI v0.3): Tokens replayed past the snapshot.
    pub m2_radix_replayed_tokens: Option<u32>,
    /// Memory (ABI v0.4): Per-request peak host RSS in MB.
    pub mem_peak_host_rss_mb: Option<u32>,
    /// Memory (ABI v0.4): Per-request peak USM/device-allocator MB.
    pub mem_peak_device_mb: Option<u32>,
    /// Memory (ABI v0.4): Peak KV cache (paged) bytes in MB. Always 0
    /// today — paged-pool occupancy is not yet exposed via a cheap
    /// atomic on `BlockPool`; the previous tier-2 LRU bytes contributor
    /// was removed alongside the session-level tier cache.
    pub mem_peak_kv_mb: Option<u32>,
    /// Memory (ABI v0.4): GDN linear-attention state size in MB (constant).
    pub mem_gdn_state_mb: Option<u32>,
    /// Frequency (ABI v0.10): per-request peak GPU clock in MHz, sourced
    /// from sysman. `None` when the engine reports 0 (sysman unavailable
    /// in this build / on this driver).
    pub peak_gpu_freq_mhz: Option<u32>,
    /// Frequency (ABI v0.10): per-request minimum GPU clock in MHz.
    pub min_gpu_freq_mhz: Option<u32>,
    /// Frequency (ABI v0.10): bitwise-OR of every observed
    /// `throttleReasons` mask. `None` when the engine reports 0 (no
    /// throttle observation, or sysman unavailable). Bits decode per the
    /// L0 sysman spec (`zes_freq_throttle_reason_flags_t`).
    pub gpu_freq_throttle_mask: Option<u32>,
    /// Frequency (ABI v0.10): per-request GPU clock histogram. Bucket
    /// boundaries `[0, 500, 800, 1100, 1400, 1700, 2000, ∞)` MHz.
    /// `None` when sysman was disabled and all buckets are zero.
    pub gpu_freq_buckets: Option<[u32; 7]>,
    /// Memory (ABI v0.14): per-request peak system-wide GPU memory USED
    /// in MB, from the sysman `zesMemoryGetState` sampler. `None` when
    /// the engine reports 0 (sysman off, or no enumerable memory module).
    /// Populated on LNL iGPU (shared UMA pool). Cross-process view,
    /// distinct from `mem_peak_device_mb` (LAIATH's own USM tracker).
    pub mem_sys_used_mb: Option<u32>,
    /// Memory (ABI v0.14): system-wide GPU memory TOTAL in MB. `None`
    /// when the engine reports 0.
    pub mem_sys_total_mb: Option<u32>,
    /// Memory bandwidth (ABI v0.14): rollover-aware read-counter delta
    /// over the request (native counter unit — bytes or 32B transactions,
    /// driver dependent). `None` when 0 (bandwidth unavailable).
    pub mem_bw_read_delta: Option<u64>,
    /// Memory bandwidth (ABI v0.14): rollover-aware write-counter delta
    /// over the request. `None` when 0.
    pub mem_bw_write_delta: Option<u64>,
    /// Memory bandwidth (ABI v0.14): last observed `maxBandwidth` in
    /// bytes/sec. `None` when 0.
    pub mem_bw_max_bytes_per_s: Option<u64>,
    /// Memory bandwidth (ABI v0.14): microseconds spanned by the
    /// read/write deltas. `None` when 0.
    pub mem_bw_elapsed_us: Option<u64>,
    /// SSD MoE (ABI v0.15): number of expert lookups satisfied from the
    /// host-side pool cache. `None` when SSD pool is disabled.
    pub ssd_expert_hits: Option<u64>,
    /// SSD MoE (ABI v0.15): number of expert lookups that missed the pool
    /// and required an SSD read. `None` when SSD pool is disabled.
    pub ssd_expert_misses: Option<u64>,
    /// ADR-007 §2.6: bytes moved per decode token (weights + KV + GDN state).
    /// `None` when the engine reports 0 (non-bf16 KV — formula not applicable).
    pub decode_bytes_per_token: Option<u64>,
    /// M1 (ABI v0.26): resolved GDN snapshot eviction policy for this request
    /// ("GEOMETRIC" | "RECENT" | "UNIFORM_PREFIX"); `None` = not reported.
    pub gdn_snapshot_policy: Option<String>,
    /// M1 (ABI v0.26): where the policy came from ("server_default" |
    /// "evict_policy" | "topology"); `None` = not reported.
    pub gdn_snapshot_policy_src: Option<String>,
    /// Placement hint (ABI v0.28): tier requested (0..=3); 255 = no hint.
    pub hint_tier_requested: u8,
    /// Placement hint (ABI v0.28): tier applied (0..=3); 255 = no hint.
    pub hint_tier_applied: u8,
    /// Placement hint (ABI v0.28): cumulative p=3 pins degraded.
    pub hint_p3_degraded_total: u64,
    /// Placement hint (ABI v0.28): p=3 pin budget in bytes.
    pub pin_budget_bytes: u64,
    /// Placement hint (ABI v0.28): bytes currently pinned.
    pub pinned_bytes: u64,
    /// Tokenize reuse (ABI v0.29): rendered-text -> token-ids wall time in ms.
    pub tokenize_ms: f64,
    /// Tokenize reuse (ABI v0.29): prompt tokens served from the reuse table.
    pub tokenize_reused_tokens: u64,
    /// Tokenize reuse (ABI v0.29): 16 lower-hex chars of the prompt token-id
    /// hash; absent when the engine reports 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_ids_hash: Option<String>,
    /// ABI v0.32: prefill forwards this request's prompt ran in (1 for a batched-group member, 0 for a full
    /// radix hit). Not serialized (`laiath_metrics.features` is unchanged); read by `/v1/decisions` (CT-4).
    #[serde(skip)]
    pub prefill_forwards: u32,
    /// ABI v0.32: id of the group forward this request ran in (0 = not grouped). Not serialized.
    #[serde(skip)]
    pub prefill_group_fwd_id: u64,
    /// ABI v0.38: speculation route of a qwen4moe request (`spec`, `ar`, `df2_batch`); `None` for every other
    /// model. Not serialized here: it is surfaced as `usage.route` (`route_reason` likewise).
    #[serde(skip)]
    pub route: Option<String>,
    /// ABI v0.38: why the request took `route` (`ok`, `images`, `grammar`, `igpu_no_ragged`, ...). Not serialized here.
    #[serde(skip)]
    pub route_reason: Option<String>,
}

impl Default for FeatureTrace {
    fn default() -> Self {
        Self {
            m1_hit_tier: None,
            m1_state_tier: None,
            m1_stored_tiers: Vec::new(),
            m3_batched_gpu: false,
            m3_batched_decode_steps: 0,
            m3_decode_steps_total: 0,
            m3_batched_draft_steps: 0,
            prefill_chunk_count: 0,
            m5_mtp_drafted: None,
            m5_mtp_accepted: None,
            m5_mtp_step0_survived: None,
            m5_mtp_step1_survived: None,
            m6_grammar_active: false,
            m6_grammar_constrained: 0,
            m5_draft_ms_total: None,
            m5_verify_ms_total: None,
            m5_cycles: None,
            m2_radix_hit: None,
            m2_radix_matched_tokens: None,
            m2_radix_kv_matched_tokens: None,
            m2_radix_replayed_tokens: None,
            mem_peak_host_rss_mb: None,
            mem_peak_device_mb: None,
            mem_peak_kv_mb: None,
            mem_gdn_state_mb: None,
            peak_gpu_freq_mhz: None,
            min_gpu_freq_mhz: None,
            gpu_freq_throttle_mask: None,
            gpu_freq_buckets: None,
            mem_sys_used_mb: None,
            mem_sys_total_mb: None,
            mem_bw_read_delta: None,
            mem_bw_write_delta: None,
            mem_bw_max_bytes_per_s: None,
            mem_bw_elapsed_us: None,
            ssd_expert_hits: None,
            ssd_expert_misses: None,
            decode_bytes_per_token: None,
            gdn_snapshot_policy: None,
            gdn_snapshot_policy_src: None,
            hint_tier_requested: 255,
            hint_tier_applied: 255,
            hint_p3_degraded_total: 0,
            pin_budget_bytes: 0,
            pinned_bytes: 0,
            tokenize_ms: 0.0,
            tokenize_reused_tokens: 0,
            prompt_ids_hash: None,
            prefill_forwards: 0,
            prefill_group_fwd_id: 0,
            route: None,
            route_reason: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Outcome {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub reasoning_tokens: u32,
    pub content_tokens: u32,
    pub prefill_ms: u64,
    pub decode_ms: u64,
    pub server_ttft_ms: u64,
    pub finish_reason: FinishReason,
    /// 2026-05-26 — System-level decode wall-clock during this
    /// request's decode phase. Equals the union of GPU-busy time across
    /// ALL concurrent sessions while this request was decode-active.
    /// When N sessions ride one batched kernel call, that call's
    /// wall-clock is counted ONCE here. `decode_tps_sys =
    /// sys_decode_tokens_delta / (sys_decode_active_ms / 1000)`
    /// represents system throughput, distinct from per-session
    /// `decode_tps` which is `content_tokens / decode_ms` for this
    /// slot only.
    pub sys_decode_active_ms: u64,
    /// Sum of decode tokens emitted across ALL concurrent sessions
    /// during this request's decode phase. Pairs with
    /// `sys_decode_active_ms` to compute system TPS.
    pub sys_decode_tokens: u64,
    /// oMLX convention: prompt_tokens - cached_tokens. Set by the engine
    /// thread from the tiered-cache hit/miss outcome.
    pub actual_prefill_tokens: u32,
    /// cached_tokens / prompt_tokens, [0.0, 1.0].
    pub cache_efficiency: f32,
    /// Global expert-cache hit rate at response time (MoE models only).
    pub expert_cache_hit_rate: f32,
    /// Snapshot of process-wide TTFT/ITL histograms at completion time
    /// (Plan v3 C5b). `None` when the engine wasn't given an
    /// `EngineMetrics` handle (e.g. test harnesses).
    pub histograms: Option<crate::engine_metrics::HistogramSnapshot>,
    /// Per-request feature activation trace (M1-M6).
    pub features: FeatureTrace,
    /// Human-readable reason carried for error-class finishes
    /// (`InvalidRequest` admission rejection; `#580` decode-step `Error`).
    /// `None` on normal completion.
    pub error_detail: Option<String>,
    /// Scheduler concurrent-slot index (0-based). Used by --request-log
    /// to group multi-turn sessions into swimlane rows.
    pub session_slot: u32,
    /// The `stop_sequences` / `stop` entry that terminated generation, if
    /// any (issue #1100 gap #4). Enforced API-side in the per-request poll
    /// loop (`dll_path::drive_request`) — the engine itself only knows
    /// token-ID stopping. `None` on every other finish reason. The
    /// Anthropic handler promotes this to `StopReason::StopSequence` /
    /// `MessagesResponse.stop_sequence`; OpenAI has no separate wire
    /// signal for it (a stop-sequence hit reports `finish_reason: "stop"`
    /// same as a natural EOS, per the OpenAI contract).
    pub matched_stop_sequence: Option<String>,
}

pub struct ChatJob {
    /// Neutral engine input (Plan v3 R2 / Policy P3). All API surfaces
    /// translate their own request type into this before submitting.
    pub engine_request: EngineRequest,
    pub tok_tx: Sender<TokenEvent>,
    pub done: oneshot::Sender<Result<Outcome, ApiError>>,
    pub arrived_at: Instant,
}

pub enum Job {
    Chat(ChatJob),
    /// The N question jobs of one batched `/v1/decisions` request (CT-1). The engine handles are opened in
    /// order before any is polled; the engine runs the members' prompts as one prefill forward.
    Group(Vec<ChatJob>),
}

/// Tuple returned by [`spawn_engine`]: job channel, immutable model
/// metadata, the process-wide [`EngineMetrics`] handle, and the engine
/// thread join handle.
pub type SpawnedEngine = (
    mpsc::Sender<Job>,
    ModelCard,
    Arc<EngineMetrics>,
    thread::JoinHandle<()>,
);

// ---------------------------------------------------------------------------
// Content / reasoning router
// ---------------------------------------------------------------------------

/// Routes flushed UTF-8 chunks into Content / Reasoning / ToolCall events.
/// One instance per request, stored in the per-request DLL driver state
/// (`dll_path::drive_request`).
///
/// The cdylib drivers emit `<tool_call>...</tool_call>` markers as plain
/// `RTokenEventVariant::Content` text when grammar enforces tool_choice
/// (see laiath-engine's grammar wiring), and the api-side router converts
/// those markers into structured `TokenEvent::ToolCall(...)` deltas before
/// downstream response shaping (OpenAI / Anthropic) sees them.
struct Router {
    arch: String,
    parser: Box<dyn crate::tool_parser::ToolCallParser>,
    any_tool_call_emitted: bool,
    suppress_tool_calls: bool,
    /// Gemma4 empty-thinking-block hold-back: `Some(buf)` while
    /// the START of the output still matches [`GEMMA4_EMPTY_THINK`]; `None` once resolved
    /// (and from the start for every other arch).
    think_hold: Option<String>,
    /// Set once when the hold-back resolves: `Some(true)` = the empty block was dropped,
    /// `Some(false)` = the held text was released unchanged. Read by `take_think_resolution`.
    think_resolution: Option<bool>,
    /// `parallel_tool_calls=false` on an arch with no grammar to enforce it (gemma4):
    /// tool-call deltas whose index is at or above this cap are dropped, so the client sees at most
    /// this many calls. `None` = no cap (every other request and arch).
    max_tool_calls: Option<u32>,
    /// gemma4 thinking-on splitter (C-THINK-SPLIT): `Some` only for a gemma4 request with thinking
    /// enabled; it replaces `think_hold`. `None` = the router behaves exactly as without it.
    think_split: Option<ThinkSplit>,
    /// inkling2_loop reasoning splitter (WP6a): `Some` for every inkling2_loop request.
    ink_split: Option<Inkling2Split>,
    /// muse-glimmer message splitter: `Some` for every muse-glimmer chat request (disarmed by a raw prompt).
    mg_split: Option<MuseGlimmerSplit>,
    /// inkling2_loop (and muse-glimmer) with explicit thinking off: the template has no off switch (effort "none"
    /// still lets the model write a short thought), so the split thought text is dropped and
    /// reasoning is non-empty only when thinking is on (V05, modelenable-tier-run.md:26).
    ink_drop_reasoning: bool,
    /// Set per `route` call: the splitter swallowed the whole text (marker piece, held prefix,
    /// thought text) and fed nothing to the parser, so the token adds no logprob entry.
    swallowed_by_split: bool,
    /// `/v1/completions` with `engine.raw_prompt=true`: the caller wrote the prompt (it may enable
    /// thinking itself), so the hold-back drops only the empty leads and releases any other text
    /// unchanged (V18 `G4 THINK raw_prefix`); the WP10e non-empty block drop is chat-only.
    raw_prompt: bool,
    /// The client asked for a streamed reply: tool calls go out as the parser's incremental
    /// deltas (name and id first, then argument fragments) instead of one delta per finished
    /// call, so a long call keeps the stream moving. Non-streamed replies keep `feed`.
    stream_tool_calls: bool,
    /// Set by `finish`: a streamed call was still open when generation ended (its name and
    /// maybe argument fragments are on the wire, its close tag never came), so the reply is not
    /// promoted to `ToolCalls`.
    stream_call_cut: bool,
    /// A streamed call reached its close tag: the reply has at least one complete call, so a
    /// later cut call does not stop the `ToolCalls` promotion.
    stream_call_completed: bool,
}

pub(crate) const GEMMA4_THINK_OPEN: &str = "<|channel>thought\n";
pub(crate) const GEMMA4_THINK_CLOSE: &str = "<channel|>";
pub(crate) const GEMMA4_CALL_OPEN: &str = "<|tool_call>";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ThinkState {
    Start,
    InThought,
    Answer,
}

/// Result of one [`ThinkSplit::feed`]: thought text, text for the tool-call parser (`None` = nothing
/// is routed to it), and the resolution of the Start hold (`Some(true)` = an OPEN marker was seen,
/// `Some(false)` = the held text was released unchanged).
pub(crate) struct ThinkOut {
    pub(crate) reasoning: String,
    pub(crate) answer: Option<String>,
    pub(crate) resolution: Option<bool>,
}

/// gemma4 `<|channel>thought\n ... <channel|>` splitter over the Content text stream.
pub(crate) struct ThinkSplit {
    state: ThinkState,
    buf: String,
    /// Started in `InThought` (open thought in the prompt) and nothing seen yet: the model may
    /// still write the OPEN marker itself (V03: a served template without the thought tail), so a
    /// leading OPEN is held while it is a prefix and dropped once whole.
    lead_open: bool,
}

impl ThinkSplit {
    pub(crate) fn new(open_in_prompt: bool) -> Self {
        Self {
            state: if open_in_prompt { ThinkState::InThought } else { ThinkState::Start },
            buf: String::new(),
            lead_open: open_in_prompt,
        }
    }

    fn holding(&self) -> bool {
        self.state == ThinkState::Start
    }

    /// Length of the longest suffix of `buf` that is a strict prefix of CLOSE or CALL_OPEN
    /// (both ASCII, so the cut is a char boundary).
    fn partial_suffix_len(buf: &str) -> usize {
        let b = buf.as_bytes();
        for k in (1..=b.len().min(GEMMA4_CALL_OPEN.len() - 1)).rev() {
            let suf = &b[b.len() - k..];
            for m in [GEMMA4_THINK_CLOSE, GEMMA4_CALL_OPEN] {
                if k < m.len() && m.as_bytes().starts_with(suf) {
                    return k;
                }
            }
        }
        0
    }

    pub(crate) fn feed(&mut self, text: &str) -> ThinkOut {
        let mut out = ThinkOut { reasoning: String::new(), answer: None, resolution: None };
        if self.state == ThinkState::Answer {
            out.answer = Some(text.to_string());
            return out;
        }
        self.buf.push_str(text);
        if self.state == ThinkState::Start {
            if let Some(rest) = self.buf.strip_prefix(GEMMA4_THINK_OPEN) {
                self.buf = rest.to_string();
                self.state = ThinkState::InThought;
                out.resolution = Some(true);
            } else if GEMMA4_THINK_OPEN.starts_with(self.buf.as_str()) {
                return out;
            } else {
                self.state = ThinkState::Answer;
                out.resolution = Some(false);
                out.answer = Some(std::mem::take(&mut self.buf));
                return out;
            }
        }
        // InThought
        if self.lead_open {
            if let Some(rest) = self.buf.strip_prefix(GEMMA4_THINK_OPEN) {
                self.buf = rest.to_string();
                self.lead_open = false;
            } else if GEMMA4_THINK_OPEN.starts_with(self.buf.as_str()) {
                return out;
            } else {
                self.lead_open = false;
            }
        }
        let close = self.buf.find(GEMMA4_THINK_CLOSE).map(|i| (i, GEMMA4_THINK_CLOSE.len()));
        let call = self.buf.find(GEMMA4_CALL_OPEN).map(|i| (i, 0));
        let hit = match (close, call) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (a, b) => a.or(b),
        };
        if let Some((i, skip)) = hit {
            out.reasoning = self.buf[..i].to_string();
            let rest = self.buf[i + skip..].to_string();
            self.buf.clear();
            self.state = ThinkState::Answer;
            if !rest.is_empty() {
                out.answer = Some(rest);
            }
        } else {
            let keep = Self::partial_suffix_len(&self.buf);
            let cut = self.buf.len() - keep;
            out.reasoning = self.buf[..cut].to_string();
            self.buf = self.buf[cut..].to_string();
        }
        out
    }
}

const INK_THINK_OPEN: &str = "<|content_thinking|>";
const INK_TEXT_OPEN: &str = "<|content_text|>";
const INK_MSG_MODEL: &str = "<|message_model|>";
const INK_END_MESSAGE: &str = "<|end_message|>";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum InkState {
    /// Start of the output: the prompt ends with `<|message_model|>`, so the first block opens
    /// with `<|content_thinking|>` or `<|content_text|>`.
    Start,
    InThought,
    /// After `<|end_message|>` of the thought: drop one `[<|message_model|>]<|content_text|>` lead.
    Lead,
    Answer,
}

/// inkling2_loop `<|content_thinking|>R<|end_message|>[<|message_model|><|content_text|>]A`
/// splitter over the Content text stream. Reasoning + answer + dropped markers = raw text.
/// Any other start or lead (for example a tool-call header) is released unchanged.
pub(crate) struct Inkling2Split {
    state: InkState,
    buf: String,
    /// Drop `<|end_message|>` from answer text (no-tools / tool_choice none: no parser strips it).
    drop_end: bool,
    /// Held trailing partial `<|end_message|>` of the answer (`drop_end` only).
    tail: String,
    /// The last `feed` was marker-only text that released held answer bytes: the token adds no
    /// logprob entry (the released bytes belong to the earlier held token's entry).
    marker_release: bool,
}

impl Inkling2Split {
    pub(crate) fn new(drop_end: bool) -> Self {
        Self { state: InkState::Start, buf: String::new(), drop_end, tail: String::new(), marker_release: false }
    }

    /// Answer text with the closing `<|end_message|>` dropped when `drop_end` (the stop id is
    /// `<|content_model_end_sampling|>`, so the message close precedes it in the text); a
    /// trailing partial marker is held. `None` = this call removed a marker and left no text;
    /// a held partial marker yields `Some("")`.
    fn answer_part(&mut self, text: &str) -> Option<String> {
        if !self.drop_end {
            return Some(text.to_string());
        }
        let mut s = std::mem::take(&mut self.tail);
        s.push_str(text);
        let after = s.rfind(INK_END_MESSAGE).map_or(0, |i| i + INK_END_MESSAGE.len());
        let keep = Self::partial_end_len(&s[after..]);
        let cut = s.len() - keep;
        self.tail = s[cut..].to_string();
        let removed = s[..cut].contains(INK_END_MESSAGE);
        let emit = s[..cut].replace(INK_END_MESSAGE, "");
        if removed && emit.is_empty() {
            return None;
        }
        // A marker-only token that releases held bytes emits them without an entry of its own.
        self.marker_release = removed && text.replace(INK_END_MESSAGE, "").is_empty();
        Some(emit)
    }

    fn holding(&self) -> bool {
        self.state == InkState::Start
    }

    /// Length of the longest suffix of `buf` that is a strict prefix of END_MESSAGE.
    fn partial_end_len(buf: &str) -> usize {
        let b = buf.as_bytes();
        for k in (1..=b.len().min(INK_END_MESSAGE.len() - 1)).rev() {
            if INK_END_MESSAGE.as_bytes().starts_with(&b[b.len() - k..]) {
                return k;
            }
        }
        0
    }

    pub(crate) fn feed(&mut self, text: &str) -> ThinkOut {
        let mut out = ThinkOut { reasoning: String::new(), answer: None, resolution: None };
        self.marker_release = false;
        if self.state == InkState::Answer {
            out.answer = self.answer_part(text);
            return out;
        }
        self.buf.push_str(text);
        if self.state == InkState::Start {
            if let Some(rest) = self.buf.strip_prefix(INK_THINK_OPEN) {
                self.buf = rest.to_string();
                self.state = InkState::InThought;
                out.resolution = Some(true);
            } else if let Some(rest) = self.buf.strip_prefix(INK_TEXT_OPEN) {
                // Text-only reply: the lead marker is dropped.
                let rest = rest.to_string();
                self.buf.clear();
                self.state = InkState::Answer;
                out.resolution = Some(true);
                if !rest.is_empty() {
                    out.answer = self.answer_part(&rest);
                }
                return out;
            } else if INK_THINK_OPEN.starts_with(self.buf.as_str()) || INK_TEXT_OPEN.starts_with(self.buf.as_str()) {
                return out;
            } else {
                self.state = InkState::Answer;
                out.resolution = Some(false);
                let b = std::mem::take(&mut self.buf);
                out.answer = self.answer_part(&b);
                return out;
            }
        }
        if self.state == InkState::InThought {
            if let Some(i) = self.buf.find(INK_END_MESSAGE) {
                out.reasoning = self.buf[..i].to_string();
                self.buf = self.buf[i + INK_END_MESSAGE.len()..].to_string();
                self.state = InkState::Lead;
            } else {
                let cut = self.buf.len() - Self::partial_end_len(&self.buf);
                out.reasoning = self.buf[..cut].to_string();
                self.buf = self.buf[cut..].to_string();
                return out;
            }
        }
        // Lead
        let full = format!("{INK_MSG_MODEL}{INK_TEXT_OPEN}");
        let rest = self.buf.strip_prefix(full.as_str()).or_else(|| self.buf.strip_prefix(INK_TEXT_OPEN));
        if let Some(rest) = rest {
            let rest = rest.to_string();
            self.buf.clear();
            self.state = InkState::Answer;
            if !rest.is_empty() {
                out.answer = self.answer_part(&rest);
            }
            // The held lead tokens were the dropped marker: their logprob entries are dropped.
            if out.resolution.is_none() {
                out.resolution = Some(true);
            }
        } else if self.buf.is_empty() || full.starts_with(self.buf.as_str()) || INK_TEXT_OPEN.starts_with(self.buf.as_str()) {
            // still a possible lead: hold
        } else {
            self.state = InkState::Answer;
            let b = std::mem::take(&mut self.buf);
            out.answer = self.answer_part(&b);
            // The held lead text is released unchanged: its logprob entries are re-emitted.
            if out.resolution.is_none() {
                out.resolution = Some(false);
            }
        }
        out
    }

    /// True while text of an undecided lead is buffered (state Lead, buffer non-empty): the
    /// tokens whose text sits in the buffer keep their logprob entries held.
    fn lead_holding(&self) -> bool {
        self.state == InkState::Lead && !self.buf.is_empty()
    }
}

const MG_MESSAGE: &str = "<|message|>";
const MG_ENDS: [&str; 3] = ["<|eom|>", "<|eot|>", "<|end|>"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MgState {
    /// Between messages: `[<|start|>assistant] to=<recipient><|message|>` (or a bare `<|message|>`).
    Header,
    /// `to=self` message: reasoning text.
    Reasoning,
    /// `to=user` / `to=commentary` / bare message: content text.
    Content,
    /// Function recipient: the text from `to=` is tool-call source for the parser.
    Tool,
}

enum MgHdr {
    Need,
    /// Next state and the byte count of `buf` to drop (the header, or the text before `to=` for a tool).
    Msg(MgState, usize),
    Other,
}

/// Classify the text at a message start. The generation prompt ends with `<|start|>assistant`,
/// so the first message may begin ` to=...` without the start marker.
fn mg_header(buf: &str) -> MgHdr {
    const START: &str = "<|start|>";
    const ROLE: &str = "assistant";
    let mut s = buf.trim_start();
    if s.is_empty() {
        return MgHdr::Need;
    }
    if let Some(r) = s.strip_prefix(START) {
        s = r;
        if let Some(r) = s.strip_prefix(ROLE) {
            s = r;
        } else if ROLE.starts_with(s) {
            return MgHdr::Need;
        } else {
            return MgHdr::Other;
        }
        s = s.trim_start();
        if s.is_empty() {
            return MgHdr::Need;
        }
    } else if START.starts_with(s) {
        return MgHdr::Need;
    }
    let at = buf.len() - s.len();
    if s.starts_with(MG_MESSAGE) {
        return MgHdr::Msg(MgState::Content, at + MG_MESSAGE.len());
    }
    if MG_MESSAGE.starts_with(s) {
        return MgHdr::Need;
    }
    let Some(rest) = s.strip_prefix("to=") else {
        return if "to=".starts_with(s) { MgHdr::Need } else { MgHdr::Other };
    };
    match rest.find(MG_MESSAGE) {
        Some(i) => {
            let rec = rest[..i].trim();
            if rec.is_empty() || rec.chars().any(char::is_whitespace) {
                return MgHdr::Other;
            }
            let end = at + 3 + i + MG_MESSAGE.len();
            match rec {
                "self" => MgHdr::Msg(MgState::Reasoning, end),
                "user" | "commentary" => MgHdr::Msg(MgState::Content, end),
                _ => MgHdr::Msg(MgState::Tool, at),
            }
        }
        None if rest.trim_end().chars().any(char::is_whitespace) => MgHdr::Other,
        None => MgHdr::Need,
    }
}

#[derive(Default)]
struct MgOut {
    reasoning: String,
    /// `None` = nothing but markers and reasoning in this text (the token adds no logprob entry).
    content: Option<String>,
    /// Tool-call source (starts at `to=`, ends with the message end marker) for the parser.
    tool: String,
    resolution: Option<bool>,
}

/// muse-glimmer message splitter. Raw text = reasoning (`to=self` messages) + content (recipient
/// `user`, `commentary` or none) + tool source (a function recipient's message, `to=` through its end
/// marker) + dropped markers (`<|start|>assistant`, the `to=self|user|commentary` header,
/// `<|message|>`, `<|eom|>`, `<|eot|>`, `<|end|>`). Text that starts with no header is content unchanged.
pub(crate) struct MuseGlimmerSplit {
    state: MgState,
    buf: String,
}

impl MuseGlimmerSplit {
    fn new() -> Self {
        Self { state: MgState::Header, buf: String::new() }
    }

    fn holding(&self) -> bool {
        self.state == MgState::Header
    }

    /// Length of the longest suffix of `s` that is a strict prefix of an end marker.
    fn partial_end_len(s: &str) -> usize {
        MG_ENDS
            .iter()
            .map(|m| {
                (1..m.len().min(s.len() + 1))
                    .rev()
                    .find(|&k| s.is_char_boundary(s.len() - k) && s[s.len() - k..] == m[..k])
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0)
    }

    fn feed(&mut self, text: &str) -> MgOut {
        let mut out = MgOut::default();
        self.buf.push_str(text);
        loop {
            if self.state == MgState::Header {
                match mg_header(&self.buf) {
                    MgHdr::Need => break,
                    MgHdr::Msg(next, drop) => {
                        self.buf.drain(..drop);
                        self.state = next;
                        out.resolution.get_or_insert(true);
                    }
                    MgHdr::Other => {
                        self.state = MgState::Content;
                        out.resolution.get_or_insert(false);
                    }
                }
                continue;
            }
            let end = MG_ENDS.iter().filter_map(|m| self.buf.find(m).map(|i| (i, *m))).min_by_key(|(i, _)| *i);
            let (cut, marker) = match end {
                Some((i, m)) => (i, Some(m)),
                None => (self.buf.len() - Self::partial_end_len(&self.buf), None),
            };
            let seg: String = self.buf.drain(..cut).collect();
            if !seg.is_empty() || (marker.is_some() && self.state == MgState::Tool) {
                match self.state {
                    MgState::Reasoning => out.reasoning.push_str(&seg),
                    MgState::Content => out.content.get_or_insert_with(String::new).push_str(&seg),
                    _ => {
                        out.tool.push_str(&seg);
                        out.content.get_or_insert_with(String::new);
                    }
                }
            }
            let Some(m) = marker else { break };
            if self.state == MgState::Tool {
                // The parser sees the end marker so a rejected call does not strand it mid-message.
                out.tool.push_str(m);
            }
            self.buf.drain(..m.len());
            self.state = MgState::Header;
        }
        out
    }
}

/// True when the rendered gemma4 generation prompt ends inside an open thought
/// (`<|channel>thought\n`): the last message is a tool result AND the nearest preceding
/// non-tool message is an assistant with non-empty `tool_calls` (RT-72 / RT-82).
/// The tail comes from the template the tokenizer serves (`arches::served_template_override`);
/// a served template without it makes the model write OPEN itself, which `ThinkSplit` drops.
fn gemma4_open_in_prompt(messages: &[crate::protocol::openai::schema::Message]) -> bool {
    let Some(last) = messages.last() else { return false };
    if last.role != "tool" {
        return false;
    }
    messages
        .iter()
        .rev()
        .find(|m| m.role != "tool")
        .is_some_and(|m| m.role == "assistant" && m.tool_calls.as_ref().is_some_and(|c| !c.is_empty()))
}

/// The empty thinking block gemma4 writes itself when the generation prompt carries none
/// (after a rendered tool result the HF template adds no `<|turn>model` prompt).
const GEMMA4_EMPTY_THINK: &str = "<|channel>thought\n<channel|>";

/// The empty leads: the empty block, and the forms gemma4 writes after a tool result in a long
/// tool loop whose history carries rendered thought blocks, where it emits the word `thought`
/// instead of the OPEN token (V23 UID0078 seq 449-471, greedy tok0 "thought"). They are the
/// empty-body cases of the thought-block rule on `Router::hold_empty_think`; at `finish` a held
/// strict prefix of one is dropped. No entry is a prefix of another.
/// The bare lead gemma4 writes instead of the OPEN token (V23 seq 465, tok0 `thought`).
const GEMMA4_BARE_LEAD: &str = "thought\n";

const GEMMA4_EMPTY_THINK_LEADS: [&str; 3] =
    [GEMMA4_EMPTY_THINK, "thought\n<channel|>", "thought\n<|channel>thought\n<channel|>"];

impl Router {
    fn new(
        arch: &str,
        suppress_tool_calls: bool,
        tool_schemas: std::collections::HashMap<String, std::collections::HashMap<String, String>>,
    ) -> Self {
        Self {
            arch: arch.to_string(),
            parser: crate::tool_support::parser_for_arch(arch, tool_schemas),
            any_tool_call_emitted: false,
            suppress_tool_calls,
            think_hold: (arch == "gemma4").then(String::new),
            think_resolution: None,
            max_tool_calls: None,
            think_split: None,
            // inkling2_loop thinking is default ON and the model decides per request, so the
            // splitter is always armed: markers never reach content or reasoning_content.
            ink_split: (arch == "inkling2_loop").then(|| Inkling2Split::new(suppress_tool_calls)),
            mg_split: (arch == "muse-glimmer").then(MuseGlimmerSplit::new),
            ink_drop_reasoning: false,
            swallowed_by_split: false,
            raw_prompt: false,
            stream_tool_calls: false,
            stream_call_cut: false,
            stream_call_completed: false,
        }
    }

    /// Stream tool-call deltas as the parser produces them (a streamed request): see `stream_tool_calls`.
    fn with_streaming(mut self, stream: bool) -> Self {
        self.stream_tool_calls = stream;
        self
    }

    fn feed_parser(&mut self, text: &str) -> crate::tool_parser::FeedOutput {
        if !self.stream_tool_calls {
            return self.parser.feed(text);
        }
        let s = self.parser.feed_streaming(text);
        self.stream_call_completed |= s.call_completed;
        crate::tool_parser::FeedOutput { prose: s.prose, tool_calls: s.tool_call_deltas }
    }

    /// Mark a raw-prompt request (`engine.raw_prompt=true` extra, `/v1/completions`): see `raw_prompt`.
    fn with_raw_prompt(mut self, extras: Option<&std::collections::HashMap<String, String>>) -> Self {
        self.raw_prompt = extras.is_some_and(|e| e.get("engine.raw_prompt").is_some_and(|v| v == "true"));
        if self.raw_prompt {
            // The caller wrote the prompt and reads the raw text: no reasoning split.
            self.mg_split = None;
        }
        self
    }

    /// gemma4 with thinking enabled: split `<|channel>thought\n...<channel|>` into Reasoning events.
    /// Supersedes the empty-block hold-back. Every other request is left untouched.
    fn with_thinking(
        mut self,
        thinking: Option<&crate::protocol::openai::schema::Thinking>,
        messages: &[crate::protocol::openai::schema::Message],
    ) -> Self {
        if self.arch == "gemma4" && thinking.is_some_and(|t| t.is_enabled()) {
            self.think_hold = None;
            self.think_split = Some(ThinkSplit::new(gemma4_open_in_prompt(messages)));
        }
        if self.arch == "inkling2_loop" || self.arch == "muse-glimmer" {
            self.ink_drop_reasoning = matches!(thinking, Some(crate::protocol::openai::schema::Thinking::Off));
        }
        self
    }

    /// Whether the last `route` call swallowed its whole text in the thinking splitter.
    fn swallowed_by_split(&self) -> bool {
        self.swallowed_by_split
    }

    /// Cap the tool calls of one reply at one when the client sent `parallel_tool_calls=false` and the
    /// arch is gemma4 (its required/named choice has no grammar, so nothing else limits the count);
    /// other archs keep the grammar-enforced behavior and are left untouched.
    fn cap_parallel(mut self, parallel_tool_calls: Option<bool>) -> Self {
        if self.arch == "gemma4" && parallel_tool_calls == Some(false) {
            self.max_tool_calls = Some(1);
        }
        self
    }

    /// Gemma4 hold-back of a leading thought block at the start of the output (thinking off or
    /// unset). Returns the text to route now (`None` = still holding). Rule (WP10e contracts
    /// 2-3; V23 seq 465): hold while the accumulated start is a
    /// prefix of a lead (`GEMMA4_THINK_OPEN` or `GEMMA4_BARE_LEAD`); at the first character that
    /// matches no lead release everything unchanged. Once a whole lead is held keep holding and
    /// look after it for the earliest `GEMMA4_THINK_CLOSE` (drop through it, then check the rest
    /// again as a new start) or `GEMMA4_CALL_OPEN` (drop the text before it, route from it).
    /// The three `GEMMA4_EMPTY_THINK_LEADS` are the empty-body cases. A block after any answer
    /// text is routed as is. A held lead with neither marker is released by `finish`.
    fn hold_empty_think(&mut self, text: &str) -> Option<String> {
        let Some(mut buf) = self.think_hold.take() else {
            return Some(text.to_string());
        };
        buf.push_str(text);
        if self.raw_prompt {
            // Raw prompt: only the empty leads are dropped; any other start is released unchanged.
            if let Some(rest) = GEMMA4_EMPTY_THINK_LEADS.iter().find_map(|l| buf.strip_prefix(*l)) {
                self.think_resolution = Some(true);
                return Some(rest.to_string());
            }
            if GEMMA4_EMPTY_THINK_LEADS.iter().any(|l| l.starts_with(buf.as_str())) {
                self.think_hold = Some(buf);
                return None;
            }
            self.think_resolution = Some(false);
            return Some(buf);
        }
        let mut dropped = false;
        loop {
            let Some(lead) = [GEMMA4_THINK_OPEN, GEMMA4_BARE_LEAD].into_iter().find(|l| buf.starts_with(*l))
            else {
                if [GEMMA4_THINK_OPEN, GEMMA4_BARE_LEAD].iter().any(|l| l.starts_with(buf.as_str())) {
                    self.think_hold = Some(buf);
                    return None;
                }
                if !dropped {
                    self.think_resolution = Some(false);
                }
                return Some(buf);
            };
            let body = &buf[lead.len()..];
            let close = body.find(GEMMA4_THINK_CLOSE);
            let call = body.find(GEMMA4_CALL_OPEN);
            let (cut, is_call) = match (close, call) {
                (Some(c), k) if k.is_none_or(|k| c < k) => (lead.len() + c + GEMMA4_THINK_CLOSE.len(), false),
                (_, Some(k)) => (lead.len() + k, true),
                _ => {
                    self.think_hold = Some(buf);
                    return None;
                }
            };
            let rest = buf[cut..].to_string();
            tracing::info!(
                event = "think_lead_dropped",
                arch = %self.arch,
                chars = buf[..cut].chars().count(),
                rest_empty = u8::from(rest.is_empty()),
            );
            self.think_resolution = Some(true);
            dropped = true;
            if is_call {
                return Some(rest);
            }
            buf = rest;
        }
    }

    /// Whether the empty-thinking-block hold-back is still holding text (gemma4 only).
    fn think_holding(&self) -> bool {
        self.think_hold.is_some()
            || self.think_split.as_ref().is_some_and(ThinkSplit::holding)
            || self.ink_split.as_ref().is_some_and(Inkling2Split::holding)
            || self.mg_split.as_ref().is_some_and(MuseGlimmerSplit::holding)
    }

    /// Whether the inkling2 splitter buffers an undecided lead (its tokens' entries are held).
    fn lead_holding(&self) -> bool {
        self.ink_split.as_ref().is_some_and(Inkling2Split::lead_holding)
    }

    /// The hold-back resolution, returned once: `Some(true)` dropped, `Some(false)` released.
    fn take_think_resolution(&mut self) -> Option<bool> {
        self.think_resolution.take()
    }

    fn route(&mut self, text: &str, seen_think_end: bool) -> Vec<TokenEvent> {
        if !seen_think_end {
            return vec![TokenEvent::Reasoning(text.to_string())];
        }
        if let Some(split) = self.mg_split.as_mut() {
            let out = split.feed(text);
            self.swallowed_by_split = out.content.is_none();
            if let Some(r) = out.resolution {
                self.think_resolution = Some(r);
            }
            let mut events = Vec::new();
            if !out.reasoning.is_empty() && !self.ink_drop_reasoning {
                events.push(TokenEvent::Reasoning(out.reasoning));
            }
            if self.suppress_tool_calls {
                // No parser: tool source stays visible as content so the partition holds.
                if let Some(c) = out.content {
                    events.push(TokenEvent::Content(c + &out.tool));
                }
            } else {
                if let Some(c) = out.content.filter(|c| !c.is_empty()) {
                    events.push(TokenEvent::Content(c));
                }
                if !out.tool.is_empty() {
                    let fed = self.feed_parser(&out.tool);
                    events.extend(self.to_events(fed));
                }
            }
            return events;
        }
        let split_out = if let Some(split) = self.think_split.as_mut() {
            Some(split.feed(text))
        } else {
            self.ink_split.as_mut().map(|s| s.feed(text))
        };
        if let Some(out) = split_out {
            self.swallowed_by_split =
                out.answer.is_none() || self.ink_split.as_ref().is_some_and(|s| s.marker_release);
            if let Some(r) = out.resolution {
                self.think_resolution = Some(r);
            }
            let mut events = Vec::new();
            if !out.reasoning.is_empty() && !self.ink_drop_reasoning {
                events.push(TokenEvent::Reasoning(out.reasoning));
            }
            if let Some(ans) = out.answer {
                if self.suppress_tool_calls {
                    events.push(TokenEvent::Content(ans));
                } else {
                    let fed = self.feed_parser(&ans);
                    events.extend(self.to_events(fed));
                }
            }
            return events;
        }
        // Runs before the suppress early return and before `parser.feed`, so
        // tool_choice none and no-tools requests get the same rule.
        let was_holding = self.think_holding();
        let Some(text) = self.hold_empty_think(text) else {
            return Vec::new();
        };
        // Only the chunk that completed the dropped block can leave nothing to route;
        // every other (incl. empty) chunk is routed exactly as before the hold-back.
        if was_holding && text.is_empty() {
            return Vec::new();
        }
        if self.suppress_tool_calls {
            return vec![TokenEvent::Content(text)];
        }
        let out = self.feed_parser(&text);
        self.to_events(out)
    }

    fn to_events(&mut self, out: crate::tool_parser::FeedOutput) -> Vec<TokenEvent> {
        let mut events = Vec::new();
        if !out.prose.is_empty() {
            events.push(TokenEvent::Content(out.prose));
        }
        for delta in out.tool_calls {
            if self.max_tool_calls.is_some_and(|m| delta.index >= m) {
                continue;
            }
            self.any_tool_call_emitted = true;
            events.push(TokenEvent::ToolCall(delta));
        }
        events
    }

    /// End-of-generation, called once at Done: an unclosed call and a trailing
    /// partial marker are dropped (finish_reason stays as is; a streamed call
    /// that was cut also stops the `ToolCalls` promotion). Returns the
    /// released events and the dropped byte count; logs the drop when > 0.
    fn finish(&mut self) -> (Vec<TokenEvent>, usize) {
        // Generation ended while holding. A strict prefix of an empty lead is dropped (releasing
        // it would leak the marker). Any other held text (a whole lead with no CLOSE / CALL_OPEN,
        // or a lead plus body plus a partial marker) is released unchanged through the route path
        // with resolution `Some(false)`; this runs before the `suppress_tool_calls` return.
        let mut events = Vec::new();
        if let Some(b) = self.think_hold.take().filter(|b| !b.is_empty()) {
            if GEMMA4_EMPTY_THINK_LEADS.iter().any(|l| l.starts_with(b.as_str())) {
                self.think_resolution = Some(true);
            } else {
                self.think_resolution = Some(false);
                if self.suppress_tool_calls {
                    events.push(TokenEvent::Content(b));
                } else {
                    let fed = self.feed_parser(&b);
                    events.extend(self.to_events(fed));
                }
            }
        }
        // Thinking splitter: a held partial marker is dropped, never leaked.
        if let Some(split) = self.think_split.as_mut() {
            if split.state == ThinkState::Start && !split.buf.is_empty() {
                self.think_resolution = Some(true);
            }
            split.buf.clear();
        }
        if let Some(split) = self.ink_split.as_mut() {
            if (split.state == InkState::Start || split.state == InkState::Lead) && !split.buf.is_empty() {
                self.think_resolution = Some(true);
            }
            split.buf.clear();
            // A held partial `<|end_message|>` of the answer is dropped, never leaked.
            split.tail.clear();
        }
        // muse-glimmer: an undecided header and a held partial end marker are dropped, never leaked.
        if let Some(split) = self.mg_split.as_mut() {
            if split.state == MgState::Header && !split.buf.is_empty() {
                self.think_resolution = Some(true);
            }
            split.buf.clear();
        }
        if self.suppress_tool_calls {
            return (events, 0);
        }
        self.stream_call_cut = self.stream_tool_calls && self.parser.has_open_call();
        let out = self.parser.finish();
        let dropped = out.dropped_bytes;
        if dropped > 0 {
            tracing::info!(event = "tool_call_truncated", arch = %self.arch, dropped_bytes = dropped);
        }
        let fin = self.to_events(crate::tool_parser::FeedOutput {
            prose: out.prose,
            tool_calls: out.tool_calls,
        });
        events.extend(fin);
        (events, dropped)
    }

    /// Finish-reason promotion at Done: a natural stop after at least one
    /// emitted tool call becomes `ToolCalls`, unless a streamed call was cut
    /// before its close tag and no streamed call completed (base sent no such
    /// call and kept `Stop`); every other outcome is kept.
    fn promote_finish_reason(&self, fr: FinishReason) -> FinishReason {
        let cut_only = self.stream_call_cut && !self.stream_call_completed;
        if self.any_tool_call_emitted && !cut_only && matches!(fr, FinishReason::Stop) {
            FinishReason::ToolCalls
        } else {
            fr
        }
    }

    /// Whether any `<tool_call>...</tool_call>` block has been parsed and
    /// emitted as a `TokenEvent::ToolCall(...)` so far. Used to promote
    /// `FinishReason::Stop -> ToolCalls` when the router stripped at least
    /// one `<tool_call>` block from the prose stream.
    fn any_tool_call_emitted(&self) -> bool {
        self.any_tool_call_emitted
    }
}

/// End-of-generation flush of the router with the held logprob entries: a held lead released at
/// `finish` (resolution `Some(false)`) puts its entries before the released content, so the entry
/// count equals the token count; a dropped block adds none (WP10e contract 5).
fn finish_router(router: &mut Router, held_logprobs: &mut Vec<TokenEvent>) -> Vec<TokenEvent> {
    let mut tail = router.finish().0;
    if router.take_think_resolution() == Some(false) {
        let mut evs = std::mem::take(held_logprobs);
        evs.append(&mut tail);
        return evs;
    }
    held_logprobs.clear();
    tail
}

/// Real vocab size (tokenizer token count, model `vocab_size`) set once by the server at model
/// load (C-VOCAB: read from the model, never a literal here). 0 = unset, no cut.
static LOGPROB_VOCAB_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Record the model's real vocab size for the logprob candidate cut.
pub fn set_logprob_vocab_limit(vocab_size: u32) {
    LOGPROB_VOCAB_LIMIT.store(vocab_size, std::sync::atomic::Ordering::Relaxed);
}

/// Drop candidates whose id is a padded row (>= `vocab_size`); never refills the list.
/// `vocab_size == 0` (unset) keeps every entry.
fn cut_padded_top(top: Vec<(String, u32, f32)>, vocab_size: u32) -> Vec<(String, u32, f32)> {
    if vocab_size == 0 {
        return top;
    }
    top.into_iter().filter(|(_, id, _)| *id < vocab_size).collect()
}

/// ContentLogprob bookkeeping for one token: routes its text, attaches the per-token entry to the
/// first routed Content, and handles the hold-back (`held_logprobs`) and thinking-split swallowing.
fn route_logprob_token(
    router: &mut Router,
    held_logprobs: &mut Vec<TokenEvent>,
    txt: &str,
    token_id: u32,
    logprob: f32,
    top_vec: Vec<(String, u32, f32)>,
    tok_bytes: Vec<u8>,
) -> Vec<TokenEvent> {
    // Route text identically to Content (handles
    // tool-call stripping); attach the per-token
    // logprob entry to the first resulting Content
    // event. #532 Item A emits one event per token,
    // so `txt` may be `""` (a partial byte-fallback
    // token) and yield no routed Content — emit the
    // ContentLogprob anyway so the per-token entry
    // (and its `bytes`) is never dropped.
    let routed = router.route(txt, /* seen_think_end = */ true);
    let resolution = router.take_think_resolution();
    let mut events = Vec::with_capacity(routed.len() + 1);
    match resolution {
        Some(false) => events.append(held_logprobs),
        Some(true) => held_logprobs.clear(),
        None => {}
    }
    // This token's text is (part of) the held or the just-dropped
    // empty thinking block: its entry carries marker bytes.
    let block_token = routed.is_empty()
        && (router.think_holding() || resolution == Some(true));
    // C-THINK-SPLIT: a token swallowed by the thinking splitter adds no entry.
    let mut attached = block_token || router.swallowed_by_split();
    // A token that completed a dropped block adds no entry (its bytes are the dropped marker).
    if (router.think_holding() || router.lead_holding()) && resolution != Some(true) {
        held_logprobs.push(TokenEvent::ContentLogprob {
            text: String::new(),
            token_id,
            logprob,
            top: top_vec.clone(),
            bytes: tok_bytes.clone(),
        });
    }
    for ev in routed {
        match ev {
            TokenEvent::Content(c) if !attached => {
                attached = true;
                events.push(TokenEvent::ContentLogprob {
                    text: c,
                    token_id,
                    logprob,
                    top: top_vec.clone(),
                    bytes: tok_bytes.clone(),
                });
            }
            other => events.push(other),
        }
    }
    if !attached {
        events.push(TokenEvent::ContentLogprob {
            text: String::new(),
            token_id,
            logprob,
            top: top_vec,
            bytes: tok_bytes,
        });
    }
    events
}

// ===========================================================================
// === DLL-path thin HTTP adapter (ADR-1=A) ==================================
// ===========================================================================
//
// `EngineConfig` carries an `EngineRootRef` and `spawn_engine` runs a
// dispatcher thread that, per `Job::Chat`, spawns a tokio task driving
// the engine via `engine_open` -> `engine_poll_event` -> `engine_close`.
//
// Cancel discipline is minimal here (`tok_tx.is_closed()` between polls
// -> `engine_cancel`). Full DT-006 plumbing lands in C3.2b.

/// Qwen4-35B-A3B template only (plan.md section 39): fold each assistant
/// `reasoning_content` into its content (the `schema.rs` `<think>` form); other
/// messages are left untouched.
fn fold_reasoning_messages(msgs: &mut [crate::protocol::openai::schema::Message]) {
    for m in msgs.iter_mut() {
        if let Some(f) = crate::protocol::openai::schema::fold_reasoning_content(m) {
            *m = f;
        }
    }
}

mod dll_path {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Instant;

    use abi_stable::nonexhaustive_enum::NonExhaustive;
    use abi_stable::std_types::{RNone, RResult, RString, RVec};
    use tokio::sync::mpsc::error::TrySendError;
    use tokio::sync::mpsc::Sender;
    use tracing::{error, info, warn};

    use laiath_engine_abi::{
        EngineRootRef, REngineHandle, REngineRequest, RFinishReasonVariant, RKv,
        RKvVariantVariant, RMessage, RMirostatVariant, RPollOutcomeVariant,
        RFeatureTrace, RResponseFormatVariant, RRoleVariant, RToolChoiceVariant, RTokenEventVariant,
        ROutcome,
    };

    use crate::engine_metrics::EngineMetrics;
    use crate::engine_request::EngineRequest;
    use crate::error::ApiError;
    use crate::metrics::ServerMetrics;
    use crate::protocol::openai::schema::{FinishReason, ModelCard};

    use super::{ChatJob, FeatureTrace, Job, Outcome, SpawnedEngine, TokenEvent};

    /// DLL-path engine configuration. Carries the `EngineRootRef`
    /// already loaded by `engine_dll::load_engine`; the api dispatches
    /// requests via that handle.
    pub struct EngineConfig {
        /// Loaded engine root (Prefix-ref; cheap to clone).
        pub engine_root: EngineRootRef,
        /// Resolved engine id (the DLL's `engine_id()` return; matches
        /// the manifest key).
        pub engine_id: String,
        /// Resolved model id (today: GGUF stem). Reported via
        /// `/v1/models` and stamped into ServerMetrics buckets.
        pub model_id: String,
        /// Per-request default `max_tokens` if the client omits one.
        pub default_max_tokens: usize,
        /// GGUF `general.architecture` string; selects the tool-call parser.
        pub arch: String,
        /// Default system prompt injected when no system message is
        /// present in the chat history.
        pub default_system: String,
        /// Server-wide aggregator (issue #74). When `Some`, the driver
        /// records request-completion + per-event cache stats here.
        pub metrics: Option<Arc<ServerMetrics>>,
        /// Qwen4-35B-A3B template only (plan.md §39): fold assistant
        /// `reasoning_content` into content before the engine request is
        /// built; the engine's Qwen4 value builder unfolds it.
        pub fold_reasoning_qwen4: bool,
    }

    /// DLL-path `spawn_engine`. Spawns a dispatcher thread that drains
    /// `mpsc::Receiver<Job>` and, per request, spawns a tokio task on
    /// the calling runtime that drives `engine_open` -> poll loop ->
    /// `engine_close`.
    ///
    /// Per ADR-1=A there is no api-side scheduler; engine cdylib does
    /// internal batching across its own pool.
    pub fn spawn_engine(
        config: EngineConfig,
        ready: Arc<AtomicBool>,
    ) -> anyhow::Result<SpawnedEngine> {
        let (tx, rx) = mpsc::channel::<Job>();
        let metrics = Arc::new(EngineMetrics::new());
        let metrics_inner = metrics.clone();

        // Capture the calling tokio runtime handle so the dispatcher
        // thread can spawn driver tasks back onto it. `serve()` always
        // calls `spawn_engine` from inside `tokio::task::spawn_blocking`,
        // so a runtime is always installed.
        let rt_handle = tokio::runtime::Handle::current();

        let card = ModelCard {
            id: config.model_id.clone(),
            object: "model",
            created: unix_now(),
            owned_by: "laiath",
        };

        // The DLL is already loaded; weights are owned engine-side. We
        // can flip `ready` immediately so `/ready` returns 200 once the
        // listener accepts.
        ready.store(true, Ordering::Release);

        let engine_root = config.engine_root.clone();
        let engine_id = config.engine_id.clone();
        let model_id = config.model_id.clone();
        let arch = config.arch.clone();
        let default_max_tokens = config.default_max_tokens;
        let fold_reasoning_qwen4 = config.fold_reasoning_qwen4;
        let default_system = Arc::new(config.default_system);
        let server_metrics = config.metrics.clone();
        let dispatcher_metrics = metrics_inner.clone();

        let handle = thread::Builder::new()
            .name("laiath-dll-dispatcher".into())
            .spawn(move || {
                info!(
                    engine_id = %engine_id,
                    model_id = %model_id,
                    "DLL-path dispatcher started"
                );
                while let Ok(job) = rx.recv() {
                    let engine_root = engine_root.clone();
                    let model_id = model_id.clone();
                    let arch = arch.clone();
                    let default_system = default_system.clone();
                    let server_metrics = server_metrics.clone();
                    let driver_metrics = dispatcher_metrics.clone();
                    match job {
                        Job::Chat(mut chat) => {
                            if fold_reasoning_qwen4 {
                                super::fold_reasoning_messages(&mut chat.engine_request.messages);
                            }
                            rt_handle.spawn(async move {
                                drive_request(
                                    engine_root,
                                    chat,
                                    model_id,
                                    default_system,
                                    default_max_tokens,
                                    arch,
                                    server_metrics,
                                    driver_metrics,
                                )
                                .await;
                            });
                        }
                        Job::Group(mut chats) => {
                            if fold_reasoning_qwen4 {
                                for chat in chats.iter_mut() {
                                    super::fold_reasoning_messages(&mut chat.engine_request.messages);
                                }
                            }
                            rt_handle.spawn(async move {
                                drive_group(
                                    engine_root,
                                    chats,
                                    model_id,
                                    default_max_tokens,
                                    arch,
                                    server_metrics,
                                    driver_metrics,
                                )
                                .await;
                            });
                        }
                    }
                }
                info!("DLL-path dispatcher exiting (job channel closed)");
                ready.store(false, Ordering::Release);
            })
            .map_err(|e| anyhow::anyhow!("failed to spawn DLL dispatcher thread: {e}"))?;

        Ok((tx, card, metrics, handle))
    }

    /// Per-request driver: opens an engine handle, polls events into
    /// `tok_tx`, and emits the final `Outcome` on `chat.done`.
    ///
    /// RAII contract: `engine_open` is paired with `engine_close` via
    /// the [`HandleGuard`] below — even on early returns or panics the
    /// engine sees a close.
    async fn drive_request(
        engine: EngineRootRef,
        chat: ChatJob,
        model_id: String,
        _default_system: Arc<String>,
        default_max_tokens: usize,
        arch: String,
        server_metrics: Option<Arc<ServerMetrics>>,
        engine_metrics: Arc<EngineMetrics>,
    ) {
        match open_one(&engine, chat, default_max_tokens, &arch) {
            Ok(opened) => poll_one(engine, opened, model_id, server_metrics, engine_metrics).await,
            Err(f) => {
                let _ = f.done.send(Err(f.err));
            }
        }
    }

    /// A job whose engine handle is open and guarded, ready to be polled.
    struct Opened {
        guard: HandleGuard,
        handle: REngineHandle,
        tok_tx: Sender<TokenEvent>,
        done_tx: tokio::sync::oneshot::Sender<Result<Outcome, ApiError>>,
        arrived_at: Instant,
        router: super::Router,
        stop_sequences: Vec<String>,
    }

    /// A job that could not be opened: its `done` channel, the error for it, and the bare reason.
    struct OpenFail {
        done: tokio::sync::oneshot::Sender<Result<Outcome, ApiError>>,
        err: ApiError,
        msg: String,
    }

    /// Steps build + open + guard of a request (the part of the driver before polling).
    fn open_one(engine: &EngineRootRef, chat: ChatJob, default_max_tokens: usize, arch: &str) -> Result<Opened, OpenFail> {
        let arrived_at = chat.arrived_at;
        let tok_tx = chat.tok_tx;
        let done_tx = chat.done;

        // Compute Router suppress_tool_calls flag from the api-side
        // request. The cdylib emits `<tool_call>...</tool_call>` markers
        // as plain Content text when grammar enforces `tool_choice`; the
        // api-side Router converts those markers into structured
        // `TokenEvent::ToolCall(...)` deltas before downstream response
        // shaping (OpenAI / Anthropic) sees them. When `tool_choice = None`
        // OR no tools are declared, the parser is bypassed and Content
        // text passes through verbatim.
        let suppress_tool_calls = {
            let er = &chat.engine_request;
            let tool_choice_is_none = matches!(
                er.tool_choice,
                Some(crate::protocol::openai::schema::ToolChoice::None)
            );
            let tools_present = er
                .tools
                .as_ref()
                .map(|t| !t.is_empty())
                .unwrap_or(false);
            tool_choice_is_none || !tools_present
        };
        let tool_schemas =
            crate::tool_parser::build_tool_schemas(chat.engine_request.tools.as_deref());
        let mut router = super::Router::new(arch, suppress_tool_calls, tool_schemas)
            .cap_parallel(chat.engine_request.parallel_tool_calls)
            .with_thinking(chat.engine_request.thinking.as_ref(), &chat.engine_request.messages)
            .with_raw_prompt(chat.engine_request.extras.as_ref())
            .with_streaming(chat.engine_request.stream);

        // Issue #1100 gap #4 — stop-sequence enforcement. Normalized once
        // per request; empty when the client supplied no `stop` /
        // `stop_sequences`, in which case `apply_stop_sequences` below is a
        // no-op.
        let stop_sequences: Vec<String> = chat.engine_request.stop_sequences();

        // Build the FFI request.
        let req = match build_engine_request(&chat.engine_request, default_max_tokens, arch) {
            Ok(req) => req,
            Err(e) => {
                // Defense in depth (#1037): an unresolved `ContentPart::ImageUrl`
                // reached translation. The protocol handlers resolve every
                // `ImageUrl` before submitting the job, so this is a programmer
                // invariant — but since the trigger is request-shaped input, we
                // surface a clean error instead of panicking (a panic here would
                // be a network-triggered DoS).
                error!("build_engine_request rejected the job: {e}");
                let msg = e.to_string();
                return Err(OpenFail { done: done_tx, err: e, msg });
            }
        };

        // Open handle.
        let open_fn = engine.engine_open();
        let handle: REngineHandle = match open_fn(req) {
            RResult::ROk(h) => h,
            RResult::RErr(e) => {
                error!(
                    msg = %e.message.as_str(),
                    "engine_open failed"
                );
                let msg = e.message.as_str().to_string();
                return Err(OpenFail {
                    done: done_tx,
                    err: ApiError::internal(format!("engine_open failed: {msg}")),
                    msg,
                });
            }
        };

        let guard = HandleGuard::new(engine.clone(), handle);
        Ok(Opened { guard, handle, tok_tx, done_tx, arrived_at, router, stop_sequences })
    }

    /// Open the N handles of a group in index order before polling any. If one open fails, the opened handles are
    /// cancelled and closed and every member's `done` gets `engine_open failed: <msg>` (CT-1). Then the N poll loops
    /// run as N tasks (each blocks its worker up to the poll deadline). A dropped client drops that member's
    /// `tok_rx`, which cancels its handle; the engine then fails the rest of the group (CT-5).
    async fn drive_group(
        engine: EngineRootRef,
        chats: Vec<ChatJob>,
        model_id: String,
        default_max_tokens: usize,
        arch: String,
        server_metrics: Option<Arc<ServerMetrics>>,
        engine_metrics: Arc<EngineMetrics>,
    ) {
        let mut opened: Vec<Opened> = Vec::with_capacity(chats.len());
        let mut pending = chats.into_iter();
        while let Some(chat) = pending.next() {
            match open_one(&engine, chat, default_max_tokens, &arch) {
                Ok(o) => opened.push(o),
                Err(f) => {
                    let cancel_fn = engine.engine_cancel();
                    let mut dones = vec![f.done];
                    for o in opened {
                        let _ = cancel_fn(o.handle);
                        dones.push(o.done_tx);
                        // o.guard drops here -> engine_close
                    }
                    dones.extend(pending.map(|c| c.done));
                    for d in dones {
                        let _ = d.send(Err(ApiError::internal(format!("engine_open failed: {}", f.msg))));
                    }
                    return;
                }
            }
        }
        let mut set = tokio::task::JoinSet::new();
        for o in opened {
            set.spawn(poll_one(engine.clone(), o, model_id.clone(), server_metrics.clone(), engine_metrics.clone()));
        }
        while set.join_next().await.is_some() {}
    }

    /// The polling half of a request: events into `tok_tx`, the final `Outcome` on `done_tx`.
    async fn poll_one(
        engine: EngineRootRef,
        opened: Opened,
        model_id: String,
        server_metrics: Option<Arc<ServerMetrics>>,
        engine_metrics: Arc<EngineMetrics>,
    ) {
        let Opened { guard: _guard, handle, tok_tx, done_tx, arrived_at, mut router, stop_sequences } = opened;

        let mut server_ttft_ms: Option<u64> = None;
        let mut content_tokens: u32 = 0;
        let mut reasoning_tokens: u32 = 0;
        let mut prompt_tokens_from_event: Option<u32> = None;

        // Polling loop. `deadline_ms = 200` lets the driver service
        // cancellation between events without busy-waiting; the engine
        // uses `Timeout` to signal "no event ready, retry".
        let poll_fn = engine.engine_poll_event();
        let cancel_fn = engine.engine_cancel();

        // True once the engine has been signalled to cancel — either because
        // the consumer closed `tok_rx` (client gone) or because the bounded
        // token channel filled up (slow/disconnected client not draining).
        // Once set we stop forwarding events but KEEP polling so the engine
        // reaches `Done`, `finalize` runs, and the slot/KV/GPU is released.
        let mut cancelled = false;
        // Latches once the proactive long-running warn (E2) has fired for
        // this request, so it logs exactly once rather than every poll tick.
        let mut warned_long_running = false;
        // Stop-sequence enforcement (#1100 gap #4): running buffer of every
        // Content/ContentLogprob chunk emitted so far, and the stop string
        // that matched (if any). Set once, then `!cancelled` in the poll
        // arm below skips re-checking on subsequent iterations.
        let mut accumulated_text = String::new();
        let mut matched_stop_sequence: Option<String> = None;
        // Events held back because their text may start a stop string
        // (`apply_stop_sequences`); flushed at `Done`.
        let mut stop_held: Vec<TokenEvent> = Vec::new();
        // Logprob entries of tokens the gemma4 empty-thinking-block hold-back is holding:
        // forwarded (text "") if the held text is released, dropped with the block.
        let mut held_logprobs: Vec<TokenEvent> = Vec::new();

        let outcome_result: Result<Outcome, ApiError> = loop {
            // Proactive observability (E2): warn once elapsed generation
            // time crosses LONG_REQUEST_WARN, purely for visibility into
            // requests approaching the client's read-timeout. No
            // cancellation, no behavior change.
            let elapsed = arrived_at.elapsed();
            if should_warn_long_running(elapsed, LONG_REQUEST_WARN, warned_long_running) {
                warn!(
                    elapsed_ms = elapsed.as_millis() as u64,
                    threshold_ms = LONG_REQUEST_WARN.as_millis() as u64,
                    "long-running request still generating (approaching client read-timeout)"
                );
                warned_long_running = true;
            }

            // Cancel probe: if the SSE/HTTP layer has closed `tok_tx`
            // the client is gone; signal the engine cooperatively.
            if !cancelled && tok_tx.is_closed() {
                if let RResult::RErr(e) = cancel_fn(handle) {
                    warn!(msg = %e.message.as_str(), "engine_cancel returned error");
                }
                cancelled = true;
            }

            match poll_fn(handle, 200) {
                RResult::ROk(poll) => {
                    match poll.as_enum() {
                        Ok(RPollOutcomeVariant::Event(_)) => {
                            let RPollOutcomeVariant::Event(rtok) = poll.into_enum().unwrap_or_else(|_| RPollOutcomeVariant::Timeout) else {
                                tokio::task::yield_now().await;
                                continue;
                            };
                            let events: Vec<TokenEvent> = match rtok.into_enum() {
                                Ok(RTokenEventVariant::Content(s)) => {
                                    let txt = s.into_string();
                                    if server_ttft_ms.is_none() {
                                        server_ttft_ms = Some(arrived_at.elapsed().as_millis() as u64);
                                    }
                                    router.route(&txt, /* seen_think_end = */ true)
                                }
                                Ok(RTokenEventVariant::ContentLogprob { text, token_id, logprob, top, bytes }) => {
                                    let txt = text.into_string();
                                    let tok_bytes: Vec<u8> = bytes.into();
                                    if server_ttft_ms.is_none() {
                                        server_ttft_ms = Some(arrived_at.elapsed().as_millis() as u64);
                                    }
                                    let top_vec: Vec<(String, u32, f32)> = super::cut_padded_top(
                                        top.into_iter()
                                            .map(|t| (t.token.into_string(), t.token_id, t.logprob))
                                            .collect(),
                                        super::LOGPROB_VOCAB_LIMIT.load(std::sync::atomic::Ordering::Relaxed),
                                    );
                                    super::route_logprob_token(&mut router, &mut held_logprobs, &txt, token_id, logprob, top_vec, tok_bytes)
                                }
                                Ok(RTokenEventVariant::Reasoning(s)) => {
                                    let txt = s.into_string();
                                    if server_ttft_ms.is_none() {
                                        server_ttft_ms = Some(arrived_at.elapsed().as_millis() as u64);
                                    }
                                    vec![TokenEvent::Reasoning(txt)]
                                }
                                Ok(RTokenEventVariant::ToolCall(rdelta)) => {
                                    vec![TokenEvent::ToolCall(rtoolcall_delta_to_api(rdelta))]
                                }
                                Ok(RTokenEventVariant::PrefillDone { prompt_tokens }) => {
                                    prompt_tokens_from_event = Some(prompt_tokens);
                                    vec![TokenEvent::PrefillDone { prompt_tokens }]
                                }
                                _ => Vec::new(),
                            };
                            // Stop-sequence enforcement (#1100 gap #4): check
                            // (and, on match, truncate) BEFORE the
                            // forward/count loop below so the truncated text
                            // is what actually reaches the client. Skipped
                            // once `cancelled` is already latched (either a
                            // prior match, or an unrelated disconnect) —
                            // there's nothing left worth truncating.
                            let events = if !cancelled && !stop_sequences.is_empty() {
                                let (events, newly_matched) = apply_stop_sequences(
                                    events,
                                    &mut accumulated_text,
                                    &mut stop_held,
                                    &stop_sequences,
                                );
                                if let Some(seq) = newly_matched {
                                    matched_stop_sequence = Some(seq);
                                }
                                events
                            } else {
                                events
                            };
                            for ev in events {
                                match &ev {
                                    TokenEvent::Content(_) => content_tokens += 1,
                                    TokenEvent::ContentLogprob { .. } => content_tokens += 1,
                                    TokenEvent::Reasoning(_) => reasoning_tokens += 1,
                                    TokenEvent::ToolCall(_) => content_tokens += 1,
                                    TokenEvent::PrefillDone { .. } => {}
                                }
                                // F3/F4: forward via the bounded channel. A
                                // `Full` (back-pressured but alive consumer) is
                                // given a bounded grace window before cancelling;
                                // `Closed` cancels immediately. On cancel we stop
                                // forwarding but keep polling — see helper.
                                forward_or_cancel(&tok_tx, ev, &mut cancelled, arrived_at, || {
                                    if let RResult::RErr(e) = cancel_fn(handle) {
                                        warn!(msg = %e.message.as_str(), "engine_cancel returned error");
                                    }
                                }).await;
                            }
                            // A stop sequence just completed in this batch —
                            // the (already-truncated) matching chunk was
                            // forwarded above; now signal the engine to
                            // cooperatively stop, same path/idempotency
                            // guard as a client disconnect (`cancelled`).
                            if matched_stop_sequence.is_some() && !cancelled {
                                if let RResult::RErr(e) = cancel_fn(handle) {
                                    warn!(msg = %e.message.as_str(), "engine_cancel returned error");
                                }
                                cancelled = true;
                            }
                            // V16: `try_send` above wakes the SSE writer into this worker's
                            // LIFO slot, which no other worker can steal; without a yield it
                            // runs only on the next Timeout or at Done, so a lone session whose
                            // tokens arrive < 200 ms apart reaches the client as one burst.
                            tokio::task::yield_now().await;
                        }
                        Ok(RPollOutcomeVariant::Timeout) => {
                            // No event ready; loop and re-check cancel.
                            tokio::task::yield_now().await;
                        }
                        Ok(RPollOutcomeVariant::Done(_)) => {
                            // Re-extract the owned ROutcome.
                            let routcome = match poll.into_enum() {
                                Ok(RPollOutcomeVariant::Done(o)) => o,
                                _ => break Err(ApiError::internal(
                                    "engine_poll_event Done variant lost in unwrap".to_string(),
                                )),
                            };
                            // End-of-generation flush: the parser tail (through the stop filter),
                            // then any held stop-sequence text, in forward order.
                            let tail = if !cancelled && matched_stop_sequence.is_none() {
                                super::finish_router(&mut router, &mut held_logprobs)
                            } else {
                                Vec::new()
                            };
                            for ev in flush_at_done(
                                tail,
                                &mut accumulated_text,
                                &mut stop_held,
                                &stop_sequences,
                                &mut matched_stop_sequence,
                            ) {
                                match &ev {
                                    TokenEvent::Content(_) | TokenEvent::ContentLogprob { .. } | TokenEvent::ToolCall(_) => content_tokens += 1,
                                    TokenEvent::Reasoning(_) => reasoning_tokens += 1,
                                    TokenEvent::PrefillDone { .. } => {}
                                }
                                forward_or_cancel(&tok_tx, ev, &mut cancelled, arrived_at, || {
                                    if let RResult::RErr(e) = cancel_fn(handle) {
                                        warn!(msg = %e.message.as_str(), "engine_cancel returned error");
                                    }
                                }).await;
                            }
                            let mut o = routcome_to_outcome(
                                routcome,
                                arrived_at,
                                &model_id,
                                server_ttft_ms,
                                content_tokens,
                                reasoning_tokens,
                                prompt_tokens_from_event,
                                &engine_metrics,
                                server_metrics.as_ref(),
                            );
                            // Context-window admission rejection (explicit
                            // max_tokens overflow): the engine produced no
                            // output and never enqueued/decoded — surface a
                            // 400 `invalid_request_error` instead of a
                            // (success-shaped) empty completion.
                            if matches!(o.finish_reason, FinishReason::InvalidRequest) {
                                let msg = o.error_detail.take().unwrap_or_else(|| {
                                    "request exceeds the model context window".to_string()
                                });
                                break Err(ApiError::bad_request(msg));
                            }
                            o.finish_reason = router.promote_finish_reason(o.finish_reason);
                            // #1100 gap #4: a stop-sequence match drives
                            // `cancel_fn` (same as a client disconnect), so
                            // the engine's own outcome reports
                            // `FinishReason::Cancelled` here. Override it —
                            // this is a normal completion the client is
                            // still connected for, not a disconnect — and
                            // carry the matched string so the Anthropic
                            // handler can surface `StopReason::StopSequence`
                            // / `stop_sequence`. OpenAI has no separate wire
                            // signal; `Stop` already serializes as
                            // `"finish_reason": "stop"`, matching the OpenAI
                            // contract for both natural EOS and stop-string
                            // hits.
                            if let Some(seq) = matched_stop_sequence.take() {
                                o.finish_reason = FinishReason::Stop;
                                o.matched_stop_sequence = Some(seq);
                            }
                            break Ok(o);
                        }
                        _ => {
                            // Unknown future variant — keep polling.
                            tokio::task::yield_now().await;
                        }
                    }
                }
                RResult::RErr(e) => {
                    let msg = e.message.as_str().to_owned();
                    error!(msg = %msg, "engine_poll_event failed");
                    break Err(ApiError::internal(format!(
                        "engine_poll_event failed: {msg}"
                    )));
                }
            }
        };

        let _ = done_tx.send(outcome_result);
        // _guard drops here -> engine_close is called.
    }

    /// RAII guard ensuring `engine_close` is invoked exactly once.
    struct HandleGuard {
        engine: EngineRootRef,
        handle: REngineHandle,
        closed: bool,
    }

    impl HandleGuard {
        fn new(engine: EngineRootRef, handle: REngineHandle) -> Self {
            Self {
                engine,
                handle,
                closed: false,
            }
        }
    }

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if self.closed {
                return;
            }
            self.closed = true;
            let close_fn = self.engine.engine_close();
            if let RResult::RErr(e) = close_fn(self.handle) {
                warn!(msg = %e.message.as_str(), "engine_close returned error");
            }
        }
    }

    /// Translate the api-side neutral `EngineRequest` into the FFI
    /// `REngineRequest`. `extras` is populated by `encode_grammar_extras`
    /// per ADR-2=A — grammar masking happens engine-side; the api only
    /// encodes the kind + spec.
    fn build_engine_request(
        req: &EngineRequest,
        default_max_tokens: usize,
        arch: &str,
    ) -> Result<REngineRequest, ApiError> {
        let fold_reasoning = crate::tool_support::folds_reasoning_content(arch);
        let mut messages: RVec<RMessage> = RVec::new();
        for m in &req.messages {
            let folded = if fold_reasoning {
                crate::protocol::openai::schema::fold_reasoning_content(m)
            } else {
                None
            };
            let m = folded.as_ref().unwrap_or(m);
            let role = match m.role.as_str() {
                "system" => RRoleVariant::System,
                "user" => RRoleVariant::User,
                "assistant" => RRoleVariant::Assistant,
                "tool" => RRoleVariant::Tool,
                "developer" => RRoleVariant::Developer,
                _ => RRoleVariant::User,
            };
            let mut parts: RVec<laiath_engine_abi::RContentPart> = RVec::new();
            let msg_parts = m.parts();
            if m.content.is_none() && m.content_parts.is_none() {
                // JSON `null` / absent content: an empty part list, so a
                // template that tells none from "" sees none.
            } else if msg_parts.is_empty() {
                // Legacy plain-string content (or empty message): preserve
                // pre-vision behaviour of exactly one Text part.
                let text = m.text().unwrap_or_default();
                parts.push(NonExhaustive::new(
                    laiath_engine_abi::RContentPartVariant::Text(RString::from(text)),
                ));
            } else {
                // Content-part array: forward each part in order so Phase 5c
                // can position placeholder-token expansion correctly.
                for part in msg_parts {
                    let variant = match part {
                        crate::protocol::openai::schema::ContentPart::Text(t) => {
                            laiath_engine_abi::RContentPartVariant::Text(RString::from(
                                t.as_str(),
                            ))
                        }
                        crate::protocol::openai::schema::ContentPart::Image { data, mime } => {
                            laiath_engine_abi::RContentPartVariant::ImageBytes {
                                mime: RString::from(mime.as_str()),
                                bytes: RVec::from(data.clone()),
                            }
                        }
                        crate::protocol::openai::schema::ContentPart::Video {
                            frames,
                            fps,
                            frames_indices,
                            total_num_frames,
                        } => laiath_engine_abi::RContentPartVariant::VideoFrames {
                            frames: RVec::from(
                                frames.iter().map(|f| RVec::from(f.clone())).collect::<Vec<_>>(),
                            ),
                            fps: *fps,
                            frames_indices: RVec::from(frames_indices.clone()),
                            total_num_frames: *total_num_frames,
                        },
                        crate::protocol::openai::schema::ContentPart::ImageUrl { .. } => {
                            // Programmer invariant (#1037): every protocol
                            // handler resolves `ImageUrl` into `Image` (or
                            // rejects the request with a 400) before the
                            // job reaches `build_engine_request`. Reaching
                            // this arm means a handler forgot to resolve.
                            // Return a clean internal error rather than
                            // `unreachable!()`-panicking: the trigger is
                            // request-shaped input, so a panic here would be a
                            // network-triggered DoS.
                            return Err(ApiError::internal(
                                "image_url was not resolved before engine translation".to_string(),
                            ));
                        }
                    };
                    parts.push(NonExhaustive::new(variant));
                }
            }
            // Forward tool_calls from the incoming request so the engine's
            // build_chat_messages can reconstruct the assistant text with the
            // correct <tool_call>...<function=NAME>...<parameter=K>V</parameter>
            // markup, matching the token sequence the model produced at
            // generation time and enabling radix cache prefix reuse across turns.
            let tool_calls: abi_stable::std_types::ROption<
                abi_stable::std_types::RVec<laiath_engine_abi::RToolCall>,
            > = if let Some(tcs) = m.tool_calls.as_ref() {
                let rv: abi_stable::std_types::RVec<laiath_engine_abi::RToolCall> = tcs.iter()
                    .map(|tc| laiath_engine_abi::RToolCall {
                        id: abi_stable::std_types::RString::from(tc.id.as_str()),
                        kind: abi_stable::std_types::RString::from("function"),
                        function: laiath_engine_abi::RFunctionCall {
                            name: abi_stable::std_types::RString::from(tc.function.name.as_str()),
                            arguments_json: abi_stable::std_types::RString::from(
                                tc.function.arguments.as_str(),
                            ),
                        },
                    })
                    .collect();
                abi_stable::std_types::RSome(rv)
            } else {
                RNone
            };
            let tool_call_id = m.tool_call_id.as_deref()
                .map(|id| abi_stable::std_types::RString::from(id))
                .map(abi_stable::std_types::RSome)
                .unwrap_or(RNone);
            messages.push(RMessage {
                role: NonExhaustive::new(role),
                content: parts,
                tool_calls,
                tool_call_id,
                name: RNone,
                reasoning_content: if fold_reasoning {
                    RNone
                } else {
                    m.reasoning_content
                        .as_deref()
                        .map(abi_stable::std_types::RString::from)
                        .map(abi_stable::std_types::RSome)
                        .unwrap_or(RNone)
                },
            });
        }

        let max_tokens = req.max_tokens.unwrap_or(default_max_tokens) as u32;
        let temperature = req.temperature.unwrap_or(0.0);
        let top_p = req.top_p.unwrap_or(0.0);
        let top_k = req.top_k.unwrap_or(0) as u32;

        Ok(REngineRequest {
            session_id: RString::new(),
            messages,
            max_tokens,
            stop: RVec::new(),
            seed: RNone,
            deadline_ms: RNone,
            temperature,
            top_p,
            top_k,
            min_p: 0.0,
            repeat_penalty: 0.0,
            repeat_last_n: 0,
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
            mirostat: NonExhaustive::new(RMirostatVariant::Off),
            tools: req.tools.as_ref().map(|tools| {
                tools.iter().map(|t| {
                    laiath_engine_abi::RToolSpec {
                        name: RString::from(t.function.name.as_str()),
                        description: t.function.description.as_ref()
                            .map(|d| RString::from(d.as_str())).into(),
                        parameters_json_schema: RString::from(
                            t.function.parameters.as_ref()
                                .map(|p| serde_json::to_string(p).unwrap_or_default())
                                .unwrap_or_default()
                        ),
                        response_json_schema: RString::from(
                            t.function.response.as_ref()
                                .map(|r| serde_json::to_string(r).unwrap_or_default())
                                .unwrap_or_default()
                        ),
                    }
                }).collect::<RVec<_>>()
            }).unwrap_or_default(),
            tool_choice: NonExhaustive::new(RToolChoiceVariant::Auto),
            response_format: NonExhaustive::new(RResponseFormatVariant::None),
            extras: merge_request_extras(req, arch),
            priority: req.priority,
        })
    }

    /// Combine `encode_grammar_extras(req)` with any client-supplied
    /// `extras` map on the EngineRequest. Grammar entries (built from
    /// `tool_choice` / `response_format`) win on key conflicts so a
    /// client can't disable structured-output enforcement by stuffing
    /// `grammar.kind = "..."` into the request body. Engine-namespace
    /// keys (`engine.*`) flow through unmodified — they're consumed by
    /// `state::extras_get_flag` on the cdylib side.
    fn merge_request_extras(req: &EngineRequest, arch: &str) -> RVec<RKv> {
        let mut extras = encode_grammar_extras(req);
        // gemma4 does not use the Qwen `<tool_call>` envelope: skip the
        // tool_choice grammar (required / named are accepted unenforced).
        // The tool_choice branch runs only without a structured
        // `response_format` (that branch returns early), so `response_format`
        // grammar extras stay.
        if !crate::tool_parser::uses_qwen_envelope(arch)
            && matches!(
                req.tool_choice,
                Some(crate::protocol::openai::schema::ToolChoice::Required)
                    | Some(crate::protocol::openai::schema::ToolChoice::Function { .. })
            )
            && matches!(
                req.response_format,
                None | Some(crate::protocol::openai::schema::ResponseFormat::Text)
            )
        {
            extras.clear();
        }
        // Context-window admission — forward whether the client EXPLICITLY
        // supplied `max_tokens`. The FFI `REngineRequest::max_tokens` field
        // collapses `None` → server default (`build_engine_request` below),
        // losing the explicit-vs-omitted bit the engine needs to decide
        // between a 400 overflow (explicit) and a graceful ctx_room clamp
        // (omitted). The engine reads this via
        // `extras_get_flag(&request.extras, "engine.max_tokens_explicit")`.
        // Pushed before the user-extras loop so the loop's shadow guard
        // prevents a client from overriding it.
        if req.max_tokens.is_some() {
            extras.push(RKv {
                key: RString::from("engine.max_tokens_explicit"),
                value: NonExhaustive::new(RKvVariantVariant::String(RString::from("true"))),
            });
        }
        // Issue #514 — forward the request `thinking` flag to the engine as
        // an `engine.thinking` string KV ("true"/"false"). The engine reads
        // it via `extras_get_thinking(&request.extras, "engine.thinking")`
        // (#1402 C2/C3: tri-state-safe, absence-preserving sibling of
        // `extras_get_flag`) to drive both the chat-template `<think>`
        // injection and the reasoning/Content streaming split. The value
        // MUST be one of the truthy tokens ("1"/"true"/"yes"/"y") — note
        // that `extras_get_flag`/`extras_get_thinking` deliberately reject
        // "on"/"off" (guarded by `laiath-engine/tests/per_request_extras.rs`),
        // so we emit
        // "true"/"false". Pushed before the user-extras loop so the loop's
        // shadow guard prevents a client from overriding it. Absent
        // `thinking` (#1402 C3: `req.thinking == None` now means "no
        // explicit client/env intent") ⇒ no KV ⇒ engine-side
        // `extras_get_thinking` sees absence and defers to the chat
        // template's own default via `enable_thinking` key-omission --
        // NOT "thinking off".
        if let Some(ref thinking) = req.thinking {
            extras.push(RKv {
                key: RString::from("engine.thinking"),
                value: NonExhaustive::new(RKvVariantVariant::String(RString::from(
                    if thinking.is_enabled() { "true" } else { "false" },
                ))),
            });
            // Forward the numeric reasoning-token budget (OpenAI integer /
            // "low"|"medium"|"high", or Anthropic `budget_tokens`) so the
            // engine can force-close `<think>` once it's spent. Read via
            // `extras_get_int(&request.extras, "engine.thinking_budget")`.
            if let Some(b) = thinking.budget_tokens() {
                extras.push(RKv {
                    key: RString::from("engine.thinking_budget"),
                    value: NonExhaustive::new(RKvVariantVariant::Int(b as i64)),
                });
            }
        }
        // #512 — forward logprobs request to the engine. `engine.logprobs`
        // ("true"/"false") opts the slot into the logprobs device kernel /
        // host path; `engine.top_logprobs` (Int) is the top-k count. The
        // engine reads them via `extras_get_flag` / `extras_get_int`. Surface
        // validation already guarantees `top_logprobs ⇒ logprobs == true`.
        if req.logprobs == Some(true) {
            extras.push(RKv {
                key: RString::from("engine.logprobs"),
                value: NonExhaustive::new(RKvVariantVariant::String(RString::from("true"))),
            });
            let k = req.top_logprobs.unwrap_or(0) as i64;
            extras.push(RKv {
                key: RString::from("engine.top_logprobs"),
                value: NonExhaustive::new(RKvVariantVariant::Int(k)),
            });
        }
        // Stop strings are enforced API-side (`apply_stop_sequences`) and the FFI
        // `stop` field stays empty, so forward only their presence: the engine's
        // DFlash2 route predicate reads `engine.stop_strings` via `extras_get_flag`
        // (a Qwen4Moe stop-string request goes AR, R9/D9).
        if !req.stop_sequences().is_empty() {
            extras.push(RKv {
                key: RString::from("engine.stop_strings"),
                value: NonExhaustive::new(RKvVariantVariant::String(RString::from("true"))),
            });
        }
        // C-RAWPROMPT — pre-tokenized prompt as the Json KV `engine.prompt_ids`
        // (JSON array of u32). Pushed before the user-extras loop so the shadow
        // guard drops a client `extras["engine.prompt_ids"]`.
        if let Some(ref ids) = req.prompt_ids {
            extras.push(RKv {
                key: RString::from("engine.prompt_ids"),
                value: NonExhaustive::new(RKvVariantVariant::Json(RString::from(
                    serde_json::Value::from(ids.clone()).to_string(),
                ))),
            });
        }
        // `reasoning_effort` (set by `EngineRequest::from`, verbatim, the chat
        // template validates it) -> `engine.reasoning_effort` String KV. Pushed
        // before the user-extras loop so its shadow guard covers the key.
        if let Some(e) = req
            .extras
            .as_ref()
            .and_then(|m| m.get("engine.reasoning_effort"))
        {
            extras.push(RKv {
                key: RString::from("engine.reasoning_effort"),
                value: NonExhaustive::new(RKvVariantVariant::String(RString::from(e.as_str()))),
            });
        }
        if let Some(ref user_extras) = req.extras {
            for (k, v) in user_extras {
                // Priority travels only as the typed `REngineRequest.priority`;
                // a client `engine.priority` key is dropped.
                if k == "engine.priority" {
                    continue;
                }
                // Refuse to let user_extras shadow grammar.* keys we
                // already populated above — guards against a client
                // smuggling in a `grammar.kind` to bypass validation.
                if extras.iter().any(|kv| kv.key.as_str() == k.as_str()) {
                    continue;
                }
                extras.push(RKv {
                    key: RString::from(k.as_str()),
                    value: NonExhaustive::new(RKvVariantVariant::String(RString::from(
                        v.as_str(),
                    ))),
                });
            }
        }
        extras
    }

    /// Encode the request's grammar / structured-output spec into RKv
    /// entries on `REngineRequest::extras` (ADR-2=A).
    ///
    /// Precedence: `response_format = JsonObject | JsonSchema` wins over
    /// `tool_choice = Required | Function`; pre-engine validation in the
    /// surface handlers already rejects the conflicting combination.
    ///
    /// Keys (all under the `grammar.` namespace):
    /// - `grammar.kind` (String) — one of `"response_format"`,
    ///   `"tool_choice_required"`, `"tool_choice_named"`. Absent when no
    ///   constraint applies (engine cdylib unconstrained-samples).
    /// - `grammar.spec` (Json) — the spec payload.
    /// - `grammar.parallel_tool_calls` (Bool) — present only when the
    ///   client set `parallel_tool_calls` explicitly.
    /// - `grammar.named_function` (String) — present only for
    ///   `tool_choice_named`.
    ///
    /// Returns an empty `RVec` when no grammar constraint applies.
    fn encode_grammar_extras(req: &EngineRequest) -> RVec<RKv> {
        use crate::protocol::openai::schema::{ResponseFormat, ToolChoice};

        let mut extras: RVec<RKv> = RVec::new();

        // response_format takes precedence.
        let rf_payload: Option<serde_json::Value> = match &req.response_format {
            Some(ResponseFormat::Text) | None => None,
            Some(ResponseFormat::JsonObject) => {
                Some(serde_json::json!({"type": "json_object"}))
            }
            Some(ResponseFormat::JsonSchema {
                name,
                schema,
                strict,
            }) => Some(serde_json::json!({
                "type": "json_schema",
                "json_schema": {
                    "name": name,
                    "schema": schema,
                    "strict": strict,
                }
            })),
        };

        if let Some(payload) = rf_payload {
            extras.push(RKv {
                key: RString::from("grammar.kind"),
                value: NonExhaustive::new(RKvVariantVariant::String(
                    RString::from("response_format"),
                )),
            });
            extras.push(RKv {
                key: RString::from("grammar.spec"),
                value: NonExhaustive::new(RKvVariantVariant::Json(RString::from(
                    payload.to_string(),
                ))),
            });
            return extras;
        }

        // tool_choice = required | named requires non-empty tools.
        let tools_array: Vec<serde_json::Value> = req
            .tools
            .as_ref()
            .map(|tools| {
                tools
                    .iter()
                    .filter_map(|t| serde_json::to_value(t).ok())
                    .collect()
            })
            .unwrap_or_default();

        match &req.tool_choice {
            Some(ToolChoice::Required) if !tools_array.is_empty() => {
                extras.push(RKv {
                    key: RString::from("grammar.kind"),
                    value: NonExhaustive::new(RKvVariantVariant::String(
                        RString::from("tool_choice_required"),
                    )),
                });
                extras.push(RKv {
                    key: RString::from("grammar.spec"),
                    value: NonExhaustive::new(RKvVariantVariant::Json(RString::from(
                        serde_json::Value::Array(tools_array).to_string(),
                    ))),
                });
                if let Some(parallel) = req.parallel_tool_calls {
                    extras.push(RKv {
                        key: RString::from("grammar.parallel_tool_calls"),
                        value: NonExhaustive::new(RKvVariantVariant::Bool(parallel)),
                    });
                }
            }
            Some(ToolChoice::Function { name }) if !tools_array.is_empty() => {
                extras.push(RKv {
                    key: RString::from("grammar.kind"),
                    value: NonExhaustive::new(RKvVariantVariant::String(
                        RString::from("tool_choice_named"),
                    )),
                });
                extras.push(RKv {
                    key: RString::from("grammar.spec"),
                    value: NonExhaustive::new(RKvVariantVariant::Json(RString::from(
                        serde_json::Value::Array(tools_array).to_string(),
                    ))),
                });
                extras.push(RKv {
                    key: RString::from("grammar.named_function"),
                    value: NonExhaustive::new(RKvVariantVariant::String(RString::from(
                        name.as_str(),
                    ))),
                });
                if let Some(parallel) = req.parallel_tool_calls {
                    extras.push(RKv {
                        key: RString::from("grammar.parallel_tool_calls"),
                        value: NonExhaustive::new(RKvVariantVariant::Bool(parallel)),
                    });
                }
            }
            _ => {}
        }

        extras
    }

    /// Pure mapping from the FFI `RFeatureTrace` to the api-side wire struct.
    fn feature_trace_from_r(ft: &RFeatureTrace) -> FeatureTrace {
        let m1_hit_tier = if ft.m1_hit_tier == 0 {
            None
        } else {
            Some(ft.m1_hit_tier)
        };
        let m5_drafted = if ft.m5_mtp_drafted == u32::MAX {
            None
        } else {
            Some(ft.m5_mtp_drafted)
        };
        let m5_accepted = if ft.m5_mtp_accepted == u32::MAX {
            None
        } else {
            Some(ft.m5_mtp_accepted)
        };
        let m5_step0_survived = if ft.m5_mtp_step0_survived == u32::MAX {
            None
        } else {
            Some(ft.m5_mtp_step0_survived)
        };
        let m5_step1_survived = if ft.m5_mtp_step1_survived == u32::MAX {
            None
        } else {
            Some(ft.m5_mtp_step1_survived)
        };
        let features = FeatureTrace {
            m1_hit_tier,
            m1_state_tier: if ft.m1_state_tier == 0 { None } else { Some(ft.m1_state_tier) },
            m1_stored_tiers: Vec::new(),
            // m3_batched_gpu = "did at least one decode step take the
            // batched-N path?". The new m3_batched_decode_steps counter
            // exposes the actual fraction (`steps / total`).
            m3_batched_gpu: ft.m3_batched_decode_steps > 0,
            m3_batched_decode_steps: ft.m3_batched_decode_steps,
            m3_decode_steps_total: ft.m3_decode_steps_total,
            m3_batched_draft_steps: ft.m3_batched_draft_steps,
            prefill_chunk_count: ft.prefill_chunk_count,
            m5_mtp_drafted: m5_drafted,
            m5_mtp_accepted: m5_accepted,
            m5_mtp_step0_survived: m5_step0_survived,
            m5_mtp_step1_survived: m5_step1_survived,
            m6_grammar_active: ft.m6_grammar_active != 0,
            m6_grammar_constrained: ft.m6_grammar_constrained,
            // ABI v0.3 (MTP cycle timing). Producer leaves these at 0
            // when MTP didn't fire (or on the legacy bypass path); we
            // surface them as Some(0) rather than None so the wire
            // distinguishes "MTP off" (m5_mtp_drafted is None) from
            // "MTP fired but cycle timing unavailable" (drafted Some
            // + cycles 0).
            m5_draft_ms_total: Some(ft.m5_draft_ms_total),
            m5_verify_ms_total: Some(ft.m5_verify_ms_total),
            m5_cycles: Some(ft.m5_cycles),
            // ABI v0.3 (radix prefix-cache hit telemetry).
            m2_radix_hit: Some(ft.m2_radix_hit != 0),
            m2_radix_matched_tokens: Some(ft.m2_radix_matched_tokens),
            m2_radix_kv_matched_tokens: Some(ft.m2_radix_kv_matched_tokens),
            m2_radix_replayed_tokens: Some(ft.m2_radix_replayed_tokens),
            // ABI v0.4 (per-request memory peak telemetry).
            mem_peak_host_rss_mb: Some(ft.mem_peak_host_rss_mb),
            mem_peak_device_mb: Some(ft.mem_peak_device_mb),
            mem_peak_kv_mb: Some(ft.mem_peak_kv_mb),
            mem_gdn_state_mb: Some(ft.mem_gdn_state_mb),
            // ABI v0.10 (per-request GPU frequency telemetry). The
            // engine emits 0 fields when sysman is disabled — flatten
            // those to None at this boundary so the wire/JSON simply
            // omits them rather than reporting "0 MHz".
            peak_gpu_freq_mhz: (ft.peak_gpu_freq_mhz != 0).then_some(ft.peak_gpu_freq_mhz),
            min_gpu_freq_mhz: (ft.min_gpu_freq_mhz != 0).then_some(ft.min_gpu_freq_mhz),
            gpu_freq_throttle_mask: (ft.gpu_freq_throttle_mask != 0)
                .then_some(ft.gpu_freq_throttle_mask),
            gpu_freq_buckets: (ft.gpu_freq_buckets.iter().any(|b| *b != 0))
                .then_some(ft.gpu_freq_buckets),
            // ABI v0.14 (per-request sysman memory telemetry). Same
            // 0-flattens-to-None convention as the frequency fields:
            // the engine emits 0 when sysman is disabled / no module
            // enumerated, and the wire/JSON omits the field rather than
            // reporting a misleading "0".
            mem_sys_used_mb: (ft.mem_sys_used_mb != 0).then_some(ft.mem_sys_used_mb),
            mem_sys_total_mb: (ft.mem_sys_total_mb != 0).then_some(ft.mem_sys_total_mb),
            mem_bw_read_delta: (ft.mem_bw_read_delta != 0).then_some(ft.mem_bw_read_delta),
            mem_bw_write_delta: (ft.mem_bw_write_delta != 0).then_some(ft.mem_bw_write_delta),
            mem_bw_max_bytes_per_s: (ft.mem_bw_max_bytes_per_s != 0)
                .then_some(ft.mem_bw_max_bytes_per_s),
            mem_bw_elapsed_us: (ft.mem_bw_elapsed_us != 0).then_some(ft.mem_bw_elapsed_us),
            ssd_expert_hits: (ft.ssd_expert_hits != 0 || ft.ssd_expert_misses != 0).then_some(ft.ssd_expert_hits),
            ssd_expert_misses: (ft.ssd_expert_hits != 0 || ft.ssd_expert_misses != 0).then_some(ft.ssd_expert_misses),
            decode_bytes_per_token: (ft.decode_bytes_per_token != 0)
                .then_some(ft.decode_bytes_per_token),
            gdn_snapshot_policy: match ft.m1_gdn_snapshot_policy {
                1 => Some("GEOMETRIC".to_string()),
                2 => Some("RECENT".to_string()),
                3 => Some("UNIFORM_PREFIX".to_string()),
                _ => None,
            },
            gdn_snapshot_policy_src: match ft.m1_gdn_snapshot_policy_src {
                1 => Some("server_default".to_string()),
                2 => Some("evict_policy".to_string()),
                3 => Some("topology".to_string()),
                _ => None,
            },
            hint_tier_requested: ft.hint_tier_requested_code.checked_sub(1).unwrap_or(255),
            hint_tier_applied: ft.hint_tier_applied_code.checked_sub(1).unwrap_or(255),
            hint_p3_degraded_total: ft.hint_p3_degraded_total,
            pin_budget_bytes: ft.pin_budget_bytes,
            pinned_bytes: ft.pinned_bytes,
            tokenize_ms: ft.tokenize_us as f64 / 1000.0,
            tokenize_reused_tokens: ft.tokenize_reused_tokens,
            prompt_ids_hash: (ft.prompt_ids_hash != 0)
                .then(|| format!("{:016x}", ft.prompt_ids_hash)),
            prefill_forwards: ft.prefill_forwards,
            prefill_group_fwd_id: ft.prefill_group_fwd_id,
            route: laiath_engine_abi::route_str(&ft.route),
            route_reason: laiath_engine_abi::route_str(&ft.route_reason),
        };
        features
    }

    /// Build the api-side `Outcome` from the FFI `ROutcome`.
    #[allow(clippy::too_many_arguments)]
    fn routcome_to_outcome(
        rout: ROutcome,
        _arrived_at: Instant,
        model_id: &str,
        server_ttft_ms: Option<u64>,
        content_tokens: u32,
        reasoning_tokens: u32,
        prompt_tokens_from_event: Option<u32>,
        engine_metrics: &Arc<EngineMetrics>,
        server_metrics: Option<&Arc<ServerMetrics>>,
    ) -> Outcome {
        let prompt_tokens = prompt_tokens_from_event.unwrap_or(rout.prompt_tokens);
        let completion_tokens = rout.completion_tokens;
        let prefill_ms = rout.prefill_ms as u64;
        let decode_ms = rout.decode_ms as u64;
        let ttft_ms = server_ttft_ms.unwrap_or(rout.ttft_ms as u64);

        // Replay engine-reported per-event cache observations into the
        // api's ServerMetrics.
        if let Some(sm) = server_metrics {
            for ev in rout.cache_events.iter() {
                sm.record_cache_event(ev.tier, ev.hit != 0);
            }
        }

        // Mirror engine-side histogram samples into the api's
        // EngineMetrics.
        if ttft_ms > 0 {
            engine_metrics.record_ttft(ttft_ms);
        }
        // ITL divides by decoded tokens, not streamed events: one ToolCall
        // event carries a whole call (issue #123). Fall back to the event
        // count only when the engine reported no completion tokens.
        let total_completion = if completion_tokens > 0 {
            completion_tokens
        } else {
            content_tokens + reasoning_tokens
        };
        if total_completion > 0 && decode_ms > 0 {
            engine_metrics.record_itl(decode_ms / total_completion as u64);
        }

        let finish_reason = match rout.finish_reason.as_enum() {
            Ok(RFinishReasonVariant::Stop) => FinishReason::Stop,
            Ok(RFinishReasonVariant::Length) => FinishReason::Length,
            Ok(RFinishReasonVariant::ToolCalls) => FinishReason::ToolCalls,
            Ok(RFinishReasonVariant::Cancelled) => FinishReason::Cancelled,
            Ok(RFinishReasonVariant::ContentFilter) => FinishReason::ContentFilter,
            Ok(RFinishReasonVariant::CapacityExhausted) => FinishReason::CapacityExhausted,
            // #580 — a failed decode/prefill step now surfaces explicitly
            // instead of mis-mapping to Stop via the `_` fallback below.
            Ok(RFinishReasonVariant::Error) => FinishReason::Error,
            // Context-window admission rejection (explicit max_tokens
            // overflow) — the handler maps this to a 400.
            Ok(RFinishReasonVariant::InvalidRequest) => FinishReason::InvalidRequest,
            _ => FinishReason::Stop,
        };

        let ft = &rout.feature_trace;
        let features = feature_trace_from_r(ft);

        // Record into ServerMetrics (issue #74).
        if let Some(sm) = server_metrics {
            let tpot_ms = if completion_tokens > 1 {
                decode_ms / (completion_tokens as u64).max(1)
            } else {
                0
            };
            // `cached_tokens` = prompt tokens reused from the radix prefix
            // tree (post-v0.7, the only KV-reuse mechanism). Sourced from
            // `RFeatureTrace.m2_radix_matched_tokens` populated by the
            // engine driver's radix lookup at handle_open time.
            sm.record_request_complete(
                model_id,
                prompt_tokens,
                completion_tokens,
                ft.m2_radix_matched_tokens,
                prefill_ms.saturating_mul(1_000),
                decode_ms.saturating_mul(1_000),
                ttft_ms,
                tpot_ms,
            );
        }

        let scaled_reasoning = reasoning_tokens.min(completion_tokens);
        let scaled_content = completion_tokens.saturating_sub(scaled_reasoning);

        Outcome {
            prompt_tokens,
            completion_tokens,
            reasoning_tokens: scaled_reasoning,
            content_tokens: scaled_content,
            prefill_ms,
            decode_ms,
            server_ttft_ms: ttft_ms,
            finish_reason,
            // Engine reports prompt_tokens - reused_prefix in
            // rout.actual_prefill_tokens (ABI v0.3.1). Zero is a valid
            // value (full tier-2 cache hit skipped prefill entirely);
            // abi version lockstep guarantees the field is populated.
            actual_prefill_tokens: rout.actual_prefill_tokens,
            // ABI v0.5 — system-TPS deltas observed during this
            // request's decode phase. Engine reports microseconds;
            // surface milliseconds here for parity with `decode_ms`.
            sys_decode_active_ms: rout.feature_trace.sys_decode_active_us / 1000,
            sys_decode_tokens: rout.feature_trace.sys_decode_tokens,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: {
                let h = ft.ssd_expert_hits;
                let m = ft.ssd_expert_misses;
                if h + m > 0 { h as f32 / (h + m) as f32 } else { 0.0 }
            },
            histograms: Some(engine_metrics.snapshot()),
            features,
            error_detail: rout.error_detail.into_option().map(|s| s.into_string()),
            session_slot: rout.session_slot,
            // Populated by the caller (`drive_request`) after this function
            // returns — the engine ABI has no concept of API-layer
            // stop-sequence matching.
            matched_stop_sequence: None,
        }
    }

    /// Stop-sequence enforcement (#1100 gap #4). Appends every
    /// `Content`/`ContentLogprob` chunk's text to `accumulated_text` (the
    /// running per-request buffer) and, on the chunk where a stop string
    /// first becomes complete, truncates that chunk's text up to (not
    /// including) the match and drops every event after it in `events`.
    /// Returns the (possibly truncated) event list plus the matched stop
    /// string, if any.
    ///
    /// A stop sequence that straddles several token events (one event per
    /// poll) must not leak its prefix: events whose text may still be the
    /// start of a stop string wait in `held` (in order, non-text events
    /// included) and are released only once no stop string can begin in
    /// them. `held` is flushed by the caller at `Done`.
    ///
    /// A tool-call event is a text barrier: a stop string never matches inside
    /// or across tool-call bytes, so the held text before it is released as
    /// plain text, the call event goes out at once, and matching restarts on
    /// the text after it (RTR-12: otherwise every streamed name/argument delta
    /// waits behind a held stop prefix until `Done`).
    fn apply_stop_sequences(
        events: Vec<TokenEvent>,
        accumulated_text: &mut String,
        held: &mut Vec<TokenEvent>,
        stop_sequences: &[String],
    ) -> (Vec<TokenEvent>, Option<String>) {
        fn text_of(ev: &TokenEvent) -> Option<&str> {
            match ev {
                TokenEvent::Content(t) => Some(t.as_str()),
                TokenEvent::ContentLogprob { text, .. } => Some(text.as_str()),
                _ => None,
            }
        }
        let held_len = |held: &[TokenEvent]| held.iter().filter_map(text_of).map(str::len).sum::<usize>();
        let mut out = Vec::with_capacity(events.len());
        for ev in events {
            if matches!(ev, TokenEvent::ToolCall(_)) {
                out.extend(held.drain(..));
                accumulated_text.clear();
                out.push(ev);
                continue;
            }
            let is_text = text_of(&ev).is_some();
            if let Some(t) = text_of(&ev) {
                accumulated_text.push_str(t);
            }
            held.push(ev);
            if is_text {
                let earliest_match = stop_sequences
                    .iter()
                    .filter_map(|needle| accumulated_text.find(needle.as_str()).map(|pos| (pos, needle.clone())))
                    .min_by_key(|(pos, _)| *pos);
                if let Some((pos, needle)) = earliest_match {
                    // Release the held events up to `pos` (a char boundary of
                    // `accumulated_text`); the event holding `pos` is cut there
                    // and everything after it is dropped.
                    let mut start = accumulated_text.len() - held_len(held.as_slice());
                    for h in held.drain(..) {
                        let Some(t) = text_of(&h) else {
                            out.push(h);
                            continue;
                        };
                        let end = start + t.len();
                        if end <= pos {
                            start = end;
                            out.push(h);
                            continue;
                        }
                        let cut = t[..pos - start].to_string();
                        out.push(match h {
                            TokenEvent::ContentLogprob { token_id, logprob, top, bytes, .. } => {
                                TokenEvent::ContentLogprob { text: cut, token_id, logprob, top, bytes }
                            }
                            _ => TokenEvent::Content(cut),
                        });
                        break;
                    }
                    return (out, Some(needle));
                }
            }
            // No match: hold back the longest tail that is a proper prefix of a
            // stop string, release every leading event that ends before it.
            let acc = accumulated_text.as_bytes();
            let hold = stop_sequences
                .iter()
                .map(|n| {
                    let n = n.as_bytes();
                    (1..n.len().min(acc.len() + 1)).rev().find(|&k| acc.ends_with(&n[..k])).unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            let safe = acc.len() - hold;
            let mut start = acc.len() - held_len(held.as_slice());
            let mut n = 0;
            for h in held.iter() {
                let l = text_of(h).map_or(0, str::len);
                if start + l > safe {
                    break;
                }
                start += l;
                n += 1;
            }
            out.extend(held.drain(..n));
        }
        (out, None)
    }

    /// Done-time flush: the router tail (through the stop filter when stop
    /// sequences exist), then every still-held stop-sequence event, in forward order.
    pub(super) fn flush_at_done(
        tail: Vec<TokenEvent>,
        accumulated_text: &mut String,
        stop_held: &mut Vec<TokenEvent>,
        stop_sequences: &[String],
        matched: &mut Option<String>,
    ) -> Vec<TokenEvent> {
        let (mut evs, newly) = if stop_sequences.is_empty() {
            (tail, None)
        } else {
            apply_stop_sequences(tail, accumulated_text, stop_held, stop_sequences)
        };
        if let Some(seq) = newly {
            *matched = Some(seq);
        }
        evs.extend(std::mem::take(stop_held));
        evs
    }

    fn rtoolcall_delta_to_api(
        d: laiath_engine_abi::RToolCallDelta,
    ) -> crate::protocol::openai::schema::ToolCallDelta {
        let function = d.function.into_option().map(|f| crate::protocol::openai::schema::FunctionCallDelta {
            name: f.name.into_option().map(|s| s.into_string()),
            arguments: f.arguments.into_option().map(|s| s.into_string()),
        });
        crate::protocol::openai::schema::ToolCallDelta {
            index: d.index,
            id: d.id.into_option().map(|s| s.into_string()),
            r#type: d.kind.into_option().map(|s| s.into_string()),
            function,
        }
    }

    /// Bounded back-pressure grace for a `Full` token channel. A `Full`
    /// channel means the consumer is back-pressured but ALIVE; the producer
    /// retries the send every [`FULL_RETRY_BACKOFF`] for at most
    /// [`FULL_MAX_RETRIES`] attempts (≈ a few seconds total) before giving up
    /// and cancelling. The grace MUST be bounded because the engine-handle's
    /// upstream event queue is UNBOUNDED (`laiath-engine/src/lib.rs:88`
    /// `std::sync::mpsc::channel`), so an indefinite await would just move
    /// host-RSS growth upstream rather than apply true back-pressure. A bounded
    /// retry COUNT (not a wall-clock deadline) keeps the loop deterministic and
    /// testable under a paused tokio clock. 600 × 5ms ≈ 3s.
    const FULL_RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_millis(5);
    const FULL_MAX_RETRIES: usize = 600;

    /// Proactive-observability threshold for a still-generating request (E2).
    /// 240s = 80% of the 300s client `ReadTimeout` used by the agentic client bench
    /// harness. Purely a log trigger — no cancellation, no behavior change.
    const LONG_REQUEST_WARN: std::time::Duration = std::time::Duration::from_secs(240);

    /// Pure decision for the once-only "long-running request" warn latch:
    /// fire only the first time `elapsed` crosses `threshold` for a given
    /// request (`already_warned` is the caller's per-request latch).
    fn should_warn_long_running(
        elapsed: std::time::Duration,
        threshold: std::time::Duration,
        already_warned: bool,
    ) -> bool {
        !already_warned && elapsed >= threshold
    }

    /// F3/F4 forward-or-cancel decision for one outbound `TokenEvent`.
    ///
    /// When `*cancelled` is already set the event is dropped (we keep polling
    /// the engine to `Done` so `finalize` releases the slot/KV/GPU — we do NOT
    /// early-return and leak it). Otherwise the event is forwarded with a
    /// non-blocking `try_send` on the bounded channel:
    /// - `Ok` → forwarded, continue normally.
    /// - `Closed` → the receiver was dropped (client gone, e.g. axum dropped
    ///   the SSE body future on disconnect). A genuine disconnect: cancel once
    ///   and latch `*cancelled`.
    /// - `Full` → the consumer is back-pressured but ALIVE (slow drain, e.g.
    ///   WL-11 co-batched sessions filling their channels in lockstep). This is
    ///   NOT a disconnect, so we do NOT cancel immediately: retry the send up to
    ///   [`FULL_MAX_RETRIES`] times with a [`FULL_RETRY_BACKOFF`] async sleep
    ///   between attempts, letting the consumer drain, and re-checking
    ///   `is_closed()` between retries so a real disconnect DURING the wait
    ///   still cancels promptly. Cancel only if the channel is STILL full after
    ///   the full grace window (sustained back-pressure as a last resort) or it
    ///   became `Closed`.
    ///
    /// `cancel` is invoked at most once per request (idempotent guard via
    /// `*cancelled`); the caller wraps the FFI `engine_cancel` call.
    async fn forward_or_cancel(
        tok_tx: &Sender<TokenEvent>,
        ev: TokenEvent,
        cancelled: &mut bool,
        arrived_at: Instant,
        mut cancel: impl FnMut(),
    ) {
        if *cancelled {
            return;
        }
        // First attempt, fast path: most sends succeed without back-pressure.
        let mut pending = match tok_tx.try_send(ev) {
            Ok(()) => return,
            Err(TrySendError::Closed(_)) => {
                // Genuine disconnect — cancel immediately (unchanged behavior).
                cancel_with_log(tok_tx, cancelled, arrived_at, "closed", None, &mut cancel);
                return;
            }
            Err(TrySendError::Full(ev)) => ev,
        };

        // `Full`: back-pressured but alive. Apply a bounded grace window,
        // re-checking for a real disconnect between retries.
        for _ in 0..FULL_MAX_RETRIES {
            if tok_tx.is_closed() {
                cancel_with_log(tok_tx, cancelled, arrived_at, "closed", None, &mut cancel);
                return;
            }
            tokio::time::sleep(FULL_RETRY_BACKOFF).await;
            match tok_tx.try_send(pending) {
                Ok(()) => return,
                Err(TrySendError::Closed(ev)) | Err(TrySendError::Full(ev)) => {
                    // Closed is re-checked at the top of the loop; Full retries.
                    pending = ev;
                }
            }
        }
        // Still full after the full grace window — sustained back-pressure as
        // a last resort.
        cancel_with_log(
            tok_tx,
            cancelled,
            arrived_at,
            "full",
            Some(FULL_MAX_RETRIES as u64 * FULL_RETRY_BACKOFF.as_millis() as u64),
            &mut cancel,
        );
    }

    /// Emit the single cancel-decision diagnostic and invoke `cancel`, latching
    /// `*cancelled`. `trigger` is "closed" (receiver dropped) or "full"
    /// (sustained back-pressure after the grace window); `grace_ms` is the
    /// exhausted grace window for the "full" trigger.
    fn cancel_with_log(
        tok_tx: &Sender<TokenEvent>,
        cancelled: &mut bool,
        arrived_at: Instant,
        trigger: &'static str,
        grace_ms: Option<u64>,
        cancel: &mut impl FnMut(),
    ) {
        warn!(
            trigger,
            chan_len = tok_tx.max_capacity() - tok_tx.capacity(),
            chan_cap = tok_tx.max_capacity(),
            grace_ms,
            elapsed_ms = arrived_at.elapsed().as_millis() as u64,
            "forward_or_cancel: cancelling request"
        );
        cancel();
        *cancelled = true;
    }

    fn unix_now() -> i64 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    #[cfg(test)]
    mod feature_trace_reuse_tests {
        use super::*;

        #[test]
        fn feature_trace_reuse_zero_maps_to_none() {
            let ft = feature_trace_from_r(&RFeatureTrace::default());
            assert_eq!(ft.m1_state_tier, None);
            assert_eq!(ft.m2_radix_kv_matched_tokens, Some(0));
            let v = serde_json::to_value(&ft).unwrap();
            assert!(v.as_object().unwrap().contains_key("m1_state_tier"));
            assert!(v["m1_state_tier"].is_null());
            assert_eq!(v["m2_radix_kv_matched_tokens"], 0);
        }

        #[test]
        fn feature_trace_reuse_carries_values() {
            let r = RFeatureTrace {
                m1_hit_tier: 6,
                m1_state_tier: 5,
                m2_radix_kv_matched_tokens: 3936,
                ..RFeatureTrace::default()
            };
            let ft = feature_trace_from_r(&r);
            assert_eq!(ft.m1_hit_tier, Some(6));
            assert_eq!(ft.m1_state_tier, Some(5));
            assert_eq!(ft.m2_radix_kv_matched_tokens, Some(3936));
            let v = serde_json::to_value(&ft).unwrap();
            assert_eq!(v["m1_hit_tier"], 6);
            assert_eq!(v["m1_state_tier"], 5);
            assert_eq!(v["m2_radix_kv_matched_tokens"], 3936);
        }
    }

    #[cfg(test)]
    mod exec_plan_feature_trace_tests {
        use super::*;

        #[test]
        fn exec_plan_feature_trace_maps() {
            let ft = feature_trace_from_r(&RFeatureTrace::default());
            assert_eq!(ft.gdn_snapshot_policy, None);
            assert_eq!(ft.gdn_snapshot_policy_src, None);
            let expect = [
                (1u8, "GEOMETRIC"),
                (2, "RECENT"),
                (3, "UNIFORM_PREFIX"),
            ];
            let srcs = [(1u8, "server_default"), (2, "evict_policy"), (3, "topology")];
            for (p, pn) in expect {
                for (s, sn) in srcs {
                    let r = RFeatureTrace {
                        m1_gdn_snapshot_policy: p,
                        m1_gdn_snapshot_policy_src: s,
                        ..RFeatureTrace::default()
                    };
                    let ft = feature_trace_from_r(&r);
                    assert_eq!(ft.gdn_snapshot_policy.as_deref(), Some(pn));
                    assert_eq!(ft.gdn_snapshot_policy_src.as_deref(), Some(sn));
                    let v = serde_json::to_value(&ft).unwrap();
                    assert_eq!(v["gdn_snapshot_policy"], pn);
                    assert_eq!(v["gdn_snapshot_policy_src"], sn);
                }
            }
        }
    }

    #[cfg(test)]
    mod hint_feature_trace_tests {
        use super::*;

        #[test]
        fn feature_trace_hint_defaults() {
            let d = FeatureTrace::default();
            assert_eq!((d.hint_tier_requested, d.hint_tier_applied), (255, 255));
            let ft = feature_trace_from_r(&RFeatureTrace::default());
            assert_eq!((ft.hint_tier_requested, ft.hint_tier_applied), (255, 255));
            assert_eq!(ft.hint_p3_degraded_total, 0);
            let r = RFeatureTrace {
                hint_tier_requested_code: 3,
                hint_tier_applied_code: 2,
                hint_p3_degraded_total: 7,
                pin_budget_bytes: 1024,
                pinned_bytes: 512,
                ..RFeatureTrace::default()
            };
            let ft = feature_trace_from_r(&r);
            assert_eq!((ft.hint_tier_requested, ft.hint_tier_applied), (2, 1));
            assert_eq!(ft.hint_p3_degraded_total, 7);
            assert_eq!(ft.pin_budget_bytes, 1024);
            assert_eq!(ft.pinned_bytes, 512);
            let v = serde_json::to_value(&ft).unwrap();
            assert_eq!(v["hint_tier_requested"], 2);
            assert_eq!(v["pinned_bytes"], 512);
        }
    }

    #[cfg(test)]
    mod tokenize_trace_tests {
        use super::*;

        #[test]
        fn feature_trace_maps_tokenize_fields() {
            let r = RFeatureTrace {
                tokenize_us: 2500,
                tokenize_reused_tokens: 1234,
                prompt_ids_hash: 0xdead_beef_0123_4567,
                ..RFeatureTrace::default()
            };
            let ft = feature_trace_from_r(&r);
            assert_eq!(ft.tokenize_ms, 2.5);
            assert_eq!(ft.tokenize_reused_tokens, 1234);
            assert_eq!(ft.prompt_ids_hash.as_deref(), Some("deadbeef01234567"));
            let v = serde_json::to_value(&ft).unwrap();
            assert_eq!(v["tokenize_ms"], 2.5);
            assert_eq!(v["tokenize_reused_tokens"], 1234);
            assert_eq!(v["prompt_ids_hash"], "deadbeef01234567");
        }

        #[test]
        fn prompt_ids_hash_absent_when_zero() {
            let ft = feature_trace_from_r(&RFeatureTrace::default());
            assert_eq!(ft.prompt_ids_hash, None);
            assert_eq!(ft.tokenize_ms, 0.0);
            let v = serde_json::to_value(&ft).unwrap();
            assert!(v.get("prompt_ids_hash").is_none());
            assert_eq!(v["tokenize_reused_tokens"], 0);
        }

        #[test]
        fn route_fields_map_and_stay_off_the_features_wire() {
            let ft = feature_trace_from_r(&RFeatureTrace::default());
            assert_eq!((ft.route.as_deref(), ft.route_reason.as_deref()), (None, None));
            let r = RFeatureTrace {
                route: laiath_engine_abi::pack_route_str("ar"),
                route_reason: laiath_engine_abi::pack_route_str("igpu_no_ragged"),
                ..RFeatureTrace::default()
            };
            let ft = feature_trace_from_r(&r);
            assert_eq!((ft.route.as_deref(), ft.route_reason.as_deref()), (Some("ar"), Some("igpu_no_ragged")));
            let v = serde_json::to_value(&ft).unwrap();
            assert!(v.get("route").is_none() && v.get("route_reason").is_none());
        }
    }

    #[cfg(test)]
    mod grammar_extras_tests {
        use super::*;
        use crate::engine_request::EngineRequest;
        use crate::protocol::openai::schema::{ResponseFormat, Tool, ToolChoice, ToolFunction};

        fn empty_req() -> EngineRequest {
            EngineRequest {
                model: "m".into(),
                messages: vec![],
                stream: false,
                max_tokens: None,
                temperature: None,
                top_p: None,
                top_k: None,
                thinking: None,
                tools: None,
                tool_choice: None,
                parallel_tool_calls: None,
                response_format: None,
                presence_penalty: None,
                frequency_penalty: None,
                stop: None,
                logprobs: None,
                top_logprobs: None,
                extras: None,
                prompt_ids: None,
                priority: crate::protocol::priority::DEFAULT_PRIORITY,
            }
        }

        fn one_tool() -> Vec<Tool> {
            vec![Tool {
                tool_type: "function".into(),
                function: ToolFunction {
                    name: "get_weather".into(),
                    description: Some("get the weather".into()),
                    parameters: Some(serde_json::json!({"type": "object"})),
                    response: None,
                },
            }]
        }

        fn find_kv<'a>(extras: &'a RVec<RKv>, key: &str) -> Option<&'a RKv> {
            extras.iter().find(|kv| kv.key.as_str() == key)
        }

        fn kv_string(kv: &RKv) -> &str {
            match kv.value.as_enum() {
                Ok(RKvVariantVariant::String(s)) => s.as_str(),
                _ => panic!("expected RKvVariantVariant::String, got {:?}", kv.value),
            }
        }

        fn kv_json(kv: &RKv) -> &str {
            match kv.value.as_enum() {
                Ok(RKvVariantVariant::Json(s)) => s.as_str(),
                _ => panic!("expected RKvVariantVariant::Json, got {:?}", kv.value),
            }
        }

        fn kv_bool(kv: &RKv) -> bool {
            match kv.value.as_enum() {
                Ok(RKvVariantVariant::Bool(b)) => *b,
                _ => panic!("expected RKvVariantVariant::Bool, got {:?}", kv.value),
            }
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn merge_request_extras_encodes_prompt_ids() {
            let mut req = empty_req();
            req.prompt_ids = Some(vec![1, 2, 3]);
            req.extras = Some(std::collections::HashMap::from([(
                "engine.prompt_ids".to_string(),
                "[9]".to_string(),
            )]));
            let extras = merge_request_extras(&req, "qwen35moe");
            let hits: Vec<&RKv> = extras
                .iter()
                .filter(|kv| kv.key.as_str() == "engine.prompt_ids")
                .collect();
            assert_eq!(hits.len(), 1, "client extra must be shadowed");
            let v: Vec<u32> = serde_json::from_str(kv_json(hits[0])).unwrap();
            assert_eq!(v, vec![1, 2, 3]);

            let mut none_req = empty_req();
            none_req.prompt_ids = None;
            assert!(find_kv(&merge_request_extras(&none_req, "qwen35moe"), "engine.prompt_ids").is_none());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn merge_request_extras_encodes_reasoning_effort() {
            let mut req = empty_req();
            req.extras = Some(std::collections::HashMap::from([(
                "engine.reasoning_effort".to_string(),
                "low".to_string(),
            )]));
            let extras = merge_request_extras(&req, "qwen35moe");
            let hits: Vec<&RKv> = extras
                .iter()
                .filter(|kv| kv.key.as_str() == "engine.reasoning_effort")
                .collect();
            assert_eq!(hits.len(), 1, "key pushed once, user-extras copy shadowed");
            assert_eq!(kv_string(hits[0]), "low");
            assert!(find_kv(&merge_request_extras(&empty_req(), "qwen35moe"), "engine.reasoning_effort").is_none());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn client_extras_cannot_set_priority() {
            let mut req = empty_req();
            req.priority = 2;
            req.extras = Some(std::collections::HashMap::from([(
                "engine.priority".to_string(),
                "0".to_string(),
            )]));
            let extras = merge_request_extras(&req, "qwen35moe");
            assert!(find_kv(&extras, "engine.priority").is_none());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn merge_request_extras_flags_stop_strings() {
            let mut req = empty_req();
            req.stop = Some(serde_json::json!(["the"]));
            let extras = merge_request_extras(&req, "qwen4moe");
            assert_eq!(kv_string(find_kv(&extras, "engine.stop_strings").expect("flag pushed")), "true");
            let mut empty_stop = empty_req();
            empty_stop.stop = Some(serde_json::json!([""]));
            assert!(find_kv(&merge_request_extras(&empty_stop, "qwen4moe"), "engine.stop_strings").is_none());
            assert!(find_kv(&merge_request_extras(&empty_req(), "qwen4moe"), "engine.stop_strings").is_none());
        }

        /// 12-11 S2 (C-S2-ROUTE): a request with stop strings carries `engine.stop_strings` = "true" (the engine's
        /// DFlash2 route predicates read it; `REngineRequest::stop` stays empty), pushed once even when the client
        /// sends its own copy; no stop / an empty stop list / an empty string carries no key.
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn merge_request_extras_flags_stop_strings_once() {
            let mut req = empty_req();
            req.stop = Some(serde_json::json!(["\n\n"]));
            req.extras = Some(std::collections::HashMap::from([(
                "engine.stop_strings".to_string(),
                "false".to_string(),
            )]));
            let extras = merge_request_extras(&req, "qwen35moe");
            let hits: Vec<&RKv> = extras.iter().filter(|kv| kv.key.as_str() == "engine.stop_strings").collect();
            assert_eq!(hits.len(), 1, "key pushed once, user-extras copy shadowed");
            assert_eq!(kv_string(hits[0]), "true");
            let mut single = empty_req();
            single.stop = Some(serde_json::json!("END"));
            assert!(find_kv(&merge_request_extras(&single, "qwen35moe"), "engine.stop_strings").is_some());
            for none in [None, Some(serde_json::json!([])), Some(serde_json::json!(""))] {
                let mut r = empty_req();
                r.stop = none;
                assert!(find_kv(&merge_request_extras(&r, "qwen35moe"), "engine.stop_strings").is_none());
            }
        }

        fn kv_int(kv: &RKv) -> i64 {
            match kv.value.as_enum() {
                Ok(RKvVariantVariant::Int(i)) => *i,
                _ => panic!("expected RKvVariantVariant::Int, got {:?}", kv.value),
            }
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn empty_when_no_grammar() {
            let extras = encode_grammar_extras(&empty_req());
            assert!(extras.is_empty(), "no grammar -> no extras");
        }

        // Issue #514 — `merge_request_extras` must forward `req.thinking`
        // as the `engine.thinking` string KV so the engine can drive the
        // reasoning/Content streaming split. None ⇒ no KV; On ⇒ "true";
        // Off ⇒ "false" (helper truthy tokens; "on"/"off" are rejected by
        // `extras_get_flag`).
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn thinking_forwarded_as_engine_extras_kv() {
            // None: no engine.thinking KV.
            let extras = merge_request_extras(&empty_req(), "qwen35moe");
            assert!(
                find_kv(&extras, "engine.thinking").is_none(),
                "absent thinking -> no engine.thinking KV"
            );

            // On -> "true" (a truthy token `extras_get_flag` accepts).
            let mut req_on = empty_req();
            req_on.thinking = Some(crate::protocol::openai::schema::Thinking::On);
            let extras_on = merge_request_extras(&req_on, "qwen35moe");
            assert_eq!(
                kv_string(find_kv(&extras_on, "engine.thinking").expect("on KV present")),
                "true"
            );

            // Off -> "false".
            let mut req_off = empty_req();
            req_off.thinking = Some(crate::protocol::openai::schema::Thinking::Off);
            let extras_off = merge_request_extras(&req_off, "qwen35moe");
            assert_eq!(
                kv_string(find_kv(&extras_off, "engine.thinking").expect("off KV present")),
                "false"
            );

            // Budget forwarding: only `Thinking::Budget` carries a numeric
            // budget, and it must land as a native `Int` KV (the engine reads
            // it with `extras_get_int`). `On`/`Off` must NOT emit the key —
            // an absent key is what tells the engine "unlimited".
            assert!(
                find_kv(&extras_on, "engine.thinking_budget").is_none(),
                "thinking:true -> no engine.thinking_budget KV"
            );
            assert!(
                find_kv(&extras_off, "engine.thinking_budget").is_none(),
                "thinking:false -> no engine.thinking_budget KV"
            );
            let mut req_budget = empty_req();
            req_budget.thinking = Some(crate::protocol::openai::schema::Thinking::Budget(
                crate::protocol::openai::schema::ThinkingBudget::Tokens(64),
            ));
            let extras_budget = merge_request_extras(&req_budget, "qwen35moe");
            assert_eq!(
                kv_string(find_kv(&extras_budget, "engine.thinking").expect("thinking KV present")),
                "true"
            );
            assert_eq!(
                kv_int(
                    find_kv(&extras_budget, "engine.thinking_budget")
                        .expect("budget KV present")
                ),
                64
            );
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn response_format_json_schema_encodes_kind_and_spec() {
            let mut req = empty_req();
            req.response_format = Some(ResponseFormat::JsonSchema {
                name: "weather".into(),
                schema: serde_json::json!({"type": "object"}),
                strict: true,
            });
            let extras = encode_grammar_extras(&req);
            let kind = find_kv(&extras, "grammar.kind").expect("grammar.kind present");
            assert_eq!(kv_string(kind), "response_format");
            let spec = find_kv(&extras, "grammar.spec").expect("grammar.spec present");
            let parsed: serde_json::Value =
                serde_json::from_str(kv_json(spec)).expect("spec is valid JSON");
            assert_eq!(parsed["type"], "json_schema");
            assert_eq!(parsed["json_schema"]["name"], "weather");
            assert_eq!(parsed["json_schema"]["strict"], true);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn response_format_json_object_encodes_kind_and_spec() {
            let mut req = empty_req();
            req.response_format = Some(ResponseFormat::JsonObject);
            let extras = encode_grammar_extras(&req);
            let kind = find_kv(&extras, "grammar.kind").expect("grammar.kind present");
            assert_eq!(kv_string(kind), "response_format");
            let spec = find_kv(&extras, "grammar.spec").expect("grammar.spec present");
            let parsed: serde_json::Value =
                serde_json::from_str(kv_json(spec)).expect("spec is valid JSON");
            assert_eq!(parsed["type"], "json_object");
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn tool_choice_required_encodes_kind_and_tools() {
            let mut req = empty_req();
            req.tool_choice = Some(ToolChoice::Required);
            req.tools = Some(one_tool());
            let extras = encode_grammar_extras(&req);
            let kind = find_kv(&extras, "grammar.kind").expect("grammar.kind present");
            assert_eq!(kv_string(kind), "tool_choice_required");
            let spec = find_kv(&extras, "grammar.spec").expect("grammar.spec present");
            let parsed: serde_json::Value =
                serde_json::from_str(kv_json(spec)).expect("spec is valid JSON");
            assert!(parsed.is_array(), "tool spec is the tools array");
            assert_eq!(parsed[0]["function"]["name"], "get_weather");
            // No explicit parallel_tool_calls -> no key emitted.
            assert!(find_kv(&extras, "grammar.parallel_tool_calls").is_none());
            assert!(find_kv(&extras, "grammar.named_function").is_none());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn tool_choice_named_encodes_kind_spec_and_function_name() {
            let mut req = empty_req();
            req.tool_choice = Some(ToolChoice::Function {
                name: "get_weather".into(),
            });
            req.tools = Some(one_tool());
            let extras = encode_grammar_extras(&req);
            assert_eq!(
                kv_string(find_kv(&extras, "grammar.kind").unwrap()),
                "tool_choice_named"
            );
            assert_eq!(
                kv_string(find_kv(&extras, "grammar.named_function").unwrap()),
                "get_weather"
            );
            let spec = find_kv(&extras, "grammar.spec").expect("grammar.spec present");
            let parsed: serde_json::Value =
                serde_json::from_str(kv_json(spec)).expect("spec is valid JSON");
            assert!(parsed.is_array());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn explicit_parallel_tool_calls_propagates() {
            let mut req = empty_req();
            req.tool_choice = Some(ToolChoice::Required);
            req.tools = Some(one_tool());
            req.parallel_tool_calls = Some(true);
            let extras = encode_grammar_extras(&req);
            let kv = find_kv(&extras, "grammar.parallel_tool_calls")
                .expect("parallel_tool_calls present when explicit");
            assert!(kv_bool(kv));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn tool_choice_none_or_auto_emits_no_extras() {
            let mut req_none = empty_req();
            req_none.tool_choice = Some(ToolChoice::None);
            req_none.tools = Some(one_tool());
            assert!(encode_grammar_extras(&req_none).is_empty());

            let mut req_auto = empty_req();
            req_auto.tool_choice = Some(ToolChoice::Auto);
            req_auto.tools = Some(one_tool());
            assert!(encode_grammar_extras(&req_auto).is_empty());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn response_format_text_emits_no_extras() {
            let mut req = empty_req();
            req.response_format = Some(ResponseFormat::Text);
            assert!(encode_grammar_extras(&req).is_empty());
        }
    }

    // #1100 gap #4 — stop-sequence enforcement (`apply_stop_sequences`).
    #[cfg(test)]
    mod stop_sequence_tests {
        use super::*;

        fn content_texts(events: &[TokenEvent]) -> Vec<&str> {
            events
                .iter()
                .filter_map(|ev| match ev {
                    TokenEvent::Content(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect()
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn no_stop_sequences_passes_through_unchanged() {
            let mut acc = String::new();
            let events = vec![TokenEvent::Content("hello world".to_string())];
            let (out, matched) = apply_stop_sequences(events, &mut acc, &mut Vec::new(), &[]);
            assert!(matched.is_none());
            assert_eq!(content_texts(&out), vec!["hello world"]);
            assert_eq!(acc, "hello world");
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn match_within_single_chunk_truncates_and_reports() {
            let mut acc = String::new();
            let events = vec![TokenEvent::Content("hello STOP world".to_string())];
            let stops = vec!["STOP".to_string()];
            let (out, matched) = apply_stop_sequences(events, &mut acc, &mut Vec::new(), &stops);
            assert_eq!(matched, Some("STOP".to_string()));
            assert_eq!(content_texts(&out), vec!["hello "]);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn match_completing_across_two_events_in_the_same_batch() {
            // "ST" then "OP more text" — the stop string "STOP" only becomes
            // complete once both chunks are appended to `accumulated_text`.
            let mut acc = String::new();
            let events = vec![
                TokenEvent::Content("hello ST".to_string()),
                TokenEvent::Content("OP more text".to_string()),
            ];
            let stops = vec!["STOP".to_string()];
            let (out, matched) = apply_stop_sequences(events, &mut acc, &mut Vec::new(), &stops);
            assert_eq!(matched, Some("STOP".to_string()));
            // The stop prefix "ST" was held back, so the first chunk is cut
            // before it and nothing after the match survives.
            assert_eq!(content_texts(&out), vec!["hello "]);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn stop_straddling_separate_polls_leaks_no_prefix() {
            // One token event per poll, as the engine emits: "\n```pyth" spans
            // "x\n", "```" and "python".
            let mut acc = String::new();
            let mut held = Vec::new();
            let stops = vec!["\n```pyth".to_string()];
            let mut sent = Vec::new();
            for t in ["x\n", "```", "python", "\nprint"] {
                let (out, matched) = apply_stop_sequences(vec![TokenEvent::Content(t.to_string())], &mut acc, &mut held, &stops);
                sent.extend(out);
                if matched.is_some() {
                    break;
                }
            }
            assert_eq!(content_texts(&sent).concat(), "x");
            // A held prefix that never completes is released (by the caller at Done).
            let (mut acc, mut held) = (String::new(), Vec::new());
            let (out, _) = apply_stop_sequences(vec![TokenEvent::Content("a\n".to_string())], &mut acc, &mut held, &stops);
            assert!(out.is_empty());
            assert_eq!(held.len(), 1);
            let (out, matched) = apply_stop_sequences(vec![TokenEvent::Content("b".to_string())], &mut acc, &mut held, &stops);
            assert!(matched.is_none() && held.is_empty());
            assert_eq!(content_texts(&out), vec!["a\n", "b"]);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn earliest_of_multiple_stop_sequences_wins() {
            let mut acc = String::new();
            let events = vec![TokenEvent::Content("aaa BBB ccc AAA".to_string())];
            // "AAA" appears later than "BBB" in the text; the earlier match
            // ("BBB") must be the one that fires.
            let stops = vec!["AAA".to_string(), "BBB".to_string()];
            let (out, matched) = apply_stop_sequences(events, &mut acc, &mut Vec::new(), &stops);
            assert_eq!(matched, Some("BBB".to_string()));
            assert_eq!(content_texts(&out), vec!["aaa "]);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn events_after_the_match_in_the_same_batch_are_dropped() {
            let mut acc = String::new();
            let events = vec![
                TokenEvent::Content("STOP".to_string()),
                TokenEvent::Content("never sent".to_string()),
            ];
            let stops = vec!["STOP".to_string()];
            let (out, matched) = apply_stop_sequences(events, &mut acc, &mut Vec::new(), &stops);
            assert_eq!(matched, Some("STOP".to_string()));
            assert_eq!(out.len(), 1, "the event after the match must be dropped");
            assert_eq!(content_texts(&out), vec![""]);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn content_logprob_variant_is_truncated_and_preserves_other_fields() {
            let mut acc = String::new();
            let events = vec![TokenEvent::ContentLogprob {
                text: "hi STOP bye".to_string(),
                token_id: 7,
                logprob: -0.5,
                top: vec![("hi".to_string(), 1, -0.1)],
                bytes: vec![1, 2, 3],
            }];
            let stops = vec!["STOP".to_string()];
            let (out, matched) = apply_stop_sequences(events, &mut acc, &mut Vec::new(), &stops);
            assert_eq!(matched, Some("STOP".to_string()));
            match &out[0] {
                TokenEvent::ContentLogprob { text, token_id, logprob, top, bytes } => {
                    assert_eq!(text, "hi ");
                    assert_eq!(*token_id, 7);
                    assert_eq!(*logprob, -0.5);
                    assert_eq!(top, &vec![("hi".to_string(), 1, -0.1)]);
                    assert_eq!(bytes, &vec![1u8, 2, 3]);
                }
                other => panic!("expected ContentLogprob, got {other:?}"),
            }
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn non_text_events_pass_through_untouched() {
            let mut acc = String::new();
            let events = vec![TokenEvent::PrefillDone { prompt_tokens: 12 }];
            let stops = vec!["STOP".to_string()];
            let (out, matched) = apply_stop_sequences(events, &mut acc, &mut Vec::new(), &stops);
            assert!(matched.is_none());
            assert!(matches!(out[0], TokenEvent::PrefillDone { prompt_tokens: 12 }));
            assert!(acc.is_empty());
        }

        fn c(s: &str) -> TokenEvent {
            TokenEvent::Content(s.to_string())
        }

        fn flat(events: &[TokenEvent]) -> String {
            content_texts(events).concat()
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn done_flush_tail_only() {
            let mut acc = String::new();
            let mut held = Vec::new();
            let mut matched = None;
            let out = flush_at_done(vec![c("tail")], &mut acc, &mut held, &[], &mut matched);
            assert_eq!(content_texts(&out), vec!["tail"]);
            assert!(matched.is_none());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn done_flush_held_only() {
            let stops = vec!["Zq".to_string()];
            let mut acc = String::new();
            let mut held = Vec::new();
            let mut matched = None;
            let (first, newly) = apply_stop_sequences(vec![c("ans "), c("Z")], &mut acc, &mut held, &stops);
            assert!(newly.is_none());
            assert_eq!(flat(&first), "ans ");
            let out = flush_at_done(Vec::new(), &mut acc, &mut held, &stops, &mut matched);
            assert_eq!(content_texts(&out), vec!["Z"]);
            assert_eq!(acc, "ans Z");
            assert!(matched.is_none());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn done_flush_tail_after_held() {
            let stops = vec!["Zq".to_string()];
            let mut acc = String::new();
            let mut held = Vec::new();
            let mut matched = None;
            let _ = apply_stop_sequences(vec![c("ans "), c("Z")], &mut acc, &mut held, &stops);
            let out = flush_at_done(vec![c("y")], &mut acc, &mut held, &stops, &mut matched);
            assert_eq!(content_texts(&out), vec!["Z", "y"]);
            assert!(matched.is_none());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn done_flush_match_in_tail() {
            let stops = vec!["Zq".to_string()];
            let mut acc = String::new();
            let mut held = Vec::new();
            let mut matched = None;
            let _ = apply_stop_sequences(vec![c("ans "), c("Z")], &mut acc, &mut held, &stops);
            let out = flush_at_done(vec![c("q rest")], &mut acc, &mut held, &stops, &mut matched);
            assert_eq!(matched, Some("Zq".to_string()));
            assert_eq!(flat(&out), "");
            assert!(held.is_empty());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn done_flush_gemma4_router_partial_marker() {
            let stops = vec!["Zq".to_string()];
            let mut router = super::super::Router::new("gemma4", false, std::collections::HashMap::new());
            let mut acc = String::new();
            let mut held = Vec::new();
            let mut matched = None;
            // Stop-sequence hold-back is per event: "ans " is released, the "Z" event stays held.
            let mut events = router.route("ans ", true);
            events.extend(router.route("Z<|", true));
            let _ = apply_stop_sequences(events, &mut acc, &mut held, &stops);
            let (tail, n) = router.finish();
            assert_eq!(n, 2);
            assert!(tail.is_empty());
            let out = flush_at_done(tail, &mut acc, &mut held, &stops, &mut matched);
            assert_eq!(content_texts(&out), vec!["Z"]);
            assert!(!flat(&out).contains("<|"));
        }

        fn call(args: &str) -> TokenEvent {
            TokenEvent::ToolCall(crate::protocol::openai::schema::ToolCallDelta {
                index: 0,
                id: None,
                r#type: None,
                function: Some(crate::protocol::openai::schema::FunctionCallDelta {
                    name: None,
                    arguments: Some(args.to_string()),
                }),
            })
        }

        fn call_args(events: &[TokenEvent]) -> Vec<&str> {
            events
                .iter()
                .filter_map(|ev| match ev {
                    TokenEvent::ToolCall(d) => d.function.as_ref().and_then(|f| f.arguments.as_deref()),
                    _ => None,
                })
                .collect()
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn rtr12_tool_call_deltas_not_held_behind_stop_prefix() {
            // Prose before `<tool_call>` ends in "\n", a prefix of the stop string.
            let stops = vec!["\nObservation:".to_string()];
            let (mut acc, mut held) = (String::new(), Vec::new());
            let (out, m) = apply_stop_sequences(vec![c("Let me check.\n")], &mut acc, &mut held, &stops);
            assert!(m.is_none() && out.is_empty() && held.len() == 1);
            // First call delta: the held text goes out first, then the delta, nothing stays held.
            let (out, m) = apply_stop_sequences(vec![call("{\"q\":")], &mut acc, &mut held, &stops);
            assert!(m.is_none() && held.is_empty());
            assert_eq!(out.len(), 2);
            assert!(matches!(&out[0], TokenEvent::Content(t) if t == "Let me check.\n"));
            assert_eq!(call_args(&out[1..]), vec!["{\"q\":"]);
            // Later deltas are released on arrival, before Done.
            let (out, m) = apply_stop_sequences(vec![call("\"x\"}")], &mut acc, &mut held, &stops);
            assert!(m.is_none() && held.is_empty());
            assert_eq!(call_args(&out), vec!["\"x\"}"]);
            // Text after the call does not join the released "\n" into a match.
            let (out, m) = apply_stop_sequences(vec![c("Observation: ok")], &mut acc, &mut held, &stops);
            assert!(m.is_none());
            assert_eq!(flat(&out), "Observation: ok");
            // A stop string wholly in the text after the call still truncates.
            let (out, m) = apply_stop_sequences(vec![c("\nObservation: x")], &mut acc, &mut held, &stops);
            assert_eq!(m, Some("\nObservation:".to_string()));
            assert_eq!(flat(&out), "");
            let mut matched = None;
            assert!(flush_at_done(Vec::new(), &mut acc, &mut held, &stops, &mut matched).is_empty());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn rtr12_stop_match_in_text_before_call_truncates_as_base() {
            let stops = vec!["STOP".to_string()];
            // Same batch: the match cuts the text and drops the call after it.
            let (mut acc, mut held) = (String::new(), Vec::new());
            let (out, m) = apply_stop_sequences(vec![c("ans STOP tail"), call("{}")], &mut acc, &mut held, &stops);
            assert_eq!(m, Some("STOP".to_string()));
            assert_eq!(flat(&out), "ans ");
            assert!(call_args(&out).is_empty());
            // Across polls: "ST" is held, "OP" completes the match before the call arrives.
            let (mut acc, mut held) = (String::new(), Vec::new());
            let (out, m) = apply_stop_sequences(vec![c("ans ST")], &mut acc, &mut held, &stops);
            assert!(m.is_none());
            assert_eq!(flat(&out), "");
            let (out, m) = apply_stop_sequences(vec![c("OP"), call("{}")], &mut acc, &mut held, &stops);
            assert_eq!(m, Some("STOP".to_string()));
            assert_eq!(flat(&out), "ans ");
            assert!(call_args(&out).is_empty());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn rtr12_no_stop_sequences_tool_call_order_unchanged() {
            let (mut acc, mut held) = (String::new(), Vec::new());
            let (out, m) = apply_stop_sequences(vec![c("a\n"), call("{}"), c("b")], &mut acc, &mut held, &[]);
            assert!(m.is_none() && held.is_empty());
            assert_eq!(out.len(), 3);
            assert!(matches!(&out[0], TokenEvent::Content(t) if t == "a\n"));
            assert_eq!(call_args(&out[1..2]), vec!["{}"]);
            assert!(matches!(&out[2], TokenEvent::Content(t) if t == "b"));
            // The Done flush with no stop sequences passes the tail through as before.
            let mut matched = None;
            let out = flush_at_done(vec![call("{}"), c("z")], &mut acc, &mut held, &[], &mut matched);
            assert_eq!(out.len(), 2);
            assert_eq!(call_args(&out[..1]), vec!["{}"]);
            assert!(matched.is_none());
        }
    }

    #[cfg(test)]
    mod forward_test {
        use super::*;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        // F3/F4: with a bounded channel whose receiver NEVER drains, a `Full`
        // is sustained back-pressure. After the bounded grace window the
        // producer-side forward loop (modelled here via `forward_or_cancel`)
        // must invoke `cancel` exactly once, latch the cancelled flag, and drop
        // all subsequent events — so the real driver would keep polling to
        // `Done` rather than run to max events. (`start_paused` makes the
        // grace-window `tokio::time::sleep`s auto-advance without real delay.)
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[tokio::test(start_paused = true)]
        async fn full_channel_cancels_once_and_stops_forwarding() {
            // Capacity 2, receiver held but never drained → 3rd send is Full.
            let (tx, _rx) = tokio::sync::mpsc::channel::<TokenEvent>(2);
            let cancels = Arc::new(AtomicUsize::new(0));
            let mut cancelled = false;
            let arrived_at = Instant::now();

            // Mock poll source: 5 Content events, more than capacity.
            let events = || (0..5).map(|i| TokenEvent::Content(format!("t{i}")));

            let mut forwarded = 0usize;
            for ev in events() {
                let before = cancelled;
                let c = cancels.clone();
                forward_or_cancel(&tx, ev, &mut cancelled, arrived_at, move || {
                    c.fetch_add(1, Ordering::SeqCst);
                })
                .await;
                // Count events that actually entered the channel (only those
                // sent while not yet cancelled and accepted as Ok). We infer
                // "forwarded" as the transition where the flag stayed false.
                if !before && !cancelled {
                    forwarded += 1;
                }
            }

            // Cancel fired exactly once despite 3 Full/post-cancel events.
            assert_eq!(
                cancels.load(Ordering::SeqCst),
                1,
                "cancel must be invoked exactly once"
            );
            assert!(cancelled, "cancelled flag must latch");
            // Only `capacity` (2) events were accepted before sustained-Full
            // triggered cancellation; the remaining 3 were dropped.
            assert_eq!(forwarded, 2, "only capacity events forwarded before cancel");
        }

        // F4 regression (WL-11): a `Full` channel whose consumer is ALIVE and
        // DRAINS during the grace window must NOT cancel — the event is
        // delivered after back-pressure clears. (`start_paused` advances the
        // grace sleeps; a drain task frees a slot after the first backoff.)
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[tokio::test(start_paused = true)]
        async fn full_channel_back_pressure_does_not_cancel_when_consumer_drains() {
            // Capacity 1: first send fills it, second send is Full.
            let (tx, mut rx) = tokio::sync::mpsc::channel::<TokenEvent>(1);
            let cancels = Arc::new(AtomicUsize::new(0));
            let mut cancelled = false;
            let arrived_at = Instant::now();

            // Fill the single slot so the next forward sees Full.
            tx.try_send(TokenEvent::Content("fill".into())).unwrap();

            // Consumer drains one item shortly after — frees a slot mid-grace.
            let drained = tokio::spawn(async move {
                let _ = rx.recv().await; // "fill"
                let _ = rx.recv().await; // the back-pressured event
            });

            let c = cancels.clone();
            forward_or_cancel(
                &tx,
                TokenEvent::Content("payload".into()),
                &mut cancelled,
                arrived_at,
                move || {
                    c.fetch_add(1, Ordering::SeqCst);
                },
            )
            .await;
            let _ = drained.await;

            // The alive-but-back-pressured consumer drained → no cancel.
            assert_eq!(
                cancels.load(Ordering::SeqCst),
                0,
                "back-pressure that clears must NOT cancel"
            );
            assert!(!cancelled, "cancelled flag must stay false on drained back-pressure");
        }

        // Dropped receiver (client gone) → Closed → cancel once, latch flag.
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[tokio::test]
        async fn closed_channel_cancels_once() {
            let (tx, rx) = tokio::sync::mpsc::channel::<TokenEvent>(2);
            drop(rx); // receiver gone → try_send yields Closed
            let cancels = Arc::new(AtomicUsize::new(0));
            let mut cancelled = false;
            let arrived_at = Instant::now();

            for i in 0..3 {
                let c = cancels.clone();
                forward_or_cancel(
                    &tx,
                    TokenEvent::Content(format!("t{i}")),
                    &mut cancelled,
                    arrived_at,
                    move || {
                        c.fetch_add(1, Ordering::SeqCst);
                    },
                )
                .await;
            }

            assert_eq!(cancels.load(Ordering::SeqCst), 1);
            assert!(cancelled);
        }

        // E2: pure decision-table coverage for the once-only long-running
        // warn latch — below threshold, at/above threshold, and the
        // already-warned case (proves it fires exactly once per request).
        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn should_warn_long_running_fires_once_at_threshold() {
            let threshold = std::time::Duration::from_secs(240);

            // Below threshold, not yet warned → false.
            assert!(!should_warn_long_running(
                std::time::Duration::from_secs(239),
                threshold,
                false,
            ));

            // At threshold (boundary), not yet warned → true (`>=`).
            assert!(should_warn_long_running(threshold, threshold, false));

            // Above threshold, not yet warned → true.
            assert!(should_warn_long_running(
                std::time::Duration::from_secs(241),
                threshold,
                false,
            ));

            // At/above threshold, already warned → false (latch holds).
            assert!(!should_warn_long_running(threshold, threshold, true));
            assert!(!should_warn_long_running(
                std::time::Duration::from_secs(241),
                threshold,
                true,
            ));
        }
    }

    #[cfg(test)]
    mod cov_tests {
        use super::*;
        use abi_stable::std_types::{ROption, RSome};
        use laiath_engine_abi::{RCacheEvent, RFunctionCallDelta, RToolCallDelta};

        fn cov_req() -> EngineRequest {
            EngineRequest {
                model: "m".into(),
                messages: vec![],
                stream: false,
                max_tokens: None,
                temperature: None,
                top_p: None,
                top_k: None,
                thinking: None,
                tools: None,
                tool_choice: None,
                parallel_tool_calls: None,
                response_format: None,
                presence_penalty: None,
                frequency_penalty: None,
                stop: None,
                logprobs: None,
                top_logprobs: None,
                extras: None,
                prompt_ids: None,
                priority: crate::protocol::priority::DEFAULT_PRIORITY,
            }
        }

        fn cov_tool(response: Option<serde_json::Value>) -> Vec<crate::protocol::openai::schema::Tool> {
            vec![crate::protocol::openai::schema::Tool {
                tool_type: "function".into(),
                function: crate::protocol::openai::schema::ToolFunction {
                    name: "get_weather".into(),
                    description: Some("d".into()),
                    parameters: Some(serde_json::json!({"type": "object"})),
                    response,
                },
            }]
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn feature_trace_default_neutral_values() {
            let d = FeatureTrace::default();
            assert_eq!(d.hint_tier_requested, 255);
            assert!(d.m1_stored_tiers.is_empty());
            assert!(!d.m6_grammar_active);
            assert_eq!(d.tokenize_ms, 0.0);
            assert_eq!(d.prompt_ids_hash, None);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn build_engine_request_carries_priority() {
            let mut req = cov_req();
            assert_eq!(build_engine_request(&req, 16, "qwen35moe").expect("build ok").priority, 1);
            req.priority = 2;
            assert_eq!(build_engine_request(&req, 16, "qwen35moe").expect("build ok").priority, 2);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn build_engine_request_null_content_and_developer_role() {
            let mut req = cov_req();
            req.messages = serde_json::from_str(
                r#"[{"role":"developer","content":"d"},{"role":"tool","tool_call_id":"c1","content":null},{"role":"user","content":""}]"#,
            ).expect("messages");
            let r = build_engine_request(&req, 16, "qwen35moe").expect("build ok");
            assert!(matches!(r.messages[0].role.as_enum(), Ok(RRoleVariant::Developer)));
            assert!(r.messages[1].content.is_empty());
            assert_eq!(r.messages[2].content.len(), 1);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn build_engine_request_reasoning_fold_only_for_minicpm5() {
            fn texts(r: &REngineRequest) -> Vec<Vec<String>> {
                r.messages
                    .iter()
                    .map(|m| {
                        m.content
                            .iter()
                            .map(|p| match p.as_enum() {
                                Ok(laiath_engine_abi::RContentPartVariant::Text(t)) => t.to_string(),
                                _ => String::new(),
                            })
                            .collect()
                    })
                    .collect()
            }
            let build = |body: &str, arch: &str| {
                let mut req = cov_req();
                req.messages = serde_json::from_str(body).expect("messages");
                texts(&build_engine_request(&req, 16, arch).expect("build ok"))
            };
            let with_r = r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"why"}]"#;
            let without_r = r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]"#;
            let tc_with_r = r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"why","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]"#;
            let tc_without_r = r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]"#;
            assert_eq!(build(with_r, "qwen35moe"), build(without_r, "qwen35moe"));
            assert_eq!(build(tc_with_r, "qwen35moe"), build(tc_without_r, "qwen35moe"));
            assert_eq!(build(with_r, "minicpm5")[1], vec!["<think>\nwhy\n</think>\n\na".to_string()]);
            assert_eq!(build(tc_with_r, "minicpm5")[1], vec!["<think>\nwhy\n</think>\n\n".to_string()]);

            // C-REASONHIST: the ABI slot carries the client string verbatim off minicpm5.
            let raw = |body: &str, arch: &str| {
                let mut req = cov_req();
                req.messages = serde_json::from_str(body).expect("messages");
                build_engine_request(&req, 16, arch).expect("build ok")
            };
            let rs = |r: &REngineRequest, i: usize| r.messages[i].reasoning_content.clone();
            let why = abi_stable::std_types::RSome(RString::from("why"));
            assert_eq!(rs(&raw(with_r, "qwen35moe"), 1), why);
            assert_eq!(rs(&raw(without_r, "qwen35moe"), 1), RNone);
            assert_eq!(rs(&raw(with_r, "minicpm5"), 1), RNone);
            let empty_r = r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":""}]"#;
            assert_eq!(
                rs(&raw(empty_r, "qwen35moe"), 1),
                abi_stable::std_types::RSome(RString::from(""))
            );
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn build_engine_request_serializes_tool_response_schema() {
            let mut req = cov_req();
            req.tools = Some(cov_tool(Some(serde_json::json!({"type": "string"}))));
            let r = build_engine_request(&req, 16, "qwen35moe").expect("build ok");
            assert_eq!(r.tools.len(), 1);
            assert_eq!(r.tools[0].response_json_schema.as_str(), r#"{"type":"string"}"#);

            req.tools = Some(cov_tool(None));
            let r = build_engine_request(&req, 16, "qwen35moe").expect("build ok");
            assert_eq!(r.tools[0].response_json_schema.as_str(), "");
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn build_engine_request_gemma4_required_no_grammar() {
            let mut req = cov_req();
            req.tools = Some(cov_tool(None));
            req.tool_choice = Some(crate::protocol::openai::schema::ToolChoice::Required);
            let r = build_engine_request(&req, 16, "gemma4").expect("accepted");
            assert!(!r.extras.iter().any(|kv| kv.key.as_str().starts_with("grammar.")));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn build_engine_request_gemma4_named_no_grammar() {
            let mut req = cov_req();
            req.tools = Some(cov_tool(None));
            req.tool_choice = Some(crate::protocol::openai::schema::ToolChoice::Function {
                name: "get_weather".into(),
            });
            let r = build_engine_request(&req, 16, "gemma4").expect("accepted");
            assert!(!r.extras.iter().any(|kv| kv.key.as_str().starts_with("grammar.")));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn build_engine_request_qwen_required_keeps_grammar() {
            let mut req = cov_req();
            req.tools = Some(cov_tool(None));
            req.tool_choice = Some(crate::protocol::openai::schema::ToolChoice::Required);
            req.parallel_tool_calls = Some(true);
            let r = build_engine_request(&req, 16, "qwen35moe").expect("accepted");
            for key in ["grammar.kind", "grammar.spec", "grammar.parallel_tool_calls"] {
                assert!(r.extras.iter().any(|kv| kv.key.as_str() == key), "missing {key}");
            }
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn routcome_to_outcome_maps_error_detail_and_counts() {
            let mut ft = RFeatureTrace::default();
            ft.ssd_expert_hits = 3;
            ft.ssd_expert_misses = 1;
            ft.prompt_ids_hash = 0x2a;
            let rout = ROutcome {
                completion_tokens: 10,
                prompt_tokens: 20,
                prefill_ms: 5,
                decode_ms: 40,
                ttft_ms: 7,
                finish_reason: NonExhaustive::new(RFinishReasonVariant::Error),
                histograms: RVec::new(),
                feature_trace: ft,
                cache_events: RVec::from(vec![RCacheEvent { tier: 4, hit: 1, _pad: Default::default() }]),
                actual_prefill_tokens: 12,
                error_detail: RSome(RString::from("boom")),
                session_slot: 3,
            };
            let em = Arc::new(EngineMetrics::new());
            let sm = Arc::new(ServerMetrics::new(None));
            let out = routcome_to_outcome(rout, Instant::now(), "m", None, 6, 99, None, &em, Some(&sm));
            assert_eq!(out.error_detail.as_deref(), Some("boom"));
            assert!(matches!(out.finish_reason, FinishReason::Error));
            assert_eq!(out.prompt_tokens, 20);
            assert_eq!(out.completion_tokens, 10);
            // reasoning clamped to completion; content = remainder
            assert_eq!(out.reasoning_tokens, 10);
            assert_eq!(out.content_tokens, 0);
            assert_eq!(out.session_slot, 3);
            assert_eq!(out.actual_prefill_tokens, 12);
            assert!((out.expert_cache_hit_rate - 0.75).abs() < 1e-6);
            assert_eq!(out.features.prompt_ids_hash.as_deref(), Some("000000000000002a"));

            // No error detail -> None.
            let rout2 = ROutcome {
                completion_tokens: 1,
                prompt_tokens: 1,
                prefill_ms: 0,
                decode_ms: 0,
                ttft_ms: 0,
                finish_reason: NonExhaustive::new(RFinishReasonVariant::Stop),
                histograms: RVec::new(),
                feature_trace: RFeatureTrace::default(),
                cache_events: RVec::new(),
                actual_prefill_tokens: 1,
                error_detail: ROption::RNone,
                session_slot: 0,
            };
            let out2 = routcome_to_outcome(rout2, Instant::now(), "m", Some(3), 1, 0, Some(9), &em, None);
            assert_eq!(out2.error_detail, None);
            assert_eq!(out2.prompt_tokens, 9);
            assert_eq!(out2.server_ttft_ms, 3);
            assert!(matches!(out2.finish_reason, FinishReason::Stop));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn routcome_to_outcome_itl_divides_by_completion_tokens() {
            // Issue #123: one whole tool call is ONE streamed event but 38
            // decoded tokens; ITL must be decode_ms / completion_tokens.
            let mk = |completion_tokens: u32, decode_ms: u32| ROutcome {
                completion_tokens,
                prompt_tokens: 20,
                prefill_ms: 5,
                decode_ms,
                ttft_ms: 7,
                finish_reason: NonExhaustive::new(RFinishReasonVariant::ToolCalls),
                histograms: RVec::new(),
                feature_trace: RFeatureTrace::default(),
                cache_events: RVec::new(),
                actual_prefill_tokens: 20,
                error_detail: ROption::RNone,
                session_slot: 0,
            };
            let em = Arc::new(EngineMetrics::new());
            // 38 tokens * 33 ms = 1254 ms decode, 1 streamed event.
            let _ = routcome_to_outcome(mk(38, 1254), Instant::now(), "m", None, 1, 0, None, &em, None);
            assert_eq!(em.itl_buckets().count(), 1);
            assert!(
                (em.itl_buckets().sum_seconds() - 0.033).abs() < 1e-9,
                "itl sum {} s, want 0.033 s",
                em.itl_buckets().sum_seconds()
            );
            assert_eq!(em.snapshot().itl_ms.max, 33);

            // Fallback: completion_tokens == 0 -> divide by streamed events.
            let em2 = Arc::new(EngineMetrics::new());
            let _ = routcome_to_outcome(mk(0, 100), Instant::now(), "m", None, 2, 2, None, &em2, None);
            assert_eq!(em2.itl_buckets().count(), 1);
            assert!((em2.itl_buckets().sum_seconds() - 0.025).abs() < 1e-9);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn rtoolcall_delta_to_api_maps_all_some_fields() {
            let d = RToolCallDelta {
                index: 2,
                id: RSome(RString::from("call_1")),
                kind: RSome(RString::from("function")),
                function: RSome(RFunctionCallDelta {
                    name: RSome(RString::from("f")),
                    arguments: RSome(RString::from("{\"a\":1}")),
                }),
            };
            let a = rtoolcall_delta_to_api(d);
            assert_eq!(a.index, 2);
            assert_eq!(a.id.as_deref(), Some("call_1"));
            assert_eq!(a.r#type.as_deref(), Some("function"));
            let f = a.function.expect("function present");
            assert_eq!(f.name.as_deref(), Some("f"));
            assert_eq!(f.arguments.as_deref(), Some("{\"a\":1}"));
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn rtoolcall_delta_to_api_maps_none_fields() {
            let none = RToolCallDelta {
                index: 0,
                id: ROption::RNone,
                kind: ROption::RNone,
                function: ROption::RNone,
            };
            let a = rtoolcall_delta_to_api(none);
            assert_eq!(a.index, 0);
            assert!(a.id.is_none() && a.r#type.is_none() && a.function.is_none());

            let empty_fn = RToolCallDelta {
                index: 1,
                id: ROption::RNone,
                kind: ROption::RNone,
                function: RSome(RFunctionCallDelta { name: ROption::RNone, arguments: ROption::RNone }),
            };
            let f = rtoolcall_delta_to_api(empty_fn).function.expect("function present");
            assert!(f.name.is_none() && f.arguments.is_none());
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="laiath-api", api="none",
            judgment="deterministic-assert",
        )]
        #[tokio::test]
        async fn cancel_with_log_invokes_cancel_once_and_latches() {
            let (tx, _rx) = tokio::sync::mpsc::channel::<TokenEvent>(2);
            let mut cancelled = false;
            let mut calls = 0u32;
            cancel_with_log(&tx, &mut cancelled, Instant::now(), "full", Some(3000), &mut || calls += 1);
            assert_eq!(calls, 1);
            assert!(cancelled);

            let mut cancelled2 = false;
            let mut calls2 = 0u32;
            cancel_with_log(&tx, &mut cancelled2, Instant::now(), "closed", None, &mut || calls2 += 1);
            assert_eq!(calls2, 1);
            assert!(cancelled2);
        }
    }
}

pub use dll_path::{spawn_engine, EngineConfig};

#[cfg(test)]
mod router_tests {
    use super::*;

    const CALL: &str = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";

    fn gemma4() -> Router {
        Router::new("gemma4", false, std::collections::HashMap::new())
    }

    fn n_calls(evs: &[TokenEvent]) -> usize {
        evs.iter().filter(|e| matches!(e, TokenEvent::ToolCall(_))).count()
    }

    fn prose(evs: &[TokenEvent]) -> String {
        evs.iter()
            .filter_map(|e| if let TokenEvent::Content(c) = e { Some(c.as_str()) } else { None })
            .collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_routes_tool_calls() {
        let mut r = gemma4();
        let evs = r.route(&format!("hi {CALL}"), true);
        assert_eq!(n_calls(&evs), 1);
        assert_eq!(prose(&evs).trim(), "hi");
        assert!(r.any_tool_call_emitted());
        // A Qwen envelope is not a gemma4 call.
        let mut q = Router::new("qwen35moe", false, std::collections::HashMap::new());
        assert_eq!(n_calls(&q.route(CALL, true)), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn only_a_streamed_request_gets_the_tool_name_before_the_call_closes() {
        let opening = "<tool_call>\n<function=get_weather>\n";
        let mut streamed = Router::new("qwen35moe", false, std::collections::HashMap::new()).with_streaming(true);
        assert_eq!(n_calls(&streamed.route(opening, true)), 1);
        let mut whole = Router::new("qwen35moe", false, std::collections::HashMap::new());
        assert_eq!(n_calls(&whole.route(opening, true)), 0);
    }

    /// `f { s: string }` schemas for the Qwen router tests below.
    fn string_schema() -> std::collections::HashMap<String, std::collections::HashMap<String, String>> {
        let inner = std::collections::HashMap::from([("s".to_string(), "string".to_string())]);
        std::collections::HashMap::from([("f".to_string(), inner)])
    }

    /// Route `text` one char at a time, finish, and join each call's arguments by index.
    fn routed_args(r: &mut Router, text: &str) -> std::collections::BTreeMap<u32, String> {
        let mut evs = Vec::new();
        for ch in text.chars() {
            evs.extend(r.route(&ch.to_string(), true));
        }
        evs.extend(r.finish().0);
        let mut args = std::collections::BTreeMap::new();
        for e in evs {
            if let TokenEvent::ToolCall(d) = e {
                let a: &mut String = args.entry(d.index).or_default();
                a.push_str(d.function.and_then(|f| f.arguments).as_deref().unwrap_or(""));
            }
        }
        args
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn non_streamed_per_token_route_equals_whole_route() {
        // RTR-1: a non-streamed request feeds the parser token by token; its calls equal one
        // whole-text feed, for a well-formed string value and for a missing `</parameter>` (E7).
        for text in [
            "<tool_call>\n<function=f>\n<parameter=s>\na </f b\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=f>\n<parameter=s>\nabc</function>\n</tool_call>",
        ] {
            let mut whole = Router::new("qwen35moe", false, string_schema()).with_streaming(false);
            let mut evs = whole.route(text, true);
            evs.extend(whole.finish().0);
            assert_eq!(n_calls(&evs), 1, "{text:?}");
            let want = routed_args(&mut Router::new("qwen35moe", false, string_schema()), text);
            let mut whole_args = std::collections::BTreeMap::new();
            for e in evs {
                if let TokenEvent::ToolCall(d) = e {
                    whole_args.insert(d.index, d.function.and_then(|f| f.arguments).unwrap_or_default());
                }
            }
            assert_eq!(want, whole_args, "{text:?}");
            let streamed = routed_args(&mut Router::new("qwen35moe", false, string_schema()).with_streaming(true), text);
            assert_eq!(streamed, whole_args, "{text:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streamed_call_cut_before_its_close_is_not_promoted_to_tool_calls() {
        // RV-14: end of generation inside a streamed call. Its name and a fragment went out,
        // the parser drops the open call, and the reply stays `Stop` (base sent no call).
        let mut cut = Router::new("qwen35moe", false, string_schema()).with_streaming(true);
        let evs = cut.route("<tool_call>\n<function=f>\n<parameter=s>\nabc", true);
        assert!(n_calls(&evs) >= 2, "name and a fragment stream before the close");
        let (tail, dropped) = cut.finish();
        assert_eq!(n_calls(&tail), 0);
        assert!(dropped > 0);
        assert!(matches!(cut.promote_finish_reason(FinishReason::Stop), FinishReason::Stop));
        assert!(matches!(cut.promote_finish_reason(FinishReason::Length), FinishReason::Length));
        // A streamed call that closed is still promoted.
        let mut closed = Router::new("qwen35moe", false, string_schema()).with_streaming(true);
        closed.route("<tool_call>\n<function=f>\n<parameter=s>\nabc\n</parameter>\n</function>\n</tool_call>", true);
        closed.finish();
        assert!(matches!(closed.promote_finish_reason(FinishReason::Stop), FinishReason::ToolCalls));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streamed_reply_with_a_completed_call_is_promoted_even_when_a_later_call_is_cut() {
        // RTR-10: one closed call then a cut call. The closed call is complete, so the reply is
        // `ToolCalls` (base streamed call 0, dropped call 1 and promoted too).
        let text = "<tool_call>\n<function=f>\n<parameter=s>\nok\n</parameter>\n</function>\n</tool_call>\
                    <tool_call>\n<function=f>\n<parameter=s>\nab";
        for per_char in [false, true] {
            let mut r = Router::new("qwen35moe", false, string_schema()).with_streaming(true);
            if per_char {
                for ch in text.chars() {
                    r.route(&ch.to_string(), true);
                }
            } else {
                r.route(text, true);
            }
            r.finish();
            assert!(matches!(r.promote_finish_reason(FinishReason::Stop), FinishReason::ToolCalls), "per_char={per_char}");
        }
        // A call cut between `</function>` and `</tool_call>` has complete arguments: promoted.
        let mut r = Router::new("qwen35moe", false, string_schema()).with_streaming(true);
        let evs = r.route("<tool_call>\n<function=f>\n<parameter=s>\nok\n</parameter>\n</function>\n", true);
        assert!(n_calls(&evs) >= 2);
        r.finish();
        assert!(matches!(r.promote_finish_reason(FinishReason::Stop), FinishReason::ToolCalls));
    }

    /// `f { k: string }` schema for the MiniCPM5 router tests below.
    fn minicpm5_schema() -> std::collections::HashMap<String, std::collections::HashMap<String, String>> {
        let inner = std::collections::HashMap::from([("k".to_string(), "string".to_string())]);
        std::collections::HashMap::from([("f".to_string(), inner)])
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_streamed_router_args_equal_non_streamed_and_a_cut_call_stays_stop() {
        // RV-6 / RTR-11 (b): a non-Qwen arch through the streamed Router. Per-char streamed
        // arguments equal the non-streamed Router's; a reply whose only call is cut stays `Stop`.
        let text = "<function name=\"f\"><param name=\"k\">v w</param></function>";
        let streamed = routed_args(&mut Router::new("minicpm5", false, minicpm5_schema()).with_streaming(true), text);
        let whole = routed_args(&mut Router::new("minicpm5", false, minicpm5_schema()), text);
        assert_eq!(streamed.len(), 1);
        assert_eq!(streamed, whole);
        assert_eq!(serde_json::from_str::<serde_json::Value>(&streamed[&0]).unwrap(), serde_json::json!({"k": "v w"}));

        let mut cut = Router::new("minicpm5", false, minicpm5_schema()).with_streaming(true);
        let mut evs = Vec::new();
        for ch in "<function name=\"f\"><param name=\"k\">v".chars() {
            evs.extend(cut.route(&ch.to_string(), true));
        }
        assert!(n_calls(&evs) >= 1, "the name goes out before the call closes");
        cut.finish();
        assert!(matches!(cut.promote_finish_reason(FinishReason::Stop), FinishReason::Stop));
        // The same call closed is promoted.
        let mut closed = Router::new("minicpm5", false, minicpm5_schema()).with_streaming(true);
        closed.route(text, true);
        closed.finish();
        assert!(matches!(closed.promote_finish_reason(FinishReason::Stop), FinishReason::ToolCalls));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_router_outcome_enum() {
        // stop with a call -> ToolCalls
        let mut r = gemma4();
        r.route(CALL, true);
        let (fin, dropped) = r.finish();
        assert!(fin.is_empty());
        assert_eq!(dropped, 0);
        assert!(matches!(r.promote_finish_reason(FinishReason::Stop), FinishReason::ToolCalls));
        // stop without a call -> Stop
        let r2 = gemma4();
        assert!(matches!(r2.promote_finish_reason(FinishReason::Stop), FinishReason::Stop));
        // length mid-call: no call emitted, the open call is dropped (content "" and
        // dropped > 0), Length kept
        let mut r3 = gemma4();
        let evs = r3.route("<|tool_call>call:get_weather{city:", true);
        assert_eq!(n_calls(&evs), 0);
        assert_eq!(prose(&evs), "");
        let (flushed, dropped) = r3.finish();
        assert_eq!(n_calls(&flushed), 0);
        assert_eq!(prose(&flushed), "");
        assert_eq!(dropped, "<|tool_call>call:get_weather{city:".len());
        assert!(matches!(r3.promote_finish_reason(FinishReason::Length), FinishReason::Length));
        // stop-sequence after a call: the engine reports Cancelled; the router keeps it
        // (poll_one then overrides it to Stop with the matched sequence).
        let mut r4 = gemma4();
        r4.route(CALL, true);
        assert!(matches!(r4.promote_finish_reason(FinishReason::Cancelled), FinishReason::Cancelled));
        // cancelled without a call
        assert!(matches!(gemma4().promote_finish_reason(FinishReason::Cancelled), FinishReason::Cancelled));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_finish_flushes_at_done() {
        let mut r = gemma4();
        let evs = r.route("answer <|tool", true);
        assert_eq!(prose(&evs), "answer ");
        let (tail, dropped) = r.finish();
        assert_eq!(prose(&tail), "");
        assert_eq!(dropped, "<|tool".len());
        // Suppressed routers flush nothing: content is routed as it arrives (the gemma4
        // empty-thinking-block hold-back resolved at the first character "x").
        let mut s = Router::new("gemma4", true, std::collections::HashMap::new());
        assert_eq!(prose(&s.route("x <|tool", true)), "x <|tool");
        let (tail, dropped) = s.finish();
        assert!(tail.is_empty());
        assert_eq!(dropped, 0);
        // A suppressed router that ended mid empty-thinking-block flushes nothing either:
        // the held strict prefix is dropped, never released.
        let mut s = Router::new("gemma4", true, std::collections::HashMap::new());
        assert!(s.route("<|channel>tho", true).is_empty());
        let (tail, dropped) = s.finish();
        assert!(tail.is_empty());
        assert_eq!(dropped, 0);
    }

    const BLOCK: &str = "<|channel>thought\n<channel|>";
    const ANSWER: &str = "The current weather in Paris is 18°C and cloudy.";

    /// Route `text` split at the given char counts (the rest in one last chunk), then finish.
    fn run_split(r: &mut Router, text: &str, sizes: &[usize]) -> Vec<TokenEvent> {
        let chars: Vec<char> = text.chars().collect();
        let mut evs = Vec::new();
        let mut i = 0;
        for &n in sizes {
            let end = (i + n).min(chars.len());
            evs.extend(r.route(&chars[i..end].iter().collect::<String>(), true));
            i = end;
        }
        if i < chars.len() {
            evs.extend(r.route(&chars[i..].iter().collect::<String>(), true));
        }
        evs.extend(r.finish().0);
        evs
    }

    fn run_chars(r: &mut Router, text: &str) -> Vec<TokenEvent> {
        run_split(r, text, &vec![1; text.chars().count()])
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_empty_think_block_dropped_split() {
        let text = format!("{BLOCK}{ANSWER}");
        // One chunk, 1-char chunks and uneven splits (inside the markers and the newline).
        for sizes in [vec![], vec![3, 7, 1, 9, 2], vec![10, 8], vec![17, 1, 11], vec![26, 2, 5]] {
            let evs = run_split(&mut gemma4(), &text, &sizes);
            assert_eq!(prose(&evs), ANSWER, "{sizes:?}");
        }
        assert_eq!(prose(&run_chars(&mut gemma4(), &text)), ANSWER);
        // Positive control: the same text through the suppress-free parser alone (no
        // hold-back) keeps both markers, so this test fails if the hold-back is removed.
        let mut bare = gemma4();
        bare.think_hold = None;
        assert_eq!(prose(&run_split(&mut bare, &text, &[])), text);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_empty_think_block_then_tool_call() {
        let evs = run_chars(&mut gemma4(), &format!("{BLOCK}{CALL}"));
        assert_eq!(n_calls(&evs), 1);
        assert_eq!(prose(&evs), "");
        let mut r = gemma4();
        r.route(&format!("{BLOCK}{CALL}"), true);
        assert!(matches!(r.promote_finish_reason(FinishReason::Stop), FinishReason::ToolCalls));
    }

    /// V23 (UID0078 seq 449-471, thinking off, after a tool result): gemma4 writes the word
    /// `thought` instead of the OPEN token, as `thought\n<channel|>` or
    /// `thought\n<|channel>thought\n<channel|>`; both leads are dropped like the empty block,
    /// before prose and before a tool call. Text that only starts with the word is unchanged.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_bare_thought_lead_dropped() {
        for lead in ["thought\n<channel|>", "thought\n<|channel>thought\n<channel|>"] {
            let text = format!("{lead}{ANSWER}");
            assert_eq!(prose(&run_split(&mut gemma4(), &text, &[])), ANSWER, "{lead:?}");
            assert_eq!(prose(&run_chars(&mut gemma4(), &text)), ANSWER, "{lead:?} chars");
            // Token pieces as logged in V23 exp-2: "thought" "\n" "<channel|>" "<|tool_call>".
            let mut r = gemma4();
            let mut evs = Vec::new();
            for piece in lead.split_inclusive(['\n', '>']) {
                evs.extend(r.route(piece, true));
            }
            evs.extend(r.route(CALL, true));
            evs.extend(r.finish().0);
            assert_eq!(n_calls(&evs), 1, "{lead:?} call");
            assert_eq!(prose(&evs), "", "{lead:?} call prose");
        }
        for plain in ["thoughtful answer", "thought\nnot a marker", "thought experiments help"] {
            assert_eq!(prose(&run_split(&mut gemma4(), plain, &[])), plain);
            assert_eq!(prose(&run_chars(&mut gemma4(), plain)), plain);
        }
    }

    // Same rows as `G4_THOUGHT_BLOCK_ROWS` in laiath-engine/src/state.rs
    // (`conv_cache_visible_reply_tests`); the literal block is byte-identical in both files (ULT U4).
    const G4_THOUGHT_BLOCK_ROWS: [(&str, &str); 9] = [
        ("thought\nreasoning $5 and 42\nmore<channel|>ANSWER", "ANSWER"),
        ("<|channel>thought\nreasoning $5 and 42\nmore<channel|>ANSWER", "ANSWER"),
        ("thought\n<channel|>thought\n<channel|>ANSWER", "ANSWER"),
        ("thought\nbody<|tool_call>call:f{}<tool_call|>", "<|tool_call>call:f{}<tool_call|>"),
        ("thought\nbody<|tool_call>x<channel|>y", "<|tool_call>x<channel|>y"),
        ("thought\nbody without close", "thought\nbody without close"),
        ("thought\nbody<channel|>", ""),
        ("Sure. <|channel>thought\nx<channel|>ANSWER", "Sure. <|channel>thought\nx<channel|>ANSWER"),
        ("thoughtful answer", "thoughtful answer"),
    ];

    fn suppress_g4() -> Router {
        Router::new("gemma4", true, std::collections::HashMap::new())
    }

    /// V18 `G4 THINK raw_prefix`: a raw-prompt `/v1/completions` request (engine.raw_prompt=true,
    /// suppress on: no tools) keeps a non-empty thought block in its text, whole and per char; the
    /// empty leads are still dropped. Positive control: the same router without the raw flag drops
    /// the block (the WP10e chat rule), so the test fails if the flag is ignored.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_raw_prompt_keeps_thought_block() {
        let raw = |on: bool| {
            let mut ex = std::collections::HashMap::new();
            if on {
                ex.insert("engine.raw_prompt".to_string(), "true".to_string());
            }
            suppress_g4().with_raw_prompt(Some(&ex))
        };
        let text = "<|channel>thought\nAdd 17 and 26.\n<channel|>43";
        assert_eq!(prose(&run_split(&mut raw(true), text, &[])), text);
        assert_eq!(prose(&run_chars(&mut raw(true), text)), text);
        assert_eq!(prose(&run_split(&mut raw(true), &format!("{BLOCK}43"), &[])), "43");
        assert_eq!(prose(&run_chars(&mut raw(true), "thought\n<channel|>43")), "43");
        assert_eq!(prose(&run_split(&mut raw(false), text, &[])), "43");
        assert_eq!(prose(&run_split(&mut suppress_g4().with_raw_prompt(None), text, &[])), "43");
    }

    /// WP10e (V23 seq 465, thinking off): a leading thought block (bare or OPEN lead, any body) is
    /// held and dropped through its CLOSE or up to a CALL_OPEN; never leaked, whole, per char and
    /// as token pieces. Positive control: the rows' "no drop" cases (mid answer, plain word,
    /// no close) fail if the hold-back drops too much.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_thinking_off_thought_block_dropped() {
        // Rows through the suppress path (Content passthrough), the same table the engine key uses.
        for (input, want) in G4_THOUGHT_BLOCK_ROWS {
            assert_eq!(prose(&run_split(&mut suppress_g4(), input, &[])), want, "{input:?} whole");
            assert_eq!(prose(&run_chars(&mut suppress_g4(), input)), want, "{input:?} chars");
        }
        for lead in ["thought\n", GEMMA4_THINK_OPEN] {
            let body = "line one $5\n42 digits\nmore";
            let text = format!("{lead}{body}<channel|>{ANSWER}");
            assert_eq!(prose(&run_split(&mut gemma4(), &text, &[])), ANSWER, "{lead:?}");
            assert_eq!(prose(&run_chars(&mut gemma4(), &text)), ANSWER, "{lead:?} chars");
            let mut r = gemma4();
            let mut evs = Vec::new();
            for piece in text.split_inclusive(['\n', '>']) {
                evs.extend(r.route(piece, true));
            }
            evs.extend(r.finish().0);
            assert_eq!(prose(&evs), ANSWER, "{lead:?} pieces");
            // lead + body + CALL: one call, no prose.
            let call = format!("{lead}{body}{CALL}");
            for evs in [run_split(&mut gemma4(), &call, &[]), run_chars(&mut gemma4(), &call)] {
                assert_eq!(n_calls(&evs), 1, "{lead:?} call");
                assert_eq!(prose(&evs), "", "{lead:?} call prose");
            }
            // lead + body, no close: released unchanged at finish, in both modes.
            let open = format!("{lead}{body}");
            assert_eq!(prose(&run_chars(&mut gemma4(), &open)), open, "{lead:?} unclosed");
            assert_eq!(prose(&run_split(&mut suppress_g4(), &open, &[])), open, "{lead:?} unclosed suppress");
            // A partial `<chan` at finish after a body: released unchanged.
            let partial = format!("{lead}{body}<chan");
            assert_eq!(prose(&run_chars(&mut gemma4(), &partial)), partial, "{lead:?} partial");
            assert_eq!(prose(&run_chars(&mut suppress_g4(), &partial)), partial, "{lead:?} partial suppress");
        }
        // Positive control: with the hold-back off the block is content.
        let mut bare = gemma4();
        bare.think_hold = None;
        let text = format!("thought\nx<channel|>{ANSWER}");
        assert_ne!(prose(&run_split(&mut bare, &text, &[])), ANSWER);
        thought_block_edges();
    }

    /// WP10e contracts 3-5, 8 (U1b rows, called by `gemma4_thinking_off_thought_block_dropped`):
    /// doubled block, CALL before CLOSE, empty reply, logprob entries and the stop sequence
    /// inside an unclosed block.
    fn thought_block_edges() {
        let doubled = format!("thought\n<channel|>thought\n<channel|>{ANSWER}");
        assert_eq!(prose(&run_split(&mut gemma4(), &doubled, &[])), ANSWER);
        assert_eq!(prose(&run_chars(&mut gemma4(), &doubled)), ANSWER);
        // CALL_OPEN before CLOSE wins; the later CLOSE is prose to the parser (accepted edge).
        let early = format!("thought\nbody{CALL}<channel|>");
        for evs in [run_split(&mut gemma4(), &early, &[]), run_chars(&mut gemma4(), &early)] {
            assert_eq!(n_calls(&evs), 1);
            assert_eq!(prose(&evs), "<channel|>");
        }
        // Lead + body + CLOSE + finish: empty content, no call.
        let evs = run_chars(&mut gemma4(), "thought\nbody<channel|>");
        assert_eq!((prose(&evs).as_str(), n_calls(&evs)), ("", 0));

        // Logprobs. Run the tokens through route_logprob_token, then the Done-site flush.
        let run_lp = |pieces: &[&str]| {
            let mut r = gemma4();
            let mut held = Vec::new();
            let mut evs = Vec::new();
            for (i, p) in pieces.iter().enumerate() {
                evs.extend(route_logprob_token(&mut r, &mut held, p, i as u32, -0.5, Vec::new(), p.as_bytes().to_vec()));
            }
            evs.extend(finish_router(&mut r, &mut held));
            evs
        };
        let text_of = |evs: &[TokenEvent]| -> String {
            evs.iter()
                .map(|e| match e {
                    TokenEvent::Content(c) => c.as_str(),
                    TokenEvent::ContentLogprob { text, .. } => text.as_str(),
                    _ => "",
                })
                .collect()
        };
        let n_entries = |evs: &[TokenEvent]| evs.iter().filter(|e| matches!(e, TokenEvent::ContentLogprob { .. })).count();
        // No close: released, one entry per token, content = lead + body.
        let evs = run_lp(&["thought", "\n", "plan", " more"]);
        assert_eq!(n_entries(&evs), 4);
        assert_eq!(text_of(&evs), "thought\nplan more");
        // Dropped block adds no entry; the answer tokens do.
        let evs = run_lp(&["thought", "\n", "plan", "<channel|>", "ANS", "WER"]);
        assert_eq!(n_entries(&evs), 2);
        assert_eq!(text_of(&evs), "ANSWER");

        // Stop sequence inside an unclosed bare-lead body: cut at the stop at Done.
        let stops = vec!["\n\nObservation:".to_string()];
        let mut r = gemma4();
        let mut acc = String::new();
        let mut held = Vec::new();
        let mut matched = None;
        let mut evs = r.route("thought\nplan\n\nObservation: x tail", true);
        assert!(evs.is_empty());
        evs.extend(dll_path::flush_at_done(r.finish().0, &mut acc, &mut held, &stops, &mut matched));
        assert_eq!(prose(&evs), "thought\nplan");
        assert!(matched.is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_nonempty_think_and_mid_answer_block_unchanged() {
        // A leading thought block with a body is dropped too (WP10e, V23 seq 465), whole and split.
        let real = format!("<|channel>thought\nThe user wants Paris.<channel|>{ANSWER}");
        assert_eq!(prose(&run_split(&mut gemma4(), &real, &[])), ANSWER);
        assert_eq!(prose(&run_chars(&mut gemma4(), &real)), ANSWER);
        // A block later in the answer is left as is.
        let mid = format!("Sure. {BLOCK}{ANSWER}");
        assert_eq!(prose(&run_chars(&mut gemma4(), &mid)), mid);
        // Plain text is untouched.
        assert_eq!(prose(&run_chars(&mut gemma4(), ANSWER)), ANSWER);
        // A lead right after a dropped block counts as a start (contract 3): both are dropped.
        let twice = format!("{BLOCK}{BLOCK}{ANSWER}");
        assert_eq!(prose(&run_split(&mut gemma4(), &twice, &[])), ANSWER);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_cut_mid_empty_think_block_dropped() {
        for cut in [1, 5, 10, 17, 18, 27] {
            let part: String = BLOCK.chars().take(cut).collect();
            let mut r = gemma4();
            let mut evs = r.route(&part, true);
            assert!(evs.is_empty(), "cut {cut}");
            assert!(r.think_holding());
            let (tail, dropped) = r.finish();
            evs.extend(tail);
            assert_eq!(prose(&evs), "", "cut {cut}");
            assert_eq!(dropped, 0);
            assert!(!r.think_holding());
        }
        // Suppressed (tool_choice none / no tools): the block is dropped too.
        let mut s = Router::new("gemma4", true, std::collections::HashMap::new());
        assert_eq!(prose(&run_chars(&mut s, &format!("{BLOCK}{ANSWER}"))), ANSWER);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen_router_ignores_gemma4_think_block() {
        let text = format!("{BLOCK}{ANSWER}");
        for suppress in [false, true] {
            let mut q = Router::new("qwen35moe", suppress, std::collections::HashMap::new());
            assert!(!q.think_holding());
            assert_eq!(prose(&run_chars(&mut q, &text)), text);
            assert_eq!(q.take_think_resolution(), None);
        }
        // An empty chunk on a suppressed Qwen router still yields Content("") (as before).
        let mut q = Router::new("qwen35moe", true, std::collections::HashMap::new());
        assert!(matches!(q.route("", true).as_slice(), [TokenEvent::Content(c)] if c.is_empty()));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_empty_think_stream_equals_nonstream() {
        // Stream = per-token chunks, non-stream = the same events concatenated; both go
        // through one Router, so the assembled content and calls must match a single feed.
        for text in [format!("{BLOCK}{ANSWER}"), format!("{BLOCK}{CALL}"), format!("{BLOCK}x"), ANSWER.to_string()] {
            let one = run_split(&mut gemma4(), &text, &[]);
            let many = run_chars(&mut gemma4(), &text);
            assert_eq!(prose(&one), prose(&many), "{text}");
            assert_eq!(n_calls(&one), n_calls(&many), "{text}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_think_resolution_reported_once() {
        let mut r = gemma4();
        assert!(r.route("<|channel>", true).is_empty());
        assert_eq!(r.take_think_resolution(), None);
        assert_eq!(prose(&r.route("thought\n<channel|>Hi", true)), "Hi");
        assert_eq!(r.take_think_resolution(), Some(true));
        assert_eq!(r.take_think_resolution(), None);
        let mut m = Router::new("gemma4", true, std::collections::HashMap::new());
        assert!(m.route("<|chan", true).is_empty());
        assert_eq!(prose(&m.route("ge", true)), "<|change");
        assert_eq!(m.take_think_resolution(), Some(false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_parallel_false_caps_gemma4_to_one_call() {
        let two = format!("{CALL}{}", CALL.replace("Paris", "London"));
        let calls = |r: &mut Router| {
            let mut evs = r.route(&two, true);
            evs.extend(r.finish().0);
            n_calls(&evs)
        };
        let mut capped = gemma4().cap_parallel(Some(false));
        assert_eq!(calls(&mut capped), 1);
        assert!(capped.any_tool_call_emitted);
        // parallel true or unset: both calls pass; other archs are never capped.
        assert_eq!(calls(&mut gemma4().cap_parallel(Some(true))), 2);
        assert_eq!(calls(&mut gemma4().cap_parallel(None)), 2);
        let qwen = Router::new("qwen35moe", false, std::collections::HashMap::new()).cap_parallel(Some(false));
        assert_eq!(qwen.max_tool_calls, None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_qwen_finish_drops_open_call() {
        let qwen = || Router::new("qwen35moe", false, std::collections::HashMap::new());
        let input = "ok\n<tool_call>\n<function=get_weather>\n<parameter=city>\nPar";
        let mut r = qwen();
        let mut evs = Vec::new();
        for c in input.chars() {
            evs.extend(r.route(&c.to_string(), true));
        }
        let (fin, dropped) = r.finish();
        evs.extend(fin);
        assert_eq!(n_calls(&evs), 0);
        assert_eq!(prose(&evs), "ok\n");
        assert_eq!(
            dropped,
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar".len()
        );
        // A closed call followed by a partial marker.
        let closed = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><tool";
        let mut r = qwen();
        let mut evs = Vec::new();
        for c in closed.chars() {
            evs.extend(r.route(&c.to_string(), true));
        }
        let (fin, dropped) = r.finish();
        evs.extend(fin);
        assert_eq!(n_calls(&evs), 1);
        assert_eq!(prose(&evs), "");
        assert_eq!(dropped, 5);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::openai::schema::{FunctionCall, Message, Thinking, ToolCall};

    #[test]
    fn logprobs_vocab_excludes_padded_ids() {
        let vocab = 200_058u32;
        let top = vec![
            ("a".to_string(), 5u32, -0.1f32),
            ("pad".to_string(), vocab, -0.2),
            ("b".to_string(), vocab - 1, -0.3),
            ("pad2".to_string(), 201_023, -0.4),
        ];
        let cut = cut_padded_top(top.clone(), vocab);
        assert_eq!(cut.iter().map(|t| t.1).collect::<Vec<_>>(), vec![5, vocab - 1]);
        assert!(cut.iter().all(|t| t.1 < vocab));
        // Positive control: unset limit keeps the padded ids (the filter is what removes them).
        assert_eq!(cut_padded_top(top, 0).len(), 4);
    }

    fn plain_msg(role: &str, content: &str, reasoning: Option<&str>) -> Message {
        Message {
            role: role.to_string(),
            content: Some(content.to_string()),
            content_parts: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: reasoning.map(str::to_string),
        }
    }

    #[test]
    fn fold_reasoning_messages_folds_assistant_only() {
        let mut msgs = vec![
            plain_msg("system", "sys", Some("ignored")),
            plain_msg("user", "hi", None),
            plain_msg("assistant", "answer", Some("R")),
            plain_msg("assistant", "no reasoning", None),
            plain_msg("tool", "result", None),
        ];
        let before = msgs.clone();
        fold_reasoning_messages(&mut msgs);
        assert_eq!(msgs[2].content.as_deref(), Some("<think>\nR\n</think>\n\nanswer"));
        for i in [0usize, 1, 3, 4] {
            assert_eq!(msgs[i].content, before[i].content, "message {i}");
            assert_eq!(msgs[i].role, before[i].role, "message {i}");
        }
    }

    const OPEN: &str = GEMMA4_THINK_OPEN;
    const CLOSE: &str = GEMMA4_THINK_CLOSE;
    const CALL: &str = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";

    fn think(open_in_prompt_msgs: &[Message]) -> Router {
        Router::new("gemma4", false, std::collections::HashMap::new())
            .with_thinking(Some(&Thinking::On), open_in_prompt_msgs)
    }

    /// (reasoning, content, tool-call count) of the chunks routed then finished.
    fn run(r: &mut Router, chunks: &[&str]) -> (String, String, usize) {
        let mut evs = Vec::new();
        for c in chunks {
            evs.extend(r.route(c, true));
        }
        let (fin, _) = r.finish();
        evs.extend(fin);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = 0;
        for e in evs {
            match e {
                TokenEvent::Reasoning(t) => reasoning.push_str(&t),
                TokenEvent::Content(t) => content.push_str(&t),
                TokenEvent::ToolCall(_) => calls += 1,
                _ => {}
            }
        }
        (reasoning, content, calls)
    }

    fn splits(s: &str) -> Vec<(String, String)> {
        (0..=s.len())
            .filter(|i| s.is_char_boundary(*i))
            .map(|i| (s[..i].to_string(), s[i..].to_string()))
            .collect()
    }

    #[test]
    fn inkling2_lead_hold_logprob_entries() {
        let ids_of = |toks: &[&str]| -> Vec<u32> {
            let mut r = Router::new("inkling2_loop", false, std::collections::HashMap::new());
            let mut held: Vec<TokenEvent> = Vec::new();
            let mut ids = Vec::new();
            let mut collect = |evs: Vec<TokenEvent>| {
                for e in evs {
                    if let TokenEvent::ContentLogprob { token_id, .. } = e {
                        ids.push(token_id);
                    }
                }
            };
            for (i, t) in toks.iter().enumerate() {
                collect(route_logprob_token(&mut r, &mut held, t, i as u32, -0.5, Vec::new(), t.as_bytes().to_vec()));
            }
            collect(finish_router(&mut r, &mut held));
            ids
        };
        // Released lead: the held token's entry is re-emitted before the releasing token's.
        assert_eq!(
            ids_of(&["<|content_thinking|>", "r", "<|end_message|>", "<|message_", "tail"]),
            vec![3, 4]
        );
        // Positive control: a matched lead drops the held entries; only the answer token has one.
        assert_eq!(
            ids_of(&["<|content_thinking|>", "r", "<|end_message|>", "<|message_model|>", "<|content_text|>", "ans"]),
            vec![5]
        );
        // Lead still held at the end of generation: its entries are dropped with the marker.
        assert_eq!(ids_of(&["<|content_thinking|>", "r", "<|end_message|>", "<|message_"]), Vec::<u32>::new());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_think_split_partition() {
        let ink = || Router::new("inkling2_loop", false, std::collections::HashMap::new());
        let cases: [(&str, &str, &str); 4] = [
            // thinking then text (with the model-message lead)
            (
                "<|content_thinking|>let me think<|end_message|><|message_model|><|content_text|>the answer",
                "let me think",
                "the answer",
            ),
            // text only
            ("<|content_text|>plain answer", "", "plain answer"),
            // truncated thinking (no end marker, partial marker dropped at finish)
            ("<|content_thinking|>still thinking<|end_mess", "still thinking", ""),
            // thinking then a non-text lead is released unchanged
            ("<|content_thinking|>r<|end_message|>tail", "r", "tail"),
        ];
        for (full, want_r, want_c) in cases {
            for i in (0..=full.len()).filter(|i| full.is_char_boundary(*i)) {
                let (a, b) = full.split_at(i);
                let (r, c, n) = run(&mut ink(), &[a, b]);
                assert_eq!((r.as_str(), c.as_str(), n), (want_r, want_c, 0), "split {a:?}|{b:?}");
            }
            let chars: Vec<String> = full.chars().map(|c| c.to_string()).collect();
            let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
            let (r, c, _) = run(&mut ink(), &refs);
            assert_eq!((r.as_str(), c.as_str()), (want_r, want_c), "per char {full:?}");
        }
        // Output that starts with no known lead is content, byte for byte.
        let (r, c, _) = run(&mut ink(), &["hello ", "world"]);
        assert_eq!((r.as_str(), c.as_str()), ("", "hello world"));
        // Negative control: another arch does not split.
        let (r, _, _) = run(&mut Router::new("qwen35", false, std::collections::HashMap::new()), &["<|content_thinking|>x<|end_message|>y"]);
        assert_eq!(r, "");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_answer_end_message_dropped() {
        // V05: the stop id is `<|content_model_end_sampling|>` (200006), so the answer's closing
        // `<|end_message|>` (200010) is in the text; with no tools (suppressed parser) and with
        // tools (invoke_tool_json parser) it never reaches content.
        let cases: [(&str, &str, &str); 5] = [
            ("<|content_text|>43<|end_message|>", "", "43"),
            // a real `<` before the closing marker is content, not a held marker prefix
            ("<|content_text|>a<<|end_message|>", "", "a<"),
            (
                "<|content_thinking|>r<|end_message|><|message_model|><|content_text|>pineapple<|end_message|>",
                "r",
                "pineapple",
            ),
            ("hello<|end_message|>", "", "hello"),
            // truncated close: the partial marker is dropped at finish
            ("<|content_text|>red green blue<|end_mess", "", "red green blue"),
        ];
        for suppress in [true, false] {
            let ink = || Router::new("inkling2_loop", suppress, std::collections::HashMap::new());
            for (full, want_r, want_c) in cases {
                for i in (0..=full.len()).filter(|i| full.is_char_boundary(*i)) {
                    let (a, b) = full.split_at(i);
                    let (r, c, _) = run(&mut ink(), &[a, b]);
                    assert_eq!((r.as_str(), c.as_str()), (want_r, want_c), "suppress {suppress} split {a:?}|{b:?}");
                }
                let chars: Vec<String> = full.chars().map(|c| c.to_string()).collect();
                let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
                let (r, c, _) = run(&mut ink(), &refs);
                assert_eq!((r.as_str(), c.as_str()), (want_r, want_c), "suppress {suppress} per char {full:?}");
            }
        }
        // 3-token repro: the `<` token is held, then released with the marker removed.
        let (_, c, _) = run(
            &mut Router::new("inkling2_loop", true, std::collections::HashMap::new()),
            &["<|content_text|>a", "<", "<|end_message|>"],
        );
        assert_eq!(c, "a<");
        // A marker-only chunk is swallowed; a plain empty chunk is still routed as Content("").
        let mut s = Router::new("inkling2_loop", true, std::collections::HashMap::new());
        assert!(matches!(s.route("<|content_text|>x", true).as_slice(), [TokenEvent::Content(c)] if c == "x"));
        assert!(s.route("<|end_message|>", true).is_empty());
        assert!(matches!(s.route("", true).as_slice(), [TokenEvent::Content(c)] if c.is_empty()));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_thinking_off_reasoning_dropped() {
        // V05: at effort "none" the model still writes a short thought; with thinking off it is
        // dropped (reasoning empty), the answer is unchanged. On / unset keep the reasoning.
        let full = "<|content_thinking|>a short thought<|end_message|><|message_model|><|content_text|>12<|end_message|>";
        let mk = |t: Option<Thinking>, suppress: bool| {
            Router::new("inkling2_loop", suppress, std::collections::HashMap::new()).with_thinking(t.as_ref(), &[])
        };
        for suppress in [true, false] {
            for i in (0..=full.len()).filter(|i| full.is_char_boundary(*i)) {
                let (a, b) = full.split_at(i);
                let (r, c, _) = run(&mut mk(Some(Thinking::Off), suppress), &[a, b]);
                assert_eq!((r.as_str(), c.as_str()), ("", "12"), "off suppress {suppress} split {a:?}|{b:?}");
            }
            for t in [Some(Thinking::On), None] {
                let (r, c, _) = run(&mut mk(t.clone(), suppress), &[full]);
                assert_eq!((r.as_str(), c.as_str()), ("a short thought", "12"), "{t:?} suppress {suppress}");
            }
        }
        // Text-only reply with thinking off is unchanged.
        let (r, c, _) = run(&mut mk(Some(Thinking::Off), true), &["<|content_text|>43<|end_message|>"]);
        assert_eq!((r.as_str(), c.as_str()), ("", "43"));
        // Logprob entries with thinking off: only the answer token "12" has one.
        let mut r = mk(Some(Thinking::Off), true);
        let mut held: Vec<TokenEvent> = Vec::new();
        let mut ids = Vec::new();
        let toks = [
            "<|content_thinking|>", "a short thought", "<|end_message|>", "<|message_model|>",
            "<|content_text|>", "12", "<|end_message|>",
        ];
        for (i, t) in toks.iter().enumerate() {
            for e in route_logprob_token(&mut r, &mut held, t, i as u32, -0.5, Vec::new(), t.as_bytes().to_vec()) {
                if let TokenEvent::ContentLogprob { token_id, .. } = e {
                    ids.push(token_id);
                }
            }
        }
        for e in finish_router(&mut r, &mut held) {
            if let TokenEvent::ContentLogprob { token_id, .. } = e {
                ids.push(token_id);
            }
        }
        assert_eq!(ids, vec![5]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_answer_hold_logprob_entries() {
        let run_toks = |toks: &[&str]| -> (Vec<u32>, String) {
            let mut r = Router::new("inkling2_loop", true, std::collections::HashMap::new());
            let mut held: Vec<TokenEvent> = Vec::new();
            let mut ids = Vec::new();
            let mut content = String::new();
            let mut collect = |evs: Vec<TokenEvent>| {
                for e in evs {
                    match e {
                        TokenEvent::ContentLogprob { token_id, text, .. } => {
                            ids.push(token_id);
                            content.push_str(&text);
                        }
                        TokenEvent::Content(t) => content.push_str(&t),
                        _ => {}
                    }
                }
            };
            for (i, t) in toks.iter().enumerate() {
                collect(route_logprob_token(&mut r, &mut held, t, i as u32, -0.5, Vec::new(), t.as_bytes().to_vec()));
            }
            collect(finish_router(&mut r, &mut held));
            (ids, content)
        };
        // A held `<` token keeps its own entry; the marker token adds none.
        assert_eq!(run_toks(&["<|content_text|>", "x", "<", "y", "<|end_message|>"]).0, vec![1, 2, 3]);
        let (ids, content) = run_toks(&["<|content_text|>", "a", "<", "<|end_message|>"]);
        assert_eq!(ids, vec![1, 2]);
        assert_eq!(content, "a<");
        assert_eq!(run_toks(&["<|content_text|>", "43", "<|end_message|>"]).0, vec![1]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_split_every_split() {
        let full = format!("{OPEN}let me think{CLOSE}the answer");
        for (a, b) in splits(&full) {
            let (r, c, n) = run(&mut think(&[]), &[&a, &b]);
            assert_eq!((r.as_str(), c.as_str(), n), ("let me think", "the answer", 0), "split {a:?}|{b:?}");
        }
        let chars: Vec<String> = full.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let (r, c, _) = run(&mut think(&[]), &refs);
        assert_eq!((r.as_str(), c.as_str()), ("let me think", "the answer"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_open_in_prompt() {
        let msgs = tool_shape();
        let full = format!("pondering{CLOSE}done");
        for (a, b) in splits(&full) {
            let (r, c, _) = run(&mut think(&msgs), &[&a, &b]);
            assert_eq!((r.as_str(), c.as_str()), ("pondering", "done"), "split {a:?}|{b:?}");
        }
    }

    /// V03: the prompt is open-in-thought but the model writes the OPEN marker itself (the served
    /// template rendered no thought tail). The marker must not reach reasoning_content.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_open_in_prompt_model_writes_open() {
        let msgs = tool_shape();
        let cases = [
            (format!("{OPEN}{CLOSE}The weather in Paris is 18 C."), ("", "The weather in Paris is 18 C.")),
            (format!("{OPEN}pondering{CLOSE}done"), ("pondering", "done")),
        ];
        for (full, want) in &cases {
            for (a, b) in splits(full) {
                let (r, c, _) = run(&mut think(&msgs), &[&a, &b]);
                assert_eq!((r.as_str(), c.as_str()), *want, "split {a:?}|{b:?}");
            }
            // Token-like pieces as gemma4 emits them: `<|channel>` `thought` `\n` ...
            let (r, c, _) = run(&mut think(&msgs), &["<|channel>", "thought", "\n", &full[OPEN.len()..]]);
            assert_eq!((r.as_str(), c.as_str()), *want, "token pieces");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_tool_call_inside() {
        let full = format!("{OPEN}need weather {CALL}");
        for (a, b) in splits(&full) {
            let (r, c, n) = run(&mut think(&[]), &[&a, &b]);
            assert_eq!((r.as_str(), c.as_str(), n), ("need weather ", "", 1), "split {a:?}|{b:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_then_call() {
        let full = format!("{OPEN}thought{CLOSE}answer {CALL}");
        for (a, b) in splits(&full) {
            let (r, c, n) = run(&mut think(&[]), &[&a, &b]);
            assert_eq!((r.as_str(), c.as_str(), n), ("thought", "answer ", 1), "split {a:?}|{b:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_empty_block() {
        let full = format!("{OPEN}{CLOSE}answer");
        for (a, b) in splits(&full) {
            let mut r = think(&[]);
            let (re, c, _) = run(&mut r, &[&a, &b]);
            assert_eq!((re.as_str(), c.as_str()), ("", "answer"), "split {a:?}|{b:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_direct_answer() {
        let mut r = think(&[]);
        let evs = r.route("The answer is 43", true);
        assert!(matches!(evs.as_slice(), [TokenEvent::Content(c)] if c == "The answer is 43"), "{evs:?}");
        assert_eq!(r.take_think_resolution(), Some(false));
        assert!(!r.think_holding());
        // A prefix of OPEN that then diverges is released unchanged.
        let mut r = think(&[]);
        assert!(r.route("<|chan", true).is_empty());
        assert!(r.think_holding());
        let (re, c, _) = run(&mut r, &["nel>x"]);
        assert_eq!((re.as_str(), c.as_str()), ("", "<|channel>x"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_finish_partial() {
        let (re, c, n) = run(&mut think(&[]), &[&format!("{OPEN}abc<chan")]);
        assert_eq!((re.as_str(), c.as_str(), n), ("abc", "", 0));
        let (re, c, n) = run(&mut think(&[]), &["<|chan"]);
        assert_eq!((re.as_str(), c.as_str(), n), ("", "", 0));
        let (re, c, n) = run(&mut think(&[]), &[&format!("{OPEN}abc<|tool")]);
        assert_eq!((re.as_str(), c.as_str(), n), ("abc", "", 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_off_unchanged() {
        let empty = format!("{OPEN}{CLOSE}hi");
        for thinking in [Some(Thinking::Off), None] {
            let mut r = Router::new("gemma4", false, std::collections::HashMap::new())
                .with_thinking(thinking.as_ref(), &tool_shape());
            assert!(r.think_hold.is_some() && r.think_split.is_none());
            let (re, c, _) = run(&mut r, &[&empty]);
            assert_eq!((re.as_str(), c.as_str()), ("", "hi"));
            // A non-empty leading block is dropped too when thinking is off (WP10e).
            let mut r = Router::new("gemma4", false, std::collections::HashMap::new())
                .with_thinking(thinking.as_ref(), &[]);
            let (re, c, _) = run(&mut r, &[&format!("{OPEN}x{CLOSE}hi")]);
            assert_eq!((re.as_str(), c.as_str()), ("", "hi"));
        }
        // Non-gemma4 arch is untouched even with thinking on.
        let q = Router::new("qwen35moe", false, std::collections::HashMap::new())
            .with_thinking(Some(&Thinking::On), &[]);
        assert!(q.think_split.is_none() && q.think_hold.is_none());
    }

    fn entries(evs: &[TokenEvent]) -> Vec<(u32, String)> {
        evs.iter()
            .filter_map(|e| match e {
                TokenEvent::ContentLogprob { token_id, text, .. } => Some((*token_id, text.clone())),
                _ => None,
            })
            .collect()
    }

    fn feed_tok(r: &mut Router, held: &mut Vec<TokenEvent>, id: u32, txt: &str) -> Vec<TokenEvent> {
        route_logprob_token(r, held, txt, id, -0.5, Vec::new(), txt.as_bytes().to_vec())
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn router_gemma4_think_logprob_entries() {
        let mut r = think(&[]);
        let mut held = Vec::new();
        let mut all = Vec::new();
        for (id, t) in [(1u32, OPEN), (2, "t1"), (3, "t2"), (4, CLOSE), (5, "a"), (6, "b")] {
            all.extend(feed_tok(&mut r, &mut held, id, t));
        }
        assert_eq!(entries(&all), vec![(5, "a".to_string()), (6, "b".to_string())]);
        assert!(held.is_empty());
        // The block split over several tokens: held entries are dropped with the resolved block.
        let mut r = think(&[]);
        let mut all = Vec::new();
        for (id, t) in [(1u32, "<|channel>"), (2, "thought"), (3, "\n"), (4, "x"), (5, "<channel|>"), (6, "a")] {
            all.extend(feed_tok(&mut r, &mut held, id, t));
        }
        assert_eq!(entries(&all), vec![(6, "a".to_string())]);
        // Direct-answer start after a held prefix: the held entry is released with text "".
        let mut r = think(&[]);
        let mut held = Vec::new();
        let mut all = Vec::new();
        for (id, t) in [(1u32, "<|chan"), (2, "nel>x")] {
            all.extend(feed_tok(&mut r, &mut held, id, t));
        }
        assert_eq!(entries(&all), vec![(1, String::new()), (2, "<|channel>x".to_string())]);
    }

    fn msg(role: &str, calls: bool) -> Message {
        Message {
            role: role.to_string(),
            content: Some(String::new()),
            tool_calls: calls.then(|| {
                vec![ToolCall {
                    id: "c1".to_string(),
                    r#type: "function".to_string(),
                    function: FunctionCall { name: "get_weather".to_string(), arguments: "{}".to_string() },
                }]
            }),
            content_parts: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }

    fn tool_shape() -> Vec<Message> {
        vec![msg("user", false), msg("assistant", true), msg("tool", false)]
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_open_in_prompt_table() {
        // Pinned in laiath-model tokenizer::tests::gemma4_think_prompt_tail_matches_open_in_prompt.
        let table: Vec<(&str, Vec<Message>, bool)> = vec![
            ("user", vec![msg("user", false)], false),
            ("user_asst_calls_tool", tool_shape(), true),
            (
                "user_asst_calls_tool_tool",
                vec![msg("user", false), msg("assistant", true), msg("tool", false), msg("tool", false)],
                true,
            ),
            ("orphan_tool", vec![msg("user", false), msg("tool", false)], false),
            ("asst_calls_only", vec![msg("assistant", true)], false),
            (
                "user_asst_plain_tool",
                vec![msg("user", false), msg("assistant", false), msg("tool", false)],
                false,
            ),
            (
                "anthropic_tool_then_user",
                vec![msg("user", false), msg("assistant", true), msg("tool", false), msg("user", false)],
                false,
            ),
        ];
        for (name, msgs, open) in table {
            assert_eq!(gemma4_open_in_prompt(&msgs), open, "shape {name}");
        }
    }
}

#[cfg(test)]
mod muse_glimmer_split_tests {
    use super::*;
    use crate::protocol::openai::schema::Thinking;

    type Out = (String, String, Vec<(String, String)>);

    fn router(suppress: bool) -> Router {
        let mut types = std::collections::HashMap::new();
        types.insert("value".to_string(), "object".to_string());
        let schemas = std::collections::HashMap::from([("set_value_object".to_string(), types)]);
        Router::new("muse-glimmer", suppress, schemas)
    }

    /// (reasoning, content, (tool name, arguments) per call) of the chunks routed then finished.
    fn run_chunks(r: &mut Router, chunks: &[String]) -> Out {
        let mut evs = Vec::new();
        for c in chunks {
            evs.extend(r.route(c, true));
        }
        evs.extend(r.finish().0);
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for e in evs {
            match e {
                TokenEvent::Reasoning(t) => reasoning.push_str(&t),
                TokenEvent::Content(t) => content.push_str(&t),
                TokenEvent::ToolCall(d) => {
                    let f = d.function.unwrap();
                    calls.push((f.name.unwrap_or_default(), f.arguments.unwrap_or_default()));
                }
                _ => {}
            }
        }
        (reasoning, content, calls)
    }

    fn chars_of(s: &str) -> Vec<String> {
        s.chars().map(|c| c.to_string()).collect()
    }

    fn two_way(s: &str) -> Vec<Vec<String>> {
        (0..=s.len()).filter(|i| s.is_char_boundary(*i)).map(|i| vec![s[..i].to_string(), s[i..].to_string()]).collect()
    }

    const THINK_ANSWER: &str = "<|start|>assistant to=self<|message|>I think.<|eom|><|start|>assistant to=commentary<|message|>note. <|eom|><|start|>assistant to=user<|message|>Answer 42.<|eot|>";
    const NO_START: &str = " to=self<|message|>R<|eom|><|message|>A<|eot|>";
    const TOOL: &str = concat!(
        "<|start|>assistant to=functions.set_value_object<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"set_value_object\">\n",
        "<atem:parameter name=\"value\">{\"x\":1,\"y\":2}</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eot|>",
    );

    fn atem_set_value(json: &str) -> String {
        format!(
            "<|start|>assistant to=functions.set_value_object<|message|><atem:function_calls>\n<atem:invoke name=\"set_value_object\">\n<atem:parameter name=\"value\">{json}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        )
    }

    fn all_splits(text: &str) -> Vec<Vec<String>> {
        let mut v = two_way(text);
        v.push(chars_of(text));
        v.push(vec![text.to_string()]);
        v
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn partition_every_split() {
        let cases = [
            (THINK_ANSWER, "I think.", "note. Answer 42."),
            (NO_START, "R", "A"),
            // text with no header is content unchanged (its end marker is dropped)
            ("plain words<|eot|>", "", "plain words"),
            // truncated reasoning: the partial end marker is dropped at finish
            ("<|start|>assistant to=self<|message|>still thinking<|eo", "still thinking", ""),
            // a `<` inside the answer is content, not a held marker prefix
            ("<|message|>a<b<|eot|>", "", "a<b"),
        ];
        for suppress in [true, false] {
            for (raw, want_r, want_c) in cases {
                for chunks in all_splits(raw) {
                    let (r, c, calls) = run_chunks(&mut router(suppress), &chunks);
                    assert_eq!((r.as_str(), c.as_str(), calls.len()), (want_r, want_c, 0), "suppress {suppress} {chunks:?}");
                }
            }
        }
        // Positive control: an arch with no split leaves the markers in the text and no reasoning.
        let (r, c, _) =
            run_chunks(&mut Router::new("qwen35", false, std::collections::HashMap::new()), &chars_of(THINK_ANSWER));
        assert_eq!(r, "");
        assert!(c.contains("to=self"), "{c:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stream_concat_equals_nonstream() {
        for raw in [THINK_ANSWER, NO_START, TOOL] {
            let whole = run_chunks(&mut router(false), &[raw.to_string()]);
            for chunks in all_splits(raw) {
                assert_eq!(run_chunks(&mut router(false), &chunks), whole, "{chunks:?}");
            }
            // The streamed-parser entry (client stream) gives the same fields.
            let mut s = router(false).with_streaming(true);
            assert_eq!(run_chunks(&mut s, &chars_of(raw)), whole, "streaming parser {raw:?}");
        }
        // Positive control: the reasoning really is split out of the whole-text result.
        assert_eq!(run_chunks(&mut router(false), &[THINK_ANSWER.to_string()]).0, "I think.");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn thinking_off_drops_reasoning_only() {
        for suppress in [true, false] {
            let mk = |t: Option<Thinking>| router(suppress).with_thinking(t.as_ref(), &[]);
            let on = run_chunks(&mut mk(Some(Thinking::On)), &chars_of(THINK_ANSWER));
            assert_eq!(on.0, "I think.");
            for chunks in all_splits(THINK_ANSWER) {
                let off = run_chunks(&mut mk(Some(Thinking::Off)), &chunks);
                assert_eq!((off.0.as_str(), off.1.as_str()), ("", "note. Answer 42."), "{chunks:?}");
            }
            // unset keeps the reasoning, like on
            assert_eq!(run_chunks(&mut mk(None), &chars_of(THINK_ANSWER)), on);
        }
        // Tool calls survive thinking off.
        let (r, c, calls) = run_chunks(&mut router(false).with_thinking(Some(&Thinking::Off), &[]), &chars_of(TOOL));
        assert_eq!((r.as_str(), c.as_str(), calls.len()), ("", "", 1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn raw_prompt_bypasses_split() {
        let mut ex = std::collections::HashMap::new();
        ex.insert("engine.raw_prompt".to_string(), "true".to_string());
        let raw = router(false).with_raw_prompt(Some(&ex));
        assert!(raw.mg_split.is_none());
        let (r, _, _) = run_chunks(&mut router(true).with_raw_prompt(Some(&ex)), &chars_of(THINK_ANSWER));
        assert_eq!(r, "");
        // Positive control: no extra, or raw_prompt false, keeps the split armed.
        assert!(router(false).with_raw_prompt(None).mg_split.is_some());
        ex.insert("engine.raw_prompt".to_string(), "false".to_string());
        assert!(router(false).with_raw_prompt(Some(&ex)).mg_split.is_some());
        // Other archs never arm it.
        assert!(Router::new("qwen35", false, std::collections::HashMap::new()).mg_split.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_call_through_router() {
        for chunks in all_splits(TOOL) {
            let (r, c, calls) = run_chunks(&mut router(false), &chunks);
            assert_eq!((r.as_str(), c.as_str()), ("", ""), "{chunks:?}");
            assert_eq!(calls.len(), 1, "{chunks:?}");
            assert_eq!(calls[0].0, "set_value_object");
            let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
            assert_eq!(args["value"]["x"], 1);
            assert_eq!(args["value"]["y"], 2);
        }
        // Reasoning, a content note and two calls (the first ended by `<|eom|>`) in one reply.
        let multi = format!(
            "<|start|>assistant to=self<|message|>R<|eom|><|start|>assistant to=commentary<|message|>n<|eom|>{}<|eom|>{}",
            atem_set_value(r#"{"x":1}"#),
            format!("{}<|eot|>", atem_set_value(r#"{"x":2}"#)),
        );
        for chunks in all_splits(&multi) {
            let (r, c, calls) = run_chunks(&mut router(false), &chunks);
            assert_eq!((r.as_str(), c.as_str(), calls.len()), ("R", "n", 2), "{chunks:?}");
        }
        // The template's few-shot form has no `<|message|>`: not a call, the text stays in content.
        let few_shot = "<|start|>assistant to=f_add\n\n<atem:function_calls>\n<atem:invoke name=\"f_add\">\n<atem:parameter name=\"a\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        for chunks in all_splits(few_shot) {
            let (_, c, calls) = run_chunks(&mut router(false), &chunks);
            assert!(calls.is_empty(), "{chunks:?}");
            assert!(c.contains("<atem:function_calls>"), "{chunks:?}: {c:?}");
        }
    }
}
