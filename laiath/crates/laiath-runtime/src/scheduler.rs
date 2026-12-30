// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature="M3-batching" per test).
// (Stage 2 audit: 2026-04-29)
//
// Continuous batching scheduler.
//
// Per docs/features/scheduler.md:
//   - Decode-priority scheduling (active decode requests first)
//   - Dynamic batch formation with memory-aware admission
//   - Chunked prefill interleaving (Phase 3.5)
//   - Capacity policies (conservative / aggressive)
//
// Phase 3: core scheduling loop, capacity control, request lifecycle.
// Phase 4: chunked prefill interleaving.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use hdrhistogram::Histogram;
use laiath_cache::cache::{ReqId, KVCacheCoordinator};

/// MS6 parity (issue #1470): fixed bucket boundaries (milliseconds) for the
/// `queue_time` histogram, shared with `laiath-api`'s copy of vLLM's
/// `REQUEST_LATENCY_BUCKETS` (`laiath-api/src/metrics.rs`). Duplicated here
/// rather than imported because `laiath-runtime` sits below `laiath-api` in
/// the crate graph and must not depend on it; both lists must be kept in
/// sync if either changes (the api-side emitter zips this exact list against
/// the cumulative counts returned by `queue_wait_cumulative_counts_ms`).
pub const QUEUE_WAIT_BUCKETS_MS: &[u64] = &[
    300, 500, 800, 1_000, 1_500, 2_000, 2_500, 5_000, 10_000, 15_000, 20_000, 30_000, 40_000,
    50_000, 60_000, 120_000, 240_000, 480_000, 960_000, 1_920_000, 7_680_000,
];

/// Scheduler-side counters for server-metrics aggregation (issue #74).
///
/// Counters are atomic so callers outside the engine thread (e.g. a metrics
/// snapshot endpoint) can read them without synchronising the scheduler
/// itself. Mutated by `schedule_step` when new requests are admitted or
/// rejected; read by the engine task which forwards samples into
/// `ServerMetrics::record_scheduler_event`.
///
/// K-084 (cache-observability — deleted, no replacement, issue #1177) §4: also carries a pool-utilization HDR histogram sampled once per
/// `schedule_step`, plus a `PoolExhausted`-event counter.
pub struct SchedulerMetrics {
    pub admitted: AtomicU64,
    pub rejected_capacity: AtomicU64,
    pub rejected_budget: AtomicU64,
    pub chunked_prefill_iterations: AtomicU64,
    /// Number of prefill chunks whose size was reduced below the configured
    /// `prefill_chunk_size` by the `max_decode_latency_ms` wall-clock budget.
    /// Incremented from `next_prefill_chunk` when the adaptive clamp fires.
    pub prefill_chunks_clamped_by_budget: AtomicU64,
    /// Distribution of pool utilization percent (0..=100) observed across
    /// `schedule_step` calls. 3 significant digits; values represent
    /// allocated/total as an integer percent. (K-084 (cache-observability — deleted, no replacement, issue #1177) §4)
    pub pool_utilization: Mutex<Histogram<u64>>,
    /// Bumped when a capacity rejection occurs AND `pool.free_count() == 0`
    /// (true pool exhaustion, not merely below the reserve threshold).
    pub pool_exhaustion_events: AtomicU64,

    /// MS6 parity (issue #1470): fixed-bucket queue-wait-time histogram
    /// (`engine:queue_time_seconds_bucket`). Exclusive per-bucket counts
    /// against `QUEUE_WAIT_BUCKETS_MS`, converted to Prometheus's cumulative
    /// `_bucket{le=}` form by the api-side emitter (mirrors
    /// `laiath-api::metrics::BucketHistogram`, duplicated here because this
    /// crate cannot depend on `laiath-api`). Recorded once per request at
    /// the `Queued -> Prefilling` admission transition in `schedule_step`.
    queue_wait_bucket_counts: Vec<AtomicU64>,
    queue_wait_sum_ms: AtomicU64,
    queue_wait_count: AtomicU64,
    /// Queue-wait samples and summed ms per priority level (0, 1, 2).
    queue_wait_count_by_level: [AtomicU64; 3],
    queue_wait_sum_ms_by_level: [AtomicU64; 3],
    /// Exclusive per-bucket queue-wait counts per level (same bucketing as
    /// `queue_wait_bucket_counts`).
    queue_wait_bucket_counts_by_level: [Vec<AtomicU64>; 3],
    /// Sum of per-request preemption counts, observed at removal.
    request_preemptions_sum: AtomicU64,
    /// Preemptions by reason.
    preemptions_slot: AtomicU64,
    preemptions_kv: AtomicU64,
    /// Exclusive buckets of preemptions per request (0, 1, 2, 3, 4, >= 5),
    /// observed when the request is removed.
    request_preemptions_buckets: [AtomicU64; 6],
    /// Tokens replayed on resume, and resumes by restore tier
    /// (0 device, 1 host, 2 disk, 3 recompute).
    resume_replayed_tokens: AtomicU64,
    resume_tier_counts: [AtomicU64; 4],
    snapshot_capture_refused: AtomicU64,
}

/// Why a running request was preempted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreemptReason {
    /// A higher-level request waited and all batch slots were busy.
    Slot,
    /// The KV/state pool was exhausted and a lower-level victim existed.
    Kv,
}

/// Priority level used when none is given.
const DEFAULT_PRIORITY_LEVEL: u8 = 1;

impl Default for SchedulerMetrics {
    fn default() -> Self {
        Self {
            admitted: AtomicU64::new(0),
            rejected_capacity: AtomicU64::new(0),
            rejected_budget: AtomicU64::new(0),
            chunked_prefill_iterations: AtomicU64::new(0),
            prefill_chunks_clamped_by_budget: AtomicU64::new(0),
            // 3 sig-digits, auto-range — value domain is 0..=100 percent.
            pool_utilization: Mutex::new(
                Histogram::<u64>::new(3).expect("hdrhistogram new(3) cannot fail"),
            ),
            pool_exhaustion_events: AtomicU64::new(0),
            queue_wait_bucket_counts: QUEUE_WAIT_BUCKETS_MS.iter().map(|_| AtomicU64::new(0)).collect(),
            queue_wait_sum_ms: AtomicU64::new(0),
            queue_wait_count: AtomicU64::new(0),
            queue_wait_count_by_level: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            queue_wait_sum_ms_by_level: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            queue_wait_bucket_counts_by_level: std::array::from_fn(|_| {
                QUEUE_WAIT_BUCKETS_MS.iter().map(|_| AtomicU64::new(0)).collect()
            }),
            request_preemptions_sum: AtomicU64::new(0),
            preemptions_slot: AtomicU64::new(0),
            preemptions_kv: AtomicU64::new(0),
            request_preemptions_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            resume_replayed_tokens: AtomicU64::new(0),
            resume_tier_counts: std::array::from_fn(|_| AtomicU64::new(0)),
            snapshot_capture_refused: AtomicU64::new(0),
        }
    }
}

impl std::fmt::Debug for SchedulerMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchedulerMetrics")
            .field("admitted", &self.admitted.load(Ordering::Relaxed))
            .field(
                "rejected_capacity",
                &self.rejected_capacity.load(Ordering::Relaxed),
            )
            .field(
                "rejected_budget",
                &self.rejected_budget.load(Ordering::Relaxed),
            )
            .field(
                "chunked_prefill_iterations",
                &self.chunked_prefill_iterations.load(Ordering::Relaxed),
            )
            .field(
                "prefill_chunks_clamped_by_budget",
                &self.prefill_chunks_clamped_by_budget.load(Ordering::Relaxed),
            )
            .field(
                "pool_exhaustion_events",
                &self.pool_exhaustion_events.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl SchedulerMetrics {
    /// Take a single snapshot of the counters.
    pub fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.admitted.load(Ordering::Relaxed),
            self.rejected_capacity.load(Ordering::Relaxed),
            self.rejected_budget.load(Ordering::Relaxed),
            self.chunked_prefill_iterations.load(Ordering::Relaxed),
        )
    }

    /// Record a single pool-utilization sample (percent, 0..=100).
    /// Values outside the range are clamped before insertion.
    pub fn record_pool_utilization(&self, percent: u64) {
        let v = percent.min(100);
        if let Ok(mut h) = self.pool_utilization.lock() {
            let _ = h.record(v);
        }
    }

    /// Snapshot of pool-utilization p50/p95/p99 (percent). Empty
    /// histogram returns (0, 0, 0). K-084 (cache-observability — deleted, no replacement, issue #1177) §4.4.
    pub fn pool_utilization_snapshot(&self) -> (u64, u64, u64) {
        match self.pool_utilization.lock() {
            Ok(h) => (
                h.value_at_quantile(0.50),
                h.value_at_quantile(0.95),
                h.value_at_quantile(0.99),
            ),
            Err(_) => (0, 0, 0),
        }
    }

    /// Record one request's queue-wait duration (issue #1470). Lock-free.
    pub fn record_queue_wait_ms(&self, ms: u64) {
        let idx = QUEUE_WAIT_BUCKETS_MS.partition_point(|&b| b < ms);
        if let Some(bucket) = self.queue_wait_bucket_counts.get(idx) {
            bucket.fetch_add(1, Ordering::Relaxed);
        }
        self.queue_wait_sum_ms.fetch_add(ms, Ordering::Relaxed);
        self.queue_wait_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Exclusive per-bucket queue-wait counts, in `QUEUE_WAIT_BUCKETS_MS`
    /// order. The api-side emitter converts these to cumulative
    /// `_bucket{le=}` form (same convention as
    /// `laiath-api::metrics::BucketHistogram::cumulative_counts_seconds`).
    pub fn queue_wait_bucket_counts(&self) -> Vec<u64> {
        self.queue_wait_bucket_counts
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect()
    }

    pub fn queue_wait_sum_ms(&self) -> u64 {
        self.queue_wait_sum_ms.load(Ordering::Relaxed)
    }

    pub fn queue_wait_count(&self) -> u64 {
        self.queue_wait_count.load(Ordering::Relaxed)
    }

    /// [`Self::record_queue_wait_ms`] plus the per-level count and sum.
    pub fn record_queue_wait_level_ms(&self, level: u8, ms: u64) {
        self.record_queue_wait_ms(ms);
        let i = (level as usize).min(2);
        self.queue_wait_count_by_level[i].fetch_add(1, Ordering::Relaxed);
        self.queue_wait_sum_ms_by_level[i].fetch_add(ms, Ordering::Relaxed);
        let idx = QUEUE_WAIT_BUCKETS_MS.partition_point(|&b| b < ms);
        if let Some(bucket) = self.queue_wait_bucket_counts_by_level[i].get(idx) {
            bucket.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Exclusive per-bucket queue-wait counts for levels 0, 1, 2.
    pub fn queue_wait_bucket_counts_by_level(&self) -> [Vec<u64>; 3] {
        std::array::from_fn(|i| {
            self.queue_wait_bucket_counts_by_level[i]
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .collect()
        })
    }

    /// Sum over removed requests of their preemption counts.
    pub fn request_preemptions_sum(&self) -> u64 {
        self.request_preemptions_sum.load(Ordering::Relaxed)
    }

    /// Queue-wait sample counts for levels 0, 1, 2.
    pub fn queue_wait_count_by_level(&self) -> [u64; 3] {
        std::array::from_fn(|i| self.queue_wait_count_by_level[i].load(Ordering::Relaxed))
    }

    /// Summed queue-wait ms for levels 0, 1, 2.
    pub fn queue_wait_sum_ms_by_level(&self) -> [u64; 3] {
        std::array::from_fn(|i| self.queue_wait_sum_ms_by_level[i].load(Ordering::Relaxed))
    }

    /// Count one preemption of the given reason.
    pub fn record_preemption(&self, reason: PreemptReason) {
        match reason {
            PreemptReason::Slot => self.preemptions_slot.fetch_add(1, Ordering::Relaxed),
            PreemptReason::Kv => self.preemptions_kv.fetch_add(1, Ordering::Relaxed),
        };
    }

    /// Preemptions so far with reason Slot.
    pub fn preemptions_slot_total(&self) -> u64 {
        self.preemptions_slot.load(Ordering::Relaxed)
    }

    /// Preemptions so far with reason Kv.
    pub fn preemptions_kv_total(&self) -> u64 {
        self.preemptions_kv.load(Ordering::Relaxed)
    }

    /// Observe one removed request's preemption count.
    pub fn observe_request_preemptions(&self, n: u32) {
        let i = (n as usize).min(5);
        self.request_preemptions_buckets[i].fetch_add(1, Ordering::Relaxed);
        self.request_preemptions_sum.fetch_add(n as u64, Ordering::Relaxed);
    }

    /// Exclusive buckets for 0, 1, 2, 3, 4, >= 5 preemptions per request.
    pub fn request_preemptions_bucket_counts(&self) -> [u64; 6] {
        std::array::from_fn(|i| self.request_preemptions_buckets[i].load(Ordering::Relaxed))
    }

    /// Driver call at resume: restore tier (0 device, 1 host, 2 disk,
    /// 3 recompute; larger values count as 3) and replayed token count.
    pub fn record_resume(&self, tier_index: usize, replayed_tokens: u64) {
        self.resume_tier_counts[tier_index.min(3)].fetch_add(1, Ordering::Relaxed);
        self.resume_replayed_tokens.fetch_add(replayed_tokens, Ordering::Relaxed);
    }

    /// Driver call when the GDN snapshot capture of a victim was refused.
    pub fn record_capture_refused(&self) {
        self.snapshot_capture_refused.fetch_add(1, Ordering::Relaxed);
    }

    /// Total tokens replayed on resume.
    pub fn resume_replayed_tokens_total(&self) -> u64 {
        self.resume_replayed_tokens.load(Ordering::Relaxed)
    }

    /// Resumes by restore tier (0 device, 1 host, 2 disk, 3 recompute).
    pub fn resume_tier_counts(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.resume_tier_counts[i].load(Ordering::Relaxed))
    }

    /// Snapshot captures refused so far.
    pub fn snapshot_capture_refused_total(&self) -> u64 {
        self.snapshot_capture_refused.load(Ordering::Relaxed)
    }
}

/// Request state in the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    /// Waiting in queue for prefill.
    Queued,
    /// Currently being prefilled (possibly chunked).
    Prefilling,
    /// Active decode — generating tokens (AR path).
    Decoding,
    /// Speculative decode — MTP draft/verify cycle.
    Speculating(SpecState),
    /// Completed (EOS or max tokens).
    Completed,
}

/// Why a request reached `RequestState::Completed`.
///
/// The scheduler is the single authority that evaluates the terminal
/// conditions (`is_eos` vs `at_limit`) on every decode/verify step, so it
/// is the correct place to record the cause. The driver reads this back via
/// [`Scheduler::completion_reason`] to set the wire `finish_reason`
/// authoritatively — instead of each of the ~20 driver completion sites
/// re-deriving (and some forgetting) the reason. Added 2026-06-02 (#494
/// follow-up): the prior design collapsed both causes into a bare
/// `Completed`, so completion paths that didn't set `finish_reason`
/// themselves fell through to a default and were mis-reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionReason {
    /// Stopped on the EOS token (natural stop).
    Eos,
    /// Reached `max_new_tokens` (length cap).
    MaxTokens,
}

/// Sub-state within speculative decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecState {
    /// MTP head prefill pending (after main-model prefill completes).
    AwaitMtpPrefill,
    /// Ready to draft k tokens.
    ReadyToDraft,
    /// Drafts produced, ready for verification.
    ReadyToVerify,
}

/// Think budget control for Qwen3.5 CoT (per scheduler.md §4).
#[derive(Debug, Clone, Copy, Default)]
pub enum ThinkBudget {
    /// Auto-detect based on request complexity.
    #[default]
    Auto,
    /// Disable thinking (tool calls, simple responses).
    NoThink,
    /// Low budget (simple Q&A).
    Low(u32),
    /// High budget (complex reasoning).
    High(u32),
}


/// Capacity policy (per scheduler.md §5).
#[derive(Debug, Clone)]
pub enum CapacityPolicy {
    /// Reserve a fraction of the block pool for in-flight requests before
    /// admitting new ones. Default policy.
    Conservative {
        /// Fraction of blocks to keep free (e.g., 0.2 = 20%).
        reserved_ratio: f32,
    },
}

impl Default for CapacityPolicy {
    fn default() -> Self {
        Self::Conservative { reserved_ratio: 0.2 }
    }
}

/// A request tracked by the scheduler.
pub struct SchedulerRequest {
    pub req_id: ReqId,
    pub state: RequestState,
    pub think_budget: ThinkBudget,
    /// Token IDs for prefill (consumed during prefill).
    pub prompt_tokens: Vec<u32>,
    /// Number of prompt tokens already prefilled (for chunked prefill).
    pub prefilled_tokens: usize,
    /// Generated token IDs so far.
    pub generated_tokens: Vec<u32>,
    /// Maximum tokens to generate.
    pub max_new_tokens: usize,
    /// Whether to stop on EOS.
    pub stop_on_eos: bool,
    /// Primary EOS token ID (the one stamped into `tokenizer.ggml.eos_token_id`).
    pub eos_token_id: u32,
    /// Additional stop tokens beyond `eos_token_id`. Empty for single-EOS
    /// archs (Qwen3.5/3.6). Populated for multi-EOS archs like Gemma 4
    /// where `<turn|>` (id 106) closes a model turn but `<eos>` (id 1)
    /// closes the conversation; either should terminate generation.
    /// Drained from `Tokenizer::extra_stop_tokens()` at request creation.
    pub extra_stop_tokens: Vec<u32>,
    /// MTP speculative decode mode. When true, prefill completes into
    /// `Speculating(AwaitMtpPrefill)` instead of `Decoding`.
    pub speculative: bool,
    /// Draft size for speculative decode (k). Only used when `speculative=true`.
    pub draft_size: usize,
    /// Why this request completed (`None` until it reaches `Completed`).
    /// Set by the scheduler at the terminal-condition site; read by the
    /// driver to set the wire `finish_reason`. See [`CompletionReason`].
    pub completion_reason: Option<CompletionReason>,
}

/// A single scheduled action for the worker to execute.
#[derive(Debug)]
pub enum ScheduledAction {
    /// Prefill: process these tokens for this request.
    Prefill {
        req_id: ReqId,
        token_ids: Vec<u32>,
    },
    /// Decode: generate next token for this request (AR path).
    Decode {
        req_id: ReqId,
        /// The last generated token (input to this decode step).
        input_token: u32,
    },
    /// Speculative draft: run k MTP head forwards to produce draft candidates.
    SpecDraft {
        req_id: ReqId,
        /// Number of draft tokens to produce (typically k=2).
        draft_size: usize,
    },
    /// Speculative verify: run main-model batched verify on draft candidates.
    SpecVerify {
        req_id: ReqId,
    },
    /// One multi-sequence prefill forward for the members of one sub-group of
    /// group `gid` (CT-2). Emitted only when every member of the sub-group is
    /// admissible (slots); KV blocks are admitted by the engine's `GroupHost`
    /// (a Defer re-emits the same sub-group on the next step).
    PrefillGroup {
        gid: u64,
        members: Vec<ReqId>,
    },
}

/// How a group is scheduled. `Cold`: all members queued together and split
/// into sub-groups. `PrefixSuffix` (CT-A2): only member `index == 0` (the
/// leader) is queued and prefills the shared prefix; the followers are held
/// until the leader leaves `Prefilling`, then released as sub-groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupKind {
    #[default]
    Cold,
    PrefixSuffix,
}

/// Minimum shared prefix (tokens) for a `PrefixSuffix` group to force a split
/// at the leader (the extra leader forward must pay for itself).
pub const GROUP_SPLIT_MIN_TOKENS: usize = 128;

/// KV block size the group split is rounded down to, so a leader never
/// publishes a GDN snapshot inside a KV page (a radix hit on such a snapshot
/// takes the partial-block copy-on-write path, whose later hits are wrong).
pub const GROUP_SPLIT_ALIGN: usize = 64;

/// Smallest row window every member (and the leader's final chunk) keeps after
/// the split. A forward of at most 64 rows per sequence runs every quantized
/// projection as a per-row GEMV loop (no oneDNN GEMM, `utils.rs`
/// `quant_matvec_batched_soa_kq_bf16out` `m <= 64`), about 12 ms per row, so a
/// 45-62 row window costs 0.5-0.8 s instead of ~50 ms.
pub const GROUP_SPLIT_MIN_WINDOW: usize = 65;

/// Group tag of a request submitted through [`Scheduler::submit_grouped`]
/// (CT-1 extras: `size` members share `gid`, this one is `index`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupTag {
    pub gid: u64,
    pub size: u32,
    pub index: u32,
    pub kind: GroupKind,
}

/// A complete `PrefixSuffix` group whose followers are still held.
struct PsGroup {
    leader: ReqId,
    /// Held followers in index order.
    held: Vec<ReqId>,
}

/// A group the scheduler gave up on (CT-5). The listed members were removed
/// from the scheduler; the caller fails each with one error and frees any
/// slot/blocks it already holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupFailure {
    pub gid: u64,
    pub members: Vec<ReqId>,
    pub reason: &'static str,
}

/// An incomplete group (not all `size` members queued) older than this fails
/// its present members (CT-2/CT-5).
pub const GROUP_ASSEMBLY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Members of one gid while it is still assembling.
struct GroupAssembly {
    size: u32,
    first_at: Instant,
    /// (index, req_id) of the members held so far.
    held: Vec<(u32, ReqId)>,
}

/// Output of a single scheduling step.
pub struct SchedulerOutput {
    /// Actions for the worker to execute this step.
    pub actions: Vec<ScheduledAction>,
    /// Requests that completed this step (caller should collect results).
    pub completed: Vec<ReqId>,
    /// Running requests preempted by this call (state `Queued` again, driver
    /// parks their slots). Always empty with priority scheduling off.
    pub preempted: Vec<(ReqId, PreemptReason)>,
}

/// Continuous batching scheduler.
///
/// Manages a queue of requests and schedules them for execution.
/// Decode requests have priority over prefill (latency-sensitive).
pub struct Scheduler {
    /// Pending requests waiting for prefill.
    queue: VecDeque<ReqId>,
    /// All tracked requests.
    requests: HashMap<ReqId, SchedulerRequest>,
    /// Capacity policy.
    policy: CapacityPolicy,
    /// Maximum batch size (requests per step).
    max_batch_size: usize,
    /// Prefill chunk size in tokens (for chunked prefill).
    prefill_chunk_size: usize,
    /// Wall-clock budget (ms) above which a prefill chunk is considered to
    /// starve active decodes. Used to adaptively shrink the next chunk size
    /// based on observed ms-per-token. Per docs/features/scheduler.md §2.
    max_decode_latency_ms: u64,
    /// Pooled EWMA of observed ms per prefilled token, across all requests.
    /// `None` until at least one `on_prefill_chunk_timing` sample has arrived,
    /// in which case `next_prefill_chunk` fails open and returns the full
    /// configured `prefill_chunk_size`.
    ms_per_token_ewma: Option<f64>,
    /// First sample discard flag. The very first prefill chunk often includes
    /// one-time SYCL kernel JIT compilation, producing a wildly inflated
    /// ms-per-token sample that would shrink subsequent chunks to the minimum
    /// floor for the rest of the session. Skip it.
    ewma_warmup_done: bool,
    /// Observability counters (issue #74). Accessible via `metrics()`.
    metrics: SchedulerMetrics,
    /// MS6 parity (issue #1470): enqueue timestamp per request, keyed
    /// separately from `SchedulerRequest` rather than as a field on it —
    /// avoids touching the three external `SchedulerRequest { .. }`
    /// construction sites (engine driver + tests) for a purely
    /// scheduler-internal observability concern. Inserted in `submit()`,
    /// removed and converted to a `record_queue_wait_ms` sample at the
    /// `Queued -> Prefilling` admission transition in `schedule_step`.
    queued_at: HashMap<ReqId, Instant>,
    /// Priority level per request (0 high, 1 normal, 2 low); absent = 1.
    /// Side map like `queued_at`; removed with the request.
    priority: HashMap<ReqId, u8>,
    /// Requests the preemption selector must skip; removed with the request.
    non_preemptible: std::collections::HashSet<ReqId>,
    /// Priority scheduling on: queue ordered by (level, req_id). Off = FIFO.
    priority_on: bool,
    /// Preemptions so far per request; observed and removed in `remove`.
    preempt_count: HashMap<ReqId, u32>,
    /// Level of the waiting request behind each request's latest preemption.
    preempt_head_level: HashMap<ReqId, u8>,
    /// Group tag per grouped request (CT-2). Separate map, like `queued_at`,
    /// so `SchedulerRequest` literals elsewhere stay untouched.
    group_tags: HashMap<ReqId, GroupTag>,
    /// Groups still waiting for members; their members are not in `queue`.
    group_assembly: HashMap<u64, GroupAssembly>,
    /// Complete groups: the sub-group (in index order) each member belongs to.
    /// The partition is computed once, when the group completes.
    subgroup_of: HashMap<ReqId, Vec<ReqId>>,
    /// Gids already failed; a late member of one fails immediately.
    failed_gids: std::collections::HashSet<u64>,
    /// Failures not yet taken by the caller.
    group_failures: Vec<GroupFailure>,
    /// Max sum of prompt tokens per sub-group; `None` = `prefill_chunk_size`.
    group_token_limit: Option<usize>,
    /// `PrefixSuffix` groups whose followers are held until the leader leaves
    /// `Prefilling`.
    ps_groups: HashMap<u64, PsGroup>,
    /// Split position per `PrefixSuffix` gid (0 = no forced split).
    group_split: HashMap<u64, usize>,
    /// Forced prefill chunk boundary (token index) per request, set from a
    /// prompt-offset hint; removed with the request.
    snapshot_boundary: HashMap<ReqId, usize>,
    /// Page for the prompt-end split (qwen4exp): when `Some(page)`, prefill
    /// chunks end at the cuts of [`prefill_splits`]. `None` = chunks of
    /// `prefill_chunk_size` (every other arch).
    prompt_end_split: Option<usize>,
    /// Requests whose forced boundary is an SWA-only hint (Gemma4 map_only):
    /// after the chunk that ends at the boundary, the next chunk ends on the
    /// unhinted grid (a multiple of `prefill_chunk_size`) again, so the grid
    /// SWA snapshots past the boundary are still captured. Removed with the request.
    snapshot_boundary_regrid: std::collections::HashSet<ReqId>,
    /// Forced prefill chunk ends (ascending token indices) at every image / video
    /// block end of a request: each chunk ends at the first one more than 64 rows
    /// past `done`. Removed with the request.
    vision_boundaries: HashMap<ReqId, Vec<usize>>,
    /// Free per-session slot sets (KV blocks, ring line, conv slot) of an arch that bounds concurrency by
    /// them (inkling2_loop). Set by the engine each tick; `can_admit` refuses at 0 and each admission takes
    /// one, so a request waits in the queue for a slot set instead of failing at alloc. `None` = no bound.
    free_slot_sets: Option<usize>,
    /// Level-2 requests held this step: owner rule, level 2 runs only when no
    /// level-0/1 work exists. Empty with priority scheduling off.
    held: std::collections::HashSet<ReqId>,
    /// `held` of the previous step, for the hold-event diff.
    held_prev: std::collections::HashSet<ReqId>,
    /// Hold transitions `(id, on)` not yet taken by the caller.
    hold_events: Vec<(ReqId, bool)>,
    /// KV-growth victims (`pick_kv_growth_victim`) -> `finish_epoch` at mark time. A request in this map is
    /// re-admitted only after another request finished since (or nothing is running). Empty with the flag off.
    kv_wait: HashMap<ReqId, u64>,
    /// Victims marked with `defer_park`: moved into the next `schedule_step().preempted` as `(id, Kv)`.
    kv_carry: Vec<ReqId>,
    /// A KV-growth park happened: the next `schedule_step` admits nothing.
    no_admit_once: bool,
    /// Count of removed requests that were not `Queued` (a running request finished and released its pages).
    finish_epoch: u64,
}

/// EWMA smoothing factor for the ms-per-token estimate. Higher = more weight
/// on the newest sample. 0.3 is a standard choice for latency tracking where
/// we want to react quickly to shifts (e.g. cold→warm path) without being
/// dominated by one-off spikes.
const MS_PER_TOKEN_EWMA_ALPHA: f64 = 0.3;

/// Minimum chunk size enforced when the wall-clock budget would otherwise
/// shrink the chunk below this floor. Prevents pathological shrinkage on
/// cold-start samples where ms-per-token is wildly inflated.
/// Floor for adaptive chunk sizing. Must be ≥ QUANT_MATVEC_BATCHED_THRESHOLD
/// (16) to ensure all projections in `prefill_from_pos` walk the same DPAS
/// GEMM path as `prefill_with_cache`. Below 16, projections fall back to
/// per-token scalar GEMV which has different fp16/f32 precision behavior,
/// causing catastrophic error accumulation across 40 layers.
const MIN_PREFILL_CHUNK_TOKENS: usize = 128;

/// Group-leader chunk planning: never end a chunk with 1..=64 rows to go
/// toward `target` (the split, or the prompt end once past it), since a
/// window of <= 64 rows runs the slow per-row path. Shorten the chunk so the
/// remainder is exactly 65 when the chunk stays > 64 rows, else extend to
/// `target`. Precondition: `done < end <= target`.
fn group_leader_chunk_end(done: usize, end: usize, target: usize) -> usize {
    let rem = target - end;
    if rem == 0 || rem > 64 {
        end
    } else if target > done + 129 {
        // == `target - 65 > done + 64`, without the underflow at target < 65.
        target - 65
    } else {
        target
    }
}

/// `r(P) = page * floor((p - 2) / page)` (0 when `page == 0` or `p < 2`): the prompt-end rung of [`prefill_splits`].
pub fn prompt_end_rung(p: usize, page: usize) -> usize {
    if page > 0 && p >= 2 { page * ((p - 2) / page) } else { 0 }
}

/// Prompt cut points for a prompt of `p` tokens with chunk `c` and page `page`.
///
/// `c' = max(c, 2)`; cuts are `{k c' : k >= 1, k c' < p, p - k c' >= 2}` plus
/// `r = page * floor((p - 2) / page)` when `page > 0`, `p >= 2`, `r > 0` and
/// `r % c' != 0`, sorted. `r <= p - 2`, so no cut leaves a 1-token tail. The
/// prompt end `p` itself is not in the result.
pub fn prefill_splits(p: usize, c: usize, page: usize) -> Vec<usize> {
    let c = c.max(2);
    let mut out: Vec<usize> = Vec::new();
    let mut k = c;
    while k < p {
        if p - k >= 2 {
            out.push(k);
        }
        k += c;
    }
    {
        let r = prompt_end_rung(p, page);
        if r > 0 && r % c != 0 {
            let pos = out.partition_point(|&x| x < r);
            out.insert(pos, r);
        }
    }
    out
}

/// Window ends for a warm replay from `replay_start` to `full_len`.
///
/// `split_page = None`: the ends of `chunks(c)` from `replay_start`. `Some(page)`:
/// the cuts of [`prefill_splits`]`(full_len, c, page)` above `replay_start`,
/// then `full_len`; a cut one row past the previous end is merged away.
pub fn replay_window_ends(
    replay_start: usize,
    full_len: usize,
    c: usize,
    split_page: Option<usize>,
) -> Vec<usize> {
    if replay_start >= full_len {
        return Vec::new();
    }
    match split_page {
        None => {
            let c = c.max(1);
            let mut ends = Vec::new();
            let mut e = replay_start;
            while e < full_len {
                e = (e + c).min(full_len);
                ends.push(e);
            }
            ends
        }
        Some(page) => {
            let mut ends: Vec<usize> = Vec::new();
            let mut prev = replay_start;
            for s in prefill_splits(full_len, c, page) {
                if s <= replay_start {
                    continue;
                }
                if s == prev + 1 {
                    // merge: drop the one-row call by skipping this cut
                    continue;
                }
                ends.push(s);
                prev = s;
            }
            if ends.last().copied() != Some(full_len) {
                ends.push(full_len);
            }
            ends
        }
    }
}

/// Chunk end on the unhinted prefill grid (multiples of `c`) for a chunk that
/// starts at `done` with proposed end `end` (`done < end <= total`): the next
/// grid point, or the one after it when the next one is within 64 rows; the
/// short-tail guard never makes a 1..=64-row chunk toward the grid point.
pub fn grid_chunk_end(done: usize, end: usize, total: usize, c: usize) -> usize {
    let c = c.max(1);
    let g = (done / c + 1) * c;
    let target = (if g - done > 64 { g } else { g + c }).min(total);
    if target > done {
        group_leader_chunk_end(done, end.min(target), target)
    } else {
        end
    }
}

/// End of the replay window that starts at `start` of a prompt of `total`
/// tokens, chunk size `chunk`: `grid_chunk_end` of the plain `start + chunk`
/// window, so a replay from an off-grid reuse point (a radix hit at a tip or
/// hint snapshot) ends its windows on multiples of `chunk`, the keys the
/// Gemma4 SWA window stager admits. The window never exceeds `chunk` rows: when
/// the grid end would (chunk sizes of 129 rows or less), the plain end is kept.
pub fn grid_replay_window_end(start: usize, total: usize, chunk: usize) -> usize {
    let chunk = chunk.max(1);
    let plain = (start + chunk).min(total);
    if plain <= start {
        return plain;
    }
    let e = grid_chunk_end(start, plain, total, chunk);
    if e > start && e - start <= chunk { e } else { plain }
}

impl Scheduler {
    /// Create a new scheduler.
    pub fn new(policy: CapacityPolicy, max_batch_size: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            requests: HashMap::new(),
            policy,
            max_batch_size,
            // Default prefill chunk = 4096 (was 512). The 512 default was a
            // latency-fairness floor for concurrent decode, but it leaves a
            // large amount of MoE-GEMM efficiency on the table: at the
            // Qwen3.6-35B-A3B dims each expert sees too few tokens per
            // 512-chunk to amortize its fixed GEMM cost (~1.85x slower per
            // token vs a large chunk), and more chunks = more KV re-attention
            // + per-chunk launch/routing overhead. 4096 recovers most of that
            // while keeping the per-chunk attention/scratch memory bounded
            // (works under the 26 GB UMA budget alongside the buffer-reuse
            // overlay). Override with LAIATH_PREFILL_CHUNK; an explicit
            // LAIATH_PREFILL_CHUNK_SIZE at the engine layer also still wins.
            prefill_chunk_size: std::env::var("LAIATH_PREFILL_CHUNK")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(4096),
            max_decode_latency_ms: 100,
            ms_per_token_ewma: None,
            ewma_warmup_done: false,
            metrics: SchedulerMetrics::default(),
            queued_at: HashMap::new(),
            priority: HashMap::new(),
            non_preemptible: std::collections::HashSet::new(),
            priority_on: false,
            preempt_count: HashMap::new(),
            preempt_head_level: HashMap::new(),
            group_tags: HashMap::new(),
            group_assembly: HashMap::new(),
            subgroup_of: HashMap::new(),
            failed_gids: std::collections::HashSet::new(),
            group_failures: Vec::new(),
            group_token_limit: None,
            ps_groups: HashMap::new(),
            group_split: HashMap::new(),
            snapshot_boundary: HashMap::new(),
            prompt_end_split: None,
            snapshot_boundary_regrid: std::collections::HashSet::new(),
            vision_boundaries: HashMap::new(),
            free_slot_sets: None,
            held: std::collections::HashSet::new(),
            held_prev: std::collections::HashSet::new(),
            hold_events: Vec::new(),
            kv_wait: HashMap::new(),
            kv_carry: Vec::new(),
            no_admit_once: false,
            finish_epoch: 0,
        }
    }

    /// Engine-set free slot-set count (`None` = admission not bounded by slot sets).
    pub fn set_free_slot_sets(&mut self, free: Option<usize>) {
        self.free_slot_sets = free;
    }

    /// Requests holding a slot set: admitted and not yet removed.
    pub fn in_flight_count(&self) -> usize {
        self.requests
            .values()
            .filter(|r| {
                matches!(
                    r.state,
                    RequestState::Prefilling | RequestState::Decoding | RequestState::Speculating(_)
                )
            })
            .count()
    }

    /// Requests in `Decoding` (the decode batch a prefill chunk interleaves with).
    pub fn decoding_count(&self) -> usize {
        self.requests.values().filter(|r| matches!(r.state, RequestState::Decoding)).count()
    }

    /// An admission takes one free slot set (no-op when unbounded).
    fn take_slot_set(&mut self) {
        if let Some(n) = self.free_slot_sets.as_mut() {
            *n = n.saturating_sub(1);
        }
    }

    /// Force a prefill chunk to end exactly at token index `p` for `req`
    /// (prompt-offset hint pin). Cleared when the request is removed.
    pub fn set_snapshot_boundary(&mut self, req: ReqId, p: usize) {
        self.snapshot_boundary.insert(req, p);
    }

    /// Like [`Self::set_snapshot_boundary`], for an SWA-only hint: the chunk
    /// after the boundary realigns to the unhinted chunk grid, so later chunk
    /// ends stay on multiples of `prefill_chunk_size` (grid SWA snapshot keys).
    pub fn set_snapshot_boundary_regrid(&mut self, req: ReqId, p: usize) {
        self.snapshot_boundary.insert(req, p);
        self.snapshot_boundary_regrid.insert(req);
    }

    /// Forced chunk boundary of `req`, if any.
    pub fn snapshot_boundary_of(&self, req: ReqId) -> Option<usize> {
        self.snapshot_boundary.get(&req).copied()
    }

    /// Force prefill chunk ends at every vision block end in `ps` for `req`
    /// (sorted and deduplicated here). Cleared when the request is removed.
    pub fn set_vision_boundaries(&mut self, req: ReqId, mut ps: Vec<usize>) {
        ps.sort_unstable();
        ps.dedup();
        self.vision_boundaries.insert(req, ps);
    }

    /// The vision chunk end a chunk starting at `done` stops at: the first one
    /// more than 64 rows past `done` (a closer one is dropped, as for the hint).
    pub fn vision_boundary_after(&self, req: ReqId, done: usize) -> Option<usize> {
        self.vision_boundaries.get(&req)?.iter().copied().find(|&b| b > done + 64)
    }

    /// Access the scheduler counters (issue #74).
    pub fn metrics(&self) -> &SchedulerMetrics {
        &self.metrics
    }

    /// Submit a new request.
    pub fn submit(&mut self, req: SchedulerRequest) {
        self.submit_prio(req, DEFAULT_PRIORITY_LEVEL);
    }

    /// Turn priority scheduling on or off (default off = FIFO).
    pub fn set_priority_scheduling(&mut self, on: bool) {
        self.priority_on = on;
    }

    /// Mark `req` (not) preemptible; only records the mark, read by the
    /// preemption selector.
    pub fn set_preemptible(&mut self, req: ReqId, preemptible: bool) {
        if preemptible {
            self.non_preemptible.remove(&req);
        } else {
            self.non_preemptible.insert(req);
        }
    }

    /// Whether priority scheduling is on.
    pub fn priority_scheduling(&self) -> bool {
        self.priority_on
    }

    /// Running requests that may be preempted for a waiter of level
    /// `head_level`, worst first: (level desc, req_id desc). Excludes `skip`,
    /// grouped and non-preemptible requests.
    fn preempt_candidates(&self, head_level: u8, skip: Option<ReqId>) -> Vec<ReqId> {
        self.running_candidates(head_level.saturating_add(1), skip)
    }

    /// Shared candidate filter: running, ungrouped, preemptible requests of level
    /// >= `min_level`, worst first (level desc, req_id desc), excluding `skip`.
    fn running_candidates(&self, min_level: u8, skip: Option<ReqId>) -> Vec<ReqId> {
        let mut c: Vec<ReqId> = self
            .requests
            .iter()
            .filter(|&(&id, r)| {
                Some(id) != skip
                    && matches!(
                        r.state,
                        RequestState::Decoding | RequestState::Prefilling | RequestState::Speculating(_)
                    )
                    && !self.group_tags.contains_key(&id)
                    && !self.non_preemptible.contains(&id)
                    && self.level(id) >= min_level
            })
            .map(|(&id, _)| id)
            .collect();
        c.sort_unstable_by(|a, b| (self.level(*b), *b).cmp(&(self.level(*a), *a)));
        c
    }

    /// Lowest level of any unfinished level-0/1 request; `None` when there is
    /// none or priority scheduling is off.
    fn higher_work_level(&self) -> Option<u8> {
        if !self.priority_on {
            return None;
        }
        self.requests
            .iter()
            .filter(|&(&id, r)| r.state != RequestState::Completed && self.level(id) <= 1)
            .map(|(&id, _)| self.level(id))
            .min()
    }

    /// A level-2 request that may be held: ungrouped and preemptible (the
    /// `preempt_candidates` filter).
    fn holdable(&self, id: ReqId) -> bool {
        self.level(id) == 2
            && !self.group_tags.contains_key(&id)
            && !self.non_preemptible.contains(&id)
    }

    /// Capacity refused a level-0/1 head while level 2 is held: park the worst
    /// held request (level desc, id desc) so its KV and slot free up. One
    /// victim per call; no-op when nothing is held.
    fn park_held_for_head(
        &mut self,
        hw: Option<u8>,
        head: ReqId,
        preempted: &mut Vec<(ReqId, PreemptReason)>,
        reason: PreemptReason,
    ) {
        if hw.is_none() || self.level(head) > 1 {
            return;
        }
        let victim = self
            .held
            .iter()
            .copied()
            .max_by_key(|&id| (self.level(id), id));
        if let Some(v) = victim {
            self.mark_preempted(v, reason, self.level(head));
            preempted.push((v, reason));
            self.held.remove(&v);
        }
    }

    /// Whether `id` is held this step (owner rule: level 2 runs only when no
    /// level-0/1 work exists).
    pub fn is_held(&self, id: ReqId) -> bool {
        self.held.contains(&id)
    }

    /// Ids held this step, sorted (owner rule: level 2 runs only when no
    /// level-0/1 work exists).
    pub fn held_ids(&self) -> Vec<ReqId> {
        let mut v: Vec<ReqId> = self.held.iter().copied().collect();
        v.sort_unstable();
        v
    }

    /// Take the hold transitions `(id, on)` since the last call (owner rule:
    /// level 2 runs only when no level-0/1 work exists).
    pub fn take_hold_events(&mut self) -> Vec<(ReqId, bool)> {
        std::mem::take(&mut self.hold_events)
    }

    /// Turn a running request back into a queued one: keeps its tokens and
    /// original arrival key, counts the preemption.
    fn mark_preempted(&mut self, id: ReqId, reason: PreemptReason, head_level: u8) {
        self.preempt_head_level.insert(id, head_level);
        if let Some(r) = self.requests.get_mut(&id) {
            r.state = RequestState::Queued;
        }
        self.queued_at.insert(id, Instant::now());
        *self.preempt_count.entry(id).or_insert(0) += 1;
        self.metrics.record_preemption(reason);
        self.enqueue(id);
    }

    /// KV-growth trigger (vLLM style): `for_req` cannot get pages. Pick the worst running request of level
    /// >= `for_req`'s (the requester included; worst level, then latest ReqId) and mark it preempted (reason Kv,
    /// head_level = the requester's level). `None` when priority scheduling is off, a park is already pending
    /// this tick, no other request is running, or no candidate exists. With `defer_park` the victim is carried
    /// into the next `schedule_step().preempted`. The next tick admits nothing and the victim is re-admitted
    /// only after another request finished (or nothing runs).
    pub fn pick_kv_growth_victim(&mut self, for_req: ReqId, defer_park: bool) -> Option<ReqId> {
        if !self.priority_on || !self.kv_carry.is_empty() {
            return None;
        }
        let other_running = self.requests.iter().any(|(&id, r)| {
            id != for_req
                && matches!(
                    r.state,
                    RequestState::Decoding | RequestState::Prefilling | RequestState::Speculating(_)
                )
        });
        if !other_running {
            return None;
        }
        let req_level = self.level(for_req);
        let victim = *self.running_candidates(req_level, None).first()?;
        self.mark_preempted(victim, PreemptReason::Kv, req_level);
        self.no_admit_once = true;
        self.kv_wait.insert(victim, self.finish_epoch);
        if defer_park {
            self.kv_carry.push(victim);
        }
        Some(victim)
    }

    /// A KV-growth park is pending: the victim is marked but not yet returned by `schedule_step`.
    pub fn kv_park_pending(&self) -> bool {
        !self.kv_carry.is_empty()
    }

    /// Rewind a preempted request for its resume: `replay_prompt` becomes the
    /// prompt and prefill restarts at 0; generated tokens are kept so
    /// `max_new_tokens` accounting continues. Returns false for an unknown id.
    pub fn prepare_resume(&mut self, req_id: ReqId, replay_prompt: Vec<u32>) -> bool {
        match self.requests.get_mut(&req_id) {
            Some(r) => {
                r.prompt_tokens = replay_prompt;
                r.prefilled_tokens = 0;
                true
            }
            None => false,
        }
    }

    /// Turn a submitted speculative request into an AR request before its
    /// replay prefill completes (it then ends in `Decoding`, not
    /// `Speculating(AwaitMtpPrefill)`). Returns false for an unknown id.
    pub fn clear_speculative(&mut self, req_id: ReqId) -> bool {
        match self.requests.get_mut(&req_id) {
            Some(r) => {
                r.speculative = false;
                r.draft_size = 0;
                true
            }
            None => false,
        }
    }

    /// Priority level of `id` (0 high, 1 normal, 2 low); unknown ids are 1.
    fn level(&self, id: ReqId) -> u8 {
        self.priority.get(&id).copied().unwrap_or(DEFAULT_PRIORITY_LEVEL)
    }

    /// Public form of [`Self::level`] for the engine's preempt log.
    pub fn priority_level(&self, id: ReqId) -> u8 {
        self.level(id)
    }

    /// Level of the waiting request that caused `id`'s latest preemption.
    pub fn preempt_head_level(&self, id: ReqId) -> Option<u8> {
        self.preempt_head_level.get(&id).copied()
    }

    /// Queue position for a request or sub-group block keyed by its first
    /// member `id`: before the first entry whose `(level, req_id)` is strictly
    /// greater and which is ungrouped or the first member of its sub-group.
    fn priority_insert_pos(&self, id: ReqId) -> usize {
        let key = (self.level(id), id);
        for (i, &e) in self.queue.iter().enumerate() {
            let starts_block = match self.subgroup_of.get(&e) {
                None => true,
                Some(sub) => sub.first() == Some(&e),
            };
            if starts_block && (self.level(e), e) > key {
                return i;
            }
        }
        self.queue.len()
    }

    /// Queue one ungrouped request: FIFO when priority scheduling is off.
    fn enqueue(&mut self, id: ReqId) {
        if self.priority_on {
            let pos = self.priority_insert_pos(id);
            self.queue.insert(pos, id);
        } else {
            self.queue.push_back(id);
        }
    }

    /// Submit a new request at priority `level` (0 high, 1 normal, 2 low).
    pub fn submit_prio(&mut self, req: SchedulerRequest, level: u8) {
        let req_id = req.req_id;
        self.priority.insert(req_id, level.min(2));
        self.queued_at.insert(req_id, Instant::now());
        self.requests.insert(req_id, req);
        self.enqueue(req_id);
    }

    /// Submit a member of a prefill group (CT-2). The member is held (not
    /// queued, owns no slot) until all `tag.size` members arrived; then the
    /// group is split once into sub-groups (sum of prompt tokens <= the group
    /// token limit, count <= `max_batch_size`, greedy in index order) whose
    /// members are queued consecutively.
    pub fn submit_grouped(&mut self, req: SchedulerRequest, tag: GroupTag) {
        self.submit_grouped_prio(req, tag, DEFAULT_PRIORITY_LEVEL);
    }

    /// [`Self::submit_grouped`] at priority `level`.
    pub fn submit_grouped_prio(&mut self, req: SchedulerRequest, tag: GroupTag, level: u8) {
        let req_id = req.req_id;
        if self.failed_gids.contains(&tag.gid) {
            self.group_failures.push(GroupFailure {
                gid: tag.gid,
                members: vec![req_id],
                reason: "group_failed",
            });
            return;
        }
        self.priority.insert(req_id, level.min(2));
        self.queued_at.insert(req_id, Instant::now());
        self.requests.insert(req_id, req);
        self.group_tags.insert(req_id, tag);
        let asm = self.group_assembly.entry(tag.gid).or_insert_with(|| GroupAssembly {
            size: tag.size,
            first_at: Instant::now(),
            held: Vec::new(),
        });
        asm.held.push((tag.index, req_id));
        if asm.held.len() as u32 >= asm.size {
            let mut held = self.group_assembly.remove(&tag.gid).unwrap().held;
            held.sort_unstable();
            if tag.kind == GroupKind::PrefixSuffix {
                let ids: Vec<ReqId> = held.into_iter().map(|(_, id)| id).collect();
                let split = self.ps_split(&ids);
                self.group_split.insert(tag.gid, split);
                let leader = ids[0];
                self.enqueue(leader);
                if ids.len() > 1 {
                    self.ps_groups.insert(tag.gid, PsGroup { leader, held: ids[1..].to_vec() });
                }
                return;
            }
            let weighted: Vec<(ReqId, usize)> = held
                .into_iter()
                .map(|(_, id)| (id, self.requests[&id].prompt_tokens.len()))
                .collect();
            self.queue_subgroups(weighted);
        }
    }

    /// Greedy partition (index order) into sub-groups with sum of weights <=
    /// the group token limit and count <= `max_batch_size`; queues them
    /// consecutively.
    fn queue_subgroups(&mut self, weighted: Vec<(ReqId, usize)>) {
        let limit = self.group_token_limit.unwrap_or(self.prefill_chunk_size);
        let max_count = self.max_batch_size.max(1);
        let mut subs: Vec<Vec<ReqId>> = Vec::new();
        let mut sum = 0usize;
        for (id, len) in weighted {
            match subs.last_mut() {
                Some(cur) if cur.len() < max_count && sum + len <= limit => {
                    cur.push(id);
                    sum += len;
                }
                _ => {
                    subs.push(vec![id]);
                    sum = len;
                }
            }
        }
        for sub in subs {
            if self.priority_on {
                // Insert the block keyed by its first member; register the
                // sub-group after computing the position so the scan sees
                // only already-queued entries.
                let mut pos = self.priority_insert_pos(sub[0]);
                for &id in &sub {
                    self.queue.insert(pos, id);
                    pos += 1;
                    self.subgroup_of.insert(id, sub.clone());
                }
            } else {
                for &id in &sub {
                    self.queue.push_back(id);
                    self.subgroup_of.insert(id, sub.clone());
                }
            }
        }
    }

    /// `split = P` iff `P >= GROUP_SPLIT_MIN_TOKENS` else 0, where
    /// `P = floor(min(LCP(all prompts), min_len - GROUP_SPLIT_MIN_WINDOW) / GROUP_SPLIT_ALIGN) * GROUP_SPLIT_ALIGN`.
    fn ps_split(&self, ids: &[ReqId]) -> usize {
        let first = &self.requests[&ids[0]].prompt_tokens;
        let mut lcp = first.len();
        let mut min_len = first.len();
        for id in &ids[1..] {
            let t = &self.requests[id].prompt_tokens;
            min_len = min_len.min(t.len());
            lcp = lcp.min(first.iter().zip(t.iter()).take_while(|(a, b)| a == b).count());
        }
        let p = lcp.min(min_len.saturating_sub(GROUP_SPLIT_MIN_WINDOW)) / GROUP_SPLIT_ALIGN * GROUP_SPLIT_ALIGN;
        if p >= GROUP_SPLIT_MIN_TOKENS { p } else { 0 }
    }

    /// The leader left `Prefilling`: partition the held followers by window
    /// (`len - split`) and queue them as sub-groups.
    fn release_followers(&mut self, gid: u64) {
        let Some(ps) = self.ps_groups.remove(&gid) else { return };
        let split = self.group_split.get(&gid).copied().unwrap_or(0);
        let weighted: Vec<(ReqId, usize)> = ps
            .held
            .into_iter()
            .filter_map(|id| self.requests.get(&id).map(|r| (id, r.prompt_tokens.len().saturating_sub(split))))
            .collect();
        self.queue_subgroups(weighted);
    }

    /// Split position of a `PrefixSuffix` group member (`Some(0)` = no forced
    /// split); `None` for ungrouped / cold-group / ungrouped-again requests.
    pub fn group_split_of(&self, req: ReqId) -> Option<usize> {
        let tag = self.group_tags.get(&req)?;
        if tag.kind != GroupKind::PrefixSuffix { return None; }
        self.group_split.get(&tag.gid).copied()
    }

    /// Drop the group bookkeeping of `members` so they continue as ordinary
    /// requests. A held follower is queued as an ordinary request; ungrouping
    /// a leader releases the remaining held followers as ordinary requests too.
    pub fn ungroup(&mut self, members: &[ReqId]) {
        for &id in members {
            let tag = self.group_tags.remove(&id);
            self.subgroup_of.remove(&id);
            let Some(tag) = tag else { continue };
            let mut to_queue: Vec<ReqId> = Vec::new();
            if let Some(ps) = self.ps_groups.get_mut(&tag.gid) {
                if ps.leader == id {
                    to_queue = self.ps_groups.remove(&tag.gid).unwrap().held;
                } else if let Some(pos) = ps.held.iter().position(|&h| h == id) {
                    ps.held.remove(pos);
                    to_queue.push(id);
                }
            }
            for h in to_queue {
                self.group_tags.remove(&h);
                if self.requests.contains_key(&h) && !self.queue.contains(&h) {
                    self.queue.push_back(h);
                }
            }
            self.forget_split_if_unused(tag.gid);
        }
    }

    fn forget_split_if_unused(&mut self, gid: u64) {
        if self.group_split.contains_key(&gid) && !self.group_tags.values().any(|t| t.gid == gid) {
            self.group_split.remove(&gid);
        }
    }

    /// Set the max summed prompt tokens of one prefill sub-group (the engine's
    /// multi-sequence chunk: max_ctx for bidirectional). Default: the prefill
    /// chunk size.
    pub fn set_group_token_limit(&mut self, limit: usize) {
        self.group_token_limit = Some(limit);
    }

    /// Fail incomplete groups whose first member is older than
    /// [`GROUP_ASSEMBLY_TIMEOUT`] at `now` (CT-5): present members are removed
    /// and reported via [`Scheduler::take_group_failures`].
    pub fn check_group_timeouts(&mut self, now: Instant) {
        let expired: Vec<u64> = self.group_assembly.iter()
            .filter(|(_, a)| now.saturating_duration_since(a.first_at) >= GROUP_ASSEMBLY_TIMEOUT)
            .map(|(&g, _)| g)
            .collect();
        for gid in expired {
            if let Some(asm) = self.group_assembly.remove(&gid) {
                let members: Vec<ReqId> = asm.held.into_iter().map(|(_, id)| id).collect();
                for &id in &members {
                    self.drop_member(id);
                }
                self.failed_gids.insert(gid);
                self.group_failures.push(GroupFailure { gid, members, reason: "assembly_timeout" });
            }
        }
    }

    /// Take the group failures recorded since the last call.
    pub fn take_group_failures(&mut self) -> Vec<GroupFailure> {
        std::mem::take(&mut self.group_failures)
    }

    /// A member of a group was cancelled or failed (CT-5): remove every other
    /// member still in the scheduler (held, queued in a later sub-group, or
    /// prefilling) and return them so the caller fails them all. Returns an
    /// empty vec for an ungrouped request. `req_id` itself is left for the
    /// caller's own `remove`.
    pub fn fail_group_of(&mut self, req_id: ReqId) -> Vec<ReqId> {
        let Some(tag) = self.group_tags.get(&req_id).copied() else { return Vec::new() };
        let mut others: Vec<ReqId> = self.group_tags.iter()
            .filter(|&(&id, t)| t.gid == tag.gid && id != req_id)
            .map(|(&id, _)| id)
            .collect();
        others.sort_unstable();
        // Before the drops, so removing a held leader does not report again.
        self.ps_groups.remove(&tag.gid);
        for &id in &others {
            self.drop_member(id);
        }
        self.group_assembly.remove(&tag.gid);
        self.failed_gids.insert(tag.gid);
        others
    }

    /// Remove one request and its group bookkeeping.
    fn drop_member(&mut self, req_id: ReqId) {
        self.group_tags.remove(&req_id);
        self.subgroup_of.remove(&req_id);
        self.remove(req_id);
    }

    /// Set prefill chunk size (number of tokens per chunk).
    pub fn set_prefill_chunk_size(&mut self, size: usize) {
        self.prefill_chunk_size = size;
    }

    /// Read the configured prefill chunk size. Used by the engine driver's
    /// radix-hit warm-replay loop to size the per-call ScratchBuffers — the
    /// driver mirrors the scheduler's chunk granularity instead of allocating
    /// `seq_len = full_suffix_len` in one shot (which can exceed the GPU
    /// memory ceiling on long suffixes; see HANDOFF.md §3).
    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill_chunk_size
    }

    /// Set the prompt-end split page (`Some(page)` for qwen4exp, else `None`).
    pub fn set_prompt_end_split(&mut self, page: Option<usize>) {
        self.prompt_end_split = page;
    }

    /// The prompt-end split page set by [`Scheduler::set_prompt_end_split`].
    pub fn prompt_end_split(&self) -> Option<usize> {
        self.prompt_end_split
    }

    /// Set the wall-clock budget (ms) that a single prefill chunk may consume
    /// before it starts eating into decode latency. Per docs/features/scheduler.md
    /// §2 ("Prefill cannot block decode beyond this"). Default 100ms.
    ///
    /// The scheduler uses this together with observed chunk timings (reported
    /// via `on_prefill_chunk_timing`) to adaptively shrink `prefill_chunk_size`
    /// on the next chunk issue, down to [`MIN_PREFILL_CHUNK_TOKENS`].
    pub fn set_max_decode_latency_ms(&mut self, ms: u64) {
        self.max_decode_latency_ms = ms;
    }

    /// Schedule one step: decide what to execute next.
    ///
    /// Priority:
    ///   1. Active decode requests (already prefilled, generating tokens)
    ///   2. In-progress prefill requests (chunked — continue next chunk)
    ///   3. Queued new requests (start prefill if capacity allows)
    ///
    /// Chunked prefill: long prompts are split into `prefill_chunk_size` chunks,
    /// allowing decode requests to interleave between chunks for lower latency.
    pub fn schedule_step(&mut self, coordinator: &KVCacheCoordinator) -> SchedulerOutput {
        let mut actions = Vec::new();
        let completed = Vec::new();
        let mut budget = self.max_batch_size;

        // K-084 (cache-observability — deleted, no replacement, issue #1177) §4.2: sample pool utilization once per step (before any
        // admission mutation) so the histogram reflects the steady-state
        // occupancy the scheduler observed at decision time.
        {
            let pool = coordinator.pool();
            let total = pool.total_blocks() as u64;
            if total > 0 {
                let free = pool.free_count() as u64;
                let allocated = total.saturating_sub(free);
                let percent = (allocated.saturating_mul(100)) / total;
                self.metrics.record_pool_utilization(percent);
            }
        }

        // Preempt pass (priority scheduling only): when the queue head cannot
        // get batch slots, preempt strictly lower-level running requests,
        // worst level then latest arrival first; all-or-nothing.
        let mut preempted: Vec<(ReqId, PreemptReason)> = Vec::new();
        if self.priority_on {
            if let Some(&head) = self.queue.front() {
                let need = self.subgroup_of.get(&head).map_or(1, |s| s.len());
                let active = self
                    .requests
                    .values()
                    .filter(|r| {
                        matches!(
                            r.state,
                            RequestState::Decoding
                                | RequestState::Prefilling
                                | RequestState::Speculating(_)
                        )
                    })
                    .count();
                let free = self.max_batch_size.saturating_sub(active);
                if need > free {
                    let k = need - free;
                    let head_level = self.level(head);
                    let cands = self.preempt_candidates(head_level, None);
                    if cands.len() >= k {
                        for &v in cands.iter().take(k) {
                            self.mark_preempted(v, PreemptReason::Slot, head_level);
                            preempted.push((v, PreemptReason::Slot));
                        }
                    }
                }
            }
        }

        // Lowest-level gate (priority scheduling only): while any level-0/1
        // request exists, level 2 gets no rows and no admission. Prefilling
        // level 2 is parked; post-prefill level 2 is held in its slot, and each
        // held request keeps charging one batch slot.
        let mut hw: Option<u8> = None;
        if self.priority_on {
            hw = self.higher_work_level();
            self.held.clear();
            if let Some(l) = hw {
                let mut pf: Vec<ReqId> = self
                    .requests
                    .iter()
                    .filter(|&(&id, r)| r.state == RequestState::Prefilling && self.holdable(id))
                    .map(|(&id, _)| id)
                    .collect();
                pf.sort_unstable();
                for v in pf {
                    self.mark_preempted(v, PreemptReason::Slot, l);
                    preempted.push((v, PreemptReason::Slot));
                }
                let held: std::collections::HashSet<ReqId> = self
                    .requests
                    .iter()
                    .filter(|&(&id, r)| {
                        matches!(r.state, RequestState::Decoding | RequestState::Speculating(_))
                            && self.holdable(id)
                    })
                    .map(|(&id, _)| id)
                    .collect();
                self.held = held;
            }
            budget = self.max_batch_size.saturating_sub(self.held.len());
        }

        // KV-growth victims marked since the last step (`defer_park`): hand them to the engine to park.
        for v in std::mem::take(&mut self.kv_carry) {
            if self.requests.get(&v).map(|r| r.state) == Some(RequestState::Queued) {
                preempted.push((v, PreemptReason::Kv));
            }
        }

        // Step 1: Schedule all active decode requests (highest priority)
        let mut decode_ids: Vec<ReqId> = self.requests.iter()
            .filter(|(_, r)| r.state == RequestState::Decoding)
            .map(|(&id, _)| id)
            .collect();
        if self.priority_on {
            decode_ids.retain(|id| !self.held.contains(id));
        }

        for req_id in decode_ids {
            if budget == 0 { break; }

            let req = self.requests.get(&req_id).unwrap();
            let input_token = req.generated_tokens.last()
                .copied()
                .unwrap_or(0);

            actions.push(ScheduledAction::Decode { req_id, input_token });
            budget -= 1;
        }

        // Step 1b: Schedule SpecVerify (priority above SpecDraft — verify
        // resolves pending drafts, emits tokens, reduces user-perceived latency).
        if budget > 0 {
            let mut verify_ids: Vec<ReqId> = self.requests.iter()
                .filter(|(_, r)| r.state == RequestState::Speculating(SpecState::ReadyToVerify))
                .map(|(&id, _)| id)
                .collect();
            if self.priority_on {
                verify_ids.retain(|id| !self.held.contains(id));
            }

            for req_id in verify_ids {
                if budget == 0 { break; }
                actions.push(ScheduledAction::SpecVerify { req_id });
                // Budget tracks batch slots, not tokens — `max_batch_size` is
                // sourced from `--max-concurrent`. One verify action = one
                // session-slot in the batched_verify_n_sessions_m kernel call.
                budget -= 1;
            }
        }

        // Step 1c: Schedule SpecDraft (below verify, above prefill).
        if budget > 0 {
            let mut draft_ids: Vec<ReqId> = self.requests.iter()
                .filter(|(_, r)| r.state == RequestState::Speculating(SpecState::ReadyToDraft))
                .map(|(&id, _)| id)
                .collect();
            if self.priority_on {
                draft_ids.retain(|id| !self.held.contains(id));
            }

            for req_id in draft_ids {
                if budget == 0 { break; }
                let draft_size = self.requests.get(&req_id)
                    .map(|r| r.draft_size)
                    .unwrap_or(2);
                actions.push(ScheduledAction::SpecDraft { req_id, draft_size });
                // One draft action = one session-slot (drafts run per-session
                // today; charging k tokens prevented N=4 from packing into
                // the same tick and starved the batched verify path).
                budget -= 1;
            }
        }

        // Step 2 + Step 3: Interleaved chunked prefill.
        //
        // Each tick emits ONE prefill chunk per active Prefilling request
        // (round-robin). The engine driver executes them sequentially within
        // the tick — each chunk's ScratchBuffers are allocated, used, and
        // freed before the next chunk runs, so no activation stacking occurs.
        //
        // This enables concurrent sessions to make prefill progress in
        // lockstep, which is required for per-chunk radix sharing: session A's
        // chunk N lands in the radix tree and session B's chunk N can reuse it.
        //
        // Step 3 admits new requests immediately (capacity permitting) so
        // followers can start alongside leaders instead of waiting for the
        // leader to fully complete.

        // Step 2: Emit one chunk per active Prefilling request.
        {
            let mut prefilling_ids: Vec<ReqId> = self.requests.iter()
                .filter(|(_, r)| r.state == RequestState::Prefilling)
                .map(|(&id, _)| id)
                .collect();

            // Fairness key: drain deferred cold-prefill oldest-first. `self.requests`
            // is a HashMap (zero-bias iteration), so without an explicit order whichever
            // deferred session is re-emitted first wins the next engine-side floor slot
            // purely by HashMap luck — the source of the `[10,3,10,4]` turn-count
            // discreteness. ReqId is monotonic in submit/arrival order (alloc_req_id),
            // so sorting ascending = arrival-order FIFO: the oldest waiting turn-request
            // gets the next floor, and no session can be starved indefinitely. POLICY
            // only — this layer stays GPU-free (see admit_policy / scheduler.rs:553).
            //
            // Scope is prefill-only by design: this emission order gates the scarce
            // cold-prefill *floor* (the engine admits floors strictly in emission order
            // via `c3_admit_cold_prefill`), which is the resource `[10,3,10,4]` contends.
            // Steps 1/1b/1c (decode/verify/draft) are intentionally left HashMap-ordered:
            // those consume budget-bounded batch slots, and in the operating regime
            // (budget = max_batch_size >= active count) every active member is emitted
            // regardless of order, so their order gates nothing contended.
            prefilling_ids.sort_unstable();
            if self.priority_on {
                prefilling_ids.retain(|id| !self.held.contains(id));
            }

            let mut emitted_groups: Vec<Vec<ReqId>> = Vec::new();
            for req_id in prefilling_ids {
                if budget == 0 { break; }
                // A grouped member that has not started (admission deferred
                // by the engine) re-emits its whole sub-group, once.
                if let Some(sub) = self.subgroup_of.get(&req_id) {
                    if self.requests.get(&req_id).is_some_and(|r| r.prefilled_tokens == 0) {
                        if emitted_groups.iter().any(|g| g == sub) { continue; }
                        if budget < sub.len() { break; }
                        let sub = sub.clone();
                        let gid = self.group_tags[&req_id].gid;
                        budget -= sub.len();
                        actions.push(ScheduledAction::PrefillGroup { gid, members: sub.clone() });
                        emitted_groups.push(sub);
                        continue;
                    }
                }
                match self.next_prefill_chunk(req_id) {
                    Some(chunk) => {
                        actions.push(ScheduledAction::Prefill {
                            req_id,
                            token_ids: chunk,
                        });
                        budget -= 1;
                    }
                    None => {
                        actions.push(ScheduledAction::Prefill {
                            req_id,
                            token_ids: Vec::new(),
                        });
                        budget -= 1;
                    }
                }
            }
        }

        // Step 3: Admit new requests if capacity allows.
        self.check_group_timeouts(Instant::now());
        // A KV-growth park happened since the last step: admit nothing in this one (vLLM scheduler.py:1090).
        let skip_admit = std::mem::take(&mut self.no_admit_once);
        while !skip_admit && budget > 0 && !self.queue.is_empty() {
            // Head-of-line (CT-2): a sub-group at the queue head needs slots
            // for all its members; if it does not fit, later requests wait
            // too (the FIFO stop below), so N=1 traffic cannot starve it.
            let head = *self.queue.front().unwrap();
            // A request preempted in this call is not re-admitted in it.
            if preempted.iter().any(|&(id, _)| id == head) { break; }
            // Lowest-level gate: no level-2 admission while level-0/1 work exists.
            if hw.is_some() && self.level(head) == 2 { break; }
            if let Some(sub) = self.subgroup_of.get(&head).cloned() {
                // A group takes `sub.len()` slot sets: never more than are free.
                if budget < sub.len()
                    || !self.can_admit(coordinator)
                    || self.free_slot_sets.is_some_and(|f| f < sub.len())
                {
                    if budget >= sub.len() {
                        self.metrics.rejected_capacity.fetch_add(1, Ordering::Relaxed);
                        if coordinator.pool().free_count() == 0 {
                            self.metrics.pool_exhaustion_events.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let reason = if budget < sub.len() { PreemptReason::Slot } else { PreemptReason::Kv };
                    self.park_held_for_head(hw, head, &mut preempted, reason);
                    break;
                }
                let gid = self.group_tags[&head].gid;
                self.queue.retain(|id| !sub.contains(id));
                for _ in &sub {
                    self.take_slot_set();
                }
                for &id in &sub {
                    if let Some(req) = self.requests.get_mut(&id) {
                        req.state = RequestState::Prefilling;
                    }
                    self.metrics.admitted.fetch_add(1, Ordering::Relaxed);
                    if let Some(queued_since) = self.queued_at.remove(&id) {
                        let lvl = self.level(id);
                        self.metrics.record_queue_wait_level_ms(
                            lvl,
                            queued_since.elapsed().as_millis() as u64,
                        );
                    }
                }
                budget -= sub.len();
                actions.push(ScheduledAction::PrefillGroup { gid, members: sub });
                continue;
            }
            // KV-growth victim: re-admit only after another request finished since the mark, or when
            // nothing is running (the FIFO head-stop: a closed head blocks later arrivals).
            if let Some(&mark) = self.kv_wait.get(&head) {
                if self.finish_epoch <= mark && self.in_flight_count() != 0 {
                    break;
                }
            }
            if self.can_admit(coordinator) {
                if let Some(req_id) = self.queue.pop_front() {
                    self.kv_wait.remove(&req_id);
                    self.take_slot_set();
                    if let Some(req) = self.requests.get_mut(&req_id) {
                        req.state = RequestState::Prefilling;
                    }
                    self.metrics.admitted.fetch_add(1, Ordering::Relaxed);
                    // MS6 parity (issue #1470): queue-wait sample, taken at
                    // the exact moment this request leaves `Queued`.
                    if let Some(queued_since) = self.queued_at.remove(&req_id) {
                        let lvl = self.level(req_id);
                        self.metrics.record_queue_wait_level_ms(
                            lvl,
                            queued_since.elapsed().as_millis() as u64,
                        );
                    }
                    match self.next_prefill_chunk(req_id) {
                        Some(chunk) => {
                            actions.push(ScheduledAction::Prefill {
                                req_id,
                                token_ids: chunk,
                            });
                            budget -= 1;
                        }
                        None => {
                            actions.push(ScheduledAction::Prefill {
                                req_id,
                                token_ids: Vec::new(),
                            });
                            budget -= 1;
                        }
                    }
                }
            } else {
                // Capacity refused: counts as a rejection-this-step for
                // observability (request stays queued).
                self.metrics.rejected_capacity.fetch_add(1, Ordering::Relaxed);
                if coordinator.pool().free_count() == 0 {
                    self.metrics.pool_exhaustion_events.fetch_add(1, Ordering::Relaxed);
                }
                self.park_held_for_head(hw, head, &mut preempted, PreemptReason::Kv);
                break;
            }
        }

        // Hold events: diff this step's held set against the previous one.
        if self.priority_on {
            let mut on: Vec<ReqId> = self.held.difference(&self.held_prev).copied().collect();
            let mut off: Vec<ReqId> = self.held_prev.difference(&self.held).copied().collect();
            on.sort_unstable();
            off.sort_unstable();
            self.hold_events.extend(on.into_iter().map(|id| (id, true)));
            self.hold_events.extend(off.into_iter().map(|id| (id, false)));
            self.held_prev = self.held.clone();
        }

        SchedulerOutput { actions, completed, preempted }
    }

    /// Get the next chunk of tokens to prefill for a request.
    /// Returns None if prefill is already complete.
    ///
    /// When at least one chunk timing has been reported via
    /// `on_prefill_chunk_timing`, the chunk size is clamped so the projected
    /// execution time does not exceed `max_decode_latency_ms` (floored at
    /// [`MIN_PREFILL_CHUNK_TOKENS`] to avoid pathological shrinkage). If no
    /// timing data exists yet, we fail open and issue the full
    /// `prefill_chunk_size` — the first chunk primes the EWMA.
    fn next_prefill_chunk(&mut self, req_id: ReqId) -> Option<Vec<u32>> {
        let req = self.requests.get(&req_id)?;
        let total = req.prompt_tokens.len();
        let done = req.prefilled_tokens;

        if done >= total {
            return None; // prefill complete
        }

        let configured = self.prefill_chunk_size;
        let effective = if let Some(ms_per_tok) = self.ms_per_token_ewma {
            // Guard against degenerate samples (zero/negative). Treat as no data.
            if ms_per_tok > 0.0 {
                let budget = self.max_decode_latency_ms as f64;
                let projected = (budget / ms_per_tok).floor() as i64;
                let clamped = projected.max(MIN_PREFILL_CHUNK_TOKENS as i64) as usize;
                clamped.min(configured)
            } else {
                configured
            }
        } else {
            configured
        };

        if effective < configured {
            self.metrics
                .prefill_chunks_clamped_by_budget
                .fetch_add(1, Ordering::Relaxed);
        }

        // CT-A2: a PrefixSuffix leader stops at the split position.
        let mut end = match self.prompt_end_split {
            None => (done + effective).min(total),
            Some(page) => {
                let splits = prefill_splits(total, configured, page);
                let cut = splits.into_iter().find(|&s| s > done).unwrap_or(total);
                if effective < configured {
                    cut.min((done + effective).min(total))
                } else {
                    cut
                }
            }
        };
        if let Some(tag) = self.group_tags.get(&req_id) {
            if tag.kind == GroupKind::PrefixSuffix && tag.index == 0 {
                if let Some(&split) = self.group_split.get(&tag.gid) {
                    if split > done {
                        end = end.min(split);
                    }
                    if split > 0 {
                        let target = if split > done { split } else { total };
                        end = group_leader_chunk_end(done, end, target);
                    }
                }
            }
        }
        // Hint pin: end a chunk exactly at the boundary. A boundary within 64
        // rows of `done` is dropped (never create a 1..=64-row chunk before it).
        if let Some(&b) = self.snapshot_boundary.get(&req_id) {
            if b > done + 64 && b <= total {
                end = group_leader_chunk_end(done, end.min(b), b);
            } else if b <= done && self.snapshot_boundary_regrid.contains(&req_id) {
                // Past an SWA-only boundary: end on the next grid point.
                end = grid_chunk_end(done, end, total, configured);
            }
        }
        // Vision block ends: every chunk stops at the next image / video block end,
        // so the cold prefill and a radix replay from any earlier block end run the
        // same chunk shapes and each block end is a GDN rung.
        if let Some(b) = self.vision_boundary_after(req_id, done) {
            if b <= total {
                end = group_leader_chunk_end(done, end.min(b), b);
            }
        }
        let chunk = req.prompt_tokens[done..end].to_vec();
        Some(chunk)
    }

    /// Report that a prefill chunk completed for a request.
    ///
    /// `num_tokens`: number of tokens prefilled in this chunk.
    /// If all prompt tokens are now prefilled, transitions to Decoding
    /// (AR) or Speculating(AwaitMtpPrefill) (MTP).
    /// Otherwise stays in Prefilling for the next chunk.
    pub fn on_prefill_complete(&mut self, req_id: ReqId, num_tokens: usize) {
        if let Some(req) = self.requests.get_mut(&req_id) {
            req.prefilled_tokens += num_tokens;
            if req.prefilled_tokens >= req.prompt_tokens.len() {
                if req.speculative {
                    req.state = RequestState::Speculating(SpecState::AwaitMtpPrefill);
                } else {
                    req.state = RequestState::Decoding;
                }
                if let Some(tag) = self.group_tags.get(&req_id).copied() {
                    if tag.kind == GroupKind::PrefixSuffix
                        && self.ps_groups.get(&tag.gid).is_some_and(|g| g.leader == req_id)
                    {
                        self.release_followers(tag.gid);
                    }
                }
            }
        }
    }

    /// #494 follow-up (2026-06-02): rewind a request to re-run cold prefill
    /// from scratch. Used when a full radix cache-hit advanced `prefilled_tokens`
    /// to the whole prompt (via shared-KV chunk-skip) but the engine could not
    /// produce the final-position logits needed to start decoding (no compute
    /// ran, so `last_prefill_logits` is None). Rather than failing the request
    /// with a capacity error, the driver disables radix for it and calls this
    /// to replay cold prefill — which always produces logits. Returns `true`
    /// if the request existed and was rewound.
    pub fn reset_prefill_for_replay(&mut self, req_id: ReqId) -> bool {
        if let Some(req) = self.requests.get_mut(&req_id) {
            req.prefilled_tokens = 0;
            req.state = RequestState::Prefilling;
            true
        } else {
            false
        }
    }

    /// Report observed wall-clock time for the last prefill chunk executed
    /// for `req_id`. Used to adapt the next chunk size so prefill doesn't
    /// exceed `max_decode_latency_ms`. Per docs/features/scheduler.md §2.
    ///
    /// The scheduler maintains a pooled EWMA of ms-per-token across all
    /// requests (per-scheduler, not per-request — v1 simplification). The
    /// caller supplies the elapsed wall-clock for the chunk; the scheduler
    /// derives the per-token cost from the request's current
    /// `prefilled_tokens` delta. If the request is unknown or the chunk
    /// size cannot be determined, the sample is dropped silently.
    pub fn on_prefill_chunk_timing(&mut self, req_id: ReqId, elapsed_ms: u64) {
        // Derive chunk size from the last-completed chunk. The engine is
        // expected to call this *after* `on_prefill_complete`, so
        // `prefilled_tokens` already includes the chunk we're timing. We
        // estimate the chunk size as the minimum of the configured chunk
        // size and the remaining prompt length at the time the chunk was
        // issued. For a pooled estimator this is robust enough — the EWMA
        // smooths out small under-/over-estimates.
        let req = match self.requests.get(&req_id) {
            Some(r) => r,
            None => return,
        };

        // Best-effort chunk size: how many tokens could this chunk have
        // covered? At minimum the chunk was >=1 token (elapsed was
        // recorded). We clamp to the current prefilled boundary.
        let prefilled = req.prefilled_tokens;
        let chunk_tokens = prefilled.min(self.prefill_chunk_size).max(1);

        let sample = (elapsed_ms as f64) / (chunk_tokens as f64);
        if !sample.is_finite() || sample <= 0.0 {
            return;
        }

        if !self.ewma_warmup_done {
            self.ewma_warmup_done = true;
            return;
        }

        // Cap outlier samples: SYCL kernel JIT can inflate a single sample
        // 100x above steady-state, driving chunk size to MIN for many
        // subsequent requests. Steady-state prefill on LNL/B390 is
        // ~0.3-0.6 ms/tok; cap at 2.0 to reject JIT outliers.
        const MAX_SAMPLE_MS_PER_TOK: f64 = 2.0;
        let sample = sample.min(MAX_SAMPLE_MS_PER_TOK);

        self.ms_per_token_ewma = Some(match self.ms_per_token_ewma {
            Some(prev) => MS_PER_TOKEN_EWMA_ALPHA * sample + (1.0 - MS_PER_TOKEN_EWMA_ALPHA) * prev,
            None => sample,
        });
    }

    /// Report that a decode step completed. Returns true if request is finished.
    pub fn on_decode_complete(&mut self, req_id: ReqId, token_id: u32) -> bool {
        if let Some(req) = self.requests.get_mut(&req_id) {
            let is_eos = req.stop_on_eos
                && (token_id == req.eos_token_id
                    || req.extra_stop_tokens.contains(&token_id));
            req.generated_tokens.push(token_id);
            // Evaluated after the push, like `on_spec_verify_complete`: the
            // request is done once it holds `max_new_tokens` tokens. Checking
            // before the push made `max_tokens=N` emit N+1 tokens and, for
            // N=1, ran a whole extra decode step after the prefill token (an
            // AR request returned max_tokens + 1 tokens).
            let at_limit = req.generated_tokens.len() >= req.max_new_tokens;

            if is_eos || at_limit {
                // EOS takes precedence over the length cap when both hold on
                // the same token (the EOS token IS the max-th token).
                req.completion_reason = Some(if is_eos {
                    CompletionReason::Eos
                } else {
                    CompletionReason::MaxTokens
                });
                req.state = RequestState::Completed;
                return true;
            }
        }
        false
    }

    /// Report MTP head prefill completed. Transitions to ReadyToDraft.
    pub fn on_mtp_prefill_complete(&mut self, req_id: ReqId) {
        if let Some(req) = self.requests.get_mut(&req_id) {
            if req.state == RequestState::Speculating(SpecState::AwaitMtpPrefill) {
                req.state = RequestState::Speculating(SpecState::ReadyToDraft);
            }
        }
    }

    /// Report speculative draft completed. Transitions to ReadyToVerify.
    pub fn on_spec_draft_complete(&mut self, req_id: ReqId) {
        if let Some(req) = self.requests.get_mut(&req_id) {
            if req.state == RequestState::Speculating(SpecState::ReadyToDraft) {
                req.state = RequestState::Speculating(SpecState::ReadyToVerify);
            }
        }
    }

    /// Report speculative verify completed. Accepts `n_tokens` into generated.
    /// Returns true if request is finished (EOS or max tokens).
    pub fn on_spec_verify_complete(
        &mut self,
        req_id: ReqId,
        accepted_tokens: &[u32],
    ) -> bool {
        if let Some(req) = self.requests.get_mut(&req_id) {
            for &tok in accepted_tokens {
                req.generated_tokens.push(tok);
                if req.stop_on_eos
                    && (tok == req.eos_token_id || req.extra_stop_tokens.contains(&tok))
                {
                    req.completion_reason = Some(CompletionReason::Eos);
                    req.state = RequestState::Completed;
                    return true;
                }
                if req.generated_tokens.len() >= req.max_new_tokens {
                    req.completion_reason = Some(CompletionReason::MaxTokens);
                    req.state = RequestState::Completed;
                    return true;
                }
            }
            // Not done — go back to draft phase.
            req.state = RequestState::Speculating(SpecState::ReadyToDraft);
        }
        false
    }

    /// Remove a completed request from the scheduler.
    pub fn remove(&mut self, req_id: ReqId) -> Option<SchedulerRequest> {
        self.queue.retain(|&id| id != req_id);
        // Only relevant for a request removed while still `Queued`
        // (cancelled before admission) — the admission path already drains
        // this in `schedule_step`. Prevents a leak on cancel-before-admit.
        self.queued_at.remove(&req_id);
        self.priority.remove(&req_id);
        self.non_preemptible.remove(&req_id);
        self.held.remove(&req_id);
        self.held_prev.remove(&req_id);
        let preempts = self.preempt_count.remove(&req_id);
        self.preempt_head_level.remove(&req_id);
        if self.priority_on && self.requests.contains_key(&req_id) {
            self.metrics.observe_request_preemptions(preempts.unwrap_or(0));
        }
        let tag = self.group_tags.remove(&req_id);
        self.subgroup_of.remove(&req_id);
        self.snapshot_boundary.remove(&req_id);
        self.snapshot_boundary_regrid.remove(&req_id);
        self.vision_boundaries.remove(&req_id);
        // A running request leaving frees its pages: open the KV-growth re-admission gates.
        if self.requests.get(&req_id).is_some_and(|r| r.state != RequestState::Queued) {
            self.finish_epoch += 1;
        }
        self.kv_wait.remove(&req_id);
        self.kv_carry.retain(|&id| id != req_id);
        let removed = self.requests.remove(&req_id);
        if let Some(tag) = tag {
            if let Some(ps) = self.ps_groups.get_mut(&tag.gid) {
                if ps.leader == req_id {
                    // Leader removed before it left Prefilling (cancel/error/
                    // timeout): the held followers can never be released.
                    let members = self.ps_groups.remove(&tag.gid).map(|g| g.held).unwrap_or_default();
                    for &id in &members {
                        self.drop_member(id);
                    }
                    self.failed_gids.insert(tag.gid);
                    self.group_failures.push(GroupFailure {
                        gid: tag.gid,
                        members,
                        reason: "leader_removed",
                    });
                } else {
                    ps.held.retain(|&h| h != req_id);
                }
            }
            self.forget_split_if_unused(tag.gid);
        }
        removed
    }

    /// Check if a new request can be admitted based on capacity policy.
    fn can_admit(&self, coordinator: &KVCacheCoordinator) -> bool {
        // no free slot set, the request waits.
        if self.free_slot_sets == Some(0) {
            return false;
        }
        match &self.policy {
            CapacityPolicy::Conservative { reserved_ratio } => {
                // The reserved-ratio gate exists to stop a newly-admitted
                // request from starving requests that are ALREADY in flight
                // (Prefilling / Decoding / Speculating) of the headroom they
                // need to finish. When there are no such active requests, the
                // gate protects nothing — and blocking here deadlocks the
                // engine: with `max_concurrent=1` (or any idle moment) the
                // sole queued request can never be admitted once prior turns'
                // radix entries fill the pool, yet nothing will free those
                // blocks because admission is the very thing being refused.
                //
                // Such a request reclaims pool blocks reactively via
                // `alloc_n_with_evict` (LRU radix eviction) during prefill —
                // BUT only when a radix tree is attached to evict from. We
                // therefore bypass the gate for the idle case only when the
                // backend carries a radix tree; with no tree the pool is
                // genuinely un-reclaimable and the conservative gate still
                // applies (fail-fast rejection rather than a false admit).
                // (Observed as the WL-06 radix-32k turn-3 100%-CPU hang.)
                let has_active = self.requests.values().any(|r| matches!(
                    r.state,
                    RequestState::Prefilling
                        | RequestState::Decoding
                        | RequestState::Speculating(_)
                ));
                if !has_active && coordinator.radix_tree().is_some() {
                    return true;
                }
                let pool = coordinator.pool();
                let free_ratio = pool.free_count() as f32 / pool.total_blocks() as f32;
                if free_ratio > *reserved_ratio || coordinator.radix_tree().is_none() {
                    return free_ratio > *reserved_ratio;
                }
                // With a request in flight, radix blocks that eviction can
                // reclaim now count as available (sglang `rem_total_tokens`
                // adds `evictable_size`): otherwise prior turns' cache filling
                // the pool holds every new request until the active one ends.
                // The queue head's own prefix is excluded, as its match will
                // lock and reuse those blocks rather than free them.
                let head_prompt = self
                    .queue
                    .front()
                    .and_then(|id| self.requests.get(id))
                    .map_or(&[][..], |r| r.prompt_tokens.as_slice());
                let evictable = coordinator.fa_evictable_blocks(head_prompt);
                (pool.free_count() + evictable) as f32 / pool.total_blocks() as f32
                    > *reserved_ratio
            }
        }
    }

    /// Get a request by ID.
    pub fn get_request(&self, req_id: ReqId) -> Option<&SchedulerRequest> {
        self.requests.get(&req_id)
    }

    /// Why `req_id` completed, if it has. Returns `None` when the request is
    /// unknown or still in flight. The driver uses this to set the wire
    /// `finish_reason` authoritatively at finalize (see [`CompletionReason`]).
    pub fn completion_reason(&self, req_id: ReqId) -> Option<CompletionReason> {
        self.requests.get(&req_id).and_then(|r| r.completion_reason)
    }

    /// Get number of active (non-completed) requests.
    pub fn active_count(&self) -> usize {
        self.requests.values()
            .filter(|r| !matches!(r.state, RequestState::Completed))
            .count()
    }

    /// Get number of queued (waiting for prefill) requests.
    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    /// Aggregate scheduler counters in one snapshot (Plan v3, C5a / Policy P4).
    ///
    /// Thin aggregator over [`active_count`] and [`queue_len`]; the latency
    /// histograms (TTFT / ITL) live in `laiath-api::engine_metrics` per
    /// `docs/architecture/authoritative-architecture.md` §7.1 because they require access to per-request timing fields
    /// (`RequestCtx`) owned by the engine crate.
    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            active: self.active_count(),
            queued: self.queue_len(),
            max_batch_size: self.max_batch_size,
        }
    }
}

/// Snapshot of high-level scheduler counters (Plan v3, C5a).
///
/// Returned by [`Scheduler::stats`]. Designed to be cheap to compute and
/// safe to call from any context — it reads in-memory counters only and
/// does not allocate beyond the returned struct itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Requests currently tracked and not yet `Completed`
    /// (i.e. `Queued | Prefilling | Decoding`).
    pub active: usize,
    /// Requests waiting in the prefill queue (`Queued`).
    pub queued: usize,
    /// Configured maximum requests per scheduling step.
    pub max_batch_size: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use laiath_cache::memory::BlockPool;
    use laiath_cache::LayerType;

    fn make_coordinator() -> KVCacheCoordinator {
        let pool = BlockPool::with_blocks(128, 4096, 16);
        let layer_types = vec![
            LayerType::Gdn, LayerType::Gdn, LayerType::Gdn,
            LayerType::FullAttention,
        ];
        KVCacheCoordinator::new(pool, layer_types)
    }

    fn make_request(id: ReqId, prompt_len: usize) -> SchedulerRequest {
        SchedulerRequest {
            req_id: id,
            state: RequestState::Queued,
            think_budget: ThinkBudget::NoThink,
            prompt_tokens: vec![1; prompt_len],
            prefilled_tokens: 0,
            generated_tokens: Vec::new(),
            max_new_tokens: 10,
            stop_on_eos: true,
            eos_token_id: 248046,
            extra_stop_tokens: Vec::new(),
            speculative: false,
            draft_size: 2,
            completion_reason: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_scheduler_submit_and_schedule() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        sched.submit(make_request(1, 32));
        assert_eq!(sched.queue_len(), 1);
        assert_eq!(sched.active_count(), 1);

        // First step: should schedule prefill for request 1
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        assert!(matches!(output.actions[0], ScheduledAction::Prefill { req_id: 1, .. }));
        assert_eq!(sched.queue_len(), 0); // removed from queue
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_scheduler_decode_priority() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        // Submit and prefill request 1
        sched.submit(make_request(1, 32));
        sched.schedule_step(&coord); // prefill
        sched.on_prefill_complete(1, 32); // now decoding

        // Submit request 2 (still queued)
        sched.submit(make_request(2, 16));

        // Schedule: should get decode for req 1 first, then prefill for req 2
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 2);
        assert!(matches!(output.actions[0], ScheduledAction::Decode { req_id: 1, .. }));
        assert!(matches!(output.actions[1], ScheduledAction::Prefill { req_id: 2, .. }));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_scheduler_completion() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        sched.submit(make_request(1, 10));
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 10);

        // Generate tokens until EOS
        let done = sched.on_decode_complete(1, 100); // not EOS
        assert!(!done);

        let done = sched.on_decode_complete(1, 248046); // EOS
        assert!(done);

        let req = sched.get_request(1).unwrap();
        assert_eq!(req.state, RequestState::Completed);
        assert_eq!(req.generated_tokens, vec![100, 248046]);
        // #494 follow-up: the scheduler records WHY it completed so the driver
        // can set finish_reason authoritatively.
        assert_eq!(sched.completion_reason(1), Some(CompletionReason::Eos));
    }

    /// #494 follow-up — `reset_prefill_for_replay` rewinds a request so the
    /// driver can re-run cold prefill (full cache-hit-without-logits recovery).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_reset_prefill_for_replay() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.submit(make_request(1, 10));
        sched.schedule_step(&coord);
        // Simulate a full cache-hit that advanced prefill to completion.
        sched.on_prefill_complete(1, 10);
        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Decoding);
        assert_eq!(sched.get_request(1).unwrap().prefilled_tokens, 10);

        // Replay: rewind to cold prefill.
        assert!(sched.reset_prefill_for_replay(1));
        assert_eq!(sched.get_request(1).unwrap().prefilled_tokens, 0);
        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Prefilling);
        // Unknown request → false.
        assert!(!sched.reset_prefill_for_replay(999));
    }

    /// #494 follow-up — the scheduler records `MaxTokens` when a request hits
    /// its length cap (no EOS), so the driver reports `Length` rather than
    /// falling through to the CapacityExhausted default. Regression guard for
    /// the empty-503 mislabeling.
    /// `max_new_tokens = 1` (decision-style / readout requests): the token
    /// sampled after prefill already hits the cap, so the request completes
    /// there instead of scheduling a further decode step that emits a second
    /// token.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_max_new_tokens_one_completes_on_first_token() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        let mut r = make_request(1, 10);
        r.max_new_tokens = 1;
        sched.submit(r);
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 10);

        let done = sched.on_decode_complete(1, 100); // non-EOS first token
        assert!(done, "the first token is the max-th token: request is done");
        assert_eq!(sched.get_request(1).unwrap().generated_tokens, vec![100]);
        assert_eq!(sched.completion_reason(1), Some(CompletionReason::MaxTokens));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_completion_reason_max_tokens() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        // make_request sets max_new_tokens = 10, stop_on_eos = true.
        sched.submit(make_request(1, 10));
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 10);

        // Generate non-EOS tokens until the length cap trips: the 10th token
        // completes the request, so exactly max_new_tokens tokens are generated.
        let mut calls = 0;
        let mut done = false;
        for _ in 0..20 {
            calls += 1;
            done = sched.on_decode_complete(1, 100); // non-EOS token
            if done {
                break;
            }
        }
        assert!(done, "request must complete at the length cap");
        assert_eq!(calls, 10, "the max_new_tokens-th token must complete the request");
        assert_eq!(sched.get_request(1).unwrap().generated_tokens.len(), 10);
        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Completed);
        assert_eq!(
            sched.completion_reason(1),
            Some(CompletionReason::MaxTokens),
            "length-capped completion must record MaxTokens (→ wire finish_reason=Length)"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_scheduler_capacity_conservative() {
        // Pool with only 8 blocks, conservative policy reserves 20% = 1.6 → 2 blocks
        let pool = BlockPool::with_blocks(8, 4096, 16);
        let layer_types = vec![LayerType::Gdn, LayerType::FullAttention];
        let coord = KVCacheCoordinator::new(pool, layer_types);

        let mut sched = Scheduler::new(
            CapacityPolicy::Conservative { reserved_ratio: 0.2 },
            4,
        );

        // Submit many requests
        for i in 0..10 {
            sched.submit(make_request(i, 16));
        }

        // First schedule should admit up to budget (capacity allows all with
        // 100% free > 20%). With interleaved prefill, multiple requests can be
        // admitted in a single tick.
        let output = sched.schedule_step(&coord);
        assert!(!output.actions.is_empty(), "at least one request admitted");
    }

    #[test]
    fn test_idle_admission_ignores_reserved_ratio() {
        // Regression for the WL-06 radix-32k turn-3 100%-CPU hang: when the
        // engine is otherwise idle (no Prefilling/Decoding/Speculating
        // request), the reserved-ratio gate must NOT block the sole queued
        // request even if the pool is below the reserved threshold. Prior
        // turns' radix entries can fill the pool; the admitted request
        // reclaims those blocks via reactive LRU eviction during prefill.
        // Without this, the driver busy-spins forever (schedule_step emits
        // zero actions while the slot persists).
        use laiath_cache::radix::RadixTree;
        use laiath_cache::{KvCacheBackend, SharedBlockPool};
        use std::sync::Arc;

        let pool = BlockPool::with_blocks(8, 4096, 16);
        // A radix tree must be attached: the idle-admission bypass only fires
        // when there are evictable radix blocks to reclaim during prefill.
        let backend = KvCacheBackend::new(
            Arc::new(SharedBlockPool::new(0, 1, 8, 64, 2048)),
            None,
            Arc::new(RadixTree::new()),
        );
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
            .with_backend(backend);
        // Drain the pool below the 20% reserved threshold (leave 1 of 8 = 12.5%).
        let _held = coord.pool_mut().alloc_n(7).expect("alloc 7 of 8");
        assert!(
            (coord.pool().free_count() as f32 / coord.pool().total_blocks() as f32) <= 0.2,
            "precondition: pool below reserved ratio"
        );

        let mut sched = Scheduler::new(
            CapacityPolicy::Conservative { reserved_ratio: 0.2 },
            1,
        );
        sched.submit(make_request(1, 16));

        // No active requests → the sole queued request must be admitted
        // despite the pool being below the reserved ratio.
        let output = sched.schedule_step(&coord);
        assert!(
            output.actions.iter().any(|a| matches!(a, ScheduledAction::Prefill { .. })),
            "idle engine must admit the sole queued request even under pool pressure"
        );
    }

    // ── Busy admission counts evictable radix blocks (task 11-24) ──
    //
    // Pool of 10 blocks, reserved_ratio 0.2. Request 1 is admitted on an
    // empty pool and stays Prefilling (active); the pool is then filled and
    // request 2 is queued. Before the fix the busy gate saw free=0 and held
    // request 2 until request 1 ended, even when every block was cache.

    fn radix_coord(blocks: usize) -> (KVCacheCoordinator, std::sync::Arc<laiath_cache::radix::RadixTree>) {
        radix_coord_on(laiath_cache::radix::RadixTree::new(), blocks)
    }

    /// `radix_coord` over a caller-configured tree (e.g. a test spill policy).
    fn radix_coord_on(
        tree: laiath_cache::radix::RadixTree,
        blocks: usize,
    ) -> (KVCacheCoordinator, std::sync::Arc<laiath_cache::radix::RadixTree>) {
        use laiath_cache::{KvCacheBackend, SharedBlockPool};
        use std::sync::Arc;
        let tree = Arc::new(tree);
        let backend = KvCacheBackend::new(
            Arc::new(SharedBlockPool::new(0, 1, blocks, 64, 2048)),
            None,
            Arc::clone(&tree),
        );
        let coord = KVCacheCoordinator::new(
            BlockPool::with_blocks(blocks, 4096, 2),
            vec![LayerType::FullAttention],
        )
        .with_backend(backend);
        (coord, tree)
    }

    /// Radix entry at `tokens` (2 tokens per block) owning `blocks` (one pool
    /// ref each, the ref a finalized session hands to the tree).
    fn insert_cached(tree: &laiath_cache::radix::RadixTree, tokens: &[u32], blocks: Vec<laiath_cache::memory::BlockId>) {
        use laiath_cache::radix::{PrefixEntry, PrefixMeta};
        tree.insert(
            tokens,
            PrefixEntry {
                token_len: tokens.len(),
                meta: PrefixMeta { kv_bytes: blocks.len() * 4096, ..Default::default() },
                block_refs: vec![blocks],
                gdn_slot_ids: Vec::new(),
                page_size: 2,
                mtp_filled: false,
                gdn_disk_ids: Vec::new(),
                gdn_host_ids: Vec::new(),
                kv_disk_id: None,
                kv_host_id: None,
                swa_window_ids: Vec::new(),
                mtp_block_refs: Vec::new(),
            },
        );
    }

    /// Scheduler with request 1 admitted (active) on an empty pool.
    fn busy_sched(coord: &KVCacheCoordinator) -> Scheduler {
        let mut sched = Scheduler::new(CapacityPolicy::Conservative { reserved_ratio: 0.2 }, 4);
        sched.submit(make_request(1, 16));
        let out = sched.schedule_step(coord);
        assert!(out.actions.iter().any(|a| matches!(a, ScheduledAction::Prefill { req_id: 1, .. })));
        sched
    }

    fn admits_req2(sched: &mut Scheduler, coord: &KVCacheCoordinator, prompt: Vec<u32>) -> bool {
        let mut r = make_request(2, prompt.len());
        r.prompt_tokens = prompt;
        sched.submit(r);
        let out = sched.schedule_step(coord);
        out.actions.iter().any(|a| matches!(a, ScheduledAction::Prefill { req_id: 2, .. }))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn busy_admission_counts_evictable_radix_blocks() {
        let (mut coord, tree) = radix_coord(10);
        let mut sched = busy_sched(&coord);
        let a = coord.pool_mut().alloc_n(5).unwrap();
        insert_cached(&tree, &(500..510).collect::<Vec<u32>>(), a);
        let b = coord.pool_mut().alloc_n(5).unwrap();
        insert_cached(&tree, &(600..610).collect::<Vec<u32>>(), b);
        assert_eq!(coord.pool().free_count(), 0, "precondition: pool full of cache");

        let prompt: Vec<u32> = (700..716).collect();
        assert_eq!(coord.fa_evictable_blocks(&prompt), 10);
        assert!(
            admits_req2(&mut sched, &coord, prompt),
            "cache-only pool must not hold a new request while another is active"
        );
        // No over-count: the reactive path really returns every counted block.
        let t = std::sync::Arc::clone(&tree);
        assert_eq!(coord.alloc_n_with_evict(10, Some(&t)).map(|v| v.len()).ok(), Some(10));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn busy_admission_skips_blocks_held_by_active_requests() {
        let (mut coord, tree) = radix_coord(10);
        let mut sched = busy_sched(&coord);
        // Entry A locked by an in-flight match.
        let ta: Vec<u32> = (500..510).collect();
        let a = coord.pool_mut().alloc_n(5).unwrap();
        insert_cached(&tree, &ta, a);
        let _lock = tree.match_prefix_and_lock(&ta);
        // Entry B whose blocks an active session also references.
        let b = coord.pool_mut().alloc_n(5).unwrap();
        for &id in &b {
            coord.pool().inc_ref(id).unwrap();
        }
        insert_cached(&tree, &(600..610).collect::<Vec<u32>>(), b);

        let prompt: Vec<u32> = (700..716).collect();
        assert_eq!(coord.fa_evictable_blocks(&prompt), 0);
        assert!(!admits_req2(&mut sched, &coord, prompt));
        assert_eq!(sched.metrics().rejected_capacity.load(Ordering::Relaxed), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn busy_admission_excludes_own_prefix_and_shared_ancestor_blocks() {
        let (mut coord, tree) = radix_coord(10);
        let mut sched = busy_sched(&coord);
        // Locked ancestor P (4 blocks) and its evictable child P+Q, whose
        // entry refs P's 4 blocks plus 4 of its own: only the 4 own count.
        let p: Vec<u32> = (500..508).collect();
        let pq: Vec<u32> = (500..516).collect();
        let shared = coord.pool_mut().alloc_n(4).unwrap();
        insert_cached(&tree, &p, shared.clone());
        let mut child = shared.clone();
        for &id in &shared {
            coord.pool().inc_ref(id).unwrap();
        }
        child.extend(coord.pool_mut().alloc_n(4).unwrap());
        insert_cached(&tree, &pq, child);
        let _lock = tree.match_prefix_and_lock(&p);
        let _live = coord.pool_mut().alloc_n(2).unwrap();
        assert_eq!(coord.pool().free_count(), 0);

        assert_eq!(coord.fa_evictable_blocks(&[900, 901]), 4);
        // The queued request's own prefix (P+Q) is excluded: nothing left.
        assert_eq!(coord.fa_evictable_blocks(&pq), 0);
        assert!(!admits_req2(&mut sched, &coord, pq.clone()));
        sched.remove(2);
        // Another prompt: the 4 reclaimable blocks (40% > 20%) admit it.
        assert!(admits_req2(&mut sched, &coord, vec![900, 901]));
        let t = std::sync::Arc::clone(&tree);
        assert_eq!(coord.alloc_n_with_evict(4, Some(&t)).map(|v| v.len()).ok(), Some(4));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn busy_admission_without_radix_tree_still_fails_fast() {
        let mut coord = KVCacheCoordinator::new(
            BlockPool::with_blocks(10, 4096, 16),
            vec![LayerType::FullAttention],
        );
        let mut sched = busy_sched(&coord);
        let _held = coord.pool_mut().alloc_n(10).unwrap();
        assert!(!admits_req2(&mut sched, &coord, vec![1; 16]));
    }

    // ── Parity: fa_evictable_blocks vs a real eviction drain ──
    //
    // `drain_freed` runs `alloc_n_with_evict` for more blocks than the pool
    // has, so the reactive loop evicts until `evict_one_lru_inline` returns
    // None; the final alloc fails and every freed block stays on the free
    // list. The count must never exceed what the drain frees.

    fn drain_freed(coord: &mut KVCacheCoordinator, tree: &std::sync::Arc<laiath_cache::radix::RadixTree>) -> usize {
        let before = coord.pool().free_count();
        let n = coord.pool().total_blocks() + 1;
        assert!(coord.alloc_n_with_evict(n, Some(tree)).is_err());
        coord.pool().free_count() - before
    }

    fn insert_entry(tree: &laiath_cache::radix::RadixTree, tokens: &[u32], blocks: Vec<laiath_cache::memory::BlockId>, mtp_filled: bool) {
        use laiath_cache::radix::{PrefixEntry, PrefixMeta};
        tree.insert(
            tokens,
            PrefixEntry {
                token_len: tokens.len(),
                meta: PrefixMeta { kv_bytes: blocks.len() * 4096, ..Default::default() },
                block_refs: vec![blocks],
                gdn_slot_ids: Vec::new(),
                page_size: 2,
                mtp_filled,
                gdn_disk_ids: Vec::new(),
                gdn_host_ids: Vec::new(),
                kv_disk_id: None,
                kv_host_id: None,
                swa_window_ids: Vec::new(),
                mtp_block_refs: Vec::new(),
            },
        );
    }

    /// Entry P (4 blocks) with child entry P+Q that refs P's 4 blocks plus
    /// 4 of its own: P is an internal node holding KV.
    fn internal_kv_tree(coord: &mut KVCacheCoordinator, tree: &laiath_cache::radix::RadixTree) {
        let p: Vec<u32> = (500..508).collect();
        let pq: Vec<u32> = (500..516).collect();
        let shared = coord.pool_mut().alloc_n(4).unwrap();
        insert_entry(tree, &p, shared.clone(), false);
        for &id in &shared {
            coord.pool().inc_ref(id).unwrap();
        }
        let mut child = shared;
        child.extend(coord.pool_mut().alloc_n(4).unwrap());
        insert_entry(tree, &pq, child, false);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evictable_count_equals_drain_for_leaves_tombstone_mtp_and_internal_kv() {
        let (mut coord, tree) = radix_coord(20);
        // Plain leaf (3 blocks).
        insert_entry(&tree, &(100..106).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(3).unwrap(), false);
        // Tombstone with children: siblings 200..206 and 200..203+300..303
        // split at 200..203 into an entry-less node.
        insert_entry(&tree, &(200..206).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(2).unwrap(), false);
        let mut sib: Vec<u32> = (200..203).collect();
        sib.extend(300..303);
        insert_entry(&tree, &sib, coord.pool_mut().alloc_n(2).unwrap(), false);
        // mtp_filled leaf: 2 pool refs per id, eviction frees each twice.
        let m = coord.pool_mut().alloc_n(2).unwrap();
        for &id in &m {
            coord.pool().inc_ref(id).unwrap();
        }
        insert_entry(&tree, &(400..404).collect::<Vec<u32>>(), m, true);
        // Internal node holding KV, no offload hook: reclaimed by cascade.
        internal_kv_tree(&mut coord, &tree);
        assert_eq!(coord.pool().free_count(), 3);

        let count = coord.fa_evictable_blocks(&[]);
        assert_eq!(count, 3 + 2 + 2 + 2 + 8);
        let t = std::sync::Arc::clone(&tree);
        assert_eq!(drain_freed(&mut coord, &t), count, "count must equal the drain, exact");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evictable_count_equals_drain_when_offload_demote_declines_on_internal_kv() {
        let (mut coord, tree) = radix_coord(10);
        // Offload on, but the spill hook declines (a failed gather).
        tree.set_kv_spill_hook(Some(Box::new(|_b, _p, _m, _s| None)));
        internal_kv_tree(&mut coord, &tree);
        insert_entry(&tree, &(100..104).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(2).unwrap(), false);

        // A declined internal demote does not end the drain
        // (`evict_one_lru_inline_freeing` falls back to the LRU leaf and last
        // drops the node's own entry), so the internal node's blocks count:
        // an admission count of 0 here serialised busy admission once the
        // pool filled with mid-prefill chained entries on a host-tier server.
        let count = coord.fa_evictable_blocks(&[]);
        assert_eq!(count, 10);
        let t = std::sync::Arc::clone(&tree);
        let freed = drain_freed(&mut coord, &t);
        assert_eq!(freed, count, "drain freed {freed}: count must equal the drain, exact");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evictable_count_equals_drain_when_offload_demote_accepts_internal_kv() {
        use laiath_cache::radix::{DiskId, RadixTree, SpillPolicy};
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        // Spill hook accepts every demote: the child leaf survives as an
        // OnDisk router, the internal node is demoted next; both free their
        // GPU blocks, so the count equals the drain.
        let mut t0 = RadixTree::new();
        t0.set_spill_policy_for_test(SpillPolicy::WriteThrough);
        let (mut coord, tree) = radix_coord_on(t0, 10);
        let calls = Arc::new(AtomicUsize::new(0));
        let c2 = Arc::clone(&calls);
        tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
            Some(DiskId(c2.fetch_add(1, Ordering::Relaxed) as u64 + 1))
        })));
        internal_kv_tree(&mut coord, &tree);
        insert_entry(&tree, &(100..104).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(2).unwrap(), false);

        let count = coord.fa_evictable_blocks(&[]);
        assert_eq!(count, 10);
        let freed = drain_freed(&mut coord, &tree);
        assert_eq!(freed, count, "drain freed {freed}: count must equal the drain, exact");
        assert!(calls.load(Ordering::Relaxed) >= 3, "every entry offered to the hook");
    }

    /// `insert_entry` with one GDN snapshot slot at position `pos`.
    fn insert_gdn_entry(tree: &laiath_cache::radix::RadixTree, tokens: &[u32], blocks: Vec<laiath_cache::memory::BlockId>, pos: usize, slot: u32) {
        use laiath_cache::radix::{PrefixEntry, PrefixMeta};
        tree.insert(
            tokens,
            PrefixEntry {
                token_len: tokens.len(),
                meta: PrefixMeta { kv_bytes: blocks.len() * 4096, ..Default::default() },
                block_refs: vec![blocks],
                gdn_slot_ids: vec![(pos, laiath_cache::GdnSlotId(slot))],
                page_size: 2,
                mtp_filled: false,
                gdn_disk_ids: Vec::new(),
                gdn_host_ids: Vec::new(),
                kv_disk_id: None,
                kv_host_id: None,
                swa_window_ids: Vec::new(),
                mtp_block_refs: Vec::new(),
            },
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evictable_count_with_exclude_prefix_is_drain_minus_excluded() {
        // The drain ignores exclude_prefix, so freed = count + the blocks
        // only the excluded match path holds (exact).
        let (mut coord, tree) = radix_coord(20);
        internal_kv_tree(&mut coord, &tree); // P 500..508 (4), P+Q 500..516 (+4)
        insert_entry(&tree, &(100..106).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(3).unwrap(), false);
        insert_entry(&tree, &(200..206).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(2).unwrap(), false);
        let mut sib: Vec<u32> = (200..203).collect();
        sib.extend(300..303);
        insert_entry(&tree, &sib, coord.pool_mut().alloc_n(2).unwrap(), false);

        let pq: Vec<u32> = (500..516).collect();
        let mid_p: Vec<u32> = (500..504).collect();
        let on_tombstone = vec![200, 201, 202, 999];
        // Full match of P+Q: P and P+Q excluded (8 blocks).
        let c_pq = coord.fa_evictable_blocks(&pq);
        assert_eq!(c_pq, 3 + 2 + 2);
        // Mid-edge match of P: P excluded; P+Q's own 4 count, the 4 shared
        // with P carry a ref of P's, so they do not.
        let c_mid = coord.fa_evictable_blocks(&mid_p);
        assert_eq!(c_mid, 3 + 2 + 2 + 4);
        // Match ending inside the tombstone's children: only the
        // block-less tombstone is excluded, nothing is lost.
        let c_tomb = coord.fa_evictable_blocks(&on_tombstone);
        assert_eq!(c_tomb, 3 + 2 + 2 + 8);

        let t = std::sync::Arc::clone(&tree);
        let freed = drain_freed(&mut coord, &t);
        assert_eq!(freed, 15);
        for (c, excluded) in [(c_pq, 8), (c_mid, 4), (c_tomb, 0)] {
            assert!(freed >= c);
            assert_eq!(freed, c + excluded, "count {c} + excluded {excluded} must equal the drain");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evictable_count_skips_gdn_pinned_entries_and_their_ancestors() {
        let (mut coord, tree) = radix_coord(16);
        tree.set_gdn_pin_cap(4);
        // X: pinned at P=4 < N=8. The drain removes it but the carve keeps
        // the 2 blocks of tokens[..4] in a retained entry: 2 of 4 freed.
        let x: Vec<u32> = (100..108).collect();
        insert_gdn_entry(&tree, &x, coord.pool_mut().alloc_n(4).unwrap(), 4, 1);
        // Y: pinned at P == N: never picked, nothing freed.
        let y: Vec<u32> = (200..206).collect();
        insert_gdn_entry(&tree, &y, coord.pool_mut().alloc_n(3).unwrap(), 6, 2);
        // A (400..404, 2 blocks) with child A+B pinned at P == N: A never
        // becomes a leaf, so neither is freed.
        let a: Vec<u32> = (400..404).collect();
        let ab: Vec<u32> = (400..408).collect();
        let shared = coord.pool_mut().alloc_n(2).unwrap();
        insert_entry(&tree, &a, shared.clone(), false);
        for &id in &shared {
            coord.pool().inc_ref(id).unwrap();
        }
        let mut child = shared;
        child.extend(coord.pool_mut().alloc_n(2).unwrap());
        insert_gdn_entry(&tree, &ab, child, 8, 3);
        // Z: plain leaf, 2 blocks.
        insert_entry(&tree, &(300..304).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(2).unwrap(), false);
        for p in [&x[..4], &y[..], &ab[..]] {
            assert_eq!(tree.pin_gdn_position(p, 2), laiath_cache::radix::GdnPinOutcome::Pinned);
        }

        let count = coord.fa_evictable_blocks(&[]);
        assert_eq!(count, 2, "only the unpinned leaf Z counts");
        let t = std::sync::Arc::clone(&tree);
        let freed = drain_freed(&mut coord, &t);
        assert!(freed >= count);
        // Exact for this tree: Z (2) + the unretained half of X (2).
        assert_eq!(freed, count + 2);
        // Left: X's retained tokens[..4], Y, A, A+B (per-entry unique ids:
        // 2 + 3 + 2 + 4, A's 2 also listed under A+B).
        let (entries, _, _, fa_blocks) = tree.eviction_debug_stats();
        assert_eq!((entries, fa_blocks), (4, 2 + 3 + 2 + 4));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evictable_count_equals_drain_with_leaf_demote_hook_and_no_internal_kv() {
        use laiath_cache::radix::{DiskId, RadixTree, SpillPolicy};
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        // Spill hook installed, no internal node holds KV: the count is not
        // zeroed and must equal the drain, whether the leaf demote succeeds
        // (node survives as an OnDisk router) or declines (leaf deleted).
        for accept in [true, false] {
            let mut t0 = RadixTree::new();
            t0.set_spill_policy_for_test(SpillPolicy::WriteThrough);
            let (mut coord, tree) = radix_coord_on(t0, 20);
            let calls = Arc::new(AtomicUsize::new(0));
            let c2 = Arc::clone(&calls);
            tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
                let n = c2.fetch_add(1, Ordering::Relaxed) as u64;
                accept.then_some(DiskId(n + 1))
            })));
            insert_entry(&tree, &(100..106).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(3).unwrap(), false);
            insert_entry(&tree, &(200..206).collect::<Vec<u32>>(), coord.pool_mut().alloc_n(2).unwrap(), false);
            let mut sib: Vec<u32> = (200..203).collect();
            sib.extend(300..303);
            insert_entry(&tree, &sib, coord.pool_mut().alloc_n(2).unwrap(), false);
            let m = coord.pool_mut().alloc_n(2).unwrap();
            for &id in &m {
                coord.pool().inc_ref(id).unwrap();
            }
            insert_entry(&tree, &(400..404).collect::<Vec<u32>>(), m, true);

            let count = coord.fa_evictable_blocks(&[]);
            assert_eq!(count, 3 + 2 + 2 + 2, "accept={accept}");
            let freed = drain_freed(&mut coord, &tree);
            assert_eq!(freed, count, "accept={accept}: count must equal the drain, exact");
            assert_eq!(calls.load(Ordering::Relaxed), 4, "accept={accept}: every leaf offered to the hook");
            let (entries, _, _, fa_blocks) = tree.eviction_debug_stats();
            assert_eq!(fa_blocks, 0, "accept={accept}");
            assert_eq!(entries, if accept { 4 } else { 0 }, "accept={accept}: routers kept only on demote");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn snapshot_boundary_clamps_chunk() {
        // Chunk length the scheduler plans for request 1 at `done`.
        fn chunk_len(sched: &mut Scheduler, done: usize) -> usize {
            sched.requests.get_mut(&1).unwrap().prefilled_tokens = done;
            sched.next_prefill_chunk(1).unwrap().len()
        }
        let p = 1536usize;
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_prefill_chunk_size(512);
        sched.submit(make_request(1, 3000));

        // Boundary mid-chunk: the chunk ends exactly at P.
        sched.set_snapshot_boundary(1, 1000);
        assert_eq!(sched.snapshot_boundary_of(1), Some(1000));
        assert_eq!(chunk_len(&mut sched, 512), 1000 - 512);
        // Short-tail guard: P=550, done=0 -> rem 38 <= 64 -> chunk shortened so
        // the remainder is 65 rows.
        sched.set_snapshot_boundary(1, 550);
        assert_eq!(chunk_len(&mut sched, 0), 550 - 65);
        assert_eq!(chunk_len(&mut sched, 550 - 65), 65);

        // Near-P rows with the boundary at P.
        sched.set_snapshot_boundary(1, p);
        for d in [p - 1, p - 15, p - 63, p - 64] {
            let with = chunk_len(&mut sched, d);
            sched.snapshot_boundary.remove(&1);
            let without = chunk_len(&mut sched, d);
            sched.set_snapshot_boundary(1, p);
            assert_eq!(with, without, "boundary dropped at done={d}");
        }
        for d in [p - 65, p - 129] {
            assert_eq!(d + chunk_len(&mut sched, d), p, "chunk ends at P for done={d}");
        }
        // Never a 1..=64-row chunk ending at P.
        for d in 0..p {
            let n = chunk_len(&mut sched, d);
            assert!(!(d + n == p && n <= 64), "short chunk ending at P, done={d}");
        }

        // Removal clears the entry.
        sched.remove(1);
        assert_eq!(sched.snapshot_boundary_of(1), None);
    }

    /// Vision block ends: a mixed video / image / video prompt (V13 geometry, default
    /// chunk 4096) ends a chunk at every block end, and a chunk walk started at an
    /// earlier block end (a radix replay) reaches the same later ends as the cold walk.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vision_boundaries_cut_every_block_end() {
        fn ends(start: usize, total: usize, ps: &[usize]) -> Vec<usize> {
            let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
            sched.set_prefill_chunk_size(4096);
            sched.submit(make_request(1, total));
            sched.set_vision_boundaries(1, ps.iter().rev().copied().collect());
            let mut out = Vec::new();
            let mut done = start;
            while done < total {
                sched.requests.get_mut(&1).unwrap().prefilled_tokens = done;
                done += sched.next_prefill_chunk(1).unwrap().len();
                out.push(done);
            }
            out
        }
        let ps = [428usize, 888, 1346];
        assert_eq!(ends(0, 1376, &ps), vec![428, 888, 1346, 1376]);
        assert_eq!(ends(428, 1376, &ps), vec![888, 1346, 1376]);
        assert_eq!(ends(888, 1376, &ps), vec![1346, 1376]);
        // A block end within 64 rows of `done` is dropped; the next one still cuts.
        assert_eq!(ends(0, 1376, &[40, 428]), vec![428, 1376]);
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.submit(make_request(1, 1376));
        sched.set_vision_boundaries(1, ps.to_vec());
        assert_eq!(sched.vision_boundary_after(1, 428), Some(888));
        assert_eq!(sched.vision_boundary_after(1, 1346), None);
        sched.remove(1);
        assert_eq!(sched.vision_boundary_after(1, 0), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn boundary_on_grid_is_noop() {
        fn chunks(boundary: Option<usize>) -> Vec<usize> {
            let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
            sched.set_prefill_chunk_size(512);
            sched.submit(make_request(1, 3000));
            if let Some(b) = boundary {
                sched.set_snapshot_boundary(1, b);
            }
            let mut out = Vec::new();
            let mut done = 0;
            while done < 3000 {
                sched.requests.get_mut(&1).unwrap().prefilled_tokens = done;
                let n = sched.next_prefill_chunk(1).unwrap().len();
                out.push(n);
                done += n;
            }
            out
        }
        let base = chunks(None);
        assert_eq!(chunks(Some(1024)), base);
        assert_eq!(chunks(Some(2048)), base);
    }

    /// RV-11 / V05: an SWA-only (Gemma4 map_only) boundary at an off-grid P ends one
    /// chunk at P, then the next chunk ends on the 2048 grid again, so every grid
    /// point past P is a chunk end (grid SWA snapshot keys stay capturable). The
    /// plain boundary (Qwen GDN pin) keeps its shifted phase.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn swa_only_boundary_realigns_to_grid() {
        fn ends(total: usize, p: usize, regrid: bool) -> Vec<usize> {
            let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
            sched.set_prefill_chunk_size(2048);
            sched.submit(make_request(1, total));
            if regrid {
                sched.set_snapshot_boundary_regrid(1, p);
            } else {
                sched.set_snapshot_boundary(1, p);
            }
            let mut out = Vec::new();
            let mut done = 0;
            while done < total {
                sched.requests.get_mut(&1).unwrap().prefilled_tokens = done;
                let n = sched.next_prefill_chunk(1).unwrap().len();
                assert!(n > 64 || done + n == total, "short chunk at done={done} n={n}");
                done += n;
                out.push(done);
            }
            out
        }
        // The check-findings repro geometry (24654 tokens, P=9856) and the V05 run (14539, P=9728).
        for (total, p) in [(24654usize, 9856usize), (14539, 9728)] {
            let r = ends(total, p, true);
            assert!(r.contains(&p), "chunk ends at P: {r:?}");
            let grid_past_p: Vec<usize> = (1..=total / 2048).map(|k| k * 2048).filter(|&g| g > p).collect();
            assert!(!grid_past_p.is_empty());
            for g in &grid_past_p {
                assert!(r.contains(g), "grid end {g} missing past P={p}: {r:?}");
            }
            // Qwen GDN pin path unchanged: the plain boundary keeps the shifted phase.
            let plain = ends(total, p, false);
            assert!(plain.iter().all(|&e| e <= p || e == total || e % 2048 != 0), "{plain:?}");
        }
        assert_eq!(ends(14539, 9728, true), vec![2048, 4096, 6144, 8192, 9728, 10240, 12288, 14336, 14539]);
        // P within 64 rows below a grid point: no 1..=64-row chunk; the grid resumes one point later.
        let r = ends(10000, 6100, true);
        assert!(r.contains(&6100) && r.contains(&8192), "{r:?}");
        // Removal clears the regrid flag with the boundary.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.submit(make_request(1, 100));
        sched.set_snapshot_boundary_regrid(1, 50);
        sched.remove(1);
        assert!(!sched.snapshot_boundary_regrid.contains(&1));
    }

    /// OfficeQA UID0063: a radix replay from the off-grid reuse point 960
    /// (chunk 2048) ends its windows on the 2048 grid (first window 960->2048),
    /// so every grid point below the prompt end is a window end (an SWA grid
    /// snapshot key) instead of 960+2048n. No window exceeds the chunk, and
    /// no 1..=64-row window is made toward a grid point.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn replay_from_off_grid_start_ends_on_grid() {
        fn ends(start: usize, total: usize, c: usize) -> Vec<usize> {
            let mut out = Vec::new();
            let mut s = start;
            while s < total {
                let e = grid_replay_window_end(s, total, c);
                assert!(e > s && e - s <= c, "window [{s},{e}) chunk {c}");
                s = e;
                out.push(s);
            }
            out
        }
        // The user's geometry: start 960, prompt 27082, chunk 2048.
        let r = ends(960, 27082, 2048);
        let mut want: Vec<usize> = (1..=13).map(|k| k * 2048).collect();
        want.push(27082);
        assert_eq!(r, want);
        assert_eq!(r[0], 2048);
        // Pre-fix windows (`suffix.chunks(2048)`) ended at 960+2048n: none on the grid.
        assert!((0..13).map(|n| 960 + 2048 * (n + 1)).all(|e| e % 2048 != 0));
        // A start on the grid keeps the plain chunking.
        assert_eq!(ends(4096, 9000, 2048), vec![6144, 8192, 9000]);
        // Short-tail guard: the next grid point is within 64 rows (2040 -> 2048),
        // so 2048 is skipped and the grid resumes at 4096 without a <=64-row window.
        let r = ends(2040, 9000, 2048);
        assert!(r.windows(2).all(|w| w[1] - w[0] > 64 || w[1] == 9000), "{r:?}");
        assert_eq!(r, vec![4031, 4096, 6144, 8192, 9000]);
        // A replay shorter than one chunk still cuts at the grid point inside it.
        assert_eq!(ends(26000, 27082, 2048), vec![26624, 27082]);
        // A replay that ends before the next grid point is one window (tail).
        assert_eq!(ends(27072, 27082, 2048), vec![27082]);
        // Tiny chunk sizes: the window never exceeds the chunk (plain chunking kept).
        assert_eq!(ends(5, 50, 16), vec![21, 37, 50]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_splits_table() {
        assert_eq!(prefill_splits(1, 4096, 64), Vec::<usize>::new());
        assert_eq!(prefill_splits(66, 4096, 64), vec![64]);
        assert_eq!(prefill_splits(4096, 4096, 64), vec![4032]);
        assert_eq!(prefill_splits(4098, 4096, 64), vec![4096]);
        assert_eq!(prefill_splits(5200, 4096, 64), vec![4096, 5184]);
        assert_eq!(prefill_splits(8193, 4096, 64), vec![4096, 8128]);
        assert_eq!(
            prefill_splits(17407, 4096, 64),
            vec![4096, 8192, 12288, 16384, 17344]
        );
        for p in [66usize, 4097, 5200, 8193, 17407] {
            assert_eq!(prefill_splits(p, 0, 64), prefill_splits(p, 2, 64));
            assert_eq!(prefill_splits(p, 1, 64), prefill_splits(p, 2, 64));
        }
        println!("prefill_splits table ok");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_splits_scheduler_parity() {
        let coord = make_coordinator();
        for p in [66usize, 4097, 5200, 17407] {
            for page in [Some(64usize), None] {
                let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
                sched.set_prefill_chunk_size(4096);
                sched.set_prompt_end_split(page);
                assert_eq!(sched.prompt_end_split(), page);
                sched.submit(make_request(1, p));
                let mut ends = Vec::new();
                let mut done = 0usize;
                while done < p {
                    let out = sched.schedule_step(&coord);
                    let n = match &out.actions[0] {
                        ScheduledAction::Prefill { token_ids, .. } => token_ids.len(),
                        _ => panic!("expected Prefill"),
                    };
                    sched.on_prefill_complete(1, n);
                    done += n;
                    ends.push(done);
                }
                let want: Vec<usize> = match page {
                    Some(pg) => {
                        let mut v = prefill_splits(p, 4096, pg);
                        v.push(p);
                        v
                    }
                    None => (1..=p.div_ceil(4096)).map(|k| (k * 4096).min(p)).collect(),
                };
                assert_eq!(ends, want, "p={p} page={page:?}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_splits_replay_window_ends() {
        assert_eq!(replay_window_ends(4096, 5900, 4096, Some(64)), vec![5888, 5900]);
        assert_eq!(replay_window_ends(5184, 5900, 4096, Some(64)), vec![5888, 5900]);
        for p in [66usize, 5200, 17407] {
            let mut want = prefill_splits(p, 4096, 64);
            want.push(p);
            assert_eq!(replay_window_ends(0, p, 4096, Some(64)), want);
        }
        for (s, n) in [(1000usize, 9500usize), (0, 8192)] {
            let want: Vec<usize> = (s..n).step_by(4096).map(|b| (b + 4096).min(n)).collect();
            assert_eq!(replay_window_ends(s, n, 4096, None), want);
        }
        // a cut one row past the previous end is merged away
        assert_eq!(replay_window_ends(63, 66, 4096, Some(64)), vec![66]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_chunked_prefill() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_prefill_chunk_size(20); // small chunks for testing

        // Submit request with 50 tokens → 3 chunks: 20 + 20 + 10
        sched.submit(make_request(1, 50));

        // Step 1: first chunk (20 tokens)
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        if let ScheduledAction::Prefill { token_ids, .. } = &output.actions[0] {
            assert_eq!(token_ids.len(), 20);
        } else { panic!("expected Prefill"); }
        sched.on_prefill_complete(1, 20);

        // Still prefilling
        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Prefilling);

        // Step 2: second chunk (20 tokens)
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        if let ScheduledAction::Prefill { token_ids, .. } = &output.actions[0] {
            assert_eq!(token_ids.len(), 20);
        } else { panic!("expected Prefill"); }
        sched.on_prefill_complete(1, 20);

        // Step 3: last chunk (10 tokens)
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        if let ScheduledAction::Prefill { token_ids, .. } = &output.actions[0] {
            assert_eq!(token_ids.len(), 10);
        } else { panic!("expected Prefill"); }
        sched.on_prefill_complete(1, 10);

        // Now should be decoding
        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Decoding);

        // Step 4: decode
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        assert!(matches!(output.actions[0], ScheduledAction::Decode { req_id: 1, .. }));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_deferred_prefill_age_fair_emission() {
        // Age-fairness invariant: when many requests are simultaneously
        // Prefilling, Step 2 must re-emit their Prefill actions in strictly
        // ReqId-ascending order (oldest-first), independent of submit order or
        // HashMap iteration order. Without the sort, emission follows HashMap
        // zero-bias order and this assertion fails.
        // Under per-tick budget contention the `if budget == 0 { break }`
        // truncation therefore takes the lowest-ReqId prefix of the Prefilling
        // set as a direct consequence of the sorted emission asserted here, so
        // the oldest waiting turns win the scarce prefill slots.
        let coord = make_coordinator();
        // Per-tick budget (16) >= request count (8) so all 8 emit in one tick.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 16);
        sched.set_prefill_chunk_size(20);

        // Submit in a SCRAMBLED id order; prompt_len=60 → 3 chunks of 20, so
        // each request stays Prefilling after one completed chunk.
        let scrambled = [5u64, 2, 8, 1, 6, 3, 7, 4];
        for &id in &scrambled {
            sched.submit(make_request(id, 60));
        }

        // First step admits all queued requests (chunk 1 of each).
        sched.schedule_step(&coord);
        // Complete chunk 1 for each so they remain Prefilling (60 - 20 = 40 left).
        for &id in &scrambled {
            sched.on_prefill_complete(id, 20);
        }
        for &id in &scrambled {
            assert_eq!(
                sched.get_request(id).unwrap().state,
                RequestState::Prefilling,
                "req {id} must still be Prefilling after one chunk",
            );
        }

        // Second step: all 8 flow through the prefilling_ids path. Collect the
        // req_id of each emitted Prefill action in emission order.
        let output = sched.schedule_step(&coord);
        let emitted: Vec<ReqId> = output.actions.iter()
            .filter_map(|a| match a {
                ScheduledAction::Prefill { req_id, .. } => Some(*req_id),
                _ => None,
            })
            .collect();

        assert_eq!(
            emitted,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            "deferred-prefill emission must be ReqId-ascending (age-fairness \
             invariant); got {emitted:?}",
        );
        assert!(
            emitted.is_sorted(),
            "emission must be monotonically non-decreasing in ReqId (FCFS age key); \
             got {emitted:?}",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_chunked_prefill_interleave_with_decode() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_prefill_chunk_size(20);

        // Request 1: already decoding
        sched.submit(make_request(1, 10));
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 10);

        // Request 2: long prompt (60 tokens = 3 chunks)
        sched.submit(make_request(2, 60));

        // Schedule: should get decode for req 1 + first prefill chunk for req 2
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 2);
        assert!(matches!(output.actions[0], ScheduledAction::Decode { req_id: 1, .. }));
        assert!(matches!(output.actions[1], ScheduledAction::Prefill { req_id: 2, .. }));

        // Complete prefill chunk
        sched.on_prefill_complete(2, 20);
        sched.on_decode_complete(1, 42);

        // Next step: decode for req 1, next chunk for req 2
        let output = sched.schedule_step(&coord);
        assert!(output.actions.len() >= 2);
        // Decode still has priority
        assert!(matches!(output.actions[0], ScheduledAction::Decode { req_id: 1, .. }));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_empty_queue_no_actions() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        let output = sched.schedule_step(&coord);
        assert!(output.actions.is_empty());
        assert_eq!(sched.active_count(), 0);
        assert_eq!(sched.queue_len(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_remove_during_prefill() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        sched.submit(make_request(1, 20));
        // First schedule_step admits the request and transitions it to Prefilling
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Prefilling);

        let removed = sched.remove(1);
        assert!(removed.is_some());

        // Next step should produce no actions — request is gone
        let output = sched.schedule_step(&coord);
        assert!(output.actions.is_empty());
        assert_eq!(sched.active_count(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_remove_during_decode() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        sched.submit(make_request(1, 10));
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 10); // now Decoding

        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Decoding);

        // Trigger a decode action
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        assert!(matches!(output.actions[0], ScheduledAction::Decode { req_id: 1, .. }));

        let done = sched.on_decode_complete(1, 42); // not EOS
        assert!(!done);

        let removed = sched.remove(1);
        assert!(removed.is_some());

        // No more actions after removal
        let output = sched.schedule_step(&coord);
        assert!(output.actions.is_empty());
        assert_eq!(sched.active_count(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_remove_returns_request_data() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        sched.submit(make_request(99, 15));
        assert_eq!(sched.queue_len(), 1);

        // Remove before any schedule_step
        let removed = sched.remove(99);
        assert!(removed.is_some());
        assert_eq!(removed.unwrap().req_id, 99);

        assert_eq!(sched.active_count(), 0);
        assert_eq!(sched.queue_len(), 0);

        // Second remove returns None
        let removed_again = sched.remove(99);
        assert!(removed_again.is_none());

        // schedule_step on empty scheduler produces no actions
        let output = sched.schedule_step(&coord);
        assert!(output.actions.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_prefill_chunk_full_size_without_timing_data() {
        // No timing reported yet → `next_prefill_chunk` must fail open and
        // return the full configured `prefill_chunk_size`.
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_prefill_chunk_size(512);
        sched.set_max_decode_latency_ms(100);

        // 2000-token prompt → first chunk should be the full 512.
        sched.submit(make_request(1, 2000));

        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        if let ScheduledAction::Prefill { token_ids, .. } = &output.actions[0] {
            assert_eq!(token_ids.len(), 512, "no timing → full chunk size");
        } else {
            panic!("expected Prefill");
        }

        // Clamp counter must remain zero.
        let (_, _, _, _) = sched.metrics().snapshot();
        assert_eq!(
            sched
                .metrics()
                .prefill_chunks_clamped_by_budget
                .load(Ordering::Relaxed),
            0,
            "clamp counter should not increment without timing data"
        );
    }

    #[test]
    fn test_prefill_chunk_clamped_by_latency_budget() {
        // Configure 100ms budget, 512-tok chunks. Report 500ms for 512 tokens
        // → implied ~0.977 ms/tok → next chunk target ≈ 100/0.977 ≈ 102 tok.
        // Assert the clamped size lands in [80, 110] to allow for EWMA drift.
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_prefill_chunk_size(512);
        sched.set_max_decode_latency_ms(100);

        // Long prompt so the second chunk is bounded by clamp, not prompt len.
        sched.submit(make_request(1, 2000));

        // First chunk: full 512 (no timing yet).
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        if let ScheduledAction::Prefill { token_ids, .. } = &output.actions[0] {
            assert_eq!(token_ids.len(), 512);
        } else {
            panic!("expected Prefill");
        }
        sched.on_prefill_complete(1, 512);
        // First timing sample is discarded (kernel warmup skip).
        sched.on_prefill_chunk_timing(1, 500);
        // Second report primes the EWMA: 500ms / 512 tok ≈ 0.977 ms/tok.
        sched.on_prefill_chunk_timing(1, 500);

        // Next chunk must be clamped.
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        let clamped_size = if let ScheduledAction::Prefill { token_ids, .. } = &output.actions[0] {
            token_ids.len()
        } else {
            panic!("expected Prefill");
        };
        assert!(
            (128..=130).contains(&clamped_size),
            "clamped chunk size {clamped_size} not in [128, 130]"
        );
        assert!(
            clamped_size < 512,
            "clamped chunk size {clamped_size} must be strictly less than configured 512"
        );

        // Counter must have incremented at least once.
        assert!(
            sched
                .metrics()
                .prefill_chunks_clamped_by_budget
                .load(Ordering::Relaxed)
                >= 1,
            "prefill_chunks_clamped_by_budget counter should increment under budget pressure"
        );
    }

    #[test]
    fn test_prefill_chunk_floor_respected_under_extreme_timing() {
        // 1000ms for 10 tokens → 100 ms/tok → raw projection 100/100 = 1 tok,
        // which must be floored to MIN_PREFILL_CHUNK_TOKENS (8). Verify we
        // never issue a chunk smaller than the floor.
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_prefill_chunk_size(512);
        sched.set_max_decode_latency_ms(100);

        // Submit small request so the first chunk lands exactly at 10 tokens.
        sched.submit(make_request(1, 10));
        let output = sched.schedule_step(&coord);
        assert_eq!(output.actions.len(), 1);
        sched.on_prefill_complete(1, 10);
        // Request is now Decoding; submit another long request to drive
        // another prefill chunk under the (now-poisoned) EWMA.
        // First timing is discarded (kernel warmup skip); second primes EWMA.
        sched.on_prefill_chunk_timing(1, 1000);
        sched.on_prefill_chunk_timing(1, 1000); // 100 ms/tok — pathological

        // Sanity: EWMA is now extreme. Submit a fresh 2000-tok request and
        // verify its first chunk respects the floor rather than shrinking
        // to 1 token.
        sched.submit(make_request(2, 2000));
        let output = sched.schedule_step(&coord);
        // Expect a decode for req 1 plus a prefill for req 2.
        let prefill_action = output
            .actions
            .iter()
            .find(|a| matches!(a, ScheduledAction::Prefill { req_id: 2, .. }))
            .expect("req 2 prefill action");
        if let ScheduledAction::Prefill { token_ids, .. } = prefill_action {
            assert!(
                token_ids.len() >= MIN_PREFILL_CHUNK_TOKENS,
                "chunk size {} fell below floor {}",
                token_ids.len(),
                MIN_PREFILL_CHUNK_TOKENS
            );
            assert!(
                token_ids.len() < 512,
                "chunk should have been clamped below configured 512, got {}",
                token_ids.len()
            );
        } else {
            panic!("expected Prefill action");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_pool_utilization_snapshot_quantiles() {
        // K-084 (cache-observability — deleted, no replacement, issue #1177) §4.4: after recording 100 synthetic samples the quantile
        // snapshot must be well-ordered and within [0, 100].
        let sched = Scheduler::new(CapacityPolicy::default(), 4);
        for v in 0..100u64 {
            sched.metrics().record_pool_utilization(v);
        }
        let (p50, p95, p99) = sched.metrics().pool_utilization_snapshot();
        assert!(p50 <= p95, "p50 ({p50}) must be <= p95 ({p95})");
        assert!(p95 <= p99, "p95 ({p95}) must be <= p99 ({p99})");
        assert!(p99 <= 100, "quantiles must lie within [0, 100], got p99={p99}");
        // Sanity bracket: p50 of a uniform 0..100 distribution must be near
        // 50. HDR histogram at 3 sig-digits is well within +/- 2.
        assert!((40..=60).contains(&p50), "p50={p50} not near 50");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn queue_wait_recorded_on_admission_not_before() {
        // Issue #1470: a submitted-but-not-yet-admitted request must not
        // yet contribute a queue-wait sample; the sample lands exactly at
        // the Queued -> Prefilling transition inside `schedule_step`.
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.submit(make_request(1, 32));
        assert_eq!(sched.metrics().queue_wait_count(), 0, "no sample before admission");

        sched.schedule_step(&coord);
        assert_eq!(sched.metrics().queue_wait_count(), 1, "one sample after admission");
        assert!(sched.metrics().queue_wait_sum_ms() < 60_000, "sum should be a small real duration, not garbage");
    }

    /// Request ids of the `Prefill` actions of one step, in emission order.
    fn prefill_order(sched: &mut Scheduler, coord: &KVCacheCoordinator) -> Vec<ReqId> {
        sched
            .schedule_step(coord)
            .actions
            .into_iter()
            .filter_map(|a| match a {
                ScheduledAction::Prefill { req_id, .. } => Some(req_id),
                _ => None,
            })
            .collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_queue_orders_by_level_then_arrival() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 8);
        sched.set_priority_scheduling(true);
        sched.submit_prio(make_request(1, 32), 2);
        sched.submit_prio(make_request(2, 32), 1);
        sched.submit_prio(make_request(3, 32), 0);
        sched.submit_prio(make_request(4, 32), 1);
        // Level 2 (id 1) is not admitted while level-0/1 work exists.
        assert_eq!(prefill_order(&mut sched, &coord), vec![3, 2, 4]);
        assert_eq!(sched.queue.iter().copied().collect::<Vec<ReqId>>(), vec![1]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_flag_off_keeps_fifo_order() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 8);
        sched.submit_prio(make_request(1, 32), 2);
        sched.submit_prio(make_request(2, 32), 1);
        sched.submit_prio(make_request(3, 32), 0);
        sched.submit_prio(make_request(4, 32), 1);
        assert_eq!(prefill_order(&mut sched, &coord), vec![1, 2, 3, 4]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_subgroup_stays_contiguous() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 8);
        sched.set_priority_scheduling(true);
        sched.submit_prio(make_request(1, 32), 2);
        for i in 0..3u32 {
            sched.submit_grouped_prio(
                make_request(10 + i as ReqId, 32),
                GroupTag { gid: 7, size: 3, index: i, kind: GroupKind::Cold },
                1,
            );
        }
        sched.submit_prio(make_request(2, 32), 0);
        sched.submit_prio(make_request(20, 32), 1);
        // Id 5 sorts before the block's first member (10) at the same level.
        sched.submit_prio(make_request(5, 32), 1);
        let q: Vec<ReqId> = sched.queue.iter().copied().collect();
        assert_eq!(q, vec![2, 5, 10, 11, 12, 20, 1]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_queue_wait_recorded_per_level() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 8);
        sched.set_priority_scheduling(true);
        sched.submit_prio(make_request(1, 32), 0);
        sched.submit_prio(make_request(2, 32), 2);
        sched.schedule_step(&coord);
        // Level 2 waits while the level-0 request exists: only level 0 is admitted.
        assert_eq!(sched.metrics().queue_wait_count_by_level(), [1, 0, 0]);
        assert_eq!(sched.metrics().queue_wait_count(), 1);
        sched.remove(1);
        sched.schedule_step(&coord);
        assert_eq!(sched.metrics().queue_wait_count_by_level(), [1, 0, 1]);
        assert_eq!(sched.metrics().queue_wait_count(), 2);
    }

    /// Admit `req` at `level` and finish its prefill so it is Decoding.
    fn prio_start_decoding(
        sched: &mut Scheduler, coord: &KVCacheCoordinator, req: SchedulerRequest, level: u8,
    ) {
        let id = req.req_id;
        sched.submit_prio(req, level);
        for a in sched.schedule_step(coord).actions {
            if let ScheduledAction::Prefill { req_id, token_ids } = a {
                if req_id == id { sched.on_prefill_complete(id, token_ids.len().max(1)); }
            }
        }
        assert!(matches!(sched.get_request(id).unwrap().state, RequestState::Decoding), "{id}");
    }

    /// Priority scheduler with `max_batch` slots and ids 1 (L2) and 2 (L1) Decoding.
    fn prio_two_running(max_batch: usize, coord: &KVCacheCoordinator) -> Scheduler {
        let mut sched = Scheduler::new(CapacityPolicy::default(), max_batch);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, coord, make_request(1, 32), 2);
        prio_start_decoding(&mut sched, coord, make_request(2, 32), 1);
        sched
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_equal_level_never_preempts() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 1);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 1);
        sched.submit_prio(make_request(2, 32), 1);
        let out = sched.schedule_step(&coord);
        assert!(out.preempted.is_empty());
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Decoding));
        assert!(matches!(sched.get_request(2).unwrap().state, RequestState::Queued));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_slot_pressure_preempts_worst_victim() {
        let coord = make_coordinator();
        let mut sched = prio_two_running(2, &coord);
        sched.submit_prio(make_request(3, 32), 0);
        let out = sched.schedule_step(&coord);
        assert_eq!(out.preempted, vec![(1, PreemptReason::Slot)]);
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Queued));
        assert!(matches!(sched.get_request(3).unwrap().state, RequestState::Prefilling));
        let touches = |id: ReqId| out.actions.iter().any(|a| match a {
            ScheduledAction::Prefill { req_id, .. } | ScheduledAction::Decode { req_id, .. } => *req_id == id,
            _ => false,
        });
        assert!(touches(3), "L0 admitted");
        assert!(touches(2), "L1 keeps decoding");
        assert!(!touches(1), "victim not admitted in the same call");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_requeue_keeps_original_arrival() {
        let coord = make_coordinator();
        let mut sched = prio_two_running(2, &coord);
        sched.submit_prio(make_request(5, 32), 2);
        sched.submit_prio(make_request(3, 32), 0);
        let out = sched.schedule_step(&coord);
        assert_eq!(out.preempted.len(), 1);
        let q: Vec<ReqId> = sched.queue.iter().copied().collect();
        assert_eq!(q, vec![1, 5], "victim 1 ahead of the later L2 id 5");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_group_members_and_non_preemptible_never_victims() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 3);
        sched.set_priority_scheduling(true);
        for i in 0..2u32 {
            sched.submit_grouped_prio(
                make_request(10 + i as ReqId, 32),
                GroupTag { gid: 9, size: 2, index: i, kind: GroupKind::Cold },
                2,
            );
        }
        sched.schedule_step(&coord);
        assert!(matches!(sched.get_request(10).unwrap().state, RequestState::Prefilling));
        prio_start_decoding(&mut sched, &coord, make_request(3, 32), 2);
        sched.set_preemptible(3, false);
        sched.submit_prio(make_request(4, 32), 0);
        let out = sched.schedule_step(&coord);
        assert!(out.preempted.is_empty());
        assert_eq!(sched.pick_kv_growth_victim(4, false), None);
        assert!(matches!(sched.get_request(3).unwrap().state, RequestState::Decoding));
        assert!(matches!(sched.get_request(4).unwrap().state, RequestState::Queued));
        // Control: once preemptible, request 3 is the victim.
        sched.set_preemptible(3, true);
        assert_eq!(sched.schedule_step(&coord).preempted, vec![(3, PreemptReason::Slot)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_non_preemptible_never_held_and_remove_clears() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        sched.set_preemptible(1, false);
        // A level-0 waiter: the non-preemptible level-2 row is neither a slot victim, nor held, nor parked.
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 0);
        sched.submit_prio(make_request(3, 32), 0);
        let out = sched.schedule_step(&coord);
        assert!(out.preempted.is_empty());
        assert!(!sched.is_held(1));
        // The same-or-lower KV victim rule never picks the non-preemptible id 1 (id 2, same level, is picked).
        assert_eq!(sched.pick_kv_growth_victim(3, false), Some(2));
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Decoding));
        // remove() clears the mark: a reused id at level 2 is held again.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        sched.set_preemptible(1, false);
        sched.remove(1);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        sched.submit_prio(make_request(2, 32), 0);
        sched.schedule_step(&coord);
        assert!(sched.is_held(1), "mark cleared by remove: the reused id is holdable");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_prefill_victim_rewinds_on_prepare_resume() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 1);
        sched.set_priority_scheduling(true);
        sched.submit_prio(make_request(1, 2048), 2);
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 1024);
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Prefilling));
        sched.submit_prio(make_request(2, 32), 0);
        let out = sched.schedule_step(&coord);
        assert_eq!(out.preempted, vec![(1, PreemptReason::Slot)]);
        assert_eq!(sched.get_request(1).unwrap().prefilled_tokens, 1024, "kept until prepare_resume");
        assert!(sched.prepare_resume(1, vec![7; 2100]));
        let r = sched.get_request(1).unwrap();
        assert_eq!((r.prompt_tokens.len(), r.prefilled_tokens), (2100, 0));
        assert!(!sched.prepare_resume(99, Vec::new()));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_clear_speculative_resumes_as_decoding() {
        let coord = make_coordinator();
        let mut states = Vec::new();
        for clear in [false, true] {
            let mut sched = Scheduler::new(CapacityPolicy::default(), 1);
            sched.set_priority_scheduling(true);
            let mut r = make_spec_request(1, 2048);
            r.draft_size = 3;
            sched.submit_prio(r, 2);
            sched.schedule_step(&coord);
            sched.on_prefill_complete(1, 1024);
            sched.submit_prio(make_request(2, 32), 0);
            let out = sched.schedule_step(&coord);
            assert_eq!(out.preempted, vec![(1, PreemptReason::Slot)]);
            assert!(sched.prepare_resume(1, vec![7; 2100]));
            if clear {
                assert!(sched.clear_speculative(1));
                assert!(!sched.clear_speculative(99));
                assert_eq!(sched.get_request(1).unwrap().draft_size, 0);
            }
            sched.on_prefill_complete(1, 2100);
            states.push(sched.get_request(1).unwrap().state);
        }
        assert_eq!(states[0], RequestState::Speculating(SpecState::AwaitMtpPrefill));
        assert_eq!(states[1], RequestState::Decoding);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_group_head_preempts_all_or_nothing() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 0);
        for i in 0..2u32 {
            sched.submit_grouped_prio(
                make_request(10 + i as ReqId, 32),
                GroupTag { gid: 7, size: 2, index: i, kind: GroupKind::Cold },
                0,
            );
        }
        let out = sched.schedule_step(&coord);
        assert!(out.preempted.is_empty(), "need 2, only one eligible victim");
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Decoding));
        assert_eq!(sched.metrics().preemptions_slot_total(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_kv_victim_same_or_lower_level() {
        let coord = make_coordinator();
        let mut sched = prio_two_running(4, &coord);
        sched.submit_prio(make_request(5, 32), 1);
        sched.submit_prio(make_request(6, 32), 0);
        assert_eq!(sched.pick_kv_growth_victim(5, false), Some(1), "worst level first");
        assert_eq!(sched.pick_kv_growth_victim(5, false), Some(2), "L1 is the same level as the requester");
        assert_eq!(sched.pick_kv_growth_victim(6, false), None, "nothing running");
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Queued));
        assert_eq!(sched.metrics().preemptions_kv_total(), 2);
        // Flag off: never a victim.
        let mut off = Scheduler::new(CapacityPolicy::default(), 4);
        prio_start_decoding_off(&mut off, &coord);
        assert_eq!(off.pick_kv_growth_victim(1, false), None);
    }

    /// Flag-off scheduler with a Decoding id 2 (control for `pick_kv_growth_victim`).
    fn prio_start_decoding_off(sched: &mut Scheduler, coord: &KVCacheCoordinator) {
        start_decoding(sched, coord, 2, 32);
        sched.submit_prio(make_request(1, 32), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_victim_same_or_lower_worst_first() {
        let coord = make_coordinator();
        let mut sched = prio_two_running(4, &coord);
        prio_start_decoding(&mut sched, &coord, make_request(3, 32), 1);
        // Requester 3 (L1): candidates are level >= 1; the worst level (id 1, L2) goes first.
        assert_eq!(sched.pick_kv_growth_victim(3, false), Some(1));
        assert_eq!(sched.preempt_head_level(1), Some(1), "head_level is the requester's level");
        // Then the latest arrival of the same level.
        assert_eq!(sched.pick_kv_growth_victim(2, false), Some(3));
        assert_eq!(sched.preempt_head_level(3), Some(1));
        // Only the requester itself is running: no victim.
        assert_eq!(sched.pick_kv_growth_victim(2, false), None);
        assert_eq!(sched.metrics().preemptions_kv_total(), 2);
        // A level-0 requester may park a level-1 request (level >= requester's).
        let mut s0 = Scheduler::new(CapacityPolicy::default(), 4);
        s0.set_priority_scheduling(true);
        prio_start_decoding(&mut s0, &coord, make_request(1, 32), 1);
        prio_start_decoding(&mut s0, &coord, make_request(2, 32), 0);
        assert_eq!(s0.pick_kv_growth_victim(2, false), Some(1));
        assert_eq!(s0.preempt_head_level(1), Some(0));
        // A level-1 requester never parks a level-0 request.
        let mut s1 = Scheduler::new(CapacityPolicy::default(), 4);
        s1.set_priority_scheduling(true);
        prio_start_decoding(&mut s1, &coord, make_request(1, 32), 0);
        prio_start_decoding(&mut s1, &coord, make_request(2, 32), 1);
        assert_eq!(s1.pick_kv_growth_victim(2, false), Some(2), "only itself is eligible");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_victim_self_and_none() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 1);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 1);
        assert_eq!(sched.pick_kv_growth_victim(2, false), Some(2), "the latest same-level requester parks itself");
        assert!(matches!(sched.get_request(2).unwrap().state, RequestState::Queued));
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Decoding));
        // Alone: None, no mark.
        let mut alone = Scheduler::new(CapacityPolicy::default(), 4);
        alone.set_priority_scheduling(true);
        prio_start_decoding(&mut alone, &coord, make_request(1, 32), 1);
        assert_eq!(alone.pick_kv_growth_victim(1, false), None);
        assert!(matches!(alone.get_request(1).unwrap().state, RequestState::Decoding));
        assert_eq!(alone.metrics().preemptions_kv_total(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_victim_exclusions() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        for i in 0..2u32 {
            sched.submit_grouped_prio(
                make_request(10 + i as ReqId, 32),
                GroupTag { gid: 9, size: 2, index: i, kind: GroupKind::Cold },
                2,
            );
        }
        sched.schedule_step(&coord);
        assert!(matches!(sched.get_request(10).unwrap().state, RequestState::Prefilling));
        prio_start_decoding(&mut sched, &coord, make_request(3, 32), 2);
        sched.set_preemptible(3, false);
        sched.submit_prio(make_request(4, 32), 0);
        sched.submit_prio(make_request(5, 32), 1);
        // Grouped members, the non-preemptible id 3 and Queued ids 4, 5 are never chosen.
        assert_eq!(sched.pick_kv_growth_victim(4, false), None);
        assert_eq!(sched.metrics().preemptions_kv_total(), 0);
        // Control: once preemptible, id 3 is the victim.
        sched.set_preemptible(3, true);
        assert_eq!(sched.pick_kv_growth_victim(4, false), Some(3));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_carry_into_next_preempted() {
        let coord = make_coordinator();
        let mut sched = prio_two_running(4, &coord);
        assert_eq!(sched.pick_kv_growth_victim(2, true), Some(1));
        let out = sched.schedule_step(&coord);
        assert_eq!(out.preempted.iter().filter(|p| **p == (1, PreemptReason::Kv)).count(), 1);
        let out = sched.schedule_step(&coord);
        assert!(out.preempted.is_empty(), "returned once only");
        // Removed before the next step: dropped from the carry.
        let mut sched = prio_two_running(4, &coord);
        assert_eq!(sched.pick_kv_growth_victim(2, true), Some(1));
        sched.remove(1);
        assert!(!sched.kv_park_pending());
        let out = sched.schedule_step(&coord);
        assert!(out.preempted.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_no_admit_once() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 1);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 1);
        assert_eq!(sched.pick_kv_growth_victim(2, false), Some(2));
        sched.submit_prio(make_request(9, 32), 0);
        sched.schedule_step(&coord);
        assert!(matches!(sched.get_request(9).unwrap().state, RequestState::Queued), "no admission after a park");
        sched.schedule_step(&coord);
        assert!(matches!(sched.get_request(9).unwrap().state, RequestState::Prefilling), "admission resumes");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_readmit_gate() {
        let coord = make_coordinator();
        assert!(coord.pool().free_count() > 0);
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 1);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 1);
        assert_eq!(sched.pick_kv_growth_victim(2, false), Some(2));
        sched.submit_prio(make_request(3, 32), 1);
        sched.schedule_step(&coord); // the no-admission tick
        sched.schedule_step(&coord);
        assert!(matches!(sched.get_request(2).unwrap().state, RequestState::Queued), "gate closed despite free blocks");
        assert!(matches!(sched.get_request(3).unwrap().state, RequestState::Queued), "a closed head stops later arrivals");
        // Another running request finishes: the gate opens.
        sched.remove(1);
        sched.schedule_step(&coord);
        assert!(matches!(sched.get_request(2).unwrap().state, RequestState::Prefilling));
        assert!(!sched.kv_wait.contains_key(&2));
        // Nothing active: opens without a removal.
        let mut s2 = Scheduler::new(CapacityPolicy::default(), 4);
        s2.set_priority_scheduling(true);
        prio_start_decoding(&mut s2, &coord, make_request(1, 32), 1);
        prio_start_decoding(&mut s2, &coord, make_request(2, 32), 1);
        assert_eq!(s2.pick_kv_growth_victim(2, false), Some(2));
        s2.schedule_step(&coord);
        s2.requests.get_mut(&1).unwrap().state = RequestState::Completed;
        assert_eq!(s2.in_flight_count(), 0);
        let epoch = s2.finish_epoch;
        s2.schedule_step(&coord);
        assert_eq!(s2.finish_epoch, epoch);
        assert!(matches!(s2.get_request(2).unwrap().state, RequestState::Prefilling));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_self_park_requeue_key() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 1);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 1);
        assert_eq!(sched.pick_kv_growth_victim(2, false), Some(2));
        sched.submit_prio(make_request(3, 32), 1);
        let q: Vec<ReqId> = sched.queue.iter().copied().collect();
        assert_eq!(q, vec![2, 3], "self-parked request keeps its (level, ReqId) position");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_flag_off_none() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        start_decoding(&mut sched, &coord, 1, 32);
        start_decoding(&mut sched, &coord, 2, 32);
        assert_eq!(sched.pick_kv_growth_victim(2, true), None);
        assert!(sched.kv_wait.is_empty() && sched.kv_carry.is_empty() && !sched.no_admit_once);
        assert!(!sched.kv_park_pending());
        sched.submit(make_request(3, 32));
        sched.schedule_step(&coord);
        assert!(matches!(sched.get_request(3).unwrap().state, RequestState::Prefilling), "admission unchanged");
        assert_eq!(sched.metrics().preemptions_kv_total(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kvg_park_pending_blocks_pick() {
        let coord = make_coordinator();
        let mut sched = prio_two_running(4, &coord);
        assert_eq!(sched.pick_kv_growth_victim(2, true), Some(1));
        assert!(sched.kv_park_pending());
        assert_eq!(sched.pick_kv_growth_victim(2, true), None, "a park is already pending");
        assert_eq!(sched.metrics().preemptions_kv_total(), 1);
        sched.schedule_step(&coord);
        assert!(!sched.kv_park_pending());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_preempt_reports_levels() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 2);
        sched.submit_prio(make_request(3, 32), 0);
        let out = sched.schedule_step(&coord);
        assert_eq!(out.preempted.len(), 1);
        let v = out.preempted[0].0;
        assert_eq!(sched.priority_level(v), 2);
        assert_eq!(sched.preempt_head_level(v), Some(0));
        sched.remove(v);
        assert_eq!(sched.preempt_head_level(v), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_queue_wait_buckets_per_level() {
        let sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.metrics().record_queue_wait_level_ms(0, 3);
        sched.metrics().record_queue_wait_level_ms(2, 5000);
        let by = sched.metrics().queue_wait_bucket_counts_by_level();
        let i0 = QUEUE_WAIT_BUCKETS_MS.partition_point(|&b| b < 3);
        let i2 = QUEUE_WAIT_BUCKETS_MS.partition_point(|&b| b < 5000);
        assert_eq!(by[0][i0], 1);
        assert_eq!(by[2][i2], 1);
        assert_eq!(by[0].iter().sum::<u64>(), 1);
        assert_eq!(by[1].iter().sum::<u64>(), 0);
        assert_eq!(by[2].iter().sum::<u64>(), 1);
        let all = sched.metrics().queue_wait_bucket_counts();
        for b in 0..all.len() {
            assert_eq!(by[0][b] + by[1][b] + by[2][b], all[b]);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_metrics_by_reason_and_per_request() {
        let coord = make_coordinator();
        let mut sched = prio_two_running(2, &coord);
        sched.submit_prio(make_request(3, 32), 0);
        sched.schedule_step(&coord);
        assert_eq!(sched.metrics().preemptions_slot_total(), 1);
        assert_eq!(sched.metrics().preemptions_kv_total(), 0);
        sched.submit_prio(make_request(4, 32), 0);
        assert_eq!(sched.pick_kv_growth_victim(4, false), Some(2));
        assert_eq!(sched.metrics().preemptions_kv_total(), 1);
        sched.remove(1);
        assert_eq!(sched.metrics().request_preemptions_bucket_counts(), [0, 1, 0, 0, 0, 0]);
        sched.remove(3);
        assert_eq!(sched.metrics().request_preemptions_bucket_counts(), [1, 1, 0, 0, 0, 0]);
        sched.metrics().record_resume(1, 100);
        sched.metrics().record_resume(9, 5);
        sched.metrics().record_capture_refused();
        assert_eq!(sched.metrics().resume_tier_counts(), [0, 1, 0, 1]);
        assert_eq!(sched.metrics().resume_replayed_tokens_total(), 105);
        assert_eq!(sched.metrics().snapshot_capture_refused_total(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_resumed_request_stops_at_first_position() {
        for (max_new, next_tok, want) in [
            (10usize, 248046u32, CompletionReason::Eos),
            (3, 7, CompletionReason::MaxTokens),
        ] {
            let coord = make_coordinator();
            let mut sched = Scheduler::new(CapacityPolicy::default(), 1);
            sched.set_priority_scheduling(true);
            let mut r = make_request(1, 16);
            r.max_new_tokens = max_new;
            prio_start_decoding(&mut sched, &coord, r, 2);
            assert!(!sched.on_decode_complete(1, 5));
            assert!(!sched.on_decode_complete(1, 6));
            sched.submit_prio(make_request(2, 16), 0);
            assert_eq!(sched.schedule_step(&coord).preempted.len(), 1);
            let mut replay = vec![1u32; 16];
            replay.extend([5, 6]);
            assert!(sched.prepare_resume(1, replay));
            assert_eq!(sched.get_request(1).unwrap().generated_tokens, vec![5, 6]);
            sched.on_prefill_complete(1, 18);
            assert!(sched.on_decode_complete(1, next_tok));
            assert_eq!(sched.get_request(1).unwrap().completion_reason, Some(want));
        }
    }

    /// Request ids that have a Decode / SpecDraft / SpecVerify / Prefill action.
    fn plb_touched(out: &SchedulerOutput) -> Vec<ReqId> {
        let mut v: Vec<ReqId> = out.actions.iter().filter_map(|a| match a {
            ScheduledAction::Decode { req_id, .. }
            | ScheduledAction::SpecDraft { req_id, .. }
            | ScheduledAction::SpecVerify { req_id }
            | ScheduledAction::Prefill { req_id, .. } => Some(*req_id),
            _ => None,
        }).collect();
        v.sort_unstable();
        v
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_flag_off_no_hold() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 0);
        let out = sched.schedule_step(&coord);
        assert_eq!(plb_touched(&out), vec![1, 2]);
        assert!(sched.held_ids().is_empty());
        assert!(sched.take_hold_events().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_level2_held_while_level0_decodes() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 0);
        let out = sched.schedule_step(&coord);
        assert_eq!(plb_touched(&out), vec![2]);
        assert!(sched.is_held(1));
        assert_eq!(sched.take_hold_events(), vec![(1, true)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_level2_released_when_higher_done() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 0);
        sched.schedule_step(&coord);
        assert_eq!(sched.take_hold_events(), vec![(1, true)]);
        sched.remove(2);
        let out = sched.schedule_step(&coord);
        assert!(out.actions.iter().any(|a| matches!(a, ScheduledAction::Decode { req_id: 1, .. })));
        assert!(!sched.is_held(1));
        assert_eq!(sched.take_hold_events(), vec![(1, false)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_levels_0_and_1_share_batch() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 0);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 1);
        let out = sched.schedule_step(&coord);
        assert_eq!(plb_touched(&out), vec![1, 2]);
        assert!(sched.held_ids().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_queued_level2_not_admitted() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 0);
        sched.submit_prio(make_request(2, 32), 2);
        let out = sched.schedule_step(&coord);
        assert!(matches!(sched.get_request(2).unwrap().state, RequestState::Queued));
        assert!(!plb_touched(&out).contains(&2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_prefilling_level2_parked() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        sched.submit_prio(make_request(1, 2048), 2);
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 1024);
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Prefilling));
        sched.submit_prio(make_request(2, 32), 0);
        let out = sched.schedule_step(&coord);
        assert!(out.preempted.contains(&(1, PreemptReason::Slot)));
        assert!(matches!(sched.get_request(1).unwrap().state, RequestState::Queued));
        assert!(!plb_touched(&out).contains(&1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_held_charges_budget() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 0);
        assert!(sched.is_held(1), "level 2 held beside level 0");
        sched.submit_prio(make_request(3, 32), 1);
        let out = sched.schedule_step(&coord);
        assert_eq!(out.preempted, vec![(1, PreemptReason::Slot)]);
        let active = sched.requests.values().filter(|r| matches!(
            r.state,
            RequestState::Decoding | RequestState::Prefilling | RequestState::Speculating(_)
        )).count();
        assert!(active <= 2, "active={active}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_held_budget_blocks_second_admit() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 3);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 32), 2);
        prio_start_decoding(&mut sched, &coord, make_request(2, 32), 0);
        assert!(sched.is_held(1), "level 2 held beside level 0");
        sched.submit_prio(make_request(3, 32), 1);
        sched.submit_prio(make_request(4, 32), 1);
        let out = sched.schedule_step(&coord);
        // The slot pass does not fire (active 2, free 1, need 1), so the held
        // request stays and only the budget charge `max_batch_size - |held|`
        // keeps id 4 queued. Positive control: with line
        // `budget = self.max_batch_size.saturating_sub(self.held.len())` replaced by
        // `budget = self.max_batch_size`, id 4 is admitted and active is 4.
        assert!(out.preempted.is_empty(), "preempted={:?}", out.preempted);
        assert!(sched.is_held(1));
        assert!(out.actions.iter().any(|a| matches!(a, ScheduledAction::Prefill { req_id: 3, .. })));
        assert!(matches!(sched.get_request(4).unwrap().state, RequestState::Queued));
        assert!(!plb_touched(&out).contains(&4));
        let active = sched.requests.values().filter(|r| matches!(
            r.state,
            RequestState::Decoding | RequestState::Prefilling | RequestState::Speculating(_)
        )).count();
        assert!(active <= 3, "active={active}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_kv_refusal_parks_held() {
        let mut coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::Conservative { reserved_ratio: 0.2 }, 4);
        sched.set_priority_scheduling(true);
        prio_start_decoding(&mut sched, &coord, make_request(1, 16), 2);
        // Fill the pool so `can_admit` refuses the level-0 head.
        let _blocks = coord.pool_mut().alloc_n(120).unwrap();
        sched.submit_prio(make_request(2, 16), 0);
        let out = sched.schedule_step(&coord);
        assert_eq!(out.preempted, vec![(1, PreemptReason::Kv)]);
        assert!(!sched.is_held(1));
        assert!(matches!(sched.get_request(2).unwrap().state, RequestState::Queued));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_grouped_level2_not_held() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        for i in 0..2u32 {
            sched.submit_grouped_prio(
                make_request(10 + i as ReqId, 32),
                GroupTag { gid: 9, size: 2, index: i, kind: GroupKind::Cold },
                2,
            );
        }
        sched.schedule_step(&coord);
        for id in [10, 11] {
            sched.requests.get_mut(&id).unwrap().state = RequestState::Decoding;
        }
        sched.submit_prio(make_request(3, 32), 0);
        let out = sched.schedule_step(&coord);
        assert!(sched.held_ids().is_empty());
        let t = plb_touched(&out);
        assert!(t.contains(&10) && t.contains(&11), "{t:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plb_held_speculating_skipped() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_priority_scheduling(true);
        sched.submit_prio(make_spec_request(1, 16), 2);
        sched.schedule_step(&coord);
        sched.requests.get_mut(&1).unwrap().state = RequestState::Speculating(SpecState::ReadyToDraft);
        prio_start_decoding(&mut sched, &coord, make_request(2, 16), 0);
        let out = sched.schedule_step(&coord);
        assert!(!out.actions.iter().any(|a| matches!(a, ScheduledAction::SpecDraft { req_id: 1, .. })));
        assert!(sched.is_held(1));
        assert_eq!(plb_touched(&out), vec![2]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn queue_wait_bucket_lands_in_smallest_matching_boundary() {
        let sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.metrics().record_queue_wait_ms(50); // < 300ms boundary
        let counts = sched.metrics().queue_wait_bucket_counts();
        assert_eq!(counts[0], 1, "50ms observation should land in the first (300ms) bucket");
        assert_eq!(counts[1..].iter().sum::<u64>(), 0, "no other bucket should be incremented");
        assert_eq!(sched.metrics().queue_wait_count(), 1);
        assert_eq!(sched.metrics().queue_wait_sum_ms(), 50);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn remove_before_admission_does_not_leak_queued_at() {
        // Cancel-before-admit path: `remove()` must drop the pending
        // `queued_at` entry so a later re-submit with a colliding ReqId
        // (unlikely but not impossible) doesn't inherit a stale timestamp.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.submit(make_request(1, 32));
        sched.remove(1);
        assert_eq!(sched.queued_at.len(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_pool_utilization_snapshot_empty_is_zero() {
        let sched = Scheduler::new(CapacityPolicy::default(), 4);
        let (p50, p95, p99) = sched.metrics().pool_utilization_snapshot();
        assert_eq!((p50, p95, p99), (0, 0, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_schedule_step_records_pool_utilization_sample() {
        // K-084 (cache-observability — deleted, no replacement, issue #1177) §4.2: each schedule_step must record one pool-utilization
        // sample. After two steps the histogram must contain >=2 samples.
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.submit(make_request(1, 8));
        let _ = sched.schedule_step(&coord);
        let _ = sched.schedule_step(&coord);
        let h = sched.metrics().pool_utilization.lock().unwrap();
        assert!(h.len() >= 2, "expected >=2 utilization samples, got {}", h.len());
    }

    #[test]
    fn test_stats_snapshot() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 7);

        // Empty scheduler
        let s = sched.stats();
        assert_eq!(s.active, 0);
        assert_eq!(s.queued, 0);
        assert_eq!(s.max_batch_size, 7);

        // Two queued
        sched.submit(make_request(1, 16));
        sched.submit(make_request(2, 16));
        let s = sched.stats();
        assert_eq!(s.active, 2);
        assert_eq!(s.queued, 2);

        // Schedule step admits requests from queue. With interleaved prefill,
        // both queued requests may be admitted in one tick.
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 16);
        let s = sched.stats();
        assert_eq!(s.active, 2, "decoding requests are still active");
        // With interleaved admit, both requests may have been admitted:
        assert!(s.queued <= 1, "at most one request queued after admit");

        // Complete request 1
        sched.on_decode_complete(1, 248046); // EOS
        let s = sched.stats();
        // Completed requests stay in `requests` until removed; active filters them.
        assert_eq!(s.active, 1);
        assert!(s.queued <= 1, "at most one queued after interleaved admit");

        sched.remove(1);
        let s = sched.stats();
        assert_eq!(s.active, 1);
        assert!(s.queued <= 1);
    }

    #[test]
    fn test_pool_exhaustion_events_counter() {
        // Create a pool with 2 blocks. Manually allocate both so free_count==0.
        let pool = BlockPool::with_blocks(2, 4096, 16);
        let layer_types = vec![LayerType::Gdn, LayerType::FullAttention];
        let mut coord = KVCacheCoordinator::new(pool, layer_types);

        // Exhaust the pool
        let _ = coord.pool_mut().alloc();
        let _ = coord.pool_mut().alloc();
        assert_eq!(coord.pool().free_count(), 0);

        let mut sched = Scheduler::new(
            CapacityPolicy::Conservative { reserved_ratio: 0.2 },
            4,
        );

        sched.submit(make_request(1, 16));

        // Schedule step: can_admit returns false (0% free < 20% reserved),
        // AND free_count==0 → pool_exhaustion_events increments.
        let _ = sched.schedule_step(&coord);

        assert_eq!(
            sched.metrics().rejected_capacity.load(Ordering::Relaxed),
            1,
            "rejected_capacity should increment"
        );
        assert_eq!(
            sched.metrics().pool_exhaustion_events.load(Ordering::Relaxed),
            1,
            "pool_exhaustion_events should increment when free_count==0"
        );
    }

    fn make_spec_request(id: ReqId, prompt_len: usize) -> SchedulerRequest {
        SchedulerRequest {
            req_id: id,
            state: RequestState::Queued,
            think_budget: ThinkBudget::NoThink,
            prompt_tokens: vec![1; prompt_len],
            prefilled_tokens: 0,
            generated_tokens: Vec::new(),
            max_new_tokens: 10,
            stop_on_eos: true,
            eos_token_id: 248046,
            extra_stop_tokens: Vec::new(),
            speculative: true,
            draft_size: 2,
            completion_reason: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn eos_stop_extra_tokens_complete_decode_and_verify() {
        // Qwen3.6: eos=248046 (<|im_end|>), extra eos 248044 (<|endoftext|>).
        let mk = |id| {
            let mut r = make_spec_request(id, 4);
            r.extra_stop_tokens = vec![248044];
            r.max_new_tokens = 100;
            r
        };
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.submit(mk(1));
        sched.submit(mk(2));
        sched.submit(mk(3));
        assert!(!sched.on_decode_complete(1, 17));
        assert!(sched.on_decode_complete(1, 248044));
        assert_eq!(sched.get_request(1).unwrap().completion_reason, Some(CompletionReason::Eos));
        assert!(sched.on_decode_complete(2, 248046));
        // spec-verify path: stops on the extra id and truncates after it.
        assert!(sched.on_spec_verify_complete(3, &[5, 248044, 9]));
        let r = sched.get_request(3).unwrap();
        assert_eq!(r.completion_reason, Some(CompletionReason::Eos));
        assert_eq!(r.generated_tokens, vec![5, 248044]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_speculative_state_transitions() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        sched.submit(make_spec_request(1, 32));
        let out = sched.schedule_step(&coord);
        assert!(matches!(out.actions[0], ScheduledAction::Prefill { req_id: 1, .. }));

        sched.on_prefill_complete(1, 32);
        assert_eq!(
            sched.get_request(1).unwrap().state,
            RequestState::Speculating(SpecState::AwaitMtpPrefill)
        );

        sched.on_mtp_prefill_complete(1);
        assert_eq!(
            sched.get_request(1).unwrap().state,
            RequestState::Speculating(SpecState::ReadyToDraft)
        );

        let out = sched.schedule_step(&coord);
        assert!(matches!(out.actions[0], ScheduledAction::SpecDraft { req_id: 1, draft_size: 2 }));

        sched.on_spec_draft_complete(1);
        assert_eq!(
            sched.get_request(1).unwrap().state,
            RequestState::Speculating(SpecState::ReadyToVerify)
        );

        let out = sched.schedule_step(&coord);
        assert!(matches!(out.actions[0], ScheduledAction::SpecVerify { req_id: 1 }));

        let done = sched.on_spec_verify_complete(1, &[42, 43]);
        assert!(!done);
        assert_eq!(
            sched.get_request(1).unwrap().state,
            RequestState::Speculating(SpecState::ReadyToDraft)
        );
        assert_eq!(sched.get_request(1).unwrap().generated_tokens, vec![42, 43]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_speculative_eos_in_verify() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        sched.submit(make_spec_request(1, 8));
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 8);
        sched.on_mtp_prefill_complete(1);
        sched.on_spec_draft_complete(1);

        let done = sched.on_spec_verify_complete(1, &[42, 248046]);
        assert!(done);
        assert_eq!(
            sched.get_request(1).unwrap().state,
            RequestState::Completed
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_speculative_priority_decode_before_spec() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);

        // AR request in Decoding state
        sched.submit(make_request(1, 8));
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 8);

        // MTP request in ReadyToDraft state
        sched.submit(make_spec_request(2, 8));
        sched.schedule_step(&coord); // prefill req 2
        sched.on_prefill_complete(2, 8);
        sched.on_mtp_prefill_complete(2);

        // Feed a decode token to req 1 so it stays in Decoding
        sched.on_decode_complete(1, 42);

        let out = sched.schedule_step(&coord);
        // Decode must come before SpecDraft
        assert!(matches!(out.actions[0], ScheduledAction::Decode { req_id: 1, .. }));
        assert!(matches!(out.actions[1], ScheduledAction::SpecDraft { req_id: 2, .. }));
    }

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

    // ---- CT-2 prefill groups ----

    fn grouped(sched: &mut Scheduler, gid: u64, base: ReqId, lens: &[usize]) {
        let size = lens.len() as u32;
        for (i, &l) in lens.iter().enumerate() {
            sched.submit_grouped(
                make_request(base + i as ReqId, l),
                GroupTag { gid, size, index: i as u32, kind: GroupKind::Cold },
            );
        }
    }

    /// Sub-group member counts emitted over successive steps, completing each
    /// forward so slots free up.
    fn drain_groups(sched: &mut Scheduler, coord: &KVCacheCoordinator) -> Vec<Vec<ReqId>> {
        let mut out = Vec::new();
        for _ in 0..64 {
            let step = sched.schedule_step(coord);
            if step.actions.is_empty() && sched.queue_len() == 0 { break; }
            for a in step.actions {
                if let ScheduledAction::PrefillGroup { members, .. } = a {
                    for &m in &members {
                        let n = sched.get_request(m).unwrap().prompt_tokens.len();
                        sched.on_prefill_complete(m, n);
                        sched.remove(m);
                    }
                    out.push(members);
                }
            }
        }
        out
    }

    fn split_sizes(n: usize, len: usize, limit: usize, max_conc: usize) -> Vec<usize> {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), max_conc);
        sched.set_group_token_limit(limit);
        grouped(&mut sched, 1, 100, &vec![len; n]);
        drain_groups(&mut sched, &coord).iter().map(|g| g.len()).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_split_table() {
        assert_eq!(split_sizes(4, 517, 16384, 4), vec![4]);
        assert_eq!(split_sizes(4, 5418, 16384, 4), vec![3, 1]);
        assert_eq!(split_sizes(6, 519, 16384, 4), vec![4, 2]);
        assert_eq!(split_sizes(32, 519, 16384, 4), vec![4; 8]);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_held_until_complete() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        for i in 0..3u32 {
            sched.submit_grouped(
                make_request(10 + i as ReqId, 50),
                GroupTag { gid: 7, size: 4, index: i, kind: GroupKind::Cold },
            );
            let step = sched.schedule_step(&coord);
            assert!(step.actions.is_empty(), "member prefilled alone");
            assert_eq!(sched.queue_len(), 0);
        }
        sched.submit_grouped(make_request(13, 50), GroupTag { gid: 7, size: 4, index: 3, kind: GroupKind::Cold });
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 1);
        match &step.actions[0] {
            ScheduledAction::PrefillGroup { gid: 7, members } => assert_eq!(members, &vec![10, 11, 12, 13]),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_head_of_line() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        // One slot busy decoding.
        sched.submit(make_request(1, 32));
        sched.schedule_step(&coord);
        sched.on_prefill_complete(1, 32);
        grouped(&mut sched, 5, 20, &[100; 4]);
        sched.submit(make_request(2, 32));
        sched.submit(make_request(3, 32));
        // 3 free slots: the 4-member sub-group does not fit and N=1 requests
        // queued behind it must not be admitted.
        let step = sched.schedule_step(&coord);
        assert!(step.actions.iter().all(|a| matches!(a, ScheduledAction::Decode { req_id: 1, .. })));
        assert_eq!(sched.queue_len(), 6);
        // Slot frees: the sub-group is admitted before any N=1.
        sched.remove(1);
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 1);
        assert!(matches!(&step.actions[0], ScheduledAction::PrefillGroup { gid: 5, members } if members.len() == 4));
        assert_eq!(sched.queue_len(), 2);
    }

    /// FIX1 LOW 3(a): a 2-member group is not admitted while only 1 slot set is free (taken <= free).
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn group_admission_respects_free_slot_sets() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        grouped(&mut sched, 9, 30, &[100; 2]);
        sched.set_free_slot_sets(Some(1));
        let step = sched.schedule_step(&coord);
        assert!(
            !step.actions.iter().any(|a| matches!(a, ScheduledAction::PrefillGroup { .. })),
            "group of 2 admitted with 1 free slot set"
        );
        assert_eq!(sched.in_flight_count(), 0);
        assert_eq!(sched.queue_len(), 2);
        // Two free: the group is admitted and takes exactly 2.
        sched.set_free_slot_sets(Some(2));
        let step = sched.schedule_step(&coord);
        assert!(step.actions.iter().any(|a| matches!(a, ScheduledAction::PrefillGroup { gid: 9, members } if members.len() == 2)));
        assert_eq!(sched.in_flight_count(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_incomplete_times_out() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        for i in 0..2u32 {
            sched.submit_grouped(
                make_request(30 + i as ReqId, 50),
                GroupTag { gid: 9, size: 4, index: i, kind: GroupKind::Cold },
            );
        }
        sched.check_group_timeouts(Instant::now());
        assert!(sched.take_group_failures().is_empty());
        sched.check_group_timeouts(Instant::now() + GROUP_ASSEMBLY_TIMEOUT + std::time::Duration::from_millis(1));
        let f = sched.take_group_failures();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].gid, 9);
        assert_eq!(f[0].members.len(), 2);
        assert_eq!(f[0].reason, "assembly_timeout");
        assert!(sched.get_request(30).is_none());
        assert!(sched.schedule_step(&coord).actions.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_member_cancel_fails_all() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 3);
        // 4 x 5418 at limit 16384, 3 slots -> 3 + 1; the 4th stays queued.
        sched.set_group_token_limit(16384);
        grouped(&mut sched, 3, 40, &[5418; 4]);
        let step = sched.schedule_step(&coord);
        assert!(matches!(&step.actions[0], ScheduledAction::PrefillGroup { members, .. } if members.len() == 3));
        assert_eq!(sched.queue_len(), 1);
        let others = sched.fail_group_of(41);
        assert_eq!(others, vec![40, 42, 43]);
        sched.remove(41);
        assert_eq!(sched.queue_len(), 0);
        assert_eq!(sched.active_count(), 0);
        assert!(sched.schedule_step(&coord).actions.is_empty());
    }

    // ---- CT-A2 PrefixSuffix groups ----

    /// Request whose first `share` tokens are common to all `id`s and whose
    /// remaining tokens are distinct per request.
    fn make_ps_request(id: ReqId, len: usize, share: usize) -> SchedulerRequest {
        let mut r = make_request(id, len);
        for i in share..len {
            r.prompt_tokens[i] = 1000 + id as u32 * 10_000 + i as u32;
        }
        r
    }

    fn ps_group(sched: &mut Scheduler, gid: u64, base: ReqId, lens: &[usize], share: usize) {
        let size = lens.len() as u32;
        for (i, &l) in lens.iter().enumerate() {
            sched.submit_grouped(
                make_ps_request(base + i as ReqId, l, share),
                GroupTag { gid, size, index: i as u32, kind: GroupKind::PrefixSuffix },
            );
        }
    }

    fn ps_split_of(lens: &[usize], share: usize) -> Option<usize> {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        ps_group(&mut sched, 1, 100, lens, share);
        sched.group_split_of(100)
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_split_rule() {
        assert_eq!(ps_split_of(&[200, 200], 127), Some(0));
        assert_eq!(ps_split_of(&[200, 200], 128), Some(128));
        // share == min_len (identical prompts): clamp to min_len - 65 (every window > 64 rows).
        // ... then rounded down to the 64-token block: 235 -> 192.
        assert_eq!(ps_split_of(&[300, 300], 300), Some(192));
        assert_eq!(ps_split_of(&[524, 524, 524, 524], 490), Some(448));
        assert_eq!(ps_split_of(&[5425, 5425, 5425, 5425], 5380), Some(5312));
        // A window of 64 rows or fewer takes the per-row GEMV path (~12 ms/row): 524 sharing 508 -> 448, not 512.
        assert_eq!(ps_split_of(&[524, 524, 524, 524], 508), Some(448));
        assert_eq!(ps_split_of(&[1341, 1341, 1341, 1341], 1330), Some(1216));
        // Rounding applies before the 128-token minimum: 191 -> 128 (kept), 127 -> 64 (dropped).
        assert_eq!(ps_split_of(&[300, 300], 191), Some(128));
        assert_eq!(ps_split_of(&[300, 300], 192), Some(192));
        // An already block-aligned share is unchanged.
        assert_eq!(ps_split_of(&[600, 600], 512), Some(512));
        assert_eq!(ps_split_of(&[91, 91, 91, 91], 85), Some(0));
        // min_len bounds the split even when the LCP is longer than a short member.
        assert_eq!(ps_split_of(&[400, 200], 400), Some(128));
        // Cold groups report no split.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        grouped(&mut sched, 2, 200, &[300, 300]);
        assert_eq!(sched.group_split_of(200), None);
    }

    fn leader_chunks(split_share: usize, len: usize) -> (Vec<usize>, usize) {
        leader_chunks_cfg(split_share, len, 512, false)
    }

    /// `slow`: prime the pooled EWMA with slow samples so the effective chunk
    /// shrinks below `chunk` before the leader's first chunk.
    fn leader_chunks_cfg(
        split_share: usize,
        len: usize,
        chunk: usize,
        slow: bool,
    ) -> (Vec<usize>, usize) {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_prefill_chunk_size(chunk);
        ps_group(&mut sched, 1, 10, &[len; 4], split_share);
        let queued = sched.queue_len();
        if slow {
            // First sample is the warmup (dropped); the second sets the EWMA.
            sched.on_prefill_chunk_timing(10, 100_000);
            sched.on_prefill_chunk_timing(10, 100_000);
        }
        let mut chunks = Vec::new();
        for _ in 0..80 {
            let step = sched.schedule_step(&coord);
            let mut progressed = false;
            for a in step.actions {
                match a {
                    ScheduledAction::Prefill { req_id, token_ids } if !token_ids.is_empty() => {
                        assert_eq!(req_id, 10, "only the leader prefills");
                        chunks.push(token_ids.len());
                        sched.on_prefill_complete(req_id, token_ids.len());
                        progressed = true;
                    }
                    ScheduledAction::Prefill { .. } => {}
                    // Leader done: followers released, not part of this check.
                    ScheduledAction::PrefillGroup { .. } | ScheduledAction::Decode { .. } => {}
                    other => panic!("unexpected {other:?}"),
                }
            }
            if !progressed { break; }
        }
        (chunks, queued)
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_leader_chunk_cap() {
        // share 1300 over 1341 tokens: split = floor(min(1300, 1276) / 64) * 64 = 1216.
        let (chunks, queued) = leader_chunks(1300, 1341);
        assert_eq!(queued, 1, "only the leader is queued");
        assert_eq!(&chunks[..2], &[512, 512]);
        assert_eq!(&chunks[2..], &[192, 125]);
        // share 100 < 128: split 0, no cap.
        let (chunks, queued) = leader_chunks(100, 1341);
        assert_eq!(queued, 1);
        assert_eq!(chunks, vec![512, 512, 317]);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_leader_chunk_no_small_window() {
        for &split in &[128usize, 576, 1088, 1600] {
            for &tail in &[65usize, 100, 513, 540, 576, 577] {
                for &(chunk, slow) in &[(512usize, false), (135, false), (200, false), (333, false), (512, true)] {
                    let len = split + tail;
                    let (chunks, queued) = leader_chunks_cfg(split, len, chunk, slow);
                    let tag = format!("split={split} tail={tail} chunk={chunk} slow={slow}: {chunks:?}");
                    assert_eq!(queued, 1, "{tag}");
                    assert_eq!(chunks.iter().sum::<usize>(), len, "{tag}");
                    let mut sum = 0usize;
                    let mut hit = false;
                    for &c in &chunks {
                        assert!(c > 64 || (chunks.len() == 1 && c == len), "small window {tag}");
                        assert!(c <= chunk.max(129), "over cap {tag}");
                        sum += c;
                        hit |= sum == split;
                    }
                    assert!(hit, "split not a prefix sum {tag}");
                }
            }
        }
        // Pinned rows.
        assert_eq!(leader_chunks_cfg(576, 676, 512, false).0, vec![511, 65, 100]);
        assert_eq!(leader_chunks_cfg(128, 668, 512, false).0, vec![128, 475, 65]);
        // Unchanged paths: split-0 leader and ordinary requests.
        assert_eq!(leader_chunks(100, 1341).0, vec![512, 512, 317]);
        for &(len, want) in &[(1100usize, [512usize, 512, 76]), (1054, [512, 512, 30])] {
            let coord = make_coordinator();
            let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
            sched.set_prefill_chunk_size(512);
            sched.submit(make_request(10, len));
            let mut got = Vec::new();
            for _ in 0..10 {
                for a in sched.schedule_step(&coord).actions {
                    if let ScheduledAction::Prefill { req_id, token_ids } = a {
                        if !token_ids.is_empty() {
                            got.push(token_ids.len());
                            sched.on_prefill_complete(req_id, token_ids.len());
                        }
                    }
                }
            }
            assert_eq!(&got[..3], &want, "ordinary len={len}: {got:?}");
        }
        // Pure fn rows: (done, end, target) -> end.
        assert_eq!(group_leader_chunk_end(0, 512, 512), 512); // rem 0
        assert_eq!(group_leader_chunk_end(0, 512, 513), 448); // rem 1: shorten
        assert_eq!(group_leader_chunk_end(0, 512, 576), 511); // rem 64: shorten
        assert_eq!(group_leader_chunk_end(0, 512, 577), 512); // rem 65: unchanged
        assert_eq!(group_leader_chunk_end(0, 100, 130), 65); // target-done 130: shorten
        assert_eq!(group_leader_chunk_end(0, 100, 129), 129); // target-done 129: extend
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_leader_chunk_cap_rows() {
        // (len, share, expected split). split = floor(min(share, len-65) / 64) * 64 iff >= 128.
        let shapes = [(1341usize, 1300usize, 1216usize), (5425, 5380, 5312)];
        // 4096 stands in for the qwen35moe arch default
        // (laiath-model `default_prefill_chunk_size`; not a laiath-runtime dep).
        let cfgs: [(usize, bool); 7] = [
            (128, false), (512, false), (2048, false), (4096, false),
            (usize::MAX / 2, false), (512, true), (2048, true),
        ];
        for &(len, share, split) in &shapes {
            for &(chunk, slow) in &cfgs {
                let (chunks, queued) = leader_chunks_cfg(share, len, chunk, slow);
                assert_eq!(queued, 1);
                let mut sum = 0usize;
                let mut hit = 0;
                for &c in &chunks {
                    assert!(sum >= split || sum + c <= split,
                        "chunk stepped over split: len={len} chunk={chunk} slow={slow} {chunks:?}");
                    sum += c;
                    if sum == split { hit += 1; }
                }
                assert_eq!(hit, 1, "len={len} chunk={chunk} slow={slow}: {chunks:?}");
                assert_eq!(sum, len, "len={len} chunk={chunk} slow={slow}: {chunks:?}");
                if slow {
                    assert!(chunks[0] < chunk.min(split), "EWMA did not shrink: {chunks:?}");
                }
                // split 0 (share < 128): no cap, same as the no-group sequence.
                let (c0, _) = leader_chunks_cfg(100, len, chunk, slow);
                let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
                sched.set_prefill_chunk_size(chunk);
                let coord = make_coordinator();
                sched.submit(make_request(10, len));
                if slow {
                    sched.on_prefill_chunk_timing(10, 100_000);
                    sched.on_prefill_chunk_timing(10, 100_000);
                }
                let mut plain = Vec::new();
                for _ in 0..80 {
                    let mut p = false;
                    for a in sched.schedule_step(&coord).actions {
                        if let ScheduledAction::Prefill { req_id, token_ids } = a {
                            if !token_ids.is_empty() {
                                plain.push(token_ids.len());
                                sched.on_prefill_complete(req_id, token_ids.len());
                                p = true;
                            }
                        }
                    }
                    if !p { break; }
                }
                assert_eq!(c0, plain, "split 0 must add no cap: len={len} chunk={chunk} slow={slow}");
                println!("row len={len} share={share} chunk={chunk} slow={slow}: {} chunks, first {}, split {split}",
                    chunks.len(), chunks[0]);
            }
        }
    }

    /// Make `id` an active Decoding request (admit, finish its prefill).
    fn start_decoding(sched: &mut Scheduler, coord: &KVCacheCoordinator, id: ReqId, len: usize) {
        sched.submit(make_request(id, len));
        for a in sched.schedule_step(coord).actions {
            if let ScheduledAction::Prefill { req_id, token_ids } = a {
                if req_id == id { sched.on_prefill_complete(id, token_ids.len().max(1)); }
            }
        }
        assert!(matches!(sched.get_request(id).unwrap().state, RequestState::Decoding), "{id}");
    }

    /// One tick; emitted Prefill / PrefillGroup members finish at once and
    /// leave. Returns (single ids emitted, sub-groups emitted).
    fn admit_tick(
        sched: &mut Scheduler, coord: &KVCacheCoordinator, max_batch: usize,
    ) -> (Vec<ReqId>, Vec<Vec<ReqId>>) {
        let (mut singles, mut groups) = (Vec::new(), Vec::new());
        let step = sched.schedule_step(coord);
        for a in step.actions {
            match a {
                ScheduledAction::Prefill { req_id, token_ids } if !token_ids.is_empty() => {
                    singles.push(req_id);
                    sched.on_prefill_complete(req_id, token_ids.len());
                    sched.remove(req_id);
                }
                ScheduledAction::PrefillGroup { members, .. } => {
                    groups.push(members.clone());
                    for m in members {
                        let n = sched.get_request(m).unwrap().prompt_tokens.len();
                        sched.on_prefill_complete(m, n);
                        sched.remove(m);
                    }
                }
                _ => {}
            }
        }
        let emitted: usize = singles.len() + groups.iter().map(|g| g.len()).sum::<usize>();
        assert!(emitted <= max_batch, "oversize emission {singles:?} {groups:?}");
        (singles, groups)
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_ps_follower_admission() {
        let coord = make_coordinator();
        let max_batch = 4usize;
        // (a)+(b): leader Decoding (1 active), 4 singles queued before the
        // leader leaves Prefilling, then 31 followers are released.
        let mut sched = Scheduler::new(CapacityPolicy::default(), max_batch);
        sched.set_group_token_limit(16384);
        ps_group(&mut sched, 1, 100, &[600; 32], 500);
        sched.schedule_step(&coord);
        for i in 0..4u64 { sched.submit(make_request(200 + i, 300)); }
        sched.on_prefill_complete(100, 600);
        assert!(matches!(sched.get_request(100).unwrap().state, RequestState::Decoding));
        let mut single_tick: HashMap<ReqId, usize> = HashMap::new();
        let mut group_sizes = Vec::new();
        for tick in 1..=24 {
            let running = (100..140u64).chain(200..210).chain(300..310)
                .filter(|&i| sched.get_request(i).is_some_and(|r|
                    matches!(r.state, RequestState::Prefilling | RequestState::Decoding)))
                .count();
            let free = max_batch - running;
            let (singles, groups) = admit_tick(&mut sched, &coord, max_batch);
            for g in &groups { assert!(g.len() <= free, "sub {} > free {free}", g.len()); group_sizes.push(g.len()); }
            for s in singles { single_tick.insert(s, tick); }
        }
        for i in 0..4u64 {
            let t = single_tick[&(200 + i)];
            assert!(t <= 8, "single {} starved: tick {t}", 200 + i);
        }
        println!("ADMISSION (a/b): single ticks {:?}", (0..4u64).map(|i| single_tick[&(200 + i)]).collect::<Vec<_>>());
        println!("ADMISSION (a/b): follower sub-group sizes {group_sizes:?}");
        // RT-10 FINDING (pinned as observed, not endorsed): the sub-groups are
        // partitioned at `max_batch_size` (queue_subgroups), but the Decoding
        // leader holds a slot, so free = max_batch - 1 < 4: no follower
        // sub-group is emitted for as long as the leader decodes, and
        // (head-of-line) singles queued after the group wait behind it.
        assert!(group_sizes.is_empty(), "sub-group emitted with free < len: {group_sizes:?}");
        sched.submit(make_request(250, 300));
        for _ in 0..8 {
            let (singles, groups) = admit_tick(&mut sched, &coord, max_batch);
            assert!(singles.is_empty() && groups.is_empty(), "{singles:?} {groups:?}");
        }
        sched.remove(100);
        let mut ticks_after_leader = 0;
        for tick in 1..=24 {
            let (singles, groups) = admit_tick(&mut sched, &coord, max_batch);
            for g in &groups { group_sizes.push(g.len()); }
            if !groups.is_empty() && ticks_after_leader == 0 { ticks_after_leader = tick; }
            let _ = singles;
        }
        println!("ADMISSION (a/b): leader Decoding 24+8 ticks: 0 sub-groups, late single 250 held; after the leader leaves, first sub-group at tick {ticks_after_leader}, sizes {group_sizes:?}");
        assert_eq!(group_sizes.iter().sum::<usize>(), 31);

        // (c): leader + 3 long Decoding hold all 4 slots; the group is
        // released, then singles are queued behind it.
        let mut sched = Scheduler::new(CapacityPolicy::default(), max_batch);
        sched.set_group_token_limit(16384);
        ps_group(&mut sched, 1, 100, &[600; 32], 500);
        sched.schedule_step(&coord);
        for id in [300, 301, 302] { start_decoding(&mut sched, &coord, id, 50); }
        sched.on_prefill_complete(100, 600);
        for i in 0..2u64 { sched.submit(make_request(400 + i, 300)); }
        let mut waited = 0;
        // Free the slots one at a time; the head-of-line sub-group must not be
        // passed by the later singles, and must be emitted once enough free up.
        let mut first_group_tick = None;
        let mut freed = 0;
        for tick in 1..=40 {
            if tick % 3 == 0 && freed < 4 {
                let id = [300, 301, 302, 100][freed];
                sched.remove(id);
                freed += 1;
            }
            let (singles, groups) = admit_tick(&mut sched, &coord, max_batch);
            if first_group_tick.is_none() {
                assert!(singles.iter().all(|s| *s < 400), "single passed head-of-line group: {singles:?}");
                if !groups.is_empty() {
                    first_group_tick = Some((tick, freed, groups[0].len()));
                } else { waited += 1; }
            }
        }
        let (tick, freed_at, len) = first_group_tick.expect("sub-group wedged behind occupied slots");
        println!("ADMISSION (c): head sub-group of {len} emitted at tick {tick} after {freed_at} slot(s) freed, waited {waited} ticks");
        assert!(len <= max_batch - (4 - freed_at));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_follower_release() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.set_group_token_limit(16384);
        // 32 members, split 448 (500 rounded down to the block), windows 600 - 448 = 152 rows.
        ps_group(&mut sched, 1, 100, &[600; 32], 500);
        assert_eq!(sched.group_split_of(100), Some(448));
        // Held followers own no slot and are not queued.
        assert_eq!(sched.queue_len(), 1);
        let step = sched.schedule_step(&coord);
        assert!(matches!(&step.actions[..], [ScheduledAction::Prefill { req_id: 100, .. }]));
        assert_eq!(sched.queue_len(), 0);
        assert!(matches!(sched.get_request(101).unwrap().state, RequestState::Queued));
        let step = sched.schedule_step(&coord);
        assert!(step.actions.iter().all(|a| matches!(a, ScheduledAction::Prefill { req_id: 100, .. })));
        // Leader leaves Prefilling: followers are released.
        sched.on_prefill_complete(100, 600);
        assert_eq!(sched.queue_len(), 31);
        sched.remove(100);
        let mut sizes = Vec::new();
        for _ in 0..32 {
            let step = sched.schedule_step(&coord);
            if step.actions.is_empty() { break; }
            for a in step.actions {
                if let ScheduledAction::PrefillGroup { members, .. } = a {
                    let window: usize = members.iter()
                        .map(|&m| sched.get_request(m).unwrap().prompt_tokens.len() - 500).sum();
                    assert!(window <= 16384);
                    sizes.push(members.len());
                    for m in members {
                        sched.on_prefill_complete(m, 600);
                        sched.remove(m);
                    }
                }
            }
        }
        assert_eq!(sizes.iter().sum::<usize>(), 31);
        assert!(sizes.iter().all(|&n| n <= 4));
        assert_eq!(sizes, vec![4, 4, 4, 4, 4, 4, 4, 3]);

        // Window sum limit: 31 followers, windows 600 split by a tight limit.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 8);
        sched.set_group_token_limit(250);
        // split 512: windows of 88 rows, two fit under the 250 limit.
        ps_group(&mut sched, 2, 200, &[600; 5], 512);
        sched.schedule_step(&coord);
        sched.on_prefill_complete(200, 600);
        let mut sizes = Vec::new();
        for _ in 0..8 {
            for a in sched.schedule_step(&coord).actions {
                if let ScheduledAction::PrefillGroup { members, .. } = a {
                    sizes.push(members.len());
                    for m in members { sched.on_prefill_complete(m, 600); sched.remove(m); }
                }
            }
        }
        assert_eq!(sizes, vec![2, 2]);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_ungroup() {
        let coord = make_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        ps_group(&mut sched, 1, 100, &[600; 3], 500);
        sched.schedule_step(&coord);
        sched.on_prefill_complete(100, 600);
        assert_eq!(sched.queue_len(), 2);
        sched.ungroup(&[101, 102]);
        assert_eq!(sched.group_split_of(101), None);
        let step = sched.schedule_step(&coord);
        let ids: Vec<ReqId> = step.actions.iter().filter_map(|a| match a {
            ScheduledAction::Prefill { req_id, token_ids } if !token_ids.is_empty() => Some(*req_id),
            ScheduledAction::PrefillGroup { .. } => panic!("still grouped"),
            _ => None,
        }).collect();
        assert!(ids.contains(&101) && ids.contains(&102));
        // Ungrouping the leader releases a still-held follower as ordinary.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        ps_group(&mut sched, 2, 200, &[600; 3], 500);
        sched.ungroup(&[200]);
        assert_eq!(sched.group_split_of(201), None);
        assert_eq!(sched.queue_len(), 3);
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 3);
        assert!(step.actions.iter().all(|a| matches!(a, ScheduledAction::Prefill { .. })));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn prefill_group_ps_leader_fail_fails_followers() {
        let coord = make_coordinator();
        // (a) engine path: fail_group_of(leader) then remove(leader).
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        ps_group(&mut sched, 1, 100, &[600; 4], 500);
        sched.schedule_step(&coord);
        let others = sched.fail_group_of(100);
        assert_eq!(others, vec![101, 102, 103]);
        sched.remove(100);
        assert!(sched.take_group_failures().is_empty());
        assert_eq!(sched.active_count(), 0);
        assert!(sched.schedule_step(&coord).actions.is_empty());
        // A late member of the failed gid fails at once.
        sched.submit_grouped(make_ps_request(104, 600, 500),
            GroupTag { gid: 1, size: 5, index: 4, kind: GroupKind::PrefixSuffix });
        assert_eq!(sched.take_group_failures()[0].members, vec![104]);
        // (b) bare leader removal (cancel/timeout) before it left Prefilling.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        ps_group(&mut sched, 2, 200, &[600; 4], 500);
        sched.schedule_step(&coord);
        sched.remove(200);
        let f = sched.take_group_failures();
        assert_eq!(f.len(), 1);
        assert_eq!((f[0].gid, f[0].members.clone(), f[0].reason), (2, vec![201, 202, 203], "leader_removed"));
        assert!(sched.get_request(201).is_none());
        assert_eq!(sched.queue_len(), 0);
        assert!(sched.schedule_step(&coord).actions.is_empty());
        // (c) a held follower failing fails the leader and the others.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        ps_group(&mut sched, 3, 300, &[600; 3], 500);
        sched.schedule_step(&coord);
        let others = sched.fail_group_of(302);
        assert_eq!(others, vec![300, 301]);
        sched.remove(302);
        assert!(sched.take_group_failures().is_empty());
        assert_eq!(sched.queue_len(), 0);
    }
}

#[cfg(test)]
mod cov_tests {
    // WP27a wave-2 (V15 fn rows @516 @668 @905 @906 @1271); host only, no GPU.
    use super::*;
    use laiath_cache::memory::BlockPool;
    use laiath_cache::LayerType;

    fn wp27a_coordinator() -> KVCacheCoordinator {
        // Same pool shape as `tests::make_coordinator`.
        let pool = BlockPool::with_blocks(128, 4096, 16);
        let layer_types = vec![LayerType::Gdn, LayerType::Gdn, LayerType::Gdn, LayerType::FullAttention];
        KVCacheCoordinator::new(pool, layer_types)
    }

    fn wp27a_request(id: ReqId, prompt_len: usize, share: usize) -> SchedulerRequest {
        // Same shape as `tests::make_request`; the first `share` tokens are common to all ids.
        let mut prompt_tokens = vec![1u32; prompt_len];
        for (i, t) in prompt_tokens.iter_mut().enumerate().skip(share) {
            *t = 1000 + id as u32 * 10_000 + i as u32;
        }
        SchedulerRequest {
            req_id: id,
            state: RequestState::Queued,
            think_budget: ThinkBudget::NoThink,
            prompt_tokens,
            prefilled_tokens: 0,
            generated_tokens: Vec::new(),
            max_new_tokens: 10,
            stop_on_eos: true,
            eos_token_id: 248046,
            extra_stop_tokens: Vec::new(),
            speculative: false,
            draft_size: 2,
            completion_reason: None,
        }
    }

    fn wp27a_ps_group(sched: &mut Scheduler, gid: u64, base: ReqId, n: usize) {
        for i in 0..n {
            sched.submit_grouped(
                wp27a_request(base + i as ReqId, 600, 500),
                GroupTag { gid, size: n as u32, index: i as u32, kind: GroupKind::PrefixSuffix },
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp27a_prefill_chunk_env_parse_closure() {
        // LAIATH_PREFILL_CHUNK is read per Scheduler::new: set and restore in this test.
        let prev = std::env::var("LAIATH_PREFILL_CHUNK").ok();
        // SAFETY: test-only env mutation, restored below before the assert.
        unsafe { std::env::set_var("LAIATH_PREFILL_CHUNK", "1234") };
        let sched = Scheduler::new(CapacityPolicy::default(), 2);
        match prev {
            Some(v) => unsafe { std::env::set_var("LAIATH_PREFILL_CHUNK", v) },
            None => unsafe { std::env::remove_var("LAIATH_PREFILL_CHUNK") },
        }
        assert_eq!(sched.prefill_chunk_size(), 1234);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp27a_ungroup_held_follower_requeues_it() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        wp27a_ps_group(&mut sched, 1, 100, 3);
        // Only the leader is queued; followers are held.
        assert_eq!(sched.queue_len(), 1);
        sched.ungroup(&[101]);
        // The held follower leaves the group and joins the queue as an ordinary request.
        assert_eq!(sched.queue_len(), 2);
        assert_eq!(sched.group_split_of(101), None);
        assert!(sched.group_split_of(100).is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp27a_remove_held_follower_keeps_group() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        wp27a_ps_group(&mut sched, 1, 100, 3);
        // Removing a held follower drops it from `held` without failing the group.
        sched.remove(101);
        assert!(sched.take_group_failures().is_empty());
        // Removing the leader now fails only the remaining held follower.
        sched.remove(100);
        let f = sched.take_group_failures();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].members, vec![102]);
        assert_eq!(f[0].reason, "leader_removed");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp27a_deferred_subgroup_reemitted_once() {
        let coord = wp27a_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        for i in 0..2u32 {
            sched.submit_grouped(
                wp27a_request(10 + i as ReqId, 50, 0),
                GroupTag { gid: 7, size: 2, index: i, kind: GroupKind::Cold },
            );
        }
        // First step admits the sub-group.
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 1);
        match &step.actions[0] {
            ScheduledAction::PrefillGroup { gid: 7, members } => assert_eq!(members, &vec![10, 11]),
            other => panic!("unexpected {other:?}"),
        }
        // Engine deferred it (no prefill progress): the whole sub-group is re-emitted exactly once.
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 1);
        match &step.actions[0] {
            ScheduledAction::PrefillGroup { gid: 7, members } => assert_eq!(members, &vec![10, 11]),
            other => panic!("unexpected {other:?}"),
        }
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    // WP28p wave-3 (V15 arms rows of scheduler.rs); host only, no GPU.
    use super::*;
    use laiath_cache::memory::BlockPool;
    use laiath_cache::LayerType;

    fn wp28p_coordinator() -> KVCacheCoordinator {
        // Same pool shape as `tests::make_coordinator`.
        let pool = BlockPool::with_blocks(128, 4096, 16);
        let layer_types = vec![LayerType::Gdn, LayerType::Gdn, LayerType::Gdn, LayerType::FullAttention];
        KVCacheCoordinator::new(pool, layer_types)
    }

    fn wp28p_request(id: ReqId, prompt_len: usize, share: usize) -> SchedulerRequest {
        // Same shape as `tests::make_request`; the first `share` tokens are common to all ids.
        let mut prompt_tokens = vec![1u32; prompt_len];
        for (i, t) in prompt_tokens.iter_mut().enumerate().skip(share) {
            *t = 1000 + id as u32 * 10_000 + i as u32;
        }
        SchedulerRequest {
            req_id: id,
            state: RequestState::Queued,
            think_budget: ThinkBudget::NoThink,
            prompt_tokens,
            prefilled_tokens: 0,
            generated_tokens: Vec::new(),
            max_new_tokens: 10,
            stop_on_eos: true,
            eos_token_id: 248046,
            extra_stop_tokens: Vec::new(),
            speculative: false,
            draft_size: 2,
            completion_reason: None,
        }
    }

    fn wp28p_tag(gid: u64, size: u32, index: u32, kind: GroupKind) -> GroupTag {
        GroupTag { gid, size, index, kind }
    }

    fn wp28p_ps_group(sched: &mut Scheduler, gid: u64, base: ReqId, n: usize, share: usize) {
        for i in 0..n {
            sched.submit_grouped(
                wp28p_request(base + i as ReqId, 600, share),
                wp28p_tag(gid, n as u32, i as u32, GroupKind::PrefixSuffix),
            );
        }
    }

    /// Insert a request directly in `state` (not queued).
    fn wp28p_put(sched: &mut Scheduler, id: ReqId, state: RequestState) {
        let mut r = wp28p_request(id, 10, 0);
        r.state = state;
        sched.requests.insert(id, r);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_ungroup_leader_releases_followers_and_forgets_split() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        wp28p_ps_group(&mut sched, 1, 100, 3, 500);
        assert_eq!(sched.queue_len(), 1);
        // Unknown id is skipped without touching anything.
        sched.ungroup(&[999]);
        assert_eq!(sched.queue_len(), 1);
        // A follower that is already queued must not be queued twice.
        sched.queue.push_back(101);
        // A follower whose request vanished is not queued at all.
        sched.requests.remove(&102);
        sched.ungroup(&[100]);
        assert_eq!(sched.queue.iter().filter(|&&i| i == 101).count(), 1);
        assert!(!sched.queue.contains(&102));
        assert_eq!(sched.group_split_of(100), None);
        assert!(!sched.group_split.contains_key(&1));
        assert!(!sched.group_tags.contains_key(&101));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_ungroup_follower_not_held_and_cold_member() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        wp28p_ps_group(&mut sched, 1, 100, 3, 500);
        // Follower tag present but the id is no longer in `held`: nothing is requeued.
        sched.ps_groups.get_mut(&1).unwrap().held.retain(|&h| h != 102);
        sched.ungroup(&[102]);
        assert_eq!(sched.queue_len(), 1);
        assert!(!sched.group_tags.contains_key(&102));

        // A cold group has no `ps_groups` entry: only its bookkeeping is dropped.
        for i in 0..2u32 {
            sched.submit_grouped(wp28p_request(10 + i as ReqId, 50, 0), wp28p_tag(7, 2, i, GroupKind::Cold));
        }
        assert!(sched.subgroup_of.contains_key(&10));
        sched.ungroup(&[10]);
        assert!(!sched.group_tags.contains_key(&10));
        assert!(!sched.subgroup_of.contains_key(&10));
        assert!(sched.group_tags.contains_key(&11));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_fail_group_of_ungrouped_and_foreign_group() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        assert!(sched.fail_group_of(999).is_empty());
        // Group 1 stays incomplete (2 of 3), group 2 is complete.
        for i in 0..2u32 {
            sched.submit_grouped(wp28p_request(10 + i as ReqId, 50, 0), wp28p_tag(1, 3, i, GroupKind::Cold));
        }
        for i in 0..2u32 {
            sched.submit_grouped(wp28p_request(20 + i as ReqId, 50, 0), wp28p_tag(2, 2, i, GroupKind::Cold));
        }
        let others = sched.fail_group_of(10);
        assert_eq!(others, vec![11]);
        assert!(sched.get_request(11).is_none());
        assert!(!sched.group_assembly.contains_key(&1));
        assert!(sched.failed_gids.contains(&1));
        // The other group is untouched.
        assert!(sched.get_request(20).is_some());
        assert!(sched.get_request(21).is_some());
        assert!(!sched.failed_gids.contains(&2));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_schedule_step_decode_input_token_and_budget_limit() {
        let coord = wp28p_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        wp28p_put(&mut sched, 1, RequestState::Decoding);
        sched.requests.get_mut(&1).unwrap().generated_tokens = vec![7, 9];
        wp28p_put(&mut sched, 2, RequestState::Decoding);
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 2);
        for a in &step.actions {
            match a {
                ScheduledAction::Decode { req_id: 1, input_token } => assert_eq!(*input_token, 9),
                ScheduledAction::Decode { req_id: 2, input_token } => assert_eq!(*input_token, 0),
                other => panic!("unexpected {other:?}"),
            }
        }
        // Batch size 1: only one decode fits the budget.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 1);
        wp28p_put(&mut sched, 1, RequestState::Decoding);
        wp28p_put(&mut sched, 2, RequestState::Decoding);
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 1);
        assert!(matches!(step.actions[0], ScheduledAction::Decode { .. }));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_schedule_step_spec_verify_then_draft_with_budget() {
        let coord = wp28p_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 3);
        wp28p_put(&mut sched, 1, RequestState::Speculating(SpecState::ReadyToVerify));
        wp28p_put(&mut sched, 2, RequestState::Speculating(SpecState::ReadyToDraft));
        sched.requests.get_mut(&2).unwrap().draft_size = 3;
        wp28p_put(&mut sched, 3, RequestState::Speculating(SpecState::ReadyToDraft));
        sched.requests.get_mut(&3).unwrap().draft_size = 4;
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 3);
        assert!(matches!(step.actions[0], ScheduledAction::SpecVerify { req_id: 1 }));
        for a in &step.actions[1..] {
            match a {
                ScheduledAction::SpecDraft { req_id: 2, draft_size } => assert_eq!(*draft_size, 3),
                ScheduledAction::SpecDraft { req_id: 3, draft_size } => assert_eq!(*draft_size, 4),
                other => panic!("unexpected {other:?}"),
            }
        }

        // Batch size 2: the verify takes one slot, only one of two drafts fits.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        wp28p_put(&mut sched, 1, RequestState::Speculating(SpecState::ReadyToVerify));
        wp28p_put(&mut sched, 2, RequestState::Speculating(SpecState::ReadyToDraft));
        wp28p_put(&mut sched, 3, RequestState::Speculating(SpecState::ReadyToDraft));
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 2);
        assert!(matches!(step.actions[1], ScheduledAction::SpecDraft { .. }));

        // Batch size 1: two verifies, only one fits, no draft is scheduled.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 1);
        wp28p_put(&mut sched, 1, RequestState::Speculating(SpecState::ReadyToVerify));
        wp28p_put(&mut sched, 2, RequestState::Speculating(SpecState::ReadyToVerify));
        wp28p_put(&mut sched, 3, RequestState::Speculating(SpecState::ReadyToDraft));
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 1);
        assert!(matches!(step.actions[0], ScheduledAction::SpecVerify { .. }));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_schedule_step_prefill_complete_emits_empty_chunk_and_admits_empty_prompt() {
        let coord = wp28p_coordinator();
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        // A Prefilling request whose prompt is fully prefilled gets an empty chunk.
        wp28p_put(&mut sched, 1, RequestState::Prefilling);
        sched.requests.get_mut(&1).unwrap().prefilled_tokens = 10;
        // A queued request with an empty prompt is admitted with an empty chunk too.
        let mut empty = wp28p_request(2, 0, 0);
        empty.prompt_tokens.clear();
        sched.submit(empty);
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 2);
        for a in &step.actions {
            match a {
                ScheduledAction::Prefill { req_id, token_ids } => {
                    assert!(*req_id == 1 || *req_id == 2);
                    assert!(token_ids.is_empty());
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(sched.get_request(2).unwrap().state, RequestState::Prefilling);
        assert_eq!(sched.metrics().admitted.load(Ordering::Relaxed), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_schedule_step_group_does_not_fit_budget() {
        let coord = wp28p_coordinator();
        // (a) A started-not-yet-prefilled sub-group does not fit beside a decode: it is not re-emitted.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        for i in 0..2u32 {
            sched.submit_grouped(wp28p_request(10 + i as ReqId, 50, 0), wp28p_tag(7, 2, i, GroupKind::Cold));
        }
        let step = sched.schedule_step(&coord);
        assert!(matches!(step.actions[0], ScheduledAction::PrefillGroup { gid: 7, .. }));
        wp28p_put(&mut sched, 99, RequestState::Decoding);
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 1);
        assert!(matches!(step.actions[0], ScheduledAction::Decode { req_id: 99, .. }));

        // (b) A queued sub-group at the head needs 2 slots, only 1 is left: it waits, no rejection counted.
        let mut sched = Scheduler::new(CapacityPolicy::default(), 2);
        for i in 0..2u32 {
            sched.submit_grouped(wp28p_request(10 + i as ReqId, 50, 0), wp28p_tag(7, 2, i, GroupKind::Cold));
        }
        wp28p_put(&mut sched, 99, RequestState::Decoding);
        let step = sched.schedule_step(&coord);
        assert_eq!(step.actions.len(), 1);
        assert_eq!(sched.queue_len(), 2);
        assert_eq!(sched.metrics().rejected_capacity.load(Ordering::Relaxed), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_schedule_step_capacity_refused_for_group_and_single() {
        let coord = wp28p_coordinator();
        // reserved_ratio 2.0 can never be satisfied (free ratio <= 1): admission is refused.
        let policy = CapacityPolicy::Conservative { reserved_ratio: 2.0 };
        let mut sched = Scheduler::new(policy.clone(), 2);
        for i in 0..2u32 {
            sched.submit_grouped(wp28p_request(10 + i as ReqId, 50, 0), wp28p_tag(7, 2, i, GroupKind::Cold));
        }
        let step = sched.schedule_step(&coord);
        assert!(step.actions.is_empty());
        assert_eq!(sched.queue_len(), 2);
        assert_eq!(sched.metrics().rejected_capacity.load(Ordering::Relaxed), 1);
        assert_eq!(sched.metrics().admitted.load(Ordering::Relaxed), 0);

        let mut sched = Scheduler::new(policy, 2);
        sched.submit(wp28p_request(1, 50, 0));
        let step = sched.schedule_step(&coord);
        assert!(step.actions.is_empty());
        assert_eq!(sched.queue_len(), 1);
        assert_eq!(sched.metrics().rejected_capacity.load(Ordering::Relaxed), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_next_prefill_chunk_latency_clamp_and_degenerate_ewma() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        // Unknown request: no chunk.
        assert!(sched.next_prefill_chunk(404).is_none());
        sched.set_prefill_chunk_size(4096);
        sched.submit(wp28p_request(1, 1000, 0));
        // Latency budget 200 ms at 1.0 ms/token projects 200 tokens, below the configured 4096.
        sched.set_max_decode_latency_ms(200);
        sched.ms_per_token_ewma = Some(1.0);
        let chunk = sched.next_prefill_chunk(1).unwrap();
        assert_eq!(chunk.len(), 200);
        assert_eq!(sched.metrics().prefill_chunks_clamped_by_budget.load(Ordering::Relaxed), 1);
        // A degenerate (zero) sample is treated as no data: the full prompt fits one chunk.
        sched.ms_per_token_ewma = Some(0.0);
        let chunk = sched.next_prefill_chunk(1).unwrap();
        assert_eq!(chunk.len(), 1000);
        assert_eq!(sched.metrics().prefill_chunks_clamped_by_budget.load(Ordering::Relaxed), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_next_prefill_chunk_ps_leader_split_alignment() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        wp28p_ps_group(&mut sched, 1, 100, 3, 500);
        // lcp 500 -> split = 448 (aligned to 64, >= 128).
        assert_eq!(sched.group_split_of(100), Some(448));
        // Whole-chunk ends exactly at the split.
        assert_eq!(sched.next_prefill_chunk(100).unwrap().len(), 448);
        // Chunk would leave 48 rows before the split: shortened so 65 remain.
        sched.set_prefill_chunk_size(400);
        assert_eq!(sched.next_prefill_chunk(100).unwrap().len(), 383);
        // Chunk would leave 15 rows but cannot shorten (done 383): extended to the split.
        sched.set_prefill_chunk_size(50);
        sched.requests.get_mut(&100).unwrap().prefilled_tokens = 383;
        assert_eq!(sched.next_prefill_chunk(100).unwrap().len(), 65);
        // Past the split the target is the prompt end.
        sched.set_prefill_chunk_size(4096);
        sched.requests.get_mut(&100).unwrap().prefilled_tokens = 500;
        assert_eq!(sched.next_prefill_chunk(100).unwrap().len(), 100);
        // A follower (index != 0) is not limited by the split.
        sched.requests.get_mut(&101).unwrap().prefilled_tokens = 0;
        assert_eq!(sched.next_prefill_chunk(101).unwrap().len(), 600);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_next_prefill_chunk_ps_leader_with_zero_split() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        // Shared prefix of 50 tokens is below the minimum: split 0, no forced stop.
        wp28p_ps_group(&mut sched, 1, 100, 2, 50);
        assert_eq!(sched.group_split_of(100), Some(0));
        assert_eq!(sched.next_prefill_chunk(100).unwrap().len(), 600);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_on_prefill_chunk_timing_branches() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        // Unknown request: dropped.
        sched.on_prefill_chunk_timing(404, 50);
        assert!(!sched.ewma_warmup_done);
        sched.submit(wp28p_request(1, 1000, 0));
        sched.requests.get_mut(&1).unwrap().prefilled_tokens = 100;
        // Zero elapsed gives a non-positive sample: dropped, warm-up untouched.
        sched.on_prefill_chunk_timing(1, 0);
        assert!(!sched.ewma_warmup_done);
        // First valid sample only completes the warm-up.
        sched.on_prefill_chunk_timing(1, 50);
        assert!(sched.ewma_warmup_done);
        assert!(sched.ms_per_token_ewma.is_none());
        // Second seeds the EWMA with the sample (50 ms / 100 tokens).
        sched.on_prefill_chunk_timing(1, 50);
        assert!((sched.ms_per_token_ewma.unwrap() - 0.5).abs() < 1e-9);
        // Third is an outlier capped at 2.0 and blended with the previous value.
        sched.on_prefill_chunk_timing(1, 100_000);
        let want = MS_PER_TOKEN_EWMA_ALPHA * 2.0 + (1.0 - MS_PER_TOKEN_EWMA_ALPHA) * 0.5;
        assert!((sched.ms_per_token_ewma.unwrap() - want).abs() < 1e-9);
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_on_decode_complete_eos_extra_stop_and_unknown() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        assert!(!sched.on_decode_complete(404, 1));
        let mut r = wp28p_request(1, 10, 0);
        r.extra_stop_tokens = vec![77];
        sched.submit(r);
        assert!(!sched.on_decode_complete(1, 5));
        assert_eq!(sched.completion_reason(1), None);
        assert!(sched.on_decode_complete(1, 77));
        assert_eq!(sched.completion_reason(1), Some(CompletionReason::Eos));
        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Completed);

        // stop_on_eos off: the EOS id is an ordinary token.
        let mut r = wp28p_request(2, 10, 0);
        r.stop_on_eos = false;
        sched.submit(r);
        assert!(!sched.on_decode_complete(2, 248046));
        assert_eq!(sched.completion_reason(2), None);

        // Length cap, and EOS wins when the EOS token is also the max-th token.
        let mut r = wp28p_request(3, 10, 0);
        r.max_new_tokens = 1;
        sched.submit(r);
        assert!(sched.on_decode_complete(3, 5));
        assert_eq!(sched.completion_reason(3), Some(CompletionReason::MaxTokens));
        let mut r = wp28p_request(4, 10, 0);
        r.max_new_tokens = 1;
        sched.submit(r);
        assert!(sched.on_decode_complete(4, 248046));
        assert_eq!(sched.completion_reason(4), Some(CompletionReason::Eos));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_spec_transitions_ignore_unknown_and_wrong_state() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        sched.on_mtp_prefill_complete(404);
        sched.on_spec_draft_complete(404);
        assert!(!sched.on_spec_verify_complete(404, &[1]));
        // Wrong source state: no transition.
        wp28p_put(&mut sched, 1, RequestState::Decoding);
        sched.on_mtp_prefill_complete(1);
        sched.on_spec_draft_complete(1);
        assert_eq!(sched.get_request(1).unwrap().state, RequestState::Decoding);
        wp28p_put(&mut sched, 2, RequestState::Speculating(SpecState::ReadyToVerify));
        sched.on_mtp_prefill_complete(2);
        sched.on_spec_draft_complete(2);
        assert_eq!(sched.get_request(2).unwrap().state, RequestState::Speculating(SpecState::ReadyToVerify));
        // Right source states advance.
        wp28p_put(&mut sched, 3, RequestState::Speculating(SpecState::AwaitMtpPrefill));
        sched.on_mtp_prefill_complete(3);
        assert_eq!(sched.get_request(3).unwrap().state, RequestState::Speculating(SpecState::ReadyToDraft));
        sched.on_spec_draft_complete(3);
        assert_eq!(sched.get_request(3).unwrap().state, RequestState::Speculating(SpecState::ReadyToVerify));
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn wp28p_on_spec_verify_complete_eos_cap_and_continue() {
        let mut sched = Scheduler::new(CapacityPolicy::default(), 4);
        // Extra stop token stops the request mid-slice.
        let mut r = wp28p_request(1, 10, 0);
        r.extra_stop_tokens = vec![77];
        sched.submit(r);
        assert!(sched.on_spec_verify_complete(1, &[5, 77, 6]));
        assert_eq!(sched.completion_reason(1), Some(CompletionReason::Eos));
        assert_eq!(sched.get_request(1).unwrap().generated_tokens, vec![5, 77]);
        // stop_on_eos off: the EOS id does not stop; max_new_tokens does.
        let mut r = wp28p_request(2, 10, 0);
        r.stop_on_eos = false;
        r.max_new_tokens = 2;
        sched.submit(r);
        assert!(sched.on_spec_verify_complete(2, &[248046, 9, 10]));
        assert_eq!(sched.completion_reason(2), Some(CompletionReason::MaxTokens));
        assert_eq!(sched.get_request(2).unwrap().generated_tokens, vec![248046, 9]);
        // Not done: back to the draft phase.
        sched.submit(wp28p_request(3, 10, 0));
        assert!(!sched.on_spec_verify_complete(3, &[5, 6]));
        assert_eq!(sched.get_request(3).unwrap().state, RequestState::Speculating(SpecState::ReadyToDraft));
        // Empty accepted slice also returns to the draft phase.
        assert!(!sched.on_spec_verify_complete(3, &[]));
    }
}
