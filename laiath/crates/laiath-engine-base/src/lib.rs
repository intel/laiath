// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `laiath-engine-base` — engine-side shared base, statically linked
//! into every `laiath_engine_*.dll`.
//!
//! ## Commit 2 (δ-3.d, ADR-6=C): native source lives here
//!
//! The 3 native modules (`model`, `session`, `spec_decode`) live in this
//! crate. The 4 façade modules (`memory`, `cache`, `scheduler`,
//! `reference`) live in `laiath-core` pointing at sibling crates
//! directly. engine-base does NOT re-export `reference` (P-1 cycle
//! avoidance per DT-007 + plan.md §ADR-6=C — `laiath-kernels`
//! tests reverse-depend on the reference module, so routing it through
//! engine-base would re-introduce a dev-dep cycle).
//!
//! ## What lives here
//!
//! - `pub mod model` / `pub mod session` / `pub mod spec_decode` —
//!   physically moved from `laiath-core/src/`.
//! - `pub use laiath_cache::{cache, memory}` — re-exported so
//!   `crate::cache::Session` etc. resolve transparently inside the
//!   moved tree (preserves the `crate::cache::*` import pattern that
//!   `model/generate.rs`, `session/mod.rs`, etc. use internally).
//! - Commit 4.1 (δ-3, ADR-1=A v0.3): `EngineState` — process-global
//!   scheduler / cache / pool / GPU / model state, lazily instantiated
//!   from `REngineConfig` by each cdylib's `engine_init` impl.
//!
//! ## What does NOT live here
//!
//! - The cross-FFI types (`REngineRequest`, `RPollOutcome`,
//!   `EngineError`, `EngineRoot`). Those live in `laiath-engine-abi`
//!   and are linked by BOTH the api exe and every engine cdylib.
//!   See `docs/architecture/authoritative-architecture.md` §3.10.
//! - `reference` — stays in `laiath-core` pointing at
//!   `laiath_model::reference::*` directly (P-1 invariant).
//! - Anything api-side (HTTP, OpenAI schema, request multiplexing,
//!   streaming SSE). That stays in `laiath-api`.
//! - Anything kernel-side (SYCL exports). That stays in
//!   `laiath-kernels` and is re-pulled through this crate's `sycl`
//!   feature.
//!
//! ## Linkage discipline (DT-003)
//!
//! Every `laiath_engine_*.dll` cdylib statically links its own copy of
//! this rlib. The accepted duplication is: ~5–8 MB of cache /
//! scheduler / tokenizer / model code per cdylib (typical: 2 cdylibs
//! ⇒ ~10–16 MB on disk). The api exe MUST NOT depend on this crate.

// Rust 2024 requires explicit unsafe{} blocks inside unsafe fn bodies.
// Suppress until a full edition migration is done.
#![allow(unsafe_op_in_unsafe_fn)]

#[macro_use]
pub mod memtrace;
pub mod host_sampler;
pub mod model;
pub mod moment;
pub mod spec_decode;

/// Fixed device headroom (decode/prefill scratch, MTP pools, UMA OOM margin): the weights-fit test and the KV budget use this one value.
#[cfg(feature = "sycl")]
const MOE_FIT_HEADROOM_BYTES: u64 = 4_500u64 * 1024 * 1024;

// Re-export sibling-crate modules so the moved tree's `crate::cache::*`
// and `crate::memory::*` paths resolve without rewriting every import.
pub use laiath_cache::cache;
pub use laiath_cache::memory;

// =============================================================================
// === Backup-trigger policy (orthogonal to SpillPolicy) =======================
// =============================================================================

/// WHEN to initiate a proactive NVMe backup of a published radix node.
///
/// Orthogonal to `laiath_cache::SpillPolicy` (which decides whether a write is
/// *worth it* given hit_count). This decides *when to initiate* the backup at
/// all:
///
/// - [`BackupTrigger::OnHit`] (DEFAULT) — back a node up only when a later
///   request HITS it (the existing W2 `pending_backup_path` →
///   decode-tick `request_backup` flow). Cold, never-hit nodes never reach
///   disk until pressure-eviction. Byte-identical to pre-policy behavior.
/// - [`BackupTrigger::Always`] — EVERY node a session publishes (per-chunk
///   intermediate + finalize) is enqueued at publish time and offloaded by the
///   next request's decode-dispatch tick via `request_backup_forced` — no hit
///   required, bypassing the SpillPolicy hit gate so cold KV+GDN both write.
///
/// Lives engine-side (not on `RadixTree`): the cache holds the *mechanism*
/// (`request_backup` / `request_backup_forced`); the engine holds the *policy*
/// (when/whether to call it). Mirrors how `SpillPolicy` lives in the cache but
/// the decision to evict lives in the engine. (§C7 layering.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackupTrigger {
    /// Back up only on a later hit (status quo).
    #[default]
    OnHit,
    /// Back up every published node proactively, hit or not.
    Always,
}

impl BackupTrigger {
    /// Parse `LAIATH_BACKUP_TRIGGER`. `None` for an unrecognized value (caller
    /// falls back to the default + logs).
    pub fn from_env_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "on_hit" | "onhit" | "hit" => Some(Self::OnHit),
            "always" | "all" => Some(Self::Always),
            _ => None,
        }
    }
}

/// Qwen4Moe MTP draft length K for the `[mtp] enabled` line (`LAIATH_Q4M_MTP_K`, default 2, 1..=4); the single
/// reader is `mtp_qwen4moe_policy::parse_k`. An invalid value is reported and falls back to 2.
#[cfg(feature = "sycl")]
fn parse_k() -> usize {
    crate::model::mtp_qwen4moe_policy::parse_k().unwrap_or_else(|v| {
        eprintln!("[q4m_mtp] invalid LAIATH_Q4M_MTP_K={v:?} (want 1..=4), using 2");
        2
    })
}

/// Resolve the effective `BackupTrigger` from (env var, model preference,
/// offload-configured flag). Pure function so it can be unit-tested without
/// a full `EngineState`. Precedence:
///
/// 1. `LAIATH_BACKUP_TRIGGER` set + parses → that value (explicit wins).
/// 2. `LAIATH_BACKUP_TRIGGER` set + unrecognized → `OnHit` + warn.
/// 3. Env unset, model prefers Always AND offload configured → `Always`.
/// 4. Otherwise → `OnHit` (status quo).
///
/// The "model prefers Always" signal comes from
/// `ModelConfig::prefers_always_backup_trigger()`; the "offload configured"
/// signal is `offload_store.is_some()` at the call site.
pub fn resolve_backup_trigger(
    env_var: Option<&str>,
    model_prefers_always: bool,
    offload_configured: bool,
) -> BackupTrigger {
    match env_var {
        Some(s) => match BackupTrigger::from_env_str(s) {
            Some(t) => t,
            None => {
                tracing::warn!(
                    event = "backup_trigger_unrecognized",
                    value = %s,
                    "LAIATH_BACKUP_TRIGGER not on_hit|always — defaulting to on_hit"
                );
                BackupTrigger::OnHit
            }
        },
        None => {
            if model_prefers_always && offload_configured {
                tracing::info!(
                    event = "backup_trigger_default_always",
                    reason = "model_prefers_always_with_offload",
                    "Model config requests Always trigger when offload is wired up — defaulting backup_trigger=Always"
                );
                BackupTrigger::Always
            } else {
                BackupTrigger::OnHit
            }
        }
    }
}

static DFLASH2_RADIX_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Pure DFlash2 radix resolution (`LAIATH_DFLASH2_RADIX`): `requested && served`.
/// `requested`: env `1` -> true, `0` -> false, anything else (unset or other) -> default, which is
/// on for a Qwen4Moe target with a radix route (see `dflash2_radix_route`: the ragged engine
/// `q4m_df2` at max_concurrent > 1, the solo DFlash2 route at max_concurrent 1 on a discrete GPU)
/// and for a Qwen3.8-27B target at any max_concurrent (`qwen35_default`, see
/// `dflash2_qwen35_default_route`) when the radix pools plus the worst-case DFlash2 per-token verify
/// scratch and the request headroom fit the safe device budget (`Dflash2RadixFit`), else off; `=1` skips
/// this check.
/// `served`: a Qwen4Moe target with no radix route (the PTL iGPU at max_concurrent 1) cannot serve
/// radix, so it resolves off even for `=1`. Other DFlash2 targets: opt-in via `=1`.
pub fn dflash2_radix_decide(
    env: Option<&str>,
    is_qwen4moe: bool,
    radix_route: bool,
    qwen35_default: bool,
) -> bool {
    let requested = match env {
        Some("1") => true,
        Some("0") => false,
        _ => (is_qwen4moe && radix_route) || qwen35_default,
    };
    requested && (!is_qwen4moe || radix_route)
}

/// Parses `LAIATH_DF2_STRICT_ROUTE`: unset or empty is off; `1`/`true`/`on`/`yes` (case-insensitive) is on;
/// any other value is an error naming the variable.
pub(crate) fn parse_df2_strict_route(v: Option<&str>) -> Result<bool, String> {
    match v.map(str::trim) {
        None | Some("") => Ok(false),
        Some(s) if ["1", "true", "on", "yes"].iter().any(|t| s.eq_ignore_ascii_case(t)) => Ok(true),
        Some(s) => Err(format!(
            "LAIATH_DF2_STRICT_ROUTE={s:?} is not valid (want 1, true, on or yes; unset for off)"
        )),
    }
}

/// Parses a whole-MiB env value (`LAIATH_SAFE_USM_MB`, `LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB`): unset gives
/// `Ok(None)` (the caller keeps its default); an unparsable value is an error naming the variable.
pub fn parse_mb_env(name: &str, v: Option<&str>) -> Result<Option<usize>, String> {
    match v {
        None => Ok(None),
        Some(s) => s
            .trim()
            .parse::<usize>()
            .map(Some)
            .map_err(|_| format!("{name}={s:?} is not a whole number of MiB")),
    }
}

/// Whether a Qwen4Moe DFlash2 config is refused at startup for `max_concurrent > 1`: only a non-iGPU config that
/// lacks the ragged engine. On the iGPU the requests route to the batched AR engine instead, unless `strict`
/// (env `LAIATH_DF2_STRICT_ROUTE=1`) asks for the refusal there too.
pub(crate) fn df2_multislot_refusal(max_concurrent: usize, ragged_device: bool, igpu: bool, strict: bool) -> bool {
    max_concurrent > 1 && !ragged_device && (!igpu || strict)
}

/// Whether a DFlash2 target has a route that serves radix: any non-Qwen4Moe target (the generic scheduler
/// route), the ragged engine at max_concurrent > 1, or the Qwen4Moe solo route at max_concurrent 1 on a
/// discrete GPU (it matches and publishes the tree itself).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn dflash2_radix_route(
    is_qwen4moe: bool,
    ragged_engine: bool,
    max_concurrent: usize,
    igpu: bool,
) -> bool {
    !is_qwen4moe || ragged_engine || (max_concurrent == 1 && !igpu)
}

/// Whether a Qwen3.8-27B (`qwen35`) DFlash2 target has a route that serves radix without moving traffic:
/// the N=1 solo bypass at max_concurrent 1 (it matches and publishes the tree itself, as the Qwen4Moe solo
/// route) and the scheduler slot above. The default holds when the radix pools plus the worst-case DFlash2
/// per-token verify scratch and the request headroom fit the safe device budget (`Dflash2RadixFit`), else
/// off; `=1` skips this check.
pub(crate) fn dflash2_qwen35_default_route(is_qwen35_dense: bool, max_concurrent: usize) -> bool {
    is_qwen35_dense && max_concurrent >= 1
}

/// Engine-init memory check of the Qwen3.8-27B DFlash2 radix default: bytes live at the latch,
/// the shared KV pool, the GDN snapshot pool, the worst-case GDN per-token verify scratch, and
/// the request headroom, against the safe device budget `GdnPertokPool::ensure_cap` uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) struct Dflash2RadixFit {
    pub live: u64,
    pub kv_pool: u64,
    pub gdn_pool: u64,
    pub pertok: u64,
    pub headroom: u64,
    pub budget: u64,
}

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
impl Dflash2RadixFit {
    pub(crate) fn need(&self) -> u64 {
        self.live
            .saturating_add(self.kv_pool)
            .saturating_add(self.gdn_pool)
            .saturating_add(self.pertok)
            .saturating_add(self.headroom)
    }

    pub(crate) fn fits(&self) -> bool {
        self.need() <= self.budget
    }

    pub(crate) fn line(&self, gdn_slots: usize, pertok_slots: usize, pertok_m: usize) -> String {
        const MIB: u64 = 1 << 20;
        format!(
            "[dflash2] radix fit={} need_mb={} budget_mb={} live_mb={} kv_pool_mb={} gdn_pool_mb={} \
             gdn_slots={gdn_slots} pertok_mb={} pertok_slots={pertok_slots} pertok_m={pertok_m} headroom_mb={}",
            self.fits() as u8,
            self.need() / MIB,
            self.budget / MIB,
            self.live / MIB,
            self.kv_pool / MIB,
            self.gdn_pool / MIB,
            self.pertok / MIB,
            self.headroom / MIB,
        )
    }
}

/// Engine-init latch of the DFlash2 radix switch; `radix_route` is `dflash2_radix_route(..)` (called once, after the `q4m_df2` block and before
/// `skip_bypass_pools`). Prints exactly one `[dflash2] radix ...` line; a second engine in the
/// process prints the already latched value.
pub(crate) fn latch_dflash2_radix(is_qwen4moe: bool, radix_route: bool, qwen35_default: bool) -> bool {
    let env = std::env::var("LAIATH_DFLASH2_RADIX").ok();
    let wanted = dflash2_radix_decide(env.as_deref(), is_qwen4moe, radix_route, qwen35_default);
    let on = *DFLASH2_RADIX_ON.get_or_init(|| wanted);
    let source = if matches!(env.as_deref(), Some("0") | Some("1")) { "env" } else { "default" };
    eprint_line(&format!(
        "[dflash2] radix on={} source={source} default_on={} served={}",
        on as u8,
        ((is_qwen4moe && radix_route) || qwen35_default) as u8,
        (!is_qwen4moe || radix_route) as u8,
    ));
    if on != wanted {
        eprint_line(&format!(
            "[dflash2] radix latched={} wanted={} (first engine in the process wins)",
            on as u8, wanted as u8
        ));
    }
    on
}

/// The batched DFlash2 route's private FA pool `q4m_df2_kv` is needed only for the ragged engine without any
/// shared FA backing (the same predicate as `use_paged` in state.rs: with a backing every slot pages into it).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn q4m_df2_kv_needed(ragged_engine: bool, any_shared_backing: bool) -> bool {
    ragged_engine && !any_shared_backing
}

/// DFlash2 radix activation, resolved by `dflash2_radix_decide`: default ON for a Qwen4Moe target with
/// a radix route (ragged engine at mc > 1, the solo route at mc 1 on a discrete GPU) and for a
/// Qwen3.8-27B (`qwen35`) target (the N=1 solo bypass at mc 1, the scheduler slot above) when the
/// radix pools plus the worst-case DFlash2 per-token verify scratch and the request headroom fit the
/// safe device budget (`Dflash2RadixFit`), else off (`=1` skips this check); off
/// otherwise. `LAIATH_DFLASH2_RADIX=0` is off everywhere; `=1` is on. On allocates the engine-wide
/// `shared_fa_kv_backing` + `gdn_state_pool` (~4-6.5GB); `--no-dflash2-radix` is the memory opt-out.
///
/// Latched via `OnceLock` (audit gap #3): engine init's `latch_dflash2_radix` sets it ONCE, before
/// `skip_bypass_pools` decides whether to allocate the pools, while `bypass_pools_mode_engine` /
/// `req_disable_radix` re-read it PER REQUEST. Latching guarantees every caller sees the same
/// value for the process lifetime. A process that never latched (no engine init) keeps the legacy
/// rule: on only for `=1`.
pub fn dflash2_radix_active() -> bool {
    *DFLASH2_RADIX_ON.get_or_init(|| {
        dflash2_radix_decide(std::env::var("LAIATH_DFLASH2_RADIX").ok().as_deref(), false, false, false)
    })
}

/// Pure tri-state for `LAIATH_DSPARK_RADIX`: `1` -> on, `0` -> off, anything else (unset or
/// other) -> `default_on`.
pub fn dspark_radix_resolve(env: Option<&str>, default_on: bool) -> bool {
    match env {
        Some("1") => true,
        Some("0") => false,
        _ => default_on,
    }
}

/// Per-arch default of the DSpark radix switch: ON for MiniCPM5 and Inkling2Loop,
/// OFF for every other arch. `LAIATH_DSPARK_RADIX=0` opts out, `=1` opts in (`dspark_radix_resolve`).
pub fn dspark_radix_default_on(arch: crate::model::config::ModelArch) -> bool {
    use crate::model::config::ModelArch;
    matches!(arch, ModelArch::MiniCpm5 | ModelArch::Inkling2Loop)
}

/// DSpark radix prefix reuse request (`LAIATH_DSPARK_RADIX`: `1` on, `0` off; unset follows
/// `default_on`, which is true for MiniCPM5 and Inkling2Loop; see `dspark_radix_default_on`). The only reader of the env var (the
/// REQUESTED switch); the resolved state (requested, no MTP, budget fits) is
/// `EngineState.dspark_radix_on`, and every later reader uses that field.
/// The raw env string is latched via `OnceLock` (like `dflash2_radix_active`) so init and
/// serving cannot disagree; `default_on` depends on the loaded model, so it is not latched.
pub fn dspark_radix_active(default_on: bool) -> bool {
    static DSPARK_RADIX_ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env = DSPARK_RADIX_ENV.get_or_init(|| std::env::var("LAIATH_DSPARK_RADIX").ok());
    dspark_radix_resolve(env.as_deref(), default_on)
}

/// WP-DR4 demote gate (RT-8): while the DSpark radix predicate holds, an
/// `mtp_filled` entry is never spilled/demoted (its pool-1 blocks are the draft sub-pool, not
/// the 1-layer MTP stride the co-spill gathers); the spill hooks decline and it is evicted.
pub fn dspark_radix_declines_spill(dspark_radix_on: bool, mtp_filled: bool) -> bool {
    dspark_radix_on && mtp_filled
}

/// DSpark pool bypass (ADR-016 Change 0): the engine-wide pools are skipped only when a DSpark
/// draft is loaded, DSpark radix is off and the target is not Inkling2Loop. An Inkling2Loop
/// target keeps its own K/V on the engine backing (it has no standalone cache), so the bypass
/// never applies to it. Read at init (`skip_bypass_pools`) and per request (`radix_gate`).
pub fn dspark_pool_bypass(dspark_loaded: bool, dspark_radix_on: bool, inkling2: bool) -> bool {
    dspark_loaded && !dspark_radix_on && !inkling2
}

/// Count of live `DSpineEngineFlag` guards (one per built `DSpineSpecState`).
static DSPINE_ENGINE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// RAII guard: a DSpine engine state is alive while this value lives (C-NOCASCADE).
/// Two states alive at once keep `dspine_engine_active()` true until both drop.
pub struct DSpineEngineFlag(());

impl Default for DSpineEngineFlag {
    fn default() -> Self {
        Self::new()
    }
}

impl DSpineEngineFlag {
    pub fn new() -> Self {
        DSPINE_ENGINE_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        DSpineEngineFlag(())
    }
}

impl Drop for DSpineEngineFlag {
    fn drop(&mut self) {
        DSPINE_ENGINE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// True while any DSpine engine state is alive in this process.
pub fn dspine_engine_active() -> bool {
    DSPINE_ENGINE_COUNT.load(std::sync::atomic::Ordering::SeqCst) > 0
}

/// Pure cascade guard term: a DSpine engine decodes without the shared-prefix cascade.
pub fn dspine_cascade_allowed(dspine_engine: bool) -> bool {
    !dspine_engine
}

/// Which draft published the reuse window (one writer per process: `dspine_init_gate` refuses
/// DFlash2 + DSpine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftWindowKind {
    DFlash2,
    DSpine,
}

static DRAFT_REUSE_WINDOW: std::sync::OnceLock<(DraftWindowKind, usize)> =
    std::sync::OnceLock::new();

/// Pure rule behind [`draft_reuse_window`]: DSpine always reads its window; DFlash2 only on a
/// DFlash2-radix server.
pub(crate) fn resolve_draft_reuse_window(
    published: Option<(DraftWindowKind, usize)>,
    dflash2_radix: bool,
) -> Option<usize> {
    match published {
        Some((DraftWindowKind::DSpine, w)) => Some(w),
        Some((DraftWindowKind::DFlash2, w)) if dflash2_radix => Some(w),
        _ => None,
    }
}

/// 018-3b radix-activation follow-on: the loaded draft's (DFlash2 or DSpine) sliding
/// window `w`, published process-globally at engine init (the draft model is
/// server-global, exactly like `dflash2_radix_active`).
///
/// Read by the GDN snapshot ladder (`GpuSessionCache::capture_snapshot_at_chunk_end`)
/// so it can protect a boundary INSIDE the DFlash2 reuse horizon
/// `pos <= session_pos - (w - 1)`. Without it the ladder's tip-anchored
/// geometric eviction always drives its deepest survivor up toward `tip/2`,
/// which for prompts shorter than ~`2w` is unconditionally ABOVE the
/// `dflash2_snap_pos_matched_cap` reuse boundary — so every eligible boundary
/// is evicted before finalize and DFlash2 radix replay can never engage
/// (measured: 3023-token prompt @ chunk 512, deepest survivor 1024 vs cap 972).
///
/// `None` when no draft is loaded or it has no sliding window (or a DFlash2 draft with the radix
/// switch resolved off, see `dflash2_radix_decide`); in that case the ladder behaves exactly as before.
pub fn draft_reuse_window() -> Option<usize> {
    resolve_draft_reuse_window(DRAFT_REUSE_WINDOW.get().copied(), dflash2_radix_active())
}

/// Publish the loaded draft's sliding window. Called once, from engine init's
/// draft-load arm. Idempotent (`OnceLock`) — a second call is ignored.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn set_draft_reuse_window(kind: DraftWindowKind, w: usize) {
    let _ = DRAFT_REUSE_WINDOW.set((kind, w));
}

/// Ceiling of the DFlash2 co-batch width *default* (see the comment in the engine init that
/// resolves `dflash2_verify_cobatch_width`).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) const DFLASH2_COBATCH_WIDTH_SMART_DEFAULT_CAP: usize = 4;
/// Hard cap: an explicit `--dflash2-cobatch-width` above this is refused at init.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) const DFLASH2_COBATCH_WIDTH_HARD_CAP: usize = 8;

/// DFlash2 co-batch width: an explicit value (CLI / `LAIATH_DFLASH2_COBATCH_WIDTH`, already
/// filtered to `> 0`) wins; otherwise `min(max_concurrent, SMART_DEFAULT_CAP)`, at least 1.
/// The caller refuses a result above [`DFLASH2_COBATCH_WIDTH_HARD_CAP`].
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn dflash2_cobatch_width(explicit: Option<usize>, max_concurrent: usize) -> usize {
    explicit.unwrap_or_else(|| max_concurrent.clamp(1, DFLASH2_COBATCH_WIDTH_SMART_DEFAULT_CAP))
}

// =============================================================================
// === EngineState (δ-3 commit 4.1, ADR-1=A v0.3) ==============================
// =============================================================================

/// Process-global engine state. Built once per cdylib instance from the
/// `REngineConfig` passed to `engine_init`; shared via `Arc` across all
/// open handles for the lifetime of the cdylib (cdylibs are loaded once
/// and never unloaded — TO-14).
///
/// # Field policy (per Rule 2 acks at C4.1 plan)
///
/// - `coord` owns the underlying `BlockPool` by value (legacy
///   `KVCacheCoordinator::new(pool, ...)` shape; trade-off #2). Wrapped
///   in `Mutex` because `KVCacheCoordinator::allocate` and the pool's
///   `BlockPool::alloc` take `&mut self`.
/// - `scheduler` is `Arc<Mutex<Scheduler>>` because legacy single-thread
///   ownership becomes multi-thread shared in the cdylib world; every
///   `Scheduler::schedule_step` call needs `&mut self` (trade-off #3).
/// - `gpu`, `weights`, `mtp_*` are owned (not Arc'd) because nothing
///   else holds them; their `Drop` runs when the cdylib unloads (it
///   never does, per TO-14).
/// - `gguf_path` is stashed as a `String` so `engine_init` can reject a
///   second-call mismatch (trade-off #4).
///
/// # Construction recipe (mirrors legacy `engine_main` at
/// `crates/laiath-api/src/engine.rs:331-462`)
///
/// 1. `GgufFile::open(gguf_path)`
/// 2. `Tokenizer::from_gguf(&gguf)` — also needed once for the
///    process-wide grammar system (`laiath_grammar::install_global`).
/// 3. `GpuDevice::init()`
/// 4. `ModelWeights::load(&gguf, &gpu)` + `convert_layers_q8_to_soa(&gpu)`
/// 5. Optional `MtpHeadWeightsSoa::load(...)` + `MtpScratchBuffersQwen35Moe::alloc(...)`
/// 6. `BlockPool::with_blocks(...)` → `KVCacheCoordinator::new(pool, ...)`
/// 7. `Scheduler::new(CapacityPolicy::Conservative { reserved_ratio: 0.1 }, ...)`
///
/// # `sycl` feature gate
///
/// Without `sycl`, `GpuDevice` and `ModelWeights` don't compile (every
/// kernel API is gated). The cdylib without sycl produces stub-only
/// handles (matches the pre-C4.1 worker behavior). Trade-off #5.
#[cfg(feature = "sycl")]
pub struct EngineState {
    /// Path to the loaded GGUF — used by `engine_init` to detect a
    /// second-init with a different model and reject (trade-off #4).
    pub gguf_path: String,
    /// BPE tokenizer for chat-template + decode. Init-once read-only;
    /// the C4.2 driver thread borrows it for prompt encoding and
    /// per-token text emission. Loaded once in `from_config` so the
    /// driver doesn't pay the GGUF metadata walk per request.
    pub tokenizer: model::tokenizer::Tokenizer,
    /// SYCL queue + device handle.
    pub gpu: laiath_kernels::gpu::GpuDevice,
    /// Resident model weights.
    pub weights: model::weights::ModelWeights,
    /// Optional MTP head (SOA) — `None` when `REngineConfig::gguf_mtp_path`
    /// is `RNone`, the GGUF arch is not the Qwen-shaped MTP, or loading failed
    /// (we fall back to non-MTP decode).
    pub mtp_weights: Option<model::mtp::MtpHeadWeightsSoa>,
    /// Optional MTP scratch (SOA) — paired with `mtp_weights`.
    pub mtp_scratch: Option<model::mtp::MtpScratchBuffersQwen35Moe>,
    /// Optional Gemma 4 MTP head — `Some` iff the MTP GGUF declares
    /// `general.architecture = "gemma4_mtp"`. Mutually exclusive with
    /// `mtp_weights` (only one MTP variant per loaded model). The forward
    /// path is a separate driver — see `model::drafts::gemma4_mtp` (Phase 3).
    pub mtp_gemma4_weights: Option<model::mtp_gemma4::MtpHeadWeightsGemma4Soa>,
    /// Phase 13 — per-engine Gemma 4 MTP scratch buffers. `Some(_)` iff
    /// `mtp_gemma4_weights.is_some()`. Wrapped in a `Mutex` so the api
    /// driver thread takes it briefly per request (single MTP request at a
    /// time — same single-driver invariant as `mtp_scratch`). Bench
    /// allocates one per request; the api hoists it to the engine to avoid
    /// the per-request alloc cost on the streaming path.
    pub mtp_gemma4_scratch:
        Option<std::sync::Mutex<model::drafts::gemma4_mtp::MtpScratchBuffersGemma4>>,
    /// #668 (tasks #2/#4) — Gemma 4 MTP scratch pool for CONCURRENT
    /// speculative decode. `Some(_)` iff `mtp_gemma4_weights.is_some()` AND
    /// `MtpOperatingMode` permits (`max_concurrent >= 2`); sized to
    /// `max_concurrent`. Distinct from the single `mtp_gemma4_scratch` above,
    /// which the standalone N=1 driver (`run_mtp_speculative_gemma4`) keeps
    /// using. Parallel to the Qwen `mtp_scratch_pool` — the two are never both
    /// `Some` (one MTP variant per loaded model).
    pub mtp_gemma4_pool: Option<model::mtp_scratch_pool::MtpScratchPoolGemma4>,
    /// ADR-008 (DSpark) — optional draft weights, loaded from
    /// `REngineConfig::dspark_draft_path`. `None` unless the config set a
    /// path AND loading succeeded AND the loaded arch is dense
    /// (`ModelArch::Qwen35Dense`) AND no MTP variant is
    /// active (mutually exclusive, rejected at init — see the
    /// `ConfigUnsupported` guard below).
    pub dspark_weights: Option<model::weights_dflash::DFlashWeights>,
    /// Resolved DSpark radix state (requested: default on for MiniCPM5, `LAIATH_DSPARK_RADIX`, no MTP,
    /// draft sub-pool fits the budget). Latched at init; serving code reads this, never the env.
    pub dspark_radix_on: bool,
    /// S3 FIX1: the one engine-held Inkling DSpark draft (built at the first spec request, sized to the
    /// target's max context, `reset()` per request). `None` until then and for every other target.
    pub inkling_draft: std::sync::Mutex<Option<model::drafts::dspark_inkling::DSparkInklingDraft>>,
    /// S3p R4: the inkling2 spec path's device scratch (decode/prefill arenas, MoE scratch, tap buffer) kept
    /// between requests so each request skips ~47 device mallocs (one 232 MB). Taken at the start of a spec
    /// request, put back after a clean end. Scratch only (no KV, no conv state): the same function as a fresh
    /// allocation. Cost: ~0.3 GB of device memory stays resident between requests (peak per request unchanged).
    #[cfg(feature = "sycl")]
    pub inkling2_recycle: std::sync::Mutex<Option<model::arch::inkling2_loop::driver::Inkling2Recycle>>,
    /// Per-engine DSpark draft scratch (single-session bypass, same
    /// single-driver-thread invariant as `mtp_scratch`). `Some(_)` iff
    /// `dspark_weights.is_some()`.
    pub dspark_scratch: Option<(
        model::drafts::dflash::DFlashCtxCache,
        model::drafts::dflash::DFlashRoundScratch,
    )>,
    /// DSpark draft block size (drafted tokens per round, excl. anchor).
    /// Resolved once at init from `LAIATH_DSPARK_BLOCK_SIZE` (if set and
    /// nonzero) else the draft's own declared `block_size`; refused (not
    /// clamped) if `block_size + 1 > DSPARK_MAX_VERIFY_WIDTH`.
    pub dspark_block_size: usize,
    /// DSpark verify depth K: draft tokens verified per round (verify width
    /// `K + 1`), `1 <= K <= dspark_block_size`. Resolved at init from
    /// `LAIATH_DSPARK_VERIFY_K` (`--dspark-verify-k`; unset/0 = default 5).
    /// 0 when DSpark is not active.
    pub dspark_verify_k: usize,
    /// DSpark confidence-head survival threshold
    /// (`--dspark-confidence-threshold`, env `LAIATH_DSPARK_CONFIDENCE_THRESHOLD`).
    /// `None` (the default -- flag/env var unset) disables confidence-based
    /// verify-width truncation entirely (always verify the full drafted
    /// block), matching the reference implementation's own `spec_generate`,
    /// which never invokes the confidence head. `Some(threshold)` opts into
    /// LAIATH's own dynamic-truncation heuristic. See
    /// `spec_decode::dspark::DSparkGenerateConfig::confidence_threshold`.
    pub dspark_confidence_threshold: Option<f32>,
    /// ADR-009 (DFlash2) — optional draft weights, loaded from
    /// `REngineConfig::dflash2_draft_path`. `None` unless the config set a
    /// path AND loading succeeded AND the loaded arch is dense
    /// (`ModelArch::Qwen35Dense`) AND no MTP/DSpark variant is active
    /// (mutually exclusive, rejected at init — see the `ConfigUnsupported`
    /// guard below).
    pub dflash2_weights: Option<model::weights_dflash::DFlashWeights>,
    /// DSpine draft weights (S2: read by the spec path, i.e. the draft forward and the
    /// TG/TSV tables built at init; requests the spec path does not take run AR).
    pub dspine_weights: Option<model::weights_dspine::DSpineWeights>,
    /// DSpine spec state (S2): TG/TSV tables, verify width and the single shared scratch.
    /// `Some(_)` iff `dspine_weights.is_some()`.
    pub dspine_spec: Option<DSpineSpecState>,
    /// Qwen4Moe MTP scratch (S2 WP7): `Some(_)` iff the model carries the Qwen4Moe MTP head and
    /// `max_concurrent == 1`. Single driver thread, like `dspark_scratch`. `None` on every other arch.
    pub q4m_mtp: Option<model::mtp_qwen4moe::Qwen4MoeMtpScratchPool>,
    /// Qwen4Moe MTP batch engine (WP-S1q6): `Some(_)` iff the model carries the head and `max_concurrent > 1`
    /// (shared batch scratch + `max_concurrent` session states). Driver-thread access, no Mutex.
    pub q4m_batch: Option<model::mtp_qwen4moe::Q4mBatch>,
    /// 12-11 S2 (C-S2-BOOT): the ragged DFlash2 engine, `Some(_)` iff the model is Qwen4Moe, a DFlash2 draft is
    /// loaded and `max_concurrent > 1` (discrete or integrated GPU): one `Q4mShared` with `R_SERVE_MAX` rows and a
    /// `Q4mSessPool` of `min(max_concurrent, 4)` slots. Separate from `q4m_batch` (the iGPU MTP batch engine the
    /// scheduler reads). Driver-thread access, no Mutex.
    #[cfg(feature = "sycl")]
    pub q4m_df2: Option<model::mtp_qwen4moe::Q4mBatch>,
    /// 12-11 S2: the one paged FA pool the batched DFlash2 sessions page into (`Some(_)` iff `q4m_df2` is): the
    /// engine-wide `shared_fa_kv_backing` is skipped in DFlash2 mode and the batched verify needs one shared backing.
    #[cfg(feature = "sycl")]
    pub q4m_df2_kv: Option<model::session_cache::SharedPagedKv>,
    /// qwen4exp MTP scratch (WP-S1q5): `Some(_)` iff the trunk carries the qwen4exp-mtp head and
    /// `max_concurrent == 1`. Single driver thread. `None` on every other arch.
    #[cfg(feature = "sycl")]
    pub q4e_mtp: Option<model::mtp_qwen4exp::Qwen4ExpMtpScratch>,
    /// 018-3b Step 3a — N-way pool of `DFlashCtxCache` slots sharing one
    /// `DFlashRoundScratch`, same single-driver-thread invariant as
    /// `dspark_scratch`. Sized to `max_concurrent`. `Some(_)` iff
    /// `dflash2_weights.is_some()`. The generation bypass itself
    /// (`run_dflash2_speculative_qwen`) is still fully synchronous on the
    /// single driver thread — the scheduler round-robin that would let >1
    /// DFlash2 session genuinely interleave does not exist yet (018-3b Step
    /// 3b), so at most one handle is ever acquired at a time regardless of
    /// how many slots this pool has.
    pub dflash2_scratch: Option<model::drafts::dflash::DFlashScratchPool>,
    /// ADR-017 018-3b R9 — `DFlash2SharedScratch` hoisted to engine-init:
    /// allocated ONCE here (previously allocated fresh on every
    /// `dflash2_generate` call). Every field is per-round scratch, fully
    /// written and consumed inside a single round step (see
    /// `spec_decode/dflash2.rs`'s module doc), so one engine-owned instance
    /// is safe under the same single-driver-thread invariant as
    /// `dflash2_scratch`. `Some(_)` iff `dflash2_scratch.is_some()`.
    pub dflash2_shared_scratch: Option<crate::spec_decode::dflash2::DFlash2SharedScratch>,
    /// DFlash2 real-batching co-batch width (`--dflash2-cobatch-width` /
    /// `LAIATH_DFLASH2_COBATCH_WIDTH`; when neither is set, defaults to
    /// `min(max_concurrent, 4)`; hard cap 8 on any explicit override). Single
    /// source of truth for how many DFlash2 sessions the draft AND verify
    /// paths batch together in one dispatch group — `dflash2_scratch`'s
    /// shared `DFlashRoundScratch` is sized for exactly this many slots
    /// (see `DFlashScratchPool::new`'s `n_round_slots` param), and
    /// `state.rs`'s `step_dflash2_draft`/`step_dflash2_verify` group
    /// eligible sessions into chunks of this width. Always >= 1 (defaults
    /// to 1 when DFlash2 is inactive, i.e. a no-op single-session group).
    pub dflash2_verify_cobatch_width: usize,
    /// Qwen3.5/3.6-VL and Inkling-2 (`inkling2v`) ViT (vision-tower) weights — `None` unless a
    /// companion mmproj GGUF is loaded via `--mmproj` (optional; the
    /// engine runs text-only when absent). Loaded via
    /// `model::vit::VitWeights::load` from a separate GGUF, independent
    /// of the main model's `WeightCache` (same "companion GGUF" shape as
    /// `mtp_weights`/`mtp_gemma4_weights`).
    pub vision_weights: Option<model::vit::VitWeights>,
    /// Combined block-pool + per-request block table. Coordinator owns
    /// the pool by value (laiath-cache API shape).
    pub coord: std::sync::Arc<std::sync::Mutex<cache::KVCacheCoordinator>>,
    /// Continuous batching scheduler.
    pub scheduler:
        std::sync::Arc<std::sync::Mutex<laiath_runtime::scheduler::Scheduler>>,
    /// Phase 2.4 (ADR-2) — cross-session GDN snapshot pool. `Some(_)` iff
    /// the model has GDN layers AND `LAIATH_GDN_SNAPSHOT_SLOTS > 0`
    /// (default 16). `None` for FA-only models. Read-side sharing is via
    /// `Arc`; all mutation
    /// goes through interior `AtomicU32` refcounts + `Mutex<Vec<u32>>`
    /// free-list inside the pool itself, so the outer `Arc` does not need
    /// a `Mutex`.
    pub gdn_state_pool: Option<std::sync::Arc<model::gdn_state_pool::GdnStatePool>>,
    /// Vision prefix-cache (issue #1417 Track A) — process-level
    /// cross-request cache of ViT-forward outputs, keyed by `image_hash`.
    /// `Some(_)` whenever `--mmproj` is loaded; with `LAIATH_VIT_CACHE_IMAGES 0`
    /// it is a `Some(_)` zero-budget shell that always misses (feature-off, no
    /// retained allocation). `None` only when no `--mmproj` is present.
    /// Host-only storage — see `model::vit_output_cache` docs.
    pub vit_output_cache: Option<std::sync::Arc<model::vit_output_cache::VitOutputCache>>,
    /// NVMe offload backing store (KV + GDN, pool-redesign §6/§7/§C7). `Some(_)`
    /// iff `LAIATH_OFFLOAD_DIR` is set. Owns the async writer thread + id→object
    /// registry; the spill / disk-release hook closures on the radix tree hold
    /// an `Arc` clone. The GPU↔host transfer lives on the pools; this store does
    /// only header/verify/durability (model-agnostic NVMe I/O, §C7).
    pub offload_store: Option<std::sync::Arc<model::disk_backing::DiskBackingStore>>,
    /// Host-RAM tier (ADR `docs/architecture/adr-host-kv-tier.md` §4.4/§8
    /// Wave 4). `Some(_)` iff `PlatformKind::DiscreteVRAM` AND FA KV backing
    /// exists AND the pre-flight budget probe did not refuse construction
    /// (§5.1). `laiath-engine`'s T2 restore path (`state.rs::
    /// restore_kv_entry_from_host`) reads this directly to `fetch()` a host
    /// blob's bytes — the radix hooks installed on `coord`'s tree hold their
    /// own `Arc` clones for T1 (spill)/T3 (host-to-disk migrate)/release;
    /// this field is the ONLY way L5 (`laiath-engine`) reaches the same
    /// store for T2, since restore is driven from `state.rs`, not from a
    /// radix-side hook (mirrors `offload_store` being read directly by the
    /// disk-restore path for the identical reason).
    pub host_blob_store: Option<std::sync::Arc<model::host_blob_store::HostBlobStore>>,
    /// Phase 2.6-f (ADR-13) — backing DeviceBuffers for the shared FA KV
    /// pool. `Some(_)` iff the Paged backend is attached on `coord`. The
    /// descriptor lives in `laiath_cache::SharedBlockPool` (on `coord`);
    /// the actual device memory lives here. Kernel call sites reach it
    /// via `EngineState.shared_fa_kv_backing.as_ref()?.k_mut_ptr(rank)`.
    pub shared_fa_kv_backing: Option<std::sync::Arc<model::shared_kv_backing::SharedKvBacking>>,
    /// Phase 5 — TQ variant of FA backing. Stores packed u8 KV data.
    /// `Some(_)` iff Paged + LAIATH_KV_FORMAT=turboquant_k3v4.
    pub shared_fa_kv_backing_tq: Option<std::sync::Arc<model::shared_kv_backing::SharedKvBackingTq>>,
    /// #528 — OSCAR INT2 variant of FA backing. Stores packed INT2 KV +
    /// (scale,zero). `Some(_)` iff Paged + LAIATH_KV_FORMAT=oscar_int2.
    pub shared_fa_kv_backing_oscar: Option<std::sync::Arc<model::shared_kv_backing::SharedKvBackingOscar>>,
    /// Phase 2.6-f — paired MTP backing (ADR-12 Q1 dual-pool, index-aliased
    /// on BlockId). `Some(_)` iff Paged + model has MTP head loaded.
    pub shared_mtp_kv_backing: Option<std::sync::Arc<model::shared_kv_backing::SharedKvBacking>>,
    /// Pre-allocated per-session context length (`REngineConfig.max_ctx`).
    /// Sessions are constructed with this `max_context` so that per-session
    /// device buffers — e.g. `fa_block_tables_dev` sized for
    /// `ceil(max_ctx / page_size)` — cover any prompt up to this limit.
    /// Previously the engine driver hard-coded `4096`, which panicked in
    /// `GpuSessionCache::allocate_paged_blocks` whenever the prompt needed
    /// more than 64 blocks (observed with WL-03 8K at `--max-ctx 9000`).
    pub max_ctx: usize,
    /// MTP operating mode (Concurrent / SingleLongCtx / Disabled).
    pub mtp_mode: model::mtp_scratch_pool::MtpOperatingMode,
    /// Pool of pre-allocated MTP scratch buffers for concurrent spec-decode.
    /// `None` when MTP is disabled.
    pub mtp_scratch_pool: Option<model::mtp_scratch_pool::MtpScratchPool>,
    /// ADR-018 Change B — driver-owned pool of per-token GDN/conv rollback
    /// snapshots, shared by every verify caller (`rollback_gdn_to_committed`'s
    /// 6 callers: MTP's batched/solo verify, DFlash2, DSpark, the legacy
    /// CLI path, and a bench harness). Sized `slots = mtp_mode.pool_size()
    /// .max(1)` — MTP's co-batched verify requires one pool slot per
    /// simultaneously in-flight session (mutually exclusive with DFlash2/
    /// DSpark, which only ever hold slot 0). Always constructed; a no-op
    /// for GDN-less models (`ensure_cap` is a no-op when `n_gdn == 0`).
    pub gdn_pertok_pool: model::gdn_pertok_pool::GdnPertokPool,
    /// 2026-05-28 — Disable cross-session batching gate.
    ///
    /// When `true` (set via `LAIATH_DISABLE_CB=1` at engine init), the
    /// three N-session batching gates in `laiath-engine::state` fall
    /// through to the single-session path even when `eligible_batch.len()
    /// >= 2`. Does NOT change pool sizing, MTP mode, or VRAM budget —
    /// only the kernel-dispatch gate. Use for clean A/B "CB on vs off"
    /// comparisons at the same memory configuration as `max_concurrent`.
    pub cb_disabled: bool,
    /// 2026-05-26 — System-level decode TPS accounting.
    ///
    /// `sys_decode_active_us` is the union wall-clock spent inside any
    /// decode-class GPU call (batched_decode_n_sessions / decode_step /
    /// step_spec_verify[_batched] / step_spec_draft) on the driver
    /// thread. When N sessions ride one batched kernel call, the call's
    /// wall-clock is added ONCE here (not N times). `sys_decode_tokens`
    /// counts every emitted decode token across all sessions.
    ///
    /// `decode_tps_sys = sys_decode_tokens / (sys_decode_active_us / 1e6)`
    /// is the system throughput a chat completion can report alongside
    /// per-session `decode_tps` (which divides this slot's tokens by
    /// `decode_active_us` for that slot only — see RequestSlot
    /// `decode_active_us` doc).
    ///
    /// Atomic so a finalize on one slot can read while the driver is
    /// mid-step on another. Monotonic; never reset for the lifetime of
    /// the engine. Per-request reporting works by snapshotting
    /// (active_us, tokens) at handle_open and again at finalize, then
    /// reporting the delta.
    pub sys_decode_active_us: std::sync::atomic::AtomicU64,
    pub sys_decode_tokens: std::sync::atomic::AtomicU64,
    /// 2026-06-02 — Batched-MTP-draft AC2 wall-time aggregator.
    ///
    /// Aggregates wall-clock spent inside `step_spec_draft` (per-session
    /// path) AND `step_spec_draft_batched` (batched path, once it
    /// lands). Used for the AC2 ceiling check per
    /// `.laiath/tasks/06-01-batch-draft-mtp/lld.md` §1.
    ///
    /// Bump policy:
    /// - `step_spec_draft`: bump once per call with the call's wall.
    /// - `step_spec_draft_batched`: bump once per batched dispatch
    ///   (NOT N times — the GPU was occupied once for the whole batch).
    ///
    /// Atomic, monotonic; never reset. Pre-step-1 baseline subtracts
    /// end-of-run from start-of-run on a controlled WL-09 N=4 run.
    pub sys_mtp_draft_active_us: std::sync::atomic::AtomicU64,
    /// 2026-06-02 — Batched-MTP-draft premise-validation counters.
    ///
    /// `cb_draft_ticks_total` increments once per scheduler tick where at
    /// least one `SpecDraft` action was emitted. `cb_draft_ticks_ge_2`
    /// increments only on ticks where eligible-batch (after cancel /
    /// gpu_cache filtering) has ≥ 2 sessions in `ReadyToDraft` —
    /// i.e. ticks where batched draft would actually fire.
    ///
    /// The ratio `cb_draft_ticks_ge_2 / cb_draft_ticks_total` is the
    /// `N_eff_factor` consumed by Plan §6 bullet 3 to derive the AC2
    /// ceiling. Captured pre-step-1 on a WL-09 N=4 baseline run.
    pub cb_draft_ticks_total: std::sync::atomic::AtomicU64,
    pub cb_draft_ticks_ge_2: std::sync::atomic::AtomicU64,
    /// 2026-06-08 — NVMe backup-trigger policy. Cached at init from
    /// `LAIATH_BACKUP_TRIGGER` (default `OnHit` = status quo). Drives whether
    /// `enqueue_backup` does anything and whether the decode-tick drains the
    /// `offload_backup_queue`. See [`BackupTrigger`].
    pub backup_trigger: BackupTrigger,
    /// `Always`-mode pending offload queue: radix node token-paths enqueued at
    /// publish/finalize, drained one-per-tick by the decode dispatch and
    /// offloaded via `RadixTree::request_backup_forced` (bypasses the
    /// SpillPolicy hit gate). Bounded; drop-oldest on overflow (miss-safe — a
    /// dropped node still pressure-evict-spills later). Empty/unused in
    /// `OnHit` mode. Cap from `LAIATH_BACKUP_QUEUE_CAP` (default 256).
    pub offload_backup_queue:
        std::sync::Mutex<std::collections::VecDeque<Vec<laiath_cache::radix::TokenId>>>,
    /// Cap for `offload_backup_queue` (drop-oldest beyond this). Cached at init.
    pub backup_queue_cap: usize,
    /// Configured max concurrent sessions (`REngineConfig::max_concurrent`),
    /// cached at init. Used by the GDN reuse path to gate the mc=1 direct-
    /// restore optimization (fold restore+fork into one slot): at mc=1 a
    /// disk-restored GDN snapshot has no concurrent reader, so it can serve as
    /// the session's private live slot directly instead of being tree-recorded
    /// and forked (which needs two pool slots at the reuse peak).
    pub max_concurrent: usize,
    /// SWA window host-RAM stager (issue #1063). `Some(_)` iff
    /// `shared_fa_kv_backing.swa_window_blocks.is_some() &&
    /// offload_store.is_none()` — the resident (non-offload) SWA config that
    /// otherwise has no mechanism to reconstruct a radix-hit's SWA ring
    /// window. `None` for Qwen / homogeneous pools and for the
    /// offload-enabled config (which uses its own disk-based P7 mechanism).
    pub swa_window_stager: Option<std::sync::Arc<model::swa_snapshot::SwaWindowStager>>,
    /// Multi-card (WP7a): `Some(level-zero device indices)` iff `engine.multicard_devices` was set. Then
    /// `gpu` is a `bound_view(-1)` (no runtime), `weights` is `ModelWeights::host_meta` (no device arenas)
    /// and every device pool above is `None`; the laiath-engine driver builds the `McRuntime` from this
    /// list. `None` on the single-card path (unchanged).
    pub multicard_devices: Option<Vec<i32>>,
}

// SAFETY:
//
// `EngineState` contains `GpuDevice`, `ModelWeights`, `MtpHeadWeightsSoa`
// and `MtpScratchBuffersQwen35Moe`, which carry raw `*mut u8` / `*mut f32`
// device-side pointers and therefore do not derive `Send` + `Sync`.
// Manual impl is required for `OnceLock<Arc<EngineState>>` (process-
// global state shared across worker threads per ADR-1=A v0.3). The
// invariants below are what make this sound:
//
// 1. **SYCL queue is API-thread-safe.** The underlying `sycl::queue`
//    inside `GpuDevice` is `Send + Sync` per the SYCL 2020 spec.
//    Concurrent kernel dispatches from multiple worker threads are
//    mediated by the queue's internal command-list, not by Rust borrow
//    rules. Same pattern as `wgpu::Device`.
// 2. **ModelWeights is init-once, read-only thereafter.** All mutation
//    happens inside `from_config` (single-threaded init). After
//    `engine_init` returns `Ok(())` and `OnceLock::set` succeeds, no
//    code path mutates `ModelWeights` again — workers receive
//    `&Arc<EngineState>` and access weights via `&ModelWeights`.
// 3. **Per-field locking for mutable shared state.** `coord`
//    (KVCacheCoordinator owning BlockPool by value) and `scheduler`
//    (`Scheduler::schedule_step` takes `&mut self`) are wrapped in
//    `Arc<Mutex<...>>` at the struct field level.
// 4. **MTP weights are also init-once, read-only.** Same discipline
//    as `ModelWeights`.
// 5. **Tokenizer is also init-once, read-only.** Built in `from_config`
//    and only borrowed (`&Tokenizer`) by the C4.2 driver thread for
//    chat-template encoding and per-token decode. No interior mutation.
// 6. **The cdylib is loaded once and never unloaded** (TO-14 in
//    PRD/plan), so the static `OnceLock` outlives all references.
#[cfg(feature = "sycl")]
unsafe impl Send for EngineState {}
#[cfg(feature = "sycl")]
unsafe impl Sync for EngineState {}

/// DSpine spec-decode state held by the engine (S2): tables, verify width, shared scratch.
#[cfg(feature = "sycl")]
pub struct DSpineSpecState {
    /// Verify width (4, 8, 12 or 16).
    pub width: usize,
    pub tables: spec_decode::dspine::DSpineTables,
    pub scratch: spec_decode::dspine::DSpineScratch,
    /// One pre-allocated per-session scratch set per slot (`dspine_slot_count`, = `max_concurrent`).
    pub slots: Vec<DSpineSlotScratch>,
    /// Keeps `dspine_engine_active()` true while this state lives (declared last).
    pub engine_flag: DSpineEngineFlag,
}

/// One DSpine session slot's scratch set, allocated at engine init (S3 C-POOL): the windowed
/// tap buffer, the draft ctx cache and the per-round scratch.
#[cfg(feature = "sycl")]
pub struct DSpineSlotScratch {
    pub thc: laiath_kernels::gpu::DeviceBuffer<u16>,
    pub ctx: model::drafts::dflash::DFlashCtxCache,
    pub round: model::drafts::dspine::DSpineRoundScratch,
}

/// DSpine slot count (C-WIDTH): one slot per admittable session, never clamped.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn dspine_slot_count(max_concurrent: usize) -> usize {
    max_concurrent.max(1)
}

/// Bytes of one paged KV block of an all-full-attention bf16 model (C-KV):
/// `n_layers x 2 (K+V) x n_kv x head_dim x page_size x dtype_bytes`
/// (MiniCPM5: 42 x 2 x 2 x 128 x 64 x 2 = 2,752,512).
#[cfg(any(feature = "sycl", test))]
pub(crate) fn llama_kv_block_bytes(
    n_layers: usize,
    n_kv: usize,
    head_dim: usize,
    page_size: usize,
    dtype_bytes: usize,
) -> u64 {
    (n_layers as u64) * 2 * (n_kv as u64) * (head_dim as u64) * (page_size as u64) * (dtype_bytes as u64)
}

/// S1 one-session limit (C-CONC): llama clamps `max_concurrent` to 1. Returns the
/// effective value and, when it was lowered, the startup line to print.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn llama_clamp_concurrency(is_llama: bool, requested: usize) -> (usize, Option<String>) {
    s1_clamp_concurrency(is_llama.then_some("llama"), requested)
}

/// Arch-named form of [`llama_clamp_concurrency`]: `arch` is `Some` for an S1 one-session arch.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn s1_clamp_concurrency(arch: Option<&str>, requested: usize) -> (usize, Option<String>) {
    match arch {
        Some(a) if requested > 1 => (1, Some(format!("max_concurrent clamped to 1 (arch {a}, stage S1)"))),
        _ => (requested, None),
    }
}

/// The S1 one-session, bf16-KV-only arch name of a config (llama, muse-glimmer), else `None`.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn s1_single_session_arch(cfg: &model::config::ModelConfig) -> Option<&'static str> {
    if cfg.is_llama() {
        Some("llama")
    } else if cfg.is_muse_glimmer() {
        Some("muse-glimmer")
    } else {
        None
    }
}

/// True when the arch serves no radix prefix reuse in S1 (muse-glimmer only: its sliding-window
/// layers hold no full-length prefix state a radix hit could restore). Read by the engine's
/// `req_disable_radix` and by the `MG-CAPS` line, so both show the same value.
pub fn arch_refuses_radix(cfg: &model::config::ModelConfig) -> bool {
    arch_tag_refuses_radix(cfg.arch_tag())
}

/// [`arch_refuses_radix`] on the arch tag (pure, table-testable).
pub fn arch_tag_refuses_radix(tag: model::config::ModelArch) -> bool {
    matches!(tag, model::config::ModelArch::MuseGlimmer)
}

/// The once-per-load `MG-CAPS` capability line (radix field from [`arch_refuses_radix`]).
#[cfg(any(feature = "sycl", test))]
pub(crate) fn mg_caps_line(radix_off: bool) -> String {
    format!(
        "MG-CAPS arch=muse-glimmer radix={} cascade=off",
        if radix_off { "off" } else { "on" }
    )
}

/// S1 KV-format gate: llama prefill and decode read only the bf16 paged backing, which
/// TurboQuant (without skip layers) and OSCAR never allocate. Reject every non-bf16
/// format at init instead of failing on the first request.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn llama_kv_format_gate(is_llama: bool, fmt: laiath_cache::KvFormat) -> Result<(), String> {
    s1_kv_format_gate(is_llama.then_some("llama"), fmt)
}

/// Arch-named form of [`llama_kv_format_gate`].
#[cfg(any(feature = "sycl", test))]
pub(crate) fn s1_kv_format_gate(arch: Option<&str>, fmt: laiath_cache::KvFormat) -> Result<(), String> {
    match arch {
        Some(a) if fmt != laiath_cache::KvFormat::Bf16 => Err(format!(
            "LAIATH_KV_FORMAT={fmt:?} is not supported for arch {a} (stage S1 serves bf16 KV only)"
        )),
        _ => Ok(()),
    }
}

/// Inputs of the multi-card config check (WP7a): plain values so the check is host-testable.
#[cfg(any(feature = "sycl", test))]
pub(crate) struct McCfgInputs<'a> {
    /// Raw `engine.multicard_devices` value (`"0,1"`); `None` = key unset.
    pub devices: Option<&'a str>,
    pub arch_is_qwen4moe: bool,
    pub max_concurrent: u32,
    /// An explicit companion MTP head or a draft model (DSpark / DFlash2 / DSpine) was configured.
    pub explicit_mtp_or_spec: bool,
    /// `--priority-scheduling` is on; refused with multicard (no multicard scheduler runs with it).
    pub priority_scheduling: bool,
}

/// `engine.multicard_devices` parse plus the S1 refusal set (R16). `Ok(None)` = key unset (single-card
/// path, no other check runs). Refusals are returned as the `ConfigUnsupported` message.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn multicard_config(
    inp: &McCfgInputs<'_>,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<Vec<i32>>, String> {
    let Some(raw) = inp.devices else { return Ok(None) };
    if inp.priority_scheduling {
        return Err("priority_scheduling is not supported with engine.multicard_devices".to_string());
    }
    let parsed: Result<Vec<i32>, _> = raw.split(',').map(|s| s.trim().parse::<i32>()).collect();
    let devices = match parsed {
        Ok(d) if d.len() == 2 && d[0] >= 0 && d[1] >= 0 && d[0] != d[1] => d,
        _ => {
            return Err(format!(
                "engine.multicard_devices={raw:?} (--multicard-devices): expected exactly two distinct \
                 non-negative Level-Zero device indices such as \"0,1\" (S1 serves 2 cards)"
            ))
        }
    };
    if !inp.arch_is_qwen4moe {
        return Err("multicard mode (--multicard-devices) serves arch qwen4moe only (S1)".to_string());
    }
    if inp.max_concurrent != 1 {
        return Err(format!(
            "multicard mode (--multicard-devices) serves one session (S1): got max_concurrent={}; \
             pass --max-concurrent 1 (laiath-api defaults to 4)",
            inp.max_concurrent
        ));
    }
    if inp.explicit_mtp_or_spec {
        return Err("multicard mode (--multicard-devices) does not support MTP or speculative decode \
                    (rank files carry no nextn head); drop --gguf-mtp / the draft-model flags and pass --no-mtp"
            .to_string());
    }
    if let Some(v) = env("LAIATH_KV_FORMAT") {
        if laiath_cache::KvFormat::from_env_str(&v) != laiath_cache::KvFormat::Bf16 {
            return Err(format!(
                "multicard mode (--multicard-devices) serves bf16 KV only: LAIATH_KV_FORMAT={v} (TurboQuant/OSCAR) is refused"
            ));
        }
    }
    let on = |k: &str| env(k).is_some_and(|v| !matches!(v.trim(), "" | "0"));
    if on("LAIATH_MOE_SSD_ENABLE") || env("LAIATH_STREAM_WEIGHTS").as_deref() == Some("1") {
        return Err("multicard mode (--multicard-devices) refuses SMoE / expert offload \
                    (LAIATH_MOE_SSD_ENABLE, LAIATH_STREAM_WEIGHTS)"
            .to_string());
    }
    let dir_set = |k: &str| env(k).is_some_and(|d| !d.trim().is_empty());
    if dir_set("LAIATH_NVME_OFFLOAD_DIR") || dir_set("LAIATH_OFFLOAD_DIR") {
        return Err("multicard mode (--multicard-devices) refuses radix disk / NVMe snapshot offload \
                    (LAIATH_NVME_OFFLOAD_DIR / LAIATH_OFFLOAD_DIR)"
            .to_string());
    }
    Ok(Some(devices))
}

/// Config-level facts behind the scheduler-bypass startup lines (priority scheduling on). Plain values so
/// the predicates are host-testable; the call site in `from_config` fills them.
#[cfg(any(feature = "sycl", test))]
pub(crate) struct PrioBypassInputs {
    pub dspark_loaded: bool,
    pub inkling2_loop: bool,
    pub inkling_draft: bool,
    pub qwen4moe: bool,
    pub dflash2_loaded: bool,
    /// `LAIATH_DFLASH2_FORCE_SCHEDULER == "1"`.
    pub dflash2_force_scheduler_env: bool,
    pub gemma4: bool,
    pub g4_mtp_loaded: bool,
    pub qwen_mtp_loaded: bool,
    pub qwen_pool_present: bool,
    /// `LAIATH_MTP_SCHEDULER != "0"` (restates `dropkv_gate::scheduler_mtp_enabled`).
    pub mtp_scheduler_env: bool,
    pub max_concurrent: usize,
    pub mtp_pool_size: usize,
}

/// Names of the configurations whose requests bypass the scheduler while priority scheduling is on.
/// Config-level mirror of the per-request gates in laiath-engine (`legacy_mtp_bypass_taken`,
/// `gemma4_standalone_taken`, the DSpark / Inkling2 / DFlash2 N=1 arms of `handle_open`), which are
/// `pub(crate)` there and run per request; the startup line is per boot, so each config-level term is
/// restated here. Order: dspark, qwen4moe_dflash2_n1, inkling2_spec, gemma4_mtp_standalone, qwen_mtp_legacy.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn prio_bypass_configs(i: &PrioBypassInputs) -> Vec<&'static str> {
    let mut v = Vec::new();
    if i.dspark_loaded && !i.inkling2_loop {
        v.push("dspark");
    }
    if i.qwen4moe && i.dflash2_loaded && i.max_concurrent == 1 && !i.dflash2_force_scheduler_env {
        v.push("qwen4moe_dflash2_n1");
    }
    if i.inkling2_loop && i.inkling_draft {
        v.push("inkling2_spec");
    }
    if i.gemma4 && i.g4_mtp_loaded && i.mtp_pool_size <= 1 && i.max_concurrent <= 1 {
        v.push("gemma4_mtp_standalone");
    }
    if i.qwen_mtp_loaded && i.mtp_pool_size <= 1 && !(i.mtp_scheduler_env && i.qwen_pool_present) {
        v.push("qwen_mtp_legacy");
    }
    v
}

/// `Some((pool, max_concurrent))` when a Qwen MTP scheduler pool is smaller than `max_concurrent`: a
/// concurrent request whose deferred take finds no set ends Error where the off switch falls back to AR.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn prio_mtp_pool_short(i: &PrioBypassInputs) -> Option<(usize, usize)> {
    (i.qwen_mtp_loaded && i.mtp_scheduler_env && i.qwen_pool_present && i.mtp_pool_size < i.max_concurrent)
        .then_some((i.mtp_pool_size, i.max_concurrent))
}

/// Set by the laiath-engine driver (built with its `multicard` feature) once it can serve a 2-card
/// `EngineState`; without it a set `engine.multicard_devices` is refused ("built without the multicard feature").
#[cfg(feature = "sycl")]
static MULTICARD_RUNTIME_LINKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Called by laiath-engine under `#[cfg(feature = "multicard")]` before `EngineState::from_config`.
#[cfg(feature = "sycl")]
pub fn register_multicard_runtime() {
    MULTICARD_RUNTIME_LINKED.store(true, std::sync::atomic::Ordering::Release);
}

/// The KV pool startup line every GPU case reads (RT-1).
#[cfg(any(feature = "sycl", test))]
pub(crate) fn kv_pool_startup_line(arch: &str, blocks: usize, block_bytes: u64) -> String {
    format!(
        "[kv_pool] arch={arch} blocks={blocks} block_bytes={block_bytes} total_bytes={}",
        (blocks as u64).saturating_mul(block_bytes)
    )
}

/// Bytes of one slot's scratch set: the sum of its three buffers.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn dspine_slot_bytes(thc_bytes: u64, ctx_bytes: u64, round_bytes: u64) -> u64 {
    thc_bytes.saturating_add(ctx_bytes).saturating_add(round_bytes)
}

/// Worst-case cascade-region bytes of the DSpine slots (FIX14, t200 RT-215): every slot can be a
/// round primary and own one n-region verify scratch, so `n_slots` slots x `n_slots` regions.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn dspine_regions_bytes(n_slots: usize, region_bytes: u64) -> u64 {
    (n_slots as u64)
        .saturating_mul(n_slots as u64)
        .saturating_mul(region_bytes)
}

/// Bytes of the GDN per-token verify pool at `slots` x `m` rows: mirrors the `intended_bytes`
/// loop of `GdnPertokPool::ensure_cap` (`model/gdn_pertok_pool.rs`), per GDN layer
/// `slots x m x (bf16_state ? state_sz*2 : 0 + conv_sz*2 + f32_state ? state_sz*4 : 0)`.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn dspine_pertok_bytes(
    slots: usize,
    m: usize,
    n_gdn: usize,
    state_sz: usize,
    conv_sz: usize,
    bf16_state: bool,
    f32_state: bool,
) -> u64 {
    let per_row = (if bf16_state { state_sz as u64 * 2 } else { 0 })
        .saturating_add(conv_sz as u64 * 2)
        .saturating_add(if f32_state { state_sz as u64 * 4 } else { 0 });
    (slots as u64)
        .saturating_mul(m as u64)
        .saturating_mul(n_gdn as u64)
        .saturating_mul(per_row)
}

/// DSpine init gate, pool half (C-INITGATE): the refusal line when the KV pool plus the GDN
/// per-token pool exceed the KV budget and the operator set no `LAIATH_POOL_BLOCKS`; else `None`.
#[cfg(any(feature = "sycl", test))]
#[allow(clippy::too_many_arguments)] // pure gate fn; one scalar per gate input, called positionally
pub(crate) fn dspine_pool_gate_line(
    pool_override: bool,
    pool_bytes: u64,
    pertok_bytes: u64,
    kv_budget: u64,
    slots: usize,
    slot_bytes: u64,
    cushion: usize,
    m: usize,
) -> Option<String> {
    if pool_override || pool_bytes.saturating_add(pertok_bytes) <= kv_budget {
        return None;
    }
    Some(format!(
        "DSPINE_INIT_BUDGET slots={slots} slot_bytes={slot_bytes} budget={kv_budget} fit=0 \
         pool_bytes={pool_bytes} cushion={cushion} pertok_bytes={pertok_bytes} m={m}"
    ))
}

/// Failure modes for `EngineState::from_config`. Each variant carries
/// the underlying cause as an owned string so it can cross the FFI as
/// `EngineError { kind: EngineInitFailed, message, .. }` without a
/// `Send + Sync` borrow.
#[cfg(feature = "sycl")]
#[derive(Debug)]
pub enum EngineStateError {
    /// `GgufFile::open` failed.
    GgufOpen(String),
    /// `Tokenizer::from_gguf` failed.
    Tokenizer(String),
    /// `GpuDevice::init` failed (no SYCL device, init refused).
    GpuInit(String),
    /// `ModelWeights::load` (or `convert_layers_q8_to_soa`) failed.
    WeightsLoad(String),
    /// P4 (Gemma4 SWA per-session ring): the requested configuration is a
    /// correctness hazard the current code path does not support. Carries a
    /// human-readable explanation. Today the only case is
    /// `(is_gemma4() || is_inkling2_loop()) && max_concurrent >= 2 && offload` — the resident SWA ring
    /// is per-session-correct, but the offload spill/restore path runs inside a
    /// model-agnostic radix hook that cannot thread the spilling session's ring
    /// slot, so a >=2-session + offload combo would persist/restore the wrong
    /// session's window. Rejected loudly rather than silently corrupting.
    ConfigUnsupported(String),
}

#[cfg(feature = "sycl")]
impl std::fmt::Display for EngineStateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GgufOpen(s) => write!(f, "GgufFile::open failed: {s}"),
            Self::Tokenizer(s) => write!(f, "tokenizer load failed: {s}"),
            Self::GpuInit(s) => write!(f, "GpuDevice::init failed: {s}"),
            Self::WeightsLoad(s) => write!(f, "ModelWeights::load failed: {s}"),
            Self::ConfigUnsupported(msg) => write!(f, "unsupported configuration: {msg}"),
        }
    }
}

#[cfg(feature = "sycl")]
impl std::error::Error for EngineStateError {}

#[cfg(feature = "sycl")]
impl EngineState {
    /// Build the process-global state from `REngineConfig`. Mirrors
    /// the legacy `engine_main` construction sequence verbatim — see
    /// type-level docs for the recipe origin.
    ///
    /// MTP loading is best-effort: if either the head GGUF can't be
    /// loaded or scratch allocation fails, the engine continues with
    /// MTP disabled (matches legacy fallback at engine.rs:402-410).
    /// Read an integer knob from `REngineConfig::extras` (mirrors the
    /// per-request `extras_get_int` in `laiath-engine/src/state.rs`, which
    /// lives in a different crate and isn't importable from here).
    fn extras_get_int(extras: &abi_stable::std_types::RVec<laiath_engine_abi::RKv>, key: &str) -> Option<i64> {
        let kv = extras.iter().find(|kv| kv.key.as_str() == key)?;
        match kv.value.as_enum() {
            Ok(laiath_engine_abi::RKvVariantVariant::Int(i)) => Some(*i),
            Ok(laiath_engine_abi::RKvVariantVariant::String(s)) => s.as_str().trim().parse::<i64>().ok(),
            _ => None,
        }
    }

    /// String knob from `REngineConfig::extras` (an `Int` value is returned in its decimal form).
    fn extras_get_str(extras: &abi_stable::std_types::RVec<laiath_engine_abi::RKv>, key: &str) -> Option<String> {
        let kv = extras.iter().find(|kv| kv.key.as_str() == key)?;
        match kv.value.as_enum() {
            Ok(laiath_engine_abi::RKvVariantVariant::String(s)) => Some(s.as_str().to_owned()),
            Ok(laiath_engine_abi::RKvVariantVariant::Int(i)) => Some(i.to_string()),
            _ => None,
        }
    }

    /// 2-card `EngineState` (WP7a, R16): S1 refusals from `cfg`, then a host-only state. `gpu` is
    /// `bound_view(-1)` (no runtime, runtime calls refused), `weights` is `ModelWeights::host_meta`; the
    /// coordinator (block pool + radix tree + release hook) and the scheduler are host objects and are
    /// kept; no `GdnStatePool` / KV backing / MTP / draft state exists, so no GDN release hook is
    /// installed here (laiath-engine installs the `McRuntime` one).
    fn from_config_multicard(
        cfg: &laiath_engine_abi::REngineConfig,
        gguf_path: String,
        gguf: model::gguf::GgufFile,
        tokenizer: model::tokenizer::Tokenizer,
        raw_devices: &str,
    ) -> Result<Self, EngineStateError> {
        use std::sync::{Arc, Mutex};
        let refuse = |m: String| EngineStateError::ConfigUnsupported(m);
        if !MULTICARD_RUNTIME_LINKED.load(std::sync::atomic::Ordering::Acquire) {
            return Err(refuse(
                "engine.multicard_devices is set but this build has no multicard runtime \
                 (built without the multicard feature; rebuild laiath-engine with --features multicard)"
                    .to_string(),
            ));
        }
        let model_cfg = model::config::ModelConfig::from_gguf(&gguf)
            .map_err(|e| EngineStateError::GgufOpen(format!("{e}")))?;
        let explicit_mtp_or_spec = cfg.gguf_mtp_path.is_some()
            || cfg.dspark_draft_path.is_some()
            || cfg.dflash2_draft_path.is_some()
            || cfg.dspine_draft_path.is_some();
        let devices = multicard_config(
            &McCfgInputs {
                devices: Some(raw_devices),
                arch_is_qwen4moe: matches!(model_cfg.arch_tag(), model::config::ModelArch::Qwen4Moe),
                max_concurrent: cfg.max_concurrent,
                explicit_mtp_or_spec,
                priority_scheduling: cfg.priority_scheduling,
            },
            &|k| std::env::var(k).ok(),
        )
        .map_err(refuse)?
        .expect("devices key is set");

        let weights = model::weights::ModelWeights::host_meta(&gguf)
            .map_err(|e| EngineStateError::WeightsLoad(format!("{e}")))?;
        let gpu = laiath_kernels::gpu::GpuDevice::bound_view(-1);
        let max_ctx = cfg.max_ctx as usize;

        // Host block pool. Per-card block bytes = n_fa x (K+V 4 x stride + index row 512) x 64 tokens
        // (plan 5: 983,040 for Qwen4-35B-A3B); the KV stride is the per-card half of the KV heads.
        const PAGE: usize = 64;
        let n_fa = weights
            .layer_types
            .iter()
            .filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention))
            .count();
        let kv_stride = (weights.n_kv_heads / 2).max(1) * weights.head_dim;
        let block_bytes = n_fa * (4 * kv_stride + 512) * PAGE;
        let ctx_blocks = max_ctx.div_ceil(PAGE);
        let pool_blocks = std::env::var("LAIATH_POOL_BLOCKS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&b| b >= 64)
            .unwrap_or_else(|| (ctx_blocks * 2 + 8).max(64));
        eprintln!("KV-POOL blocks={pool_blocks} block_bytes={block_bytes} bytes={}", pool_blocks * block_bytes);
        let pool = memory::BlockPool::with_blocks(pool_blocks, block_bytes, 16);
        let backend = laiath_cache::KvCacheBackend::new(
            Arc::new(laiath_cache::SharedBlockPool::new(0, n_fa, pool_blocks, PAGE, kv_stride)),
            None,
            Arc::new(laiath_cache::radix::RadixTree::new()),
        );
        let coord = cache::KVCacheCoordinator::new(pool, weights.layer_types.clone()).with_backend(backend);
        let radix_tree = coord.radix_tree().cloned();
        let coord_arc = Arc::new(Mutex::new(coord));
        if let Some(radix_tree) = radix_tree {
            let coord_for_hook = Arc::clone(&coord_arc);
            radix_tree.set_block_release_hook(Some(Box::new(move |ids, mtp_filled| {
                if let Ok(mut guard) = coord_for_hook.lock() {
                    let pool = guard.pool_mut();
                    let releases = if mtp_filled { 2 } else { 1 };
                    for &id in ids {
                        for _ in 0..releases {
                            if let Err(e) = pool.free(id) {
                                tracing::warn!(event = "radix_block_release_err", block_id = id, error = ?e);
                                break;
                            }
                        }
                    }
                }
            })));
        }

        let mut scheduler = laiath_runtime::scheduler::Scheduler::new(
            laiath_runtime::scheduler::CapacityPolicy::Conservative { reserved_ratio: 0.1 },
            1,
        );
        scheduler.set_max_decode_latency_ms(u64::MAX / 2);
        scheduler.set_prefill_chunk_size(laiath_model::arches::default_prefill_chunk_size(&weights.config.arch));
        if let Some(n) = std::env::var("LAIATH_PREFILL_CHUNK_SIZE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0) {
            scheduler.set_prefill_chunk_size(n);
        }
        if let Some(n) = std::env::var("LAIATH_MAX_DECODE_LATENCY_MS").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&n| n > 0) {
            scheduler.set_max_decode_latency_ms(n);
        }
        if weights.config.prompt_bidirectional {
            scheduler.set_prefill_chunk_size(max_ctx);
        }
        println!("[prefill] effective prefill_chunk_size = {} (max_concurrent=1)", scheduler.prefill_chunk_size());
        eprintln!("[multicard] host-only engine state devices={devices:?} pool_blocks={pool_blocks}");

        let cb_disabled = std::env::var("LAIATH_DISABLE_CB")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
            .unwrap_or(false);
        Ok(EngineState {
            gguf_path,
            tokenizer,
            gpu,
            weights,
            mtp_weights: None,
            mtp_scratch: None,
            mtp_gemma4_weights: None,
            mtp_gemma4_scratch: None,
            mtp_gemma4_pool: None,
            dspark_weights: None,
            dspark_radix_on: false,
            inkling_draft: std::sync::Mutex::new(None),
            #[cfg(feature = "sycl")]
            inkling2_recycle: std::sync::Mutex::new(None),
            dspark_scratch: None,
            dspark_block_size: 0,
            dspark_verify_k: 0,
            dspark_confidence_threshold: None,
            dflash2_weights: None,
            dspine_weights: None,
            dspine_spec: None,
            q4m_mtp: None,
            q4m_batch: None,
            #[cfg(feature = "sycl")]
            q4m_df2: None,
            #[cfg(feature = "sycl")]
            q4m_df2_kv: None,
            #[cfg(feature = "sycl")]
            q4e_mtp: None,
            dflash2_scratch: None,
            dflash2_shared_scratch: None,
            dflash2_verify_cobatch_width: 1,
            vision_weights: None,
            coord: coord_arc,
            scheduler: Arc::new(Mutex::new(scheduler)),
            gdn_state_pool: None,
            vit_output_cache: None,
            offload_store: None,
            host_blob_store: None,
            shared_fa_kv_backing: None,
            shared_fa_kv_backing_tq: None,
            shared_fa_kv_backing_oscar: None,
            shared_mtp_kv_backing: None,
            max_ctx,
            mtp_mode: model::mtp_scratch_pool::MtpOperatingMode::Disabled,
            mtp_scratch_pool: None,
            gdn_pertok_pool: model::gdn_pertok_pool::GdnPertokPool::new(1),
            cb_disabled,
            sys_decode_active_us: std::sync::atomic::AtomicU64::new(0),
            sys_decode_tokens: std::sync::atomic::AtomicU64::new(0),
            sys_mtp_draft_active_us: std::sync::atomic::AtomicU64::new(0),
            cb_draft_ticks_total: std::sync::atomic::AtomicU64::new(0),
            cb_draft_ticks_ge_2: std::sync::atomic::AtomicU64::new(0),
            backup_trigger: BackupTrigger::OnHit,
            offload_backup_queue: std::sync::Mutex::new(std::collections::VecDeque::new()),
            backup_queue_cap: 256,
            max_concurrent: 1,
            swa_window_stager: None,
            multicard_devices: Some(devices),
        })
    }

    /// Gather the offload-policy inputs and resolve the decision (task 10-16).
    /// Offload turns on for an explicit `LAIATH_MOE_SSD_ENABLE=1`, or by default on a
    /// discrete GPU when the weights do not fit (`weights_fit == false`; the engine
    /// computes it for qwen4exp only, every other arch passes `true`).
    fn resolve_moe_offload(
        gpu: &laiath_kernels::gpu::GpuDevice,
        weights_fit: bool,
    ) -> model::moe_offload_policy::OffloadDecision {
        use model::moe_offload_policy::{parse_offload_request, resolve_offload, OffloadInputs};
        let var = |k: &str| std::env::var(k).ok();
        resolve_offload(&OffloadInputs {
            request: parse_offload_request(var("LAIATH_MOE_SSD_ENABLE").as_deref()),
            discrete: matches!(gpu.platform_kind(), laiath_kernels::gpu::PlatformKind::DiscreteVRAM),
            weights_fit,
            smoe_env: var("LAIATH_SMOE_ENABLE"),
            arena_env: var("LAIATH_SMOE_PREFILL_ARENA"),
        })
    }

    pub fn from_config(
        cfg: &laiath_engine_abi::REngineConfig,
    ) -> Result<Self, EngineStateError> {
        use std::sync::{Arc, Mutex};

        let gguf_path = cfg.gguf_path.as_str().to_owned();

        let gguf = model::gguf::GgufFile::open(&gguf_path)
            .map_err(|e| EngineStateError::GgufOpen(format!("{e}")))?;

        // Tokenizer is required: the C4.2 driver thread uses it for
        // chat-template encoding and per-token decode. Failure here is
        // fatal (unlike legacy, which only loaded a tokenizer copy for
        // the grammar system).
        let tokenizer = model::tokenizer::Tokenizer::from_gguf(&gguf)
            .map_err(|e| EngineStateError::Tokenizer(format!("{e}")))?;

        // Install the process-wide `GrammarSystem` from a SECOND tokenizer
        // copy (legacy engine.rs:342-369). Best-effort: a failure here
        // disables grammar enforcement but does NOT abort engine init —
        // mirrors the legacy fallback behavior.
        if let Ok(tok_for_grammar) = model::tokenizer::Tokenizer::from_gguf(&gguf) {
            if let Ok(system) =
                laiath_grammar::GrammarSystem::from_model_tokenizer(tok_for_grammar)
            {
                let _ = laiath_grammar::install_global(Arc::new(system));
            }
        }

        // Multi-card (WP7a): when `engine.multicard_devices` is set, refuse unsupported configs and build
        // a host-only state (no GPU runtime, no device weights); unset = this branch is skipped.
        if let Some(raw) = Self::extras_get_str(&cfg.extras, "engine.multicard_devices") {
            return Self::from_config_multicard(cfg, gguf_path, gguf, tokenizer, &raw);
        }

        // Selectable single-active-GPU support: `engine.gpu_device_index`
        // (REngineConfig extras) wins over `LAIATH_GPU` (env), which wins
        // over the SYCL default `gpu_selector_v` (-1). See
        // `laiath_kernels::gpu::GpuDevice::init_device` for the index
        // contract.
        let device_index = Self::extras_get_int(&cfg.extras, "engine.gpu_device_index")
            .and_then(|i| i32::try_from(i).ok())
            .or_else(|| std::env::var("LAIATH_GPU").ok().and_then(|s| s.trim().parse::<i32>().ok()))
            .unwrap_or(-1);
        // The serving path has no event-profiling reader (RA-8), so the main and MoE queues are
        // created without `enable_profiling` unless `LAIATH_QUEUE_PROFILING=1` opts in.
        laiath_kernels::gpu::set_queue_profiling(
            std::env::var("LAIATH_QUEUE_PROFILING").as_deref() == Ok("1"),
        );
        let gpu = laiath_kernels::gpu::GpuDevice::init_device(device_index)
            .map_err(|e| EngineStateError::GpuInit(format!("{e}")))?;
        // a DFlash2 server runs the exact qwen4moe verify kernels (Rule 9: a batched ragged row
        // equals the solo verify row); requested here, before any weight load or forward reads the knobs.
        // fail loud when a knob was already read (latched with the relaxed default).
        // Single-stream (max_concurrent 1) has no batched rows to keep bit-equal: keep the upstream verify kernels.
        #[cfg(feature = "sycl")]
        if cfg.dflash2_draft_path.is_some() && cfg.max_concurrent <= 1 {
            laiath_kernels::qwen4moe::q4m_mark_solo_relaxed_verify();
        }
        #[cfg(feature = "sycl")]
        if cfg.dflash2_draft_path.is_some() && cfg.max_concurrent > 1 {
            let latched = laiath_kernels::qwen4moe::q4m_request_exact_verify();
            if latched > 0 {
                return Err(EngineStateError::ConfigUnsupported(format!(
                    "--dflash2-draft: {latched} of the exact-verify knobs (LAIATH_Q4M_HC_MROW_DPAS, \
                     LAIATH_Q4M_MOE_ROWS_FMA, LAIATH_Q4M_MOE_IQ4_ROWS_FMA, LAIATH_Q4M_MOE_Q5K_ROWS_FMA) were read \
                     before engine start; a DFlash2 process with relaxed verify kernels breaks rule 9 (batched rows \
                     bit-equal to solo)",
                )));
            }
        }

        // ADR-007 §4.4 (N) / R1b, corrected post-implement 2026-08-17: the
        // MoE-streaming/expert-offload paths (`LAIATH_STREAM_WEIGHTS=1`,
        // `moe_ssd_enabled()`) dispatch through `moe_forward_streaming_qwen`
        // at 4 call sites (decode.rs, verify.rs x2, streaming.rs). For
        // `Qwen35Dense`, `layer.moe` is the Phase-1 placeholder
        // `MoeConfig{n_experts:1,…}` backed by `DeviceView::empty()` — a
        // one-expert routed gather over empty/null device views, not a
        // benign no-op. This must key on `arch_tag() == Qwen35Dense` (or
        // `n_experts == 1`), NOT `moe.is_none()`: the placeholder makes
        // `moe.is_none()` permanently false for this arch, so that check
        // would never fire. Refuse loudly at init instead of corrupting
        // silently mid-decode.
        // WP-S1q5: true on the Qwen4 iGPU offload arm (set where the C-POOL block tests the predicate);
        // selects `Q4M_OFFLOAD_GDN_SLOTS` as the GDN snapshot slot default below.
        #[allow(unused_mut)]
        let mut q4m_offload_gdn_arm = false;
        // C-POOL terms of the Qwen4 offload arm, carried from the early refusal to the sizing after the load.
        #[cfg(feature = "sycl")]
        struct Q4mPoolPending {
            n_layers: usize,
            mtp_on: bool,
            resident: u64,
            stage: u64,
            slot_bytes: u64,
            visible: u64,
            headroom: u64,
            ttm: Option<u64>,
            sysman: u64,
            total_experts: usize,
            env_slots: Option<usize>,
            /// Rungs in try order: (rung, FA pool bytes, kv_reserve incl. mtp_sub, mtp_sub); R0 only on the
            /// env-fraction source.
            rungs: Vec<(model::mem_budget::Q4mKvRung, u64, u64, u64)>,
            gdn_elems: usize,
            mtp_kv: u64,
            k_rows: usize,
            n_gdn: usize,
        }
        #[cfg(feature = "sycl")]
        let mut q4m_pool_pending: Option<Q4mPoolPending> = None;
        {
            // Own parse: this must run BEFORE `ModelWeights::load`, so
            // `weights.config` is not available yet. Metadata-only, no device
            // work. Named `model_cfg` to avoid shadowing the `cfg:
            // &REngineConfig` parameter.
            let model_cfg = model::config::ModelConfig::from_gguf(&gguf)
                .map_err(|e| EngineStateError::GgufOpen(format!("{e}")))?;
            // Direct field access, not the `moe()` accessor: `moe()`
            // `.expect()`s on `None`, which would panic for every
            // non-MoE model reaching this check.
            let is_dense =
                model::weights::dense_refuses_streaming(model_cfg.arch_tag(), model_cfg.moe.as_ref());
            let stream_weights = std::env::var("LAIATH_STREAM_WEIGHTS").as_deref() == Ok("1");
            // Task 10-16: resolve the offload decision ONCE here (on/off), before
            // any `moe_ssd_enabled()` reader runs; installed after store prep below.
            // weights_fit (computed for qwen4exp only; every other arch passes `true`, so
            // offload stays explicit-only as before): a dense model never reaches `no_fit`;
            // otherwise the sum of the tensor bytes over all shards + KV headroom must fit the device.
            let weights_fit = is_dense
                || !matches!(model_cfg.arch_tag(), model::config::ModelArch::Qwen4Exp)
                || {
                let mut weight_bytes: u64 = gguf
                    .tensors
                    .iter()
                    .map(|t| model::weight_util::tensor_byte_size(t) as u64)
                    .sum();
                // qwen4exp MTP head (H4, RT-12): its bytes count before the trunk load; a bad head file is the
                // D3 startup error here, before any device work.
                if std::env::var_os("LAIATH_NO_MTP").is_none() {
                    if let abi_stable::std_types::ROption::RSome(p) = cfg.gguf_mtp_path.as_ref() {
                        let head_bytes = model::arch::qwen4exp_mtp::Qwen4ExpMtpHead::bytes_for(p.as_str(), &model_cfg)
                            .map_err(|e| {
                                eprintln!("[q4e_mtp] head load failed: {e:#}");
                                EngineStateError::WeightsLoad(format!("q4e_mtp head: {e:#}"))
                            })?;
                        weight_bytes = weight_bytes.saturating_add(head_bytes);
                    }
                }
                weight_bytes.saturating_add(MOE_FIT_HEADROOM_BYTES) <= gpu.global_mem_size()
            };
            // The offload decision depends only on `gpu`, `weights_fit` and env, so it resolves before
            // the qwen4moe fit check (which must know whether the routed experts stay resident).
            let decision = Self::resolve_moe_offload(&gpu, weights_fit);
            let is_q4m = matches!(model_cfg.arch_tag(), model::config::ModelArch::Qwen4Moe);
            if is_q4m { model::utils::set_qwen4moe_active(); }
            let q4m_offload = is_q4m && decision.offload;
            let q4m_igpu = is_q4m
                && matches!(
                    gpu.platform_kind(),
                    laiath_kernels::gpu::PlatformKind::IntegratedUMA
                );
            // C-BATCH / RT-5: load-time refusals of the Qwen4Moe offload arm.
            if is_q4m {
                #[cfg(feature = "sycl")]
                let perrow = model::forward::qwen4moe_moe::verify_perrow_moe();
                #[cfg(not(feature = "sycl"))]
                let perrow = true;
                model::mem_budget::q4m_offload_load_refusal(q4m_offload, cfg.max_concurrent as usize, perrow)
                    .map_err(EngineStateError::ConfigUnsupported)?;
            }
            // S1 WP3 (D13): qwen4moe on an iGPU keeps every non-PLE tensor resident in
            // GPU-visible memory; fail loudly before `ModelWeights::load` when it cannot fit.
            // With offload the fit check runs after store prep (it needs the store's slot size).
            if q4m_igpu {
                // PLE source per C-SEL: a bad LAIATH_QWEN4MOE_PLE_SOURCE value is a load error here.
                model::weights_qwen4moe::select_ple_source(
                    gpu.platform_kind(),
                    std::env::var("LAIATH_QWEN4MOE_PLE_SOURCE").ok().as_deref(),
                )
                .map_err(EngineStateError::ConfigUnsupported)?;
                if !q4m_offload {
                    // The PLE table is host-only for both sources (SSD reader or file mmap).
                    let needed = model::mem_budget::qwen4moe_resident_bytes(&gguf.tensors);
                    let line = model::mem_budget::igpu_fit_check(
                        needed,
                        model::expert_tiers::read_ttm_limit_bytes(),
                        gpu.global_mem_size(),
                    )
                    .map_err(EngineStateError::ConfigUnsupported)?;
                    eprintln!("{line}");
                }
            }
            // WP-S1q6 (C-REFUSE (1)): the Qwen4Moe MTP batch engine serves at most `Q4M_BATCH_SESS_MAX` sessions;
            // more is refused before the weights load (no serial overflow path exists).
            // the batch engine (and this refusal) is the PTL iGPU's only.
            #[cfg(feature = "sycl")]
            if matches!(model_cfg.arch_tag(), model::config::ModelArch::Qwen4Moe)
                && model_cfg.mtp_block_idx.is_some()
                && std::env::var_os("LAIATH_NO_MTP").is_none()
                && cfg.max_concurrent as usize > model::mtp_qwen4moe::Q4M_BATCH_SESS_MAX
                && laiath_kernels::gpu::q4m_igpu_batch_kernels()
            {
                let msg = format!(
                    "[q4m_batch] refuse max_concurrent={} reason=sess_cap need=0 kv_budget=0: \
                     --max-concurrent must be <= {} with the Qwen4Moe MTP head, or set LAIATH_NO_MTP=1",
                    cfg.max_concurrent, model::mtp_qwen4moe::Q4M_BATCH_SESS_MAX
                );
                eprintln!("{msg}");
                return Err(EngineStateError::ConfigUnsupported(msg));
            }
            // S1 quality WP3 (D1/D22/D25): MiniCPM5 expert offload is its own arm. The generic
            // offload decision is forced all-off so no generic reader sees `offload`.
            let is_mc5 = matches!(model_cfg.arch_tag(), model::config::ModelArch::MiniCpm5);
            let mc5_dir = model::expert_ssd_store::resolve_mc5_offload(
                is_mc5,
                std::env::var("LAIATH_MOE_SSD_ENABLE").ok().as_deref(),
                std::env::var("LAIATH_MOE_SSD_STORE_DIR").ok().as_deref(),
            )
            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
            if mc5_dir.is_some() {
                model::expert_ssd_store::install_mc5_offload(true)
                    .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
            }
            let decision = model::expert_ssd_store::generic_decision_under_mc5(decision, mc5_dir.is_some());
            let ssd_offload = decision.offload;
            if is_dense && (stream_weights || ssd_offload) {
                return Err(EngineStateError::ConfigUnsupported(format!(
                    "dense-FFN arch ({}) does not support MoE-streaming/\
                     expert-offload ({}{}{}): dense layers have no real \
                     experts, and the placeholder MoeConfig would \
                     route through moe_forward_streaming_qwen over empty \
                     device views, corrupting output silently. Unset \
                     LAIATH_STREAM_WEIGHTS and LAIATH_MOE_SSD_ENABLE for this \
                     model (or drop `--ssd-moe-enable`).",
                    match model_cfg.arch_tag() {
                        model::config::ModelArch::Llama => "Llama",
                        model::config::ModelArch::Qwen35Dense => "Qwen35Dense",
                        _ => "single-expert MoeConfig",
                    },
                    if stream_weights { "LAIATH_STREAM_WEIGHTS=1" } else { "" },
                    if stream_weights && ssd_offload { " + " } else { "" },
                    if ssd_offload { "LAIATH_MOE_SSD_ENABLE=1" } else { "" },
                )));
            }
            // WP2c (RT-30/RT-46): Inkling2Loop never takes the generic Qwen streaming / offload
            // path; refuse before store preparation, offload-decision install and any weight load.
            if model::weights::arch_refuses_generic_streaming(model_cfg.arch_tag())
                && (stream_weights || ssd_offload)
            {
                return Err(EngineStateError::ConfigUnsupported(format!(
                    "inkling2_loop: the generic MoE-streaming/expert-offload path is not supported ({}{}{}); \
                     unset it for this model, this arch offloads experts with --expert-resident-gib",
                    if stream_weights { "LAIATH_STREAM_WEIGHTS=1" } else { "" },
                    if stream_weights && ssd_offload { " + " } else { "" },
                    if ssd_offload { "LAIATH_MOE_SSD_ENABLE=1 / --ssd-moe-enable" } else { "" },
                )));
            }

            // Store preparation (moved before `ModelWeights::load`, plan §2.2 step 4).
            // The STREAM_WEIGHTS path converts inside preload_weights(); skip here.
            // qwen4exp (split GGUF) builds no store: the tiered pool reads the shard mmaps (WP8c, plan §6.1 (c)).
            let n_experts = model_cfg.moe.as_ref().map(|m| m.n_experts).unwrap_or(0);
            if let Some(dir) = mc5_dir.as_ref().filter(|_| n_experts > 0) {
                // D22: AoS Q3_K store at the explicit dir (convert_if_needed is idempotent for it).
                let weight_cache = model::weights::WeightCache::load(&gguf)
                    .map_err(|e| EngineStateError::WeightsLoad(format!("weight cache: {e}")))?;
                model::expert_ssd_store::convert_if_needed(dir, &gguf, &weight_cache, model_cfg.n_layers, n_experts)
                    .map_err(|e| EngineStateError::WeightsLoad(format!("convert_if_needed: {e}")))?;
            }
            let shard_cold = matches!(model_cfg.arch_tag(), model::config::ModelArch::Qwen4Exp);
            if decision.offload && n_experts > 0 && !stream_weights && !shard_cold {
                let store_dir = model::expert_ssd_store::moe_ssd_store_dir(std::path::Path::new(&gguf_path));
                // RT-14 / FIX1: conversion serialized by <dir>/.laiath_convert.lock (a waiter then
                // takes the "already converted, skipping" path); a store Ready under the lock is
                // never cleaned; a lock-wait timeout is an error.
                let (n_layers, gguf_ref) = (model_cfg.n_layers, &gguf);
                let prep = model::expert_ssd_store::prepare_store_serialized(
                    &store_dir,
                    || model::expert_ssd_store::store_ready(&store_dir, gguf_ref, n_layers, n_experts),
                    || {
                        let need = model::expert_ssd_store::store_need_bytes(gguf_ref, n_layers, n_experts);
                        eprintln!(
                            "[smoe] first-run: building SSD expert store at {} (~{:.1} GiB, est ~{} min, one-time)",
                            store_dir.display(),
                            need as f64 / (1u64 << 30) as f64,
                            (need / (150u64 << 20)).div_ceil(60).max(1),
                        );
                    },
                    || {
                        let weight_cache = model::weights::WeightCache::load(gguf_ref)
                            .map_err(|e| format!("weight cache: {e}"))?;
                        model::expert_ssd_store::convert_if_needed(&store_dir, gguf_ref, &weight_cache, n_layers, n_experts)
                            .map_err(|e| format!("convert_if_needed: {e}"))
                    },
                    std::time::Duration::from_secs(1),
                    std::time::Duration::from_secs(30 * 60),
                );
                if let Err(msg) = prep {
                    return Err(EngineStateError::WeightsLoad(msg));
                }
            }
            // Qwen4Moe offload on an iGPU: the fit check counts the offload resident set, and the pool is
            // sized from the remaining budget (C-POOL, plan section 7). The store exists here (slot size).
            #[cfg(feature = "sycl")]
            if q4m_offload && q4m_igpu && n_experts > 0 && !stream_weights {
                use model::mem_budget as mb;
                q4m_offload_gdn_arm = true;
                let store_dir = model::expert_ssd_store::moe_ssd_store_dir(std::path::Path::new(&gguf_path));
                let n_layers = model_cfg.n_layers;
                let mtp_on = std::env::var_os("LAIATH_NO_MTP").is_none() && model_cfg.mtp_block_idx.is_some();
                let resident = mb::qwen4moe_offload_resident_bytes(&gguf.tensors, n_layers, mtp_on);
                let stage = mb::qwen4moe_offload_stage_bytes(&gguf.tensors, n_layers);
                let slot_bytes = model::expert_host_pool::store_slot_bytes(&store_dir, n_layers) as u64;
                // kv_reserve: FA KV pool + GDN snapshot pool + MTP KV + per-row verify snapshot sets.
                // The PLE conv elems of the MTP `gate_bytes` need `ple_params` (known only after load):
                // they stay inside the headroom.
                let n_fa = model_cfg
                    .layer_types
                    .iter()
                    .filter(|lt| matches!(lt, model::weights::LayerType::FullAttention))
                    .count();
                let n_gdn = model_cfg
                    .layer_types
                    .iter()
                    .filter(|lt| matches!(lt, model::weights::LayerType::Gdn))
                    .count();
                let fa_blocks = cfg.max_ctx.div_ceil(64);
                let gdn_elems = if n_gdn == 0 {
                    0usize
                } else {
                    let g = model_cfg.gdn();
                    g.state_size() + g.qkv_dim() * (g.conv_kernel - 1)
                };
                let (mtp_kv, k_rows) = if mtp_on {
                    (model::mtp_qwen4moe::Qwen4MoeMtpKv::bytes_for(cfg.max_ctx as usize), parse_k())
                } else {
                    (0, 0)
                };
                // KV-side rungs (plan.md 22.8): R0 = today's values, R1 = cushion 1 + GDN 5 as the sizing fallback.
                // The MTP sub-pool backing (RT-112) is counted in every rung (plan.md 22.9).
                let mut rung_list = mb::q4m_offload_rungs(
                    std::env::var("LAIATH_POOL_CUSHION").ok().and_then(|s| s.parse::<usize>().ok()),
                    std::env::var("LAIATH_GDN_SNAPSHOT_SLOTS").ok().and_then(|s| s.parse::<u32>().ok()),
                );
                let mut rungs: Vec<(mb::Q4mKvRung, u64, u64, u64)> = Vec::with_capacity(rung_list.len());
                for mut rung in rung_list.drain(..) {
                    if n_gdn == 0 {
                        rung.gdn_slots = 0;
                    }
                    let blocks = kv_pool_lower_blocks(cfg.max_concurrent as usize, fa_blocks as usize, rung.cushion);
                    let fa_pool = (blocks as u64)
                        .saturating_mul(model::arch::qwen4moe_kv::block_bytes(64, n_fa) as u64);
                    let mtp_sub = if mtp_on {
                        mb::q4m_mtp_sub_pool_bytes(
                            blocks,
                            64,
                            model::mtp_qwen4moe::KV_STRIDE,
                            model::arch::qwen4moe_kv::idx_pool_elems(1, 64),
                        )
                    } else {
                        0
                    };
                    let kv_reserve =
                        mb::q4m_offload_kv_reserve(fa_pool, n_gdn, rung.gdn_slots, gdn_elems, mtp_kv, k_rows)
                            .saturating_add(mtp_sub);
                    rungs.push((rung, fa_pool, kv_reserve, mtp_sub));
                }
                let headroom = laiath_diag::diag_env!("LAIATH_Q4M_OFFLOAD_HEADROOM_MB")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .map_or(1024u64 << 20, |mb| mb << 20);
                let sysman = gpu.global_mem_size();
                let ttm = model::expert_tiers::read_ttm_limit_bytes();
                let visible = ttm.map_or(sysman, |t| t.min(sysman));
                let total_experts = n_layers * n_experts;
                // Early refusal with work = 0 (the work probe needs the loaded weights); the pool is sized
                // after the load, once the work term is known (`q4m_pool_pending` below, RT-97 / RT-102).
                let env_slots = if std::env::var_os("LAIATH_MOE_SSD_POOL_FRACTION").is_some() {
                    let f = model::expert_ssd_store::moe_ssd_pool_fraction();
                    Some(((total_experts as f64 * f).floor() as usize).max(1))
                } else {
                    None
                };
                if env_slots.is_some() {
                    rungs.truncate(1);
                }
                // Early refusal: the first rung whose slots are Ok at work 0; none = the Err of the last rung.
                let mut early: Option<(usize, u64)> = None;
                let mut early_err: Option<String> = None;
                for &(_, _, kvr, _) in &rungs {
                    match mb::q4m_offload_pool_slots(visible, resident, stage, kvr, 0, headroom, slot_bytes) {
                        Ok(n) => {
                            early = Some((n, kvr));
                            break;
                        }
                        Err(e) => early_err = Some(e),
                    }
                }
                let (early_slots, kv_reserve) = match (env_slots, early) {
                    (Some(n), _) => (n, rungs[0].2),
                    (None, Some(x)) => x,
                    (None, None) => {
                        return Err(EngineStateError::ConfigUnsupported(
                            early_err.unwrap_or_else(|| "no kv rung".to_string()),
                        ))
                    }
                };
                let needed = resident
                    .saturating_add(stage)
                    .saturating_add((early_slots as u64).saturating_mul(slot_bytes))
                    .saturating_add(kv_reserve)
                    .saturating_add(headroom);
                if env_slots.is_some() {
                    // RT-102: the env fraction has no slot refusal, so the fit check (work = 0) runs before the load.
                    mb::igpu_fit_check(needed, ttm, sysman).map_err(EngineStateError::ConfigUnsupported)?;
                }
                q4m_pool_pending = Some(Q4mPoolPending {
                    n_layers, mtp_on, resident, stage, slot_bytes, visible, headroom, ttm, sysman,
                    total_experts, env_slots, rungs, gdn_elems, mtp_kv, k_rows, n_gdn,
                });
            }
            model::expert_ssd_store::install_offload_decision(decision)
                .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
            eprintln!("{}", model::moe_offload_policy::format_resolved_line(&decision));
            if q4m_offload && q4m_igpu && n_experts > 0 && !stream_weights {
                // C-LOG: the decision is installed, so `legacy_smoe_enabled()` is valid here.
                eprintln!(
                    "[q4m_offload] smoe substitution={} alpha={:.2} rule=top16-row flag=LAIATH_SMOE_ENABLE",
                    model::expert_ssd_store::legacy_smoe_enabled() as u8,
                    model::expert_host_pool::TABLE_SMOE_MAX_ALPHA
                );
            }
        }

        // LAIATH_STREAM_WEIGHTS=1: load via the streaming/offload path
        // (load_global + cache_all_layers) instead of all-resident `load`.
        // Required for models larger than the device-USM cap (e.g. 22.6 GB
        // Qwen3.6-35B-A3B on the ~16.4 GB Arc B390), where `load` OOMs.
        // cache_all_layers caches what fits and offloads the rest on demand;
        // load_layer builds the per-layer SOA shadows so decode runs correctly.
        let mut weights = if std::env::var("LAIATH_STREAM_WEIGHTS").as_deref() == Ok("1") {
            let mut w = model::weights::ModelWeights::load_global(&gguf, &gpu)
                .map_err(|e| EngineStateError::WeightsLoad(format!("{e}")))?;
            w.preload_weights()
                .map_err(|e| EngineStateError::WeightsLoad(format!("{e}")))?;
            w.cache_all_layers(&gpu)
                .map_err(|e| EngineStateError::WeightsLoad(format!("{e}")))?;
            w
        } else {
            model::weights::ModelWeights::load(&gguf, &gpu)
                .map_err(|e| EngineStateError::WeightsLoad(format!("{e}")))?
        };
        weights
            .convert_layers_q8_to_soa(&gpu)
            .map_err(|e| EngineStateError::WeightsLoad(format!("{e}")))?;

        // bf16-prefill: pre-reserve the prefill-GEMM staging + oneDNN
        // user-scratchpad arenas ONCE here — AFTER weights load (so dims are
        // known) but BEFORE any prefill alloc_soa runs (alloc_soa is lazy at
        // first prefill). This must precede the bf16-donor shrink (FADONOR);
        // otherwise the mid-prefill free-then-bigger-realloc of g_pgq_scratch
        // fails under the post-shrink USM fragmentation
        // (UR_RESULT_ERROR_OUT_OF_RESOURCES → 503). Grow-only + reused, so a
        // generous over-reserve is safe. Gated on the bf16 prefill path so the
        // f32 default path is byte-identical (no reserve).
        #[cfg(feature = "sycl")]
        if std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0") {
            // Largest dense prefill GEMM staging at M=4096 (chunk):
            //   weight-dequant   ~ N_max * K_max / 2   (4-bit packed weights)
            //   scale-transpose  ~ (K_max/32) * N_max * 2
            //   input-stage      ~ M * K_max * 2        (f32-in bf16 staging)
            // Bound N_max/K_max by the widest projection dims and over-reserve.
            let m_chunk: usize = std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
                .ok().and_then(|s| s.parse().ok()).unwrap_or(4096);
            let h = weights.hidden_size;
            let inter = weights.intermediate_size;
            let gdn_qkv = weights.config.gdn.as_ref().map(|g| g.qkv_dim()).unwrap_or(0);
            // Widest input (K) and output (N) across all M=4096 dense GEMMs:
            // qkv proj (N=qkv_dim, K=h), MoE gate/up (N=inter, K=h), MoE down
            // (N=h, K=inter), FA/GDN o_proj (N=h, K=o_dim<=inter). Use maxima.
            // Widest N is the qkv projection (qkv_dim=8192); MoE inter/down and
            // FA/GDN o_proj are all ≤ that. The prior `h*8` was 2× over-provision.
            let n_max = gdn_qkv.max(inter).max(h * 4); // h*4 covers FA o_dim envelope
            let k_max = h.max(inter);
            let (weight_bytes, scale_bytes) = if weights.output_dtype == 143 {
                // PTQ1_0 (K2 Q3, RT-48): s8 weights + one f16 scale per 128 K per row.
                (n_max.saturating_mul(k_max),
                 (k_max / 128 + 1).saturating_mul(n_max) * 2)
            } else {
                (n_max.saturating_mul(k_max) / 2,                  // 4-bit packed
                 (k_max / 32 + 1).saturating_mul(n_max) * 2)
            };
            let input_bytes  = m_chunk.saturating_mul(k_max) * 2;   // bf16 staged input
            // 1.5× head-room (was 2×): enough to absorb shape variance without
            // mid-run realloc (which would re-fragment the heap), but tighter so
            // the persistent reserve doesn't inflate the `other` activation tag.
            let main_staging = (weight_bytes + scale_bytes + input_bytes + 4096) * 3 / 2;
            // qwen4exp only: the grain GEMM entries (pgq_grain_layout in prefill_gemm_quant.cpp) stage
            // align64(N*K*2) bf16 weight + align64(max(M, G)*K*2) input + G*N*4 f32 tile + 64 per call.
            // Reserve the largest over the dense projections that reach them (FA attn_q/k/v/output, GDN
            // attn_qkv/attn_gate/ssm_out, shared-expert gate/up/down) so g_pgq_scratch never regrows
            // mid-prefill. Dtypes 20/21/23 (IQ) only when N*K*2 <= kPgqIqMaxWeightBytes (256 MiB; larger
            // ones return -4 before any scratch use); 14 and 8 have no such cap.
            let q4e_staging: usize = if matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Exp) {
                const PROJ: [&str; 10] = [
                    ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
                    ".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
                    ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
                ];
                let align64 = |x: usize| (x + 63) / 64 * 64;
                let g = model::utils::IQ_GEMM_GRAIN as usize;
                let m_rows = m_chunk.max(model::forward::qwen4exp_prefill::prefill_m_body());
                weights.gguf().tensors.iter()
                    .filter(|t| t.dims.len() == 2 && PROJ.iter().any(|p| t.name.ends_with(p)))
                    .filter_map(|t| {
                        let (k, n) = (t.dims[0] as usize, t.dims[1] as usize);
                        let wbytes = n.saturating_mul(k).saturating_mul(2);
                        match t.dtype {
                            20 | 21 | 23 if wbytes > (256usize << 20) => None,
                            20 | 21 | 23 | 14 | 8 => Some(
                                align64(wbytes)
                                    + align64(m_rows.max(g).saturating_mul(k).saturating_mul(2))
                                    + g.saturating_mul(n).saturating_mul(4)
                                    + 64,
                            ),
                            _ => None,
                        }
                    })
                    .max()
                    .unwrap_or(0)
            } else {
                0
            };
            let max_staging  = main_staging.max(q4e_staging);
            let max_dnnl    = 16 * 1024 * 1024; // 16 MB oneDNN user-scratchpad arena
            let rc = unsafe {
                laiath_kernels::onednn::laiath_pgq_scratch_reserve(max_staging, max_dnnl)
            };
            if rc != 0 {
                eprintln!("[engine] WARN: laiath_pgq_scratch_reserve(staging={max_staging}, dnnl={max_dnnl}) rc={rc} — bf16 prefill may OOM under FADONOR shrink");
            } else if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
                eprintln!("[engine] pgq scratch reserved: staging={} MB, dnnl={} MB", max_staging >> 20, max_dnnl >> 20);
            }
            // Pre-reserve the pinned H2D bounce arena so the small per-chunk
            // uploads (positions = m_chunk*4, block-tables) never need a
            // runtime-internal staging alloc on the FADONOR-fragmented device
            // heap. 2 MB covers positions (16 KB @ chunk=4096) + block-tables
            // with ample head-room; under the bounce threshold (4 MB).
            let h2d_bounce: i64 = 2 * 1024 * 1024;
            let rc_h2d = laiath_kernels::gpu::laiath_gpu_h2d_staged_reserve(h2d_bounce);
            if rc_h2d != 0 {
                eprintln!("[engine] WARN: laiath_gpu_h2d_staged_reserve({h2d_bounce}) rc={rc_h2d} — small per-chunk h2d uploads may OOM under FADONOR shrink");
            } else if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
                eprintln!("[engine] h2d pinned bounce reserved: {} KB", h2d_bounce >> 10);
            }

            // kernel/gemma4-prefill-scale-cache: prewarm the oneDNN dense
            // prefill-GEMM primitive cache (`pgq_get_or_build`) for every
            // Gemma 4 dense-projection shape × M-bucket pair, so the FIRST
            // prefill chunk at any given bucketed M is already a cache hit
            // instead of paying the ~253 ms primitive-descriptor rebuild.
            // Gated on the SAME M-bucketing toggle used by the dense
            // projections (`LAIATH_GEMMA4_PREFILL_M_BUCKET`, default ON) —
            // if bucketing is off there is no fixed bucket set to prewarm.
            // Best-effort: any single prewarm failure is logged and skipped,
            // never aborts startup (falls back to lazy warm on first use,
            // same as today).
            if weights.config.is_gemma4()
                && model::forward::gemma4::gemma4_prefill_m_bucket_enabled()
            {
                // (PgqFmt, group-size) for the dense-projection quant dtypes
                // Gemma 4 GGUFs use. dtype codes mirror `utils.rs`'s
                // `quant_matvec_batched_soa_kq` dispatch: 2=Q4_0, 8=Q8_0,
                // 12=Q4_K, 13=Q5_K, 14=Q6_K. Unrecognized dtypes are skipped
                // (prewarm is best-effort; the real call still works via its
                // existing non-oneDNN-dense or lazy-warm fallback).
                fn pgq_fmt_gs(dtype: u32) -> Option<(i32, i32)> {
                    match dtype {
                        2 => Some((1 /* PGQ_BF16_U4_SZ */, 32)),
                        8 => Some((2 /* PGQ_BF16_S8_SCALE */, 32)),
                        12 | 13 | 14 => Some((0 /* PGQ_BF16_BF16 */, 0)),
                        _ => None,
                    }
                }
                const PREFILL_M_BUCKETS: [i32; 8] =
                    [256, 512, 768, 1024, 1280, 1536, 1792, 2048];
                let mut shapes: std::collections::HashSet<(i32, i32, i32, i32)> =
                    std::collections::HashSet::new();
                for layer in weights.layers.iter() {
                    if let Some(fa) = layer.fa.as_ref() {
                        let hidden = h as i32;
                        let q_dim = (weights.n_heads * layer.head_dim) as i32;
                        let kv_dim = (layer.n_kv_heads * layer.head_dim) as i32;
                        for (dtype, k, n) in [
                            (fa.attn_q_dtype, hidden, q_dim),
                            (fa.attn_k_dtype, hidden, kv_dim),
                            (fa.attn_v_dtype, hidden, kv_dim),
                            (fa.attn_output_dtype, q_dim, hidden),
                        ] {
                            if let Some((fmt, gs)) = pgq_fmt_gs(dtype) {
                                shapes.insert((fmt, k, n, gs));
                            }
                        }
                    }
                    if let Some(mlp) = layer.dense_mlp.as_ref() {
                        let hidden = h as i32;
                        let inter = weights.config.gemma4().dense_mlp_intermediate as i32;
                        for (dtype, k, n) in [
                            (mlp.gate_dtype, hidden, inter),
                            (mlp.up_dtype, hidden, inter),
                            (mlp.down_dtype, inter, hidden),
                        ] {
                            if let Some((fmt, gs)) = pgq_fmt_gs(dtype) {
                                shapes.insert((fmt, k, n, gs));
                            }
                        }
                    }
                }
                let mut n_ok = 0usize;
                let mut n_fail = 0usize;
                for &m in PREFILL_M_BUCKETS.iter() {
                    for &(fmt, k, n, gs) in shapes.iter() {
                        let rc = unsafe {
                            laiath_kernels::onednn::laiath_pgq_prewarm(fmt, m, k, n, gs)
                        };
                        if rc == 0 { n_ok += 1; } else { n_fail += 1; }
                    }
                }
                if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() || n_fail > 0 {
                    eprintln!(
                        "[engine] gemma4 prefill M-bucket prewarm: {n_ok} ok, {n_fail} failed \
                         ({} shapes x {} buckets)",
                        shapes.len(), PREFILL_M_BUCKETS.len()
                    );
                }
            }
        }

        // C-POOL sizing of the Qwen4 offload arm (plan.md 21.1): after the weights load and the pgq staging / h2d
        // bounce reserve (which must precede any prefill alloc_soa), before the first expert-pool or GDN-pool
        // construction (the pool reads the installed fraction lazily; nothing above builds it).
        #[cfg(feature = "sycl")]
        if let Some(p) = q4m_pool_pending.take() {
            use model::mem_budget as mb;
            let max_ctx = cfg.max_ctx as usize;
            let m0 = max_ctx.min(2048);
            let mtp_rows = p.mtp_on.then_some(p.k_rows + 1);
            let probe = |m: usize| {
                model::forward::qwen4moe_prefill::q4m_offload_work(&gpu, &weights, max_ctx, m, mtp_rows)
                    .map_err(|e| EngineStateError::ConfigUnsupported(format!("qwen4moe work probe: {e}")))
            };
            // Work does not depend on the rung: probe once per m.
            let mut work_memo: std::collections::HashMap<usize, mb::Q4mWork> = std::collections::HashMap::new();
            let (rung, rung_fa_pool, kv_reserve, mtp_sub) = p.rungs[0];
            let (m_cap, work, pool_slots, source, rung, rung_fa_pool, kv_reserve, mtp_sub) = match p.env_slots {
                // Env-fraction source: no fallback (pool from env, fit check at m0, R0 only).
                Some(n) => (m0, probe(m0)?, n, "env", rung, rung_fa_pool, kv_reserve, mtp_sub),
                None => {
                    let mut probe_err: Option<EngineStateError> = None;
                    let rung_list: Vec<mb::Q4mKvRung> = p.rungs.iter().map(|r| r.0).collect();
                    let picked = mb::q4m_offload_pick_rung_mcap(&rung_list, m0, |q, m| {
                        let kvr = p.rungs[q.rung as usize].2;
                        let w = match work_memo.get(&m) {
                            Some(w) => *w,
                            None => match probe(m) {
                                Ok(w) => {
                                    work_memo.insert(m, w);
                                    w
                                }
                                Err(e) => {
                                    let msg = format!("work probe failed at m={m}: {e}");
                                    probe_err = Some(e);
                                    return Err(msg);
                                }
                            },
                        };
                        let r = mb::q4m_offload_pool_slots(
                            p.visible, p.resident, p.stage, kvr, w.total(), p.headroom, p.slot_bytes,
                        );
                        let s = match &r {
                            Ok(n) => n.to_string(),
                            Err(_) => "err".to_string(),
                        };
                        eprintln!(
                            "[q4m_offload] mcap_try m={m} work={} slots={s} rung={}",
                            w.total(),
                            q.rung
                        );
                        r
                    });
                    let (q, m, n) = match picked {
                        Ok(x) => x,
                        Err(e) => return Err(probe_err.unwrap_or(EngineStateError::ConfigUnsupported(e))),
                    };
                    let work = *work_memo.get(&m).expect("pick Ok implies a probed work");
                    if m < m0 {
                        eprintln!("[q4m_offload] mcap_fallback from={m0} to={m} slots={n}");
                    }
                    if q.rung > 0 {
                        eprintln!("[q4m_offload] rung_fallback from=0 to={} slots={n} m_cap={m}", q.rung);
                    }
                    // +0.5 keeps floor(total * fraction) == n against float rounding.
                    model::weights::install_q4m_pool_fraction((n as f64 + 0.5) / p.total_experts as f64);
                    let (_, fa, kvr, sub) = p.rungs[q.rung as usize];
                    (m, work, n, "auto", q, fa, kvr, sub)
                }
            };
            mb::install_q4m_kv_rung(rung);
            model::forward::qwen4moe_prefill::install_q4m_prefill_m(m_cap);
            model::forward::qwen4moe_prefill::Q4M_STAGE_BYTES.store(p.stage, std::sync::atomic::Ordering::Relaxed);
            let needed = p
                .resident
                .saturating_add(p.stage)
                .saturating_add((pool_slots as u64).saturating_mul(p.slot_bytes))
                .saturating_add(kv_reserve)
                .saturating_add(work.total())
                .saturating_add(p.headroom);
            let line = mb::igpu_fit_check(needed, p.ttm, p.sysman).map_err(EngineStateError::ConfigUnsupported)?;
            eprintln!("{line}");
            eprintln!(
                "[q4m_offload] layers={} mtp_resident={} resident_bytes={} stage_bytes={} \
                 pool_slots={pool_slots} slot_bytes={} visible={} headroom={} \
                 source={source} kv_reserve={} work_bytes={} m_cap={m_cap} rung={} cushion={} gdn={}",
                p.n_layers, p.mtp_on as u8, p.resident, p.stage, p.slot_bytes, p.visible, p.headroom, kv_reserve,
                work.total(), rung.rung, rung.cushion, rung.gdn_slots
            );
            eprintln!(
                "[q4m_offload] work_split m0={m0} m_cap={m_cap} scratch_pf={} verify_pf={} pf_routed={} pf_shexp={} \
                 attn_pf={} sess_gdn={} total={} rung={}",
                work.scratch_pf, work.verify_pf, work.pf_routed, work.pf_shexp, work.attn_pf, work.sess_gdn, work.total(),
                rung.rung
            );
            eprintln!(
                "[q4m_offload] kv_reserve_split fa_pool={} gdn_slots={} gdn_pool={} mtp_kv={} row_sets={} mtp_sub={}",
                rung_fa_pool,
                rung.gdn_slots,
                mb::gdn_pool_bytes(p.n_gdn, rung.gdn_slots, p.gdn_elems),
                p.mtp_kv,
                (p.k_rows as u64).saturating_mul(mb::gdn_pool_bytes(p.n_gdn, 1, p.gdn_elems)),
                mtp_sub,
            );
        }

        let layer_types = weights.layer_types.clone();
        let n_kv_heads = weights.n_kv_heads;
        let head_dim = weights.head_dim;
        let max_ctx = cfg.max_ctx as usize;
        let mut max_concurrent = cfg.max_concurrent as usize;
        // C-CONC (RT-5): llama serves one session in S1; clamp, never a startup error.
        {
            let (clamped, line) = s1_clamp_concurrency(s1_single_session_arch(&weights.config), max_concurrent);
            if let Some(line) = line {
                eprintln!("{line}");
            }
            max_concurrent = clamped;
            // MG-CAPS: once per model load, from this load path only.
            if weights.config.is_muse_glimmer() {
                eprintln!("{}", mg_caps_line(arch_refuses_radix(&weights.config)));
            }
        }

        // Load MTP head here; scratch allocation is deferred until after
        // `shared_mtp_kv_backing` is built (below) so the `MtpScratchBuffersQwen35Moe`
        // can be constructed with a paged `MtpKvBacking` when available.
        //
        // MTP arch dispatch: peek at the head GGUF's `general.architecture`
        // and route to the matching loader. The Qwen-shape (`qwen3moe`,
        // `qwen36moe`, ...) lands in `mtp_weights`; the Gemma 4 shape
        // (`gemma4_mtp`) lands in `mtp_gemma4_weights`. Exactly one is
        // populated per loaded model.
        let (mtp_weights, mtp_gemma4_weights): (
            Option<model::mtp::MtpHeadWeightsSoa>,
            Option<model::mtp_gemma4::MtpHeadWeightsGemma4Soa>,
        ) = match cfg.gguf_mtp_path.as_ref() {
            // C-MTP-OFF (companion only): a companion `--gguf-mtp` head is not Hadamard-rotated,
            // so a rotated model gets none; the embedded head loads on a rotated trunk
            // (see `model::hadamard::embedded_mtp_allowed`).
            _ if !model::hadamard::embedded_mtp_allowed(
                weights.config.hadamard.as_ref(),
                cfg.gguf_mtp_path.is_some(),
            ) => {
                tracing::info!(
                    event = "mtp_skipped_rotated_model",
                    blk_idx = ?weights.config.mtp_block_idx
                );
                eprintln!(
                    "[LAIATH] MTP head skipped: Hadamard-rotated model (MTP is not rotated; S2)"
                );
                (None, None)
            }
            // qwen4exp: the separate head GGUF (arch `qwen4exp-mtp`) lands in `weights.qwen4exp.mtp`; the shared
            // MTP slots stay empty. Every failure is a startup error (D3), never a silent run without MTP.
            abi_stable::std_types::ROption::RSome(mtp_path)
                if matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Exp) =>
            {
                if std::env::var_os("LAIATH_NO_MTP").is_some() {
                    eprintln!("[q4e_mtp] disabled reason=no_mtp_env");
                } else {
                    let fail = |cause: String| {
                        eprintln!("[q4e_mtp] head load failed: {cause}");
                        EngineStateError::WeightsLoad(format!("q4e_mtp head: {cause}"))
                    };
                    let head = model::arch::qwen4exp_mtp::Qwen4ExpMtpHead::load(
                        mtp_path.as_str(), &gpu, &weights.config,
                    )
                    .map_err(|e| fail(format!("{e:#}")))?;
                    eprintln!("{}", head.boot_line());
                    match weights.qwen4exp.as_mut() {
                        Some(g) => g.mtp = Some(head),
                        None => return Err(fail("qwen4exp globals missing on the loaded trunk".to_string())),
                    }
                }
                (None, None)
            }
            abi_stable::std_types::ROption::RSome(mtp_path) => {
                let path_str = mtp_path.as_str();
                // Every unusable draft is reported once; the engine then runs without MTP.
                let warn = |stage: &str, e: &dyn std::fmt::Display| {
                    eprintln!(
                        "[mtp] WARNING: MTP draft {path_str} not loaded ({stage}): {e:#}; running without MTP"
                    );
                };
                // Probe arch via a cheap GGUF header read. A file that does not open is not
                // passed to the Qwen loader, which parses it with the same reader.
                let is_gemma4_mtp = model::gguf::GgufFile::open(path_str)
                    .map(|g| model::mtp_gemma4::MtpHeadWeightsGemma4Soa::is_gemma4_mtp_gguf(&g));
                match is_gemma4_mtp {
                    Err(e) => {
                        warn("open", &e);
                        (None, None)
                    }
                    Ok(true) => match model::mtp_gemma4::MtpHeadWeightsGemma4Soa::load(path_str, &gpu) {
                        Ok(head) => (None, Some(head)),
                        Err(e) => {
                            warn("gemma4 load", &e);
                            (None, None)
                        }
                    },
                    Ok(false) => match model::mtp::MtpHeadWeightsSoa::load(path_str, &gpu) {
                        Ok(head) => (Some(head), None),
                        Err(e) => {
                            warn("qwen load", &e);
                            (None, None)
                        }
                    },
                }
            }
            // No separate companion file given. Fall back to the EMBEDDED
            // NextN/MTP head in the main GGUF (Qwen3.6 UD packaging, #621) when
            // present — loaded online from the already-open `gguf`, no second
            // file. This is what makes the production server do MTP on a model
            // whose head is embedded (no `-MTP.gguf` sibling needed).
            //
            // Embedded NextN is Qwen-shape only (Qwen 3.6 specific); the
            // Gemma 4 MTP slot stays None on this arm. A future Gemma 4
            // GGUF that ships an embedded MTP head would need its own probe
            // here, mirroring the RSome arch dispatch above.
            abi_stable::std_types::ROption::RNone
                if std::env::var_os("LAIATH_NO_MTP").is_some() =>
            {
                // MTP explicitly disabled by the caller (`--no-mtp`): do NOT
                // fall back to the embedded NextN head.
                if matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Moe) {
                    eprintln!("[mtp] disabled arch=qwen4moe reason=no_mtp_env");
                }
                if matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Exp) {
                    eprintln!("[q4e_mtp] disabled reason=no_mtp_env");
                }
                (None, None)
            }
            abi_stable::std_types::ROption::RNone
                if matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Moe) =>
            {
                // S2: the Qwen4Moe-owned head (`weights.qwen4moe.mtp`); the shared MTP
                // slots stay empty (C-SEP). The concurrency gate and route are WP7's.
                match weights.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref()) {
                    Some(head) => eprintln!(
                        "[mtp] enabled arch=qwen4moe head=blk{} k={}", head.blk, parse_k()),
                    None => eprintln!("[mtp] disabled arch=qwen4moe reason=no_block"),
                }
                (None, None)
            }
            abi_stable::std_types::ROption::RNone => {
                match weights.config.mtp_block_idx {
                    Some(blk_idx) => {
                        match model::mtp::MtpHeadWeightsSoa::load_embedded(
                            &gguf, &gguf_path, blk_idx, &gpu,
                        ) {
                            Ok(head) => {
                                let ffn_shape = if head.dense_ffn.is_some() { "dense" } else { "moe" };
                                tracing::info!(event = "mtp_embedded_loaded", blk_idx, ffn_shape);
                                if weights.config.hadamard.is_some() {
                                    eprintln!(
                                        "[LAIATH] MTP head loaded on Hadamard-rotated trunk (embedded)"
                                    );
                                }
                                (Some(head), None)
                            }
                            Err(e) => {
                                tracing::warn!(event = "mtp_embedded_load_failed", error = %e);
                                (None, None)
                            }
                        }
                    }
                    None => (None, None),
                }
            }
        };

        // S2 WP7: Qwen4Moe MTP scratch, allocated BEFORE the KV pool is sized below (RA-2).
        // Single session: the solo scratch. `max_concurrent > 1` (WP-S1q6): the batch engine (`q4m_batch`: shared
        // scratch + session pool) instead; a refusal there is loud and exits (C-REFUSE), never a silent AR fallback.
        #[cfg(feature = "sycl")]
        let q4m_head_present: bool = matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Moe)
            && weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some());
        // the MTP batch engine runs on the PTL iGPU only. Every other device (the B70 dGPU)
        // keeps main's boot exactly: one MTP scratch set per concurrent session and the scheduler MTP route at
        // max_concurrent > 1, an allocation failure falling back to AR.
        #[cfg(feature = "sycl")]
        let q4m_igpu_batch: bool = laiath_kernels::gpu::q4m_igpu_batch_kernels();
        // Merge of main (WP3 pool type): the solo loop takes set 0 of a one-set pool. At max_concurrent > 1 on the
        // iGPU the MTP batch engine below serves every MTP row, so main's per-session sets are not allocated.
        #[cfg(feature = "sycl")]
        let q4m_mtp: Option<model::mtp_qwen4moe::Qwen4MoeMtpScratchPool> = if q4m_head_present
            && (max_concurrent == 1 || !q4m_igpu_batch)
        {
            // WP3 (D19): one set per concurrent session (n_sets = max_concurrent, not capped; 1 on the iGPU here).
            match model::mtp_qwen4moe::Qwen4MoeMtpScratchPool::new(&gpu, &weights, max_ctx, max_concurrent.max(1)) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("[mtp] disabled arch=qwen4moe reason=scratch_alloc err={e}");
                    None
                }
            }
        } else {
            None
        };
        #[cfg(feature = "sycl")]
        let q4m_batch: Option<model::mtp_qwen4moe::Q4mBatch> = if q4m_head_present && max_concurrent > 1 && q4m_igpu_batch {
            if max_concurrent > model::mtp_qwen4moe::Q4M_BATCH_SESS_MAX {
                let msg = format!(
                    "[q4m_batch] refuse max_concurrent={max_concurrent} reason=sess_cap need=0 kv_budget=0: \
                     --max-concurrent must be <= {}",
                    model::mtp_qwen4moe::Q4M_BATCH_SESS_MAX
                );
                eprintln!("{msg}");
                return Err(EngineStateError::ConfigUnsupported(msg));
            }
            match model::mtp_qwen4moe::Q4mBatch::new(
                &gpu, &weights, max_concurrent, max_ctx, model::mtp_qwen4moe::Q4M_BATCH_ROWS_MAX,
            ) {
                Ok(b) => {
                    eprintln!(
                        "[q4m_batch] enabled max_sessions={max_concurrent} rows_max={} k={}",
                        model::mtp_qwen4moe::Q4M_BATCH_ROWS_MAX,
                        parse_k()
                    );
                    Some(b)
                }
                Err(e) => {
                    let msg = format!(
                        "[q4m_batch] refuse max_concurrent={max_concurrent} reason=config need=0 kv_budget=0: {e}"
                    );
                    eprintln!("{msg}");
                    return Err(EngineStateError::ConfigUnsupported(msg));
                }
            }
        } else {
            None
        };

        // qwen4exp MTP scratch (S1 WP-S1q5), built before the KV pool is sized: single session only. `new` holds no
        // device memory (the head KV / snapshot / verify scratch allocate at the first MTP request), so its bytes are
        // the `mtp` term of `kv_fit` below and an alloc failure surfaces as a per-request `q4e_mtp:` error.
        #[cfg(feature = "sycl")]
        let q4e_mtp: Option<model::mtp_qwen4exp::Qwen4ExpMtpScratch> =
            if matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Exp)
                && weights.qwen4exp.as_ref().is_some_and(|g| g.mtp.is_some())
            {
                if max_concurrent != 1 {
                    eprintln!("[q4e_mtp] disabled reason=concurrency");
                    None
                } else {
                    eprintln!("[q4e_mtp] enabled head=qwen4exp-mtp k={}", parse_k());
                    Some(model::mtp_qwen4exp::Qwen4ExpMtpScratch::new())
                }
            } else {
                None
            };

        // KV format, read once here (hoisted above the DSpark arm) so every
        // `dspine_init_gate` caller can pass `tq_kv` (Q-A5); the TQ-mode block
        // further down reads this same local.
        let tq_kv_format = std::env::var("LAIATH_KV_FORMAT")
            .map(|v| laiath_cache::KvFormat::from_env_str(&v))
            .unwrap_or(laiath_cache::KvFormat::Bf16);
        s1_kv_format_gate(s1_single_session_arch(&weights.config), tq_kv_format)
            .map_err(EngineStateError::ConfigUnsupported)?;

        // ADR-008 (DSpark) — optional draft model. Mutually exclusive with
        // MTP (any variant) and only supported on the Qwen35 dense/MoE
        // arches (see `dspark_init_decision`); under MiniCPM5 expert offload the
        // offload arm serves verify rows through the slot pool (moe_qwen.rs
        // `mc5_offload_split`). Refused loudly at init, at
        // the same site ADR-007 §4.4 established for its own config
        // guards (the `is_gemma4() && ... ConfigUnsupported` block
        // above/below).
        let (dspark_weights, dspark_scratch, dspark_block_size): (
            Option<model::weights_dflash::DFlashWeights>,
            Option<(
                model::drafts::dflash::DFlashCtxCache,
                model::drafts::dflash::DFlashRoundScratch,
            )>,
            usize,
        ) = match cfg.dspark_draft_path.as_ref() {
            abi_stable::std_types::ROption::RSome(draft_path) => {
                if cfg.dspine_draft_path.is_some() {
                    model::config::dspine_init_gate(
                        mtp_weights.is_some() || mtp_gemma4_weights.is_some(),
                        false,
                        true,
                        matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen35Dense),
                        tq_kv_format.is_turboquant(),
                    )
                    .map_err(EngineStateError::ConfigUnsupported)?;
                    model::config::dspine_verify_ctx_gate(
                        spec_decode::dspine_ref::dspine_width(cfg.dspine_width).unwrap_or(16),
                        max_ctx, weights.n_heads, weights.n_kv_heads, weights.head_dim,
                    )
                    .map_err(EngineStateError::ConfigUnsupported)?;
                }
                let effective_mc = model::config::dspark_init_decision(
                    weights.config.arch_tag(),
                    mtp_weights.is_some() || mtp_gemma4_weights.is_some(),
                    cfg.dflash2_draft_path.is_some(),
                    // block size is checked below once the draft is loaded;
                    // 0 passes the width budget here.
                    0,
                    max_concurrent,
                )
                .map_err(EngineStateError::ConfigUnsupported)?;
                if max_concurrent > effective_mc {
                    eprintln!(
                        "[dspark] warning: --max-concurrent {max_concurrent} clamped to \
                         {effective_mc} (DSpark is single-session)"
                    );
                    max_concurrent = effective_mc;
                }
                let dw = model::weights_dflash::DFlashWeights::load(
                    draft_path.as_str(), weights.vocab_size, &gpu,
                )
                .map_err(|e| EngineStateError::ConfigUnsupported(format!(
                    "--dspark-draft ({}) failed to load: {e}", draft_path.as_str(),
                )))?;
                // `LAIATH_DSPARK_BLOCK_SIZE` (if set and nonzero) overrides the
                // draft's own declared `block_size` — see `laiath-api.rs`'s
                // `--dspark-block-size`.
                let requested_block_size = std::env::var("LAIATH_DSPARK_BLOCK_SIZE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(dw.block_size);
                model::config::dspark_init_decision(
                    weights.config.arch_tag(),
                    false,
                    false,
                    requested_block_size,
                    effective_mc,
                )
                .map_err(EngineStateError::ConfigUnsupported)?;
                let max_q_len = requested_block_size + 1;
                // Ctx-ingest slab = the prefill chunk size, resolved exactly
                // like DFlash2's `dflash2_chunk_t` below (env override, else
                // per-arch default) — NOT max_ctx: at --max-ctx 37888 a
                // max_ctx slab costs ~1.2 GB that the first verify round's
                // GDN per-token pool then cannot get (V17).
                let dspark_chunk_t: usize = std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or_else(|| {
                        laiath_model::arches::default_prefill_chunk_size(&weights.config.arch)
                    });
                let scratch = model::drafts::dflash::DFlashRoundScratch::alloc_f32_thc_chunked(
                    &dw, max_q_len, max_ctx, dspark_chunk_t, &gpu,
                )
                .map_err(|e| EngineStateError::ConfigUnsupported(format!(
                    "--dspark-draft ({}) scratch alloc failed: {e}", draft_path.as_str(),
                )))?;
                let (explicit_rope, resident_mb) = model::weights_dflash::dspark_gguf_init_facts(
                    std::path::Path::new(draft_path.as_str()),
                )
                .unwrap_or((None, 0.0));
                let confidence_threshold = std::env::var("LAIATH_DSPARK_CONFIDENCE_THRESHOLD")
                    .ok()
                    .and_then(|v| v.parse::<f32>().ok())
                    .map_or_else(|| "off".to_string(), |t| t.to_string());
                // `eprintln!`, not `tracing`: tracing does not cross the cdylib boundary.
                eprintln!(
                    "[dspark] init: rope_dim={} rope_dim_source={} tap_layers={:?} \
                     block_size={} draft_block_size={} verify_width={} \
                     confidence_threshold={} max_concurrent={} resident_mb={:.1} \
                     markov={} confidence={}",
                    dw.config.rope_dim,
                    if explicit_rope.is_some() { "rope_dim" } else { "head_dim" },
                    dw.target_layer_ids,
                    requested_block_size,
                    dw.block_size,
                    max_q_len,
                    confidence_threshold,
                    effective_mc,
                    resident_mb,
                    if dw.markov_w1.is_some() { "on" } else { "off" },
                    if dw.confidence_proj.is_some() { "on" } else { "off" },
                );
                (Some(dw), Some(scratch), requested_block_size)
            }
            abi_stable::std_types::ROption::RNone => (None, None, 0),
        };

        // `--dspark-verify-k` (env `LAIATH_DSPARK_VERIFY_K`): draft tokens verified
        // per round (verify width K+1); the draft forward stays at block_size.
        let dspark_verify_k: usize = if dspark_weights.is_some() {
            // Unparsable values refuse rather than silently falling back to the default K.
            let requested = match std::env::var("LAIATH_DSPARK_VERIFY_K") {
                Ok(v) => Some(v.trim().parse::<usize>().map_err(|_| {
                    EngineStateError::ConfigUnsupported(format!(
                        "LAIATH_DSPARK_VERIFY_K={v:?} is not a non-negative integer \
                         (--dspark-verify-k; 0 = default)"
                    ))
                })?),
                Err(_) => None,
            };
            let k = model::config::resolve_dspark_verify_k(requested, dspark_block_size)
                .map_err(EngineStateError::ConfigUnsupported)?;
            eprintln!("[dspark] verify_k={k} (verify width {}) block_size={dspark_block_size}", k + 1);
            k
        } else {
            0
        };

        // `--dspark-confidence-threshold` (env `LAIATH_DSPARK_CONFIDENCE_THRESHOLD`)
        // — opt-in, no default; unset means confidence-based verify-width
        // truncation is OFF (see the field doc above and `laiath-api.rs`'s
        // CLI flag doc for why: the reference implementation never uses the
        // confidence head at all).
        let dspark_confidence_threshold: Option<f32> = std::env::var("LAIATH_DSPARK_CONFIDENCE_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<f32>().ok());

        // DFlash2 real-batching (018-3b follow-on): `dflash2_verify_cobatch_width`
        // (`--dflash2-cobatch-width` / `LAIATH_DFLASH2_COBATCH_WIDTH`) is the
        // number of DFlash2 sessions the draft/verify cascade paths batch
        // together. Default 2 (ADR-018's own conclusion — not full/N-width by
        // default). Hard-capped at 8: `scratch.rs`'s `MAX_CASCADE_N *
        // CASCADE_VERIFY_M` = 64-row cascade-partial allocation and
        // `verify.rs`'s `cascade_active` `n <= 8` bound both assume this
        // ceiling; going above it loses the cascade allocation silently and
        // later trips an assert at verify.rs's row-bound check. Refuse loudly
        // rather than silently truncating (same policy as
        // `--dspark-block-size`'s verify-width budget check above).
        //
        // Computed here (BEFORE the DFlash2 weights/scratch-pool block below)
        // rather than at its original post-hoc call site further down this
        // function, so `DFlashScratchPool::new`'s `n_round_slots` param can
        // consume the SAME resolved value instead of a second independent
        // derivation.
        // Hard ceiling on the *smart default* below (independent of the
        // hard-cap-8 refusal further down, which still applies to explicit
        // user overrides). N=5 hits `spec_decode/dflash2.rs`'s batched draft
        // LM-head dispatch missing a chunk loop, which trips `utils.rs`'s
        // `m>32` hard reject at `n*7=35` rows; N=6-8 are memory-infeasible on
        // a 28.5GB device even with maximal tuning (confirmed by real guard
        // failures on hardware, not estimated). Once that dispatch bug is
        // fixed, this constant is the trigger to reconsider raising the
        // smart-default ceiling — the explicit-override hard cap of 8 is
        // untouched either way.

        let dflash2_cobatch_width_explicit: Option<usize> = std::env::var("LAIATH_DFLASH2_COBATCH_WIDTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0);
        // No explicit CLI flag / env var: default to
        // `min(max_concurrent, 4)` instead of a flat 2, so `--max-concurrent`
        // users get full co-batching out of the box up to the safe ceiling
        // above. `max_concurrent==1` and `==2` are unchanged from the old
        // flat-2 default (byte-identical behavior for the majority of
        // deployments); `==3` newly matches instead of under-batching at 2;
        // `>=4` is capped at 4 rather than growing further.
        let dflash2_verify_cobatch_width: usize =
            dflash2_cobatch_width(dflash2_cobatch_width_explicit, max_concurrent);
        // A real remaining gap: if the user EXPLICITLY chose a width lower
        // than `--max-concurrent`, they're leaving batching throughput on
        // the table. Only fires on an explicit user choice — the smart
        // default above never triggers this (it's already `<= max_concurrent`
        // by construction), so this isn't spurious noise for anyone who
        // just leaves the flag unset.
        if let Some(explicit) = dflash2_cobatch_width_explicit {
            if explicit < max_concurrent {
                tracing::warn!(
                    "dflash2_cobatch_width ({explicit}) is less than max_concurrent \
                     ({max_concurrent}); DFlash2 sessions will not be fully co-batched, \
                     reducing aggregate decode throughput — consider raising \
                     --dflash2-cobatch-width to match --max-concurrent (up to {DFLASH2_COBATCH_WIDTH_SMART_DEFAULT_CAP})."
                );
            }
        }
        if dflash2_verify_cobatch_width > DFLASH2_COBATCH_WIDTH_HARD_CAP {
            return Err(EngineStateError::ConfigUnsupported(format!(
                "dflash2_verify_cobatch_width={dflash2_verify_cobatch_width} exceeds the \
                 hard cap of 8 (scratch.rs's MAX_CASCADE_N*CASCADE_VERIFY_M=64-row \
                 cascade-partial allocation and verify.rs's cascade_active n<=8 bound); \
                 refusing rather than silently losing the cascade allocation."
            )));
        }

        // Single source of truth for the co-batch round width, capped at the
        // pool's own admittable-session capacity (`max_concurrent`) — batching
        // more sessions than could ever be concurrently admitted would just
        // waste VRAM. Consumed both by `DFlashScratchPool::new`'s
        // `n_round_slots` param (below) and by the `GdnPertokPool` sizing
        // further down this function, so there is exactly one derivation of
        // this value, not two that merely happen to agree.
        let dflash2_round_slots = dflash2_verify_cobatch_width.min(max_concurrent.max(1));

        // ADR-009 (DFlash2) — optional draft model. Mutually exclusive with
        // MTP (any variant) and DSpark; only supported on the dense
        // `ModelArch::Qwen35Dense` arch. Same refusal site ADR-008
        // established for DSpark just above.
        //
        // 018-3b Step 3a: `DFlashCtxCache` is now N-way pooled
        // (`DFlashScratchPool`, sized below to `max_concurrent`) instead of a
        // single engine-global instance, so the pool itself is already sized
        // for `max_concurrent` ahead of time. 018-3b Step 3b-ii adds the
        // scheduler dispatch arm (`is_dflash2_engine` in `state.rs`), so
        // `--max-concurrent > 1` is no longer refused here — N=1 still takes
        // the fully-synchronous bypass (`run_dflash2_speculative_qwen`)
        // unchanged; N>1 routes through the scheduler.
        let (dflash2_weights, dflash2_scratch, dflash2_shared_scratch): (
            Option<model::weights_dflash::DFlashWeights>,
            Option<model::drafts::dflash::DFlashScratchPool>,
            Option<crate::spec_decode::dflash2::DFlash2SharedScratch>,
        ) = match cfg.dflash2_draft_path.as_ref() {
            abi_stable::std_types::ROption::RSome(draft_path) => {
                if cfg.dspine_draft_path.is_some() {
                    model::config::dspine_init_gate(
                        mtp_weights.is_some() || mtp_gemma4_weights.is_some(),
                        true,
                        dspark_weights.is_some(),
                        matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen35Dense),
                        tq_kv_format.is_turboquant(),
                    )
                    .map_err(EngineStateError::ConfigUnsupported)?;
                    model::config::dspine_verify_ctx_gate(
                        spec_decode::dspine_ref::dspine_width(cfg.dspine_width).unwrap_or(16),
                        max_ctx, weights.n_heads, weights.n_kv_heads, weights.head_dim,
                    )
                    .map_err(EngineStateError::ConfigUnsupported)?;
                }
                // The Qwen4Moe-owned head (`weights.qwen4moe.mtp`, C-SEP) leaves the shared MTP slots empty, so it
                // is checked on its own; `--no-mtp` drops it at load.
                let q4m_mtp_head = matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Moe)
                    && weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some());
                if mtp_weights.is_some() || mtp_gemma4_weights.is_some() || q4m_mtp_head {
                    return Err(EngineStateError::ConfigUnsupported(format!(
                        "--dflash2-draft is set together with an MTP head (explicit \
                         --mtp-gguf or an auto-detected/embedded NextN block) — DFlash2 \
                         and MTP speculative decoding are mutually exclusive per model \
                         (ADR-009 §4.7). Disable one (--no-mtp or --no-dflash2)."
                    )));
                }
                if dspark_weights.is_some() {
                    return Err(EngineStateError::ConfigUnsupported(
                        "--dflash2-draft is set together with --dspark-draft — DFlash2 and \
                         DSpark speculative decoding are mutually exclusive per model \
                         (ADR-009 §4.7). Disable one (--no-dspark or --no-dflash2)."
                            .to_string(),
                    ));
                }
                let is_dense = matches!(
                    weights.config.arch_tag(),
                    model::config::ModelArch::Qwen35Dense
                        | model::config::ModelArch::Qwen4Moe
                        | model::config::ModelArch::MuseGlimmer
                );
                if !is_dense {
                    return Err(EngineStateError::ConfigUnsupported(format!(
                        "--dflash2-draft ({}) is only supported for a dense Qwen3.x \
                         target (ADR-009 targets Qwen3.8-27B-Q4_K_M), a Qwen4Moe \
                         target or a muse-glimmer target; the loaded model is not tagged \
                         ModelArch::Qwen35Dense, ModelArch::Qwen4Moe or ModelArch::MuseGlimmer.",
                        draft_path.as_str(),
                    )));
                }
                if weights.config.arch_tag() == model::config::ModelArch::Qwen4Moe {
                    // plan.md C-CAP: an invalid LAIATH_DFLASH2_CAPTURE value is an error at server start.
                    model::forward::qwen4moe::capture_value()
                        .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                    // 12-11 S2 (C-S2-BOOT): max_concurrent > 1 is served by the batched DFlash2 route (the `q4m_df2`
                    // engine built below the match), on a discrete or an integrated GPU; it needs a SYCL build.
                    let df2_ragged_device: bool = cfg!(feature = "sycl");
                    #[cfg(feature = "sycl")]
                    let df2_igpu: bool = q4m_igpu_batch;
                    #[cfg(not(feature = "sycl"))]
                    let df2_igpu: bool = false;
                    let df2_strict = parse_df2_strict_route(std::env::var("LAIATH_DF2_STRICT_ROUTE").ok().as_deref())
                        .map_err(EngineStateError::ConfigUnsupported)?;
                    if df2_multislot_refusal(max_concurrent, df2_ragged_device, df2_igpu, df2_strict) {
                        return Err(EngineStateError::ConfigUnsupported(format!(
                            "--dflash2-draft ({}) on a Qwen4Moe target supports only one concurrent session in this \
                             build (max_concurrent={max_concurrent}; the batched route needs the sycl feature); \
                             start with --max-concurrent 1.",
                            draft_path.as_str(),
                        )));
                    }
                }
                let dflash2_dev_before = laiath_kernels::vram_tracker::snapshot().0 as u64;
                match model::weights_dflash::DFlashWeights::load(
                    draft_path.as_str(), weights.vocab_size, &gpu,
                ) {
                    Ok(dw) => {
                        if dw.selector_hidden_proj.is_none() {
                            return Err(EngineStateError::ConfigUnsupported(format!(
                                "--dflash2-draft ({}) loaded but is not a DFlash2 checkpoint \
                                 (no selector_hidden_proj — this looks like a DFlash1/DSpark \
                                 checkpoint; use --dspark-draft instead).",
                                draft_path.as_str(),
                            )));
                        }
                        // ADR-009 A14/R2 — `block_size` IS the verify width here
                        // (not a draft count with `+1` anchor semantics like
                        // DSpark's). Assert the existing MTP/DSpark verify-width
                        // ceiling rather than silently truncating.
                        let width = dw.block_size;
                        let max_w = crate::spec_decode::dflash2::dflash2_max_block_size(
                            weights.config.arch_tag(),
                        );
                        if !crate::spec_decode::dflash2::dflash2_width_admitted(
                            weights.config.arch_tag(),
                            width,
                        ) {
                            return Err(EngineStateError::ConfigUnsupported(format!(
                                "dflash2 block_size={width} (verify width) is outside [2, {max_w}] \
                                 — the existing MTP/DSpark verify-width budget of 8 \
                                 (qwen_mtp_draft_size clamp; a muse-glimmer target admits 16). \
                                 Refusing rather than silently truncating (ADR-009 §4.7/R2)."
                            )));
                        }
                        if weights.config.arch_tag() == model::config::ModelArch::MuseGlimmer {
                            // An invalid LAIATH_DFLASH2_VERIFY_WIDTH is an error at server start (as for Qwen4Moe).
                            let vw = crate::spec_decode::dflash2::parse_verify_width(
                                std::env::var("LAIATH_DFLASH2_VERIFY_WIDTH").ok().as_deref(),
                                dw.block_size,
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                            // An invalid opt-in adaptive-width value is refused at server start too.
                            crate::spec_decode::dflash2_adapt::parse_mg_adaptive(
                                std::env::var("LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE").ok().as_deref(),
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                            crate::spec_decode::dflash2_adapt::parse_mg_explore(
                                std::env::var("LAIATH_MUSE_GLIMMER_SPEC_EXPLORE").ok().as_deref(),
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                            // The matrix-unit verify threshold a request would resolve (same env inputs as the
                            // request path); a bad value is refused here.
                            let init_arm = crate::spec_decode::dflash2_adapt::spec_adapt_arm(
                                model::config::ModelArch::MuseGlimmer,
                                std::env::var("LAIATH_DFLASH2_VERIFY_WIDTH").is_ok(),
                                std::env::var("LAIATH_DFLASH2_ADAPTIVE").ok().as_deref(),
                                std::env::var("LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE").ok().as_deref(),
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                            let dpas_min_m = crate::spec_decode::dflash2_adapt::mg_dpas_min_m(
                                true,
                                std::env::var("LAIATH_MUSE_GLIMMER_VERIFY_DPAS_MIN_M").ok().as_deref(),
                                init_arm,
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                            eprintln!(
                                "MG-SPEC-INIT block={} verify_width={} taps={:?} mask={} dpas_min_m={}",
                                dw.block_size,
                                vw,
                                dw.target_layer_ids,
                                dw.mask_token_id,
                                dpas_min_m,
                            );
                        }
                        if weights.config.arch_tag() == model::config::ModelArch::Qwen4Moe {
                            // C-WIDTH: an invalid LAIATH_DFLASH2_VERIFY_WIDTH (against the drafter's
                            // block_size) is an error at server start; qwen35 ignores the knob.
                            crate::spec_decode::dflash2::parse_verify_width(
                                std::env::var("LAIATH_DFLASH2_VERIFY_WIDTH").ok().as_deref(),
                                dw.block_size,
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                            // RT-102: the adaptive-width knobs are validated at start too.
                            crate::spec_decode::dflash2_adapt::parse_adaptive(
                                std::env::var("LAIATH_DFLASH2_ADAPTIVE").ok().as_deref(),
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                            crate::spec_decode::dflash2_adapt::parse_adapt_tune(
                                std::env::var("LAIATH_DFLASH2_ADAPT_TUNE").ok().as_deref(),
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                            crate::spec_decode::dflash2_adapt::parse_lookup(
                                std::env::var("LAIATH_DFLASH2_LOOKUP").ok().as_deref(),
                            )
                            .map_err(|e| EngineStateError::ConfigUnsupported(format!("{e}")))?;
                        }
                        // ADR-017 018-3b R9: the shared round scratch this
                        // engine-init path is about to build (below, once the
                        // pool succeeds) needs `selector_rank`/`selector_top_k`
                        // up front — validate them here, alongside the
                        // existing `selector_hidden_proj` hard-check above,
                        // rather than deferring to a later soft "running
                        // without DFlash2" fallback for what is really a
                        // malformed-checkpoint error.
                        if dw.config.selector_rank.is_none() || dw.config.selector_top_k.is_none() {
                            return Err(EngineStateError::ConfigUnsupported(format!(
                                "--dflash2-draft ({}) loaded but is missing \
                                 selector_rank/selector_top_k config — not a valid DFlash2 \
                                 checkpoint.",
                                draft_path.as_str(),
                            )));
                        }
                        // ADR-016 Change 1: DFlash2's driver always feeds
                        // `dflash_forward` a BF16 `thc_gpu` (see
                        // `spec_decode/dflash2.rs`) — use the
                        // tcat_bf16-skipping constructor.
                        //
                        // ADR-016 Change 3: resolve the ctx-ingest slab size
                        // the SAME way the scheduler resolves its own
                        // `c_eff`/`prefill_chunk_size` a bit further down
                        // this function (`LAIATH_PREFILL_CHUNK_SIZE` env
                        // override, else the per-arch default) — NOT
                        // `max_ctx`, or Change 3's memory saving is void.
                        // This IS the single source of truth for the
                        // ctx-ingest slab size (round-2 gate decision,
                        // 2026-08-25): `state.rs::run_dflash2_speculative_
                        // qwen` reads it back via `DFlashScratch::chunk_t()`
                        // instead of independently re-deriving it, so there
                        // is exactly one resolution of this value, not two
                        // that merely happen to agree.
                        let dflash2_chunk_t: usize = std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                            .filter(|&n| n > 0)
                            .unwrap_or_else(|| {
                                laiath_model::arches::default_prefill_chunk_size(&weights.config.arch)
                            });
                        // 018-3b Step 3a: pool sized to `max_concurrent`
                        // (see the field doc on `dflash2_scratch` for why
                        // this is safe even though the generation bypass
                        // itself doesn't yet exploit >1 concurrent slot).
                        // ADR-017/ADR-018 real-batching: the shared
                        // `DFlashRoundScratch` tier is sized for
                        // `n_round_slots` co-batched sessions (capped at the
                        // pool's own capacity — batching more sessions than
                        // could ever be concurrently admitted would just
                        // waste VRAM), NOT `max_concurrent` (the `ctx` tier's
                        // sizing, one `DFlashCtxCache` per admittable
                        // session).
                        let n_round_slots = dflash2_round_slots;
                        match model::drafts::dflash::DFlashScratchPool::new(
                            max_concurrent.max(1), n_round_slots, &dw, width, max_ctx, dflash2_chunk_t, &gpu,
                        ) {
                            Ok(pool) => {
                                // ADR-017 018-3b R9: build the engine-owned
                                // `DFlash2SharedScratch` here — once, at
                                // init — instead of leaving it to be
                                // allocated fresh on every `dflash2_generate`
                                // call. `selector_rank`/`selector_top_k`/
                                // `selector_hidden_proj` were validated above
                                // and just above the `Ok(dw)` arm respectively.
                                let drafts = width - 1;
                                let embd_dtype = crate::model::weight_util::tensor_dtype(
                                    &weights.gguf, "token_embd.weight",
                                );
                                match crate::spec_decode::dflash2::DFlash2SharedScratch::alloc(
                                    width, drafts, n_round_slots, weights.hidden_size, weights.vocab_size,
                                    dw.config.selector_rank.unwrap(), dw.config.selector_top_k.unwrap(),
                                    embd_dtype, weights.token_embd.as_ptr(), dw.mask_token_id, &gpu,
                                ) {
                                    Ok(shared) => {
                                        // 018-3b radix-activation follow-on:
                                        // publish the draft's sliding window so
                                        // the GDN snapshot ladder can retain a
                                        // boundary inside the DFlash2 reuse
                                        // horizon (see `draft_reuse_window`).
                                        if let Some(w) = dw.config.sliding_window {
                                            set_draft_reuse_window(DraftWindowKind::DFlash2, w);
                                        }
                                        tracing::info!(
                                            event = "dflash2_draft_loaded",
                                            path = draft_path.as_str(),
                                            block_size = width,
                                            pool_slots = max_concurrent.max(1),
                                        );
                                        eprintln!(
                                            "[dflash2] loaded device_bytes={} host_bytes={}",
                                            (laiath_kernels::vram_tracker::snapshot().0 as u64)
                                                .saturating_sub(dflash2_dev_before),
                                            dw.host_bytes(),
                                        );
                                        (Some(dw), Some(pool), Some(shared))
                                    }
                                    Err(e) => {
                                        eprintln!("[dflash2] shared scratch alloc failed: {e}; running without DFlash2");
                                        (None, None, None)
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("[dflash2] scratch pool alloc failed: {e}; running without DFlash2");
                                (None, None, None)
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[dflash2] load failed: {e}; running without DFlash2");
                        (None, None, None)
                    }
                }
            }
            abi_stable::std_types::ROption::RNone => (None, None, None),
        };

        // 12-11 S2 C-S2-BOOT (RC-7): the ragged DFlash2 engine. Qwen4Moe + a loaded DFlash2 draft + max_concurrent > 1
        // (discrete or integrated GPU): ONE `Q4mShared` with its row scratch at `R_SERVE_MAX` rows and a `Q4mSessPool` of
        // `min(max_concurrent, Q4M_DF2_SESS_MAX)` slots (a request that finds none goes to AR). No solo fallback: a failed
        // build or cap check stops the server naming the constant (D-S2-1). DFlash2 is exclusive with MTP (a built q4m MTP
        // pool is refused here). Kept in its own field, never in `q4m_batch` (the scheduler reads that one as the iGPU MTP batch).
        #[cfg(feature = "sycl")]
        let q4m_df2: Option<model::mtp_qwen4moe::Q4mBatch> = if dflash2_weights.is_some()
            && weights.config.arch_tag() == model::config::ModelArch::Qwen4Moe
            && max_concurrent > 1
        {
            use model::forward::qwen4moe_batch::{Q4M_DF2_SESS_MAX, R_SERVE_MAX};
            if q4m_mtp.is_some() {
                let msg = format!(
                    "[q4m_df2] refuse max_concurrent={max_concurrent} reason=mtp_pool: --dflash2-draft and the Qwen4Moe MTP \
                     scratch pool are exclusive (start with --no-mtp)"
                );
                eprintln!("{msg}");
                return Err(EngineStateError::ConfigUnsupported(msg));
            }
            let slots = max_concurrent.min(Q4M_DF2_SESS_MAX);
            match model::mtp_qwen4moe::Q4mBatch::new(&gpu, &weights, slots, max_ctx, R_SERVE_MAX) {
                Ok(b) => {
                    // state_bytes: `slots` x the per-session rollback state of K = VERIFY_M_MAX - 1 row snapshots
                    // (`Qwen4MoeRowSnaps::ensure`, RA-2 term S); thc_bytes: `slots` x the windowed bf16 tap buffer
                    // `(chunk_t + block_size) x n_target_layers x hidden x 2 B` (RA-2 term T). Both are bounds of what the
                    // sessions allocate at request time, not boot allocations; q4m_shared_bytes is `Q4mShared::bytes()`.
                    let n_gdn_layers = weights
                        .layer_types
                        .iter()
                        .filter(|lt| matches!(lt, model::weights::LayerType::Gdn))
                        .count();
                    let state_bytes: u64 = if n_gdn_layers == 0 {
                        0
                    } else {
                        let g = weights.config.gdn();
                        let conv_len = g.qkv_dim() * (g.conv_kernel - 1);
                        let slot_bytes = model::mem_budget::gdn_pool_bytes(n_gdn_layers, 1, g.state_size() + conv_len);
                        let ple_elems = weights
                            .qwen4moe
                            .as_ref()
                            .map_or(0, |g4| model::arch::qwen4moe_ple::ple_state_elems(&g4.ple_params));
                        let log_elems = if model::forward::qwen4moe_verify::verify_gdn_lazy() {
                            laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROW * laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROWS
                        } else {
                            0
                        };
                        let per_sess = model::mem_budget::q4m_sess_bytes(
                            slot_bytes, ple_elems, model::forward::qwen4moe_verify::VERIFY_M_MAX - 1, n_gdn_layers,
                            log_elems, conv_len,
                        );
                        per_sess.saturating_mul(slots as u64)
                    };
                    let thc_bytes: u64 = match (dflash2_weights.as_ref(), dflash2_scratch.as_ref()) {
                        (Some(dw), Some(pool)) => {
                            ((pool.round().chunk_t() + dw.block_size) * dw.target_layer_ids.len() * weights.hidden_size * 2)
                                as u64
                                * slots as u64
                        }
                        _ => 0,
                    };
                    eprintln!(
                        "q4m_df2_alloc state_bytes={state_bytes} thc_bytes={thc_bytes} q4m_shared_bytes={} slots={slots} r_max={}",
                        b.shared.bytes(),
                        b.shared.rows_max(),
                    );
                    Some(b)
                }
                Err(e) => {
                    let msg = format!(
                        "[q4m_df2] refuse max_concurrent={max_concurrent} reason=config need=0 kv_budget=0: {e}"
                    );
                    eprintln!("{msg}");
                    return Err(EngineStateError::ConfigUnsupported(msg));
                }
            }
        } else {
            None
        };

        // DSpine draft (S1: load + validate + hold only; every request takes the AR path,
        // nothing else reads `dspine_weights`). Gate first, then load; any error is a hard
        // refusal, never a soft "running without".
        let dspine_weights: Option<model::weights_dspine::DSpineWeights> =
            match cfg.dspine_draft_path.as_ref() {
                abi_stable::std_types::ROption::RSome(draft_path) => {
                    // Width first: a bad value is refused before the draft loads.
                    spec_decode::dspine_ref::dspine_width(cfg.dspine_width).map_err(|e| {
                        EngineStateError::ConfigUnsupported(format!("--dspine-width: {e}"))
                    })?;
                    model::config::dspine_init_gate(
                        mtp_weights.is_some() || mtp_gemma4_weights.is_some(),
                        dflash2_weights.is_some(),
                        dspark_weights.is_some(),
                        matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen35Dense),
                        tq_kv_format.is_turboquant(),
                    )
                    .map_err(EngineStateError::ConfigUnsupported)?;
                    model::config::dspine_verify_ctx_gate(
                        spec_decode::dspine_ref::dspine_width(cfg.dspine_width).unwrap_or(16),
                        max_ctx, weights.n_heads, weights.n_kv_heads, weights.head_dim,
                    )
                    .map_err(EngineStateError::ConfigUnsupported)?;
                    let dw = model::weights_dspine::DSpineWeights::load(
                        std::path::Path::new(draft_path.as_str()),
                        weights.vocab_size,
                        &gpu,
                    )
                    .map_err(|e| {
                        EngineStateError::ConfigUnsupported(format!(
                            "--dspine-draft ({}) failed to load: {e}",
                            draft_path.as_str(),
                        ))
                    })?;
                    let c = &dw.config;
                    // Radix reuse window for the GDN snapshot ladder and the reuse cap.
                    set_draft_reuse_window(DraftWindowKind::DSpine, c.sliding_window);
                    let join = |v: &[usize]| {
                        v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
                    };
                    let p = &c.pinned;
                    let line = format!(
                        "DSPINE_LOADED layers={} block={} window={} taps={} mask={} \
                         code={}x{} head_topk={} kappa={} eps={:e} first_exact={} mode={} \
                         feature_layers={} versions={},{},{} out={} device_bytes={}",
                        c.n_layers,
                        c.block_size,
                        c.sliding_window,
                        join(&c.target_layer_ids),
                        c.mask_token_id,
                        c.code_size,
                        weights.vocab_size,
                        c.head_topk,
                        p.kappa,
                        p.bridge_eps,
                        p.first_exact,
                        p.mode,
                        join(&p.feature_layers),
                        p.last_write_refine_version,
                        p.independent_write_version,
                        p.terminal_disabled_version,
                        p.terminal_out,
                        dw.device_bytes(),
                    );
                    eprintln!("{line}");
                    tracing::info!("{line}");
                    Some(dw)
                }
                abi_stable::std_types::ROption::RNone => None,
            };

        // DSpine spec state (S2): vocabulary-wide TG/TSV tables and the single shared
        // draft/verify scratch (N=1), built once after the draft weights load.
        // Slot bytes of one DSpine slot, kept for the minimum-pool half of the init budget
        // (`DSPINE_INIT_BUDGET` at the BlockPool sizing below, plan Design 1).
        #[cfg(feature = "sycl")]
        let mut dspine_init_slot_bytes: u64 = 0;
        #[cfg(feature = "sycl")]
        let dspine_spec: Option<DSpineSpecState> = match dspine_weights.as_ref() {
            Some(dw) => {
                let width = spec_decode::dspine_ref::dspine_width(cfg.dspine_width)
                    .map_err(|e| EngineStateError::ConfigUnsupported(format!("--dspine-width: {e}")))?;
                let tables = spec_decode::dspine::DSpineTables::build(dw, &weights, &gpu).map_err(|e| {
                    EngineStateError::ConfigUnsupported(format!("--dspine-draft: table build failed: {e}"))
                })?;
                // The eos id is only used with masking off in the verify step, so 0 here
                // (same convention as the DFlash2 `/*eos_id=*/ 0` call sites).
                let scratch = {
                    let rctx = spec_decode::dspine::DSpineRoundCtx::new(dw, &tables, &weights, 0, width)
                        .map_err(|e| EngineStateError::ConfigUnsupported(format!("--dspine-draft: {e}")))?;
                    spec_decode::dspine::DSpineScratch::alloc(&rctx, &weights, dspine_slot_count(max_concurrent), &gpu).map_err(|e| {
                        EngineStateError::ConfigUnsupported(format!("--dspine-draft: scratch alloc failed: {e}"))
                    })?
                };
                // Per-session slots (S3 C-POOL), allocated before the BlockPool is sized so the
                // KV budget (`weights_live_bytes`, vram_tracker) already excludes them. Never
                // clamped: when they do not fit, init fails with `DSPINE_INIT_BUDGET`.
                let n_slots = dspine_slot_count(max_concurrent);
                let slot_chunk_t: usize = std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or_else(|| laiath_model::arches::default_prefill_chunk_size(&weights.config.arch));
                let n_extract = dw.config.target_layer_ids.len();
                let slot_budget: u64 = gpu
                    .global_mem_size()
                    .saturating_sub(laiath_kernels::vram_tracker::snapshot().0 as u64);
                // FIX14 (t200 RT-215): the lazy n-region verify scratch of every slot that can be
                // a round primary counts toward the refusal; refusal-only, never a clamp.
                let regions_bytes = dspine_regions_bytes(
                    n_slots,
                    model::scratch::cascade_region_bytes(weights.n_heads, weights.head_dim) as u64,
                );
                let mut slots: Vec<DSpineSlotScratch> = Vec::with_capacity(n_slots);
                let mut slot_bytes: u64 = 0;
                for i in 0..n_slots {
                    let before = laiath_kernels::vram_tracker::snapshot().0 as u64;
                    let alloc = spec_decode::dspark::alloc_thc_gpu_bf16(
                        n_extract,
                        weights.hidden_size,
                        slot_chunk_t + dw.config.block_size,
                        &gpu,
                    )
                    .and_then(|thc| {
                        model::drafts::dspine::DSpineRoundScratch::alloc(dw, max_ctx, slot_chunk_t, &gpu)
                            .map(|(ctx, round)| DSpineSlotScratch { thc, ctx, round })
                    });
                    let slot = match alloc {
                        Ok(slot) => slot,
                        Err(e) => {
                            let line = format!(
                                "DSPINE_INIT_BUDGET slots={n_slots} slot_bytes={slot_bytes} \
                                 regions_bytes={regions_bytes} budget={slot_budget} fit=0"
                            );
                            eprintln!("{line}");
                            tracing::error!("{line}");
                            return Err(EngineStateError::ConfigUnsupported(format!(
                                "{line}: slot {i} scratch alloc failed: {e}"
                            )));
                        }
                    };
                    if i == 0 {
                        // Slot bytes: what the tracker saw this slot take (thc + ctx + round).
                        let delta = (laiath_kernels::vram_tracker::snapshot().0 as u64).saturating_sub(before);
                        slot_bytes = dspine_slot_bytes(0, delta, 0).max(slot.thc.size_bytes() as u64);
                        if slot_bytes.saturating_mul(n_slots as u64).saturating_add(regions_bytes) > slot_budget {
                            let line = format!(
                                "DSPINE_INIT_BUDGET slots={n_slots} slot_bytes={slot_bytes} \
                                 regions_bytes={regions_bytes} budget={slot_budget} fit=0"
                            );
                            eprintln!("{line}");
                            tracing::error!("{line}");
                            return Err(EngineStateError::ConfigUnsupported(line));
                        }
                    }
                    slots.push(slot);
                }
                dspine_init_slot_bytes = slot_bytes;
                let r = dw.config.bridge_rank;
                let line = format!(
                    "DSPINE_SPEC width={} tables={}x{},{}x{} table_bytes={} table_ms={:.0} \
                     slots={} slot_bytes={}",
                    width,
                    weights.vocab_size,
                    r,
                    weights.vocab_size,
                    2 * r,
                    tables.bytes(),
                    tables.build_ms(),
                    n_slots,
                    slot_bytes,
                );
                eprintln!("{line}");
                tracing::info!("{line}");
                Some(DSpineSpecState {
                    width,
                    tables,
                    scratch,
                    slots,
                    engine_flag: DSpineEngineFlag::new(),
                })
            }
            None => None,
        };

        // Opt-in (`LAIATH_DROP_TOKEN_EMBD_ARENA=1`, default off: a no-op when unset): free the device
        // token_embd arena once every spec-decode feature is known; refused with DFlash2/DSpark/DSpine.
        weights.drop_token_embd_arena_if_requested(
            mtp_weights.is_some(),
            dflash2_weights.is_some(),
            dspark_weights.is_some(),
            cfg.dspine_draft_path.is_some(),
        );

        // Optional ViT (vision-tower) companion GGUF ("mmproj"). Optional in
        // that no `--mmproj` means text-only; but an mmproj the caller DID
        // name that fails to load or is rejected refuses engine init with an
        // error naming the path (RT-15 / RT-31): serving text-only after an
        // explicit `--mmproj` hides the failure until the first image request.
        let vision_weights: Option<model::vit::VitWeights> = match cfg.gguf_mmproj_path.as_ref() {
            abi_stable::std_types::ROption::RSome(mmproj_path) => {
                let refuse = |why: String| {
                    let line = format!("mmproj {}: {why}", mmproj_path.as_str());
                    eprintln!("[vit] {line}");
                    tracing::error!(event = "vision_weights_refused", "{line}");
                    EngineStateError::ConfigUnsupported(line)
                };
                match model::vit::VitWeights::load(std::path::Path::new(mmproj_path.as_str()), &gpu)
                {
                    Ok(w) => {
                        if !weights.config.supports_vision() {
                            return Err(refuse(format!(
                                "rejected: model arch {} does not support vision",
                                weights.config.arch
                            )));
                        } else if w.config.out_hidden_size != weights.hidden_size {
                            return Err(refuse(format!(
                                "rejected: vit out_hidden_size {} != model hidden_size {}",
                                w.config.out_hidden_size, weights.hidden_size
                            )));
                        } else if w.config.spatial_merge_size
                            != model::config::QWEN35_VL_SPATIAL_MERGE_SIZE as usize
                        {
                            // Prompt-side position-id computation
                            // (`state.rs`'s `compute_mrope_position_ids`) uses
                            // the hardcoded `QWEN35_VL_SPATIAL_MERGE_SIZE`
                            // constant (Inkling-2 merge is also 2), while the ViT forward pass uses this
                            // mmproj GGUF's own `clip.vision.spatial_merge_size`.
                            // If they diverge, both sides are self-consistently
                            // wrong with no clean error — just a row-count
                            // mismatch deep in the splice. Reject up front.
                            return Err(refuse(format!(
                                "rejected: vit spatial_merge_size {} != expected {}",
                                w.config.spatial_merge_size,
                                model::config::QWEN35_VL_SPATIAL_MERGE_SIZE
                            )));
                        } else {
                            tracing::info!(event = "vision_weights_loaded");
                            Some(w)
                        }
                    }
                    Err(e) => return Err(refuse(format!("load failed: {e:#}"))),
                }
            }
            abi_stable::std_types::ROption::RNone => None,
        };

        // Block pool sizing:
        // Minimum requirement is `max_concurrent * ceil(max_ctx /
        // page_size)` blocks (one prompt per session fills the session's
        // entire context). Under radix prefix cache each session ALSO
        // inc_ref's its blocks into the radix entry at finalize, so the
        // live request can't release them until the entry is evicted —
        // multi-turn WL-02 needs headroom proportional to the number of
        // concurrent radix entries.
        //
        // `cushion_mul` covers the live session + a couple of retained
        // entries. Override via `LAIATH_POOL_CUSHION` if a workload needs
        // more headroom (e.g. long multi-turn chat).
        //
        // NVMe offload (pool-redesign §1.1): the default is **2 when offload is
        // enabled** (`LAIATH_OFFLOAD_DIR` set), **3 otherwise**. cushion=2 saves
        // ~0.73 GiB resident (the design's memory win) but is only safe when KV
        // spill can relieve pool pressure — without offload, the pool must hold
        // multi-turn retained entries (the cushion=3 reason: WL-02 Turn 3
        // admit-failure, 2026-05-09). So cushion tracks spill availability; this
        // is not a transition/dual-run, it's sizing the pool to whether spill
        // exists. Explicit `LAIATH_POOL_CUSHION` still wins.
        //
        // Legacy hard-coded `max_concurrent * 64` gave only 64 blocks for
        // single-user; that was the pr-196 default but breaks the moment
        // `max_ctx > 4096` (ctx_blocks > 64 → pool exhausted on the first
        // cold prefill's paged allocation).
        let page_size: usize = 64;
        let ctx_blocks = max_ctx.div_ceil(page_size);

        // P2 (Gemma4 SWA modulo-ring small slab, §5.6/§5.6a): SWA layers get a
        // SMALL physical slab of `S = swa_slab_blocks` blocks (a modulo ring),
        // FA layers keep full `ctx_blocks`. `fa_blocks` is the FA-class block
        // count (full context); SWA layers are sized by `swa_slab_blocks`.
        let fa_blocks = ctx_blocks;
        // C_eff = the ACTUAL effective prefill chunk the engine runs. The
        // scheduler (constructed later, ~L1388) resolves it as
        // `LAIATH_PREFILL_CHUNK_SIZE` env override, else the per-arch default
        // (`default_prefill_chunk_size`, gemma4 → 2048). We MUST mirror that
        // exact resolution here (NOT the arch default alone) because the ring
        // bound is exactly tight at multiples of page_size — sizing S off a
        // different chunk than the prefill loop uses would CORRUPT.
        let c_eff: usize = std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                laiath_model::arches::default_prefill_chunk_size(&weights.config.arch)
            });
        // S = Wp + 1 + ceil(C_eff / page_size) + margin(16), where
        // Wp = ceil(sliding_window / page_size). Only meaningful for Gemma4;
        // computed (and asserted) inside the is_gemma4 alloc branch below so a
        // non-SWA arch never pays for it. Surfaced up here so the per-class
        // budget math (per_block_kv_bytes) can use it too.
        let swa_slab_blocks: usize = if weights.config.is_gemma4() {
            let sliding_window = weights.config.gemma4().sliding_window;
            let wp = sliding_window.div_ceil(page_size);
            let s_min = wp + 1 + c_eff.div_ceil(page_size);
            let s = s_min + 16; // margin — bound is EXACTLY tight at page multiples
            // HARD-ASSERT (red-team mandatory): never clamp, hard-error if the
            // computed S somehow falls below S_min. S = S_min + 16 always
            // satisfies it by construction; this guards against a future edit
            // to the formula silently producing an aliasing (corrupting) S.
            assert!(
                s >= wp + 1 + c_eff.div_ceil(page_size),
                "SWA ring slab S={s} < S_min={s_min} (Wp={wp}, C_eff={c_eff}, \
                 page_size={page_size}): would alias in-window pages → corruption. \
                 The bound is exactly tight at multiples of page_size; margin lost."
            );
            s
        } else {
            fa_blocks // non-Gemma4: SWA slab == FA (no-op; never used)
        };
        // The small SWA ring is always-on for Gemma4 (it is the CORRECT,
        // window-bounded behaviour; a full-ctx slab would defeat the long-context
        // memory savings). `swa_slab_blocks` computed above is used as-is.
        // Default cushion (merged: main's single-session rule + offload gate):
        //   * 2x when EITHER (a) max_concurrent <= 1 (single session: live
        //     session + ONE mandatory retained radix entry — a strict 1x
        //     PoolExhausts the next request whose context fills the pool while
        //     the prior entry is still locked; verified at 8k on Gemma 4:
        //     cushion=1 → 503 on rerun, 2 → succeeds), OR (b) NVMe offload is
        //     enabled (LAIATH_NVME_OFFLOAD_DIR set — KV spill relieves pool
        //     pressure so multi-session retention headroom isn't needed
        //     resident; pool-redesign §1.1, saves ~0.73 GiB).
        //   * 3x otherwise (multi-session WITHOUT offload: needs headroom for
        //     concurrent live sessions + ~2 retained radix entries; WL-04
        //     cache-states/T3 etc.).
        // Concretely on Gemma 4 max_ctx=8192: cushion=3 → KV 5390 MB / 392
        // blocks; cushion=2 → 3622 MB / 264; cushion=1 → 1870 MB / 136 (fails).
        // Override with `LAIATH_POOL_CUSHION=N`.
        // KV tier count (`--kv-tiers` / `LAIATH_KV_TIERS`): read once; 1 = GPU only.
        let requested_kv_tiers = laiath_cache::kv_tiers::requested_kv_tiers_from_env();
        let offload_enabled = laiath_cache::kv_tiers::offload_dir_effective(
            std::env::var("LAIATH_NVME_OFFLOAD_DIR")
                .or_else(|_| std::env::var("LAIATH_OFFLOAD_DIR"))
                .map(|d| !d.trim().is_empty())
                .unwrap_or(false),
            requested_kv_tiers,
        );

        // P4 SAFETY GUARD (mandatory, §6 P4 / step 5). The resident SWA ring is
        // per-session-correct at max_concurrent>=2 (each session writes its own
        // `[slot*S, (slot+1)*S)` band), but the OFFLOAD spill/restore path is
        // NOT yet per-session-slot wired: the KV-spill gather runs inside the
        // model-agnostic radix hook (`set_kv_spill_hook`, this fn below) and the
        // restore scatter runs from `state.rs`, neither of which carries the
        // spilling session's ring slot. At max_concurrent>=2 they would
        // persist/restore slot-0's window for every session → cross-session
        // KV corruption. Reject the combo loudly at init rather than silently
        // corrupt (the resident-ring win for non-offload concurrent Gemma4 is
        // unaffected; offload concurrent Gemma4 must drop to max_concurrent=1 or
        // disable offload). The validation target + CI profiles run
        // max_concurrent=1, where slot==0, the offset is a no-op, and offload is
        // byte-identical to P3 — so this guard never fires there.
        // #369 WP7 (N4): every arch with a per-session SWA window ring (Gemma4, Inkling-2) takes this guard.
        if (weights.config.is_gemma4() || weights.config.is_inkling2_loop()) && max_concurrent >= 2 && offload_enabled {
            return Err(EngineStateError::ConfigUnsupported(format!(
                "Gemma4/Inkling-2 + NVMe offload + max_concurrent={max_concurrent} (>=2) is not \
                 supported: the per-session SWA resident ring is correct, but the \
                 offload spill/restore path cannot yet thread each session's ring \
                 slot through the model-agnostic radix hook, so it would corrupt KV \
                 across concurrent sessions. Run with max_concurrent=1, or disable \
                 NVMe offload (unset LAIATH_NVME_OFFLOAD_DIR / LAIATH_OFFLOAD_DIR) \
                 for concurrent Gemma4."
            )));
        }

        // Offload arm: the installed KV rung's cushion (R0 = 2, R1 = 1) so reserve and allocation agree (DA-27).
        #[cfg(feature = "sycl")]
        let rung_cushion: Option<usize> =
            if q4m_offload_gdn_arm { model::mem_budget::q4m_kv_rung().map(|r| r.cushion) } else { None };
        #[cfg(not(feature = "sycl"))]
        let rung_cushion: Option<usize> = None;
        // 12-11 S2: the batched DFlash2 route keeps radix off (no retained entries), so its pool takes the 2x cushion
        // (paths/S2/plan.md RA-2 term K: 4 x ceil(8192/64) x 2 + 8).
        #[cfg(feature = "sycl")]
        let q4m_df2_on = q4m_df2.is_some();
        #[cfg(not(feature = "sycl"))]
        let q4m_df2_on = false;
        let default_cushion: usize = match rung_cushion {
            Some(c) => c,
            None if max_concurrent <= 1 || offload_enabled || q4m_df2_on => model::mem_budget::Q4M_OFFLOAD_CUSHION,
            None => 3,
        };
        // GDN snapshot slot default of the offload arm: the installed rung's slots, else `Q4M_OFFLOAD_GDN_SLOTS`.
        let q4m_rung_gdn_default = || -> usize {
            #[cfg(feature = "sycl")]
            if let Some(r) = model::mem_budget::q4m_kv_rung() {
                return r.gdn_slots;
            }
            model::mem_budget::Q4M_OFFLOAD_GDN_SLOTS
        };
        let env_cushion: Option<usize> = std::env::var("LAIATH_POOL_CUSHION")
            .ok()
            .and_then(|s| s.parse().ok());
        let requested_cushion = env_cushion.unwrap_or(default_cushion);

        // #668 — KV-budget-aware cushion clamp. The `cushion_mul` headroom
        // (live session + retained radix entries) multiplies the per-session
        // KV working set, so the device backing grows as
        // `max_concurrent * ctx_blocks * cushion * per_block_kv_bytes`. The
        // 3× default was tuned for Qwen (10 paged FA layers); Gemma 4 has 30
        // paged layers (25 SWA n_kv=8 + 5 FA) → ~3-6× denser per block, so at
        // conc>=2 / max_ctx=10240 the cushion=3 backing alone is ~14 GB and
        // weights+KV overshoot the device. Step the cushion DOWN (never up,
        // never below 1) until weights + KV-backing + a fixed headroom fits the
        // device. No-op when the requested cushion already fits (Qwen's small
        // KV always does), so this never changes the Qwen path. An explicit
        // LAIATH_POOL_CUSHION is honoured as the *ceiling* but still clamped to
        // fit (with a warning) — a hard OOM on this UMA backend corrupts via bad
        // page migration rather than failing cleanly (#528), so fitting wins.
        // P2 (Gemma4 modulo ring): the resident KV backing is now PER-CLASS.
        // FA layers scale with the shared pool (`fa_blocks_for(cushion)`
        // blocks); SWA layers are a FIXED small ring slab of `swa_slab_blocks`
        // blocks (they no longer draw from the pool). So:
        //   fa_per_block_bytes = Σ_FA(stride) × page × 2(bf16) × 2(K+V) × mtp_mul
        //   swa_resident_bytes = swa_slab_blocks × Σ_SWA(stride) × page × 2 × 2 × mtp_mul  (fixed)
        //   total_kv(cushion)  = fa_blocks_for(cushion) × fa_per_block_bytes + swa_resident_bytes
        // For Qwen (no SWA layer) Σ_SWA = 0 → swa_resident_bytes = 0 and
        // fa_per_block_bytes == the old per_block_kv_bytes → strict no-op.
        let mtp_mul: u64 = if mtp_weights.is_some() || mtp_gemma4_weights.is_some() { 2 } else { 1 };
        let (sum_fa_stride, sum_swa_stride): (u64, u64) = {
            let is_gemma4 = weights.config.is_gemma4();
            if is_gemma4 {
                let g4 = weights.config.gemma4();
                let mut fa = 0u64;
                let mut sw = 0u64;
                for lt in layer_types.iter() {
                    match lt {
                        laiath_cache::LayerType::FullAttention =>
                            fa += (g4.fa_kv_heads * g4.fa_head_dim) as u64,
                        laiath_cache::LayerType::SlidingWindow =>
                            sw += (g4.swa_kv_heads * g4.swa_head_dim) as u64,
                        _ => {}
                    }
                }
                (fa, sw)
            } else {
                let n_fa = layer_types.iter()
                    .filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention))
                    .count() as u64;
                (n_fa * (n_kv_heads * head_dim) as u64, 0)
            }
        };
        // bf16 ×2, K+V ×2, page_size, mtp_mul.
        let kv_word_mul: u64 = (page_size as u64) * 2 /*bf16*/ * 2 /*K+V*/ * mtp_mul;
        // Llama (C-KV): n_layers x 2 x n_kv x head_dim x page x bf16, via the
        // pure helper; equals `sum_fa_stride * kv_word_mul` for an all-FA model.
        let is_qwen4exp = matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Exp);
        let is_qwen4moe = matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Moe);
        let fa_per_block_bytes: u64 = if is_qwen4exp {
            // qwen4exp (plan C-KV): compressed layout, 30720 B/token over the 12 FA layers.
            model::arch::qwen4exp_kv::block_bytes(page_size) as u64
        } else if is_qwen4moe {
            // qwen4moe: same compressed layout over its own FA layer count (25600 B/token at 10).
            let n_fa_layers = layer_types.iter()
                .filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention))
                .count();
            model::arch::qwen4moe_kv::block_bytes(page_size, n_fa_layers) as u64
        } else if weights.config.is_llama() || weights.config.is_muse_glimmer() {
            // muse-glimmer: all 52 layers are FullAttention in `layer_types` (full-length blocks, bf16).
            let b = llama_kv_block_bytes(weights.n_layers, n_kv_heads, head_dim, page_size, 2);
            debug_assert_eq!(b, sum_fa_stride * kv_word_mul);
            b
        } else {
            sum_fa_stride * kv_word_mul
        };
        // P4 (Gemma4 SWA per-session ring): the SWA physical slab is now
        // `max_concurrent * swa_slab_blocks` so each concurrent session gets its
        // OWN window ring `[slot*S, (slot+1)*S)` — two Gemma4 sessions writing
        // logical page P no longer collide on the shared `P % S` slot (the P4
        // cross-session corruption fix). `swa_slab_blocks` (S) stays the
        // PER-SESSION ring modulus; only the slab GROWS. At max_concurrent=1 the
        // factor is 1 → byte-identical to P3. Memory cost: at mc=2 the SWA slab
        // doubles (still small — e.g. 2×97×Σ_SWA(stride)×page×2×2 ≈ 1.7 GB).
        let swa_slab_physical_blocks: u64 =
            (max_concurrent.max(1) as u64) * (swa_slab_blocks as u64);
        let swa_resident_bytes: u64 = swa_slab_physical_blocks * sum_swa_stride * kv_word_mul;
        // Back-compat alias for the [mem] logs below (FA-class per-block cost).
        let per_block_kv_bytes: u64 = fa_per_block_bytes;
        // S1 WP3 (C-BUDGET): `LAIATH_MEM_BUDGET_GIB` emulates a total
        // memory budget on UMA only; unset = off (today's read). DiscreteVRAM ignores it.
        let budget_total: Option<u64> = model::mem_budget::budget_bytes()
            .map_err(EngineStateError::ConfigUnsupported)?;
        let budget_uma = matches!(
            gpu.platform_kind(),
            laiath_kernels::gpu::PlatformKind::IntegratedUMA
        );
        let budget_on = budget_total.is_some() && budget_uma;
        let device_cap_bytes: u64 = match budget_total {
            Some(b) if budget_uma => model::mem_budget::device_cap(gpu.global_mem_size(), b),
            _ => gpu.global_mem_size(),
        };
        // C-MRESERVE: qwen4exp MTP request-time bytes (head KV + rollback snapshot + work scratch + prompt-sized
        // hook rows at max_ctx). The standalone trunk cache (state.rs from_session_standalone) is not counted: that
        // branch runs only when the engine has no shared FA backing (built for qwen4exp below unless the
        // DFlash2/DSpark bypass is active), so the KV pool bytes it replaces were never allocated.
        #[cfg(feature = "sycl")]
        let q4e_reserve: model::mem_budget::Q4eMtpReserve = if q4e_mtp.is_some() {
            let n_gdn = weights
                .layer_types
                .iter()
                .filter(|lt| matches!(lt, model::weights::LayerType::Gdn))
                .count();
            let gdn_set = if n_gdn == 0 {
                0u64
            } else {
                let g = weights.config.gdn();
                let elems = g.state_size() + g.qkv_dim() * (g.conv_kernel - 1);
                model::mem_budget::gdn_pool_bytes(n_gdn, 1, elems)
            };
            model::mem_budget::q4e_mtp_reserve(
                // Pre-pool estimate; the post-alloc print recounts head_kv on the pool block count.
                model::forward::qwen4exp_mtp::Qwen4ExpMtpKv::bytes_for(max_ctx),
                gdn_set,
                (model::mtp_qwen4exp::HC * weights.hidden_size * 4) as u64,
                // DA-47: the chunked route holds `c_eff + 1` hook rows at most (`c_eff` resolved above).
                max_ctx.min(c_eff + 1),
                // WP-S1q13: the served draft length (the reader of state.rs, DA-8) sets the checkpoint slots.
                model::mem_budget::q4e_mtp_slots(model::mtp_qwen4moe_policy::parse_k()),
                // 4 B x the `ple_conv_state` element count `Session::new` allocates for qwen4exp.
                if weights.qwen4exp.is_some() {
                    (model::gdn_state_pool::QWEN4EXP_PLE_STATE_ELEMS * std::mem::size_of::<f32>()) as u64
                } else {
                    0
                },
                // The sticky bf16 choice of `session_cache.rs` (`kv_is_bf16`).
                model::bf16_act::is_enabled(),
            )
        } else {
            model::mem_budget::Q4eMtpReserve { head_kv: 0, snapshot: 0, work: 0, hook: 0, total: 0 }
        };
        #[cfg(not(feature = "sycl"))]
        let q4e_reserve: model::mem_budget::Q4eMtpReserve =
            model::mem_budget::Q4eMtpReserve { head_kv: 0, snapshot: 0, work: 0, hook: 0, total: 0 };
        let q4e_dgpu_reserve: u64 = if matches!(
            gpu.platform_kind(),
            laiath_kernels::gpu::PlatformKind::DiscreteVRAM
        ) {
            q4e_reserve.total
        } else {
            0
        };
        // The one binding the dGPU kv_budget and dspark reserve read (the tier slab fit keeps KV_HEADROOM_BYTES).
        let kv_headroom_eff: u64 = KV_HEADROOM_BYTES.saturating_add(q4e_dgpu_reserve);
        // dGPU 3-tier SMoE expert offload (task 10-08-dgpu-smoe-3tier, plan §3.1/§3.8):
        // build the tiered pool BEFORE KV sizing so its VRAM slab is inside
        // `weights_live_bytes`. Never true on IntegratedUMA / Gemma4 / flag off, in
        // which case nothing below runs and the KV sizing is byte-identical.
        let dgpu_tiered: bool = !weights.config.is_gemma4()
            && matches!(
                gpu.platform_kind(),
                laiath_kernels::gpu::PlatformKind::DiscreteVRAM
            )
            && model::expert_ssd_store::moe_ssd_enabled()
            && model::expert_ssd_store::dgpu_tiers_enabled();
        let mut prefill_arena_reserve_bytes: u64 = 0;
        if dgpu_tiered {
            use model::expert_tiers::{dgpu_tier_budget, TierBudgetInputs, OS_RESERVE_BYTES};
            let store_dir = model::expert_ssd_store::moe_ssd_store_dir(&weights.gguf_path);
            // qwen4exp (split GGUF): the shard mmap is the cold tier (WP8b), so the slot size comes from
            // the GGUF expert tensor sizes and no combined store dir is required.
            let slot_bytes = if is_qwen4exp {
                model::expert_shard_source::expert_slot_bytes(weights.gguf(), weights.n_layers, weights.n_experts)
            } else {
                model::expert_host_pool::store_slot_bytes(&store_dir, weights.n_layers)
            };
            if slot_bytes == 0 {
                return Err(EngineStateError::ConfigUnsupported(format!(
                    "dGPU 3-tier expert pool: no combined SSD expert store under {} \
                     (set LAIATH_MOE_DGPU_TIERS=0 to use the legacy pool)",
                    store_dir.display()
                )));
            }
            // Prefill arena (2 slots) is built lazily later; reserve it explicitly.
            // Per-slot capacity = max over layers of the exact layer image size,
            // falling back to the conservative (Q8_0) bound if dtypes are unsupported.
            // qwen4exp: its expert dtypes (IQ2_S / Q2_0 / ...) are not in the SOA table, so the
            // conservative Q8_0 bound would apply (~2.9x the real layer image); use the GGUF layer image.
            let arena_layer_cap: usize = if is_qwen4exp {
                model::expert_shard_source::layer_image_bytes(weights.gguf(), weights.n_layers)
            } else {
                weights
                .layers
                .iter()
                .map(|l| {
                    model::prefill_soa_arena::exact_layer_capacity_bytes(
                        l.moe.gate_exp_dtype,
                        l.moe.up_exp_dtype,
                        l.moe.down_exp_dtype,
                        weights.n_experts,
                        weights.intermediate_size,
                        weights.hidden_size,
                    )
                })
                .collect::<Result<Vec<usize>, _>>()
                .ok()
                .and_then(|v| v.into_iter().max())
                .unwrap_or_else(|| {
                    model::prefill_soa_arena::conservative_capacity_bytes(
                        weights.n_experts,
                        weights.intermediate_size,
                        weights.hidden_size,
                    )
                })
            };
            // plan 10-10 §3.2: 2 rings x (layer image + STG staging slots of one slot stride).
            let staging_slots = model::expert_ssd_store::prefill_staging_slots() as u64;
            prefill_arena_reserve_bytes =
                2 * (arena_layer_cap as u64 + staging_slots * slot_bytes as u64);
            // C-B4: the qwen4exp prefill fit check reads this value.
            #[cfg(feature = "sycl")]
            model::forward::qwen4exp_prefill::set_prefill_arena_reserve(prefill_arena_reserve_bytes);
            // 2L pinned (PrefillSoaPipeline slots) + 2L tiered layer images.
            let prefill_host_bytes = 4 * arena_layer_cap;
            let mem_available = laiath_kernels::gpu::host_available_memory_bytes();
            let inputs = TierBudgetInputs {
                slot_bytes,
                total_experts: weights.n_layers * weights.n_experts,
                n_experts_per_layer: weights.n_experts,
                pool_fraction: model::expert_ssd_store::moe_ssd_pool_fraction(),
                host_request_bytes: model::expert_ssd_store::moe_host_tier_mb_for(is_qwen4exp) << 20,
                mem_available,
                // Predicted: the host KV tier is built later (and only if it is accepted).
                host_kv_bytes: model::host_blob_store::HOST_BLOB_STORE_BUDGET_BYTES,
                prefill_host_bytes,
                os_reserve_bytes: OS_RESERVE_BYTES,
                device_cap: device_cap_bytes,
                weights_live: laiath_kernels::vram_tracker::snapshot().0 as u64,
                prefill_arena_reserve: prefill_arena_reserve_bytes,
                // The slab fit keeps the plain headroom: KV_HEADROOM_BYTES already covers the MTP scratch (see its
                // definition below), and the q4e reserve is enforced by kv_budget_bytes and the measured post-alloc
                // `[q4e_mtp] reserve ... fits=` check. Adding it here refused V01 (needed 34406430336 > cap 34242297856).
                kv_headroom: KV_HEADROOM_BYTES,
            };
            let mut budget = dgpu_tier_budget(&inputs)
                .map_err(|e| EngineStateError::ConfigUnsupported(e.to_string()))?;
            let host_budget_pass: bool;
            // Host pinned budget (plan 10-10 §3.4 (c), RT-11): N2*S + 2 pinned rings + host KV
            // must fit the host-wide TTM limit (minus 1 GiB) and MemAvailable. On failure the
            // host tier is shrunk to fit (coverage_full then 0 -> the slot table turns off).
            {
                use model::expert_tiers::{host_budget_ok, read_ttm_limit_bytes, HostBudgetInputs};
                let ttm_limit = read_ttm_limit_bytes();
                let hb = host_budget_ok(&HostBudgetInputs {
                    n2: budget.host_slots_max,
                    slot_bytes: slot_bytes as u64,
                    ring_bytes: 2 * arena_layer_cap as u64,
                    kv_h_bytes: inputs.host_kv_bytes as u64,
                    ttm_limit,
                    mem_available,
                    os_reserve: inputs.os_reserve_bytes as u64,
                });
                eprintln!(
                    "[moe_tiers] host_budget pinned_total={} ttm_limit={} mem_available={} ok={}",
                    hb.pinned_total,
                    ttm_limit.map(|b| b.to_string()).unwrap_or_else(|| "unknown".to_string()),
                    mem_available.map(|b| b.to_string()).unwrap_or_else(|| "unknown".to_string()),
                    hb.ok as u8,
                );
                host_budget_pass = hb.ok;
                if !hb.ok {
                    let n2_min = inputs.n_experts_per_layer + 1;
                    let n2 = hb.fit_n2.max(n2_min);
                    let mut shrunk = inputs.clone();
                    shrunk.host_request_bytes = n2 * slot_bytes;
                    budget = dgpu_tier_budget(&shrunk)
                        .map_err(|e| EngineStateError::ConfigUnsupported(e.to_string()))?;
                    budget.host_shrunk = true;
                    eprintln!(
                        "[moe_tiers] host_budget shrink n2={} host_slots_max={} coverage_full={}",
                        hb.fit_n2, budget.host_slots_max, budget.coverage_full as u8
                    );
                }
            }
            let mem_avail_s = mem_available
                .map(|b| b.to_string())
                .unwrap_or_else(|| "unknown".to_string());
            eprintln!(
                "[moe_tiers] init platform=DiscreteVRAM slot_bytes={} pool_fraction={} \
                 vram_slots={} vram_pool_bytes={} host_requested_bytes={} host_budget_bytes={} \
                 host_slots_max={} mem_available={} host_kv_bytes={} prefill_host_bytes={} \
                 os_reserve={} total_experts={} coverage_full={}",
                slot_bytes,
                inputs.pool_fraction,
                budget.vram_slots,
                budget.vram_slots * slot_bytes,
                inputs.host_request_bytes,
                budget.host_budget_bytes,
                budget.host_slots_max,
                mem_avail_s,
                inputs.host_kv_bytes,
                inputs.prefill_host_bytes,
                inputs.os_reserve_bytes,
                inputs.total_experts,
                budget.coverage_full as u8,
            );
            if budget.host_shrunk {
                eprintln!(
                    "[moe_tiers] host_tier_shrunk requested={} granted={} mem_available={}",
                    inputs.host_request_bytes, budget.host_budget_bytes, mem_avail_s
                );
            }
            // 10-20 plan §3.7: CPU-expert window buffers hold max_concurrent * (K + 1) rows. K (the MTP draft depth,
            // `qwen_mtp_draft_size`: LAIATH_MTP_DRAFT_SIZE clamp 1..=8, default 2) is applied even without MTP (over-size only).
            let mtp_k = std::env::var("LAIATH_MTP_DRAFT_SIZE")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|k| k.clamp(1, 8))
                .unwrap_or(2);
            model::cpu_expert::set_seq_cap_hint(model::cpu_expert::seq_cap_for(max_concurrent.max(1), mtp_k));
            weights
                .init_decode_ssd_pool_tiered(&gpu, &budget, host_budget_pass)
                .map_err(|e| EngineStateError::ConfigUnsupported(format!(
                    "dGPU 3-tier expert pool init failed: {e:#}"
                )))?;
        } else if weights.n_experts > 0 {
            // 10-20 plan §3.3 / D30: no tiered table on this boot -> the one `[moe_cpu] init` line, off (table_off).
            model::cpu_expert::init_at_table_activation(&weights, None, false);
        }
        let weights_live_bytes: u64 = laiath_kernels::vram_tracker::snapshot().0 as u64;
        // Fixed headroom for decode/prefill scratch, the MTP scratch pool(s),
        // and a safety margin against the UMA backend's no-clean-OOM behaviour.
        const KV_HEADROOM_BYTES: u64 = MOE_FIT_HEADROOM_BYTES;
        // UMA budget: the DFlash2 drafter's host selector codebooks are outside the device tracker.
        let draft_host: u64 = if budget_on {
            dflash2_weights.as_ref().map_or(0, |w| w.host_bytes())
        } else {
            0
        };
        let kv_budget_bytes: u64 = model::mem_budget::kv_budget_after_draft(
            device_cap_bytes
                .saturating_sub(weights_live_bytes)
                .saturating_sub(prefill_arena_reserve_bytes)
                .saturating_sub(kv_headroom_eff),
            draft_host,
        );
        // S1 WP3 (C-BUDGET): one `[mem_budget]` line, after weights_live is final.
        if let Some(b) = budget_total {
            if budget_uma {
                let (_, mem_avail) = model::mem_budget::read_meminfo();
                let mem_avail = mem_avail.unwrap_or(0);
                eprintln!(
                    "[mem_budget] budget_bytes={b} unit=GiB os_reserve={} mem_available={mem_avail} \
                     budget_available={} sysman={} weights_live={weights_live_bytes} \
                     device_cap={device_cap_bytes} kv_budget={kv_budget_bytes} draft_host={draft_host}",
                    model::expert_tiers::OS_RESERVE_BYTES as u64,
                    model::mem_budget::budget_available(mem_avail, b, weights_live_bytes),
                    gpu.global_mem_size(),
                );
            } else {
                eprintln!("[mem_budget] ignored platform=DiscreteVRAM");
            }
        }
        if dgpu_tiered {
            eprintln!(
                "[moe_tiers] kv device_cap={} weights_live={} prefill_arena_reserve={} \
                 headroom={} kv_budget={}",
                device_cap_bytes,
                weights_live_bytes,
                prefill_arena_reserve_bytes,
                KV_HEADROOM_BYTES,
                kv_budget_bytes,
            );
        }
        // FA-class pool blocks for a given cushion (SWA no longer draws here).
        let fa_blocks_for = |cushion: usize| -> u64 {
            ((max_concurrent.max(1) * fa_blocks * cushion + 8).max(64)) as u64
        };
        // LAIATH_POOL_BLOCKS override (parsed once; also used for the pool size below).
        let pool_blocks_override = std::env::var("LAIATH_POOL_BLOCKS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&b| b >= 64);
        // WP-DR1 (plan-radix-dspark §3.1-3.2, §4.4, RT-27): resolve the DSpark radix
        // switch ONCE here (default ON for MiniCPM5 and Inkling2Loop; `LAIATH_DSPARK_RADIX=0|1` overrides).
        // Resolved = requested && no MTP && the draft sub-pool fits the
        // usable ceiling at cushion 1. Switch off: nothing below changes (draft bytes are 0).
        let dr_mtp_present = mtp_weights.is_some() || mtp_gemma4_weights.is_some();
        let dr_requested = dspark_weights.is_some()
            && dspark_radix_active(dspark_radix_default_on(weights.config.arch_tag()));
        if dr_requested && dr_mtp_present {
            eprintln!("[dspark_radix] refused reason=mtp_present");
        }
        let mut dr_dims: Option<(usize, usize)> = dspark_weights.as_ref().and_then(|dw| {
            // Dims come from the loaded draft (never constants, RT-23).
            dspark_radix_pool_dims(dw.layers.len(), dw.n_kv_heads, dw.head_dim, dr_mtp_present, dr_requested)
        });
        // draft_per_block_bytes = page_size * 2 (K+V) * L_d * n_kv_d * hd_d * 2 (bf16).
        let dr_draft_block = |d: Option<(usize, usize)>| -> u64 {
            d.map_or(0, |(l_d, stride_d)| (page_size as u64) * 2 * 2 * (l_d as u64) * (stride_d as u64))
        };
        // Inkling2's real per-block target bytes are `inkling2_block_bytes()` (all global ranks);
        // the generic `sum_fa_stride * kv_word_mul` above undercounts them (C-RADIX-SUBPOOL).
        let fa_per_block_target_bytes: u64 = if weights.config.is_inkling2_loop() {
            inkling2_block_bytes() as u64
        } else {
            fa_per_block_bytes
        };
        let mut dr_budget_bytes: u64 = kv_budget_bytes;
        if dr_dims.is_some() {
            let uma = matches!(gpu.platform_kind(), laiath_kernels::gpu::PlatformKind::IntegratedUMA);
            // RT-34: this hook sits in the DSpark radix branch (`dr_dims.is_some()`), so the
            // budget knob changes `host_avail` only when a dspark draft is loaded; the
            // qwen4moe AR effect of the knob comes through `device_cap -> kv_budget -> kv_fit`.
            let host_avail = if uma {
                match budget_total {
                    Some(b) => laiath_kernels::gpu::host_available_memory_bytes()
                        .map(|a| model::mem_budget::budget_available(a, b, weights_live_bytes)),
                    None => laiath_kernels::gpu::host_available_memory_bytes(),
                }
            } else {
                None
            };
            // host_avail is read here, after the weights (and the device arenas) are resident
            // in host RAM on UMA, so it already excludes them: subtracting weights_live again
            // double-counts them (VR4: have_mib=0 cap_src=host_avail on a 26 GB box).
            let reserve = prefill_arena_reserve_bytes.saturating_add(kv_headroom_eff);
            let env_cap = std::env::var("LAIATH_DSPARK_RADIX_CAP_MB")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|mb| mb.saturating_mul(1024 * 1024));
            let (cap, cap_src) = dspark_radix_cap_bytes(kv_budget_bytes, host_avail, reserve, env_cap);
            dr_budget_bytes = cap;
            let per = fa_per_block_target_bytes + dr_draft_block(dr_dims);
            let total_at = |c: usize| fa_blocks_for(c).saturating_mul(per).saturating_add(swa_resident_bytes);
            let mut c = requested_cushion.max(1);
            while env_cushion.is_none() && c > 1 && total_at(c) > cap {
                c -= 1;
            }
            let need = match pool_blocks_override {
                Some(b) => (b as u64).saturating_mul(per).saturating_add(swa_resident_bytes),
                None => total_at(c),
            };
            if need > cap {
                eprintln!(
                    "[dspark_radix] refused reason=budget need_mib={} have_mib={} cap_src={}",
                    need / (1024 * 1024),
                    cap / (1024 * 1024),
                    cap_src.as_str(),
                );
                dr_dims = None;
                dr_budget_bytes = kv_budget_bytes;
            }
        }
        let dspark_radix_on: bool = dr_dims.is_some();
        let draft_per_block_bytes: u64 = dr_draft_block(dr_dims);
        // From here every consumer sees the draft bytes (the `mtp_mul` pattern); the target
        // term alone is `fa_per_block_target_bytes` for the `[dspark_radix] pool` line.
        let fa_per_block_bytes: u64 = fa_per_block_target_bytes + draft_per_block_bytes;
        // Pool SIZING / FITTING bytes per block: trunk + the qwen4exp MTP head pool (indexed by trunk
        // block ids, DA-44; the q4m `mtp_mul` precedent). Allocation and reporting keep the trunk bytes.
        #[cfg(feature = "sycl")]
        let kv_plan_per_block_bytes: u64 = model::mem_budget::kv_plan_per_block_bytes(
            fa_per_block_bytes,
            q4e_mtp.is_some(),
            page_size,
        );
        #[cfg(not(feature = "sycl"))]
        let kv_plan_per_block_bytes: u64 = fa_per_block_bytes;
        // Total resident KV backing bytes at `cushion` (FA scales, SWA fixed).
        let total_kv_bytes = |cushion: usize| -> u64 {
            fa_blocks_for(cushion).saturating_mul(kv_plan_per_block_bytes)
                .saturating_add(swa_resident_bytes)
        };
        // SCOPE: only auto-clamp for Gemma 4, and only when the cushion was NOT
        // explicitly set. Gemma 4 is the model whose 30 paged layers (25 SWA
        // n_kv=8 + 5 FA) make the cushion=3 backing overshoot at conc>=2; the
        // Qwen path (10 paged FA layers) runs right at the device edge at
        // cushion=3 in production and a static weights-snapshot budget over-reads
        // its transient post-load footprint, so clamping Qwen here would falsely
        // drop it to cushion=1 and regress the shipped CONCURRENT-MTP profile.
        // An explicit LAIATH_POOL_CUSHION is the operator's call — honour it
        // verbatim (the eager backing alloc will surface a real OOM if it truly
        // doesn't fit, same as before this change).
        // S1 WP3 (plan 6.3 design revision items 1-2): `budget_on` (knob set AND UMA) adds the
        // clamp and counts the GDN snapshot pool; knob off: budget_gdn = 0, clamp unchanged.
        // WP-M2 (C-MGATE): with the Qwen4Moe MTP head loaded (scratch `q4m_mtp` built) the rollback snapshot
        // (one GDN state set + bf16 shadows + PLE conv state) is a request-time allocation outside every gate;
        // its bytes are the `mtp` term of `kv_fit` and the GDN slots absorb it. The MTP KV (K) sits in the scratch
        // allocated before `weights_live` was read, so it is already inside `kv_budget` and not added again.
        #[cfg(feature = "sycl")]
        let mtp_loaded: bool = q4m_mtp.is_some() || q4m_batch.is_some() || q4e_mtp.is_some();
        #[cfg(not(feature = "sycl"))]
        let mtp_loaded: bool = false;
        // WP-S1q6: per-session MTP terms counted in `budget_mtp` (M with the batch engine, 1 solo, 0 no head).
        #[cfg(feature = "sycl")]
        let mtp_sessions: usize = if q4m_batch.is_some() { max_concurrent } else { usize::from(q4m_mtp.is_some()) };
        #[cfg(not(feature = "sycl"))]
        let mtp_sessions: usize = 0;
        #[cfg(feature = "sycl")]
        let batch_on: bool = q4m_batch.is_some();
        #[cfg(not(feature = "sycl"))]
        let batch_on: bool = false;
        let mut budget_mtp: u64 = 0;
        let mut gdn_slots_resolved: Option<usize> = None;
        let budget_gdn: u64 = if budget_on {
            // N3 (#369 WP7): the Inkling-2 conv pool is 48 application layers x 19968 f32 per slot
            // (3,833,856 B), no recurrent state; its slots go through the same snapshot-slot rule.
            let inkling_conv = weights.config.is_inkling2_loop();
            let n_gdn_layers = if inkling_conv {
                model::arch::inkling2_loop::kv::N_SLOTS
            } else {
                weights
                    .layer_types
                    .iter()
                    .filter(|lt| matches!(lt, model::weights::LayerType::Gdn))
                    .count()
            };
            let (slot_bytes, elems) = if inkling_conv {
                let elems = model::arch::inkling2_loop::kv::CONV_ROWS * model::arch::inkling2_loop::kv::CONV_STRIDE;
                (model::mem_budget::gdn_pool_bytes(n_gdn_layers, 1, elems), elems)
            } else if n_gdn_layers == 0 {
                (0u64, 0usize)
            } else {
                let g = weights.config.gdn();
                let elems = g.state_size() + g.qkv_dim() * (g.conv_kernel - 1);
                (model::mem_budget::gdn_pool_bytes(n_gdn_layers, 1, elems), elems)
            };
            #[cfg(feature = "sycl")]
            if mtp_loaded {
                let ple_elems = weights
                    .qwen4moe
                    .as_ref()
                    .map_or(0, |g| model::arch::qwen4moe_ple::ple_state_elems(&g.ple_params));
                // PR #297 per-row rollback: `Qwen4MoeRowSnaps::ensure(.., ids.len() - 1)` allocates K slots, each one
                // f32 GDN state + conv set and one PLE conv state, no bf16 shadows (qwen4moe_verify.rs `ensure`).
                // `LAIATH_Q4M_MTP_REPLAY=1` instead takes the lazy single snapshot (one set + bf16 shadows, counted
                // conservatively as half of the f32 set).
                let k_rows = parse_k() as u64;
                let replay = std::env::var("LAIATH_Q4M_MTP_REPLAY").ok().as_deref() == Some("1");
                let (sets, shadow) = if replay { (1, slot_bytes / 2) } else { (k_rows, 0) };
                if q4m_batch.is_some() {
                    // Batch engine (plan C-MEM): M x S_sess, S_sess = what `Qwen4MoeRowSnaps::ensure(.., K)` holds
                    // (K slots of one GDN state + conv set and a PLE conv state, plus the lazy replay logs). The
                    // head KV of each session is a slot of the engine MTP sub-pool, inside the KV pool.
                    let log_elems = if model::forward::qwen4moe_verify::verify_gdn_lazy() {
                        laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROW * laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROWS
                    } else {
                        0
                    };
                    let conv_len = {
                        let g = weights.config.gdn();
                        g.qkv_dim() * (g.conv_kernel - 1)
                    };
                    let s_sess = model::mem_budget::q4m_sess_bytes(
                        slot_bytes, ple_elems, k_rows as usize, n_gdn_layers, log_elems, conv_len,
                    );
                    budget_mtp = s_sess.saturating_mul(max_concurrent as u64);
                } else {
                    budget_mtp = model::mtp_qwen4moe::Qwen4MoeMtpKv::gate_bytes(
                        max_ctx, true, slot_bytes * sets, shadow, ple_elems * sets as usize,
                    );
                }
            } else if let Some(dw) = dflash2_weights.as_ref() {
                // DFlash2 verify (Qwen4Moe solo): the row-snapshot ring holds block_size - 1 rows, each one f32 GDN
                // state + conv set and a PLE conv state, plus the lazy replay logs: the same term as the batch-engine
                // branch above (plan 7.2 item 4), rows read from the loaded drafter config.
                let ple_elems = weights
                    .qwen4moe
                    .as_ref()
                    .map_or(0, |g| model::arch::qwen4moe_ple::ple_state_elems(&g.ple_params));
                let log_elems = if model::forward::qwen4moe_verify::verify_gdn_lazy() {
                    laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROW * laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROWS
                } else {
                    0
                };
                let conv_len = {
                    let g = weights.config.gdn();
                    g.qkv_dim() * (g.conv_kernel - 1)
                };
                budget_mtp = model::mem_budget::q4m_sess_bytes(
                    slot_bytes, ple_elems, dw.block_size.saturating_sub(1), n_gdn_layers, log_elems, conv_len,
                );
            }
            // qwen4exp: the scratch allocates lazily at the first MTP request, so it is a request-time allocation
            // outside every gate: the C-MRESERVE terms (head KV + rollback snapshot + work scratch + hook rows).
            // Replaces (not adds to) the qwen4moe term; `reserve.total` is the same value the dGPU arm counts.
            #[cfg(feature = "sycl")]
            if q4e_mtp.is_some() {
                budget_mtp = q4e_reserve.total;
            }
            // kv_pool at the smallest cushion the clamp below can reach (kv_pool is fixed first; the slots absorb
            // the MTP terms). An explicit cushion / pool-blocks override that grows it is caught by `kv_fit`.
            let pool_cushion = if env_cushion.is_some() { requested_cushion.max(1) } else { 1 };
            let kv_pool_est = match pool_blocks_override {
                Some(b) => (b as u64).saturating_mul(kv_plan_per_block_bytes),
                None => (kv_pool_lower_blocks(max_concurrent, fa_blocks, pool_cushion) as u64)
                    .saturating_mul(kv_plan_per_block_bytes),
            };
            let gdn_reserved_gate: usize = std::env::var("LAIATH_GDN_RESERVED_LIVE")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or((max_concurrent + 1) as u32) as usize;
            let (gdn_slots, gdn_src) = model::mem_budget::gdn_snapshot_slots(
                std::env::var("LAIATH_GDN_SNAPSHOT_SLOTS").ok().and_then(|s| s.parse::<u32>().ok()),
                if q4m_offload_gdn_arm {
                    q4m_rung_gdn_default()
                } else if offload_enabled {
                    12
                } else {
                    16
                },
                kv_budget_bytes,
                kv_pool_est,
                budget_mtp,
                slot_bytes,
                gdn_reserved_gate,
                budget_on,
                mtp_loaded || dflash2_weights.is_some(),
                if mtp_loaded { model::mem_budget::GdnHelper::Mtp } else { model::mem_budget::GdnHelper::Dflash2 },
            )
            .map_err(|msg| {
                eprintln!("{msg}");
                if batch_on {
                    eprintln!(
                        "[q4m_batch] refuse max_concurrent={max_concurrent} reason=budget need={} kv_budget={kv_budget_bytes}",
                        kv_pool_est.saturating_add(budget_mtp)
                    );
                }
                EngineStateError::ConfigUnsupported(msg)
            })?;
            eprintln!(
                "[mem_budget] gdn_slots={gdn_slots} source={gdn_src} reserved={gdn_reserved_gate} slot_bytes={slot_bytes}"
            );
            gdn_slots_resolved = Some(gdn_slots);
            if n_gdn_layers == 0 || gdn_slots == 0 {
                0
            } else {
                // Inkling-2: the live conv slots (one per concurrent session) come on top of the snapshot slots.
                let live_extra = if inkling_conv { max_concurrent.max(1) } else { 0 };
                model::mem_budget::gdn_pool_bytes(n_gdn_layers, gdn_slots + live_extra, elems)
            }
        } else {
            0
        };
        let clamp_enabled =
            (weights.config.is_gemma4() || dgpu_tiered || dspark_radix_on || budget_on)
                && env_cushion.is_none();
        let mut cushion_mul = requested_cushion.max(1);
        while clamp_enabled
            && cushion_mul > 1
            && total_kv_bytes(cushion_mul).saturating_add(budget_gdn).saturating_add(budget_mtp)
                > dr_budget_bytes
        {
            cushion_mul -= 1;
        }
        if cushion_mul != requested_cushion {
            eprintln!(
                "[mem] KV-budget clamp: cushion {requested_cushion} -> {cushion_mul} \
                 (fa_per_block={:.1} MB, swa_resident={:.1} MB (ring {swa_slab_blocks} blk), \
                 total_kv={:.1} GB, fa_blocks={fa_blocks}, max_concurrent={max_concurrent}, \
                 weights={:.1} GB, device_cap={:.1} GB, headroom={:.1} GB, kv_budget={:.1} GB). \
                 Set LAIATH_POOL_CUSHION to override (still clamped to fit).",
                per_block_kv_bytes as f64 / 1e6,
                swa_resident_bytes as f64 / 1e6,
                total_kv_bytes(cushion_mul) as f64 / 1e9,
                weights_live_bytes as f64 / 1e9,
                device_cap_bytes as f64 / 1e9,
                KV_HEADROOM_BYTES as f64 / 1e9,
                kv_budget_bytes as f64 / 1e9,
            );
        }
        // DSpine init budget, pool half (plan C-INITGATE, RT-69): the slots are already in
        // `weights_live_bytes`; when the KV pool at the cushion the BlockPool uses plus the GDN
        // per-token pool do not fit the KV budget, init fails with `DSPINE_INIT_BUDGET`, never a
        // clamp or a later pool OOM. An explicit LAIATH_POOL_BLOCKS is the operator's pool size.
        #[cfg(feature = "sycl")]
        if let Some(ds) = dspine_spec.as_ref() {
            let g = weights.config.gdn();
            let n_gdn = weights
                .layer_types
                .iter()
                .filter(|lt| matches!(lt, model::weights::LayerType::Gdn))
                .count();
            // The `GdnPertokPool::ensure_cap` conditions.
            let f32_state = std::env::var("LAIATH_GDN_VERIFY_F32STATE").ok().as_deref() != Some("0");
            let bf16_state = !f32_state || (g.s_k, g.s_v) != (128, 128);
            let pertok = dspine_pertok_bytes(
                ds.slots.len(),
                ds.width,
                n_gdn,
                g.state_size(),
                g.qkv_dim() * (g.conv_kernel - 1),
                bf16_state,
                f32_state,
            );
            let pool = total_kv_bytes(cushion_mul);
            if let Some(line) = dspine_pool_gate_line(
                pool_blocks_override.is_some(),
                pool,
                pertok,
                kv_budget_bytes,
                ds.slots.len(),
                dspine_init_slot_bytes,
                cushion_mul,
                ds.width,
            ) {
                eprintln!("{line}");
                tracing::error!("{line}");
                return Err(EngineStateError::ConfigUnsupported(format!(
                    "{line}: KV pool + GDN per-token pool {} B does not fit",
                    pool.saturating_add(pertok)
                )));
            }
        }
        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!(
                "[mem] BlockPool sizing: max_concurrent={} cushion_mul={} \
                 (default={}, requested={}, offload={}, env override = {}) fa_blocks={} \
                 swa_slab_blocks={} c_eff={} fa_per_block={:.1}MB swa_resident={:.1}MB \
                 total_kv={:.1}GB kv_budget={:.1}GB",
                max_concurrent,
                cushion_mul,
                default_cushion,
                requested_cushion,
                offload_enabled,
                env_cushion.map(|c| c.to_string()).as_deref().unwrap_or("<unset>"),
                fa_blocks,
                swa_slab_blocks,
                c_eff,
                per_block_kv_bytes as f64 / 1e6,
                swa_resident_bytes as f64 / 1e6,
                total_kv_bytes(cushion_mul) as f64 / 1e9,
                kv_budget_bytes as f64 / 1e9,
            );
        }
        // `LAIATH_POOL_BLOCKS` DIRECT override (pool-redesign §6): decouple the
        // resident KV pool size from `max_ctx`. Under NVMe offload the pool only
        // needs to hold the ACTIVE working set (one session's current prompt +
        // restore/new-alloc headroom); cold/older prefixes live on disk and are
        // restored on demand. The default `ctx_blocks * cushion` ties the pool
        // to the FULL addressable context, which forces a memory-vs-coverage
        // bind: a large `max_ctx` (needed so a long multi-turn conversation
        // doesn't `context overflow`) would demand a pool too big for the GPU.
        // The direct override lets `max_ctx` be large (no overflow) while the
        // pool stays sized to fit memory (offload absorbs the overflow).
        //
        // P2 (Gemma4 SWA modulo-ring small slab, §5.6): the shared BlockPool now
        // serves the FA CLASS ONLY — the SWA class no longer draws BlockIds from
        // it (its physical slab is a SMALL ring of `swa_slab_blocks` slots
        // addressed by `P % S`, allocated separately by `alloc_per_layer`). So
        // the pool is sized to `fa_blocks` (= ctx_blocks), NOT `ctx_blocks` for
        // all 30 layers. This is what makes a 32K single prompt fit: at
        // --max-ctx 33792 the FA pool is 528 blocks while the SWA ring is ~97
        // blocks (vs the old 30×528-block resident KV). The `LAIATH_POOL_BLOCKS`
        // direct override still wins (operators can shrink under offload). For
        // Qwen `fa_blocks == ctx_blocks` and there is no SWA class → identical.
        let pool_blocks = match pool_blocks_override {
            Some(b) => b,
            None => {
                let lower_blocks = kv_pool_lower_blocks(max_concurrent, fa_blocks, cushion_mul);
                // R19 KV auto-grow (plan §3.8): dGPU-tiered Qwen only, and only when
                // the operator set neither LAIATH_POOL_CUSHION nor LAIATH_POOL_BLOCKS.
                if dgpu_tiered && env_cushion.is_none() {
                    use model::expert_tiers::{dgpu_kv_pool_blocks, KvFillInputs};
                    let n_gdn_layers = weights
                        .layer_types
                        .iter()
                        .filter(|lt| matches!(lt, model::weights::LayerType::Gdn))
                        .count();
                    let gdn_reserved: usize = std::env::var("LAIATH_GDN_RESERVED_LIVE")
                        .ok()
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or((max_concurrent + 1) as u32)
                        as usize;
                    // dGPU-tiered path: the budget knob is off here (UMA only), so the helper returns env/default.
                    let (gdn_slots, gdn_src) = model::mem_budget::gdn_snapshot_slots(
                        std::env::var("LAIATH_GDN_SNAPSHOT_SLOTS").ok().and_then(|s| s.parse::<u32>().ok()),
                        if offload_enabled { 12 } else { 16 },
                        kv_budget_bytes,
                        0,
                        0,
                        0,
                        gdn_reserved,
                        false,
                        mtp_loaded,
                        model::mem_budget::GdnHelper::Mtp,
                    )
                    .map_err(|msg| {
                        eprintln!("{msg}");
                        EngineStateError::ConfigUnsupported(msg)
                    })?;
                    eprintln!("[mem_budget] gdn_slots={gdn_slots} source={gdn_src} reserved={gdn_reserved}");
                    // GDN pool is built after weights_live is read -> always subtracted
                    // (conservative if the pool ends up skipped).
                    let gdn_pool_bytes: u64 = if n_gdn_layers == 0 || gdn_slots == 0 {
                        0
                    } else {
                        let g = weights.config.gdn();
                        let elems = g.state_size() + g.qkv_dim() * (g.conv_kernel - 1);
                        model::mem_budget::gdn_pool_bytes(n_gdn_layers, gdn_slots, elems)
                    };
                    let fill = dgpu_kv_pool_blocks(&KvFillInputs {
                        kv_budget: kv_budget_bytes,
                        gdn_pool_bytes,
                        fa_per_block_bytes: kv_plan_per_block_bytes,
                        lower_blocks: lower_blocks as u64,
                        max_ctx,
                        page_size,
                        max_concurrent: max_concurrent.max(1),
                        gdn_snapshot_slots: gdn_slots.saturating_sub(gdn_reserved),
                        bonus_bytes: model::expert_ssd_store::moe_kv_bonus_mb() << 20,
                    });
                    eprintln!(
                        "[moe_tiers] kv_fill fa_per_block={} gdn_slots={} reserved={} gdn_pool={} \
                         kv_budget={} bonus_bytes={} bonus_blocks={} lower={} fill={} upper={} pool_blocks={} bound={} head_per_block={}",
                        fa_per_block_bytes,
                        gdn_slots,
                        gdn_reserved,
                        gdn_pool_bytes,
                        kv_budget_bytes,
                        model::expert_ssd_store::moe_kv_bonus_mb() << 20,
                        fill.bonus_blocks,
                        lower_blocks,
                        fill.fill,
                        fill.upper,
                        fill.pool_blocks,
                        fill.bound.as_str(),
                        kv_plan_per_block_bytes - fa_per_block_bytes,
                    );
                    fill.pool_blocks as usize
                } else {
                    lower_blocks
                }
            }
        };
        // Inkling-2 (N5): `P = max_concurrent * ceil(max_ctx/64) + 8` through the one sizing helper (an
        // override below `logical + 1` refuses the load); one pool block spans the 8 global ranks.
        // The Inkling arm reads the override unfiltered: the generic `>= 64` filter above would drop a valid
        // Inkling P such as 40 at max_ctx 2048 (floor `logical + 1`, checked by the helper); 0 stays "unset".
        let i2_override: Option<usize> = if weights.config.is_inkling2_loop() {
            inkling2_pool_override(std::env::var("LAIATH_POOL_BLOCKS").ok().as_deref())
        } else {
            None
        };
        let (pool_blocks, fa_per_block_bytes) = if weights.config.is_inkling2_loop() {
            let p = inkling2_pool_blocks(max_ctx, max_concurrent, i2_override)
                .map_err(EngineStateError::ConfigUnsupported)?;
            (p, inkling2_block_bytes() as u64)
        } else {
            (pool_blocks, fa_per_block_bytes)
        };
        // Inkling-2 application-rank table (8 global, 40 SWA, in application order); `None` for every other arch.
        let inkling2_slots: Option<Vec<bool>> = if weights.config.is_inkling2_loop() {
            use model::arch::inkling2_loop::forward as i2f;
            let cfg = weights.config.inkling2.as_ref().ok_or_else(|| {
                EngineStateError::ConfigUnsupported("inkling2_loop: config has no inkling2 section".to_string())
            })?;
            let apps = i2f::build_apps(cfg).map_err(|e| EngineStateError::ConfigUnsupported(e.to_string()))?;
            Some(i2f::slot_globals(&apps))
        } else {
            None
        };
        // S1 WP3 (plan 6.3 design revision item 3): with the budget
        // knob on, the final pool (after any LAIATH_POOL_BLOCKS / LAIATH_POOL_CUSHION override)
        // plus the GDN snapshot pool must fit kv_budget; loud refusal, never a silent shrink.
        if budget_on {
            let kv_pool_bytes = (pool_blocks as u64).saturating_mul(kv_plan_per_block_bytes);
            match model::mem_budget::kv_fit(
                kv_pool_bytes,
                budget_gdn,
                budget_mtp,
                kv_budget_bytes,
                cushion_mul,
                pool_blocks,
                max_ctx,
                mtp_sessions,
            ) {
                Ok(line) => eprintln!("{line}"),
                Err(msg) => {
                    eprintln!("{msg}");
                    if batch_on {
                        eprintln!(
                            "[q4m_batch] refuse max_concurrent={max_concurrent} reason=budget need={} kv_budget={kv_budget_bytes}",
                            kv_pool_bytes.saturating_add(budget_gdn).saturating_add(budget_mtp)
                        );
                    }
                    return Err(EngineStateError::ConfigUnsupported(msg));
                }
            }
        }
        // `block_size_bytes` fix (found while validating
        // docs/architecture/adr-pin-device-only.md live): this used to pass
        // `max_ctx` (a TOKEN count, e.g. 4096) where `BlockPool::with_blocks`
        // documents its 2nd param as the byte size of ONE block. `block_size_bytes`
        // is self-cancelling for `total_blocks`/capacity (`BlockPool::new`
        // computes `total_bytes / block_size_bytes` from `total_bytes =
        // num_blocks * block_size_bytes`, so it always resolves back to
        // `num_blocks` regardless of the value passed) and has exactly one
        // other real consumer in the whole tree
        // (`engine_cache_control`'s `total_pool_bytes = pool.total_blocks() *
        // pool.block_size_bytes`, `laiath-engine/src/lib.rs`, which sizes the
        // pin-budget auto-derivation, `cache_session_verbs::ensure_pin_budget`)
        // — so this was silently making that budget ~1000x too small (blocks
        // × max_ctx-as-bytes instead of blocks × real per-block bytes),
        // rejecting every `pin_session` call with `over_budget` on any
        // model whose real per-block footprint exceeds a few KB. Fixed to
        // pass the already-computed `fa_per_block_bytes` (this function's own
        // real per-block byte accounting, used a few lines above for the
        // cushion-clamp / VRAM-fit math) instead.
        //
        // NOTE (separate, NOT fixed here): the 3rd param below (`16`,
        // `tokens_per_block`) also looks wrong against this function's own
        // `page_size: usize = 64` (`lib.rs:1388`) and IS used in real
        // block-count math (`laiath-cache/src/cache.rs:745,805`). Left
        // untouched — unlike `block_size_bytes`, this one is NOT
        // self-cancelling, so correcting it could change real capacity-
        // planning behavior across the whole engine and needs its own,
        // deliberate investigation rather than a bundled fix.
        // C-KVLINE: arch-independent line with the final paged-KV pool size.
        eprint_line(&kv_pool_line(pool_blocks, fa_per_block_bytes));
        if let Some((l_d, stride_d)) = dr_dims {
            eprintln!(
                "[dspark_radix] pool pool_blocks={} fa_per_block={} draft_per_block={} total_bytes={} \
                 kv_budget={} cushion={} layers_d={} kv_stride_d={}",
                pool_blocks,
                fa_per_block_target_bytes,
                draft_per_block_bytes,
                (pool_blocks as u64).saturating_mul(fa_per_block_bytes),
                dr_budget_bytes,
                cushion_mul,
                l_d,
                stride_d,
            );
        }
        let mut pool = memory::BlockPool::with_blocks(
            pool_blocks,
            fa_per_block_bytes as usize,
            16,
        );
        // RT-1: the startup line every GPU case reads.
        eprintln!(
            "{}",
            kv_pool_startup_line(&weights.config.arch, pool_blocks, fa_per_block_bytes)
        );
        if is_qwen4exp || is_qwen4moe {
            eprintln!(
                "KV-POOL blocks={} block_bytes={} bytes={}",
                pool_blocks,
                fa_per_block_bytes,
                pool_blocks as u64 * fa_per_block_bytes
            );
        }
        // W5 — reserve a live region of KV blocks so active-session working
        // allocs don't reactively evict (and, under offload, SPILL) retained
        // cache on the latency-critical path. live = max_concurrent full
        // contexts (the working set N concurrent sessions can hold at once);
        // `enforce_kv_reserve` keeps that many blocks free by proactively
        // demoting cold cache after finalize. Only meaningful under offload
        // (otherwise eviction is a cheap remove, not a spill) — gating it off
        // keeps the established non-offload eviction timing unchanged.
        if offload_enabled {
            pool.set_reserved_live(max_concurrent.max(1) * ctx_blocks);
        }

        // ADR-13 — install KvCacheBackend on the coordinator.
        //
        // Important: we do NOT allocate the device-side DeviceBuffer<u16>
        // K/V buffers here. The backend holds `SharedBlockPool` shape
        // descriptors; the real backing buffers are allocated lazily
        // per-session inside `GpuSessionCache::from_session_with_paged`.
        let backend = {
            // Gemma 4 has hybrid FA + SWA layers, both of which keep their
            // own paged-KV caches per session (SWA's lower-edge mask is
            // applied at SDP time, not via cache eviction). FA uses
            // n_kv=2/head_dim=512 → kv_stride=1024; SWA uses
            // n_kv=8/head_dim=256 → kv_stride=2048. Size the descriptor's
            // `kv_stride` to the max so any layer's slot fits in the pool;
            // the per-layer-correct width is used downstream by
            // `SharedKvBacking::alloc_per_layer`.
            let is_gemma4 = weights.config.is_gemma4();
            let (n_fa_layers, kv_stride) = if let Some(slots) = inkling2_slots.as_ref() {
                // One descriptor rank per application rank (8 global + 40 SWA), 8 kv heads x 128.
                (slots.len(), 8 * 128)
            } else if is_gemma4 {
                let g4 = weights.config.gemma4();
                let n = layer_types.iter().filter(|lt| matches!(lt,
                    laiath_cache::LayerType::FullAttention
                    | laiath_cache::LayerType::SlidingWindow)).count();
                let max_stride = (g4.fa_kv_heads * g4.fa_head_dim)
                    .max(g4.swa_kv_heads * g4.swa_head_dim);
                (n, max_stride)
            } else {
                let n = layer_types.iter()
                    .filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention))
                    .count();
                (n, n_kv_heads * head_dim)
            };
            // The MTP sub-pool dims come from the loaded head (Qwen3.6 head, or the Qwen4Moe head on its own
            // stride + idx pool); `weights.qwen4moe.mtp` is None under `--no-mtp`.
            let mtp_pool_dims = mtp_head_pool_dims(
                mtp_weights.is_some(),
                weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some()),
                kv_stride,
                Q4M_HEAD_KV_STRIDE,
            );
            if weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some())
                && mtp_pool_dims.is_none()
                && mtp_weights.is_none()
            {
                tracing::error!(
                    event = "mtp_head_pool_stride_mismatch",
                    head_stride = Q4M_HEAD_KV_STRIDE,
                    trunk_stride = kv_stride,
                    "Qwen4Moe MTP head stride differs from the trunk stride - no MTP sub-pool",
                );
            }
            let (n_mtp_layers, mtp_kv_stride, _) = mtp_pool_dims.unwrap_or((0, kv_stride, false));
            let page_size = 64usize;
            let blocks_per_session = max_ctx.div_ceil(page_size);
            // Match BlockPool sizing above EXACTLY, including the `.max(64)`
            // floor AND the `LAIATH_POOL_BLOCKS` direct override. The BlockPool
            // (`pool_blocks`) is the source of truth for the BlockIds the paged
            // KV-write kernel scatters into; the SharedKvBacking per-layer slab
            // must cover every id the pool can hand out. A MISMATCH here is a
            // silent memory/correctness bug: if this backing is LARGER than the
            // pool it wastes GPU memory (the pool=1350 / backing=2567 case that
            // blew the 26 GiB budget); if SMALLER, high BlockIds write past the
            // slab end → USM corruption (#528). So mirror `pool_blocks` 1:1.
            let total_blocks = pool_blocks;
            let _ = (blocks_per_session, cushion_mul); // (kept for the log above)

            let shared_fa = std::sync::Arc::new(laiath_cache::SharedBlockPool::new(
                0,
                n_fa_layers,
                total_blocks,
                page_size,
                kv_stride,
            ));
            let shared_mtp = if let Some((l_d, stride_d)) = dr_dims {
                // WP-DR1: the draft sub-pool (id 1) holds DSpark draft KV with the draft's
                // own layers and stride; MTP is exclusive under the switch (dr_dims is None
                // when an MTP head is present). Same total_blocks/page_size as the target.
                Some(std::sync::Arc::new(laiath_cache::SharedBlockPool::new(
                    1,
                    l_d,
                    total_blocks,
                    page_size,
                    stride_d,
                )))
            } else if n_mtp_layers > 0 {
                Some(std::sync::Arc::new(laiath_cache::SharedBlockPool::new(
                    1,
                    n_mtp_layers,
                    total_blocks,
                    page_size,
                    mtp_kv_stride,
                )))
            } else {
                None
            };

            // FR-4 (2026-05-13): RadixTree has no byte budget —
            // eviction is reactive, driven by pool-alloc failure. The
            // real capacity is `pool_blocks` × `LAIATH_GDN_SNAPSHOT_SLOTS`
            // (see docs/features/radix-attention.md §FR-4 / §FR-6).
            // The legacy `LAIATH_RADIX_CACHE_MB` warn-and-ignore knob
            // was removed in 2026-05-30.
            // Gemma 4 SWA radix-offload: the SWA sliding-window length is
            // sourced from `SharedKvBacking::swa_window_blocks` (set below
            // from the same model config); the cache layer (RadixTree) is
            // model-agnostic and intentionally carries no SWA knowledge.
            let radix = std::sync::Arc::new(laiath_cache::radix::RadixTree::new());

            laiath_cache::KvCacheBackend::new(shared_fa, shared_mtp, radix)
        };

        // Inkling-2: the coordinator and its descriptor pool carry the 48 application ranks, not the 24 physical layers.
        let layer_types = match inkling2_slots.as_ref() {
            Some(slots) => model::arch::inkling2_loop::kv::rank_layer_types(slots),
            None => layer_types,
        };
        let coord = cache::KVCacheCoordinator::new(pool, layer_types).with_backend(backend);

        // Grab the Arc<RadixTree> handle BEFORE wrapping coord in Mutex —
        // the release hooks capture `coord_arc.clone()` and the radix tree
        // separately.
        let radix_tree_for_hooks: Option<Arc<laiath_cache::radix::RadixTree>> =
            coord.radix_tree().cloned();

        // Phase 2.6-f — allocate backing DeviceBuffers for the paged FA (+
        // optional MTP) KV pools. Sized from the SharedBlockPool descriptors
        // the coordinator now holds.
        //
        // When LAIATH_KV_FORMAT names a TurboQuant variant (k3v4 or k8v4) with
        // no skip-layers, the bf16 FA backing is not needed: TQ stores packed
        // data in SharedKvBackingTq and decompresses to per-session scratch.
        // The COW partial-block copy in from_radix_hit also works on TQ data.
        let is_tq_mode = tq_kv_format.is_turboquant();
        let is_oscar_kv_mode = tq_kv_format == laiath_cache::KvFormat::OscarInt2;
        // WP2c (RT-102): Inkling2Loop has no TQ/OSCAR KV path; refuse before any pool allocation.
        if weights.config.is_inkling2_loop() && (is_tq_mode || is_oscar_kv_mode)
        {
            return Err(EngineStateError::ConfigUnsupported(format!(
                "inkling2_loop: KV format {} is not supported (no TurboQuant/OSCAR KV path); \
                 use the default bf16 KV format",
                if is_oscar_kv_mode { "OscarInt2" } else { "TurboQuant" },
            )));
        }
        let tq_has_skip_layers = std::env::var("LAIATH_TQ_SKIP_LAYERS")
            .ok()
            .filter(|s| !s.is_empty())
            .is_some();
        // The bf16 FA pool is only read when KV is bf16. Both TQ and OSCAR own
        // their own packed pools and never touch the bf16 backing, so skip it
        // for either. Allocating it redundantly under OSCAR pushed peak device
        // USM past the B390's ~16.4 GB cap, and on this OpenCL/UMA backend an
        // allocation past the cap does not fail cleanly — it corrupts via bad
        // page migration, manifesting as exploded prefill logits (#528).
        let need_bf16_fa_backing = (!is_tq_mode || tq_has_skip_layers) && !is_oscar_kv_mode;

        // ADR-016 Change 0: DFlash2/DSpark run their own private
        // `GpuSessionCache::from_session_standalone` (see
        // `laiath-engine/src/state.rs::run_dflash2_speculative_qwen` /
        // `run_dspark_speculative_qwen`) and never touch
        // `shared_fa_kv_backing` or `gdn_state_pool` — those two engine-wide
        // pools would otherwise be allocated and held resident for the
        // whole engine lifetime with zero readers in this mode (~4986MB
        // @16K, confirmed by-arithmetic in decision 016). Skip both
        // allocations entirely when either bypass draft is configured.
        //
        // 2026-08-29 revert note: the 018-3b real-batching effort briefly
        // dropped DFlash2 from this skip (to pool-back co-batched sessions),
        // but that costs ~4-6.5GB device memory (gdn_state_pool flat 2,394MB
        // regardless of --max-ctx, plus shared_fa_kv_backing scaling with
        // ctx x concurrency) for ZERO functional benefit today: radix stays
        // unconditionally disabled for every DFlash2 request via
        // `state.rs`'s `req_disable_radix`, and DFlash2 sessions never read
        // from this pool. That oversized, benefit-free allocation caused two
        // hardware hangs (TDR crashes) during verification. Reverted back to
        // skipping DFlash2 too. Re-enable this ONLY together with the actual
        // radix-activation change (relaxing `req_disable_radix` /
        // `dflash2_slot_radix_disable` via a thc-provenance-safe replay
        // fix) — never independently. Recommend adding a single shared
        // predicate, e.g. `fn dflash2_radix_active(state) -> bool`, that
        // both this skip-check and `state.rs`'s `req_disable_radix` consult,
        // so the two can never drift independently again.
        //
        // Both fields are already `Option` with documented `None` behavior
        // throughout the codebase, so this is "don't allocate what this
        // configuration never reads," not a new code path. Trade-off (ACKed
        // 2026-08-25): DFlash2/DSpark mode permanently loses the radix
        // prefix cache / GDN-snapshot pool it doesn't currently use;
        // requests that need them (grammar-constrained/image) fall through
        // to the documented degraded `None` path (`lib.rs` below,
        // `state.rs:9146-9159`).
        // Base slot count of the GDN snapshot pool (before the inkling additions): read here so the
        // Qwen3.8-27B DFlash2 radix fit check and the pool below size from the same value.
        let gdn_pool_base_slots: u32 = match gdn_slots_resolved {
            Some(n) => n as u32,
            None => std::env::var("LAIATH_GDN_SNAPSHOT_SLOTS")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(if q4m_offload_gdn_arm {
                    q4m_rung_gdn_default() as u32
                } else if offload_enabled {
                    12
                } else {
                    16
                }),
        };
        if dflash2_weights.is_some() {
            let is_q4m = weights.config.arch_tag() == model::config::ModelArch::Qwen4Moe;
            #[cfg(feature = "sycl")]
            let radix_route = dflash2_radix_route(is_q4m, q4m_df2.is_some(), max_concurrent, q4m_igpu_batch);
            #[cfg(not(feature = "sycl"))]
            let radix_route = dflash2_radix_route(is_q4m, false, max_concurrent, true);
            let q35_default = dflash2_qwen35_default_route(
                weights.config.arch_tag() == model::config::ModelArch::Qwen35Dense,
                max_concurrent,
            );
            // The Qwen3.8-27B default also needs the radix pools and the DFlash2 per-token verify scratch
            // (allocated lazily, after the pools) to fit the safe device budget; `=1` / `=0` skip this.
            #[cfg(feature = "sycl")]
            let q35_on = if q35_default {
                let g = weights.config.gdn();
                let n_gdn = weights
                    .layer_types
                    .iter()
                    .filter(|lt| matches!(lt, model::weights::LayerType::Gdn))
                    .count();
                let state_sz = g.state_size();
                let conv_sz = g.qkv_dim() * (g.conv_kernel - 1);
                // The DFlash2 verify width is the draft's `block_size` (at most 8).
                let pertok_m = dflash2_weights.as_ref().map_or(0, |dw| dw.block_size);
                let pertok_slots = dflash2_round_slots.max(1);
                let f32state = std::env::var("LAIATH_GDN_VERIFY_F32STATE").ok().as_deref() != Some("0");
                let headroom_mb = parse_mb_env(
                    "LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB",
                    std::env::var("LAIATH_DFLASH2_TRANSIENT_HEADROOM_MB").ok().as_deref(),
                )
                .map_err(EngineStateError::ConfigUnsupported)?
                .unwrap_or(2048);
                parse_mb_env("LAIATH_SAFE_USM_MB", std::env::var("LAIATH_SAFE_USM_MB").ok().as_deref())
                    .map_err(EngineStateError::ConfigUnsupported)?;
                let fit = Dflash2RadixFit {
                    live: laiath_kernels::vram_tracker::snapshot().0 as u64,
                    kv_pool: pool_blocks as u64 * fa_per_block_bytes as u64,
                    gdn_pool: model::mem_budget::gdn_pool_bytes(
                        n_gdn,
                        gdn_pool_base_slots as usize,
                        state_sz + conv_sz,
                    ),
                    pertok: n_gdn as u64
                        * model::gdn_pertok_pool::pertok_layer_bytes(
                            pertok_slots, pertok_m, state_sz, conv_sz, f32state, g.s_k, g.s_v,
                        ) as u64,
                    headroom: (headroom_mb as u64) << 20,
                    budget: model::gdn_pertok_pool::safe_usm_budget_bytes(
                        std::env::var("LAIATH_SAFE_USM_MB").ok().as_deref(),
                        gpu.global_mem_size() as usize,
                    ) as u64,
                };
                eprint_line(&fit.line(gdn_pool_base_slots as usize, pertok_slots, pertok_m));
                fit.fits()
            } else {
                false
            };
            // The pertok pool module is sycl-only: without it there is no device to fit against.
            #[cfg(not(feature = "sycl"))]
            let q35_on = q35_default;
            latch_dflash2_radix(is_q4m, radix_route, q35_on);
        }
        let skip_bypass_pools =
            (dflash2_weights.is_some() && !dflash2_radix_active())
                || dspark_pool_bypass(
                    dspark_weights.is_some(),
                    dspark_radix_on,
                    weights.config.is_inkling2_loop(),
                );
        if skip_bypass_pools {
            tracing::info!(
                event = "dflash2_dspark_pool_skip",
                "DFlash2/DSpark mode active — skipping engine-wide shared_fa_kv_backing \
                 and gdn_state_pool allocation (ADR-016 Change 0): neither pool is ever \
                 read by the bypass drivers; radix prefix cache and GDN snapshot pool are \
                 unavailable in this mode.",
            );
        }

        // Inkling2Loop: the chunk the scheduler cuts and the ring sizing must agree.
        if weights.config.is_inkling2_loop() && model::arch::inkling2_loop::kv::effective_chunk() != c_eff {
            return Err(EngineStateError::ConfigUnsupported(format!(
                "inkling2_loop: effective prefill chunk {} differs from the engine chunk {c_eff}",
                model::arch::inkling2_loop::kv::effective_chunk()
            )));
        }
        // Engine backing bytes of the Inkling arm (N6: the one KV count handed to `init_inkling2_pool`).
        let mut inkling2_backing_bytes_alloc: u64 = 0;
        let (shared_fa_kv_backing, shared_mtp_kv_backing) = match coord.backend() {
            Some(backend) if !skip_bypass_pools => {
                let fa_backing = if need_bf16_fa_backing {
                    let fa_desc = &backend.shared_fa_pool;
                    // Gemma 4: each FA+SWA layer needs its own kv_stride
                    // (FA=1024, SWA=2048). Build a per-layer stride vector
                    // and call `alloc_per_layer`. Other archs use the
                    // homogeneous-stride `alloc` (single global kv_stride).
                    if inkling2_slots.is_some() {
                        // S4 WP3 C-SLOT: coarse early refusal against the device ceiling; the binding fit proof is
                        // the engine guard `init_inkling2_pool` (INKLING2-ALLOC / INKLING2-DEVICE).
                        let plan = model::arch::inkling2_loop::kv::inkling2_slot_plan(
                            max_concurrent,
                            max_ctx,
                            dspark_weights.is_some(),
                        );
                        let ceiling = model::expert_tiers::read_ttm_limit_bytes();
                        let line = plan.log_line(max_concurrent.max(1), ceiling);
                        eprint_line(&line);
                        if !plan.fits(ceiling) {
                            return Err(EngineStateError::WeightsLoad(format!(
                                "inkling2_loop: slot plan does not fit the device ceiling: {line}"
                            )));
                        }
                    }
                    let alloc_result = if let Some(slots) = inkling2_slots.as_ref() {
                        // Inkling2Loop: 48 application ranks on the engine backing (N1). Builder order:
                        // alloc_per_layer, total_blocks (descriptor guard), block bytes, SWA flags, ring
                        // count, window in blocks (N4: disables the host tier).
                        let ring_blocks = inkling2_swa_ring_blocks(c_eff);
                        model::arch::inkling2_loop::kv::alloc_backing(
                            &gpu,
                            slots,
                            fa_desc.total_blocks_per_layer(),
                            ring_blocks,
                            max_concurrent.max(1),
                        )
                        .map(|b| {
                            let bytes = inkling2_backing_bytes(fa_desc.total_blocks_per_layer(), ring_blocks, max_concurrent);
                            inkling2_backing_bytes_alloc = bytes as u64;
                            eprint_line(&model::arch::inkling2_loop::kv::pool_log_line(fa_desc.total_blocks_per_layer(), max_ctx, max_concurrent, i2_override));
                            eprint_line(&model::arch::inkling2_loop::kv::backing_log_line(
                                fa_desc.total_blocks_per_layer(),
                                ring_blocks,
                                bytes,
                            ));
                            b
                        })
                    } else if weights.config.is_gemma4() {
                        let g4 = weights.config.gemma4();
                        // Filter to FA-pool layer types ONCE — we need both
                        // the per-layer stride and the per-layer SWA flag
                        // sourced from the SAME ordered subsequence so
                        // their indices align (audit: drift would silently
                        // mislabel layers).
                        let fa_pool_layers: Vec<&laiath_cache::LayerType> =
                            weights.layer_types.iter()
                                .filter(|lt| matches!(lt,
                                    laiath_cache::LayerType::FullAttention
                                    | laiath_cache::LayerType::SlidingWindow))
                                .collect();
                        let strides: Vec<usize> = fa_pool_layers.iter()
                            .map(|lt| match lt {
                                laiath_cache::LayerType::FullAttention =>
                                    g4.fa_kv_heads * g4.fa_head_dim,
                                laiath_cache::LayerType::SlidingWindow =>
                                    g4.swa_kv_heads * g4.swa_head_dim,
                                _ => unreachable!(),
                            })
                            .collect();
                        // Authoritative-architecture invariant 2: hybrid
                        // attention is a first-class shape — thread the
                        // explicit per-layer flag (NOT the kv_stride-max
                        // heuristic) so `is_swa_layer` consults model-config
                        // truth, not a coincidence of head-shape arithmetic.
                        let swa_flags: Vec<bool> = fa_pool_layers.iter()
                            .map(|lt| matches!(lt,
                                laiath_cache::LayerType::SlidingWindow))
                            .collect();
                        // Step (4) Gemma 4 window-only spill: thread the SWA
                        // window in BLOCKS into the backing so spill/restore
                        // size SWA segments to the tail W instead of full N.
                        // Tokens → blocks via `ceil(window / page_size)`.
                        let g4_window_blocks = weights.config.gemma4()
                            .sliding_window
                            .div_ceil(fa_desc.page_size());
                        // P2 (§5.6 modulo ring): PER-CLASS physical block count.
                        // FA-class layers get `fa_desc.total_blocks_per_layer()`
                        // (= `pool_blocks`, the FULL pool size) so the FA slab
                        // covers EVERY BlockId the shared pool can hand out —
                        // undersizing it to `fa_blocks` would let a high FA id
                        // write past the slab end (USM corruption, #528). SWA-
                        // class layers get the SMALL ring slab `swa_slab_blocks`
                        // (they never draw from the pool; the block-table maps
                        // logical page `P → P % S`). Keyed off the SAME
                        // `swa_flags` subsequence so indices align.
                        //
                        // P4 (per-session ring): the SWA PHYSICAL slab is now
                        // `max_concurrent * swa_slab_blocks` so each concurrent
                        // session gets a DISTINCT window ring `[slot*S,(slot+1)*S)`
                        // (two Gemma4 sessions no longer collide on `P % S` — the
                        // P4 cross-session corruption fix). `swa_slab_blocks` (S)
                        // stays the per-session ring modulus, carried separately
                        // via `with_swa_max_concurrent`. At max_concurrent=1 the
                        // factor is 1 → slab == S → byte-identical to P3.
                        let fa_slab_blocks = fa_desc.total_blocks_per_layer();
                        let swa_slab_physical = max_concurrent.max(1) * swa_slab_blocks;
                        let per_layer_blocks: Vec<usize> = swa_flags.iter()
                            .map(|&is_swa| if is_swa { swa_slab_physical } else { fa_slab_blocks })
                            .collect();
                        model::shared_kv_backing::SharedKvBacking::alloc_per_layer(
                            &gpu,
                            &strides,
                            &per_layer_blocks,
                            fa_desc.page_size(),
                        )
                        .and_then(|b| {
                            // P4: keep `total_blocks` == the FA pool descriptor
                            // (`fa_slab_blocks == pool_blocks`) so the
                            // `from_session_with_paged` shape guard stays valid —
                            // `alloc_per_layer` defaults it to `max(per_layer_blocks)`
                            // which, once the SWA slab is grown ×max_concurrent,
                            // could exceed `fa_slab_blocks` and trip the guard.
                            let b = b.with_total_blocks(fa_slab_blocks);
                            // P4: install the per-session ring count. `blocks_for(swa)`
                            // now reports `mc*S` (the physical slab); the per-session
                            // modulus `swa_ring_modulus(swa)` = `mc*S / mc` = S; and
                            // the `[0, mc)` slot free-list is built for mc>=2.
                            let b = b.with_swa_max_concurrent(max_concurrent.max(1));
                            // `with_swa_layer_flags` is fallible (audit P1
                            // 2026-06-12): a length-mismatched flag vector
                            // would silently fall back to the kv_stride-max
                            // heuristic, which is brittle on future archs.
                            let b = b.with_swa_window_blocks(Some(g4_window_blocks));
                            // P7: enable the in-flight SWA-spill map (notify-gated
                            // overwrite) for the Gemma4 SWA pool. Qwen / homogeneous
                            // pools leave it None → every gate is a no-op.
                            let b = b.with_swa_inflight_spill(true);
                            // RV-4: the radix charge reads the pool's real per-block
                            // bytes (the pin budget unit, MTP / draft factor included).
                            let b = b.with_pool_block_bytes(fa_per_block_bytes as usize);
                            b.with_swa_layer_flags(swa_flags)
                        })
                    } else {
                        model::shared_kv_backing::SharedKvBacking::alloc(
                            &gpu,
                            fa_desc.num_layers(),
                            fa_desc.total_blocks_per_layer(),
                            fa_desc.page_size(),
                            fa_desc.kv_stride(),
                        )
                        .and_then(|b| {
                            if is_qwen4exp {
                                b.with_qwen4exp_idx(&gpu)
                            } else if is_qwen4moe {
                                b.with_qwen4moe_idx(&gpu)
                            } else {
                                Ok(b)
                            }
                        })
                    };
                    match alloc_result {
                        Ok(b) => Some(Arc::new(b)),
                        Err(e) => {
                            tracing::error!(
                                event = "shared_fa_kv_backing_alloc_failed",
                                error = %e,
                                "Paged FA KV backing allocation failed — radix hot path unavailable",
                            );
                            None
                        }
                    }
                } else {
                    None
                };
                let mtp_backing = backend.shared_mtp_pool.as_ref().and_then(|mtp_desc| {
                    // The Qwen4Moe head carries an indexer key pool like the trunk (same block ids).
                    let mtp_idx = mtp_head_pool_dims(
                        mtp_weights.is_some(),
                        weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some()),
                        mtp_desc.kv_stride(),
                        Q4M_HEAD_KV_STRIDE,
                    )
                    .is_some_and(|d| d.2);
                    match model::shared_kv_backing::SharedKvBacking::alloc(
                        &gpu,
                        mtp_desc.num_layers(),
                        mtp_desc.total_blocks_per_layer(),
                        mtp_desc.page_size(),
                        mtp_desc.kv_stride(),
                    )
                    .and_then(|b| if mtp_idx { b.with_qwen4moe_idx(&gpu) } else { Ok(b) })
                    {
                        Ok(b) => {
                            if inkling2_slots.is_some() {
                                // N6 single count: the DSpark draft sub-pool (dr_dims) is KV too, so it is
                                // counted in `INKLING2-ALLOC kv=` (plan §9 SLOTS-FORMULA kv term), not in `dense`.
                                inkling2_backing_bytes_alloc += (2
                                    * mtp_desc.num_layers()
                                    * mtp_desc.total_blocks_per_layer()
                                    * mtp_desc.page_size()
                                    * mtp_desc.kv_stride()
                                    * 2) as u64;
                            }
                            if q4m_offload_gdn_arm {
                                // RT-118: the runtime allocation of the MTP sub-pool backing is observed.
                                let blocks = mtp_desc.total_blocks_per_layer();
                                eprintln!(
                                    "[q4m_offload] mtp_sub_backing blocks={blocks} bytes={}",
                                    model::mem_budget::q4m_mtp_sub_pool_bytes(
                                        blocks,
                                        mtp_desc.page_size(),
                                        mtp_desc.kv_stride(),
                                        model::arch::qwen4moe_kv::idx_pool_elems(1, mtp_desc.page_size()),
                                    )
                                );
                            }
                            Some(Arc::new(b))
                        }
                        Err(e) => {
                            tracing::error!(
                                event = "shared_mtp_kv_backing_alloc_failed",
                                error = %e,
                                "Paged MTP KV backing allocation failed — MTP radix disabled",
                            );
                            None
                        }
                    }
                });
                (fa_backing, mtp_backing)
            }
            _ => (None, None),
        };
        if weights.config.is_inkling2_loop() && shared_fa_kv_backing.is_none() {
            return Err(EngineStateError::ConfigUnsupported(
                "inkling2_loop: the engine KV backing allocation failed".to_string(),
            ));
        }

        // Phase 5: allocate TQ paged backing when both TQ and paged are active.
        let shared_fa_kv_backing_tq: Option<Arc<model::shared_kv_backing::SharedKvBackingTq>> =
            if is_tq_mode && coord.backend().is_some()
            {
                let fa_desc = coord.backend().unwrap().shared_fa_pool.clone();
                match model::shared_kv_backing::SharedKvBackingTq::alloc(
                    &gpu,
                    fa_desc.num_layers(),
                    fa_desc.total_blocks_per_layer(),
                    fa_desc.page_size(),
                    n_kv_heads,
                    head_dim,
                    tq_kv_format,
                ) {
                    Ok(b) => {
                        tracing::info!(
                            event = "shared_fa_kv_backing_tq_alloc_ok",
                            bytes = b.byte_footprint(),
                            "Paged TQ FA KV backing allocated ({:.2} MB)",
                            b.byte_footprint() as f64 / 1024.0 / 1024.0,
                        );
                        Some(Arc::new(b))
                    }
                    Err(e) => {
                        tracing::error!(
                            event = "shared_fa_kv_backing_tq_alloc_failed",
                            error = %e,
                            "Paged TQ backing allocation failed — paged path will use bf16",
                        );
                        None
                    }
                }
            } else {
                None
            };

        // #528 — allocate OSCAR INT2 paged backing when both OSCAR and paged
        // are active (mirror of the TQ pool above).
        let shared_fa_kv_backing_oscar: Option<Arc<model::shared_kv_backing::SharedKvBackingOscar>> =
            if is_oscar_kv_mode && coord.backend().is_some()
            {
                let fa_desc = coord.backend().unwrap().shared_fa_pool.clone();
                match model::shared_kv_backing::SharedKvBackingOscar::alloc(
                    &gpu,
                    fa_desc.num_layers(),
                    fa_desc.total_blocks_per_layer(),
                    fa_desc.page_size(),
                    n_kv_heads,
                    head_dim,
                ) {
                    Ok(b) => {
                        tracing::info!(
                            event = "shared_fa_kv_backing_oscar_alloc_ok",
                            bytes = b.byte_footprint(),
                            "Paged OSCAR FA KV backing allocated ({:.2} MB)",
                            b.byte_footprint() as f64 / 1024.0 / 1024.0,
                        );
                        Some(Arc::new(b))
                    }
                    Err(e) => {
                        tracing::error!(
                            event = "shared_fa_kv_backing_oscar_alloc_failed",
                            error = %e,
                            "Paged OSCAR backing allocation failed — paged OSCAR disabled",
                        );
                        None
                    }
                }
            } else {
                None
            };

        // 12-11 S2: the batched DFlash2 route's own FA pool, sized as the pool line above (the engine-wide backing is
        // skipped in this mode). Every batched session pages into it, so the one-forward verify sees one backing. No
        // pool, no batched route: a failed allocation stops the server (D-S2-1, no solo fallback).
        // Allocated only when no shared FA backing (bf16, TQ, OSCAR) exists: with one, every slot builds its cache on
        // the engine pool (`use_paged`), so this pool would be dead VRAM (`q4m_df2_kv_needed`).
        #[cfg(feature = "sycl")]
        let q4m_df2_kv: Option<model::session_cache::SharedPagedKv> = if q4m_df2_kv_needed(
            q4m_df2.is_some(),
            shared_fa_kv_backing.is_some() || shared_fa_kv_backing_tq.is_some() || shared_fa_kv_backing_oscar.is_some(),
        ) {
            let blocks = coord.backend().map(|b| b.shared_fa_pool.total_blocks_per_layer()).unwrap_or(0);
            match model::session_cache::SharedPagedKv::alloc(&gpu, &weights, blocks) {
                Ok(kv) => {
                    eprintln!("q4m_df2_kv blocks={} page={}", kv.backing.total_blocks, kv.backing.page_size);
                    Some(kv)
                }
                Err(e) => {
                    let msg = format!("[q4m_df2] refuse max_concurrent={max_concurrent} reason=kv_pool blocks={blocks}: {e}");
                    eprintln!("{msg}");
                    return Err(EngineStateError::ConfigUnsupported(msg));
                }
            }
        } else {
            None
        };

        // C-REFUSE (1): the batch engine serves every session from the shared paged FA / MTP head KV backings; a
        // missing one is a refusal at boot, never a request-time fallback to the sequential AR path.
        #[cfg(feature = "sycl")]
        if q4m_batch.is_some()
            && ((shared_fa_kv_backing.is_none() && shared_fa_kv_backing_tq.is_none()) || shared_mtp_kv_backing.is_none())
        {
            let msg = format!(
                "[q4m_batch] refuse max_concurrent={max_concurrent} reason=config need=0 kv_budget=0:                  paged FA / MTP head KV backing missing"
            );
            eprintln!("{msg}");
            return Err(EngineStateError::ConfigUnsupported(msg));
        }

        // P2.7-b: allocate MTP scratch now that `shared_mtp_kv_backing` is
        // known. MTP requires paged backing; skip if unavailable.
        let mtp_scratch = if mtp_weights.is_some() && shared_mtp_kv_backing.is_some() {
            match model::mtp::MtpScratchBuffersQwen35Moe::alloc(
                &gpu,
                &weights,
                max_ctx + 512,
                shared_mtp_kv_backing.clone().unwrap(),
            ) {
                Ok(buf) => Some(buf),
                Err(_) => None,
            }
        } else {
            None
        };

        // Phase 13 — Gemma 4 MTP scratch (per-engine, single Mutex). Allocated
        // once at engine init and lent out per request by the api driver.
        // Sized off `mtp.config.backbone_hidden` + `mtp.config.hidden`,
        // both arch-fixed (~tens of MB on the 26B-A4B-it head). Skipped if
        // weights load failed or the model has no Gemma 4 MTP head.
        let mtp_gemma4_scratch =
            if let Some(ref mtp_g4) = mtp_gemma4_weights {
                match model::drafts::gemma4_mtp::MtpScratchBuffersGemma4::alloc(
                    &gpu,
                    mtp_g4,
                    weights.hidden_size,
                ) {
                    Ok(buf) => Some(std::sync::Mutex::new(buf)),
                    Err(e) => {
                        tracing::warn!(
                            event = "mtp_gemma4_scratch_alloc_failed",
                            error = %e,
                            "Gemma 4 MTP scratch allocation failed — falling back to AR-only",
                        );
                        None
                    }
                }
            } else {
                None
            };

        // Phase 2.4 (ADR-2) — GdnStatePool. Size via
        // LAIATH_GDN_SNAPSHOT_SLOTS (default 16). Pool self-shells when
        // num_slots=0 or the model has 0 GDN layers, so we can always
        // construct safely and let the internal zero-alloc path handle
        // edge cases.
        let gdn_state_pool = {
            if coord.backend().is_some() && !skip_bypass_pools {
                // GDN snapshot pool slots. Offload-aware default: 12 under NVMe
                // offload (measured ~11 ever in use; 16 over-provisions ~250 MB
                // on the ~26 GiB UMA iGPU and the spilled ladder lives on disk
                // anyway), else the legacy 16. Explicit
                // `LAIATH_GDN_SNAPSHOT_SLOTS` wins (read inside `env_num_slots`).
                // WP-M2: the `[mem_budget] gdn_slots` value (env / default / mtp-derived) wins when the budget gate ran.
                let mut num_slots = gdn_pool_base_slots;
                if q4m_offload_gdn_arm {
                    eprintln!(
                        "[q4m_offload] rung_runtime cushion_mul={cushion_mul} pool_blocks={pool_blocks} gdn_slots={num_slots}"
                    );
                }
                let inkling_conv = weights.config.is_inkling2_loop();
                if inkling_conv {
                    // N3: the live conv slots (one per concurrent session) come on top of the snapshot slots.
                    num_slots += max_concurrent.max(1) as u32;
                }
                // S3 WP3: one rollback snapshot slot per sequence when a draft is loaded.
                let inkling_snapshot = inkling_conv && dspark_weights.is_some();
                if inkling_snapshot {
                    num_slots += max_concurrent.max(1) as u32;
                }
                // W5 — reserve a live region so active-session allocs
                // (fork on radix hit / restore-for-use) never evict a
                // retained cache snapshot. `scenario-simulation §1.2`:
                // live = max_concurrent + 4 (1 working slot + ≤BOUNDARY_CAP=4
                // in-flight capture slots per session, conservatively folded
                // into a +4 buffer). `with_reserved_live` clamps to
                // num_slots-1 so the cache region is never empty.
                // W5 live reserve = slots held for active-session allocs (fork
                // on radix hit / restore-for-use) that `Cache` snapshot allocs
                // must not evict. Default is offload-aware:
                //   - NO offload: `max_concurrent + 4` — sized for the legacy
                //     16–24 slot pool (1 working slot + ≤4 in-flight captures).
                //   - offload ON: `max_concurrent + 1` — the pool is deliberately
                //     small (e.g. 12) and the resident ladder is spilled at decode
                //     start, so the live region only needs the working slot + ONE
                //     fork/restore transient. The legacy +4 over-subscribes the
                //     tiny cache region (free pins at the reserve floor →
                //     `cache_alloc_allowed` blocks every replay tip-capture →
                //     ladder collapse). Explicit `LAIATH_GDN_RESERVED_LIVE` wins.
                let gdn_reserved_live = std::env::var("LAIATH_GDN_RESERVED_LIVE")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(if inkling_conv { max_concurrent.max(1) as u32 } else { (max_concurrent + 1) as u32 });
                let pool_result = if inkling_conv {
                    // N3: conv-only pool, 48 application layers x 19968 f32 per slot, no recurrent state.
                    use model::arch::inkling2_loop::kv::{CONV_BYTES_PER_SLOT, CONV_ROWS, CONV_STRIDE, N_SLOTS};
                    let slot_bytes = N_SLOTS * CONV_BYTES_PER_SLOT;
                    eprint_line(&format!(
                        "INKLING2-CONV-POOL layers={N_SLOTS} slot_bytes={slot_bytes} slots={num_slots} bytes={} snapshot={}",
                        num_slots as usize * slot_bytes,
                        inkling_snapshot as u8
                    ));
                    model::gdn_state_pool::GdnStatePool::with_geometry(&gpu, N_SLOTS, 0, CONV_ROWS * CONV_STRIDE, num_slots, 0)
                } else {
                    model::gdn_state_pool::GdnStatePool::new(&gpu, &weights, num_slots)
                };
                match pool_result
                .map(|p| {
                    p.with_reserved_live(gdn_reserved_live)
                        .with_max_concurrent(max_concurrent.max(1) as u32)
                })
                {
                    Ok(pool) => Some(Arc::new(pool)),
                    Err(e) => {
                        // Don't fail engine-init on GdnStatePool construction
                        // failure — radix hits degrade to cold (no snapshot),
                        // serving still works. Log and move on.
                        tracing::warn!(
                            event = "gdn_state_pool_init_failed",
                            error = %e,
                            "GdnStatePool construction failed; radix GDN snapshots disabled"
                        );
                        None
                    }
                }
            } else {
                None
            }
        };

        // Inkling2 routed-expert slot pool (WP7w, RT-161): the knob and margin come from the CLI via
        // env (`laiath-api.rs`); `init_inkling2_pool` reads no env itself. A refusal fails the load.
        if weights.config.is_inkling2_loop() {
            let knob_env = std::env::var("LAIATH_INKLING2_EXPERT_RESIDENT_GIB").ok();
            let knob = model::inkling2_slot_pool::ResidentKnob::parse(knob_env.as_deref())
                .map_err(|e| EngineStateError::WeightsLoad(format!("{e}")))?;
            let margin_mib = match std::env::var("LAIATH_INKLING2_EXPERT_POOL_MARGIN_MIB") {
                Ok(v) => v.trim().parse::<u64>().map_err(|_| {
                    EngineStateError::WeightsLoad(format!(
                        "LAIATH_INKLING2_EXPERT_POOL_MARGIN_MIB: '{v}' is not a non-negative integer"
                    ))
                })?,
                Err(_) => model::inkling2_slot_pool::DEFAULT_MARGIN_MIB,
            };
            model::arch::inkling2_loop::weights::init_inkling2_pool(
                &weights,
                max_ctx,
                model::arch::inkling2_loop::kv::effective_chunk(),
                knob,
                margin_mib << 20,
                inkling2_backing_bytes_alloc,
                // N6: the conv pool is allocated and tracked above; count it once, in `conv`.
                gdn_state_pool.as_ref().map_or(0, |p| {
                    (p.num_slots() as usize * model::arch::inkling2_loop::kv::N_SLOTS
                        * model::arch::inkling2_loop::kv::CONV_BYTES_PER_SLOT) as u64
                }),
            )
            .map_err(|e| EngineStateError::WeightsLoad(format!("{e}")))?;
        }

        if dspark_radix_on {
            // Allocation past the usable cap corrupts silently (#528): print the free read.
            let free = laiath_kernels::gpu::device_free_memory_bytes();
            eprintln!(
                "[dspark_radix] post_alloc device_free={} headroom={}",
                free.map(|b| b.to_string()).unwrap_or_else(|| "unknown".to_string()),
                KV_HEADROOM_BYTES,
            );
        }
        if dgpu_tiered {
            let free = laiath_kernels::gpu::device_free_memory_bytes();
            eprintln!(
                "[moe_tiers] post_alloc device_free={} headroom={}",
                free.map(|b| b.to_string()).unwrap_or_else(|| "unknown".to_string()),
                KV_HEADROOM_BYTES,
            );
            if let Some(f) = free {
                if (f as f64) < 0.95 * KV_HEADROOM_BYTES as f64 {
                    tracing::warn!(
                        event = "moe_tiers_low_device_free",
                        device_free = f,
                        headroom = KV_HEADROOM_BYTES,
                        "device free memory after KV/GDN/slab allocation is below 95% of KV_HEADROOM"
                    );
                }
            }
        }
        // DA-44: the head KV pool is indexed by trunk block ids, so its bytes follow the pool block count.
        #[cfg(feature = "sycl")]
        let q4e_reserve = if q4e_reserve.total > 0 {
            let head_kv = model::forward::qwen4exp_mtp::Qwen4ExpMtpKv::bytes_for_blocks(
                model::forward::qwen4exp_mtp::Qwen4ExpMtpKv::head_blocks(pool_blocks, max_ctx, page_size),
                page_size,
            );
            model::mem_budget::Q4eMtpReserve {
                head_kv,
                total: q4e_reserve.total - q4e_reserve.head_kv + head_kv,
                ..q4e_reserve
            }
        } else {
            q4e_reserve
        };
        if q4e_reserve.total > 0 {
            // C-MRESERVE: the request-time bytes must fit what the device still has free after the pools.
            let free = laiath_kernels::gpu::device_free_memory_bytes();
            let need = KV_HEADROOM_BYTES.saturating_add(q4e_reserve.total);
            let dgpu = matches!(
                gpu.platform_kind(),
                laiath_kernels::gpu::PlatformKind::DiscreteVRAM
            );
            let fits = model::mem_budget::q4e_mtp_fits(free, need);
            eprintln!(
                "[q4e_mtp] reserve platform={} head_kv={} snapshot={} work={} hook={} total={} \
                 device_free={} need={} fits={}",
                if dgpu { "DiscreteVRAM" } else { "IntegratedUMA" },
                q4e_reserve.head_kv,
                q4e_reserve.snapshot,
                q4e_reserve.work,
                q4e_reserve.hook,
                q4e_reserve.total,
                free.map(|b| b.to_string()).unwrap_or_else(|| "unknown".to_string()),
                need,
                match fits {
                    Some(true) => "1",
                    Some(false) => "0",
                    None => "unknown",
                },
            );
            if dgpu && fits == Some(false) {
                return Err(EngineStateError::ConfigUnsupported(format!(
                    "q4e_mtp: request-time bytes {} + headroom {} exceed free device memory {} after the pools; \
                     lower --max-ctx or --pool-blocks",
                    q4e_reserve.total,
                    KV_HEADROOM_BYTES,
                    free.unwrap_or(0),
                )));
            }
        }

        // Vision prefix-cache (issue #1417 Track A) — process-level
        // cross-request ViT-output cache, sized from LAIATH_VIT_CACHE_IMAGES
        // (default 8; 0 = feature-off, matching the GDN zero-slot shell) and
        // LAIATH_VIT_CACHE_DTYPE (default f32, bit-exact with the miss path;
        // `bf16` is an explicit opt-in — see `model::vit_output_cache` docs).
        // `None` when there's no companion mmproj at all (nothing to cache).
        // The user-facing knob is an image COUNT; converted here to a byte
        // ceiling using the RUNTIME per-image size (this model's
        // `hidden_size` — the same value the splice asserts ViT output
        // against, `out_hidden_size == hidden_size`), never a literal, so
        // the same `--vit-cache-images 8` default caches 8 distinct images
        // on any model (Qwen3.6 hidden=2048 ~12 MB; Qwen3.8 hidden=5120
        // ~30 MB — design-doc §9.3).
        let vit_output_cache = vision_weights.as_ref().map(|_| {
            let n_images = std::env::var("LAIATH_VIT_CACHE_IMAGES")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(8) as usize;
            let dtype = std::env::var("LAIATH_VIT_CACHE_DTYPE")
                .ok()
                .map(|s| model::vit_output_cache::VitCacheDtype::parse(&s))
                .unwrap_or(model::vit_output_cache::VitCacheDtype::F32);
            // Order-of-magnitude only (design-doc §9.3): actual per-image
            // token count is grid-dependent; this sizes the byte ceiling,
            // it does not bound any real image (a few very large images
            // simply cache fewer than `n_images` — the byte-LRU is the hard
            // backstop, not this constant).
            let budget_bytes = model::vit_output_cache::budget_bytes(
                n_images,
                weights.hidden_size,
                dtype.bytes_per_elem(),
            );
            tracing::info!(
                event = "vit_output_cache_init",
                n_images,
                ?dtype,
                budget_bytes,
                "VitOutputCache sized"
            );
            Arc::new(model::vit_output_cache::VitOutputCache::new(budget_bytes, dtype))
        });

        // NVMe offload store (pool-redesign §6/§7/§C7). Built iff
        // `LAIATH_OFFLOAD_DIR` is set. ModelTag is derived HERE in L4 from the
        // geometry that governs on-disk layout (n_gdn/n_fa layers, gdn state/
        // conv elems, kv stride, page size, kv dtype) — restoring a mismatched-
        // geometry object is rejected at the header check, never silently fed.
        // Cross-restart persistence: nodes recovered from the durable manifest
        // (empty unless a prior run's offload dir is being reused). Reinserted
        // into the radix tree as `tier=OnDisk` entries AFTER the hooks are
        // installed, so a fresh process radix-HITs a prior run's spilled prefix.
        let mut rehydrated_nodes: Vec<model::disk_backing::RehydratedNode> = Vec::new();
        let offload_store: Option<Arc<model::disk_backing::DiskBackingStore>> = {
            // Accept both names: pool-redesign §8 specs `LAIATH_NVME_OFFLOAD_DIR`;
            // `LAIATH_OFFLOAD_DIR` is the shorter alias. Either enables offload.
            let offload_dir = std::env::var("LAIATH_NVME_OFFLOAD_DIR")
                .or_else(|_| std::env::var("LAIATH_OFFLOAD_DIR"));
            match offload_dir {
                Ok(dir) if !dir.trim().is_empty() && requested_kv_tiers == 1 => {
                    tracing::warn!(event = "kv_tiers_disk_ignored", dir = %dir.trim());
                    None
                }
                Ok(dir) if !dir.trim().is_empty() => {
                    let n_gdn = weights
                        .config
                        .layer_types
                        .iter()
                        .filter(|t| matches!(t, laiath_cache::LayerType::Gdn))
                        .count();
                    let n_fa = weights.config.layer_types.len() - n_gdn;
                    let (state_elems, conv_elems) = gdn_state_pool
                        .as_ref()
                        .map(|p| (p.state_elems_per_layer(), p.conv_elems_per_layer()))
                        .unwrap_or((0, 0));
                    let kv_stride = weights.config.n_kv_heads * weights.config.head_dim;
                    let kv_dtype_bytes = 2; // bf16 KV backing (§memory-ledger)
                    // page_size = 64 (the KV block granularity used throughout —
                    // lib.rs:457/501, radix PrefixEntry.page_size).
                    let page_size = 64usize;
                    let tag = model::disk_backing::ModelTag::from_geometry(
                        &weights.config.arch,
                        n_gdn,
                        n_fa,
                        state_elems,
                        conv_elems,
                        kv_stride,
                        page_size,
                        kv_dtype_bytes,
                    );
                    // Cross-restart persistence: rehydrate from the durable
                    // manifest if one exists in this dir (a prior run spilled
                    // here). On a fresh dir this is identical to `new` (empty
                    // store, no nodes). The geometry tag gates a foreign dir.
                    let (store, nodes) = model::disk_backing::DiskBackingStore::rehydrate(
                        std::path::PathBuf::from(dir.trim()),
                        tag,
                    );
                    rehydrated_nodes = nodes;
                    tracing::info!(
                        event = "offload_store_init",
                        dir = %dir.trim(),
                        n_gdn, n_fa, state_elems, conv_elems, kv_stride,
                        rehydrated_nodes = rehydrated_nodes.len(),
                    );
                    Some(Arc::new(store))
                }
                _ => None,
            }
        };
        // Clone for the hook-install block below (the field move happens at
        // EngineState construction).
        let offload_store_for_hooks = offload_store.clone();
        // Host-RAM tier (ADR §4.4/§8 Wave 4) — populated (if at all) inside
        // the hook-install block below, alongside the `HostBlobStore`
        // construction that also wires the T1/T2/T3 radix hooks. Declared
        // here (outside that block's scope) so the SAME store instance the
        // hooks capture is also readable directly from `EngineState` for the
        // T2 restore path (`state.rs::restore_kv_entry_from_host`, which is
        // driven from `state.rs`, not from a radix-side hook — see the
        // field's own doc for why this mirrors `offload_store`).
        let mut host_blob_store: Option<Arc<model::host_blob_store::HostBlobStore>> = None;

        // 2026-05-28 — LAIATH_DISABLE_CB: cross-session batching gate.
        // Default off (CB enabled, today's behaviour). Set "1" / "true" to
        // force single-session decode paths in state.rs even when N>=2
        // sessions are eligible. Read once at engine init; downstream gates
        // read `state.cb_disabled` (no per-step env lookup).
        let cb_disabled = std::env::var("LAIATH_DISABLE_CB")
            .ok()
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
            .unwrap_or(false);
        // Always print at init so the operator can confirm intent; tracing
        // subscriber wiring inside the cdylib is unreliable today (see
        // smoke-test report 2026-05-28 — gate verification used eprintln).
        eprintln!("[laiath] LAIATH_DISABLE_CB={}", cb_disabled);
        if cb_disabled {
            tracing::info!(
                event = "cb_disabled_engine_init",
                "LAIATH_DISABLE_CB=1: cross-session batching gates will fall \
                 through to single-session paths"
            );
        }

        let mut scheduler = laiath_runtime::scheduler::Scheduler::new(
            laiath_runtime::scheduler::CapacityPolicy::Conservative {
                reserved_ratio: 0.1,
            },
            max_concurrent,
        );
        scheduler.set_priority_scheduling(cfg.priority_scheduling);
        // Disable EWMA-driven chunk shrink by default (single- AND multi-
        // concurrent): saturate the latency budget so `next_prefill_chunk`
        // always issues the full configured `prefill_chunk_size`. The
        // previous "adaptive" path is a pseudo-self-adapt — with the
        // hard-coded 100ms default budget and the 2.0 ms/tok sample cap
        // (scheduler.rs MAX_SAMPLE_MS_PER_TOK), floor(100/2.0)=50 always
        // clamps below MIN_PREFILL_CHUNK_TOKENS=128, so the only effect on
        // prefill-bound long-context runs is to collapse the configured
        // chunk to the 128 floor — quality drift (cold-start JIT poisons the
        // EWMA) for no latency win. Applied BEFORE the env override below so
        // an explicit `LAIATH_MAX_DECODE_LATENCY_MS` still wins and re-enables
        // dynamic shrink (use it to let concurrent decode interleave / keep a
        // large prefill chunk from starving ITL).
        scheduler.set_max_decode_latency_ms(u64::MAX / 2);

        // Per-arch default chunk size (Gemma 4 → 2048; qwen35moe → 4096 per
        // PR #609 TTFT optimization; others → 512). Applied BEFORE the env-var
        // override below so explicit `LAIATH_PREFILL_CHUNK_SIZE` still wins
        // (Phase 2.8 contract).
        // See `laiath_model::arches::default_prefill_chunk_size` for
        // tuning rationale per arch.
        {
            let arch_default = laiath_model::arches::default_prefill_chunk_size(
                &weights.config.arch,
            );
            scheduler.set_prefill_chunk_size(arch_default);
            tracing::info!(
                event = "prefill_chunk_size_set",
                source = "arch_default",
                arch = %weights.config.arch,
                value = arch_default,
            );
        }
        // qwen4exp: prefill cuts at `prefill_splits` (prompt-end page split); other arches keep `None`.
        if matches!(weights.config.arch_tag(), model::config::ModelArch::Qwen4Exp) {
            scheduler.set_prompt_end_split(Some(model::mtp_qwen4moe::MTP_PAGE));
        }

        // Phase 2.8 — chunked-prefill sizing knobs. Both are env-driven.
        // `LAIATH_PREFILL_CHUNK_SIZE` tunes granularity (unset → arch default
        // set above). `LAIATH_MAX_DECODE_LATENCY_MS` is the wall-clock budget
        // per chunk the scheduler uses to auto-shrink chunk size when a chunk
        // overruns (see scheduler.rs MIN_PREFILL_CHUNK_TOKENS clamp); unset →
        // the budget was saturated above, so the configured chunk size is
        // issued verbatim (no EWMA shrink). Setting it to a finite ms value
        // re-enables dynamic shrink.
        if let Ok(v) = std::env::var("LAIATH_PREFILL_CHUNK_SIZE") {
            if let Ok(n) = v.parse::<usize>() {
                if n > 0 {
                    scheduler.set_prefill_chunk_size(n);
                    tracing::info!(
                        event = "prefill_chunk_size_set",
                        source = "LAIATH_PREFILL_CHUNK_SIZE",
                        value = n,
                    );
                }
            }
        }
        if let Ok(v) = std::env::var("LAIATH_MAX_DECODE_LATENCY_MS") {
            if let Ok(n) = v.parse::<u64>() {
                if n > 0 {
                    scheduler.set_max_decode_latency_ms(n);
                    tracing::info!(
                        event = "max_decode_latency_ms_set",
                        source = "LAIATH_MAX_DECODE_LATENCY_MS",
                        value = n,
                    );
                }
            }
        }

        // Lever C Increment 0 (`LAIATH_GEMMA4_FULLSEQ_MOE=1`, Gemma 4 only):
        // widen the SCHEDULER's outer prefill chunk to `max_ctx` so a cold
        // prompt is handed to `run_prefill_chunk` as a single tick — the
        // precondition `prefill_fullseq_moe_gemma4` needs to see the whole
        // sequence in one call. This is independent of
        // `LAIATH_PREFILL_CHUNK_SIZE`, which still governs the INNER
        // attention-only chunk loop inside `prefill_fullseq_moe_gemma4`
        // (`effective_prefill_chunk_size()`), so the attention working set
        // stays chunk-sized even though the scheduler no longer splits the
        // prompt into multiple ticks.
        if weights.config.is_gemma4()
            && crate::model::forward::gemma4::gemma4_fullseq_moe_enabled()
        {
            scheduler.set_prefill_chunk_size(max_ctx);
            tracing::info!(
                event = "prefill_chunk_size_set",
                source = "LAIATH_GEMMA4_FULLSEQ_MOE",
                value = max_ctx,
            );
        }

        // Bidirectional-prompt models (`attention.causal=false`, e.g. the Instant decision models):
        // every prompt token must attend to the whole prompt, so the prompt is prefilled in ONE
        // call. Overrides `LAIATH_PREFILL_CHUNK_SIZE` / `--prefill-chunk-size` (a smaller value
        // would split the prompt and `prefill_from_pos_qwen` would refuse the second chunk).
        if weights.config.prompt_bidirectional {
            scheduler.set_prefill_chunk_size(max_ctx);
            tracing::info!(
                event = "prefill_chunk_size_set",
                source = "prompt_bidirectional",
                value = max_ctx,
            );
        }

        // ADR-017 018-3b R18: clamp the scheduler's prefill chunk size to
        // what `DFlashScratchPool`'s shared round-scratch was actually sized
        // for (`chunk_t`) — a scheduler chunk larger than `chunk_t` would
        // overflow DFlash2's ctx-ingest scratch with no bounds check on that
        // path (see `run_prefill_chunk`'s `dflash_ingest_ctx` call site,
        // which also asserts this as defense-in-depth). Only takes effect
        // once DFlash2's scheduler-slot path is exercised (018-3b Step
        // 3b-ii) — today `dflash2_chunk_t` (used to size the pool above) and
        // the scheduler's chunk size are both derived from the same
        // `LAIATH_PREFILL_CHUNK_SIZE`/arch-default source, so this clamp is
        // a genuine no-op that only ever fires if a future change makes the
        // two derivations disagree.
        if let Some(pool) = dflash2_scratch.as_ref() {
            let clamped = scheduler.prefill_chunk_size().min(pool.round().chunk_t());
            if clamped != scheduler.prefill_chunk_size() {
                scheduler.set_prefill_chunk_size(clamped);
                tracing::info!(
                    event = "prefill_chunk_size_set",
                    source = "dflash2_chunk_t_clamp",
                    value = clamped,
                );
            }
        }

        // Always surface the effective prefill chunk at startup (default is
        // 4096 since cd102303; 512 historically). Printed to stdout so the CI
        // server log records the resolved value directly — no need to infer
        // it from oneDNN GEMM tile dims or binary inspection.
        println!(
            "[prefill] effective prefill_chunk_size = {} (max_concurrent={})",
            scheduler.prefill_chunk_size(),
            max_concurrent,
        );

        let coord_arc = Arc::new(Mutex::new(coord));

        // Gemma4 SWA window host-RAM stager (issue #1063). Only when the
        // model has an SWA class AND there is no NVMe offload store (which
        // already runs its own disk-based P7 window spill/restore) — see
        // `model::swa_snapshot` module doc. `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP`
        // (default 16) bounds resident host-RAM snapshots.
        let swa_window_stager: Option<Arc<model::swa_snapshot::SwaWindowStager>> =
            // #369 WP7 (N4): the capability is `swa_window_blocks` Some (Gemma4 and Inkling-2), not the arch.
            if shared_fa_kv_backing.as_ref().map_or(false, |b| b.swa_window_blocks.is_some())
                && offload_store.is_none()
            {
                let cap: usize = model::swa_snapshot::swa_snapshot_cap(
                    std::env::var("LAIATH_GEMMA4_SWA_SNAPSHOT_CAP").ok().as_deref(),
                );
                // Tail snapshots (turn tips + hint keys) are opt-in
                // (`--gemma4-swa-tail-snapshots` -> `LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS`,
                // V18 / RV-11#2): off, the grid keeps all `cap` slots (pre-tail
                // stager). On, turn tips have their own resident budget (RV-4),
                // carved out of `cap` so the host-RAM total stays `cap` snapshots
                // (RV-11#5), because the tip is a per-request choice
                // (`prompt_tail_snapshot`) and the stager is built before any request.
                let tails_on = model::swa_snapshot::parse_swa_tail_snapshots(
                    std::env::var("LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS").ok().as_deref(),
                );
                let (cap, tip_cap) = model::swa_snapshot::swa_snapshot_budgets(
                    cap,
                    std::env::var("LAIATH_GEMMA4_SWA_TIP_CAP").ok().as_deref(),
                    tails_on,
                );
                // Only keys whose length is a multiple of this cadence can ever
                // be looked up by a `derive_fa_snap_pos`-derived reuse attempt,
                // so `SwaWindowStager::enqueue` rejects anything else at
                // admission (issue: gemma4-swa-reuse-radix-miss).
                //
                // Read from `scheduler.prefill_chunk_size()` — the SAME source
                // `derive_fa_snap_pos` (state.rs:164-182) uses for its
                // `(chunk / page_size) * page_size` step — and NOT from `c_eff`.
                // The two diverge under `LAIATH_GEMMA4_FULLSEQ_MOE=1`, where the
                // scheduler chunk was just set to `max_ctx` above; sourcing the
                // reuse side's own value keeps admission exactly as wide as
                // reachability in every config.
                // Inkling-2 (GDN hybrid) reuses at its GDN checkpoints, one per
                // scheduler chunk end, not at the page-rounded FA step
                //.
                let sched_chunk = scheduler.prefill_chunk_size().max(1);
                let boundary_step = model::swa_snapshot::swa_stager_boundary_step(
                    sched_chunk,
                    page_size,
                    weights.config.is_inkling2_loop(),
                );
                if let Some(fa) = shared_fa_kv_backing.as_ref() {
                    let per_snapshot_bytes = fa.gather_window_swa_only_bytes(
                        max_ctx.div_ceil(fa.page_size.max(1)),
                    );
                    tracing::info!(
                        event = "swa_snapshot_stager_init",
                        cap,
                        tip_cap = if tails_on { tip_cap } else { 0 },
                        hint_cap = if tails_on { model::swa_snapshot::swa_hint_cap(cap) } else { 0 },
                        tail_snapshots = tails_on,
                        boundary_step,
                        approx_budget_bytes =
                            (cap + if tails_on { tip_cap } else { 0 }) * per_snapshot_bytes,
                    );
                }
                let stager = model::swa_snapshot::SwaWindowStager::with_budgets(
                    cap, tip_cap, boundary_step, tails_on,
                );
                if let Some(t) = radix_tree_for_hooks.as_ref() {
                    // A dropped tree reads as present (never release).
                    let w = Arc::downgrade(t);
                    stager.set_reach_probe(Box::new(move |k| {
                        w.upgrade().map_or(true, |t| t.path_present_len(k) >= k.len())
                    }));
                }
                // Install the SAME notify-gate wait mechanism the offload path
                // uses (`SharedKvBacking::set_swa_spill_wait_hook`), so
                // Change 4a/4b's `gate_and_wait` can block an overwrite of a
                // ring slot a resident async capture is still reading —
                // mutually exclusive with the offload hook (installed only
                // when `offload_store.is_some()`, further below), so there is
                // no id-namespace collision.
                if let Some(fa) = shared_fa_kv_backing.as_ref() {
                    let stager_wait = Arc::clone(&stager);
                    fa.set_swa_spill_wait_hook(Box::new(move |id: u64| {
                        stager_wait.wait_complete(id);
                    }));
                }
                Some(stager)
            } else {
                None
            };

        // Phase 2.5-f — wire radix eviction → pool release hooks (S6).
        //
        // Without these, radix eviction leaks block refs (accumulates stale
        // `inc_ref` on BlockPool) and accumulates GDN slots (GdnStatePool
        // slots never returned to the free list). SGLang eviction semantics
        // require immediate release of both; see radix.rs:158-182 for the
        // hook contract.
        //
        // Hooks are installed iff a backend is attached (radix_tree exists).
        if let Some(ref radix_tree) = radix_tree_for_hooks {
            let coord_for_hook = Arc::clone(&coord_arc);
            use model::shared_kv_backing::swa_pool_flag;
            radix_tree.set_kv_host_demote_swa_pool(swa_pool_flag(shared_fa_kv_backing.as_deref()));
            // Phase 2.7-a (Row 5 — eviction double-release, ADR-12 Q1).
            //
            // `mtp_filled=false` (AR-only entries): one `pool.free(id)` per
            // unique BlockId — byte-identical to pre-P2.7-a.
            //
            // `mtp_filled=true` (MTP-enabled entries): TWO `pool.free(id)`
            // per unique BlockId. MTP finalize (P2.7-b) will call
            // `pool.inc_ref` twice per id (once for FA, once for MTP pool);
            // eviction must symmetric-release both references. FA and MTP
            // share the same `BlockPool` allocator (index-aliased dual-
            // pool per ADR-12 Q1), so a single `pool.free` only drops ONE
            // of the two held refs; the second call drops the other.
            //
            // In P2.7-a the MTP finalize path does NOT exist yet, so no
            // entry currently carries `mtp_filled=true` in production. The
            // double-free path is dormant until P2.7-b flips the MTP
            // inc_ref-twice invariant on. Unit tests in radix.rs cover
            // the hook's `mtp_filled` dispatch shape today.
            radix_tree.set_block_release_hook(Some(Box::new(move |ids, mtp_filled| {
                if let Ok(mut guard) = coord_for_hook.lock() {
                    let pool = guard.pool_mut();
                    let releases = if mtp_filled { 2 } else { 1 };
                    for &id in ids {
                        for _ in 0..releases {
                            if let Err(e) = pool.free(id) {
                                tracing::warn!(
                                    event = "radix_block_release_err",
                                    block_id = id,
                                    mtp_filled = mtp_filled,
                                    error = ?e,
                                );
                                break;
                            }
                        }
                    }
                }
            })));
            if let Some(ref gdn_arc) = gdn_state_pool {
                let gdn_for_hook = Arc::clone(gdn_arc);
                radix_tree.set_gdn_release_hook(Some(Box::new(move |slots| {
                    for &slot in slots {
                        gdn_for_hook.dec_ref(slot);
                    }
                })));
            }

            // NVMe offload (pool-redesign §6/§7/§C7) — install the spill +
            // disk-release closures iff an offload store is configured. The
            // store + ModelTag are built here in L4; the cache stays
            // model-agnostic (it forwards opaque GdnSlotId/DiskId only).
            if let (Some(store), Some(gdn_arc)) =
                (offload_store_for_hooks.as_ref(), gdn_state_pool.as_ref())
            {
                // Spill hook: copy each evicted slot's 62.8MB f32 state to host
                // and enqueue an async write; return the assigned (pos, DiskId).
                // GPU→host copy is on the pool (sycl); enqueue is in the store.
                let store_spill = Arc::clone(store);
                let gdn_spill = Arc::clone(gdn_arc);
                radix_tree.set_gdn_spill_hook(Some(Box::new(move |slots, full_path, positions| {
                    use model::disk_backing::DiskKind;
                    let mut out = Vec::with_capacity(slots.len());
                    for (i, &slot) in slots.iter().enumerate() {
                        let pos = positions.get(i).copied().unwrap_or(0);
                        match gdn_spill.copy_slot_to_host(slot) {
                            Ok(bytes) => {
                                let id = store_spill.enqueue_spill(
                                    DiskKind::GdnSnapshot, full_path, pos, &bytes,
                                );
                                out.push((pos, laiath_cache::radix::DiskId(id)));
                            }
                            Err(e) => {
                                tracing::warn!(
                                    event = "gdn_spill_copy_failed",
                                    slot = slot.0, pos, error = %e,
                                );
                                // Decline this snapshot (cache drops it).
                            }
                        }
                    }
                    out
                })));

                // KV spill hook: gather a demoted leaf's FA blocks into one
                // contiguous object and enqueue an async write; return the
                // assigned DiskId. Gather is on the FA backing (sycl); enqueue
                // in the store. Declines (None) if no FA backing or copy fails.
                if let Some(fa_arc) = shared_fa_kv_backing.as_ref() {
                    use model::disk_backing::DiskKind;
                    let store_kv = Arc::clone(store);
                    let fa_kv = Arc::clone(fa_arc);
                    // §7.3 MTP-KV co-spill: capture the index-aliased 1-layer MTP
                    // draft backing so a `mtp_filled` entry's draft KV is appended
                    // to the SAME object and restored on a radix hit (no recompute).
                    let mtp_kv = shared_mtp_kv_backing.as_ref().map(Arc::clone);
                    // P7: a second Arc to the FA backing so the SWA-only branch can
                    // record the in-flight spill for the notify-gate (the existing
                    // `fa_kv` is moved into the closure; both point to the same pool).
                    let fa_kv_record = Arc::clone(fa_arc);
                    // G-NEW-O: `swa_window_only` arrives as a PER-INVOCATION
                    // argument (true only under `request_backup_swa_window_forced`,
                    // the P7 per-chunk-boundary publish) instead of via a
                    // process-global `AtomicBool` on the tree that a concurrent
                    // backup-drain / demote-worker spill could observe mid-publish
                    // and mis-tag its own object with. The terminal finalize uses
                    // plain `request_backup_forced` (false) → FA-full path.
                    radix_tree.set_kv_spill_hook(Some(Box::new(move |blocks, full_path, mtp_filled, swa_window_only| {
                        // MERGE: two offload features coexist here, but never on
                        // the SAME model — MTP co-spill is the Qwen MTP-draft path
                        // (`swa_window_blocks = None`); SWA window-only spill is
                        // Gemma 4 (`swa_window_blocks = Some(W)`, `mtp_filled`
                        // never set on the draftless Gemma path). Branch on which
                        // is active so both blob layouts stay producible without a
                        // (nonexistent) combined window+mtp gather:
                        //   - mtp_filled ⇒ §7.3: FA full blob ++ appended MTP layer
                        //     (`gather_blocks_to_host_with_mtp`).
                        //   - else ⇒ step (4) SWA window-only
                        //     (`gather_blocks_to_host_window`; byte-identical to
                        //     `gather_blocks_to_host` when `swa_window_blocks =
                        //     None`, so the Qwen non-MTP path is unchanged).
                        // WP-DR4 demote gate (RT-8): under the DSpark
                        // radix predicate the `mtp_filled` entry's pool-1 blocks are the
                        // DRAFT sub-pool (own layer count/stride), which the 1-layer MTP
                        // co-spill stride cannot gather: decline, so it is evicted instead.
                        if dspark_radix_declines_spill(dspark_radix_on, mtp_filled) || !fa_kv.spill_supported() {
                            return None;
                        }
                        let mtp = if mtp_filled { mtp_kv.as_deref() } else { None };
                        if let Some(mtp) = mtp {
                            // Qwen MTP-KV co-spill (§7.3) — NOT the Gemma4 focus;
                            // stays on the owned-payload path (`gather_blocks_to
                            // _host_with_mtp` still uses memcpy_d2h, off the
                            // Gemma4 window path; see report's Constraints note).
                            match fa_kv.gather_blocks_to_host_with_mtp(blocks, Some(mtp)) {
                                Ok(bytes) => {
                                    let id = store_kv.enqueue_spill(
                                        DiskKind::KvObject, full_path, 0, &bytes,
                                    );
                                    Some(laiath_cache::radix::DiskId(id))
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        event = "kv_spill_gather_failed",
                                        n_blocks = blocks.len(), mtp_filled, error = %e,
                                    );
                                    None
                                }
                            }
                        } else if swa_window_only {
                            // P7: PER-CHUNK-BOUNDARY publish — SWA-WINDOW-ONLY,
                            // ZERO-COPY. Gather ONLY the SWA-class layers' window
                            // pages [B-W, B) (FA is radix-shared, never overwritten
                            // by the ring → NOT spilled per boundary; SPILL SCOPE
                            // DECISION). slot_base = swa_ring_slot * S; at the
                            // offload-supported mc=1 the only session is slot 0 →
                            // slot_base = 0 (assert below). NO memcpy_d2h, NO
                            // gpu_sync — the writer reads the live ring-slot USM.
                            //
                            // The disk object is `DiskKind::KvSwaWindow` so restore
                            // never mistakes it for an FA-full blob, and the SWA
                            // window is sourced separately from FA.
                            let slot_base = 0usize; // mc=1: slot 0 (lib.rs P4 guard)
                            let (block_slices, window_pages) =
                                fa_kv.gather_window_slices_swa_only(blocks, slot_base);
                            if block_slices.is_empty() {
                                // No SWA layers (homogeneous) — nothing to spill per
                                // boundary; decline so the node stays Resident.
                                None
                            } else if !fa_kv.is_shared {
                                // Discrete GPU: `block_slices` point into device-only
                                // VRAM (see `SharedKvBacking::is_shared`), not
                                // CPU-dereferenceable by the async writer thread the
                                // zero-copy path below relies on. Copy device->host
                                // via `laiath_gpu_memcpy_d2h` up front instead, and
                                // fall back to the owned-payload spill path.
                                match model::shared_kv_backing::slices_to_owned_host(&block_slices) {
                                    Ok(bytes) => {
                                        let id = store_kv.enqueue_spill(
                                            DiskKind::KvSwaWindow, full_path, 0, &bytes,
                                        );
                                        let s = (0..fa_kv_record.num_layers)
                                            .find(|&r| fa_kv_record.is_swa_layer(r))
                                            .map(|r| fa_kv_record.swa_ring_modulus(r))
                                            .unwrap_or(1);
                                        fa_kv_record.record_swa_spill(&window_pages, slot_base, s, id);
                                        Some(laiath_cache::radix::DiskId(id))
                                    }
                                    Err(e) => {
                                        tracing::warn!(
                                            event = "kv_swa_window_spill_d2h_failed",
                                            n_blocks = blocks.len(), error = %e,
                                        );
                                        None
                                    }
                                }
                            } else {
                                let payload_len: u64 = block_slices
                                    .iter()
                                    .map(|&(_, len)| len as u64)
                                    .sum();
                                let id = store_kv.enqueue_spill_descriptor(
                                    model::disk_backing::SpillDescriptor {
                                        kind: DiskKind::KvSwaWindow,
                                        tokens: full_path,
                                        pos: 0,
                                        block_slices,
                                        payload_len,
                                    },
                                );
                                // P7.1: record the in-flight spill keyed on each
                                // window page's physical ring slot, so the chunk's
                                // KV-write notify-gate (`gate_overwrite` →
                                // `wait_spill_complete`) blocks an overwrite of a
                                // slot still being read by this async write. S =
                                // per-session ring modulus of the first SWA rank
                                // (all SWA ranks share the same modulus/window).
                                let s = (0..fa_kv_record.num_layers)
                                    .find(|&r| fa_kv_record.is_swa_layer(r))
                                    .map(|r| fa_kv_record.swa_ring_modulus(r))
                                    .unwrap_or(1);
                                fa_kv_record.record_swa_spill(&window_pages, slot_base, s, id);
                                Some(laiath_cache::radix::DiskId(id))
                            }
                        } else {
                            // TERMINAL finalize (or any non-publish backup): FA-full
                            // SWA-window blob — ZERO-COPY (REVISED DESIGN). Identify
                            // the live block USM slices and hand them to the async
                            // writer directly; NO gathered Vec, NO memcpy_d2h, NO
                            // gpu_sync. The blocks are pinned (NOT freed) until the
                            // writer finishes via the `Backed→OnDisk` free-gate
                            // (`wait_spill_complete`). FA full-ctx recoverable here.
                            let (block_slices, _pinned) = fa_kv.gather_window_slices(blocks);
                            if !fa_kv.is_shared {
                                // Discrete GPU: same non-CPU-dereferenceable-VRAM
                                // constraint as the swa_window_only branch above —
                                // copy device->host before spilling instead of
                                // zero-copy.
                                match model::shared_kv_backing::slices_to_owned_host(&block_slices) {
                                    Ok(bytes) => {
                                        let id = store_kv.enqueue_spill(
                                            DiskKind::KvObject, full_path, 0, &bytes,
                                        );
                                        Some(laiath_cache::radix::DiskId(id))
                                    }
                                    Err(e) => {
                                        tracing::warn!(
                                            event = "kv_window_spill_d2h_failed",
                                            n_blocks = blocks.len(), error = %e,
                                        );
                                        None
                                    }
                                }
                            } else {
                                let payload_len: u64 = block_slices
                                    .iter()
                                    .map(|&(_, len)| len as u64)
                                    .sum();
                                let id = store_kv.enqueue_spill_descriptor(
                                    model::disk_backing::SpillDescriptor {
                                        kind: DiskKind::KvObject,
                                        tokens: full_path,
                                        pos: 0,
                                        block_slices,
                                        payload_len,
                                    },
                                );
                                Some(laiath_cache::radix::DiskId(id))
                            }
                        }
                    })));

                    // REVISED DESIGN principle 3 — event-gated free. The
                    // zero-copy KV spill above hands the writer LIVE block USM,
                    // so the `Backed→OnDisk` free path must block until the
                    // writer is done before returning those blocks to the pool.
                    // The radix tree fires this with the freshly-spilled DiskId
                    // right before the free; the store waits on its per-id
                    // completion condvar.
                    let store_wait = Arc::clone(store);
                    radix_tree.set_kv_spill_wait_hook(Some(Box::new(move |disk_id| {
                        store_wait.wait_spill_complete(disk_id.0);
                    })));

                    // P7.3: install the same wait mechanism on the FA backing so
                    // `ensure_paged_block_capacity`'s notify-gate can block an
                    // overwrite of a ring slot still being read by an in-flight
                    // SWA-window spill — WITHOUT importing DiskBackingStore. Same
                    // `wait_spill_complete` condvar; keyed on the raw u64 DiskId
                    // `record_swa_spill` stored.
                    let store_swa_wait = Arc::clone(store);
                    fa_arc.set_swa_spill_wait_hook(Box::new(move |disk_id: u64| {
                        store_swa_wait.wait_spill_complete(disk_id);
                    }));
                }

                // Disk-release hook: unlink on-disk objects when their entry is
                // reclaimed (orphan prevention, §7.5). Enqueues async unlink.
                let store_rel = Arc::clone(store);
                radix_tree.set_disk_release_hook(Some(Box::new(move |ids| {
                    for id in ids {
                        store_rel.enqueue_unlink(id.0);
                    }
                })));

                // Cross-restart persistence: install the manifest-node hook so
                // every entry that becomes `tier=OnDisk` (KV demote) or is backed
                // up records its disk membership into the durable manifest.
                let store_mf = Arc::clone(store);
                radix_tree.set_manifest_node_hook(Some(Box::new(
                    move |tokens, token_len, mtp_filled, kv_disk_id, gdn_disk_ids| {
                        let kv = kv_disk_id.map(|d| d.0);
                        let gdn: Vec<(usize, u64)> =
                            gdn_disk_ids.iter().map(|(p, d)| (*p, d.0)).collect();
                        store_mf.record_node(tokens, token_len, mtp_filled, kv, &gdn);
                    },
                )));

                tracing::info!(
                    event = "offload_hooks_installed",
                    gdn_spill_policy = ?radix_tree.gdn_spill_policy(),
                    kv_spill_policy = ?radix_tree.kv_spill_policy(),
                );

                // Cross-restart persistence: reconstruct the radix tree from the
                // nodes recovered in `rehydrate` (above). Each becomes a
                // `tier=OnDisk` entry that `match_prefix_and_lock` finds; the
                // engine's existing restore-from-disk path fires on the hit.
                // `reinsert_ondisk` calls `insert` (NOT demote/backup), so it
                // does NOT re-fire the manifest-node hook — no duplicate records.
                // We drive one `retain_disk_object` per referenced disk id so
                // `path_refs` matches a fresh run (rehydrate seeds it to 0).
                if !rehydrated_nodes.is_empty() {
                    let n_nodes = rehydrated_nodes.len();
                    for node in rehydrated_nodes.drain(..) {
                        let kv = node.kv_disk_id.map(laiath_cache::radix::DiskId);
                        if let Some(k) = node.kv_disk_id {
                            store.retain_disk_object(k);
                        }
                        let gdn: Vec<(usize, laiath_cache::radix::DiskId)> = node
                            .gdn_disk_ids
                            .iter()
                            .map(|(p, id)| {
                                store.retain_disk_object(*id);
                                (*p, laiath_cache::radix::DiskId(*id))
                            })
                            .collect();
                        radix_tree.reinsert_ondisk(
                            &node.tokens,
                            node.entry_token_len,
                            64, // page_size (KV block granularity, lib.rs:1221)
                            node.mtp_filled,
                            kv,
                            gdn,
                        );
                    }
                    tracing::info!(event = "offload_radix_reconstructed", n_nodes);
                }
            }

            // Host-RAM tier T1 (ADR `docs/architecture/adr-host-kv-tier.md`
            // §3.3/§8 Wave 3) — hard-gated on `PlatformKind::DiscreteVRAM`
            // (ADR §5.1 rule 1), via the SAME `gpu.platform_kind()` call
            // `kv_alloc` uses (`shared_kv_backing.rs:201-206`). Deliberately
            // NOT gated on `offload_store`/NVMe being configured — the host
            // tier is a rung of its own, independent of whether NVMe offload
            // is wired. On `IntegratedUMA` (or with no FA backing at all)
            // this block is skipped entirely: `HostBlobStore` is never
            // constructed and neither host hook is installed, so
            // `has_kv_host_spill_hook()` stays `false` and every T1 attempt
            // falls through to the existing direct disk-demote edge — the
            // ADR §9 test-7 "UMA no-op" requirement.
            // The block is also skipped when the resolved KV tier plan has no host tier.
            let kv_tier_disk_available = offload_store_for_hooks.is_some()
                && gdn_state_pool.is_some()
                && shared_fa_kv_backing.is_some();
            let kv_platform_discrete = matches!(
                gpu.platform_kind(),
                laiath_kernels::gpu::PlatformKind::DiscreteVRAM
            );
            // Issue 507: on a discrete GPU a spill hook's GPU-to-host copy
            // issued from a thread other than the engine driver thread (HTTP
            // cache verbs, plan-hint release, the session demote worker,
            // the standalone backup drain) can deadlock inside the Level Zero
            // driver against a shared-USM page fault on the driver thread.
            // Such spills are queued and run by the driver thread
            // (`RadixTree::drain_deferred_device_ops`, called from the driver
            // loop, which binds itself with `bind_device_op_thread`).
            // Integrated GPUs keep the inline path: shared USM there is host
            // memory with no driver page-fault migration.
            radix_tree.set_defer_offthread_device_ops(kv_platform_discrete);
            if kv_platform_discrete && model::shared_kv_backing::swa_pool_flag(shared_fa_kv_backing.as_deref()) {
                tracing::info!(
                    event = "kv_host_tier_off_swa_pool",
                    reason = "gather_by_fa_block_id_unsafe_for_swa_ring"
                );
            }
            let kv_tier_host_available =
                model::shared_kv_backing::kv_host_tier_available(shared_fa_kv_backing.as_deref(), kv_platform_discrete);
            let kv_tier_plan = laiath_cache::kv_tiers::resolve_kv_tiers(
                requested_kv_tiers,
                kv_tier_disk_available,
                kv_tier_host_available,
            );
            tracing::info!(
                event = "kv_tiers_resolved",
                requested = requested_kv_tiers,
                host = kv_tier_plan.host,
                disk = kv_tier_plan.disk,
            );
            if let Some(fa_arc) = shared_fa_kv_backing.as_ref().filter(|_| kv_tier_plan.host) {
                if matches!(
                    gpu.platform_kind(),
                    laiath_kernels::gpu::PlatformKind::DiscreteVRAM
                ) {
                    // OQ-A PLACEHOLDER — TODO: tune via A/B (ADR §9(10) /
                    // §10 OQ-A). Conservative fixed default; `HostBlobStore::new`
                    // itself refuses construction (falls back to no host tier)
                    // if this grossly exceeds real available host RAM (§5.1
                    // rule 3).
                    if let Some(host_store) = model::host_blob_store::HostBlobStore::new(
                        model::host_blob_store::HOST_BLOB_STORE_BUDGET_BYTES,
                    )
                    {
                        let host_store = Arc::new(host_store);
                        // Expose the SAME instance on `EngineState` for the
                        // T2 restore path (see `host_blob_store`'s field doc).
                        host_blob_store = Some(Arc::clone(&host_store));

                        // Host-spill hook: gather the demoted leaf's FA blocks
                        // (or, if `swa_window_only`, ONLY the SWA-class layers'
                        // window pages) into an OWNED host buffer and store it.
                        // Reuses the EXISTING gather functions verbatim (ADR
                        // §4.3(3)/§8 Wave 3) — no new gather logic is written
                        // here. `gather_blocks_to_host_with_mtp` already does a
                        // real d2h `memcpy` (not a zero-copy USM alias), so it
                        // needs no `is_shared` branch; the SWA-window branch
                        // ALWAYS takes the owned-copy (`slices_to_owned_host`)
                        // path (ADR §6.5(7)) since the host tier is dGPU-only
                        // (checked above) — asserted below rather than
                        // silently handling the `is_shared=true` case, which
                        // cannot occur on this path.
                        let host_store_spill = Arc::clone(&host_store);
                        let fa_kv_host = Arc::clone(fa_arc);
                        let mtp_kv_host = shared_mtp_kv_backing.as_ref().map(Arc::clone);
                        // ADR §5.2 host-pressure retry: `radix_tree` (an
                        // `Arc<RadixTree>`) is reentrant-safe to call back
                        // into from this closure — the T1 core that invokes
                        // this hook has already cloned the callback Arc and
                        // dropped its own lock guard BEFORE calling it
                        // (`demote_leaf_kv_to_host_core`'s doc), and the
                        // node this closure is spilling FOR is still
                        // `Resident`/`Backed` (not yet swapped to
                        // `HostResident`), so `demote_coldest_host_kv_to_disk`
                        // walking the tree for a DIFFERENT `HostResident`
                        // victim cannot select or deadlock on this same node.
                        let radix_tree_for_host_retry = Arc::clone(radix_tree);
                        radix_tree.set_kv_host_spill_hook(Some(Box::new(
                            move |blocks, _full_path, mtp_filled, swa_window_only| {
                                use model::host_blob_store::HostBlobKind;
                                debug_assert!(
                                    !fa_kv_host.is_shared,
                                    "KvHostSpillCallback wired on a non-DiscreteVRAM \
                                     platform — the host tier is dGPU-only (ADR §5.1)"
                                );
                                // WP-DR4 demote gate (see the disk hook): decline.
                                if dspark_radix_declines_spill(dspark_radix_on, mtp_filled) || !fa_kv_host.spill_supported() {
                                    return None;
                                }
                                let mtp = if mtp_filled { mtp_kv_host.as_deref() } else { None };
                                let (kind, bytes) = if swa_window_only {
                                    // mc=1 (offload-supported today): the only
                                    // session is slot 0 (mirrors the disk
                                    // hook's identical P4-guard comment above).
                                    let slot_base = 0usize;
                                    let (block_slices, _window_pages) =
                                        fa_kv_host.gather_window_slices_swa_only(blocks, slot_base);
                                    if block_slices.is_empty() {
                                        (HostBlobKind::KvSwaWindow, None)
                                    } else {
                                        let bytes = model::shared_kv_backing::slices_to_owned_host(
                                            &block_slices,
                                        )
                                        .ok();
                                        (HostBlobKind::KvSwaWindow, bytes)
                                    }
                                } else {
                                    (
                                        HostBlobKind::KvObject,
                                        fa_kv_host.gather_blocks_to_host_with_mtp(blocks, mtp).ok(),
                                    )
                                };
                                bytes
                                    .and_then(|b| {
                                        // ADR §5.2: `store()` returning `None`
                                        // is the host-pressure signal — ask
                                        // radix to demote the coldest
                                        // host-resident object to disk and
                                        // retry ONCE. Give up (fall through
                                        // to the direct disk-demote edge) if
                                        // the retry also declines.
                                        host_store_spill.store(kind, &b).or_else(|| {
                                            if radix_tree_for_host_retry
                                                .demote_coldest_host_kv_to_disk()
                                            {
                                                host_store_spill.store(kind, &b)
                                            } else {
                                                None
                                            }
                                        })
                                    })
                                    .map(laiath_cache::radix::HostBlobId)
                            },
                        )));
                        // Lets radix skip the host-router reclaim for a node
                        // whose KV can never fit the host store.
                        radix_tree.set_kv_host_budget_bytes(host_store.budget_bytes());

                        // Host-release hook: free a host blob's pinned
                        // allocation + budget reservation on reclaim (mirrors
                        // the disk-release hook above).
                        let host_store_rel = Arc::clone(&host_store);
                        radix_tree.set_host_release_hook(Some(Box::new(move |ids| {
                            for id in ids {
                                host_store_rel.release(id.0);
                            }
                        })));

                        // Host-RAM tier T3 (ADR §5.2/§8 Wave 4): migrate a
                        // host-resident KV blob's bytes to disk on host
                        // budget pressure (the "real write" half of T3 — the
                        // free-metadata-flip half needs no hook). Only
                        // installable when NVMe offload is ALSO configured
                        // (`offload_store_for_hooks`); with no disk store
                        // there is nowhere to write to, so this half of T3
                        // is simply unavailable and `demote_coldest_host_kv
                        // _to_disk` declines any candidate with no surviving
                        // `kv_disk_id` — the free-flip half still works.
                        if let Some(disk_store) = offload_store_for_hooks.as_ref() {
                            let host_store_fetch = Arc::clone(&host_store);
                            let disk_store_write = Arc::clone(disk_store);
                            radix_tree.set_host_kv_to_disk_hook(Some(Box::new(
                                move |host_id, kind, full_path| {
                                    use laiath_cache::radix::HostKvBlobKind;
                                    use model::disk_backing::DiskKind;
                                    use model::host_blob_store::HostBlobKind;
                                    // G-2 fix: `kind` is resolved by the cache
                                    // side (`RadixTree`'s `host_kv_blob_kind`
                                    // table, populated at T1 spill time) and
                                    // forwarded here directly — fetch with the
                                    // CORRECT store kind up front, never by
                                    // trying `KvObject` then falling back to
                                    // `KvSwaWindow` (ADR §6.5(5) is now
                                    // superseded by this direct threading).
                                    let (store_kind, disk_kind) = match kind {
                                        HostKvBlobKind::KvObject => {
                                            (HostBlobKind::KvObject, DiskKind::KvObject)
                                        }
                                        HostKvBlobKind::KvSwaWindow => {
                                            (HostBlobKind::KvSwaWindow, DiskKind::KvSwaWindow)
                                        }
                                    };
                                    let bytes = host_store_fetch.fetch(host_id.0, store_kind)?;
                                    let id = disk_store_write.enqueue_spill(
                                        disk_kind,
                                        full_path,
                                        0,
                                        &bytes,
                                    );
                                    Some(laiath_cache::radix::DiskId(id))
                                },
                            )));
                        }

                        // Host-RAM tier (ADR §3.4/§6.6/§8 Wave 5) — GDN
                        // dimension. The existing disk-tier GDN spill closure
                        // (`set_gdn_spill_hook` above) ALREADY produces
                        // host-side bytes via `copy_slot_to_host` before
                        // calling `enqueue_spill` — per the ADR's explicit
                        // claim (§6.6: "no new gather code at all, just a
                        // different sink"), verified here by reuse rather
                        // than re-derivation: the SAME `copy_slot_to_host`
                        // call feeds `host_store.store` instead of
                        // `enqueue_spill`.
                        if let Some(gdn_arc) = gdn_state_pool.as_ref() {
                            let host_store_gdn_spill = Arc::clone(&host_store);
                            let gdn_spill_host = Arc::clone(gdn_arc);
                            // ADR §5.2 host-pressure retry, GDN sibling of the
                            // KV host-spill closure's identical pattern above.
                            let radix_tree_for_gdn_host_retry = Arc::clone(radix_tree);
                            radix_tree.set_gdn_host_spill_hook(Some(Box::new(
                                move |slots, full_path, positions| {
                                    use model::host_blob_store::HostBlobKind;
                                    let _ = full_path; // content-addressing is disk-only; host store is a flat id->blob map (§4.4)
                                    let mut out = Vec::with_capacity(slots.len());
                                    for (i, &slot) in slots.iter().enumerate() {
                                        let pos = positions.get(i).copied().unwrap_or(0);
                                        // The D2H copy fills the pinned store buffer directly
                                        // (no intermediate Vec / second memcpy).
                                        let snap_bytes = gdn_spill_host.snapshot_bytes();
                                        let copy_err: std::cell::RefCell<Option<anyhow::Error>> =
                                            std::cell::RefCell::new(None);
                                        let fill = |dst: &mut [std::mem::MaybeUninit<u8>]| -> Result<(), ()> {
                                            gdn_spill_host
                                                .copy_slot_to_host_into(slot, dst)
                                                .map_err(|e| *copy_err.borrow_mut() = Some(e))
                                        };
                                        let mut stored = host_store_gdn_spill.store_with(
                                            HostBlobKind::GdnSnapshot,
                                            snap_bytes,
                                            &fill,
                                        );
                                        if stored.is_none() && copy_err.borrow().is_none() {
                                            if radix_tree_for_gdn_host_retry.demote_coldest_host_gdn_to_disk() {
                                                stored = host_store_gdn_spill.store_with(
                                                    HostBlobKind::GdnSnapshot,
                                                    snap_bytes,
                                                    &fill,
                                                );
                                            }
                                        }
                                        match copy_err.into_inner() {
                                            None => {
                                                if let Some(id) = stored {
                                                    out.push((
                                                        pos,
                                                        laiath_cache::radix::HostBlobId(id),
                                                    ));
                                                }
                                                // else: budget still full after
                                                // the one retry — this position
                                                // falls through to the direct
                                                // disk edge (ADR §7.1).
                                            }
                                            Some(e) => {
                                                tracing::warn!(
                                                    event = "gdn_host_spill_copy_failed",
                                                    slot = slot.0, pos, error = %e,
                                                );
                                            }
                                        }
                                    }
                                    out
                                },
                            )));

                            // Host-RAM tier T3 (ADR §5.2/§8 Wave 5), GDN
                            // dimension. Same "only installable when NVMe
                            // offload is ALSO configured" gate as the KV
                            // sibling above — with no disk store the
                            // free-metadata-flip half of T3 still works.
                            if let Some(disk_store) = offload_store_for_hooks.as_ref() {
                                let host_store_gdn_fetch = Arc::clone(&host_store);
                                let disk_store_gdn_write = Arc::clone(disk_store);
                                radix_tree.set_host_gdn_to_disk_hook(Some(Box::new(
                                    move |host_id, full_path, pos| {
                                        use model::disk_backing::DiskKind;
                                        use model::host_blob_store::HostBlobKind;
                                        let bytes = host_store_gdn_fetch
                                            .fetch(host_id.0, HostBlobKind::GdnSnapshot)?;
                                        let id = disk_store_gdn_write.enqueue_spill(
                                            DiskKind::GdnSnapshot, full_path, pos, &bytes,
                                        );
                                        Some(laiath_cache::radix::DiskId(id))
                                    },
                                )));
                            }
                        }

                        tracing::info!(
                            event = "host_blob_store_hooks_installed",
                            budget_bytes = host_store.budget_bytes(),
                        );
                    }
                }
            }
        }

        // C2 (2026-05-08, SGLang-aligned): default 0 = one snapshot per
        // radix entry at finalize. from_radix_hit accepts un-aligned
        // snap_pos via COW on the partial tail block, so per-boundary
        // capture is no longer required for radix hit coverage. Set to
        // a positive value only for mid-session truncation-recovery
        // debug probes. See mamba_radix_cache.py:775 assert
        // len(mamba_value) == 1 for the SGLang parity invariant.
        // NVMe backup-trigger policy (2026-06-08). Default OnHit = status quo.
        // (2026-06-11) Models that opt in via `prefers_always_backup_trigger`
        // (today: Gemma 4 SWA) auto-promote to Always when offload is wired
        // up — cold prompt KV reaches disk via the standalone MTP path's
        // finalize enqueue_backup, and the SWA window-only spill keeps the
        // disk cost low. The env var ALWAYS wins for A/B and bisect.
        let backup_trigger = resolve_backup_trigger(
            std::env::var("LAIATH_BACKUP_TRIGGER").ok().as_deref(),
            weights.config.prefers_always_backup_trigger(),
            offload_store.is_some(),
        );
        let backup_queue_cap: usize = std::env::var("LAIATH_BACKUP_QUEUE_CAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&c: &usize| c > 0)
            .unwrap_or(256);
        if backup_trigger == BackupTrigger::Always {
            tracing::info!(
                event = "backup_trigger_always",
                queue_cap = backup_queue_cap,
                "NVMe backup-trigger = always (proactive offload of every published node)"
            );
        }

        // #668: `MtpOperatingMode::select` is arch-neutral on `has_mtp`. Pass
        // `mtp_weights.is_some() || mtp_gemma4_weights.is_some()` so `mtp_mode`
        // is Concurrent for Gemma 4 too (it was previously Qwen-only, leaving
        // Gemma 4 in Disabled and forcing every request onto the standalone
        // single-session driver).
        let mtp_mode = model::mtp_scratch_pool::MtpOperatingMode::select(
            mtp_weights.is_some() || mtp_gemma4_weights.is_some(),
            max_concurrent,
            max_ctx,
        );
        // Qwen3.6 MTP scratch pool — gated on the Qwen3.6 head (`mtp_weights`) and the shared MTP backing
        // (which a Qwen4Moe head also builds), so it stays Qwen3.6-only.
        let mtp_scratch_pool = if mtp_mode.pool_size() > 0
            && mtp_weights.is_some()
            && shared_mtp_kv_backing.is_some()
        {
            let pool_ctx = mtp_mode.effective_max_ctx(max_ctx)
                + 2 /* draft_size */ + 16; // session padding per generate_speculative_soa
            match model::mtp_scratch_pool::MtpScratchPool::new(
                mtp_mode.pool_size(),
                &gpu,
                &weights,
                pool_ctx,
                shared_mtp_kv_backing.clone().unwrap(),
            ) {
                Ok(pool) => {
                    tracing::info!(
                        event = "mtp_scratch_pool_init",
                        mode = ?mtp_mode,
                        pool_size = mtp_mode.pool_size(),
                        effective_max_ctx = mtp_mode.effective_max_ctx(max_ctx),
                        "MTP scratch pool allocated"
                    );
                    Some(pool)
                }
                Err(e) => {
                    tracing::warn!(
                        event = "mtp_scratch_pool_alloc_failed",
                        error = %e,
                        "MTP scratch pool allocation failed — falling back to legacy single-scratch"
                    );
                    None
                }
            }
        } else {
            None
        };

        // #668 — Gemma 4 MTP scratch pool for concurrent spec-decode. Only
        // allocated when a Gemma 4 MTP head is loaded AND the mode permits
        // batching (pool_size >= 2). At pool_size == 1 (SingleLongCtx) the
        // standalone driver keeps the single `mtp_gemma4_scratch` (AC5).
        // A target the batched path cannot serve gets no pool: its requests run batched AR, as on any no-pool target.
        let mtp_gemma4_pool = if mtp_mode.pool_size() >= 2 {
            let refusal = mtp_gemma4_weights
                .as_ref()
                .and_then(|_| model::utils::g4_mtp_weights_refusal(&weights));
            if let Some(why) = refusal {
                crate::eprint_line(&format!(
                    "[mtp_gemma4] warning: this target has no batched MTP path, requests run batched AR without MTP: {why}"
                ));
                None
            } else if let Some(ref mtp_g4) = mtp_gemma4_weights {
                let g4_pool_size = g4_mtp_pool_size(mtp_mode.pool_size());
                if g4_pool_size < mtp_mode.pool_size() {
                    crate::eprint_line(&format!(
                        "[mtp_gemma4] pool clamped to 64 sessions (max_concurrent={max_concurrent})"
                    ));
                }
                match model::mtp_scratch_pool::MtpScratchPoolGemma4::new(
                    g4_pool_size,
                    &gpu,
                    mtp_g4,
                    weights.hidden_size,
                ) {
                    Ok(pool) => {
                        tracing::info!(
                            event = "mtp_gemma4_pool_init",
                            mode = ?mtp_mode,
                            pool_size = g4_pool_size,
                            "Gemma 4 MTP scratch pool allocated"
                        );
                        Some(pool)
                    }
                    Err(e) => {
                        tracing::warn!(
                            event = "mtp_gemma4_pool_alloc_failed",
                            error = %e,
                            "Gemma 4 MTP scratch pool allocation failed — requests run batched AR scheduler slots without MTP"
                        );
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        // One startup line per scheduler-bypass configuration (priority scheduling on), so no
        // configuration changes outcome silently.
        if cfg.priority_scheduling {
            let qwen4moe = weights.config.arch_tag() == model::config::ModelArch::Qwen4Moe;
            let inp = PrioBypassInputs {
                dspark_loaded: dspark_weights.is_some() && dspark_scratch.is_some(),
                inkling2_loop: weights.config.is_inkling2_loop(),
                inkling_draft: dspark_weights.as_ref().is_some_and(|w| w.inkling.is_some()),
                qwen4moe,
                dflash2_loaded: dflash2_weights.is_some(),
                dflash2_force_scheduler_env: std::env::var("LAIATH_DFLASH2_FORCE_SCHEDULER").ok().as_deref()
                    == Some("1"),
                gemma4: weights.config.is_gemma4(),
                g4_mtp_loaded: mtp_gemma4_weights.is_some() && mtp_gemma4_scratch.is_some(),
                qwen_mtp_loaded: mtp_weights.is_some() && mtp_scratch.is_some() && !qwen4moe,
                qwen_pool_present: mtp_scratch_pool.is_some(),
                mtp_scheduler_env: std::env::var("LAIATH_MTP_SCHEDULER").ok().as_deref() != Some("0"),
                max_concurrent,
                mtp_pool_size: mtp_mode.pool_size(),
            };
            // One `write_all` each (eprint_line): a piecewise eprintln was split by the tracing writer.
            for name in prio_bypass_configs(&inp) {
                crate::eprint_line(&format!("[laiath/prio] bypass config={name} priority=not_applied reason=scheduler_bypass"));
            }
            if let Some((n, m)) = prio_mtp_pool_short(&inp) {
                crate::eprint_line(&format!(
                    "[laiath/prio] mtp_pool_short config=qwen_mtp pool={n} max_concurrent={m} take_fail=error"
                ));
            }
        }

        // ADR-018 Change B (revised, GDN pool position-based indexing): GDN
        // pertok snapshot lifetime is intra-round only — written by the
        // batched-verify kernel and read exactly once, immediately after, by
        // `rollback_gdn_to_committed`, in the same call, on the same in-order
        // GPU queue. It is never read across a round boundary and never read
        // by a different session's call. This means the GDN pool slot only
        // needs to be distinct WITHIN a single batched-verify call — it is
        // not a persistent per-session identity like MTP's `scratch_index`
        // convention. So `slots` only needs to cover the largest co-batch
        // group that can ever be built in a single round: MTP's own
        // co-batched scratch-pool size when MTP is active (mirrors
        // `MtpScratchPool`'s sizing — MTP genuinely does need cross-round
        // slot stability per its own convention, see
        // `model/forward/qwen/verify.rs`), or DFlash2's `dflash2_round_slots`
        // (the co-batch width capped at `max_concurrent`, computed once
        // above as the single source of truth) when DFlash2 is active. Both
        // are mutually exclusive with MTP per model (enforced above), so at
        // most one of these two arms is actually nonzero, but sizing for
        // both keeps this correct if that exclusivity is ever loosened.
        // ADR-017 §9 Gate G3-c already ran N=4 sessions sharing GDN pool
        // slot 0 across in-order rounds and got byte-identical output vs.
        // solo, which is the existing empirical proof that position-based
        // (not persistent-index) slot reuse is safe here.
        let dspine_slots = if dspine_weights.is_some() { dspine_slot_count(max_concurrent) } else { 0 };
        let gdn_pertok_pool_slots = mtp_mode
            .pool_size()
            .max(dflash2_round_slots)
            .max(dspine_slots)
            .max(1);
        tracing::info!(
            event = "gdn_pertok_pool_init",
            mtp_pool_size = mtp_mode.pool_size(),
            dflash2_round_slots,
            dspine_slots,
            slots = gdn_pertok_pool_slots,
            "GdnPertokPool sized"
        );
        let gdn_pertok_pool = model::gdn_pertok_pool::GdnPertokPool::new(gdn_pertok_pool_slots);

        Ok(EngineState {
            gguf_path,
            tokenizer,
            gpu,
            weights,
            mtp_weights,
            mtp_scratch,
            mtp_gemma4_weights,
            mtp_gemma4_scratch,
            mtp_gemma4_pool,
            dspark_weights,
            dspark_radix_on,
            inkling_draft: std::sync::Mutex::new(None),
            #[cfg(feature = "sycl")]
            inkling2_recycle: std::sync::Mutex::new(None),
            dspark_scratch,
            dspark_block_size,
            dspark_verify_k,
            dspark_confidence_threshold,
            dflash2_weights,
            dspine_weights,
            dspine_spec,
            q4m_mtp,
            q4m_batch,
            #[cfg(feature = "sycl")]
            q4m_df2,
            #[cfg(feature = "sycl")]
            q4m_df2_kv,
            #[cfg(feature = "sycl")]
            q4e_mtp,
            dflash2_scratch,
            dflash2_shared_scratch,
            dflash2_verify_cobatch_width,
            vision_weights,
            coord: coord_arc,
            scheduler: Arc::new(Mutex::new(scheduler)),
            gdn_state_pool,
            vit_output_cache,
            offload_store,
            host_blob_store,
            shared_fa_kv_backing,
            shared_fa_kv_backing_tq,
            shared_fa_kv_backing_oscar,
            shared_mtp_kv_backing,
            max_ctx,
            mtp_mode,
            mtp_scratch_pool,
            gdn_pertok_pool,
            cb_disabled,
            sys_decode_active_us: std::sync::atomic::AtomicU64::new(0),
            sys_decode_tokens: std::sync::atomic::AtomicU64::new(0),
            sys_mtp_draft_active_us: std::sync::atomic::AtomicU64::new(0),
            cb_draft_ticks_total: std::sync::atomic::AtomicU64::new(0),
            cb_draft_ticks_ge_2: std::sync::atomic::AtomicU64::new(0),
            backup_trigger,
            offload_backup_queue: std::sync::Mutex::new(std::collections::VecDeque::new()),
            backup_queue_cap,
            max_concurrent,
            swa_window_stager,
            multicard_devices: None,
        })
    }

    /// Inkling2 request-end hook: print `EXPERT-POOL` + `INKLING2-DEVICE` with the cumulative counters
    /// (V14). No-op for any other model or when the pool is not created. Called by the request-end
    /// site in `laiath-engine/src/state.rs`.
    pub fn log_inkling2_pool_state(&self) {
        if let Some(p) = self.weights.inkling2.as_ref().and_then(|g| g.pool.get()) {
            if let Ok(pool) = p.lock() {
                pool.log_state();
            }
        }
    }

    /// `Always`-mode: enqueue a published radix node's full token-path for a
    /// later forced backup (drained one-per-tick by the decode dispatch). No-op
    /// under `OnHit` (the queue stays empty and the drain never runs), so the
    /// default path pays nothing. Bounded by `backup_queue_cap`; on overflow
    /// the OLDEST entry is dropped (miss-safe — a dropped node still
    /// pressure-evict-spills later) and a warn is logged with the drop.
    pub fn enqueue_backup(&self, path: Vec<laiath_cache::radix::TokenId>) {
        if self.backup_trigger != BackupTrigger::Always {
            return;
        }
        if path.is_empty() {
            return;
        }
        if let Ok(mut q) = self.offload_backup_queue.lock() {
            tracing::debug!(
                event = "backup_enqueue",
                path_len = path.len(),
                queue_size_after = q.len() + 1,
            );
            q.push_back(path);
            while q.len() > self.backup_queue_cap {
                q.pop_front();
                tracing::warn!(
                    event = "backup_queue_overflow",
                    cap = self.backup_queue_cap,
                    "offload_backup_queue full — dropped oldest pending node (will spill on eviction)"
                );
            }
        }
    }

    /// `Always`-mode: pop the oldest pending node-path for this tick's forced
    /// backup. Returns `None` under `OnHit` or when the queue is empty.
    pub fn dequeue_backup(&self) -> Option<Vec<laiath_cache::radix::TokenId>> {
        if self.backup_trigger != BackupTrigger::Always {
            return None;
        }
        self.offload_backup_queue
            .lock()
            .ok()
            .and_then(|mut q| q.pop_front())
    }
}

// Engine-init smoke test (Qwen3.5/3.6-VL Phase 2, task #8 verification item
// #5): `EngineState::from_config` populates `vision_weights: Some(_)` when
// `gguf_mmproj_path: RSome(...)` is given, and leaves it `None` when
// `gguf_mmproj_path: RNone`. Requires a real GPU + the full base-model GGUF
// (from_config loads the entire model, not just the ViT), so this is
// `sycl`-gated like the rest of the GPU-dependent tests (e.g.
// `model::vit::tests`) and cannot run in a sandbox lacking the `ocloc` AOT
// toolchain needed to build `laiath-kernels` with `--features sycl`.
#[cfg(all(test, feature = "sycl"))]
mod vision_weights_from_config_tests {
    use super::EngineState;
    use abi_stable::std_types::{ROption, RString, RVec};
    use laiath_engine_abi::REngineConfig;
    use std::path::Path;

    fn base_gguf() -> String {
        laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
    }
    fn mmproj_gguf() -> String {
        laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/mmproj-BF16.gguf")
    }

    fn maybe_skip() -> Option<String> {
        if !Path::new(&base_gguf()).exists() {
            return Some(format!("base GGUF not present at {}; skipping", base_gguf()));
        }
        if !Path::new(&mmproj_gguf()).exists() {
            return Some(format!("mmproj GGUF not present at {}; skipping", mmproj_gguf()));
        }
        None
    }

    const CHILD_ENV: &str = "LAIATH_VISION_FROM_CONFIG_CHILD";

    /// `from_config` installs the process-wide offload decision, which an earlier test of this
    /// binary that read an offload getter has already legacy-initialised (install then refuses),
    /// so the body runs in a fresh child process of this binary on the one named test.
    fn in_child(name: &str, body: impl FnOnce()) {
        if std::env::var_os(CHILD_ENV).is_some() {
            body();
            return;
        }
        let filter = format!("vision_weights_from_config_tests::{name}");
        let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args([filter.as_str(), "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, "1")
            .output()
            .expect("spawn child test binary");
        let stdout = String::from_utf8_lossy(&out.stdout);
        eprintln!("---- child stdout ----\n{stdout}---- child stderr ----\n{}", String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "child {name} failed: {:?}", out.status);
        assert!(stdout.contains("test result: ok. 1 passed"), "child {name} did not run the test");
    }

    fn base_config(gguf_mmproj_path: ROption<RString>) -> REngineConfig {
        REngineConfig {
            priority_scheduling: false,
            gguf_path: RString::from(base_gguf()),
            gguf_mtp_path: ROption::RNone,
            gguf_mmproj_path,
            dspark_draft_path: ROption::RNone,
            dflash2_draft_path: ROption::RNone,
            dspine_draft_path: ROption::RNone,
            dspine_width: 0,
            max_ctx: 4096,
            max_concurrent: 1,
            extras: RVec::new(),
        }
    }

    /// `gguf_mmproj_path: RSome(...)` -> `vision_weights: Some(_)`.
    #[test]
    fn from_config_with_mmproj_path_populates_vision_weights() {
        if let Some(reason) = maybe_skip() {
            eprintln!("SKIP: {reason}");
            return;
        }
        in_child("from_config_with_mmproj_path_populates_vision_weights", || {
            let cfg = base_config(ROption::RSome(RString::from(mmproj_gguf())));
            let state = EngineState::from_config(&cfg).expect("from_config with mmproj");
            assert!(state.vision_weights.is_some(),
                "vision_weights must be Some(_) when gguf_mmproj_path is RSome(valid path)");
        });
    }

    /// `gguf_mmproj_path: RNone` -> `vision_weights: None` (text-only, no
    /// regression). An explicit `--mmproj` that fails to load or is rejected
    /// refuses engine init instead (`vision_weights_refused`).
    #[test]
    fn from_config_without_mmproj_path_leaves_vision_weights_none() {
        if let Some(reason) = maybe_skip() {
            eprintln!("SKIP: {reason}");
            return;
        }
        in_child("from_config_without_mmproj_path_leaves_vision_weights_none", || {
            let cfg = base_config(ROption::RNone);
            let state = EngineState::from_config(&cfg).expect("from_config without mmproj");
            assert!(state.vision_weights.is_none(),
                "vision_weights must be None when gguf_mmproj_path is RNone");
        });
    }
}

/// Writes `line` plus a newline to stderr with one `write_all`, so a writer that does not share this
/// module's stderr lock (another thread's tracing writer, the server side in DLL mode) cannot land inside it.
pub fn eprint_line(line: &str) {
    use std::io::Write;
    let mut buf = String::with_capacity(line.len() + 1);
    buf.push_str(line);
    buf.push('\n');
    let _ = std::io::stderr().lock().write_all(buf.as_bytes());
}

/// C-KVLINE: `[kv_pool] pool_blocks=<n> block_bytes=<b> kv_mb=<m>`, `m = n * b / 1048576`
/// rounded down. Printed once the paged KV pool size is final (every model).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn kv_pool_line(pool_blocks: usize, block_bytes: u64) -> String {
    let kv_mb = pool_blocks as u64 * block_bytes / 1_048_576;
    format!("[kv_pool] pool_blocks={pool_blocks} block_bytes={block_bytes} kv_mb={kv_mb}")
}

/// Which term set the DSpark-radix usable ceiling (RT-27 `cap_src`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
enum CapSrc {
    Global,
    HostAvail,
    Env,
}

impl CapSrc {
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    fn as_str(self) -> &'static str {
        match self {
            CapSrc::Global => "global",
            CapSrc::HostAvail => "host_avail",
            CapSrc::Env => "env",
        }
    }
}

/// DSpark-radix usable KV ceiling: `min(kv_budget, host_avail - reserve (saturating), env_cap)`,
/// with the term that set the min (ties keep the earlier of global, host_avail, env).
/// `host_avail` is `Some` on UMA only, read after the weights are resident (so it already
/// excludes them); `reserve` = prefill_arena_reserve + headroom.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn dspark_radix_cap_bytes(
    kv_budget: u64,
    host_avail: Option<u64>,
    reserve: u64,
    env_cap: Option<u64>,
) -> (u64, CapSrc) {
    let mut best = (kv_budget, CapSrc::Global);
    if let Some(h) = host_avail {
        let c = h.saturating_sub(reserve);
        if c < best.0 {
            best = (c, CapSrc::HostAvail);
        }
    }
    if let Some(e) = env_cap {
        if e < best.0 {
            best = (e, CapSrc::Env);
        }
    }
    best
}

/// Draft sub-pool dims `(num_layers, kv_stride)` from the draft's own dims; `None` when the
/// switch is off or an MTP head is present (exclusive, `reason=mtp_present`).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn dspark_radix_pool_dims(
    n_layers_d: usize,
    n_kv_d: usize,
    hd_d: usize,
    mtp_present: bool,
    active: bool,
) -> Option<(usize, usize)> {
    if !active || mtp_present {
        return None;
    }
    Some((n_layers_d, n_kv_d * hd_d))
}

/// bf16 words per K / V row of the Qwen4Moe MTP head (`mtp_qwen4moe::KV_STRIDE`).
#[cfg(feature = "sycl")]
const Q4M_HEAD_KV_STRIDE: usize = model::mtp_qwen4moe::KV_STRIDE;
#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
const Q4M_HEAD_KV_STRIDE: usize = 512;

/// MTP sub-pool dims `(layers, kv_stride, qwen4moe_idx)` for the loaded head: Qwen3.6 head -> the trunk stride
/// without idx; Qwen4Moe head -> its own stride with an idx pool (only when it equals the trunk stride, the pool
/// is index-aliased with the trunk blocks); none -> `None`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn mtp_head_pool_dims(
    has_q36_head: bool,
    has_q4m_head: bool,
    trunk_stride: usize,
    q4m_stride: usize,
) -> Option<(usize, usize, bool)> {
    if has_q36_head {
        Some((1, trunk_stride, false))
    } else if has_q4m_head && q4m_stride == trunk_stride {
        Some((1, q4m_stride, true))
    } else {
        None
    }
}

/// Inkling-2 global pool cushion in blocks; `inkling2_loop::kv::GLOBAL_CUSHION_BLOCKS` re-exports it.
pub(crate) const INKLING2_POOL_CUSHION_BLOCKS: usize = 8;

/// Inkling-2 global pool blocks P: `None` -> `max_concurrent.max(1) * ceil(max_ctx/64) + cushion`;
/// `Some(b)` (`LAIATH_POOL_BLOCKS`) -> `b` when `b >= ceil(max_ctx/64) + 1`, else an error naming the knob.
pub(crate) fn inkling2_pool_blocks(
    max_ctx: usize,
    max_concurrent: usize,
    override_blocks: Option<usize>,
) -> Result<usize, String> {
    let logical = max_ctx.div_ceil(model::arch::inkling2_loop::kv::PAGE);
    match override_blocks {
        None => Ok(max_concurrent.max(1) * logical + INKLING2_POOL_CUSHION_BLOCKS),
        Some(b) if b >= logical + 1 => Ok(b),
        Some(b) => Err(format!(
            "inkling2_loop: LAIATH_POOL_BLOCKS={b} is below the minimum {} (one session of {max_ctx} tokens = {logical} blocks, plus 1)",
            logical + 1
        )),
    }
}

/// Inkling-2 `LAIATH_POOL_BLOCKS` value, unfiltered by the generic `>= 64` rule (P may be below 64; the floor is
/// checked by [`inkling2_pool_blocks`]); `0` or an unparsable value means unset.
pub(crate) fn inkling2_pool_override(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok()).filter(|&b| b > 0)
}

/// SWA ring blocks per slot at effective prefill chunk `c_eff`: `ring_rows / 64` (24 at c_eff 512).
pub(crate) fn inkling2_swa_ring_blocks(c_eff: usize) -> usize {
    model::arch::inkling2_loop::kv::ring_rows_for_chunk(c_eff) / model::arch::inkling2_loop::kv::PAGE
}

/// Bytes of one global pool block across the 8 global ranks (`8 * 64 * 4096` = 2,097,152).
pub(crate) fn inkling2_block_bytes() -> usize {
    model::arch::inkling2_loop::kv::GLOBAL_BLOCK_BYTES
}

/// Backing bytes: `4096 * (8 * 64 * P + 40 * R * max_concurrent)`, `R` = ring rows per slot (`ring_blocks * 64`).
pub(crate) fn inkling2_backing_bytes(pool_blocks: usize, ring_blocks: usize, max_concurrent: usize) -> usize {
    use model::arch::inkling2_loop::kv as k;
    k::BYTES_PER_TOKEN_SLOT
        * (k::N_GLOBAL * k::PAGE * pool_blocks + k::N_SWA * ring_blocks * k::PAGE * max_concurrent.max(1))
}

#[cfg(test)]
mod inkling2_sizing {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pool_blocks_default() {
        assert_eq!(inkling2_pool_blocks(2048, 1, None).unwrap(), 40);
        assert_eq!(inkling2_pool_blocks(8192, 1, None).unwrap(), 136);
        assert_eq!(inkling2_pool_blocks(65536, 1, None).unwrap(), 1032);
        assert_eq!(inkling2_pool_blocks(8192, 4, None).unwrap(), 4 * 128 + 8);
        assert_eq!(inkling2_pool_blocks(8192, 0, None).unwrap(), 136);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pool_blocks_override() {
        assert_eq!(inkling2_pool_blocks(8192, 1, Some(129)).unwrap(), 129);
        let e = inkling2_pool_blocks(8192, 1, Some(128)).unwrap_err();
        assert!(e.contains("LAIATH_POOL_BLOCKS") && e.contains("128") && e.contains("129"), "{e}");
        // 128 blocks at max_ctx 65536 (1024 logical) is refused
        assert!(inkling2_pool_blocks(65536, 1, Some(128)).is_err());
        // The raw env read keeps a P below 64 (E4: --pool-blocks 40 at max_ctx 2048 -> P 40, not the mc-4
        // default 136); 0, empty and junk stay "unset".
        assert_eq!(inkling2_pool_override(Some("40")), Some(40));
        assert_eq!(inkling2_pool_blocks(2048, 4, inkling2_pool_override(Some("40"))).unwrap(), 40);
        assert_eq!(inkling2_pool_override(Some("0")), None);
        assert_eq!(inkling2_pool_override(Some("x")), None);
        assert_eq!(inkling2_pool_override(None), None);
        // Negative control: the generic `>= 64` filter dropped 40, giving the default 136 at mc 4.
        assert_eq!(inkling2_pool_blocks(2048, 4, Some(40).filter(|&b| b >= 64)).unwrap(), 136);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ring_and_block_bytes() {
        assert_eq!(inkling2_swa_ring_blocks(512), 24);
        assert_eq!(inkling2_block_bytes(), 2_097_152);
        assert_eq!(
            inkling2_swa_ring_blocks(512) * 64,
            model::arch::inkling2_loop::kv::KvLayout::new(65536, 512).unwrap().r
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn backing_bytes() {
        let ring = inkling2_swa_ring_blocks(512);
        assert_eq!(inkling2_backing_bytes(136, ring, 1), 536_870_912);
        assert_eq!(inkling2_backing_bytes(1032, ring, 1), 2_415_919_104);
    }
}

/// Sessions of the Gemma 4 MTP scratch pool: `max_concurrent`, capped at the
/// 64 rows one batched draft / verify launch serves.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn g4_mtp_pool_size(max_concurrent: usize) -> usize {
    max_concurrent.min(64)
}

/// Lower bound of the paged KV pool in blocks (L5):
/// `max(max_concurrent, 1) * fa_blocks * cushion_mul + 8`, at least 64. Value-identical for every model.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn kv_pool_lower_blocks(max_concurrent: usize, fa_blocks: usize, cushion_mul: usize) -> usize {
    (max_concurrent.max(1) * fa_blocks * cushion_mul + 8).max(64)
}

#[cfg(test)]
mod tests {
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_strict_route_and_mb_env_parse() {
        assert_eq!(super::parse_df2_strict_route(None), Ok(false));
        assert_eq!(super::parse_df2_strict_route(Some("")), Ok(false));
        for v in ["1", "true", "TRUE", "On", "yes"] {
            assert_eq!(super::parse_df2_strict_route(Some(v)), Ok(true), "{v}");
        }
        let e = super::parse_df2_strict_route(Some("0")).unwrap_err();
        assert!(e.contains("LAIATH_DF2_STRICT_ROUTE"), "{e}");
        assert_eq!(super::parse_mb_env("X_MB", None), Ok(None));
        assert_eq!(super::parse_mb_env("X_MB", Some("512")), Ok(Some(512)));
        assert!(super::parse_mb_env("X_MB", Some("2g")).unwrap_err().contains("X_MB"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_igpu_multislot_routes_ar() {
        use super::df2_multislot_refusal as r;
        assert!(!r(4, false, true, false)); // iGPU, mc > 1: routes to AR, no refusal
        assert!(r(4, false, true, true)); // iGPU, mc > 1, strict route: refused
        assert!(!r(1, false, true, true)); // solo never refused, strict or not
        assert!(!r(1, false, false, false)); // solo never refused
        assert!(r(2, false, false, false)); // non-iGPU without the ragged engine: refused
        assert!(!r(4, true, false, true)); // ragged discrete GPU: unchanged
        // Control: the old rule (refuse whenever mc > 1 without the ragged device) refuses the iGPU row.
        let old = |mc: usize, ragged: bool| mc > 1 && !ragged;
        assert!(old(4, false) && !r(4, false, true, false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn g4_mtp_pool_size_clamps_at_64() {
        use super::g4_mtp_pool_size as size;
        assert_eq!([size(4), size(64), size(65), size(200)], [4, 64, 64, 64]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_radix_decide_table() {
        use super::dflash2_radix_decide as d;
        assert!(d(None, true, true, false));
        assert!(!d(None, true, false, false));
        assert!(!d(Some("1"), true, false, false)); // B1: no ragged engine -> off
        assert!(d(Some("1"), true, true, false));
        assert!(!d(Some("0"), true, true, false));
        assert!(!d(None, false, true, false));
        assert!(!d(None, false, false, false));
        assert!(d(Some("1"), false, true, false));
        assert!(d(Some("1"), false, false, false));
        assert!(!d(Some("0"), false, false, false));
        assert!(d(None, false, true, true)); // qwen35 mc > 1: default on
        assert!(!d(None, false, true, false)); // qwen35 mc 1: default stays off
        assert!(d(Some("1"), false, true, false)); // qwen35 mc 1: explicit on
        assert!(!d(Some("0"), false, true, true)); // qwen35 mc > 1: opt-out
        assert!(d(Some("1"), false, true, true));
        for q in [false, true] {
            for r in [false, true] {
                for q35 in [false, true] {
                    assert_eq!(d(Some("x"), q, r, q35), d(None, q, r, q35));
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_radix_route_rows() {
        use super::{dflash2_radix_decide as d, dflash2_radix_route as r};
        assert!(r(true, true, 4, false));
        assert!(r(true, false, 1, false));
        assert!(!r(true, false, 1, true));
        assert!(!r(true, false, 4, false));
        assert!(r(false, false, 1, false));
        assert!(d(None, true, r(true, false, 1, false), false));
        assert!(!d(Some("0"), true, r(true, false, 1, false), false));
        assert!(!d(Some("1"), true, r(true, false, 1, true), false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_qwen35_default_route_rows() {
        use super::{
            dflash2_qwen35_default_route as h, dflash2_radix_decide as d, dflash2_radix_route as r,
        };
        assert!(h(true, 1));
        assert!(!h(true, 0));
        assert!(h(true, 2));
        assert!(h(true, 4));
        assert!(!h(false, 4));
        assert!(!h(false, 1));
        // qwen35 mc 1: on by default (the fit check decides at init)
        assert!(d(None, false, r(false, false, 1, false), h(true, 1)));
        // qwen35 mc 1 iGPU: on by default (the fit check decides at init)
        assert!(d(None, false, r(false, false, 1, true), h(true, 1)));
        // qwen35 mc 4 iGPU: on
        assert!(d(None, false, r(false, false, 4, true), h(true, 4)));
        // other arch (incl. qwen35moe) mc 4: off
        assert!(!d(None, false, r(false, false, 4, false), h(false, 4)));
        // Qwen4Moe mc 1 solo discrete unchanged
        assert!(d(None, true, r(true, false, 1, false), h(false, 1)));
    }

    /// The Qwen3.8-27B radix fit check with the numbers of a measured refusal (26 GB iGPU, 2 slots x 8
    /// rows of per-token verify scratch), its boundary, its composition with the decision, and its line.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_radix_fit_rows() {
        use super::{
            dflash2_qwen35_default_route as h, dflash2_radix_decide as d, Dflash2RadixFit,
        };
        use crate::model::mem_budget::gdn_pool_bytes;
        const MIB: u64 = 1u64 << 20;
        let budget = 24730 * MIB + MIB / 2;
        let live = 17532 * MIB;
        let pertok: u64 = 2_557_476_864;
        // The shared per-token formula gives the same bytes (the module is sycl-only).
        #[cfg(feature = "sycl")]
        assert_eq!(
            pertok,
            48 * crate::model::gdn_pertok_pool::pertok_layer_bytes(2, 8, 786432, 30720, true, 128, 128) as u64
        );
        assert_eq!(pertok / MIB, 2439);

        // no fit: mc 2, max-ctx 8192 (776 KV blocks, 16 GDN snapshot slots)
        let nofit = Dflash2RadixFit {
            live,
            kv_pool: 776 * 4 * MIB,
            gdn_pool: gdn_pool_bytes(48, 16, 817152),
            pertok,
            headroom: 2048 * MIB,
            budget,
        };
        assert!(!nofit.fits());
        assert!(!Dflash2RadixFit { headroom: 0, ..nofit }.fits(), "the pools alone overflow");
        // fit: mc 2, max-ctx 6144, cushion 1, 8 slots
        let fit = Dflash2RadixFit {
            live,
            kv_pool: 200 * 4 * MIB,
            gdn_pool: gdn_pool_bytes(48, 8, 817152),
            pertok,
            headroom: 2048 * MIB,
            budget,
        };
        assert!(fit.fits());

        // boundary
        let edge = Dflash2RadixFit { live: 0, kv_pool: 1, gdn_pool: 2, pertok: 3, headroom: 4, budget: 10 };
        assert_eq!(edge.need(), 10);
        assert!(edge.fits());
        assert!(!Dflash2RadixFit { budget: 9, ..edge }.fits());
        let max = Dflash2RadixFit { live: u64::MAX, ..fit };
        assert_eq!(max.need(), u64::MAX);
        assert!(!max.fits());

        // composition with the decision: explicit values are unaffected by the fit
        assert!(!d(None, false, true, h(true, 2) && nofit.fits()));
        assert!(d(None, false, true, h(true, 2) && fit.fits()));
        assert!(d(Some("1"), false, true, h(true, 2) && nofit.fits()));
        assert!(!d(Some("0"), false, true, h(true, 2) && fit.fits()));
        assert!(d(None, false, true, h(true, 1) && fit.fits()));

        // mc 1: one slot of per-token scratch, max-ctx 8192 (264 KV blocks, 16 GDN snapshot slots)
        let pertok_mc1: u64 = 1_278_738_432;
        #[cfg(feature = "sycl")]
        assert_eq!(
            pertok_mc1,
            48 * crate::model::gdn_pertok_pool::pertok_layer_bytes(1, 8, 786432, 30720, true, 128, 128) as u64
        );
        let fit_mc1 = Dflash2RadixFit {
            live: 17532 * MIB,
            kv_pool: 264 * 4 * MIB,
            gdn_pool: gdn_pool_bytes(48, 16, 817152),
            pertok: pertok_mc1,
            headroom: 2048 * MIB,
            budget,
        };
        assert_eq!(fit_mc1.need(), 25_427_443_712);
        assert!(fit_mc1.fits());
        assert!(d(None, false, true, h(true, 1) && fit_mc1.fits()));
        assert!(!d(Some("0"), false, true, h(true, 1) && fit_mc1.fits()));

        // line
        let line = fit.line(8, 2, 8);
        assert!(line.starts_with("[dflash2] radix fit=1 need_mb="), "{line}");
        assert!(line.contains(" gdn_slots=8 pertok_mb=2439 pertok_slots=2 pertok_m=8 headroom_mb=2048"), "{line}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_df2_kv_needed_table() {
        use super::q4m_df2_kv_needed as n;
        assert!(n(true, false));
        assert!(!n(true, true));
        assert!(!n(false, false));
        assert!(!n(false, true));
    }

    use super::{dspark_pool_bypass, dspark_radix_default_on,
        dspark_radix_cap_bytes, dspark_radix_pool_dims, dspark_radix_resolve, CapSrc,
        dspine_cascade_allowed, dspine_engine_active, dspine_pertok_bytes, dspine_pool_gate_line,
        dspine_slot_bytes, dspine_slot_count, kv_pool_line, kv_pool_lower_blocks, kv_pool_startup_line,
        llama_clamp_concurrency, llama_kv_block_bytes, llama_kv_format_gate,
        arch_tag_refuses_radix, mg_caps_line, s1_clamp_concurrency, s1_kv_format_gate,
        mtp_head_pool_dims, resolve_draft_reuse_window, DSpineEngineFlag, DraftWindowKind,
    };

    /// R6: the sub-pool dims follow the loaded head; Qwen3.6 and head-less engines keep today's values.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mtp_head_pool_dims_rows() {
        assert_eq!(mtp_head_pool_dims(true, false, 1024, 512), Some((1, 1024, false)));
        assert_eq!(mtp_head_pool_dims(false, true, 512, 512), Some((1, 512, true)));
        assert_eq!(mtp_head_pool_dims(false, true, 1024, 512), None);
        assert_eq!(mtp_head_pool_dims(false, false, 512, 512), None);
    }


    /// C-NOCASCADE: pure predicate rows and the counted engine flag (serial; process-wide count).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspine_cascade_allowed_rows() {
        assert!(!dspine_cascade_allowed(true));
        assert!(dspine_cascade_allowed(false));
        assert!(!dspine_engine_active());
        let g = DSpineEngineFlag::new();
        assert!(dspine_engine_active());
        drop(g);
        assert!(!dspine_engine_active());
        let g1 = DSpineEngineFlag::new();
        let g2 = DSpineEngineFlag::new();
        drop(g1);
        assert!(dspine_engine_active());
        drop(g2);
        assert!(!dspine_engine_active());
    }


    /// C-KVLINE: 136 x 1835008 -> kv_mb=238 (8192 ctx), 4104 -> 7182 (262144 ctx).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_pool_line_format() {
        assert_eq!(
            kv_pool_line(136, 1_835_008),
            "[kv_pool] pool_blocks=136 block_bytes=1835008 kv_mb=238"
        );
        assert_eq!(
            kv_pool_line(4104, 1_835_008),
            "[kv_pool] pool_blocks=4104 block_bytes=1835008 kv_mb=7182"
        );
    }

    /// WP-DR1 U1: draft pool dims table (switch off / MTP -> None; dims from the draft).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_radix_pool_dims_table() {
        assert_eq!(dspark_radix_pool_dims(5, 2, 128, false, false), None);
        assert_eq!(dspark_radix_pool_dims(5, 2, 128, true, true), None);
        assert_eq!(dspark_radix_pool_dims(5, 2, 128, false, true), Some((5, 256)));
        assert_eq!(dspark_radix_pool_dims(5, 8, 128, false, true), Some((5, 1024)));
    }

    /// WP-DR1 U1 (RT-27): usable-ceiling table with the term that set the min.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_radix_cap_table() {
        const G: u64 = 1 << 30;
        assert_eq!(dspark_radix_cap_bytes(10 * G, None, 0, None), (10 * G, CapSrc::Global));
        // host_avail 20G - reserve 15G = 5G < kv_budget 10G
        assert_eq!(
            dspark_radix_cap_bytes(10 * G, Some(20 * G), 15 * G, None),
            (5 * G, CapSrc::HostAvail)
        );
        // host term above kv_budget keeps global
        assert_eq!(
            dspark_radix_cap_bytes(10 * G, Some(40 * G), 15 * G, None),
            (10 * G, CapSrc::Global)
        );
        assert_eq!(
            dspark_radix_cap_bytes(10 * G, Some(20 * G), 15 * G, Some(512 << 20)),
            (512 << 20, CapSrc::Env)
        );
        // reserve above host_avail saturates to 0
        assert_eq!(
            dspark_radix_cap_bytes(10 * G, Some(G), 2 * G, None),
            (0, CapSrc::HostAvail)
        );
        assert_eq!(CapSrc::Env.as_str(), "env");
        assert_eq!(CapSrc::HostAvail.as_str(), "host_avail");
        assert_eq!(CapSrc::Global.as_str(), "global");
    }

    /// DSpark radix tri-state: `1` on, `0` off, anything else follows the per-model default.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_radix_resolve_table() {
        assert!(dspark_radix_resolve(None, true));
        assert!(!dspark_radix_resolve(None, false));
        assert!(!dspark_radix_resolve(Some("0"), true));
        assert!(dspark_radix_resolve(Some("1"), false));
        assert!(dspark_radix_resolve(Some("x"), true));
    }

    /// FIX2 item 7: the per-arch radix default (MiniCpm5 and Inkling2Loop on, others off).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_radix_default_on_table() {
        use crate::model::config::ModelArch;
        assert!(dspark_radix_default_on(ModelArch::MiniCpm5));
        assert!(dspark_radix_default_on(ModelArch::Inkling2Loop));
        assert!(!dspark_radix_default_on(ModelArch::Qwen35Moe));
        assert!(!dspark_radix_default_on(ModelArch::Gemma4));
    }

    /// DSpark pool bypass: an Inkling2Loop target never skips the engine backing.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_pool_bypass_table() {
        assert!(dspark_pool_bypass(true, false, false));
        assert!(!dspark_pool_bypass(true, true, false));
        assert!(!dspark_pool_bypass(true, false, true));
        assert!(!dspark_pool_bypass(false, false, false));
        assert!(!dspark_pool_bypass(false, false, true));
    }

    /// RT-1/DA-8: the pool lower bound the startup path calls.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-kv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_pool_lower_blocks_qwen4moe() {
        assert_eq!(kv_pool_lower_blocks(1, 512, 2), 1032);
        assert_eq!(kv_pool_lower_blocks(4, 128, 3), 1544);
        assert_eq!(kv_pool_lower_blocks(0, 1, 1), 64);
        // WP-S1q16: R0 / R1 FA pool blocks and bytes at 32K (1,638,400 B per block).
        assert_eq!(kv_pool_lower_blocks(1, 512, 1), 520);
        assert_eq!(kv_pool_lower_blocks(1, 144, 1), 152);
        assert_eq!(kv_pool_lower_blocks(1, 512, 2) as u64 * 1_638_400, 1_690_828_800);
        assert_eq!(kv_pool_lower_blocks(1, 512, 1) as u64 * 1_638_400, 851_968_000);
        // RT-112: the MTP sub-pool terms lib.rs hands to `q4m_mtp_sub_pool_bytes`.
        #[cfg(feature = "sycl")]
        {
            assert_eq!(crate::model::arch::qwen4moe_kv::idx_pool_elems(1, 64), 16_384);
            assert_eq!(crate::model::mtp_qwen4moe::KV_STRIDE, 512);
        }
    }

    /// S3 WP4b: DSpine publishes its window 8192 and always reads it; DFlash2 (window 2048) reads
    /// it only on a DFlash2-radix server and keeps the reuse cap `pos <= session_pos - (w - 1)`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn draft_reuse_window_rows() {
        let cap = |w: usize, session_pos: usize| session_pos.saturating_sub(w - 1);
        assert_eq!(resolve_draft_reuse_window(Some((DraftWindowKind::DSpine, 8192)), false), Some(8192));
        assert_eq!(resolve_draft_reuse_window(Some((DraftWindowKind::DSpine, 8192)), true), Some(8192));
        assert_eq!(resolve_draft_reuse_window(Some((DraftWindowKind::DFlash2, 2048)), true), Some(2048));
        assert_eq!(resolve_draft_reuse_window(Some((DraftWindowKind::DFlash2, 2048)), false), None);
        assert_eq!(resolve_draft_reuse_window(None, true), None);
        assert_eq!(cap(8192, 10000), 10000 - 8191);
        assert_eq!(cap(2048, 16384), 16384 - 2047);
        assert_eq!(cap(8192, 100), 0);
    }

    /// C-KV: MiniCPM5-2B (42 full-attention layers, 2 KV heads, head_dim 128) is
    /// 2,752,512 B per 64-token bf16 block; 2056 blocks are 5,659,164,672 B.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_kv_block_bytes_hd128() {
        let b = llama_kv_block_bytes(42, 2, 128, 64, 2);
        assert_eq!(b, 2_752_512);
        assert_eq!(b * 2056, 5_659_164_672);
        // Positive control: the HD 256 row of the same layout is double.
        assert_eq!(llama_kv_block_bytes(42, 2, 256, 64, 2), 2 * b);
    }

    /// C-CONC (RT-5): llama clamps a requested concurrency of 4 to 1 and prints the
    /// clamp line; other arches and an already-1 request are untouched.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_clamps_concurrency_to_one() {
        let (n, line) = llama_clamp_concurrency(true, 4);
        assert_eq!(n, 1);
        let line = line.expect("clamp line printed");
        assert_eq!(line, "max_concurrent clamped to 1 (arch llama, stage S1)");
        println!("{line}");
        assert_eq!(llama_clamp_concurrency(true, 1), (1, None));
        assert_eq!(llama_clamp_concurrency(false, 4), (4, None));
    }

    /// PR #181 review: llama rejects every non-bf16 KV format at init (TQ and OSCAR
    /// omit the bf16 backing its prefill/decode read); other arches pass through.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_rejects_non_bf16_kv_format() {
        use laiath_cache::KvFormat;
        assert_eq!(llama_kv_format_gate(true, KvFormat::Bf16), Ok(()));
        for fmt in [KvFormat::TurboQuantK3V4, KvFormat::TurboQuantK8V4, KvFormat::OscarInt2] {
            let e = llama_kv_format_gate(true, fmt).expect_err("non-bf16 rejected for llama");
            assert!(e.contains("arch llama") && e.contains("bf16 KV only"), "{e}");
            assert_eq!(llama_kv_format_gate(false, fmt), Ok(()));
        }
    }

    /// muse-glimmer S1 rows: 52-layer block bytes, clamp to one session, bf16-only KV, the
    /// `MG-CAPS` line and `arch_refuses_radix` (true for muse-glimmer, false for llama).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_kv_s1_rows() {
        use laiath_cache::KvFormat;
        // 52 layers x 2 (K,V) x 8 kv heads x 128 x page 64 x 2 bytes.
        assert_eq!(llama_kv_block_bytes(52, 8, 128, 64, 2), 52 * 2 * 8 * 128 * 64 * 2);
        let (n, line) = s1_clamp_concurrency(Some("muse-glimmer"), 4);
        assert_eq!(n, 1);
        assert_eq!(line.as_deref(), Some("max_concurrent clamped to 1 (arch muse-glimmer, stage S1)"));
        assert_eq!(s1_clamp_concurrency(Some("muse-glimmer"), 1), (1, None));
        assert_eq!(s1_clamp_concurrency(None, 4), (4, None));
        assert_eq!(s1_kv_format_gate(Some("muse-glimmer"), KvFormat::Bf16), Ok(()));
        for fmt in [KvFormat::TurboQuantK3V4, KvFormat::TurboQuantK8V4, KvFormat::OscarInt2] {
            let e = s1_kv_format_gate(Some("muse-glimmer"), fmt).expect_err("non-bf16 rejected");
            assert!(e.contains("arch muse-glimmer") && e.contains("bf16 KV only"), "{e}");
            assert_eq!(s1_kv_format_gate(None, fmt), Ok(()));
        }
        assert_eq!(mg_caps_line(true), "MG-CAPS arch=muse-glimmer radix=off cascade=off");
        assert_eq!(mg_caps_line(false), "MG-CAPS arch=muse-glimmer radix=on cascade=off");
        use crate::model::config::ModelArch;
        assert!(arch_tag_refuses_radix(ModelArch::MuseGlimmer));
        assert!(!arch_tag_refuses_radix(ModelArch::Llama));
        // The llama wrappers keep their text.
        assert_eq!(llama_clamp_concurrency(true, 4).1.as_deref(), Some("max_concurrent clamped to 1 (arch llama, stage S1)"));
    }

    /// RT-1: the `[kv_pool]` startup line for a 136-block bf16 llama pool.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_kv_pool_startup_line_format() {
        let line = kv_pool_startup_line("llama", 136, llama_kv_block_bytes(42, 2, 128, 64, 2));
        assert_eq!(
            line,
            "[kv_pool] arch=llama blocks=136 block_bytes=2752512 total_bytes=374341632"
        );
        assert!(line.ends_with("total_bytes=374341632"));
    }

    /// S3 C-POOL: the DSpine slot count equals `max_concurrent` (never clamped); one slot's bytes
    /// are the sum of its scratch buffers.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspine_slot_count_rows() {
        for mc in [1usize, 2, 4, 8] {
            assert_eq!(dspine_slot_count(mc), mc, "max_concurrent={mc}");
        }
        assert_eq!(dspine_slot_count(0), 1);
        assert_eq!(dspine_slot_bytes(100, 200, 300), 600);
        assert_eq!(dspine_slot_bytes(0, 0, 0), 0);
        assert_eq!(dspine_slot_bytes(u64::MAX, 1, 1), u64::MAX);
    }

    /// S3 C-INITGATE: per-token pool bytes mirror `ensure_cap`; the gate is strict and honours the
    /// pool override.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dspine_pool_gate_rows() {
        assert_eq!(dspine_pertok_bytes(6, 16, 48, 786432, 30720, false, true), 14_778_630_144);
        assert_eq!(
            dspine_pertok_bytes(6, 16, 48, 786432, 30720, true, true),
            14_778_630_144 + 6 * 16 * 48 * 786432 * 2
        );
        assert_eq!(dspine_pool_gate_line(false, 10, 0, 10, 6, 850528340, 3, 16), None);
        let exact = "DSPINE_INIT_BUDGET slots=6 slot_bytes=850528340 budget=10 fit=0 \
                     pool_bytes=6 cushion=3 pertok_bytes=5 m=16";
        assert_eq!(
            dspine_pool_gate_line(false, 6, 5, 10, 6, 850528340, 3, 16).as_deref(),
            Some(exact)
        );
        assert_eq!(dspine_pool_gate_line(true, 6, 5, 10, 6, 850528340, 3, 16), None);
        assert_eq!(dspine_pool_gate_line(false, 0, 0, 0, 6, 850528340, 3, 16), None);
    }
}

#[cfg(test)]
mod dflash2_cobatch_width_rule {
    //! Pure rule table for the DFlash2 co-batch width. No GPU / no sycl.
    use super::{dflash2_cobatch_width, DFLASH2_COBATCH_WIDTH_HARD_CAP, DFLASH2_COBATCH_WIDTH_SMART_DEFAULT_CAP};

    /// Guard (dflash2-batch): default = min(max_concurrent, 4) and at least 1; an explicit width
    /// wins over the default; the hard cap (8) sits above the default cap so an explicit 5..=8 is
    /// accepted by the rule and only `> 8` is refused by the caller.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dflash2-batch,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_cobatch_width_rule_table() {
        // (explicit, max_concurrent, want)
        let rows: [(Option<usize>, usize, usize); 11] = [
            (None, 0, 1),
            (None, 1, 1),
            (None, 2, 2),
            (None, 3, 3),
            (None, 4, 4),
            (None, 5, 4),
            (None, 16, 4),
            (Some(2), 8, 2),
            (Some(6), 2, 6),
            (Some(8), 1, 8),
            (Some(9), 1, 9),
        ];
        for (explicit, mc, want) in rows {
            assert_eq!(dflash2_cobatch_width(explicit, mc), want, "explicit={explicit:?} max_concurrent={mc}");
        }
        assert_eq!(DFLASH2_COBATCH_WIDTH_SMART_DEFAULT_CAP, 4);
        assert_eq!(DFLASH2_COBATCH_WIDTH_HARD_CAP, 8);
        const { assert!(DFLASH2_COBATCH_WIDTH_SMART_DEFAULT_CAP < DFLASH2_COBATCH_WIDTH_HARD_CAP) };
    }
}

#[cfg(test)]
mod backup_trigger_tests {
    //! Pure parse tests for the backup-trigger policy env knob. No GPU / no
    //! sycl — runs in default `cargo test`.
    use super::BackupTrigger;

    #[test]
    fn from_env_str_parses_known_values() {
        assert_eq!(BackupTrigger::from_env_str("on_hit"), Some(BackupTrigger::OnHit));
        assert_eq!(BackupTrigger::from_env_str("OnHit"), Some(BackupTrigger::OnHit));
        assert_eq!(BackupTrigger::from_env_str("hit"), Some(BackupTrigger::OnHit));
        assert_eq!(BackupTrigger::from_env_str("always"), Some(BackupTrigger::Always));
        assert_eq!(BackupTrigger::from_env_str("  ALWAYS  "), Some(BackupTrigger::Always));
    }

    #[test]
    fn from_env_str_rejects_garbage_and_default_is_on_hit() {
        assert_eq!(BackupTrigger::from_env_str("sometimes"), None);
        assert_eq!(BackupTrigger::from_env_str(""), None);
        assert_eq!(BackupTrigger::default(), BackupTrigger::OnHit);
    }

    /// Audit recommendation: the auto-Always default must NEVER override
    /// an explicit user setting. Exercises every (env, model_pref, offload)
    /// combination the engine init faces.
    #[test]
    fn resolve_backup_trigger_explicit_env_always_wins() {
        use super::resolve_backup_trigger;
        // Explicit on_hit beats Gemma 4 + offload auto-default.
        assert_eq!(
            resolve_backup_trigger(Some("on_hit"), true, true),
            BackupTrigger::OnHit,
            "explicit on_hit must beat model_prefers_always + offload"
        );
        // Explicit always passes through unconditionally.
        assert_eq!(
            resolve_backup_trigger(Some("always"), false, false),
            BackupTrigger::Always
        );
        // Unrecognized env value falls back to OnHit (warns at runtime).
        assert_eq!(
            resolve_backup_trigger(Some("zzz"), true, true),
            BackupTrigger::OnHit
        );
    }

    #[test]
    fn resolve_backup_trigger_auto_default_only_when_env_unset() {
        use super::resolve_backup_trigger;
        // Env unset, model prefers Always, offload configured → Always.
        assert_eq!(
            resolve_backup_trigger(None, true, true),
            BackupTrigger::Always
        );
        // Env unset, model prefers Always but offload NOT configured →
        // OnHit (auto-default needs both signals).
        assert_eq!(
            resolve_backup_trigger(None, true, false),
            BackupTrigger::OnHit
        );
        // Env unset, model does NOT prefer Always → OnHit regardless.
        assert_eq!(
            resolve_backup_trigger(None, false, true),
            BackupTrigger::OnHit
        );
        // Env unset, neither signal set → OnHit (status quo).
        assert_eq!(
            resolve_backup_trigger(None, false, false),
            BackupTrigger::OnHit
        );
    }
}


#[cfg(test)]
#[cfg(feature = "sycl")]
mod cov_tests {
    use super::EngineState;
    use abi_stable::nonexhaustive_enum::NonExhaustive;
    use abi_stable::std_types::{RString, RVec};
    use laiath_engine_abi::{RKv, RKvVariantVariant};

    /// `EngineState::extras_get_int` (@731, find closure @732): Int, trimmed numeric String,
    /// unparsable String, non-int variant and missing key. Return values fixed by construction.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp22b1_extras_get_int_variants() {
        let kv = |k: &str, v: RKvVariantVariant| RKv { key: RString::from(k), value: NonExhaustive::new(v) };
        let mut extras: RVec<RKv> = RVec::new();
        extras.push(kv("a.int", RKvVariantVariant::Int(7)));
        extras.push(kv("a.str", RKvVariantVariant::String(RString::from(" 42 "))));
        extras.push(kv("a.bad", RKvVariantVariant::String(RString::from("abc"))));
        extras.push(kv("a.bool", RKvVariantVariant::Bool(true)));
        assert_eq!(EngineState::extras_get_int(&extras, "a.int"), Some(7));
        assert_eq!(EngineState::extras_get_int(&extras, "a.str"), Some(42));
        assert_eq!(EngineState::extras_get_int(&extras, "a.bad"), None);
        assert_eq!(EngineState::extras_get_int(&extras, "a.bool"), None);
        assert_eq!(EngineState::extras_get_int(&extras, "a.missing"), None);
    }
}

/// WP7a U1: `engine.multicard_devices` parse and the S1 refusal set (pure function, no GPU).
#[cfg(test)]
mod multicard_config_tests {
    use super::{multicard_config, prio_bypass_configs, prio_mtp_pool_short, McCfgInputs, PrioBypassInputs};

    fn base() -> McCfgInputs<'static> {
        McCfgInputs {
            devices: Some("0,1"),
            arch_is_qwen4moe: true,
            max_concurrent: 1,
            explicit_mtp_or_spec: false,
            priority_scheduling: false,
        }
    }
    fn no_env(_: &str) -> Option<String> {
        None
    }
    fn env_of(k: &'static str, v: &'static str) -> impl Fn(&str) -> Option<String> {
        move |q| (q == k).then(|| v.to_string())
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="multicard", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multicard_config_unset_is_none_and_runs_no_check() {
        // Key unset: no refusal even for an otherwise refused config (single-card path untouched).
        let inp = McCfgInputs {
            devices: None,
            arch_is_qwen4moe: false,
            max_concurrent: 4,
            explicit_mtp_or_spec: true,
            priority_scheduling: false,
        };
        assert_eq!(multicard_config(&inp, &env_of("LAIATH_KV_FORMAT", "turboquant_k3v4")), Ok(None));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="multicard", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multicard_config_parses_two_devices() {
        // Positive control: the baseline input is accepted; every refusal below mutates exactly one field of it.
        assert_eq!(multicard_config(&base(), &no_env), Ok(Some(vec![0, 1])));
        let inp = McCfgInputs { devices: Some(" 1 , 0 "), ..base() };
        assert_eq!(multicard_config(&inp, &no_env), Ok(Some(vec![1, 0])));
        for bad in ["0", "0,0", "0,1,2", "a,b", "", "-1,0"] {
            let inp = McCfgInputs { devices: Some(bad), ..base() };
            assert!(multicard_config(&inp, &no_env).is_err(), "{bad:?} must be refused");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="multicard", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multicard_config_refuses_arch_concurrency_and_mtp() {
        let e = multicard_config(&McCfgInputs { arch_is_qwen4moe: false, ..base() }, &no_env).unwrap_err();
        assert!(e.contains("qwen4moe"), "{e}");
        for mc in [2u32, 4] {
            let e = multicard_config(&McCfgInputs { max_concurrent: mc, ..base() }, &no_env).unwrap_err();
            assert!(e.contains("--max-concurrent 1"), "{e}");
        }
        assert!(multicard_config(&McCfgInputs { explicit_mtp_or_spec: true, ..base() }, &no_env).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="multicard", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multicard_config_refuses_priority_scheduling() {
        let e = multicard_config(&McCfgInputs { priority_scheduling: true, ..base() }, &no_env).unwrap_err();
        assert_eq!(e, "priority_scheduling is not supported with engine.multicard_devices");
        // Positive control: flag off is unchanged.
        assert_eq!(multicard_config(&base(), &no_env), Ok(Some(vec![0, 1])));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="multicard", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multicard_config_refuses_env_features() {
        for (k, v) in [
            ("LAIATH_KV_FORMAT", "turboquant_k3v4"),
            ("LAIATH_MOE_SSD_ENABLE", "1"),
            ("LAIATH_STREAM_WEIGHTS", "1"),
            ("LAIATH_NVME_OFFLOAD_DIR", "/x"),
            ("LAIATH_OFFLOAD_DIR", "/x"),
        ] {
            assert!(multicard_config(&base(), &env_of(k, v)).is_err(), "{k}={v} must be refused");
        }
        // Inert values pass.
        assert!(multicard_config(&base(), &env_of("LAIATH_KV_FORMAT", "bf16")).is_ok());
        assert!(multicard_config(&base(), &env_of("LAIATH_MOE_SSD_ENABLE", "0")).is_ok());
    }

    fn none() -> PrioBypassInputs {
        PrioBypassInputs {
            dspark_loaded: false,
            inkling2_loop: false,
            inkling_draft: false,
            qwen4moe: false,
            dflash2_loaded: false,
            dflash2_force_scheduler_env: false,
            gemma4: false,
            g4_mtp_loaded: false,
            qwen_mtp_loaded: false,
            qwen_pool_present: false,
            mtp_scheduler_env: true,
            max_concurrent: 1,
            mtp_pool_size: 0,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A2-priority-sched", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_bypass_rows() {
        // Positive control: plain AR names nothing, so every non-empty row below comes from its mutated field.
        assert!(prio_bypass_configs(&none()).is_empty());
        assert_eq!(prio_mtp_pool_short(&none()), None);
        let v = |i: PrioBypassInputs| prio_bypass_configs(&i);

        assert_eq!(v(PrioBypassInputs { dspark_loaded: true, ..none() }), ["dspark"]);
        assert_eq!(
            v(PrioBypassInputs { qwen4moe: true, dflash2_loaded: true, ..none() }),
            ["qwen4moe_dflash2_n1"]
        );
        assert_eq!(
            v(PrioBypassInputs { inkling2_loop: true, inkling_draft: true, ..none() }),
            ["inkling2_spec"]
        );
        // DSpark weights on an Inkling2 target: inkling2_spec only.
        assert_eq!(
            v(PrioBypassInputs { dspark_loaded: true, inkling2_loop: true, inkling_draft: true, ..none() }),
            ["inkling2_spec"]
        );
        // Gemma 4 is a bypass only at pool size <= 1 and mc 1 (the standalone loop). At mc 2 it is
        // not, with or without a pool or the scheduler env: such requests run in the scheduler.
        let g4_mc2 = PrioBypassInputs {
            gemma4: true,
            g4_mtp_loaded: true,
            max_concurrent: 2,
            mtp_pool_size: 2,
            ..none()
        };
        assert!(prio_bypass_configs(&g4_mc2).is_empty());
        assert!(v(PrioBypassInputs { mtp_scheduler_env: false, ..g4_mc2 }).is_empty());
        let g4_mc1 = PrioBypassInputs { mtp_pool_size: 1, max_concurrent: 1, ..g4_mc2 };
        assert_eq!(prio_bypass_configs(&g4_mc1), ["gemma4_mtp_standalone"]);
        assert!(v(PrioBypassInputs { mtp_pool_size: 1, ..g4_mc2 }).is_empty());
        // Env rows.
        assert!(v(PrioBypassInputs {
            qwen4moe: true,
            dflash2_loaded: true,
            dflash2_force_scheduler_env: true,
            ..none()
        })
        .is_empty());
        // Qwen MTP mc 1 pool 1 with the scheduler pool (default env): empty, no pool_short.
        let q1 = PrioBypassInputs { qwen_mtp_loaded: true, qwen_pool_present: true, mtp_pool_size: 1, ..none() };
        assert!(prio_bypass_configs(&q1).is_empty());
        assert_eq!(prio_mtp_pool_short(&q1), None);
        assert_eq!(
            v(PrioBypassInputs { mtp_scheduler_env: false, ..q1 }),
            ["qwen_mtp_legacy"]
        );
        // Qwen MTP mc 2 pool 1 (LAIATH_MTP_MODE=single): no bypass, pool_short.
        let q2 = PrioBypassInputs {
            qwen_mtp_loaded: true,
            qwen_pool_present: true,
            mtp_pool_size: 1,
            max_concurrent: 2,
            ..none()
        };
        assert!(prio_bypass_configs(&q2).is_empty());
        assert_eq!(prio_mtp_pool_short(&q2), Some((1, 2)));
        // A Qwen4Moe target with an mtp_weights head: qwen_mtp_loaded is false at the call site -> empty.
        assert!(v(PrioBypassInputs { qwen4moe: true, qwen_mtp_loaded: false, mtp_pool_size: 1, ..none() }).is_empty());
        // qwen35 DFlash2 mc 1 and Qwen4Moe DFlash2 mc 2: no bypass.
        assert!(v(PrioBypassInputs { dflash2_loaded: true, ..none() }).is_empty());
        assert!(v(PrioBypassInputs { qwen4moe: true, dflash2_loaded: true, max_concurrent: 2, ..none() }).is_empty());
    }
}
