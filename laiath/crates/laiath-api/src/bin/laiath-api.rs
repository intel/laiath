// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! LAIATH OpenAI-compatible API server entry point.
//!
//! Boots through the DLL load path: engines.toml manifest -> selection
//! cascade -> abi_stable RootModule::load_from_file -> cdylib worker
//! via engine_open.

#[cfg(not(all(feature = "sycl", feature = "http")))]
fn main() {
    eprintln!(
        "laiath-api: real server requires --features sycl,http (see Cargo.toml)."
    );
    std::process::exit(1);
}

#[cfg(all(feature = "sycl", feature = "http"))]
fn main() -> anyhow::Result<()> {
    use std::sync::Arc;
    use clap::Parser;
    use laiath_api::engine_autodetect;
    use laiath_api::engine_dll;
    use laiath_api::engine_loader;
    use laiath_api::engine_select;
    use laiath_api::logging::{init_logging, LoggingConfig};
    use laiath_api::metrics::ServerMetrics;
    use laiath_api::{serve, ServeConfig};
    use laiath_model::draft_kind::classify_dflash_draft;

    /// `--dropkv-budget` value parser: a ratio strictly inside (0, 1).
    fn parse_dropkv_budget(s: &str) -> Result<f32, String> {
        let r: f32 = s.trim().parse().map_err(|e| format!("invalid ratio {s:?}: {e}"))?;
        if r > 0.0 && r < 1.0 {
            Ok(r)
        } else {
            Err(format!("--dropkv-budget must be in (0, 1), got {s}"))
        }
    }

    #[derive(Parser, Debug)]
    #[command(name = "laiath-api", about = "LAIATH OpenAI + Anthropic compatible API server")]
    struct Args {
        /// Path to the GGUF model file.
        #[arg(long, required_unless_present = "list_devices")]
        gguf: Option<String>,
        /// Select the GPU to run on by Level-Zero device index (see
        /// `--list-devices`). Unset (default) uses the SYCL default
        /// `gpu_selector_v`. Translates to `engine.gpu_device_index` in
        /// `REngineConfig::extras`; `LAIATH_GPU` env still wins if set.
        #[arg(long)]
        device: Option<i32>,
        /// Two-card TP+EP serving: comma-separated Level-Zero device indices, e.g. `0,1`.
        /// Translates to `engine.multicard_devices` in `REngineConfig::extras`. Requires an engine built
        /// with the `multicard` feature, `--max-concurrent 1` and a Qwen4-35B-A3B model (refused otherwise).
        #[arg(long)]
        multicard_devices: Option<String>,
        /// Print available Level-Zero GPUs (index, name, memory, iGPU/dGPU)
        /// and exit before any GGUF/engine work happens. `--gguf` is not
        /// required when this flag is passed (standalone print-and-exit).
        #[arg(long, default_value_t = false)]
        list_devices: bool,
        /// Bind host.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// PEM certificate chain (leaf first) for HTTPS. Required, with
        /// `--tls-key`, when `--host` is not a loopback address.
        #[arg(long, value_name = "PEM", requires = "tls_key")]
        tls_cert: Option<std::path::PathBuf>,
        /// PEM private key (PKCS#8, SEC1 or PKCS#1) for `--tls-cert`.
        #[arg(long, value_name = "PEM", requires = "tls_cert")]
        tls_key: Option<std::path::PathBuf>,
        /// Lowest TLS version the HTTPS listener accepts: `1.2` (default, TLS 1.3
        /// and 1.2) or `1.3` (TLS 1.3 only).
        #[arg(long, value_name = "1.2|1.3", default_value = "1.2")]
        tls_min_version: laiath_api::tls::MinTlsVersion,
        /// PEM bundle of extra CA certificates trusted by the outbound client
        /// (remote image/document fetch), added to the built-in roots.
        #[arg(long, value_name = "PEM", env = "LAIATH_TLS_CA_BUNDLE")]
        tls_ca_bundle: Option<std::path::PathBuf>,
        /// Mount `/shutdown` and `/v1/admin/*`. Off by default: these routes stop
        /// the process and change telemetry and cache state, and the server has
        /// no authentication.
        #[arg(long, default_value_t = false)]
        enable_admin: bool,
        /// Extra `Host` header name accepted besides the loopback names and the
        /// bound IP (for example a local reverse proxy). Repeatable.
        #[arg(long = "allowed-host", value_name = "HOST")]
        allowed_host: Vec<String>,
        /// Bind port.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Default max generation tokens when the request does not specify one.
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,
        /// Maximum context length pre-allocated in the pooled Session.
        #[arg(long, default_value_t = 8192)]
        max_ctx: usize,
        /// System prompt injected when the client sends no system message.
        #[arg(long, default_value = "You are a helpful assistant.")]
        default_system: String,
        /// Model alias in "ALIAS=LOCAL_ID" form. Repeatable.
        #[arg(long = "model-alias", value_parser = parse_alias)]
        model_alias: Vec<(String, String)>,
        /// Maximum number of concurrent requests in the engine scheduler.
        #[arg(long, default_value_t = 4)]
        max_concurrent: usize,
        #[command(flatten)]
        prio: PrioArg,
        /// Path to a JSON file containing virtual model profiles.
        #[arg(long)]
        profiles_file: Option<String>,
        /// Path to an MTP head GGUF for speculative decoding.
        #[arg(long)]
        mtp_gguf: Option<String>,
        /// Disable MTP entirely even if a sibling `-MTP.gguf` exists.
        #[arg(long, default_value_t = false)]
        no_mtp: bool,
        /// ADR-008 — path to a DSpark draft model: a directory, or a direct
        /// `.gguf`/`.safetensors` file (see `DFlashWeights::load`'s
        /// dispatch). Mutually exclusive with `--mtp-gguf` / embedded NextN
        /// auto-detect, and only supported for the `Qwen35Dense`,
        /// `Qwen35Moe` and `MiniCpm5` arches — both refused loudly at
        /// engine init.
        #[arg(long)]
        dspark_draft: Option<String>,
        /// Disable DSpark even if `--dspark-draft` is set (parity with
        /// `--no-mtp`; mainly for A/B scripting).
        #[arg(long, default_value_t = false)]
        no_dspark: bool,
        /// ADR-009 — path to a DFlash2 draft checkpoint: a
        /// `general.architecture = "dflash"` GGUF (NOT a DFlash1/DSpark
        /// checkpoint — those go through `--dspark-draft`). Mutually
        /// exclusive with `--dspark-draft` / `--mtp-gguf` / embedded NextN
        /// auto-detect, and only supported for the `Qwen35Dense` arch —
        /// all refused loudly at engine init. No `--dflash2-block-size`
        /// flag: the checkpoint's own GGUF metadata fixes `block_size` at
        /// 8 (the trained selector's verify width), so a runtime knob here
        /// would be a footgun with no legitimate use case (ADR-009 §6).
        #[arg(long)]
        dflash2_draft: Option<String>,
        /// Disable DFlash2 even if `--dflash2-draft` is set (parity with
        /// `--no-mtp`/`--no-dspark`; mainly for A/B scripting).
        #[arg(long, default_value_t = false)]
        no_dflash2: bool,
        /// DSpine draft checkpoint: a `general.architecture = "dflash"` GGUF
        /// with `dflash.attention.causal = true` and no
        /// `dflash.selector_rank`. S1 serves the AR path only (the draft is
        /// loaded and gated, never run). Needs `--no-mtp`.
        #[arg(long)]
        dspine_draft: Option<String>,
        /// Disable DSpine even if `--dspine-draft` is set (parity with
        /// `--no-dflash2`; wins over `--dspine-draft`).
        #[arg(long, default_value_t = false)]
        no_dspine: bool,
        /// DSpine verify width: 4, 8, 12 or 16 (unset = 16). Only read with
        /// `--dspine-draft`.
        #[arg(long)]
        dspine_width: Option<u32>,
        /// DFlash2 real-batching co-batch width: the number of DFlash2
        /// sessions the verify-cascade path will attempt to batch together
        /// (`n` in `GdnPertokPool` sizing / cascade dispatch). If neither this
        /// flag nor `LAIATH_DFLASH2_COBATCH_WIDTH` is set, `lib.rs` defaults
        /// to `min(--max-concurrent, 4)` — up from a flat 2 — so
        /// `--max-concurrent` alone gets full co-batching without also
        /// requiring this flag; the 4 ceiling is a safety cap (N=5 hits a
        /// known batched-draft-dispatch bug, N=6-8 are memory-infeasible on a
        /// 28.5GB device; see decision 014-dflash2-adopt-mtp-perf-patterns).
        /// Hard-capped at 8 for any EXPLICIT value (this flag or the env
        /// var): `scratch.rs`'s `MAX_CASCADE_N * CASCADE_VERIFY_M` = 64-row
        /// cascade-partial allocation and `verify.rs`'s `cascade_active`
        /// `n <= 8` bound both assume this ceiling — a wider value loses the
        /// cascade allocation silently and later trips an assert. Values
        /// above 8 are refused at engine init. `None` (flag not passed) means
        /// "no explicit CLI override" — the pre-existing `LAIATH_DFLASH2_COBATCH_WIDTH`
        /// env var (if set) is respected instead of being clobbered. Same
        /// explicit-CLI-Option-vs-env precedence pattern as
        /// `--dspark-confidence-threshold` below. If an explicit width ends up
        /// lower than `--max-concurrent`, `lib.rs` emits a `tracing::warn!` at
        /// engine init noting the batching gap.
        #[arg(long)]
        dflash2_cobatch_width: Option<u32>,
        /// Force DFlash2 radix-prefix reuse on (018-3b radix activation).
        /// Default without a flag: on for a Qwen4Moe target with a radix route (ragged
        /// engine at mc > 1, solo route at mc 1 on a discrete GPU) and for a Qwen3.8-27B
        /// (`qwen35`) target when the radix pools and the per-token verify scratch
        /// fit device memory (the engine prints `[dflash2] radix fit=...`; at mc 1 the N=1 bypass
        /// serves radix itself); off for other DFlash2 targets.
        /// When off, DFlash2 sessions skip the shared GDN snapshot pool / radix cache
        /// (ADR-016 Change 0). On needs headroom for the extra retained snapshots.
        /// Not honoured on Qwen4Moe without the ragged engine (resolves off).
        #[arg(long, default_value_t = false)]
        dflash2_radix: bool,
        /// Force DFlash2 radix-prefix reuse off (opt out of the Qwen4Moe / Qwen3.8-27B
        /// default; skips the shared KV/GDN pools).
        #[arg(long, default_value_t = false, conflicts_with = "dflash2_radix")]
        no_dflash2_radix: bool,
        /// Gemma 4 SWA tail snapshots: honour the request field `prompt_tail_snapshot`
        /// (turn tip) and keep `prompt_offset_hint` window snapshots as off-grid hint
        /// keys. The host-RAM stager then splits `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP`
        /// (default 16) into grid 12 (at most 3 hint keys) + 4 tips. Off by default:
        /// the grid keeps all 16 slots and no tip is captured. Sets
        /// `LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS=1`.
        #[arg(long, default_value_t = false)]
        gemma4_swa_tail_snapshots: bool,
        /// Per-arch default thinking policy for requests that carry NO thinking
        /// preference: `on` (default — parity with the model chat template +
        /// OVMS/vLLM/SGLang) or `off`. Sets `LAIATH_DEFAULT_THINKING`; an
        /// explicit env still wins. CI/perf/WL runs pass `off` to preserve the
        /// pre-thinking-default-flip no-thinking baselines.
        #[arg(long)]
        default_thinking: Option<String>,
        /// DSpark draft block size (number of drafted tokens per round,
        /// NOT counting the anchor). Default 3 (verify width 4): the FA
        /// attention kernel only has a fast dispatch path for verify
        /// width <= 4 on this model's head shape (Tier-2 micro-batching
        /// was widened to cover width 8 too, see perf follow-up to #1247,
        /// but block_size=3 still measured faster end-to-end -- 3.8-3.9
        /// tok/s vs block_size=7's 2.9-3.0 tok/s on a 1000-token-prompt
        /// benchmark -- because block_size=7's higher accept rate doesn't
        /// pay for its 8-row verify forward cost). `0` = use the draft's
        /// own declared `block_size` from its config instead (clamped to
        /// `<= 15`, verify width `<= 16`, DSpark's verify-width
        /// budget) -- pass `--dspark-block-size 0` explicitly to opt back
        /// into that.
        #[arg(long, default_value_t = 3)]
        dspark_block_size: u32,
        /// DSpark verify depth K: draft tokens verified per round (verify
        /// width K+1); the draft forward still runs at `--dspark-block-size`.
        /// `0` = auto (min(5, block_size)). K > block_size is refused.
        #[arg(long, default_value_t = 0)]
        dspark_verify_k: u32,
        /// DSpark confidence-head survival threshold for the dynamic
        /// verify-width control: once the running survival product (see
        /// `spec_decode::dspark`'s round loop) drops below this value at
        /// drafted step `k`, drafting stops including step `k` — i.e. this
        /// round's verify call only covers the leading `k` drafted tokens
        /// (never fewer than 1, floored per the GDN-snapshot safety hazard
        /// documented at that floor's call site). Only consulted when the
        /// draft's markov/confidence heads are resident.
        ///
        /// **Opt-in, no default.** The checkpoint's own published inference
        /// code (`dspark.py`/`dflash.py`'s `spec_generate`) never invokes the
        /// confidence head at all — confirmed by reading it, and by actually
        /// running it end-to-end against the real bf16 target+draft (issue
        /// #1247 follow-up): the real reference gets ~1.94 tokens/round with
        /// no confidence-based truncation, vs LAIATH's own confidence-on
        /// default (threshold 0.5) getting only ~1.70 -- confidence-driven
        /// truncation was a net throughput regression relative to both the
        /// reference and to always drafting the full block. So verify width
        /// is NEVER confidence-truncated unless this flag is explicitly
        /// passed (i.e. omitting it behaves like the reference: always
        /// verify the full drafted block).
        #[arg(long)]
        dspark_confidence_threshold: Option<f32>,
        /// Path to a vision-tower (mmproj) GGUF for image inputs. Must be
        /// passed explicitly — unlike `--mtp-gguf`, there is no sibling-file
        /// auto-detection, since local model directories can contain
        /// multiple mmproj files and auto-detection risks silently loading
        /// the wrong one. Omitting it disables vision support (text-only).
        #[arg(long)]
        mmproj: Option<String>,
        /// BlockPool cushion multiplier. Pool sizes at
        /// `max_concurrent * ceil(max_ctx / page_size) * cushion + 8`.
        /// `0` = auto: 1x at max_concurrent==1 (single-stream serving),
        /// 3x at max_concurrent>=2 (multi-session radix headroom). Auto
        /// saves ~3.7 GB on Gemma 4 single-session at max_ctx=8192.
        /// Raise for heavy N-turn probes (each turn pins a full
        /// block_refs set in its radix entry). Translates to
        /// `LAIATH_POOL_CUSHION`; explicit env still wins. The cli value
        /// is forwarded only when non-zero so the engine-base auto-
        /// default at lib.rs:461 takes effect when `--pool-cushion 0`.
        #[arg(long, default_value_t = 0)]
        pool_cushion: u32,
        /// GDN snapshot retention policy: `geometric` (default) or `recent`.
        ///
        /// `geometric` spreads retained boundary snapshots across deep/mid/tip
        /// buckets — optimal for single-turn / variable-depth prefix reuse.
        /// `recent` keeps the highest (tip-most) snapshots — optimal for
        /// multi-turn conversation (e.g. WL-11 s4t10), where each turn resumes
        /// from the previous turn's end and needs to fork from ~prompt-end to
        /// avoid a deep GDN replay that prematurely exhausts the block pool.
        /// Maps to `LAIATH_GDN_SNAPSHOT_POLICY`; the env var wins if both set.
        #[arg(long)]
        gdn_snapshot_policy: Option<String>,
        /// Log output format: `text` (default) or `json`.
        #[arg(long, default_value = "text", env = "LAIATH_LOG_FORMAT")]
        log_format: String,
        /// Log directory for daily-rotating JSON logs.
        #[arg(long, env = "LAIATH_LOG_DIR")]
        log_dir: Option<std::path::PathBuf>,
        /// HTTP wire-trace file. When set, every inbound HTTP request
        /// (method, path, content-type, and full body for non-GET) plus its
        /// response status is appended to this file. Useful when an embedding
        /// host launches laiath and discards its stdout/stderr (so `--log-dir`
        /// can't capture the wire). Unset (default) disables it.
        #[arg(long)]
        #[cfg_attr(feature = "diagnostics", arg(env = "LAIATH_HTTP_TRACE_FILE"))]
        http_trace_file: Option<std::path::PathBuf>,
        /// Path to `engines.toml` (overrides next-to-exe / user-config search).
        #[arg(long)]
        engines_manifest: Option<std::path::PathBuf>,
        /// Engine id override. Skips autodetect/manifest-default cascade
        /// (D-3 layer 1).
        #[arg(long)]
        engine: Option<String>,
        /// KV cache dtype for GPU-resident storage.
        /// `bf16` (default), `turboquant_k3v4` (3-bit MSE keys + 4-bit values),
        /// or `turboquant_k8v4` (FP8 E4M3 keys + 4-bit values, near-lossless).
        #[arg(long, default_value = "bf16")]
        kv_cache_dtype: String,
        /// DropKV KV-cache eviction (opt-in, absent = off): keep this fraction of the prompt's
        /// KV after prefill and evict 8 tokens every 8 decode steps. Ratio in (0, 1). Requires
        /// `--no-mtp`, `--kv-cache-dtype bf16`, `--max-concurrent 1`, qwen35 dense; otherwise the
        /// engine exits with `DROPKV_REJECT reason=<r>`.
        #[arg(long, value_parser = parse_dropkv_budget)]
        dropkv_budget: Option<f32>,
        /// TurboQuant adaptive gate: bypass TQ for sessions with max_context
        /// below this threshold (saves overhead on short queries).
        /// 0 = always enable TQ when dtype is a turboquant_* preset.
        #[arg(long, default_value_t = 0)]
        tq_min_context: usize,
        /// Comma-separated FA layer indices to skip TQ compression on
        /// (those layers keep bf16 KV). Useful for boundary layer protection.
        #[arg(long, default_value = "")]
        tq_skip_layers: String,
        /// CORS allow-origin policy for read-only GET endpoints
        /// (`/v1/metrics`, `/v1/stats`, `/v1/models`, `/health`, `/ready`).
        /// `off` (default) sends no CORS headers.
        /// `*` allows any origin for the read-only GET routes.
        /// Or give one origin URL like `http://127.0.0.1:8090`.
        #[arg(long, default_value = "off")]
        cors_origin: String,
        /// Enable NVMe KV/GDN offload, spilling cold cache to this directory
        /// (pool-redesign §6). Sets `LAIATH_NVME_OFFLOAD_DIR` and, when set,
        /// applies the verified offload-on defaults for the GDN snapshot pool,
        /// spill policy, and ladder retention (each still overridable by its own
        /// env). Pair with `--pool-blocks` to bound the resident KV working set.
        #[arg(long)]
        nvme_offload_dir: Option<String>,
        /// KV demote topology: 1 = GPU only, 2 = GPU->SSD when an offload dir
        /// is set (else GPU->CPU), 3 = GPU->CPU->SSD. Default 2. Sets
        /// `LAIATH_KV_TIERS` unless already set.
        #[arg(long = "kv-tiers", value_parser = clap::value_parser!(u8).range(1..=3))]
        kv_tiers: Option<u8>,
        /// Enable mid-flight cross-session radix publish: a session's
        /// in-progress KV/GDN state is published to the radix tree after
        /// every prefill chunk (not just at finalize), so a GENUINELY
        /// concurrent sibling session admitted at the same time can fork it
        /// before it finishes (SGLang `cache_unfinished_req` style). Default
        /// off — a single-session-at-a-time deployment gets no benefit from
        /// this (nothing else is ever in-flight to fork from) and pays a
        /// real cost: every chunk pins a permanent radix node with no peer
        /// to ever consume it, exhausting the GDN snapshot pool on a long
        /// chunked prefill (GDN pool thrashing root-cause, 2026-07). Only
        /// enable this for a deployment that truly admits overlapping,
        /// never-warmed concurrent sessions sharing a cold prefix. Sets
        /// `LAIATH_RADIX_MIDFLIGHT_SHARE`; explicit env still wins.
        #[arg(long, default_value_t = false)]
        radix_midflight_share: bool,
        /// Turn the prompt-reuse tokenizer table on (default off). Sets
        /// `LAIATH_TOKENIZE_REUSE=1`; an explicit non-empty env still wins
        /// (an empty value counts as unset).
        #[arg(long, default_value_t = false)]
        tokenize_reuse: bool,
        /// Make `POST /v1/completions` a raw (vLLM-style) completion endpoint: the prompt is tokenized
        /// as-is, with no chat template. Needed by engines driven through that endpoint (the upstream decision package).
        /// A request can also opt in with `"raw_prompt": true`. Sets `LAIATH_RAW_COMPLETIONS`; explicit env wins.
        #[arg(long, default_value_t = false)]
        raw_completions: bool,
        /// Path to the decision-model `decision_config.json` enabling the native decisions endpoint.
        /// Default: `decision_config.json` beside the GGUF. Sets `LAIATH_DECISION_CONFIG`; explicit env wins.
        #[arg(long)]
        decision_config: Option<String>,
        /// Directory the preflight endpoint may read GGUF / decision_config files from; repeatable.
        /// Required for `POST /v1/admin/decisions/preflight`, which answers 403 without it.
        #[arg(long = "model-root")]
        model_root: Vec<String>,
        /// Resident KV BlockPool size in blocks (page_size=64 tokens each),
        /// DECOUPLED from `max_ctx`. Under offload the pool need only hold the
        /// active working set (cold prefixes spill to NVMe and restore on
        /// demand), so `max_ctx` can be large (cover a long conversation) while
        /// the pool stays sized to fit the GPU. `0` = auto (the
        /// `max_concurrent * ceil(max_ctx/page_size) * cushion + 8` formula).
        /// Translates to `LAIATH_POOL_BLOCKS`; explicit env still wins.
        #[arg(long, default_value_t = 0)]
        pool_blocks: usize,
        /// Prefill chunk size in tokens (chunked-prefill granularity).
        /// `0` = auto: the per-arch default (qwen35moe→4096, gemma4→2048,
        /// others→512). The per-session prefill scratch scales with chunk
        /// size, so at `--max-concurrent >= 2` the concurrent sessions'
        /// scratch sums; the full 4096 chunk × 4 sessions OOMs the 26 GB
        /// device on Qwen 8K-input workloads (WL-07). Set a smaller chunk
        /// (e.g. 256) to bound the aggregate concurrent-prefill working set.
        /// Translates to `LAIATH_PREFILL_CHUNK_SIZE`; explicit env still wins.
        #[arg(long, default_value_t = 0)]
        prefill_chunk_size: usize,
        /// Concurrent requests with a shared prefix reserve a pending radix
        /// insert and defer behind the peer; requests with the same prompt
        /// offset hint share one GDN save (leader/follower lock). Translates to
        /// `LAIATH_PREFIX_WAIT`; explicit env wins.
        #[arg(long)]
        prefix_wait: bool,
        /// GDN snapshot pool size (total slots). Smaller values shrink the
        /// init-time GDN slab (each slot ~90 MB on Qwen3.6); larger values
        /// keep more boundary snapshots resident. `0` = engine default (16
        /// resident-only, 12 offload-on). The live reserve is auto-computed
        /// as `max_concurrent + 1`, so the effective cache region is
        /// `slots − (max_concurrent + 1)`; set slots such that this is ≥
        /// `max_concurrent` for multi-turn workloads.
        /// Translates to `LAIATH_GDN_SNAPSHOT_SLOTS`; explicit env still wins.
        #[arg(long, default_value_t = 0)]
        gdn_snapshot_slots: u32,
        /// Vision prefix-cache (issue #1417): number of distinct images to
        /// cache across requests, keyed by content hash. `0` disables the
        /// cache (ViT recompute every turn, no regression). Internally
        /// enforced as a byte-budgeted LRU sized from this count times the
        /// RUNTIME per-image size (model hidden_size dependent — e.g. ~12 MB
        /// total on Qwen3.6 hidden=2048, ~30 MB on Qwen3.8 hidden=5120 at the
        /// default of 8). Only takes effect when `--mmproj` is loaded.
        /// Translates to `LAIATH_VIT_CACHE_IMAGES`; explicit env still wins.
        #[arg(long, default_value_t = 8)]
        vit_cache_images: u32,
        /// Vision prefix-cache storage dtype: `f32` (default, bit-exact with
        /// the ViT-recompute miss path) or `bf16` (halves the footprint;
        /// explicit opt-in — lossy vs the first-turn compute, accept a small
        /// per-token logit delta for 2x cache density on memory-tight boxes).
        /// Translates to `LAIATH_VIT_CACHE_DTYPE`; explicit env still wins.
        #[arg(long, default_value = "f32")]
        vit_cache_dtype: String,
        /// Path to a JSONL file for per-request event logging. When set,
        /// appends structured events (request_start, prefill_done,
        /// request_done) with epoch timestamps for offline analysis.
        /// Zero overhead when unset.
        #[arg(long)]
        request_log: Option<std::path::PathBuf>,
        /// Path to a JSONL file for periodic engine debug-dump capture
        /// (`GET /v1/admin/debug/dump`'s underlying `engine_debug_dump` ABI
        /// verb, `level=summary`). When set, `serve()` spawns a background
        /// loop that appends one JSON line every `--debug-dump-interval-s`
        /// seconds, plus one line whenever a known engine error path (e.g.
        /// GDN pool alloc-exhaustion) fires. Zero overhead when unset.
        #[arg(long)]
        debug_dump_file: Option<std::path::PathBuf>,
        /// Interval, in seconds, between periodic debug-dump captures when
        /// `--debug-dump-file` is set. Ignored otherwise.
        #[arg(long, default_value_t = 300)]
        debug_dump_interval_s: u64,
        /// MTP speculative-decode draft depth `k` for the Qwen3.6
        /// continuous-batching scheduler path. `None` (default) leaves the
        /// engine default of 2 in effect. Clamped to `1..=8` by the engine.
        /// Translates to `LAIATH_MTP_DRAFT_SIZE`; explicit env still wins.
        #[arg(long)]
        mtp_draft_size: Option<usize>,
        /// Force SSD-based MoE expert offloading ON. Turns on the SSD expert
        /// pool (`LAIATH_MOE_SSD_ENABLE`), SMOE substitution
        /// (`LAIATH_SMOE_ENABLE`), and the reusable-arena pipelined prefill
        /// (`LAIATH_SMOE_PREFILL_ARENA`) together as one unit. Default off —
        /// experts stay in GPU memory and none of the three sub-features are
        /// active. Any of the three env vars can still be set explicitly by
        /// the caller to override just that piece (e.g.
        /// `LAIATH_SMOE_PREFILL_ARENA=0` opts back out of only the arena while
        /// keeping offload+substitution on). On a discrete GPU with the device
        /// expert table, SMOE substitution runs in table mode (decode/verify)
        /// and is on by default; `--no-smoe-substitution` turns it off.
        #[arg(long, default_value_t = false)]
        ssd_moe_enable: bool,
        /// Inkling-2 expert offload resident budget in GiB (`auto` or a number).
        /// Translates to `LAIATH_INKLING2_EXPERT_RESIDENT_GIB`; explicit env wins.
        /// `auto` = pages_limit - dense - kv - conv - scratch - margin.
        #[arg(long)]
        expert_resident_gib: Option<String>,
        /// Inkling-2 expert offload safety margin in MiB (default 512, PROXY).
        /// Translates to `LAIATH_INKLING2_EXPERT_POOL_MARGIN_MIB`; explicit env wins.
        #[arg(long)]
        expert_pool_margin_mib: Option<u64>,
        /// With `--ssd-moe-enable`, disable SMOE expert substitution
        /// (`LAIATH_SMOE_ENABLE=0`); misses are always loaded exactly.
        /// Explicit env still wins.
        #[arg(long, default_value_t = false)]
        no_smoe_substitution: bool,
        /// Enable the dGPU table-mode expert prefetch
        /// (`LAIATH_MOE_TABLE_PREFETCH=1`). Off by default; effective only
        /// with `--ssd-moe-enable` on a dGPU in table mode. Explicit env
        /// still wins.
        #[arg(long, default_value_t = false)]
        moe_prefetch: bool,
        /// Compute host-tier experts on the CPU from the pinned host SOA slots
        /// instead of copying them over PCIe (`LAIATH_MOE_CPU_EXPERTS=1`). Off
        /// by default; effective only on a dGPU in table mode (ignored
        /// otherwise). Explicit env still wins.
        #[arg(long, default_value_t = false)]
        moe_cpu_experts: bool,
        /// Use the f32 CPU expert numerics (`LAIATH_MOE_CPU_EXPERTS_NUMERICS=f32`)
        /// instead of int8. Does not enable the CPU expert path by itself
        /// (see `--moe-cpu-experts`). Explicit env still wins.
        #[arg(long, default_value_t = false)]
        moe_cpu_experts_f32: bool,
        /// Enable expert pool hit/miss statistics collection
        /// (`HostSoaPool::stats`). When set, the engine tracks per-layer
        /// expert-level and call-level hit/miss counters, exposed in
        /// `laiath_metrics.features`. Adds small per-miss bookkeeping cost.
        /// Default off. Translates to `LAIATH_SSD_POOL_STATS`; explicit env
        /// still wins.
        #[arg(long, default_value_t = false)]
        ssd_pool_stats: bool,
        /// Byte budget for `PinMode::DeviceOnly` (hard) cache pins
        /// (docs/architecture/adr-pin-device-only.md §4/§6) — SEPARATE from
        /// the combined pin budget every pin (soft or hard) already pays
        /// into (auto-derived internally, not user-configurable). `0`
        /// (the default) is fail-closed: every device-only
        /// `POST /v1/admin/cache/pin {"pin_mode":"device_only"}` request is
        /// refused with `over_budget` until this is set explicitly — a
        /// device-only pin walls off VRAM from the block-pool's reclaimable
        /// working set for its entire TTL, so there is no safe auto-derived
        /// default. Translates to `LAIATH_DEVICE_PIN_BUDGET_BYTES`; explicit
        /// env still wins.
        #[arg(long, default_value_t = 0)]
        device_pin_budget_bytes: usize,
    }

    let args = Args::parse();
    let model_roots = laiath_api::decisions::preflight::canonical_model_roots(&args.model_root)?;

    // `--list-devices`: print available Level-Zero GPUs and exit. Runs
    // before any engine-cdylib load / REngineConfig construction — no GGUF
    // needs to be readable for this to work.
    if args.list_devices {
        let count = laiath_kernels::gpu::GpuDevice::device_count();
        for i in 0..count {
            match laiath_kernels::gpu::GpuDevice::enumerate_device(i) {
                Some((name, mem_bytes, is_integrated)) => {
                    let mem_mb = mem_bytes / 1_048_576;
                    let kind = if is_integrated { "iGPU" } else { "dGPU" };
                    println!("{i}: {name}  {mem_mb} MB  [{kind}]");
                }
                None => println!("{i}: <enumeration failed>"),
            }
        }
        std::process::exit(0);
    }

    // `--gguf` is `required_unless_present = "list_devices"` at the clap
    // level, so reaching here (past the list-devices early-exit above)
    // guarantees `args.gguf` is `Some` — this can never panic in practice.
    let gguf: String = args.gguf.clone().expect("--gguf is required unless --list-devices");

    // Force RUST_BACKTRACE=1 unless explicitly disabled. Driver-thread
    // panics inside the engine cdylib otherwise print a single
    // `note: run with RUST_BACKTRACE=1` line that's useless in CI
    // (no way to re-run the failing case interactively). Set early so
    // the engine cdylib's panic hook picks it up at first panic.
    if std::env::var_os("RUST_BACKTRACE").is_none() {
        // SAFETY: set before any threads spawn (the cdylib loads later).
        unsafe { std::env::set_var("RUST_BACKTRACE", "1"); }
    }

    // Prefill/decode kernel fast-path defaults. These four optimizations
    // (PR #560 "TTFT optimization suite") are env-gated and default OFF in
    // the kernel/engine code, so a server launched WITHOUT the historical
    // `run_laiath_api.bat` env block silently ran the slow fallback kernels
    // (non-bf16io HD256 SDP, non-DPAS MoE GGEMV, unfused GDN α+β, an extra
    // bf16 activation round-trip) — a uniform ~20-25% prefill slowdown at
    // every context length, chunked or not. Promote them to server-startup
    // defaults so the standard `laiath-api` launch (and the perf-sweep / WL
    // CI that drives it) gets the optimized path out of the box. Each is
    // still overridable: an explicit env value set by the caller wins, and
    // `=0` disables. Set before the engine cdylib loads — the kernels read
    // these lazily (OnceLock / AtomicI8) on first dispatch.
    //   LAIATH_SDP_BF16IO      — bf16io hybrid SDP HD=256 (attention.rs)
    //   LAIATH_DPAS_GGEMV      — Q4_K/Q5_K DPAS GGEMV LGRF MoE path (moe.rs)
    //   LAIATH_GDN_AB_FUSED    — fused GDN alpha+beta projection (weights.rs)
    //   LAIATH_SKIP_ROUNDTRIP  — drop redundant bf16 activation round-trips
    // (LAIATH_MOE_SCATTER_V2 already defaults ON in code.)
    //
    // Emit a one-line resolved-state banner per flag to STDOUT so the CI
    // server log (`laiath-server-e2e-*.log`, tailed by CI) visibly
    // confirms the fast path is active without touching the CI scripts.
    println!("[perf-defaults] prefill/decode fast-path kernel switches (PR#560 suite):");
    for key in [
        "LAIATH_SDP_BF16IO",
        "LAIATH_DPAS_GGEMV",
        "LAIATH_GDN_AB_FUSED",
        "LAIATH_SKIP_ROUNDTRIP",
    ] {
        let state = match std::env::var(key) {
            // Caller pinned it explicitly — respect and report the source.
            Ok(v) => {
                let on = !matches!(v.as_str(), "" | "0" | "false" | "False");
                format!("{} (caller-set={v})", if on { "ON" } else { "OFF" })
            }
            // Unset → promote to ON (the new default).
            Err(_) => {
                // SAFETY: set before any threads spawn / cdylib loads.
                unsafe { std::env::set_var(key, "1"); }
                "ON (default)".to_string()
            }
        };
        println!("[perf-defaults]   {key:<22} = {state}");
    }

    // Pool cushion: CLI → env, explicit env still wins. Engine reads
    // `LAIATH_POOL_CUSHION` at init to size BlockPool + SharedKvBacking
    // (lib.rs:383); must be set before the cdylib loads.
    //
    // pool_cushion==0 means "auto" — leave the env unset so the engine-
    // base default kicks in (1x at max_concurrent==1, 3x otherwise).
    // Any non-zero value flows through to the engine via env.
    if std::env::var_os("LAIATH_POOL_CUSHION").is_none() && args.pool_cushion != 0 {
        unsafe {
            std::env::set_var("LAIATH_POOL_CUSHION", args.pool_cushion.to_string());
        }
    }

    // Default thinking policy: CLI `--default-thinking <on|off>` → env
    // `LAIATH_DEFAULT_THINKING`; an explicit env still wins. The api handlers
    // read the env per-request (`protocol/thinking_policy.rs`). CI/perf/WL runs
    // pass `off` to preserve the pre-thinking-default-flip no-thinking baselines.
    if std::env::var_os("LAIATH_DEFAULT_THINKING").is_none() {
        if let Some(v) = args.default_thinking.as_deref() {
            unsafe { std::env::set_var("LAIATH_DEFAULT_THINKING", v); }
        }
    }


    // Qwen MTP draft size: CLI → env. Explicit env still wins.
    if std::env::var_os("LAIATH_MTP_DRAFT_SIZE").is_none() {
        if let Some(k) = args.mtp_draft_size {
            unsafe {
                std::env::set_var("LAIATH_MTP_DRAFT_SIZE", k.to_string());
            }
        }
    }

    // SSD MoE expert offloading: CLI → env (pure mapping in
    // laiath_api::smoe_cli, unit-tested). Explicit env still wins. No flag
    // writes nothing: the engine resolves offload off.
    // Must be set BEFORE the engine cdylib loads — the pool is created
    // during engine_init and reads these flags via OnceLock on first access.
    // --ssd-moe-enable always bundles substitution + the prefill arena
    // (§2.8) even when LAIATH_MOE_SSD_ENABLE is pre-set; each var is
    // individually skipped when the caller already set it.
    for (k, v) in laiath_api::smoe_cli::smoe_env_writes(
        args.ssd_moe_enable,
        args.no_smoe_substitution,
        args.moe_prefetch,
        args.moe_cpu_experts,
        args.moe_cpu_experts_f32,
        &|k: &str| std::env::var(k).ok(),
    ) {
        unsafe { std::env::set_var(k, v); }
    }
    // Inkling-2 expert offload knobs: CLI → env (explicit env still wins).
    if let Some(v) = &args.expert_resident_gib {
        if std::env::var_os("LAIATH_INKLING2_EXPERT_RESIDENT_GIB").is_none() {
            unsafe { std::env::set_var("LAIATH_INKLING2_EXPERT_RESIDENT_GIB", v); }
        }
    }
    if let Some(v) = args.expert_pool_margin_mib {
        if std::env::var_os("LAIATH_INKLING2_EXPERT_POOL_MARGIN_MIB").is_none() {
            unsafe { std::env::set_var("LAIATH_INKLING2_EXPERT_POOL_MARGIN_MIB", v.to_string()); }
        }
    }
    if args.ssd_moe_enable {
        println!(
            "[smoe] offload={} substitution={} prefill-arena={}",
            std::env::var("LAIATH_MOE_SSD_ENABLE").unwrap_or_default(),
            std::env::var("LAIATH_SMOE_ENABLE").unwrap_or_default(),
            std::env::var("LAIATH_SMOE_PREFILL_ARENA").unwrap_or_default(),
        );
    }
    // SSD pool statistics: CLI → env. Explicit env still wins.
    if std::env::var_os("LAIATH_SSD_POOL_STATS").is_none() && args.ssd_pool_stats {
        unsafe { std::env::set_var("LAIATH_SSD_POOL_STATS", "1"); }
    }

    // Device-only (hard) pin budget: CLI → env. Forwarded only when
    // non-zero so `--device-pin-budget-bytes 0` (the default) keeps the
    // engine's own fail-closed default (every device-only pin request
    // refused with `over_budget` until an operator opts in explicitly —
    // see the flag's own doc comment for why this is never auto-derived).
    // Explicit env still wins. Engine reads `LAIATH_DEVICE_PIN_BUDGET_BYTES`
    // at first `pin_session` call (`cache_session_verbs::ensure_device_pin_budget`).
    if std::env::var_os("LAIATH_DEVICE_PIN_BUDGET_BYTES").is_none()
        && args.device_pin_budget_bytes != 0
    {
        unsafe {
            std::env::set_var(
                "LAIATH_DEVICE_PIN_BUDGET_BYTES",
                args.device_pin_budget_bytes.to_string(),
            );
        }
    }

    // GDN snapshot retention policy: CLI → env. Explicit env wins.
    // `geometric` (default) preserves the historical ladder; `recent` keeps
    // tip-most snapshots for multi-turn conversation reuse (WL-11 s4t10).
    if std::env::var_os("LAIATH_GDN_SNAPSHOT_POLICY").is_none() {
        if let Some(ref policy) = args.gdn_snapshot_policy {
            unsafe {
                std::env::set_var("LAIATH_GDN_SNAPSHOT_POLICY", policy);
            }
        }
    }

    // Mid-flight cross-session radix publish: CLI → env. Explicit env wins.
    // Default off (see the flag's doc comment for why).
    if std::env::var_os("LAIATH_RADIX_MIDFLIGHT_SHARE").is_none() && args.radix_midflight_share {
        unsafe {
            std::env::set_var("LAIATH_RADIX_MIDFLIGHT_SHARE", "1");
        }
    }

    // Tokenize-reuse table: CLI → env, default off. Explicit non-empty env wins.
    // println! (not tracing): this block runs before init_logging.
    {
        let seen = std::env::var("LAIATH_TOKENIZE_REUSE").ok();
        let write =
            laiath_api::tokenize_reuse_cli::tokenize_reuse_env(args.tokenize_reuse, seen.as_deref());
        if let Some(v) = write {
            unsafe {
                std::env::set_var("LAIATH_TOKENIZE_REUSE", v);
            }
        }
        let effective = write.or(seen.as_deref());
        println!(
            "[tokenize-reuse] flag={} env={} -> table={}",
            if args.tokenize_reuse { "yes" } else { "no" },
            seen.as_deref().unwrap_or("unset"),
            if laiath_api::tokenize_reuse_cli::table_on(effective) { "on" } else { "off" },
        );
    }

    // Raw /v1/completions: CLI → env. Explicit env wins.
    if std::env::var_os("LAIATH_RAW_COMPLETIONS").is_none() && args.raw_completions {
        unsafe {
            std::env::set_var("LAIATH_RAW_COMPLETIONS", "1");
        }
    }

    // Decision config: CLI → env. Explicit env wins.
    if std::env::var_os("LAIATH_DECISION_CONFIG").is_none() {
        if let Some(p) = &args.decision_config {
            unsafe {
                std::env::set_var("LAIATH_DECISION_CONFIG", p);
            }
        }
    }

    // KV cache dtype: CLI → env. Explicit env still wins.
    if std::env::var_os("LAIATH_KV_FORMAT").is_none() {
        unsafe {
            std::env::set_var("LAIATH_KV_FORMAT", &args.kv_cache_dtype);
        }
    }
    // TQ adaptive gate: min context threshold.
    if std::env::var_os("LAIATH_TQ_MIN_CONTEXT").is_none() && args.tq_min_context > 0 {
        unsafe {
            std::env::set_var("LAIATH_TQ_MIN_CONTEXT", args.tq_min_context.to_string());
        }
    }
    // TQ layer-skip: comma-separated FA layer indices.
    if std::env::var_os("LAIATH_TQ_SKIP_LAYERS").is_none()
        && !args.tq_skip_layers.is_empty()
    {
        unsafe {
            std::env::set_var("LAIATH_TQ_SKIP_LAYERS", &args.tq_skip_layers);
        }
    }

    // Resident KV pool size: CLI → env (decoupled from max_ctx). Forwarded only
    // when non-zero so `--pool-blocks 0` keeps the auto cushion formula. Explicit
    // env wins. Engine reads `LAIATH_POOL_BLOCKS` at init (lib.rs).
    if std::env::var_os("LAIATH_POOL_BLOCKS").is_none() && args.pool_blocks != 0 {
        unsafe {
            std::env::set_var("LAIATH_POOL_BLOCKS", args.pool_blocks.to_string());
        }
    }

    // Prefill chunk size: CLI → env. Forwarded only when non-zero so
    // `--prefill-chunk-size 0` keeps the per-arch default (engine reads
    // `LAIATH_PREFILL_CHUNK_SIZE` at init, lib.rs; unset → arch default).
    // Explicit env wins. Bounds the per-session prefill scratch, whose sum
    // across concurrent sessions OOMs the device at the full arch chunk
    // (WL-07: Qwen 8K input × 4 concurrent at chunk=4096).
    if std::env::var_os("LAIATH_PREFILL_CHUNK_SIZE").is_none() && args.prefill_chunk_size != 0 {
        unsafe {
            std::env::set_var(
                "LAIATH_PREFILL_CHUNK_SIZE",
                args.prefill_chunk_size.to_string(),
            );
        }
    }

    // Prefix wait: CLI → env. Default off; explicit env wins.
    if std::env::var_os("LAIATH_PREFIX_WAIT").is_none() && args.prefix_wait {
        unsafe {
            std::env::set_var("LAIATH_PREFIX_WAIT", "1");
        }
    }

    // GDN snapshot slots: CLI → env. Forwarded only when non-zero so 0 keeps
    // the engine default (16 resident-only, 12 offload-on). Each slot ~90 MB;
    // lower values shrink the init-time GDN slab. Effective cache region =
    // slots − reserved_live must be ≥ max_concurrent.
    if std::env::var_os("LAIATH_GDN_SNAPSHOT_SLOTS").is_none() && args.gdn_snapshot_slots != 0 {
        unsafe {
            std::env::set_var(
                "LAIATH_GDN_SNAPSHOT_SLOTS",
                args.gdn_snapshot_slots.to_string(),
            );
        }
    }

    // Vision prefix-cache (issue #1417): CLI → env. Unlike GDN slots, `0` is
    // a meaningful value here (feature-off), not "use engine default" — so
    // forward whenever the env isn't already explicitly set, regardless of
    // the CLI value.
    if std::env::var_os("LAIATH_VIT_CACHE_IMAGES").is_none() {
        unsafe {
            std::env::set_var("LAIATH_VIT_CACHE_IMAGES", args.vit_cache_images.to_string());
        }
    }
    if std::env::var_os("LAIATH_VIT_CACHE_DTYPE").is_none() {
        unsafe {
            std::env::set_var("LAIATH_VIT_CACHE_DTYPE", &args.vit_cache_dtype);
        }
    }

    // `--kv-tiers` -> `LAIATH_KV_TIERS` (an explicit env wins).
    if let Some(n) = args.kv_tiers {
        if std::env::var_os("LAIATH_KV_TIERS").is_none() {
            unsafe { std::env::set_var("LAIATH_KV_TIERS", n.to_string()); }
        }
    }

    // NVMe offload: CLI → env + offload-on defaults. `--nvme-offload-dir`
    // sets `LAIATH_NVME_OFFLOAD_DIR` (the master switch the engine reads to
    // enable spill/restore + the offload-on pool sizing in lib.rs). When
    // offload is on, apply the verified offload-on defaults for the cache
    // params whose engine default targets the resident-only regime — each is
    // still overridable by its own explicit env (set only when unset):
    //   - KV spill after the 1st hit (vs default 2nd) so a turn's finalize KV
    //     is backed up before the next turn can evict it (multi-turn reuse).
    //   - spill (not delete) a fresh hit=0 finalize leaf on eviction.
    //   - GDN snapshot ladder cap = the pool size (the capture path clamps to
    //     `slots-2`, so this just lets the full pool depth be used instead of
    //     the resident-regime default of 4).
    //   - disable mid-decode GDN snapshots (interval=0): under offload the
    //     ladder is captured at prefill chunk boundaries + spilled, so the
    //     decode-time snapshots only burn pool slots.
    // (GDN snapshot-slots count + live-reserve offload defaults live in
    // engine-base lib.rs where the pool is constructed.)
    if let Some(dir) = args.nvme_offload_dir.as_deref() {
        if std::env::var_os("LAIATH_NVME_OFFLOAD_DIR").is_none() {
            unsafe { std::env::set_var("LAIATH_NVME_OFFLOAD_DIR", dir); }
        }
        // Tier 1 (GPU only) ignores the dir: no offload-on defaults.
        let offload_on = laiath_cache::kv_tiers::offload_dir_effective(
            std::env::var("LAIATH_NVME_OFFLOAD_DIR")
                .map(|d| !d.trim().is_empty())
                .unwrap_or(false),
            laiath_cache::kv_tiers::requested_kv_tiers_from_env(),
        );
        if offload_on {
            let set_default = |key: &str, val: &str| {
                if std::env::var_os(key).is_none() {
                    unsafe { std::env::set_var(key, val); }
                }
            };
            set_default("LAIATH_KV_SPILL_POLICY", "selective:1");
            set_default("LAIATH_SPILL_FRESH_FINALIZE", "1");
            // Boundary cap = snapshot-slots (offload default 12); the capture
            // path's `min(slots-2, cap)` then yields the full usable depth.
            let slots = std::env::var("LAIATH_GDN_SNAPSHOT_SLOTS")
                .ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(12);
            set_default("LAIATH_GDN_BOUNDARY_CAP", &slots.to_string());
        }
    }

    // PR-5 (unified-memory-tracking) wiring: construct `Arc<ServerMetrics>`
    // BEFORE `init_logging` so the K-086 (deleted, no replacement, issue #1177) `MetricsLayer` can be mounted on
    // the global subscriber. `try_init()` only fires once per process, so
    // the metrics handle MUST exist when the subscriber is built. The
    // same `Arc` is then threaded into `ServeConfig.metrics` below so
    // `serve()` reuses this handle rather than allocating a second one.
    let metrics_persist_path: Option<std::path::PathBuf> = {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok();
        home.map(|h| std::path::PathBuf::from(h).join(".laiath").join("metrics.json"))
    };
    let metrics = Arc::new(ServerMetrics::new(metrics_persist_path.clone()));

    let _log_guard = init_logging(
        LoggingConfig::from_cli(&args.log_format, args.log_dir.clone()),
        Some(metrics.clone()),
    );

    // Refuse a non-loopback bind without TLS (or an unreadable cert/key)
    // before any engine/manifest/GGUF access. serve() builds its own config.
    laiath_api::tls::prepare(
        &args.host,
        args.tls_cert.as_deref(),
        args.tls_key.as_deref(),
        args.tls_min_version,
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    if let Some(ca) = args.tls_ca_bundle.as_deref() {
        laiath_api::tls::client_config(Some(ca)).map_err(|e| anyhow::anyhow!(e))?;
    }

    // Persist loop must be spawned inside the tokio runtime (uses
    // `tokio::time::interval`). Done below, after the runtime is built.

    // Resolve the engines manifest (D-2 + D-8 zero-config).
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let manifest_path = engine_loader::resolve_manifest_path(
        args.engines_manifest.as_deref(),
        &exe_dir,
    );
    let manifest = engine_loader::load_manifest(manifest_path.as_deref(), &exe_dir)
        .map_err(|e| anyhow::anyhow!("engines manifest load failed: {e}"))?;

    // Run the D-3 selection cascade. Layer-1 = --engine flag,
    // layer-2 = GGUF metadata autodetect via probe_gguf_quant
    // (returns canonical quant string e.g. "Q4_0", "Q4_K_M"),
    // layer-3 = manifest default, layer-4 = fatal.
    let probed_quant = engine_autodetect::probe_gguf_quant(
        std::path::Path::new(&gguf),
    );
    let selection = engine_select::select(
        args.engine.as_deref(),
        probed_quant.as_deref(),
        &manifest,
    )
    .map_err(|e| anyhow::anyhow!("engine selection failed: {e}"))?;

    // Load the selected cdylib through abi_stable.
    let loaded = engine_dll::load_selected(&selection, None)
        .map_err(|e| anyhow::anyhow!("engine DLL load failed: {e}"))?;

    // The engine library's diagnostics feature is its own build property: ask it.
    let engine_on = matches!(
        loaded.root.engine_diagnostics_enabled()(),
        abi_stable::std_types::RResult::ROk(true)
    );
    for (name, sides) in laiath_diag::ignored_debug_vars_by_side(laiath_diag::ENABLED, engine_on) {
        tracing::warn!(
            "{name} is set but the diagnostics feature is off in {sides}; it is ignored there"
        );
    }
    if args.debug_dump_file.is_some() && !engine_on {
        tracing::warn!(
            "--debug-dump-file: the periodic summary is written but the GDN state trace needs a diagnostics build"
        );
    }

    // Register the plain-data log-forwarding callback so `tracing::
    // info!/warn!/error!/debug!/trace!` calls made *inside* the engine
    // cdylib reach this process's own subscriber (`init_logging` above),
    // instead of being silently dropped into the cdylib's own
    // uninitialized `tracing-core` global dispatcher (`docs/architecture/authoritative-architecture.md` §3.10
    // cross-cdylib static duplication, applied to `tracing-core` — same
    // root cause class as the VRAM/TQ/radix "dead copy" verbs already
    // documented on `EngineRoot`). MUST run before `engine_init` / any
    // engine thread could emit a tracing event. `engine_set_log_callback`
    // is an ABI v0.19+ verb — an older cdylib built before this field
    // existed returns `None` from the prefix accessor; skip gracefully
    // rather than panicking (the field's non-panicking `Option` accessor
    // exists specifically for this forward/backward-compat case).
    //
    // Replaces the v0.18 `engine_set_tracing_dispatch` verb (removed —
    // proven unsound live: the transplanted `Dispatch`'s vtable resolved
    // against the wrong `tracing-subscriber` image). See
    // `laiath_engine_abi::root::EngineRoot::engine_set_log_callback` doc
    // comment for the full rationale.
    use abi_stable::std_types::RResult;
    match loaded.root.engine_set_log_callback() {
        Some(set_log_callback) => {
            let result = set_log_callback(laiath_engine_abi::REngineLogCallback {
                callback: laiath_api::log_sink::engine_log_sink,
            });
            if let RResult::RErr(e) = result {
                eprintln!(
                    "laiath-api: engine_set_log_callback rejected by engine '{}': {} \
                     (engine-side tracing::* events will NOT be forwarded; this is \
                     non-fatal, server continues)",
                    loaded.id, e.message,
                );
            }
        }
        None => {
            eprintln!(
                "laiath-api: engine '{}' predates the engine_set_log_callback ABI verb \
                 (v0.19+) — engine-side tracing::* events will NOT be forwarded to this \
                 process's log subscriber.",
                loaded.id,
            );
        }
    }

    // Create request logger early so we can log server_start before engine_init.
    // A failure to open the log file (e.g. permission-denied on a
    // root-owned bind-mounted path under Docker) must NOT abort startup —
    // request logging is an optional diagnostic, not a hard dependency.
    let request_logger = args.request_log.as_ref().and_then(|p| {
        match laiath_api::request_log::RequestLogger::new(p) {
            Ok(logger) => Some(std::sync::Arc::new(logger)),
            Err(e) => {
                eprintln!(
                    "laiath-api: failed to open --request-log file '{}': {} \
                     (request logging is disabled for this run; server continues)",
                    p.display(), e,
                );
                None
            }
        }
    });
    if let Some(ref log) = request_logger {
        log.log(&laiath_api::request_log::ServerStartEvent::now());
    }

    // Soak-observability task A5: engine-side error paths (e.g.
    // `GdnStatePool::trace_state`, in the statically-linked
    // laiath-engine-base) append a dump-file line when this env var is set.
    // Set here (same process, before the engine DLL is opened / any thread
    // spawned) so `--debug-dump-file` reaches engine-base code without
    // needing an ABI/`REngineConfig` change — the engine cdylib shares this
    // process's environment.
    if let Some(ref p) = args.debug_dump_file {
        // SAFETY: set before the engine DLL is opened / threads spawned.
        unsafe { std::env::set_var("LAIATH_DEBUG_DUMP_FILE", p); }
    }

    // Initialize the cdylib's process-global engine state (ADR-1=A
    // v0.3, δ-3 commit 4.1). Called once per loaded cdylib, before any
    // request lands. The cdylib lazily builds its scheduler / cache /
    // GPU / model stack from this REngineConfig and shares it across
    // every subsequent `engine_open` handle.
    {
        use abi_stable::std_types::{ROption, RString, RVec};
        use laiath_engine_abi::REngineConfig;

        // `--no-mtp` must disable MTP *entirely*, including the embedded-NextN
        // fallback the engine tries when no companion path is given (#621).
        // Since the ABI signals "no companion" as RNone — indistinguishable from
        // "no sibling found" — pass an explicit env flag the engine honors.
        if args.no_mtp {
            // SAFETY: set before the engine DLL is opened / threads spawned.
            unsafe { std::env::set_var("LAIATH_NO_MTP", "1"); }
        }
        let mtp_path: ROption<RString> = if args.no_mtp {
            ROption::RNone
        } else if let Some(p) = args.mtp_gguf.as_ref() {
            ROption::RSome(RString::from(p.clone()))
        } else {
            // Auto-detect sibling `<stem>-MTP.gguf`.
            let base = std::path::Path::new(&gguf);
            let stem = base
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model");
            let sibling = base.with_file_name(format!("{stem}-MTP.gguf"));
            if sibling.exists() {
                ROption::RSome(RString::from(sibling.to_string_lossy().into_owned()))
            } else {
                ROption::RNone
            }
        };

        let mmproj_path: ROption<RString> = match args.mmproj.as_ref() {
            Some(p) => ROption::RSome(RString::from(p.clone())),
            None => ROption::RNone,
        };

        // ADR-008 — DSpark draft path. `--no-dspark` wins over
        // `--dspark-draft` (parity with `--no-mtp`'s precedence over
        // `--mtp-gguf`). No sibling-file auto-detection (unlike MTP's
        // `-MTP.gguf` convention) — DSpark must be named explicitly.
        let dspark_draft_path: ROption<RString> = if args.no_dspark {
            ROption::RNone
        } else if let Some(p) = args.dspark_draft.as_ref() {
            // C-KIND: an inkling2 target takes only the BF16 DSpark-Inkling draft; refuse loudly, never run AR silently.
            let target_arch = laiath_model::gguf::GgufFile::open(std::path::Path::new(&gguf))
                .ok()
                .and_then(|g| g.get_str("general.architecture").ok().map(|a| a.to_string()));
            if matches!(target_arch.as_deref(), Some("inkling2" | "inkling2_loop")) {
                let kind = match laiath_model::gguf::GgufFile::open(std::path::Path::new(p)) {
                    Ok(g) => classify_dflash_draft(&g),
                    Err(e) => {
                        println!("INKLING2-SPEC draft=refused kind=unreadable");
                        anyhow::bail!("--dspark-draft: failed to open {p}: {e}");
                    }
                };
                if let Err(e) = draft_flag_check(DraftFlag::DSpark, kind, p) {
                    println!("INKLING2-SPEC draft=refused kind={}", draft_kind_name(kind));
                    anyhow::bail!(e);
                }
                println!("INKLING2-SPEC draft=loaded kind={}", draft_kind_name(kind));
            }
            ROption::RSome(RString::from(p.clone()))
        } else {
            ROption::RNone
        };

        // ADR-009 — DFlash2 draft path. `--no-dflash2` wins over
        // `--dflash2-draft`, same precedence pattern as `--no-dspark` /
        // `--no-mtp` above. Validate the pointed-to GGUF is actually a
        // DFlash2 checkpoint before handing it to the engine: `general.
        // architecture == "dflash"` AND `dflash.selector_top_k` present AND
        // (`dflash.selector_rank` present OR causal=false) —
        // mirrors how the real llama.cpp fork auto-detects DFlash1 vs
        // DFlash2 from GGUF metadata (ADR-009 §6). Fail loudly rather than
        // silently loading a DFlash1/DSpark checkpoint under the wrong flag.
        let dflash2_draft_path: ROption<RString> = if args.no_dflash2 {
            ROption::RNone
        } else if let Some(p) = args.dflash2_draft.as_ref() {
            let gguf = laiath_model::gguf::GgufFile::open(std::path::Path::new(p))
                .map_err(|e| anyhow::anyhow!("--dflash2-draft: failed to open {p}: {e}"))?;
            draft_flag_check(DraftFlag::DFlash2, classify_dflash_draft(&gguf), p)
                .map_err(|e| anyhow::anyhow!(e))?;
            ROption::RSome(RString::from(p.clone()))
        } else {
            ROption::RNone
        };
        // `--dspine-draft`: same precedence as `--dflash2-draft` (`--no-dspine` wins).
        let dspine_draft_path: ROption<RString> = if args.no_dspine {
            ROption::RNone
        } else if let Some(p) = args.dspine_draft.as_ref() {
            let gguf = laiath_model::gguf::GgufFile::open(std::path::Path::new(p))
                .map_err(|e| anyhow::anyhow!("--dspine-draft: failed to open {p}: {e}"))?;
            draft_flag_check(DraftFlag::DSpine, classify_dflash_draft(&gguf), p)
                .map_err(|e| anyhow::anyhow!(e))?;
            ROption::RSome(RString::from(p.clone()))
        } else {
            ROption::RNone
        };
        // `--dflash2-cobatch-width` has no dedicated REngineConfig field,
        // same env-var threading pattern as `--dspark-block-size` below.
        // Precedence: explicit CLI flag (Some) > pre-existing env var (if
        // already set) > lib.rs's own smart default of min(max_concurrent, 4).
        // Only set_var
        // when the flag was actually passed by the user, so an
        // independently-set `LAIATH_DFLASH2_COBATCH_WIDTH` env var isn't
        // silently clobbered by an unset-but-defaulted CLI flag (previously
        // this always ran with `args.dflash2_cobatch_width`'s clap default,
        // which made the env var dead code). SAFETY: set before the engine
        // DLL is opened / threads spawned.
        if let Some(w) = args.dflash2_cobatch_width {
            unsafe {
                std::env::set_var("LAIATH_DFLASH2_COBATCH_WIDTH", w.to_string());
            }
        }
        // `--dspark-block-size` has no dedicated REngineConfig field (ADR-008
        // §5.6 only calls out `dspark_draft_path` for the typed ABI surface);
        // threaded via env var, mirroring `--no-mtp`'s `LAIATH_NO_MTP` pattern
        // just above. 0 = "unset", engine falls back to the draft's own
        // declared block_size.
        if args.dspark_block_size > 0 {
            // SAFETY: set before the engine DLL is opened / threads spawned.
            unsafe {
                std::env::set_var("LAIATH_DSPARK_BLOCK_SIZE", args.dspark_block_size.to_string());
            }
        }
        if args.dspark_verify_k > 0 {
            // SAFETY: set before the engine DLL is opened / threads spawned.
            unsafe {
                std::env::set_var("LAIATH_DSPARK_VERIFY_K", args.dspark_verify_k.to_string());
            }
        }
        // `--dspark-confidence-threshold` — same env-var threading pattern as
        // `--dspark-block-size` just above (no dedicated REngineConfig field).
        // Opt-in: only set the env var when the flag was explicitly passed,
        // so the engine sees "unset" (confidence-truncation disabled) by
        // default -- matching the reference implementation's own behavior.
        // SAFETY: set before the engine DLL is opened / threads spawned.
        if let Some(threshold) = args.dspark_confidence_threshold {
            unsafe {
                std::env::set_var(
                    "LAIATH_DSPARK_CONFIDENCE_THRESHOLD",
                    threshold.to_string(),
                );
            }
        }
        // `--dflash2-radix` — same env-var threading pattern as
        // `--dspark-block-size` above (no dedicated REngineConfig field);
        // `laiath_engine_base::dflash2_radix_active()` reads this via a
        // `OnceLock`. Default (flag absent, env unset): on for a Qwen4Moe target with a
        // radix route and for a Qwen3.8-27B (`qwen35`) target when the radix pools and the
        // per-token verify scratch fit device memory (the engine prints `[dflash2] radix fit=...`; at mc 1 the
        // N=1 bypass serves radix itself), off for other
        // DFlash2 targets. `--dflash2-radix` forces `1`
        // (still off for Qwen4Moe without the ragged engine), `--no-dflash2-radix` forces `0`.
        if args.dflash2_radix {
            // SAFETY: set before the engine DLL is opened / threads spawned.
            unsafe {
                std::env::set_var("LAIATH_DFLASH2_RADIX", "1");
            }
        }
        if args.no_dflash2_radix {
            // SAFETY: set before the engine DLL is opened / threads spawned.
            unsafe {
                std::env::set_var("LAIATH_DFLASH2_RADIX", "0");
            }
        }
        // `--gemma4-swa-tail-snapshots` — same env threading; read once at
        // stager construction (`laiath-engine-base` lib.rs). Opt-in only.
        if args.gemma4_swa_tail_snapshots {
            // SAFETY: set before the engine DLL is opened / threads spawned.
            unsafe {
                std::env::set_var("LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS", "1");
            }
        }

        // Selectable single-active-GPU support: `--device` -> `engine.
        // gpu_device_index` extras key, which WINS over the `LAIATH_GPU` env
        // var inside `EngineState::from_config` (extras > env > -1 default).
        // See lib.rs:630-638 for the resolution order.
        let mut extras: RVec<laiath_engine_abi::RKv> = RVec::new();
        if let Some(idx) = args.device {
            use abi_stable::nonexhaustive_enum::NonExhaustive;
            use laiath_engine_abi::RKvVariantVariant;
            extras.push(laiath_engine_abi::RKv {
                key: RString::from("engine.gpu_device_index"),
                value: NonExhaustive::new(RKvVariantVariant::Int(idx as i64)),
            });
        }

        if let Some(list) = args.multicard_devices.as_ref() {
            use abi_stable::nonexhaustive_enum::NonExhaustive;
            use laiath_engine_abi::RKvVariantVariant;
            extras.push(laiath_engine_abi::RKv {
                key: RString::from("engine.multicard_devices"),
                value: NonExhaustive::new(RKvVariantVariant::String(RString::from(list.clone()))),
            });
        }

        if let Some(ratio) = args.dropkv_budget {
            use abi_stable::nonexhaustive_enum::NonExhaustive;
            use laiath_engine_abi::RKvVariantVariant;
            extras.push(laiath_engine_abi::RKv {
                key: RString::from("engine.dropkv_budget"),
                value: NonExhaustive::new(RKvVariantVariant::String(RString::from(ratio.to_string()))),
            });
        }

        let dspine_width = dspine_width_arg(args.dspine_width).map_err(|e| anyhow::anyhow!(e))?;
        let pmd = {
            let (a, b, n) = read_prio_model_identity(&gguf);
            prio_model_default(a.as_deref(), b.as_deref(), n.as_deref())
        };
        let prio = resolve_priority_scheduling(
            args.prio.priority_scheduling,
            args.multicard_devices.is_some(),
            &pmd,
        )
        .map_err(|e| anyhow::anyhow!(e))?;
        let prio_state = if prio.on { "on" } else { "off" };
        if prio.source == "default" {
            eprintln!(
                "[laiath/prio] priority_scheduling={} source={} reason={} arch={} model={}",
                prio_state, prio.source, prio.reason, pmd.arch, pmd.model
            );
        } else {
            eprintln!(
                "[laiath/prio] priority_scheduling={} source={} reason={}",
                prio_state, prio.source, prio.reason
            );
        }
        let cfg = REngineConfig {
            gguf_path: RString::from(gguf.clone()),
            gguf_mtp_path: mtp_path,
            gguf_mmproj_path: mmproj_path,
            dspark_draft_path,
            dflash2_draft_path,
            dspine_draft_path,
            dspine_width,
            max_ctx: args.max_ctx as u32,
            max_concurrent: args.max_concurrent as u32,
            priority_scheduling: prio.on,
            extras,
        };

        let init_fn = loaded.root.engine_init();
        match init_fn(cfg).into_result() {
            Ok(()) => {
                tracing::info!(
                    target: "laiath::engine_init",
                    engine_id = %loaded.id,
                    gguf = %gguf,
                    "engine_init ok"
                );
            }
            Err(e) => {
                anyhow::bail!(
                    "engine_init failed for engine '{}': {} (kind={:?})",
                    loaded.id,
                    e.message,
                    e.kind,
                );
            }
        }
    }

    let model_id = laiath_api::decisions::config::model_id_for_gguf(std::path::Path::new(&gguf));

    let model_aliases = if args.model_alias.is_empty() {
        laiath_api::state::AppState::default_aliases(&model_id)
    } else {
        args.model_alias.into_iter().collect()
    };

    let gguf_path = gguf.clone();
    let config = ServeConfig {
        gguf_path,
        host: args.host,
        port: args.port,
        default_max_tokens: args.max_tokens,
        max_ctx: args.max_ctx,
        default_system: args.default_system,
        model_aliases,
        max_concurrent: args.max_concurrent,
        profiles_file: args.profiles_file.map(std::path::PathBuf::from),
        metrics_persist_path: metrics_persist_path.clone(),
        metrics: Some(metrics.clone()),
        mtp_gguf_path: if args.no_mtp {
            None
        } else if let Some(p) = args.mtp_gguf.as_ref() {
            Some(std::path::PathBuf::from(p))
        } else {
            None
        },
        mmproj_path: args.mmproj.as_ref().map(std::path::PathBuf::from),
        engine_root: Some(loaded.root.clone()),
        engine_id: Some(loaded.id.clone()),
        model_id: Some(model_id),
        model_roots,
        cors_origin: args.cors_origin,
        enable_admin: args.enable_admin,
        allowed_hosts: args.allowed_host,
        tls_cert: args.tls_cert,
        tls_key: args.tls_key,
        tls_min_version: args.tls_min_version,
        tls_ca_bundle: args.tls_ca_bundle,
        http_trace_file: args.http_trace_file,
        request_log_path: None,
        request_logger: request_logger,
        debug_dump_file: args.debug_dump_file,
        debug_dump_interval_s: args.debug_dump_interval_s,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    // Spawn the metrics persist loop inside the runtime (uses
    // `tokio::time::interval`). The metrics handle was built BEFORE
    // `init_logging` so `MetricsLayer` is already mounted on the
    // global subscriber — `serve()` reuses this same Arc via
    // `ServeConfig.metrics`, so we own persistence here and the
    // server-side fallback path is bypassed.
    if metrics_persist_path.is_some() {
        let persist_metrics = metrics.clone();
        rt.spawn(ServerMetrics::persist_loop(
            persist_metrics,
            std::time::Duration::from_secs(300),
        ));
    }
    let serve_result = rt.block_on(serve(config));

    // Profiler-friendly exit (LAIATH_EXIT_ON_SHUTDOWN=1): after graceful
    // shutdown the tokio runtime Drop tries to join spawn_blocking tasks (the
    // engine load task), the never-ending `persist_loop` interval task, and the
    // engine's native threads (offload writer join in DiskBackingStore::Drop,
    // GPU/L0 teardown). Any of these can block the process from EXITING, which
    // means a profiler wrapping the server (unitrace) never sees clean process
    // termination and its trace flush never fires (the trace is lost). Under
    // this flag we flush metrics then call std::process::exit(0), which on
    // Windows calls `ExitProcess`. `ExitProcess` BYPASSES the EXE's own CRT
    // atexit chain (where LLVM coverage's `__llvm_profile_write_file` flush
    // hook is registered under `-C instrument-coverage`), but it STILL delivers
    // `DLL_PROCESS_DETACH` to any DLLs still loaded — e.g. unitrace's injected
    // DLL or `laiath_engine.dll` (loaded via abi_stable, leaked for process
    // lifetime). That detach runs the DLL's own atexit-equivalent teardown, so
    // unitrace's L0 trace dump and the engine DLL's coverage flush DO fire even
    // though the EXE's own atexit-registered hooks are skipped. This is why the
    // EXE's own coverage counters need an explicit flush below (see #993),
    // while the DLL side already flushes. It also SKIPS the hanging Rust
    // runtime/thread joins. Default off → unchanged behavior for CI/production
    // (clean Drop path).
    if std::env::var("LAIATH_EXIT_ON_SHUTDOWN").as_deref() == Ok("1") {
        let _ = metrics.persist_alltime();
        // Drop the tokio runtime WITHOUT joining its blocking tasks (the engine
        // load spawn_blocking + the never-ending persist_loop) — shutdown_
        // background returns immediately instead of hanging.
        rt.shutdown_background();
        // Give a profiler (unitrace) time to drain + serialize its device
        // timeline before we exit. unitrace writes its chrome JSON
        // asynchronously; an immediate std::process::exit raced it and produced
        // a truncated (prefill-only, no argmax_m) trace. The settle delay +
        // returning through normal CRT shutdown lets the full timeline flush.
        let settle_s: u64 = std::env::var("LAIATH_EXIT_SETTLE_S")
            .ok().and_then(|s| s.parse().ok()).unwrap_or(20);
        std::thread::sleep(std::time::Duration::from_secs(settle_s));
        // `ExitProcess` (what std::process::exit calls on Windows) skips the
        // EXE's own CRT atexit chain, so LLVM coverage's flush hook never runs
        // for this binary's counters. Flush them explicitly first. The symbol
        // only exists when built with `-C instrument-coverage` (coverage
        // profile), so both the extern decl and the call are cfg-gated.
        #[cfg(feature = "coverage")]
        {
            unsafe extern "C" {
                fn __llvm_profile_write_file() -> std::os::raw::c_int;
            }
            // SAFETY: provided by the LLVM coverage runtime linked in under
            // `-C instrument-coverage`. Return value (0 on success) is
            // intentionally ignored — a nonzero return must not abort exit.
            let rc = unsafe { __llvm_profile_write_file() };
            tracing::debug!(rc, "flushed EXE coverage counters before exit");
        }
        std::process::exit(if serve_result.is_ok() { 0 } else { 1 });
    }
    serve_result
}

/// Which draft flag a checkpoint was passed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
enum DraftFlag {
    DFlash2,
    DSpine,
    DSpark,
}

/// Stable lowercase name of a draft kind for the `INKLING2-SPEC` line.
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
fn draft_kind_name(kind: laiath_model::draft_kind::DflashDraftKind) -> &'static str {
    use laiath_model::draft_kind::DflashDraftKind as K;
    match kind {
        K::DFlash2 => "dflash2",
        K::DSpine => "dspine",
        K::DSparkInkling => "dspark_inkling",
        K::Other => "other",
    }
}

/// Check that a `general.architecture = "dflash"` GGUF matches the flag it was passed under (C-KIND/C-CLI).
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
fn draft_flag_check(
    flag: DraftFlag,
    kind: laiath_model::draft_kind::DflashDraftKind,
    path: &str,
) -> Result<(), String> {
    use laiath_model::draft_kind::DflashDraftKind as K;
    match (flag, kind) {
        (DraftFlag::DFlash2, K::DFlash2)
        | (DraftFlag::DSpine, K::DSpine)
        | (DraftFlag::DSpark, K::DSparkInkling) => Ok(()),
        (DraftFlag::DSpark, _) => Err(format!(
            "--dspark-draft: {path} is not a DSpark-Inkling BF16 draft (needs general.architecture=dflash,              tensor dspark_fuse, dflash.attention.causal=false, no markov_ctx_mix/ctx_mix)"
        )),
        (DraftFlag::DFlash2, K::DSparkInkling) => Err(format!(
            "--dflash2-draft: {path} is a DSpark-Inkling draft; use --dspark-draft"
        )),
        (DraftFlag::DFlash2, K::DSpine) => Err(format!(
            "--dflash2-draft: {path} is a DSpine draft (dflash.attention.causal=true); use --dspine-draft"
        )),
        (DraftFlag::DFlash2, K::Other) => Err(format!(
            "--dflash2-draft ({path}) does not look like a DFlash2 checkpoint \
             (needs general.architecture=dflash and dflash.selector_top_k, with either \
             dflash.selector_rank or dflash.attention.causal=false); \
             if this is a DFlash1/DSpark checkpoint, use --dspark-draft instead."
        )),
        (DraftFlag::DSpine, _) => Err(format!(
            "--dspine-draft: {path} is not a DSpine draft (needs general.architecture=dflash, \
             dflash.attention.causal=true, no dflash.selector_rank)"
        )),
    }
}

/// `--dspine-width` value for `REngineConfig.dspine_width`: unset -> 0 (engine default 16);
/// 4, 8, 12, 16 pass through; anything else is refused naming the flag.
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
fn dspine_width_arg(w: Option<u32>) -> Result<u32, String> {
    match w {
        None => Ok(0),
        Some(v @ (4 | 8 | 12 | 16)) => Ok(v),
        Some(v) => Err(format!("--dspine-width: {v} is not one of 4, 8, 12, 16")),
    }
}

/// The `--priority-scheduling` option, flattened into `Args` (a separate
/// struct so the host tests can parse it without the sycl-only `Args`).
#[cfg(feature = "http")]
#[derive(clap::Args, Debug)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
struct PrioArg {
    /// Request priority scheduling (levels 0/1/2, lower first; preemption; KV
    /// growth park). Default: on only when the served model is Qwen3.6-35B-A3B
    /// (GGUF general.architecture qwen35moe and general.basename, else
    /// general.name, Qwen3.6-35B-A3B: the only model verified with it); off for
    /// every other model and for a GGUF whose identity cannot be read.
    /// `--priority-scheduling` turns it on and `--priority-scheduling=false`
    /// turns it off for any model (off: FIFO, no preemption, no KV growth park,
    /// outcomes as before). With `--multicard-devices` it is off unless given
    /// explicitly, and an explicit on with multicard is refused.
    #[arg(
        long,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        value_name = "BOOL"
    )]
    priority_scheduling: Option<bool>,
}

/// Result of resolving `--priority-scheduling` against the multicard rule.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
struct PrioResolved {
    on: bool,
    source: &'static str,
    reason: &'static str,
}

/// The one model the priority scheduling default is on for (owner, 2026-12-24).
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
const PRIO_DEFAULT_ON_ARCH: &str = "qwen35moe";
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
const PRIO_DEFAULT_ON_MODEL: &str = "Qwen3.6-35B-A3B";

/// Model-dependent default of `--priority-scheduling`.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
struct PrioModelDefault {
    on: bool,
    reason: &'static str,
    arch: String,
    model: String,
}

/// Lowercase, with every space and `-` removed (dots and underscores kept).
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
fn norm_model_name(s: &str) -> String {
    s.chars().filter(|c| *c != ' ' && *c != '-').flat_map(|c| c.to_lowercase()).collect()
}

/// Decide the default from the main GGUF header strings. An empty string counts
/// as absent; the model name is compared by equality after normalization.
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
fn prio_model_default(arch: Option<&str>, basename: Option<&str>, name: Option<&str>) -> PrioModelDefault {
    fn non_empty(s: Option<&str>) -> Option<&str> {
        s.filter(|v| !v.is_empty())
    }
    let arch = non_empty(arch);
    let picked = non_empty(basename).or_else(|| non_empty(name));
    let (on, reason) = match (arch, picked) {
        (None, _) => (false, "model_unidentified"),
        (Some(a), _) if a != PRIO_DEFAULT_ON_ARCH => (false, "model_not_verified"),
        (Some(_), None) => (false, "model_unidentified"),
        (Some(_), Some(p)) if norm_model_name(p) == norm_model_name(PRIO_DEFAULT_ON_MODEL) => {
            (true, "model_verified")
        }
        _ => (false, "model_not_verified"),
    };
    PrioModelDefault {
        on,
        reason,
        arch: arch.unwrap_or("-").to_string(),
        model: picked
            .map(|p| p.chars().map(|c| if c.is_whitespace() { '_' } else { c }).collect())
            .unwrap_or_else(|| "-".to_string()),
    }
}

/// Read general.architecture, general.basename, general.name of the main GGUF;
/// an open error gives all None (fail closed).
#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
fn read_prio_model_identity(path: &str) -> (Option<String>, Option<String>, Option<String>) {
    match laiath_model::gguf::GgufFile::open(std::path::Path::new(path)) {
        Ok(g) => {
            let get = |k: &str| g.get_str(k).ok().map(|s| s.to_string()).filter(|s| !s.is_empty());
            (get("general.architecture"), get("general.basename"), get("general.name"))
        }
        Err(_) => (None, None, None),
    }
}

#[cfg_attr(not(all(feature = "sycl", feature = "http")), allow(dead_code))]
fn resolve_priority_scheduling(
    flag: Option<bool>,
    multicard: bool,
    model: &PrioModelDefault,
) -> Result<PrioResolved, String> {
    match (flag, multicard) {
        (None, false) => Ok(PrioResolved { on: model.on, source: "default", reason: model.reason }),
        (Some(true), false) => Ok(PrioResolved { on: true, source: "flag", reason: "none" }),
        (Some(false), _) => Ok(PrioResolved { on: false, source: "flag", reason: "none" }),
        (None, true) => Ok(PrioResolved { on: false, source: "auto", reason: "multicard_devices" }),
        (Some(true), true) => Err("--priority-scheduling is not supported with --multicard-devices (no multicard scheduler runs it); drop it or pass --priority-scheduling=false".to_string()),
    }
}

#[cfg(all(test, feature = "http"))]
mod prio_cli_tests {
    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

    use super::*;
    use clap::{CommandFactory, Parser};

    #[derive(Parser, Debug)]
    #[command(name = "laiath-api")]
    struct T {
        #[command(flatten)]
        prio: PrioArg,
        #[arg(long)]
        max_concurrent: Option<usize>,
    }

    fn parse(extra: &[&str]) -> Result<T, clap::Error> {
        let mut v = vec!["laiath-api"];
        v.extend_from_slice(extra);
        T::try_parse_from(v)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A2-priority-sched", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_cli_resolve_rows() {
        let q36 = prio_model_default(Some("qwen35moe"), Some("Qwen3.6-35B-A3B"), Some("Qwen3.6-35B-A3B"));
        let other = prio_model_default(Some("qwen35moe"), None, Some("35a3_hf_v47"));
        let unid = prio_model_default(None, None, None);
        let rows: [(Option<bool>, bool, &PrioModelDefault, Result<(bool, &str, &str), &str>); 8] = [
            (None, false, &q36, Ok((true, "default", "model_verified"))),
            (None, false, &other, Ok((false, "default", "model_not_verified"))),
            (None, false, &unid, Ok((false, "default", "model_unidentified"))),
            (Some(true), false, &other, Ok((true, "flag", "none"))),
            (Some(false), false, &q36, Ok((false, "flag", "none"))),
            (None, true, &q36, Ok((false, "auto", "multicard_devices"))),
            (Some(true), true, &q36, Err("--priority-scheduling is not supported with --multicard-devices")),
            (Some(false), true, &q36, Ok((false, "flag", "none"))),
        ];
        let mut unexpected = 0;
        for (flag, mc, model, want) in &rows {
            let ok = match (resolve_priority_scheduling(*flag, *mc, model), want) {
                (Ok(r), Ok((on, src, rsn))) => r.on == *on && r.source == *src && r.reason == *rsn,
                (Err(e), Err(s)) => e.contains(s),
                _ => false,
            };
            if !ok {
                unexpected += 1;
            }
        }
        println!("PRIO_CLI_RESOLVE rows={} unexpected={unexpected}", rows.len());
        assert_eq!(unexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A2-priority-sched", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_cli_parse_rows() {
        let mut unexpected = 0;
        let mut check = |name: &str, ok: bool| {
            if !ok {
                println!("PRIO_CLI_PARSE row {name} unexpected");
                unexpected += 1;
            }
        };
        check("none", parse(&[]).map(|t| t.prio.priority_scheduling == None).unwrap_or(false));
        check("bare", parse(&["--priority-scheduling"]).map(|t| t.prio.priority_scheduling == Some(true)).unwrap_or(false));
        check("=true", parse(&["--priority-scheduling=true"]).map(|t| t.prio.priority_scheduling == Some(true)).unwrap_or(false));
        check("=false", parse(&["--priority-scheduling=false"]).map(|t| t.prio.priority_scheduling == Some(false)).unwrap_or(false));
        check(
            "bare+max",
            parse(&["--priority-scheduling", "--max-concurrent", "2"])
                .map(|t| t.prio.priority_scheduling == Some(true) && t.max_concurrent == Some(2))
                .unwrap_or(false),
        );
        // `false` as a separate token is not taken as the value (require_equals)
        check("space-false", parse(&["--priority-scheduling", "false"]).is_err());
        for bad in ["=1", "=0", "=on", "=off"] {
            let arg = format!("--priority-scheduling{bad}");
            check(&arg, parse(&[arg.as_str()]).is_err());
        }
        // RT-16: a repeated occurrence is an error
        check(
            "repeat",
            parse(&["--priority-scheduling", "--priority-scheduling=false"]).is_err(),
        );
        println!("PRIO_CLI_PARSE unexpected={unexpected}");
        assert_eq!(unexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A2-priority-sched", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_cli_help_text() {
        let mut cmd = T::command();
        let help = cmd.render_long_help().to_string();
        let model = help.contains("Qwen3.6-35B-A3B");
        let off = help.contains("--priority-scheduling=false");
        let stale = help.contains("On by default;");
        println!("PRIO_CLI_HELP model={model} off={off} stale={stale}");
        assert!(model);
        assert!(off);
        assert!(!stale);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A2-priority-sched", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_model_default_rows() {
        // (arch, basename, name, on, reason, arch field, model field)
        type Row = (Option<&'static str>, Option<&'static str>, Option<&'static str>, bool, &'static str, &'static str, &'static str);
        let rows: [Row; 14] = [
            (Some("qwen35moe"), Some("Qwen3.6-35B-A3B"), Some("Qwen3.6-35B-A3B"), true, "model_verified", "qwen35moe", "Qwen3.6-35B-A3B"),
            (Some("qwen35moe"), Some("Qwen36_35B"), Some("Qwen36_35B A3B REAP 0.25 V2_Agentic_Awm_Opd_Save_V2_Hf_Iter191 Fixed"), false, "model_not_verified", "qwen35moe", "Qwen36_35B"),
            (Some("qwen35moe"), None, Some("VQ_QAT_exp3_lut"), false, "model_not_verified", "qwen35moe", "VQ_QAT_exp3_lut"),
            (Some("qwen35moe"), None, Some("35a3_hf_v47"), false, "model_not_verified", "qwen35moe", "35a3_hf_v47"),
            (Some("gemma4"), Some("Gemma-4-26B-A4B-It"), Some("Gemma-4-26B-A4B-It"), false, "model_not_verified", "gemma4", "Gemma-4-26B-A4B-It"),
            (Some("qwen4exp"), None, Some("Qwen4-35B-A3B"), false, "model_not_verified", "qwen4exp", "Qwen4-35B-A3B"),
            (Some("qwen35moe"), None, Some("Qwen3.6 35B A3B"), true, "model_verified", "qwen35moe", "Qwen3.6_35B_A3B"),
            (Some("qwen35moe"), Some("qwen3.6-35b-a3b"), None, true, "model_verified", "qwen35moe", "qwen3.6-35b-a3b"),
            (Some("qwen35"), Some("Qwen3.6-35B-A3B"), None, false, "model_not_verified", "qwen35", "Qwen3.6-35B-A3B"),
            (None, Some("Qwen3.6-35B-A3B"), Some("Qwen3.6-35B-A3B"), false, "model_unidentified", "-", "Qwen3.6-35B-A3B"),
            (Some("qwen35moe"), None, None, false, "model_unidentified", "qwen35moe", "-"),
            (Some("qwen35moe"), Some(""), Some("Qwen3.6-35B-A3B"), true, "model_verified", "qwen35moe", "Qwen3.6-35B-A3B"),
            (Some("qwen35moe"), Some("Qwen3.6-35B-A3B-Instruct"), None, false, "model_not_verified", "qwen35moe", "Qwen3.6-35B-A3B-Instruct"),
            (Some(""), Some("Qwen3.6-35B-A3B"), None, false, "model_unidentified", "-", "Qwen3.6-35B-A3B"),
        ];
        let mut unexpected = 0;
        for (i, (a, b, n, on, reason, af, mf)) in rows.iter().enumerate() {
            let r = prio_model_default(*a, *b, *n);
            if r.on != *on || r.reason != *reason || r.arch != *af || r.model != *mf {
                println!("PRIO_MODEL_DEFAULT row {i} unexpected: {r:?}");
                unexpected += 1;
            }
        }
        println!("PRIO_MODEL_DEFAULT rows={} unexpected={unexpected}", rows.len());
        assert_eq!(unexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A2-priority-sched", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prio_model_identity_unreadable() {
        let paths = [
            concat!(env!("CARGO_MANIFEST_DIR"), "/no-such-file.gguf"),
            concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
        ];
        let mut unexpected = 0;
        for p in paths {
            let (a, b, n) = read_prio_model_identity(p);
            let d = prio_model_default(a.as_deref(), b.as_deref(), n.as_deref());
            if (a, b, n) != (None, None, None) || d.on || d.reason != "model_unidentified" {
                println!("PRIO_MODEL_IDENTITY row {p} unexpected");
                unexpected += 1;
            }
        }
        println!("PRIO_MODEL_IDENTITY rows={} unexpected={unexpected}", paths.len());
        assert_eq!(unexpected, 0);
    }
}

#[cfg(test)]
mod dspine_cli_tests {
    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

    use super::*;
    use laiath_model::draft_kind::DflashDraftKind as K;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn width_flag_table() {
        let rows: [(Option<u32>, Result<u32, &str>); 9] = [
            (None, Ok(0)),
            (Some(4), Ok(4)),
            (Some(8), Ok(8)),
            (Some(12), Ok(12)),
            (Some(16), Ok(16)),
            (Some(5), Err("--dspine-width")),
            (Some(0), Err("--dspine-width")),
            (Some(2), Err("--dspine-width")),
            (Some(32), Err("--dspine-width")),
        ];
        let unexpected = rows
            .iter()
            .filter(|(w, want)| match (dspine_width_arg(*w), want) {
                (Ok(v), Ok(x)) => v != *x,
                (Err(e), Err(s)) => !e.contains(s),
                _ => true,
            })
            .count();
        println!("DSPINE_WIDTH_FLAG rows={} unexpected={unexpected}", rows.len());
        assert_eq!(unexpected, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn draft_flag_table() {
        let rows: [(DraftFlag, K, Option<&str>); 10] = [
            (DraftFlag::DFlash2, K::DFlash2, None),
            (DraftFlag::DSpine, K::DSpine, None),
            (
                DraftFlag::DFlash2,
                K::DSpine,
                Some("is a DSpine draft (dflash.attention.causal=true); use --dspine-draft"),
            ),
            (DraftFlag::DFlash2, K::Other, Some("does not look like a DFlash2 checkpoint")),
            (DraftFlag::DSpine, K::DFlash2, Some("is not a DSpine draft")),
            (DraftFlag::DSpine, K::Other, Some("is not a DSpine draft")),
            (DraftFlag::DSpark, K::DSparkInkling, None),
            (DraftFlag::DSpark, K::Other, Some("is not a DSpark-Inkling BF16 draft")),
            (DraftFlag::DSpark, K::DFlash2, Some("is not a DSpark-Inkling BF16 draft")),
            (DraftFlag::DFlash2, K::DSparkInkling, Some("use --dspark-draft")),
        ];
        let unexpected = rows
            .iter()
            .filter(|(f, k, want)| match (draft_flag_check(*f, *k, "x.gguf"), want) {
                (Ok(()), None) => false,
                (Err(e), Some(s)) => !e.contains(s),
                _ => true,
            })
            .count();
        println!("DRAFT_FLAG rows={} unexpected={unexpected}", rows.len());
        assert_eq!(unexpected, 0);
    }
}

#[cfg(all(feature = "sycl", feature = "http"))]
fn parse_alias(s: &str) -> Result<(String, String), String> {
    let (k, v) = s
        .split_once('=')
        .ok_or_else(|| format!("expected ALIAS=LOCAL_ID, got: {s}"))?;
    Ok((k.to_string(), v.to_string()))
}
