---
name: laiath-env-flag-reference
description: "Reference lookup for which LAIATH_* / RUST_* debug env var to flip for a given
symptom (numerical divergence, perf regression, VRAM/OOM, GPU hang/TDR, KV/radix,
MTP/verify, scheduler/chunking). Load ON DEMAND when you already have a
direction and need the exact flag name/location — this is a lookup table, not
a routing decision. It does NOT tell you which suspect to investigate first;
`debug-decision-tree` (skills/debug/debug_decision_tree/SKILL.md) does that.
Load this only after (or while) you already know roughly what you're
bisecting and just need the env var's name, default, and file location."
---

# LAIATH Debug Env-Flag Reference

> Debug, trace and dump variables (`LAIATH_TRACE_KERNELS`, `LAIATH_DUMP_*`, ...) work only in builds with `--features diagnostics` (engine and api); the full list with classes is `laiath/crates/laiath-diag/env-registry.md`; a build without the feature warns at startup and `/version` reports `"diagnostics": false`. The registry classes `config` and `tuning` (pool, slot, chunk, KV-format and perf-A/B variables) work in every build.
>
> **Staleness check** (run when editing this file): every `LAIATH_*` name below must have a row in the registry and a read in the code: `git grep -ohE 'LAIATH_[A-Z0-9_]+' -- laiath embargo/laiath ':!*.md' | sort -u`. Last checked 2026-12-02: one removed name fixed (`LAIATH_USE_ONEDNN`); `LAIATH_RADIX_CACHE_MB` is a removed no-op.

Closes the gap where figuring out which `LAIATH_*` debug env var to flip costs
a grep-and-read loop every session. This is not exhaustive of every A/B perf
knob in the codebase (grep `LAIATH_DBG_`, `LAIATH_DUMP_`, `LAIATH_TRACE_` for
the long tail) — it's the ones worth knowing by name.

**This is a lookup table, not a decision procedure.** It answers "what's the
flag called and where does it live," not "which suspect should I look at
first" — that routing decision belongs to `debug-decision-tree`
(`skills/debug/debug_decision_tree/SKILL.md`). Load this skill once you
already have a direction (from that tree, from `quality-debug-flow`, or from
your own reasoning) and need the exact env var to act on it.

**Quick starts**:
- General "what's happening": `RUST_LOG=info,laiath::memtrace=debug` + `LAIATH_VERBOSE=1`.
- Numerical divergence hunt: `LAIATH_DUMP_HIDDEN=<dir>` (+ `LAIATH_GEMMA4_INJECT_*`/`LAIATH_GEMMA4_STOP_AFTER_LAYER` for Gemma4 layer-by-layer isolation, or `LAIATH_DUMP_MTP_VS_AR` for MTP-vs-AR parity — see `debug-decision-tree` Branch E).
- Perf regression: check the `[perf-defaults]` startup banner (`laiath-api.rs`), then the kernel-dispatch A/B family below.
- VRAM/OOM: `LAIATH_MEMTRACE_LOG=<file>` + the `[vram_tracker.summary]` at drop, plus the `weights.rs` budget knobs.
- Radix not hit / low hit: `debug-decision-tree` Branch N (`branches/branch-n-radix-miss-config.md`) first; the "Radix-miss config" table below holds the knobs (chunk size, GDN slots/reserved-live, KV pool).
- GPU hang/TDR: `LAIATH_SYNC_FREQ` + `LAIATH_TRACE_SYNC`/`LAIATH_USM_TRACE`, combined with the OS-level `gather_tdr_info` skill (no in-engine env var controls Windows TDR itself).

### Logging / tracing
| Var | Purpose | Where |
|---|---|---|
| `RUST_LOG` | `tracing` EnvFilter (e.g. `laiath::memtrace=debug,info`) — filters engine-cdylib events too, since the host does all filtering across the dlopen boundary | `laiath-api/src/logging.rs` |
| `RUST_BACKTRACE` | Rust panic backtraces; forced to `1` by the server if unset | `laiath-api.rs` |
| `LAIATH_VERBOSE` | Blanket on/off diagnostic prints across weight load / prefill / decode / scratch-arena | `model/{weights,scratch}.rs`, `forward/{qwen,gemma4}/*.rs` |
| `LAIATH_LAYER_TRACE` / `_TAG` | Per-layer hidden-state stat prints, tag distinguishes concurrent runs | `forward/qwen/debug.rs`, `gdn_state_pool.rs` |
| `LAIATH_GDN_TRACE` | GDN state-pool trace (residency/snapshot decisions) — verbose on decode hot path | `state.rs`, `radix.rs`, `gdn_state_pool.rs` |
| `LAIATH_CASCADE_DIAG` | Cascade/SDP attention decision diagnostics (pairs with functional `LAIATH_CASCADE_SDP`/`_DRAFT`) | `state.rs`, `forward/qwen/verify.rs` |
| `LAIATH_MTP_DEBUG` / `LAIATH_MTP_DIAG` | Heavy MTP draft/verify tracing — `_DEBUG` also suppresses the chained-draft fast path as a side effect | `model/mtp_qwen.rs`, `model/generate.rs` |
| `LAIATH_DBG_*` (`DECODE_GDN`, `OSCAR_PAGED`, `LAYER_L2`, `NANCHECK`, `DISPATCH`, `AOSPARITY`, `GDN_QKV_AOSPARITY`, `MOE_LAYER`) | Narrow point-debug toggles near specific kernel call sites | `forward/qwen/decode.rs`, `model/generate.rs`, `layers/{gdn,moe_qwen}.rs`, `model/utils.rs` |
| `LAIATH_PROFILE*` (`_LAYERS`, `_PREFILL`, `_PREFILL_LAYERS`, `_CHUNK`, `_GDN_SUBSTEPS`, `_MOE`), `LAIATH_MTP_PROFILE` | Per-stage wall-clock timing prints | `forward/qwen/{decode,prefill}.rs`, `layers/{gdn,moe_qwen}.rs`, `model/generate.rs` |
| `LAIATH_TRACE_KERNELS` / `_SYNC` / `_FILE` | Chrome-trace SYCL kernel-dispatch recorder (separate mechanism from `tracing`) | `laiath-kernels/src/trace.rs` |
| `LAIATH_USM_TRACE`, `LAIATH_TQ_TRACE`, `LAIATH_TRACE_PAGED_KV`, `LAIATH_SSD_POOL_EVICT_TRACE`, `LAIATH_GEMMA4_MOE_TRACE` | Targeted traces: USM allocs, TurboQuant dispatch, paged-KV access, SSD expert eviction, Gemma4 MoE routing | `gpu.rs`, `turboquant.rs`, `forward/qwen/prefill.rs`, `expert_ssd_store.rs`, `layers/moe_gemma4.rs` |

### Memory / VRAM
| Var | Purpose | Where |
|---|---|---|
| `LAIATH_MEMTRACE_LOG` | Crash-survivable fsync'd sink mirroring `memtrace_alloc!`/`memtrace_free!` — the only way to see engine-cdylib memtrace events (needs `--features memtrace` for the `[memtrace.summary]`/`[vram_tracker.summary]` cross-check at drop) | `memtrace.rs` |
| `LAIATH_SYSMAN` | Boots L0 Sysman GPU-frequency sampling (Windows-only, one-way init) | `engine_mem_sampler.rs` |
| `LAIATH_SAFE_USM_MB`, `LAIATH_MARGINAL_PER_CACHED_MB`, `LAIATH_DECODE_EXPERT_CACHE_MB`, `LAIATH_FIXED_OVERHEAD_MB`, `LAIATH_MAX_CACHED_LAYERS` | VRAM-budget-model tuning — primary levers to reproduce a customer's OOM ceiling | `model/weights.rs` |
| `LAIATH_POOL_CUSHION`, `LAIATH_POOL_BLOCKS` | KV BlockPool sizing (cushion multiplier / absolute block count) — note: this sizes the KV block pool, not prefill scratch space; a prefill-scratch OOM needs `--prefill-chunk-size`, not this knob | `lib.rs`, `laiath-api.rs` |
| `LAIATH_NVME_OFFLOAD_DIR`/`LAIATH_OFFLOAD_DIR`, `LAIATH_NVME_OFFLOAD_BUDGET_GB`, `LAIATH_SPILL_RATE_MBPS`, `LAIATH_OFFLOAD_DURABLE`, `LAIATH_MOE_SSD_STORE_DIR` | NVMe weight/KV/MoE-expert offload — offload is enabled iff a dir var is set | `lib.rs`, `disk_backing.rs`, `expert_ssd_store.rs` |

### KV / radix cache
| Var | Purpose | Where |
|---|---|---|
| `LAIATH_FORCE_DISABLE_RADIX` | Force-disables radix prefix cache — **primary A/B knob** for `debug-decision-tree` Branch F. Checked with `is_ok()`: **any value, including `0`, disables** — an inherited `=0` is a radix-miss cause (Branch N class A) | `state.rs` |
| `LAIATH_MTP_RADIX_HIT_DISABLE` | Forces "no radix hit" for MTP draft, isolates MTP-vs-radix interaction | `state.rs` |
| `LAIATH_KV_FORMAT` | KV dtype/layout: `bf16` (default), `oscar_int2`, TurboQuant modes — check this FIRST for numerical/perf anomalies; logged at startup | `state.rs`, `server.rs` |
| `LAIATH_OSCAR_MIN_CONTEXT`, `LAIATH_OSCAR_ROT_K`, `LAIATH_OSCAR_ROT_V` | Required when `LAIATH_KV_FORMAT=oscar_int2`; missing `ROT_K`/`ROT_V` errors out | `state.rs`, `model/generate.rs` |
| `LAIATH_TQ_MIN_CONTEXT`, `LAIATH_TQ_SKIP_LAYERS` | TurboQuant KV min-context / per-layer skip list | `state.rs`, `model/generate.rs` |
| `LAIATH_GDN_DECODE_RESIDENT_CAP`, `LAIATH_GDN_FINALIZE_RESIDENT_KEEP`, `LAIATH_GDN_BOUNDARY_CAP`, `LAIATH_GDN_SNAPSHOT_{SLOTS,INTERVAL,POLICY}`, `LAIATH_GDN_RESERVED_LIVE` | GDN state residency/snapshot cadence — central to debugging GDN state-pool leaks/corruption; combine with `LAIATH_GDN_TRACE` | `state.rs`, `session_cache.rs`, `gdn_state_pool.rs` |
| `LAIATH_GDN_VERIFY_F32STATE`, `LAIATH_GDN_CKPT_BF16` | GDN numerical-verification / checkpoint-dtype toggles — bisect GDN numerical drift | `session_cache.rs` |
| `LAIATH_DISABLE_CB` | Disables continuous batching, to isolate whether a bug is CB-specific | `lib.rs` |

### Radix-miss config (cache-hit-too-low cases — `debug-decision-tree` Branch N)

Read [`skills/debug/laiath_env_flag_reference/references/radix-miss-and-kernel-dispatch-flags.md`](references/radix-miss-and-kernel-dispatch-flags.md) for the radix-miss config variables (CLI twins, defaults, first-look tracing vars).

### MTP / verify
| Var | Purpose | Where |
|---|---|---|
| `LAIATH_MTP_DRAFT_SIZE` | Draft-token count per step; set `1` to effectively disable speculation and isolate the verify path (`debug-decision-tree` Branch A) | `state.rs` |
| `LAIATH_NO_MTP` | Force-disables MTP entirely | `lib.rs` |
| `LAIATH_MTP_CHAINED_DRAFT`, `LAIATH_MTP_SWAP`, `LAIATH_MTP_FAST_DRAFT`, `LAIATH_MTP_SKIP_DECODER`, `LAIATH_MTP_SKIP_BISECT`, `LAIATH_MTP_BATCHED_PREFILL`(`_MIN_M`), `LAIATH_MTP_PREFILL_SKIP_LM`, `LAIATH_MTP_MODE`, `LAIATH_MTP_OVERLAY` | MTP draft/verify algorithmic A/B family (mostly on by default, disable with `=0`) — flip one at a time to bisect MTP correctness regressions | `model/mtp_qwen.rs` |
| `LAIATH_DUMP_MTP`, `LAIATH_DUMP_MTP_VS_AR`, `LAIATH_DUMP_BATCHED_VERIFY` | Dump MTP intermediates / MTP-vs-AR parity / batched-verify intermediates — key tools for MTP/AR divergence bugs | `model/mtp_qwen.rs`, `state.rs`, `forward/qwen/verify.rs` |
| `LAIATH_CASCADE_SDP`, `LAIATH_CASCADE_DRAFT` | Enable/disable cascade-attention fast path in verify/decode (on by default) | `state.rs`, `forward/qwen/verify.rs` |
| `LAIATH_EOS_MASK_MIN_TOKENS` | Min tokens before EOS masking — check when debugging premature/late stopping | `state.rs`, `mtp_qwen.rs` |
| `LAIATH_GEMMA4_MTP_K`, `_USE_MAIN_EMBED`, `_PREV_HIDDEN_PRENORM`, `_DUMP` | Gemma4-specific MTP speculation-depth / embedding / prenorm / dump knobs | `state.rs`, `forward/gemma4/decode.rs`, `drafts/gemma4_mtp.rs` |

### Golden dumps / ablation (numerical-divergence hunts)
| Var | Purpose | Where |
|---|---|---|
| `LAIATH_DUMP_HIDDEN` (+ `LAIATH_DUMP_INTERMEDIATES`, `_SUBSTAGE`, `_QKV`, `_PREFILL`, `_DECODE`, `_DECODE_LOGITS`) | Main golden-dump mechanism: per-layer / sub-layer / QKV / full prefill-decode tensor dumps | `forward/qwen/*.rs`, `forward/gemma4/*.rs`, test `qwen_layer_dump.rs` |
| `LAIATH_GEMMA4_INJECT_INPUT_DIR`, `_INJECT_STAGES`, `_INJECT_LAYERS`, `_STOP_AFTER_LAYER` | Inject known-good tensors at a stage/layer and halt forward pass after a layer — **the** pinpointing tool for layer-by-layer divergence hunts (pair with `LAIATH_DUMP_HIDDEN` from a known-good run) | `forward/gemma4/{layer,prefill}.rs` |
| `LAIATH_SKIP_ATTN`, `LAIATH_SKIP_MOE`, `LAIATH_SKIP_LM_HEAD`, `LAIATH_SKIP_MTP_HIDDEN` | Ablation: skip a whole sub-block to isolate where a numerical bug originates | `forward/qwen/prefill.rs`, `model/bf16_act.rs` |
| `LAIATH_INT4_DEBUG_LM`, `_DEBUG_LAYERS`, `_DEBUG_LM_CPUREF` | INT4-path debug dumps, including a CPU-reference comparison for the LM head | `forward/qwen/prefill.rs` |

### Kernel dispatch / perf A-B (long tail — grep by prefix when bisecting)

Read [`skills/debug/laiath_env_flag_reference/references/radix-miss-and-kernel-dispatch-flags.md`](references/radix-miss-and-kernel-dispatch-flags.md) for the kernel dispatch / perf A-B variable tables (TTFT suite, MoE, Gemma4, oneDNN, decode-order).

### Scheduler / chunking / offload
| Var | Purpose | Where |
|---|---|---|
| `LAIATH_PREFILL_CHUNK` / `LAIATH_PREFILL_CHUNK_SIZE` | Chunked-prefill chunk size — **two spellings, read in different crates**, check both when repro'ing chunk-boundary bugs (`debug-decision-tree` Branch E); pair with `LAIATH_GEMMA4_STOP_AFTER_LAYER` for boundary repros | `laiath-runtime/src/scheduler.rs`, `lib.rs`, `forward/gemma4/mod.rs`, `model/generate.rs`, `mtp_qwen.rs` |
| `LAIATH_MAX_DECODE_LATENCY_MS` | SLO/latency-based scheduler threshold | `lib.rs` |
| `LAIATH_STREAM_WEIGHTS` | Streams weights during load instead of eager load | `lib.rs` |
| `LAIATH_DECODE_EXPERT_OFFLOAD` | Enables MoE-expert offload during decode (on by default) | `model/weights.rs` |
| `LAIATH_SYNC_FREQ` | Forces periodic GPU sync every N decode steps — bisects async-pipeline races and precedes-a-TDR/hang investigations | `forward/qwen/decode.rs` |
| `LAIATH_PREFILL_BUF_REUSE` | Scratch-buffer reuse across prefill calls (on by default) | `model/scratch.rs` |

### Misc
| Var | Purpose | Where |
|---|---|---|
| `LAIATH_EXIT_ON_SHUTDOWN`, `LAIATH_EXIT_SETTLE_S` | Forces process exit vs. graceful drain on shutdown, with settle delay — useful for shutdown/drain hangs | `laiath-api.rs` |
| `LAIATH_BACKUP_TRIGGER`, `LAIATH_BACKUP_QUEUE_CAP` | Session-backup/snapshot triggering — relevant to session-recovery debugging | `lib.rs` |
| `LAIATH_HTTP_TRACE_FILE` / `--http-trace-file` | Writes every inbound request/response plus the launch argv and all `LAIATH_*` values to a file — the way to read the effective configuration of a process you did not start | `laiath-api.rs` |
| `LAIATH_DEBUG_DUMP_FILE` | Appends GDN state trace lines to a file | `laiath-api`, `laiath-engine-base` |
| `LAIATH_PROMPT_IDS_HASH`, `LAIATH_DRIVER_TICK_TRACE`, `LAIATH_TICK_PROFILE`, `LAIATH_FWD_MARKERS`, `LAIATH_GPU_MEMCPY_BACKTRACE`, `LAIATH_OFFLOAD_TIMING` | Prompt-id hash log (compare two requests), scheduler tick trace/profile, forward-pass markers, backtrace on GPU memcpy, offload timing | `laiath-engine`, `laiath-kernels`, `laiath-cache` |
| `LAIATH_DIVERGENCE_PROBE`, `_ROUND`, `LAIATH_PROBE_NAN`, `LAIATH_FORCE_CAUSAL_PROMPT`, `LAIATH_DEBUG_FOLD_LAYERS`, `LAIATH_SPARSE_LM_HEAD` | Divergence/NaN probes and fault switches (`FOLD_LAYERS`, `SPARSE_LM_HEAD` alter the model: A/B only) | `laiath-engine-base` |
| `LAIATH_DFLASH2_*` (`VERBOSE`, `TRACE_HASH`, `SNAP`, `HOST_CONV`, `HOST_TOPK`), `LAIATH_DFLASH_DEBUG`, `LAIATH_DSPARK_*` (`GDN_REPLAY_LOG`, `HEAD_DUMP`, `HEAD_DUMP_ROUNDS`), `LAIATH_DSPINE_*`, `LAIATH_DRAFT_PREMISE_LOG`, `LAIATH_MTP_PHASE` | DFlash2 / DSpark / draft-model trace, dump and host-fallback switches | `laiath-engine-base`, `laiath-engine` |
| `LAIATH_DROPKV_MTP_FAULT`, `LAIATH_DROPKV_DFLASH2_FAULT`, `LAIATH_DEBUG_DROPKV_KEEP` | DropKV fault injection / eviction emulation (`DROPKV_KEEP` reads and writes a directory) | `laiath-engine` |

No in-engine env var controls Windows TDR itself — `gather_tdr_info_skill` operates purely on OS/driver logs (WER, GuC logs, event viewer). Combine `LAIATH_SYNC_FREQ` + `LAIATH_TRACE_SYNC`/`LAIATH_USM_TRACE` (this engine's half) with that skill (the OS-driver half) for a hang/TDR investigation.

---

## Related skills

- `debug-decision-tree` (`skills/debug/debug_decision_tree/SKILL.md`) — the
  routing decision that tells you WHICH suspect to look at; this skill only
  tells you the flag name once you already know. Not a dependency in either
  direction — load whichever one the task actually needs.
- `gather_tdr_info_skill` (`embargo/skills/debug/gather_tdr_info_skill/SKILL.md` (internal only)) —
  owns the OS/driver half of a GPU hang/TDR investigation; this skill only
  owns the in-engine env-var half (`LAIATH_SYNC_FREQ` etc.).
- `quality-debug-flow` (`.claude/commands/laiath/quality-debug-flow.md`) —
  its Step 1 wire-trace and Step 4 golden-dump instructions name specific
  vars from this reference.
