---
id: authoritative-architecture
spec_id: authoritative-architecture
type: arch_decision
domain: [system_architecture, rust_crates, audit_reference]
tags: [authoritative, tier_architecture, invariants, gaps, dual_world, audit, normative]
status: active
supersedes: "K-001 (deleted 2026-05-09, no replacement)"
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# LAIATH Architecture (Authoritative)

> **Note (2026-05-16):** §6/§2.0 split into per-topic invariant and per-module contract documents is deferred (tracked follow-up; section anchors §1, §2.0, §3, §6, §7, §8 preserved verbatim for in-repo citations).

> **Status:** Authoritative. Updated 2026-05-09 (arch audit: this doc vs code reconciliation, knowledge-tree reorganization, redundant docs removed).
> **Scope:** The current 17-crate workspace under `laiath/crates/` (post engine-crate split per ADR-004 2026-05-05; members enumerated in `laiath/Cargo.toml`).
> **Role:** This is the single source of architectural truth. All non-trivial
> changes — including those evaluated by the `audit` skill and `check`/
> `red-team` agents — MUST be judged against the principles, layering rules,
> and guardrails in this document. When a refactor legitimately changes the
> architecture, the change is **not complete** until this document is updated
> in the same PR.
>
> This is the sole normative architecture reference. K-001, K-002, K-003
> were deleted 2026-05-09 (superseded/redundant).

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Crate Layering & Dependency Rules](#2-crate-layering--dependency-rules)
3. [Module Catalogue](#3-module-catalogue)
4. [Core Abstractions](#4-core-abstractions)
5. [Data Flow](#5-data-flow)
6. [Design Intent & Invariants](#6-design-intent--invariants)
7. [Known Gaps & Debt](#7-known-gaps--debt)
8. [Doc Cross-References](#8-doc-cross-references)

---

## 1. System Overview

LAIATH is an LLM inference engine specialised for Intel iGPUs (currently
Panther Lake) with **Unified Memory Architecture (UMA)**. Supported model
architectures are **peers, not extensions**:

| Arch tag | Family | Status |
|---|---|---|
| `Qwen35Moe` | Qwen 3.5 / 3.6 MoE + Hybrid GDN/FA | Production |
| `Gemma4` | Gemma 4 26B-A4B-it (FA + SWA, dense MLP, 128-expert MoE, MTP) | Production |
| `Qwen35Dense` | Qwen 3.8-27B dense FFN + Hybrid GDN/FA | registered-pending-verification |
| `Qwen4Moe` | Qwen4-35B-A3B (GGUF tag `qwen4exp`, peer arch selected by `ModelArch::from_gguf` on the fused tensor `blk.0.attn_qkv_gate.weight`; separate from Flash Next `Qwen4Exp`) | Testing |
| `Qwen4Exp` | Qwen3.8 Flash-Next (GGUF tag `qwen4exp`; 512 x 640 experts top-10 plus a shared expert, hybrid GDN/FA) | See `docs/models/` |
| `MiniCpm5` | MiniCPM5-15B-A2.5B MoE (sigmoid router with bias, gated full attention, dense block 0) | See `docs/models/` |
| `Llama` | Dense all-full-attention Llama-style decoder (for example MiniCPM5-2B) | See `docs/models/` |
| `Inkling2Loop` | Inkling-2 mini (24 physical layers, middle layers applied in a loop, NVFP4 128-expert MoE) | See `docs/models/` |

The peer-arch decompose work is migrating the implementation
from a Qwen-default + Gemma-extension layout into a sibling-shape under
`model/arch/{qwen35moe, gemma4}`. Adding a third arch should be: register a
new variant on `ModelArch` + create a new `arch::<name>` peer module +
implement the four `Arch*` traits (`ArchForward`, `ArchScratch`,
`ArchLoader`, `ArchKvLayout`). **No edits to existing arch arms.**

Auxiliary forward modules (`dense.rs`, `drafts/dflash.rs`) provide
specialised paths within the Qwen35Moe-family and are not arch peers.

```
┌──────────────────────────────────────────────────────────────────┐
│  Client (CLI / HTTP)                                              │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  laiath-api                       (L5 entry point)                │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼ (DLL boundary for api; direct for bench)
┌──────────────────────────────────────────────────────────────────┐
│  laiath-engine (L5e cdylib)   driver thread, state machine        │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  laiath-core (L4)   [laiath-engine-base = implementation]         │
│                                                                   │
│  ┌──────────────────────┬──────────────────────────────────────┐ │
│  │ laiath-runtime (L3)  │  laiath-cache (L3)                   │ │
│  │ (scheduler)          │  (KV Session, RadixTree, BlockPool)  │ │
│  └──────────────────────┴──────────────┬───────────────────────┘ │
│                                        ▼                          │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  model/ — forward passes + GGUF/tokenizer/arches             │ │
│  │  ┌───────────────────────────────────────────────────────┐  │ │
│  │  │ GGUF, tokenizer, arches, weights, config              │  │ │
│  │  │ forward/, dense.rs, drafts/dflash.rs (parallel)       │  │ │
│  │  │ generate.rs, mtp.rs                                   │  │ │
│  │  └──────────────────────────┬────────────────────────────┘  │ │
│  │                             ▼                                │ │
│  │  ┌──────────────────────────────────┬────────────────────┐  │ │
│  │  │ model/layers/                    │ laiath-sampling(L2) │  │ │
│  │  │ (GDN, FullAttention, MoE,       │ (argmax, top-p)     │  │ │
│  │  │  precision)                      │                     │  │ │
│  │  └──────────────────────────┬───────┴────────────────────┘  │ │
│  └─────────────────────────────┼───────────────────────────────┘ │
│                                ▼                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  laiath-kernels (L1)   SYCL/ESIMD FFI, oneDNN, GPU device  │ │
│  └────────────────────────────┬────────────────────────────────┘ │
└───────────────────────────────┼──────────────────────────────────┘
└───────────────────────────────┼──────────────────────────────────┘
                                ▼
              Intel GPU (Panther Lake) — Level Zero USM, UMA LPDDR5X
```

---

## 2. Crate Layering & Dependency Rules

### 2.0 Crate tier table (current — enforced as of 2026-04-22)

Crates are stratified. **A crate may only depend on crates strictly lower in
the stack.** Violations are architectural bugs and must be rejected in review.

| Tier | Crate | Role | Deps |
|------|-------|------|------|
| L5 | `laiath-api` | Entry points / CLI / HTTP | L0–L4, plus `laiath-engine-abi` (for `laiath-api` only) |
| L5e | `laiath-engine` (cdylib: `laiath_engine.dll`) | **Engine cdylib**, loaded at runtime by `laiath-api` via `abi_stable` `RootModule`. Statically links `laiath-engine-base` rlib; cross-FFI types in `laiath-engine-abi`. Single engine DLL; zero-config auto-discovery. See §3.8. | L0–L4 (via `laiath-engine-base` static link) + `laiath-engine-abi` + `laiath-grammar`; also directly depends on `cache`, `runtime`, `sampling` for type access. May carry `cfg(feature="sycl")` (entry-point-tier exemption). |
| L4 | `laiath-core` / `laiath-engine-base` | Orchestration: forward passes, layers, weights, generate loops, sessions, MTP. `laiath-engine-base` holds all implementation (rlib, statically linked by engine cdylib); `laiath-core` is a `pub use` re-export shim for backward-compatible import paths — they are logically one crate. Contains `model/` (GGUF, tokenizer, arches, forward, layers). | `laiath-model`, `kernels`, `cache`, `sampling`, `runtime`, `laiath-engine-abi`, `laiath-grammar` |
| L4m | `laiath-multicard` (optional rlib, feature `sycl`; linked into the engine cdylib only under the `multicard` feature) | **Multi-card layer** (2-card TP + EP, one process, one OS thread per card, raw Level Zero push). Owns card discovery, per-card workers (`McCard` holding a `LaiathExecCtx`), rank-file shard loading, per-card KV / GDN pools, the sharded qwen4moe forward and the peer collectives. Decoupled from the single-card forward and memory control: the single-card path runs unchanged when no per-thread card context is bound. Multi-card kernels (P2P plumbing, reduce add, TP2 / EP variants, all exported as `laiath_mc_*`) live in the separate crate `laiath-multicard-kernels`, which builds its own shared library `laiath_mc_kernels` and depends on `laiath-kernels` (never the reverse); `laiath_kernels` keeps only a generic execution-context seam that is inert when unbound. Shared state accepted by design (the process-global `vram_tracker`, the deterministic-oneDNN switch) is listed in the feature doc section 2.7. Feature doc: `docs/features/multicard-tp-ep.md` | `laiath-engine-base`, `laiath-kernels` (never the reverse; `laiath-engine` depends on it behind `multicard`) |
| L4-bridge | `laiath-engine-abi` | **Stable ABI surface** (`abi_stable` types + `EngineRoot` RootModule trait). Linked by both `laiath-api` exe and the engine cdylib. Carries no compute logic; cross-FFI value types (`RMessage`, `REngineRequest`, `RTokenEvent`, …) and FFI traits only. See §3.8. | `abi_stable` 0.11 (no LAIATH deps) |
| L3 | `laiath-runtime` | Scheduler (request lifecycle, decode priority) | `cache` |
| L3 | `laiath-cache` | KV `Session`, paged `BlockPool` + `SharedBlockPool`, `RadixTree` prefix cache, `LayerType` | (leaf) |
| L2 | `model` (= `engine-base/src/model/`) | Forward passes, layers, GGUF, tokenizer, arches, chat_template, config, generate, MTP, weights, CPU f64 references | `kernels` |
| L2 | `laiath-sampling` | `argmax`, `sample_top_p`, `GenerateConfig` | (leaf) |
| L2 | `laiath-grammar` | Grammar-constrained decoding (`llguidance`), JSON schema → grammar, per-request sessions | `laiath-model` |
| L1 | `laiath-kernels` | Raw SYCL FFI, `GpuDevice`, `DeviceBuffer`, `DeviceArena`, oneDNN bindings | (leaf, C++ via `build.rs`) |
| Tooling (out-of-process) | benchmark dashboard | The benchmark dashboard is an out-of-process tool. No LAIATH runtime/Rust deps. | none |

> **Disambiguation:** The L2 `model` entry above refers to the **module
> path** `engine-base/src/model/` — the logical model layer inside the L4
> crate that owns forward passes, layers, kernels dispatch, config, etc.
> It depends on `kernels` because forward/MoE/dequant code calls kernel
> FFI. This is NOT the standalone `laiath-model` crate
> (`crates/laiath-model/`), which is a leaf (GGUF parser, tokenizer,
> arches, `reference/`) with no LAIATH deps. It also carries one ad-hoc
> debug binary, `print_gguf_embedded_template_hash` (`src/bin/`) — dumps
> a GGUF's embedded chat-template fingerprint (`crypto::FINGERPRINT_ALG`, SHA-256) for cross-checking
> against `arches.rs`'s per-arch blessed-hash tables during model
> bring-up; not part of any shipped runtime surface.

**L5e (Engine plugin cdylib) rules** (Phase α onwards):
- **Storage:** `laiath_engine.dll` next to the API exe (zero-config: single DLL auto-discovered as `default`).
- **ABI bridge:** every cross-FFI value/handle/trait passes through `laiath-engine-abi`. Engines MUST NOT export non-`abi_stable` types or `extern "Rust"` symbols.
- **Layering invariant:** an L5e DLL imports L1–L4 strictly through the rlib, never via the api exe. The api exe and the engine DLL communicate only via the L4-bridge (`RootModule` vtable + value types). Two-binary boundary, period.
- **Drop-side discipline:** any `RVec` / `RString` value crosses the boundary owning its allocator vtable; the side that allocated drops (or hands off to the other side via `abi_stable`'s safe transfer pattern).

**Test-tooling exemption (2026-04-28, Phase B PR-0):** Crates whose names
begin with `laiath-test-` (currently `laiath-test-meta`, `laiath-test-macros`)
are test-tooling infrastructure for the Phase B per-`#[test]` catalog. They
are exempt from the runtime layering tiers above and may be depended upon as
`[dev-dependencies]` from any workspace member.

**Non-negotiable layering rules:**

1. `laiath-kernels` has no LAIATH runtime dependencies. It is the only
   crate that links the SYCL C++ DLL.
2. `laiath-sampling` must remain free of GPU/FFI imports.
3. New code MUST NOT contain hardcoded dimension literals. All dimensions
   flow from `ModelConfig`. 
4. Model-family conditionals (tensor names, chat template, RoPE style,
   layer schedule) live in `model` (`arches.rs` + `chat_template.rs`).
   Upper crates receive *already-resolved* data.
5. Reference (CPU f64) implementations live in `laiath-model/src/reference/`
   as their canonical and sole home (re-exported via `laiath-core`).

---

## 3. Module Catalogue

Sizes are approximate and will drift; rely on `wc -l` at audit time.
This section captures **design intent** only.

### 3.1 `laiath-kernels` — Raw GPU FFI
- **Intent:** Be the *only* place that knows about `icpx`, SYCL, ESIMD,
  Level-Zero handles, and C ABI. Upper layers should not grow conditional
  compilation that mentions SYCL extensions.
- **Contents:** `gpu.rs` (device, buffers, arena, host pinned memory);
  `dequant.rs`, `dequant_q4_0.rs`, `elementwise.rs`, `elementwise_q4_0.rs`,
  `attention.rs`, `gated_delta_net.rs`, `onednn.rs` (softmax/matmul/bf16 GEMM via oneDNN),
  `trace.rs` (host-side kernel tracer), `vram_tracker.rs` (USM allocation tracking),
  `fallback.rs` (ESIMD→scalar fallback counter) FFI shims;
  `sycl/*.cpp` kernel sources compiled to a DLL by `build.rs`.
- **Feature flags:** `sycl` (real kernels) vs `mock-kernels` (no-op stubs
  used to measure pure SW overhead). Keep this split — it is the only way
  we can isolate scheduler/orchestration cost from kernel cost.

### 3.2 `laiath-sampling` — Token Selection
- **Intent:** Pure Rust, dependency-free, trivially testable. `argmax` for
  determinism; `sample_top_p` with temperature/top-k for exploration.
- **Rule:** New sampling strategies (min-p, mirostat, speculative draft
  rejection) go here, not in `generate.rs`.

### 3.3 `laiath-cache` — Memory & KV
- **Intent:** Paged block allocator + radix prefix cache, agnostic to
  model family and GPU backend.
- **DropKV (opt-in, `--dropkv-budget`):** a request's KV length can now
  shrink while it runs. `Session::pos` is the physical KV length; the RoPE
  position continues through `mrope_position_delta` (`pos -= n;
  mrope_position_delta += n` on an eviction of n tokens). A DropKV request
  that will evict never publishes to the radix tree, and radix-matched
  prefix blocks are protected (never moved or released). The embedded Qwen
  MTP head on the scheduler path is covered: its KV is evicted in lockstep
  between draft/verify cycles (offset-aware, `kv_pos` and `session.pos` drop
  together); the DFlash2 draft alone on the scheduler slot path is covered
  too (target FA KV only, draft ctx cache not evicted); other spec-decode
  paths are rejected at startup. See
  `docs/features/dropkv-kv-eviction.md`.
- **Key types:** `LayerType::{FullAttention, Gdn}`; `BlockPool` (O(1)
  alloc/free, ref-counted) + `SharedBlockPool` (per-layer paged USM pool
  descriptor); `Session` (per-session KV state); `KVCacheCoordinator`
  (paged-vs-flat backend wrapper, owns the BlockPool); `RadixTree`
  (cross-session prefix cache — token-keyed tree of `PrefixEntry` with
  per-layer `block_refs` + `gdn_slot_ids`, byte-budget-free eviction
  driven by pool exhaustion via `set_block_release_hook` /
  `set_gdn_release_hook` per FR-4).
- **Rule:** GDN state dims, block shape, and page size flow from config —
  never hardcoded here.
- **Removed in ABI v0.7 (2026-05-30):** session-level `TieredCacheManager`
  (USM↔SSD 2-tier session cache) — redundant on UMA hardware where
  there is no PCIe boundary to amortise; would short-circuit the paged
  radix path on warm prompts. Radix prefix cache is the only KV-reuse
  mechanism now.
- **Re-introduced (2026-06, NVMe KV/GDN offload, task `06-04`/`06-06`):**
  a **radix-entry-keyed** NVMe tier (`PrefixEntry.meta.tier`, moved into
  `PrefixMeta` by D7 on 2026-09-07, ∈
  {Resident, OnDisk, Restoring} + `kv_disk_id` / `gdn_disk_ids`), **distinct
  from the deleted session-level `TieredCacheManager`**. It does **NOT**
  short-circuit the paged radix path — it *is* that path with an added
  `OnDisk` tier state (spill on eviction, restore on radix hit). It is driven
  by the **GPU-local capacity wall** (measured single-session 32K peak
  25.88 GiB > 25.42 GiB local — see `memory-ledger.md` §6), a dimension the
  original *bandwidth*-amortisation rationale did not cover. Radix prefix
  cache remains the **only** KV-reuse mechanism; offload is its spill/restore
  tier, not a parallel cache. **Layering (pool-redesign §C7):** the
  `disk_release_hook` / `gdn_spill_hook` / `kv_spill_hook` closure bodies +
  ModelTag computation (layer schedule, kv_stride, page_size, GDN geometry,
  dtype) live in **L4 (`engine-base`)**; `laiath-cache` holds only an opaque
  `DiskId` and calls the hooks — same `Box<dyn Fn>` pattern as
  `set_block_release_hook` / `set_gdn_release_hook` (invariant 5 below).
- **Session-aware cache lifecycle (Wave C, `session-aware-cache-lifecycle.md`):**
  `session_ref`/priority/pin/release/demote control verbs are a **control layer
  on top of** radix (`PrefixMeta.priority`, `PrefixMeta.session_ref`) — they
  bias eviction order and pin/demote existing radix entries. This does **not**
  reintroduce the deleted `TieredCacheManager` and does **not** add a second
  KV-reuse mechanism; radix prefix cache remains the only KV-reuse mechanism.
- **Host-RAM tier (2026-09-18, `docs/architecture/adr-host-kv-tier.md`, Waves
  1-5 implemented):** a third rung, `Tier::HostResident`, sits between
  GPU-resident and NVMe-spilled — a byte-budgeted `HostBlobStore` (L4,
  `laiath-engine-base`) covering KV objects, KV SWA-window objects, and GDN
  snapshots (the last of these is a third parallel `Vec<(pos, HostBlobId)>`,
  `gdn_host_ids`, alongside `gdn_slot_ids`/`gdn_disk_ids` — GDN has no `Tier`
  field at all, so this is not a `Tier` variant). It is gated to discrete-GPU
  topology only (`PlatformKind::DiscreteVRAM`); on `IntegratedUMA` it is a
  no-op — same physical DRAM as the device budget, so there is no PCIe hop to
  amortise. **Layering invariant, mirroring the NVMe tier above:**
  `laiath-cache` holds zero dependency on `HostBlobStore` or any
  pinned-memory type — it only carries the opaque `HostBlobId` token
  (`PrefixEntry.kv_host_id`, `PrefixEntry.gdn_host_ids`), exactly as it
  already carries `DiskId` for the NVMe tier; all allocation/copy/free lives
  in the L4 hook closures (`KvHostSpillCallback`, `HostReleaseCallback`,
  `GdnHostSpillCallback`). See the ADR for the full three-rung eviction
  ladder (`Resident/Backed → HostResident → OnDisk`), pin semantics
  (`HostResident` is pin-compatible; only the `HostResident → OnDisk` demote
  is vetoed while pinned), and the audit history (5 rounds of
  `task-done-audit`) that hardened the release/leak bookkeeping.

### 3.4 `laiath-runtime` — Scheduling
- **Intent:** Request lifecycle management, decode-priority scheduling,
  capacity policies. `Scheduler` struct manages request queuing, priority,
  and capacity.
- **Rule:** Scheduling policy changes live here and must be covered by unit
  tests.

### 3.5 `laiath-core` — Orchestration

> **Note:** `laiath-core` and `laiath-engine-base` are logically one crate.
> `laiath-engine-base` holds all implementation; `laiath-core` is a thin
> `pub use` re-export shim kept for backward-compatible import paths.
> New code imports directly from `laiath-engine-base`.

- **Intent (code lives in `laiath-engine-base/src/model/`):** Owns the
  model definition (GGUF, tokenizer, arches), forward passes, layers,
  weights, GPU device, and session state. Concrete modules:
  - `model/gguf.rs` — GGUF v3 parser.
  - `model/tokenizer.rs` — GPT-2 BPE encode/decode.
  - `model/arches.rs` — registry mapping `general.architecture` (from GGUF)
    to per-arch defaults (thinking default, prefill chunk size, tool
    support). No longer dispatches a chat-template enum (see
    below).
  - `model/chat_template.rs` — the hand-rolled
    `ChatTemplate` enum (`ChatMl`/`ChatMlToolCall`/`Gemma4` render variants)
    that used to reimplement each model's Jinja chat format directly in
    Rust. **`model/jinja_render.rs`'s minijinja renderer is now the SOLE
    chat-template renderer** (`Tokenizer::apply_chat_template_with_tools_checked`);
    a render failure returns a per-request `Err` (logged via
    `tracing::warn`, never a panic/process-crash) instead of falling back to
    hand-rolled Rust. `chat_template.rs` now holds only small pure-Rust
    survivor helpers (`compute_last_query_index`, `split_think`,
    `render_tool_call_arguments_text`) consumed directly by
    `laiath-engine/src/state.rs` to reconstruct/flatten historical
    assistant turns — they have no minijinja equivalent (they operate on
    already-decoded response text, not template rendering).
  - **Tool-calling admission (ADR-1 amendment):** `arches.rs`'s
    `blessed_template_hashes` (a set of pinned `crypto::FINGERPRINT_ALG` (SHA-256) fingerprints of
    known-good GGUF `tokenizer.chat_template` strings) previously gated
    tool-calling admission on a byte-exact hash match (422 on mismatch) —
    ADR-1's original byte-exactness policy, which existed because a
    hand-verified Rust reimplementation of the template couldn't be trusted
    for an unseen GGUF's template bytes. Now that minijinja runs the
    model's ACTUAL template, that hand-verification concern no longer
    applies, and byte-level hash mismatches were frequently harmless
    (whitespace/line-ending/comment repackaging by a different GGUF
    quantizer), producing false-positive tool-calling rejections. The hash
    is now **advisory only** (logged at load time, surfaced via
    `Tokenizer::tools_unsupported()` for observability, but not consulted by
    any admission gate). The real per-request admission check is a
    **runtime structural guard** inside
    `apply_chat_template_with_tools_checked`: after rendering, if the
    request carries tool schemas and the rendered prompt does not contain
    the literal `<tool_call>` marker that
    `laiath-api::tool_support::extract_tool_calls` requires the model to
    echo back in its response, the render is rejected (this IS the request's
    422) — rejecting only on the actual failure mode (a template that cannot
    elicit a parseable tool call), not on incidental byte drift.
  - `model/config.rs` — `ModelConfig` (40+ fields), single source of
    shape/constants.
  - `reference/` — CPU f64 oracles for kernel validation (attention,
    dequant, elementwise, gated_delta_net, moe, kv_scoring). **Lives in
    `laiath-model/src/reference/`** (not engine-base); re-exported via
    `laiath-core/src/reference/`. Sole canonical home — no duplicates.
  - `model/forward/` (`forward/mod.rs` plus per-arch submodules) — Production forward pass (`pub mod int4`).
    Features: bf16 KV cache, per-token GDN state snapshots for speculative
    rollback, batched verify scratch.
    `GpuSessionCache` holds GPU-resident session state (~25+ fields).
    All quantization formats (Q4_0, Q4_K_M, Q5_K_M, Q6_K, Q8_0) route
    through this path via `QUANT_KERNELS` dispatch.
  - `model/dense.rs` (918 LOC) — dense (non-MoE, causal) forward path used
    by the Qwen3-8B target during DFlash speculative decode. `dense_prefill`
    is verify-capable (accepts any `session.pos`, can return per-position
    argmax ids).
  - `model/drafts/dflash.rs` — DFlash draft forward: 5-layer
    non-causal cross-attention + asymmetric RoPE + SwiGLU FFN; writes new
    `DFlashScratch`.
  - `model/layers/{attention,gdn,moe,precision}.rs` — decomposed per-layer
    implementations. `precision.rs` provides a zero-cost `GdnPrecision`
    trait for compile-time bf16/f32 dispatch in GDN layers.
  - `model/bf16_act.rs` — BF16 activation pipeline gate. Four-stage
    migration: (1) round-trip probe, (2) per-kernel bf16 I/O, (3) drop
    round-trips, (4) delete module. Currently unconditionally enabled
    (`is_enabled() → true`). Controls KV cache dtype and hidden-state
    precision throughout the forward pass.
  - `model/forward_util.rs` — extracted shared helpers for forward pass
    orchestration (layer iteration, residual patterns).
  - `model/weight_util.rs` — weight sizing/layout helpers.
  - `model/kernels.rs` — declarative `QUANT_KERNELS` dispatch table. Adding
    a new quant dtype = one table entry, not new match arms across forward
    / MoE / SOA code. See also §4.
  - `model/weights.rs` (GGUF) + `model/weights_dflash.rs` (DFlash draft) +
    `model/weights_dspine.rs` (DSpine draft: pinned config parse, 73-tensor
    check, upload through the `weights_dflash.rs` SOA/BF16 helpers) +
    `model/safetensors.rs` (BF16 dense target via `safetensors` format).
    Four distinct weight pipelines today; `read_model_config()` lives in
    `model/weights.rs`.
  - `model/expert_cache.rs` — LRU VRAM cache for MoE experts (streaming
    mode).
  - `model/mtp.rs` — Multi-Token-Prediction speculative decoding (Qwen3.6
    MTP head). Has its own KV cache / rollback; accept rate is
    content-tier stratified (formerly documented in a K-042 article that was deleted with no
    replacement).
  - `model/generate.rs` — end-to-end generate loops.
  - `spec_decode/` (new module) — architecture-specific speculative
    drivers. Today: `spec_decode::dflash::dflash_generate` composes
    `dense_prefill` (target verify) + `dflash_forward` (draft propose) +
    `lm_head` (GEMM on target) + host argmax + KV rollback via
    `session.pos` rewind.
  - `session/mod.rs` — DELETED: the `InferenceSession` multi-turn
    chat API (and its `continuation_tokens`/`continuation_chatml`/
    `continuation_gemma4` tokenizer methods) had zero production callers
    (production request-serving goes through `laiath-engine/src/state.rs`
    directly, not `InferenceSession`); removed along with its dedicated
    `laiath-core/tests/session_test.rs`.
- **Re-export shims:** `laiath-core` hosts thin `pub use` shims for
  `cache/`, `memory/`, `scheduler/`, `gguf.rs`, `tokenizer.rs`,
  `arches.rs`, `chat_template.rs`, `reference/` — all delegating to
  canonical leaf crates. Do not add NEW logic to these shims; they exist
  solely for backward-compatible import paths.

### 3.6 `laiath-api` — HTTP Surface
- **Status:** Implemented (2026-04-18; extended 2026-04-25; extended 2026-08-06). OpenAI-compatible
  server built on **axum 0.7** + **tower-http**. Endpoints: `POST /v1/chat/completions`
  (SSE streaming + non-streaming), `POST /v1/messages` (Anthropic wire
  format), `POST /v1/responses` + `GET /v1/responses/:response_id` (OpenAI
  Responses API — SSE streaming + non-streaming, stateful `previous_response_id`
  continuation backed by an in-memory bounded `ResponseStore`;
  `protocol/responses/`), `GET /v1/models`, `GET /v1/metrics`, `GET /v1/stats`,
  `POST /v1/stats/reset-session`, `GET /health`, `GET /ready`,
  `POST /v1/decisions` (native decision-model readout, `src/decisions/`,
  enabled by the startup `DecisionsGate`; `docs/features/native-decisions-api.md`;
  advertised as `capabilities.decisions` on the `GET /v1/models` physical card),
  `POST /v1/admin/decisions/preflight` (no-GPU check of a candidate GGUF + decision
  config through the same `decisions::config::evaluate` as the startup gate;
  `src/decisions/preflight.rs`; paths confined to the repeatable `--model-root` dirs,
  403 without one).
  Concurrency is serialized: one dedicated OS thread owns
  the GPU state (`GpuDevice`, `ModelWeights`, pooled `Session` +
  `GpuSessionCache`); HTTP handlers reach it through a
  `std::mpsc::Sender<Job>`, and per-request outputs stream back on
  `tokio::mpsc::UnboundedSender<TokenEvent>` + `oneshot::Sender<Outcome>`.
- **Admin tier and request guard:** admin routes (`/v1/admin/*`) are a separate
  router mounted only with `--enable-admin` (otherwise they answer 404) and carry
  no CORS layer. A request guard checks the `Host` header (DNS rebinding; loopback
  hosts plus repeatable `--allowed-host`) and the `Origin` header (cross-site
  requests) before routing. CORS is off by default (`--cors-origin off`); a browser
  origin is allowed only by an explicit `--cors-origin <origin>`.
- **Build configuration and environment reads:** debug-class environment reads
  (trace, dump and diagnostic variables) go through `laiath-diag` and exist only in
  builds with the `diagnostics` cargo feature (engine and api); a build without it
  warns at startup and `/version` reports `"diagnostics": false`. The registry file
  `laiath/crates/laiath-diag/env-registry.md` lists every `LAIATH_*` variable with
  its class, and a lib test enforces that the list is complete.
- **Engine input contract (2026-04-25):** All API handlers translate their
  wire format into `EngineRequest` (`src/engine_request.rs`) before
  submitting a `Job::Chat`. `EngineRequest` is the single engine-side DTO;
  `ChatCompletionRequest` (OpenAI wire type) and `MessagesRequest` (Anthropic
  wire type) are both converted at the handler boundary. Policy: new
  endpoints translate into `EngineRequest`, not new `Job` variants.
  Pre-tokenized prompts arrive as `EngineRequest.prompt_ids: Option<Vec<u32>>`
  (Phase 2 — not yet wired) with typed mutual-exclusion against `messages`.
- **In-process metrics (2026-04-25):** `src/engine_metrics.rs` records TTFT
  and ITL into `hdrhistogram::Histogram<u64>` (new dep). Snapshots are
  embedded on `Outcome.histograms` and serialised as
  `LaiathMetrics.histograms` (skip-when-None for wire back-compat).
  Scheduler-level counters (`active`, `queued`, `max_batch_size`) are
  exposed via `laiath-runtime::Scheduler::stats() -> SchedulerStats`
  (§3.5) — not duplicated here.
- **Feature gating:** binary requires `--features sycl,http`. `sycl`
  pulls the engine thread + laiath-core GPU support; `http` pulls
  axum/tower-http/tokio-stream/futures-util/async-stream/clap/uuid.
  Default-feature build compiles a stub `main` that exits 1 with a
  pointer to the required features (the removed `laiath-bench` crate used the same pattern).
- **Narrow-waist note (post-flip 2026-05-05):** ~~`laiath-api` imports `laiath-kernels` directly~~ — kernel **dispatch** is now hidden behind the engine cdylib's `EngineRoot` FFI surface (G-2 closed by engine-dll-flip PR; see §3.8). Three observability shims still pull `laiath-kernels` for VRAM/feature snapshots under `#[cfg(feature = "sycl")]` (`crates/laiath-api/src/handlers/metrics.rs` and `crates/laiath-api/src/engine.rs`); these are non-dispatch utilities and a follow-up moves them across the FFI as new ABI verbs.
- **Streaming invariants** (`docs/features/openai-api-support.md` does not exist —
  content was lost in an earlier doc reorganisation and has not been re-authored;
  see the OpenAI-support ADR in git history for details):
  - Custom metrics live at top-level `laiath_metrics` **sibling** of
    `usage`, never inside it, to survive strict OpenAI SDK parsing.
  - Thinking mode routes chain-of-thought to `delta.reasoning_content`
    (DeepSeek/vLLM convention) until the `</think>` boundary, then
    `delta.content`.
  - `</think>` **detection lives engine-side in L5e** (issue #514): the
    cdylib engine holds the token ids + the per-slot UTF-8 buffer, so it
    runs the detector (`laiath-engine/src/think_detect.rs`) inside
    `emit_token_text` / the MTP-bypass `on_token` closure and emits the
    pre-boundary stream as `RTokenEventVariant::Reasoning`, post-boundary
    as `Content`. Detection uses a token-id fast path (drops the boundary
    token's text) with a 16-char text-rolling-window fallback when the
    vocab lacks a single-token `</think>` (startup WARN in that case).
    The api forwards the request `thinking` flag as the `engine.thinking`
    extras KV (`merge_request_extras`) and maps engine `Reasoning` events
    to `delta.reasoning_content`. The api-side `laiath-api/src/think_detect.rs`
    copy is **superseded** (orphaned; deletion-horizon follow-up).
  - **Default thinking policy (parity with the model chat template).** When a
    `/v1/chat/completions` request sends **no** thinking preference, laiath
    applies a per-arch default (`arches::supports_thinking`) that mirrors the
    model's own chat-template default and OVMS/vLLM/SGLang behaviour — this is
    the **correct default-ON behaviour**, not a laiath-specific opt-in:
    - `qwen35moe` (Qwen3.5/3.6) and `qwen35` (Qwen3.8-27B dense) → **thinking ON**.
      Ground-truth: both GGUF templates render `enable_thinking` *undefined* →
      `<think>\n` (open), *defined & false* → `<think>\n\n</think>\n\n` (empty).
      vLLM docs: "the Qwen3 series is enabled by default; to disable pass
      `enable_thinking=False`."
    - `gemma4` (google/gemma-4) → **thinking OFF** (`supports_thinking=false`).
      The gemma-4 template defaults `enable_thinking | default(false)`; laiath's
      Gemma-4 thinking channel (`<|channel>thought…`) is not wired end-to-end,
      so `supports_thinking=false` also 422-gates any explicit `thinking` request.
    - **Request precedence** (`openai/handler.rs`): explicit top-level `thinking`
      > `chat_template_kwargs.enable_thinking` (vLLM/SGLang convention) > per-arch
      default. Both explicit forms are folded **before** the
      `thinking_unsupported_for_model` 422 gate, so a thinking request on a
      non-thinking arch is rejected regardless of which field carried it.
    - **Env override**: `LAIATH_DEFAULT_THINKING=off` (or CLI
      `--default-thinking off`, which sets that env; explicit env wins) disables
      the default globally (unset → on); a supported arch with the flag off
      renders the empty `<think></think>` block (prior no-thinking bytes). The
      same policy applies to `/v1/messages` (Anthropic path): omitted `thinking`
      → per-arch default, `thinking:{type:"disabled"}` → off, `enabled`/`adaptive`
      → on (parity with SGLang's Anthropic surface). **CI protection:** the
      perf/e2e/WL suites captured the no-thinking baselines, so
      `workloads/ci-profiles/resolve_ci_profile.py` auto-appends
      `--default-thinking off` to every profile's `SERVER_ARGS`, and the OpenAI
      client harnesses (perf-sweep, WL, `openai_client.py`, `conftest.py`) also
      send explicit `thinking:false` — so existing quality-test cases are unaffected
      by the default flip.
    - Code: `laiath-api/src/protocol/openai/{schema.rs,handler.rs}`,
      `laiath-model/src/arches.rs::supports_thinking`, `model/chat_template.rs`.
  - Per-request `Session` + `GpuSessionCache` are pooled and reset via
    `Session::reset()`; no per-request ~80 MB host / ~200 MB GPU
    allocation churn.
  - Streaming output runs through a UTF-8 boundary flusher so
    per-token bytes never surface as U+FFFD mojibake on CJK traffic.
  - Cancellation: engine checks `tok_tx.is_closed()` between decode
    steps; client disconnect → `finish_reason = "cancelled"` within
    one step.
  - `/health` responds 200 from bind-time; `/ready` flips to 200 once
    weights are loaded (handlers gate via `Arc<OnceLock<EngineHandles>>`).
  - Prior assistant `<think>...</think>` spans are stripped
    server-side before `apply_chat_template` to match the Qwen
    reference Jinja (prevents CoT leakage across turns).

### 3.7 `laiath-bench` — CLI (REMOVED)

> The crate was deleted from the workspace (unmaintained third-party dependencies). `inspect_gguf` moved to `laiath-core` (`cargo run -p laiath-core --bin inspect_gguf`). Everything below describes the removed crate; recover it from git history.

- **Intent:** The primary interactive entry point today. Keeps benchmark
  harness, VTune hooks, and correctness driver out of library crates.
- **Binaries:**
  - `laiath-bench` (`src/main.rs`) — interactive chat / streaming / MTP
    harness for the MoE GGUF path.
  - `dflash_bench` (`src/bin/dflash_bench.rs`, requires `sycl`) — AR
    baseline vs DFlash speculative decode for the Qwen3-8B + DFlash-b16
    pair. Writes `<UTC>-dflash-bench-*.{md,json}` when `--out-dir` is
    supplied; CLI-only otherwise.
  - `inspect_gguf` — read-only GGUF metadata dump.
  - `laiath-perf-sweep` (`src/bin/perf_sweep.rs`) — declarative sweep
    matrix runner (Issue #75).
  - `laiath-perf-compare` (`src/bin/perf_compare.rs`) — regression
    comparator for sweep results (Issue #75).
- **Narrow-waist note (post-flip 2026-05-05):** `laiath-bench` continues to import `laiath-kernels` directly. Bench is dev-tooling, NOT a shipped runtime — it's exempt from the §3.8 FFI boundary (PRD §"Technical Notes" / scope guard). `laiath-bench` will be cleaned up post-flip if/when it becomes a customer surface; for now the direct dep is intentional.

### 3.8 Engine DLL boundary

**Status:** Phase α landing 2026-05-02; **G-2 CLOSED 2026-05-05** by engine-dll-flip PR (`engine-dll-flip` branch on this repo). Plain `cargo build -p laiath-api` now boots through the DLL path (manifest → engine_select cascade → `RootModule::load_from_file` → cdylib worker via `engine_open`). The `legacy-in-process-engine` cargo feature is retained as default-OFF for one transition release.

**Post-flip ABI version: v0.3.0** — see `crates/laiath-engine-abi/ENGINE_ABI_INTERFACE.md` for the canonical FFI surface description (vtable, types, lifecycle, stability guarantees).

The `laiath-api.exe` is being split into a thin HTTP/SSE/wire-format
shell (still L5) plus runtime-loadable engine cdylibs (new tier
**L5e**, see §2.0 amendment). The boundary between them is an
**intra-L5 dynamic boundary** — same logical tier, but the api exe
and each engine DLL are independently-built binaries that communicate
through a stable ABI surface.

**Authoritative bridge:** `laiath-engine-abi` (L4-bridge crate, see
§2.0). Both `laiath-api` and every `laiath_engine_*` cdylib link this
crate. It exports:
- All cross-FFI **value types** (`RMessage`, `REngineRequest`,
  `RTokenEvent`, `ROutcome`, `RToolCall`, `EngineError`, …) using
  `abi_stable`'s `#[repr(C)]` + `#[derive(StableAbi)]`.
- The **`EngineRoot` RootModule trait** with six `extern "C" fn`
  fields: `engine_id`, `engine_open`, `engine_poll_event`,
  `engine_cancel`, `engine_close`, `engine_init` (added in v0.3).
  `last_prefix_field = engine_init` reserves room for additive
  minor-bumps.
- A `catch_engine_panic` helper that converts panics inside engine
  exports into `EngineError { kind: EngineInternal, .. }` (process
  abort is forbidden across the FFI).

**Versioning policy** (research-plan §2.2 / ADR-2):
- ABI version handshake is enforced by `abi_stable`'s
  `package_version_strings!()` at load time:
  `major == major && dll.minor >= api.minor`.
- **Every public enum is `NonExhaustive<E>`-wrapped from v1.** Adding
  a variant is a *minor* bump (older binaries on the other side fall
  through the default arm). Wrapping a previously-bare enum is itself
  a major break — hence day-1 adoption.
- Adding a struct field via `extras: RVec<RKv>` (escape hatch on
  `REngineRequest`) is also minor; restructuring typed-core fields
  is major.

**Discovery & selection** (research-plan §3.1 / D-2 / D-3):
- `engines.toml` manifest (search order: `--engines-manifest <path>`
  → `<exe-dir>/engines.toml` → `%APPDATA%\laiath\engines.toml` /
  `$XDG_CONFIG_HOME/laiath/engines.toml`; CWD excluded for
  CWD-injection mitigation).
- Zero-config fallback: a single `laiath_engine_*.dll` next to the exe
  is auto-registered as `default`.
- Selection cascade: `--engine <id>` flag → GGUF metadata autodetect
  → manifest `default` → fatal error. Partial-failure paths are
  **always fail-fast, never silent fallback** (avoids running Q4_0
  weights through the Q4_K dequant path or similar silent-wrong
  outputs).

**Cancellation & cache** (research-plan §3.3 / D-7): cancel
observation runs *before* any SSD-tier `store_async` call — never
persist on cancel for v1. The boundary-clean carve-out (allow
persist iff token-aligned + no in-flight speculative draft) is
deferred behind a feature flag.

**Static-link single source of truth** (DT-003 trade-off):
each engine cdylib statically links the `laiath-engine-base` rlib
(L4.5), so source-of-truth (§2.1) is preserved at the source-tree
level even though binary-level duplication is accepted (~30–60 MB
per engine DLL). Going through a third dynamic crate would have
required `abi_stable` to span three binaries; the install-size
inflation was preferred to that complexity.

**G-2 Closed by engine-dll-flip PR 2026-05-05.** `laiath-api` no longer imports `laiath-kernels` directly — kernel dispatch is hidden behind the engine DLL's `EngineRoot` trait. Three native modules (`model`, `session`, `spec_decode`) physically moved from `laiath-core` to `laiath-engine-base` (C2). The 4 façade modules (`memory`, `cache`, `scheduler`, `reference`) remain in laiath-core as `pub use` shims pointing at sibling crates (ADR-6=C). The narrow-waist note in §3.7 is made obsolete by the split. See §8 G-2 entry.

**Out of scope:** multi-engine-per-DLL (one `RootModule` = one
engine for v1); hot-reload (Windows pins engine DLLs for process
lifetime); IPC isolation (engines run in-process via `LoadLibrary`).

---

## 4. Core Abstractions

These four abstractions are load-bearing. Breaking any of them without a
corresponding architectural update constitutes an architectural regression.

| Abstraction | Location | Role | Rule |
|-------------|----------|------|------|
| `model/layers/` (GDN, FullAttention, MoE) | `engine-base/src/model/layers/` | Per-layer kernel composition — each layer type in its own file | New attention/FFN variant = new file in `layers/` + one match arm in `forward/mod.rs` |
| `ModelConfig` | `engine-base` (`model/config.rs` + `model/weights.rs`) | Single source of shape/constants | Zero hardcoded dimensions elsewhere in NEW code |
| `LayerType` enum | `cache` (canonical) | Layer-type dispatch data (`Vec<LayerType>`) | Hybrid attention is data, not hardcoded patterns |
| `Scheduler` | `runtime` (canonical) | Request lifecycle, decode priority, capacity policies | Scheduling policy changes live here with unit tests |

> **Disambiguation note:** `Scheduler`'s "decode priority" (`laiath-runtime/src/scheduler.rs:277`,
> `:416`, `:434` — decode requests scheduled before prefill, latency-sensitive) is a
> **different, orthogonal concept** from the session-aware-cache-lifecycle feature's
> cache priority (`laiath-cache`'s `PrefixMeta.priority` / `session_ref`, §3.3). The
> former is request-scheduling order; the latter is an eviction-order hint on radix
> prefix nodes. No code relationship between the two. See
> `docs/architecture/session-aware-cache-lifecycle.md` D13.

Supporting invariants:
- **UMA first.** Weights are mmap'd from GGUF and uploaded through
  `DeviceArena` once; there is no PCIe H2D/D2H in the hot decode path.
- **Kernel-validation is mandatory.** Every SYCL kernel must pass PyTorch
  ground-truth comparison (bf16 tol ~1e-2). (Formerly documented in a K-026 article that was deleted with no replacement.)
- **Reference parity.** Every GPU kernel has a CPU f64 reference in
  `laiath-model/src/reference/` (sole canonical home).
- **`QUANT_KERNELS` dispatch table** (`laiath-engine-base/src/model/kernels.rs`).
  A declarative Rust-side registry keyed by GGML dtype code (F32, Q4_0,
  Q8_0, Q4_K, Q5_K, Q6_K) that maps to 4 function-pointer types:
  `MatvecFn`, `MatvecBf16Fn`, `MatvecBf16InF32OutFn`,
  `MatvecKQuantBf16IoFn`, plus block byte size + SOA eligibility. Adding a new quant format = one
  table entry instead of match arms sprinkled across `forward/` / MoE /
  SOA conversion. The C-side `laiath_moe_fused` still has its own internal
  switch on `down_dtype` / `shexp_dtype`; the Rust table is the
  authoritative registry and the C-side is written to match.

---

## 5. Data Flow

### Decode step (steady state, single session)

```
token_id
  │  CPU: embedding lookup (Q8_0 / Q4_K dequant → hidden[hidden_size])
  │  UMA: copy_from_host (≈free)
  ▼
for layer in 0..n_layers:
    RMSNorm
    AttentionDispatch::{Gdn | FullAttention}.forward_decode
        GDN:  QKV proj → conv1d → split → gate → recurrence → norm → SwiGLU → out proj
        FA :  Q+gate → split → K/V proj → RoPE → GQA attention → gate → out proj
    residual add
    RMSNorm
    FfnDispatch::Moe.forward      (router → top-k → fused gate/up/SwiGLU/down → weighted sum)
    residual add
final RMSNorm → LM head (Q6_K dequant-matvec) → logits
  │  UMA: copy_to_host
  ▼
Sampling (argmax | top-p)  →  next token_id
```

### Control path (post engine-dll-flip)

```
HTTP request → laiath-api (axum handler, Job::Chat over mpsc)
  → laiath-engine cdylib (EngineRoot FFI: engine_open → driver thread)
    → laiath-engine::state.rs         (request lifecycle, scheduler integration)
    → laiath-engine-base::forward::int4::prefill / decode_step_fast
      → model/layers/ (GDN, FullAttention, MoE)
        → laiath-kernels::*           (SYCL FFI)

```

### Speculative decode variants (2026-04)

```
MTP (Qwen3.6)                        DFlash (Qwen3-8B + DFlash-b16)
─────────────                        ───────────────────────────────
generate.rs loop                     spec_decode::dflash::dflash_generate
  propose 1–3 tokens via mtp.rs       propose B-1 tokens via dflash_forward
  (own KV cache + rollback)           (5-layer non-causal, writes thc)
  verify via main forward_step        verify via dense_prefill (seq_len=B)
  accept-prefix + bonus               accept-prefix + bonus
  session.pos rewinds on reject       session.pos rewinds on reject
```

Both share the "one forward pass verifies K candidates, host-side
accept-prefix + bonus, rewind on reject" shape. Only the propose stage
and draft model differ. MTP lives in `laiath-engine-base/src/model/mtp.rs`;
DFlash lives in `laiath-engine-base/src/spec_decode/dflash.rs`. Consolidation
into a shared abstraction is a possible future improvement.

### Batched AR decode: batch invariance (DecodeOrderM)

The batched N-session AR decode of the Qwen forward runs inside a `DecodeOrderM` scope (`laiath-engine-base/src/model/utils.rs`, `decode_order_m_active`). Inside it every m-row op (Q8_0 GEMVs, Q6_K LM head without the DPAS arm, FA K/V, router top-k, MoE, SDP) takes a launch whose row r is bit-equal to the seq=1 decode kernel on row r, so a session's tokens do not depend on which sessions share its batch. `LAIATH_BATCHED_DECODE_ORDER=0` restores the pre-fix kernels (not batch-invariant). An op that has no decode-order form is recorded in a per-process decline registry (`record_decode_order_decline`) and logged once as `[decode-order] batch_invariant=false op=<op> reason=<r>`; `decode_order_declined()` reports whether any decline happened. A batched round that fails after session state advanced is error-finished, never replayed solo (`batched_ar_err_action`).

---

## 6. Design Intent & Invariants

Why the architecture looks this way:

<!-- system_invariants/ extract candidate -->
<!-- scope_tag: SYSTEM_INVARIANT -->
1. **UMA changes the cost model.** With shared CPU/GPU memory, "offload"
   is essentially free **for bandwidth** (no PCIe H2D/D2H ping-pong). The
   design leans into this: weights mmap'd once, expert streaming is viable,
   no ping-pong buffers. Dropping UMA as a first-class assumption would
   invalidate major decisions (BlockPool sizing, expert cache policy, fused
   MoE strategy). **But UMA offload is NOT free for capacity:** GPU-local
   memory is finite (Arc B390 = 25.42 GiB) and the working set can exceed it
   — measured single-session 32K peak is 25.88 GiB, overflowing to shared RAM
   with page-fault cost (`memory-ledger.md` §6). The **NVMe KV/GDN offload
   tier (§3.3) addresses the *capacity* wall, not bandwidth** — the two must
   not be conflated: "offload is free" holds for the H2D-elision sense, not
   for "the cache can grow without bound."
<!-- system_invariants/ extract candidate -->
<!-- scope_tag: CROSS_MODULE_CONTRACT -->
2. **Hybrid attention is a first-class shape, not a hack.** Both
   supported families have heterogeneous layer schedules — Qwen3.6 has
   10 FA + 30 GDN layers; Gemma 4 has 5 FA + 25 SWA layers — and the
   cache/runtime/engine all treat layer-type as data (`Vec<LayerType>`).
   Do not re-introduce "every 4th is FA" or similar implicit rules.
<!-- system_invariants/ extract candidate -->
<!-- scope_tag: SYSTEM_INVARIANT -->
4. **Config-driven everything.** Hardcoded dimensions are the #1 way a
   framework rots. `ModelConfig` is the immune system. (Enforced for new
   code; the former `laiath-cache` literals now read the model's GDN
   geometry.)
<!-- system_invariants/ extract candidate -->
<!-- scope_tag: LOCAL -->
5. **Model knowledge lives in `model`.** Tensor names, chat templates,
   RoPE style, layer schedules belong to a model family, not to the engine.
<!-- system_invariants/ extract candidate -->
<!-- scope_tag: SYSTEM_INVARIANT -->
6. **Kernels have two oracles.** CPU f64 reference (fast iteration) and
   PyTorch bf16 export (ground truth). A kernel is done only after the
   second one passes. **For quantized engines (int4/int5/int6, e.g.
   Q4_K_M/Q5_K/Q6_K), the PyTorch export oracle must be weight-matched**
   — dequantized from the SAME quantized weight values the engine actually
   runs, not from the original unquantized weights. An unquantized-weight
   export measures the quantization budget, not engine correctness, and
   must never be used as a pass/fail gate for a quantized engine (it shows
   a large, real, but expected quantization-noise gap that compounds
   geometrically across layers). Full-precision (f32/bf16) engines are
   unaffected — the plain bf16-export oracle still stands for them.
   Origin/evidence: ADR-007 "Phase 4 close-out (2026-08-18)" (local decision
   record, not distributed with this PR).
<!-- system_invariants/ extract candidate -->
<!-- scope_tag: SYSTEM_INVARIANT-needs-anti-pattern-4-sweep -->
7. **Narrow waists.** `ModelConfig`, `LayerType`, `arches.rs`.
   These are where change should concentrate when adding new models or
   layer types; the rest of the code above them should stay stable.

<!-- system_invariants/ extract candidate -->
<!-- scope_tag: SYSTEM_INVARIANT -->
8. **Architectures are peers, not extensions.** No arch is "the default"
   and no other arch is "an exception". The framework treats Qwen35Moe,
   Gemma4, and Qwen35Dense (registered-pending-verification) as siblings.
   Qwen35Moe and Gemma4 each have a dedicated module under
   `model::arch::{qwen35moe, gemma4}`; Qwen35Dense does not yet have its
   own arch module and instead dispatches through config-level branches
   inside the existing qwen35moe forward/weights code paths,
   each implementing the four `Arch*` traits (`ArchForward`,
   `ArchScratch`, `ArchLoader`, `ArchKvLayout`). Adding a third arch
   should be: register a new variant on `ModelArch` + create a new
   `arch::<name>` peer module + implement the four traits — never
   editing existing arch arms. Stringly `arch == "gemma4"` ladders are
   removed in favour of typed `match arch_tag()` over `ModelArch`
   (the peer-arch decompose work). The migration is incremental — newly added dispatch
   sites should reach for the typed enum first.

<!-- scope_tag: SYSTEM_INVARIANT -->
9. **No debug-class environment read without the `diagnostics` feature.**
   Trace, dump and diagnostic environment variables are read only through
   `laiath-diag`, which compiles them out unless the `diagnostics` feature is on
   (§3.6; registry `laiath/crates/laiath-diag/env-registry.md`).

---

## 7. Known Gaps & Debt

These are **architectural** gaps — places where the current code
contradicts the intent described above. Closing a gap is the *intended*
way to use this section: pick one, close it, delete the entry.

| ID | Gap | Evidence | Impact |
|----|-----|----------|--------|
| G-12 | No automated lint enforcing layering rules (e.g. "no hardcoded dimensions above model/"). **Partially addressed 2026-09-15** for the session-aware-cache-lifecycle feature specifically: the `arch-gates` CI job (GitHub workflow `rust-ci.yml`, removed 2026-11-27; the same source-text tests now run via `cargo test`) ran source-text lints proving `laiath-cache` names no session identity and `SessionEntry` carries no resource handle (see `session-aware-cache-lifecycle.md`'s D9 checklist). This is the first CI-wired layering lint in the repo, not a general solution — no lint covers any OTHER crate-layering rule (e.g. the "no hardcoded dimensions above model/" example this row itself names). | Absent CI (was total; now one feature-specific lint exists) | Drift risk for every layering rule except the one D9 lint covers. |
| G-NEW-J | Non-int4 legacy forward path (in `model/forward/`) is dead code — only referenced by old tests. | `model/forward/` | Maintenance burden. Delete when tests migrated to int4 path. |
| G-NEW-K | Hardcoded `(s_k, s_v) == (128, 128)` GDN shape-capability literal, new code (ADR-018 Change A). Duplicates the kernel's own shape gate in `bf16_gdn_kernels.cpp:1325-1328` — two sources of truth that can drift silently. | `laiath-engine-base/src/model/gdn_pertok_pool.rs:173` (moved here by ADR-018 Change B, `GdnPertokPool::ensure_cap`; was `session_cache.rs:3296` pre-Change-B) | Config-driven invariant broken for new code. Fix: expose a capability predicate from `layers/precision.rs` instead of a second literal. |
| G-NEW-L | The engine driver thread (`laiath-engine/src/state.rs`, `let _ = std::panic::catch_unwind(...)` wrapping `driver_loop`) is the ONLY driver thread and is never restarted on unwind — a panic anywhere on it silently hangs every concurrent session with no recovery. `expert_prefill_pool::take()`'s panic sites were converted to `Result` as one instance of this class, but ~204 other `assert!`/`unwrap()`/`expect()` call sites remain on the same thread with the identical blast radius, and there is no normative panic-handling contract documented anywhere in this file to hold future code to. | `laiath-engine/src/state.rs`; ~204 sites repo-wide per `docs/features/moe-expert-ssd-offload.md` §2.8 | Any one of ~204 sites can silently kill the server for all concurrent sessions. Fix direction: (a) document a normative panic-handling contract here (e.g. "no unwrap/expect/assert on the driver thread outside test-only code; fallible ops return `Result` into `ChunkClass::Fatal` or equivalent"), (b) systematically audit and convert the remaining sites. |
| G-NEW-AC | Radix replay from an off-grid GDN snapshot is not output-equivalent to the cold grid-chunked prefill: the chunk partition changes the greedy reply (3 of 4 near-tie families differ at word 2-5; on-grid hits are exact). Pre-existing, identical on base fc0ec5cc0 and HEAD 2eba71a18. | `pin_hint.py` `r2r_control` (partition_eq diagnostic) | Byte-equality tests across a radix hit and a cold prefill are valid only when both requests have the same chunk partition over the whole prompt; an equal layout after P is not enough (hit vs hit_ref differ on one machine at the same tree that passes on another), so prompt-offset hint tests judge a partition-differing leg by set membership or a guarded word fork. The radix/prefill owner closes it and deletes the row. |
| G-NEW-AD | Within-process greedy decode is not deterministic at the default prefill chunk (4096) even with `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1`, radix off and an identical chunk partition: the same request sent 8 times to one server gives 2 to 6 distinct replies (Qwen3.6-35B-A3B Q4_K_M, AR and MTP, max-concurrent 1 and 4); the MTP greedy reply also differs from the AR reply on a body both serve stably. Pre-existing, measured on the feature branch with radix off. Root cause not localized (the determinism switch covers only the dense prefill GEMM formats, which since issue 301 are deterministic by default; the MoE GEMMs keep default settings; turning the streaming MoE scatter off did not remove it). | experiment logs are not committed | Byte-equality gates at chunk 4096 are not judgeable: prompt-offset hint test cases compare against same-boot unhinted twin sets with a word-fork rule, and the chunk-512 case (deterministic) keeps strict bytes. The sampling/prefill kernel owner closes it and deletes the row. |
| G-NEW-MC | Multi-card layer singletons S1-S9 (`docs/features/multicard-tp-ep.md` section 3): the process-global SYCL queues (`g_queue`, `g_queue_moe`, `g_active_queue`, `g_copy_queue`), the oneDNN engine / stream / primitive cache, the second oneDNN engine for grouped prefill GEMMs, readback staging, the async-copy pending list and about 82 device-scratch statics stay process-global for the single-card path. In multi-card mode each card thread binds a thread-local `DeviceContext` and the accessors return it; with no context bound they return today's globals. Other one-per-process state (`ENGINE_STATE` driver thread, `SYNC_FAULT` for owning devices, env `OnceLock`s) is kept. Any new device-scratch static reachable from the qwen4moe S1 path must register through the per-context scratch registry, else a device-0 buffer could be used on device 1 (a peer read, forbidden). | `laiath-kernels/sycl/gpu_runtime.cpp`, `onednn_ops.cpp`, `prefill_gemm_quant.cpp`; the multi-card enablement design | Single-card is guarded (no context bound = unchanged); the singletons are an inventory, not a defect, and bind the next multi-card extension (more than 2 cards, other arches). Delete or narrow the row when the globals are replaced by an explicit device handle. |

> **Closed & Mitigated Gap Ledgers:** Resolved/mitigated historical gap records (`G-NEW-AB`, `G-NEW-M`..`G-NEW-Z2`) are archived in companion modules [modules/authoritative-architecture-gaps-part1.md](modules/authoritative-architecture-gaps-part1.md) and [modules/authoritative-architecture-gaps-part2.md](modules/authoritative-architecture-gaps-part2.md).

> **Adding a gap:** new gap entries are allowed *only* when they describe
> a divergence from this document's intent, and should include an
> evidence pointer (file path / line range).

---

## 8. Doc Cross-References

| Document | K-ID / Path | Role |
|----------|-------------|------|
| MTP / Speculative | `docs/features/mtp-speculative-decoding.md` | Design for multi-token prediction (note: `K-031` was a collided ID — a *different* doc, `docs/features/gemma4-mtp-speculative-decoding.md`, once also claimed it as `spec_id: K-031-gemma4-mtp-speculative-decoding`; both docs are now un-numbered; this row means the original Qwen MTP article, not the Gemma 4 one) |
| Session-Aware Cache Lifecycle | `docs/architecture/session-aware-cache-lifecycle.md` | Design for session priority/pin/release/demote control verbs on top of radix (Wave C) |
| Scheduler Spec | `docs/features/scheduler.md` | Continuous batching policy |
| LAIATH README | `README.md` | High-level project overview |
| Canonical Workload Test Strategy | `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` | T1/T2/T3 tier semantics + per-WL test invariants; consumed by `#[laiath_test(tier=...)]` |

---

> **Last reviewed**: 2026-11-19 (R2R batch-invariance fix — §5: batched AR decode batch invariance via the DecodeOrderM scope, decline registry, no replay after advanced state. No §6 invariant changes; no gap closures.)
> Earlier reviews added the §3.6 decision endpoints (`POST /v1/decisions`, `POST /v1/admin/decisions/preflight`, `capabilities.decisions`), the DropKV section, the `EngineRequest` DTO, the engine-DLL split (ABI history in `crates/laiath-engine-abi/ENGINE_ABI_INTERFACE.md`) and the removal of `K-NNN` spec ids.
> Next mandatory review: on any change to the tier table or §6 invariants.
