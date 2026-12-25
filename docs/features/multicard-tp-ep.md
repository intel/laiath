---
type: feature
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Multi-card (2xB70) TP + EP Inference

## Frontmatter

```yaml
feature_id: multicard-tp-ep
feature_name: Multi-card (2xB70) TP + EP Inference
status: IN_PROGRESS
last_reviewed: 2026-12-13
```

Scope: stage S1: Qwen4-35B-A3B on two Arc Pro B70 cards in one process,
tensor parallel (TP2) for attention / GDN / shared expert / LM head and expert parallel (EP2) for the routed experts,
with cross-card data moved only by raw Level Zero peer push.  Model contract: `docs/models/qwen4-35b-a3b/qwen4-35b-a3b.requirements.md`.

**Status of evidence.** This document describes code that has landed on branch `feat/multicard-2xb70`. Nothing in it is a
measured result on the 2-card box: every number from the box, every per-layer cosine / KL bound outcome and every perf
figure is **pending** until the validation cases listed in section 6 have run. The only box facts quoted here are those the
plan records from its P0 probes (section 2).

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-11
    model: Qwen4-35B-A3B
    quant: Q4_K_M
    direction: unknown   # 2-card decode / prefill throughput is not measured yet
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

### 1.2 Narrative

The multi-card layer splits one Qwen4-35B-A3B forward pass across two GPUs that sit in one process. Attention heads, GDN
heads, the shared expert and the LM head vocabulary are split by rank (tensor parallel), and the 256 routed experts are split
into two contiguous halves of 128 (expert parallel). Because every rank holds the replicated residual stream, each token is
already on the card that owns its experts, so there is no all-to-all: each layer needs two sum all-reduces of an
`[m, 2048]` f32 partial (after the mixer and after the MoE) and the LM head needs one half-logits gather per step. Each
all-reduce is a push: the source card's copy engine writes its partial into a receive buffer on the peer card, and the
receiver sums from its own memory only. The expected benefit is that each card holds about half of the weights and half of
the KV and GDN state, which raises the usable context and batch headroom per card and divides the per-token weight traffic;
the expected cost is 81 cross-card sync points per decoded token. How these trade off in tokens per second is not measured yet.
The mode is opt-in and the single-card path is unchanged when it is off.

## 2. Design summary

### 2.1 Layout

| role | split |
|---|---|
| token embedding, PLE table (host), PLE block weights, norms, HC up/down/inject, router, FA indexer (all heads) | replicated |
| FA q (with gate rows), k, v | rows by head: q heads 8r..8r+7, kv head r |
| FA o-proj, GDN `ssm_out`, shared-expert down | columns (K split), each rank produces a partial |
| GDN fused `attn_qkv_gate`, conv1d, beta / alpha | rows by head: qk heads 8r.., V heads 8r.. and 16+8r.. |
| routed experts | contiguous ranges: experts 128r..128r+127 (EP) |
| shared expert gate / up | rows 256r..256r+255 |
| LM head | vocab rows 124160r.. |

Per layer: C_mix (sum all-reduce of the mixer partial) before the FFN HC mix, C_moe (sum all-reduce of local experts plus
shared partial) before the next layer. Per step: rank 1 pushes its logits half to rank 0, which samples on the full vocab.
Both ranks compute the sum in an order that makes the two results bit-identical, so the replicated residual stays identical.
Decode and prefill use deterministic kernels on both ranks (the multi-card runtime forces the deterministic
prefill oneDNN path) so replicated selections (router top-8, indexer top_g) cannot diverge.

### 2.2 Cross-card primitive

- One Level Zero context spans both devices; every receive buffer is device USM allocated on the receiver
  (`zeMemAllocDevice` semantics). The bound context allocates **device USM only**; a
  shared-USM allocation is not used under a bound card context.
- Push only. Each card owns a raw immediate command list on the source device; a push is a memory copy from the local
  partial into the peer's receive buffer. Reading from the peer is never used (known garbage-data bug). Peer atomics and
  kernel-side peer stores are not used.
- The comm list is created **without** the in-order flag: with the flag, the push signal
  became visible early on the box.
- Sync mode: M2 (host wait) is the default. The receiving worker host-waits on the events of the incoming push and of its
  own outgoing push (30 s timeout) and only then enqueues the reduce, so no device queue waits on a cross-device event.
  M1 (device-side cross-device event waits) is a design alternative that the code does not select; the S1 default is the
  constant M2 (`MC_SYNC` in `laiath-multicard/src/control.rs`). The P0 probe on the test box (2026-12-12) selected M2: a cross-device event
  wait queued before the signalling copy never released. Probe numbers measured on the test box: peer push 44.5 GB/s each
  way at 64 MB, 8 KB push p50 6.4 us, peer atomics unsupported.
- Receive buffers are double-buffered and sized for the 2048-row internal prefill chunk; a worker error host-signals the
  remaining events of the call so the peer is released, both workers are drained, the request errors and the runtime is
  re-created on the next request (post-error drain bound `LAIATH_MC_ERROR_DRAIN_S`, default 600 s).

### 2.3 Thread model and singletons

`McRuntime` (control) owns two `CardWorker`s, one OS thread each. Each worker creates its own `DeviceContext`
(compute / MoE / copy queues, two oneDNN engine-stream pairs, scratch registry, comm list), binds it thread-locally, loads
its rank shard and serves lockstep commands (`CardCmd`) sent identically to both. When served, the control thread is the
existing engine driver thread; in the harness it is the main thread. Process singletons S1-S9 (queues, oneDNN engine and
cache, second oneDNN engine, readback staging, pending-copy list, device-scratch statics) become per-context behind a
thread-local pointer: with no context bound every accessor returns today's global, so the single-card path is unchanged.
The kernels that gained per-card shapes (KD3a GDN / idx_attn / FA / LM head rows, KD3b per-card MoE arms with
`n_router, expert_base, n_local`) keep their single-card constants as the default parameter values.

### 2.4 Decoupling boundary

New crate `laiath/crates/laiath-multicard` (rlib, feature `sycl`) depends on `laiath-engine-base` and `laiath-kernels`;
`laiath-engine` depends on it only behind feature `multicard`. Modules: `topology`, `comm`, `card`, `control`, `shard`,
`rankfile`, `loader`, `forward_qwen4moe` (+ prefill), `memory`, `harness_cli` and the binary `mc_qwen4moe_run`.
Single-card files change only by visibility edits, the `GpuDevice` view / flag work, additive constructors, the env-gated
hidden dump (`LAIATH_DUMP_HIDDEN`, inert when unset), the config key and one inert engine dispatch branch.
Rank weights are written once per source GGUF into a cache dir (`LAIATH_MC_CACHE_DIR`): one rank-local split GGUF per rank
plus one shared PLE shard linked into each rank, loaded by the unchanged `ModelWeights::load`.

### 2.5 Memory control per card

`W_dev + KV_pool + GDN_slots + S_scratch <= F_free` per card. The same block count and GDN slot count are used on both cards
so every id the driver hands out is valid on both. The driver keeps the one KV coordinator (block ids) and a host-only GDN
slot id allocator; device-state operations (GDN snapshot, restore, block copy, slot free, release, inc-ref) are routed to
`McRuntime` and applied to both per-card pools in the same order. The per-card weight figure (about 11.8e9 B) and KV per
token per card (15,360 B) are derived from the model shapes; the measured `MC-LOAD device_bytes` is pending.

### 2.6 Serving limits and refusals (S1)

`--multicard-devices <a>,<b>` (config key `engine.multicard_devices`) requires an engine built with feature `multicard`.
Everything below is refused at config, never clamped or silently downgraded
(`multicard_config`, `laiath/crates/laiath-engine-base/src/lib.rs`):

| refusal | message anchor |
|---|---|
| not exactly two distinct non-negative device indices | "expected exactly two distinct non-negative Level-Zero device indices" |
| arch other than qwen4moe | "serves arch qwen4moe only (S1)" |
| `max_concurrent != 1` | "serves one session (S1) ... pass --max-concurrent 1 (laiath-api defaults to 4)" |
| MTP / speculative decode | "does not support MTP or speculative decode" (pass `--no-mtp`) |
| `LAIATH_KV_FORMAT` other than bf16 | "serves bf16 KV only" |
| SMoE / expert offload (`LAIATH_MOE_SSD_ENABLE`, `LAIATH_STREAM_WEIGHTS=1`) | "refuses SMoE / expert offload" |
| radix disk / NVMe snapshot offload (`LAIATH_NVME_OFFLOAD_DIR`, `LAIATH_OFFLOAD_DIR`) | "refuses radix disk / NVMe snapshot offload" |

Note the `laiath-api` default `--max-concurrent` is 4, so the flag must be passed explicitly. Further S1 serving
limits from the landed routing (the current routing): decode is greedy (rank 0 samples argmax from full-vocab logits; the opt-in
decode logits row exists for the per-layer compare, not for sampling), one session at a time, and a radix prefix hit
restores GDN state through `GdnRestore` on both cards (finalize and eviction are mirrored; see 2.5). Long context beyond
the stage's max context 32768 is out of S1.

### 2.7 Kernel libraries and decoupling rules (R-DLL)

Two kernel shared libraries, one dependency direction:

- `laiath_kernels` (crate `laiath-kernels`): single-card kernels plus a generic, model-agnostic execution-context seam
  (`LaiathExecCtx`, thread-local `laiath_exec_tls_ctx`, C API `laiath_exec_ctx_*`). It exports no multi-card symbol and holds no
  Level Zero peer handle, event pool or push code. With no context bound every accessor returns today's global, so the seam is
  inert for the single-card path.
- `laiath_mc_kernels` (crate `laiath-multicard-kernels`): the P2P plumbing (shared L0 context, per-card comm lists, events,
  push / wait / drain, reduce add, copy) and the forked TP2 / EP kernel variants. Every export is `laiath_mc_*`; forked TUs live in
  `namespace laiath_mc` and the library is built with hidden visibility, so two SYCL images in one process never collide.
- Direction: `laiath-multicard-kernels` -> `laiath-kernels`; `laiath-multicard` -> both; `laiath-engine` -> `laiath-multicard`
  only under feature `multicard`. `laiath-kernels` and `laiath-engine-base` never depend on the new crate.
- Build and load: the new crate has its own `build.rs` (single-card builds never compile it) and host-links against
  `laiath_kernels` through `DEP_LAIATH_KERNELS_*` metadata (`links = "laiath_kernels"`). Windows: `laiath_mc_kernels.dll` and
  its import lib sit next to `laiath_kernels.dll` in `target/<profile>`, found by the exe directory rule. Linux:
  `liblaiath_mc_kernels.so` records a bare `NEEDED liblaiath_kernels.so` and RUNPATH `$ORIGIN`, so both libraries are
  found in `target/<profile>`.

Coupling audit (plan 18.3), MUST rows and their R-DLL resolution:

| row | coupling | resolution |
|---|---|---|
| K1 | P2P plumbing compiled into `laiath_kernels` | moved to `laiath_mc_kernels` |
| K2 | TP2 / EP arms and `_ep` entries inside single-card kernel TUs | forked into the MC library as `laiath_mc_*`; single-card TUs revert to base |
| K3 | single-card MoE calling the `_ep` entries with `MoeEp::single` | single-card call sites back to the base entries |
| K7 | process-global USM tracker counted bound-context allocations | bound branch counts into a per-context counter; `g_usm_tracker` untouched when bound |
| F1-F3 | TP2 KV stride, GDN shapes, MoE EP scratch in single-card glue | glue moved to `laiath-multicard/src/blocks/`; single-card reverts |

Remaining SEAM / READ rows, kept with their reason:

- SEAM, inert unless a card context is bound or the `multicard` key / feature is set: K4 thread-local routing (the shared
  kernels the 2-card forward calls must run on the bound card), K5 per-context TU state, K6 guard aborts
  (`LAIATH_EXEC_CTX_GUARD`), K9 owned-pointer registry, F5 hidden dump hooks, M3 `GpuDevice::bound_view`, M4 2-card
  `EngineState` construction, M5 the cfg-gated `mc_*` serving functions (moved to a child module of the driver).
- SEAM, process-wide one-way switch: K8 deterministic-oneDNN (`FORCE_DET`, `force_prefill_onednn_deterministic`), accepted
  shared because it is only called in a 2-card process, which builds no single-card device state.
- READ, shared read-only use: F4 / F4b visibility widenings (no body change), F6 `reclaim_conv_scratch`, F7 shape-agnostic block
  functions, M1 per-card pools as separate instances of single-card cache types, M2 the one `KVCacheCoordinator`.
- F4b is the only engine-base widening for the 2-card glue: `qwen/layer_dispatch.rs` `gdn_forward`, `fa_forward_kv_only`,
  `fa_apply_gate_and_out` (`pub(crate)` -> `pub`) and the `pub` no-snapshot wrapper `gdn_rows_device_conv_no_snap`.

K10, accepted shared state (SEAM, no numeric effect): `vram_tracker` is process-global and counts every `DeviceBuffer`
allocation, bound card or not. No single-card reader runs in a 2-card process (`from_config` returns the multicard state before
the budget read, and the 2-card budget comes from the rank GGUF), and a single-card process binds no context. In a 2-card
process the metrics figure is therefore the sum of both cards. The 2-card path also reaches these process-global writers,
accepted shared (last writer wins; per-tag figures or echo only):

- `vram_tracker::retag(Other -> Weights)` at the end of `ModelWeights::load` (laiath-engine-base `weights.rs`), run once per
  card by `laiath-multicard/src/loader.rs`. When both cards load at the same time its per-tag split can move one card's
  in-flight scratch bytes into `Weights`; totals are unchanged.
- The decision-echo atomics `DK1_K2_FUSED`, `DK2_QGKV_STATE`, `DK2_ROPEKV_USED`, `DK2_GATE2_USED` of
  `layers/attention_qwen.rs` (echo only).

## 3. Singletons kept for single-card

The process-global state that stays as is for the single-card path is listed in
`docs/architecture/authoritative-architecture.md` section 7 (row `G-NEW-MC`) with the rule that a new device-scratch static
on the qwen4moe path must register through the per-context scratch registry.

## 4. Exposed Metrics

No `laiath_*` metrics are declared by this feature because S1 adds no `/v1/metrics` or `/v1/stats` field; the layer reports
through the log lines in section 5 and through the harness output. A metrics surface is a perf-stage item.

## 5. Test Log Markers

Env knobs (all inert unless set; the first two are test-only diagnostics-class):

| knob | effect |
|---|---|
| `LAIATH_MC_FAULT_INJECT=rank<r>:coll<k>` or `rank<r>:sync` | test-only: rank r errors at collective k of the next call, or latches a view fault; exercises the error / drain path |
| `LAIATH_MC_POOL_TRACE=1` | diagnostics: after every routed command print `MC-POOL` per rank and `MC-GDN-REFS` |
| `LAIATH_MC_ERROR_DRAIN_S` | post-error drain bound in seconds (default 600, PROXY) |
| `LAIATH_MC_CACHE_DIR` | rank-file cache directory |
| `LAIATH_MC_CHECK_REPLICATED=1` | rank 1 also dumps its replicated tensors for the compare tool |
| `LAIATH_DUMP_HIDDEN=<dir>` | env-gated per-layer dump (`mixer`, `moe`, `res`) used by the golden compare |

```yaml
markers:
  - name: mc_topo
    regex: "MC-TOPO card=\\d+ l0=\\d+ name=.* peer=[01]"
    emitted_by: topology discovery in McRuntime::new (every 2-card run)
    log_artifact: none recorded yet (pending box run)
  - name: mc_load
    regex: "MC-LOAD rank=\\d+ device_bytes=\\d+ experts=\\d+"
    emitted_by: loader after each rank loads its shard
    log_artifact: none recorded yet (pending box run)
  - name: mc_pool
    regex: "MC-POOL rank=\\d+ gdn_free=\\d+ blocks_free=\\d+ snap_skipped=\\d+"
    emitted_by: routed commands under LAIATH_MC_POOL_TRACE=1
    log_artifact: none recorded yet (pending box run)
  - name: mc_gdn_refs
    regex: "MC-GDN-REFS host=\\d+ radix=\\d+ equal=[01]"
    emitted_by: routed commands under LAIATH_MC_POOL_TRACE=1
    log_artifact: none recorded yet (pending box run)
```

## 6. Validation design (all results pending)

Per-layer alignment against a single-card golden (not bit-exact: reduction order differs). Per layer and tensor (`res`,
`mixer`, `moe`) and phase: cosine mean and per-position minimum, and for `res` KL through a fixed logit lens (head HC
combine, final norm, LM head), with bounds derived from a measured single-card floor (factor 4 over the floor, PROXY) and
final-logits KL against the model's thresholds rows. Exact invariants: rank 0 and rank 1 `res` bit-identical, selected
indexer set and MoE top-8 identical on both ranks. Tools: `mc_qwen4moe_run` (golden, 2-card, loopback modes) and
`mc_layer_compare.py`. Cases cover alignment and floor, single-card regression and perf, and pool trace.
Box results for these: **pending**.

## 7. Dependencies and Cross-Feature Impact

### 7.1 Depends on

- Feature: `qwen4moe-model-support` (the single-card forward whose block functions are reused)
- Code: `laiath-cache` `KVCacheCoordinator` and radix tree (block ids reused unchanged; no feature doc id is claimed for it)
- Kernel: `esimd_qwen4moe_*` decode and prefill kernels (per-card shape parameters, KD3)
- No ADR gates this feature.

### 7.2 Impacts

```yaml
impacts:
  - feature_id: qwen4moe-model-support
    kind: reshapes
    reason: "shared kernels and block functions gain per-card shape parameters whose single-card value is today's constant; single-card guarded by the regression cases"
    coverage_added: "single-card regression cases (pending)"
  - feature_id: moe-expert-ssd-offload
    kind: invalidates
    reason: "SMoE / expert offload is refused in 2-card mode; EP assumes both expert halves are device resident"
    coverage_added: "laiath/crates/laiath-engine-base/src/lib.rs::multicard_config_refuses_arch_concurrency_and_mtp, ::multicard_config_refuses_env_features"
  - feature_id: continuous-batching
    kind: invalidates
    reason: "2-card mode serves one session (max_concurrent 1); batched decode is not available"
    coverage_added: "laiath/crates/laiath-engine-base/src/lib.rs::multicard_config_refuses_arch_concurrency_and_mtp, ::multicard_config_refuses_env_features"
```

## 8. Covering tests

- `laiath/crates/laiath-multicard/tests/comm_two_card.rs` (collectives, two cards or loopback; box run pending)
- `laiath/crates/laiath-multicard/tests/runtime_threads.rs` (two threads, error path, GDN id mirroring)
- `laiath/crates/laiath-multicard/tests/forward_unit.rs` (sharded forward units)
- `laiath/crates/laiath-multicard/tests/shard_emulation.rs` (shard math on a 4-layer reduced model)
- Config refusals: unit tests of `multicard_config` in `laiath/crates/laiath-engine-base/src/lib.rs`.

## 9. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "No claim is registered yet: S1 carries no box-measured result. The invariants (identical replicated residual, per-layer cosine / KL bounds) are stated in section 6 and will be registered with their measured evidence when the validation cases have run."
```
