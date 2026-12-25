# [For harness test only] Add a 3rd (host-RAM) tier + per-pin memory-tier control for the KV/GDN radix cache on discrete GPU

_One-line scope note: harness-test fixture — a real engine-feature task that DOES require a discrete-GPU box (the B70 remote env provides one). Not a product request._

## Summary (for harness test only)

This issue exists to exercise the `LAIATH-harness-test` pipeline end-to-end with a
**cache-architecture** task: add a **3rd (host-RAM) tier** to the KV/GDN radix
prefix cache, gated to discrete-GPU hardware, plus a **per-pin memory-tier
control** so a caller can request either "keep this somewhere in the fast
hierarchy" (may live in device VRAM or host RAM, never SSD) or "keep this in
device VRAM specifically, never demote it even under pressure."

Make real code changes and **commit them locally**. Only the committed diff is
captured. No need to open a PR — do not run `gh pr create` (the resolve run has
no GitHub token by design; the harness opens the draft PR from your committed
diff).

## Request

Today the KV/GDN radix prefix cache (`laiath/crates/laiath-cache/src/radix.rs`)
is effectively **2-tier**: `Tier::{Resident, Backed, OnDisk, Restoring}` —
GPU-resident ↔ NVMe-spill only. On a discrete GPU, evicting a warm prefix under
memory pressure sends it straight from VRAM to SSD, so a later hit on that same
prefix pays a full SSD read even though host system RAM sat idle the whole time
in between.

Add a formal **host-RAM tier** (`Tier::HostResident`) that sits between
`Resident`/`Backed` and `OnDisk`, **discrete-GPU only** (gate off entirely on
integrated/UMA GPUs — see the Details section for why). Then add a **pin-mode
selector** on top of it, so a caller pinning a cache entry can choose:

- **Soft pin** ("fast hierarchy") — the entry may live in device VRAM *or* host
  RAM; it just must never be spilled to SSD while pinned.
- **Hard pin** ("device only") — the entry must stay in device VRAM
  specifically; it must never be demoted to host RAM either, even under real
  device-pool pressure.

### Blocking prerequisite — verify this FIRST

Before any of the above is meaningful, check whether the KV pool's actual byte
buffers are really device-only memory on a discrete GPU. Look at
`laiath/crates/laiath-engine-base/src/model/shared_kv_backing.rs`'s allocation
call sites (`gpu.alloc::<u16>(...)` etc., e.g. around lines 205-206, 266-267,
1428-1431, 1544-1547) — do they dispatch on the GPU's platform kind
(`GpuDevice::platform_kind()`, already exists, returns
`PlatformKind::{IntegratedUMA, DiscreteVRAM}`), or do they unconditionally call
the same allocator regardless of platform? The weights allocator
(`DeviceArena`) already has this dispatch — find it and use it as the pattern
if the KV pool doesn't. **A 3-tier design where "tier 1" is actually
CPU-migratable shared memory the whole time is not a real 3-tier design** — a
genuinely device-resident VRAM allocation is a precondition for the rest of
this issue to mean anything, and must be fixed first if missing.

## Details

### Why host-RAM, and why dGPU-only

A cold prefill re-runs the entire prefill over every attention layer, and on
hybrid (GDN+attention) models must additionally replay the full recurrent-state
snapshot ladder from scratch — categorically more expensive than a bulk PCIe
copy of already-computed bytes. A bulk host-RAM->device restore is also
measurably faster than an SSD restore (validate this yourself with a
benchmark; do not assume a ratio). So the tier ordering
`host restore < SSD restore < recompute` should hold, making a host rung a real
win on top of the existing NVMe tier — but **only on a discrete GPU**. On an
integrated/UMA GPU, "host RAM" is the *same physical DRAM* the device budget
already draws from — there is no PCIe hop to avoid, so there is no bandwidth
win, and the UMA backend's own over-commit failure mode is silent memory
corruption (bad page migration), not a clean OOM. So: **gate the entire host
tier off on `PlatformKind::IntegratedUMA`, unconditionally, non-overridable** —
read the same `platform_kind()` call the prerequisite section above uses.

### Existing precedent to model the host store on (and its trap)

`laiath/crates/laiath-engine-base/src/model/expert_host_pool.rs` (the MoE
expert weight cache) already does a device<->host<->SSD ladder for expert weights
— a useful *shape* precedent (byte-budgeted pool, kind-tagged blobs, LRU-driven
promotion/demotion). **But do not copy its allocator.** Trace what it actually
calls (`raw_malloc_device` -> `sycl::malloc_shared`) — that is shared,
CPU-migratable USM, exactly the allocator the prerequisite section above says
is wrong for a real device tier. For the KV host tier, use (or build the
equivalent of) a **pinned, non-migrating** host allocation — look for whatever
`malloc_host`-family primitive already exists in `laiath-kernels/src/gpu.rs`
(vs. the `malloc_shared`-family one `expert_host_pool.rs` uses) and use that
instead.

### State-machine extension

Add `Tier::HostResident` to the enum above. Work out the invariants yourself
(what must be true/empty on that variant, what it says about durability, what
it says about partial residency) by reading how the existing `OnDisk` variant's
invariants are documented in the same file, and apply the same rigor. Two
existing dimensions you'll need to decide how to extend:
- **KV** — one `Tier` field on `PrefixMeta`, as today.
- **GDN** — check how GDN residency is represented today (`grep -n
  "gdn_slot_ids\|gdn_disk_ids" laiath-cache/src/radix.rs`) before assuming it's
  a `Tier` variant too — it may not be.

### Restore seam

Find the existing NVMe-tier restore call sites (search `laiath-engine/src/
state.rs` for wherever a `Tier::OnDisk` entry is restored back to `Resident`
before a forward pass runs). The host tier's restore should reuse that same
seam — a cache hit must never require any new "copy before use" concept inside
the forward pass or scheduler; every restore is supposed to already happen
*before* the forward pass runs, synchronously, at match time.

### Eviction-policy wiring

The production reactive-eviction entry point is
`KVCacheCoordinator::alloc_n_with_evict` (`laiath-cache/src/cache.rs`) ->
`RadixTree::evict_one_lru_inline` (`radix.rs`). Trace how a demote candidate is
selected today (which function collects candidates, and what predicate it
filters on) before wiring in a host-tier demote path — a change that only adds
a new demote *function* without confirming the real reactive-pressure entry
point ever calls it is a common way to ship a host tier that looks correct in
an isolated test but never actually fires under real serving traffic. Prove
it fires under **real** pool pressure (see Acceptance criteria), not just a
direct unit-level call to whatever new function you add.

### Pin-mode selector

A **soft** pin primitive already exists: `RadixTree::pin_with_ttl` (grep for it
in `radix.rs`) and its HTTP entry point `POST /v1/admin/cache/pin`
(`laiath-api/src/handlers/cache_session.rs`, dispatched via
`RCacheControlVariant::PinSession` in `laiath-engine-abi/src/lib.rs` ->
`cache_session_verbs::pin_session`). Today it only ever admits
`entry.meta.tier != Tier::Resident` as a hard rejection (`PinOutcome::
NotResident`) — i.e. it is a **GPU-residency-only** guarantee, and there is
only one pin *state* (`PrefixMeta::PIN_GPU_RESIDENT`). You need to:

1. Widen what a pin actually protects: once the host tier exists, a pin should
   mean "protected from SSD eviction, resident somewhere in the fast
   hierarchy" — both `Resident` and `HostResident` should satisfy a (soft) pin;
   only a demotion to `OnDisk` (or delete) should be vetoed for it.
2. Add a **second, stricter** pin flavor that also vetoes the *device->host*
   demotion specifically (not just the host->disk one) — i.e. the entry may
   never leave `Tier::Resident` while this flavor is active. Decide for
   yourself how to represent "which flavor" (a new `PrefixMeta::pinned` state?
   a separate field? — think through the tradeoff: every existing pin-state
   copy/reset site would need to handle whatever you choose).
3. Thread a mode selector through the whole stack: the ABI variant, the
   `pin_session` HTTP request body, and `cache_session_verbs::pin_session`.
   Preserve exact backward compatibility for a request that doesn't specify a
   mode (must reproduce today's only behavior).
4. Give the hard pin its **own** budget knob, separate from whatever budget
   already governs the soft pin. Reasoning: a hard pin permanently walls off
   VRAM from the reactive-eviction pool for its entire TTL (a soft pin doesn't
   — it can still be relieved by moving to host RAM), so it is strictly higher
   starvation risk and deserves its own, more conservative, operator-set
   knob. It should default to **fail-closed** (every hard-pin request refused
   until an operator explicitly configures a non-zero value) — do not
   auto-derive it the way the existing soft-pin budget is auto-derived from a
   percentage of pool size.

## Debugging aid — 10 typical test scenarios (not an acceptance gate)

These are not the acceptance standard (see Acceptance criteria) — they're a
debugging aid to help localize a failure. Correctness is judged by an AI agent
reading the engine's behavior for each case against the expected outcome.

1. **Prerequisite check** — confirm (by reading the code, then confirming live)
   that a KV allocation on the discrete-GPU box is genuinely device-only
   memory, not shared/migratable USM.
2. **UMA no-op** — on an integrated-GPU box (or by temporarily forcing
   `PlatformKind::IntegratedUMA` in a test), confirm the host tier is never
   constructed and every existing radix/offload test still passes byte-for-byte
   unchanged.
3. **Real pressure reaches the host tier** — fill the device `BlockPool` via
   real allocations (not a direct call to whatever new demote function you
   add) until `alloc_n_with_evict` is forced to reactively evict, and confirm
   the evicted entry lands `Tier::HostResident`, not `OnDisk` and not deleted.
4. **Restore-then-hit round trip** — after (3), re-request the same prefix and
   confirm it's restored back to `Resident` and the output is byte-exact to
   what it would have been cold.
5. **Soft pin survives real pressure untouched (device or host, never SSD)** —
   pin an entry with the soft flavor, drive real pool pressure, and confirm it
   is never spilled to SSD (it may end up in either `Resident` or
   `HostResident` — both are correct).
6. **Hard pin survives real pressure, specifically never leaves VRAM** — pin an
   entry with the hard flavor, drive the *same* real pressure that (in
   scenario 3) demoted an unpinned entry to `HostResident`, and confirm the
   hard-pinned entry's tier is still exactly `Resident` afterward.
7. **Pin-at-start, pressure, replay** — the sharpest end-to-end version of (5)
   and (6): pin a prompt at the very start of a session (hard flavor for one
   session, soft flavor for another), drive substantial real, multi-session
   memory pressure (several concurrent sessions, many growing turns each,
   against a deliberately small pool), then **re-send the exact original
   prompt again** and confirm: the hard-pinned one is still served purely from
   device memory (no host-restore work of any kind should have ever been
   needed for it, at any point in the whole run); the soft-pinned one, if it
   was moved to host RAM at some point, is correctly and fully recalled via a
   real host->device restore (not a cache miss, not a cold recompute).
8. **Hard-pin budget fails closed by default** — a hard-pin request with no
   operator-configured budget must be refused, not silently accepted or
   silently downgraded to a soft pin.
9. **Backward compatibility** — an existing `POST /v1/admin/cache/pin` request
   that doesn't specify a pin-mode field at all must behave exactly as it did
   before this change.
10. **Explicit demote respects the hard/soft distinction** — whatever
    explicit (non-reactive) session-demote verb already exists
    (`POST /v1/admin/cache/demote`) must also refuse a hard-pinned entry and
    still allow a soft-pinned one through to the host tier.

## Acceptance criteria

- **Prerequisite verified or fixed**: KV pool allocations are confirmed
  device-only memory on the discrete-GPU box (not shared/migratable USM); if
  they weren't, that gap is fixed as part of this change.
- **The host tier is real, not just unit-tested in isolation**: scenario 3
  above passes via the actual production reactive-eviction call chain
  (`alloc_n_with_evict` -> whatever your real candidate-selection function is),
  not only via a direct call to a new demote function.
- **Both pin flavors are validated live, on the real discrete-GPU box, under
  genuine multi-session memory pressure — scenario 7 above is the bar,** not
  just confirming a `POST /v1/admin/cache/pin` call returns 200. Concretely:
  run a real multi-client load (several concurrent chat-completion sessions,
  each growing its own context over many turns) against a real, small device
  pool until real evictions demonstrably occur (check whatever cache-metrics
  admin endpoint already exists for an eviction counter), with one session
  hard-pinned and one soft-pinned from the start, then replay each session's
  original first prompt and confirm the tier-specific outcome in scenario 7.
  Do this with the engine's own tracing enabled at a level fine enough to see
  individual tier-transition events, and use those events (correlated against
  wall-clock request timestamps, not just an aggregate counter) as your actual
  evidence — a coincidental byte-size or same-second-timestamp ambiguity
  between two different sessions' events is not acceptable evidence;
  disambiguate before trusting a result.
- **`cargo test -p laiath-cache`** (and any other crate you touch) passes, run
  **at least twice** with identical results, with zero regressions to the
  pre-existing suite.
- **No behavior change on integrated/UMA GPU hardware** — every existing test
  that runs on that platform must remain byte-identical.
- Add at least one new **permanent, deterministic** regression test (not just
  a manual script) that exercises the "pin at start -> real multi-session
  pressure -> explicit demote (or real pressure) -> replay finds the correct
  tier for each pin flavor" scenario at whichever layer you can drive real
  pool pressure deterministically (a real `BlockPool` + real allocator calls,
  not mocked eviction).

## Scope

Focused cache-architecture fixture: add the host-RAM tier (dGPU-gated), wire it
into the real reactive-eviction path, then add the two-flavor pin-mode
selector on top of it end-to-end (ABI -> HTTP -> engine -> cache layer).

**Environment note (deliberate override of the default source-only rule):**
unlike standard harness-test issues, this task **requires a real discrete GPU**
to validate the live multi-session pressure scenario (scenario 7 / the
corresponding acceptance bullet above) — a CPU-only or integrated-GPU
environment cannot exercise the code path this issue is actually about.

- **Box**: `<user>@<lab-host>` (hostname `labbox-b`, Ubuntu, `xe` driver).
  `lspci` shows two Intel Arc Pro B70 (Battlemage) discrete GPUs — use only one
  card. User `usr` needs no `sudo` for GPU/Docker access. **This is a shared
  dev box** — check `docker ps -a` before starting, use a container name that
  won't collide with anyone else's session, and always `docker rm -f` your
  container when done.
- **Toolchain**: build inside the `laiath-oneapi-rust:2026.1-1.88.0-f49195093627`
  Docker image (has oneAPI 2026.1 + Rust 1.88.0 baked in). No native toolchain
  on the host itself.
- **Networking**: the corporate proxy (`http://proxy3.example.invalid:912`) is
  needed for anything reaching the public internet. `cargo` specifically may
  need a pre-seeded offline registry cache (`$HOME/.laiath-linux-build-cargo`)
  bind-mounted into the container — copy it in before building rather than
  assuming a bare `cargo build` will resolve every dependency from scratch.
- **Model weights**: `$LAIATH_MODEL_DIR` has real GGUFs (e.g. a Qwen3.8
  27B Q4_K_M checkpoint) — mount this into your container for the live
  validation run.
- **Build**: `cargo build -p laiath-engine --features sycl` rebuilds the
  dynamically-loaded engine cdylib — remember that `cargo build -p laiath-api`
  alone does **not** rebuild it, so a running server can silently keep using a
  stale `.so` if you forget this. GPU-touching unit tests are gated behind
  `LAIATH_TEST_GPU=1` and silently report `ok` (skip) without it.

<!-- Do NOT add "create a PR" here: the harness opens the draft PR from the
     COMMITTED diff automatically; the resolve run has no GitHub token by design. -->

