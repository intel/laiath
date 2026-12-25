---
type: arch_decision
---
# ADR: Per-Pin Memory-Tier Constraint (`PinMode::DeviceOnly` vs `FastHierarchy`)

**Status:** IMPLEMENTED (2026-09-21).
**Baseline:** `main` @ `a871b7bc2`.
**Builds on:** `docs/architecture/adr-host-kv-tier.md` (the 3-tier host-RAM cache
ADR, Waves 1-5 implemented 2026-09-18).

## 1. Problem

Per `adr-host-kv-tier.md` §5.3, a "pin" means *"protected from SSD eviction,
resident somewhere in the fast hierarchy."* `PrefixMeta::PIN_GPU_RESIDENT`
vetoes T3 (`HostResident -> OnDisk`) and every delete path via
`is_evictable()`/`is_pinned_at_all()`, but deliberately does **not** veto T1
(`Resident/Backed -> HostResident`) — `demote_leaf_kv_to_host_core` /
`demote_internal_kv_to_host_core` re-implement only the non-pin half of
`is_evictable()`'s predicate, explicitly skipping the pin check.

So a caller previously had no way to say "keep this in VRAM, never let it
leave to host RAM even under device-pool pressure." Every pin was a **soft
pin**. This ADR adds a **hard pin** (`PinMode::DeviceOnly`) alongside it.

## 2. Representation: a 4th `pinned` state, not a new field

`PrefixMeta::pinned` (`radix.rs`) is a 3-state `AtomicU32`
(`PIN_NONE=0`, `PIN_NO_DELETE=1` — unused, `PIN_GPU_RESIDENT=2`). Added:

```rust
pub const PIN_DEVICE_ONLY: u32 = 3;
```

Rejected alternative: a separate `AtomicBool device_only` field. Rejected
because every existing call site that stores/reads `pinned` would need a
second atomic kept in sync across the same entry-rewrite copy sites
(`copy_of`, the `pinned: AtomicU32::new(PrefixMeta::PIN_NONE)` reset sites) —
doubling the exact bug class `adr-host-kv-tier.md`'s F2 note already flags
("the pin state does not survive a demote") as the single most error-prone
part of this state. A single enum-like `AtomicU32` keeps "what kind of pin"
atomic.

Two new predicates on `PrefixMeta`:

```rust
pub fn is_device_only_pinned(&self) -> bool   // == PIN_DEVICE_ONLY only
pub fn is_pinned_at_all(&self) -> bool        // PIN_GPU_RESIDENT | PIN_DEVICE_ONLY
```

Every T3/delete-path veto that used to call `is_gpu_pinned()` (which now
names only the soft-pin flavor specifically) was switched to
`is_pinned_at_all()`, so a hard pin gets the same T3/delete protection a soft
pin always had. `is_gpu_pinned()` itself is unchanged and still used where
soft-pin-specific semantics matter (nowhere in production code after this
change — kept for the existing test suite's explicit soft-pin assertions,
which are intentionally byte-identical to pre-this-ADR behavior).

## 3. T1 veto (the actual new behavior)

`demote_leaf_kv_to_host_core` and `demote_internal_kv_to_host_core`
(`laiath-cache/src/radix.rs`) gained an explicit decline at the gather stage:

```rust
if entry.meta.is_device_only_pinned() {
    return None;   // caller falls through to demote_path_kv_to_disk,
                    // which now also declines via is_pinned_at_all()
}
```

plus a matching re-check under the write lock immediately before the entry
swap (mirroring the existing F-2/F-4 pattern), narrowing — not fully
closing — the window where a hard pin could land between the gather-stage
check and the swap: `pin_with_ttl_mode` stores `meta.pinned` without taking
this node's write lock, so a store racing the swap can still land on the
soon-to-be-orphaned old `Arc` and be lost (§8 G-3; same pre-existing,
honestly-documented racy-by-design shape as this file's own T3 F-2/F-4
comments).

Net effect: a hard-pinned entry declines T1 (new) and T3 (pre-existing veto,
now covering the new state too) — it never moves while pinned. No new
`DemoteOutcome`/inline-path variant was needed; the existing "`None` from the
host core ⇒ fall through to disk demote ⇒ disk demote's own pin veto fires"
chain already produces the right observable outcome
(`DemoteOutcome::Pinned`).

## 4. Pre-flight budget: separate cap, defaults to 0, CLI-settable

Reuses the existing `pinned_bytes`/`pin_budget_bytes` mechanism (every pin,
soft or hard, still charges the combined budget — unchanged), plus a
**second, independent** cap for hard pins specifically:

```rust
device_pinned_bytes: AtomicUsize,        // RadixTree field
device_pin_budget_bytes: AtomicUsize,    // RadixTree field, default 0
pub fn set_device_pin_budget_bytes(&self, budget: usize)
```

**`device_pin_budget_bytes` defaults to `0` — fail-closed**, same convention
as `pin_budget_bytes`: every `PinMode::DeviceOnly` request is rejected with
`OverBudget` until an operator opts in explicitly. Unlike `pin_budget_bytes`
(auto-derived by `cache_session_verbs::ensure_pin_budget` as 30 % of GPU KV pool
+ GPU GDN pool + host store bytes, `LAIATH_PIN_BUDGET_PCT`, shared with p=3
placement-hint pins; see `docs/features/kv-lifecycle-placement-hints.md`), this value is **never
auto-derived** and **is** user-facing: walling off VRAM from
`alloc_n_with_evict`'s reclaimable pool for an entry's entire pin TTL is an
operator decision with real starvation risk if misconfigured, not something
to default into.

**Operator control (`laiath-api`):**

```
--device-pin-budget-bytes <N>     # CLI flag, default 0
LAIATH_DEVICE_PIN_BUDGET_BYTES=N  # env var, explicit env wins over the CLI flag
```

mirroring the codebase's existing "CLI flag forwarded to env only when
non-zero, explicit env always wins" convention (same pattern as
`--pool-blocks` / `LAIATH_POOL_BLOCKS`). Read once, lazily, on the first
`pin_session` call via a one-shot latch
(`cache_session_verbs::ensure_device_pin_budget`, sibling of the existing
`ensure_pin_budget` latch).

A rejected `DeviceOnly` request never partially charges either budget: the
combined-budget check runs first (unchanged), then the device-only check —
both must pass, in that order, before either counter is incremented.

## 5. TTL: mandatory for both, no special-cased default

Reuses the exact same `ttl: Duration` parameter and `expire_pins` sweep —
deliberately not exempted or given a separate default, per the source ADR's
own TTL-mandatory rationale ("prevents an indefinite pin from becoming
permanent pressure"), which applies at least as strongly to a hard pin.
Expiry downgrades `PIN_DEVICE_ONLY -> PIN_NONE` and uncharges
`device_pinned_bytes` exactly like a soft pin's expiry uncharges
`pinned_bytes`. `unpin` does the same.

## 6. ABI / API surface

`RCacheControlVariant::PinSession` (`laiath-engine-abi`, ABI v0.24) gained a
field on the existing fixed-shape variant:

```rust
PinSession { handle: u64, ttl_ms: ROption<u64>, device_only: bool }
```

`false` reproduces pre-v0.24 behavior exactly. `laiath-api`'s
`POST /v1/admin/cache/pin` (available only with `--enable-admin`) request body gained `pin_mode: Option<String>`
(`"device_only"` | `"fast_hierarchy"`/omitted, default `fast_hierarchy`).
`cache_session_verbs::pin_session` threads a `PinMode` uniformly across every
path the session holds — a session cannot mix pin modes across its own paths
in one call.

## 7. Test coverage

`laiath-cache/tests/radix_pin_device_only_test.rs` (10 tests):
1. `device_only_pin_declines_on_hostresident_entry`
2. `fast_hierarchy_pin_allows_t1_device_only_pin_vetoes_t1` (contrast test —
   regression guard for the unchanged soft-pin behavior)
3. `device_only_budget_enforced_separately_from_combined_budget`
4. `device_only_pin_fails_closed_when_budget_unconfigured`
5. `device_only_pin_ttl_expiry_reverts_to_none_and_uncharges_device_budget`
6. `unpin_uncharges_device_budget`
7. `repin_upgrades_soft_pin_to_device_only_and_charges_device_budget` (§8 G-1)
8. `repin_upgrade_over_device_budget_is_refused_and_leaves_soft_pin_intact` (§8 G-1)
9. `device_only_pin_vetoes_t1_on_internal_node` (§8 gap — internal-node core)
10. `device_only_pin_accepts_backed_tier` (§8 G-2)

Plus: a round-trip test extension in
`laiath-engine-abi/tests/cache_control_v022.rs` for the new ABI field; an
engine-layer test (`cache_session_verbs::tests::
pin_session_device_only_pins_every_path_hard`) exercising `pin_session`'s
`PinMode::DeviceOnly` threading end-to-end through
`ensure_device_pin_budget`'s env-var read; and two HTTP-layer parsing tests
in `laiath-api/tests/cache_session_admin_endpoints_test.rs`
(`test_pin_session_device_only_mode_503_when_engine_not_loaded`,
`test_pin_session_unrecognized_pin_mode_503_not_400`).

Verified: `cargo test -p laiath-cache` **357/357** (347 pre-existing + 10
new), run twice with identical results, zero regressions.
`cargo test -p laiath-engine --lib` **40/40** in `cache_session_verbs`
(non-SYCL subset — this dev box has no `ocloc`/AOT toolchain; `--features
sycl` build/test requires the B70 box per a local handoff file (path omitted),
not exercised in this change). The `laiath-api` HTTP-layer tests are gated
`#[cfg(all(feature = "sycl", feature = "http"))]` and could not be built or
run on this box for the same reason — reviewed for syntactic/structural
consistency with the file's existing tests only, not executed.

## 8. Post-implementation audit findings and fixes (2026-09-21)

An independent `task-done-audit` pass found and this revision fixed:

- **G-1 (mandatory).** `pin_with_ttl_mode`'s refresh path used to
  unconditionally re-assert the EXISTING `PinRecord.mode`, so a `DeviceOnly`
  request against an already soft-pinned path returned `Refreshed` while
  silently leaving the entry soft-pinned (still T1-demotable) — the caller
  had no way to tell its request didn't take effect as asked. Fixed: refresh
  now always asserts the REQUESTED `mode`; an upgrade
  (`FastHierarchy -> DeviceOnly`) is charged against
  `device_pin_budget_bytes` (subject to `OverBudget`, exactly like a
  brand-new device-only pin) and a downgrade uncharges it. Computed as one
  before/after delta (`old_device_bytes` vs `new_device_bytes`), not as two
  independent adjustments, to avoid double-counting when a mode change and
  a `byte_size()` change land in the same call. Covered by
  `repin_upgrades_soft_pin_to_device_only_and_charges_device_budget` /
  `repin_upgrade_over_device_budget_is_refused_and_leaves_soft_pin_intact`.
- **G-2 (mandatory).** `pin_with_ttl_mode`'s tier gate for `DeviceOnly`
  originally accepted only `Tier::Resident`, rejecting `Tier::Backed` as
  `NotResident` even though `Backed` is device-resident too (live GPU copy
  + a durable disk copy) and the T1 cores already treat `Resident`/`Backed`
  identically as "has a GPU copy to keep". Fixed: `DeviceOnly` now accepts
  `Resident | Backed`. Covered by `device_only_pin_accepts_backed_tier`.
- **G-3 (mandatory, doc-only).** The T1 cores' write-lock re-check comments
  overclaimed "closing" the TOCTOU race against a hard pin landing
  concurrently with the entry swap. In fact `pin_with_ttl_mode` stores
  `meta.pinned` without taking the node's write lock, so the guarantee only
  NARROWS the window (mirroring this codebase's own pre-existing, honestly
  documented T3 F-2/F-4 racy-by-design pattern), it does not close it.
  Wording corrected in both `demote_leaf_kv_to_host_core` and
  `demote_internal_kv_to_host_core`'s write-lock re-check comments; no code
  change (closing it fully would need a stronger lock discipline this ADR
  does not propose).
- **G-4/G-5 (test-coverage gaps).** No test exercised the internal-node T1
  veto path, and the new `reset_device_pin_budget_latch_for_test` helper had
  no caller. Fixed by adding `device_only_pin_vetoes_t1_on_internal_node`
  (§7 item 9) and the engine-layer/HTTP-layer tests listed in §7.
- Stale doc comments corrected: `is_evictable`'s doc no longer claims to be
  "UNCHANGED" by this feature (it was edited — the pin predicate switched
  from `is_gpu_pinned()` to `is_pinned_at_all()`); `Tier::HostResident`'s
  INV-H5 doc now states the hard pin's opposite (never-compatible, not
  just-different) relationship to that tier.

**Not re-litigated (verified good by the audit, no action needed):** soft-pin
backward compatibility is preserved by construction (`is_pinned_at_all()` is
a strict superset of `is_gpu_pinned()`, and `PIN_DEVICE_ONLY` is unreachable
without explicit opt-in); `laiath-cache` layering stays clean (no
`HostBlobStore` awareness added); the ABI v0.24.0 bump follows the crate's
own documented convention; the pre-existing `abi_version_is_v022` test
failure is unrelated to this change (confirmed via `git stash` against
`HEAD` before any of this work).

## 9. Known pre-existing issue (not introduced by this change)

`laiath-engine-abi/tests/cache_control_v022.rs::abi_version_is_v022` asserts
`ENGINE_ABI_VERSION == "0.22.0"`, but the constant was already at `"0.23.0"`
before this ADR (confirmed failing on `main` @ `a871b7bc2` prior to any of
this work). This ADR bumped it further to `"0.24.0"`; the test remains
stale either way and was not touched, per "surgical changes" — it is not a
regression this change introduced.
