---
type: arch_decision
---

# Session-Aware Cache Lifecycle — §6 Open Questions, §7 Non-Goals & §8 Acceptance Tests

> Hub: [../session-aware-cache-lifecycle.md](../session-aware-cache-lifecycle.md)

## 6. Open questions

| # | Question | Options | Current recommendation | Blocking? |
|---|---|---|---|---|
| OQ-1 | Shared-prefix priority semantics | (a) max high-water + reset-to-Normal on release (lazy); (b) precise per-session refcounted buckets | **RESOLVED (Rev 2):** a per-node `u32` `session_ref` total, used as a *secondary* sort key, with `priority_high` as a max-high-water reset precisely when `session_ref` reaches 0. This is (a)'s cost with (b)'s tie-breaking. Mirrors SGLang's `(ref > 0, ref, base_priority)` ordering. | No longer blocking |
| OQ-2 | Is `demote_session` reversible? | (a) "degrade to at least X", idempotent, no reverse `promote_session`; (b) add `promote_session` | **RESOLVED (2026-09-07): (a), no `promote_session`.** User decision, supported by precedent — SGLang's `open_session`/`close_session` (`scheduler.py:5465`) is pure registration (marks nodes lock/no-evict-while-open); the actual KV load-back (`init_load_back`) is request-scheduling-triggered (`schedule_policy.py:1310`), never an explicit eager-promote call. SGLang has no pre-warm verb either. | No longer open |
| OQ-3 | Tunable placeholders | global pin budget `X%`; priority-immunity depth threshold; `min_residency_ticks` default (`eviction_policy.rs:121`, currently `0`, no env/config wiring); `session_ref_age_bonus` weights (KV vs GDN) | ship conservative placeholders, tuned later by A/B measurement | No — but each needs an owner post-implementation |
| OQ-4 | Does D5 break the D9 bit-for-bit gate? | (a) accept the order change; (b) flag-gate D5 | **RESOLVED (Rev 2), stronger than (b):** introduce `RawLruPolicy` (score = LRU age, byte-exact `min(ts)`, never returns `Protected`) as the **default** KV policy. D5 then becomes pure wiring and D9 keeps "bit-for-bit identical" with a single carve-out for the pre-existing tie nondeterminism (R-G). No flag needed. | No longer blocking |
| OQ-5 | `open_cache_session` wire protocol | (a) random opaque token / HMAC / monotonic+secret handle, unguessable by construction; (b) keep the handle plain (sequential `u64` or client-suppliable label) and treat cross-caller pin/demote/priority-raise as an accepted risk under the current no-auth trust model. | **RESOLVED (2026-09-16, corrected same day — see below), a variant of (a): server-random handle, no new dependency.** An earlier pass of this row (based on a flawed precedent read) claimed SGLang's `session_id` is "plain, client-choosable" and concluded LAIATH should match that by staying sequential. **That reading was wrong and has been corrected** (caught by `task-done-audit`, verified directly against `<sglang checkout>/python/sglang/srt/managers/tokenizer_control_mixin.py:914-915`): SGLang's *actual default* is `obj.session_id = uuid.uuid4().hex` — a server-generated 128-bit random value — whenever the client does not supply its own; a client MAY choose a weak id, but that is the client's own (self-inflicted) risk, not the server's default posture. Separately, `<vllm checkout>/docs/usage/security.md:598-606` explicitly requires cryptographically random identifiers "rather than sequential counters" for its analogous multi-tenant-shared-cache-key field (media `uuid`) — a second, real unguessability precedent this row previously missed. vLLM's `priority` field, cited earlier as supporting evidence, does not actually apply: it is a property of the caller's *own* request, not a cross-caller identifier, so it isn't analogous to `pin`/`demote`/`priority-raise` acting on *someone else's* session. **Corrected conclusion:** LAIATH should match SGLang's actual default (server-random), not its rarely-exercised client-override path. `CacheSessionHandle` generation is upgraded from `AtomicU64::new(1)` sequential to a process-random-seeded scheme (`blake3`-keyed hash of a startup-time random seed + monotonic counter — no new crate dependency, `blake3` is already a workspace dep) in `laiath-engine/src/cache_session.rs`. This still does not require full authentication/authorization infrastructure (neither reference engine *authorizes* the equivalent verb by anything other than possession-of-identifier), so the broader "no auth in `laiath-api`" trust-model acceptance from the withdrawn (b)-reasoning still holds for the *authorization* half of this question — only the *generation* half was wrong. See `authoritative-architecture.md` §7 gap `G-NEW-AA` for the corrected write-up. This unblocks C5/C6. | No longer blocking |
| OQ-6 | GDN sampling window size (D4) | fixed constant vs fraction of chain length | **RESOLVED (Rev 2):** fixed constant, **default `W = 1`** — the only value that is behaviour-neutral against today's head-of-chain pick. Larger values are a tuning exercise under OQ-3. | No |
| OQ-9 | SWA alignment with the GDN precedent | (a) full alignment (index + storage + eviction); (b) index only; (c) leave out-of-band | **RESOLVED (Rev 2) as (b)** — see §3.7. Index into radix unconditionally; storage stays in the stager/NVMe; capacity gets an independent platform-aware byte budget, because a host cache creates no device-pool pressure on any supported topology (§2.5). | No — but D15 is gated on accepting this |
| OQ-10 | Is F-2 live or masked? | Depends on which write wins the matched node's `kv_disk_id` (per-boundary `KvSwaWindow` vs terminal FA-full `KvObject`). Static reading cannot decide. | **RESOLVED and FIXED (2026-09-07).** F-2 was live — root cause confirmed by instrumentation: the disk id was resolved from the matched (deep) entry, not the reuse boundary node. Fixed via `radix.rs:3091`/`state.rs:1654-1712`; verified 2/2. See §3.7.1 F-6. | No longer open |
| OQ-11 | The B70 profile's "<2050 tokens ⇒ zero radix benefit" claim | The cited `sliding_window=2048` belongs to the **DFlash2 draft**, not to Qwen3.8-27B (§2.6), so the stated mechanism does not obviously follow | Verify or correct the `_comment` in `profiles/qwen38-27b-dflash2-*.json`; it currently shapes hit-rate expectations for a shipped profile | No — but it is user-visible documentation that may be wrong |
| OQ-7 | Cross-instance session affinity | per-process in-memory registry loses priority/pin when a session's later request lands on another engine process | accept as documented known limitation | No — explicitly out of scope |
| OQ-8 | Doc location | `docs/architecture/` (as filed) vs `docs/features/` (where all other per-feature designs live; `docs/architecture/` currently holds only `authoritative-architecture.md`) | **RESOLVED (2026-09-07): stays in `docs/architecture/`.** User decision; no move. | No longer open |

---

## 7. Non-goals restated (review anchors)

If any of the following appears in the implementation diff, the change has left
scope and should be rejected:

1. A storage path that reaches KV/GDN state **without** going through
   `RadixTree` (§3.3 invariant; the v0.7 `TieredCacheManager` deletion).
2. A `SessionId` (or equivalent) type in `laiath-cache`'s public API (D9).
3. A `BlockId`/`GdnSlotId`/`DiskId` inside `SessionEntry` (D9).
4. More than one new `mamba_lru` chain (D4).
5. A lock inside a per-component slot (D11).
6. A hardcoded per-layer-kind cardinality, or a new `ComponentType` enum (D10's
   surviving half; note `LayerType::COUNT` itself is now obsolete — see §3.6).
7. An unbounded (TTL-less) pin API (D2).
8. Any `HostBackingStore` construction on iGPU/UMA hardware (out of scope).
9. **(Amended Rev 2)** Any merge of SWA storage into `BlockPool`, or any wiring
   of SWA window capacity into radix's device-pressure eviction policy (§3.7
   "Never" + Stage 2). The narrower Rev 1 form — "any change to
   `SwaWindowStager`" — is withdrawn: D15 changes its index and Stage 2 changes
   its capacity rule, both deliberately. `scheduler.rs` (D13) is still untouched.
10. More than one new ABI prefix field (D14).
11. **(New Rev 2)** Any claim that this feature governs "the KV working set"
    without qualification. On Gemma 4 it governs ~9% of the KV bytes (§2.6); the
    SWA ring is out of its reach by construction.

---

## 8. Acceptance test matrix

**Baseline state (2026-09-07).** An inventory of existing nightly WL/perf
coverage across the three supported models found real, pre-existing gaps that
this feature's implementation would otherwise land against with no safety net:
Gemma 4 has **no nightly WL profile at all** (only single-concurrency,
per-bucket-cold-restart Perf profiles); the byte-level SWA-correctness harness
(`gate_1063.py`) and the partial-depth NVMe-offload harness
(`oq10_repeat_probe.py`, the one that reproduced D16/F-6) are both **dev-only**;
almost the entire Qwen3.8-27B/DFlash2 WL suite (WL01-07, WL11, WL15, WL16) is
`suite=['none']` (on-demand, not nightly); Qwen3.8-27B has **zero** GDN-offload
test coverage despite GDN being 75% of its layers; DSpark has **zero** test
coverage of any kind. **Qwen3.6-35B-A3B** is the one model with real nightly
WL coverage (`Q4_K_M`, `Q4_K_M-RADIX-MTP*` families are `suite=Nightly` in
the CI case catalog, including concurrent/prefix-sharing/offload
variants) — it is the baseline the other two are missing relative to, not an
unchecked model. None of this is caused by this feature — it is inherited
— but Wave B/C wire eviction-policy and session-layer logic directly into the
paths these gaps sit on, so it must be closed incrementally *as part of* this
work, not deferred again.

### 8.1 Design principles

1. **Reuse and promote before writing new.** Most "new" tests below are
   existing dev-only/on-demand scripts (`gate_1063.py`, `oq10_repeat_probe.py`,
   the Qwen3.8 DFlash2 WL suite) gaining CI wiring, not new logic.
2. **Test by mechanism, not by model.** Eviction-policy wiring, priority
   ordering, and TTL/budget accounting run in `laiath-cache`, below the
   model-specific tensor layer. Each is proven **once per distinct pool type**
   (SWA-pool / GDN-pool / KV-radix-pool), not once per model. The one place
   that genuinely needs a per-model pass is §8.6 (P5) — the wire protocol
   itself, because that *is* the model-specific integration point.
3. **Tier by cost.** T1 = Rust unit, no GPU, seconds. T2 = single-GPU e2e,
   small prompt. T3 = concurrent/soak — none is added by this plan; every T3
   need is met by layering the new verbs onto an **existing** concurrent
   profile that actually goes through radix. For Qwen3.8 this means the
   `--dflash2-radix` opt-in family specifically (`Q4_K_M-PERF-QWEN38-27B-
   DFLASH2-CB4-RADIX.json`, already `suite=Nightly`) — **not** a plain
   DFlash2 sweep profile: `dflash2_radix_active()` is checked throughout
   `run_dflash2_speculative_qwen_inner` (`state.rs:5433-5999,9987,10108,10778`)
   only when `--dflash2-radix` is passed, and `test_perf_sweep.py:1063`'s
   `radix_capable=False` documents that the *default* (no-flag) DFlash2 path
   bypasses radix entirely (ADR-009 MVP scope) — that distinction is
   per-flag, not per-model, so "DFlash2 has no radix integration" is only
   true of the default configuration, not of Qwen3.8/DFlash2 generally.
4. **D9 is the one gate that runs continuously**, not once per phase. It
   starts at Wave A and stays wired through to ship.
5. **Explicitly deferred, tracked separately, not blocking this feature:**
   DSpark test coverage (genuinely no radix integration on that path, unlike
   DFlash2), TurboQuant × new-verb combinations, any new soak/long-run
   profile.

### 8.2 D16 (SWA reuse-track fixes — independent of A–D, land first)

| Test | What it actually protects against | Model | Tier | New / promote |
|---|---|---|---|---|
| `gate_1063.py` in CI | Radix reports a hit, but the bytes served are wrong (the F-2/F-6 failure shape: a flag says "correct," content isn't). Today only a Rust unit test (`radix.rs:4738`) covers the node-lookup step; nothing covers the full restore path end to end. | Gemma4 | T2 | Promote |
| `oq10_repeat_probe.py` core assertion (`radix_hit` ∧ `matched` ∧ `SAME`) fixed into a permanent regression case | Partial-depth (non-full-prompt) reuse breaking silently — this is the exact path D15 rewires next; if this isn't locked down first, D15 has no floor to build on. | Gemma4 | T2 | Promote |
| F-1 fix: no new correctness test yet (deferred to §8.3 — the capability doesn't exist until D15) | — | — | — | — |
| F-3/F-4/F-5: before/after perf-sweep comparison only | These are waste, not correctness, bugs — the risk is throughput regression from later phases eating into the savings, not wrong output. A new correctness assertion would test something that was never broken. | Gemma4 | perf-sweep (existing) | Reuse |

### 8.3 Wave A (D7 `PrefixMeta` consolidation, D1 `pinned` 3-state) — behaviour-neutral by design

> **As-built note (2026-09-07):** the model-level "D9 no-op regression" row
> below, as originally written, was **not run** — no all-3-model
> byte-identity/perf baseline comparison was performed for Wave A. What
> actually ran and gated both commits (`6818069af`, `74a2866cd`) was the
> weaker but still exact `laiath-cache` test-name-set oracle: full
> `cargo test -p laiath-cache` before any edit (195 tests), diffed against
> the same command after each commit, requiring byte-identical pass/fail
> sets (empty diff after D7; exactly one new passing test, zero regressions,
> after D1 — both reproduced 2x). This is sufficient to catch a structural
> refactor drift (D7) and to prove D1's new test is decision-locked, but it
> cannot catch a numeric/ordering drift in real model eviction behavior that
> happens to leave the Rust test *set* unchanged. The full model-level gate
> below is accepted as **deferred to Wave D** (§8.7 already schedules D9 as
> a permanent nightly gate) rather than re-litigated per wave; flagged here
> so this row isn't mistaken for "done" by a later reader.

| Test | What it actually protects against | Model | Tier | New / promote |
|---|---|---|---|---|
| D9 no-op regression | The refactor is *declared* behaviour-neutral; this is what proves it, by re-running each model's existing baseline (byte-identity / perf numbers) before and after and requiring an exact match. Catches drift introduced while laying the groundwork, before it propagates into every later phase and becomes unattributable. | All 3 (reuse each model's existing baseline) | reuse existing | Deferred to Wave D (§8.7) — Wave A used the `laiath-cache` test-name-set oracle instead, see note above |
| `pinned` 3-state unit test | The known lossy `!= 0 → bool` collapse at `radix.rs:3393` — proves `NoDelete` is not silently treated as `GpuResident` (or vice versa) by this exact refactor. | n/a (pure `laiath-cache` logic) | T1 | New — landed as `pinned_three_state_no_delete_demotes_gpu_resident_vetoes` in `radix_tree_test.rs` |

### 8.4 D15 (SWA window index into radix) — highest-risk phase, touches the reuse mechanism directly

| Test | What it actually protects against | Model | Tier | New / promote |
|---|---|---|---|---|
| `gate_1063.py` + `oq10_repeat_probe.py`, re-run | Confirms indexing SWA into radix didn't reopen F-2/F-6 (already-fixed correctness) while moving the storage's *addressing* scheme. | Gemma4 | T2 | Reuse (from §8.2) |
| Multi-boundary / cross-turn reuse assertion — **new capability, couldn't be tested before D15 existed** | D15 is what's supposed to fix F-1 (today only the *deepest* boundary is ever tried). This proves reuse actually works from an arbitrary, non-deepest boundary — not that it merely still runs without crashing while silently staying deepest-only. | Gemma4 | T2 | New |
| SWA-node eviction/reclaim unit test | Once SWA is indexed into radix, its lifecycle changes from "owned by the session, freed only on `Drop`" to "evictable by the pool's LRU at any time." This is the biggest correctness risk in the phase: proves an evicted SWA index entry doesn't leave a dangling reference or double-free the underlying disk/host object. | n/a (pure `laiath-cache` logic, modeled on `pool_pressure_reactive_evict_test.rs`) | T1 | New |

### 8.5 Wave B (D5 `EvictionPolicy` wiring, D12 priority-not-no-op, D4/D2 pin/budget)

| Test | What it actually protects against | Model | Tier | New / promote |
|---|---|---|---|---|
| D5: non-default `EvictionPolicy` changes `pick_lru_path`'s pick | The wiring existing on paper but never actually being consulted — today `pick_lru_path` compares raw timestamps and ignores the injected policy entirely; this is the literal difference between "the interface is called" and "the interface changes behavior." | n/a (KV-radix-pool logic only, model-independent) | T1 | New |
| D12: priority changes at least one node's eviction outcome | `priority` being written and stored but never actually consulted by any eviction decision — a field that exists but is a no-op is the specific failure this feature must not ship. | n/a | T1 | New |
| D2: TTL expiry unit test | A pin that never expires (resource leak the design explicitly forbids — "no unbounded-pin API"). | n/a | T1 | New |
| D2/D4: over-budget **pin** rejected, one T2 smoke per pin-eligible pool type — **KV-radix-pool** and **GDN-pool** only (Gemma4/either GDN model respectively) | Budget accounting failing open — a rejected-should-be pin instead silently over-committing. One smoke per pool type is enough because the accounting code path is identical across models of the same pool type; the difference is only the numeric budget, not the logic. **SWA is not in scope for this row**: `pin_session`'s TTL/budget primitive lives on `PrefixEntry` (D2), and the SWA ring is never a `PrefixEntry` — §2.6/§3.7 Stage 2 keep it out of radix and out of the pin mechanism entirely, so there is no pin-budget path on the ring for this test to exercise. | 1 model per pool type, KV+GDN only | T2 | New (2 smokes) |
| §3.7 Stage 2: SWA byte-budget pre-flight check on UMA | The distinct mechanism that actually governs SWA capacity: an over-commit on UMA hardware **succeeds and silently corrupts** adjacent allocations rather than failing (§2.5 consequence 2, `weights.rs:4797-4801`) — so this must be a pre-flight *rejection*, proven directly, not inferred from the KV/GDN pin tests above which exercise a different code path. | Gemma4, UMA config | T2 | New |

### 8.6 Wave C (D8 `SessionRegistry`, D3 handle capability, D14 ABI, `laiath-api`) — the new verb surface

| Test | What it actually protects against | Model | Tier | New / promote |
|---|---|---|---|---|
| Per-model verb walkthrough: `open_cache_session` → `pin_session` → `demote_session` → `release_session` | This is the one place a per-model pass is actually required: it proves the wire protocol and the verb→primitive translation work correctly against each model's *specific* underlying pool — does `demote_session` actually spill GDN state on Qwen3.6/Qwen3.8, and does it actually demote the radix-governed FA/KV entries on Gemma4? **Gemma4's expected outcome is the inverse of a naive reading**: per non-goal #11 (§7) and §2.6, the SWA ring must be *provably untouched* by every verb in this walkthrough — the assertion is "ring byte count before == ring byte count after," not "the ring degraded." A walkthrough that shows the ring shrinking on `demote_session` is a design violation, not a pass. Wave B proved the pool-internal logic once per pool type; this proves the verb-to-pool translation, which is model-specific by construction. | All 3 (Qwen3.6, Qwen3.8-MTP, Gemma4), one walkthrough each | T2 | New (3 tests) |
| D8 guard: a plain `/v1/chat/completions` request creates zero `SessionRegistry` entries | The per-request UUID request-log fallback (`handler.rs:194-196`) accidentally being treated as a real session — this would silently turn every anonymous request into a tracked, TTL-swept "session," defeating the "no handle ⇒ no management plane, behavior is exactly today's" invariant in §1.1. | n/a | T1 | New |
| Priority-driven eviction ordering under real concurrent load | Proves Wave B's single-request-scoped proof (§8.5) still holds once real scheduling races are in play — concurrency can expose ordering bugs a serial unit test structurally cannot. Reuses each model's own existing concurrent profile that goes through radix (Qwen3.6 `*-CONCURRENT*`; Qwen3.8 the `--dflash2-radix` **CB4-RADIX** profile, `Q4_K_M-PERF-QWEN38-27B-DFLASH2-CB4-RADIX.json` — already `suite=Nightly`, N=4 concurrent, and genuinely radix-integrated per §8.1(3); a plain/default DFlash2 profile would not work here) with the new verbs layered on top; no new profile is created. | Qwen3.6 + Qwen3.8/DFlash2-radix (Gemma4 has no concurrent CI profile at all — tracked as the pre-existing gap noted in the §8 baseline, not solved by this row) | reuse existing (T2/T3) | Reuse |

### 8.7 Wave D (D9 finalized as a nightly gate, D6/D13 docs)

| Test | What it actually protects against | Model | Tier | New / promote |
|---|---|---|---|---|
| D9 wired as a **permanent nightly gate** (not a one-time check) | Any later, unrelated commit quietly changing the "verbs absent ⇒ behavior identical to today" default path, at any point after ship — this is the only test in the whole matrix designed to catch regressions introduced *after* this feature is done, not during its development. | All 3 | reuse existing baselines | Wire into nightly (not new logic) |
| Confirm §8.2's promotions (`gate_1063.py`, `oq10_repeat_probe.py`) are actually nightly, not merely "ran once" | Closes the loop on the D16 checklist item ("put `gate_1063.py` in CI") — a test that was promoted but never actually scheduled provides no ongoing protection. | Gemma4 | CI config check | Verify |

### 8.8 Summary

New tests: **6 T1 unit** (`pinned` 3-state, `EvictionPolicy` injection, priority-not-no-op, TTL expiry, SWA-node eviction/reclaim, `SessionRegistry` UUID guard) + **7 T2 e2e** (1× F-1 multi-boundary, 3× per-model verb walkthrough, 2× KV/GDN pin-budget smoke, 1× SWA byte-budget pre-flight check — see §8.5 for why pin-budget is 2 pool types not 3). Everything else is either promoting an existing dev-only script into CI or layering onto an existing profile — no new soak/concurrent profile is created anywhere in this plan. Explicitly out of scope: DSpark coverage (genuinely no radix integration, no opt-in flag — see §8.1(5)), TurboQuant × new-verb combinations (both tracked as separate, non-blocking gaps). Qwen3.8's default (non-`--dflash2-radix`) DFlash2 path is likewise out of scope for the same reason; the `--dflash2-radix` CB4-RADIX configuration (§8.6) is genuinely radix-integrated and is in scope.

### 8.9 Implementation status snapshot (2026-09-15 — re-verify before trusting if this doc keeps aging)

**Landed:** D16 F-6/F-2 (2026-09-07); Wave A D7+D1 (2026-09-07, `6818069af`/`74a2866cd`); Wave B D2/D4/D5/D12 (2026-09-08, `3bbbd752e`/`08a56d3d4`/`1c8881495`/`26bed0d2f`); Wave C D8 registry core (`77a02dec3`), on-demand demote primitive (`a39fdf673`), C3-pre (`fb1d2ce7d`), C3 verb translation (`be7f73911`), C4 request-path wiring (`9d13bcff7`) — 2026-09-08 through 2026-09-10; **D9's three hard acceptance gates + D8's two checklist guards + the `ensure_demote_worker` ordering fix — all landed 2026-09-15** (commit `bda215dd5`; see the D8/D9 checklists above for the exact test names, and the `arch-gates` CI job that ran them (GitHub workflow `rust-ci.yml`, removed 2026-11-27)); **C5 (D14 ABI) + C6 (`laiath-api` admin endpoints) + D16 F-1/F-3/F-4 + D15a (SWA window index, inert schema/index stage) — all landed 2026-09-16**, see the respective sections/checklists above for evidence.

**NOT landed, in priority order a reader should act on:**
1. **C5 (D14 ABI) and C6 (`laiath-api` admin endpoints) — both DONE (2026-09-16).** OQ-5 is resolved (server-random handle, matching SGLang's actual default behavior); see the `laiath-api` subsection above for C6's full write-up, including a pre-existing, unrelated test-suite compile breakage discovered (not fixed) while verifying it.
2. **D6/D13/docs — ALL DONE (2026-09-16)**, see the "D6 / D13 / docs" section above for the checklist and evidence.
3. **D15/D16 — independent tracks, explicitly off Wave C's critical path per this doc's own §1.1/§5 framing.** D16 F-1/F-3/F-4 **DONE (2026-09-16)**, F-6/F-2 landed earlier (2026-09-07), F-5 not started (superseded by D15 Stage 2's byte budget, see F-5's own note). D15a (the inert schema/index addition — `PrefixEntry.swa_window_ids`, `SwaWindowId`, `swa_window_id_at`/`swa_window_boundaries` APIs, 8 carry/drop judgment sites) **DONE (2026-09-16)**, see the D15 checklist above; D15b (flipping existing readers to consult the new index) explicitly **DEFERRED**, blocked on the `reinsert_ondisk`/object-kind-after-restart gap described there.
4. **G-NEW-N's residual items (a)–(d) in `authoritative-architecture.md`'s gaps table** — **RESOLVED for (a)/(c), (b) already resolved by G-NEW-O, (d) deferred with rationale, all 2026-09-16.** (a): confirmed-safe-by-existing-invariant (the `ENGINE_STATE: OnceLock<Arc<EngineState>>` singleton in `laiath-engine/src/state.rs` genuinely rejects a second `engine_init` with a different model, so the worker's single-`Arc<RadixTree>` binding is not a live risk). (c): fixed — `run_demote_queue_once` now feeds process-global cumulative counters (`background_demote_demoted_total()`/`background_demote_refused_total()`) and emits its refusal log under the same event name `drain_pending_cleanup`'s ref-leak-signal warn uses, closing the "worker refusals are structurally invisible to `DrainReport`" gap. (d): still open, DEFERRED — not attempted. Reason (i) as originally stated ("unbuildable/unverifiable without an oneAPI toolchain") is now STALE: this sandbox has a working oneAPI install and `--features sycl` builds/tests cleanly (see the D8 STATUS row above for the correction), so lack of toolchain no longer blocks *attempting* item (d). Reason (ii) stands on its own and is the actual reason this remains deferred: moving to unconditional engine-construction time would revert the 2026-09-15 ordering fix's whole benefit (no worker thread parked when no real session ever attaches, true of every process today pre-C5) — a real design trade-off, not a tooling gap, and the trigger to revisit it is still C5 giving a real caller, not toolchain availability. See the `authoritative-architecture.md` row for full evidence/line citations.

**Related but tracked separately, in `authoritative-architecture.md`'s §7 gaps table, not in this doc's own checklists:** G-NEW-N (background demote worker, 4 residual items — **as of 2026-09-16: (a) confirmed-safe-by-existing-invariant, (b) resolved by G-NEW-O, (c) fixed via cumulative counters + aligned log event, (d) deferred with rationale (would revert the 2026-09-15 ordering fix's benefit — a design trade-off, not a toolchain gap; see the D8 STATUS row above for the correction that this sandbox does have a working oneAPI toolchain)** — none of these block C5, and (d) is the only one still open, tracked to be revisited when C5 gives a real caller), G-NEW-O (a process-global flag race on concurrent KV-spill hook invocations — **fixed 2026-09-16**, see that row), G-NEW-P (a caveat that resource-release paths don't wait on an in-flight zero-copy spill — **fixed 2026-09-16**: the true count was 5 paths not 3, and the failure mode was worse than originally stated (silent CRC-valid-wrong-content corruption, not merely "no correctness gap today" as the row first claimed); see that row), G-NEW-S (a truncated-NODR-ladder orphaned-disk-object gap, bounded/non-correctness — **partially fixed 2026-09-16**: its deterministic source, `strip_gdn_from_node` rewriting `gdn_disk_ids` without firing `fire_manifest_node`, is closed; only the NODR append-order race remains open, see that row). None of these block D9/C5/C6 directly, but G-NEW-N's own text explicitly ties it to C5's timing.
