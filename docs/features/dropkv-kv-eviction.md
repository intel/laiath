---
feature_id: dropkv-kv-eviction
feature_name: DropKV opt-in KV eviction for Qwen3.8-27B and Qwen3.6-35B-A3B decode (per-(FA layer, KV head) sets, --dropkv-budget)
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: DropKV KV eviction

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
`state.rs` = `laiath-engine/src/state.rs`; `gate.rs` = `laiath-engine/src/dropkv_gate.rs`;
`host.rs` = `laiath-cache/src/dropkv.rs`; `round.rs` = `laiath-engine-base/src/model/dropkv_round.rs`;
`ring` = `DropKvRing` in `laiath-engine-base/src/model/session_cache.rs`;
`kernels.cpp` = `laiath-kernels/sycl/dropkv_kernels.cpp`.

## 1. Summary

Status: IMPLEMENTED, opt-in, default off.

- DropKV shrinks the full-attention (FA) KV of ONE running request to a fixed token budget. It is a lossy
  approximation: tokens outside the kept set are physically overwritten and never attended again.
- Budget `B = max(64, ceil(ratio x prompt_len))`, fixed at admission from the prompt length (`host.rs`,
  `state.rs`). A prompt with `prompt_len <= B` never evicts and gets no DropKV state at all, even if it
  later generates far past `B` (`host.rs`, `state.rs`). The budget is not recomputed as output grows.
- One round = score every cached token per (FA layer, KV head) with a window of the last <= 8 (query, attention
  output) pairs, max-pool the scores, keep the top `new_len` tokens per set, move kept rows from above `new_len`
  into the holes below it, truncate position and block tables, free the tail blocks. Rounds run once at prefill
  end and then every 8 committed decode tokens (`gate.rs`).
- GDN (linear-attention) layers are untouched. Only FA layers carry the growing KV that is evicted.
- Startup rejects every other configuration (section 4). Scope is qwen35-family only, `--max-concurrent 1` only,
  bf16 KV only.
- Decode gain is bounded by the FA share of per-token bytes; UNVERIFIED: no committed benchmark artifact for any
  speed or accuracy figure exists any more (section 8).

## 2. Scope

| Item | Value | Evidence |
|---|---|---|
| Archs | qwen35 dense (Qwen3.8-27B) and qwen35moe (Qwen3.6-35B-A3B); everything else `reason=arch` | `gate.rs`, `state.rs` |
| Decode paths | AR (no spec), Qwen MTP head on the scheduler path (embedded or external `--mtp-gguf`), DFlash2 draft alone (dense only) | `gate.rs` |
| Layers | FA layers only; an SWA rank is refused inside the round | `round.rs` |
| KV dtype | bf16 paged only (`LAIATH_KV_FORMAT` empty or `bf16`) | `gate.rs` |
| Concurrency | `max_concurrent <= 1` | `gate.rs` |
| Head dim | 256 only (kernel contract) | `kernels.cpp` |
| Sessions | per request; state lives on `RequestSlot.dropkv` | `state.rs` |

## 3. Mechanism

### 3.1 Window tap

Per FA rank the `ring` holds the last 8 rows of two f32 `[8, n_heads*head_dim]` buffers: `q` (post-norm, post-RoPE
SDP input) and `a` (SDP output before the gate) (`session_cache.rs`). `enable_dropkv_ring` is called
when a request is created with `slot.dropkv.is_some()` (`state.rs`). Taps:

| Phase | Site | Behaviour |
|---|---|---|
| prefill (each chunk) | `forward/qwen/prefill.rs` | `push_rows` of the chunk's rows; the ring keeps the newest 8 offered rows (`DropKvRingIdx::offer`, `session_cache.rs`) |
| AR decode | `forward/qwen/decode.rs` | pushes the single row live |
| MTP verify, m >= 2 rows | `forward/qwen/verify.rs` | `stage_rows` into a staging buffer (max 9 rows), then `commit_staged(accepted + 1)` pushes only the committed rows (`state.rs`); rejected draft rows never enter the window |
| DFlash2 batched verify | `forward/qwen/verify.rs` | per-session `stage_rows`; `commit_staged(n)` in `state.rs` |
| aborted verify | `dropkv_discard_staged` | drops staged rows (`state.rs`, called) |

### 3.2 Scoring (KD1, `laiath_dropkv_score_paged_bf16`, `kernels.cpp`)

Per FA layer, per KV head `g`, per cached token `j`:
`score[g][j] = sum over the head's query heads h and window rows t visible to j of r(t,h,j)^2 * ||a(t,h) - v_j(g)||^2`
with `p = softmax_j(scale * q . k_j)`, `r = p / max(1 - p, 1e-6)` (`kernels.cpp`). `1 - p` is formed without
cancellation (`kernels.cpp`). Three launches (stats, merge, score), no atomics, fixed reduction order
(`kernels.cpp`). Limits: `head_dim == 256`, `n_heads % n_kv == 0`, `(n_heads/n_kv) * w <= 64`,
`kv_len >= w`; out-of-contract shapes return < 0. Scores are copied D2H per rank (`round.rs`).

### 3.3 Selection (host, `plan_eviction`, `host.rs`)

One set per (FA rank, KV head): `set = rank * n_kv + g`. For each set, in logical-token order:
1. NaN scores become `-inf`; MaxPool1D with kernel `POOL_KAPPA = 11`, stride 1, edge-clamped (`host.rs`).
2. Protect (score = +inf): the radix-matched prefix `protected_prefix` (physical == logical, never moved) and the
   last `window = 8` logical tokens (`host.rs`).
3. Keep the top `new_len` by (score desc, logical position desc), so ties evict the lower logical index first
   (`host.rs`).
4. `new_len = budget.max(protected_count).min(kv_len)` (`host.rs`); all sets share `new_len`, so a single block
   table and a single `session.pos` serve every layer and head.

### 3.4 Hole filling (KD2, `laiath_kv_move_tokens_paged_bf16`, `kernels.cpp`)

Kept tokens that sit at physical index `>= new_len` are moved into the evicted slots `< new_len`, as `(kv_head, src,
dst)` triples per rank (`host.rs`, `round.rs`). The host validates src/dst ranges and distinctness before
the first H2D (`kd2_triples`); the kernel skips invalid entries. Order within the kept set is not preserved, which is
valid for decode SDP at `seq_q = 1` (a set operation over keys stored post-RoPE).

### 3.5 Commit and bookkeeping (`dropkv_round`, `round.rs`)

Order: validate buffers and ring -> KD1 per rank -> `plan_eviction` (returns `None` when nothing is evicted) ->
`kd2_triples` for every rank (and the MTP triples) -> inside `commit_after_device`: KD2 per rank, one `gpu.sync()` and
`gpu.has_fault()` check; only on success `apply_plan` updates host state and `release_tail_blocks` truncates all FA
block tables (and the MTP table) to `blocks_after` and frees each distinct tail block id once (`round.rs`) ->
re-upload device block-table mirrors -> `ring.reset()` -> print `DROPKV_EVICT` and `DROPKV_ROUND`.

`apply_plan` (`host.rs`): `session.pos -= evicted`, `session.mrope_position_delta += evicted`, so the RoPE
position `pos + mrope_position_delta` of the next token is unchanged; `rounds += 1`, `steps_since_round = 0`.
Freed blocks return to the `KVCacheCoordinator` pool free list; the device KV tensors are not reallocated, so
`blocks_freed` is pool capacity, not released device memory.

### 3.6 Round schedule (`dropkv_round_for_slot`, `state.rs`)

- Prefill: one round at prefill end for AR (`state.rs`) and at the MTP prefill-seed site for MTP
  (`dropkv_mtp_round`, `state.rs`); DFlash2 at `state.rs`. Due when `kv_len > budget`.
  `protected_prefix = min(prompt_len, round_up(max(radix_snap_pos, radix_kv_matched_tokens), 64))` is set just before
  the round (`state.rs`, `gate.rs`).
- Decode: `steps_since_round += committed` (1 per AR step, `accepted + 1` per MTP verify); due when
  `steps_since_round >= 8` and `kv_len >= budget + 8` (`gate.rs`). In steady state each decode round evicts 8.
  AR call sites: `state.rs`.
- MTP and DFlash2 rounds run only at a cycle boundary (`ReadyToDraft`); any other phase is an error and the request
  ends with finish_reason Error (`gate.rs`, `state.rs`).
- Any Err in a round fails the request and is not retried: a move-phase error can leave K/V partly moved.
  A latched device fault triggers `recover_device_after_fault` (`state.rs`).

### 3.7 MTP head KV (`mtp_moves`, `round.rs`; `dropkv_mtp_round`, `state.rs`)

The MTP head KV is evicted in lockstep: head `g` follows the keep decisions of the LAST FA rank, KV head `g`
(`mtp_follow_rank = n_fa - 1`, `round.rs`). The MTP buffer has rows for slots `[0, mtp_len)` and
`o = kv_len - mtp_len` must be 0 or 1. For `o = 0` the FA set's moves are reused; for `o = 1` the selection is by
logical id via `plan.mtp_moves` (`host.rs`) and the newest slot must be kept. `mtp_after_round` lowers
the MTP `kv_pos` by `evicted` and raises `mrope_delta` by `evicted` (`round.rs`). The next draft needs
capacity up to `session.pos + draft_size + 1`, re-ensured after the round (`state.rs`). There is no separate
MTP scoring pass.

### 3.8 DFlash2

With DropKV on, `dflash2_force_scheduler` is true (`gate.rs`, `state.rs`): every DFlash2 request leaves
the synchronous bypass and runs on the scheduler slot path. The target FA KV is evicted as in AR; the draft context
cache is not evicted. The round updates `session.pos` / `mrope_position_delta` only and does not touch
`dflash2_state.start`, `output_ids` or the ctx cache (`state.rs`).

## 4. Eligibility and fallback

Startup (`state.rs`): the extra `engine.dropkv_budget` is parsed as f32; outside `(0, 1)` the engine fails
with `DROPKV_REJECT reason=budget: ...` (`state.rs`; the CLI parser also rejects it, `laiath-api.rs:parse_dropkv_budget`).
Then `dropkv_validate` runs checks in this order and the first failure prints `DROPKV_REJECT reason=<r>` and fails init
(`gate.rs`, `state.rs`):

1. `mtp`: spec path is `Other`.
2. `kv-dtype`: `LAIATH_KV_FORMAT` is not empty/`bf16`.
3. `max-concurrent`: `> 1`.
4. `arch`: `dropkv_arch_admits` false.
5. `moe-offload`: MoE expert offload is on (the installed `OffloadDecision.offload`, i.e. `LAIATH_MOE_SSD_ENABLE=1`,
   read through `expert_ssd_store::moe_ssd_enabled()` at `state.rs`). DropKV with expert offload is refused. On a
   dense model offload already fails init earlier, in `EngineState::from_config` (`laiath-engine-base/src/lib.rs`),
   so this check is the one that fires on qwen35moe.

Spec-path classification (`dropkv_spec_path`, `gate.rs`), inputs from `state.rs`:

| Sources loaded | Result |
|---|---|
| none | `None` (AR) |
| Qwen MTP head (embedded or external `--mtp-gguf` that loaded as a Qwen head), no DSpark/DFlash2/Gemma4 MTP, `LAIATH_MTP_SCHEDULER != 0` | `QwenMtpScheduler` |
| DFlash2 alone (no MTP, no `--mtp-gguf`, no DSpark, no Gemma4 MTP), `LAIATH_MTP_SCHEDULER != 0` | `QwenDFlash2Scheduler` |
| anything else (DSpark, combined sources, Gemma4 MTP, `--mtp-gguf` with no loaded Qwen head, scheduler MTP off) | `Other` -> `reason=mtp` |

Arch table (`gate.rs`): dense admits `None`, MTP, DFlash2; qwen35moe admits `None` and MTP only (DFlash2 on
moe -> `reason=arch`); `Other` arch admits nothing.

Per-request fallbacks:
- Prompt fits its budget: no `DropKvState`, no ring, no eviction (`state.rs`).
- Request takes the legacy MTP bypass (no `RequestSlot`): cannot run DropKV; prints `DROPKV_SKIP req=.. reason=mtp-bypass`
  when the prompt would have evicted (`state.rs`).
- MTP or DFlash2 round requested but the ring is absent: `DROPKV_SKIP reason=no-ring`, DropKV is turned off for that
  request (`state.rs`).

## 5. Lifecycle

- Admission (`state.rs`): `dropkv_slot_state` builds `DropKvState` with `budget_tokens` set and prints
  `DROPKV_RADIX_SKIP`; `dropkv_no_publish = will_evict(prompt_len)`.
- Radix: a request that will evict publishes nothing, for every publish kind (mid-prefill, chunk snapshot, finalize
  insert) (`gate.rs`; `state.rs`). It may still reuse a radix prefix; that prefix
  is protected (never a hole or a move source). Consequence: a DropKV server effectively gets no radix publishing for
  prompts longer than 64 tokens (UNVERIFIED as a measured statement; follows from `will_evict`).
- Logical positions: `DropKvState.logical_pos[set]` maps physical slot to logical token id, extended lazily by
  `extend_to(kv_len)` at each round (`host.rs`).
- Finish/cancel: the slot's `GpuSessionCache` drops with the request; `DROPKV_POOL req=<id> free_blocks=<n>` is printed
  after each request's release (`state.rs`) and once at boot (`state.rs`).

## 6. Interactions

| Other feature | Interaction |
|---|---|
| radix-attention | evicting requests never publish; matched prefix protected (section 5) |
| Qwen MTP | head KV evicted in lockstep (3.7); only scheduler path; `LAIATH_MTP_SCHEDULER=0` rejected |
| DFlash2 | scheduler slot path forced; draft ctx not evicted (3.8); rejected on moe |
| TurboQuant / other KV dtypes | rejected (`reason=kv-dtype`) |
| continuous batching | rejected for `max_concurrent > 1` (`reason=max-concurrent`) |
| Gemma 4, DSpark | rejected |
| MoE expert offload (`LAIATH_MOE_SSD_ENABLE=1`) | rejected (`reason=moe-offload`) |
| debug emulation `LAIATH_DEBUG_DROPKV_KEEP=<dir>` | AR prefill-end hook that applies an externally supplied keep set and poisons the dropped V rows, for oracle experiments; prints `DROPKV_EMU` (`state.rs`, `dropkv_emu.rs`) |

## 7. Configuration and observability

| Control | Default | Read at |
|---|---|---|
| `--dropkv-budget <ratio>` in `(0,1)` | absent = off | `laiath-api.rs:dropkv_budget`; `state.rs` |
| window (8), `min_keep` (64), `POOL_KAPPA` (11), `DECODE_ROUND_STEPS` (8), `RADIX_PAGE` (64) | constants | `host.rs`, `gate.rs` |
| `LAIATH_DROPKV_MTP_FAULT=delta` (test-only: skip the `mrope_delta` update; prints `DROPKV_MTP_FAULT injected=delta`) | off | `state.rs` |
| `LAIATH_DROPKV_DFLASH2_FAULT=window` (test-only: commit all staged rows; prints `DROPKV_DFLASH2_FAULT injected=window`) | off | `state.rs` |
| `LAIATH_DEBUG_DROPKV_KEEP=<dir>` (debug emulation) | off | `state.rs` |

The two fault knobs are validation controls and must not be set in production. The CLI help text for `--dropkv-budget`
(`laiath-api.rs:no_mtp`) still says it requires `--no-mtp` and qwen35 dense; the gate (section 4) is the truth.

No `/v1/metrics` counters exist for DropKV; it is observed through stderr lines only (all printed only when the flag
is on):

| Line | Emitted at | Fields |
|---|---|---|
| `DROPKV enabled budget_ratio= window=8 fa_layers= n_kv= head_dim= page_size=64 mtp= dflash2= mtp_src=<none\|embedded\|external>` | startup, `state.rs` | `page_size` here is the constant `RADIX_PAGE` |
| `DROPKV_REJECT reason=<mtp\|kv-dtype\|max-concurrent\|arch\|moe-offload>` or `reason=budget:` | `state.rs` | |
| `DROPKV_RADIX_SKIP req= prompt_len= budget=` | admission, `state.rs` | |
| `DROPKV_EVICT req= phase=<prefill\|decode> round= kv_before= kv_after= evicted= protected_prefix= blocks_freed= score_ms= move_ms=` | every round that evicts, `round.rs` | |
| `DROPKV_ROUND req= phase= round= n_fa= n_kv= sets= mtp_table= pos_before= pos_after= rope_next_before= rope_next_after= next_logical= kept_newest_min= evicted_total= ring_pushed=` | same, `round.rs` | `rope_next_*` must be equal |
| `DROPKV_MTP req= phase= round= session_pos_before/after= mtp_kv_before/after= mrope_delta_before= rope_next_before/after= follow_rank= ring_pushed= committed_since_round= drafted_total= accepted_total= mtp_kv_bytes_after=` | MTP-path rounds, `state.rs` | |
| `DROPKV_DFLASH2 req= phase= round= session_pos_before/after= start_before/after= mrope_delta_before/after= draft_ctx_before/after= next_id= kept_newest_min= evicted_total= ring_pushed= committed_since_round= draft_ctx_bytes=` | DFlash2-path rounds, `state.rs` | |
| `DROPKV_SKIP req= reason=<mtp-bypass\|no-ring>` | `state.rs` | |
| `DROPKV_POOL req=<boot\|id> free_blocks=` | boot and per-request release, `state.rs` | |

Names that earlier versions of this doc listed and that no longer exist in the code: `DROPKV_CHECK`, `DROPKV_MTP_CHECK`,
`DROPKV_ROUND_CHECK`, `DROPKV_DFLASH2_CHECK` (these were produced by external validation drivers, not the engine).

## 8. Limits

- `--max-concurrent 1`, bf16 KV, qwen35 family, only the paths in section 4.
- Selection is approximate. The budget is a prompt-derived constant for the whole request, so a short prompt with a
  long reasoning/answer output keeps only `B` FA tokens for all of it. A local BFCL quality-test profile run (2026-10-26; logs not published) showed structural checks passing but final answers of 2 of 3 chats wrong or
  off-topic at DropKV 0.25 with prompts of 199-774 tokens (kept 64-194). UNVERIFIED beyond that run; BFCL quality with
  DropKV is not measured. CI profile `qwen36-mtp-dropkv` exists to measure it
  (not checked from this repo).
- Prefill chunks are not evicted mid-prefill; the single prefill round runs after the full prompt is in KV, so peak
  KV during prefill is the full prompt (`state.rs`).
- Eviction does not reduce device memory (3.5); gain is attended-KV length and pool capacity returned for other blocks.
- Decode speed gain is bounded by the FA fraction of per-token bytes (only FA layers; GDN state is constant).
  Earlier-recorded decode ratios (AR near 1.03 on 27B, MTP about 1.13 on 27B, DFlash2 0.91 on 27B, near 1.0 or below on
  35B-A3B) came from run logs that are not published; they are not reproducible from committed
  artifacts and are not asserted here (UNVERIFIED).
- Acceptance-ratio and needle-accuracy checks cannot see small KV damage; no engine-side structural checker exists
  (the `*_CHECK` lines were driver-side).
- Any round error ends the request with finish_reason Error.
- DropKV with MoE expert offload (`LAIATH_MOE_SSD_ENABLE=1`) is refused at startup (`reason=moe-offload`, section 4).

## 9. CI profiles (twin pairs, all `--max-concurrent 1 --kv-cache-dtype bf16 --dropkv-budget 0.25`)

`workloads/ci-profiles/`: `Q4_K_M-PERF-QWEN38-27B-DROPKV.json`, `Q4_K_M-MTP-QWEN38-27B-DROPKV.json`,
`Q4_K_M-PERF-QWEN38-27B-DFLASH2-SWEEP-DROPKV.json`, `Q4_K_M-PERF-QWEN36-35B-AR-DROPKV.json`,
`Q4_K_M-PERF-QWEN36-35B-MTP-EMB-DROPKV.json`, `Q4_K_M-RADIX-MTP-PERF-DROPKV.json` (35B with external `--mtp-gguf`).
Flag-off siblings exist for the 35B profiles (`...-AR.json`, `...-MTP-EMB.json`, `Q4_K_M-RADIX-MTP-PERF.json`).

## 10. Tests

- `laiath-kernels/tests/dropkv_ult.rs` (KD1 score vs CPU reference, KD2 move vs host; 27B and 35B shapes; GPU)
- `laiath-cache/src/dropkv.rs` `mod tests` (plan matrix, protections, charge == release)
- `laiath-engine-base/src/model/dropkv_round.rs` `mod tests` (triples, tail release, commit-after-device)
- `laiath-engine/src/dropkv_gate.rs` `mod tests` (reject table, round schedule, publish gate, protected prefix)
- `laiath-engine-base/src/model/session_cache.rs` `dropkv_ring_stage_commit`, `dropkv_ring_push_reset` (ring index math)
- `laiath-engine-base/src/model/config.rs` `dropkv_qwen35_27b_fa_layout`

## 11. Regression guards

Pilot of the guard format in `docs/harness/feature-regression-guard-design.md` (section 9: guards are `cargo test` ULTs only; the registry `evidence.guards` list is the intended source of truth for invariant text and run line, and does not exist yet, so this table is hand-written). Tiers: L = CPU, no model; G = GPU kernel test, no model weights; E = GPU + model. All commands below were run on 2026-10-27 at `55ebe6c05` from `laiath/` and passed (counts in the Run column); DK-I1 used the G/E run recipe in `hierarchical-kv.md` section 7.

| ID | Invariant | Guard (run from `laiath/`) | Tier | Run | Breaks when you change |
|---|---|---|---|---|---|
| DK-I1 | KD1 score and KD2 move kernels match the CPU/host reference at the 27B and 35B shapes | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test dropkv_ult -- --test-threads=1` (recipe: `hierarchical-kv.md` section 7) | G | 4 passed (35 s) | DropKV kernels, FA KV layout |
| DK-I2 | Eviction plan protects sinks and the recent window, plan and transition tables hold, charge == release, RoPE position kept | `cargo test -p laiath-cache --lib dropkv` | L | 6 passed | `laiath-cache/src/dropkv.rs` |
| DK-I3 | Round bookkeeping: KD2 triples, tail release accounting, all-or-nothing commit, MTP and DFlash2 cadence, 27B FA layout, per-session ring stage/commit | `cargo test -p laiath-engine-base --lib dropkv` | L | 17 passed | `dropkv_round.rs`, `dropkv_emu.rs`, `session_cache.rs` ring, `config.rs` layout |
| DK-I4 | Gate: startup reject table (MTP, `max_concurrent`, KV dtype, arch, MoE expert offload), spec-path routing, round boundaries, an evicting request never publishes to radix, DFlash2 forced onto the scheduler | `cargo test -p laiath-engine --lib dropkv` | L | 10 passed at `55ebe6c05`; 11 tests once `dropkv_reject_moe_offload` is added (not re-counted yet) (`dflash2_force_scheduler_table` is covered by this filter) | `dropkv_gate.rs`, `state.rs` admission/handle_open, `lib.rs` init gates |

**All L guards in one command** (run from `laiath/`, passed 2026-10-27: 6 + 10 + 17 tests): `cargo test -p laiath-cache -p laiath-engine-base -p laiath-engine --lib dropkv`.

**Marker status:** tagged `feature="dropkv"` (28 attribute sites; 24 T1/no, 4 T2/inference) in `dropkv.rs`, `dropkv_round.rs`, `dropkv_emu.rs`, `dropkv_gate.rs` (the `gate_test!` macro, expands to 11 tests), `session_cache.rs` ring tests, `config.rs` layout test and `laiath-kernels/tests/dropkv_ult.rs`. Existing tags such as `M1-cache-l1` were kept; the `dropkv` id was appended.

**Run before you push, if you touch:**
- `dropkv.rs`, `dropkv_round.rs`, `dropkv_gate.rs`: DK-I2, DK-I3, DK-I4 (about 20 s of test time plus build).
- `state.rs`, `lib.rs` (init and admission): DK-I4, plus the radix tests, because DropKV skips radix publish (`laiath-cache`: `cargo test -p laiath-cache --test radix_tree_test`).
- `session_cache.rs`, `verify.rs`, `batched_decode.rs`, `decode.rs`: DK-I3, and DK-I1 on a GPU box (these are the forward-path files that DropKV, MTP, DFlash2, TurboQuant and CB all use).
- A DropKV kernel or the FA KV layout: DK-I1.

**Shared code hot spots:** `state.rs`, `session_cache.rs`, `verify.rs`, `dropkv_gate.rs` (also cited by CB, MTP, DFlash and TurboQuant docs). See section 3 of the design doc.

**Known unguarded:**
- DropKV + MoE expert offload is refused (`reason=moe-offload`); DK-I4 `dropkv_reject_moe_offload` covers the reject table only. The wiring of the offload decision into `DropKvStartup` (`state.rs`) is sycl-only and no test starts the engine with both flags.
- DK-I1 needs a GPU and the SYCL build, so nothing enforces it per PR.
- The twin-pair CI profiles in section 9 and the Python sweeps are validation cases, not guards; no cargo test in the Tests list (section 10) checks DropKV accuracy against the model end to end.
