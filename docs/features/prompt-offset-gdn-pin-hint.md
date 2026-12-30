---
feature_id: prompt-offset-gdn-pin-hint
feature_name: Prompt-Offset GDN Pin Hint
status: IN_PROGRESS
last_reviewed: 2026-11-20
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
type: feature_spec
---

# Prompt-Offset GDN Pin Hint

An upper-level application tells the engine where the shared part of a prompt (a system
prompt or other shared prefix) ends. The engine converts that offset to a token index, aligns it
down to the GDN snapshot chunk grid, captures the GDN snapshot at that aligned token position and
protects that one position from eviction. With `--prefix-wait`, concurrent requests that share the hinted
prefix save that snapshot once (section 6). The hint is advisory: any problem with it is ignored with one log line and no change of
output.

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-07
    model: Qwen3.6-35B-A3B
    quant: Q4_K_M
    direction: neutral
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

The feature applies to GDN (hybrid linear-attention) models on the radix path. Gemma4 (sliding window,
no GDN state) ignores the hint (`no_gdn`). No throughput number is claimed here.

### 1.2 Narrative

A GDN snapshot is only useful when the radix tree still holds it, and the tree evicts snapshots of a
node together under slot pressure. Without a hint, the snapshot that matters most (the end of the shared
system prompt) competes with every other chunk-end snapshot, so the pool needs many slots to keep it. With
the hint, that one snapshot position is protected on its own, so later requests that share the prefix seed from
it and skip the prefill of the shared part, while the other snapshot positions stay evictable. The aligned
position is always an existing chunk-end snapshot of the request's own entry; no extra tree entry is
created for it except the single published prefix entry of the save lock (section 6). When several requests
carry the same hint at `max-concurrent > 1` and `--prefix-wait` is on, one request leads the save and the others
wait for its publish and then seed from the radix by reference, so the shared prefix is not saved once per request.
Without `--prefix-wait` (the default) each hinted request prefills and saves on its own, with its forced boundary
and pin (sections 4 and 5).

## 2. Wire

Field `prompt_offset_hint` (LAIATH extension, `#[serde(default)] Option<..>`). Offset unit is UTF-8 bytes of
the client's original text, not of the rendered template.

| API | Form |
|---|---|
| OpenAI chat | `{"message_index": N, "byte_offset": N}`; `message_index` is the request message index |
| Completions | `{"byte_offset": N}` (message index 0 implied; offset into the raw prompt) |
| Anthropic | `{"message_index": N, "byte_offset": N}` or `{"system": true, "byte_offset": N}` |

Anthropic without the explicit field: the shallowest `cache_control` breakpoint on a `system` block or a
`messages[].content` block maps to that message and the byte end of that block in the message's joined text. A
breakpoint on `tools` only is skipped (rendered tools follow the system text). Unmapped breakpoints keep the
existing `cache_control_ignored` behaviour. Code: `laiath/crates/laiath-api/src/protocol/prompt_hint_wire.rs`.

The API layer writes one extras KV, `engine.prompt_offset_hint = "<engine_msg_index>:<byte_offset>"` (index into the engine
message list after translation). A client-supplied `engine.prompt_offset_hint` key is stripped first, so a raw client
copy never reaches the engine. A malformed field produces no KV, an info line
`event="prompt_hint" outcome="ignored" reason="malformed"`, and an unchanged HTTP status.

### 2.1 Array form `prompt_offset_hints` (OpenAI chat)

```json
"prompt_offset_hints": [
  {"message_index": 1, "byte_offset": 9210, "pin": "hard"},
  {"at": "end", "pin": "none"}
]
```

1 to 4 entries. An entry is a message point (`message_index` + `byte_offset`, as above) or `{"at": "end"}`, the
end of the request's persisted prompt (`min(persist_len, prompt_len - 65)`). `pin`: `hard` (default) or `none`. Other
keys (an old client's `align` included) are ignored. Any malformed entry ignores the whole array
(`reason=malformed`). The array wins over a singular `prompt_offset_hint` in the same request, unless the array has no `hard` entry: then
the singular hint is the pinned point (base behaviour) and the array's entries are boundaries; one `kind=single` line
echoes which (`used`/`overridden`). `message_index` beyond u32 after the system-message shift makes the array
malformed. The API layer writes
`engine.prompt_offset_hints = "<i>:<b>:<pin>;end:<pin>"`; a client copy of that key is stripped.

Engine side: the array's first `hard` entry is the pinned point of sections 3 to 5 and behaves exactly as a singular
hint at that point (same mapping, grid, admission and forced boundary). Every other entry, and the first one when its
pin is refused (`pin_kv_budget`, `pin_cap_full`), is an unpinned boundary: aligned down to the prefill chunk grid
(`prefill_chunk_size`, the `grid=` echo), it never ends a chunk or a radix replay (hints change no chunk, replay or
start offset). Its snapshot is kept through this request's thinning (`GpuSessionCache.extra_snap_pos`) when a chunk of
this request ends there (a cold request's full chunks, or chunks after the pinned P on a warm resume); the radix tree
then holds it like any other snapshot, without a pin. A boundary a warm resume replays (between the resume point and
P, or after the resume point with no forced pin) gets no snapshot and echoes `outcome=ignored reason=in_replay`;
`resolved` means on the configured chunk grid (a shorter effective chunk can still miss it). A boundary also needs at
least 65 tokens before it (past the resume point) and after it (to the prompt end). Each entry echoes one
`event="prompt_hint" kind="boundary"` line (`outcome=resolved ... p=<P> grid=<G>` or `outcome=ignored reason=<r>`).
Boundaries apply to GDN archs with the radix tree on (`radix_off`, `no_gdn` otherwise), outside prefill groups
(`grouped`). At most `boundary_room` boundaries are kept (retention cap K minus the pin, the DFlash2 anchor and the
resume point; K = `max_boundary_snaps_for`), the rest echo `reason=snap_cap`. Qwen4Moe MTP batch rows ignore
boundaries (`reason=q4m_batch`) and echo the pinned point `outcome=ignored reason=q4m_batch base_cut=true` (the chunk
cut at P stays as base; no pin is registered on that path). On the MTP-bypass path the array's first `hard` entry is
the pinned point; every other entry echoes `kind=boundary outcome=ignored reason=mtp_bypass`.

## 3. Resolution and ignore reasons

Code: `laiath/crates/laiath-engine/src/prompt_hint.rs`. Steps: parse the extras value; map the message byte offset to
a byte offset R in the rendered text (a sentinel character is inserted, the template is rendered, and the
render before the sentinel must equal the render of the original); map R to the largest token index T whose decoded bytes are a
prefix of the rendered text up to R (a conv-cache splice that changed the ids gives `unmappable`, never a wrong T);
align down: P = T / C * C where C is the prefill chunk size. P must also be a multiple of the KV page size and not
beyond the persisted length.

Echo: exactly one line per hinted request, `event="prompt_hint" outcome="resolved" msg=<i> byte=<b> rendered=<R>
token=<T> p=<P> grid=<C>` or `outcome="ignored" reason=<r>`. Ignore reasons (`reason=`):
`malformed`, `msg_out_of_range`, `byte_out_of_range`, `not_char_boundary`, `unmappable`, `sub_chunk` (P is 0),
`beyond_persist`, `no_gdn`, `radix_off`, `past_start` (the request already starts at or past P), `near_start` (the
request starts from a radix snapshot less than 65 tokens before P), `pin_cap_full`, `pin_kv_budget`, `grouped`
(prefill-group member), `snap_cap`, `mtp_bypass`, `q4m_batch` (section 2.1). An ignored hint changes nothing else.

## 4. Forced boundary

When the matched radix path has no snapshot at P, the scheduler splits the request's prefill so a chunk ends
exactly at P (`Scheduler::set_snapshot_boundary`, same clamp as the AutoThink prefix split). On the natural grid
(no radix hit, no adaptive clamp) the chunk list equals the unhinted one. After a radix hit the grid restarts at the
matched length, so P is aligned to the request's own capture grid and no off-grid capture is forced. The ladder keeps
P: `GpuSessionCache.pin_snap_pos` joins the protected list of the capture step, the decode-start trim and every
finalize-time thinning.

## 5. Pin, cap and eviction (`laiath-cache/src/radix.rs`)

- Pin key is `tokens[..P]` (hash and full compare). One pinned position per distinct hinted prefix; a repeated hint
  refreshes it.
- Cap: tunable `LAIATH_GDN_PIN_CAP`; default `max(1, cache_capacity / 4)` when `cache_capacity >= 2`, else 0 (pins off). Pins live
  inside the GDN cache region; the GDN pool size is not changed. When full, stale pins (no resident slot) are dropped first,
  then a new prefix is refused (`pin_cap_full`); a live pin is never displaced.
- KV budget: `LAIATH_GDN_PIN_KV_BLOCKS`, default `min(pool_blocks / 4, pool_blocks - n * ctx_blocks)` with
  `n = min(max(1, max_concurrent), pool_blocks / ctx_blocks)`, so pinned KV plus as many full-length sessions as the
  pool can hold at once always fit. Over budget: `pin_kv_budget`. Example: 2 x 256K on 4544 blocks reserves one
  256K session (4096 blocks) and gives 448 blocks; when not even one full-length session fits, the budget is
  `pool_blocks / 4` (`event=gdn_pin_config ... kv_budget_blocks=<n>` shows the value in use).
- Eviction: GDN eviction (`evict_one_gdn_from_chain`, `strip_gdn_from_node`) keeps pinned (position, slot) pairs and releases
  the others; a node whose every slot is pinned is skipped; spill paths are never offered a pinned position.
- KV-eviction consequence: a snapshot at P is only usable with the KV blocks of `tokens[..P]`, so a live pin protects both. The
  LRU veto skips a candidate that is a live pinned prefix or holds a live pinned pair. When a leaf with a pinned pair is
  taken, the blocks of `tokens[..P]` and the slot are carved into a retained entry (`gdn_pin_kv_retain`) and only the
  tail past P is freed. With NVMe offload on, such a leaf is not demoted; its prefix KV stays on the device. "Not evicted"
  means KV blocks of `tokens[..P]` and the GDN slot at P stay resident until restart.
- A live pin is permanent until restart; a new prefix beyond the cap or budget is refused.
- Slot budget accounting: see `.claude/commands/laiath/memory-formula.md` (GDN slot budget).

## 6. Save lock

Active only with `--prefix-wait` (`LAIATH_PREFIX_WAIT=1`, default off) and `max_concurrent > 1`
(independent of `LAIATH_RADIX_MIDFLIGHT_SHARE`; gate `hint_takes_save_lock` in `prompt_hint.rs`). With the flag off no
hinted request takes the lock: no leader, no follower defer, seed, skip or takeover, no published prefix entry and no
`prompt_hint_save` line; the forced boundary (section 4) and the pin (section 5) are unchanged.
`begin_hint_save(prefix)` returns `Present` (a resident snapshot at exactly P), `Lead` or `Follow`. The leader runs the
forced-boundary prefill, publishes one entry `tokens[..P]` through `insert_if_absent` (never overwrites), then releases the
key. A follower defers its first prefill chunk while the save is in flight, then relooks up the radix and seeds from the
published snapshot by reference; if the snapshot is not at P it calls `begin_hint_save` again (takeover). The guard is a
field of the slot state, so cancel, prefill error, admission rejection, finalize error and shutdown all release it. There is
no wall-clock bound: the wait ends at the publish or the leader's drop. A radix check before the save skips a present or
in-flight position. A request that is not a leader (`max_concurrent` 1, or `--prefix-wait` off) creates no extra entry.

## 7. Events

`prompt_hint` (resolved or ignored), `prompt_hint_pin` (`outcome=pinned|refreshed|cap_full|kv_budget`),
`prompt_hint_save` (`role=lead|follow|takeover|present`, `outcome=published|seeded|exists|released`, release
`reason=cancel|prefill_error|admission_reject|finalize_error|not_pinned|shutdown`), `gdn_pin_registered`,
`gdn_pin_skip`, `gdn_pin_refused`, `gdn_pin_kv_retain`.

## 8. Configuration

| Knob | Meaning | Default |
|---|---|---|
| `LAIATH_GDN_PIN_CAP` | maximum number of pinned GDN positions | `max(1, cache_capacity / 4)`, 0 when `cache_capacity < 2` |
| `LAIATH_GDN_PIN_KV_BLOCKS` | KV block budget of all live pins | see section 5 |
| `--prefix-wait` / `LAIATH_PREFIX_WAIT` | enables the save lock of section 6 (and the pending-reservation defer); env wins over the flag | off |

## 2. Exposed Metrics

No metrics declared because the feature reports through the structured log events of section 7 only.

## 3. Test Log Markers

```yaml
markers:
  - name: prompt_hint_resolved
    regex: 'event="?prompt_hint"? .*outcome="?resolved"?'
    emitted_by: laiath-api (engine log)
    log_artifact: laiath-api engine log under --log-dir
  - name: prompt_hint_pin
    regex: 'event="?prompt_hint_pin"? .*outcome="?pinned"?'
    emitted_by: laiath-api (engine log)
    log_artifact: laiath-api engine log under --log-dir
  - name: prompt_hint_save
    regex: 'event="?prompt_hint_save"? .*role="?lead"?'
    emitted_by: laiath-api (engine log)
    log_artifact: laiath-api engine log under --log-dir
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `chunked-prefill` (snapshot grid and chunk boundary)
- Feature: `radix-attention` (radix tree, GDN snapshot slots)

### 4.2 Impacts

```yaml
impacts:
  - feature_id: chunked-prefill
    kind: co-activates
    reason: "a hinted request may end one prefill chunk exactly at the aligned position P"
    coverage_added: null
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS
- Covering tests: no covering test path is listed yet because the unit tests are authored in the task work packages; validation cases
  the task's local validation cases.
- Known gaps: Gemma4 / sliding-window models ignore the hint; no new offload behaviour; no measured number in this doc.

## 6. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Invariants are tested by the unit tests of this feature; claims are not yet declared here."
```
