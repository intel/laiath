---
description: "Cheapest-first elimination procedure for localizing multi-turn quality and tool-call accuracy bugs."
---

# Quality-Issue Debug Flow — Cheapest-First Elimination

> Ordered elimination procedure for multi-turn quality/accuracy bugs on LAIATH.
> Walk steps 1→4 in order, cheapest first. STOP and delegate to the named skill
> the moment a step localizes the bug. Never run step N+1 if step N already
> pinpoints the root cause.

**Slash command**: `/laiath:quality-debug-flow`

**TRIGGER**: a multi-turn quality/accuracy failure — tool calls wrong, wrong
output across turns, case fails BFCL multi_turn_base; root cause is unknown.
Also triggers on: 'quality bug', 'wrong tool call', 'wrong output',
'multi-turn fails', 'accuracy regression', 'quality bug', 'tool-call error',
'multi-turn failure', 'wrong output', 'BFCL score drop'.

**SKIP only if**: (a) crash/hang/TDR — use `gather_tdr_info_skill` instead;
(b) build/compile error; (c) root cause already pinned with evidence;
(d) single-turn regression with no history context.

---

## Cost summary (decision guide)

| Step | Cost | Rules out |
|------|------|-----------|
| 1 · Locate failure turn | Log analysis, no GPU | Unknown failure locus |
| 2 · Cache bisect | 1 restart + 1 replay | Cache (KV/GDN/radix) |
| 3 · MTP bisect | 1 re-run, no download | MTP verify path |
| 4 · Hidden-state match | ~70 GB download + full run | AR faithfulness / non-determinism |
| 4b · Cross-device layer bisect | No download, ~1 rebuild/round | Which device/kernel first diverges |

Always exhaust step N before running step N+1.

---

## Step 1 · Locate the failure turn `[AI]`  *(cheapest — no GPU math needed)*

**Cost**: log/file analysis only. No server restart. No model download.

1. Enable the HTTP wire-trace: set `LAIATH_HTTP_TRACE_FILE=<path>` before
   starting the server. It captures full request body, response body, and
   `finish_reason` for every turn (debug-hints-reminder H-1 wire-trace, issue #821).
2. Run the failing case (BFCL multi_turn_base or your benchmark).
3. Compare outputs to ground truth:
   - BFCL result file: `BFCL/result/<key>/.../BFCL_v4_<cat>_result.json` —
     raw per-case JSONL output (partial-safe after a kill).
   - BFCL score file: `BFCL/score/<key>/.../BFCL_v4_<cat>_score.json` —
     `model_result_raw` + `possible_answer` + `error_type` for every failed
     case. `error_type` is top-level on single-turn cases; nested under
     `case["error"]["error_type"]` for multi_turn.
   - If a same-quant reference engine exists: compare the same BFCL cases on that engine
     — if LAIATH fails where llama.cpp passes, faithfulness is suspect.
4. Identify the **first turn** where output diverges from ground truth. Extract
   that turn's full HTTP request (history = all previous prompts + engine
   responses, current prompt) — this is your **reproducer** for all later steps.

**Delegates**: the BFCL runner (`$LAIATH_BENCH_DIR/runners/run_bfcl.sh`, Benchmarks repo),
debug-hints-reminder H-1 wire-trace.

**STOP IF**: the failure turn is identified AND the ground-truth diff already
points to a clear cause (e.g. wrong token emitted at a deterministic position
→ go to Step 4 directly). Otherwise continue.

---

## Step 2 · Rule out cache `[AI]`  *(cheap — one restart + single HTTP replay)*

**Cost**: server restart (~1–2 min). Replay the one failure-turn request only.

1. Stop the server: `/laiath:stop-laiath-api`.
2. Clear any persistent state if applicable (radix prefix cache is always-on;
   in-memory KV is reset on restart).
3. Restart: `/laiath:start-laiath-api`.
4. Replay **only** the failure-turn HTTP request from Step 1 (single POST,
   failure turn's full request body including history).
5. Observe:
   - **Reproduces on clean state** → not cache-related; proceed to Step 3.
   - **Does NOT reproduce** → cache-related; narrow further:
     - Late-in-sequence divergence only → suspect **KV** (radix reload
       misalignment, chunk-prefill offset) → `debug-decision-tree` Branch B.
     - GDN snapshot suspicion → `/laiath:feature-toggle` (S-554) GDN snapshot
       notes (`LAIATH_GDN_SNAPSHOT_POLICY`).
     - Reproduces intermittently → non-determinism → debug-hints-reminder H-1
       (LAIATH-vs-LAIATH diff).

**Delegates**: `/laiath:stop-laiath-api` (S-555), `/laiath:start-laiath-api`
(S-552), `laiath-prod-incident-triage` (S-533) for restart+replay mechanics,
`debug-decision-tree` Branch B for KV narrowing.

**STOP IF**: the step identifies cache as root cause (or rules it out cleanly).

---

## Step 3 · MTP on/off bisect `[AI]`  *(medium — one extra server run)*

**Cost**: one re-run with MTP disabled. No model download.

1. Disable MTP (pick the least invasive option):
   - Engine-wide (preferred): `--no-mtp` CLI flag OR `LAIATH_MTP_MODE=single` env.
   - Per-request: `extras.engine.disable_mtp: "1"` in the request JSON.
   - Bench harness: `LAIATH_BENCH_MTP=off` (NOT `LAIATH_MTP_MODE` in bench —
     pool-mode collision).
   - Verify gate fired: check `laiath_metrics.features` for `m5_mtp_drafted = 0`.
2. Replay the failure-turn request with MTP disabled.
3. Observe:
   - **Does NOT reproduce with MTP off** → MTP-verify bug. Debug the verify kernel
     using the MTP-off (AR) path as golden reference → `debug-decision-tree`
     Branch A + `mtp-verify-draft-close-loop-opt` (S-024) probes
     (`LAIATH_DIVERGENCE_PROBE=1`, `LAIATH_MTP_PHASE=1`).
   - **Still reproduces with MTP off** → not MTP; root cause is on the AR path.
     Proceed to Step 4.

**Delegates**: `/laiath:feature-toggle` (S-554) for MTP flags,
`debug-decision-tree` Branch A for verify-kernel routing,
`mtp-verify-draft-close-loop-opt` (S-024) for verify debug probes.

**STOP IF**: MTP bisect localizes the bug to the verify path. Hand off to
`kernel-design-impl` agent for SYCL fix (per AGENTS.md).

---

## Step 4 · Hidden-state match `[AI]`  *(expensive — ~70 GB bf16 model download)*

**Cost**: requires downloading `Qwen/Qwen3.6-35B-A3B` bf16 (~70 GB) if not cached.
Only run this step when steps 1–3 confirm the bug is on the AR path and suspect
faithfulness (Q4 logits drift from bf16 flips argmax) or non-determinism.

1. Teacher-force the exact failure-turn token IDs extracted in Step 1.
2. **First: LAIATH-vs-LAIATH** (non-determinism check, NO model download):
   - Dump twice with `LAIATH_DUMP_HIDDEN=<dir>` + `LAIATH_DUMP_INTERMEDIATES=1`.
   - Diff the two dumps — first diverging layer/op = non-deterministic kernel.
   - If LAIATH is not self-consistent, fix that first before any bf16 comparison.
3. **Then: LAIATH-vs-bf16 transformers** (faithfulness check):
   - Download env: `HF_ENDPOINT=<hf-mirror-url>`, proxy
     `<proxy-url>`. Model: `Qwen/Qwen3.6-35B-A3B`.
   - HF-side hidden capture: `model-match` skill (`skills/kernel/model-match-skill.md`).
   - Diff LAIATH dump vs HF dump → where Q4 drifts from bf16.
4. **Tokenizer gotcha** (critical): transformers side uses the safetensors model's
   own tokenizer; LAIATH uses the GGUF tokenizer. Align on token **IDs** —
   teacher-force the same IDs — never re-tokenize text.
5. If faithfulness/kernel issue confirmed → route to `kernel-design-impl` agent.

**Delegates entirely to**: `model-match` (S-023) + debug-hints-reminder H-1.
All HF env setup, hook dump scripts, teacher-force mechanics, and comparison
helpers live there — do not restate them.

---

## Step 4b · Cross-device layer bisection `[AI]`  *(cheap-ish — NO model download, one rebuild)*

**When to reach for this instead of Step 4's bf16 download**: the case fails
deterministically on ONE piece of hardware (e.g. the Arc B390 test node) but passes
on another (e.g. a local Arc 140V/BMG dev box) — SAME commit, SAME config,
SAME quantized model on both sides. This is a cross-**device** divergence, not
cross-run non-determinism (Step 4.2) or Q4-vs-bf16 faithfulness (Step 4.3) —
those compare LAIATH against itself-later or against a reference model; this
compares LAIATH-on-device-A against LAIATH-on-device-B. No 70 GB download,
but does need a rebuild once the bisection narrows to a specific sub-stage
(see gotcha 2 below), so it's pricier than steps 1–3.

**Case study**: issue #841 `base_186` — Arc B390 fails
deterministically, Arc 140V (local) passes, same commit. Root-caused to a
oneDNN-JIT-dispatched GEMM kernel picking different per-device
blocking/tiling → different rounding on bit-identical input → compounds over
~5 turns → flips a near-tied decode. See PR #893 / issue #841 for the full
trace.

1. **Confirm it's actually cross-device, not cross-run.** Re-run the SAME
   config on device A alone 2×+ first (rules F) — if device A is already
   flaky by itself, this is Step 4.2 non-determinism, not a device gap.
2. **Enable `LAIATH_LAYER_TRACE=1`** (+ a distinct `LAIATH_LAYER_TRACE_TAG`
   per device — e.g. `deviceA_<case>` / `deviceB_<case>`) on both sides, same
   request. Existing per-layer trace calls (`trace_layer_attn_out` et al.,
   `crates/laiath-engine-base/src/model/forward/qwen/debug.rs`) print a hash
   + L2 + first4 per layer to the server log (`RUST_LOG=info`).
3. **Bisect layer-by-layer**: diff the two devices' trace logs (`sed` out the
   tag so lines compare cleanly, then `diff`). The layer where hashes first
   differ is your suspect. On bit-identical input this is a real,
   reproducible split point — everything before it is proven identical, not
   "probably fine."
4. **GOTCHA — last-token sampling blind spot**: `trace_layer_attn_out` only
   hashes the LAST token of the sequence, not the full buffer. A layer that
   "matches" there could still diverge at an earlier sequence position. If a
   layer's last-token hash matches but you need to be SURE, add a
   full-sequence hash there too before trusting it as a clean split point
   (issue #841 caught this: L3's last-token hash matched, but only a
   full-buffer companion hash actually proved L3 was clean end-to-end).
5. **Sub-stage bisection within one layer**: if the split lands inside a
   composite layer (e.g. GDN: QKV/gate/alpha/beta projections → conv+SiLU →
   split/expand → gate+sigmoid → recurrence → RMSNorm+SwiGLU), add trace
   calls between each kernel dispatch to narrow further. Use a
   dtype-agnostic raw-byte hash (hash the bytes regardless of f32 vs bf16 —
   no need to interpret values, just detect a bit difference) so one helper
   covers every sub-stage regardless of which precision path is active.
6. **This requires a rebuild** each time you add a new trace point — plan for
   a `cargo clean` + rebuild cycle (~5-10 min) per bisection round, same as
   `/laiath:build-laiath-api`.
7. **GOTCHA — validate any fix-attempt on ONE device before trusting a
   cross-device re-test.** If bisection points to a specific kernel/dispatch
   path and you try swapping it (e.g. an env-gated bypass to a different
   kernel), do NOT immediately re-run the full cross-device case — first
   sanity-check NaN/Inf/L2/first-N-values of the new path's output vs the
   original, SAME device, SAME input. A kernel swap can introduce a REAL bug
   (buffer overflow, wrong stride, wrong dtype) that looks like "it just
   makes things worse" — easy to misattribute to "the recurrence/state must
   be numerically fragile" instead of actually diffing NaN/Inf/magnitude and
   finding the real defect. (issue #841: a "fix" that routed one projection
   through an alternate kernel wrote its full-size f32 output into a buffer
   that the bf16 memory-overlay scheme had deliberately shrunk to alias a
   different tensor — a ~2x buffer overflow, not a numerics problem. Caught
   only by comparing NaN/Inf/L2 same-device before vs. after.)
8. **Before assuming a "dead"/unused buffer is safe scratch space**, check
   whether a bf16/memory-overlay scheme aliases it to something else. Search
   for `alias`/`donor`/`overlay`/`hosts` comments near the buffer's
   allocation site (e.g. `scratch.rs`) — an f32 buffer that's unused in the
   FAST path may be reused (and resized smaller) to back a DIFFERENT bf16
   buffer, not just sitting empty.
9. Once the specific kernel/dtype/dispatch path is identified, evaluate
   fix options same as any kernel bug: force a specific cross-device-stable
   kernel/blocking config, or (if the underlying model behavior is itself
   borderline/near-tied at the flagged decision point) treat it as expected
   variance and adjust scoring tolerance instead of chasing bit-exactness.

**Delegates to**: `/laiath:build-laiath-api` for the rebuild cycle,
`kernel-design-impl` agent for any actual SYCL/kernel-dispatch code change,
debug-hints-reminder H-1 for the wire-trace capture (Step 1) that first
surfaces the actual model-visible symptom before you go layer-hunting.

---

## Related skills

- `/laiath:debug-hints-reminder` H-1 — hidden-state diff technique detail;
  teacher-force setup; wire-trace input capture.
- `debug-decision-tree` (`skills/debug/debug_decision_tree/SKILL.md`) —
  symptom→suspect router; enter at Branch A (MTP-verify) from Step 3 or
  Branch B (KV) from Step 2.
- `/laiath:feature-toggle` (S-554) — MTP disable flags (Step 3).
- `model-match` (S-023, `skills/kernel/model-match-skill.md`) — HF bf16 capture
  for Step 4.
- `mtp-verify-draft-close-loop-opt` (S-024) — MTP verify debug probes (Step 3 tail).
- BFCL runner (`$LAIATH_BENCH_DIR/runners/run_bfcl.sh`, doc `$LAIATH_BENCH_DIR/docs/run-bfcl-local.md`, Benchmarks repo) — Step 1
  benchmark runners.
- `laiath-prod-incident-triage` (S-533) — Step 2 restart+replay mechanics.
- `gather_tdr_info_skill` (`embargo/skills/debug/gather_tdr_info_skill/SKILL.md` (internal only)) — use
  instead for crash/hang/TDR (different symptom class).
- Issue #841 / PR #893 — worked example of Step 4b (cross-device layer +
  GDN sub-stage bisection, the last-token-hash blind spot, and the
  buffer-overflow-mistaken-for-numerical-fragility gotcha).
