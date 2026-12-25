---
description: "Loop-safe recall card mapping debug symptoms to the fastest codebase root-cause tools."
---

# Debug Hints Reminder — Reusable Root-Cause Techniques & When to Reach for Them

> A loop-safe recall card of hard-won debug techniques, each paired with the
> SYMPTOM that should trigger it. Sibling to `rules-reminder` (which re-anchors
> CONDUCT); this card re-anchors METHOD: "when you see symptom X, the fastest
> root-cause tool on this codebase is Y — use it before hand-rolling one."
> Techniques are inlined so periodic `/loop` recall costs ~zero context.

**Slash command**: `/laiath:debug-hints-reminder`

---

## How to use this card

- Match your current symptom to a **TRIGGER** below. If it matches, reach for
  that hint's **TECHNIQUE** before improvising a bespoke investigation.
- These are proven on THIS codebase (LAIATH engine).
- **To ADD a hint:** append a new `## H-N · <name>` block with
  **TRIGGER / TECHNIQUE / GOTCHAS**, keep it terse, one technique per block.
  Do not let any block sprawl — a hint that needs a page is a doc, link it.

---

## H-1 · Layer-by-layer hidden-state comparison (decode divergence / non-determinism / faithfulness)

**TRIGGER — reach for this when any of:**
- A case fails **non-deterministically** — same input, different output across
  runs (run-1 PASS / run-2 FAIL; different tool-call sequence or step count).
  → suspect engine **non-determinism** (non-bit-identical kernels; issue #588
  class: GDN conv1d fused-decode vs batched kernel, MTP accept, attention
  reduction order → greedy argmax flips on near-ties → trajectories diverge).
- A case fails on LAIATH but a **reference engine (same model + same quant)
  passes** → suspect **decode-faithfulness** (Q4 logits drift from bf16 enough
  to flip argmax).
- Model "reasons correctly but acts wrong": **omits an expected token** (e.g.
  never emits `</think>`, so a real tool call is trapped in the reasoning
  channel and dropped), or argmax seems to flip on near-ties.

**TECHNIQUE — teacher-force a FIXED token sequence, dump per-layer hidden, diff.**
Teacher-forcing removes the autoregressive cascade, so you compare per-forward
numerics even when the end-to-end case is non-deterministic. Two orthogonal diffs:

1. **LAIATH-vs-LAIATH (non-determinism localization — NO model download):**
   dump per-layer hidden on the SAME teacher-forced input **twice**, diff → the
   first layer/op that differs is the non-deterministic kernel.
   - Engine dump flags (qwen forward path): `LAIATH_DUMP_HIDDEN=<dir>` +
     `LAIATH_DUMP_INTERMEDIATES=1` (also `LAIATH_DUMP_QKV`, `LAIATH_DUMP_DECODE`,
     `LAIATH_DUMP_PREFILL`, `LAIATH_DUMP_SUBSTAGE`). Consumed in
     `laiath-engine-base/src/model/forward/qwen/{prefill,decode}.rs`.
   - Ready-made compare pattern: `laiath-core/tests/decode_divergence_test.rs`
     (dumps + diffs cached-vs-uncached steps); QKV path: `oscar_dump_qkv` +
     `oscar_validate` bins in `laiath-bench`.
2. **LAIATH-vs-bf16 transformers (faithfulness):**
   run the reference model on the SAME token ids, dump per-layer via forward
   hooks, diff vs LAIATH's dump → where Q4 drifts from bf16.
   - Reference-side capture: skill **`model-match`**
     (`skills/kernel/model-match-skill.md`) — HF forward-hook dump script.
   - Env (HF blocked here): `HF_ENDPOINT=<hf-mirror-url>`, proxy
     `<proxy-url>`. Model: `Qwen/Qwen3.6-35B-A3B` (~70GB bf16).

**Get the exact failing input:** capture the real HTTP request+response for the
failing turn via the #821 wire-trace — `LAIATH_HTTP_TRACE_FILE=<path>` (full
request body, response body, `finish_reason`). Teacher-force those exact ids.

**GOTCHAS:**
- **Tokenizers differ on purpose:** the transformers side uses the safetensors
  model's own tokenizer; LAIATH uses the tokenizer embedded in the GGUF. Align
  on token **ids** (teacher-force the same ids), never on re-tokenized text.
- **Non-determinism ≠ faithfulness — different axes.** Do the LAIATH-vs-LAIATH
  diff FIRST (cheap, no download): if LAIATH isn't even self-consistent, fix
  that (kernel determinism) before chasing bf16 drift.
- Fixing a non-deterministic / non-faithful kernel is **SYCL kernel work →
  route to `kernel-design-impl`** (per AGENTS.md); localization (dump+diff) is
  read-only and can be done by a `debug`/`research` agent first.
- The technique **exonerates** as well as accuses: `base_4 \n` was proven MODEL
  behavior (not engine/Q4) via exactly this bf16 hidden-state match.
- **Multi-turn quality entry point:** for an ordered cheapest-first debug flow
  starting from a failing multi-turn case, see `debug-decision-tree`
  (`skills/debug/debug_decision_tree/SKILL.md`) for symptom→suspect routing and
  `/laiath:quality-debug-flow` for the full eliminate-then-delegate
  procedure.

---

## H-2 · Decompose to minimal repro (multi-session / multi-phase failure)

**TRIGGER — reach for this when:**
- A failing case exercises multiple sessions or multiple phases (a live
  multi-session scenario, or a phase-a + phase-b sequence) and each full
  rerun costs minutes (#1490 C13: ~300s/run, 8 layers, 26 debug-graph
  experiments before the real bug — layers 1-6 were basic config/driver bugs
  a 10s probe would have found).

**TECHNIQUE — split the case into its smallest sub-case that still exercises
the same code path, and rerun only that:**
- 1 session before N sessions; phase-a alone before phase-a+b.
- Scale server settings that gate the same code path (small
  `pool_blocks`/`max_ctx`, short prompts) instead of the original full-size
  config — declare the sub-case as an `after:` prerequisite
  (validation-testset.md §7a) so the runner enforces the smaller one PASSes
  first.
- Only escalate to the full multi-session/multi-phase scenario once the
  minimal sub-case passes; a startup/config-layer failure should never need
  the full scenario to reproduce.

**GOTCHAS:**
- Scaling down must preserve the invariant under test (e.g. don't shrink
  `pool_blocks` below what the pin/eviction path needs to trigger) — check
  the memory-formula arithmetic still holds at the smaller scale.
- A minimal repro that stops reproducing the symptom is itself a finding
  (the bug needs the larger scale) — don't force a false negative.

---

## H-3 · Feature-disable A/B

**TRIGGER — reach for this when:**
- A regression appeared after enabling/changing a feature (a new code path,
  a flag, a kernel variant) and you need to confirm THAT feature — not
  something else in the same commit — causes the symptom.

**TECHNIQUE — same config, flip only the suspect feature flag off vs on:**
- Use the exact same server args/sampling/model/dataset for both runs;
  change nothing except the one flag under suspicion.
- Look up the exact `LAIATH_*`/`RUST_*` env var via `laiath-env-flag-reference`
  (`skills/debug/laiath_env_flag_reference/SKILL.md`) before guessing a name.
- A-B disagreement (fails ON, passes OFF) CONFIRMS the feature as the cause;
  agreement (fails both ways) REFUTES it and points elsewhere.

**GOTCHAS:**
- Don't conflate "disabling the feature masks the symptom" with "the feature
  IS the root cause" — still localize file:line inside the feature before
  writing the fix.
- Cheaper than a full cross-commit bisection when the suspect feature is
  already known/flagged.

---

## Output (one line)

After matching your symptom to the hints above:
- **Match** → name it (e.g. `H-1 applies · hidden-state diff`) and use it.
- **No match** → `no debug-hint match · proceeding` and continue.

Never let this card expand beyond terse TRIGGER / TECHNIQUE / GOTCHA blocks.
