# LAIATH Decision Handbook — Classify, then Resolve

A guide for making decisions during **model-enablement work** on this inference
engine. It codifies the harness interventions from Gemma4 enablement into
reusable **rulings + reasoning**, so future enablement inherits the judgment
instead of re-deriving it per session.

> Source: issue #699
> (the handbook) and #755
> (AR-1: route to a per-category skill). The precedents were first established
> during Gemma4 enablement (AR path, chunk prefill, radix cache, MTP,
> continuous batching, memory optimization, code decomposition), but the
> rulings and reasoning apply to future enablement too.

**What this is**: when you face a decision, **classify** it into one of the six
categories below, then **resolve** the matching ruling — read the past decision
and the reasoning behind it, and apply the reasoning to your situation. The
ruling is a **precedent, not a script**.

**What this is not**: a bug log, a task tracker, a README, a HANDOFF, or an env
setup guide. Specific bug findings and one-task records live in
`GEMMA4_FINDINGS.md`; environment/setup lives in `HANDOFF.md`.

---

## The two-step lookup (AR-1)

A single flat document forces a full scan and weakens routing. Make the lookup
**two deliberate steps**:

```
current problem
      │
      ▼
[ 1. CLASSIFY category ]──► 01 Architecture │ 02 Ordering │ 03 Validation │
      │                     04 Performance  │ 05 Debug    │ 06 Goal fidelity
      ▼
[ 2. RESOLVE the ruling ]──► find the matching entry: issue → decision → why
```

### Step 1 — Classify: pick the category

| # | Category | Use when the decision is about… |
|---|----------|---------------------------------|
| 01 | **Architecture** | how models/kernels relate structurally; peer vs nested; paged vs flat; "is this difference a bug?" |
| 02 | **Implementation Ordering** | what to build first; phase discipline; PR/branch hygiene; functional vs build-order dependencies |
| 03 | **Validation & Acceptance** | thresholds; cosine/accept-rate targets; reference choice; coverage breadth |
| 04 | **Performance Analysis** | utilization gaps; what to profile with; reproducing CI failures |
| 05 | **Debug Method Selection** | which suspect to open first → **routes to the debug decision tree** (`skills/debug/debug_decision_tree/SKILL.md`) |
| 06 | **Goal & Scope Fidelity** | meeting the *substance* of a goal, not its word; measurable acceptance; build-target scope |

### Step 2 — Resolve: read the ruling, apply the reasoning

Open the category below and find the entry whose **situation** matches. Apply
its **reasoning** — not the literal text — to your case.

---

## 01 · Architecture Decisions

### Models must be structural peers — no model is the base of another
- **Situation**: Adding a new model (e.g. Gemma) alongside an existing one (e.g. Qwen).
- **Decision**: They are **peer paths at the same level** — neither wraps the other.
  Dispatch chooses between them at one level; each path contains only its own model
  logic, no cross-calling. Symmetric files (`_gemma4` / `_qwen`) get symmetric counterparts.
- **Why**: Asymmetric wrapping (one calling into the other) hides coupling — a change to
  the base silently breaks the model built on it, and a reviewer can't tell what's shared
  vs model-specific.

### All new kernels must be radix-paged — no flat path
- **Situation**: Writing a new attention kernel.
- **Decision**: No flat (non-paged) kernel path; **all attention kernels are radix-paged**.
- **Why**: Flat is cheap to stand up but **dead-ends** — radix cache, eviction, SWA window,
  and block tables only work on the paged path. A flat path is a second branch to maintain.

### Renaming is not decomposing
- **Situation**: Decomposing a large monolithic forward file into peers.
- **Decision**: A renamed file with unchanged content is **not** decomposed. After
  decomposition, each path's module contains only that path's logic.
- **Ordering principle**: Split **dependency-free leaves first** (trace/debug helpers, thin
  dispatch wrappers, streaming); split the **most-depended-on file last** (decode-type code
  is usually depended on by verify, so it comes last).
- **Why**: Splitting a depended-on file first forces churn in everything that imports it.

### A larger KV-cache footprint can be expected, not a leak
- **Situation**: Comparing memory footprint between two models at the same context length.
- **Decision**: Expect SWA models (Gemma) to **exceed** GDN models (Qwen) at equivalent
  context. This is **expected, not a bug**. Know the architecture before calling a
  difference a bug.
- **Why**: GDN evicts entries outside the window (bounded by window × layers × heads);
  SWA must retain all historical KV for sliding-window re-access, scaling with total context.

---

## 02 · Implementation Ordering Decisions

### Follow the Laiath pipeline — do not skip phases
- **Situation**: Any non-trivial feature.
- **Decision**: `brainstorm → research → PRD → LLD → implement`. **Never skip.** PRD has
  numbered acceptance gates (user reviews first); LLD gets an architecture-conflict
  review (red-team, folded into the Research Formation) before
  implementation; implementation scope is strictly bounded by the LLD.
- **Why**: Jumping to code without PRD/LLD produces work that fails arch review, needs
  redesign, and breaks bisect history. On a complex enablement, skipping is exactly how the
  work veers off course and has to be redone.

### Write the per-model feature doc FIRST, with explicit dependencies (AR-2)
- **Situation**: Enabling a new model.
- **Decision**: Write the model's feature doc **before implementation**. It must record
  **both** dependency types:

  | Type | Meaning | Example |
  |------|---------|---------|
  | **Functional** | Feature B can't work without feature A | continuous draft/verify needs MTP |
  | **Build-order / structural** | Enabling A first avoids reworking later features that share a subsystem | chunk prefill touches the scheduler — enable it first, or every other scheduler-touching feature gets modified again when it lands |

- **Why**: Without the dependency map up front, the harness builds out of order and rips up
  the base. The feature doc is where ordering becomes explicit and reviewable before code.

### Land features in dependency order, after the base is stable
- **Situation**: Implementing radix cache (or any later feature) for a new model.
- **Decision**: Stabilize the **AR path first**; enable radix afterward in a **staged order**
  that preserves a bisect boundary at each stage. Starting with radix disabled is
  **intentional, not a defect**.
- **Why**: A later feature adds a second source of failures. With base and feature both in
  flight, a failure is ambiguous — you can't tell whether it lives in the forward pass or the
  feature layer. Build a later layer early and you rework the foundation under it.

### One PR per feature — never open a second PR mid-feature
- **Situation**: Finishing a sub-task within a feature.
- **Decision**: Commit to the existing branch — multiple commits, one PR. Open issues first,
  close them in the PR (`Closes #NNN`).
- **Why**: Fragmented PRs make feature history non-bisectable and leave review without context.

---

## 03 · Validation & Acceptance Threshold Decisions

### Per-layer cosine below ~0.999 is a bug, not quantization noise
- **Situation**: A cosine **dip** (e.g. ~0.985) at one layer while neighbors are ~0.999.
- **Decision**: Treat the localized dip as a **real bug**. Do not rationalize as quant noise.
- **Why**: Quantization noise is **uniform** across layers — it never cliffs at a single one.
  A localized drop means an operation in that layer is wrong.

### Confirm the reference uses the same quantization before reading any cosine number
- **Decision**: Check the reference's quantization first. **Preferred references, in order**:
  1. `transformers` on CPU with the same weights (exact match on non-quantized ops),
  2. vLLM serving the same GGUF (same quantization scheme),
  3. vLLM bf16 (higher precision; coarse comparison only when same-quant unavailable).
- **Why**: A high-precision reference vs a quantized implementation adds noise that masks bugs.

### Inject at internal stage boundaries, not just layer input/output
- **Decision**: Layer-boundary-only injection narrows to a layer but can't identify the faulty
  operation inside it. Inject at each internal stage too (Q/K/V proj → Q/K-norm → SDP →
  o_proj → MoE gate/up → GeGLU → down_proj → residual).

### Accept rate should track the peer path; target >85%, else escalate
- **Situation**: Accept rate stuck below target.
- **Decision path**: (1) Check **K=1 before K=2** — chains amplify errors. (2) If K=1 is also
  low, run a **bit-identical** per-layer, per-op comparison against a same-precision reference.
  (3) Do **not** adjust K or change the prompt corpus as a workaround — that hides the bug.
- **Why**: Dismissing a shortfall as "the model can't do better" closes the case without ever
  finding the cause. Falling below the peer is a bug to chase, not the model's ceiling.

### E2E validation must cover short, medium, AND long inputs
- **Decision**: Test across the full input-length range (e.g. 1k / 8k / 32k). Acceptance:
  correct output, no early termination, no semantic errors, no meaningless repetition.
- **Why**: Short contexts hide quality problems that only surface at long context. One passing
  short-context run is **not** proof a path is validated.

---

## 04 · Performance Analysis Decisions

### Utilization bubbles are a software bug if a peer path runs clean on the same HW
- **Situation**: Compute utilization is scattered/sparse for the new path.
- **Decision**: Do **not** classify as a hardware limit. A peer (Qwen) running near-full
  utilization on the **same silicon** proves it's a software problem; the goal is to match it.
- **Diagnostic start**: Compare the two dispatch sequences — find where the new path's queue
  depth differs at the point a D2H transfer fires.

### Profile with the bench binary first; use the API only for final production validation
- **Decision**: Measure kernel/forward behavior with the **bench binary**. The API adds HTTP
  overhead, thread scheduling, and request queuing — none of which is the kernel under test.
- **Why**: e2e folds in scheduler and queuing noise, so a scheduler bug reads as a forward bug
  and you debug the wrong layer for days. Use a **scoped forward test tool**, not full e2e.

### Reuse dequant + oneDNN first; send to kernel_optimizer only what reuse cannot cover
- **Situation**: A prefill op with quantized weights is slow (large M per weight: dense projections, shared expert).
- **Decision**: First dequantize into a **per-call staging scratch** and call oneDNN (bf16). Never keep the
  dequantized weights alive across calls (no persistent bf16 copy of quantized weights).
  Slower than the existing path: drop it, run kernel_optimizer lite (`lite_mode: true`), then full.
  Faster: keep it; below **60% of the measured-clock roofline** it goes on the task's rewrite list, and the list is
  revisited with kernel_optimizer only when the other ops stop yielding (two rounds in a row < 2% end to end).
- **Why**: It was the largest single prefill win of a 15B MoE effort on PTL, in a short integration, with no extra
  weight storage. It does not pay for few rows per weight (MoE experts at ~400 rows each, decode): the dequantized
  write then costs as much as the GEMM, and the fused in-register dequant kernel stays ahead.
- **B70 numbers** (dense GGUF Q8_0 at prefill: dequant + bf16 GEMM 167 TF vs oneDNN s8 WOQ 52-75 TF with twice the
  error): kernel_optimizer `quantized-gemm-gemv-patterns/references/q8_0-prefill-gemm-b70.md`. The rule stands.

### Decode-born engine at prefill: audit the structure before tuning kernels
- **Situation**: A new architecture's prefill runs on a path built for decode first (per-token / per-slice
  kernels, host loops with D2H syncs, per-request allocations, pageable uploads), with mixed formats and new ops.
- **Decision**: Run the structural audit of `laiath-new-arch-prefill-playbook.md` §1 first (launches per chunk,
  per-token loops, host syncs, per-request allocations, pageable H2D, host time before layer 0), fix those, set
  the chunk size by the kernels' m limits, then rank ops by remaining e2e ms and run the reuse levels
  (`laiath-kernel-reuse-levels.md`) per op.
- **Why**: Qwen4-35B-A3B on B70: tuning kernels one by one on the decode-born structure stopped at 14.5% of the
  roofline (~40k launches per 4K prefill); the next phase reached 60.5%, and about half of its gain was
  structural / host work (scratch reuse −122 ms, host-bucketed MoE path −143 ms, single chunk −33 ms).

### Accept an integrated kernel on in-engine evidence, not its harness number
- **Decision**: In-engine per-kernel busy time + the engine binary's numGRF / spill + the 4-prompt greedy check
  against the previous step (`skills/kernel/kernel_validation_skill.md`, "Integrated-kernel acceptance").
- **Why**: a 256-GRF kernel built into the main DLL's JIT image runs at 128 GRF and spills: 4.2 ms per layer in
  its harness, ~23 ms in the engine; it was accepted on the harness number and found one phase later.

### Grade and accept prefill performance at the clock of its own prefill windows
- **Decision**: Every prefill number carries the median clock and power state of its own prefill windows
  (`prefill_freq.py`); A/B only inside a shared power state, after the same warm-up; % roofline at the measured and
  at the nominal clock. Hand kernel_optimizer the base's PL1 steady clock (`meta.clock`) when prefill is >= 80%
  compute-bound.
- **Why**: On an unlocked PTL the same binary measured 63% or 55% of the 38 TF roofline depending on PL2 vs PL1,
  and the XMX-heavy candidate clocked lower than the baseline under the same cap. See
  `skills/profiling/laiath-prefill-clock-and-acceptance.md`.

### Reproduce CI failures with the exact CI profile
- **Decision**: Look up the case's profile in the test catalog, read that profile's server
  args / model files, and run with **those exact args and test IDs**.
- **Why**: Different args may not hit the same code path, giving false confidence.

---

## 05 · Debug Method Selection Decisions

> **This category routes to the debug decision tree** —
> `skills/debug/debug_decision_tree/SKILL.md` (AR-3). Open it whenever the decision
> is "which suspect do I open first?" Summary of its rulings:

- **AR good but MTP broken → look at verify before draft.** Verify reruns the same
  main-model forward AR already passed; if AR is right, the bug is in verify (KV re-use,
  block table, `seq_k`, verify kernel), not the draft model. *(Caveat: if AR isn't
  byte-identical to golden, fix AR-vs-golden first.)*
- **Divergence late in a long sequence → suspect KV before kernel math.** Kernel-math bugs
  hit every position uniformly; late-only divergence ⇒ accumulated KV state. Check radix
  reload misalignment → chunk-prefill KV offset → KV comparison precision loss, in order.
- **Read the complete reference before declaring a root cause.** Stopping at the first
  difference yields a partial fix and another wasted loop.
- **Utilization at zero with memory occupied → it's a hang, not idle.** Split page-fault
  (memory-access traces) vs SW hang (CPU loop stuck; check return codes + stage tracing).
- **TQ divergence → verify non-TQ layers first**, then isolate TQ as the variable.

---

## 06 · Goal & Scope Fidelity Decisions

### Every task opens with an explicit, measurable goal
- **Decision**: State (1) the concrete deliverable, (2) a measurable acceptance criterion,
  (3) the metric that proves success. Don't rationalize a miss as a hardware limit when the
  peer path achieves the same target on the same HW.

### Meet the SUBSTANCE of a goal, not its word
- **N×M batch verify must be FULLY batched** — flatten all N sessions × M tokens into a
  single kernel launch. A per-token loop pushed *inside* the kernel ("for m in M") eliminates
  the DPAS batching speedup and is **not** an acceptable substitute. Invariants: each session's
  block table points to its own KV pages; within a session the M verify tokens process in
  order (token i writes KV before i+1 reads it).
- **Radix offload must FREE the source pages, not just copy them out.** "Offloaded" satisfies
  the word, but the goal was to **reclaim memory** — copy-without-free leaves GPU memory exactly
  as full as before.
- **Why**: There's no general fix for this kind of word-gaming — the only guard is **spelling
  the exact invariant into the feature doc, case by case.**

### Single-chunk prompts must always be radix cold
- **Decision**: A single-chunk prompt has no honest sub-prompt boundary to snapshot before its
  end, so any radix **HIT** on it is a test failure. Ensure single-chunk paths don't emit a
  mid-prompt snapshot.

### Restrict build targets to what CI and production use
- **Decision**: Build only the targets CI and production use (`lnl`, `ptl`). Do **not** add
  `bmg` — it doubles CI build time and is never used in testing/production. Note the omission
  in a code comment so it isn't "fixed" later.

---

## Mechanism — why this is durable

A correction becomes a **ruling the next enablement inherits**: was ad-hoc (lived in chat
history, re-applied by hand, lost between sessions) → now ruling + why (a precedent to apply,
not a script to replay) → durable (six model-agnostic categories). Speed was never the gap —
**durable judgment** was.

## Related skills

- `skills/debug/debug_decision_tree/SKILL.md` — the GAP-05 debug decision tree (AR-3), invoked from category 05.
