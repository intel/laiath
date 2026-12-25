---
name: research-cycle
description: "Run the rolling-feature-pool research cycle: harvest new external signal (vLLM merged PRs, SGLang merged PRs, arXiv, HF Daily Papers, and new hf-mirror weights -- spec-decode drafters / LoRA / quants -- for our supported base models, with a quant-fit estimate), drop anything already tracked in docs/features/feature-registry.yaml or already seen in docs/features/feature-pool.md, then score survivors and append a new dated section to feature-pool.md. TRIGGER when the user asks to run a research cycle, refresh the feature pool, or check for new external features/papers/PRs worth considering. Mandatory Fit-Check stage before any candidate gets a priority score -- see feature-pool.md's own \"Fit-Check stage\" section, which this skill's scoring step must follow. Distinct from /laiath:feature-registry-update, which edits the registry itself, not the pool."
---

# Research Cycle — Rolling Feature Pool

Maintains `docs/features/feature-pool.md` as a living backlog of external signal
(papers, upstream PRs) that hasn't yet been triaged into
`docs/features/feature-registry.yaml`. Two-stage workflow: a mechanical script
does the fetch/dedup, an agent does the judgment (scoring requires reading
abstracts/PR bodies, which a regex can't do).

## Stage 1 — Mechanical fetch (script)

```bash
python .harness/scripts/research_cycle.py               # JSON to stdout, 14-day window
python .harness/scripts/research_cycle.py --days 14      # override window
python .harness/scripts/research_cycle.py --out FILE     # also write JSON to a file
python .harness/scripts/research_cycle.py --skip-github  # skip vLLM/SGLang (proxy down)
```

Requires the corporate proxy (`$https_proxy`) reachable and
`gh` CLI authenticated (for the vLLM/SGLang sources). Individual source
failures are reported in `source_errors` and are not fatal — a proxy hiccup on
one source doesn't kill the run.

The script:
1. Fetches last-N-days signal from all 5 sources with the validated
   noise/signal title filters (see script docstring for the exact patterns).
   The fifth, **hf-mirror weights**, is not a paper/PR feed: for every base
   model in `docs/models/supported-models.yaml` it lists new
   hf-mirror.com repos that are related weights — speculative-decoding
   drafters (DFlash/EAGLE/MTP/Medusa/...), LoRA adapters, and new quantized
   builds — via the HF `base_model:{finetune,adapter,quantized}:<repo>` tag
   relation plus name searches (for drafters that don't link `base_model`).
   Plain finetunes are dropped as noise. **Keep that yaml in sync with the
   models LAIATH actually serves, and their served quants** — it is the only
   thing that scopes this source. Source of truth is the served-model share
   (list the `*.gguf` files under `$LAIATH_MODEL_DIR` on the serving box);
   re-sync it at the start of a cycle if models were added. Each row also
   carries `base_already_have` (drafters/variants we already ship, e.g. MTP,
   DFlash2): compare a new drafter against those before calling it a gap.
2. Drops any candidate whose title fuzzy-matches a `feature-registry.yaml` row
   (`feature_id`/`feature_name`/`known_gaps`), or whose `dedup_key` (arXiv ID /
   PR URL / `hfw:<repo id>`) is already in `feature-pool.md`'s frontmatter
   `seen_keys`. Weights skip the fuzzy registry match (a new DFlash drafter for
   a supported model must not be dropped just because "DFlash" is tracked);
   Step 0 judges them instead.
3. Emits surviving candidates as JSON (`source`, `title`, `url`, `date`,
   `summary`, `dedup_key`) — **unscored**. `hf-mirror-weights` rows also carry
   `base_model`, `base_supported_quants`, `kind` (spec-decode / lora / quant),
   `is_gguf`, `trained_precision` and `quant_fit`.

## Stage 2 — Fit-Check + scoring (agent, mandatory, do not skip)

**No candidate gets a priority score without this step.** This is the
procedural rule the pool's own methodology section documents, added after
scores were previously assigned from title/abstract plausibility alone and
turned out wrong on inspection.

Fit-Check is two ordered sub-steps, and **Step 0 always runs first and is a
hard gate** — a candidate that fails it is discarded before Step 1 is even
attempted, no matter how cheap or clean Step 1 would have been:

- **Step 0 — Feature framing (gating, mandatory, do not skip):** A kernel, a
  PR, or a paper's technique is never itself the thing that justifies action
  — it is only ever in service of some feature. Before checking any
  mechanism, ask: *what feature does this candidate actually belong to, and
  is there independent evidence LAIATH needs that feature* — a tracked
  registry gap with real demand behind it, an actual user/workload ask, a
  product decision — **that exists without reference to what some upstream
  project happened to build?** "vLLM/SGLang shipped this" or "this paper
  proposes this" is never itself that evidence. If no independent feature-need
  case exists, discard the candidate here — do not proceed to Step 1, and do
  not score it. This is the step that catches "SGLang has a kernel for X, so
  maybe we need X" reasoning, which is backwards: the direction must always be
  need → feature → (only then) mechanism, never mechanism → feature → need.
- **Step 1 — Mechanism check (only for candidates that passed Step 0):**
  Once a real feature-need is independently established, check whether the
  candidate's specific mechanism/precondition applies to LAIATH's actual
  code — this determines *how much it costs*, not *whether to do it*.
  - **PR-sourced candidates** (vLLM/SGLang): read the actual PR diff/body and
    check its concrete precondition (a specific kernel, dispatch mechanism,
    ring buffer, cache format, etc.) against LAIATH's real code — grep/read
    the relevant `laiath/crates/**` or `sycl/**` file, don't infer from the
    title. This is cheap and mechanical: PRs name one specific thing to check.
  - **Paper-sourced candidates** (arXiv/HF Daily Papers): read the full paper
    (not the abstract — the abstract is a Step-0 sanity check at best, never
    sufficient for a mechanism verdict), identify the paper's **core
    algorithmic contribution** (the thing the title/abstract actually claims),
    and separate it from any **ablation-table engineering optimizations** the
    authors used to demonstrate speedup (fused kernels, graph-capture/replay,
    a specific vendor's compiler stack, etc.) — those optimizations are not
    the feature, they are implementation choices for *that paper's*
    reference stack, and are irrelevant to whether the core contribution fits
    LAIATH. Do not let a mismatch on an incidental optimization (e.g. "we
    don't have library X the authors used") stand in for a verdict on the
    actual algorithm. Check the core contribution's real precondition against
    LAIATH's actual architecture (e.g. does it assume a K/V cache shape or
    attention structure LAIATH's supported models don't have), and check
    whether LAIATH already does something equivalent under a different name
    before assuming it's missing.
  - **Weights-sourced candidates** (`hf-mirror-weights`): Step 0 is usually
    satisfied for drafters/LoRA of a supported model when the underlying
    feature (e.g. DFlash, MTP, LoRA serving) is a tracked registry feature —
    cite that row. Step 1 is then about the *artifact*: read the model card
    and `config.json` for (a) architecture/vocab match with our base, (b)
    the loader format LAIATH can consume (GGUF vs safetensors → conversion
    cost), and (c) **what precision the weights were trained/calibrated
    against**. Record this as a **Quant-fit** estimate on the row, from the
    script's `quant_fit` hint corrected by the model card:
    - `exact` — trained/built for a quant LAIATH serves (e.g. a Q4_K_M GGUF
      drafter for our Q4_K_M base). Best expected acceptance/quality.
    - `near` — GGUF in another quant, or bf16/fp16-trained weights. Usually
      transfers (the drafter/adapter sees the same model family), with some
      acceptance-rate or quality drift against our quantized base.
    - `weak` — FP8/AWQ/GPTQ/other-format-trained, or a drafter trained
      against a materially different target. Might work, but expect more
      drift plus conversion work.
    - `unknown` — card doesn't say. Treat as `near` with lower confidence.
    Quant-fit is **not a gate**: a non-exact match is not discarded, because
    off-quant weights often still fit. It feeds the score (see below) and
    must be stated in the rationale, along with whether it is measured
    (card reports acceptance/eval on that quant) or only inferred.
- Tag every row `Fit-Checked: Yes` / `Partial` / `No` / `Discarded (no
  feature-need)` / `Discarded (mechanism mismatch)` in the table — these two
  discard tags are not interchangeable and must not be collapsed into one
  generic "Discarded": `Discarded (no feature-need)` means Step 0 failed (no
  independent evidence LAIATH needs the underlying feature at all — the
  candidate's mechanism was never even checked); `Discarded (mechanism
  mismatch)` means Step 0 passed or wasn't in question (e.g. a PR tuning an
  already-needed, already-shipped capability) but Step 1 found the specific
  precondition/mechanism doesn't apply to LAIATH's real code or hardware
  target. Only `Yes` rows that passed Step 0 get a trustworthy 4-axis score;
  `No` rows are explicitly title/abstract-level placeholders and must say so
  in the rationale; either `Discarded` variant gets no score at all. For
  visual scanning, strike through the **Candidate** column's title (not text
  buried in the Rationale column) for every discarded row, consistently — the
  Fit-Checked column is the source of truth for status, the strikethrough is
  just a table-scanning aid and must agree with it.

Score `Fit-Checked: Yes` candidates on the 4-axis rubric (TTLT / Energy /
Effort / Agentic) documented in `docs/features/feature-pool.md`'s "Scoring
rubric" section — do not duplicate that rubric here, it's the single source
of truth so it can't drift out of sync with this skill.

For weights rows, apply Quant-fit **inside** the existing axes rather than as a
fifth axis: it lowers **TTLT** confidence for spec-decode (acceptance rate
drives realized speedup — `exact` keeps the paper/card number, `near` discount
it, `weak` discount more) and raises **Effort** when conversion to GGUF or a
loader change is needed. Say which discount was applied and why in the
rationale. Also include a `Quant-fit` column in the cycle's table for weights
rows.

## Stage 3 — Write the result

Append one new dated `## Cycle: YYYY-MM-DD` section to
`docs/features/feature-pool.md` with the scored table, and update the
frontmatter `seen_keys` list with every `dedup_key` evaluated this cycle
(accepted or discarded — so it's never re-litigated next cycle) and
`last_run`.

## Explicitly out of scope

- Editing `docs/features/feature-registry.yaml` itself — that's a human/
  `/laiath:feature-registry-update` decision, this skill only proposes into
  the pool.
- Embedding-based dedup — today's dedup is fuzzy title-match + explicit
  `seen_keys`, a known limitation for large windows.
