---
type: arch_decision
---
# Feature enable by path: dependency chain, checkpoints, score table, session flow

Status: design reference. Companion to `docs/architecture/capability-model.md` and `docs/architecture/epic-summary.md`. Authoritative sources: `.laiath/scripts/capabilities.py` (vocabulary: `FEATURE_PATHS`, `PATH_PARTS`, `PATH_TITLES`, `SCORE_ROWS`, `score_totals`), `.laiath/scripts/scope_validate.py` (rules `scope-path-form`, `scope-path-cover`, `scope-path-order`), `.laiath/scripts/epic.py` (prds, summary, `session-prompts.md`, `context`), `.laiath/acceptance-catalog.json`.

## Paths and parts

A feature-enable (FE) task is split by path, never by module. Three paths in a fixed order, each with checkpoint parts:

| Path id | Title | Parts | Old stage name |
|---|---|---|---|
| `ar` | AR path | `ar` | S0 |
| `spec_solo` | speculative decoding solo path | `spec_solo` | S1 |
| `batch` | batching path | `cb_ar`, `cb_spec` | S2, S3 |

Rule: never start path k+1 until path k's checkpoints pass on the target model; a later path that "works" on top of a broken earlier one only hides the bug. The coupled modules (offload, KV cache, engine, kernel, ...) are one top-level `feature_modules` list in `scope.json`; every path stage holds all of them, so a feature is never split by module. An FE scope always has a path roadmap; a path the feature does not need is listed in `paths_dropped` with a reason.

## The verify trap: N x M must be one fused path

| Path | N (sessions) | M (tokens/session) | Part | Status if it is the only verify |
|---|---|---|---|---|
| `verify_seq_*` | 1 | k+1 | spec_solo | OK for spec_solo, wrong for cb_spec |
| `batched_decode_n_sessions_*` | N | 1 | cb_ar | AR only, not a verify |
| `batched_verify_n_sessions_m_*` / `batched_verify_n_m_*` | N | k+1 | cb_spec | the required path |

Known entry points (verify they still exist before relying on them; function names were grep-checked 2026-10-22):
- Qwen: `forward/qwen/verify.rs` `batched_verify_n_sessions_m_qwen`; GDN kernels `laiath_esimd_gated_delta_net_bf16_batch_n_m_verify[_f32state]`, `laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify` (`laiath-kernels/src/`).
- Gemma4: `forward/gemma4/verify.rs` `batched_verify_n_sessions_m_gemma4`, `forward/gemma4/batched_decode.rs` `batched_verify_n_m_gemma4`.

Red flags that verify is only half-batched:
- A Rust loop over sessions calling `verify_seq` / per-session verify inside the cb_spec path.
- A loop over the M draft positions calling a 1-token batched decode.
- Kernel launched with `batch_n` > 1 but `seq_q` all 1 (session axis only), or `batch_n == 1` with `seq_q = M` (sequence axis only).
- Per-layer kernel launch count grows with N or M (must be constant per layer).
- A layer type (attention, GDN/linear-attn, SWA, MoE, norm, embedding) with an N x M kernel while another still falls back per session or per token. GDN needs the `*_verify` kernel with per-token state snapshots (`state_per_tok_ptrs`), not only the plain `batch_n_m` one.
- Attention FA token cap: N x M must fit it (existing test comment `N*M=12 <= 15`); above the cap the split must still be batched, not per session.

## ar

Catalog entry `fe-path-ar`.
- Output text is sane; read `response_preview` yourself. Control-marker leakage (`<|channel>`, `<turn|>`, `<eos>`, `im_start`) or n-gram repetition = FAIL.
- Greedy output with the feature ON equals the feature-OFF AR run / reference engine / HF on a fixed prompt set (token level; first divergence logged).
- Long-context prompt and multi-turn chat template correct.
- Record AR tok/s as the perf baseline (discard the cold JIT warmup run).

## spec_solo

Catalog entry `fe-path-spec-solo`; perf ratio `fe-path-spec-solo-speedup`.
- Draft head / draft weights loaded, weights and quant verified against the reference when the feature loads them.
- Losslessness: N=1 greedy speculative output equals AR output byte for byte.
- Accept rate per position logged and plausible against the reference.
- KV / GDN / feature state rollback after a reject is correct (rejected tokens leave no state).
- Tool-call terminator tokens after `</tool_call>` are clean (no `im_start` / `endoftext` leak).
- Speedup over AR > 1 at the target k (ratio case, see Perf per path).

## cb_ar

Catalog entry `fe-path-cb-ar`; perf ratio `fe-path-cb-scaling`.
- N in {1,2,4} batched output equals N independent AR runs (greedy, token-identical).
- Sessions with different lengths, joining and leaving mid-run.
- No GPU page fault / TDR at N=4: diagnose, never cap N.
- Per-session KV and GDN state isolation (no cross-session bleed).
- Throughput scales against N=1; VRAM per N within the plan-derived budget.

## cb_spec

The critical part. Catalog entry `fe-path-cb-spec`; perf ratios `fe-path-cb-scaling`, `fe-path-cb-spec-fused-verify`.
- Draft side: `batch_draft` runs all N sessions in one pass (not a per-session loop).
- Verify side, fused N x M: one forward over N sessions x M tokens; the kernel / launch count per layer does not scale with N or M.
- Every layer type uses its N x M kernel (attention, GDN `*_verify`, conv1d, SWA, MoE, norms, lm_head / argmax).
- Equivalence test exists and passes: batched N x M verify next-tokens equal per-session `verify_seq` for every (session, position). Reference tests: `cb_batch_n_m_verify_ud_equiv_test.rs`, `cb_batch_n_m_verify_paged_equiv_test.rs` (`laiath-core/tests`). Write the equivalent for a new model; do not reuse and assume.
- Equivalence holds for N in {1,2,4} x M in {2,3} including ragged accept lengths across sessions.
- Per-session rollback after partial accept (the GDN per-token snapshot selects each session's state); mixed-accept batch (one session fully accepts, another rejects at position 0).
- N x M above the attention FA token cap is still one batched path.
- Special-token cleanliness under N >= 2 (known past bug: batched N-session verify corrupting the post-`</tool_call>` terminator while solo was clean); test with N >= 2 and a tool-call workload.
- Determinism: a repeat run gives identical output at least 2x (R2R) when a kernel changed.
- The testset names the case that catches a sessions-only or sequence-only verify.

## Layered features

Other features (cascade attention, radix / prefix cache, KV quant, expert offload, chunked prefill, VLM) are score rows or `feature_modules`, re-checked against the ar, spec_solo and batch checkpoints with each ON; they never become a stage of their own.

## Score table

Each path stage carries `score`: `{"rows": [{"row", "engine", "kernel"} x 8]}` in `SCORE_ROWS` order: `basic_ar`, `spec_decode`, `prefix_cache`, `concurrency`, `offload`, `kv_cache`, `modality`, `extra`. `engine` and `kernel` are non-negative numbers. `capabilities.score_totals(score)` derives the row subtotals, the engine and kernel sums and the total; totals are never stored. The stage prd prints the table and `- score total: T`; the epic summary and the monitor epic table show path and total per stage.

### Score source

The user's feature scoring table is the reference; scope drafts per-path points and the user confirms or replaces them; no point rubric is invented. The table is an image outside the repo; the user confirms the points at the roadmap confirmation.

## Flow

1. Analysis session: scope reads the feature and drafts `feature_modules`, the path roadmap (stages with `path`, `path_parts`, `score`, `depends_on` chained in path order) and `paths_dropped`. `scope_validate.py` checks form, cover and order.
2. The user confirms the roadmap and scores once (`epic.py confirm <parent> --by user`); the same message asks the mode. Path mode (one session, no children, no `session-prompts.md`) is the default of a feature-enable task; sub-sessions are chosen with `epic.py confirm <parent> --by user --mode epic`. `--mode` is stored only when given; without it `task_types.chosen_mode` falls back to `task_types.default_mode`.
3. Path mode: `epic.py path-start <task>` writes `<task>/path-handoff.json` (one entry per roadmap session, the v2 entry shape) and `<task>/path-prd.md`. Headless: no confirm, the `request_map` selects the sessions. Sub-sessions: `epic.py create <parent>` creates one child per stage session (quality, then perf) and writes `<parent>/session-prompts.md`; `create` and `path-start` exclude each other. After a scope revision, `epic.py path-start <task> --rebuild` keeps the finished entries and rebuilds the rest (R3-REBUILD: finished entries must stay a prefix of the new session list, else `finished sessions changed`; interactive needs a newer `roadmap_confirmed.at`, so each rebuild needs its own re-confirm).
4. Path mode: the one session walks the cursor entry (the first entry not finished): `epic.py context <task>` prints `PATH-SESSION <sid>/<session>` and its `path-prd.md` section; plan (`PATH-SESSION:` line) -> implement per WP -> Build+ULT -> validate tier0 -> tier1 -> tier2 -> check gate -> (perf session only: `epic.py perf-followup <task>`) -> `epic.py stage-exit <task> --commit <sha>`, which prints `PATH-NEXT <sid>/<session>` or `PATH-DONE`. Sub-sessions: the user pastes prompt k into a new, empty Claude session only after session k-1's `epic.py stage-exit` succeeded.
5. Stage session flow of a pasted prompt (sub-sessions): `epic.py context <child>` first (exit non-zero: stop and report), then `task.py start`, then scope projection (one `include` component per `feature_modules` entry) -> plan L1 (stage mode) -> implement per WP -> Build+ULT -> validate tier0 -> tier1 -> tier2 -> check gate -> (perf session only: the perf optimization offer, `epic.py perf-followup <child>`) -> `epic.py stage-exit <child> --commit <sha>`.

### Path mode details

- Per-session gate and ownership: every brief of a path session is named `WP-<sid><q|p><n>.md` (`q` quality, `p` perf; stage brief `WP-BUILD-ULT-<sid><q|p>.md`, driver brief `WP-V<sid><q|p><n>.md`), and a session owns the cases whose `wp:` names such a brief. `stage-exit` refuses unless the session has at least one own case, `validation-status.json` `head_commit` equals `--commit`, and `summary.gate_clear` is true (every own and earlier case fresh PASS at the exit commit). A previous session's green gate cannot pass a new quality exit.
- Base: an at-base run of a path-mode case takes the `start.head` of the case's owning session; `--base` and `LAIATH_VALIDATION_BASE` are ignored there (a note line is printed), never exported by hand. A perf session runs no at-base.
- Skip entries: every skip entry (perf skipped by the graph rule or by quote, headless `not requested:`) is written `status: pending`, `task: null`, `commit: null` with a `skip` block; it becomes `skipped` only when the entries before it are finished, so the cursor is always the first live entry. `not requested:` is valid only in a headless `request_map` file.
- Headless: a perf entry whose target is missed is accepted by `stage-exit` with a known limit (perf target missed; optimization loop not run, headless: offer answers are user-only); it stays unmet (`perf.met: false`), never shown as met.
- Known limits: the path-session brief gate is a filename gate. A FIX brief passes whatever its Files, a newly named brief of a finished session passes, and a brief forged with the cursor session's name passes. What holds: briefs of a future session are denied, and a case of a future session is a lint error (`path-future-case`). `check` review is the backstop for a mis-scoped FIX brief.

### Flexible roadmap

- Drop rules: a path not needed goes to `paths_dropped` with a reason; drop `ar` only when the feature is not reachable from the AR decode / prefill path (a spec-only feature such as a draft head gives 2 path stages, 4 sessions in sub-session mode); drop `cb_ar` only when the feature does not change batched AR decode, by `path_parts: ["cb_spec"]` plus `parts_dropped: [{part, reason}]` on the batch stage. Unsure keeps the path.
- Anchor form (`scope-path-drop-evidence`, C6 / R-DROP / R2-ANCHOR): each `paths_dropped[].reason` and each `parts_dropped[].reason` carries a `laiath/<file>:<line>` anchor (extension rs, py, cpp, hpp, h, sycl or c; the file exists and the line number is within it) naming where the feature's code is reached only under the kept paths. The rule applies to tasks created after its cutoff. "Reached only under the kept paths" is a reading judgement written by scope and reviewed by red-team and check; no tool proves it.
- `spec_solo` when `ar` is dropped: the speedup and losslessness reference is the feature-OFF AR run on the same build inside the stage's cases; the AR guarantee is the `fe-path-ar` checkpoint, feature-ON greedy AR output compared with the reference engine or HF output (not the same build). The stage prd adds the `parts: ["ar"]` entries to the spec_solo quality acceptance (R2-AR (a)), and the gate enforces them like any acceptance case.
- Perf skip: a path stage may carry `perf_session: "skipped"` with the user's verbatim `perf_session_quote` (rule `scope-path-perf-skip-noquote`). Its `basis: ratio` entries (`fe-path-spec-solo-speedup`, `fe-path-cb-scaling`, `fe-path-cb-spec-fused-verify`) move into that stage's quality acceptance; they stay `passes: 2` and are not waivable (`epic.py waive` reads roofline metrics only).

## Perf per path

Every path perf session that is not skipped by quote keeps the 60% roofline sweep (`perf-sweep`) plus its ratio entries (`fe-path-spec-solo-speedup`, `fe-path-cb-scaling`, `fe-path-cb-spec-fused-verify`; `basis: ratio` in the catalog). A ratio entry is a case pass rule (ratio of two measurements on the same build, > 1, declared `passes: 2` because timings vary), evaluated by the gate like any case. It is not a roofline metric: it has no `perf-targets.yaml` row, and `epic.py waive` does not apply to it. It is not waivable.

A perf session runs no `validation_status.py run --at-base` (the tool refuses it, exit 6): its baseline is the first measurement on the enabled commit, and post-optimization measurements are compared to it. Base-vs-enabled comparison is not a perf-session concept.

Every perf session also ends with the perf optimization offer (`epic.py perf-followup`), a per-case loop: each round takes one perf point, `profiling` ranks its hotspot (`perf-hotspots-<metric>.md`), the user answers run / next / waive / skip, and the round is recorded in the stage handoff as `perf.followup` (`perf.followup.rounds`). After an optimization the next round profiles the next point on the updated tree. Ratio entries stay non-waivable. The loop ends after at most 5 prefill rounds and 5 decode rounds (outer loop only; the kernel_optimizer attempt budget inside a round is separate), after 3 consecutive rounds without an end-to-end gain (> 0.5% on the round's point), or on a declined / waived answer; while the target is missed, the unmet points are offered again. Each round implements one optimization batch with cost budget 1.0: it packs mandatory items (`skills/pipeline/laiath-optimization-mandatory-items.md`) and the round's perf point by cost (G0-G1 0.1, G2-G3 0.2, G4 0.5, G5-G7 1.0, non-kernel 0.5), runs a light mini-test after each item, one full test at the end and bisect-reverts on failure (accuracy gate: `plan-epic-and-stage-modes.md` perf session, no BFCL inside a round); plan table `<task>/perf-batch-r<round>.md`, item G only rises across rounds, and the first round records a decision for every mandatory item (`skills/pipeline/laiath-kernel-reuse-levels.md` §3, §6). When the loop ends, `perf-followup` and `stage-exit` print `EXIT-REPORT` lines (per point: % of roofline, measured value, roofline value with penalty, target %; how to continue; a warning for points already at their target); main relays them verbatim and gives the penalty formula only when the user asks. The user may continue a finished loop with `perf-followup <child> --extend --quote "<words>"` (one more round per phase each time, recorded in `perf.followup.extensions`).

## Gate items

Before declaring a path stage done:
1. Artifact newer than the binary under test: harness rule (content-keyed freshness in `validation_status.py`; CLAUDE.md guideline 7).
2. The pass criterion inspects generated text, not only HTTP 200: harness rule (CLAUDE.md guideline 7; the `fe-path-*` entries require reading the response text).
3. Equivalence test exists, ran on the real model and passed with the declared pass count: harness rule (case `passes:`, `validation_status.py`).
4. Feature registry updated with code refs and tests for this path: catalog entry `fe-path-registry` (`docs/features/feature-registry.yaml`).

## Planning hook

At plan L1 the stage testset holds one case per path part of the stage; the cb_spec case names fused N x M verify for all layer types and the equivalence test as its pass criterion. The red-team testset review asks: "what would a sessions-only (or sequence-only) verify look like, and which case would catch it?"

Source basis: `docs/features/{cascade-attention,gemma4-mtp-speculative-decoding,feature-registry}`, `laiath-core/tests/cb_batch_n_m_verify_*`, `laiath-kernels/src/gated_delta_net.rs`. Checkpoint lists beyond the grep-checked names are guidance, refined as features are enabled.
