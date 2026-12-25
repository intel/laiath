# kernel_optimizer — Repo Guide

This document gives agents repo-level context for working in
`kernel_optimizer`. It is auto-loaded for every session whose working
directory is inside this repo — unlike `docs/*.md`, which nothing reads
automatically. If you are about to run or modify the `kernel_optimizer`
Workflow, read this file's two mandatory sections below FIRST.

## What this repo is

A **fixed-workflow** (deterministic control flow, LLM-driven judgment)
multi-agent pipeline that optimizes GPU kernels for LAIATH and pytorch (the
PyTorch pipeline — flashinfer-bench harness today, vllm/sglang/transformers
to follow). See `README.md` for the full architecture (GEAK pattern:
`workflow/kernel_optimizer.workflow.js` is the deterministic driver; every
agent's actual behavior lives in its own role file,
`workflow/roles/<agent>.md`, which the driver's prompt unconditionally
tells every agent to read first). See `docs/design-loop-tree-search.md`
for the Design Loop design, and `README.md` for validated run results.

## MANDATORY: read `docs/design-loop-tree-search.md` before touching the Design Loop

The Design Loop (`design_agent` → `impl_agent` → `verify_agent`, driven by
`kernel_optimizer.workflow.js`) grows a **tree** of attempt nodes, not a
flat log — per-node JSON under `workflow/.runs/<run_id>/memory/nodes/`,
judgment-based backtracking, `"fixed"`/`"sweep"` node types, a variable
attempt-budget cost model, and a configurable `optimization_strategy`. This
is NOT something any role file tells an agent to read (the actual
behavioral rules live directly in `workflow/roles/{design,impl,verify}
_agent.md` so agents don't need it), but if YOU (the person or agent
operating this repo, not a subagent inside a run) are about to modify the
Design Loop's driver logic, its schemas, or any of those three role files,
read `docs/design-loop-tree-search.md` first — it is the single source of
truth for *why* the tree/cost-model/threshold rules are shaped the way they
are, and skipping it risks silently reintroducing a bug already fixed once
(e.g. the two-trace-directory bug from a `..`-containing path, documented
there).

## MANDATORY: collect agent transcripts after every `Workflow()` call yourself

`workflow/copy_agent_transcripts.sh` is **not** run automatically by the
workflow, for any caller, ever — this is a harness limitation, not an
oversight (full explanation in `docs/design-loop-tree-search.md`'s "Agent
transcript collection" section). In short: the harness only reveals where
a run's raw JSONL transcripts live
(`<claude-projects-dir>/<session-id>/subagents/workflows/<harness_run_id>`)
as the synchronous return value of the `Workflow()` call that starts that
run — that path cannot be threaded into the workflow script's own `args`
(it doesn't exist yet when `args` is built) and the script has no way to
discover it afterward. `<RUN_DIR>/report.html` (the tree diagram + agent
flow) IS generated automatically as the workflow's own last step, precisely
because it only needs `RUN_DIR`, which is known before the call — the
transcripts are the one artifact that structurally cannot follow the same
path.

**Whenever you call `Workflow()` against `kernel_optimizer.workflow.js`**
(fresh or via `resumeFromRunId`), you personally are responsible for:

1. Noting the "Transcript dir" and "Run ID" printed in that call's own
   launch result, immediately.
2. As soon as the run completes, running:
   ```
   workflow/copy_agent_transcripts.sh <transcript_dir_from_step_1> <run_id_you_passed_in_args>
   ```
3. Confirming `workflow/.runs/<run_id>/agent_transcripts/` now has one
   `agent-*.jsonl` per agent call plus `journal.jsonl`.

The workflow's own final return value carries a `post_run_required_step`
field restating this exact instruction — treat seeing that field as your
cue to do it immediately, not as something already handled for you.

## Maintenance

Keep this file's two mandatory sections in sync if the underlying mechanism
changes (e.g. if a future harness version threads the transcript path into
`args`, or if the tree-search design changes materially) — update here AND
in `docs/design-loop-tree-search.md`, which remains the detailed source of
truth this file only summarizes and points to.
