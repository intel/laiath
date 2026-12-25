---
type: reference
---

# Standalone Prompt Templates by Task Type

Pick the file that matches your goal, copy the block between `--- copy from here ---` and `--- copy to here ---`, replace the `{{BLANKS}}`, and paste it directly into Claude Code.

Every file includes:
1. **What the harness will run** (ASCII workflow tree of stages and subagents)
2. **Copy-and-fill template** (ready to paste, aligned with LAIATH's autonomous hook gates)
3. **Filled-in example** (concrete prompt showing how to fill in the blanks)
4. **How to verify "done"** (exact read-only status commands)

## Choose a template

| Goal | Task type | Prompt file | Hardware needed |
| --- | --- | --- | --- |
| Enable a new model or architecture (GGUF / HF / paper) | `model-enable` | [`model-enable.md`](model-enable.md) | Intel GPU (local or remote) |
| Build a major engine feature, API/contract change, or perf target | `feature-enable` | [`feature-enable.md`](feature-enable.md) | Intel GPU (local or remote) |
| Add a small engine feature (`<= 2` work packages, `<= ~8` files) | `feature-lite` | [`feature-lite.md`](feature-lite.md) | Intel GPU (for E2E) |
| Fix a bug, crash, or failing test command | `debug` | [`debug.md`](debug.md) | Matches failing command |
| Review an external pull request (`R0`–`R7`) | `pr-review` | [`pr-review.md`](pr-review.md) | Intel GPU (for `R4` runs) |
| Profile hotspots and optimize a quality-ready model/feature | `perf` session | [`perf-optimize.md`](perf-optimize.md) | Intel GPU + profiler |
| Edit or refactor documentation | `doc` | [`doc.md`](doc.md) | CPU only (any laptop) |
| Run a benchmark or A/B measurement (no code change) | `experiment` | [`experiment.md`](experiment.md) | Matches measurement |
| Edit harness scripts, hooks, tooling, or investigate | `general` | [`general.md`](general.md) | Usually CPU only |
| Study a paper or compare designs (interactive, zero code edits) | `--workflow research` | [`research.md`](research.md) | CPU only (any laptop) |

## Quick tips for better first-try runs

- **Name the hardware target up front** (for example *"Panther Lake iGPU (Linux, local)"* or *"Arc Pro B70 (Linux, remote)"*) so the harness runs host readiness right away.
- **Give raw errors, not summaries** when debugging — the `debug` agent checks whether the failure signal itself is trustworthy before patching.
- **State observable acceptance criteria** (commands, expected tokens/fields, or speed targets) rather than vague goals like *"make it work"*.
- **Do not add "Wait for my OK before editing"** — LAIATH enforces an autonomous workflow and pauses automatically only for credentials, secrets, resource access, authorizations, and built-in confirmations (`platform-confirm`, `roadmap-confirm`, `pr-run-confirm`, `fix-publish`).

← Back to [Try the harness](../try-the-harness.md)
