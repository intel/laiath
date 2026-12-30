# .harness Skill Index

> One row per skill. The YAML column is the authoritative pointer: open the yaml
> to get `name`, `description`, `scope`, `prerequisites`, `tags`, and the
> `source:` field that points at the human-readable SKILL.md.

**Total: 71 skills, 4 categories** (kernel skills are in `.harness/INDEX-kernel.md`)

> **Kernel skills** live in a separate index: **`.harness/INDEX-kernel.md`**
> (entry point `skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/SKILL.md`), loaded only by the
> `kernel-design-impl` agent. Membership is by **domain**: the `kernel-basic`,
> `kernel-specific`, and `kernel-toolchain` domains are the SYCL-ESIMD
> kernel-developing skill set and live in `INDEX-kernel.md`. **Domain — not scope
> — decides:** many inference/tooling skills `scope.read` the kernel tree
> `laiath/crates/laiath-kernels/` for context (e.g. `S-012 gguf-forward-pass`,
> `S-013 qwen35-model-internals`) yet are NOT kernel skills, so they stay here
> under their own domain. The lone exception: `S-311 llm-roofline-analyzer` is
> `kernel-toolchain` by domain but is a brainstorm-phase analysis tool (empty
> scope), so it is filed under `tooling` in this index.

## inference (17)

| ID | Name | YAML |
|----|------|------|
| S-012 | laiath-gguf-forward-pass | .harness/skills/definitions/inference/gguf-forward-pass.yaml |
| S-013 | laiath-qwen35-model-internals | .harness/skills/definitions/inference/qwen35-model-internals.yaml |
| S-014 | laiath-uma-memory-management | .harness/skills/definitions/inference/uma-memory-management.yaml |
| S-547 | laiath-memory-per-tag-tracking | .harness/skills/definitions/inference/memory-per-tag-tracking.yaml |
| S-548 | laiath-memory-leak-detection | .harness/skills/definitions/inference/memory-leak-detection.yaml |
| S-549 | laiath-memory-prometheus-surface | .harness/skills/definitions/inference/memory-prometheus-surface.yaml |
| S-550 | laiath-memory-cross-cdylib-observability | .harness/skills/definitions/inference/memory-cross-cdylib-observability.yaml |
| S-560 | trace-skill | .harness/skills/definitions/inference/trace-skill.yaml |
| S-576 | quality-debug-flow | .harness/skills/definitions/inference/quality-debug-flow.yaml |
| S-577 | debug-decision-tree | .harness/skills/definitions/inference/debug-decision-tree.yaml |
| S-580 | laiath-env-flag-reference | .harness/skills/definitions/inference/laiath-env-flag-reference.yaml |
| S-595 | live-capture | .harness/skills/definitions/inference/live-capture.yaml |
| S-611 | laiath-new-arch-prefill-playbook | .harness/skills/definitions/inference/new-arch-prefill-playbook.yaml |
| S-612 | laiath-qwen4moe-model-internals | .harness/skills/definitions/inference/qwen4moe-model-internals.yaml |
| S-613 | laiath-kernel-reuse-levels | .harness/skills/definitions/inference/kernel-reuse-levels.yaml |
| S-615 | laiath-optimization-mandatory-items | .harness/skills/definitions/inference/optimization-mandatory-items.yaml |
| S-616 | laiath-optimization-lessons-qwen4 | .harness/skills/definitions/inference/optimization-lessons-qwen4.yaml |

## meta (9)

| ID | Name | YAML |
|----|------|------|
| S-023 | model-match | .harness/skills/definitions/meta/model-match.yaml |
| S-534 | laiath-evidence-standard | .harness/skills/definitions/meta/laiath-evidence-standard.yaml |
| S-535 | laiath-output-contract-template | .harness/skills/definitions/meta/laiath-output-contract-template.yaml |
| S-574 | llama-qwen-q4km-ref | .harness/skills/definitions/meta/llama-qwen-q4km-ref.yaml |
| S-585 | research-cycle | .harness/skills/definitions/meta/research-cycle.yaml |
| S-593 | harness-monitor-flow | .harness/skills/definitions/meta/harness-monitor-flow.yaml |
| S-594 | harness-monitor | .harness/skills/definitions/meta/harness-monitor.yaml |
| S-608 | telemetry-forensics | .harness/skills/definitions/meta/telemetry-forensics.yaml |
| S-614 | design-alignment-playbook | .harness/skills/definitions/meta/design-alignment-playbook.yaml |

## tooling (14)

| ID | Name | YAML |
|----|------|------|
| S-590 | modelenable-tier-run | .harness/skills/definitions/tooling/modelenable-tier-run.yaml |
| S-589 | sglang-xpu-gguf-deploy | .harness/skills/definitions/tooling/sglang-xpu-gguf-deploy.yaml |
| S-531 | laiath-fair-benchmark | .harness/skills/definitions/tooling/laiath-fair-benchmark.yaml |
| S-533 | laiath-prod-incident-triage | .harness/skills/definitions/tooling/laiath-prod-incident-triage.yaml |
| S-586 | new-model-enable-conformance | .harness/skills/definitions/tooling/new-model-enable-conformance.yaml |
| S-311 | llm-roofline-analyzer | .harness/skills/definitions/kernel-toolchain/llm-roofline-analyzer.yaml |
| S-587 | cross-host-perf-divergence | .harness/skills/definitions/tooling/cross-host-perf-divergence.yaml |
| S-597 | remote-build-test | .harness/skills/definitions/tooling/remote-build-test.yaml |
| S-598 | platform-measure | .harness/skills/definitions/tooling/platform-measure.yaml |
| S-599 | staged-enable-tools | .harness/skills/definitions/tooling/staged-enable-tools.yaml |
| S-600 | platform-profile | .harness/skills/definitions/tooling/platform-profile.yaml |
| S-609 | prefill-clock-and-acceptance | .harness/skills/definitions/tooling/prefill-clock-and-acceptance.yaml |
| S-610 | xe-gpu-fault | .harness/skills/definitions/inference/xe-gpu-fault.yaml |
| S-615 | remote-container-pylib | .harness/skills/definitions/tooling/remote-container-pylib.yaml |

## commands (32)

In-repo Claude Code slash commands under `.claude/commands/laiath/`.
Invokable as `/laiath:<name>` in Claude Code sessions. Unlike the other
categories which mirror external submodule SKILL.md files, these are
process/meta tools that live with the repo.

| ID | Name | YAML |
|----|------|------|
| S-504 | brainstorm | .harness/skills/definitions/commands/brainstorm.yaml |
| S-505 | break-loop | .harness/skills/definitions/commands/break-loop.yaml |
| S-509 | code-review | .harness/skills/definitions/commands/code-review.yaml |
| S-510 | create-command | .harness/skills/definitions/commands/create-command.yaml |
| S-511 | finish-work | .harness/skills/definitions/commands/finish-work.yaml |
| S-512 | add-skill-or-knowledge | .harness/skills/definitions/commands/add-skill-or-knowledge.yaml |
| S-514 | onboard | .harness/skills/definitions/commands/onboard.yaml |
| S-518 | task-design-doc | .harness/skills/definitions/commands/task-design-doc.yaml |
| S-519 | task-force | .harness/skills/definitions/commands/task-force.yaml |
| S-530 | feature-registry-update | .harness/skills/definitions/commands/feature-registry-update.yaml |
| S-537 | wl-test-add | .harness/skills/definitions/commands/wl-test-add.yaml |
| S-540 | wl-test-add-marker | .harness/skills/definitions/commands/wl-test-add-marker.yaml |
| S-541 | release-notes | .harness/skills/definitions/commands/release-notes.yaml |
| S-542 | release-notes-wl-case-gen | .harness/skills/definitions/commands/release-notes-wl-case-gen.yaml |
| S-543 | release-notes-wl-run | .harness/skills/definitions/commands/release-notes-wl-run.yaml |
| S-544 | release-notes-wl-analyze | .harness/skills/definitions/commands/release-notes-wl-analyze.yaml |
| S-545 | release-notes-render | .harness/skills/definitions/commands/release-notes-render.yaml |
| S-546 | release-notes-pipeline | .harness/skills/definitions/commands/release-notes-pipeline.yaml |
| S-551 | build-laiath-api | .harness/skills/definitions/commands/build-laiath-api.yaml |
| S-552 | start-laiath-api | .harness/skills/definitions/commands/start-laiath-api.yaml |
| S-554 | feature-toggle | .harness/skills/definitions/commands/feature-toggle.yaml |
| S-555 | stop-laiath-api | .harness/skills/definitions/commands/stop-laiath-api.yaml |
| S-556 | evidence-driven-verification | .harness/skills/definitions/commands/evidence-driven-verification.yaml |
| S-561 | run-ci-local | .harness/skills/definitions/commands/run-ci-local.yaml |
| S-565 | rules-reminder | .harness/skills/definitions/commands/rules-reminder.yaml |
| S-568 | run-case-local | .harness/skills/definitions/commands/run-case-local.yaml |
| S-573 | debug-hints-reminder | .harness/skills/definitions/commands/debug-hints-reminder.yaml |
| S-578 | memory-formula | .harness/skills/definitions/commands/memory-formula.yaml |
| S-579 | news-generation | .harness/skills/definitions/commands/news-generation.yaml |
| S-584 | wl-catalog-add | .harness/skills/definitions/commands/wl-catalog-add.yaml |
| S-591 | validation-testset | .harness/skills/definitions/commands/validation-testset.yaml |
| S-607 | telemetry-audit | .harness/skills/definitions/commands/telemetry-audit.yaml |
