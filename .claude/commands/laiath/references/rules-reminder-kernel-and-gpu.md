# Rules Reminder — Extended Kernel Routing & Shared-GPU TDR Details

Reference companion for `.claude/commands/laiath/rules-reminder.md` (do NOT open during `/loop` recall; consult only when routing kernel subagents or handling Windows TDR dumps).

---

## Kernel Subagent Model Pins, Gates & Escalation Counters

- **Model pins**: `kernel-design-impl` → `opus` (design/impl, fix from `debug` D-1's confirmed diagnosis, plus its own mechanical build/test/profile); `kernel-implement` → `sonnet` (mechanical ESIMD translation of a fully-specified design doc); `runner` → `haiku` (non-kernel build/test/benchmark/CI execution; `runner` defaults to haiku (judgment-free, below the executor threshold); main may pass an explicit `model: "sonnet"` for a command whose output needs more care; `executor` is always haiku.), `executor` → `haiku` (same work, at or above the executor threshold).
  Waiting rule (cache TTL, wait caps, poll or end the turn): docs/harness/waiting-time-playbook.md.
- **Acceptance gate (`kernel-implement`)**: sonnet-written kernel source is not done until `kernel-design-impl` (opus) diff-reviews it (race/OOB focus) AND the R2R determinism harness passes `>= 2x`.
- **Build-fix counter (`kernel-implement`)**: main tracks across fresh spawns; escalate to `kernel-design-impl` after 2 failed build/compile-fix attempts on the same failure, or immediately for correctness/race/OOB/determinism issues.
- **Kernel workflow routing**:
  - *Feature-Enable*: `kernel-design-impl` (design+doc) → `kernel-implement` (translate) → `kernel-design-impl` (build/test, review + R2R `>= 2x`).
  - *Issue-Debug*: `kernel-design-impl` (reproduce) → `debug` D-1 (root-cause diagnosis, read-only for kernel source) → `kernel-design-impl` D-2 (fix from confirmed diagnosis) → `kernel-design-impl` (verify `>= 2x` + accept). `kernel-implement` is never used in Issue-Debug.
- **Hard-bug escalation counter**: `>= 2` failed fix→verify cycles, or D-1 cannot rank a root cause → escalate to `/laiath:task-force` (`debug`) with `kernel-design-impl` participating.

---

## Shared-GPU TDR Dump Handoff Boundary

- Every GPU-touching `runner` / `executor` / `kernel-design-impl` run checks BOTH `C:\Windows\LiveKernelReports\WATCHDOG\*.dmp` AND `C:\ProgramData\Microsoft\Windows\WER\ReportQueue\Kernel_141_*` before returning.
- `runner` / `executor` (and `kernel-design-impl`'s mechanical reproduce step) reports dump existence + path ONLY — never runs `gather-tdr-info` itself.
- `debug` / `kernel-design-impl` (diagnostic-authority passes) invoke `gather-tdr-info` on the handed-off dump path and weigh `analysis` / `root_cause_hypothesis` as input rather than an authoritative verdict.
