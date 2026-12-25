# Branch G — Perf Regression (Throughput/Latency Drop, No Crash, No Wrong Output)

**Status: item 0 hardened (10-20 CPU-expert, V23), rest direction-only.** Not yet hardened by a LAIATH incident with file:line evidence.
Unlike Branches A-F, this is a menu of candidate directions to investigate, not
a deterministic "check THIS, then THAT" procedure — because unlike the
correctness-bug branches, LAIATH doesn't yet have enough closed incidents in
this symptom class to have mapped a causal order between the suspects below.
**Promote a bullet to a hardened, file:line-backed ruling the first time a
real incident confirms it** — that's how Branches A-F got built.

## Symptom
Steady-state decode tok/s or TTFT/TPOT regressed vs. the last known-good
baseline (e.g. a Benchmarks-repo run). No crash. Output is correct.

## Item 0 (hardened, task 10-20 V23) — a per-layer added cost over its gate

Shape: a new feature adds a fixed cost per layer (a sync, an export, a join)
and the measured per-layer floor (e0 = (sync ms/tok − off ms/tok) / n_layers)
exceeds its gate (about 100 µs vs 60). Do these in order:

1. **Trust the number.** Confirm both legs compare like with like (same argv,
   prompt, token count; the GPU does the same work in both). A comparison that
   changes the work is not an added cost.
2. **Additive isolation, cheapest-first.** Enqueue only the new kernel per
   layer (no pool, no host wait); then add the next piece (e.g. a zero
   combine); then remove the host wait; then join one layer later. Each
   step's delta is that piece's cost. V23: export kernel +65 µs (two
   system-scope fences, scalar f32 stores to host memory), host join stalls
   the GPU's launch-ahead +40 µs; host bookkeeping, drain and worker
   affinity were refuted this way.
3. **Prototype vs engine, at the same operating point.** Compare against the
   prototype's measured cost at matched conditions (experts per call, rung,
   substitution on/off) before calling a constant or gate wrong. A constant
   taken from a prototype at 7 experts per call does not apply at about 2
   per window (V23: engine matched the prototype at matched count, so the
   45 µs cap was the defect: Branch 0 VS4).
4. A kernel-source root cause is handed to `kernel-design-impl` through
   `kernel-debug-handoff.json`; `debug` does not edit it.

## Directions to check, roughly cheapest-first (not yet hardened)

1. **Scheduler/admission pressure.** Read `/v1/metrics` (Step 0 of
   `laiath-prod-incident-triage`, `skills/governance/laiath-prod-incident-triage.md`):
   `laiath_scheduler_rejected_total` rising or `laiath_scheduler_queue_depth_p95`
   high, with otherwise-normal per-request latency. This points at a
   concurrency/capacity config problem, not a kernel regression — check
   `--max-concurrent` / `LAIATH_DISABLE_CB` before touching any kernel.

2. **Radix cache hit-rate collapse.** `/v1/stats` `radix_cache.hit_rate`
   dropped vs. baseline (e.g. after a deploy or a prompt-shape change).
   A/B with `LAIATH_FORCE_DISABLE_RADIX` — if disabling radix makes the
   regression uniform instead of TTFT-specific, the cache was the cause, not
   kernel math. See [Branch F](branch-f-inconsistent-repeated-requests-radix.md)
   for the adjacent inconsistent-results shape of the same subsystem. A
   collapse or a case that never hits is classified by
   [Branch N](branch-n-radix-miss-config.md) (GDN slots, chunk size, KV pool,
   launch arguments) before any engine code is read.

3. **Kernel-dispatch A/B silently flipped.** Check the `[perf-defaults]`
   startup banner (`laiath-api.rs`) for `LAIATH_SDP_BF16IO`, `LAIATH_DPAS_GGEMV`,
   `LAIATH_GDN_AB_FUSED`, `LAIATH_SKIP_ROUNDTRIP` — one of these defaulting OFF
   (env override, stale build) silently regresses the fast path. Also check
   `laiath_kernel_fallbacks_total` in `/v1/metrics`: non-zero means an ESIMD
   path fell back to scalar (see the "Kernel dispatch / perf A-B" table in
   `laiath-env-flag-reference`, `skills/debug/laiath_env_flag_reference/SKILL.md`).

4. **MTP/speculative decoding disabled or ineffective.** Check
   `m5_mtp_drafted` / accept-rate metrics — a silently-disabled or
   low-accept-rate MTP path roughly halves decode throughput with zero
   correctness signal to flag it. See `/laiath:feature-toggle` for the MTP
   flag family.

5. **Genuine kernel/backend regression.** Only after 1-4 are ruled out. This
   is the expensive path: `LAIATH_PROFILE*` family (`laiath-env-flag-reference`),
   vtune-lite/VTune per-kernel attribution, escalate to `kernel-design-impl`
   per AGENTS.md.

## Delegates
- `laiath-prod-incident-triage` Step 0 (`skills/governance/laiath-prod-incident-triage.md`)
  for the metrics/stats reads.
- `/laiath:feature-toggle` (S-554) for flipping MTP/dispatch flags.
- `kernel-design-impl` agent once narrowed to an actual kernel regression.

## Related
- [Branch F](branch-f-inconsistent-repeated-requests-radix.md) — same radix
  subsystem, different symptom (inconsistency, not aggregate slowdown).
- `laiath-env-flag-reference` (`skills/debug/laiath_env_flag_reference/SKILL.md`) —
  the full env-var tables referenced by directions 3-5. Load on demand, not
  a dependency of this branch or of the tree itself.
