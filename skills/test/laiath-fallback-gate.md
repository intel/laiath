---
name: laiath-fallback-gate
description: Use at the start of any analysis or benchmark report. Scans the run's logs for fallback markers (cold expert cache, tier-3 miss, scalar fallback from ESIMD, thermal throttle, driver reload, MTP low acceptance). If any fallback fired, the run is TAINTED — the report stops, not proceeds.
---

# LAIATH Fallback Gate Skill

> **⚠️ ABI v0.7 cleanup (2026-05-30).** This skill describes
> `kv_cache::tier3::read: cold miss` log pattern as a fallback signal.
> That log line no longer exists — the tier-3 SSD cache was removed
> on 2026-05-30. Surviving fallback markers: ESIMD→scalar, expert
> cache miss, Level-Zero reload, thermal throttle, MTP low acceptance,
> radix-hit-fallback-to-cold (`event = "radix_hit_fallback_to_cold"`).

Generic fallback-detection preflight. LAIATH has many silent degradation
paths: the ESIMD kernel can fall back to scalar, the expert cache can
miss, Level-Zero can reload mid-run, thermal can
throttle. Each of these produces numbers that look plausible but cannot
support a tok/s or speedup claim.

The rule:

> "If the trace logs 'falling back to diffusers backend', stop the
> workflow."

LAIATH has more fallback shapes than one. This SKILL enumerates them,
how to detect them, and what to emit when any fires.

---

## When to use

- At the start of any benchmark report (Benchmarks repo).
- Before `skills/test/laiath-fair-benchmark.md` validates a cross-engine
  comparison.
- Before the `profiling` agent produces its ranked hotspot table.
- After any `skills/governance/laiath-prod-incident-triage.md` Step 3 replay that
  succeeded — the replay run must itself pass the fallback gate before
  its numbers are trusted.

Do NOT skip for "dev-loop" runs. a Benchmarks-repo `--auto` run also runs
the gate; tainted dev numbers leak into pattern-matching for "what
changed" comparisons.

---

## What fallbacks to detect

Each fallback has a canonical log pattern. The gate scans
`~/.laiath/logs/laiath-api.stderr` (or the stderr of `laiath-bench`)
for these patterns.

### 1. Cold expert cache

Pattern: `ExpertCache.hit_rate < 0.80` emitted during the measurement
window.

Log regex: `expert_cache::hit_rate=(0\.\d+)` — parse the float, compare.

Impact: cold experts include disk or host-memory fetch per expert miss.
For MoE (Qwen3.5-35B-A3B has 128 experts, top-8), hit rate below 80%
means ≥20% of expert lookups paid full cost. Throughput drops 2-5×.

### 2. ESIMD → scalar fallback

Pattern: env var `LAIATH_FORCE_SCALAR_SDP=1` observed, or compiler warning
`icpx: warning: falling back to scalar path for <kernel>` during the
build that produced the binary, or runtime log
`laiath_kernels::esimd: scalar fallback activated`.

Impact: scalar kernels on Arc 140V run at 5-15× slower than ESIMD+DPAS
kernels. Any number from a run with scalar fallback is meaningless
compared to a properly compiled binary.

### 3. Tier-3 miss in a claimed-warm run

Pattern: `kv_cache::tier3::read: cold miss` emitted during a run that
the report claims used warm cache.

Impact: tier-3 is disk-backed (`~/.laiath/kv_cache/tier3/`). A cold
miss adds 10-100 ms to the request. A warm-cache report with tier-3
cold misses is a configuration error, not a throughput number.

### 4. Thermal throttling

Pattern: `xpu-smi stats` output during the run window shows sustained
GPU clock < 1.8 GHz.

Capture: `xpu-smi stats -d 0 -n <window-seconds> -i 1 >
$RUN_DIR/xpu-stats.txt` alongside the run. The gate reads the file,
flags rows where `GPU_CORE_CLOCK < 1800`.

Impact: Arc 140V downclocks under sustained load after ~90s. A tok/s
number measured across a throttled window is a lower-bound, not a
representative number. Fix: shorter steady-state windows (≤60s), longer
cool-downs (≥30s), re-measure.

### 5. Level-Zero driver reload mid-run

Pattern: `dmesg | grep -Ei 'i915|xe|drm'` shows a driver reset timestamp
inside the run window.

Impact: reload invalidates kernel caches; the next run pays full compile
cost. Numbers after a reload are cold-start, not steady-state.

### 6. MTP with low acceptance rate

Pattern: `mtp::acceptance_rate=(0\.\d+)` < 0.30 during a run that
claims to report MTP-enabled throughput.

Impact: MTP speculates N tokens per forward; when acceptance is <30%,
the speculation overhead exceeds the savings and MTP is a net negative.
Reporting "MTP enabled: 28 tok/s" when acceptance is 18% misrepresents
MTP.

### 7. `LAIATH_MTP_PROFILE=0` during MTP measurement

Pattern: env var `LAIATH_MTP_PROFILE=0` observed in the run environment
while the report claims MTP measurements.

Impact: with profile=0, MTP kernels are disabled at build selection
even if the runtime flag is on. Numbers do not represent MTP.

---

## Action on detection

**STOP** the report. Do NOT produce tok/s, %, ms, or speedup numbers.
Emit only:

```
TAINTED RUN — <reason>
  Run ID:       <run_id>
  Window:       <start_ts> → <end_ts>
  Detector:     <which rule fired>
  Log anchor:   <path>:<line>
  Expected:     <what the run should have shown>
  Observed:     <what the log shows>

Action: rerun after fixing the fallback source. Do not publish numbers
from this run.
```

Multiple fallbacks: emit one stanza per detector. All of them block.

---

## Configurable override: `intentional-fallback`

Sometimes a fallback is intentional — e.g., measuring scalar-fallback
throughput to quantify the cost of ESIMD regressions. The run declares
this in its YAML header:

```yaml
run:
  intentional_fallback:
    - scalar_esimd
    - cold_expert_cache
  justification: "Measuring worst-case latency for FA-010 ADR."
```

When declared:

- The report proceeds.
- Every numeric cell is prefixed with `[TAINTED]`.
- The report header prints the justification verbatim.
- The fallback is not allowed to be compared against a non-tainted run in
  the same table — split into separate tables.

A run cannot declare every fallback intentional. If the declaration
covers >2 fallbacks, the gate still refuses (the run is no longer
measuring a specific isolated condition).

---

## Integration points

This SKILL is a preflight for:

- The `profiling` agent — a profile with active fallbacks produces a
  meaningless kernel ranking.
- `skills/test/laiath-fair-benchmark.md` — a tainted LAIATH run cannot anchor
  a fairness claim.
- `skills/governance/laiath-prod-incident-triage.md` — Step 3 replay must itself
  pass the gate before its numbers are trusted.

Laiath commands that should invoke the gate as a prereq:

- the benchmark skill in the separate Benchmarks repo (`$LAIATH_BENCH_DIR`)

---

## Output contract

- **Problem class**: fallback-taint preflight
- **What was checked**: [each detector rule 1-7 by name, with the log
  file scanned and the match count, e.g.,
  `stderr.tail:0 matches for expert_cache::hit_rate<0.80`]
- **Strongest signal**: [if PASS: the run's narrowest-margin clean
  signal (e.g., "hit_rate=0.91 at tightest window"); if FAIL: the first
  tripping detector, quoted with its log line]
- **Current best hypothesis**: [1 sentence — "run is clean, proceed" /
  "run is tainted by <reason>, refuse numbers", with confidence]
- **Ruled out**: [detectors that looked likely to fire given the
  workload but did not, with why]
- **Next step**: [one concrete action — e.g., "add 30s cool-down and
  re-capture" / "proceed with the profiling agent"], whose
- **Production risk**: None / Low / Medium / High (Low if the gate
  catches it pre-publish; High if a tainted number escapes into a blog
  post or release note)
