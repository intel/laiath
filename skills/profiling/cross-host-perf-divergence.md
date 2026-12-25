# Cross-Host Perf/Behavior Divergence — find the diverging variable fast

> "Box A is 40% slower / behaves differently than box B, same build." Don't
> guess and don't fix one variable at a time. **Capture the SAME runtime
> metric vector on BOTH hosts, diff it, and the one column that diverges is the
> cause.** This is a differential-diagnosis method for any two machines
> (iGPU, dGPU, CPU, different OS/kernel/driver/firmware/BIOS/power) — not a
> generic single-box perf study.

**Why this exists:** a real session spent hours blaming background containers,
CPU governor, memory bandwidth, kernel/driver version, GuC firmware, and EU
count for a 17-vs-25 tok/s gap. Every one of those was equal or *favored* the
slow box. The actual diverging column was **delivered GPU frequency** (1.7 vs
2.5 GHz), throttled by a **platform power cap** — visible only when you measure
the *delivered* value and compare it side-by-side. The method below would have
found it in one pass.

---

## The method (differential diagnosis)

1. **Normalize the workload first** so A and B run *identical* work (STEP 0).
2. **Snapshot the same metric vector on both** under the same live load.
3. **Diff column-by-column.** Ignore every metric that is equal or that favors
   the slow box. The cause is in what's left.
4. **Confirm causally**: flip the diverging variable on the slow box (or clamp
   it on the fast box) and re-measure. If the gap moves, you found it.

Rank the diverging column by "how directly does it gate the hot path?" — a
**delivered clock / power** divergence beats a version-string divergence, which
beats a background-noise divergence.

---

## STEP 0 — normalize the workload (or you'll diff noise)

If the metric is throughput, make sure both hosts do the *same amount of work
per unit*, or the comparison is meaningless.

- **Speculative-decode (DFlash2/MTP) tps is dominated by `mean_accept_len`**,
  which is **prompt/workload dependent**. Random/filler prompts collapse
  acceptance (~2.2) and understate tps ~3×; real structured prompts give ~6.6.
- Use the canonical inputs on BOTH hosts: `workloads/perf-sweep/prompts.json`
  (real code prompts), `temperature=0.0`, `max_tokens=1024`, and the matching
  ci-profile `server_args` (see `workloads/ci-profiles/*.json`).
- **Prove the workloads match**: compare `mean_accept_len` (server log
  `[dflash2] request done ... mean_accept_len=N`). Equal accept_len ⇒ identical
  work ⇒ any tps delta is pure execution speed. Proceed.

---

## Record everything in the ledger (avoid repeat experiments)

Write every measurement into a JSON ledger as you go — one file per
investigation — so no agent re-runs an experiment and the next step is
indexable. Keep it under the task directory (for example `<task>/reports/perf-divergence-<id>.json`) with the fields below.

- `metric_vector[metric] = {A, B, diverges, note}` — `null` = not-yet-measured
  (the cue for what to capture next).
- `hypothesis_log[] = {h, status: ELIMINATED|CONFIRMED, evidence}` — never
  re-test an `ELIMINATED` hypothesis; read the evidence instead.
- `verdict` + `confirming_test` + `next_steps` close it out.

An agent picking up mid-investigation reads the ledger first: skip measured
columns, skip eliminated hypotheses, measure the `null`s, chase the `diverges:true`
rows that gate the hot path.

## STEP 1 — snapshot the metric vector on BOTH hosts

Capture all of these under the same sustained load, then put them in one table
(A vs B) — and into the ledger's `metric_vector`. The commands below are the Intel-GPU-Linux instantiation; swap the
sources for your platform but keep the *categories*.

| Category | What to read | Command (Linux/xe) |
|---|---|---|
| **Delivered clock** (not requested!) | GPU `act_freq` vs `cur_freq`, `throttle/status` | `GT=$(find /sys/devices -path '*0000:00:02.0*freq0' -name freq0\|head -1); cat $GT/act_freq $GT/cur_freq $GT/throttle/status` |
| **Power limits** (all domains) | package + **PSys** RAPL PL1/PL2 | `for d in /sys/class/powercap/intel-rapl:*/; do echo "$(cat $d/name): PL1=$(($(cat $d/constraint_0_power_limit_uw)/1000000))W PL2=$(($(cat $d/constraint_1_power_limit_uw 2>/dev/null)/1000000))W"; done` |
| **Thermal** | zone temps | `for t in /sys/class/thermal/thermal_zone*/; do echo "$(cat $t/type)=$(($(cat $t/temp)/1000))C"; done` |
| **CPU clock** (host dispatch) | max core freq under load | `awk '{if($1>m)m=$1}END{print m/1000}' /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq` |
| **Compute topology** | EU/Xe-core count | `clinfo \| grep -iE 'compute units\|Slices\|Sub-slice\|EUs per\|Threads per'` |
| **Engine occupancy** | which engine is the bottleneck, and is the app alone on the GPU | xe fdinfo `drm-cycles-<ccs\|bcs\|rcs>` / `drm-total-cycles-<eng>` per `/proc/PID/fdinfo/*` |
| **Memory config** | LPDDR speed × bus width = peak BW | `sudo dmidecode --type 17 \| grep -E 'Speed\|Data Width'` |
| **Driver/FW versions** | UMD, loader, IGC, kernel, GuC | `dpkg -l \| grep -E 'libze-intel-gpu1\|intel-igc'`; `uname -r`; `modinfo xe \| grep srcversion`; GuC/HuC from `dmesg`/`journalctl -k \| grep -i 'GuC firmware'` |

---

## STEP 2 — the two traps that hide the real divergence

These two account for most wasted time; check them explicitly.

### Trap 1 — requested clock ≠ delivered clock
`cur_freq` is what the governor *asks* for; `act_freq` is what the GPU *delivers*.
`cur_freq` can read max on both while `act_freq` diverges (e.g. 2500 vs 1700).
**Always compare `act_freq`.** If `act < max` with `throttle/status=1`, it's a
power or thermal cap.

### Trap 2 — PSys (platform power) throttles with NO reason bit
The xe `throttle/reason_*` bits (`pl1/pl2/pl4/thermal/prochot/vr_tdc`) track only
the **package** power domain. A **PSys (platform)** limit — a *separate* RAPL
domain (`intel-rapl:*` whose `name==psys`) — throttles with `status=1` and
**every reason bit 0**, which reads as a "mystery throttle". Compare the PSys
`constraint_0` (PL1/long) **and** `constraint_1` (PL2/short) between hosts. In
the real case: slow box PSys 25W/31W vs reference 230W.

**Confirm & (temporarily) fix**: `set_psys_power_linux.sh` (Benchmarks repo, `$LAIATH_BENCH_DIR/tools/perf_capture/`)
raises both PSys PL1 and PL2 (raising only PL1 is not enough — the small-window
PL2 binds under bursty GPU load), then re-measure `act_freq`+tps. If it jumps
to full clock, PSys was the cause. **Safety:** a box configured for a low PSys
usually has a thermal/PSU reason — revert after the test and get the owner's OK
before making it permanent.

---

## STEP 3 — disambiguate "frequency" vs "efficiency" with cycles/unit-work

At a fixed clock with the engine ~100% busy,
`cycles/token = act_freq_hz / decode_tps`.

- **Same cycles/token, different tps ⇒ pure clock/power divergence** — NOT
  driver/compute-efficiency. (Real case: 1.82 GHz/17.4 = 105M ≈ 2.5 GHz/25.3 =
  99M ⇒ it was the *frequency*, and every "it's the driver/GuC" theory was
  wrong.)
- Only if cycles/unit-work genuinely differ **at identical `act_freq`** should
  you blame the driver / GuC firmware / kernel / kernel-binary.

---

## Anti-patterns (each wasted an hour — skip them)

| Tempting but wrong | Why it's wrong |
|---|---|
| "clocks equal on both → must be the driver" | You read `cur_freq` (requested). Compare **`act_freq`** (delivered). |
| Blame background services (docker/NVR/desktop) | Confirm GPU contention with fdinfo first — the app was **alone** on the GPU during decode; stopping the biggest offender was **+3%**. |
| `cpufreq governor=performance` to "help" | Made it **WORSE**: CPU & iGPU share the package/PSys power budget — pinning CPU freq **starves the GPU**. |
| "memory-bandwidth bound" | BW was ~35% of peak, and the *slow* box had *higher* peak BW. |
| "weaker silicon / fewer EUs" | `clinfo` topology (Slices×Sub-slices×EUs) was **identical** (2×6×8=96, 10 thr/EU). |
| Swap kernel/GuC first | Versions differed but were a **red herring**; the divergence was delivered clock via PSys. |

---

## SSH / shell footgun

`pkill -f <name>` / `pgrep -f <name>` will match — and kill — your **own** ssh
shell (its argv contains the pattern), giving a silent "no output". Use
`pkill -x <comm>` (exact process name) or a bracket regex (`pgrep -f 'foo[_]bar'`).

---

## References

- PSys limit script: `set_psys_power_linux.sh` (Benchmarks repo)
- Related: `S-311 llm-roofline-analyzer`, `.claude/agents/profiling.md`,
  `S-533 laiath-prod-incident-triage`
- Bench inputs: `workloads/perf-sweep/prompts.json`,
  `workloads/ci-profiles/*PERF*DFLASH2*.json`
