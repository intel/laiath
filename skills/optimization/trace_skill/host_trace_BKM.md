# Host Trace BKM — Capturing host overhead / call sequence / wall-clock

> Debug, trace and dump variables (`LAIATH_TRACE_KERNELS`, `LAIATH_DUMP_*`, ...) work only in builds with `--features diagnostics` (engine and api); the full list with classes is `laiath/crates/laiath-diag/env-registry.md`; a build without the feature warns at startup and `/version` reports `"diagnostics": false`.

> **Audience:** anyone who has seen vtune-lite's device sum stay much smaller than wall-clock, verify wall-clock exceed device time by ms, or K-quant decode lag Q4_0 despite identical device time.
>
> **vtune-lite capture note:** when you capture the device trace that this BKM cross-checks, pass `--output-format json` on a Perfetto-enabled build (default is `.pftrace`); see [`vtune_lite_device_time_BKM.md`](./vtune_lite_device_time_BKM.md).
>
> **Need to install `vtune-lite.exe` / VTune first?** See [`../../profiling/vtune-lite-setup-and-usage.md`](../../profiling/vtune-lite-setup-and-usage.md) and [`../../profiling/vtune-lite/`](../../profiling/vtune-lite/). Full pattern & prompt catalog: [`references/host_trace_BKM_patterns.md`](references/host_trace_BKM_patterns.md).
>
> **Core principles**:
> 1. **Probe must be lightweight**: trace overhead must not alter the measured target.
> 2. **Confirm device side is stable first**: debug host overhead only after device time settles.
> 3. **Host probes are temporary by default**: revert immediately after use; never commit trace probes to mainline.

---

## 1 — When to use host trace (vtune-lite first, then host trace)

| Symptom | Tool priority |
|------|----------|
| Find bottleneck kernels by device-time sort | vtune-lite |
| Sorted, but `wall-clock - device sum > 10%` | **host trace** |
| K-quant decode TPS slower than Q4_0, device time matches | **host trace** (page table / mem footprint) |
| Daemon / server / Python cross-process | **host trace** (vtune-lite unsupported) |
| Suspect 60+ D→H memcpy queueing | **host trace** + `q.wait` per submit |
| Suspect console flush dragging time | Redirect stderr + re-test with vtune-lite (**no host trace needed**) |
| GPU instruction-level (XMX / SBID stall) | VTune GPU hotspots (not host trace) |

---

## 2 — Three host probes (sorted by intrusiveness, lightest first)

### 2.1 Tool 1: `LAIATH_TRACE_KERNELS=1` (RAII span tree — lightest, first choice)

LAIATH mainline wraps each kernel call in an RAII **span** recording enter/exit **wall-clock** (device submits + host waits) and writes an indented **call sequence** tree to `.tree.txt`.

```text
Set LAIATH_TRACE_KERNELS=1 and run <WL-07> once, 1 warmup + 3 iter — all turns in ONE bench
process via /reset (turn 1 = JIT warmup, discard; keep turns 2..4; cross-process iters forbidden).
Do NOT enable vtune-lite simultaneously (they interfere).
Report: (1) .tree.txt path, (2) host span tree per decode round, (3) top 5 non-device host spans
in verify/decode, (4) call frequency per span (per-token?). Disable after testing!
```


---

### 2.2 Tool 2: manual `Instant::now()` + `q.wait()` (surgical single-point localization)

**When to use**: `LAIATH_TRACE_KERNELS=1` flags a wide host span containing dozens of kernel submits and you must isolate which submit stalls. (`q.wait()` per submit distorts total wall-clock ~5× — use for **localization only**, never measurement!)

```rust
// Insert after EVERY kernel submit in target fn (<gdn_forward / verify / decode_step_fast>):
let t = Instant::now();
q.wait();
let dt = t.elapsed();
eprintln!("[probe] <stage>: {} us", dt.as_micros());
```

Run **1 iter only** (not 3), report the 5 slowest wait segments + kernel names, and **revert immediately** (`git checkout -- <file>` for your own uncommitted probe; a committed probe is undone with `git revert`).

---

### 2.3 Tool 3: VTune CPU thread on L0 driver (OS / page-fault / driver layer — heavy weapon)

**When to use**: Host overhead originates in OS/driver layers invisible to RAII spans (e.g. K-quant page faults, `VirtualAlloc`/`mmap` commits, `zeCommandQueueExecuteCommandLists`). Do NOT pass `-collect gpu-hotspots`.

```bash
"$VTUNE" -collect hotspots -knob sampling-mode=hw -result-dir vtune_host -- ./bench_exe <args>
```

Report top 10 host CPU hotspots + Level-Zero (`zeCommandQueueExecuteCommandLists`) + OS (`VirtualAlloc`/`mmap`/page-fault) + Rust host shares.

---

## 3 — Canonical host-overhead patterns (Summary — full prompts in `references/`)

See [`references/host_trace_BKM_patterns.md`](references/host_trace_BKM_patterns.md) § 3 for full audit prompts and real session evidence:

| Pattern | Symptom | Fix |
| --- | --- | --- |
| **3.1 Redundant H↔D syncs** (violates `I2`) | `> 1` host wait per decode step (only trailing 4-B argmax D→H allowed) | Delete log-only D→H, hoist constant H→D to prefill, or keep shape math on device |
| **3.2 GDN / `conv1d` D→H state backups** | Rollback `copy_to_host` (`gdn_state`, `conv_state_new`) drags verify by 100s of ms | Replace host backup with device-resident D→D snapshot (`GpuSessionCache` clone) |
| **3.3 Per-matmul `malloc` / per-token realloc** | Thousands of host allocations per iter instead of dozens (`Backtrace::capture`) | Move poolable buffers to startup pre-allocation |
| **3.4 K-quant footprint / page-table thrash** | Device time matches Q4_0, but K-quant wall-clock lags 20–40% | VTune CPU + 3-point `GetProcessMemoryInfo` (pre-warmup, decode-start, decode-end; `2 iter + 20s` cooldown) |
| **3.5 Per-request chunk scratch re-alloc** (rule: 2 models) | Chunk 1 of every request ~100 ms slower than chunk 2; idle before its kernels | Check the spare-scratch offer gate is reachable for the arch (it was MoE-only); reuse the spare (+11% prefill, ~+1 GB resident; Qwen4 -122 ms) |
| **3.6 Decode host-submit bound** | Wall per step >> device per step (717 launches x 16-17 us = 12.3 of 13.8 ms on a fast dGPU) | Compare device vs wall per step first; cut launches before tuning kernels; an iGPU can hide the same launch count |
| **3.7 CPU embed lookup + request overhead** | Request window > sum of chunk walls (embed on CPU ~13 ms, ~41 ms outside chunk timers) | Time the gaps between chunk timers; move embed to device |
| **3.8 Prefill zero state uploaded from host** | Blocking H2D of zeros before layer 0 (63 MB GDN state, 26 ms) | Device memset; a host zero scan is mostly page faults |
| **3.9 Per-request large device allocs** | `gpu.alloc` per request (GDN arena 7 ms, block tables) | One arena + views kept between requests; keep the kernels' stride alignment (decode broke once) |
| **3.10 Pageable H2D of gathered rows** | 1.4-3.7 ms copy stalls in layer 0 | Gather into pinned buffers + async copies; upload packed rows, dequant on device; WAR rule on the field |
| **3.11 Host loop or page faults?** | Host gap before the first kernels | Time it first; ~1.5 ms total was not worth fixing |

---

## 4 — Five host-trace disciplines (`H1`–`H5`)

| # | Discipline | Why |
|---|------|--------|
| H1 | **Probes must be lightweight** | Heavy probes alter the measured target (their own overhead changes it) |
| H2 | **Revert probes immediately** | `LAIATH_TRACE_KERNELS=1` off on mainline; `q.wait` probes never committed |
| H3 | **Device stable first** | Debugging host while device time fluctuates has no valid baseline |
| H4 | **`2 iter + 20s cooldown` suffices** | Running 3+ iters on heavy probes wastes time without adding signal |
| H5 | **Never "fix" host overhead inside kernels** | Kernel edits never eliminate 60 host `memcpy`s or redundant `q.wait()` syncs |

---

## 5 — Standard entry prompt (extended templates in `references/`)

Full copy-paste templates for **5.1 Standard entry**, **5.2 Surgical sync localization**, **5.3 `decode_step_fast` `I2` audit**, and **5.4 Cross-process / daemon (`vllm-xpu` / `sglang` / RDTSC)** live in [`references/host_trace_BKM_patterns.md`](references/host_trace_BKM_patterns.md) § 5:

```text
Current verify wall-clock = <>ms, device sum = <>ms, gap = <>ms (>10%).
Switching to host trace (vtune-lite can't see this):
1. Disable vtune-lite; enable LAIATH_TRACE_KERNELS=1.
2. Run 1 warmup + 2 iter (in one process via /reset), 60s cooldown.
3. From .tree.txt, report top 5 non-device host spans in verify + wall-clock + call frequency.
4. Disable LAIATH_TRACE_KERNELS=1 after the run.
```

---

## 6 — Related documents & whole-run profiling (`§ 6` & `§ 6.5`)

| Topic | File |
|---|---|
| Capture **device time** first | [`vtune_lite_device_time_BKM.md`](./vtune_lite_device_time_BKM.md) |
| **Build / install vtune-lite** | [`../../profiling/vtune-lite-setup-and-usage.md`](../../profiling/vtune-lite-setup-and-usage.md) · [`../../profiling/vtune-lite/`](../../profiling/vtune-lite/) |
| Gap classification & whole-run Pass H + device-bubble reconciliation | `.claude/agents/profiling.md` |
| VTune CPU on L0 driver & related skills | [`../../profiling/laiath-vtune-profiling.md`](../../profiling/laiath-vtune-profiling.md) · `intel-gpu-vtune-profiling` (S-303) · `kernel_xpu_integration` (S-304) |
| Extended host-overhead patterns & prompt catalog | [`references/host_trace_BKM_patterns.md`](references/host_trace_BKM_patterns.md) |

### 6.5 — Whole-run per-forward host picture

This BKM isolates host overhead inside **one span** (`decode` / `verify` / `gdn_forward`). For the **whole-run, per-forward-type** breakdown (submit / sync / IO / other per module across GDN/FA/MoE/lm_head/connective, blocking-readback sync reclassification, and Σ-HOST vs device **device-bubble** reconciliation), use `.claude/agents/profiling.md` (Pass H), then drill into its flagged spans with this BKM.

---

## 7 — One-line summary

> **Host overhead is "the time vtune-lite can't see".**
> Capture: `LAIATH_TRACE_KERNELS=1` -> surgical `q.wait + Instant` (1 iter, revert!) -> VTune CPU on L0 driver.
> Fix: eliminate non-argmax H↔D syncs (`I2`), use D→D state snapshots, pre-allocate startup buffer pools; re-verify with `LAIATH_TRACE_KERNELS=1` until wall-clock approaches device sum.
