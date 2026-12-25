# vtune-lite Device-Time BKM — How to capture, how to avoid pitfalls

> **⚠️ ABI v0.7 cleanup (2026-05-30):** The tier-3 SSD cache was removed on 2026-05-30, so warm tier-3 contamination is structurally gone on current `main`. In server mode (§ 7.5), **graceful shutdown (`POST /shutdown` + `wait`)** and **restarting the engine per case** remain mandatory so vtune-lite's `atexit` Chrome JSON flush fires cleanly.

> **Audience:** anyone asking AI to "use vtune-lite to look at perf" — re-read before every capture. (vtune-lite was formerly called unitrace; CLI options are unchanged, but when the build has Perfetto support pass `--output-format json` so the output is the Chrome-trace JSON this BKM parses.)
>
> **Build / install `vtune-lite.exe`:** [`../../profiling/vtune-lite-setup-and-usage.md`](../../profiling/vtune-lite-setup-and-usage.md) and [`../../profiling/vtune-lite/`](../../profiling/vtune-lite/). Full server-mode script & AI-error catalog: [`references/vtune_lite_device_time_BKM_catalog.md`](references/vtune_lite_device_time_BKM_catalog.md).
>
> **Bottom line:**
> 1. **Capturing traces is mandatory; reading Chrome JSON is the AI's job** (hand the path to AI, § 6).
> 2. **Trust ONLY device time** — host idle inside vtune-lite is vtune-lite's own observer effect (§ 3).
> 3. **Works on `bench_exe` AND single-process `laiath-api` server** (with mandatory graceful `/shutdown` flush, § 7.5; on B70 dGPU Linux the server hangs at model load under vtune-lite/unitrace — use LAIATH event profiling there, see `skills/profiling/vtune-lite-setup-and-usage.md` §4); true cross-process daemons require [`host_trace_BKM.md`](./host_trace_BKM.md).

---

## 1 — One-liner usage & forbidden flags (covers 90% of cases)

```bash
vtune-lite --chrome-device-logging --output-format json --output trace.json <bench_exe.exe args ...> 2> bench.log
```

| Forbidden flag | Why not |
|-------------|-----------|
| `--chrome-call-logging` (alone) or `-c` | Emits only host L0 API calls (`cat: cpu_op`), **zero kernel names** |
| `-d` (lowercase) | Does not emit Chrome JSON timeline |
| `--chrome-call-logging --chrome-device-logging` together | `5×` larger file; host events trick AI into blaming vtune-lite's own host idle |

*(Only use host-side tracing via [`host_trace_BKM.md`](./host_trace_BKM.md) when `wall-clock - device sum > 10%` on a clean non-vtune-lite run.)*

---

## 2 — Mandatory trace capture protocol template (send to AI)

```text
vtune-lite capture protocol (execute exactly, no improvisation):
1. Target: bench exe (default), OR single-process laiath-api server using the graceful-shutdown
   procedure in references/vtune_lite_device_time_BKM_catalog.md §7.5 (true cross-process unsupported).
2. Command:
   vtune-lite --chrome-device-logging --output-format json -o trace_<case>.json ./bench_exe <args> --warmup 1 --iters 3 2> bench.log
3. WL fixture:
   - prompt = <2K / 8K / per WL-XX>, output = <50 / 128 / 512>
   - 1 warmup + 3 iter ALL IN ONE bench process separated by /reset (NOT 4 launches; cross-process
     iters re-pay JIT / IGC cache / SLM alloc / oneAPI init and measure cold start, not steady state).
   - 60s cooldown sits BETWEEN turns inside the same process.
4. Separate trace_<case>.json per model / dtype / radix setting (never pack multiple cases into one JSON).
5. Redirect stderr (`2> bench.log` — CMD console flush adds ~25% wall-clock penalty!).
6. Report: trace_<case>.json path, confirmation all 4 turns ran in one process, wall-clock/tok from
   bench.log, and 3-iter median deviation (< 5%).
```


---

## 3 — Red line: trust ONLY device time

1. **vtune-lite adds `~50–200 ms/round` of artificial host idle:** L0 API hooks and event serialization inflate host wall-clock while **device kernel durations stay accurate**. If AI blames `"host idle"` inside a vtune-lite file, interrupt it: *inspect only events with kernel names; never classify host bottlenecks from vtune-lite.*
2. **When `wall-clock > device sum`, rule out false causes before host trace:**
   - **vtune-lite observer overhead** (`+30%` wall-clock during capture — compare against un-traced `bench.log`).
   - **Unredirected `stderr` console flush** (`2> log.txt` immediately restores throughput, e.g. `64 -> 83 tok/s`).
   - **ULT L3 cache hit** (inflates ULT BW% while E2E stays flat — enforce § 4 buffer sweep).
   - Only if un-traced, stderr-redirected `wall-clock - device sum > 10%` persists -> switch to [`host_trace_BKM.md`](./host_trace_BKM.md).

---

## 4 — Mandatory buffer sweep for kernel ULT roofline (prevent L3 hits)

BMG (`~32 MB`) and PTL (`~96 MB`) L3 caches hold single-buffer ULTs in L3 (`300+ GB/s`) from iter 2 onward instead of DRAM (`BMG 150 GB/s`, `PTL 135 GB/s` peak):

```text
ULT roofline protocol (mandatory buffer sweep):
1. Allocate NBUF >= 4 independent buffers, each buffer_size > L3 (BMG > 32MB, PTL > 96MB).
2. Rotate per iter: buf_idx = iter % NBUF, initialized with fresh random data.
3. WARMUP = 20, ITERS = 100 (1000 for us-level kernels).
4. bw_gbs = (data_bytes / 1e9) / (time_us / 1e6); bw_pct = bw_gbs / peak_bw_gbs (BMG 150, PTL 135).
5. Question any BW% > 90% as a suspected L3 hit!
Report: | kernel | shape | iters | warmup | NBUF | buf_size | BW GB/s | BW % | gap to R1 |
```

---

## 5 — Multi-model / multi-case parallel capture

When comparing multiple models on separate GPUs/boxes, spawn one subagent per model (`vtune-lite --chrome-device-logging`, `2> bench.log`), have each return only `trace_<case>.json` path + `wall-clock/tok` (no cross-model speculation), then merge centrally sorted by `E2E share × (1 - roofline%)`.

---

## 6 — Standard prompt to make AI analyze Chrome JSON

```text
Read trace_<case>.json under these rules:
1. Round boundary = argmax (`laiath_argmax_*` or `argmax_f32_phase1` for AR; `argmax_m` for MTP).
   Ignore everything before the first argmax (that is prefill).
2. Between adjacent argmax events, aggregate (kernel name, count, device us, sum us).
3. Take median across 3 decode rounds as "device time per decode round".
4. Compare against un-traced wall-clock/tok from bench.log:
   - gap < 5%: device-bound -> optimize top device kernels.
   - gap 10-50%: host overhead -> switch to host_trace_BKM.md.
   - gap > 50%: broken capture protocol -> re-verify §2.
5. MTP extra check: flag any m=1 kernel invoked M times in a loop (violates multi-M invariant I4).
Report top 15 by sum_us desc + summary row (device sum / wall-clock / gap / conclusion).
```

---

## 7 — Tool routing & `laiath-api` server mode (`§ 7` & `§ 7.5`)

| Scenario | Tool to use |
|------|--------|
| Single-process `bench_exe` kernel device time | **vtune-lite** (`--chrome-device-logging`) |
| Single-process `laiath-api` server (e.g. `WL-08`) | **vtune-lite + mandatory graceful `POST /shutdown` + `wait`** (full script & checklist in [`references/vtune_lite_device_time_BKM_catalog.md`](references/vtune_lite_device_time_BKM_catalog.md) § 7.5) |
| Cross-process Python ↔ Rust / `vllm` / `sglang` | Cannot use vtune-lite -> `LAIATH_TRACE_KERNELS=1` + VTune CPU ([`host_trace_BKM.md`](./host_trace_BKM.md)) |
| Host stage wall-clock (`wall-clock >> device sum`) | [`host_trace_BKM.md`](./host_trace_BKM.md) (`LAIATH_TRACE_KERNELS=1` / `Instant::now` / VTune CPU) |
| GPU EU/XMX stall or SLM/L1/L3 hit rates | VTune GPU hotspots (`intel-gpu-vtune-profiling`, S-303) or GTPin |

**Server-mode summary (§ 7.5):** Launch one fresh `laiath-api` process per case under `vtune-lite`, wait for `/health`, drive the workload via the HTTP client (not under `vtune-lite`), then call `curl -X POST http://127.0.0.1:8000/shutdown` and `wait $SERVER_PID` so `atexit` flushes the JSON (`> 1 MB`, containing `argmax_m` when MTP is active). Never `Ctrl-C` / `taskkill /F` and never batch multiple WLs into one server lifetime.

---

## 8 — Copy-paste baseline capture recipe & AI-error catalog (`§ 8`–`§ 9`)

```bash
# in the task's worktree, on its feat/<slug> branch (never main); add named files, not `.`
git add <files> && git commit -m "perf-baseline before <change>"
git log -1 --format="%H" >> perf.md
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
vtune-lite --chrome-device-logging --output-format json -o trace_baseline.json \
  ./bench/laiath_bench.exe --model Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --prompt-len 8000 --output 512 --warmup 1 --iters 3 2> bench_baseline.log
```

For the full 7-row **Common AI-Report Errors** table (vtune-lite host-idle trap, fake `98%` L3 BW, unseparated prefill, `M=4` verify scaling, `m=1` loop-M bug, cold turn-1 variance, and multi-launch cold starts), see [`references/vtune_lite_device_time_BKM_catalog.md`](references/vtune_lite_device_time_BKM_catalog.md) § 9.

---

## 10 — One-line summary & related documents (`§ 10`–`§ 11`)

> **Remember 5 rules when capturing:** (1) `--chrome-device-logging` only, (2) same-process `bench_exe` (or `laiath-api` + graceful `/shutdown`), (3) `1 warmup + 3 iter` in ONE process via `/reset` with `60 s` inter-turn cooldown, (4) `2> log.txt` stderr redirect, (5) one `.json` per case — then hand the path to AI.

- **vtune-lite build / submodule:** [`../../profiling/vtune-lite-setup-and-usage.md`](../../profiling/vtune-lite-setup-and-usage.md) · [`../../profiling/vtune-lite/`](../../profiling/vtune-lite/)
- **Host overhead BKM & profiling agent:** [`host_trace_BKM.md`](./host_trace_BKM.md) · `.claude/agents/profiling.md` · [`../../profiling/laiath-vtune-profiling.md`](../../profiling/laiath-vtune-profiling.md)
- **Host tracer ↔ vtune-lite cross-check:** `docs/harness/host-tracer-and-vtune-lite.md`
- **Server-mode ritual & AI-error catalog:** [`references/vtune_lite_device_time_BKM_catalog.md`](references/vtune_lite_device_time_BKM_catalog.md)
