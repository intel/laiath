# vtune-lite Setup & Usage Skill

Device-side GPU kernel profiler from `intel/vtune-lite` (formerly unitrace, Intel pti-gpu `tools/unitrace`; vtune-lite 3.0.0 is unitrace renamed, CLI options unchanged). Captures Level-Zero kernel dispatches as chrome-trace JSON. LAIATH uses it for kernel timing validation and cross-checking against the host-side JSONL tracer.

> **Already built `vtune-lite`?** This file is build / install only.
> For LAIATH perf-opt **usage BKMs** (capture protocol, pitfalls, host-gap classification, AI-report errors), continue at:
> - [`../optimization/trace_skill/vtune_lite_device_time_BKM.md`](../optimization/trace_skill/vtune_lite_device_time_BKM.md) — device-time captures (the 90% case).
> - [`../optimization/trace_skill/host_trace_BKM.md`](../optimization/trace_skill/host_trace_BKM.md) — when wall-clock >> device sum (host-overhead workflow).
> - `.claude/agents/profiling.md` — the profiling agent that orchestrates trace capture + hotspot analysis.

---

## 1. Get the Source

Moved to references/vtune-lite-get-the-source.md: how to get the vtune-lite source.

## 2. Build on Windows (oneAPI + NMake)

Observed on a Windows box (Arc 140V, MSVC 2022 Professional, oneAPI 2026.1 at `C:\Program Files (x86)\Intel\oneAPI`, internet available). The environment must be initialised in this order from a `cmd` shell, otherwise SYCL sees only the OpenCL backend:

```bat
set NoDefaultCurrentDirectoryInExePath=
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --force
sycl-ls
```

Why: an agent / harness shell may set `NoDefaultCurrentDirectoryInExePath=1`, which stops oneAPI `setvars.bat` from calling `vars.bat` (it prints harmless `vswhere.exe` / `vars.bat not recognized` lines). Then `tcm\latest\bin` (`libhwloc-15.dll`) and the UMF directory are not on PATH, `ur_adapter_level_zero.dll` fails to load silently (error 126), `level_zero:gpu` selects nothing and `gpu_selector_v` throws (rc 0xC0000409). The check: `sycl-ls` must list `[level_zero:gpu] ... Arc 140V` (not only OpenCL devices).

Build with no feature disabled (XPTI, OpenCL and OMP are found through `CMPLR_ROOT` / `LIB` / `INCLUDE` once the environment is right):

```bat
cd skills\profiling\vtune-lite
mkdir build && cd build
cmake -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_MPI=0 ..
nmake
```

Observed timings: configure ~15 min (fetch + protobuf), `nmake` ~20 min. Artifacts: `vtune-lite.exe` + `vtune_lite_tool.dll`. `--version` banner: `L0=1 OPENCL=1 ITT=1 XPTI=1 MPI=0 OMP=1 PERFETTO=1`. Collection verified on Windows (rc 0): default `.pftrace` (17.7 KB), `--output-format json` (27.8 KB), `--chrome-sycl-logging`, `-h -d`, `-q`, `-k`, `--stall-sampling`, `--opencl`.

## 3. Build on Linux

Default recipe (observed on the PTL Linux box, Ubuntu, oneAPI 2026.1, commit f5ed98c). A box behind the Intel DMZ proxy reaches github through it, so export the proxy first:

```bash
source /opt/intel/oneapi/setvars.sh
export http_proxy=http://<proxy-host>:<port> https_proxy=http://<proxy-host>:<port> no_proxy=localhost,127.0.0.1
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy
git submodule update --init skills/profiling/vtune-lite   # or: git clone https://github.com/intel/vtune-lite.git && git checkout f5ed98c
cd skills/profiling/vtune-lite
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_MPI=0 -S . -B build   # top-level CMakeLists.txt is at the repo root (f5ed98c has no src/CMakeLists.txt)
cmake --build build -j4
```

No other flags are needed: the default configure fetches the pinned third-party code (level-zero, ittapi, abseil, protobuf v31.1, compute-runtime / IGA headers) and builds the Perfetto proto. Observed timings: configure ~124 s, build ~126 s; the build dir is ~1.1 GB (check `df -h` first). Artifacts: `vtune-lite`, `libvtune_lite_tool.so`, `scripts/`. `scripts/vtune-lite-view --help` runs without pandas/matplotlib/bokeh; real post-processing needs them (user-installed).

### No internet / no proxy

Only for a box that cannot reach github (observed earlier on the same box before the proxy was known). Configure fails without the compute-runtime headers (pinned `c050b1c9`), IGA headers (IGC/IGA >= 2.26 or `4ba3c2aa`) and Level Zero headers >= 1.32.0 (the box had 1.28.2). Provide a compute-runtime tree and turn fetching off:

```bash
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_MPI=0 -DBUILD_WITH_ITT=0       -DVTUNE_LITE_FETCH_THIRD_PARTY=OFF -DVTUNE_LITE_COMPUTE_RUNTIME_SRC_DIR=<compute-runtime tree> ..
```

`-DVTUNE_LITE_FETCH_THIRD_PARTY=OFF` makes cmake demand `-DVTUNE_LITE_COMPUTE_RUNTIME_SRC_DIR`. The Level Zero `>= 1.32` pkg-config check was passed with a stand-in `libze_loader.pc` on `PKG_CONFIG_PATH` and the IGA / Level Zero headers via `CPATH`.

---

## 4. Usage

Copy `vtune-lite.exe` + `vtune_lite_tool.dll` (Linux: `vtune-lite` + `libvtune_lite_tool.so`) to a scratch location outside the repo (binaries are NOT vendored). `--version` prints `3.0.0 (<sha or unknown>)`.

**Output format.** New option `--output-format <protobuf|json>`: the upstream README says the default is `protobuf` (Perfetto `.pftrace`) in builds with Perfetto (observed: the default Linux build wrote `<app>.<pid>.pftrace`; `--output-format json` wrote `<app>.<pid>.json`). Builds without Perfetto have no such option (passing it fails with "Failed to launch target application: --output-format") and write Chrome-trace JSON. LAIATH tooling parses Chrome JSON, so when the option exists, pass `--output-format json` on every capture command below.

**No `--` separator.** vtune-lite takes the application positionally after its own options. `vtune-lite <opts> -- ./app` fails with "Failed to launch target application: --" (observed with 3.0.0, f5ed98c, Linux). Write `vtune-lite <opts> ./app <app args>`.

**Known hang: `laiath-api` serving under a tracer (observed on B70 dGPU, Linux, driver 25.44).** Both vtune-lite 3.0.0 and unitrace 2.3.0 attached to `laiath-api` hang during model load (no progress, no GPU activity; the server never reaches `/health`). Bench executables trace fine. For serving-time per-kernel device time use LAIATH's own event profiling instead: `LAIATH_TRACE_KERNELS=1 LAIATH_QUEUE_PROFILING=1 LAIATH_VERIFY_EVENT_PROF=1` (writes per-kernel device times, e.g. `kernel-devtime.txt`). Keep vtune-lite / unitrace for bench-level captures. Always wrap a server capture in a timeout and a `/health` deadline so a hang is detected, then kill the server by PID.

**Hardware metrics, stall sampling.** They need extra packages and a kernel setting on Linux; see section 5b. Always wrap a run in `timeout -s KILL <s>` and check `--metric-list` first.

Verified collection (observed on the PTL Linux box): `vtune-lite --device-timing --chrome-kernel-logging --output-dir-path <dir> ./app` on a SYCL Level Zero vector-add wrote `<app>.<pid>.json` (Chrome trace) and printed a Device Timing Summary (kernel name, count, ns).

### Device kernel timing (`-d`)

Per-kernel avg/min/max nanoseconds. Best for the critical-kernel table.

```bash
./vtune-lite.exe -d \
    laiath/target/release/laiath-bench.exe <model.gguf> \
    --max-tokens 5 --max-ctx 4096 < prompt.txt
```

### Chrome device trace (`--chrome-device-logging`)

Per-event JSON timeline. Use for finding gaps and relative kernel rankings.

```bash
./vtune-lite.exe -k -d --chrome-device-logging \
    laiath/target/release/laiath-bench.exe <model.gguf> \
    --max-tokens 5 --max-ctx 4096 < prompt.txt
```

Output: `<bench_exe_name>.<pid>.json` in the launch CWD.

### Host-side L0 API calls (`--chrome-call-logging`)

Reveals `zeEventHostSynchronize` waits per round. MTP-specific: target is 2 waits per round.

```bash
./vtune-lite.exe --chrome-call-logging \
    laiath/target/release/laiath-bench.exe <model.gguf> \
    --mtp --max-tokens 50 < prompt.txt
```

### GPU FREQUENCY comes from the HOST pass (sysman), NOT vtune-lite

**vtune-lite measures DEVICE TIME only. Do NOT use it for frequency.** On Panther Lake,
vtune-lite's `--metric-sampling` cannot attribute `AvgGpuCoreFrequencyMHz` per compute-kernel
(it tags only the bracketing memcpy) → a single misleading device-wide median for every row.

The freq source is the **LAIATH server's own sysman sampler** (`LAIATH_SYSMAN=1`), captured
in the SAME clean HOST pass as the host trace. The perf-sweep harness records a **per-phase**
GPU-freq histogram in `perf-sweep-<size>.json`:
- `phase3_warm.freq` = the cold-PREFILL phase
- `phase5_radix_hit.freq` = the DECODE phase
- each = `{peak_gpu_freq_mhz, min_gpu_freq_mhz, gpu_freq_throttle_mask, gpu_freq_buckets[7]}`

`gpu_freq_buckets` is a 7-bin histogram of 50 ms samples; bucket lower-edges (from
`laiath-engine/src/engine_mem_sampler.rs::GPU_FREQ_BUCKET_LOWERS_MHZ`) =
`[0, 500, 800, 1100, 1400, 1700, 2000]` MHz (bucket 6 = [2000,∞), the peak bin). Compute a
**time-weighted mean** per phase from the buckets — prefill and decode genuinely differ
(prefill pins near peak but dips under the heavy cold load; decode floor is higher). The
perf-viz renderer takes `--perfsweep-json perf-sweep-32k.json` and fills the freq column
per-phase from this. The TFLOPS roofline ceiling scales linearly with this measured freq.

---

## 4b. Server-mode capture — clean shutdown so the trace FLUSHES (no 142-byte stub)

Moved to references/vtune-lite-server-mode-and-trace-checks.md: clean-shutdown server-mode capture so the trace flushes.

## 4c. Per-forward segmentation via `LaiathFwdMarker_*` dummy kernels

The engine emits **fire-and-forget marker kernels** to bracket each forward type in the
device timeline so vtune-lite can attribute device time per-forward (prefill vs decode vs
MTP-verify vs MTP-draft). Implemented and CAPTURABLE:

- **C++** (`laiath-kernels/sycl/gpu_runtime.cpp`): 6 `LaiathFwdMarker_*` functors +
  `laiath_fwd_marker(int kind)` C ABI — kind 0–5 = prefill_with_cache / chunk_prefill /
  mtp_prefill / mtp_verify / decode / mtp_draft. Each is a 1-µs `single_task` on the active queue.
- **Rust** (`laiath-kernels/src/gpu.rs`): `FwdMarker` enum + `fwd_marker(kind)` FFI, called
  via `trace::FwdScope` at the 6 forward entry points.
- In the device trace they appear as `LaiathFwdMarker_<type>` ph:"X" gpu_op events, letting a
  per-forward-type device-time split be computed directly from the chrome JSON.

> **Producing a whole-run, per-forward picture:** this file is the CAPTURE protocol. For the
> analysis that segments this device trace by `LaiathFwdMarker_*` into a per-forward-type
> breakdown, see the `profiling` agent (`.claude/agents/profiling.md`).

**CRITICAL — markers only fire on the SCHEDULER path** (continuous-batching). They are NOT
wired into the `generate.rs` plain `/v1/chat/completions` direct path. So:
- ✅ warmctl perf-sweep / scheduler path (`LAIATH_MTP_SCHEDULER` **unset**) → markers present,
  device timeline segments per-forward. This path also uses the arch default chunk = **4096**.
- ❌ plain chat single request → **0 markers** in the device trace (can't segment), AND it
  routes prefill through the `generate.rs` 512-chunk path (`unwrap_or(512)`).
- ⚠ **Never set `LAIATH_MTP_SCHEDULER=0` in a perf-sweep capture** — it disables the scheduler
  → no markers + wrong (512) chunk size. Leave it unset to match CI.

The tension: markers need the scheduler path, but the scheduler-path full run is the large
trace that won't flush (§4b.4). Practical resolution: take the marker'd device segmentation
from a flushable scheduler-path capture (e.g. a shorter scheduler run), and the wall-clock
from a separate clean host pass.

---

## 5. Critical Rules

- **MUST use `-d --chrome-device-logging`** for kernel profiling. Do NOT use `-c --chrome-call-logging` alone — that emits only host-side L0 API events (`cat=cpu_op`) with zero GPU kernel events.
- **vtune-lite inflates host-bubble by 40-70 ms per decode** via L0 event hooks. Never use vtune-lite wall time as the TPS metric — use non-traced bench runs for that.
- **For server captures: shut down GRACEFULLY (`POST /shutdown`) and WAIT for exit, never `taskkill /F`** — the chrome JSON flushes only at clean atexit; SIGKILL → 142-byte stub. Keep the captured workload SMALL (one request) or the big trace won't flush. Output is `laiath-api.exe.<pid>.json` (named by app PID, not `-o`). See §4b. (#606)
- **Never co-run vtune-lite with `LAIATH_TRACE_KERNELS=1`** — vtune-lite's host overhead corrupts the host wall-clock. Separate passes: host alone / device alone / metric alone. (#606)
- **Per-forward `LaiathFwdMarker_*` segmentation needs the SCHEDULER path** (`LAIATH_MTP_SCHEDULER` unset). Plain `/v1/chat` fires 0 markers and uses the 512-chunk path. Don't set `LAIATH_MTP_SCHEDULER=0` in a perf-sweep capture. See §4c. (#606)
- Cross-check LAIATH host tracer (`LAIATH_TRACE_KERNELS=1`) against vtune-lite per `docs/harness/host-tracer-and-vtune-lite.md` (the comparator script is no longer in this repo).

---

## 5b. Hardware metrics and stall sampling

Verified state (observed): hardware metrics (`-q`, `--metric-query`, `--metric-sampling`) and `--stall-sampling` work on the PTL iGPU (0xb082, Linux) and on Arc 140V (Windows) once the prerequisites below hold. The earlier "metrics unavailable / `--stall-sampling` hangs on PTL" result was a missing-package symptom, not a client-iGPU limit.

**Linux prerequisites.**
1. Packages `intel-metrics-discovery` and `intel-metrics-library` are NOT in the Ubuntu repos; they come from the `kobuk-team/intel-graphics` PPA (observed: `intel-metrics-discovery_1.16.196-1~26.04~ppa1_amd64.deb`, `intel-metrics-library_1.0.240-1~26.04~ppa1_amd64.deb`; sha256 checked against the PPA index). Install (user action, needs sudo): `sudo apt-get install ./intel-metrics-discovery_*.deb ./intel-metrics-library_*.deb`. Afterwards `vtune-lite --metric-list` shows 12 groups / 608 metrics.
2. `dev.xe.observation_paranoid` must be 0 (it was 1): `sudo sysctl -w dev.xe.observation_paranoid=0` (per boot; a persistent setting needs `/etc/sysctl.d`, a user decision). At 1, `--metric-query` fails with "Failed to create metric query pool (status = 0x78000004)" and `EuStallSampling` is absent from `--metric-list`; `--stall-sampling` prints "Metric group EuStallSampling is not found on device : 0" and exits.
3. Check before a stall run: `vtune-lite --metric-list` lists `EuStallSampling` first.
4. In a slim container also check `ldd /usr/lib/x86_64-linux-gnu/libigdmd.so.1` shows no "not found": a B70 container lacked `libdrm.so.2` as well as both metric libraries (observed 12-16; copying the three `.so` files in and running `ldconfig` as container root was enough). VTune `gpu-hotspots` on the same box additionally needed `-knob target-gpu=<dGPU BDF>` because of the iGPU; see `docs/harness/host-dependencies.md`.

**Windows**: no extra packages and no sysctl; the metric config for Xe2 is `bmg` (`vtune-lite-view -m <csv> -f bmg/ComputeBasic.txt`).

**Commands (observed).**

```bash
vtune-lite --metric-query -g ComputeBasic --result-dir <d> ./app                 # metrics_0.csv, one row per kernel instance
vtune-lite --metric-sampling -k -g ComputeBasic -i 100 --result-dir <d> ./app    # metrics_0.csv (~69 KB)
timeout -s KILL 90 vtune-lite --stall-sampling --device-timing ./app             # exit 0 in ~1 s; per-instruction stall CSV + asm/
```

Without `--result-dir` metrics go to stdout and no CSV is written. On Windows the files are `metrics.csv` / `metrics_0.csv` under `--result-dir`.

**Orphan / deadlock warning.** If the metric packages are missing, the vtune-lite parent fails (`ze_metrics_config.h:535 InitPredefined`, exit 255), the child app is orphaned (ppid 1) and deadlocks on exit (`zeKernelCreateOnExit` -> `GetLoggerImpl` `logger_factory.cc:268` -> UniLogger open fails -> `exit(-1)` `utils/unilogger.h:39` -> `Teardown` -> `ReportTiming` -> `GetLoggerImpl`, same non-recursive mutex). `timeout` kills only the parent, so wrap with `timeout -s KILL` and `pkill` the orphaned app afterwards (it shows ppid 1).

## 5c. Validating a trace

Moved to references/vtune-lite-server-mode-and-trace-checks.md: how to validate a captured trace.

## 5d. Post-processing scripts

Moved to references/vtune-lite-server-mode-and-trace-checks.md: the post-processing scripts.

## 5e. Known upstream defects (not ours to fix; report upstream)

- Exit-in-lock self-deadlock of the traced app when the metrics libraries are missing (see 5b).
- `.pftrace` merge drops the second input (Linux).
- `vtune-lite-perfmetrics` exits 0 on usage errors.
- Leftover `/tmp/tmpdir.*` directories after runs.

## 6. Related

- `docs/harness/host-tracer-and-vtune-lite.md` — Host tracer + vtune-lite cross-check architecture
- `skills/profiling/vtune-lite/` — Submodule source (pinned)
- [`../optimization/trace_skill/vtune_lite_device_time_BKM.md`](../optimization/trace_skill/vtune_lite_device_time_BKM.md) — **LAIATH usage BKM** (capture protocol, argmax round slicing, buffer-sweep / L3 trap, AI-report error catalog)
- [`../optimization/trace_skill/host_trace_BKM.md`](../optimization/trace_skill/host_trace_BKM.md) — **LAIATH host-overhead BKM** (LAIATH_TRACE_KERNELS=1, q.wait+Instant probes, VTune CPU on L0 driver)
- `.claude/agents/profiling.md` — the profiling agent that drives all the above
- `skills/profiling/laiath-vtune-profiling.md` — VTune GPU hotspots / CPU-on-L0 procedures
