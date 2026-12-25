# vtune-lite server-mode capture and trace checks

Moved from `skills/profiling/vtune-lite-setup-and-usage.md`; the original headings and text follow unchanged.

## 4b. Server-mode capture — clean shutdown so the trace FLUSHES (no 142-byte stub)

vtune-lite `--chrome-device-logging` writes its JSON **only when the traced process exits
cleanly** (atexit). For the `laiath-api` SERVER this is the #1 footgun: kill it the wrong
way and you get a **142-byte stub** (`{"traceEvents":[]}`) instead of the multi-hundred-MB
timeline — all the GPU work is lost.

**Rules for a flushable server capture:**

1. **Launch the server UNDER vtune-lite** (vtune-lite takes the app POSITIONALLY, no `--`):
   ```bash
   ( cd "$OUT" && "$VTL" --chrome-device-logging -o dev \
       "$RB/laiath-api.exe" --gguf "$GGUF" --mtp-gguf "$MTP" --port 8080 \
       --max-concurrent 1 --max-ctx 37888 --kv-cache-dtype bf16 > srv.log 2>&1 ) & SPID=$!
   ```
2. **Drive the workload via HTTP**, then **shut the server down GRACEFULLY** — `POST /shutdown`
   (atexit runs → vtune-lite flushes). NEVER `taskkill /F` the vtune-lite/api process to end the
   capture; SIGKILL skips atexit → stub.
   ```bash
   curl -s -X POST --max-time 10 http://127.0.0.1:8080/shutdown
   # WAIT for the process to actually exit — the flush of a big trace takes seconds-to-minutes.
   for _ in $(seq 1 240); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
   # only if still alive after the grace: SIGINT (NOT SIGKILL), then wait again.
   kill -0 "$SPID" 2>/dev/null && { kill -INT "$SPID"; sleep 10; }
   ```
3. **The output file is named by the APP's PID, not `-o`**: `laiath-api.exe.<pid>.json`
   (the `-o dev` prefix only names the side log `dev.<pid>`). Look for the big
   `laiath-api.exe.*.json`, not `dev*.json`.
4. **Give the flush a LONG grace + do NOTHING ELSE on the box.** The full warmctl 3-phase
   perf-sweep (warmup + cold 4096 prefill + radix-hit, ~35 s ×3) makes a **~760 MB** device
   JSON — it DOES flush, but the atexit write takes a minute+. Wait up to ~180-240 s after
   `/shutdown` before any SIGINT. **The #1 cause of a 142-byte stub is competing CPU/GPU work
   during the capture or the flush** (another process / a parallel render / a test run steals
   cycles and the trace never completes). Run the capture SERIALLY and idle everything else.
5. **NO PARALLEL WORK during ANY capture pass (host OR device OR metric).** Competing work
   perturbs the GPU DVFS state + CPU scheduling, so the host pass and device pass end up
   measuring DIFFERENT machine states → vtune-lite device time spuriously exceeds the clean
   host-wall (the host-wall ≥ device invariant breaks). Verified: a fully SERIAL, undisturbed
   3-pass capture brought chunk_prefill device-vs-real inflation from +13-20% down to **+5%**,
   and host-wall ≥ device held for 4/5 forward types (vs all-✦ before). Capture = quiesce the box.
6. **Verify the flush** before trusting it: `ls -la laiath-api.exe.*.json` — ~142 bytes = stub
   (re-run, longer grace, nothing else running). A good trace is ≫1 MB; `grep -c gpu_op`
   returns hundreds of thousands.
7. **Graceful `/shutdown` alone can still silently drop the entire decode phase** even when the
   flush "succeeds" (file is multi-MB, not a 142-byte stub) — confirmed on a Windows LNL box,
   two straight captures truncated at byte-for-byte the same offset, right before decode started.
   Root cause (from `chromelogger.h`): vtune-lite's chrome-JSON writer buffers events in a
   **per-thread** `TraceBuffer`, flushed only on that thread's TLS destructor. `laiath-api`'s
   engine/decode worker thread(s) never return before `ExitProcess` runs, so their buffered
   decode-loop kernel events are dropped regardless of how clean the HTTP shutdown was.
   **Fix: set `VTUNE_LITE_ChromeEventBufferSize=0`** (env var, forces immediate per-event flush
   instead of buffered-until-thread-exit) before launching the server under vtune-lite. After this,
   only the single very-last in-flight event may be cut mid-write — trivially repaired by
   truncating the file at the last complete JSON object and closing the array. Treat this as a
   MANDATORY env var for any `laiath-api` server-mode capture, not an optional tweak.

> **Never run vtune-lite and the LAIATH host tracer (`LAIATH_TRACE_KERNELS=1`) in the SAME
> process** — vtune-lite's L0 hooks add host overhead that corrupts the host wall-clock.
> Capture them in SEPARATE passes of the same workload: Pass H = host tracer alone (clean
> wall), Pass D = vtune-lite alone (device time), Pass M = `--metric-sampling` alone (freq).
> AND: do not overlap the passes with each other or with any other workload (point 5).

## 5c. Validating a trace

Check a trace against the Device Timing Summary of the same run with the Perfetto trace processor (works on `.pftrace` and Chrome JSON):

```python
from perfetto.trace_processor import TraceProcessor
tp = TraceProcessor(file_path="<app>.<pid>.pftrace")
print(tp.query("select count(*) from slice").as_pandas_dataframe())
print(tp.query("select name, count(*) c, sum(dur) d from slice group by name order by d desc").as_pandas_dataframe())
```

Observed: Linux vadd `.pftrace` 236 slices, threads `Thread <pid>` and `Thread <pid> L0 Compute Engine<0,0>`, processes `HOST<host>` / `DEVICE<...>`; kernel durations summed to 3100936 ns, equal to that run's Device Timing Summary (JSON run equally exact). Windows default trace: 148 slices, kernel 5 calls / 1348331 ns = Device Timing Summary; `--chrome-sycl-logging` trace 380 slices incl. `ur*` calls.

Notes: `pip install perfetto` downloads `trace_processor_shell` on first use. On Windows that download can fail with curl 35 `CRYPT_E_REVOCATION_OFFLINE` (schannel); fetch the same URL with `curl --ssl-no-revoke` and check its SHA256 against the package manifest. Clocks: JSON timestamps are wall-clock epoch, `.pftrace` uses the boot clock; do not mix them without conversion.

## 5d. Post-processing scripts

Needs pandas, matplotlib, bokeh and perfetto (not installed by default). Venv recipe, both OS:

```bash
python -m venv .laiath/tmp/vl-venv        # Windows: .laiath\tmp\vl-venv\Scripts\activate
pip install -r skills/profiling/vtune-lite/requirements.txt
```

Linux without `python3-venv` (observed on the PTL box): `python3 -m venv --without-pip <dir>`, then bootstrap pip with `get-pip.py`. The build's `scripts/vtune-lite-*` have the shebang `/usr/bin/python3`, so use the venv python (`python -m vtune_lite_tools.<mod>`) or set `PYTHONPATH` to `scripts/`.

| Tool | Result (observed) | Caveat |
|---|---|---|
| `vtune-lite-view -t <json or pftrace>` | OK | Serves the trace once on 127.0.0.1:9001 for ui.perfetto.dev, then exits. With `-m <csv>` it then runs a metrics server on :8000 (also `--dashboard`, bokeh) until Ctrl+C; on Linux it ignores SIGINT: kill it, and kill its `perfdashboard.py` child too |
| `vtune-lite-mergetrace` | JSON OK both OS | Merging two `.pftrace` on Linux KEEPS ONLY THE FIRST input (trace-processor `clock_sync_failure_no_path`); Windows `merged.pftrace` content not checked. Merge JSON traces, or check the slice count after a pftrace merge |
| `vtune-lite-perfmetrics` | OK | Needs `-m "GpuTime[ns],XVE_ACTIVE[%]" -y "ns,%" -o out.pdf`; exits 0 on usage errors, check the output file |
| `python -m vtune_lite_tools.summary.categorize` | OK (`--ini LLaMA.ini`) | |
| `python -m vtune_lite_tools.summary.summary` | OK (`--tarfile ... --schema ...`) | |
| `python -m vtune_lite_tools.addrasm` | OK | |
