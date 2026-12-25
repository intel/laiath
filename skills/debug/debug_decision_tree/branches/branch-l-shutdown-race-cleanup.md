# Branch L — Shutdown race: `/shutdown` vs `sycl::free` throwing through the FFI (panic_in_cleanup)

- **Symptom**: the process aborts (non-zero exit, often `panic_in_cleanup` / "panic in a destructor" / a C++
  exception text) when the server is shut down, after the request work already finished; the harness log shows
  only a late "SUPPORTED" or a missing final line, and no earlier error. Present at base, not a regression of the
  case under test (audit: `decision-tree-audit.md` section 4, newtest2 debug-graph-4.json:25).
- **Mechanism (confirmed in the audit)**: `/shutdown` frees GPU buffers while work is still in flight; `sycl::free`
  then throws, and the C++ exception crosses the `extern "C"` FFI boundary into Rust, which aborts
  (`panic_in_cleanup`). In `laiath/crates/laiath-kernels/sycl/gpu_runtime.cpp:880` the `sycl::free(ptr, *g_queue)`
  inside `laiath_gpu_free` (function starts :876) has no `try { } catch (...) { }`. Other call sites of
  `sycl::free` in the same file do guard it (:162, :688).
- **Decision**: before theorizing about the engine, check the order at shutdown:
  1. Is the abort at the exit of the process (after the last response) and does the stack end in
     `laiath_gpu_free` / `sycl::free`? Capture it with `proc_snapshot.py crash --out DIR -- <cmd>` (Linux: gdb
     `catch throw`), or read the `RUST_BACKTRACE=1` panic line.
  2. Does the shutdown handler drain in-flight requests before it frees GPU buffers? If not, that is the race.
  3. A throw crossing the FFI is a bug in itself even if the drain is fixed: the free wrapper must not let a C++
     exception reach Rust.
  The `sycl::free` guard is kernel-source territory: `debug` diagnoses and hands the fix to `kernel-design-impl`
  (`AGENTS.md` kernel routing); the drain ordering in the Rust shutdown path is an ordinary engine fix.
- **Why**: a hang-looking "no result after 603 s" shutdown incident was only solved by seeing the exception
  through the FFI; without a stack, the only artifact was the word "SUPPORTED". Run crash capture once only on a
  shared box (the core store evicts other runs' cores).
- **Caveat**: if the abort happens while requests are still being served, this is not Branch L; go to
  [Branch J](branch-j-tdr-gpu-crash.md) (device lost) or [Branch 0](branch-0-signal-test-env.md) `signal`.
