# Branch K — bit-identical input, kernel output varies → suspect the ASYNC COPY feeding it, not the kernel

- **Symptom**: A GPU kernel produces different output across otherwise-identical
  runs (same seed/temperature/prompt), even though every hash-verified input to
  that specific kernel call (source buffer, weight buffer) is bit-identical
  across the runs. Often paired with: the divergence rate differs sharply
  between platforms/OSes on the same GPU family (e.g. ~90-100% on Linux vs
  ~5-10% on Windows for the same code path), and a rare failure on one platform
  hash-matches a frequent failure on the other (see "cross-platform
  correlation" below) — that match is what proves it's one bug, not two.
- **Decision**: Before indicting the kernel's math/determinism, check whether
  the kernel's input buffer was just written by an **async D2D/H2D copy**
  (`laiath_gpu_memcpy_d2d_async` / `_h2d_async` or equivalent) with nothing but
  program order between the copy and the kernel launch — no explicit
  `.wait()`, no held/chained `sycl::event`. If so, suspect the copy's
  **completion/visibility**, not the kernel.
- **Why**: `sycl::queue::memcpy` on an `in_order` queue is *supposed* to be
  ordered against the next command by the queue's in-order guarantee — but
  that guarantee can silently fail to hold at the adapter/driver level. Proven
  root cause in this codebase (2026-09, DFlash2 accept-length collapse): the
  **Level-Zero V2 UR adapter** lowers a discarded-event `memcpy` to a copy
  command that need not share an engine/command-list with the following
  compute kernel, so the copy's write is not guaranteed visible in time — a
  driver/adapter regression, not an OS difference (both Windows and Linux
  loaded v2; the v1 adapter was provably correct with zero workaround). A
  kernel reading that buffer then normalizes/consumes the *previous* round's
  leftover data on some runs, producing genuinely different output from a
  provably-identical logical input.
- **A specific trap that will misdirect you**: if your diagnostic tap sits
  *after* the suspect kernel (e.g. reading the shared buffer at the top of the
  next loop iteration instead of strictly between the copy and the kernel that
  reads it), it will report a bit-identical "input" while the kernel's actual
  output varies — this looks exactly like "the kernel itself is
  nondeterministic" and is not. Always place the witness tap in the narrowest
  possible window: after the copy is enqueued, before the consuming kernel is
  launched.
- **A second trap — the observer effect on the race itself**: if adding more
  diagnostic instrumentation (extra hash-tap kernels) between the copy and the
  consuming kernel makes the divergence boundary move to a *later* round/call
  index, that shift IS the finding — it means the extra kernel launches are
  incidentally giving the async copy enough wall-clock time to land, masking
  (not fixing) the race. Do not conclude the earlier position was "structurally
  special"; the boundary tracks whatever is currently instrumented, not the
  code's logical structure. Confirm by removing the instrumentation and
  checking the boundary reverts to the earlier position.
- **How to localize**:
  1. Find the specific async-copy call feeding the kernel's input buffer, and
     confirm nothing else (a `.wait()`, a drain, a held event) sits between
     the copy and the kernel launch on the same queue.
  2. Confirming experiment (cheapest, no rebuild if a debug env-var probe
     already exists): temporarily swap the async copy for its **synchronous**
     twin (`laiath_gpu_memcpy_d2d` instead of `_async`), or insert a full
     `queue.wait()` immediately before the copy (note: `wait()` BEFORE the
     copy only buys wall-clock time and is an incomplete fix even if it
     reduces — but does not eliminate — the divergence rate; only a
     synchronous copy or an explicit event dependency fully closes it). If the
     divergence disappears (bit-identical output across ≥2 runs), the async
     copy's ordering is confirmed as the cause.
  3. Cross-platform correlation (when the same code path exists on
     Windows and Linux): hash-match a rare failure's output/state chain on one
     platform against a frequent failure's chain on the other, on the exact
     same request/seed/config. A byte-identical match proves one shared root
     cause with a platform-dependent exposure RATE, and rules out chasing two
     separate investigations.
  4. Sweep adapter-level env knobs (e.g. `UR_L0_USE_COPY_ENGINE*`,
     `UR_L0_USE_DRIVER_INORDER_LISTS`, `UR_L0_REUSE_DISCARDED_EVENTS`) only
     AFTER step 2 confirms the copy is implicated — a knob sweep without that
     anchor can't distinguish "knob honored but ineffective" from "knob
     silently unsupported by the loaded adapter version" (check which adapter
     — v1 vs v2 — is actually loaded via `SYCL_UR_TRACE=1` before trusting a
     null sweep result).
- **Fix shape**: keep the copy async (no host drain — that's usually why it
  was async in the first place, e.g. an MoE expert-gather issuing ~100+ small
  copies per layer). Make the dependency **explicit** instead of implicit:
  hold the `sycl::event` the copy returns and `depends_on()` it on an anchor
  before the next kernel submission, rather than discarding it. For call sites
  with many copies per burst (the MoE-gather shape), batch the pending events
  and anchor ONCE per burst (at the next real kernel-dispatch chokepoint)
  rather than once per copy — a per-copy anchor is measurably worse (in this
  codebase's benchmark: +33-34% vs +2% overhead) at high copy-call-rates.
  Lowering the copy to a `parallel_for` copy **kernel** also works (kernel→
  kernel ordering on an in-order queue was never in question) but costs EU
  dispatch and is a worse default than the explicit-event-dependency form.
