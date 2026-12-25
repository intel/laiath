# Timing and debugging methods for long resident kernels (and the host around them)

Kernel-independent methods that found the causes in the decode megakernel work (2026-10/11,
B70, worked example `kernel_specific_skills/megakernel-decode/`). Use them when a kernel is long
(~10K instructions), has internal hand-offs, or runs inside a serving engine.

Companion: [`sycl-cold-measurement-traps.md`](sycl-cold-measurement-traps.md) — how the cold cache was
evicted changes "cold" numbers ~2×, NULL ablations are counterfactuals, and standalone stage wins rarely
survive in the full kernel (>25 counter-examples in the second megakernel family).

## 1. Code-layout noise band before any A/B

A long kernel's time moves with code layout alone: 148.8–152.1 µs single-card from the position of
never-executed code; +10 µs from +12 B of kernel arguments; reproducible "+18 µs slow mode" for
code identical within a few instructions. Method: add a padding macro (e.g. `MK_PAD=0..5`),
build each variant, and compare the **distribution** across layouts (v4 159.2–163.7 vs v5
154.1–155.8 µs is a real step; a 2 µs single-pair difference is not). Alternative: a runtime switch
in one binary. Record the band itself as the noise floor.

## 2. Stage breakdown without stamps: cumulative stops

Build variants that return after stage k (`RSTOP=k`) and time them unprofiled; stage k's cost is
the difference of consecutive stops. No timestamp instructions perturb the code. Multi-device
kernels: every rank must stop at the same place (stops after a communication step hang if only
one rank stops).

## 3. In-kernel timestamps, done right

- Stamp per WG and average across WGs: a WG-0-only stamp measures whatever task WG 0 happened to
  own (once read a stage the wrong way round).
- Stamp in the code path that actually runs (separate kernels for 1 vs 2–8 rows).
- Write stamps to a spare region the kernel never uses for data (e.g. the tail of a mailbox).
- Stamped builds change fences/caching (an acquire fence invalidated L1 only in the stamped build):
  use stamps for shape, unprofiled builds for decisions.
- A clock that works on Xe2 (oneAPI 2026.1): `syclex::clock<syclex::clock_scope::sub_group>()`
  (`sycl_ext_oneapi_clock`; device scope is unsupported) reads a GPU cycle counter aligned across WGs.
  Record one value per WG per stage boundary into a buffer and convert ticks to µs with the launch's
  event time. Cost: ~2–3% on a whole-step decode kernel
  ([example](../../../kernel_specific_skills/megakernel-decode/references/case-minicpm5-2b-whole-step-b70.md)).
- When the clock is not locked (B70 drifted 2400–2800 MHz between runs), compare variants only in
  interleaved rounds (A B A B …, 4–5 rounds, mean and min).

## 4. Isolate the peer: loopback / self mode

For a kernel that waits on another device, run the same binary with the peer replaced by a
loopback buffer on one card (`MK_SELF=1`): clean compute timing; two-card minus self ≈ comm cost.

## 5. Rare races: store-only diagnostic ring

A cross-WG race that shows in ~0.5% of calls only inside the serving engine (deep queues, inputs
changing every call) did not reproduce in a stress test with fixed inputs and a host sync per
step. Method: an in-kernel diagnostic ring written with plain stores only (no extra atomics or
fences that would change the ordering), dumped after a divergence, showed that the last WG had
consumed the previous call's partials.

## 6. GPU idle between kernels: events, not the profiler

The torch profiler inflated in-graph gaps by ~4 µs each and showed fake ~10.5 µs gaps between
kernels inside XPU graph replays (XPU events: 0.36 µs); graph-replayed kernels are invisible to it.
Put XPU events around the forward / per segment; more events slow the host, so use them for ratios.

## 7. Is the host on the critical path? Busy-wait injection

Insert a 300 / 800 µs busy-wait at a point on the host path. If the step time grows 1:1 the host
segment before the next launch is exposed; if unchanged, the GPU hides it. Then bisect the host
path for the blocking call (`.cpu()`, `.item()`, `synchronize`, small H2D copies).

## 8. Where is a host thread blocked? Native backtrace without ptrace

Containers often forbid ptrace. Load a small `.so` into the process that prints a native
backtrace on SIGUSR2, and send the signal while the process is stalled. This is
how the Level Zero copy-through-lock wait was found
(`kernel_toolchain_skills/vllm-xpu-bmg-setup/references/troubleshooting.md` §8).

## 9. Multi-device timing hygiene

Check PCIe link speed of every GPU (`current_link_speed`) — a Gen2 fallback after GT resets added
15% to a P2P-heavy kernel and 4% to the baseline; check nobody else holds the GPUs
(`/proc/*/fd` → `renderD*`).
