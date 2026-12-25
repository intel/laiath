# Measuring this kernel honestly

## The host-overhead trap (7 PTL runs never saw it)

The PTL runs' best candidate (`pilot_tq_sdp_decode_6` node 26, "2.73 ms, 10.5% roofline") was
timed as host wall-clock over back-to-back calls. Each call constructed **4 `sycl::queue`s**
(one per phase plus a temporary one to copy `seq_lens` to the host) and waited after every
phase. On B70 (2026-10-21):

| build | wall per call | device time |
|---|---|---|
| original host code | 14.71 ms | – |
| one persistent in-order profiling queue, L passed on host | 0.658 ms | phase 0/1/2 = 3.2 / 588 / 11.2 µs |

So ~95% of the B70 number (and an unknown share of the PTL number) was host overhead, and the
search had been tuning a quantity dominated by queue construction.

Checks that catch it:
1. Per-phase **device** time (event profiling or vtune-lite) next to the wall time; the sum
   should be within a few µs of the wall time per call.
2. Kernels take the caller's queue; no host read of device data (`seq_lens`) inside the call;
   no `.wait()` between chained phases.

## What this run used

- Golden ULT with **3 rotating copies** of every buffer (3 × 30.2 MB > the ~26 MB L2), so the
  KV stream comes from DRAM each iteration; warmup 20, 800 iterations; GPU clock locked.
- Same-session base re-measurement as a tie-break when a gain is < 1–2% (node 9's 1.002× over
  node 8 was noise; node 12's 1.095× over node 11 reproduced 3×).
- Determinism check (two executions byte-identical) — it is what rejected dynamic page tickets.
