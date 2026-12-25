# Multi-card WP0 probes

Standalone programs for the 2xB70 box (no LAIATH engine code). Push only: every copy is executed by the source card and writes into the peer; nothing reads peer memory (row `order` polls the local flag word that the peer's push writes).

Run on the box with the oneAPI env sourced. `build_and_run.sh [--build-only|--sweep]`; binaries go to `$BIN` (default `<repo root>/.laiath/tmp/multicard-probes/bin`, the repo root resolved from the script location). L0 headers: `/usr/include/level_zero`, else `$HOME/mc_ze/inc`.

## topology.sh (V01)
Prints per-card `MC-TOPO` lines, bridge ACS state, IOMMU state, then `MC-TOPO-FIT`. Fit = same NUMA node, both links at max width, `mc_probe_events --only cap` PASS. `--selftest` checks the rule on fixtures (fit, numa mismatch, narrow link, no binary).

## mc_probe_events rows
| row | proves | rule |
|---|---|---|
| cap | `zeDeviceCanAccessPeer` both ways, p2p props | PASS iff access both directions |
| sweep (`--sweep`, V02) | push bandwidth/latency 4K..64M, both engines and directions, byte validated | PASS iff every run validates; `MC-PEER-SWEEP-SUMMARY` |
| lat | p50/p99 push latency 4K/8K/64K/4M per engine | INFO; feeds `engine=` in the summary |
| bidir | concurrent 64 MB both directions | PASS iff both payloads validate |
| evt_l0 (a) | d0-signalled host-visible 2-device pool event waited by a d1 list | PASS iff data matches; the d1 wait is bounded (10 s, then one host re-signal and 10 s): no release = FAIL `data=timeout` (the stuck list is leaked, never freed, and the process ends with `_Exit`). In the full run this row runs in a child process (`--only evt_l0`), because a stuck d1 wait blocks every later d1 submission of its process |
| evt_sycl_wait (b) | SYCL kernel event as a raw-list wait event (barrier fallback printed) | PASS iff copy equals kernel output |
| evt_sycl_dep (c) | d0 pool event as d1 SYCL queue dependency | PASS iff sum correct |
| visible (f) | (c) 100k times with changing data | PASS iff no mismatch |
| host_sync | `zeEventHostSynchronize` round trip | INFO |
| allreduce | 2-rank double-buffered push all-reduce 8 KB / 4 MB, 10k iterations | PASS iff exact sum on both ranks (rank0 == rank1 follows: both equal the exact expected value, checked on device) |
| allreduce_contended (j) | in place, reduce waits peer AND own push event, 64 MB local copy ahead of each push, 4/16 MB | same rule |
| order (h), kstore (g) | two pushes on one list as seen by the peer; kernel stores into peer memory | INFO |

Summary line: `MC-PROBE-SUMMARY m1=<yes|no> engine=<copy|compute>`. m1=yes iff evt_l0, evt_sycl_wait, evt_sycl_dep, visible PASS (plan 2.6: else M2 host sync). engine=compute iff copy p50 at 8 KB > 1.5 x compute p50 (plan 2.2).

Notes: the all-reduce host loop waits for the per-iteration generator kernel and for the check, so pipelining depth is one iteration; the tested hazards are the cross-card event ordering and the in-place WAR against the own push.

## mc_probe_threads (V03 `threads`)
Two threads, one queue and one oneDNN engine each, shared sycl::context. PASS iff each concurrent throughput >= 0.8 x alone.
