# The multi-process TP golden ULT

Template: `workflow/knowledge/templates/kernel_ult_cpp/ult_framework_tp.cpp.template` (materialized
as `ult_framework.cpp`), slot stub `kernel_slot_tp_stub.cpp`, config from
`workflow/tools/gen_ult_config.py` (contract with `platform.tp`). Build with the unchanged
`build.sh` (needs the Level Zero headers, package level-zero-dev; the loader is dlopen'ed).

## Process layout

```
ult.exe (parent: no GPU calls)
 ├─ fork rank 0: mask unchanged (sees all gpu_ids), in-order queue on card gpu_ids[0], stdout -> ult_rank0.log
 ├─ fork rank 1: mask unchanged, in-order queue on card gpu_ids[1], ...
 └─ relays IPC fds (Unix sockets, SCM_RIGHTS), watches children, prints logs + merged result
```

Every rank process sees every rank's card, as a serving process does (`ULT_TP_RANK` prints the
card's PCI address). Level Zero lists the masked cards in ascending id order whatever the mask's
order, so rank r takes the position of `gpu_ids[r]` among the sorted ids (verified with masks
`2,3` and `3,2`). Never narrow the mask to one card per process: the peer mapping of a process
that cannot see the peer's device is broken -- kernel loads of the peer returned 0 (59, GPUs 2,3,
driver 25.48) and the first kernel touching the peer never completed (driver 26.27, container),
while stores still arrived on 25.48. With the whole mask, loads and stores both work on both
drivers (2026-12-04).

Children die with the parent (`PR_SET_PDEATHSIG`); a child that crashes or exits 2 makes the
parent kill the rest; `run_ult.sh`'s `ULT_TIMEOUT_S` bounds the group. Host barrier = a
process-shared `pthread_barrier_t` in an anonymous shared mapping created before the fork.

## Slot API (one rank per process)

```cpp
int  kernel_slot_tp_alloc_intermediates(sycl::queue& q, int rank, int world);
void kernel_slot_tp_run(sycl::queue& q, int rank, int world, void** dev_ptrs, int n);
void kernel_slot_tp_free_intermediates(sycl::queue& q, int rank, int world);
// framework services (declared in ult_config.h), collective:
int  ult_tp_alloc_symmetric(unsigned long long bytes, void** peers);  // peers[rank] = own
void ult_tp_barrier();
```

Every rank calls `ult_tp_alloc_symmetric` the same number of times in the same order. The
buffer is zeroed; the framework frees it after the free hook.

## IPC mechanics (what the framework does, and what an integration must copy)

0. Every process sees all TP cards (see Process layout); only its queue is per card.
1. `zeMemAllocDevice` on the queue's native context/device (not SYCL USM: pooled
   sub-allocations export the pool block).
2. `zeMemGetIpcHandle`; fd via `zeMemGetFileDescriptorFromIpcHandleExp`, else the first 4 bytes
   of the handle.
3. Send handle bytes + exporter pid + fd (SCM_RIGHTS) to every peer.
4. Receiver: put the received fd into the handle's first 4 bytes, rewrite words equal to the
   exporter pid to its own pid, `zeMemOpenIpcHandle(ctx, dev, h, 0, &p)`.
5. Check with device kernels: peer stores must arrive (`store=OK`, else exit 2); peer loads are
   reported (`load=`).

## Timing and gates

- barrier -> warmup -> barrier -> timed loop per rank -> barrier. `latency_ms` = max over ranks
  of the per-rank mean; `rank_ms` = all.
- After timing, two calls on fresh inputs (all ranks together, outputs pre-filled with 0xFF):
  per-rank correctness on every output against `ULT_REF_RANK_PATHS_ALL[r][o]`, per-rank
  determinism, rank 0 compares replicated outputs with the other ranks' candidate files
  (`ULT_RANK_IDENTITY`).
- Lines: `ULT_RANK_LOG_BEGIN/END r` around each rank's log, then `ULT_DETERMINISM`,
  `ULT_RANK_IDENTITY`, `ULT_CORRECTNESS`, `ULT_RESULT` (`harness: multi_process`, `rank_ms`,
  `ipc_peer_load`).
- `count_launches.py` counts each rank's `ULT_TIMED` window separately (queue handles are per
  process). The children must exit normally (`exit`, not `_exit`) or the runtime's trace
  buffer is lost -- found while validating (the count read 0 launches).

## Validation (59, GPUs 2,3, driver 25.48, 2026-12-02)

TP2 row-parallel GEMV N=4096 K=4096 fp16 + in-kernel all-reduce (assets): PASS, worst 4.4e-5,
ranks byte-identical, 0.217 ms per call (rank_ms 0.2171 / 0.2171), 1 kernel per rank per call;
with an extra `single_task` per call the count is 2. IPC: stores OK both ways, loads 0 both ways.

## What the ULT does not prove

The pipeline's own wiring: its allocator and handle exchange, dispatch rules across ranks, graph
capture and replay. integration_agent checks those end to end.
