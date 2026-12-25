---
name: multi-gpu-tp-kernel-testing
description: "Testing and measuring tensor-parallel (TP, multi-GPU) kernels on Intel discrete GPUs (B60/B70): PCIe link and peer-bandwidth preflight (link_check.sh, p2p_probe), the multi-process TP golden ULT (one process per rank, Level Zero IPC symmetric buffers, per-rank gates, rank identity, launch counting), sharded reference data, peer load/store/atomic semantics, timeouts and hangs, and wiring the kernel into a one-process-per-GPU serving engine. Use for any multi-card / TP / all-reduce / P2P / IPC / mailbox kernel test or for a megakernel / monokernel under TP."
---

# Multi-GPU (TP) kernel testing

A TP kernel is only as good as the PCIe link under it and the cross-process memory it talks
through. This skill covers the test side; the communication protocol itself (tags, mailboxes,
fail-stop) is `kernel_specific_skills/in-kernel-p2p-allreduce/`, the megakernel design is
`kernel_specific_skills/megakernel-decode/`.

## 1. Preflight before any number (details: [references/preflight.md](references/preflight.md))

1. **Nobody else on the cards**: `xpu-smi ps`, `docker ps`, `/proc/*/fd` -> `/dev/dri/*`. A
   foreign process slowed a sentinel kernel ~12x at idle power once. An active holder (busy
   `drm-cycles-*` in fdinfo, or > 256 MiB VRAM) blocks measuring; an idle holder is a warning
   if the bandwidth/XMX probes stay in band (`references/preflight.md`). Never kill it; wait or
   move.
2. **Real PCIe link**: `tools/p2p_probe/link_check.sh [card...]` -> `LINK_CHECK_OK=1`. The GPU
   endpoint shows a virtual 2.5 GT/s x1 link; the script reads the card's switch upstream port
   and compares it with the lower maximum of that port and the slot (a Gen5 x16 card in a Gen5
   x8 slot is healthy at x8). A card that fell to 5.0 GT/s after GT resets cost a monokernel
   +15% TPOT, stock kernels only +4%, and wrote no log line.
3. **Bandwidth / latency**: `tools/p2p_probe/p2p_probe.exe` with `ZE_AFFINITY_MASK=<ids>`:
   H2D/D2H per card, per pair peer-write GB/s, one-way flag latency, peer read check, copy-engine
   peer copy check. Reference values below; < 8 GB/s peer write or H2D = degraded.
4. **Lock every card's clock**, not only rank 0's (one slow card bounds the TP step).

| box (2x Arc Pro B70) | link | H2D / D2H GB/s | peer write GB/s | one-way us | peer read (1 process) | atomics |
|---|---|---|---|---|---|---|
| local, driver 25.44, 2026-12-02 | Gen5 x16 | 24.5-26.5 / 9.9-15.8 | 13.7-31.1 (slow direction varies) | 6-35 (incl. start skew) | WRONG (zeros), every run | 0 |
| 59, driver 25.48, 2026-12-02 | Gen5 x8 slot | 28.1 / 28.4 | 22.5 | 2.4 | OK | 0 |

Observation grade (one session each). Peer atomics were never available.

## 2. The golden ULT for TP: one process per rank (details: [references/harness.md](references/harness.md))

`workflow/knowledge/templates/kernel_ult_cpp/ult_framework_tp.cpp.template`:

- `ult.exe` forks one process per rank; every rank sees all `gpu_ids` (the mask is not
  narrowed) and runs one in-order queue on card `gpu_ids[r]` -- the serving layout. A process
  that sees only its own card gets a broken peer mapping (section 3).
- Cross-rank buffers: `ult_tp_alloc_symmetric(bytes, peers)` in the slot's alloc hook
  (collective). The framework allocates with `zeMemAllocDevice` (not pooled USM: an IPC handle
  of a sub-allocation maps the pool block), exports with `zeMemGetIpcHandle`, passes the fd over
  a Unix socket (SCM_RIGHTS, so no ptrace permission is needed), opens with
  `zeMemOpenIpcHandle` (exporter fd/pid words in the handle rewritten to the local ones).
- Start-up IPC check by device kernels: `ULT_TP_IPC: rank r <- s store=OK|WRONG` (fatal if
  WRONG) and `rank r -> s load=OK|WRONG` (reported).
- Gates on every output of every rank, from two calls on fresh inputs: per-rank correctness,
  per-rank determinism, rank identity (byte-identical) for replicated outputs.
- `latency_ms` = slowest rank's mean per call, `rank_ms` all of them; launch skew included.
- Launches counted per rank: `workflow/tools/count_launches.py <dir> --slot <dir>/kernel_slot.cpp`.
- `run_ult.sh` kills the group after `ULT_TIMEOUT_S` (default 900 s); children die with the
  parent.

Validated on 59 (GPUs 2,3, 2026-12-02) with the TP2 example below: gates PASS (worst 4.4e-5,
ranks identical), 0.217 ms per call, count 1 kernel per rank per call, negative test (an extra
`single_task`) counted 2.

## 3. Peer memory semantics -- design push-only

| access | 1 process, SYCL peer access | 1 process per GPU, L0 IPC, process sees all TP cards | 1 process per GPU, L0 IPC, process sees only its own card |
|---|---|---|---|
| kernel store into peer | OK (both boxes) | OK (59, drivers 25.48 and 26.27) | arrives (59, 25.48); kernel never completes (59, 26.27) |
| kernel load of peer | WRONG local / OK 59 | OK (59, drivers 25.48 and 26.27) | **returned 0** (59, 25.48; plain, system-scope atomic, `BIAS_UNCACHED`); kernel never completes (26.27) |
| peer atomics | unsupported | not tested | unsupported |
| copy-engine peer memcpy | OK mostly; once zeros (local) | not used | not used |

59 = GPUs 2,3 on different CPU root complexes, `intel_iommu=off`; 2026-12-04, host and container
(the same results with and without container restrictions). The "own card only" column is a
setup bug (the TP golden ULT narrowed each rank's mask until 2026-12-04), not a platform limit:
**every process must see the peer's card**. torch `symm_mem` (SYCL `ipc_memory`) processes see
all cards and read the peer correctly too.

Design still **stores into the receiver's buffer and polls own memory**: a store is one posted
PCIe crossing, a load a round trip. Tag every word, bound every wait. A `load=WRONG` in the
ULT's start-up check now points at the setup (mask, driver, IOMMU), not at a known platform
limit -- record it and stay push-only. Validate mappings with device kernels, never with a
memcpy.

## 4. Data: shards and references

- Shards come from the pipeline's ranks (`rank_paths`), not re-split by hand, when possible;
  `workflow/tools/check_tp_shards.py <contract>` proves they reassemble to `full_path` along
  `shard_axis` (`TP_SHARDS_OK=1`; swapped ranks fail).
- A replicated output (after an all-reduce) must be byte-identical across ranks: sum partials
  in rank order on every rank.
- A library all-reduce (XCCL) sums in another order than a single-card reference: leave margin
  in the tolerance, and check the baseline chain against the reference too.
- MoE: near-tie router scores flip expert choice under harmless rounding -
  `workflow/tools/topk_margin.py`.

## 5. Hangs and resets

- Every wait on a peer is bounded (spin limit -> NaN + fail word); a missing peer fails the call.
- Killing a process whose kernel spins can reset the GPU; check the link afterwards (a reset
  left a card at Gen2 once). Give back-to-back multi-rank launches ~15-20 s.
- Graph capture: per-call values (epochs) in device memory, advanced by the kernel. A host
  argument is recorded once (the oneCCL Arc all-reduce failed in XPU graphs this way).

## 6. Into the serving engine

[references/integration.md](references/integration.md): IPC setup and cookie check, rank
agreement on every setup step and on the dispatch decision, standard-path fallback, sticky
failure codes, graph-capture rules.

## Assets

`assets/` -- TP2 row-parallel GEMV with the all-reduce inside the one kernel
(`tp2_gemv_allreduce_slot.cpp`), its data generator, and `run_tp2_example.sh` (build + run +
launch count against the golden ULT template). See [assets/README.md](assets/README.md).
