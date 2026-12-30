---
name: in-kernel-p2p-allreduce
description: >
  Tensor-parallel all-reduce done inside a running compute kernel on Intel Xe2 GPUs over PCIe P2P
  (no oneCCL/XCCL call): push (value | tag) words into the peer GPU's mailbox, poll own memory,
  fixed-order local add. Covers the low-latency (LL) word format with a 16-bit tag in each 32-bit
  half (torn 8-byte peer writes), per-configuration mailbox regions and tag counters, parity
  double-buffering, bounded waits / fail-stop, peer access vs Level Zero IPC setup, and the cost
  model (one PCIe one-way latency per all-reduce vs library alpha). Use for: in-kernel
  communication, fused all-reduce, custom all-reduce, P2P, peer access, mailbox, NVSHMEM-style
  put, LL protocol, torn write, TP2 decode, communication roofline, multi-card B70, no P2P, host
  memory mailbox.
---

# In-kernel P2P all-reduce (TP2, small messages, Xe2 over PCIe)

Worked case: the two all-reduces per decoder layer of the TP2 megakernel
([`../megakernel-decode/`](../megakernel-decode/SKILL.md)), 2048 fp16/fp32 values (4–8 KB) each,
2×Arc Pro B70 on PCIe 5.0 x16 (box A: GPUs report topology NODE; box B: GPUs on different CPU
root ports). Public code: vllm-project/vllm-xpu-kernels#685
(`mono_layers.hpp`: `mb_word` / `mb_match` / `mb_send` / `mb_wait`; `mono_ops_xe2.cpp`: IPC regions).

## Result

| | per decoder layer (2 all-reduces) | measured on |
|---|---|---|
| vLLM XCCL all-reduce kernels, graph on | ~18 µs (9.6 + 8.4) | box A, POC 2026-10-26, trace |
| in-kernel push all-reduce (two-card − single-card no-comm) | ~7.5 µs (±3 µs, different builds) | box A, POC 2026-10-27 |
| PCIe floor: 2 × one-way latency | ~7.4 µs (3.7 µs one-way) | box A, p2p probe |
| first in-kernel version (per-SG 2-row sends, ~1000 small writes/card) | 12–16 µs **per all-reduce** | box A, POC 2026-10-26 |

Demo in `assets/` (2026-11-22, box B = 2×B70 on different CPU root ports, oneAPI 2026.1, clocks
not locked):
**~4.3–4.4 µs per all-reduce** (e.g. (289.4 − 13.7 µs)/63 back-to-back all-reduces in one
launch; two runs), one-way push latency 4.7–4.8 µs (64 floats, no fence) / 10.0 µs (2048 floats + system release fence
before the flag), 0 timeouts, 0 wrong values, rank0 == rank1 bitwise.

## The protocol in five lines ([references/protocol.md](references/protocol.md))

1. Each rank owns a mailbox in its own device memory; the peer gets a device pointer to it (same
   process: `ext_oneapi_enable_peer_access` + one context; one process per GPU: Level Zero IPC).
2. A WG writes **its own contiguous block of rows** (64 per WG) into the **peer's** mailbox with
   plain/relaxed stores (posted PCIe writes) — no flag, no fence: the tag inside each word says
   "this call's data has arrived".
3. Word = 8 B = `[tag16 | value_hi16][tag16 | value_lo16]`, so a peer write that lands as two 4-byte
   halves never matches. Separate region + tag counter per kernel configuration; parity slots if
   the same word can be rewritten before the peer read it.
4. Poll **own** memory only (reading peer memory is a PCIe round trip; on one box it hung), with
   atomic loads where inbound P2P writes do not refresh L2.
5. Add in a fixed order (`rank0 + rank1` on both ranks) → bitwise identical results; bound every
   wait (sub-group clock) and fail-stop via a sticky health word.

## Rules

- **Write, never read, across PCIe.** Writes are posted (one-way latency); reads wait for a round
  trip. Peer atomics were not supported on the B70 boxes (`atomics_supported` = 0).
- **Few large contiguous writes per WG**, not many small ones (12–16 µs → ~4 µs per all-reduce).
- **No separate flag/ack**: a flag after the data needs a system-scope release fence and a second
  write; the probe shows 4.8 → 10.0 µs one-way when 2048 floats + fence precede the flag.
- **No buffer clearing per call**: tags only grow; clear once at allocation.
- Communication barely overlaps compute in a layer (AR #1 feeds the MoE, AR #2 ends the layer):
  the win is removing the library's α, not hiding it. Ranks settle into an alternating skew (one
  waits ~8 µs at AR #1, the other ~9.5 µs at AR #2).
- Check the PCIe link speed of both GPUs before timing (Gen2 fallback after GT resets: +15% per
  layer for the megakernel).

## Three transports: run the picker, use what passes

`p2p` (peer device memory), `hostipc` (host USM shared by IPC handle) and `memfd` (imported shared page); the
last two need **no P2P** and poll with **uncached LSC** ops. Which pass depends on the platform:
[`assets/pick_transport.sh`](assets/pick_transport.sh) checks all of them (correctness and time) and names one.
Matrix and stress results: [references/host-mailbox-no-p2p.md](references/host-mailbox-no-p2p.md).

## Peer access semantics seen on 2×B70 (observations, 2026-12-02)

- **Peer loads: work only if every process sees the peer's card; still design push-only.**
  Single process with SYCL peer access: a kernel load of peer memory returned zeros on the local
  box (driver 25.44, `p2p_probe` `read=WRONG`, every run) but correct data on the 59 box (driver
  25.48, `read=OK`, 22.5 GB/s peer write, 2.4 us one-way). One process per GPU with Level Zero
  IPC (59, GPUs 2,3, 2026-12-04): when each process saw only its own card (`ZE_AFFINITY_MASK`
  narrowed per rank), a kernel load of the peer returned 0 (driver 25.48; plain, system-scope
  atomic and `BIAS_UNCACHED` alike) or never completed (driver 26.27, container); with every
  process seeing all TP cards (as serving processes do), loads and stores both worked on both
  drivers. So keep the mask whole in every rank process, and design **push-only** anyway (store
  into the peer, poll own memory): a peer load is a PCIe round trip.
- **Peer atomics unsupported** (`atomics_supported` = 0 on every pair, both boxes).
- **Copy-engine peer memcpy is not a reliable check**: once it returned zeros in a test
  sequence on the local box (other runs OK). Validate a mapping with a device kernel.
- **Graph capture: epochs in device memory.** A per-call value passed as a host kernel argument
  is recorded once and replays unchanged; the oneCCL Arc all-reduce failed in XPU graphs exactly
  this way (a host-computed pattern baked into the graph). Keep tag counters in a device word the
  kernel advances (the kernel_optimizer contract field `kernel.capture_safe` enforces it).
- Testing the protocol across real processes (IPC buffers, per-rank gates, rank identity,
  launch counting): [`../../kernel_toolchain_skills/multi-gpu-tp-kernel-testing/SKILL.md`](../../kernel_toolchain_skills/multi-gpu-tp-kernel-testing/SKILL.md).

## Read next

- [references/protocol.md](references/protocol.md) — word format, regions, polling choice, setup
  (peer access / IPC), fail-stop, what went wrong on which box.
- [references/comm-cost-model.md](references/comm-cost-model.md) — α-β models (single α, ring,
  graph bubble) vs measured; why the in-kernel version is below every library model.
- TP4 (a second, untuned implementation: column-owner two-stage, `[tag16|fp16]` words,
  uncached-biased regions, wire version): [references/protocol.md](references/protocol.md) "TP4".

## Assets

| file | what |
|---|---|
| [assets/p2p_allreduce_demo.cpp](assets/p2p_allreduce_demo.cpp) | self-contained two-GPU demo of the protocol: dual 16-bit tags, parity slots, bounded wait, fixed-order add; modes: 0 no comm, 1 dual tag, 2 legacy `value | tag<<32` |
| [assets/p2p_latency_probe.cpp](assets/p2p_latency_probe.cpp) | push/pull ping-pong between two GPUs: one-way latency, effect of payload size and fence scope; prints peer access / atomics capability |
| [assets/tp2_allreduce_transports.cpp](assets/tp2_allreduce_transports.cpp) | the all-reduce over `p2p` / `hostipc` / `memfd`: two processes, tagged words, every element checked, timing, negative control |
| [assets/pick_transport.sh](assets/pick_transport.sh) | build, run all transports and sizes, print `USE: <transport>` |
| `build.sh`, `run.sh`, `reproduce.sh` | build and run from this directory (`GPUS=0,1`) |

The legacy word (mode 2) did not tear in this raw demo — the tearing was seen only inside the
full megakernel under load (see protocol.md); the demo is a protocol reference, not a tear
reproducer.
