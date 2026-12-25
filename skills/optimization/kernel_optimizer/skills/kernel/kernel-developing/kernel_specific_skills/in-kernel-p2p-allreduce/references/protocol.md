# Mailbox protocol details

Sources: POC 2026-10-26 (box A, the two GPUs report PCIe topology NODE), 2026-10-31 (box B: local
box, 2×B70 on different CPU root ports), vllm-project/vllm-xpu-kernels#685.

## Setup

**One process, two GPUs** (POC, demo):

```cpp
devs[0].ext_oneapi_enable_peer_access(devs[1]);
devs[1].ext_oneapi_enable_peer_access(devs[0]);
sycl::context ctx({devs[0], devs[1]});            // both queues in this context
uint64_t* mbox_r = sycl::malloc_device<uint64_t>(n, q_r);   // each rank in its own memory
// rank r's kernel gets mine = mbox_r, peer = mbox_{1-r}
```

**One process per GPU** (serving engines): allocate the region with Level Zero IPC-shareable
device memory, export `[pid, dma-buf fd, cookie, raw ze_ipc_mem_handle_t]`, open the peer's with
the fd passed over a unix socket (or the raw handle, or `pidfd_getfd`), accept only if the peer's
cookie reads back (#685 `mono_ipc_create/export/open/ptr`). One region per layer
(`own + i * mbox_bytes`, same offset in the peer).

Every launch on one rank must be matched by the same launch on the other, in the same order.

## Word format and tags

```cpp
// word = [tag16 | hi16(v)] [tag16 | lo16(v)]  (8 B, stored with one 64-bit atomic store, system scope)
uint64_t mb_word(uint32_t v, uint32_t tag) { uint64_t t = tag & 0xffff;
  return (t << 48) | ((uint64_t)(v >> 16) << 32) | (t << 16) | (v & 0xffff); }
bool mb_match(uint64_t w, uint32_t tag) { uint32_t t = tag & 0xffff;
  return (uint32_t)(w >> 48) == t && ((uint32_t)(w >> 16) & 0xffff) == t; }
uint32_t mb_val(uint64_t w) { return ((uint32_t)(w >> 32) << 16) | ((uint32_t)w & 0xffff); }
```

- **Why**: on box B (GPUs on different CPU root ports) the earlier word
  `value32 | call32 << 32` failed intermittently: exactly one word per bad call had the new tag and
  a stale value (~1–3% of 1-row calls) → an 8-byte peer store can land as two 4-byte halves. It never
  happened on box A. A raw protocol checker (every work-item one word) did **not**
  reproduce it; it showed only in the full kernel. Diagnose by repeating the kernel and comparing
  rank 0 vs rank 1 bitwise (the kernel itself may be run-to-run nondeterministic, so compare ranks).
- Re-read-until-stable also fixed it (0/1000) but is timing-based and costs a round trip; the tag
  in each half is provable.
- **16-bit tags can alias** with words left from 65536 uses ago → give each kernel configuration
  (1/2/4/8/3/6 rows, verify shapes) its own mailbox region and its own tag counter, so consecutive
  uses of a region differ by exactly 1. This holds only if each call rewrites its whole region: a
  kernel serving several widths from one region (the first MTP prologue) leaves old words in the rows
  a narrow call skips, and those can alias silently — see
  `megakernel-decode/references/batched-and-spec-decode.md` §3.
- The tag counter lives in device memory (read with an L1-uncached load at kernel start, bumped
  once per launch) → no per-step host argument, graph capture works. Re-registering caches must
  keep the counters.
- **Single-buffered words can be overwritten** before the peer reads them when one rank runs a
  call ahead (seen in the candidate-exchange kernel) → double-buffer by tag parity: a rank writes
  tag t+1 only after it received the peer's tag t, which the peer sent only after reading our t−1.

## Polling

- Poll **own** memory. Polling peer memory hung on box A; a peer read is a round trip anyway.
- **Atomic loads vs uncached plain loads**: on box A, L1-uncached plain loads were the
  cheap choice (atomic loads lower to RMW; 2048 words × 32 WGs cost +16 µs). On box B, plain
  uncached polling **hung**: inbound P2P writes did not refresh L2. #685 keeps 64-bit atomic loads
  (system scope) for mailbox polling — portable across both boxes — and uses uncached plain loads
  only for broadcast reads of local data (epoch, tag counter).
- Fast path: one poll; slow path: loop with a clock check every 256 polls.

## Fail-stop

- Bound: ~12 s (2^35 sub-group clock cycles) in #685 (`ext_oneapi_clock_sub_group`, ~2.8 GHz).
- On timeout: set sticky `FAILED` in a device health word, count timeouts, return garbage. Every
  later wait sees FAILED and exits after a few hundred polls. The host reads the word after the
  step and stops every rank. A test shifts one rank's tags (`mono_fault_inject`) and checks both
  ranks give up within the bound.

## Reduction order

Each rank computes `v_rank0 + v_rank1` (rank 0: `mine + peer`, rank 1: `peer + mine`): bitwise
identical outputs on both ranks; swapping the shards between ranks gives bitwise the same output
(test this). Downstream fixed-order logic (router, top-k) then matches across ranks.

## Granularity

- First version: each sub-group sent its 2 rows (≈1000 small writes per card): 12–16 µs per
  all-reduce.
- One contiguous 64-row block per WG, sent by 64 work-items (one 8 B word each, 512 B per WG):
  ~4 µs per all-reduce, at the PCIe one-way floor.
- Send as soon as the WG's rows are final; do not wait for the whole tensor.

## Beyond TP2 (estimate written before any TP4 data; see "TP4" below for an implementation)

With N > 2 GPUs one all-reduce is still one one-way latency, but each GPU pushes N−1 copies
(switch contention grows); for large messages the PCIe bandwidth (~21 GB/s measured all-reduce bus
bandwidth on box A) dominates and the advantage disappears.

## TP4: a second implementation (observation, Qwen3.8 decode layers, 4×B70)

Source: the follow-up kernel family in
[`../../megakernel-decode/references/case-qwen38-tp4-int4-awq.md`](../../megakernel-decode/references/case-qwen38-tp4-int4-awq.md),
validated as four ranks bitwise equal with health 0 over 384 outputs. Per-all-reduce timings are
in that family's own skill
[`../../sycl-persistent-decode-layer/references/in-kernel-allreduce.md`](../../sycl-persistent-decode-layer/references/in-kernel-allreduce.md):
the **fan-out law** (4 GPUs resident, 1 / 2 / 3 peers written per rank: 4.0 / 28.4 / 66.2 µs for
2560 FP16 columns; ~25 send/receive variants did not remove it; a different microbenchmark reached
10.67 µs one-shot, so it is a property of that protocol path, not a proven floor), GDN two-hop
15.19 µs vs QSA one-shot 8.6 µs in production, and "standalone-faster AR was +0.85 ms end to end". An earlier report from the same work (2026-11-11, before the two-stage
protocol) gave 99 all-reduces per step at ~13.5 µs on average (10.7 µs for a 2560-wide one in
isolation, including the following barrier), against ~4–5 µs at TP2 here. Treat the protocol as working, not as tuned.

- **M1: two stages with a column owner (reduce-scatter + broadcast).** Each rank sends its partial
  of a column block to that block's owner (80 columns per owner group). The owner adds the four
  partials in a fixed cyclic FP16 order and sends the sum to the other three. On the owner side
  the sender slot it never used for partials holds the final value. Dense output and MoE DOWN
  are split so that a WG group owns exactly those columns.
- **One FP16 value per 32-bit word: `[tag16 | fp16]`**, tag 16 bits and non-zero. Tag 0 is reserved
  for never-written memory (cf. the zero-tag hole of the MTP prologue in
  `megakernel-decode/references/batched-and-spec-decode.md` §3). The mailbox advances one tag per
  use, and a full 32-bit cohort epoch is still checked separately. 50% payload efficiency, the
  same as the dual-16-bit 8-byte word, but no 8-byte tear question.
- **Other row counts, TP8 and some stages use a vector payload plus a ready word.** Payload words
  are FP16 pairs; one system clean / release, then one aligned 32-bit plain P2P store per peer
  publishes the epoch-ready word. The receiver matches the ready word, then invalidate / acquire,
  then reads the payload. Double buffers, a mailbox per stage and per row count. This is the "flag
  after data" pattern that costs a fence here (4.8 → 10.0 µs one-way in the probe); it is used
  where the payload is too large for tagged words.
- **Dedicated transport sub-groups.** In the 1024-work-item WG, SG0..4 do the send, poll and
  sum for the WG's 80 columns. The other SGs are free after publication and issue L2 prefetches of
  the next weights (`megakernel-decode/references/dataflow-and-overlap.md`).
- **Region allocation**: device memory with `ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_UNCACHED`, exported
  per layer. FDs are passed between processes with `SCM_RIGHTS` (a raw FD number from another
  process is not a local FD). Setup checks a cookie and a transport *wire version*, so mixing old
  and new binaries is refused even when the native ABI matches. Cost: ~11.25 MiB per layer at TP4
  (22.5 MiB at TP8) plus graph scratch. Create the regions **before** the serving engine plans its
  KV memory.
- Polling there uses L1-uncached plain loads, while box B above needed atomic loads (plain
  uncached polling hung). Whether the uncached-biased allocation is what makes plain polling safe
  on such a box is **not verified**; their measurement shows its price at TP2 (default flags
  4.02 µs vs `BIAS_UNCACHED` 6.22 µs per all-reduce, no difference at TP4). Test both on the
  target box before choosing.
- Two more polling traps from that work: the polling load can be **hoisted out of the loop**
  (an L1-UC plain load plus a compiler barrier still never saw the update; a group collective or
  the bounded health check inside the loop prevented it), and a UC hint written through
  `annotated_ptr` was **lost once the pointer passed through the generic address space** (stale
  L1 lines, counter stuck). Check the final ISA
  (`kernel_basic_skills/hw-profile-and-asm-analysis/references/isa-gates-for-sync-kernels.md`).
- Health words are read by one representative per sub-group / group and broadcast, not by every
  work-item.
- Estimates for one-shot vs two-shot vs ring at TP4 (α–β, not measured) and a microbenchmark plan:
  one-shot and two-shot cross near ~30 KB per rank (α ≈ 2 µs, 22 GB/s). Below that, one-shot
  with every WG reducing all four partials redundantly also removes the post-all-reduce barrier.
  Ring (6 serial steps) has no topology reason on fully connected PCIe P2P.
