---
name: sycl-cooperative-multistage-fusion
description: >
  Fusing several dependent decode stages (e.g. hyper-connection DOWN → UP, norm + projection, or
  compute + custom peer all-reduce) into one SYCL kernel on Intel B70: role-split work-groups with
  epoch flags, Level Zero cooperative launch inside a Torch XPU graph (CooperativeGraph pattern),
  why `use_root_sync` cannot be captured, bounded waits that report but never release, and a
  push-based P2P transport with LSC sysrel/sysacq fences. Includes the decision data: when fusion
  itself paid (0.8–2.4% over unfused kernels of the same algorithm) vs when the algorithm change
  paid, and six fusions that were faster as kernels but neutral or worse end-to-end. Also the
  prefill (large M) mHC kernels (Qwen4). Use before
  writing any multi-stage fused SYCL kernel or a custom in-kernel collective.
---

# Multi-stage fusion with cooperative SYCL kernels (B70)

> Part of the decode-megakernel family; start at [`megakernel-decode`](../megakernel-decode/SKILL.md) (design, rules, TP2 and TP4 cases, family map). This skill: role-split fusion, peer transport and fusion decisions in the second family.

Source: `csrc/qwen38/hc_fused_*`, `peer_*` (copied in [`../sycl-persistent-decode-layer/assets/source/`](../sycl-persistent-decode-layer/assets/source/README.md)), and the
experiment logs behind them (Qwen3.8 TP4/TP8 decode). Generic SIMT rules:
`kernel_basic_skills/sycl-simt-codegen`. A per-layer persistent variant of the same idea:
`sycl-persistent-decode-layer`.

## Result that defines the rule

Flash-HC (DOWN → UP, 3 stages) fused into one role-split kernel, used by default for M4–8:

| | M2–8 cold-weight latency | E2E B8 TPOT |
|---|---|---|
| native 3 kernels | 39–62 µs | TP4 INT4 25.93, TP8 INT4 23.95, TP8 FP8 22.48 ms |
| fused, DPAS | 36–37 µs | 23.00, 21.39, 19.75 ms |

But versus **unfused DPAS kernels**, fusion itself saved only 0.8–2.4% — the gain came from switching
the projections to DPAS. Always split "fusion gain" from "algorithm gain" before keeping a fusion.

## Read in this order

1. This file.
2. [`references/cooperative-launch-and-roles.md`](references/cooperative-launch-and-roles.md) — role
   split, epoch flags, CooperativeGraph, `use_root_sync` vs graph, bounded waits.
3. [`references/peer-transport.md`](references/peer-transport.md) — push-based P2P all-reduce for TP4/TP8.
4. [`references/fusion-decisions.md`](references/fusion-decisions.md) — kept / rejected fusions with numbers.
5. [`references/hc-prefill-large-m.md`](references/hc-prefill-large-m.md) — **prefill (large M)** mHC
   kernels (ESIMD): fused up + collapse, rms-only combine_norm, split-K down, rejected down + act.

## Top rules

1. **One poller per WG.** Every thread atomically reading the epoch: 172 µs at M1; tid0 polling plain
   loads, others waiting on a WG barrier: 33 µs.
2. **Pad each flag slot to 64 B; make epochs monotonic** (no reset kernel, graph-replay safe).
3. **Prefetch consumer weights before waiting** (the first 10 B blocks of UP into registers) — they do
   not depend on the producer.
4. **Capture-safe cooperative launch**: clone the native `ze_kernel` outside capture, set args from
   `KernelInfo`, query `zeKernelSuggestMaxCooperativeGroupCount`, append
   `zeCommandListAppendLaunchCooperativeKernel` during capture; return false before submission if the
   residency is insufficient. Normal vs cooperative launch cost ≈ 1.1 µs both.
5. **`use_root_sync` cannot be finalized in a UR graph** — use it only in eager; fall back to a
   two-kernel path while `currentStreamCaptureStatus == Recording`.
6. **Timeouts report, never release**: after 2^24 polls CAS a diagnostic code into a status word and
   keep waiting — releasing would consume data that has not arrived.
7. **Cross-WG or cross-GPU sync can eat the saved launches** — six measured fusions lost or tied E2E.
