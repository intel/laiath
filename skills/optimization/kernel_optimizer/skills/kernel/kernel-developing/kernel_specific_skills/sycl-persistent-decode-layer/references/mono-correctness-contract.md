# Math and handoff contracts that must not be lost during mono performance optimization

Source: 2026-11-13 to 16, session 4/6, FP8, two activation dtypes, actual TP2 Graph.
This file describes failure mechanisms that have been located. For the specific protocol
parameters, the current implementation and its independent oracle remain authoritative.

## 1. Keep the canonical math first, then adjust the schedule

- Keep the K partials, merge order, FMA/DPAS accumulation, where scales are applied, the rounding
  boundaries of norm/activation/per-expert outputs, and the TopK tie and route order. Hoisting the
  RMS factor out of the GEMM, or moving routing ahead of down, may cross an FP16/BF16 rounding
  step. These are not automatically equivalent transformations.
- In session 4/6, re-association candidates passed the local tolerance but changed MoE routing
  and the generated output. Keep the canonical split, then optimize balance/memory access. This
  lowers the cost of numerical changes getting mixed into performance experiments.
- Validate FP16 and BF16 separately. The trick of converting FP8 to scaled-half must preserve NaN,
  signed zero and subnormals, and must check the BF16 activation range. Do not narrow BF16
  activations to FP16 just because the weights are representable in half. For the decode
  reference see [FP8 GEMV](../../sycl-small-m-gemv/references/fp8-e4m3.md).
- The independent oracle must not copy the candidate's decode/summation implementation. Cover
  single bytes and packed pairs, cancellation, near ties, padding/unequal context lengths. Check
  intermediate values, routes, KV and the final output together. General tolerance, bit-exact
  equivalence and model accuracy are different contracts; report each one as the task requires.
  Do not accept a change on a single dataset score alone.

## 2. Complete visibility from the actual writer to all consumers

First, for each payload, mark the owner, actual writer, publish word, address space, scope and
all readers. One validated in-device global-scratch handoff chain is:

```text
actual writer stores → writer release / publish RMW protocol
  → leader observes completion and does device acquire
  → WG barrier with global/local memory semantics → other consumer loads
```

This does not replace a cross-GPU protocol. Peer visibility is audited separately against that
mailbox's system scope, cache policy and payload/tag atomic contract. If the publisher is not the
writer, the handoff from writer to publisher must be proven; keeping only the leader fence is not
enough.

- The release participants can be reduced to the cohort that actually writes, provided the full
  publish chain and every barrier that needs all participants are kept. Do not infer "we can
  delete it locally" from "the reference implementation has a few fewer fences".
- An SLM-only barrier with only `WorkgroupMemory` after the leader acquire does not automatically
  pass global payload visibility to other work-items. Prove the dataflow first, then choose the
  memory semantics.
- A UC flag load solves cache behavior; it does not by itself prove acquire of the payload.
  Changes between generic/global address spaces may drop hints. For every compile/JIT, check the
  actual full kernel, with the actual dtype/WG/GRF, at every wait point: the final send/cache
  encoding, atomic width and global operations. Save the SO/ISA hash.

## 3. Which part of the tail wait kernel completion can replace

Only when the subsequent users of the output are in a **dependent later kernel/Graph node**, and
no consumer inside the current kernel still needs that global join, can you evaluate relying on
kernel completion to remove the tail wait. The same in-order stream is a condition for this to
hold in this round; it does not generalize to independent streams or Graph branches. Keep the
counter/tag/epoch needed by WGs that are still polling, the mailbox WAR protection, and health.

The lack of gain from removing tail barriers in historical TP4 INT4 does not contradict the
beneficial specialization in this round's TP2 FP8: their protocols, wait positions and baselines
differ. Extra compute/registers are also not a logical reason that barriers cannot be removed, but
their cost must be measured together in the normal full layer.

## 4. Wait diagnostics, fail-stop, and re-entry

Distinguish two implementations: write a sticky diagnostic on overrun and keep waiting, or enter a
validated coordinated abort. The former has no time-bounded kernel exit guarantee. The latter must
prove it does not leave another WG/peer waiting forever on a barrier that will never be reached.
Do not treat a timeout as data being ready and release consumers early.

For fail-stop mono, inject invalid metadata, delayed ranks, epoch/tag wrap, and fresh-control
re-entry after a shared health failure. Public output/residual/KV must meet the failure contract.
When shared sticky health has already failed, a new local control not being written back to 1 is
not necessarily a bug by itself. Check the real guarantee, "the failure persists and public state
updates are forbidden". Do not write implementation details of the diagnostic mirror into the
contract.

## 5. Graph and ABI boundaries

New packed weight parameters and direct greedy output must validate device, dtype, shape, stride,
capacity, alias and capability before enqueue. Keep a compatible fallback; do not silently fall
back after submission. Do pack, preparation and long-lived buffer allocation before capture.
After reload, addresses, versions and derived weights must be consistent.

Enable the sampling fast path only under an exactly matching pure-greedy condition: check sampler
type, request options, processors, logprobs, prefill/speculative paths, etc. Keep the global token
id, tie, output dtype/shape, count, epoch/health and one-shot result-consumption semantics. The
standalone pipeline gain from dropping intermediate candidates and the duplicate sampler still
needs model E2E validation.

Mixed tests should vary inputs, routes and KV, alternate eager/Graph, vary the valid rows and
padding, and cover epoch wrap-around. Back-to-back replay with constant inputs cannot find all
stale-state or output-slot lifetime problems.
