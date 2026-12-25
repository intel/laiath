# Fences, barriers and polling in SYCL SIMT (cross-WG and cross-GPU)

The megakernel's hand-off protocol, its costs and its primitives (`assets/handoff.hpp`):
[`../../../kernel_specific_skills/megakernel-decode/references/resident-grid-and-handoffs.md`](../../../kernel_specific_skills/megakernel-decode/references/resident-grid-and-handoffs.md).

## 1. Polling loads get hoisted (trap)

A peer ping-pong timed out because the polling load was hoisted out of the loop; an L1-UC plain load
plus `asm volatile("" ::: "memory")` still never saw the update. Fixes that worked: an
`atomic_ref<..., memory_scope::system>` relaxed load in the poll loop (simple, but it is an RMW, see
`cache-atomics-scope.md`), or a loop that also contains a group collective (`any_of_group`) and the
bounded health check, which prevents hoisting of a UC plain load. Verify in the ISA that the load is
inside the loop.

Second case (cross-WG on one card, whole-step megakernel, 2026-12-06): a plain `annotated_ptr` UC load
was hoisted too (stale value). `__builtin_IB_lsc_load_global_uint(p, 0, 2)` (one L1-uncached / L3-cached
LSC load) plus `asm volatile("" ::: "memory")` in the loop worked, with the same speed as the RMW poll
([case](../../../kernel_specific_skills/megakernel-decode/references/case-minicpm5-2b-whole-step-b70.md)). Not tested across GPUs.

## 2. `release` fences wait for the thread's outstanding loads (rule)

A producer `signal()` = `atomic_fence(release, device)` + `group_barrier` + leader `fetch_add(release)`.
The release fence drains the thread's in-flight loads, so **issue the next phase's prefetch/loads after
the signal**, not before.

## 3. Acquire must cover the real payload handoff

On this round's compiler stack, a device acquire has a per-thread L1 invalidate cost.
**Superseded (2026-11-16)**: the old "first read + clean L1 + UC lets you skip the acquire" only
discussed the cache. It did not independently prove the full release/acquire contract. First list the
chain writer→publisher→leader→all consumers. Only if other synchronization already covers it, evaluate
removing the duplicate acquire.

The SLM-only `__spirv_ControlBarrier(Workgroup, Workgroup, AcqRel | WorkgroupMemory)` applies only to
data covered by its memory semantics. When global scratch is handed to other work-items through a leader
acquire, this round's mono keeps a WG barrier with global/local memory semantics. A UC flag load cannot
replace the payload acquire. Across GPUs, also check the system scope; see
[`../../../kernel_specific_skills/sycl-persistent-decode-layer/references/mono-correctness-contract.md`](../../../kernel_specific_skills/sycl-persistent-decode-layer/references/mono-correctness-contract.md).

## 4. Shared flags: one reader per WG (rule)

1024 threads each doing `atomic_ref::load` (= atomic_or RMW) on one epoch serialize; a leader read +
WG broadcast took a fused kernel from ~172 µs to 33 µs at M1.

## 5. Cross-GPU mailboxes on BMG

- **BMG P2P exposes access but not peer atomics** (Level Zero P2P property flags=1 across cards, 3 only on
  the same card): protocols needing remote atomic RMW were rejected before submission. Write remote words
  with plain stores or relaxed system-scope atomic *stores*; do RMW/polling only on local memory (the
  receiver polls its own mailbox).
- IPC peer memory must be allocated uncached (BIAS_UNCACHED) to pass coherence checks on 4 cards.
- A 64-bit write across PCIe root ports may land as two 4 B halves: tag **each** 16-bit half
  (`tag|hi16|tag|lo16`) so a torn word is detected.
- A verified fixed payload/epoch cohort can concentrate some system fences on the leader: standalone
  AR ~15.9 µs (XCCL) → ~11.8 µs; 160 producers each doing their own fence/send took ~109 µs. The
  precondition is that publication from the actual writer to the leader is already covered. Do not
  generalize this to "any writer only needs a leader fence".
- Bounded wait: fast path one read, slow path timed with `ex::clock<sub_group>`, sticky health bit on
  timeout. Each launch must pair with exactly one launch on every peer (epoch on device).
- Fan-out cost law and protocol choices: `kernel_specific_skills/sycl-persistent-decode-layer/references/in-kernel-allreduce.md`.

## 6. When an explicit L2 prefetch helps

`ex::prefetch(ptr, n, ex::properties{ex::prefetch_hint_L2})` competes with demand loads in a saturated
stream (0.05–1.3 µs slower for every segment length in a 32-WG stream). It pays off in windows where DRAM
is idle — while waiting on an all-reduce or a hand-off (−0.154 ms and −0.065 ms E2E in two cases).
Third case (rule now): in a single-card whole-step kernel, the next stage's first rows prefetched inside
every hand-off (after arrive, before the poll) gave −0.23 ms / token, with a budget of about one row
batch; larger budgets, and the same prefetch at stage start, in the GEMV loop or in the GEMV tail, were
equal or slower ([case](../../../kernel_specific_skills/megakernel-decode/references/case-minicpm5-2b-whole-step-b70.md)).
