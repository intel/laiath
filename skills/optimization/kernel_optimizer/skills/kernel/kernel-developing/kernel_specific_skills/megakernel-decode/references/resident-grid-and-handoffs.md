# Resident grid and cross-WG hand-offs

Source: the POC (2026-10-23 to 10-31) and the public kernels in vllm-project/vllm-xpu-kernels#685
(`mono_layers.hpp`). The code for the primitives is in [`../assets/handoff.hpp`](../assets/handoff.hpp).

## Grid

- **One WG per Xe core, all resident**: B70 = 32 Xe cores → 32 WG × 512 work-items (32 SIMD16
  sub-groups) with 256 GRF (`grf_size<256>` / `-doubleGRF`). 512 × 256 GRF fills a core's thread
  slots, so no second WG can land on the same core, and every WG is running when another waits on it.
- 1024 work-items × 128 GRF also fills a core once; the second kernel family uses both shapes
  (512/256 GRF for front stages, 1024/128 GRF for tails) and checks cooperative capacity
  (resident WGs, spill, SLM) **before** submitting, raising instead of launching a grid that
  cannot be resident.
- More WGs are only allowed if threads AND SLM still fit once each; never rely on the scheduler
  to place a waiting WG and its producer at the same time.
- Guard at dispatch: require `gpu_slices * gpu_subslices_per_slice >= 32` (or the kernel's grid),
  not just "is BMG": a G21 (20 Xe cores) passed an `is_bmg()` check and every wait timed out.
- Empty-kernel launch on B70 ≈ 2.75 µs; one extra empty hand-off ≈ 1.4 µs (POC, 10-27). Fusing
  saves the first and pays the second: a hand-off is cheaper than a launch only if stages do not
  have to drain completely.

## Hand-off protocol (per stage)

```
stage k work → signal(cnt_k)                       // every WI: release fence; barrier; lid0: fetch_add(release)
             → issue next-stage register preloads   // after signal: the fence already retired
             → wait_for(cnt_k, NWG * call)          // lid0 polls (signed diff), barrier
             → stage k+1 reads stage k's global output
```

- `call` = a per-launch epoch read from device memory at kernel start and bumped by the kernel
  once per launch. The host passes nothing that changes per step → graph capture works, and the
  per-stage counters are never reset (target = `NWG * call`; compare `(int32_t)(load - target) < 0`
  so 32-bit wrap after 2^27 calls is safe).
- One counter per stage, each on its own 64 B line (stride 16 × uint32).
- **Every work-item must execute the release fence before the barrier.** Fencing only in lid0
  lost data (other work-items' stores were not yet visible when the counter moved).
- **No device-scope acquire fence after the wait**: it lowers to an L1 invalidate on every thread
  (`fence.ugm.invalidate`) and delays the hand-off. It is safe to omit only because (a) a WG never
  reads the hand-off lines before the matching wait in the same launch and (b) L1 starts clean
  every launch. A GDN-layer regression of 99.5 → 106 µs was two such acquire fences that IGC had
  previously elided; removing them gave bit-identical outputs.
- Counter-view from the second kernel family (TP4): its counter barrier keeps the acquire. The
  release RMW's return value fixes the completion target of the current 32-WG cohort; the WG then
  acquires the completed release sequence. The counter is 32-bit and the compare is wrap-safe,
  with no extra last-arrival gate. Measured cost of adding a device-scope acquire to `wait_for`
  in the SGLang port of case 1: +0.9 / +1.3 µs per call on the 1-row attention kernel, 0 on GDN
  (not taken). Choose with that number; omit the acquire only under conditions (a) and (b) above,
and write the whole writer → publisher → leader → consumer chain down first (the second family's
correction of its own earlier "UC + clean L1 is enough" rule:
`../../sycl-persistent-decode-layer/references/mono-correctness-contract.md`).
- In MKPROF (stamped) builds the acquire fence in `wait_for` invalidated L1 (+1.4 µs on the next
  load); unprofiled builds did not — profile-derived sync costs are overstated.
- **A standalone fence does not order a hand-off.** In the candidate-exchange kernel, relaxed
  stores + `atomic_fence(release)` + relaxed `fetch_add` let the last WG read the previous call's
  partials in ~0.5% of calls, only inside the serving engine (deep queue, inputs changing every
  call). Fix: release stores of the keys and one acq_rel counter RMW per call (the last arriver
  decides). The layer kernels' `signal()` (fence + release RMW) was never affected. A stress test
  with identical inputs and host sync per step cannot find this; an in-kernel store-only
  diagnostic ring did.

## What a sync costs and why waits look long

| quantity | value | where measured |
|---|---|---|
| hand-off, all 32 WGs arrive together | ~0.33 µs (10-23), ~0.6–0.8 µs (11-22, two runs, clock not locked) | local B70, `assets/sync_cost_probe.cpp` |
| last arrive → first leave, inside the real kernel (profiled) | 1.4–2.3 µs | POC TP2, 10-26 |
| empty kernel launch | ~2.75 µs | POC, 10-27 |

A wait's time is mostly the *previous stage's slowest WG*, not the protocol. Remove imbalance
first (equal rows per WG, static + dynamic split for uneven work), then remove hand-offs.

Same numbers from the second family (32 WGs, bounded wait + health): one grid barrier 0.58–0.63 µs
per full round, 0.46–0.47 µs last arrival → release; but 717 barriers/step held ~1.19 ms of
residency around them (drain, refill, skew) vs 0.45 ms of pure barrier time
(`../../sycl-persistent-decode-layer/references/grid-barrier-and-phases.md`).

## Contention traps (each was a multi-µs loss)

| symptom | cause | fix |
|---|---|---|
| 6–10 µs "WG dispatch ramp" at kernel start | every work-item read the epoch with an atomic load → lowered to `atomic_or` RMW, ~1024 threads serialized | L1-uncached plain load (`read_hint<cache_control<uncached, L1>>`): −3.4 µs |
| UC hint lost, counter stuck, health fired (second family) | `annotated_ptr` read hint dropped after the pointer went through the generic address space; the standalone probe (global AS) emitted `.uc` and hid it | explicit LSC UC load builtin, or keep the pointer global; check the final ISA |
| LL polling of 2048 words by 32 WGs +16 µs | atomic loads = RMW | uncached plain loads (on boxes where inbound P2P writes refresh L2 — see the all-reduce skill) |
| +20–38 µs with dynamic attention pages | one global ticket counter shared by 1024 sub-groups serializes at L2 | static split, or per-row ticket pools touched by few WGs |
| WG/SG ticket pools for a GEMV much worse | barrier + atomic latency per ticket | static ownership |
| 64-bit top-k keys +4.8 µs (+3.2 µs in another version) | int64 is emulated on Xe2 | 32-bit keys / two-pass |

## Fail-stop (any kernel that waits on another device)

Bound every wait on a peer by the sub-group clock (`syclex::clock<clock_scope::sub_group>()`,
~2.8 GHz, 64-bit; the device-scope clock is not supported on B70). On timeout set a sticky FAILED
health word in device memory; later waits check it every 256 polls and exit at once; the host
reads it and stops every rank. A stalled peer then fails both ranks instead of hanging them.
#685 uses ~12 s (2^35 cycles).
