---
name: deterministic-reduction-and-bit-identity
description: >
  Keeping kernel output bitwise identical (to an old path, run to run, across launch shapes) on
  Intel Xe2/Xe3 SYCL / ESIMD: fp-model=fast unrolling and FMA contraction change reduction bits,
  ticket-ordered cross-WG combine without float atomics (B70 does not dispatch WGs in id order),
  deterministic split-K, and the accept rule for library calls that change bits (batched oneDNN).
  Trigger for: "bit-identical", "bitwise", "deterministic reduction", "run-to-run", "float atomics",
  "split-K determinism", "combine order", "greedy output changed", "fp-fast unroll".
---

# Deterministic reductions and bit identity

Why it matters: a new kernel that is bitwise equal to the old one can be merged on its timing
alone; one that changes bits needs an error check vs an f64 reference and, in an engine, an
e2e quality check (greedy flips are expected at near ties). Decide which of the two you are
building before writing the kernel, and check bits in the harness on every variant.

Evidence: Qwen4-35B-A3B 4K prefill kernels on B70, 2026-12 (LAIATH draft PR #298). Grade per item.

## 1. Compiler-level traps

- **`-fp-model=fast` + `#pragma unroll` changes reduction bits** (R, 3 kernels): unrolling lets
  the compiler reassociate the sum. QSA indexer score loop unrolled: 9% of output words differ;
  the same was seen in the FA and MoE routers. Keep `#pragma unroll 1` on the reduction loop
  when bits must match, and compare bitwise (DUMP/CMP in the harness), not with a tolerance.
- **Restructuring changes FMA contraction** (O): an IQ4 f32 router rewritten as 16 tokens ×
  8 experts per thread (256 GRF) was slower (250 vs 245 µs) and **not** bit-identical, because
  different mul+add pairs were contracted into FMAs. Keep the per-(token, expert) expression
  code verbatim, or make contraction explicit (`sycl::fma`, `-ffp-contract=off` on the TU).

## 2. Cross-WG combine without float atomics: ticket order (O)

Case: MoE down + combine fused (`moe-kernels/moe-prefill-gguf-grouped/`): each token's 8 expert
rows are added into the output in **ascending expert order**, by whichever WG finishes a pair.

- One u32 counter per (token, 32-column chunk), zeroed before the launch (here by the previous
  kernel of the same layer, so no memset launch).
- Pair rank r = number of the token's pairs with a smaller sorted position (= ascending expert).
- Each WG takes an **in-order ticket** (lane 0 atomic increment, broadcast through SLM +
  barrier) and uses it instead of the group id as its tile index. A predecessor (lower tile, same
  chunk) then always has a smaller ticket, so it is resident or done and the waits terminate.
  **Without tickets it is 2× slower**: B70 does not dispatch WGs in group-id order.
- Epilogue: poll the 32 counters (atomic loads); for ready lanes, load the output row (if r > 0),
  `out = out + w·row` (rank 0: `w·row`), store, `fence(gpu)`, atomic increment.
- Result: bitwise deterministic run to run and across column-slice counts; differs from the old
  separate combine only in the last bits (rel 6e-8), error vs f64 unchanged.
- Cost: `fence(gpu)` latency is exposed at 4 threads / EU (removing it: 1082 → 944 µs, not
  usable). A hand-off chain without predecessor waits was bit-exact but 1291 µs (3× epilogue
  code, I-cache); a persistent 64-WG grid with deferred release was 1436 µs; 128 WGs deadlock
  (not all resident at 256 GRF).

- **Hang risk (superseded as a default, LAIATH #360):** this kernel's predecessor spin hung the
  B70 in MTP serving after long prefills (~80% of 32K runs; 0/200 with the kernel off). The
  progress argument ("a smaller ticket is resident, so it finishes") fails when something outside
  the kernel stalls that WG. Prefer a separate combine or a last-arriver ticket (no waits); at
  prefill m = 4096 the last-arriver form was bitwise but slower, because the rows left L3 before
  the last arriver read them (`moe-prefill-gguf-grouped/references/long-prompt-round-2.md` §3).

Decode-side ticket and hand-off primitives: `kernel_specific_skills/megakernel-decode`
(`references/resident-grid-and-handoffs.md`).

## 3. Deterministic split-K (O)

mHC down GEMM (m = 2548, K = 8192 → N = 256, f32 out, B70): K split in kg = 2 oneDNN GEMMs (K 4096 each) into f32
partial buffers, then one reduce + activation kernel that sums the partials **in fixed order**.
178 → 83 µs per call; error vs f64 equal to the single-K path at M 2548 / 4096 (lower at 300);
deterministic. kg = 4 was slower e2e (+1.3 ms per 4K).

## 4. Accept rule for library calls that change bits (R)

When a faster library call (e.g. one batched oneDNN GEMM instead of two) changes the bits,
accept it only if it is **bitwise identical**, or **deterministic run to run with error vs f64
no worse** than the old path (max and rel_l2, at the real M values).

| change | time | bits | error vs f64 | verdict |
|---|---|---|---|---|
| shared-expert gate + up / FA k + v as one batched matmul (src broadcast) | 84 → 66 µs | identical | = | accept |
| QSA indexer 2 × 10 grain-256 GEMMs as one batched GEMM | 123 → 47 µs | differ | grain contract broken | reject |
| GDN alpha + beta (N = 32 each) as a batched pair | — | differ (deterministic) | rel_l2 2.04e-7 vs 1.47e-7, max 2.2e-6 vs 1.2e-6 | reject (worse) |

Note: oneDNN picked an M-dependent kernel for the N = 32 GEMM (bit-identical at M 300, not at
2548 / 4096); `set_deterministic` did not change it. Check bits at every real M.

## 5. When kernels are bitwise equal but the engine output flips

If a harness shows 0 differing words and the e2e greedy text still changes, suspect the engine
(another nondeterministic op, or a scratch region read back after the kernel), not the kernel.
How the pipeline classifies e2e flips is the pipeline's rule (LAIATH: `kernel_validation_skill`).
