---
name: sdp-paged-decode-prefill-cascade
description: >
  Paged-KV SDP/attention decode patterns mined from production: q=1 single-query
  decode, q=2..4 multi-query batched decode (speculative-decode verify), and
  multi-session shared-prefix cascade decode, with DPAS-vs-no-DPAS tradeoffs.
  Use this skill for split-K/flash-decoding two-phase reduction design, paged
  block-table access hoisting, sliding-window (SWA) band masking, and deciding
  when a DPAS matrix-engine rewrite of a decode kernel is or is not worth it.
  This extends sdp-kernels/sdp-bf16/sdp-hd256/infllmv2-sparse-attention
  with paged/cascade/multi-query decode material those skills don't cover —
  read this alongside them, not instead of them.
---

# Paged Decode / Multi-Query / Cascade SDP

Covers attention-decode variants beyond what `sdp-kernels`/`sdp-bf16`/
`sdp-hd256` already document: paged single-query decode, multi-query
(speculative-decode) batched decode, and multi-session shared-prefix cascade
decode. All three share the split-K/flash-decoding two-phase structure; they
differ in how work is pooled across queries/sessions and whether DPAS is worth
using.

> For the general split-K reduction pattern, paged block-table hoisting, and
> SWA band-masking as *cross-cutting* techniques, see
> `cross-arch-hw-optimization-patterns` sections 1, 2a, and 5 — this skill covers
> their SDP-specific application and tile shapes.

---

## 1. Split-K / flash-decoding two-phase decode (q=1)

The dominant architecture for single-query paged decode:

- **Phase 1**: split the KV axis into fixed-size chunks (e.g. 256 tokens);
  launch `n_q_heads * chunk_num` work items, each running online-softmax over
  its one chunk, emitting a partial `(accumulator[head_dim], running_max,
  running_sum)`.
- **Phase 2**: launch `n_q_heads` work items, each merging its `chunk_num`
  partials via the standard online-softmax combine formula.

This bounds per-work-item KV traversal to one chunk regardless of total context
length, and is what lets decode throughput stay roughly flat as context grows
(besides the linear growth in chunk count/phase-1 launch size).

**The production best shape at q=1 is the chunk-FUSED multi-Q pattern, not a
scores-materializing split.** The production q=1 path
(`sdp_decode_multiq_v2_lgrf.cpp`, QLEN=1 dispatch with Q_HEAD_PER_T=2) fuses
QK^T + online softmax + PV inside each chunk so the softmax weights never
leave registers — the ONLY global intermediate is the chunk-level partial
`(part_out, part_max, part_lse)` (~1 MB at 64K context), versus a
scores-materializing split whose intermediate is `n_q_heads × context`
(e.g. 4.2 MB fp32) written and re-read. Measured A/B on the same golden-ULT
pilot (bf16, GQA 16:2, HD=256, 64K paged context, `experiments/
sdp_fused_vs_split/`): chunk-fused q=1 = **97.4% roofline** vs the
scores-split candidate's **92.9%** — the fused shape is both faster and
correctness-clean. The Q_AXIS flattening, qhpt tiling and skip-self SLM
reduce of §2 apply unchanged at QLEN=1; the dispatch's q=1→qhpt=2 mapping is
the production default. Pick the chunk-fused shape first; only fall back to a
scores-materializing split when a chunk-fused design cannot express what the
kernel needs (e.g. an inter-phase data dependency that a single pass cannot
stage).

**Paged block-table access**: never re-derive `block_table[ki/page_size]` per
token — keep a rolling 2-register window `(cur_blk_id, next_blk_id)`, advanced
only when the token index crosses a page boundary. A naive per-token
dereference measurably stalls the pipeline (a documented production case: 18-
26% slower than the equivalent flat/non-paged kernel purely from this one
lookup pattern); an array-based cache sized for the whole chunk can itself
GRF-spill at large chunk sizes and still not fully recover the loss — the
minimal rolling window is the right level of caching, not "cache more."

**Sliding-window attention (SWA)**: retrofit via a `window_len`
template/runtime parameter that DCEs to a no-op when `window_len<=0`, added on
top of the existing full-causal kernel rather than as a separate kernel body.
Two correctness/perf traps to check for:
- **Skip dead work, don't just mask it**: for tokens below the window's lower
  bound, skip the K/V load entirely and set `score = -inf` directly, rather
  than loading, computing a score, and masking it after the fact.
- **Launch only in-window chunks**: a grid that launches
  `chunk_num = ceil(full_attend_len / chunk_size)` work-groups even when SWA
  only attends the last `window_len` tokens wastes launch + phase-2-reduction
  overhead on chunks that are entirely below the window and will just
  early-out — a real production regression (2.8x slower at 24K vs 8K context
  on a kernel whose cost should be window-length-independent, not
  context-length-dependent) came from exactly this. Compute the actual
  in-window chunk range and launch only that.

---

## 2. Multi-query batched decode (q=2..4, speculative-decode verify)

The same split-K structure, but the per-thread/per-work-item unit handles
`QLEN` (2-4) query rows instead of 1, flattening `Q_AXIS = QLEN *
(head_q/head_kv)` and tiling it across per-thread axis slots and parallel
workgroups. **This is not a q>1-only pattern — at QLEN=1 (Q_AXIS =
head_q/head_kv) with qhpt=2 it is the production q=1 decode shape, see §1.**

**Correctness constraint — route ALL QLENs through the same kernel/dispatch
path.** A real production bug: routing speculative-decode *verify* (QLEN=M>1)
through a structurally different kernel than plain autoregressive decode
(QLEN=1) produced a tiny per-call numerical delta that compounded over many
layers into flipped greedy-argmax decisions, silently breaking
speculative-decode losslessness — invisible in a per-kernel unit test, only
caught by an end-to-end multi-layer accept-rate regression test. If a kernel
is QLEN-symbolic (its online-softmax math doesn't actually depend on QLEN
being 1), route every QLEN value through the *same* kernel/dispatch path
rather than special-casing QLEN=1 into a separate, only-approximately-
equivalent implementation.

**q>1 (spec-decide verify) is where DPAS becomes the necessary second lever
— compute grows linearly with seq_q and the XVE scalar path flips from
memory-bound to compute-bound.** The QK^T/PV flops scale as `seq_q × head_q
× ctx × HD` (plus the per-token softmax/reduce), while the memory bound
stays flat at the K/V roofline. At q=1 the compute share is negligible
(roofline compute_ms ~0.02 ms vs 1.28 ms memory on the 64K bf16 pilot), but
each extra verify token roughly doubles the XVE work on the same 134 MB
stream: a q=4 verify runs ~4x the QK^T/PV arithmetic, and once the scalar
path's ALU + bf16→fp32 convert + tree-reduce time approaches the memory
time, the kernel is compute-bound at a small fraction of peak bandwidth —
the exact regime where a DPAS rewrite is the structurally largest lever
(`sdp-xmx-dpas-patterns` §1: XMX peak ~4x XVE on these parts; and this
skill's §3 lesson: a memory-traffic fix stops paying once the kernel is no
longer bandwidth-bound). The matmul is real at q>1: m_eff = seq_q × G (a
q=4, GQA 16:2 verify has m_eff = 32), QK^T is a `[seq_q×head_q × HD] × [HD
× tokens]` product and PV a `[seq_q×head_q × tokens] × [tokens × HD]`
product — both `dpas<8,8,float,float,bf16,bf16>`-tileable with the
page-boundary-safe tiling and 2D-VNNI discipline of §3/`sdp-xmx-dpas-patterns`.
**Read the verify node's `hw_profile` before choosing the direction**: if
`xve.active_pct` is high while DRAM bandwidth is well under the roofline
ceiling, the kernel has already left the memory wall — go DPAS; if DRAM is
still pinned near peak, the scalar path is fine and DPAS only adds staging
overhead. A q=1 (m_eff=G) decode that is bandwidth-bound should stay on the
chunk-fused scalar shape of §1; the DPAS direction pays when seq_q × G is
large enough that compute, not memory, is the wall.

---

## 3. Multi-session shared-prefix cascade decode (DPAS)

For concurrent sessions that share an identical radix-deduplicated KV prefix
(speculative decode across multiple sessions, or any prefix-caching scenario):
read the shared prefix **once** and reuse it across every session's pooled
query rows via a genuine DPAS matmul, rather than re-reading the shared prefix
once per session.

**Why DPAS specifically matters here — measure before committing to
dedup-alone.** A pure read-once dedup (no DPAS) was tried first: it cut KV
read traffic substantially (~3x) but delivered almost no wall-clock win,
because the original kernel wasn't bandwidth-bound in the first place — it was
ALU/latency-bound at a small fraction of available bandwidth. Only once the
QK/PV computation itself moved onto the DPAS matrix engine did the read-once
dedup convert into a real wall-clock win (measured: 3-6x depending on
verify-vs-draft token count). **Lesson: a memory-traffic reduction only pays
off if the kernel was actually bandwidth-bound before the change — profile
which resource (ALU vs BW vs launch-latency) is the actual bottleneck before
choosing dedup, DPAS, or both.**

**Tile shape**: `dpas<8,8,float,float,bf16,bf16>` — one thread owns one 8-row
DPAS M-tile over one 16-token-wide KV tile per iteration. Page size must be
chosen so a DPAS tile never straddles a page boundary (e.g. page_size=64 with
a 16-token tile gives exactly 4 tiles/page).

**2D-VNNI load correctness — apply the general warning from
`cross-arch-hw-optimization-patterns` section 2b concretely here.** This exact
kernel family had a real production bug where a 2D-VNNI load's operand
transpose silently swapped the token/head-dim axes. The corrupted numerics
averaged out over a long shared prefix (masking the bug there) but did NOT
average out on short per-session tails — which is why the per-session tail
path had independently been kept on a safer gather-based load, and why the
symptom that exposed the bug was a *behavioral divergence* between two code
paths that should have agreed (verify quietly "rubber-stamping" a corrupted
draft while plain non-cascade decode, which never touches this code path,
stayed correct) rather than an obvious crash or gross numeric error. When
adding a 2D-VNNI load to a new reduction, bisect it against a gather-based
reference on both a long-reduction and a short-reduction input before trusting
it in production.

**Launch-count matters independently of device time.** An early cascade
version measured a large *device-time* win but saw flat *end-to-end* wall
time, because the round was dominated by launch count/latency (many small
per-session launches, GPU mostly idle waiting on host dispatch) rather than
device compute — the device-time win hadn't yet been converted to a
wall-clock win until per-session launches were batched into fewer, larger
ones. Always check whether launch-count/dispatch-latency is the actual
end-to-end bottleneck before concluding a device-time improvement will show up
in wall-clock/TPS.

---

## 4. When DPAS is and isn't worth it for a fused/dequant-adjacent decode kernel

A fused rotate-once-and-dot-in-compressed-space decode kernel (see
`intel-esimd-fuse`'s KV-cache compression section) was measured against
extending the same fusion trick to **prefill** and explicitly rejected: 9-50x
slower than the existing DPAS-accelerated unfused prefill path, because the
fused kernel has no matrix-engine matmul to amortize against a large `seq_q`.
**General rule**: a scalar/SIMD-reduce fused kernel wins specifically at
`seq_q=1` decode **with GQA group=1 (MHA), where the QK^T/PV are true
vector-vector ops with no matrix to form**; once `seq_q` is large enough
that a DPAS-based approach becomes available, the DPAS approach wins by
orders of magnitude and a fused-scalar rewrite for that regime is a net
loss, not a smaller win. Don't generalize a decode-time optimization to
prefill without independently measuring it there.

**GQA keeps a matmul at seq_q=1 — the no-DPAS rule does NOT extend to it.**
With GQA ratio `G = head_q / head_kv > 1`, each KV head is shared by G query
heads, so the per-token QK^T is a `[G × HD] × [HD × 1]` matrix-vector and PV
is a `[G × 1] × [1 × HD]` outer-product-accumulate — both real
matrix-engine shapes. In `sdp-xmx-dpas-patterns`' gate terms
(m_eff = seq_q × G), a GQA-16:2 decode has m_eff = 8, comfortably past the
M>=4 gate, and G=8 aligns with the `dpas<8,8,...>` M-tile exactly. The
"reject DPAS at q=1" judgment in earlier runs of this family was made
against the MHA (G=1) reading of the rule and does not transfer: for GQA
decode, DPAS is a legitimate lever for the QK^T tile (and, where the
weighted-PV accumulation is tiled, for the PV side too) — measure the
scalar/SIMD baseline's XVE-ALU share first (see `hw-profile-and-asm-analysis`
and `sdp-xmx-dpas-patterns` §1: XVE/ALU-bound at small seq_q with m_eff past
the gate is exactly the case where XMX is the largest structural lever).

---

## Cross-references

- `sdp-xmx-dpas-patterns` — the SDP-common DPAS/XMX playbook generalized from
  this skill's §3/§4 and the other SDP families: the regime decision, tile
  shapes, 2D-VNNI discipline, launch batching. Read it first when a new
  candidate (any SDP family) is considering the XMX direction.
- `sdp-kernels`, `sdp-bf16`, `sdp-hd256` — base SDP tiling, DPAS
  operand construction, GQA head layout (this skill assumes that foundation).
- `cross-arch-hw-optimization-patterns` — the general dispatch/memory/SLM/
  reduction-splitting/occupancy patterns this skill's kernels are built from.
- `intel-esimd-fuse` — fusing KV-cache (de)compression directly into a decode
  kernel's reduction (TurboQuant/OSCAR worked examples).
- `hw-profile-and-asm-analysis` — reading verify_agent's hw_profile to tell
  whether a candidate node is actually ALU-bound, BW-bound, or
  launch-latency-bound before picking which of the patterns above applies.

---

## Field-Proven Notes (Paged GQA Prefill on B70)

Verified paged GQA prefill bring-up notes (`page_size=64`, `hd=128`, GQA `32:8`, base-address-only page lookup, `max_abs` + filtered `max_rel` correctness gating, causal SDP `4x` FLOP formula, and transposed-query thread tiling) live in [`references/field-proven-prefill-notes.md`](references/field-proven-prefill-notes.md). The same file has a GQA group-8 observation: templating the group-16 shared-K/V prefill kernel on the group size (f32 accumulation needed for accuracy; the causal skip bound uses the minimum query limit).
