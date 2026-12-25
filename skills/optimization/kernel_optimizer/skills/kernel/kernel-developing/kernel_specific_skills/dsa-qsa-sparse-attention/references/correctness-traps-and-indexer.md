# Correctness Traps, Escalation Ladder, and Lightning Indexer (DSA/QSA)

Extracted from `SKILL.md` for `dsa-qsa-sparse-attention`.

## 8. Hard-won correctness traps

Lessons from a sparse-gather SDP pilot whose first candidate burned dozens
of internal attempts before a tiny-rig takeover isolated them in hours. Do
not rediscover these. The platform-general lessons from the same effort live
in the basic skills (tiny-rig discipline + constants-match + loop-bound
audit + numerics matching -> `intel-gpu-kernel-opt`; SLM byte offsets +
capture hygiene -> `esimd-lsc-slm`; VNNI operand supply ->
`dpas-operand-patterns`) and are not repeated here. What follows is the
QSA/attention-specific residue.

### 8.1 `[t][g][d]` interleave forbids multi-token contiguous loads

KV buffers are token-major with all KV groups inside each token row
(`[t][g][d]`, HKV groups interleaved). Any block load spanning more than one
(token,group) row mixes group identities and walks half-token steps. Stage
per-token (K: `k_ + ((tk*HKV)+gi)*HD`) or per-token-pair (V VNNI halves =
adjacent tokens, same d column). Never assume same-group tokens are
contiguous.

### 8.2 SLM offsets are BYTE-granular

See `kernel_basic_skills/esimd-lsc-slm` (row-stride trap + capture hygiene).
QSA-specific amplification: the KT arena packs four 32 B token rows per
(c,slot) segment and the AV probability rows are 32 B per head -- every
stride in this kernel is a multiple of 16 halves, so the bug class bites
silently at exactly one half-row; the staged-K dump vs analytic expectation
is what isolated it.

### 8.3 Selection-table SLM storage must be O(1)-per-block

One int per selected block, never a padded slab per block (512B/block x
NBSEL=512 blows the SLM budget invisibly - outputs just degrade). Size both
the selection copy zone (NBSEL*4 B) and the run-schedule zone (~NBSEL*8 B)
from NBSEL. Additionally audit the scan loops: a hardcoded small bound
(`i<4`) silently processes only the FIRST blocks of every query while
everything downstream looks locally consistent - signature is "correct but
fast/low-error-mode" behaviour plus scattered moderate mismatches vs the
reference at full scale.

### 8.4 Shared geometry constants + numerics matching

Generalized into `kernel_basic_skills/intel-gpu-kernel-opt` (constants-match
assertions, loop-bound audit, baseline-structure-over-textbook-accuracy,
probe-first + force-rebuild discipline). QSA-specific trigger worth keeping:
the harness and kernel BOTH derive `plen` from SKVN/SQ, so a stale kernel
constant truncates the causal tail of every query while the run table looks
self-consistent -- the RUNS-table capture (schedule words dumped to the
capture area and mirrored host-side) is the decisive instrument.

### 8.5 Streaming-softmax window lifecycle

- Pass the TRUE staged-token count into the per-window consumer, never a
  literal max-window constant; pad columns must be masked (F32MIN) BEFORE
  the running-max reduction so stale/pad scores cannot inflate `mnew`.
- Pad-mask ordering: mask -> red/max -> alpha -> exp; masking after the
  running max lets phantom mass enter `lsum`/accumulators (+constant-offset
  failure fingerprints).
- Log/dump per-window live state (mprev/lsum snapshot ring into the capture
  buffer) when debugging; ensure debug capture regions cannot overlap each
  other, and remember WG linear id is `qi*HKV+gi` when reading captures back.

### 8.6 Reference implementations (two verified patterns, kept as an evolution pair)

`assets/` holds TWO verified kernels. Read the legacy one for the plainest
Form-A shape, the winner for the multi-thread structure built on top of it:

- `qsa_sparse_sdp_single_thread_form_a_legacy.cpp` — **single-thread Form
  A**: one workgroup per (query, kv-group), sorted-run scheduler, compact
  selection table, per-token/pair staging into byte-exact SLM arenas,
  16-token window consumer with online softmax and the bf16 P bounce,
  NON-CAUSAL block consumption. ~2.5x over the eager baseline;
  occupancy-capped (see section 9, lesson 1). NOTE: its section-C still
  carries a plen cut -- correct ONLY for a causal contract; drop it when
  the baseline consumes all 4 tokens of every block (see 8.5 semantics).
- `qsa_sparse_sdp_tcoop_2dvnni_winner.cpp` — **T-thread cooperative +
  direct 2D-VNNI V supply**: T cooperating threads per (query, kv-group)
  split the coalesced run schedule, each with a disjoint window arena and
  its own online-softmax state, flash-merged through SLM reduction slots;
  the AV V operand loads straight from global through the hardware-VNNI 2D
  transform (no V arena). ~12x over the eager baseline, ~97% of the
  L3-aware floor. Template-parameterized (`T_`, `WTOK_`, `V2D_`, `STRIDED_`,
  `VPAIR_`) with the config ladder env-selectable, and the staged-V path
  kept behind a flag as the bisect reference.

Both are pilot-shape-specialized in one compile-time constants block; the
run-merge scheduler, the (T x window) SLM-budget ladder and the consume
loop are shape-agnostic — adapt, do not rewrite. The pipeline-integrated
copy of the winner differs only by two wiring deltas: the run-local
ult_config.h include dropped, and the entry re-exported `extern "C"` for
the DLL boundary.

## 9. The measured escalation ladder — occupancy, operand supply, the real floor

The two assets are the endpoints of a profile-driven ladder. Each step made
exactly ONE design delta on the measured bottleneck; carry that discipline.

1. **Residency arithmetic caps single-thread designs.** One workgroup per
   (query, group) with a ~32 KB SLM arena rounds the per-core SLM budget so
   only 2 one-thread workgroups stay resident per XE-core (~6% occupancy) —
   the GPU idles no matter how byte-efficient the walk is. The design
   variable is the (T x window_tokens) product under the per-core SLM
   budget: halve the window, double the threads.
2. **Ship tunable templates; let verify run the grid.** The cooperative
   step was a sweep node (compile-time T/window/partition defines); the
   winning config (T=4, window=4, strided partition) is not one hand-picking
   would choose — smaller windows look dpas-wasteful but multiply residency.
   Grid beats intuition.
3. **Fix residency first, then operand supply.** After the occupancy fix the
   profile flipped to latency/issue-bound with the SLM path saturated: V was
   half the staged bytes and paid SLM write + SLM read on every AV tile.
   Loading it straight from global through the hardware-VNNI 2D transform
   removed the arena (per-window messages 52 -> 16, arena halved, more
   threads fit) — dpas-operand-patterns route 1 beating route 3.
4. **Read the hardware static_asserts BEFORE designing descriptor shapes.**
   Transformed 2D loads cap block width at 16 elements (32 B for u16) and
   stack blocks vertically (more K rows, never wider N) — the "full-width
   512 B descriptor" a memory-traffic argument suggests is ILLEGAL; the
   legal shape is one d-chunk per descriptor, issued per granule.
5. **Report both floors.** Small windows + high residency keep the selected
   set L3-resident, absorbing the few-percent cross-query overlap: measured
   latency lands at ~97% of the L3-aware floor (LRU-sim traffic) while
   sitting "above" the per-query DRAM floor. Keep the conservative
   per-query floor as the official metric and report the L3-aware floor
   beside it — never silently re-base.

## 10. Producer side: the lightning indexer that emits the selection

`references/qsa-vs-infllmv2-case-study.md` dissects one shipped DSA-family
indexer line by line; the family-typical shape below generalizes, but the
per-model constants (budget, pool window, head counts) must be read from
the model's own indexer config/code. This section is design-level and
UNMEASURED on Intel — a first implementation must sweep and record per the
escalation ladder (section 9).

**Anatomy**: one fused QK projection per layer -> `H_i` MQA query heads plus
ONE shared KV head at `d_i` ~128 — an order of magnitude smaller than the
SDP heads it serves. K side is pooled: consecutive tokens grouped by the
compress ratio -> mean (fp32) -> RMSNorm -> RoPE at the block-start position
-> a dedicated compressed pool addressed arithmetically
(`slot = full_slot / ratio`) on the paged allocator (page size must be a
ratio multiple). The ragged tail (< ratio tokens) is always-kept —
`infllmv2-sparse-attention`'s `force_last_block` is the same structural-keep
idea. Score = `sum_h ReLU(q_h . k_pooled) / sqrt(d_i)`, fp32, no softmax —
the scoring-semantics catalog's stateless ReLU-sum row.

**Kernel-shape consequences**:

- **Pool-before-proj is exact**: the chain proj -> mean -> norm -> RoPE has
  no nonlinearity before the mean, so `mean(hidden) -> proj -> norm -> RoPE`
  is identical; fold the K projection INTO the pool kernel and proj FLOPs
  drop by the ratio (4x at ratio 4). Never materialize the pooled hidden.
- **Lifecycle asymmetry**: proj+pool are incremental (new tokens only per
  chunk/step; the tail block finalizes when full); scoring is full-context
  every step and grows linearly with ctx, while this skill's SDP bytes are
  flat in ctx (fixed budget) — the indexer's share of attention time peaks
  at end-of-prefill (single-digit percent), not early.
- **Regime split**: prefill scoring is a compute-shaped MQA GEMM
  (`[rows, H_i, d_i] x [blocks, d_i]^T`) over an L3-resident pooled-K stream
  (blocks x d_i x 2B — a few MB at 128k ctx); decode (M = batch x H_i, small)
  is the GEMV/lane-batching regime (`esimd-quantized-gemv`); spec decode with
  a shared indexer reuses the target's selection and compressed K — it scores
  nothing.
- **ReLU order is not reorderable**: per-head dot -> ReLU -> head-sum.
  Summing the q heads first changes the function.
- **Score+topk fusion**: no semantic barrier (the stateless score is final —
  the one thing softmax scorers cannot do). The shipped reference still
  materializes an fp32 score workspace (row-chunked against OOM) and runs a
  separate fixed-width topk; on Intel's DRAM budget that round-trip is the
  prefill indexer's main avoidable cost. Fused form: q-major partition +
  per-WG running top-k state (`q_tile x blocks_selected` entries).
  Anti-patterns: k-major partition (state = all rows), and per-element
  insertion with a per-row min rescan (expected inserts ~ k*ln(N/k) — merge
  tiles in batches instead). State-light alternative: score a random sample
  of `blocks_selected` blocks and use its min as a valid lower-bound
  threshold for one fused select pass. UNMEASURED — sweep q_tile and the
  epilogue structure before committing.
- **Decode economics**: the pooled-K stream read every decode step is
  comparable to (fp8) or ~2x (bf16) the SDP's own selected-KV bytes — at
  decode the indexer is not the small kernel.
