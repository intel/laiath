# Toolchain and integration traps (megakernel on Xe2, DPC++/IGC, Level Zero)

Symptom → cause → fix. Toolchain: oneAPI DPC++ 2025.x–2026.1, IGC 2.2x–2.38, Level Zero driver
25.44–25.48 (B70 boxes), 2026-10/11.

## Compiler, code layout, runtime (canonical homes)

The toolchain traps are kept in the toolchain skills; one line each here:

- IGC miscompiles (`reduce_over_group` + permuted SLM stores; `joint_matrix_copy` / an if/else
  pointer chain → DEVICE_LOST), slow `cos/sin/pow` with large arguments, int64 emulation, atomic
  load = RMW, `group_barrier` = global fence, by-value kernel arguments vs spills, code-layout
  sensitivity, sub-group clock: `kernel_toolchain_skills/sycl-esimd-build/references/errors-and-fixes.md`
  ("Plain-SYCL traps in large persistent kernels").
- rw.u send-address bug: `../../sycl-tla-sdp-prefill/SKILL.md`.
- Level Zero copy-through-lock (~1 ms GPU idle per step behind a long kernel; `ExperimentalCopyThroughLock=0`):
  `kernel_toolchain_skills/vllm-xpu-bmg-setup/references/troubleshooting.md` §8.
- Megakernel-specific consequences: one translation unit per layer kind × dtype (both layer kernels
  in one device image ran slower); pass spare info in existing argument fields; the one prefetch that
  won (KPF) is issued right after a signal for data the same SG uses next — most other prefetch
  experiments were neutral or negative (bases in case-qwen36-tp2-b70.md).
- Per-thread send tokens (SWSB, 32) cap in-flight loads; gathers max 16 B per lane (vec8 splits);
  `sg.load<4>` of uint64 = 512 B/send d64x64t but was slower in the GDN layer (observation).
- BMG-G21 (20 Xe cores) is "BMG" too: check the core count before launching a 32-WG resident grid.

## Framework integration (vLLM / SGLang, TP2)

- **Shared weights relaid in place under cached pointers** (sgl-kernel-xpu #643 → issue #669):
  the library's Xe2 `fused_experts` converted the MoE experts to Layout-B at its first call with
  `set_()` on the same storage; the monokernel had checked `is_contiguous()` earlier and read the
  transposed bytes from then on — fluent garbage, no error. Call the library's prepare hook
  before building descriptors, check all strides and alignment:
  [framework-weight-layouts.md](framework-weight-layouts.md).
- Device epoch per layer → the step can be captured in an XPU graph; nothing per step on the host.
- Caches are bound twice in vLLM (profiling, then real): re-registration must keep the mailbox tag
  counters, or an old word with the same tag is read early.
- `support_torch_compile` binds `self.forward` at init: replacing an instance's forward later does
  nothing — swap submodules, and log the first time each (mode, rows) takes the mono path.
- Qwen3.6 is multimodal: the MTP proposer passes `inputs_embeds`, so the embedding stays outside
  the kernel.
- vLLM's layer 0 residual is None (feed zeros). A capture-script closure late-binding bug once made
  layer 0 read layer 1's KV and looked like a kernel mismatch — suspect the test code first.
- Kernel-side verify / MTP / candidate design: [batched-and-spec-decode.md](batched-and-spec-decode.md).
- Spec-decode verify: logits row j verifies draft j+1 in vLLM V2 (off-by-one gave acceptance 1.04);
  check with greedy, token by token.
- After every perf change at long context, check the spec-decode **acceptance length** — a
  page-vs-token unit bug made 32K faster and wrong (acceptance −3..−25%).
- 32K prefill chunks + fixed KV size can exhaust 32 GB VRAM → the KMD swaps to system memory and
  every kernel is ~1000× slower; cap the prefill chunk.
- Measure E2E TPOT with real text prompts and a short warm-up; random-token prompts give
  unstable acceptance and OOD routing.

## Second kernel family (Qwen3.8 TP4): integration rules it added (observations)

From [case-qwen38-tp4-int4-awq.md](case-qwen38-tp4-int4-awq.md); each was written down there after
a failure or a review. These complement the list above, they do not replace it.

- **No fallback after submit.** Capacity (resident WGs, spill, SLM) and every static check run
  *before* the launch; once a resident kernel has started, it may already have advanced
  epochs, written caches or published to peers. Errors after that must propagate. Re-running the
  separate-kernel path to "repair" the output writes the same cache twice.
- **Cache aliasing in a unified pool**: vLLM's block pool can overlay cache groups in one
  allocation. Check the current leases inside the kernel, before the first cache store, and
  fail with a health code (they use 501 / 502), not with silent corruption.
- **Variants from one canonical source.** Three native variants (primary, batch, draft-rows)
  first lived as copied source snapshots (324 files in the PR). They became one source tree with
  a variant macro, a separate namespace and Region type each, and a build step that writes
  metadata JSON with the real SO SHA; the PR shrank to 94 files. At load time the host checks
  ABI, namespace and SHA. One owner (layer + region) uses one namespace for all its row buckets;
  never switch native type per step.
- **Nothing changes under a live graph**: no library swap, no re-binding of weights or caches,
  no runtime switch flip while any captured graph that references them can still replay. Fix
  switches at startup.
- **Mailbox regions cost memory** (~11 MiB per layer at TP4): allocate them before the engine
  plans its KV cache, or the plan overcommits the device.
- **Same-period baseline for accuracy**: the Torch/oneDNN prefill HC GEMM was nondeterministic for
  fixed inputs, so a token difference against an old golden says nothing about the kernel.
  Compare against the separate-kernel path run in the same session, same prompts and switches.
- **Measurement protocol they used**: 1 warm-up + 3 measured runs, the same prompt token IDs, GPU
  group recorded. Two results from different GPU groups were explicitly not compared (MTP V1 on
  GPUs 4–7 vs V2 on 0–3). Add layout sampling (`measurement-and-roofline.md`) when the
  difference is within a few percent.
- **ISA gates before release**: check each wait site in the final JIT ISA, not in a probe
  (`kernel_basic_skills/hw-profile-and-asm-analysis/references/isa-gates-for-sync-kernels.md`).

## Single-card decode megakernel (2026-12-23, one 28-core device, 40 layers, one WG per core)

- **Redundant per-WG prologues are the first thing to look at.** A prologue that every WG
  computes for the whole row (conv1d + SiLU over 8192 channels before the recurrent core) cost
  ~30 us per layer: with one WG per core it is serial work that does not shrink with the grid.
  Distribute it (each WG its channel slice -> global scratch, one grid barrier, every WG copies
  the result into SLM): -0.9 ms of a 15 ms step, bitwise-identical output.
- **Loads under `if (k < H)` in prologues serialize.** With 512 threads and a per-thread trip count
  sized for 256, half the iterations were predicated loads, each waited on at once. Load from a
  clamped index unconditionally and predicate only the use: -0.45 ms, and fewer spills.
- **Do not ablate activation prologues for timing.** Skipping a norm / mix prologue left stale
  activations; MoE routing and the sparse-attention top-k then picked different (fewer distinct)
  experts and tokens, so unrelated stages "got faster" by up to 5 ms. Ablate only work whose output
  does not feed data-dependent traffic, or keep the data and drop the arithmetic.
- **Kernel context in private memory.** A dynamic index into a small pointer array of a by-value
  parameter struct puts the whole per-thread context in scratch (`private_size` in the `.zeinfo`,
  build log still says no spill). The select-based fix is correct C++, but the larger register
  footprint made the compiler recompile the kernel and that binary was wrong on that toolchain;
  re-check correctness of every build whose log shows a recompilation.
- **Top-k for sparse attention inside the step: no O(n^2) rank.** A per-element rank over 1024
  block scores cost ~93 us per attention layer. An exact threshold select (build the k-th largest
  key bit by bit with 32 work-group count reductions, then compact keys above it plus the
  lowest-index ties) keeps the same set and tie rule: -0.65 ms per step. A radix histogram is
  slower here because the scores share their top byte and the first pass serializes on one SLM
  atomic counter.

### Same case, 2026-12-25: 12.8 -> 7.5 ms

- **Check what the release fence compiles to before adding an acquire.** The arrive side ran a
  device-scope release fence on every thread; in the ISA it is `fence.ugm.evict.gpu`, which already
  evicts the core's L1 at every hand-off. The wait side also ran a device acquire on every thread
  (an L1 invalidate that additionally waits for that thread's in-flight loads, including the next
  stage's weight preloads issued between arrive and wait). Dropping the acquire: -1.28 ms of
  12.8 ms, bitwise-identical output. Safe because no stage rewrites a buffer that a stage still in
  flight reads (no cross-stage write-after-read), so any line that enters L1 after the evict is
  current. One acquire by item 0 only (the invalidate is per core) recovered 0.9 ms of the 1.28.
  Forcing all global loads L1-uncached instead (IGC `LscLoadCacheControlOverride=2` at build time)
  is slower: scratch reads lose L1.
- **Time the prologues separately.** Stamping the clock after each stage's prologue (one extra
  stamp slot per stage, averaged over all layers of a type) showed the prologues were ~110 us of a
  ~250 us layer, while the GEMVs looked "slow". The cause was the load shape: 512 threads each
  issuing 36-72 scalar 2-4 B gathers (with a per-thread trip count sized for 256 threads, half of
  them clamped duplicates) on lines just written to L2 by other WGs, by all WGs at once. Giving
  each thread 4 consecutive elements (8 B / 16 B vector loads, 9 loads per thread) took one norm
  prologue from 7.5 to 1.5 us and the step from 11.5 to 10.0 ms. Order of the per-thread partial
  sums changes; the result got closer to the fp64 reference.
- **A layer-update error metric has a bf16 floor.** `rel_l2(x_out - x_ref) / rel_l2(x_ref - x_in)`
  blows up for a layer whose update is small relative to the residual, because x is rounded to
  bf16: perturbing the reference update by its own measured relative error (3.4e-4, random) gave
  4.2e-3 on a layer whose update was 1.4% of |x| (2.0-2.6e-3 on layers with 9.5%). Report the
  floor next to the metric, and split a failing layer with a mid-layer dump (here the MoE half was
  bitwise equal to the reference when fed the GPU's mid-layer state).
- **Private memory costs more once hand-offs evict L1.** Removing the last dynamic index into an
  array member of the kernel context (two call sites still wrote `p.x[cnt & 1]` instead of the select
  helper) dropped `private_size` from 6144 to 512 B and the scratch sends from 428 to 3: 9.7 -> 7.5 ms
  (-23%), every stage faster. Each hand-off evicts L1, so every stage re-read its context pointers
  from scratch through L2 before its dependent loads could issue. The build still went through the
  compiler's recompilation (see the earlier item), so it was checked on all 40 layers plus the final
  logits: identical numbers, argmax match. Grep `private_size` in the `.zeinfo` after every change
  that touches the context struct.
- **Cheaper exact e4m3 -> bf16 decode (packed 16-bit asr).** The engine decoded each byte as
  `((x or x << 8) & 0xFF00FF00) asr16 4 & 0x87FF87FF` (bf16 bits of e4m3 x 2^-120, scale folded
  elsewhere). The pre-mask is not needed: `asr16(x or x << 8, 4) & 0x87F087F0` gives the same bits
  (the other byte's high nibble lands in bits 3..0 and the mask drops it). 7 -> 5 ALU ops per dword
  of 4 weights: -0.28 ms of 10.0, bitwise-identical output. In the step the big fp8 GEMV is already
  as fast as in a standalone bench, so decode ALU, not the hand-off, limits it.
- Negatives: an L2 prefetch of the next units issued with the weight preloads (null-destination
  prefetches take a scoreboard token and the prologue's loads then wait on them): +0.1 / +0.24 ms
  for 4 / 8 units; rank-count top-8 instead of 8 serial sub-group arg-max rounds: 5.2 -> 4.3 us but
  +0.04 ms per step (after the private-memory fix it was -0.08 ms: re-test negatives after a big change); SLM-only in-stage barriers: -0.07 ms only; a 4-deep weight ring or an
  all-loads-at-once path for small jobs: +0.4 / +0.75 ms (one stage got faster, another slower:
  register allocation of the single big kernel couples the stages).

### Same case, 2026-12-25 (later): 7.5 -> 6.05 ms

- **Run the GEMV with L3-resident weights before tuning its loads.** Pointing every matrix of the
  stream at the same 25 MB weights (fits the last-level cache) gave the same time as 40 distinct
  matrices, and ring depth 2 / 4 / 8 changed nothing: the engine was issue-bound, not DRAM-bound.
  The ISA count per 512 B unit was ~142 instructions: decode 56, 16 movs zeroing the DPAS
  accumulators, ~17 for the diagonal extraction, plus the butterfly and address math.
- **"Lane = row" GEMV with 2D transposed block loads.** One sub-group message = a 2D transposed
  32-bit block load of 16 rows x 32 B (lane n = row n, dword i = bytes 4i..4i+3 of that row's
  slice): this is the B layout of a DPAS directly (no SLM transpose, no shuffles). A = the
  activation row (RC = 1, lanes 0..7), packed once per job for the sub-group's fixed k-chunk. A tile
  = 16 rows x one 512 B chunk = 16 messages accumulated in ONE fp32 register: no per-message zero
  init, no extraction, no cross-lane reduce; output is the same per-chunk partial layout, so the
  consumers did not change. fp8 12352 x 2048: 33.5 -> 22.7 us (73.5% of DRAM peak; the same matrix
  L3-resident 11.6 us, so now DRAM-pattern bound: 32 B per row per message). bf16 260 x 8192 and
  8192 x 256: 10.1 -> 6.6 us. Step 7.45 -> 6.92 ms. But the bf16 lm_head (248320 x 2048) is slower
  with it (66% vs 80% for 512 B coalesced row messages with XVE math, which has no decode): choose
  the engine per job (-0.27 ms when the lm_head went back).
- **Balance tiles, not units.** With 16-row tiles, a job with few rows per segment (8 experts x
  1024 rows x 4 chunks = 2048 tiles on 896 sub-groups) runs 3 rounds for 2.3 tiles of work.
  Half-chunk tiles (256 B, 8 messages, twice the partials; the consumer prologues sum 8 instead of
  4) cut the expert and in-proj stages: -0.05 / -0.015 ms.
- **The hand-off preload depth is the ring depth.** Issuing 4 instead of 2 messages per sub-group
  between arrive and wait (the LR engine needs few registers, so no spill): -0.09 ms. 8 deep spilled:
  +4.4 ms.
- **Attention tiles: spread them, and put Q K^T on DPAS.** 130 tiles packed on the first 5 of 28
  work-groups: spreading them over all work-groups -0.02 ms only; the tile was issue-bound (16 FMAs
  per head per token plus a 16-way butterfly per head). With B = 16 gathered tokens (each lane loads
  its own token's 32 B dims slab, i.e. lane = token) and A = 8 query heads x 16 dims (bf16, exact
  model values), D row h lane n is score(head h, token n), already in the layout the softmax uses:
  -0.13 ms, attention output unchanged (3.3e-4).
- **Top-k select on one sub-group, overlapped.** The exact bit-by-bit threshold select over 1024
  keys ran on the whole work-group (32 group reductions, ~23 us). On one sub-group (lane = 64
  consecutive keys, no work-group barrier) while the other sub-groups prepared the q / k heads: the
  first version took 60 us because `count += key >= cand` compiled to compare + predicated select
  chains serialized on the few flag registers (~1.75 us per bit). Counting with the sign bit of
  `key - cand` (keys < 2^31) and 8 independent accumulators: ~12 us, -0.1 ms per step, same set and
  tie rule. Never ablate the writes that produce token ids (garbage ids -> device lost).
- **One launch per step.** 40 launches (one per layer) -> 1 launch: -0.1 ms.
- Negatives: L3 prefetch of the next stage's weights with null-destination prefetches after each
  sub-group's tiles: the next stage got 8 us faster but the release fence at the arrive waits for
  the prefetches, so the stage before got 12 us slower. Issuing the recurrent-state loads of the
  next stage before a release fence (the fence waits for them) and holding them across the wait
  (64 registers live across the poll loop): the whole kernel 0.2 ms slower, every stage a little
  (register allocation of the one big kernel). Merge-chunk sizes 13 / 22 / 33 tiles: 22 was 0.1 ms
  slower than both neighbours (code-generation noise of the single kernel): interleave every
  variant against its base, and treat < 0.03 ms as noise unless it repeats.


### Same case, 2026-12-25 (night): 6.05 -> 5.55 ms; the gap is per-stage fixed cost

- **Measure the gap before choosing the lever.** A pure-read probe with a grid sync per matrix
  (same sizes as the step's GEMVs) was within 5% for every message shape (16 rows x 32 B, 4 x 128 B,
  512 B rows), and a 2 MB expert matrix only reached 15-18% of DRAM peak: the cost is the fixed
  part of a stage (sync, first DRAM access, ring ramp, prologue chain), times ~400 stages per step.
  Hardware counters agree: XVE stall 74% (scoreboard 47, barrier 29). So: remove prologue steps
  and barriers, not bytes.
- **Carry values a later prologue recomputes.** The mixer prologue after the hyper-connection
  (HC) up stage recomputed a normalized x (global loads + a work-group sum of squares) that the HC
  down prologue of the same work-group had already left in SLM with the same inputs, the same
  summation order and the same weights. Moving the HC up activation to another SLM region so that
  the normalized x survives, the mixer is 4 multiply-adds per element: -0.11 ms of 5.81, bitwise
  equal. The same for the next HC stage's inject gates (computed in the up prologue) and the MoE
  combine weights (stored by the routing stage): -0.035 ms. Keep such carries in SLM with an
  explicit "valid in this kernel" argument; as members of the context struct they sent it to
  private memory (+1.4 ms).
- **Move per-head epilogues to the work-group that owns the head.** The gated RMSNorm of the GDN
  output ran in the next stage's prologue on every work-group (64 partial loads per lane). Run it at
  the end of the core stage on the work-group that computed those heads (z partials are complete
  since the earlier sync) and the next prologue is a 16 KB copy: -0.02 ms.
- **Small prologue details are worth ~1 us per stage.** Reading the [32][4] partials of a
  work-group sum as 32 float4 SLM loads issued together (same order) and writing the x_out slice
  from registers instead of SLM after an extra barrier: HC down 9.9 -> 8.3 us, -0.1 ms per step.
- **Stamp layout check.** A per-layer stage count that is off by one shifts every stamp column by
  one per layer in the one-launch run; the one-launch-per-layer run hides it. Recount the waits
  whenever a stage is merged or split.
- Negatives (each measured interleaved x3, bitwise-equal output):
  - row ownership of the input projection (each work-group computes exactly the rows its conv /
    core needs, removing a grid sync): the 16 owner work-groups do 34 row groups against ~28 on
    average, which eats the sync. Prefetching the next weights from the idle work-groups costs the
    owners bandwidth; preloading the recurrent state spills;
  - moving the 2 MB shared expert into the routing window: ~2 us wherever it sits (register ring:
    spill 1.7 -> 3.9 KB);
  - one release fence by item 0 after the work-group barrier instead of a fence per item: +0.25 ms
    (the per-item fences overlap; the single one serializes);
  - preloading the expert ring right after the top-8 ranks: the following SLM-only steps slowed from
    4 to 7.4 us and other stages +1 us (32 ring registers live through the routing);
  - a helper work-group that prefetches the next matrix: ~150 GB/s per work-group (scoreboard
    bound), far below what a stage needs.

### Single-card 40-layer decode, 5.55 -> 5.41 ms (53.7% of roofline; paused short of the 60% goal)

- **Kept:** exact early-stop threshold select; rotate a small co-scheduled job (shared expert gate_up)
  onto the work-groups the other job leaves idle (router stage 7.5 -> 5.8 us); RoPE trig computed once
  per lane pair and broadcast instead of serialized on 4 lanes (score stage 11.9 -> 10.0 us).
- **One-sub-group outputs to SLM: check bank conflicts.** A select where lane l owns 64 consecutive keys
  writes its output with a lane stride of 128-256 dwords, so every store is a 16-way SLM bank conflict:
  a lane-consecutive identity fill took 3.7 us vs 9.4 us for the same data. Rewrites that fix it must not
  change the compile path (next item).
- **IGC RetryManager is part of the baseline.** The big persistent kernel spills badly on IGC's first
  try (~1.2 KB, 12.3 ms with recompilation disabled) and gets its fast code from the retry states
  (spill 35 B). A variant whose first try passes the spill threshold keeps first-try code and runs ~10%
  slower everywhere, even with less spill. Before trusting an A/B, check both build logs contain
  `[RetryManager] Start recompilation`.
- **Per-core bandwidth cap vs locality.** Expert-local hand-offs (expert e's gate_up and down on the 3
  work-groups that own it, group counter instead of a grid barrier) and [K, N] out-projections on 16
  work-groups are both bitwise-correct and slower: fewer cores per matrix hit the ~64-100 GB/s per-core
  cap, which costs more than the hand-off saved.
- **Layouts:** try both [N, K] and [K, N] per projection and keep the faster. Here [N, K] lane-per-row
  won for every mega projection (fp8 and bf16), even though [K, N] won an isolated probe.
- **More bytes in flight per sub-group can be slower.** The bf16 lm_head ring depth 2 beats 1 / 4 / 8
  (+170..240 us). A separate lm_head kernel (own GRF mode, small SLM) is decoupled but not faster
  (~84% of read bandwidth).
- **Measured, no gain (all bitwise):**
  - L3 prefetch of the recurrent state;
  - GDN z sums and core outputs routed through SLM;
  - L3-uncached weight loads (KV and lm_head lose their L3 hits);
  - rotating the hand-off prologue's k blocks per work-group (not an L3 same-line hot spot);
  - dropping the mixed-activation reload (the layers gain, the lm_head code loses).

### Same case, 2026-12-26: M-row form (m = batch x verify tokens <= 8)

One persistent kernel serves m = B x T rows (row r = request r / T, verify token r % T). Each row has its own
scratch arena (a row pointer shift rebinds every per-row buffer, including the decode position pos + t) and
its own activation block in SLM; every GEMV runs one DPAS row group per row (RC = m), so weights are read
once per step. Measured at 4K context: 2x1 42.6%, 1x2 42.5%, 4x1 40.0%, 8x1 35.3% of the m-row roofline
(m = 1: 53.7%); every row's logits match the per-row reference.
- **Every lambda in the kernel must be `always_inline`.** With m > 1 the compiler outlined the bigger
  lambdas; the out-of-line bodies take their pointers as generic address space (~7000 generic loads /
  stores in the ISA, 0 at m = 1) and the step ran 2-5x slower (m = 2: 17.6 ms). Forcing every lambda
  inline: 8.7 ms, spill 341 -> 156 B. Check the vISA / ISA for generic accesses after any change that
  grows a lambda.
- **MoE over the union of the rows' experts.** Per-row top-8, then the union (exclusive scan of 256 flags,
  ascending expert id) and a per-row slot map; gate_up runs once per union expert for all rows. Build the
  down activations only for the rows that picked the expert (others zero; their outputs are never
  combined): the down prologue had been reading every row's K-split gate_up partials, 8x1 -0.8 ms.
- **Verify rows (T > 1) in sparse attention.** Positions advance with the row; the index-key ring of
  positions earlier in the same step comes from those rows' projections (the ring in memory is written in
  the attention tail, after the grid barrier, because other work-groups read it in the score stage);
  compressed keys whose block closes inside the step come from SLM; K / V of all rows are written before
  the barrier, so later rows attend to earlier rows' tokens. Check: feed the GPU's own mixed activation
  into the reference attention (teacher forcing): 6e-9, which separates the attention logic from 1-ulp
  differences upstream.
- **Where each extra row goes (per layer, us):** expert gate_up ~2.2 us per expert (~62% of read
  bandwidth; m = 1 59%), down ~55%; hyper-connection prologues +4-5 us per row (every work-group re-reads
  all rows' K-split combine inputs: ~1.4 MB per work-group at m = 8); recurrent-state core ~9 us per
  request (roofline 2.8: state load ~4 us, then four barrier-separated phases).
- **Negatives:** two to four requests' recurrent states interleaved in registers (spill 257-382 B, the core
  not faster, the step 7-10% slower); a balanced contiguous (segment, row-group) split for the down job (m
  = 2 no gain, m = 8 -0.2 ms); the work-group-local K-partial reduction (single-row epilogue: wrong for
  m > 1). The weight-ring preload in the segment-local down path faulted (page fault, device lost) at 4
  rows x 8 parts and is off there; root cause not found.

### Same case, 2026-12-27: M-row tuning round 2

- **Standalone expert-job bench first.** A persistent 28 x 512 grid that runs only the expert gate_up job
  (same engine, same SLM activation layout, a grid barrier per repetition) separates the engine from the
  megakernel. Measured % of read bandwidth for m = 1 / 2 / 4 / 8 at 8 / 16 / 32 / 57 experts:
  68-83 / 68-79 / 56-75 / 52-69. Not the cause of the m >= 4 drop: two DPAS accumulator chains, a deeper
  weight ring, the output row stride (up to 50 MB apart), a 4 GB expert pool (TLB). The cause: every
  sub-group packs its fp32 SLM activations into bf16 DPAS dwords (two SLM reads per dword per row);
  skipping the pack (diagnostic) gives m = 4 at 8 experts 56 -> 70. float4 SLM loads made it worse (the
  pack is bound by SLM bytes, not messages).
- **Pre-pair the activation once per work-group.** Write (x[k], x[k + 2]) x 2^64 as bf16 dword pairs into a
  free SLM area after the activation load (one barrier), and let the engine read one dword per A element:
  bit-exact, standalone m = 4 +2..5 points, m = 1 at 57 experts 82.6 -> 86.1; in the megakernel m = 4
  -1.5%, other m within noise.
- **Spread recurrent-state tasks over all work-groups.** (k head, request) pairs as tasks over the 28
  work-groups instead of work-group w = k head w with requests in sequence (16 of 28 cores busy): m = 8
  core 75 -> 51 us, step -1.04 ms; m = 4 -0.25 ms; m = 2 +20 us (32 tasks = still 2 rounds) -> enable for
  >= 4 requests only.
- **Preprocessor trap:** `#define FEATURE (REQS >= 4)` where REQS is a `constexpr` (not a macro) evaluates to
  0 inside `#if`, silently. Gate features on macros only.
- **bf16 down outputs.** When every consumer rounds the expert-down output to bf16 first, storing it as bf16
  is exact and halves the combine reads: m = 8 -110 us, m = 2 / 4 slightly slower (+15 / +45) -> m = 8 only.
- **Probe before optimizing a stage.** A marker after the job (work-group 0, after a work-group barrier)
  showed the m = 8 gate_up job itself at bench speed (115.6 us) inside a 155 us stage: 21 us routing
  prologue + 18.5 us tail. Per-work-group busy profiles show the hyper-connection GEMVs run on 17 / 16
  work-groups (17 row groups x 32 K chunks; 512 units); contiguous unit ranges over all 28 work-groups made
  m = 2 slower (+130..240 us) and m = 8 only -70 us.
- **Negatives (all correct):** weight-ring preload for the first balanced down task (the old fault is gone
  with the deterministic task map) +60..250 us; next request's state loaded into registers during the
  current request's last phases +155..400 us (register pressure in the fused kernel).
- **Context capacity:** the work-group top-k select holds 512 threads x 64 keys = 32768 blocks (128K tokens at
  4 tokens per block). With 8 verify tokens starting at position 131071 the last row needs 32769 blocks ->
  device lost. A 128K context includes the verify tokens: start T > 1 cells at 131072 - T, or add a guard.
- **Matrix (4K / 32K / 128K, % of the byte roofline with the measured union):** 1x1 53.1 / 51.8 / 51.3;
  2x1 43.8 / 43.1 / 42.7; 1x2 43.7 / 42.5 / 41.5; 4x1 41.6 / 40.8 / 40.0; 1x4 41.0 / 39.9 / 38.5;
  2x2 41.6 / 40.6 / 39.2; 8x1 38.1 / 37.7 / 37.5; 1x8 36.3 / 35.7 / 34.5; 2x4 36.1 / 35.2 / 34.2;
  4x2 37.3 / 36.9 / 35.8. Verify rows (T > 1) match on argmax, but their logits differ by ~1e-4 relative
  (1-ulp flips in the mixed activation, root cause open).
- **Round 3 (same day):**
  - Store expert partials only for the rows that picked the expert (a per-slot row mask built with the union):
    m = 4 / 8 -0.2..-1.05 ms. This was the real cause of the m = 8 ~15 us hand-off tail: the release fence drained
    ~15 MB of partials nobody reads.
  - Route all rows at once: logits for every (row, expert) by all threads, then one sub-group per row does
    softmax (same sum order as before) and top-8 by 8 sub-group argmax rounds (same order as rank counting).
    2 work-group barriers instead of 5 per pair of rows: m = 8 -460 us, m = 4 0, m = 2 slower (kept m = 8 only).
  - Keep the combined hyper-connection rows in SLM (in the row's xn slots, fp32 of exact bf16 values) and
    normalize in place; float4 SLM stores, 8 B residual stores: m = 8 -190 us, 2x2 +120.
  - Negatives: a distributed combine with one extra grid sync (+200..+620 us at m = 8; a grid sync costs more than
    the redundant per-work-group reads it removes), L2 prefetch of the next GDN task's state (B = 4 -40, B = 8
    +220 us).
  - Hyper-connection prologue at m = 8, per stage after the MoE: row loads 15 us, sums of squares 4 us,
    normalize + barrier 6 us (slowest sub-group).
  - Best 4K (expected-union roofline): 8x1 41.6%, 4x2 40.1%, 1x8 38.8%, 2x4 38.6%; m = 4 42-43, m = 2 43.8.
