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
