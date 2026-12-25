# Measuring a megakernel (and its baseline) honestly

A megakernel is ~9–13K instructions per kernel; its timing is sensitive to code layout and to the
measurement itself. These rules come from the POC (2026-10-23 to 11-05) and the PR measurements.
The kernel-independent methods (layout noise band, cumulative stops, per-WG stamps, loopback mode,
diagnostic ring, busy-wait injection, native backtrace) are written up in
`kernel_basic_skills/hw-profile-and-asm-analysis/references/resident-kernel-timing-methods.md`;
this file keeps the megakernel-specific numbers and the baseline / roofline / correctness parts.

## Timing the kernel

- **Code layout moves the time by ±3–10%.** Single-card time varied 148.8–152.1 µs only from where
  never-executed code sat (a padding knob); +12 B of kernel argument struct cost +10 µs in a
  batched kernel; two different layer kernels in one device image ran slower than one per
  translation unit. Therefore:
  - an A/B within ±3 µs is noise unless both sides are sampled over several layouts (a padding
    macro, e.g. `MK_PAD`/`MK_LAYOUT`, swept 4–6 values) or compared as a runtime switch in one binary;
  - ship one translation unit (one device image) per kernel kind and dtype.
- **Binaries can fall into a reproducible "slow mode"** (+18 µs for code identical ±few instructions;
  timestamps perturb it). Measure unprofiled builds for decisions.
- **In-kernel timestamps** (`-DMKPROF`): per stage, per WG, then average across WGs. Stamping only
  WG 0 reports whatever task WG 0 happened to get (once read a stage backwards). Stamp in the kernel
  that actually runs (1-row vs batched kernels are different code). Profiled builds overstate sync
  costs (fences wait for prefetches; acquire fence invalidates L1 only in profiled builds).
- **Cumulative stops** (`RSTOP=k`: return after stage k, unprofiled) give a stage breakdown without
  stamps. In a two-card build a stop after an all-reduce needs both ranks to stop at the same place
  (single-rank stop modes hang at AR #1).
- **Self mode** (`MK_SELF=1`: all-reduce through a loopback mailbox on one card) isolates compute
  timing from the peer; two-card minus self ≈ comm cost (±3 µs, different builds).
- **Rotating copies**: the POC golden ULT used 3 rotating copies of weights/KV (62.5 MB working set
  per rank vs ~26 MB L2); hot (one copy) and rotating differed by ≤ 1–2 µs at this size.
- **Before any two-card number**: check PCIe link speed on both GPUs
  (`/sys/bus/pci/devices/<bdf>/current_link_speed` = 32.0 GT/s). After GT resets one GPU fell to
  Gen2: mono +15% (two P2P all-reduces per layer), stock only +4%.
- Check nobody else is using the GPUs (`/proc/*/fd` holding `renderD*`); a shared card turned
  94 µs into 1200 µs.
- Local cards that throttle (~2 GHz under a 230 W cap) make stamps unreliable; take decisions on
  the box with locked/stable clocks.

## Timing the separate-kernel baseline (vLLM)

- **Layer-count deltas** (1/2/3-layer or 8/12-layer models of the real layer, unprofiled, graph on)
  are the per-layer cost. Profiler kernel sums overestimate (+2–12 µs/layer; the torch profiler
  inflated in-graph gaps by ~4 µs each and showed fake ~10.5 µs gaps between mono kernels inside
  graph replays — XPU events showed 0.36 µs).
- At TP2 the 1L/2L/3L deltas fail (step bound by the out-of-graph part: embedding all-reduce,
  lm_head) → use 8L vs 12L or 16L.
- XPU graph replays hide kernels from the torch profiler; use XPU events around the forward.
- Pick the fastest baseline configuration honestly: at TP2 graph-on, XCCL (TPOT 6.71 ms) beat the
  P2P custom all-reduce (7.68 ms), so XCCL was the baseline.

## Layer roofline

- Bytes = weights actually streamed this step (attention/GDN projections, router, shared expert,
  the **union of the active experts** — not the whole 800 MB pool) + KV / recurrent state read and
  write. Use `workflow/tools/roofline_calc.py` op_kind `decoder_layer_decode` (axes
  `streamed_weight_bytes`, `active_weight_params`, `mixer`). An attention layer's KV read grows
  with context; a GDN layer's state (conv + ssm, ~1 MB per rank at TP2 for a 35B-A3B layer) is
  read and written once per call at any context: set `mixer: "linear_attention"` (and
  `recurrent_state_bytes`, or declare the state as in-place inputs) so the roofline does not
  price a context-length KV read for GDN layers. A sparse-attention layer (top-k selected KV + an
  indexer: DSA / NSA / QSA / InfLLMv2) reads only the selected positions plus the indexer keys of
  the whole context: set `mixer: "sparse_attention"`, `tokens_selected_per_query` (the union of
  selected tokens / blocks, window and sinks), `indexer_bytes_per_pos` and, for latent / quantized
  KV, `kv_bytes_per_pos` (or give `mixer_bytes` from the model). Declared as `attention` it is
  priced as a dense read of the whole context: one TP2 sparse + MoE layer showed 71% "of
  roofline" against ~43% of its real floor. The indexer term is the one that grows with context.
- Peak BW: measure with incompressible random data — B70 compresses constant/memset buffers (a
  probe read 908 GB/s on them). Measured ~587–590 GB/s read on B70.
- Add a communication term for TP: 2 all-reduces × (α + 4 KB / BW). Which α to use and how the
  common models compare is in
  [`../../in-kernel-p2p-allreduce/references/comm-cost-model.md`](../../in-kernel-p2p-allreduce/references/comm-cost-model.md).
  The worked case used α = 7 µs, 21 GB/s → 14.4 µs per layer; roofline 122.2 µs for the TP2 attn+MoE
  layer at 32K context; the PR-version kernel measured 157.9 µs hot on the local box = 77.4%.
- An in-kernel all-reduce can go *below* that comm term (~3.7–4.4 µs per all-reduce measured): the
  library α includes launch and protocol costs the megakernel does not pay. State which model the
  percentage uses.
- Verify time grows linearly with the expert union (~2.8 µs per expert ≈ 1.57 MB at full BW); real
  text has a larger union than synthetic inputs.

## Correctness checks that caught real bugs

- Compare stage by stage against a framework-aligned reference (dump per-layer inputs/outputs and
  weights in kernel layout from the serving engine; both GDN and attention layers matched to
  3e-4..1.3e-3 relative error).
- Make the mixer's share visible: compare `res_out − (h + r)` with small residual rows — the
  residual dominates `hid_out` and hid the 40,960-token attention bug.
- Adversarial attention cases: cached keys anti-aligned to q so one token / one page / the new
  token dominates; unaligned and unequal context lengths (0, 63, 64, 65, 1000, 4097, …, ~50K);
  shuffled block tables; non-64 block sizes (vLLM hybrid models use 1088).
- Ranks bitwise equal; swapping the ranks' shards gives bitwise the same output (AR symmetry).
- Router near-ties (8th/9th logit within ~0.001) legitimately pick different experts between
  dtypes/builds: compare MoE outputs only on rows with a margin > 0.02.
- Negative controls must FAIL (perturbed inputs), otherwise the checker is blind.
- In the serving engine: run an in-server self-check (e.g. full-logits argmax vs the fused
  candidate path for hundreds of steps); standalone tests did not expose E2E-only races.
