# Case 2: Qwen3.8-Flash-Next decode layers, TP4, INT4 (SYM group128 and AWQ group32)

A second kernel family built on the pattern of the Qwen3.6 kernels
(vllm-project/vllm-xpu-kernels#685, [case-qwen36-tp2-b70.md](case-qwen36-tp2-b70.md)), from two
non-public releases (2026-11-10 and 11-19) and their design notes; the facts used here are restated
in this file. The code this file describes (two-stage TP4 IPC, all-reduce-window prefetch, in-flight
banks, cache preflight, magic-number Q4 decode, AWQ DOWN metadata, first-draft row pruning) is copied in
[`../../sycl-persistent-decode-layer/assets/source/csrc/qwen38/`](../../sycl-persistent-decode-layer/assets/source/README.md)
(`mono_ipc.h`, `mono_ar_down_prefetch.h`, `mono_inflight_{qkv,up}.h`, `mono_cache_preflight.h`,
`mono_fast_q4.h`, `mono_awq_down_metadata.h`, `mono_layer_tail.h`).

The family's own first-hand record (measurements, ~60-row attempt log, corrections) is in the
`sycl-persistent-decode-layer`, `sycl-persistent-decode-multirow-mtp`,
`sycl-cooperative-multistage-fusion`, `sycl-moe-decode-fused`, `sycl-small-m-gemv` and
`kernel_basic_skills/sycl-simt-codegen` skills; this file is the cross-reference from the case-1
point of view and quotes their numbers where they settle a question.

**Read this as an observation from a follow-up implementation, not as tuned best practice.** The
work copied the #685 structure and added what the new model needed. By its own release notes, the SYM
path has not reached its 70% roofline target, AWQ is slower than SYM, and several optimizations
are knobs whose individual gain was not measured in isolation. Where it agrees with case 1, it
reproduces a rule; where it differs, the difference is recorded with its base.

## Scope

- Layer kinds in one cooperative launch each: GDN, GDN + PLE (per-layer embedding: ngram hash,
  host lookup, short conv), QSA (compressed-key top-512 sparse attention), each wrapped by HC
  (hyper-connection: 4 streams, combine / RMSNorm / DOWN / SiLU / UP / gate mix) and MoE (512
  experts, top-10, shared expert). H = 2560. MTP QSA layer with prologue and final HC mixer.
- TP4 on 4×B70, INT4 experts (SYM: signed S4 group128; AWQ: unsigned + zero-point group32),
  FP16 activations and SSM state; HC, shared expert and lm_head stay FP16 (not re-quantized).
- Rows 1–8 (decode); verify with B×(K+1) ≤ 8.
- 32 resident WGs. The batched split path uses front kernels of 512 work-items / 256 GRF and tail
  kernels of 1024 work-items / 128 GRF (both fill a Xe core once).

## Results (as reported in the PRs; TP4, B1, FULL graph, 1 warm-up + 3 runs, temperature 0)

| configuration | TPOT median | note |
|---|---|---|
| SYM INT4, 8K in / 512 out, plain M1, V1 / V2 runner | 9.12 / 9.11 ms | GSM8K 19/20 (20 questions) |
| SYM INT4, 8K / 512, MTP K=4 (5-row verify), V1 / V2 | 6.43 / 5.05 ms | different GPU groups, so the runner difference is not isolated |
| SYM group128, 32K in / 512 out | 9.19 ms | below its own 70% roofline target |
| AWQ group32, 32K / 512 | 13.43 ms | keeps FP16 dense/router/PLE and group32 metadata → more bytes; not the same workload as SYM |
| mono vs separate kernels, same install and service, 8K / 512, M1–8 | TPOT −2.9% … −12.0% | 384 four-rank outputs bitwise equal, health 0 |
| M=1 campaign, 1K / 512 | 9.466 → 9.015 ms = 64.4% of a 5.803 ms roofline | `sycl-persistent-decode-layer` |
| MTP K3 B1 / K3 B2 / K5 B1, stock → mono | 5.93 → 5.26 / 8.51 → 7.26 / 5.45 → 4.90 ms | `sycl-persistent-decode-multirow-mtp` |
| AWQ "common profile" (the SYM knobs applied to AWQ), same base | 14.32–14.35 → 13.56–13.57 ms | bundle of knobs, not one change |

The gain over separate kernels (−3…−12% over M1–8) is smaller than in case 1 (TP2, 1K prompts:
TPOT −21% at 1 row, −12% at 8 rows). No breakdown says why. Candidate reasons, unverified: TP4 = four ranks per all-reduce, more layer kinds
with long serial front ends (QSA selection, HC), INT4 already shrinks the byte term.

## What carried over from case 1 (reproduction of the rules)

- Resident grid of 32 WGs, all hand-offs in one launch; device epoch, so the step is graph-captured.
- Release before publication, no future loads in front of a release fence. Their source comment:
  "after publication: release fences must not wait on future weight loads" (rule 1 of `SKILL.md`).
- L1-uncached polling of mailbox words; bounded waits with a sticky health word; fail-stop.
- Tagged P2P words so a torn write cannot match; a mailbox region per row count.
- Fixed-order reductions, ranks bitwise equal; candidate (local top-k) sampling for greedy only.

## What is new or different (each an observation in this family)

1. **TP4 all-reduce as two stages with a column owner** (M1): every rank sends its partial of a
   column block to the owner of that block (80 columns each); the owner reduces in the original
   cyclic FP16 order and sends the result to the others. Earlier in the same work (M=1 campaign)
   the production choice was per layer type: GDN FP16 two-hop 15.19 µs, QSA one-shot 8.6 µs, and
   a multi-peer one-shot scaled 4.0 / 28.4 / 66.2 µs for 1 / 2 / 3 peers. Details:
   [`../../in-kernel-p2p-allreduce/references/protocol.md`](../../in-kernel-p2p-allreduce/references/protocol.md) "TP4".
2. **Weight prefetch in the all-reduce wait window.** After publishing its all-reduce payload,
   the WG uses the SGs that are not doing the transport (SG5..63 of a 1024-work-item WG; the
   transport keeps SG0..4) to L2-prefetch the next stage's FP16 HC DOWN weights (~6.6 MB unique
   window). Optionally it also prefetches the next layer's DOWN (3.3 MB) and half of its QKV rows
   (2.7 MB) through pointers registered across layers. The window is sized to what the wait can
   hide. This contradicts the case-1 negative "next-layer L2 prefetch +40 µs/layer"; the bases
   differ (case 1 prefetched the next layer's whole first stage at TP2, from every SG, outside any
   wait). See `dataflow-and-overlap.md`.
3. **Splitting the layer again at M > 1.** For 2–8 rows, GDN and QSA can run as front kernel →
   existing collective → tail kernel → collective (`BATCH_SPLIT_GDN/QSA`). The point is to pick a
   better work-item/GRF shape per part (front 512/256 GRF, tail 1024/128 GRF) and reuse the
   collective. Gate before submit: 32 WGs resident, zero spill, SLM ≤ 64 KiB. M1 and PLE layers
   stay whole. Measured: B8 40.96 → 32.21 ms; the first M>1 version that reused the M=1 owner was
   +45% vs stock at B8 (row-serial `MP==1` code paths). There is also a four-call GDN ablation (part 1, reduce, part 2, reduce) with an
   identical FP16 order, used as an A/B against the whole-layer kernel. See
   `batched-and-spec-decode.md`.
4. **In-flight weight banks**: issue the current 512 B weight bank before the matching activation
   bank, consume after both (UP of the routed experts, QKV); no next-iteration bank, no extra
   barrier. Opt-in knobs; no isolated number.
5. **First-draft MoE only on rows that feed the next draft** (`DRAFT_MOE_ROWS`): every cache and
   front-end update keeps full size; only MoE output rows that are never consumed are skipped. The
   existing MoE grid orders the zero stores before DOWN writes the selected rows, so no new grid
   sync is needed.
6. **Cache-alias preflight inside the kernel**: vLLM's unified block pool can overlay cache groups
   in one allocation. Before any cache store, the kernel checks the current leases (PLE vs GDN
   state, QSA main / compressed / raw history) and sets health 501 / 502 on a conflict.
7. **Quantization handling**: magic-number INT4 → FP16 decode, AWQ zero-point math, compile-time
   removal of the zero-point branch for known-symmetric weights, SG-wide group32 metadata read
   with shuffle reuse. See `kernel_specific_skills/quantized-gemm-gemv-patterns/SKILL.md` §3.
8. **GPU reads CPU-offloaded tables directly**: the PLE ngram embedding (1–8 host-USM pinned
   chunks `[rows, 160]`) is looked up from the kernel without an H2D copy.
9. **ISA gates as a release condition**: every wait site of the final JIT kernel is checked for an
   L1-uncached load, the atomic width / address space, and GRF / spill bound to the code actually
   selected in the zebin. Method: `kernel_basic_skills/hw-profile-and-asm-analysis/references/isa-gates-for-sync-kernels.md`.
10. **Integration discipline** (variants from one canonical source, capacity check before submit,
    no fallback after submit, no library or switch change while graphs are alive): see
    `toolchain-and-integration-traps.md` "Second kernel family".

## Not verified / left open (as stated by the PRs)

- Long-context tiled sort for QSA (513–8192 compressed blocks) is a default-off candidate:
  passed the CPU contract only.
- AWQ MTP, TP8 INT4/FP8 end-to-end, BFCL and concurrency accuracy matrices: not covered.
- Measurement caution from this family: the Torch/oneDNN prefill HC GEMM is nondeterministic for
  fixed inputs, so accuracy differences must be compared to a same-period baseline, not to an old
  golden.
