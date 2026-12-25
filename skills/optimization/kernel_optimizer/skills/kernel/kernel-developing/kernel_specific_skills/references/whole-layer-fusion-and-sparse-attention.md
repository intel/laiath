# Whole-layer fusion and sparse attention skill tables

Moved from `kernel_specific_skills/SKILL.md`; the original headings and text follow unchanged.

### Whole-layer fusion and in-kernel communication (decode megakernel)

Start with `megakernel-decode` (design, rules, two cases, family map) and `in-kernel-p2p-allreduce`. The three
rows after them are the second family's first-hand records (Qwen3.8, TP4 INT4): read them after, for the
questions listed in the family map of `megakernel-decode`.

| Skill | Description |
|-------|-------------|
| [megakernel-decode](../megakernel-decode/SKILL.md) | **One resident kernel per decoder layer** (attention or GDN mixer + MoE + shared expert) for small-M decode on Xe2: one WG per Xe core, cross-WG hand-offs (signal/wait, device epoch, fence semantics), register preloads after signal, row ownership / PRT (deferred RMSNorm on the all-reduce's own rows), KV-split DPAS attention, in-card EP for the MoE, layout-sampled measurement, layer roofline with a comm term. Worked case Qwen3.6-35B-A3B TP2 on 2×B70 (vllm-xpu-kernels#685): 154.9 vs 196.5 µs/layer; second (untuned) family Qwen3.8 TP4 INT4/AWQ; single-card whole-step case MiniCPM5-2B Q4_K_M on 1×B70 (one launch per token, 221.3 / 200.2 tok/s at 4k / 8k, ~60% of the raw roofline). `assets/`: hand-off primitives + sync-cost probe, the whole-step kernel with its prototype |
| [in-kernel-p2p-allreduce](../in-kernel-p2p-allreduce/SKILL.md) | **TP all-reduce inside a running kernel over PCIe P2P** (no oneCCL/XCCL): push (value \| tag) words into the peer's mailbox, poll own memory, fixed-order add; 16-bit tag per 32-bit half against torn 8-byte peer writes, per-config regions, parity slots, fail-stop; ~7.5 µs/layer vs ~18 µs XCCL; α-β models vs measured. `assets/`: two-GPU demo + P2P latency probe |
| [sycl-persistent-decode-layer](../sycl-persistent-decode-layer/SKILL.md) | *(second family)* M1 mono: per-stage comparison against real dispatch/roofline, FP8 QKV balancing and physical layout, cross-stage preload, full sync/math contracts, L0/L1/milestone E2E and missed items in framework copies; session 4/6 lessons and revisions of old advice, TP4 INT4 historical results kept |
| [sycl-persistent-decode-multirow-mtp](../sycl-persistent-decode-multirow-mtp/SKILL.md) | *(second family)* Persistent per-layer kernel extended to batch M2–8 and MTP verify/draft (B×(K+1) ≤ 8), B70 TP4 INT4: why M=1 owners go row-serial at M>1 (B8 +45%), SG-per-row top-k / 2D INT4 + DPAS / row-parallel BA, front→collective→tail split (B8 47.7→32.2 ms), exact packed-half INT4 decode, MTP target reuse, greedy candidate packets, first-draft MoE row pruning, expert-union screen; M1–8 −3…−12%, MTP K3 B2 8.51→7.26 ms |
| [sycl-cooperative-multistage-fusion](../sycl-cooperative-multistage-fusion/SKILL.md) | *(second family)* Role-split single-kernel fusion (HC DOWN→UP) with epoch flags, capture-safe L0 cooperative launch, `use_root_sync` vs graphs, report-but-never-release waits, push-based P2P all-reduce (TP4/TP8 and TP2 one-shot 5.87 vs XCCL 10.91 µs), kept/rejected fusion table |

### Sparse Attention (InfLLMv2, DSA/QSA)

| Skill | Description |
|-------|-------------|
| [infllmv2-sparse-attention](../infllmv2-sparse-attention/SKILL.md) | InfLLMv2 sparse attention suite: pattern generation, sparse SDP (prefill/decode), vLLM integration **`assets/`/`templates/`: production code — read before re-deriving** |
| [dsa-qsa-sparse-attention](../dsa-qsa-sparse-attention/SKILL.md) | Token-level selection consumption strategy (DSA/QSA family, e.g. Qwen3.8-Flash-Next): mem-bound analysis, structural vs W-gated union reuse, sort-and-coalesce execution, DPAS layout for the GQA group (prefill/chunk/decode/spec-decode) |
| [qsa-sparse-paged-decode](../qsa-sparse-paged-decode/SKILL.md) | QSA stage-4 sparse paged attention for decode/MTP rows (qlen 1-4 per request): 2051 selected tokens per row, hd 256 FP16, packed paged K/V (page 256/512), 3/6/12 q heads; plain-SYCL token-split (per-partial online softmax + merge), M=1 two-token prefetch, prefill QK-DPAS variant, vLLM op contract **`assets/`: production code** |
| [qsa-indexer-selection](../qsa-indexer-selection/SKILL.md) | QSA stage-3 indexer: 4-head d=128 ReLU-sum scores over paged compressed keys (page 64/128), top-512 blocks -> 2051-slot token list; partitioned SLM bitonic top-512 + merges, M=1 split-score / merge-path fold, 4-token mean-pool compression, vLLM op contract (`qsa_select_paged_tokens_v2`, unfused `qsa_mqa_paged`) |
