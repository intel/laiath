---
type: feature_spec
---

# Feature Pool — Historical Cycle Archive (2026-10)

> Hub: [../feature-pool.md](../feature-pool.md)

## Cycle: 2026-10-08 (window: 2026-09-11 to 2026-10-08)

Fetched 22 raw candidates across 2 sources (12 vLLM merged PRs, 10 SGLang
merged PRs — one vLLM result collapsed to 21 after an internal duplicate);
1 dropped as already tracked in `feature-registry.yaml` before review.
**Both arXiv and HF Daily Papers failed entirely this cycle**: arXiv hit a
read-timeout on all 3 retries (same symptom as
the 2026-09-11 cycle); HF Daily Papers returned HTTP 429 "Too Many Requests"
on every one of the 28 days in the window, on all 3 retries each — this
cycle has zero paper-sourced candidates, PR traffic only. `pyyaml` was
missing from the active `base` conda env on this run and was installed
(`pip install pyyaml`) before the script would import; no code changes were
needed this cycle.

**Fit-check status: complete for all 21 rows (2026-10-08, first pass this
cycle; #17 and #19 corrected 2026-10-08 after user challenge — see below).**
No candidate produced a `Yes` on the first pass; two produced a genuine
**Partial** worth sprint-planning attention even without a clean Yes: #17
(SGLang #40785) and #19 (SGLang #42297). Both were initially mis-scored on a
first-pass PR-body-only reading and had to be corrected after reading
LAIATH's own verify-path code and feature docs directly — logged here per
the pool's own convention of not deleting the audit trail (see the
2026-09-11 cycle's #1-#4 for the prior instance of this same failure mode).
**#17 correction**: the first pass cited LAIATH's `k8v4` FP8-key TurboQuant
preset as "our FP8 KV cache" — wrong; `turboquant.md` is explicit that the
production/measured default is **K3V4** (3-bit Lloyd-Max key + 4-bit uniform
value), and `k8v4` is a selectable non-default variant. The corrected,
narrower claim: `verify.rs`'s `batched_verify_n_m` loop already issues two
*separate* kernel launches per FA layer per speculative position —
`laiath_turboquant_compress_keys_paged` then a separate
`laiath_turboquant_compress_values_paged` — to write K/V into the TurboQuant
paged cache during MTP/DFlash verify, for whichever preset (K3V4 or k8v4) is
active. That is the same "many small kernel launches on the hot per-step
write path" shape SGLang #40785 fixes, just not via the format I originally
named. **#19 correction**: the first pass assumed the paper's benefit
(longer accepted draft prefixes) would stack on LAIATH's existing
tracked accept-length metric (dflash AL=3.0/6.5) — wrong, because that
metric is for **greedy** (`temperature=0`) verification, where acceptance is
simple argmax-prefix matching (`verify.rs`: "find reject index, first
position where argmax != prior draft") and already deterministically accepts
the maximal matching prefix; block verification's probabilistic
longer-prefix mechanism has no effect there; it only matters under
stochastic sampling. LAIATH's own docs (`dflash-speculative-decoding.md`)
state plainly that `temperature > 0` is disabled for spec decode today
("Verification does not implement rejection-sampling for non-greedy
targets" / risk: "High (no rejection sampling)") — a real, independently
tracked gap. So #19's actual relevance is not "speed up the existing greedy
path" but "this is the rejection-sampling algorithm to reach for, instead of
naive token-wise rejection sampling, if/when temperature>0 + spec-decode
support is ever prioritized" — a different and more specific claim than the
first pass made. Both rows' TTLT/Energy/Effort/Agentic scores and rationale
below reflect the corrected reading. Hardware mismatch dominated this
window even more than 2026-09-11's: 6 of the 12 vLLM PRs are ROCm/AITER
(AMD MI355X, gfx950) or NVIDIA-only (SM90/SM8x/SM12x, FlashInfer, DeepGEMM,
NVFP4 Tensor Core formats), none of which map to LAIATH's Intel Arc/SYCL
target. Model-family mismatch recurred too: #8 (vLLM #59685) targets
DeepSeek-V4 specifically, a family LAIATH does not serve
(`authoritative-architecture.md`: only `Qwen35Moe`/`Qwen35Dense`/`Gemma4`).
One Intel-XPU-specific candidate (#7, vLLM #53065, Triton MoE autotuning for
Arc Pro B70) looked promising on hardware grounds alone but failed Step 1 on
closer reading: it tunes vLLM's own Triton fused-MoE kernel's block-size
search space, a kernel stack LAIATH does not use (LAIATH's MoE path is
native SYCL/ESIMD, not Triton) — the tuned configs are Triton-autotuner-cache
artifacts, not a portable algorithmic contribution. Five of the ten SGLang
PRs (#13-16, #20-21) are purely-internal `RadixCache`/scheduler field
renames and bookkeeping refactors (`extend_range`→`extend_end`,
`prefix_indices` derivation, write-back folding) with no externally visible
capability change — exactly the "upstream refactored their internals, so
maybe we should too" shape Step 0 exists to catch; discarded with no
mechanism check needed. #18 (SGLang #42625, cross-rank prefill-delayer
timeout fix) is a genuine bug fix but for a multi-rank TP/NCCL deployment
shape LAIATH's single-device Arc/UMA target doesn't have — discarded
(no feature-need), not a mechanism question.

| # | Candidate | Source | Fit-Checked | TTLT | Energy | Effort | Agentic | Rationale |
|---|---|---|---|---|---|---|---|---|
| 1 | [~~\[quantization\] Add per-token NVFP4 quantization MoE support for ReLU2~~](https://github.com/vllm-project/vllm/pull/56740) | vLLM | **Discarded (mechanism mismatch)** | — | — | — | — | NVFP4 is an NVIDIA Tensor-Core FP4 format; LAIATH's MoE weight quantization runs through the GGUF Q4_K/Q5_K/Q8_0 SYCL dequant path (`quant-q4-k-m` etc., already `implemented`), which has no NVFP4-equivalent hardware target. |
| 2 | [~~\[Attention\] Support NVFP4 KV cache on SM8x and SM12x with FlashInfer~~](https://github.com/vllm-project/vllm/pull/46963) | vLLM | **Discarded (mechanism mismatch)** | — | — | — | — | SM8x/SM12x (CUDA compute capability) + FlashInfer are both NVIDIA-stack-specific; LAIATH already has low-bit KV formats (`oscar` INT2, `turboquant`) built as native SYCL kernels, so the feature-need (compact KV cache) is covered, only this PR's specific CUDA mechanism doesn't transfer. |
| 3 | [~~\[UX\] Skip checkpoint shards an MTP head does not load~~](https://github.com/vllm-project/vllm/pull/60152) | vLLM | **Discarded (mechanism mismatch)** | — | — | — | — | MTP is a real LAIATH feature (`mtp-speculative-decoding`, implemented), but this PR's precondition is vLLM's sharded-safetensors loader re-reading whole shards the MTP head doesn't need — LAIATH loads single-file GGUF via `laiath-kernels/src/dequant.rs`/`esimd_dequant_matvec.cpp`, which has no analogous "redundant shard re-read" problem to fix. |
| 4 | [~~\[KV Offload\] Update KVCR adapter to pool-and-index API~~](https://github.com/vllm-project/vllm/pull/59899) | vLLM | **Discarded (no feature-need)** | — | — | — | — | Pure internal refactor of vLLM's own KV-Connector-Registry adapter interface; no algorithmic content to evaluate, and LAIATH's equivalent (`radix-nvme-offload`, implemented) has its own independent spill/restore design (`laiath-cache/src/radix.rs`, `disk_backing.rs`) with no comparable adapter-API churn to mirror. |
| 5 | [~~\[Spec Decode\] Rename AR speculators to StandaloneAR / TargetDependentAR~~](https://github.com/vllm-project/vllm/pull/60335) | vLLM | **Discarded (no feature-need)** | — | — | — | — | Pure rename of an internal vLLM taxonomy; no mechanism or capability change to check. |
| 6 | [~~\[ROCm\]\[Perf\] Add AITER FlyDSL GDN prefill backend~~](https://github.com/vllm-project/vllm/pull/57560) | vLLM | **Discarded (mechanism mismatch)** | — | — | — | — | AITER/FlyDSL is AMD ROCm-specific (targets MI355X/gfx950), gated behind `use_chunk_flydsl`/`use_prepare_flydsl` AITER APIs with no SYCL equivalent; also explicitly excludes KDA-style models, which is a Kimi K3 concern, not GDN as LAIATH uses it. |
| 7 | [~~\[XPU\]\[MoE\] Tune Triton fused MoE for Intel XPU~~](https://github.com/vllm-project/vllm/pull/53065) | vLLM | **Discarded (mechanism mismatch)** | — | — | — | — | Genuinely Intel-targeted (Arc Pro B70 configs), but it tunes vLLM's *Triton* fused-MoE kernel's `BLOCK_SIZE_M` autotuner search space — LAIATH's MoE forward path is native SYCL/ESIMD, not Triton, so these tuned configs are artifacts of a kernel stack LAIATH doesn't run; the feature-need (fast MoE decode) is already served by LAIATH's own SYCL kernels. |
| 8 | [~~\[ROCm\]\[DSv4\] AITER MegaMoEV2 Integration For DeepSeek V4~~](https://github.com/vllm-project/vllm/pull/59685) | vLLM | **Discarded (no feature-need)** | — | — | — | — | DeepSeek-V4 is not a model family LAIATH serves (`authoritative-architecture.md`: only `Qwen35Moe`/`Qwen35Dense`/`Gemma4`), and the backend is additionally AMD ROCm/AITER-specific — no independent need established on either axis. |
| 9 | [~~\[Quantization\] Layer re-quantization for linear layers through online quantization API (MXFP8 -> FP8 PTPC showcase)~~](https://github.com/vllm-project/vllm/pull/55684) | vLLM | **Discarded (no feature-need)** | — | — | — | — | Adds a runtime/online weight-requantization API; LAIATH quantizes once, offline, into GGUF before load (`quant-q4-k-m`/`quant-q5-k-m`) — no tracked need for live precision-switching of already-loaded weights exists independent of this PR itself. |
| 10 | [~~\[Perf\]\[MoE\] Skip padded work in block-FP8 DeepGEMM experts~~](https://github.com/vllm-project/vllm/pull/59128) | vLLM | **Discarded (mechanism mismatch)** | — | — | — | — | DeepGEMM is an NVIDIA CUTLASS/Hopper-specific grouped-GEMM library; no SYCL equivalent exists in LAIATH's MoE kernel path to apply this padding-skip optimization to. |
| 11 | [~~\[Attention\] Add UltraQuant 4-bit KV cache backend (FlyDSL D=256)~~](https://github.com/vllm-project/vllm/pull/57057) | vLLM | **Discarded (mechanism mismatch)** | — | — | — | — | The decode kernel is FlyDSL `D=256` targeting AMD gfx950 (MI355X) with a ROCm-AITER backend; the underlying algorithmic idea (FP4 E2M1 + per-group UE8M0 scales + Hadamard-rotated keys for compact KV) is already covered and exceeded by LAIATH's own `oscar` (INT2) and `turboquant` SYCL kernels, so there is nothing new to port even setting the hardware mismatch aside. |
| 12 | [~~\[Quantization\] Prefer Humming before Marlin backends on SM90~~](https://github.com/vllm-project/vllm/pull/56997) | vLLM | **Discarded (mechanism mismatch)** | — | — | — | — | SM90 (NVIDIA Hopper) backend-selection logic between two CUDA GPTQ-style kernels (Marlin, Humming); no SYCL analog exists. |
| 13 | [~~\[Scheduler\] Replace `extend_range` with `extend_end` derived from `prefix_len`~~](https://github.com/sgl-project/sglang/pull/42822) | SGLang | **Discarded (no feature-need)** | — | — | — | — | Pure internal `RadixCache`/scheduler field-naming and derivation refactor inside SGLang; no externally visible capability change to evaluate against LAIATH's own radix implementation. |
| 14 | [~~\[Scheduler\] Derive prefix KV indices from `last_node` at allocation; drop `Req.prefix_indices`~~](https://github.com/sgl-project/sglang/pull/42825) | SGLang | **Discarded (no feature-need)** | — | — | — | — | Same internal-bookkeeping refactor family as #13; SGLang changing how it stores a field internally is not evidence LAIATH's own `radix-attention` (`laiath-cache/src/radix.rs`) needs the same restructuring. |
| 15 | [~~\[Scheduler\] Track prefill progress as `prefix_len`~~](https://github.com/sgl-project/sglang/pull/42824) | SGLang | **Discarded (no feature-need)** | — | — | — | — | Same internal-bookkeeping refactor family as #13/#14. |
| 16 | [~~\[Scheduler\] Fold match write-back into `match_kv_cache`~~](https://github.com/sgl-project/sglang/pull/42823) | SGLang | **Discarded (no feature-need)** | — | — | — | — | Same internal-bookkeeping refactor family as #13-#15. |
| 17 | [\[JIT\] Fuse FP8 KV-cache quantization into the prefix-valid commit kernel](https://github.com/sgl-project/sglang/pull/40785) | SGLang | **Fit-Checked: Partial** | High | Medium | Medium | Medium | **Corrected 2026-10-08** (see cycle narrative above — original rationale wrongly cited `k8v4` FP8-keys as "our FP8 KV cache"; it is a non-default preset, not production). Real feature-need: LAIATH does *not* have an FP8 KV-cache default, but `verify.rs`'s `batched_verify_n_m` loop already pays an analogous cost regardless of preset — it issues separate `laiath_turboquant_compress_keys_paged` and `laiath_turboquant_compress_values_paged` kernel launches per FA layer per speculative position during MTP/DFlash verify. The applicable idea from this PR, restated correctly: fuse those per-position K-compress + V-compress (and ideally the paged scatter) SYCL kernels into one launch in the verify hot loop, for whichever TurboQuant preset (K3V4 default or k8v4) is active — not "port FP8 KV," which we don't have. Still Partial, not Yes: no LAIATH-side measurement of the launch-count/HBM-traffic saving exists yet, and the fusion work is unscoped. |
| 18 | [~~\[Scheduler\] Gather prefill-delayer queue timeout across ranks~~](https://github.com/sgl-project/sglang/pull/42625) | SGLang | **Discarded (no feature-need)** | — | — | — | — | Fixes a real cross-rank NCCL-hang race in SGLang's opt-in multi-rank `--enable-prefill-delayer` feature; LAIATH targets single-device Intel Arc/UMA serving with no multi-rank TP/NCCL deployment shape for this race to occur in. |
| 19 | [\[Speculative\] Add opt-in block verification](https://github.com/sgl-project/sglang/pull/42297) | SGLang | **Fit-Checked: Partial** | High | Medium | High | Medium | **Corrected 2026-10-08** (see cycle narrative above — original rationale wrongly assumed this stacks on LAIATH's existing greedy accept-length metric; it does not). **Further corrected after user challenge** ("are you sure LAIATH only has greedy?"): LAIATH's general decode path fully supports `temperature > 0` (`laiath-engine/src/state.rs`: `Sampling::{Greedy,TopP}` built from `req.temperature`, real `sample_top_p` sampler) — "LAIATH only has greedy" is wrong as a blanket statement. The narrower, still-true claim: LAIATH's *speculative-decode* paths specifically (DSpark/DFlash/DFlash2/MTP) are documented greedy-only by design (DSpark's own module doc: "Greedy / temperature=0 only (ADR §9 Q6)... lossless by construction"), and verification is plain argmax-prefix matching, which has no effect to improve under greedy (already optimal). **More importantly**: checking the actual dispatch gates (`run_dspark_speculative_qwen`, the DFlash2 bypass, `run_mtp_speculative_gemma4` in `state.rs`) found none of them check `req.temperature` at all — only `req_disable_mtp` (an opt-in extras flag), `needs_grammar`, `pending_images`, `max_concurrent`. So "greedy-only" is a documented design assumption, not an enforced runtime guard: a `temperature > 0` request today would still dispatch into a spec-decode path and silently verify via argmax regardless, matching the exact "Incorrect (silent)" risk `dflash-speculative-decoding.md`'s own table names — a live latent correctness gap, not a cleanly-fenced-off unbuilt feature. This sharpens rather than weakens the case for #19: it isn't filling in a nice-to-have, it's closing an existing gap between what the API accepts and what spec-decode actually guarantees. Block verification (arXiv:2403.10444, Algorithm 2) is the rejection-sampling algorithm to implement for this — both correctly supporting `temperature>0` + spec-decode and getting a better accepted-prefix length than naive token-wise rejection sampling in one build. Effort stays High (no existing LAIATH scaffolding for any rejection sampling); marked Partial pending a product decision on priority, though the latent-correctness-gap framing argues this shouldn't sit indefinitely. |
| 20 | [~~\[Scheduler\] Track prefill progress as `prefix_len`; consume `prefix_indices` at allocation~~](https://github.com/sgl-project/sglang/pull/42799) | SGLang | **Discarded (no feature-need)** | — | — | — | — | Same internal-bookkeeping refactor family as #13-#16 (an earlier/alternate commit in the same refactor series as #15). |
| 21 | [~~\[Scheduler\] Fold match write-back into `Req.match_prefix`~~](https://github.com/sgl-project/sglang/pull/42801) | SGLang | **Discarded (no feature-need)** | — | — | — | — | Same internal-bookkeeping refactor family as #13-#16 (an earlier/alternate commit in the same refactor series as #16). |

### Addendum (2026-10-08, same cycle): paper-sourced retry

Both arXiv and HF Daily Papers failed entirely on the 2026-10-08 PR-only run
above; retried paper-only sources (`--skip-github`) same day and both
succeeded this time (likely transient rate-limiting, not a persistent
block) — 120 surviving candidates (81 arXiv + 39 HF Daily Papers), 8 dropped
as already tracked. `pyyaml` note from the PR-only run still applies (fixed
once for the session).

Given the volume, every title/abstract got a quick Step-0-level screen; the
~110 that screened as off-topic-domain (TTS/audio, video generation, GUI
grounding, LoRA continual-learning/edge-training, biomedical NMT, FPGA/GCN
hardware, pricing/advertising, generic small-model/arithmetic-reasoning
research, analog-hardware PEFT, privacy/unlearning) or as incremental
quantization/attention variants not prioritized for a full read this cycle
are **not** given individual table rows here (120 rows would dwarf the
table's purpose) but are all recorded in `seen_keys` above so they are never
re-fetched or re-litigated. The 10 candidates below screened as genuinely
LAIATH-relevant on title/abstract and got the full Step 0 + Step 1 treatment
(fetched + read in full, not scored from the abstract) via parallel agent
dispatch; first pass landed **2 `Yes`, 1 `Partial`, 7 discarded**, and one of
those `Yes` rows (#27, AdaSpark) was then corrected to **Discarded** after
user challenge caught a wrong claim about LAIATH's own code — final tally
**1 `Yes`, 1 `Partial`, 8 discarded**. Logged here per the pool's own
convention of not deleting the audit trail (same convention as the #17/#19
corrections in this cycle's PR-only section above, and the #1-#4 corrections
in the 2026-09-11 cycle): #27's first-pass claim that "LAIATH's verify width
is static, not learned online" was wrong — `laiath-engine-base/src/spec_decode/dspark.rs`
already has an opt-in `confidence_threshold`-gated dynamic-width mechanism
(landed as a fix), disabled by default because the code's own comment
says running the confidence head unconditionally would be "pure wasted
latency" — i.e. LAIATH already built and evaluated the thing AdaSpark
proposes and found it not worth enabling, the opposite of what a `Yes`
verdict requires. #22 (Edge0) went through two rounds of correction on the same question (open-
weight availability): first, confirming its 35B release tier is specifically
trained against Qwen3.6-35B-A3B and openly published (framework + checkpoints
+ adapters), which initially looked like it dropped Effort from High to
Medium (porting, not training from scratch) — then a follow-up user question
("is it Q4_K_M?") surfaced that the released base is int4-affine-group-64
quantization, not LAIATH's Q4_K_M, so the recovery LoRA (distilled to
compensate for that specific quantization's error pattern, jointly with the
routing approximation) is not a guaranteed drop-in against a differently-
quantized base — Effort reverted to High pending a re-distillation check.
#30 (APEX) had a wrong block-size number corrected (16 was DFlash v1's figure,
not DFlash2's actual 8) with no change to the verdict.

Two discards are worth flagging because the *reasoning*, not just the
verdict, recurs across this cycle and should sharpen future Fit-Checks: (1)
**the UMA/single-tier-NVMe fact that killed the old `tiered-kv` design in ABI
v0.7 also kills any candidate whose mechanism depends on a second hardware
tier** — Lachesis (HBM-vs-flash write-endurance placement) and Fathom
(GPU-memory-vs-PCIe-host-memory scan) both failed for exactly this reason,
independently; treat "requires two distinct memory/storage tiers with
different bandwidth or endurance characteristics" as a fast Step-0 discard
signal for this engine specifically, given how often it recurs in the
agentic-KV-offload literature (which is written almost entirely against
discrete-GPU-plus-PCIe or HBM-plus-flash assumptions). (2) **LAIATH has no
training/fine-tuning pipeline for its served target models** (only for its
own small from-scratch draft models, DFlash/DSpark) — SpectralShift and HLA
both required continued-pretraining or fine-tuning of the actual GDN target
weights to produce a usable checkpoint, which LAIATH cannot do regardless of
how well-evidenced the underlying need might otherwise be; this is a
different and more fundamental Step-1 failure mode than "wrong hardware
vendor" and is worth checking explicitly for any future GDN/architecture
paper, since the default assumption for most such papers is that the
reader can retrain.

One more name-collision check ran this cycle (per the standing practice
after the Nemotron-DSpark collision two cycles ago): AdaSpark's "DSpark" **is
not a collision** — `008-dspark-qwen38-27b-speculative-decoding.md` (removed)
confirms LAIATH's own DSpark uses the identical drafter architecture
(multi-tap hidden-state extraction, Markov head, confidence head,
block_size=7+anchor=8) that AdaSpark's background section describes, i.e.
AdaSpark genuinely targets the real lineage, making its Yes verdict below a
direct, non-coincidental hit rather than a keyword match that happened to
check out anyway.

| # | Candidate | Source | Fit-Checked | TTLT | Energy | Effort | Agentic | Rationale |
|---|---|---|---|---|---|---|---|---|
| 22 | [Edge0 / "The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction"](https://arxiv.org/abs/2609.18063) | arXiv (HF) | **Fit-Checked: Yes** | High | Medium | High | Medium | Directly targets the exact open, unmeasured question in `docs/features/moe-expert-ssd-offload.md` (next_gate: cross-layer gating-score predictor hit rate on Qwen3.6-35B-A3B — the same model Edge0 targets at its 35B tier). Mechanism differs from the doc's own assumed design rather than implementing it: Edge0's "prerouter" makes the *prediction* the routing itself (no cache-hit/miss concept at all), trading the hit-rate question for a quality question, recovered via a trained recovery LoRA + 3-phase distillation (3.9-10.0pt OpenCompass/AIME gap vs fp16). Open weights confirmed available ("the framework, checkpoints, and adapters are open source," `github.com/Edge0-AI/Edge0`, `huggingface.co/Edge0-AI`), with a 35B release tier trained against **Qwen3.6-35B-A3B** — LAIATH's own target model. **Corrected Effort back to High** (user challenge): the released base is **int4 affine group-64** quantization (§3.1/Table 2), a different layout and error-distribution from LAIATH's production **Q4_K_M** (llama.cpp K-quant: per-superblock scale/min, not simple per-group-64 affine). The prerouter heads (pure routing prediction, quantization-independent) likely port directly, but the recovery LoRA was distilled specifically to compensate for the *joint* error of (int4-affine-g64 quantization + approximate routing) — it is not guaranteed to correct for Q4_K_M's different quantization-error signature, and may need re-distillation against a Q4_K_M-quantized LAIATH checkpoint rather than being a drop-in port. Today MLX-only at the kernel level, but the paper explicitly separates a backend facade from CUDA-specific code ("the CUDA slot is architecture, not code"), so SYCL portability is plausible, not blocked. **Cross-quantizer reuse is untested by the authors** (no ablation in the paper against a different base quantizer): the prerouter should transfer directly (quantization-independent, reads hidden states only), but whether the released LoRA — distilled against int4-affine-g64's specific error shape — still helps, under-corrects, or mismatches on top of a Q4_K_M base is an open empirical question. **Deep compatibility check (user-requested) found two further, independent blockers beyond quantization**, making direct reuse of the released artifacts a No, not a "port and measure": (1) **LAIATH has no LoRA-inference mechanism at all** — `multi-lora` is registry `proposed` with zero code, and no `y = W(x) + α·BAx` unmerged-delta forward path exists anywhere in `laiath/crates/`; applying the recovery LoRA needs new kernel-dispatch infrastructure before the quantization question is even reachable. (2) **Routing-width mismatch**, the most severe: the paper states plainly (§4) "that is what let us release the 35B tier at K=4 rather than the base model's K=8" — Edge0's published 35B checkpoint is trained/distilled specifically for top-4 routing, a deliberate narrowing done *because* freezing the base lets routing width be "a file swap rather than a training campaign," whereas LAIATH's actual Qwen3.6-35B-A3B serves top-8 (`config.json`; `moe_qwen.rs` hardcodes `n_experts=256`/`n_experts_used=8` into its fused-kernel dispatch gates). Edge0 tested K=8 internally (their Table 3) but did not release those artifacts. Using the released K=4 artifacts as-is would silently change LAIATH's served routing behavior, not transparently optimize it; getting a K=8-matched prerouter+LoRA means replicating Edge0's full 3-phase distillation pipeline from scratch — the same "no training pipeline for target-model backbones" blocker that discarded SpectralShift/HLA above. Net: the released weights are not directly usable; LAIATH already has real scaffolding to build on instead (`laiath-bench/src/bin/moe_ssd_bench.rs`, an SSD random-read benchmark built for this exact feature at the same ~1.91MB per-expert granularity), but reaching Edge0's result means re-deriving its recipe against LAIATH's own quantizer and routing width, not reusing its checkpoint. |
| 23 | [SlimWise: Decoupling Expert Pruning Across Prefill and Decode for Efficient MoE Serving](https://huggingface.co/papers/2609.34117) | HF Daily Papers | **Discarded (mechanism mismatch)** | — | — | — | — | Its motivating problem (near-full MoE expert-pool access per batch) only materializes at batch sizes of 64-256+ (its own Fig. 2a); LAIATH targets single-digit concurrent sessions on one UMA/discrete device, where per-step expert access never approaches saturation — the mechanism has no problem to solve at LAIATH's actual concurrency regime. |
| 24 | [Lachesis: Lifetime-Aware KV Cache Placement for Agent Serving across HBM and High-Bandwidth Flash](https://arxiv.org/abs/2610.08378) | arXiv | **Discarded (mechanism mismatch)** | — | — | — | — | Entire mechanism is a two-tier HBM-vs-"High-Bandwidth-Flash" write-endurance placement decision; LAIATH's `radix-nvme-offload` has exactly one disk tier (ordinary NVMe) used as a capacity-overflow reservoir, not a second fast tier competing for writes under an endurance budget — the same UMA/no-second-tier reasoning that killed the old `tiered-kv` design in ABI v0.7 (`known_gaps`: "on UMA there is no PCIe boundary to amortise") applies here too. Also requires agent-harness-supplied session-structure signals LAIATH's engine doesn't have. |
| 25 | [Fathom: Per-Query Read Depth for Sparse Decoding over Offloaded KV Caches](https://huggingface.co/papers/2609.17652) | HF Daily Papers | **Discarded (no feature-need)** | — | — | — | — | Explicitly "not faster" when the index is GPU-memory-resident (its own abstract/§7/Table 1); its entire payoff requires a PCIe-separated host-memory KV/index tier scanned every decode step, a workload and a hardware topology (GPU-vs-host-over-PCIe) LAIATH's Arc UMA target does not have — `sparse-attention` is registry `proposed` with no code, and LAIATH's actual offload design never scans a resident host copy. |
| 26 | [SPIN: Shadow Predictive Indexer for Sparse Attention](https://arxiv.org/abs/2610.09025) | arXiv | **Discarded (mechanism mismatch)** | — | — | — | — | Optimizes the indexer of DeepSeek Sparse Attention (DSA) specifically — a trained, architecture-level component used only by DeepSeek-V4/GLM-5.2/MiniMax-M3/LongCat-2.0, none of which LAIATH serves (`Qwen35Moe`/`Qwen35Dense`/`Gemma4` only). `laiath-cache/src/triattention/scoring.rs` confirmed TriAttention's scorer is a training-free frequency-domain RoPE-offset heuristic, mechanistically unrelated to DSA's trained per-head indexer — SPIN's general insight (temporally-predictable importance scoring can skip most per-step scoring passes) is adjacent to the open cost question of the integration decision but the paper never tests that generalization, so applying it would be porting an inferred idea, not the paper's verified contribution. |
| 27 | [~~AdaSpark: Adaptive DSpark with Online Learning for Tree Verification and N-gram Fill~~](https://arxiv.org/abs/2610.05774) | arXiv | **Discarded (no feature-need)** | — | — | — | — | **Corrected** (user challenge after initial read): no name collision (AdaSpark genuinely targets LAIATH's own DSpark lineage, confirmed against ADR-008), but the first-pass claim that LAIATH's verify width is static was wrong. LAIATH's own DSpark already ships exactly this mechanism — `laiath-engine-base/src/spec_decode/dspark.rs`'s opt-in `confidence_threshold`-gated dynamic verify-width truncation (`chosen_len`/`chosen_widths`, confidence head reads per-step survival and truncates the draft early once survival drops below threshold) — landed as a fix. It is disabled by default: the code comment states that with `confidence_threshold: None` (the default), `chosen_len` is unconditionally `block_size`, "so running it would be pure wasted latency," consistent with the user's own observation that verify-width choice has negligible performance impact in LAIATH's regime. AdaSpark's entire value proposition (online-learned width scheduling beats a fixed width) is the thing LAIATH already built, evaluated, and found not worth enabling by default — Step 0 fails: there is no open gap here, and the existing internal evidence point the opposite direction from the paper's premise. |
| 28 | [Disaggregated Quantization: Specializing LLM Prefill and Decode](https://huggingface.co/papers/2609.26333) | HF Daily Papers | **Discarded (no feature-need)** | — | — | — | — | LAIATH's decode path already takes bf16 activations against quantized weights (no activation-quantization step to remove, unlike DQ's format-disaggregation premise); DQ's accuracy-recovery claims are demonstrated at extreme low-bit (IQ1_S/IQ2_XXS, 1-3 bit) against LAIATH's actual ≥4-bit production regime (Q4_K_M/Q5_K_M/Q8_0); its compute-native prefill format is NVFP4 (NVIDIA Tensor-Core-specific); and producing its "prefiller" checkpoint needs quantization-aware distillation against the frozen target model, a training-pipeline capability LAIATH doesn't have for target-model backbones (only for its own small draft models). |
| 29 | [SpectralShift: Effective Context Window Extension of Gated DeltaNet via Spectral Reparameterization](https://huggingface.co/papers/2609.14320) | HF Daily Papers | **Discarded (no feature-need)** | — | — | — | — | A continued-pretraining technique (custom alpha-projection init + LR schedule applied *during further training* of GDN layers) — not applicable post-hoc to an already-trained checkpoint. LAIATH consumes Qwen-provided GDN checkpoints as-is with no continued-pretraining pipeline for target-model backbones, and no LAIATH doc reports an observed GDN long-context-retrieval quality problem at LAIATH's actual target lengths (WL-11: 120K+8K) that would independently motivate this regardless. |
| 30 | [APEX: Speculate smarter, not deeper](https://arxiv.org/abs/2610.07780) | arXiv | **Fit-Checked: Partial** | Medium | Medium | High | Medium | Feature-need real and independently documented: `dflash-speculative-decoding.md` §1.3.2 ("Why block_size = 16") shows the original DFlash (Qwen3-8B) made a one-time, hand-calibrated fixed-depth tradeoff — exactly what APEX's learned per-block depth controller targets. **Corrected block-size citation** (user challenge): the figure "16" is DFlash v1 (Qwen3-8B) specifically, not DFlash2 — LAIATH's actual Qwen3.8-27B DFlash2 uses `block_size=8` (verify width 8, 7 draft positions; ADR-009 A14, `dflash.block_size=8` from the target GGUF, `model.py:234-235`). Both numbers are architecturally fixed the same way — baked into the trained draft model's mask-token slot count — so the conclusion is unchanged, only the specific number: DFlash2 cannot vary depth per block without retraining the draft model itself, the same constraint that applies to DFlash v1 at its own fixed 16. Mechanism is pure control-plane software, no kernel dependency, genuinely hardware-agnostic. Marked Partial, not Yes: APEX's drafter set (EAGLE-3/n-gram/draft-model) doesn't match LAIATH's (DFlash/DFlash2/DSpark/MTP), so its router/survival model would need retraining from scratch on LAIATH's own traces, and APEX-Depth's core per-block-variable-depth mechanism is not applicable to any of LAIATH's fixed-width drafters without retraining them (MTP's flexibility separately unconfirmed). |
| 31 | [HLA: Expressive Hybrid Linear Attention via Chunk-Wise Dynamic Mixing](https://huggingface.co/papers/2610.05842) | HF Daily Papers | **Discarded (mechanism mismatch)** | — | — | — | — | States plainly it "requires only lightweight adaptation of a pretrained GDN-based model," evaluated under pretrained-adaptation/from-scratch training on Qwen3.5 — i.e. needs gradient-based fine-tuning to produce new GDN weights. LAIATH has no training/fine-tuning pipeline for served target models (Qwen3.6-35B-A3B, Qwen3.8-27B, Gemma4); no path exists to obtain an "HLA-adapted" checkpoint. Also no independent LAIATH-side evidence of the long-range-retrieval problem HLA motivates against (`gdn-hybrid`'s `known_gaps` only notes missing spec doc). |
