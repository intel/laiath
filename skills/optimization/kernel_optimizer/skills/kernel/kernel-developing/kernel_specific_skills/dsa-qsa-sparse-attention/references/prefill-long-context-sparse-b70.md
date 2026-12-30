# QSA prefill at long context (31K prompt): sparse FA over the selected union, DPAS indexer score

Evidence grade **O** (one model, one card type). Qwen4-35B-A3B (QSA layers: 16 q heads / 2 KV heads, HD 256, top-512
over 4-token groups), prompt 30,876 tokens in 4096-row chunks, Arc Pro B70 on two boxes (local: driver 25.44; "59": driver 25.48), 2026-12-23. Companion of
[`prefill-short-context-paged-b70.md`](prefill-short-context-paged-b70.md) (4K prompt, selection ≈ whole prefix,
masked dense tiles). Code: LAIATH `sdp_q4m_fa_prefill_lgrf.cpp` (sparse path) and
`esimd_attention_qwen4exp_indexer.cpp` (`laiath_qwen4exp_idx_score4_m`), from the LAIATH Qwen4 DFlash2 round-2
integration PR; switches `LAIATH_Q4M_FA_SPARSE=1`, `LAIATH_Q4M_IDX_DPAS=32` (default off there).

## 1. Measure the selection before choosing a form

| measurement (31K prompt, real selections) | value |
|---|---|
| (128-row WG, 128-cell chunk) pairs with at least one selected cell | 99.7% -> skipping empty tiles of the masked kernel is useless |
| union of selected 4-cell groups / causal groups, by query tile height 128 / 64 / 32 / 16 rows | 0.75 / 0.64 / 0.53 / 0.42 (0.30 at 28K) |
| per-row selection density | 0.07-0.25 |

So the work saved needs **small query tiles** (Form B of SKILL.md §3, the q-block union): one tile = 16 tokens x
the 8 q heads of one KV head (GQA group on M, SKILL.md §5), visiting only the union of the 16 rows' selected groups.

## 2. Sparse FA kernel: first form was gather-bound, the fix was in the load shape

| step | per layer (28 real masks of layer 0) | stall (real, p0 = 28672) |
|---|---|---|
| masked dense (baseline) | 119.8 ms | Active 50 / SBID 24 / Send 15 |
| sparse, 4-row group loads with NBlocks = 2 | 61.5 ms; slower than masked when the union > 73% | Active 44 / **SBID 49** / Dist 5 |
| sparse NB1: NBlocks = 1 4x16 loads, a fresh payload per load, landing in place | **47.0 ms**; <= masked at every position | Active 59 / SBID 15 / Send 16 |

- Cause found by mapping the top stall IPs to ISA (`kernel_basic_skills/hw-profile-and-asm-analysis`): the
  NBlocks = 2 small-height 2D loads landed in one temp register and were copied into the K/V tile, and the scalar
  payload `set_y` reused one payload, so the gathers serialized. Limits of 2D block loads:
  `kernel_basic_skills/esimd-lsc-2d-gather-scatter` (Width x NBlocks <= 32 words, H <= 32).
- After NB1 a visited cell costs the same as a masked dense cell (28672: 2.825 ms at union 28.5% vs masked
  9.85 ms). Bitwise equal to the first sparse form in all 56 cases.
- Tried, not kept: 16-row loads for consecutive selected quads with a branch per load (bitwise, +10..20% slower).
- e2e prefill (59, 2nd request): 4575-4588 -> 3964-3969 ms (-13.5%); local -14.2%.

## 3. Indexer score on DPAS without downcast

The XVE score kernel was issue-bound (XVE 85% active, ALU0/1 39/63%, top stall Active 87%); at 31K the score took
330-336 ms per prefill (10 QSA layers) and the top-512 select 79-81 ms.

DPAS form (pattern 3 of `kernel_basic_skills/dpas-operand-patterns`): the f32 q is split into bf16 terms with exact
residuals, `hi = RNE(q)`, `lo = RNE(q - hi)` [, `lo2 = RNE(q - hi - lo)`]; the bf16 keys are exact; DPAS accumulates in
f32; ReLU and head sum keep the XVE order. Remaining error after the split: <= 2^-17 |q| (2 terms) or 2^-25 |q|
(3 terms). No operand is rounded below its stored precision.

| variant | score ms per prefill (x10 layers) | max error vs f64 (rel. to row max) | real-data top-512 rows differing from XVE |
|---|---|---|---|
| XVE score | 330-336 | 1.5e-7 | - |
| XVE bitwise rewrite (`score3`) | 424 (+28%) | same bits | 0 (dropped: slower) |
| DPAS 2-term | 33-36 | 3.1e-6 | 295 of 288K (0.10%) |
| DPAS 3-term (v31 / v32) | 54 / 46 | 1.8e-7 | 40 of 288K (0.014%) |

- Every differing row flips one group that is an **exact tie** of the XVE score at the 512th place (relative gap 0).
  Greedy 1024-token text with the 3-term form equals the base; the 2-term form diverged at char 4296.
- First DPAS build spilled 3840 B; loading and splitting q one head at a time removed it (spill 0).
- After: XVE 53% / XMX 20%, LSC 4.3 TB/s at 96% hit, top stalls SBID 23 / Send 10: now bound by the key gathers.
  Next lever: 2D transposed page-block key loads (estimate -15 ms); select2 (~88 ms) via an SLM bitonic or a fused
  score top-512 (`qsa-indexer-selection`).
- e2e prefill (local): -298..-313 ms on top of the sparse FA.

## 4. Numerics and acceptance of both changes

- Sparse FA: deterministic run to run; f32 error vs f64 equal to the masked kernel's; rel_l2 sparse vs masked
  3e-5..4e-4. Not bitwise vs masked, so the greedy text can change at near-ties: on the 31K prompt the first
  differing token had top-2 probabilities 0.516 / 0.484 (margin 0.064 nats; common-prefix mean |d logprob| 0.0019).
- In speculative decode a changed continuation changes the acceptance length too. Over 5 prompts of ~31K tokens
  the prefill set moved decode acceptance by +1.2 / +7.8 / -2.6 / +0.6 / -2.7%: prompt luck, both signs, at equal
  ms per round. Judge such changes on several prompts (see `kernel_basic_skills/hw-profile-and-asm-analysis/
  references/serving-step-measurement-traps.md` §4), never on one long greedy text.
