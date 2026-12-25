# LLM Roofline Analyzer — Mandatory Report Structure & Core DO NOTs

Extracted from [`../skill.md`](../skill.md). Every report MUST follow `references/REPORT_TEMPLATE.md` and pass every guardrail below.

## Report Structure

**CRITICAL**: Report MUST follow the exact structure defined in `references/REPORT_TEMPLATE.md` with 100% consistency:
1. Same section order: Model Download Header → Executive Summary → Table of Contents → Sections 1–8 (`1. Model Architecture`, `2. Quantization Format`, `3. Memory Capacity`, `4. Memory Bandwidth`, `5. Compute Roofline`, `6. TTFT and TPS`, `7. Performance Summary`, `8. Deployment Recommendations`) → Appendices A–B → Conclusion
2. Same section & subsection numbering (`1.1`, `1.2`, `4.1.1`, `4.1.2`, etc.)
3. Same table formats (Configuration, Performance Summary with `100% Roofline | Penalized (tier) | Target | Bottleneck`, Key Bottlenecks, etc.)
4. Explicit component breakdowns (no simplified linear formulas), ASCII architecture diagrams, and formula blocks with actual values substituted

### 1. Executive Summary (Written LAST, Placed FIRST)

Include:
- Header with `**Model**`, `**Model Download**`, `**GGUF File**`, `**Base Model**`, `**Hardware**`, `**Workload**`, `**Quantization**`, `**Date**`, `**Analysis ID**`
- `### [AI-PARSABLE] Configuration Snapshot` YAML (`model`, `hardware`, `workload`, `constraints`) + `### Configuration Table`
- `### [AI-PARSABLE] Performance Metrics` YAML (`ttft_seconds`, `tps_tokens_per_second`, `total_e2e_seconds`, `bottleneck_primary`, `bottleneck_type`) + `### Performance Summary`
- `### [AI-PARSABLE] Bottleneck Analysis` YAML + `### Key Bottlenecks (Ranked by E2E %)`
- `### [AI-PARSABLE] Optimization Roadmap` YAML (`critical_path`, `quick_wins`, `long_term`)
- `### Client Device Selling Points (Key Highlights)` (7 numbered points with absolute numbers, multipliers, use cases, and impact statements: Memory Democratization, Context Extension, Multi-Session Concurrency, Throughput Gains, Quality Preservation, Latency Characteristics, Production Readiness — adapted to MTP/Multimodal/Quantization/KV-compression as appropriate)
- `### Quality/Performance Tradeoff` (when mixed quantization is used vs uniform Q4_K baseline)

### 2–4. Model Architecture, Quantization Format (Appendix A), Detailed Calculations (Appendix B)

- Include ASCII data-flow diagram, layer-by-layer quantization table (`Layer Component | Quantization | Bytes/Weight | Shape | Total Size | Rationale`), both decimal GB and binary GiB model sizes, and quantization rationale.
- Appendix A: complete per-tensor quantization table from `parse_gguf.py`.
- Appendix B: step-by-step memory capacity, bandwidth budget, expert union, TTFT/TPS, offloading, and state frequency derivations.

### 6. MTP / Speculative Decoding Enhanced Methodology

- **6.1 Expert Union Birthday Problem**: `E_union(N) = num_experts × (1 - ((num_experts - top_k) / num_experts)^N) + 1_shared`. Verify BW scales with `E_union(N)`.
- **6.2 Cascading Acceptance Rates**: `E[accepted] = 1 + α₁ + α₁α₂ + ...` (never flat `α`).
- **6.3 Optimal N & Batched MTP (`B` sessions, `k` draft tokens)**:
  - Weights load **once** per pass and amortize across `B`; KV/state/activations scale linearly with `B`; MoE experts scale via `E_union(B × (k+1))` on verify and `E_union(B)` on MoE draft.
  - **6.3.1 KV-cache per-step bytes — verify vs draft (CRITICAL)**:
    - `verify_kv_per_session` reads the **base model's full FA-layer KV cache once per round** (NOT `(k+1)×`!).
    - `draft_kv_per_session` reads **only the draft head's own FA-layer KV** (`num_FA_layers_draft`, e.g. `1/10` of base KV when `FROZEN_KV` is used — NOT the full base KV!).
    - Net per-round MTP KV cost: `(1 + k × layers_draft / layers_base) × B × base_kv`.

---

## Critical "DO NOT" List

- **DO NOT mark bandwidth components as "TBD" and continue calculations** — calculate ALL components (Attention, MoE/FFN, LM head, F32 Router, KV cache across ALL FA + SW layer types, State, and Prefill-only Embedding) before summing, or STOP and ask user.
- **DO NOT assume quantization from filename** — always download first 100 MB of GGUF and run `scripts/parse_gguf.py`.
- **DO NOT use full model size for decode bandwidth** — MoE decode loads only `top_k` active experts (+ shared), not all experts.
- **DO NOT ignore expert union during prefill** — prefill loads `E_union(T)` experts (birthday problem).
- **DO NOT use inconsistent baselines** — a "uniform Q4_K" baseline must also use Q4_K for LM head, not FP32.
- **DO NOT mix TTFT and TPS calculations** — `TTFT = prefill + first_decode`; `TPS = (output_tokens - 1) / remaining_decode_time`.
- **DO NOT materialize attention scores in memory** — fused SDPA keeps scores in SRAM/L1.
- **DO NOT multiply activations by `num_layers` within a block-type** — count one pool per distinct block-type (`FA`, `GDN`, `MoE`), shared sequentially across layers of that type.
- **DO NOT use wrong state formula** — `state = num_key_heads × key_head_dim × value_head_dim` (plus `conv1d` state in GDN slot pool), and ALWAYS show the substituted formula in the report.
- **DO NOT forget state bandwidth in decode** — linear attention state is read/written per token (`/ save_frequency`).
- **DO NOT assume 3-tier memory (GPU → RAM → NVMe)** — use 2-tier GPU ↔ NVMe (`7 GB/s` Gen4 default unless specified).
- **DO NOT start report layout with detailed calculations** or **deviate from `REPORT_TEMPLATE.md`** — write calculations first, then populate Executive Summary at top so every summary number matches §3/§4/§6/§7 identically.
- **DO NOT omit quantization rationale**, **skip capacity validation**, or **skip offloading analysis when memory is insufficient**.
- **DO NOT assume prefill is always compute-bound** — check per-kernel `AI` vs `ridge` (`MoE` expert GEMMs stay memory-bound; Q8_0 projections and SDP become compute-bound).
- **DO NOT use simplified linear bandwidth formulas (`A + B×C`)** that hide component breakdowns, or use wrong output token counts (`1000` instead of `1024`).
- **DO NOT proceed with a fallback/similar model when `config.json` fetch fails**, **analyze without visiting the HuggingFace model card + downloading fresh `config.json`**, **use existing project reports as architecture/quantization truth**, **analyze unrequested models**, **invent techniques not in the paper**, or **start calculations before confirming workload parameters with the user**.
- **DO NOT analyze speculative decoding without inspecting BOTH base and draft model cards + configs**.
- **DO NOT include the embedding matrix in per-token decode bandwidth** (storage + prefill BW yes; decode BW is a single-row lookup ≈ 2–4 KB).
- **DO NOT confuse model storage with per-token decode bandwidth**, and **DO NOT fix one component number without cascading through all 9 downstream tables/metrics** (verify zero stale values remain).
