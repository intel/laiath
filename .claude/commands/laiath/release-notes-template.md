---
description: "Announcement markdown template for official LAIATH release highlights and throughput metrics."
---

# 🚀 LAIATH Release v1.0

We are incredibly thrilled to announce the official **v1.0.0** release of **LAIATH**. This marks the inaugural milestone of our deployment ecosystem.

Our mission is to build up a harness system to build up a high-performance heterogeneous inference engine that **extracts every ounce of potential from Intel hardware architecture**. In this initial release, hardware-software co-design delivers full-feature-stack inference for **{{MODEL_VALUE}}** within a strict client-class unified-memory budget at the long-context, two-session shape.

---

## 🚀 Highlights

- **2 × 32K parallel sessions on a client iGPU with {{MODEL_VALUE}}.** Two concurrent 32,768-token contexts complete end-to-end on **{{HW_VALUE}}** — a shape whose full-prefill memory target (**50.4 GiB**) is non-viable on the 28 GiB envelope without LAIATH's combined **Turbo Quantization + chunked-prefill scheduling**.
- **{{HEADLINE_BOOST_RATIO}}× end-to-end throughput from radix prefix sharing.** On {{TOKENS_PER_ARM}} tokens served per arm, the radix cache lifts end-to-end batch throughput from **{{MISS_ARM_BATCH_TPS}} tok/s** to **{{HIT_ARM_BATCH_TPS}} tok/s**.
- **Decode TPS achieves {{DECODE_SYSTEM_TPS}} tok/s system / {{DECODE_PER_SESSION_TPS}} tok/s per-session — {{TPS_ROOFLINE_MAX_PCT}}% of the @ 105 GB/s roofline** with MTP and continuous batching boost.

{{TC_RELEASE_HIGHLIGHTS}}

---

## 📊 The Headline Showcase: Validating Intel Platform Long-Context Inference Limits

| Property | Value |
|---|---|
| Core Model | {{MODEL_VALUE}} |
| Quantization | {{QUANT_VALUE}} |
| Hardware Environment | {{HW_VALUE}} |
| Memory Bandwidth | {{BW_VALUE}} |
| Extreme Workload Config | **2 Concurrent Sessions \| 32K Tokens Input (Long Context) \| 512 Tokens Output per session** |
| Feature Stack | {{ENABLED_FEATURES_LIST}} |
| End-to-end batch throughput | **{{HIT_ARM_BATCH_TPS}} tok/s** · **{{HIT_ARM_WALL_TIME}}** wall over {{TOKENS_PER_ARM}} tokens — **{{HEADLINE_BOOST_RATIO}}× / {{WALL_TIME_SAVED}} saved** vs no-cache baseline |
| Decode-system throughput (MTP-on) | **{{DECODE_SYSTEM_TPS}} tok/s system · {{DECODE_PER_SESSION_TPS}} tok/s per-session** → **{{TPS_ROOFLINE_MAX_PCT}}%** of the {{ROOFLINE_SYSTEM_TPS}} tok/s @ 105 GB/s MTP roofline |
| Per-session isolation | **{{PER_SESSION_ISOLATION}}** ({{PER_SESSION_TPS_RANGE}} tok/s) |

---

## 🔍 Architecture Deep Dive

The release stack composes five modules; each carries a measured contribution from the 2 × 32K parallel-sessions run.

### 1. ⚡ Turbo Quantization (TQ)

* **Mechanism** — Low-bit GEMM + KV-cache compression deeply tuned for Intel Xe2+ kernels and instruction sets; KV stored as 3-bit Lloyd-Max keys + 4-bit uniform values with per-vector (RMS, scale/zero) scales. Engaged via `--kv-cache-dtype turboquant_k3v4`.
* **Engine-verified contribution** — TQ K3V4 active on both arms (engine spawn log confirms the `--kv-cache-dtype turboquant_k3v4` flag). Per K3V4 effective compression (~1.78× — theoretical 2.286× derated for decompress-kernel overhead; see WL-12 roofline), per-session KV at ctx_max = 33,280 (MTP-enabled) compresses to **~380 MB effective**, co-resident with the Q4_K_M UD weights (**22.135 GB**) + Q4_0 MTP head (**0.477 GB**) inside unified memory. The 2 × 32K shape successfully held this profile end-to-end on both arms — the prerequisite that lets the rest of the feature stack co-execute.

### 2. 🎯 Radix Attention (Prefix KV Cache Reuse)

* **Mechanism** — A dynamic Radix Tree retains shared system instructions and prior prompts so concurrent sessions reuse prefill KV blocks without recomputation. Always enabled (paged KV is the sole backend).
* **Measured contribution** — On the 2 × 32K parallel-session shape with a 30,720-token shared prefix, the radix cache cuts end-to-end wall from **{{MISS_ARM_WALL_TIME}}** to **{{HIT_ARM_WALL_TIME}}** — a **{{HEADLINE_BOOST_RATIO}}× end-to-end speedup**.

### 3. 🏎 Continuous Batching & Chunked Prefill

* **Mechanism** — Long prefill requests are split into **T_chunk = 512** chunks and interleaved with decode tokens at the iteration level; continuous batching keeps both sessions advancing in lock-step.
* **Measured contribution** — Chunked prefill is the only viable scheduling mode at the 2 × 32K shape (full-prefill activation would breach the 28 GiB UMA budget — see Headline Showcase). Per-session isolation lands at **{{PER_SESSION_ISOLATION}}** ({{PER_SESSION_TPS_RANGE}} tok/s) — both sessions advance at near-equal rates under the scheduler.

### 4. 🔮 Speculative Decoding (MTP, k = 2)

* **Mechanism** — A 477 MB Multi-Token-Prediction draft head proposes k = 2 tokens per step; the base model verifies in a single fused forward pass; accepted drafts amortize per-step bandwidth cost across the run.
* **Measured contribution** — On this run, MTP drafted **{{MTP_DRAFTED}} tokens** with **{{MTP_ACCEPTED}} accepted** ({{MTP_ACCEPTANCE_RATE}}% acceptance rate), lifting decode throughput to **{{DECODE_SYSTEM_TPS}} tok/s system / {{DECODE_PER_SESSION_TPS}} tok/s per-session** — {{TPS_ROOFLINE_MAX_PCT}}% of the {{ROOFLINE_SYSTEM_TPS}} tok/s B=2 MTP-on roofline at 105 GB/s measured BW.

### 5. 🔧 Paged Unified-Memory KV Cache

* **Mechanism** — UMA-aware paged pool with block-level allocation, slot-pool indexing, and copy-on-write block sharing across sessions; the radix tree references physical KV blocks through this allocator rather than duplicating them.
* **Engine-verified contribution** — Engine spawned with `cushion = 3, num_slots = 8, MTP-enabled` per the spawn config; the resulting **{{PAGED_KV_POOL_GIB}} GiB** paged-KV-pool footprint at the 2 × 32K shape successfully held the full feature stack across **2 / 2 sessions completed on both arms** — the headroom that lets the other four modules co-run within the unified-memory budget.

---

## 🤖 Engineering Velocity: High-Efficiency Workflows Powered by Harness

During the development cycle of this version, we successfully built and deployed a novel AI-driven development workflow, leveraging the **Harness technology stack** to enable high-fidelity code evolution and kernel-level optimizations.

* **Fewer Iterations, Higher Quality** — Driven by Harness's **5-phase state-machine workflow (Brainstorm → Research → Implement → Check → Finish)** and specialized kernel-optimization skills, we enforced strict phase gates over agent planning, context retrieval, and code synthesis. This allowed the system to enable entirely new models and intricate inference features within extremely limited agent-interaction loops.
* **Best-Practice Showcase (long-context multi-session inference with full feature stack)** — When developing the long-context multi-session pipeline, the AI agent navigated the Harness workflow to deliver robust code synthesis and verification within minimal iterations. The resulting MTP decode batching achieved **{{TPS_ROOFLINE_MAX_PCT}}%** of the hardware's roofline performance bound at the 105 GB/s measured-bandwidth anchor.
* **Self-Auditing State Report** — A Doctor layer plus eight LLM-driven lenses plus a compiled CLI machine-verify the harness's own claims about the codebase every run, producing a public state report alongside the code — no manual claim curation. The audit substrate keeps the architectural record honest as the codebase moves.

---

## 🔬 What LAIATH is

{{WHAT_IT_IS}}

