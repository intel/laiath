# Scoring semantics catalog — background

Extracted from `SKILL.md` for `kernel-specific-skills` (full text, unchanged; the catalog table stays in `SKILL.md`, Fusion Components).

A scoring function's *semantics* — not just its math — decide what the kernel
can and cannot fuse. New algorithms keep arriving with new scorers (latest
example: the stateless ReLU-sum "lightning indexer" of the DSA family, shipped
2026-08 in Qwen3.8-Flash-Next QSA: 4-head MQA, d=128, mean-pooled 4-token K
blocks, top-512 blocks = 2048-token budget per query). When a new scorer
appears, add a row here and reuse the engineering skills — the "what" belongs
to the Definition + reference test (see `extract-kernel-definitions`); only
this catalog records how semantics map to kernel freedom. Worked examples:
InfLLMv2 (softmax row), QSA (ReLU-sum row). For how a per-query token set then
becomes an executed kernel on Xe2/Xe3 (mem-bound analysis, union gating, DPAS
layout for the GQA group), see `dsa-qsa-sparse-attention`.
