# Assets: QSA portable-SYCL kernels (sparse paged attention + indexer selection)

Internal code, see `an internal-only file`
for the source repository and commit. Copied 2026-11-27. License: Apache-2.0 (SPDX header in each file).
The paths below are the paths in the source repository.

| File | Content |
|---|---|
| `csrc/qwen38/qsa_sycl.cpp` | all QSA SYCL kernels: 4-token key compression (`group_compress_v2`), token-split sparse paged attention (`token_split_attention_v3`, phase 0 + phase 1, plus the prefill QK-DPAS phase 0), indexer score + top-512 + expand (`select_paged_tokens_v2`) |
| `csrc/qwen38/qsa_sycl.h` | the three public entry points and their caller-owned scratch contracts |
| `vllm_xpu_kernels/qwen38_qsa.py` | the Python provider vLLM imports: capability attributes, per-stream scratch, the op names vLLM calls (`qsa_select_paged_tokens_v2`, `sparse_paged_attention_v2` / `_q6_v1` / `_q12_v1`, `sparse_attention_token_split_candidate_v3`, ...) |

Changes against the source:

- `qsa_sycl.cpp`: eight non-English comments (lines 288, 289, 325, 348, 369, 387, 1132, 1203) translated to English
  in place, one line for one line, so line numbers cited in the skills match the source. No code changed.
- `qsa_sycl.h`, `qwen38_qsa.py`: unchanged.

Not copied: `qsa_sycl_aux.{h,cpp}` (QKV / indexer norm+RoPE, INT4 indexer projection, fused
`q_norm_rope_select_v1`), `qsa_sycl_owner.{h,cpp}` (cache row stores), build files and tests. `qwen38_qsa.py` and
the `QWEN38_QSA_STANDALONE` block of `qsa_sycl.cpp` refer to them; this is reference code and is not built here.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
