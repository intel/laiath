# Third-party notices

This directory contains files that are copied or derived from the projects
below. Each such file keeps its upstream license header; this page is the
index.

| Upstream | License | Files here |
|---|---|---|
| [intel/sycl-tla](https://github.com/intel/sycl-tla) | BSD-3-Clause | `skills/kernel/kernel-developing/kernel_specific_skills/sycl-tla-sdp-prefill/assets/overlay/flash_attention_v2/**` (`copy_block_slm.hpp`, `xe_fmha_fwd_*.hpp`, `xe_fmha_fwd_kernel.hpp`), `sycl-tla-quantized-gemv/assets/*` and `kernel_toolchain_skills/sycl-tla-build/assets/*` (`xe_mma_q4k_mainloop.hpp`, `q4k_gemm_cutlass_mainloop.cpp`, `q8_0_gemm_cutlass_mainloop.cpp`), `sycl-tla-dense-gemm/assets/gemm_fp16_bench.cpp` |
| [codeplaysoftware/cutlass-sycl](https://github.com/codeplaysoftware/cutlass-sycl) | BSD-3-Clause | `.../flash_attention_v2/collective/fmha_fusion.hpp`, and the Codeplay-copyrighted parts of `xe_mma_q4k_mainloop.hpp` and `gemm_fp16_bench.cpp` |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | Apache-2.0 | `skills/kernel/kernel-developing/kernel_specific_skills/moe-kernels/vllm-integration/assets/minicpm5_moe.py` (derived from vLLM, modified for LAIATH) |
| [vllm-project/vllm](https://github.com/vllm-project/vllm), [vllm-project/vllm-xpu-kernels](https://github.com/vllm-project/vllm-xpu-kernels) (via internal derivatives) | Apache-2.0 | internal-only mirror (repository-root `embargo/`): `skills/kernel/kernel-developing/kernel_specific_skills/megakernel-decode/assets/case3_exp35b_tp2_fp8/**` (copied 2026-12-02, model names renamed, otherwise unmodified; see its README) |
| [vllm-project/vllm-xpu-kernels](https://github.com/vllm-project/vllm-xpu-kernels) | Apache-2.0 | `skills/kernel/kernel-developing/kernel_specific_skills/sycl-persistent-decode-layer/assets/source/**` (reference snapshot of a downstream tree of this project; changed only line for line: comments translated, some identifiers renamed; the changes are stated in that directory's `README.md` so that cited line numbers stay valid), `kernel_basic_skills/hw-profile-and-asm-analysis/assets/isa-gates/*.py` (docstrings and messages translated) |
| [vllm-project/vllm-xpu-kernels](https://github.com/vllm-project/vllm-xpu-kernels) | Apache-2.0 | `skills/kernel/kernel-developing/kernel_specific_skills/megakernel-decode/assets/case_qwen4_indexer_tp2/qwen4_mono_indexer_opt.patch` (a patch against `csrc/xpu/qwen4_mono` at PR #755 head `2623528`: its context lines are upstream code, its added lines are new work under the same licence) and `select_bench/bench.cpp` there (builds against the patched upstream headers); see that directory's `README.md` |
| [sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) | Apache-2.0 | `skills/kernel/kernel-developing/kernel_specific_skills/megakernel-decode/assets/layout_b/layout_b_loads.hpp` (the Layout-B load helpers of `include/sgl_kernel/stage/xe20/xmx.hpp`, 2026-12-22; only those helpers and their builtin declarations, vector typedefs inlined; see that directory's `README.md`) |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (ggml) | MIT | `skills/kernel/kernel-developing/kernel_specific_skills/gemv-gguf-quant/iq2-xxs/assets/iq2_tables.h` (`iq2xxs_grid` table) |
| [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | MIT | `skills/kernel/kernel-developing/kernel_specific_skills/gla-gdn-linear-attention/references/` `triton_common_chunk_h.py`, `triton_gdn_chunk.py`, `triton_gdn_fused_recurrent.py`, `triton_gla_chunk.py`, `triton_gla_fused_recurrent.py` (reference copies of the upstream Triton kernels) |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | Apache-2.0 | `skills/kernel/kernel-developing/kernel_specific_skills/infllmv2-sparse-attention/kernel-build/assets/setup_sycl.py` (derived from SGLang) |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | Apache-2.0 | `skills/kernel/kernel-developing/kernel_specific_skills/infllmv2-sparse-attention/vllm-integration/assets/infllmv2_esimd_attn.py` (derived from vLLM) |
| [intel/ipex-llm](https://github.com/intel/ipex-llm) (BigDL) | Apache-2.0 | `skills/kernel/kernel-developing/kernel_toolchain_skills/kernel_xpu_integration/assets/onednn_fp8.cpp` (derived from BigDL) |

BSD-3-Clause: redistributions of source code retain the copyright notice, the
list of conditions and the disclaimer, which are in the header of each file
above.

MIT (ggml): the copyright notice and permission notice are in the header of
`iq2_tables.h`.

MIT (flash-linear-attention): the five reference files keep their upstream
copyright line; their headers do not carry the permission notice, so the
upstream licence (`LICENSE` of fla-org/flash-linear-attention) is reproduced here:

```
MIT License

Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Apache-2.0 (SGLang, BigDL, vLLM `infllmv2_esimd_attn.py`): each file keeps its
upstream copyright or SPDX header; the full licence text is at
https://www.apache.org/licenses/LICENSE-2.0. The SGLang and ipex-llm repositories
have a `LICENSE` and no root `NOTICE` file, so there is no NOTICE text to carry over.

Apache-2.0 (vLLM): `minicpm5_moe.py` is derived from vLLM and modified for
LAIATH; it carries a modified-file statement in its header (Apache-2.0
section 4(b)) and keeps the upstream SPDX/copyright line (section 4(c)). The
Apache-2.0 licence applies to the file; the full text is at
https://www.apache.org/licenses/LICENSE-2.0. Upstream NOTICE: the vLLM
repository root holds `LICENSE` and no `NOTICE` file (checked 2026-11-18:
https://raw.githubusercontent.com/vllm-project/vllm/main/NOTICE returns HTTP
404), so there is no NOTICE text to carry over.

Apache-2.0 (vllm-xpu-kernels): the snapshot files keep their SPDX line where the originals had
one; the modified-file statement (section 4(b)) is the directory `README.md` rather than a per-file
header, because a header would shift the line numbers the skills cite. The upstream repository
has a `LICENSE` and no `NOTICE` file (checked 2026-11-24:
https://raw.githubusercontent.com/vllm-project/vllm-xpu-kernels/main/NOTICE returns HTTP 404), so
there is no NOTICE text to carry over.

A Protex scan also reports low-percentage (2-11%) matches against other
projects (MNN, intel-xpu-backend-for-triton, @sphereon/gx-agent-cli). These are
generic C++/Python fragments, not copied code, and need no notice.

HabanaAI vllm-fork (https://github.com/HabanaAI/vllm-fork) is Apache-2.0.
Files derived from it keep its notice and carry a modified-file statement.
No file in this tree has been identified as derived from it; `minicpm5_moe.py`
is the only file this page names as derived from vLLM. HabanaAI NOTICE: the
default branch `habana_main` has no `NOTICE` file at the root (checked
2026-11-18: https://raw.githubusercontent.com/HabanaAI/vllm-fork/habana_main/NOTICE
returns HTTP 404).
