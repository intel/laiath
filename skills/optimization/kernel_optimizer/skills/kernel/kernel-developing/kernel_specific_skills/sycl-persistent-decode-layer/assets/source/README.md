# Source snapshot for the second megakernel family (reference only)

The skills `sycl-persistent-decode-layer`, `sycl-persistent-decode-multirow-mtp`,
`sycl-cooperative-multistage-fusion`, `sycl-moe-decode-fused`, `sycl-small-m-gemv`,
`kernel_basic_skills/sycl-simt-codegen`, `kernel_toolchain_skills/sycl-simt-build-and-integration`
and `megakernel-decode/references/case-qwen38-tp4-int4-awq.md` cite code by `path:line`. That code
lives in a downstream tree of vllm-xpu-kernels that is not public, so the cited files are copied
here with the same `csrc/...` paths. Code that is public is linked to its public permalink
instead and is not copied.

| files | snapshot of |
|---|---|
| `csrc/qwen38/mono_{ipc,ar_down_prefetch,inflight_qkv,inflight_up,fast_q4,cache_preflight,awq_down_metadata,layer_tail}.h` | the release that added AWQ group32 (2026-11-19); the version described in `case-qwen38-tp4-int4-awq.md` |
| every other file | the release that added the Qwen3.8 mono decode and bounded-MTP kernels (2026-11-10); matches the `path:line` references written 2026-11-09 … 11-16 (the cited files did not change between 2026-10-30 and that release, except `candidate_sycl.cpp`, added there) |

- License: Apache-2.0, as the vllm-xpu-kernels tree they come from (files keep their SPDX line
  where they had one).
- Changes from the originals: Chinese comments translated to English **line for line**, so every
  line number cited in the skills still points at the same code. Nothing else was changed.
- Not buildable on its own: these are excerpts of a PyTorch extension (ATen, the repository's
  CMake build, other headers of the tree). Read them as the reference implementation behind the
  skills' rules; build and run from the original repository.
