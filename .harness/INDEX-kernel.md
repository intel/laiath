# .harness Kernel Skill Index

> Kernel (SYCL-ESIMD) skill manifests for Intel Xe2/Xe3 GPU development.
> **Entry point (human-readable):** `skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/SKILL.md`
> The YAML column is the authoritative pointer; open the yaml for
> `name`, `scope`, `prerequisites`, `tags`, and the `source:` SKILL.md.
> Loaded ONLY by the `kernel-design-impl` agent (SYCL kernel design/impl).
> Cross-index: a Linux xe GPU page fault / TDR (journal `Faulted Address`, CAT error, GPU reset) uses S-610
> `xe-gpu-fault` from `INDEX.md` (`skills/debug/xe_gpu_fault/SKILL.md`).

**Total: 53 skills, 3 categories**

## kernel-basic (9)

| ID | Name | YAML |
|----|------|------|
| S-101 | kernel-basic-index | .harness/skills/definitions/kernel-basic/kernel-basic-index.yaml |
| S-102 | esimd-lsc-2d-gather-scatter | .harness/skills/definitions/kernel-basic/esimd-lsc-2d-gather-scatter.yaml |
| S-103 | esimd-lsc-slm | .harness/skills/definitions/kernel-basic/esimd-lsc-slm.yaml |
| S-104 | intel-esimd-base | .harness/skills/definitions/kernel-basic/intel-esimd-base.yaml |
| S-105 | intel-esimd-fuse | .harness/skills/definitions/kernel-basic/intel-esimd-fuse.yaml |
| S-106 | intel-gpu-hw-info | .harness/skills/definitions/kernel-basic/intel-gpu-hw-info.yaml |
| S-107 | intel-gpu-kernel-opt | .harness/skills/definitions/kernel-basic/intel-gpu-kernel-opt.yaml |
| S-108 | xe2-dpas-patterns | .harness/skills/definitions/kernel-basic/xe2-dpas-patterns.yaml |
| S-109 | xe2-nbarrier-pipelining | .harness/skills/definitions/kernel-basic/xe2-nbarrier-pipelining.yaml |

## kernel-specific (35)

| ID | Name | YAML |
|----|------|------|
| S-201 | kernel-specific-index | .harness/skills/definitions/kernel-specific/kernel-specific-index.yaml |
| S-202 | gemv-gguf-quant | .harness/skills/definitions/kernel-specific/gemv-gguf-quant.yaml |
| S-203 | infllmv2-sparse-attention | .harness/skills/definitions/kernel-specific/infllmv2-sparse-attention.yaml |
| S-204 | decode-pattern | .harness/skills/definitions/kernel-specific/decode-pattern.yaml |
| S-205 | decode-sparse-sdp | .harness/skills/definitions/kernel-specific/decode-sparse-sdp.yaml |
| S-206 | gpu-hw-info | .harness/skills/definitions/kernel-specific/gpu-hw-info.yaml |
| S-207 | kernel-build | .harness/skills/definitions/kernel-specific/kernel-build.yaml |
| S-208 | prefill-pattern | .harness/skills/definitions/kernel-specific/prefill-pattern.yaml |
| S-209 | prefill-sparse-sdp | .harness/skills/definitions/kernel-specific/prefill-sparse-sdp.yaml |
| S-211 | intel-esimd-gemv-fp16 | .harness/skills/definitions/kernel-specific/intel-esimd-gemv-fp16.yaml |
| S-212 | intel-esimd-gemv-w4a16 | .harness/skills/definitions/kernel-specific/intel-esimd-gemv-w4a16.yaml |
| S-213 | intel-esimd-kv-gemm | .harness/skills/definitions/kernel-specific/intel-esimd-kv-gemm.yaml |
| S-214 | intel-esimd-pooling | .harness/skills/definitions/kernel-specific/intel-esimd-pooling.yaml |
| S-215 | intel-esimd-qk-gemm-gqa | .harness/skills/definitions/kernel-specific/intel-esimd-qk-gemm-gqa.yaml |
| S-216 | intel-esimd-qk-gemm-softmax | .harness/skills/definitions/kernel-specific/intel-esimd-qk-gemm-softmax.yaml |
| S-217 | intel-esimd-qkv-gemm | .harness/skills/definitions/kernel-specific/intel-esimd-qkv-gemm.yaml |
| S-218 | intel-esimd-topk | .harness/skills/definitions/kernel-specific/intel-esimd-topk.yaml |
| S-219 | intel-esimd-topk-runtime | .harness/skills/definitions/kernel-specific/intel-esimd-topk-runtime.yaml |
| S-220 | intel-esimd-topk-softmax | .harness/skills/definitions/kernel-specific/intel-esimd-topk-softmax.yaml |
| S-221 | moe-kernels | .harness/skills/definitions/kernel-specific/moe-kernels.yaml |
| S-222 | moe-decode | .harness/skills/definitions/kernel-specific/moe-decode.yaml |
| S-223 | moe-prefill | .harness/skills/definitions/kernel-specific/moe-prefill.yaml |
| S-224 | moe-routing | .harness/skills/definitions/kernel-specific/moe-routing.yaml |
| S-225 | vllm-integration | .harness/skills/definitions/kernel-specific/vllm-integration.yaml |
| S-226 | onednn-fp8-gemm | .harness/skills/definitions/kernel-specific/onednn-fp8-gemm.yaml |
| S-227 | xe2-esimd-gemm | .harness/skills/definitions/kernel-specific/xe2-esimd-gemm.yaml |
| S-228 | xe2-esimd-gemv | .harness/skills/definitions/kernel-specific/xe2-esimd-gemv.yaml |
| S-229 | xe2-linear-attention | .harness/skills/definitions/kernel-specific/xe2-linear-attention.yaml |
| S-230 | xe2-sdp-bf16 | .harness/skills/definitions/kernel-specific/xe2-sdp-bf16.yaml |
| S-231 | xe2-sdp-hd256 | .harness/skills/definitions/kernel-specific/xe2-sdp-hd256.yaml |
| S-232 | xe2-sdp-kernels | .harness/skills/definitions/kernel-specific/xe2-sdp-kernels.yaml |
| S-233 | xe2-sdp-sparse-mask | .harness/skills/definitions/kernel-specific/xe2-sdp-sparse-mask.yaml |
| S-234 | xe3-esimd-kernels | .harness/skills/definitions/kernel-specific/xe3-esimd-kernels.yaml |
| S-235 | xe3-onednn-fp16-gemm | .harness/skills/definitions/kernel-specific/xe3-onednn-fp16-gemm.yaml |
| S-236 | xe3-onednn-fp8-gemm | .harness/skills/definitions/kernel-specific/xe3-onednn-fp8-gemm.yaml |

## kernel-toolchain (9)

| ID | Name | YAML |
|----|------|------|
| S-301 | kernel-toolchain-index | .harness/skills/definitions/kernel-toolchain/kernel-toolchain-index.yaml |
| S-302 | esimd-kernel-testing | .harness/skills/definitions/kernel-toolchain/esimd-kernel-testing.yaml |
| S-303 | intel-gpu-vtune-profiling | .harness/skills/definitions/kernel-toolchain/intel-gpu-vtune-profiling.yaml |
| S-304 | kernel_xpu_integration | .harness/skills/definitions/kernel-toolchain/kernel_xpu_integration.yaml |
| S-305 | kernel_xpu_integration_linux | .harness/skills/definitions/kernel-toolchain/kernel_xpu_integration_linux.yaml |
| S-306 | sycl-esimd-build | .harness/skills/definitions/kernel-toolchain/sycl-esimd-build.yaml |
| S-307 | vllm-xpu-bmg-setup | .harness/skills/definitions/kernel-toolchain/vllm-xpu-bmg-setup.yaml |
| S-309 | xpu-sycl-esimd-integration | .harness/skills/definitions/kernel-toolchain/xpu-sycl-esimd-integration.yaml |
| S-310 | kernel-validation | .harness/skills/definitions/kernel-toolchain/kernel-validation.yaml |

