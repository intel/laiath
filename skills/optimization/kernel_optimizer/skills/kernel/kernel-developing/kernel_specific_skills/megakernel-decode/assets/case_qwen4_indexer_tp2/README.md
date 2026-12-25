# Qwen4 indexer (QSA) decode megakernel, TP2 on 2 × B70 (assets)

Analysis, numbers, attempt log: [`../../references/case-qwen4-indexer-tp2-b70.md`](../../references/case-qwen4-indexer-tp2-b70.md).

Base code (public): vllm-project/vllm-xpu-kernels#755, head
[`2623528`](https://github.com/vllm-project/vllm-xpu-kernels/tree/26235283c1148e65dd3a0d860d8b6a0a6fa9dacf/csrc/xpu/qwen4_mono),
directory `csrc/xpu/qwen4_mono` (the model side is vllm-project/vllm#72307). It is not copied here.

| file | what |
|---|---|
| `qwen4_mono_indexer_opt.patch` | the optimized kernels as a patch against `2623528` (`git apply` from the repository root). Adds the WG-specialized `Spec` / `SpecLong` front kernel (P role = hC + projection, I role = indexer), the `K3` back half, `sparse_wg_m1.h` (sparse attention tiles + merge), `select_dist.h` (distributed top-k for long context) and every `Q4_*` experiment knob named in the case file. Knobs default to off; the best configuration is `flags_qsa.txt` |
| `flags_qsa.txt` | the best 32K QSA flags. Long context adds `-DQ4_SPEC_LONG` (and optionally `EXTRA10=-DQ4_SCHED_FENCE36`) |
| `build_split2.sh` | builds the patched sources as a torch extension, one object per translation unit, with the long-context kernel in its own `<out>_long.so` (separate device modules) |
| `select_bench/` | single-card bench of the one-row long-context select: 32 persistent WGs, real grid barrier, scores L2-resident. `VAR=0` one-WG radix select, `VAR=1` distributed select, `VAR=2` barrier floor, `VAR=3` 32K redundant select. `dist 8` = correctness sweep over 8 score distributions |
| `tools/zebin_modules.py` | lists the device modules (embedded zebin ELFs, zstd-compressed images too) of any host `.so` and the kernels inside each: shows which kernels IGC compiles together |

Build (oneAPI 2026.1 DPC++, torch 2.15 xpu; resolve the torch dir **before** sourcing the compiler env):

```bash
git -C vllm-xpu-kernels checkout 26235283c1148e65dd3a0d860d8b6a0a6fa9dacf
git -C vllm-xpu-kernels apply $PWD/qwen4_mono_indexer_opt.patch
export TORCH_DIR=$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")
source /opt/intel/oneapi/compiler/2026.1/env/vars.sh
S=vllm-xpu-kernels/csrc/xpu/qwen4_mono
EXTRA="$(cat flags_qsa.txt) -DQ4_SPEC_LONG" EXTRA10="-DQ4_SCHED_FENCE36" ./build_split2.sh $S $PWD/libq4.so
SRCDIR=$S select_bench/build.sh v1 -DVAR=1 && select_bench/run.sh 32768 0 8 20 -- v1
python3 tools/zebin_modules.py libq4.so
```

Checked 2026-12-14 (CPU only): the patch applies cleanly to `2623528`; `build_split2.sh` with the flags
above builds both libraries, and `libq4_long.so` is byte-identical to the library measured as "FENCE36" in
the case file; `select_bench` builds with `-DVAR=1`. The layer timings in the case file came from a TP2
torch harness (graph replay, interleaved A/B) that is not included: it needs the model's dummy weights and
the IPC mailbox setup of the vLLM integration.

Fixed 2026-12-15: the fast-path wait targets counted every launch, so a one-row step after a multi-row
step hung (see "Wait targets" in the case file). The patch now counts fast-path calls in `co_launches` /
`co_dist_launches`. Checked on 2 × B70 with the layer harness: 8 rows → 1 row passes (the previous patch
fails with health `0x170`), and the one-row 32K / 256K outputs and selections are bit-identical to the
previous patch.

Source: written 2026-12-10/11 on top of the public PR code (Apache-2.0, like the base). Changes when copied
here: the patch paths were rewritten from `src/` to `csrc/xpu/qwen4_mono/`; the build scripts lost local
paths (`TORCH_DIR`, `CSRC`, `SRCDIR` instead) and the bench build gained `-DQ4_SPEC_LONG` (needed by
`select_dist.h`).
