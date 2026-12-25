# sycl-tla SDP Prefill — Queue Fidelity, Causal Recipe, Extensions, Build & Perf

Extracted from `SKILL.md` for `sycl-tla-sdp-prefill`.

## 4. Launch, queue and device fidelity (read this, it cost a week)

`launch<Kernel, 256>(params, q)` submits on the queue you pass it. Inside a golden-ULT
`kernel_slot`, pass the framework's `q`, the same rule as `sycl-tla-build`'s "MANDATORY: pass
the framework queue". In a torch op, take the queue **of the tensor's device**:

```cpp
c10::DeviceGuard guard(q.device());
auto& queue = c10::xpu::getCurrentXPUStream(q.device().index()).queue();
```

llm-scaler's original wrapper calls `at::xpu::getCurrentXPUStream()` with no index and no
guard. With tensors on `xpu:1` and the current device still 0, the kernel is submitted to
device 0's queue. It still runs and **still passes correctness**, but it is **16-22x slower**
(2.2-2.9 s instead of 130 ms). That produced a false "3% of roofline" investigation. Any
multi-GPU caller hits this.

## 5. Causal

The kernel stops each subgroup's KV loop at the diagonal
(`k_blocks = ceil((q_row0 + rows)/KV_TILE)`), so fully masked blocks are never loaded, and only
the diagonal block(s) apply the `col > row` mask. Enable it with the `causal` argument.

**Accepted recipe (fp32, D128 L=63699 unlocked): 75.6 ms / 69.8% → 68.5 ms / 81.0%.**

| Step (cumulative) | Per-clock @1800 MHz lock | Why |
|---|---:|---|
| omni causal as-is (default order) | ~70% | — |
| + heaviest-first *within* each head (`X_CAUSAL_ORDER=1`) | 72.0% | removes a 3.8% tail; the greedy-dispatch simulation confirms 1.001x makespan. Interleaving heads instead multiplies the K/V working set by 7 and gives nothing |
| + compile-time D loop (`X_D_UNROLL`) | 76.5% | the causal instantiation's schedule was the problem (see below) |
| + stages 1 (`X_C_STAGES=1`) | 79.1% | |
| + MMA_K 16 (`X_C_MMA_K=16`) | 79.4% | |
| + WG-uniform bound (`X_CAUSAL_WG_UNIFORM=1`) | ~81% | |

How the loss was found (reusable method):
- Compare against *equal-work non-causal*: Lq=L, Lkv=L/2 has the same FLOPs and tile count
  with equal-length tiles (83.8%).
- Then a timing-only "fake triangular" build, with non-causal code but triangular loop bounds
  (79.1%).
- Then a causal build with a full-length loop (78.6%).
- Together these split the causal penalty into ~5 pts of tile-length variability and ~7 pts of
  **codegen of the causal instantiation**: same hot-block instruction counts, worse schedule.
- Lock the clock (`lock_freq.sh 1800`, below the power cap) for any per-clock A/B. Under PL2,
  each variant settles at a different clock.

Rejected: interleaved-heads LPT (76.0 ms), fold long+short tiles per WG (84.5), Q512/32 SG (same
causal penalty ratio), KV64 (spills), removing the WG barrier (65%), peeling the last block.

**Do not accumulate O (PV) in fp16**, even though it frees half the O registers and measured
well: D128 causal 80.7% and D256 16 rows/SG 72%/66% at 1800 MHz. With near-uniform attention
over long L, each KV block adds ~1/2000 of the running O, which is below fp16's 11-bit
resolution, so increments round away. At L=63699 with Q=0 and V=100 the result is off by 34
(of 100). An overflow guard (shifting the running max once the row sum exceeds 2^8) prevents
`inf` but not the precision loss. ESIMD's fp16-accumulating bf16io kernel returns **`inf`** on
the same input, so ESIMD numbers that rely on fp16 accumulation are not a like-for-like target.
Keep QK, softmax **and PV** in fp32.

## 6. Extensions: GQA, cross-attention, varlen, cached/paged KV

The mainloop, tiling and softmax don't change. Only **where K/V rows come from** changes:

| Extension | What changes | Where |
|---|---|---|
| GQA/MQA | set `shape.num_heads_kv = H_kv`; K/V head stride uses H_kv | kernel: `head = head_q / (H_q/H_kv)` |
| cross-attention, L_q != L_kv | set `seq_len_qo != seq_len_kv`; causal becomes bottom-right aligned | `full_tile_offset`, `discard_seq_coord` in `xe_fmha_fwd_kernel.hpp` |
| varlen / packed documents | `FMHAProblemShape<true>` with cumulative lengths; per-batch base offsets | kernel `is_var_len` branch |
| cached prefix KV (chunked prefill) | `CachedKV=true`, `seq_len_kv_cache`, separate `K_cache`/`V_cache` tensors, iterated before the new KV | mainloop `kblocks_cache` loop |
| paged KV | `PagedKV=true`: the logical KV block is translated through the page table (`get_physical_k_tile`) before the 2D load | mainloop `mainloop_body` `k_idx` |

For paged KV, choose `KV_TILE` so a KV block never straddles a page (page_size a multiple of
KV_TILE). Keep the remainder-mask patch: the last logical block is still partial.

## 7. Build (`assets/build.sh`)

```bash
export SYCLTLA=/path/to/sycl-tla@2fc09973 PY=/path/to/python-with-torch-xpu
./build.sh d128        # defaults: non-causal = omni config, causal = MMA_K16/stages1/D-unroll/uniform/rev-order
./build.sh d256 -DX_HEAD_DIM=256 -DX_SPLIT=8 -DX_Q_TILE=128 -DX_SG_Q=32 -DX_KV_TILE=128 \
                -DX_V_TILE=128 -DX_PV_K=32 -DX_MMA_K=32 -DX_STAGES=1 -DX_C_MMA_K=32 -DX_C_STAGES=1
```

Key flags: `-std=gnu++20` (torch headers use `requires`), `-fsycl-targets=spir64_gen -Xs
"-device bmg-g31 -options -doubleGRF"` plus env `IGC_ExtraOCLOptions=-cl-intel-256-GRF-per-thread`
(both are needed), the three `SPV_INTEL_*` extensions, `-DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET`.
Build one config per `.so` and load one `.so` per process: identically-named kernels in two
DSOs silently alias, and the first one registered runs for both.

## 8. Performance on B70 (Linux, driver 25.44 / IGC 2.22.2, GPU 0)

BF16, B=1, H=7:7, fp32 accumulation throughout. Values are ms / TOPS / act_freq MHz /
**clock-normalized roofline**. Causal TOPS count useful work only, 4·H·D·L(L+1)/2. Normalized
roofline = TOPS / (65.536 TFLOPS/GHz × measured `act_freq`). Unlocked clock, PL2-limited.

This skill's shipped builds (`build.sh d128` / `d256` above):

| | L=38208 | L=63699 | L=109568 |
|---|---|---|---|
| D128 non-causal | 47.5 / 110.1 / 2050 / **82.0%** | 133.2 / 109.2 / 1983 / **84.0%** | 400.7 / 107.4 / 1950 / **84.0%** |
| D128 causal | 23.9 / 109.6 / 2100 / **79.6%** | 68.5 / 106.2 / 2000 / **81.0%** | 202.2 / 106.4 / 1983 / **81.9%** |
| D256 non-causal (`X_SPLIT=8`) | 118.9 / 88.0 / 2233 / **60.1%** | 330.8 / 87.9 / 2200 / **61.0%** | 982.9 / 87.5 / 2200 / **60.7%** |
| D256 causal (`X_SPLIT=8`) | 58.6 / 89.3 / 2200 / **61.9%** | 163.9 / 88.7 / 2167 / **62.5%** | 488.1 / 88.2 / 2150 / **62.6%** |
| *old D256 (8 rows/SG), for reference* | 138.3 / 50.2% | 387.1 / 50.6% | 1146.0 / 50.9% (causal 68.5 / 51.8%, 189.2 / 52.9%, 556.4 / 53.2%) |

Other backends at L=63699 (same harness):

| | D128 non-causal | D128 causal | D256 non-causal | D256 causal |
|---|---|---|---|---|
| ESIMD (sdp-bf16 / sdp-hd256; **fp16 PV accumulation**, see §5) | 123.4 / 85.6% | 65.1 / 83.2% | 335.7 / 66.1% | 177.9 / 62.9% |
| torch SDPA → oneDNN micro_sdpa | 184.9 / 52.2% | 94.1 / 52.4% | 332.4 / 59.8% | 173.5 / 59.5% |
| **this skill** | 133.2 / 84.0% | 68.5 / 81.0% | **330.8 / 61.0%** | **163.9 / 62.5%** |
| vllm-xpu-kernels flash_attn_varlen | 170.1 / 59.7% | 104.3 / 45.9% | 455.2 / 43.0% | 240.4 / 40.7% |

Full 3-length x 4-mode matrix, config sweeps and the causal log: `references/b70-results.md`.

**Measurement rules that matter on B70:**
- The card is **power-limited: 230 W `power1_cap`, `throttle/reasons=pl2`** on every run.
  `lock_freq.sh` has no effect (the readback says locked, `act_freq` doesn't follow), and
  different kernels settle at different clocks (1900-2800 MHz).
- Report raw time **and** clock-normalized %, sampling sysfs `.../gt0/freq0/act_freq` during the
  timed window. The per-clock peak is 32 Xe × 2048 BF16 FLOP/clk = 65.536 TFLOPS/GHz;
  `xmx_probe` reaches 100.5% of it.
- Time with XPU events on the tensors' device, two alternating input buffers, outputs retained
  (`assets/bench_sdp_prefill.py`).
- Causal correctness vs an fp32 reference shows max_abs ~7e-3 on the first rows. That is bf16
  rounding of P before the PV GEMM on 2-3-key rows, and every FA kernel shows the identical value
  on the same rows. It falls to ~6e-5 by the last row. Non-causal max_abs is ~1e-4.
- `bench_sdp_prefill.py` computes the sampled-row reference on **CPU in fp64**. The earlier
  XPU fp32 reference returned garbage for causal L=4000: max_abs 2.65e3 for every kernel,
  torch SDPA included. If *all* backends "fail" identically, suspect the reference first.

## `assets/`

| File | What |
|---|---|
| `cute_h3x_torch.cpp` | Kernel assembly (`TileKernel<T, Causal, MmaK, Stages, Scheduler>`, separate causal/non-causal configs), heaviest-first-within-head causal scheduler, queue-explicit `launch()`, torch op `sdp(q,k,v,causal)` (Lq != Lkv allowed). All config comes from `X_*` macros |
| `overlay/flash_attention_v2/collective/xe_fmha_fwd_mainloop.hpp` | Patched mainloop: remainder-mask fix + H3 optimizations + `X_D_UNROLL` + `X_CAUSAL_WG_UNIFORM` mask range + the `X_SPLIT` D256 loop (SLM block-message helpers in `x_slm::`) |
| `overlay/flash_attention_v2/collective/xe_fmha_fwd_epilogue.hpp` | Pinned epilogue + the `X_SPLIT` per-VV O store; `copy_block_slm.hpp` is its unchanged sibling (relative include) |
| `overlay/flash_attention_v2/kernel/xe_fmha_fwd_kernel.hpp` | Kernel with the `X_CAUSAL_WG_UNIFORM` option (otherwise identical to the pin) |
| `overlay/flash_attention_v2/collective/fmha_fusion.hpp` | **Unchanged** copy of the pinned file. It must sit next to the patched mainloop, which `#include`s it relative to its own directory while the kernel includes it by `flash_attention_v2/...` path. Both have to resolve to one file or `#pragma once` won't dedupe them |
| `overlay.patch` | Same changes as a diff against the pinned commit (`git apply` clean) |
| `build.sh` | Portable per-config build + spill check |
| `bench_sdp_prefill.py` | Correctness (sampled rows vs fp32, causal-aware) + XPU-event timing; also runs vllm-xpu-kernels and torch SDPA for comparison |

Provenance: sycl-tla (BSD-3-Clause), llm-scaler omni_xpu_kernel (Apache-2.0), and the H3
mainloop patch from the MiniMax-H3 day-0 demo's omni patch set; wrapper extensions by this repo.
