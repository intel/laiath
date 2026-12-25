---
name: sycl-tla-sdp-prefill
description: "Prefill FlashAttention-v2 forward kernels in sycl-tla (CUTLASS-for-SYCL XeFMHAFwdKernel collective) on Intel Xe2 GPUs, covering head_dim 128 and 256, non-causal and causal modes. Includes GRF budget rules, mandatory BMG remainder-mask and H3 mainloop patches, the X_SPLIT=8 SLM subgroup-split D256 path, fp32 PV accumulation requirements, queue/device fidelity, build flags, and B70 benchmarks."
---

# sycl-tla SDP prefill (FlashAttention-v2 forward, CUTLASS-for-SYCL)

The sycl-tla path for **prefill self-attention**: BF16/FP16 Q/K/V, contiguous BLHD
(`[B, L, H, D]`), non-causal or causal, head_dim 128 or 256. The kernel is sycl-tla's own
`applications/flash_attention_v2` collective. The value added here is the **tuned config,
two required mainloop patches, and a torch-op/launch wrapper**, taken from llm-scaler's
production `omni_xpu_kernel/cute/cute_fmha_torch.cpp` (MiniMax-H3 exact route) and extended
with causal + D256 on B70.

Read `docs/sycl-tla-vs-esimd-mapping.md` and `kernel_toolchain_skills/sycl-tla-build/SKILL.md`
first. For the ESIMD equivalents see `sdp-kernels` (mha128 prefill/GQA/paged), `sdp-bf16`
(bf16io), `sdp-hd256` (rev256). On B70 the ESIMD kernels are still faster at D128 (see
Performance below). This skill is the path to take when the contract asks for
`backend: sycl-tla`, or when you want a CUTLASS-composable SDP to extend.

## 1. Kernel structure (what one work-group does)

```
XeFMHAFwdKernel<FMHAProblemShape<varlen>, FMHAFwdMainloop<...>, FMHAFwdEpilogue<...>, TileScheduler>
  grid = (ceil(D_vo / TileO_V), ceil(L_q / Q_TILE), B*H_q)          # IndividualTileScheduler
  WG   = SG_Q subgroups x 16 lanes; each SG owns Q_TILE/SG_Q query rows
  for K-block in [0, k_blocks):                                        # KV_TILE keys per block
      prefetch V[K]                     (H3 patch: issued BEFORE GEMM1 so it overlaps it)
      S  = Q_tile . K[K]^T              GEMM1, TiledMMA over (Q_TILE, KV_TILE, MMA_K), D/MMA_K steps
      mask last block (causal diagonal / L remainder)
      online softmax: row max, exp2, row sum (rescale skipped if no row max moved, H3 patch)
      O += P . V[K]                     GEMM2, split into HEAD_DIM/V_TILE V-tiles
      prefetch K[K+Stages]
  epilogue: O /= sum, store
```

- **No SLM (D128 path).** Every subgroup loads the K/V tiles it needs with 2D block loads. Reuse across
  work-groups comes from L2/L3: concurrently resident WGs of the *same head* stream the same K/V
  in near-lockstep. This matters a lot. Forcing non-causal into a head-interleaved order slowed
  D128 L=63699 from 134 to 159 ms, and the extra DRAM traffic also pulled the power-limited clock
  down (1983 to 1850 MHz).
- One workgroup split barrier per KV block (`barrier_arrive`/`barrier_wait`) keeps the SGs together.
- MMA atom `XE_DPAS_TT<gcd(rows_per_SG, 8), float, T>`, i.e. the 8-row DPAS for every config here.
- The D256 path (`X_SPLIT`, §2b) is a different mainloop with the same kernel/scheduler: SGs
  split QK over KV and PV over the head dim, Q and P live in SLM (~104 KB), and the loop is
  software-pipelined across KV blocks.
- GQA is native: `head = head_q / (H_q / H_kv)`. Causal with `L_q != L_kv` is bottom-right
  aligned through `full_tile_offset` / `discard_seq_coord`.

## 2. Tile config and the GRF budget rule

Compile-time knobs (the `X_*` macros in `assets/cute_h3x_torch.cpp`). The non-causal and
causal paths are **separate instantiations with separate configs** in one `.so`
(`X_MMA_K`/`X_STAGES` for non-causal, `X_C_MMA_K`/`X_C_STAGES` for causal); the defaults are
the best measured D128 configs.

| Knob | D128 non-causal (omni production) | D128 causal (tuned here) | **D256 both (`X_SPLIT`, shipped)** | Notes |
|---|---|---|---|---|
| `X_SPLIT` | 0 | 0 | **8** | SGs per row group (§2b). 0 = the D128 path |
| `X_Q_TILE` | 256 | 256 | 128 | rows per WG. D128: Q128 halves K/V reuse and is much slower. D256: SLM (Q tile) caps it at 128 |
| `X_SG_Q` (subgroups/WG) | 16 | 16 | 32 | WG = SG_Q x 16 work-items, hard cap 512 (32 SGs) |
| rows per SG | **16** | **16** | **32** (4 row groups x 8 SGs) | see the budget rule below |
| `X_KV_TILE` | 32 | 32 | 128 | D256: 16 keys per SG per block |
| `X_V_TILE` / `X_PV_K` | 32 / = KV | 32 / = KV | 128 / 32 | D256: 16 head-dim cols per SG per VV tile; P streamed from SLM in 32-key chunks |
| MMA_K | 32 (`X_MMA_K`) | **16** (`X_C_MMA_K`) | 32 / 32 | MMA_K 16 hurts non-causal (79 vs 84%) but helps D128 causal once D is unrolled |
| stages | 2 (`X_STAGES`) | **1** (`X_C_STAGES`) | 1 / 1 | stages 3 is always worse |
| `X_D_UNROLL` | runtime D loop | **compile-time D** (default `2` = causal only) | n/a (own loop) | see §3 |
| `X_CAUSAL_WG_UNIFORM` | n/a | **1** | 1 (required) | see §3 |
| `X_CAUSAL_ORDER` | n/a | **1** (heaviest-first within head) | 1 | see §5 |
| GRF | 256 (doubleGRF) | 256 | 256, 0 spill | both need `IGC_ExtraOCLOptions` + `-options -doubleGRF` |

**GRF budget rule (the D256 blocker):** the **fp32** O accumulator costs
`rows_per_SG x HEAD_DIM / 16` floats per lane, and a doubleGRF thread has 256 registers of
one float per lane (SIMD16).

| rows_per_SG | HEAD_DIM | O accumulator | Result |
|---:|---:|---|---|
| 16 | 128 | 128 regs | fits (D128 production) |
| 16 | 256 | 256 regs, the whole file | spills 15.6 KB/thread, 10 TOPS instead of 75 |
| 8 | 256 | 128 regs | fits (the old D256 config, stuck at ~51%) |
| 32 rows, D split 8-way (`X_SPLIT=8`) | 256 | 64 regs (32 rows x 32 cols) | fits with room for two S buffers: the shipped D256 path |

**Always check spills.** `build.sh` prints the zebin `.ze_info` `spill_size`. Any non-zero
value is a 5-10x slowdown, and correctness still passes. The upstream sycl-tla example 06 build
on this box spills 4-12 KB on its non-causal kernels, which is why it measures ~12% while the
identical config here reaches 84%.

**Performance model (measured, B70).** Every KV block, each subgroup loads the full K and V
block for its own rows from L1 (no SLM). The kernel is therefore bound by **L1→GRF load traffic
and instruction issue**, not by DRAM:
- Removing the per-iteration WG barrier drops non-causal from 84% to 47%, because SGs stop
  sharing each K/V block in L1.
- A few extra integer ops per KV block (a `%` in the loop) cost 7 points.
- D128 at 16 rows/SG moves ~105 B/clk/Xe-core at 84%. D256 at 8 rows/SG needs 2x the bytes per
  FLOP and sits at ~128 B/clk, the apparent pipe limit. That is why the no-SLM D256 layout is stuck near
  50%.
- More rows per SG (fewer bytes per FLOP) is the lever, and at D256 it is blocked by the fp32 O
  budget above unless O is split across subgroups: that is `X_SPLIT` (§2b), the layout oneDNN
  micro_sdpa and ESIMD rev256 both use.

## 2b. D256: subgroup split (`X_SPLIT=8`), 51% → 61-62%

**Where the design comes from.** oneDNN's kernel was read from an IGC shader dump
(`IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=...` around a torch SDPA call). That dump yields
the OpenCL source, and its runtime-generated microkernel header holds the ugemm tile config.
The dump **cannot** show the microkernel ISA: oneDNN splices that in after IGC. Both oneDNN
`micro_sdpa` and ESIMD `rev256` use the same layout for D256: WG = 128 q x 128 keys per block,
32 SGs (4 q-groups x 8). S per SG = 32 q x 16 keys, O per SG = 32 q x 32 d (64 fp32 regs), with
Q and P in SLM (oneDNN SLM = 100 KB).

**What `X_SPLIT=G` does.** SG (i, j), with i = row group and j = 0..G-1:
- **QK** is split over KV: SG j of a group owns 16-key column blocks j, j+G, ... of each KV
  tile.
- **PV** is split over the head dim: 16 columns per SG per VV tile.
- **Per KV block**, the group merges its row maxima through SLM and exchanges P (bf16) through
  SLM. Row sums stay per-SG partial, because every SG of a group has the same rescale history;
  they are merged once at the end.
- **Q** is staged into SLM once per tile, in MMA-A fragment order.

Useful layout fact: sycl-tla's PV **A fragment has the same tv-layout as the QK C fragment**
(lane = key column, values = rows). P therefore lands in `tArP` directly and `reorder` is only
a conversion.

**Step log (L=63699, 1800 MHz lock unless noted, all fp32, all correct):**

| Step | non-causal | causal |
|---|---:|---:|
| old D256 config (8 rows/SG, KV32, V64) | 487.0 ms / 50.6% | 249.9 / 49.3% |
| G=8 split, Q128/KV128, PV in 32-key chunks, P via per-register SLM ops | 548.8 / 44.9% | |
| + transposed SLM block messages (`d32x64t`), bf16 P packed **planar** | ~505 / 49% | |
| + Q staged in SLM | 496 / 49.7% | 245 / 50.2% |
| + **uniform** SLM addresses (spills 1.9-4.4 KB → 0) | 455.5 / 54.1% | 248.0 / 49.7% |
| + V prefetch one PV chunk ahead (instead of the whole block) | 437.7 / 56.3% | |
| + K prefetch one D step ahead (instead of the whole block) | 408.4 / 60.4% | 201.8 / 61.1% |
| + cross-block split-barrier pipeline (shipped), unlocked, normalized | 331.6 ms / **60.8%** | 164.2 / **62.4%** |

The last row's unlocked counterpart without the pipeline is 336-338 ms / 58.7% and
166.3 / 60.6%. The pipeline issues QK of block K+1 inside the `barrier_arrive`/`barrier_wait`
windows of block K's max and P exchanges. That removes VTune's barrier stall (6.3% → 0.1%).

**Gotchas that each cost a round (all fixed in the overlay):**
- **Epilogue with O split over v:** `expand_sg_fragment_t<SingleFragA,1,VTiles>` stacks VV tiles
  at the per-SG width, not the WG width, so the stock single `reorder(rA, tOrO)` scatters
  columns. The overlay's epilogue stores each (Q, V_TILE) VV tile separately.
- **Planar bf16:** DPAS 16-bit operands are planar, one GRF = row v in words 0-15 and row v+1 in
  words 16-31. Pack P and Q through `vector_t<uint16_t,8>`, element j = row j. A per-lane
  `uint32 lo|hi<<16` view is interleaved, and IGC then emits 2 de-interleave movs per GRF.
- **`sub_group::load/store<8>` on SLM** did not become block messages (one d32 message per dword
  plus 2 address ops). Use inline vISA `lsc_load/store.slm (M1_NM, 1) ...:d32x64t` (256 B) with
  a **uniform** address (`"rw.u"`).
- **IGC `rw.u` register-allocation bug:** IGC packs several scalar addresses into
  sub-registers (`r4.1`, `r5.7`), but a SIMD1 send reads sub-register 0, so every message after
  the first uses the wrong address. The workaround: inside the asm, copy the address to a
  `.decl XA ... align=GRF` temporary. Plain `"rw"` (per-lane vector) addresses are correct but
  get hoisted as whole GRFs and cause the spills.
- The SG index must come from `get_sub_group().get_group_linear_id()`. `thr_id/16` is not
  provably uniform, and `rw.u` validation then fails.
- **Mask coordinates:** don't build them from `partition_C(identity)`. IGC hoists one int GRF per
  S element (~30 GRFs). Use row = v+8m (contiguous rows per SG) and col = lane + 16·(j+G·t).
- **L1 thrash at D256/KV128:** one block's K+V is 128 KB, next to 104 KB of SLM. Whole-block
  prefetch evicts itself, so prefetch K one D step ahead and V one PV chunk ahead.

Measured and rejected for D256: G=2 (KV32/64) and G=4 (Q256) splits (spill or 40%); PV
chunk 64; QK MMA_K 16 (-2 to -3%); in-SG Q/K register double-buffering (spills, no gain); a
non-unrolled pipelined D loop (-1..-3%); the lock-step loop without the pipeline (−2 pts).
VTune (`gpu-hotspots`, needs `kernel.yama.ptrace_scope=0` and `dev.xe.observation_paranoid=0`)
was the tool that separated SBID/load-latency stalls from barrier stalls.

## 3. Required patches (`assets/overlay/`, or `assets/overlay.patch` vs pinned commit)

Pin **sycl-tla commit `2fc09973bfdf15755090fcb0e3b6ad236408a992`** (the omni pin). Other
checkouts refactored the `FMHAFwdMainloop` template signature and won't compile against the
wrapper. The overlay directory goes FIRST on the include path (`-I overlay` before
`-I $SYCLTLA/applications`). It replaces the mainloop and kernel headers:

1. **BMG remainder-mask fix: mandatory for correctness.** Upstream builds the L-remainder
   mask from a per-lane k index that assumes a fragment layout, and that is wrong for the
   KV32/SG16 tile. The fix masks by identity-tensor coordinates (`col_idx >= seq_len`).
   Without it, any L that isn't a multiple of the tile is silently wrong: the upstream example's
   D256 non-causal **fails `--verify` at L=4000** and passes at L=2048.
2. **H3 mainloop optimizations** (from the MiniMax-H3 production route):
   - cache the first Q fragment in registers across all KV blocks (`tQrQ_cached0`);
   - issue the V prefetch before GEMM1 so V latency overlaps QK;
   - **max-skip rescale**: `sycl::all_of_group(subgroup, row_max_unchanged)`. When no row max
     moved in this block, skip both exp2(old-new) and the O/sum rescale. With long L the running
     max stabilizes early, so this removes most rescale work.
3. **`X_D_UNROLL` (compile-time head-dim steps).** `head_size` is a runtime value in CuTe's
   tensor shape, so the GEMM1 D loop compiles to a runtime loop. The overlay derives the step
   count from compile-time shapes (`VTiles*V_TILE/MMA_K`; the wrapper checks
   `head_size == X_HEAD_DIM`), so IGC fully unrolls it. `1` = both paths, `2` (default) =
   causal only. This takes D128 causal from 72% to 76.5% per clock (non-causal 84 → 82.7%, which
   is why the default restricts it to causal).
4. **`X_CAUSAL_WG_UNIFORM`** (default on, required by `X_SPLIT`): every SG of a WG runs to the tile's last row, and the
   mask covers the last Q_TILE/KV_TILE blocks. It was neutral on the stock causal config, and on
   top of D-unroll + MMA_K16 + stages 1 it is the last +2 points (79 → 81%).
5. **`X_SPLIT` D256 path** (§2b): the mainloop gains the split/SLM/pipelined loop plus
   `softmax_finish`, and the epilogue (`xe_fmha_fwd_epilogue.hpp`, shipped with its unchanged
   sibling `copy_block_slm.hpp`) gains the per-VV O store. With `X_SPLIT=0` both files compile
   to the D128 behaviour above.

Tried and rejected (do **not** re-add; numbers in `references/b70-results.md`):
- peeling the masked last block out of the loop (duplicated body): non-causal 84 → 77%;
- caching the whole Q tile in MMA-A layout: 14 KB spill;
- unrolling the K-prefetch D loops: neutral to −1%;
- **fp16 O accumulation** (see §5).

## 4–8. Queue Fidelity, Causal Recipe, Extensions, Build, Perf & Assets

Queue/device fidelity (`c10::DeviceGuard` + device-indexed XPU stream), the tuned causal recipe and why PV must remain fp32, GQA/varlen/cached/paged-KV extensions, `build.sh` invocations, B70 performance tables, and `assets/` inventory live in [`references/causal-extensions-build-and-perf.md`](references/causal-extensions-build-and-perf.md) (full sweep log in [`references/b70-results.md`](references/b70-results.md)).

## Related skills

| Skill | Relevance |
|---|---|
| `sdp-xmx-dpas-patterns` | SDP-common DPAS regime rules (backend-independent) |
| `sdp-kernels`, `sdp-bf16`, `sdp-hd256` | ESIMD equivalents: faster on B70 at D128; at D256 this skill's fp32 `X_SPLIT` path is now faster in time (ESIMD rev256 accumulates PV in fp16) |
| `sdp-paged-decode-prefill-cascade` | decode / q=1..4 side; this skill is prefill only |
| `kernel_toolchain_skills/sycl-tla-build` | env, driver/IGC pins, queue-fidelity rule |
| `sycl-tla-dense-gemm` | same `SubgroupSize=16` / 512-work-item constraints |
