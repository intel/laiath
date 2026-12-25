# Prefill pipeline profiling, clock capture and acceptance

Use when optimizing or accepting a prefill (or any long compute-bound phase) performance change on a power-capped
GPU, when handing a prefill kernel to kernel_optimizer (KO), or when a "% of roofline" or an A/B speedup has to be
reported. Tool: `.laiath/scripts/prefill_freq.py` (selftest `.laiath/scripts/tests/_test_prefill_freq.py`).

## Why the clock has to be measured per prefill window

The roofline peaks in the HW skills assume a locked clock (Xe3 PTL 12XE: 38 TF bf16 XMX at 2100 MHz). Measured on
an unlocked PTL iGPU under Linux (no root, so no lock), 7.7K-token prefill of a 15B MoE, chunk 4096:

| State | Throttle flag | Median clock | Optimized build | Baseline |
|---|---|---:|---:|---:|
| first ~32 s of load | PL2 (70 W) ~99% | ~1650-1700 MHz | ~2550-2600 tok/s | - |
| after ~32 s of load | PL1 (65 W, tau ~32 s) 100% | ~1420-1450 MHz | ~2240-2350 tok/s | ~1440 tok/s at ~1680 MHz |

- The state depends on how long the GPU has already been loaded, not on the binary. An A/B that does not control it
  measures the power state ("the cached build is slower" was a PL1 run against a PL2 run).
- tok/s follows the clock (-14% clock, -11% tok/s); efficiency per clock was the same (~73% of the clock-scaled
  roofline) in both states.
- Under the same PL1 cap the XMX-heavy optimized build ran ~1440 MHz, the XVE-heavy baseline ~1700 MHz. So the
  baseline's clock is not the candidate's clock: always use the clock of the candidate's own windows.
- Not thermal (package ~55 C, thermal flag never set).
- Only prefill windows count: idle (act_freq 0 in RC6), model load, tokenization and decode have other clocks.

## Procedure

### 1. Capture (every benchmark)

```
# Linux (sysfs, no root). Card = the DRM card of the device under test (KO tools/xpu_card).
python .laiath/scripts/prefill_freq.py sample --out run/freq.csv --card 1 --stop-file run/stop &
#   ... run the benchmark ...
touch run/stop
# Windows (internal tree, admin, self-elevating): lock_freq_checker.ps1 -UtcTimestamps in the background
python .laiath/scripts/prefill_freq.py sample --os windows --out run/freq.log --stop-file run/stop
```

Windows path: the log format and the parser are covered by the selftest; the sampler itself is not yet validated on
hardware (sample interval reached, whether the vendor tool exposes throttle reasons and power). Until it is,
`power_state` is `unknown` on Windows; record the power plan (AC / battery, OEM mode) next to every number.

### 2. Cut prefill windows and summarize

```
python .laiath/scripts/prefill_freq.py windows --bench-csv reports/<run>.csv > run/w.json   # llm_bench CSV
python .laiath/scripts/prefill_freq.py windows --run-log run/run.log > run/w.json          # RUN ... prefill_ms= t_end=
python .laiath/scripts/prefill_freq.py summarize --freq-csv run/freq.csv --windows run/w.json --out run/prefill_freq.json
```

- bench CSV window = `[start, start + 1st_latency]` (the first iteration is warm-up and is dropped unless
  `--keep-warmup`). For a multi-chunk prefill this is the whole prefill.
- Output: per request `median_mhz`, `p10/p90`, `power_state` (PL1 / PL2 / PL4 / thermal / none / mixed / unknown),
  `tok_s_per_ghz`; grouped by power state; `steady` = PL1 when any request reached it, else the largest group.
- `mixed` = a request straddled a state change: re-measure it.

### 3. Base steady state

- Warm up with >= 2x tau of sustained load (PTL: ~70 s, e.g. 20 back-to-back 7.7K prefills) so the box sits in PL1.
- Then N >= 5 measured requests. Use the PL1 group (decision: tune and accept at the long-term limit; long prompts
  and sustained serving run there). Report PL2 as extra information only.

### 4. Pipeline profile and clock advice for KO

- Per-kernel device time with vtune-lite (`skills/profiling/vtune-lite-setup-and-usage.md`; Windows: VTune or vtune-lite), host
  gaps with host timestamps, the cold chunk (chunk 1, empty cache) and the later chunks (prefill from position)
  separately: they are different code paths with different numerics and costs.
- Classify each kernel against the roofline at the measured clock (compute- or memory-bound). Compute share = time
  in compute-bound kernels / prefill device time.
- Hand the clock to KO (Input Contract `meta.clock`, KO `workflow/user_discipline.md` Rule 12):

```
python .laiath/scripts/prefill_freq.py suggest --prefill-freq run/prefill_freq.json --compute-share 0.9 --allow-unlocked
```

  `clock_sensitive` is true when the compute share is >= 0.8; `--allow-unlocked` when the box cannot lock (no root):
  KO then measures unlocked and grades at the measured clock instead of refusing.

### 5. Optimization order (decision handbook 04, "Reuse dequant + oneDNN first")

1. Dequantize into a per-call staging scratch + oneDNN (no persistent dequantized weights).
2. Slower than the existing path: drop it, run KO lite. Faster: keep it; if it is below 60% of the measured-clock
   roofline put the op on the task's rewrite list (`<task>/rewrite-list.md`: op, % roofline, commit) and move on.
3. Rewrite-list ops go to KO (`lite_mode: true`, then full) only when the other ops stop yielding (two rounds in a row
   below 2% end to end).

### 6. Acceptance

Before measuring, check that nothing else uses the GPU:

```
python .laiath/scripts/prefill_freq.py clients --interval 1     # Linux: per-process engine busy share (DRM fdinfo)
```

A second GPU client is easy to miss on a shared box: one 20-request run of the optimized build on PTL came in at
~1650 tok/s at ~2050 MHz (tok/s per GHz ~830, the baseline's level) while the same binary measured ~2560 tok/s at
~1700 MHz before and after. A higher clock with a lower tok/s per GHz is the signature; re-measure.

```
python .laiath/scripts/prefill_freq.py ab --base base/prefill_freq.json --cand cand/prefill_freq.json \
    --roofline-tok-s 4132 --nominal-mhz 2100
```

- Run base and candidate interleaved (ABAB, each after the same warm-up) and compare inside a shared power state; no
  shared state = exit 1, re-measure.
- Report for each build: tok/s, prefill median MHz + power state + OS (+ Windows power plan), tok/s per GHz,
  % roofline at the measured clock and at the nominal clock (PTL: 38 TF / 2100 MHz). A % of roofline without its
  clock is not a result. The measured-clock % is an approximation (compute scales with the clock, memory does not).
- Locked clocks are reported with the clock actually seen too: a lock can be held below its target by a power cap
  (a B70 locked at 2300 MHz ran ~1967 MHz under PL2).

### 6b. The stage gate uses the clock of the same run's real prefill (roofline_basis.py v3, H0)

The gate path (`roofline_basis.py` -> `platform-derived.json` -> `PERF_RATIO roofline.prefill` -> `epic.py
stage-exit`) grades prefill at the clock measured in the prefill windows of the same run: every perf measurement,
every loop round's re-measure and the final acceptance run. Never reuse a clock from an earlier run, the platform
profile, a lock setting or a separate micro-benchmark.

- `roofline_basis.py` records `prefill_ref_mhz`, the platform profile clock the XMX figure was measured at: profile
  `clock.median_mhz`, or the lock target when the lock was applied.
- `me_perf_roofline.py` samples by default (`--freq-card auto`):
  - Linux: one sysfs sampler per xe card for the whole server run; afterwards the card the server process really
    used (its DRM fdinfo busy cycles, `prefill_freq.py cards --pid P`) is taken. An explicit `--freq-card N` must be
    that card. An iGPU is refused on a dGPU platform. (Why: after a host reboot a B70 box renumbered its cards, the
    testset's hard-coded `--freq-card 0` sampled the idle iGPU, and the old gate silently used factor 1.)
  - `--freq-csv` / `--freq-log` read a Linux CSV or a Windows checker log written alongside the run.
- Sanity: more than 50% of the samples in the prefill windows are busy, and the median is inside the card's
  [RPn, RP0].
- It then prints:
  - `PERF_CLOCK prefill median_mhz=.. ref_mhz=.. factor=.. power_state=.. busy_share=.. windows=<n> run=<id>
    card=<n> pci=<bdf>`, using the PL1 steady state when reached;
  - `PERF_RAW roofline.prefill=<measured> clock_factor=.. bound_at_clock=..`;
  - `PERF_RATIO roofline.prefill=<measured x bound / bound_at_clock>`: the v3 per-chunk bound with only the compute
    terms at the factor (glue, KV and weight bytes do not slow down with the GPU clock); a v2 / v1 basis divides by
    the factor.
- No valid clock, for any reason (no source, no `prefill_ref_mhz`, read error, no busy samples, wrong or unverified
  card, sanity failure), is allowed: `PERF_CLOCK_WARN prefill no-clock reason=<r> assumed factor=0.75`
  (`NO_CLOCK_FACTOR`: the prefill is assumed to run 25% below the reference clock). The case is still graded, the
  warning does not block, and it is carried to the validation record and `EXIT-REPORT`. There is no silent factor 1.
- Decode is never clock-scaled: it is memory-bound. Its bound is the tier-penalized roofline (S-311
  `references/achievable-roofline-penalty.md`). Prefill gets no tier penalty: the lower clock already lowers its
  roofline.

### 6c. Prefill per chunk, glue segments, chunk penalty (roofline_basis.py v3)

The prefill bound is modeled per chunk (`prefill model v3` block, byte-equal in `roofline_basis.py` and S-311
`scripts/tier_penalty.py`; model-info v3 keys from `capability_probe.py --model-info`). A prompt of L tokens runs as
ceil(L / C) chunks, chunk k has m = min(C, L - kC) tokens:

- weights: max(GEMM FLOPs x m / peak, weight bytes / bandwidth), re-read every chunk (experts: their union over m);
- glue: m x `glue_bytes_per_token` / bandwidth at every M (residual + RMSNorm, rope, SwiGLU, MoE gather). Glue ops
  fuse only among themselves, never into a GEMM / SDP: each segment between two GEMMs counts its boundary tensors once
  (GEMM output read, next GEMM input write), no intermediates; a cast or activation quant belongs to its segment.
  M tiers D <= 8, V 9-64, T 65-511, P >= 512 name the launch regime only;
- attention: max(`attn_flops_per_kv_pos` x m x (kC + (m + 1) / 2) / peak, KV bytes x (kC + m) / bandwidth);
- recurrent state (GDN / Mamba) per chunk, and lm_head once (the last token only);
- bound = L / t x `chunk_eta(chunk)`:

| chunk (tokens) | <= 512 | 1024 | 2048 | >= 4096 |
|---|---|---|---|---|
| `chunk_eta`, MoE (routed experts; hybrid + MoE too) | 0.70 | 0.775 | 0.85 | 1.00 |
| `chunk_eta`, dense: 1 - (1 - eta) x 0.2 | 0.94 | 0.955 | 0.97 | 1.00 |

- Between the table points the factor is linear in log2(chunk).
- The chunk is `roofline_basis.py --prefill-chunk N`, else the engine's per-arch default
  (`default_prefill_chunk_size` in `arches.rs`, picked by the model-info `arch`), else 512.
- `platform-derived.json` records `prefill_chunk`, `prefill_chunk_source`, `chunk_eta`, `prefill_model`
  (`v3-chunked`, or `v1-flat` for an old model-info), `prefill_model_info`, per point `prefill_parts_ms` and both
  prefill bounds (`prefill_bound_raw_tok_s` = the raw roofline / no-penalty roofline, legacy key `prefill_bound_ideal_tok_s`; `prefill_bound_tok_s` = the gate).
- `me_perf_roofline.py` prints `PERF_CHUNK ok|mismatch run=<chunk> target=<chunk>`. A run at a different chunk
  (the `--prefill-chunk-size` argument or the manifest `server_args`) fails the case: re-derive the roofline at the
  run's chunk, or run at the target's chunk.
- Worked example (issue #261, MiniCPM5-2B, 8145 tokens, B65 98.3 TF, chunk 4096): the v1 bound 372.7 ms counted
  lm_head for every token and no attention; layer GEMMs 328.4 ms + causal attention 116.1 ms = 444.5 ms, plus the
  glue at its fused floor (~59 ms at ~456 GB/s).

### 6d. e2e measurement traps (Qwen4-35B-A3B 4K prefill, B70, 2026-12)

- **`LAIATH_PF_LAYER_TIMING=1` adds 1-2 ms** per 4K prefill (per-layer syncs): use it to locate, never for the
  headline number (266 -> 265 ms of the last steps came from turning it off, not from a change).
- **`ONEDNN_VERBOSE=profile_exec` syncs on every call**: use it for shapes and call order only; take times from
  vtune-lite or LAIATH event profiling (`LAIATH_TRACE_KERNELS=1 LAIATH_QUEUE_PROFILING=1`).
- **Warm-up**: the first 1-2 reps build oneDNN primitives; run >= 6 reps and compare the steady state (median of
  the warm reps).
- **Prompt length varies between runs** (2543-2548 tokens for the same 4K prompt): compare tok/s or ms at the
  same token count, and note it. The client TTFT was ~9 ms above the server's `prefill_ms` (outside the metric).
- **Trace windows by span**: once a 4K prompt is one chunk (~2100 kernels), window pickers written for many-burst
  traces (e.g. "> 5000 kernels") pick the wrong window; pick by span (> 250 ms here).
- **Interleaved A/B on one card**, after the same warm-up, with the clock of each run from `prefill_freq.py`
  (93-94% of busy samples at 2800 MHz with PL2 dips to 2600-2700 on this box).
- a tracer inflates host gaps (`vtune-lite-setup-and-usage.md` Critical rules): host gaps from a non-traced run with host timers.

### 7. Storage compliance (no persistent weight copy)

```
python .laiath/scripts/prefill_freq.py memcheck --pid <server pid>          # Linux DRM fdinfo, no root
python .laiath/scripts/prefill_freq.py memcheck --base-bytes B --cand-bytes C --scratch-bytes S
```

Compare the **peak** during prefill (poll `memcheck` every ~100 ms over several requests), not one reading: a build
that keeps its scratch across requests and one that frees it look very different between requests. Measured on PTL
(15B MoE, chunk 4096): baseline peak 10.31 GiB; optimized build 11.09 GiB; the same with its cross-request spare
scratch off 9.62 GiB. The spare kept one scratch set per prefill flavour (cold first chunk and chunked), so an idle
~1.4 GiB set sat next to the live one. A persistent bf16 weight cache added ~1.7 GB on top. Scratch is allowed but
must be declared (`--scratch-bytes`) and switchable; a weight copy is not. A candidate above base + declared scratch fails (exit 1): look for a
dequantized / re-laid-out weight buffer kept across calls. Review checklist item: no buffer filled once from the
weights and reused across calls.
