# tools/

Native probes and helper scripts. **No prebuilt binaries are tracked** — build
from source with the oneAPI environment loaded (`setvars`), then run:

| Tool | Build (Windows) | Build (Linux) | Output |
|---|---|---|---|
| `bw_probe/` | `bw_probe\build.bat` | `bash tools/bw_probe/build.sh [device]` | `bw_probe.exe` |
| `xmx_probe/` | `xmx_probe\build.bat` | `bash tools/xmx_probe/build.sh [device]` | `xmx_probe.exe` |
| `cache_probe/` | — | `bash tools/cache_probe/build.sh [device]` | `cache_probe.exe` |
| `xpu_card/` | — | `bash tools/xpu_card/build.sh` | `xpu_card.exe` (xpu index -> DRM card) |
| `xmx_probe/xmx_dtype_probe.cpp` | — | `icpx -fsycl -O2 -fsycl-targets=<target> xmx_dtype_probe.cpp` | per-type DPAS / BDPAS / paired-DPAS and XVE FMA throughput |
| `bw_probe/bw_esimd_read_probe.cpp` | — | `icpx -fsycl -O3 -fsycl-targets=<target> bw_esimd_read_probe.cpp` | DRAM read with ESIMD block loads: size, unroll, cache hint, interleaving, threads |
| `bw_probe/bw_oneshot_probe.cpp` | — | `icpx -fsycl -O3 -fsycl-targets=<target> bw_oneshot_probe.cpp` | DRAM read with one load per work-item (no loop) |
| `bw_probe/bw_sweep_probe.cpp` | — | `icpx -fsycl -O3 -fsycl-targets=<target> bw_sweep_probe.cpp` | read / write / copy / triad bandwidth over a footprint sweep |
| `vtune_lite_metrics/summarize.py` | — | python3, no build | per-kernel derived numbers from `vtune-lite -q` metric files; `--hw-profile` writes the verify `hw_profile` object |
| `esimd_q4k_gemv_probe/` | — | `bash tools/esimd_q4k_gemv_probe/build.sh` | `*_probe.exe` |
| `p2p_probe/` | — | `bash tools/p2p_probe/build.sh` | `p2p_probe.exe` (multi-GPU PCIe probe) + `link_check.sh` |

(The `.exe` suffix is kept on Linux ELF outputs so role files can use one name.)
`collect_runtime_dlls.ps1` bundles the oneAPI runtime DLLs next to a Windows
build; `lock_freq.sh` / `lock_freq_checker.sh` lock and verify the GPU clock on
Linux (`lock_freq.sh <mhz> [card] --save <state.json> [--watchdog-s S]` saves
the original range first; `lock_freq.sh restore [card] --from <state.json>`
puts exactly that range back); `freq_sampler/freq_sampler.py` samples the live
clock + throttle flags (Linux sysfs, no root) and summarizes them per time
window with a power-state label (PL1/PL2/thermal/...; it also reads the
Windows checker log written with `-UtcTimestamps`); `ko_exec.sh` runs commands on a remote execution host;
`profiler_preflight.sh` checks, read-only, what GPU profiling can work on the execution host (observation sysctls,
container privilege, `/dev/dri`, VTune / ocloc / vtune-lite, a loadable `libigdmd.so` + `libdrm.so.2`, EuStallSampling,
the VTune `target-gpu` spelling of the dGPU, the clock lock) and prints OK / MISSING + the fix and an expected
`profiler_level` (`--collect <probe exe> --result-dir <dir>` adds one real overview + stall-sampling collection,
writing only under `<dir>`); director_agent runs it in step 2.8;
`check_embargo_refs.py` checks the `an internal-only file` and `<ko>/` path pointers (README § Embargo);
`check_tmp_writes.py` fails on any write to the system temp dir (README § Temp files).

Multi-GPU (`platform.tp`) preflight, run by director_agent (step 2.7):
`p2p_probe/link_check.sh <card...>` reads each card's real PCIe link (the GPU
endpoint shows a virtual 2.5 GT/s x1 link; the script walks up to the switch
upstream port) and prints `LINK_CHECK_OK=1|0`. `p2p_probe.exe` (run with
`ZE_AFFINITY_MASK=<gpu_ids>`) prints per-card H2D/D2H bandwidth and per-pair
peer access/atomics, kernel peer-write bandwidth, one-way latency, kernel
peer-read check and copy-engine peer copy check, plus the summary lines
`P2P_PROBE_MIN_WRITE_GBPS` / `P2P_PROBE_MAX_ONEWAY_US` / `P2P_PROBE_MIN_H2D_GBPS`.
It is one process with SYCL peer access; the golden ULT checks the Level Zero
IPC path itself at start-up (`ULT_TP_IPC` lines).

Workflow helpers in `workflow/tools/` used by the module / TP paths:

| Script | Used by | What it does |
|---|---|---|
| `count_launches.py <ult_dir> [--slot kernel_slot.cpp]` | verify_agent (fusion_scope) | Runs the profile ULT under `SYCL_UR_TRACE=2` and counts kernel launches per call per queue, and per rank over all queues (`kernels_per_call_per_rank`), inside each `ULT_TIMED_BEGIN/END` window (one per rank under TP); `--max-kernels N` checks the fusion limit. Flags Level Zero / native launches in the slot source the trace cannot see (`evidence_ok`). |
| `check_tp_shards.py <contract meta>` | benchmark_agent | Checks every `rank_paths` file size and, with `shard_axis` + `full_path`, that the shards reassemble to the unsharded tensor byte for byte (`TP_SHARDS_OK=1`). |
| `topk_margin.py <scores.bin> --tokens T --experts E --k K` | benchmark_agent | MoE routing near-tie check: tokens whose k-th and (k+1)-th router scores are within `--min-gap` (relative) can flip experts on harmless rounding (`TOPK_MARGIN_OK=1|0`). |

`clpeak` (optional, third party, MIT) is built from
https://github.com/krrishnarraj/clpeak.

Internal-only tools (GTPin, DGTuner, Windows frequency lock, internal shared-box scripts) are in `an internal-only file`;
see `an internal-only file`.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
