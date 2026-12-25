---
description: "First-principles interactive and headless VRAM allocation calculator for LAIATH KV, GDN, MTP, and scratch pools."
---

# Memory Formula — Interactive VRAM Allocation Calculator

> First-principles VRAM allocation formula, derived directly from LAIATH
> engine source. Computes `Total_VRAM` from the parameters that actually
> drive it: `max_concurrent`, `max_ctx`, KV pool sizing (`cushion` /
> `pool_blocks`), GDN snapshot depth, MTP on/off, `prefill_chunk_size`,
> and the model/quant/arch.

**Slash command**: `/laiath:memory-formula [any params already known]`

---

## THE RULE (read this before doing anything else)

**This calculator cannot compute anything without knowing every input it
depends on.** Do not silently substitute engine defaults, guess values, or
skip parameters — every parameter multiplies a real term in the formula.

- **Interactive mode (human in the loop):** For each parameter in Step 1 not yet stated by the user, ask explicitly via `AskUserQuestion` (presenting the code-verified engine default as a labelled option). "Just use defaults for everything" counts as explicit confirmation for remaining parameters.
- **Headless / subagent / all-params-supplied:** Skip straight to [Non-interactive mode](#non-interactive-mode) — never call `AskUserQuestion`, and report genuinely missing parameters as an explicit error.

---

## Step 1 — Gather parameters `[AI, interactive]`

Read `laiath/crates/laiath-engine-base/src/lib.rs` (lines 667–928) and `gdn_state_pool.rs` before asking so defaults match current code:

| # | Parameter | Why it matters | Engine default (verify in code first) |
|---|---|---|---|
| 1 | `model` / `arch` (qwen \| gemma4 \| other) + `quant` | Picks `Weights` (measured) and per-layer KV/GDN constants (`n_kv_heads`, `head_dim`, `n_fa_layers`, GDN dimensions). | none — must ask |
| 2 | `max_concurrent` (m) | Multiplies `pool_blocks` and drives GDN slot depth + decode transients. | none — must ask |
| 3 | `max_ctx` | Sets `ctx_blocks = ceil(max_ctx/64)` and FA-pool-floor gate. | none — must ask |
| 4 | `cushion` (or `--pool-blocks` / `LAIATH_POOL_BLOCKS`) | Direct multiplier on KV_pool. | 3 (2 if `max_concurrent<=1` or NVMe offload on) — confirm in `lib.rs` |
| 5 | NVMe offload on/off (`LAIATH_NVME_OFFLOAD_DIR`/`LAIATH_OFFLOAD_DIR`) | Changes default cushion; gates `live_reserve_blocks` and Gemma4+`m>=2` reject. | off |
| 6 | `mtp_on` | `mtp_mul` = 2 vs 1 in KV_pool; adds `MTP_arena`. | ask — varies by profile |
| 7 | `gdn_snapshot_slots` | Multiplies `GDN_slab`. | none — must ask |
| 8 | `gdn_reserved_live` | `cache_region = slots - reserved_live` must be `>= 1`. | none — must ask |
| 8b | `LAIATH_GDN_PIN_CAP` | Pinned GDN positions (prompt-offset hint, `docs/features/prompt-offset-gdn-pin-hint.md`) live inside the cache region (`cache_region = slots - reserved_live` (row 8; default `reserved_live = max_concurrent + 1`)); ladder region = `cache_region - pins`; pool size and `GDN_slab` unchanged. | `max(1, cache_region / 4)` (0 when `cache_region < 2`) |
| 9 | `prefill_chunk_size` | Drives `Scratch` and Gemma4 `swa_slab_blocks`. | per-arch (qwen 4096, gemma4 2048, others 512) — confirm in code |
| 10 | `device` / GPU model | Sets hard UMA ceiling (varies by SKU and BIOS aperture; see table below). | measured row when matched, else ask or tag `[needs-measurement]` |

## UMA device total

On a UMA iGPU (Panther Lake Arc B390, Lunar Lake Arc 140V) the device has no separate VRAM: the device memory total is a budget over shared host RAM, so it differs by machine, BIOS configuration, and OS driver (see the Discrete VRAM and UMA iGPU rows of the table in `docs/architecture/session-aware-cache-lifecycle.md`).

### UMA Platform & BIOS Aperture Disambiguation (DEF-11)

Arc B390 is the integrated Xe3 GPU of the Panther Lake (PTL) platform. The measured usable ceiling varies significantly depending on the BIOS aperture allocation and host kernel reservation:

| Target Platform & SKU | PCI id | Total System RAM | BIOS UMA Allocation | OS / Driver Baseline | Usable Ceiling (`size_bytes`) |
| :-------------------- | :----- | :--------------- | :------------------ | :------------------- | :----------------------------- |
| Panther Lake (Arc B390) | not recorded | 32 GB LPDDR5x | Dynamic (1 GB aperture) | Linux 6.11+ / Neo unified 2523 | **28,262 MB** (~27.6 GiB) |
| Panther Lake (Arc B390) | not recorded | 32 GB LPDDR5x | Fixed 4 GB aperture | Linux 6.11+ / Neo unified 2523 | **26,032 MB** (~25.4 GiB) |
| Lunar Lake (Arc 140V) | not recorded | 32 GB LPDDR5x | Dynamic | Linux 6.8+ / Neo universe | **24,110 MB** (~23.5 GiB) |

Row key: a marketing name such as "Arc B390" matches more than one device (the two B390 rows above differ by BIOS aperture, and one name can cover several PCI ids), so a row is keyed by its `PCI id`, written `0x8086:0x<device>` as the `pci_id` fact of `machine_facts.py` prints it. A row applies to a box when that id equals the box's `pci_id` fact and the BIOS allocation matches. The three rows above were measured before the id was read and have `not recorded`: they match by name and aperture only, and the figure taken from one is tagged `[name-match only]`. A new measurement fills the id from the box's `pci_id` fact (the id is never copied from another box or typed from memory); when the fact is `unknown`, write `not recorded`.

The source of the number is the `memory_reading` fact of `python .laiath/scripts/machine_facts.py` (the MEM line of the Level Zero Sysman reader, run on the GPU target through `$LAIATH_GPU_EXEC` or `--exec`). Use its `size_bytes` as the device total and its `free_bytes` only as a scope-time reading (it varies at runtime); its `location` field says `system` when the reading is shared host RAM. When the fact is `unknown`, say so and ask for the number; do not take 28,262 MB or 26,032 MB from this document for a different machine. Name which quantity a figure is (Sysman `size_bytes`, usable ceiling after the engine baseline, or the Windows reported global memory); these quantities are not the same and this document has not reconciled them.

### Reading the usable ceiling (never by allocating)

A probe that allocates until an allocation fails (or up to the device total) is never a way to find a ceiling, on any GPU. On a UMA device the device memory is host RAM, so it exhausts the host: the box runs out of memory, tasks hang in the GPU driver and the CI agent drops off (harness-test #103: a 512 MiB-chunk loop reached 55 GiB on a 61 GB Panther Lake box, two global OOMs, the test node went offline). On a discrete GPU the driver does not fail at the VRAM size: it evicts (pages out) device memory to system memory, so the probe reports a number above the VRAM and pushes host RAM too. No agent writes or runs a program that allocates memory to find a ceiling.

When the table above has no row for the device (and always for a discrete GPU, which has no row), the ceiling for the fit check is read on the target box, not measured: run `python .laiath/scripts/gpu_ceiling.py --device <n>` there (Linux and Windows, through `$LAIATH_GPU_EXEC` like `machine_facts.py`). `<n>` is the card the run uses: the `device.l0_index` of `machine-facts.json`, the `n` of the run's `ONEAPI_DEVICE_SELECTOR=level_zero:<n>`. Without `--device` the script takes that selector from its environment, else the only GPU; on a box with several GPUs and neither, it prints `GPU-CEILING-ERR` instead of guessing a card. It reads the device's Sysman memory reading, allocates nothing, and prints `GPU-CEILING gb=<x> loc=<system|device> ... source=<source>`: on a UMA iGPU (`loc=system`) `gb = min(size, available host RAM)` (the Sysman UMA size is the device cap; free host RAM lowers it only when less is free), on a discrete GPU (`loc=device`) `gb` is the Sysman free VRAM (above it the driver pages out). Pass it as `weights_fit.py --ceiling-gb <x> --ceiling-source <source>`. On `GPU-CEILING-ERR` (exit 1) the ceiling stays `[needs-measurement]`; no allocation probe replaces it. The value is a fit bound for this run, never a new row of the table.

If `model`/`arch`/`quant` is something OTHER than the one measured config
this repo has calibrated (Qwen3.6-35B-A3B Q4_K_M on Arc B390 — see
`wl_capacity_model.py`), tell the user up front that `Weights`,
`MTP_arena`, and `Baseline_other` are **measured, not derivable** — you
will need either a `vram_tracker.summary` log from a real run of that
config, or those three terms stay unknown. Ask if they have such a log;
if not, report the KV_pool/GDN_slab terms precisely and flag the rest as
"needs measurement" rather than inventing a number.

---

## Non-interactive mode `[AI, headless/subagent]`

**Triggers**: `LAIATH_HEADLESS_GOAL=1` is set; caller has no `AskUserQuestion` tool (`plan`, `debug`); or all Step 1 parameters are already supplied.

**Never call `AskUserQuestion` in this mode.** Resolve each Step 1 parameter in order and record which source won:
1. **Testset `server:` block** (`server.argv` / `server.env` / `server.formula`).
2. **CI profile** (`workloads/ci-profiles/resolve_ci_profile.py <profile> --model-dir <model dir> --field server_args` prints the profile's `SERVER_ARGS`).
3. **Engine default read from code**, tagged `[default@<file>:<line>]`.

If any required parameter remains unresolved, stop and emit `ERROR: memory-formula non-interactive mode — missing required parameters: ...` (measured-only terms stay `[needs-measurement]`; unresolved `device` reports byte totals with no FIT/NO-FIT verdict).

**Output**: (a) the Step 2 derivation table with resolution sources, and (b) a `server.formula` YAML block (`validation-testset.md` §7a schema v2):

### Worked example

Given `argv: ["--max-concurrent","2","--max-ctx","4096","--pool-blocks","160","--nvme-offload-dir","*"]` (NVMe offload on; `block_bytes = 4194304`, `gdn_snapshot_slots: 5`, `gdn_reserved_live: 3`):

```yaml
server:
  argv: ["--max-concurrent","2","--max-ctx","4096","--pool-blocks","160","--nvme-offload-dir","*"]
  env: {}
  formula:
    page_size: 64
    max_ctx: 4096
    pool_blocks: 160
    max_concurrent: 2
    live_reserve_blocks: 128
    block_bytes: 4194304
    kv_pool_bytes: 671088640
    gdn_snapshot_slots: 5
    gdn_reserved_live: 3
    pin_budgets: [{name: soft, bytes: 67108864, must_cover_bytes: 55000000}]
evidence_required:
  - {pattern: "^SERVER_ARGV ", why: "driver echoes effective argv"}
  - {pattern: "example_metric_bytes=(?P<v>\\d+)", expect: {value: 67108864, tol_pct: 5},
     why: "formula: soft budget = 10% x pool bytes"}
```

---

## Step 2 Breakdown Equations, Step 3 Report & Honest Limits

Read `.claude/commands/laiath/references/memory-formula-breakdown.md` for verified `live_reserve_blocks` / `pin_budgets` code rules, full `KV_pool` / `GDN_slab` / `MTP_arena` / `Scratch` / `Baseline_other` / decode-transient equations and tables, Step 3 reporting rules, and honest limits.
