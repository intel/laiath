# kernel_optimizer

A **fixed-workflow** (deterministic control flow, LLM-driven judgment) multi-agent
pipeline that optimizes GPU kernels for an inference pipeline — LAIATH and
pytorch today (pytorch = the PyTorch pipeline: the flashinfer-bench harness
now, vllm/sglang/transformers to follow), both selected by a single
`pipeline_type` classification. Kernels are written in plain SYCL,
SYCL-ESIMD (Intel's explicit-SIMD extension), or SYCL-TLA (CUTLASS-for-SYCL)
— whichever backend the target op/shape favors; see `skills/kernel/`.

A run takes an **Input Contract** (the kernel to optimize, its I/O buffers, tolerance,
target platform, attempt budget), reproduces the baseline on-box, grows a **tree of
optimization attempts** under a budget, and hands the best verified candidate to an
integration agent that wires it into the target pipeline.

**Examples — what a run looks like.** Animated walk-throughs of real optimizations, one
per kind of work KO does (single kernel, fuse, mega). The previews are fast-forward loops;
click one to open the full interactive animation in the browser (repo GitHub Pages, sign-in
required). The same self-contained files are in `docs/flows/`; previews are regenerated with
`docs/flows/make_preview.py` (Playwright) after an animation changes.

<table>
<tr><td align="center"><a href="https://bookish-adventure-nkylwye.pages.github.io/ko-flows/ko_flow_moe_q4k.html"><img src="docs/flows/ko_flow_moe_q4k.preview.svg" width="400" alt="Single kernel · MoE gate_up Q4_K"></a><br><sub>Single kernel · MoE gate_up Q4_K</sub></td><td align="center"><a href="https://bookish-adventure-nkylwye.pages.github.io/ko-flows/ko_flow_gemm_q5k.html"><img src="docs/flows/ko_flow_gemm_q5k.preview.svg" width="400" alt="Single kernel · Q5_K × BF16 GEMM"></a><br><sub>Single kernel · Q5_K × BF16 GEMM</sub></td></tr>
<tr><td align="center"><a href="https://bookish-adventure-nkylwye.pages.github.io/ko-flows/ko_flow_qsa.html"><img src="docs/flows/ko_flow_qsa.preview.svg" width="400" alt="Fuse · QSA decode, 8 → 2 kernels"></a><br><sub>Fuse · QSA decode, 8 → 2 kernels</sub></td><td align="center"><a href="https://bookish-adventure-nkylwye.pages.github.io/ko-flows/ko_flow_mono.html"><img src="docs/flows/ko_flow_mono.preview.svg" width="400" alt="Mega · decoder layer"></a><br><sub>Mega · decoder layer</sub></td></tr>
</table>

| Kind | Example | Play | Source |
|---|---|---|---|
| Single kernel | MoE gate_up grouped GEMM, Q4_K weights, Qwen4-35B-A3B shape, prefill | [open](https://bookish-adventure-nkylwye.pages.github.io/ko-flows/ko_flow_moe_q4k.html) | [`docs/flows/ko_flow_moe_q4k.html`](docs/flows/ko_flow_moe_q4k.html) |
| Single kernel | Compute-bound Q5_K × BF16 GEMM in SYCL-TLA | [open](https://bookish-adventure-nkylwye.pages.github.io/ko-flows/ko_flow_gemm_q5k.html) | [`docs/flows/ko_flow_gemm_q5k.html`](docs/flows/ko_flow_gemm_q5k.html) |
| Fuse | QSA decode: 8 fragmented kernels fused into 2 | [open](https://bookish-adventure-nkylwye.pages.github.io/ko-flows/ko_flow_qsa.html) | [`docs/flows/ko_flow_qsa.html`](docs/flows/ko_flow_qsa.html) |
| Mega | Fragmented ops into one fused, roofline-guided kernel | [open](https://bookish-adventure-nkylwye.pages.github.io/ko-flows/ko_flow_mono.html) | [`docs/flows/ko_flow_mono.html`](docs/flows/ko_flow_mono.html) |

<a id="pipeline-diagram"></a>
![Kernel Optimizer Pipeline & Harness](docs/images/pipeline.png)

Everything is measured, never assumed: correctness is gated before performance, every
speedup is re-measured by an agent that did not write the kernel, and the GPU clock is
locked and re-validated so a 1% delta is a real signal.

Validated end-to-end on the `sdp_decode_2phase` pilot: an eager-PyTorch decode-attention
baseline (52.4 ms) optimized to a 2-phase paged kernel at **38.5x / 94.2% roofline** and
integrated into `kernel_package` (run `pilot_sdp_decode_2phase_6`). A follow-up A/B on the
same golden ULT showed the LAIATH production chunk-fused q=1 shape at **97.4% roofline**
(see `experiments/sdp_fused_vs_split/`) — both numbers are the current reference points for
what this pipeline and its kernel skills can deliver.

> Internal use terms (internal trees): the notice in `an internal-only file`; see
> [Embargo](#embargo-internal-only-files).

---

## How to use — upstream pipelines

You are a pipeline-side agent (LAIATH, pytorch, or anything else) that wants a
kernel optimized by this workflow. **Read `workflow/user_discipline.md` first** — it is the
upstream caller's manual: 8 mandatory rules covering contract preparation, the post-run
transcript copy, resume discipline, and the full `final_status` catalog. In short:

1. **Prepare the Input Contract** per the preparation rules for your pipeline
   (`workflow/knowledge/contract_preparation_laiath.md` or
   `contract_preparation_pytorch.md`, indexed by `user_discipline.md` Rule 6):
   the contract's `io_buffers` **bin files must already exist** (inputs + a reference
   output produced by running the baseline once), `tolerance` must come from the user
   (never invented), and `pipeline.paths` must name real trees on disk.
2. **Launch** the workflow:
   ```js
   Workflow({
     scriptPath: "<KO_ROOT>/workflow/kernel_optimizer.workflow.js",
     args: { input_contract, workflow_dir: "<KO_ROOT>/workflow", run_id: "my_run" },
   })
   ```
3. **Read the result**: every run ends in one of the `final_status` values catalogued in
   `user_discipline.md` Rule 8 (`integrated` / `stopped_roofline_ceiling` are success;
   `refused`, `rejected_baseline_incorrect`, `halted_reference_suspected`,
   `halted_no_correct_attempt`, `halted_environment_drift`, `design_loop_exhausted`,
   integration `flagged`/`rejected` are caller-action halts).
4. **After the run**: run `workflow/copy_agent_transcripts.sh <transcript_dir> <run_id>`
   (never automatic), and on any halt fix the root cause and re-trigger with a **new
   `run_id`** — never `resumeFromRunId` a halted run (Rule 7/8), except `halted_infra`
   (gateway/quota failure): resume the same `run_id` with a new `resume_epoch`.

---

## Manual setup checklist (new machine/user — Linux)

Everything below is a one-time, per-machine or per-user manual step; none of
it is automated by the workflow (agents assume these hold). The Windows
boxes (B70/PTLH) follow the Windows-side notes in the toolchain skills
(`build.bat`, `launch_pytorch_xpu.bat`); this checklist is
the Linux path (example platform: a B60-class box — 4x Intel GPU
`8086:E210` = B60 20-XE, oneAPI 2025.3, torch 2.10.0+xpu wheel, device
xpu0 only).

1. **GPU device access** (root required once):
   `sudo usermod -aG render,video $USER`, then re-login (or `newgrp render`).
   Verify: `sycl-ls` lists the GPUs, and
   `python3 -c "import torch; print(torch.xpu.is_available())"` → `True`.

2. **Frequency-lock permission** (root required once): the sysfs freq files
   are root-writable only, so add a sudoers NOPASSWD rule for exactly the
   two knobs on the target card (card0 = xpu0 scope):
   ```bash
   echo '<user> ALL=(root) NOPASSWD: /usr/bin/tee /sys/class/drm/card0/device/tile0/gt0/freq0/min_freq, /usr/bin/tee /sys/class/drm/card0/device/tile0/gt0/freq0/max_freq' | sudo tee /etc/sudoers.d/ko-freq-lock
   ```
   Verify: `tools/lock_freq.sh 2400` → `LOCK_OK 2400 2400` (B60's locked
   operating point; B70=2600, PTLH=2100 per the `skills/HW/` skills), then
   `tools/lock_freq.sh restore`. Note: `xpu-smi` may be broken independent
   of permissions ("MMIOManager: Device not found" even as a render-group
   member) — sysfs is the guaranteed mechanism, not xpu-smi.
   Runs lock with `--save <TRACE_DIR>/freq_lock_state.json --watchdog-s
   86400` and the driver restores exactly the saved range on every exit
   path (final result field `freq_restored`). No root at all (e.g. a
   laptop): pass `meta.clock.allow_unlocked: true` plus the workload's
   measured clock (`user_discipline.md` Rule 12) and the run measures
   unlocked, grading against the measured-clock roofline.

3. **oneAPI Base Toolkit** (2025.3 tested) at `/opt/intel/oneapi`
   (override via `ONEAPI_ROOT`). Not on PATH by default — source
   `setvars.sh --force` in each shell, or use
   `skills/pipeline/pytorch/assets/launch_env.sh` which does it for you.

4. **Python env (caller-provided, per-run)** — conda/miniforge + a py3.12
   env with the XPU torch wheel. **You own the torch/oneAPI alignment**:
   the env's `intel-sycl-rt` runtime must match the oneAPI compiler that
   builds the kernels. The Input Contract's `pipeline.paths.python_env`
   names this env; the pipeline runs all PyTorch steps in it and never
   installs torch itself. Reference pairing (oneAPI 2025.3):
   ```bash
   conda create -p $HOME/conda/envs/vllm_xpu python=3.12 -y -c conda-forge
   $HOME/conda/envs/vllm_xpu/bin/pip install --index-url https://download.pytorch.org/whl/xpu \
       torch==2.10.0+xpu torchvision==0.25.0+xpu torchaudio==2.10.0+xpu
   ```
   **Why 2.10.0**: each torch+xpu wheel pins the exact `intel-sycl-rt`
   runtime it was built against (2.9.1 → 2025.2.1, 2.10.0 → 2025.3.1,
   2.13.0 → 2026.0.0). The oneAPI 2025.3 compiler's headers emit
   2025.3-only runtime symbols, so the env's runtime must be ≥2025.3 —
   torch 2.10.0+xpu is the wheel whose pin IS 2025.3.1, matching oneAPI
   2025.3 with no override. (If stuck on 2.9.1, `pip install
   intel-sycl-rt==2025.3.3` works but leaves pip metadata dirty.)
   **Critical**: run torch processes under `launch_env.sh` (torch mode) —
   do NOT put oneAPI libs on `LD_LIBRARY_PATH` for them (the pip wheel
   bundles its own runtime; shadowing it with the box's oneAPI breaks
   torch's import with loader version errors, and `setvars.sh` clobbers
   `CONDA_PREFIX` — the launcher restores your env). `KEEP_ONEAPI_LIBS=1`
   is only for standalone ULT binaries linked against the oneAPI runtime.
   The flashinfer-bench harness repo is only needed for harness-backed runs
   (baseline reproduction via `torch.xpu` alone works without it).

5. **Per-run manual steps** (unchanged, see the upstream rules above):
   produce the `io_buffers` bin files, fill the Input Contract with
   ABSOLUTE paths (`harness_repo`/`kernel_package`/`laiath_root`), ensure
   the clock is locked (the director does it via `tools/lock_freq.sh`),
   launch the Workflow, and after it finishes run
   `workflow/copy_agent_transcripts.sh <transcript_dir> <run_id>`.

---

## Architecture

The driver is a deterministic JS script; every judgment call is an LLM agent forced to
return schema-validated JSON. No agent ever decides what runs next. See the
[Kernel Optimizer Pipeline & Harness diagram](#pipeline-diagram) at the top of this README
for the overall picture.

*(WIP: that diagram shows additional roles — `Deep Implementor`, `Merger` — and
framing — "Optimization Loop" / "Graph Based State Memory" — that are either not yet
implemented or renamed in this repo; the ASCII diagram and the [Agents](#agents) table
below are the current source of truth for what actually runs.)*

```
                        args: { input_contract, workflow_dir, run_id }
                                          |
   ==========================  kernel_optimizer.workflow.js  ==========================
   ||  deterministic driver: budget loop, all branching, cost model, gates          ||
   ==================================================================================
                                          |
   [Director] ------> director_agent
                         contract schema + buffer reconciliation
                         tolerance screen: refuses near-bit-identical
                           tolerance on XMX/reduce-class ops, returns a
                           relaxation recommendation for upstream to discuss
                         lock clock (per-HW canonical: 2100MHz PTLH B390 / 2600MHz BMG B70)
                         bw_probe / xmx_probe vs canonical HW numbers
                         -> roofline.json          ---- refuse => run stops ----
                                          |
   [Reproduce]  -------> benchmark_agent
                         reproduces the baseline (Rust kernel ULT for LAIATH /
                         Python for pytorch) on real data
                         materializes the frozen C++ golden ULT (candidate harness)
                         -> node 0 (the tree root, the immutable speedup denominator)
                                          |
   [Optimization Track]        .-----------------------------------------.
                               |   one Design Loop attempt = one node    |
                               |                                         |
                    design_agent  --->  impl_agent  --->  verify_agent   |
                    picks base node     writes + builds   correctness 1st|
                    proposes 1 delta    (40 int. attempts) then perf     |
                    macro | micro       never measures     + 3-pass VTune |
                                                          (compute/stall/ |
                                                          mem, per-phase  |
                                                          computing-task  |
                                                          rows) + asm     |
                               |                                         |
                               '------- loop while budget remains -------'
                                          |
              driver-side gates (deterministic, never agent judgment):
                * env-drift gate    regression >20% -> re-measure base, halt on drift
                * roofline ceiling  >=97% confirmed over 3 rechecks -> stop early
                * budget cost model macro 2x / micro 1x / build failure free
                                          |
   [Integrate] --------> integration_agent
                         wires + builds the winner into the target pipeline, commits
                                          |
   [Report] -----------> report_agent  ->  <RUN_DIR>/report.html  (non-fatal)
```

Three properties fall out of this shape:

- **The driver owns control flow.** Every branch is a JS condition on a schema-forced
  field (`verdict`, `accepted`, `verified`, `loop_back.requested`). An agent cannot skip
  verification or declare its own success.
- **Roles live in markdown, not in the script.** The driver's prompt is generic — *"Read
  `roles/<role>.md` and follow it."* Each role file declares its own **skill surface**:
  exactly what it may read and what it must not. This is what keeps `design_agent` /
  `impl_agent` / `verify_agent` fully pipeline-agnostic, so the same loop serves both
  target pipelines.
- **Agents do their own filesystem work.** A Workflow script has no disk access, so every
  role writes its own trace envelopes and node files.

### Kernel Optimizer Interfaces

<img src="docs/images/interfaces.png" alt="Kernel Optimizer Interfaces" width="550">

Kernel Optimizer Interfaces: a set of JSON schemas describe a kernel's definition,
benchmark workload, solution, and evaluation results.

- **Definition**: provides the complete specification of the kernel, including the kernel
  metadata, input and output specifications, axes of input and output tensors, and a
  reference/baseline implementation.
- **Workload**: real payload coming from framework and E2E. Shape, dtype, input bin.
- **Solution**: the kernel implemented or optimized by kernel optimizer —
  plain SYCL, SYCL-ESIMD, or SYCL-TLA (CUTLASS-for-SYCL), depending on which
  backend the op/shape favors.
- **Evaluation**: function and perf result of the kernel.

*(WIP: the `definition` / `workload` / `solution` / `evaluation` terminology above does not
map 1:1 onto this repo's current schemas under `workflow/contracts/`, e.g. the
Input/Output Contract and per-node `design`/`impl`/`verify` envelopes; treat it as the
conceptual model the schemas are converging toward.)*

---

## The memory graph

The search memory is a **tree**, not a flat attempt log. One JSON file per node under
`<RUN_DIR>/memory/nodes/<node_id>.json`, incrementally filled by the three agents of that
attempt.

```
  node 0   baseline 122.29 ms                       (root, written by benchmark_agent)
    |
    +-- 1  macro   fused packed-KV split-K walk     30.8x   ACCEPTED
          |
          +-- 2  macro  DPAS/XMX first attempt      26.0x   rejected  --> ledger: create
          |
          +-- 3  micro  split-K + launch sweep      39.8x   ACCEPTED
                |
                +-- 4  macro  DPAS comeback         13.3x   rejected  --> graft_comeback
                +-- 11 macro  DPAS, VNNI corrected  31.6x   rejected  --> follow_up
                +-- 12 macro  SLM-published Q       38.4x   rejected  --> follow_up
                +-- 15 micro  DPAS launch re-sweep  40.2x   ACCEPTED
                      |
                      +-- 18 micro  lattice sweep   43.4x   ACCEPTED
                            |
                            +-- 20 micro  bank-conflict-free K  44.8x  ACCEPTED
                                  |
                                  +-- 26 micro  fp16 reduce, 3 WG  44.8x  ACCEPTED
```
*(illustrative tree from the `tq_sdp_decode` pilot; the `sdp_decode_2phase` pilot's
2-attempt run integrated a single macro node at 38.5x — see run `pilot_sdp_decode_2phase_6`.)*

**How the tree is grown.** `design_agent` picks its own `base_node_id` each attempt —
normally the current best accepted node, but it may backtrack to an ancestor when a whole
structural direction has failed. A node is `accepted` (and therefore branchable) only if
correctness passed **and** it beat its own base by ≥1%. Rejected nodes stay in the tree as
leaves: they are the record of what was already tried.

**Two speedups per node, deliberately.** `speedup_over_baseline` is always computed
directly against node 0 and never as a chain of ratios — it is the number that leaves the
system. `speedup_over_base` is local (vs. the parent) and only drives tree growth.

**The ledger** (`<RUN_DIR>/memory/ledger.json`) is what keeps a big structural bet alive
through an early regression. When a `macro` direction regresses, `design_agent` runs a
Reflect→Route judgment over the node's hardware counters and proposes a `ledger_action`
(`create` / `follow_up` / `park` / `graft_comeback`); the driver applies it and caps the
follow-up budget proportionally. In the tree above, DPAS fell to 26.0x and then 13.3x — a
pure speedup-pruned search kills it there — but the ledger carried it, and the entire
winning lineage (15 → 18 → 20 → 26) grew out of it.

Node file shape:

```jsonc
{
  "node_id": 20, "parent_id": 18, "node_type": "fixed", "status": "verified",
  "design": { "direction_class": "micro", "search_phase": "...", "pattern": {...},
              "tunable_params": [...], "prior_attempts_considered": [...],
              "impl_skill_recommendations": [...], "ledger_action": {...} },
  "impl":   { "build_status": "pass", "build_attempts": 2, "kernel_source_path": "..." },
  "verify": { "correctness": {...}, "perf": {...}, "hw_profile": {...},
              "phase_profiles": [...], "base_recheck": {...},
              "accepted": true, "workflow_target_met": true, "verified": true }
}
```

Full design rationale — cost model, backtrack nudge, sweep nodes, roofline ROI policy — is
in [`docs/design-loop-tree-search.md`](docs/design-loop-tree-search.md).

### Example: a real run's trace and report (`q4k_opt_b390`)

[![q4k_opt_b390 report preview](docs/images/q4k_opt_b390_report.png)](experiments/q4k_opt_b390/report.html)

*Preview of [`experiments/q4k_opt_b390/report.html`](experiments/q4k_opt_b390/report.html).
To see the full agent execution flow and the ledger, download the file and open it in a
browser.*

The run optimized LAIATH's `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m` (Q4_K dequant
GEMV, m=8, 6144×5120) on PTL B390. It went from 0.4785 ms to 0.1758 ms: **2.72x, 98.4% of
a memory-bound roofline**.

The run was driven in 6 passes (`q4k_opt_b390_20260821`, `_v2` … `_v6`). Each pass had its
own `run_id`, and all six grew the same tree.

The tree shows two branches:
- **DPAS branch** (nodes 1–8): plateaued at 1.91x.
- **Scalar decode-once branch** (node 9, a backtrack to node 0): produced the winner, node 10.

Nodes 11–15 branched off node 10 and none of them beat it. The checked-in report merges all
6 passes: the tree is the final state, and the flow is every pass's trace in order, with a
header for each pass.

**Where the trace lives.** Every run writes its own directory,
`workflow/.runs/<run_id>/`, under the repo (layout: [Run sandbox](#run-sandbox)). The
directory is gitignored. Only the report is checked in here, because a full run directory
is hundreds of MB to GB. Most of that is build scratch, ULT binaries, and agent
transcripts. This run's directory contains:

```
workflow/.runs/q4k_opt_b390_v6/
├── trace/
│   ├── 1_director_agent_{input,output}.json      step 1: REFUSED (meta.pipeline missing)
│   ├── 2_director_agent_{input,output}.json      step 2: accepted after the fix
│   ├── 3_benchmark_agent_{input,output}.json     baseline reproduced -> node 0
│   ├── 4_design_agent_… 5_impl_agent_… 6_verify_agent_…   one triple per attempt (node 11)
│   ├── …                                         nodes 12-15
│   ├── 19_integration_agent_{input,output}.json  winner (node 10) wired into LAIATH
│   ├── roofline.json                             director's roofline (memory-bound, 0.1697 ms)
│   └── memory_tree/<id>.json                     per-node snapshots taken during this pass
├── memory/
│   ├── nodes/0.json … 15.json                    the attempt tree (all passes)
│   ├── ledger.json                               structural-direction ledger (DPAS dead end)
│   ├── timing_convention.json                    canonical warmup 20 / iters 800
│   └── input_contract_fingerprint.json
├── scratch/impl_node11 … impl_node15/            per-attempt build scratch (large)
├── ult/                                          golden ULT + kernel_slot.cpp (large)
├── agent_transcripts/                            copied by copy_agent_transcripts.sh (large)
└── report.html                                   = experiments/q4k_opt_b390/report.html (merged)
```

Trace files are named `<step>_<agent>_{input,output}.json`. The step counter restarts in
every pass, so a node is identified by its `node_id`, not by its step number.

**Example 1: a trace envelope.** This is `trace/18_verify_agent_output.json` for node 15, a
sweep node. Long fields are trimmed.

```jsonc
{
  "envelope_version": "1.0", "agent": "verify_agent", "run_id": "q4k_opt_b390_v6",
  "step": 18, "node_id": 15, "base_node_id": 10, "node_type": "sweep",
  "correctness": { "checked": true, "passed": true, "metric": "max_rel_err", "measured": 0.000465116 },
  "perf": { "baseline_ms": 0.4785, "optimized_ms": 0.192949,
            "speedup_over_baseline": 2.4799, "speedup_over_base": 0.9112,
            "warmup": 20, "iters": 800, "roofline_pct": 87.95 },
  "sweep_results": [ /* 6 configs: chunk_size x prefetch_depth, each built + checked + timed */ ],
  "best_config": { "chunk_size": 128, "prefetch_depth": 2, "optimized_ms": 0.192949 },
  "accepted": false,            // 0.91x vs its base (node 10) -> stays a leaf
  "workflow_target_met": true, "verified": true,
  "loop_back": { "requested": false, "target": null, "reason": null },
  "hw_profile": { /* VTune compute / stall / memory passes */ },
  "description": "Sweep grid VL {128,256} x PREFETCH {0,1,2} on node-15 slot. ..."
}
```

**Example 2: a memory node.** This is `memory/nodes/10.json`, the winner. Each of the
three agents fills in its own section.

```jsonc
{
  "node_id": 10, "parent_id": 9, "node_type": "fixed", "status": "verified",
  "design": { "direction_class": "micro", "search_phase": "mid",
              "pattern": { "source": "skill",
                           "skill_path": "skills/kernel/kernel-developing/kernel_specific_skills/gemv-gguf-quant/SKILL.md",
                           "name": "chunk-level load/compute separation with one-chunk issue-ahead ...",
                           "rationale": "Node 9 ... is still load-chain-bound, not BW-bound ..." },
              "tunable_params": [...], "prior_attempts_considered": [...], "ledger_action": {...} },
  "impl":   { "build_status": "pass", "build_attempts": 3,
              "kernel_source_path": ".../workflow/.runs/q4k_opt_b390_v5/scratch/impl_node10/kernel_slot.cpp",
              "tunable_interface": [ { "name": "prefetch_depth", ... } ], "self_measurement": {...} },
  "verify": { "correctness": { "passed": true, "metric": "max_rel_err", "measured": 0.000465116 },
              "perf": { "optimized_ms": 0.175807, "speedup_over_original_baseline": 2.7217,
                        "speedup_over_base": 1.3294, "roofline_pct": 98.39 },
              "accepted": true, "workflow_target_met": true, "verified": true,
              "base_recheck": {...}, "hw_profile": {...}, "runs_ms": [...] }
}
```

---

## Agents

| Agent | Phase | Status | Responsibility |
|---|---|---|---|
| `director_agent` | Director | real | Contract validation, HW probes, clock lock, roofline baseline; may refuse |
| `benchmark_agent` | Reproduce | real | Reproduces the baseline on real data; bootstraps node 0 |
| `design_agent` | Design Loop | real | Picks the base node, proposes exactly one delta, owns the ledger |
| `impl_agent` | Design Loop | real | Writes + builds the candidate (C++ host + SYCL/SYCL-ESIMD/SYCL-TLA), 40 internal change-compile-run attempts (10 in lite mode) |
| `verify_agent` | Design Loop | real | Independent correctness → perf → 3-pass VTune HW matrix (compute/stall/mem, per-phase computing-task rows) → asm |
| `integration_agent` | Integrate | real | Wires, builds, and commits the winner into the target pipeline |

Only `benchmark_agent` and `integration_agent` are allowed to know
anything about the target pipeline (`workflow/knowledge/{laiath,pytorch}_pipeline.md`).
Every other role file explicitly forbids reading those documents.

### Knowledge

<img src="docs/images/knowledge.png" alt="Knowledge - Fine-grained coverage in different agents" width="650">

Agents load knowledge on demand:

- **Director** → Roofline.
- **Designer** → optimization_strategies, common, OP, HW config, case_learning,
  expert_skills.
- **Implementor** → OP, HW, profiling, build, partial common due to focus direction from
  Tech lead.
- **Verify** → profiling, build.
- **Benchmark** → pipeline, build.
- **Integration** → pipeline (build, e2e verify).

*(WIP: `case_learning` and `expert_skills` above do not yet exist as directories under
`skills/`; the current knowledge surfaces are `skills/optimization-strategy/`,
`skills/kernel/`, `skills/HW/`, `skills/roofline/`, and `skills/pipeline/`.)*

---

## Running

```js
Workflow({
  scriptPath: "<KO_ROOT>/workflow/kernel_optimizer.workflow.js",
  args: {
    input_contract: /* see examples/example_input_contract.json */,
    workflow_dir:   "<KO_ROOT>/workflow",   // absolute; a JS workflow can't read its own path
    run_id:         "my_run",
  },
})
```

Key `input_contract.meta` knobs:

| Field | Default | Meaning |
|---|---|---|
| `budget.attempts` | 10 | Float attempt budget (macro costs 2, micro 1, build failure 0). Setting it turns lite mode off |
| `lite_mode` | off | Opt-in lite mode for simple kernels — budget 2, impl attempts 10, macro 1x; first pass only (see below) |
| `optimization_strategy.mode` | `stop_at_threshold` | or `exhaust_budget_pick_best` |
| `optimization_strategy.target_speedup` | 1.1 | Clears `verified` |
| `optimization_strategy.roofline_ceiling_pct` | 97 | Universal early stop |
| `optimization_strategy.require_profiler` | false | `true` = stop with `stopped_profiler_unavailable` when the director's probe finds `profiler_level` below `full`; otherwise the run continues at `full` / `stall_asm` / `none` and every result carries `profiler_level` + `profiler_warnings` (see "Profiling preparation" below) |
| `optimization_strategy.in_tree_ab` / `in_tree_ab_max_runs` | `auto` / 4 | After a new best node, integration_agent re-times it with the pipeline's isolated cold bench (`pipeline.cold_bench`); less than half of the golden-ULT gain is a warning (the pipeline's data may differ); `gate` un-accepts the node, `off` disables |
| `io_buffers.input_bins[].touched_bytes_per_call` / `sweep_variants` / `sweep_justification` | — | Shared inputs (expert pool, KV cache): the slice one call reads must be cold in the golden ULT (variants or L3 flush) or justified; a warm unjustified slice rejects the baseline |
| `kernel.serving_range` | — | `{axis: [min, max]}`: benchmark generates boundary cases there (plus dispatch thresholds); gated for designs with `grid_geometry_change` |
| `max_no_improve` | 6 | Backtrack nudge threshold (a nudge, never a forced rule) |
| `hints` | `[]` | Free-text HW/algorithmic steer read by design/impl only |
| `kernel.fusion_scope` | `free` | `mega` (≤ `max_kernels_per_call` launches per call per rank) / `one_kernel` (exactly 1) / `keep_stages` are enforced after every verify (launch count); `free` = design decides |
| `kernel.mega` / `kernel.mono` | absent | `true` = `fusion_scope: "mega"` (one concept: megakernel = monokernel, at most `max_kernels_per_call` kernels per call per rank); also makes the run a megakernel run (impl on opus). User_discipline Rule 13 |
| `kernel.max_kernels_per_call` | 8 | only with `mega`: launch limit per call per rank, all queues counted, 1..8 |
| `kernel.stages` | — | A module's existing stages (`name`, `ops`, `baseline_symbol`, `allreduce_after`): per-stage baseline times |
| `kernel.capture_safe` | false | Kernel will be replayed from a graph: no per-call host arguments / host work (verify step 3c, enforced) |
| `support_cases` | `[]` | Other shapes the same kernel must serve; the top level is the focus (only it is optimized). Each case: same correctness gate (mandatory); where a baseline was timed, > 1.5x slower rejects the node, slower within warns. Dynamic shape keys at run time, static ones as constants (`kernel.shape_binding`). user_discipline.md Rule 14 |
| `baseline.stage_chain` | — | Module baseline = the chain of existing kernels (`callable`, `launcher` under TP); or `no_chain_reason` |
| `baseline.start_kernel` | — | Module run that continues from an existing / earlier-delivered kernel: it is the comparison object (`kind: existing_kernel`, `source_path` = its golden-ULT slot; `needs_port`, `port_notes`). Gates and the reported speedup are over it, the chain is the oracle + `speedup_over_chain`; no gain => `no_gain_over_start`. user_discipline.md Rule 13 item 9 |
| `baseline.ref_source` | `upstream_reference` | `stage_chain_dump` (reference dumped from the production chain) only for mega/mono modules, with `ref_crosscheck` |
| `platform.tp` | — | Tensor parallel: `size`, `comm`, `allreduces_per_call`, `allreduce_bytes`; per-rank `io_buffers` (`rank_paths`, `shard_axis`, `full_path`) |
| `io_buffers.output_bins[].inplace_of` | — | Output that IS an input after the call (KV-cache write); every output, in-place ones included, is gated |

### Lite mode

`"lite_mode": true` in `input_contract.meta` runs a shorter search for simple
kernels (full rules: `workflow/user_discipline.md` Rule 11):

| | Full (default) | Lite |
|---|---|---|
| Design Loop budget | 10 | 2 |
| impl_agent internal attempts per node | 40 | 10 |
| `macro` attempt cost | 2x | 1x |

Golden ULT, correctness gate, and timing are unchanged. Lite mode turns
itself off when `budget.attempts` is set explicitly, and on every resume
(first pass only) — resuming a lite run is how you continue it in full mode on
the same tree. "Simple" = one side of the roofline dominates by >= 100x
(`roofline_calc.py`'s `lite_mode_fit`, ROI table rows 1-2 / 12-15); a lite run
on a non-simple kernel gets a director warning, not a refusal. Fewer attempts
can stop short of the optimum — use it for simple kernels, small fusions, or
kernels with a small end-to-end share. The resolved mode is in every final
result (`run_mode`) and at the top of `report.html`.

Working pilots live under `workflow/pilot_cases/` (`rmsnorm`, `tq_sdp_decode`,
`sdp_decode_2phase`). Each pilot dir shows the full contract-preparation pattern:
`gen_pilot_data.py` (input + reference bins), `baseline_measurement.json`,
`input_contract.json` — see `workflow/user_discipline.md` Rule 6 for the
preparation contract when constructing a new one.

### Run sandbox

One absolute, `..`-free directory per run — no agent ever invents a path at the repo root:

```
workflow/.runs/<run_id>/
├── trace/              <step>_<agent>_{input,output}.json  — every envelope
│   ├── roofline.json
│   └── memory_tree/    per-node snapshots
├── memory/
│   ├── nodes/<id>.json + <id>.cpp      the attempt tree
│   ├── ledger.json                     structural-direction ledger
│   └── input_contract_fingerprint.json
├── scratch/            build scratch
├── agent_transcripts/  (see below)
└── report.html         auto-generated: SVG tree + full agent execution flow
```

`.runs/` is gitignored — run artifacts never enter the repo.

### Required post-run step

`report.html` is generated automatically. The raw per-agent JSONL transcripts **cannot**
be: the harness only reveals their location as the return value of the `Workflow()` call
itself, which the running script has no way to see. Every caller must do this themselves:

```bash
workflow/copy_agent_transcripts.sh <transcript_dir_from_the_launch_result> <run_id>
# -> workflow/.runs/<run_id>/agent_transcripts/
```

The workflow's own return value carries a `post_run_required_step` field restating this.
Calling this workflow from outside the repo? Read `workflow/user_discipline.md` — it carries
the same guarantee from any working directory, plus the contract-preparation rules
(Rule 6) and the full `final_status` catalog (Rule 8).

### Profiling preparation (one page, before a run)

KO never refuses a run for profiling; it runs at the level the host offers and reports
what is missing. Levels: **`full`** (per-kernel counters: VTune gpu-hotspots overview, or
vtune-lite `-q`; plus stall sampling and asm), **`stall_asm`** (no counters; stall sampling
and/or ocloc asm -- verify still collects them for every accepted node), **`none`**. Check a
host with `bash tools/profiler_preflight.sh` (read-only; `--collect
tools/bw_probe/bw_probe.exe --result-dir <dir>` adds one real collection). Most items need a
user with sudo or docker rights, before the run:

| Item | Who | Rights | Lasts |
|---|---|---|---|
| `sudo sysctl -w dev.xe.observation_paranoid=0` | user | sudo | until reboot (`/etc/sysctl.d/` only after agreeing with the other users of a shared box) |
| intel-metrics-discovery (`libigdmd.so`) + `libdrm2` in the host / container image (VTune: "neither libigdmd.so nor libmd.so was found" without them); intel-metrics-library too for vtune-lite | user | sudo (apt; .deb from the kobuk-team/intel-graphics PPA) | once per image |
| `-knob target-gpu=<dGPU>` on a host with an iGPU or several GPUs (spelling from the preflight / `vtune -help collect gpu-hotspots`) | KO agents | none | per run |
| container access to the observation stream: `docker exec --privileged <ctr> <cmd>` for the profiled process, or `--privileged` / `--cap-add PERFMON --device /dev/dri` at creation | user | docker | container lifetime |
| vtune-lite build (alternative when VTune counters fail) | KO agent | none | once |
| `sudo sysctl -w kernel.yama.ptrace_scope=0` | user | sudo | until reboot -- probably not needed (VTune launches the app) |
| clock lock (`tools/lock_freq.sh`) | user / director | sudo | until reboot -- not a profiling prerequisite; without it verify runs the A/B noise gate |

Which items each level needs (inferred from the profiling skill and past runs; to be
verified on hardware item by item):

| Level / data | Needs | Does not need |
|---|---|---|
| `stall_asm` (stall sampling + asm) | nothing: VTune source-analysis stall sampling ran with rc=0 in an unconfigured container; asm is offline (ocloc) | every item above |
| `full` via VTune (overview: XVE active / stall / idle, DRAM / L3 bandwidth) | `observation_paranoid=0`, metrics-discovery + libdrm in the container, target-gpu on a multi-adapter host (measured on a B70 host; overview worked without `--privileged`, `full-compute` failed while overview / instruction-count / stall sampling worked) | vtune-lite, metrics-library |
| `full` via vtune-lite | the same + intel-metrics-library + a vtune-lite build (+ privileged process in a container) | VTune |

The final result carries `profiler_level`, `profiler_warnings` and `profiling_report_required`;
the calling pipeline must end its optimisation report with a "Profiling 工具缺失 / profiling
tools missing" section (level used, which conclusions are inferred, the user's commands,
nodes to re-profile) -- `workflow/user_discipline.md` Rule 15.

### Measurement trust (what the driver checks besides speed)

- **Cold touched slice**: shared golden-ULT inputs (expert pool, KV cache) are cold only when the
  slice one call reads is >= 4 x L3, rotated by per-copy variants, or flushed (`--l3-flush`);
  benchmark reports `perf.cache_state`, a warm unjustified slice rejects the baseline.
- **In-tree A/B**: each new best node is re-timed by the pipeline's own isolated cold bench;
  a gain that does not reproduce un-accepts the node and enters the ledger.
- **Noise gate**: with the clock unlocked a node is accepted only if its interleaved A/B gain
  exceeds 2x the spread (`noise_bound` otherwise).
- **Boundary cases**: a design that changes the launch grid is gated on generated edge shapes.
- `report.html` shows all of it in the "Measurement trust" card. Design notes:
  `docs/design-loop-tree-search.md`.

---

## Layout

```
kernel_optimizer/
├── workflow/
│   ├── kernel_optimizer.workflow.js   the deterministic driver (entry point)
│   ├── user_discipline.md             upstream caller's manual (contract prep,
│   │                                  post-run steps, final_status catalog)
│   ├── roles/                          one role file per agent
│   ├── contracts/                      JSON Schemas for every inter-agent envelope
│   ├── knowledge/                      pipeline docs (isolated) + contract-prep rules
│   │                                  + golden-ULT templates (kernel_ult_cpp)
│   ├── tools/                          roofline_calc.py, curate_hw_profile.py,
│   │                                  generate_report.py
│   ├── pilot_cases/                    runnable end-to-end cases
│   ├── .ult_cache/                     per-kernel golden-ULT build cache (gitignored)
│   └── copy_agent_transcripts.sh
├── skills/
│   ├── kernel/kernel-developing/       basic / specific / toolchain kernel skills
│   ├── pipeline/pytorch/               PyTorch-XPU build + kernel_package how-to (assets)
│   ├── HW/xe3-ptl-12xe-b390/           measured canonical HW numbers for Xe3-PTL 12XE contracts (Arc B390)
│   ├── HW/bmg-b70/                     measured canonical HW numbers for Xe2-BMG B70 contracts (Arc Pro B70)
│   ├── HW/bmg-b60/                     measured HW numbers for Xe2-BMG B60 contracts (PCI E210)
│   ├── HW/bmg-b65/                     measured HW numbers for Xe2-BMG B65 contracts (Arc Pro B65, PCI E222)
│   ├── HW/cri/ -> an internal-only file   internal platform HW numbers (internal only)
│   └── roofline/                       roofline model + ROI classification
├── tools/                              native probes: bw_probe, xmx_probe, cache_probe, lock_freq, xpu_card (xpu index -> DRM card)
├── docs/                               design-loop-tree-search, contracts, retry-loopback
├── experiments/                        A/B studies (e.g. sdp_fused_vs_split)
└── examples/                           sample Input Contract
```

### Embargo (internal-only files)

Internal-only files are not in this tree. They live in the repository-root `embargo/`
directory, at the same kernel_optimizer-relative path they would have here. Today those
are the Windows frequency-lock scripts, the DGTuner and GTPin kits they need, and the
`gtpin-profiling` skill. Docs and role files write that location as `an internal-only file<path>`.
`<embargo>` is given relative to this kernel_optimizer root:

| Repository | `<embargo>` |
|---|---|
| standalone repo (this directory is the repository root) | `embargo` |
| LAIATH (`skills/optimization/kernel_optimizer`) | `../../../embargo/skills/optimization/kernel_optimizer` |

How the pointers resolve:

- **Workflow agents** get the resolved directory as the `EMBARGO_DIR` input.
  `kernel_optimizer.workflow.js` derives it from `KO_ROOT`: a `KO_ROOT` ending in
  `skills/optimization/kernel_optimizer` is LAIATH, anything else is the standalone repo.
- **Any other reader** (a LAIATH harness agent, a person): every file that uses `an internal-only file`
  ends with a one-line path legend that gives both locations.
- **The other direction**: an embargoed file that points back into the public tree writes
  `<ko>/<path>` (the kernel_optimizer root). Never use a `../` link across the `embargo/`
  boundary, because its depth differs between the two repositories.
- **Check**: `python3 tools/check_embargo_refs.py` resolves every `an internal-only file` and `<ko>/`
  pointer for the layout it runs in, checks that each such file carries the legend, and
  rejects `../` links that cross the boundary. Run it before a PR that touches either side.

## Temp files (SDL)

Nothing in kernel_optimizer writes to the system temp directory (`/tmp`, `/var/tmp`, `/dev/shm`, `%TEMP%`,
`C:\Windows\Temp`) or to a self-made folder such as `C:\tmp_ko`:
- **Workflow runs**: every agent gets `TMP_DIR` = `RUN_DIR/tmp` next to `SCRATCH_DIR`, writes temp files only
  there, and sets `TMPDIR` / `TEMP` / `TMP` to it in every shell, so icpx / icx / ocloc, VTune, vtune-lite and Python
  `tempfile` follow (driver prompt "Temp files", role files).
- **Scripts and skill assets**: the checkout temp root, `<LAIATH checkout>/.laiath/tmp/run` when kernel_optimizer
  sits inside LAIATH, else `<kernel_optimizer checkout>/.tmp/run` (gitignored).
- **Check**: `python3 tools/check_tmp_writes.py` scans every tracked script, skill asset and doc; a hit is a fix or
  an allowlist entry with a reason (remote vLLM payloads, the rule's own prose). Run it before a PR.

An open-source export is the tree without `embargo/`. Pointers to `an internal-only file...` then lead
nowhere, which is expected (the check reports them and passes); the workflow falls back
where it needs to (no Windows frequency lock: measure unlocked, `freq_stable:false`). Rules
and contents: `an internal-only file`.

## Docs

| File | What it covers |
|---|---|
| [`docs/design-loop-tree-search.md`](docs/design-loop-tree-search.md) | **Source of truth** for the tree, cost model, ledger, roofline policy, stop conditions |
| [`docs/contracts.md`](docs/contracts.md) | Envelope schema design and rationale |
| [`docs/retry-loopback-status-types.md`](docs/retry-loopback-status-types.md) | Loop-back edges and status enums |
| [`CLAUDE.md`](CLAUDE.md) | Repo guide auto-loaded for agents working inside this repo |

Read `docs/design-loop-tree-search.md` before modifying the Design Loop, its schemas, or
`roles/{design,impl,verify}_agent.md`.

---

## License & Usage

See the `LICENSE` file at the repository root. Internal trees: see also the internal
use notice in `an internal-only file`.

