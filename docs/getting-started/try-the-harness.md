---
type: reference
---

# Try the harness

Time: ~10 min to set up · You need: Git, Python 3.10+, Claude Code

> **Looking to build and run the inference server directly instead?** See [Try the engine](try-the-engine.md).

The **LAIATH harness** is a staged, hook-enforced engineering workflow built on [Claude Code](https://claude.com/claude-code). You describe a goal in plain language; the harness classifies the work, creates an isolated feature branch, routes each step to a specialist subagent, enforces reviews and test tiers, and leaves an auditable paper trail in the repository.

<p align="center">
  <img src="../assets/harness-overview.svg" alt="How a LAIATH Harness Session Works" width="100%">
</p>

### What you will end up with

After one harness run, you have:
- **Clean code on an isolated branch** (`feat/<slug>` inside `.laiath/tmp/worktrees/<slug>` — your `main` checkout is never touched).
- **Verified evidence** (scope, design plan, code review findings, and recorded test runs under `.laiath/tasks/<MM-DD-slug>/`).
- **A live browser dashboard** (`/laiath:harness-monitor` at `http://127.0.0.1:18799/`) showing active stages, progress, and test verdicts.

**On this page:** [Key terms](#key-terms-in-plain-english) · [1. Set up](#1-set-up-in-5-minutes) · [2. Run a session](#2-run-your-first-session) · [3. Pick a task type](#3-pick-your-task-type--prompt) · [4. What a task leaves behind](#4-what-a-task-leaves-behind) · [5. Common snags](#5-stuck-common-snags--quick-fixes) · [6. Further reading](#6-where-to-read-more)

---

### Key terms in plain English

| Term | Plain meaning in LAIATH |
| --- | --- |
| **Main orchestrator** | The top-level Claude Code session you talk to. It writes no production code; it plans orchestration, dispatches subagents, logs decisions, and commits reviewed stages. |
| **Subagent** | A focused AI worker (defined in `.claude/agents/`) with a single job and scoped permissions — e.g. `scope`, `plan`, `implement`, `kernel-design-impl`, `check`, `debug`, `runner`, `executor`. |
| **Worktree** | A separate git working copy under `.laiath/tmp/worktrees/<slug>` on branch `feat/<slug>`. Multiple sessions can run in parallel without colliding or modifying `main`. |
| **Hook gate** | A Python check in `.claude/hooks/` that Claude Code runs automatically before/after tool calls (for example, blocking `implement` until `scope` and `red-team` pass). |
| **Build+ULT** | One dedicated stage that compiles the touched crates and runs the selected unit-level tests (ULT) once, before end-to-end tests start. |
| **Validation tiers** | Ordered end-to-end test groups: `prep` (one-shot baseline/setup) → `tier0` (fast smoke gate, <= 5 min/case) → `tier1` (standard checks) → `tier2` (heavy & perf sweeps). Each tier runs only after the previous one passes. |
| **Epic / Path mode** | How large work splits into sequential `Quality → Perf` sessions: **Epic mode** creates child sessions with copy-paste prompts (`session-prompts.md`); **Path mode** runs sequential stages inside one task (`path-handoff.json`). |

---

## 1. Set up in 5 minutes

You only need **Step 1** to use the harness for planning, scoping, code review, documentation, research, or driving a remote GPU box. Do **Step 2** only if you will compile or run the C++/Rust/SYCL engine on this machine.

### Step 1 — Create the Python virtual environment (required)

**Run in:** repository root · **Safe to repeat:** yes

#### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-harness.txt
```

Verify the environment:

```bash
.venv/bin/python -c "import yaml, jsonschema, pytest, requests, pypdf; print('OK')"
```

You should see:

```text
OK
```

Put `.venv/bin` first on `PATH` in the shell where you launch Claude Code (hooks invoke `python -I ...` from `PATH`):

```bash
export PATH="$PWD/.venv/bin:$PATH"
```

#### Windows (CMD)

```cmd
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-harness.txt
.venv\Scripts\python.exe -c "import yaml, jsonschema, pytest, requests, pypdf; print('OK')"
```

Activate the venv (`call .venv\Scripts\activate.bat`) before starting Claude Code.

| If you see | It means | Do this |
| --- | --- | --- |
| `No module named 'yaml'` | Claude Code launched with system Python instead of `.venv` | Put `.venv/bin` (Windows: `.venv\Scripts`) first on `PATH`, then restart Claude Code |
| `python3 -m venv` fails on Ubuntu | `python3-venv` package is missing | Run `sudo apt update && sudo apt install -y python3-venv python3-pip`, then retry |
| Proxy timeout during `pip install` | Stale `HTTP_PROXY` / `HTTPS_PROXY` | Unset both outside a corporate network, or export your working proxy first |

### Step 2 — Engine & GPU toolchain (only for local builds / GPU runs)

Reading, scoping, planning, reviewing, docs, and research run on any laptop without a GPU. To compile and test engine code locally, you need **Rust 1.88.0**, **Intel oneAPI Base Toolkit 2026.1.0**, and a **Panther Lake iGPU** or **Arc Pro B70** driver.

Check whether this box is already ready (after loading oneAPI if installed):

```bash
sycl-ls
```

If `sycl-ls` does not list a `[level_zero:gpu]` device (or `cargo --version` is not `1.88.0`), install the toolchain from [the Pre-Flight Guide](../setup/PREFLIGHT_GUIDE.md) (Linux steps 3–9 or Windows steps 4–9), then return here.

> **Interactive vs. headless install rule:**
> - **Interactive sessions:** Nothing installs software for you. At session start, `.claude/hooks/session-start.py` checks only Python >= 3.10, harness packages (`pyyaml`, `jsonschema`, `pytest`, `pypdf`, `requests`), and `cargo` on `PATH` — and points to the install guide if anything is missing. Full GPU/oneAPI readiness is checked per task by `host_ready.py`.
> - **Headless runs (`LAIATH_HEADLESS_GOAL=1`):** Nobody is at the keyboard, so the agent automatically runs `./tools/setup/bootstrap_env.sh --approved` (Windows: `tools\setup\bootstrap_env.bat --approved`) for user-mode setup and logs every installed package; see [Headless runs](../setup/HEADLESS_RUN.md).
> - **Other AI coding tools:** `AGENTS.md` carries the same rules and `.laiath/scripts/` work in any shell, while hook enforcement, custom subagent cards, and `/laiath:*` slash commands are Claude Code–specific.

✅ **Checkpoint:** Your harness environment is ready. Safe to stop here and come back later.

---

## 2. Run your first session

### Step 1 — Start Claude Code in the repository root

**Run in:** repository root (with `.venv` on `PATH`) · **Safe to repeat:** yes

```bash
claude
```

When Claude Code opens, the session-start hooks automatically load the workflow rules and check your `.venv`. If everything in Step 1 succeeded, no `STOP` pre-flight warning appears and you are ready to type your goal.

### Step 2 — Paste a goal (you do not drive stages by hand)

Paste a plain-language prompt — or copy one of the ready-made templates from [`docs/getting-started/prompts/`](prompts/README.md). The harness handles the orchestration automatically:

1. **Classifies the task** — creates `.laiath/tasks/<MM-DD-slug>/` and records a task type (if you name the type, e.g. *"Task type: debug"* or *"Small feature (lite)"*, it uses it directly).
2. **Isolates the work** — creates a git worktree at `.laiath/tmp/worktrees/<slug>` on branch `feat/<slug>`. Your `main` branch stays clean.
3. **Runs the stages for that type** — enforces gates via hooks (for example, `plan` cannot start until `scope` validates on heavy tasks; `implement` is blocked until `red-team` passes).
4. **Validates and commits** — commits one clean cluster per stage/fix on `feat/<slug>` (subagents never commit; only Main commits after review/tests).

### What the harness decides itself vs. when it asks you

| Handled automatically (no interruption) | Always asks you (one question at a time) |
| --- | --- |
| Technical trade-offs & design choices (logged in `.laiath/.option-pipeline/ledger.jsonl`) | **Credentials & secrets** (tokens, passwords, private keys — never written into task files) |
| Picking candidate GGUF files, reference repos, and work-package splits | **Resource access** (private repos, remote GPU box access, missing offline files) |
| Writing code, tests, debugging failures, and re-running failed cases | **External authorizations** (installing tools outside the env list, purging task archives, claim-gate bypasses) |
| Local commits on `feat/<slug>`, non-force push of `feat/<slug>`, and creating a PR | **Built-in stage confirmations:** `platform-confirm` (new hardware profile), `roadmap-confirm` (Epic/Path plan), `pr-run-confirm` (running external PR code), and `fix-publish` (`R7` PR fix publish) |
| *(Never done automatically)* | **Protected git ops:** merging into `main`, releases, force-pushes, or unresolvable option-pipeline ties |

### Step 3 — Watch progress while a task runs

Every command below is **read-only and safe to repeat** from the repository root (or inside the task worktree):

1. **Open the live browser dashboard** (inside Claude Code):
   ```text
   /laiath:harness-monitor
   ```
   You should see:
   ```text
   Harness monitor: http://127.0.0.1:18799/
   PID: 12345   Log: .laiath/tmp/monitor-18799.log
   Stop: /laiath:harness-monitor stop 12345
   ```
   Open that URL in your browser to see the live flow graph, active stage, and test pass/fail status. Here is what a completed `feature-lite` run looks like in the dashboard:

   <p align="center">
     <img src="../assets/harness-monitor-example.svg" alt="LAIATH Harness Monitor Dashboard — Real Lite Run Example" width="100%">
   </p>

2. **Check the current stage and what is missing** (in another terminal):
   ```bash
   python .laiath/scripts/stage_io.py next .laiath/tasks/<task>
   ```
   Sample output (when all stage checks are satisfied, or showing the next required step):
   ```text
   STAGE-IO next: S3 scope -> dispatch the scope agent to write scope/scope.json and validate it
   STAGE-IO S3 produces scope-sealed missing: scope.json not found
   ```

3. **Check validation test status** (for any task with a `validation-testset.yaml`):
   ```bash
   python .laiath/scripts/validation_status.py summary .laiath/tasks/<task>
   ```
   Prints a `VALIDATION_SUMMARY {...}` JSON line with `gate_ready`, per-tier pass counts (`prep`, `tier0`, `tier1`, `tier2`), and whether results match `HEAD`.

4. **Inspect decisions the harness made on its own**:
   ```bash
   python .laiath/scripts/decide.py list
   ```
   Sample output:
   ```text
   ID                           TIER   CHOSEN           ESC  PIPELINE           LINEAGE        SUBJECT
   ----------------------------------------------------------------------------------------------------
   <decision-id>                T0     q4-k-m           -    -                  ld-1a2b3c...   Model quantization selection...
   ```

5. **Re-anchor a long interactive session** (inside Claude Code):
   ```text
   /laiath:rules-reminder
   ```

### Safety & how to undo a task

- **Your `main` branch is untouched.** All tracked edits live in `.laiath/tmp/worktrees/<slug>` on branch `feat/<slug>`.
- **Safe cleanup after a task finishes** (keeps the git branch and all `.laiath/tasks/<task>/` artifacts, and salvages per-worktree ledgers; add `--allow-unpushed` for local-only branches):
  ```bash
  python .laiath/scripts/worktree_finish.py <slug> --remove
  ```
- ⚠️ **Destructive cleanup:** `worktree_finish.py <slug> --purge` deletes saved archives, branches, or task directories. It is refused unless backed by an explicit user-approved decision record — the harness never purges on its own.

✅ **Checkpoint:** You can start a session, watch it in the browser, check its status, and clean up safely.

---

## 3. Pick your task type & prompt

The harness matches your goal to one of four workflow shapes so small tasks stay fast while large engine changes get full gating. Pick your task type below and open its standalone prompt file for the full stage tree, copy-and-fill template, and filled-in example.

<p align="center">
  <img src="../assets/harness-workflows.svg" alt="LAIATH Harness Workflows by Task Type" width="100%">
</p>

### Quick router: what are you trying to do?

| If you want to… | Task type | Workflow shape | GPU needed? | Prompt template & example |
| --- | --- | --- | --- | --- |
| Bring up a new LLM or GGUF architecture | `model-enable` | Heavy (`S0`–`S10`, GGUF analysis, Epic `Quality → Perf`) | Yes (build + validate) | [`prompts/model-enable.md`](prompts/model-enable.md) |
| Build a major engine feature, API/format change, or perf target | `feature-enable` | Heavy (`S0`–`S10p`, Path mode, mandatory perf sweep) | Yes | [`prompts/feature-enable.md`](prompts/feature-enable.md) |
| Add a small engine feature (`<= 2` work packages, `<= ~8` files, no contract/perf) | `feature-lite` | Lite (`plan-lite`, Build+ULT, `check` \|\| `tier0`) | Yes (E2E) | [`prompts/feature-lite.md`](prompts/feature-lite.md) |
| Fix a bug or failing command (1–10 failing cases) | `debug` | Lite (reproduce → `debug` fix → Build+ULT → verify) | Matches bug | [`prompts/debug.md`](prompts/debug.md) |
| Review an external pull request before merge | `pr-review` | Fixed `R0`–`R7` (audit, parity tests, score, <= 2 fix rounds) | Yes (for `R4` runs) | [`prompts/pr-review.md`](prompts/pr-review.md) |
| Profile and speed up an already quality-ready model/feature | `perf` session | `profiling` → `kernel-perf-optimization` → R2R >= 2x | Yes | [`prompts/perf-optimize.md`](prompts/perf-optimize.md) |
| Edit or refactor documentation | `doc` | Direct (`implement` → `check`) | No | [`prompts/doc.md`](prompts/doc.md) |
| Run a benchmark, probe, or A/B measurement (no code change) | `experiment` | Direct (`runner` / `executor` → raw logs) | Matches test | [`prompts/experiment.md`](prompts/experiment.md) |
| Change harness scripts, hooks, tooling, or investigate | `general` | Main composes shortest flow (needs `Definition of done`) | Usually no | [`prompts/general.md`](prompts/general.md) |
| Study a paper or compare designs (interactive, no code) | `--workflow research` | Research `R1`–`R6` (Frame → Read → Synthesize → Audit) | No | [`prompts/research.md`](prompts/research.md) |

**Three quick rules to keep in mind:**
- **Lite auto-upgrade:** `feature-lite` upgrades to `feature-enable` if `plan-lite` finds `> 2` work packages, `> ~8` files, an API/contract change, or a perf target (unless you explicitly request lite mode in your prompt).
- **Quality before perf:** `perf` sessions (`profiling` → `kernel-perf-optimization`) are strictly for models or features that already pass quality validation — never for new bring-up or bug fixes.
- **SYCL kernel boundary:** `debug` owns root-cause diagnosis across every layer, while SYCL kernel edits and `>= 2x` determinism reviews always belong to `kernel-design-impl`.

### Optional: manual task & worktree commands

You normally let Main run these for you, but running them by hand shows the exact lifecycle:

```bash
python .laiath/scripts/task.py create "<title>" --slug <slug> --type <type>
python .laiath/scripts/task.py start .laiath/tasks/<MM-DD-slug>
python .laiath/scripts/worktree_create.py <slug> --task .laiath/tasks/<MM-DD-slug>
cd .laiath/tmp/worktrees/<slug>
```

> `worktree_create.py --task ...` automatically records `base_commit` and configures the shared `.laiath/tmp/cargo-target` build cache. Only run `task.py set-base-commit .laiath/tasks/<MM-DD-slug>` manually after a git rebase.

Helpful inspection commands:

```bash
python .laiath/scripts/task.py set-type .laiath/tasks/<task> <type>   # re-type later (e.g. general -> feature-enable)
python .laiath/scripts/stage_io.py next .laiath/tasks/<task>          # exact next stage & missing items for this task
python .laiath/scripts/stage_io.py order --ids                        # compact list of all stage IDs (S0..S10p, R0..R7)
```

---

## 4. What a task leaves behind

Task records live under `.laiath/tasks/<MM-DD-slug>/` (untracked by git; symlinked into every worktree so they survive worktree removal). Promote anything lasting to `docs/`.

```text
.laiath/
├── tasks/<MM-DD-slug>/             # Durable task folder (survives worktree removal)
│   ├── task.json                   # Metadata: task_type, branch, worktree path, base commit
│   ├── prd.md                      # Your request, goal, and Definition of done
│   ├── scope/scope.json            # [heavy] In-scope / excluded components (pr-review: pr-scope.json)
│   ├── analysis-summary.md         # [heavy] Scope & roadmap summary (epic: session-prompts.md)
│   ├── plan.md  (or plan-lite.md)  # Design decisions, contracts, and work-package briefs (wp/)
│   ├── validation-testset.yaml     # Designed test cases (prep / tier0 / tier1 / tier2)
│   ├── validation-status.json      # Derived gate_ready / gate_clear summary at HEAD
│   ├── check-findings.md           # Independent review verdicts (pr-review: review-report.md)
│   └── research-report.md          # [research] Cited synthesis & review log
├── .option-pipeline/ledger.jsonl   # Decisions & reasoning logged via decide.py
├── cache/                          # Per-checkout cache: refs/, venvs/, bulk scratch (LAIATH_CACHE_DIR)
└── tmp/                            # Isolated gitignored scratch (laiath_tmp.py)
    ├── cargo-target/               # Shared Cargo build cache across worktrees
    └── worktrees/<slug>/           # Isolated git worktree on branch feat/<slug>
```

> **Optional claim audit:** By default, claim-audit mode is `off` (check with `python .laiath/scripts/claim_funnel.py mode`). Only a human can switch it to `full` (`claim_funnel.py mode full`), which adds `claims/<agent>-<slug>.yaml` verification before `implement`.

---

## 5. Stuck? Common snags & quick fixes

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Startup shows `[PRE-FLIGHT NOTICE] STOP` for `pyyaml` or `jsonschema` | Claude Code is using system Python instead of `.venv` | Create `.venv` (Section 1 Step 1), put `.venv/bin` first on `PATH`, and restart Claude Code |
| A hook denies a tool call (e.g. `plan` denied before `scope`, or `implement` denied before `red-team`) | A stage gate is doing its job | Read the `NEXT:` line inside the denial — it names the exact missing artifact or command |
| `host_ready.py` reports missing `cargo`, `oneapi`, or GPU runtime | Running on a CPU-only laptop or unconfigured Linux host | Name a remote GPU box in your prompt, or finish Linux steps 3–9 / Windows steps 4–9 in [`PREFLIGHT_GUIDE.md`](../setup/PREFLIGHT_GUIDE.md) |
| Need to resume a task in a brand-new Claude Code window | Each session has its own pointer and never auto-inherits an old task | Run `python .laiath/scripts/task.py resume` to list candidates, then `task.py resume <task>` |
| Harness Monitor port `18799` is busy | Another session's monitor is already using it | Run `/laiath:harness-monitor` without `--port` (auto-picks the next free port) or pass `--port <N>` |
| Need to run overnight with no human at the keyboard | Interactive sessions pause on missing env/confirmations | Launch with `LAIATH_HEADLESS_GOAL=1 claude -p "<goal>"` — see [`HEADLESS_RUN.md`](../setup/HEADLESS_RUN.md) |

---

## 6. Where to read more

Only open these if you want internal specifications or deep-dive rules:

| Topic | Document |
| --- | --- |
| Build & run the inference engine directly | [Try the engine](try-the-engine.md) |
| All copy-and-fill prompt templates | [`docs/getting-started/prompts/`](prompts/README.md) |
| Full Linux & Windows toolchain setup (Rust, oneAPI, GPU drivers) | [Pre-Flight Guide](../setup/PREFLIGHT_GUIDE.md) |
| Unattended / CI runs (`claude -p`, `LAIATH_HEADLESS_GOAL=1`) | [Headless runs](../setup/HEADLESS_RUN.md) |
| Complete stage-by-stage workflow specification | [`.laiath/workflow.md`](../../.laiath/workflow.md) |
| Standing agent rules & hook contracts | [`CLAUDE.md`](../../CLAUDE.md) |
| Worktree isolation & commit/PR policy | [Task isolation](../architecture/task-isolation-worktree.md) · [Temp & cache layout](../harness/tmp-cache-layout.md) |
| Multi-session Epics, Path mode & perf follow-up | [Epic summary](../architecture/epic-summary.md) |
| Scope stage & validation testsets | [Scope stage](../harness/scope-stage.md) · [Validation testset](../../.claude/commands/laiath/validation-testset.md) |
| External PR review scoring & R7 fix rounds | [PR review pipeline](../harness/pr-review-pipeline.md) |
| Reusable agent skills catalog | [Skills index](../../.harness/INDEX.md) |
