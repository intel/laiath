# Sources to mine and how to read them

## A. A workflow run (`workflow/.runs/<run_id>/`, or an archive the user hands over)

Start with `tools/run_digest.py <dir | .7z | .zip | .tar*>`. Archives are extracted to a temp
dir **without `scratch/` and `ult/`** (a 6-run archive: 6.7 GB unpacked → 33 MB, ~3 s); add
`--with-scratch` only when you need build logs / ISA dumps / profiles, or pull single files
with `7z x <archive> -o<dir> '<run>/scratch/verify_node5/*'`. An archive or parent dir with
several runs gets a cross-run summary first (one row per run + every attempt with a lineage
column); `--run NAME` digests one run. Delete the temp dir afterwards. Then drill into the
files below only where the digest points.

| path | content | mine for |
|---|---|---|
| `memory/nodes/<id>.json` | one attempt: `node_id`, `parent_id`, `node_type` (fixed/sweep), `status`, `design`, `impl`, `verify` | the main record (fields below) |
| `memory/nodes/<id>.cpp` (+ headers) | the kernel source of that node | good code for assets; diff parent vs child (`diff <p>.cpp <c>.cpp`) to name the real change |
| `memory/timing_convention.json`, `input_contract_fingerprint.json` | warmup/iters, contract identity | conditions for any number you quote |
| `trace/<step>_<agent>_{input,output}.json` | every agent call's envelope in order (director → benchmark → design/impl/verify loop → integration) | design reasoning not copied into nodes, verify cross-checks, director HW resolution |
| `trace/roofline.json` | bound class, memory/compute ms, ridge | whether a lesson is bound-class specific |
| `trace/memory_tree/` | node-tree snapshots | how the tree evolved (backtracking decisions) |
| `agent_transcripts/agent-*.jsonl`, `journal.jsonl` | full agent conversations (first user line names the role and STEP) | failed builds, dead ends, tool/driver problems that never reached a node |
| `scratch/{impl,verify}_node<k>/` | build logs, ISA dumps, profiles, sweep binaries | ISA/profile evidence behind a claim |
| `ult/` | golden ULT (framework, config, build script) | correctness gate / tolerance the numbers were taken under |
| `report.html` | tree diagram + agent flow | quick orientation |

Node fields that carry lessons:
- `design.pattern.{name, source, skill_path, rationale}` — what was tried and **which skill
  suggested it** (a skill whose suggestion keeps losing needs a counter-example note).
- `design.prior_attempts_considered`, `delta_relative_to_base`, `tunable_params`,
  `profiling_summary.{bottleneck_summary, key_signals}`, `reflect_route`, `ledger_action`.
- `impl.{build_status, build_attempts, internal_attempts_used}` (many attempts = a trap worth
  recording), `perf_self_measured`, `sweep_results.reading`, and any other free-form keys impl added
  (they often hold the real finding — read the whole impl object, not a fixed field list).
- `verify.{accepted, perf.{optimized_ms, speedup_over_base, roofline_pct, ...}, correctness,
  sweep_summary.reading, best_config, checks.*, hw_profile.{asm, stalls_note, ...}, loop_back,
  base_recheck}`.

Cost and time are evidence too: `tools/run_digest.py` lists per agent call its start, duration,
tool calls and infra flags (interrupted / API error codes). Use them to see which directions
were expensive for their gain, where wall time went (impl vs verify sweeps), and which calls
died on infrastructure.

If `agent_transcripts/` is missing, the run's transcripts were never copied
(`workflow/copy_agent_transcripts.sh`, see CLAUDE.md) — nodes + trace are still enough for
most lessons; ask the user only if a crucial "why" is missing.

## B. A conversation (the user's own context or a past session)

- **Current context**: the conversation itself, including compacted summaries — the summary's
  "Errors and fixes" / "Problem Solving" sections are pre-digested lesson candidates.
- **Session transcripts**: `~/.claude/projects/<project-slug>/<session-id>.jsonl` (main),
  `<session-id>/subagents/...` (subagents / workflow agents). Search with
  `tools/transcript_grep.py <file|dir> '<regex>' [--role user]`.
  - user corrections (strongest signal for *feedback* lessons):
    `'(\u4e0d\u8981|\u522b|\u4e0d\u5bf9|wrong|instead|actually|should have)' --role user`
    (the `\uXXXX` escapes are Python `re` escapes for the Chinese words "don't", "don't" (short form), "that's wrong")
  - dead ends: `'(worse|slower|no effect|FAIL|falsified|rejected)'`
  - traps: `'(trap|silently|bug|gotcha|root cause)'`
- **Memory dir** (`~/.claude/projects/<slug>/memory/*.md`): already-distilled facts; check
  them against the skill tree — memory is per-user, skills are shared, and a memory item that
  is a reusable engineering fact belongs in a skill too.
- **Work dirs** the conversation used (READMEs, sweep logs, final binaries): the source of
  record for numbers and code; prefer them over numbers quoted in chat.

## C. Never mine

Other people's private data, credentials, anything outside the repo/work dirs the user named.
