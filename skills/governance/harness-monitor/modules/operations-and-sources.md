# Harness monitor - operations and data sources

> Hub: [../reference.md](../reference.md)

## 1. Architecture

- A collector (`collect.py`) rebuilds one JSON snapshot every `--interval` s (default 60); `server.py` writes it atomically
  to `<out>/snapshot.json` and serves the cached copy: `/` (`static/index.html`), `/api/state`, `/api/health`.
- `flow_state.py` overlays live activity onto `flow.json` (node/edge `state`, edge `count`); `flow_verify.py` reports drift
  between `flow.json` and the LAIATH md files. `flow.drift_kind` (`flow.stale` is set by `stale` only; `flow.drift_severity` is `warn`, the banner, for `stale` and for `skew`/`undecided` when `drift_nodes` is non-empty, else `info`, a dim note):
  - `stale`: git shows flow.json behind the files (the files changed after flow.json was synced): re-sync via S-593
    `harness-monitor-flow`.
  - `skew`: the monitored tree is older or diverged from the one flow.json was synced to, or the model matches its own
    tree (e.g. a monitor from `main`): no re-sync; dim info note, naming `drift_nodes` when an anchor/file is missing.
  - `undecided`: no `source_blobs`, no git, shallow clone or mixed evidence: no remedy can be named; neutral banner
    "cannot tell which is newer", severity as above (`warn` only when `drift_nodes` is non-empty).
  `source_blobs` (git blob ids per source) are written by `flow_verify.py --write-hashes`.
  A sparse checkout of the monitor carries main's workflow files, so a model that differs from its own tree is
  reported (`undecided`: the depth-1 clone has no history), not hidden as `skew`; correctness needs the sparse paths to
  cover every `flow.json` source/anchor file (an external caller may check that).
  `problems.py` groups work per problem id. `render_static.py` embeds a snapshot into a self-contained html.
- External runs (headless): the external caller owns the container wiring, the in-run redirect page and the artifact links. The server self-exits after `--max-hours` (`--timeout-h`+4, else 12). Optional caller hooks: `server.main(argv, post_parse=fn)` (`fn(args)` may set `args.extra_links`) and `artifacts.section(..., extra_links)`: `extra_links(kind, task, rel)` returns a link or None for kind `file` / `final` / `diff` (snapshot `artifacts.files[].href_ext`, `artifacts.final_url`, `artifacts.build_diff.href_ext`).
- Local mode: `local_monitor.py` (below), 127.0.0.1 only, default port 18799.

## 2. Data sources (container paths remapped with `--path-map`)

| Datum | File |
|---|---|
| resolve start/end/cost | `artifacts/resolve_state.json`, `resolve_meta.json` |
| main + subagent transcripts | `<home>/.claude/projects/<slug>/<sid>.jsonl`, `<sid>/subagents/agent-*.jsonl` + `.meta.json` |
| billed cost per request | `<home>/.claude/telemetry_local/events.ndjson`, else the `DATA_DIR` declared in `<home>/.claude/scripts/local_otel_collector.py` (newest file wins) |
| subtask ledger | `<home>/.claude/harness_resolve/subtasks_<issue>.json` (external run), `<task>/subtasks.json` (local) |
| current task | `--task`, else the session task pointer (`<repo>/.laiath/.sessions/<sid>.task`; legacy `<repo>/.laiath/.current-task` only without a sid), else newest `.laiath/tasks/*/task.json` modified at/after `resolve_start` - 300 s (external run: the harness creates its task dir just before it stamps `resolve_start`) / the session's first transcript record (local; no session = no task) |
| repo head / status @ | `<repo>/.git` HEAD (`header.repo_head`) / `validation-status.json` `head_commit` (HEAD when the status was last written) |
| validation | `<task>/validation-status.json`, `validation-runs.jsonl`, `validation-testset.yaml`, `validation-pending.jsonl`, `validation-pending-history.jsonl` (written only by `validation_status.py promote`; read only for fix/run counts, D33), `validation-status.verify.json`, `.validation-running.json` |
| debug graph | `<task>/debug-graph.json`, else newest `.laiath/workspace/*/debug-graph-*.json` (none while a `debug` agent runs -> `debug_graph.hint` "debug running, no graph (inline probes only)") |
| agent type | subagent `.meta.json` `spawnedAgentType` > `customAgentType` > `agentType` (a named spawn puts its name in `agentType`) |
| review outcomes | check/plan/debug transcripts, `<task>/check-findings.md` |
| scope conclusions | `<task>/scope/scope.json` (schema `laiath.scope/v1` or `laiath.scope/v2`), `<task>/prd.md` (text of the lines scope classed as not-requirements) |
| machine facts | `<task>/scope/machine-facts.json` (schema `laiath.machine-facts/v1`; read-only, shown in the "Machine facts" section; columns `fact` | `status` | `value` | `unknown`: status badge `known` / `partly` (known with non-empty `unknown_fields`) / `n/a` (known with `value.applicable` false: the fact does not apply on the target OS; no `unknown` text) / `unknown`; `value` is the `summary` (empty for an unknown fact); `unknown` is one `<field>: <reason>` line per `unknown_fields` entry for a partly fact and for an unknown fact that carries them (`value.unknown_fields` of a known fact, else the fact's top-level `unknown_fields`), otherwise the `reason` once for an unknown fact; in the `value` and `unknown` cells a unitless byte-size token `free=` / `size=` / `total=` / `used=<integer>` shows as `<n> MiB` (display only, the file keeps bytes); `source` is the fact cell's tooltip and is listed once per fact in a collapsed `sources` block under the table) |
| precheck | the flow `precheck` stage records, read-only, shown in the collapsed "Pre-check" section after "Machine facts": snapshot key `precheck` = `{present, rows}`, one row per step `{step, file, status, lines}` in this order: `task type` (`task.json` `meta.task_type`), `host readiness` (`host-ready.json`: an `<ok>, <fail>, <unknown>; <os> <exec>:<ref>` line, then one `<id>: <detail> (fix: <fix>)` line per failed item; status `fail` with any failed item, `partly` with any unknown one), `platform` (`platforms-input.json`: per row `<id>: <os>, <kind>:<ref>`, then the profile `<laiath>/.laiath/platforms/<id>.json` state `missing` (partly) / `untrusted: <reasons>` (fail) / `trusted, not confirmed by the user` (partly) / `trusted, confirmed by <who>` (ok), then the user quote), `model intake` (`intake.json`: `gguf_path`, then `<form>[, converted], sha256 <12 hex>`). A missing file is status `missing`; an unreadable one is `fail` with an `unreadable: ...` line. Columns `step` | `status` | `detail` | `file`; `present` is false when every row is missing ("no pre-check records"). |
| precedents | read-only, shown in the collapsed "In-repo precedents" section after "Pre-check" (its summary shows the outcome counts, the state badge or the `precedent-missed` count while folded): snapshot key `precedents` = `{state, file, task_type, rows, counts, findings}`. `rows` = the `## In-repo precedents` table (`.claude/agents/plan.md` Step 2) of `plan.md`, else `plan-lite.md`, one `{feature, precedent, where, outcome, kind}` per data row (header and separator rows dropped, the table ends at the next heading), `kind` = the first word of the outcome cell (`reuse` / `extend` / `borrow` / `new`, else `other`); `counts` per kind. `state`: `ok`, `empty` (heading, no rows), `missing` (no table, `task.json` `meta.task_type` is `model-enable` or `feature-enable`), `not-required` (no table, any other type), `no-plan`, `unreadable`, `no-task`. `findings` = every `check-findings.md` line `FINDING <sev> <where> precedent-missed ...` (`.claude/agents/check.md` step 5) as `{severity, where, text}`. Display only: no problem row, no gate. |
| feature_graph | read-only, shown in the collapsed "Feature graph" section after "In-repo precedents" (hidden when the task has no `feature-graph.json`): snapshot key `feature_graph` = the `status_doc` of `.laiath/scripts/feature_graph_state.py` (`{present, graph, lint, features, contracts, edges, combos, counts}`; `{present: false}` when there is no graph; env `FEATURE_GRAPH_PATH` overrides the graph path). The page shows a features table (state badge), an edge-obligation table (owner, wp, state, verify records), a Combos table (combo id, supported badge, instance ids, reason) and the lint lines; `@combo` verify refs have no validation record until step 2. A lint error adds the `feature-graph-lint` row to Problems. |
| boxes | read-only, shown in the top-level "BOXES" section (own card per box) after "Subtasks" and before "Validation - committed" (hidden when the task has no box): snapshot key `boxes` = `{present, head, cards}`. One card per box of `gpu_target.boxes(<task>)` (`primary` first, then the secondaries; no placeholder card for a box that does not exist), `{name, infra, role, state, join, running, claimed, finished, subtasks}`; `infra` = `kind detail` of `infra[.<box>].json` when down, else null; each `running` entry also carries `log` (newest `runs/<case>-*.log` name). `state` = `down` (`infra[.<box>].json` state not `ok`), `running` (a live job of this box, or a running claim in the last `sweep-state.json` round), else `idle`. `join` (secondary only) = `{state: current|stale|unjoined, commit, ts}` from `box-ready.json` against `git rev-parse HEAD`. `running` = live jobs of the task (`case`, `tier`, `age_s`); `claimed` = running claims; `finished` = the last 5 done claims (`result`, `secs` from `validation-runs.jsonl` `duration_s`); `subtasks` = `in_progress` ledger items whose `box` is this box. Only the box name is shown, never an exec / sync string. A missing file gives an empty card. Display only: no problem row, no gate. |
| artifacts (task files) | the catalogued files of `<task>/` (`plan.md`, `prd.md`, `design-alignment.md`, `check-findings.md`, `validation-testset.yaml`, `validation-status.json`, `scope/*`, `wp/*`, `runs/*`, `debug-graph*.json`, ...; owner stage per file, plan.md section A1): versions are captured by the server into `files/` below |
| artifacts (git) | the monitored repo's `.git` (HEAD and the ref are read without spawning git; `git log` / `format-patch` / `diff` run read-only with `GIT_OPTIONAL_LOCKS=0`, only when HEAD, the index or a tool write changed); `resolve_state.json` `base_sha` is the base of the build diff. No `git` binary, no repo or no `base_sha` = no commit / worktree / build rows (`git_available` false), never an error |
| artifact store | `<out>/files/index.json` (schema `harness-monitor-files/v1`, written by `server.py`, read by the collector) and the contents `files/task/<rel>/r<N>`, `files/commits/<sha>.patch`, `files/pin/<sha>.patch`, `files/worktree.diff`, `files/build.diff` |
| run id/url/env/issue/model/limits | CLI args of the launcher (`--build`, `--run-url`, `--env`, `--issue`, `--model`, `--timeout-h`, `--cost-limit`) |

A section whose source is missing is marked `present: false` in the snapshot (expected, not an error).


## 4. CLI

`python scripts/server.py --help`: `--port`, `--home`, `--laiath`, `--artifacts`, `--out` (required), `--dump`, `--work`,
`--issue`, `--build`, `--build-url`, `--env`, `--model`, `--timeout-h`, `--cost-limit`, `--path-map`, `--interval`,
`--max-hours`, `--once`, `--artifact-history {on,off}` (default `on`; `off` keeps the catalogue and stores no contents), `--artifact-history-max-mb` (default 200; once the stored bytes would pass it history becomes `capped`, sticky: counting, hashing and rework go on, new contents are not stored). `--dump`/`--work` replay a downloaded dump offline.
Local-layout flags: `--projects-dir <dir>` (the one `~/.claude/projects/<slug>` dir whose newest transcript is monitored), `--session-id <sid>` (pick that session's transcript chain instead of the newest) and `--task-dir <dir>` (the task dir to show). `--task-dir` binds a task only together with `--projects-dir`: without it the collector warns `--task-dir ignored without --projects-dir (no task bound): <dir>` and binds no task. In local mode (`--laiath` without `--projects-dir`) the task is bound from the session start instead (the session task pointer, else the newest task dir at or after the session start).

`python scripts/render_static.py --snapshot snapshot.json --out final/index.html [--files-dir final/files]`: also copies `static/vendor/` to `final/vendor/` (skipped when the source dir is missing); with `--files-dir` it writes a `<file>.js` text wrapper next to every UTF-8 text file of 2 MB or less under that dir (not `index.json`, no binary or larger file), because a page under a strict CSP (no `connect-src`) cannot `fetch`. A missing `--files-dir` is skipped silently.

## 5. Local mode

    python scripts/local_monitor.py --repo <laiath checkout> [--task <task dir>] [--port 18799] [--open] [--home <dir>] [--state-dir <dir>]
    python scripts/local_monitor.py --repo <laiath checkout> --once --out snapshot.html

- `--session-id <sid>` binds the monitor to that Claude Code session (its transcript chain and its task pointer) instead of the newest session.
- `--task` overrides the session task pointer (legacy `.current-task`); `--port 0` = ephemeral; `--once --out F.html` writes one self-contained page and exits 0.
- Reads (never writes): newest `~/.claude/projects/<slug>/*.jsonl` + its `subagents/` (`<slug>` = absolute repo path with
  non-alphanumerics -> `-`, case-insensitive match; if absent exit 2 listing the 5 newest project dirs), local telemetry,
  and the task dir files above. `~/.claude/harness_resolve` ledgers are ignored.
- Output: `<tempdir>/harness_monitor/<slug>/snapshot.json` + `server.log` (never under `--repo`).
- Cost source rule: scoped telemetry (requests attributable to this session's agents via `api_response_body` message ids,
  else requests newer than session start with warning `cost: no attributed requests; time-window fallback`) if non-empty;
  else an estimate from transcript usage x the price table; else null. `header.cost_source` names the source and
  `header.cost_unpriced` lists models that could not be priced. The table is `HM/scripts/pricing.py`: family match on the
  model id, cache factors (read 0.1x, 5m write 1.25x, 1h write 2x), `HAX_PRICING` env override; an unknown model is not
  priced and is listed in `cost_unpriced` (U13). The page labels estimates `est.`, `cost (est.)` and `~`.
- Refresh: the snapshot carries `refresh_s` = `next_interval` (`server.py`): 10x the collect back-off cost, floor 60 s,
  cap `WAIT_CAP_S` = 150 s (a larger explicit `--interval` wins). The back-off cost is CPU time, not wall time: the median
  `time.process_time()` delta of the last 3 collects, the cold first collect excluded (`backoff_cost`). The page shows
  `STALE <age>` once the snapshot is older than `staleBound` = max(`STALE_S` 180 s, 2 x `refresh_s` + `collect_ms` / 1000
  + 30 s) (`static/index.html`), so the bound follows what the server promised. The age is on the server's clock:
  `/api/state` sends `X-Served-At` (server epoch s at send time; else the `Date` header is used) and the page adds the
  server-minus-viewer skew of the latest poll, so a viewer clock ahead of the server does not read a fresh snapshot as
  STALE, while a stalled collector (served_at moves on, generated_at does not) or a dead server (no poll answers) still
  ages past the bound. The local launcher refreshes every 5 s,
  an external-run server every 60 s.
  The page reloads itself when its code changes: `/` stamps `<meta name="monitor-page-sha">` with the first 12 hex of the
  sha256 of `static/index.html`, `/api/state` sends it as `X-Page-Sha`, and a live tab whose stamp differs reloads once per
  new sha; a repeat mismatch (or no session storage) shows `page code out of date - reload this tab (loaded <old>, server
  <new>)` instead, and static pages never check. A tab opened before this check existed needs one manual reload.
- Worktrees: `session_repo` picks the main checkout's project dir when it has the newest transcript; the launcher takes
  `--repo`; in an external run `git_head` maps a worktree `gitdir:` through `--path-map`.
- Limits: one session (newest transcript of the project); `mode` is `local`; no external-run fields.

## 6. Troubleshooting

- Page unreachable: check the port and `curl http://127.0.0.1:<port>/api/health`, read `monitor-out/server.log`. Artifacts: `server.log`, `docker.log`, `snapshot.json`, `final/index.html`, `monitor-out/files/**` (the artifact store, `files/index.json` and every stored version / patch); the published final page is `final/index.html` plus `final/files` (a copy of the store, with the `.js` wrappers) and `final/vendor` (diff2html, jsdiff, marked, dompurify, json-formatter-js).
- Drift banner: refresh `flow.json` per S-593 only when `drift_kind` is `stale`; `skew`/`undecided` have no re-sync remedy.

