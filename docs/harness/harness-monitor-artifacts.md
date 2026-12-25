---
type: reference
---
# Harness monitor — "Artifacts & iterations" section (design)

Status: implemented as the `artifacts` section of the harness monitor (collector `artifacts_section`; page behaviour in `skills/governance/harness-monitor/modules/flow-infrastructure-banner.md`); this page is the original design and may differ from the code, which wins. Owner: harness monitor (`skills/governance/harness-monitor/`).

## 1. Goal

One section on the monitor page that answers three questions about a run, live and after the build:

1. **Which key files did the flow produce, and where can I open them?** Design docs, test set, review findings,
   debug graphs, the code diff of each commit, the whole-build diff.
2. **Where did each file come from?** Which flow stage / agent / subtask wrote each version.
3. **How many times was each stage reworked?** A table, plus a badge on every flow box.

Live, links resolve on the monitor server (remote box). After the build, the same links resolve inside the published
final page.

## 2. Decisions (agreed with the user, 2026-10-28)

| # | Question | Decision |
|---|---|---|
| D1 | What counts as rework | **One round per writer act.** Versions of a file written by the same agent act are one round; each later round is one rework, credited to the file's owner stage, or to the writer's own node when that node is in the owner's `OWNER_NODES` set (e.g. `plan` <-> `fix_plan`, `code_review` <-> `dbg_code_gate` / `result_review`; scope rev 2). A stage's rework count is the sum over the files it owns (§5), plus its extra commits. (The first wording, "every update of a file counts once", was replaced by this per-act rule; see the as-built note in §5.) |
| D2 | Keep every version's content | **Yes, on by default.** The page shows a version strip per file and a diff between any two versions (mature diff viewer, §7). The capture can be switched off (`--artifact-history off`) to cut run-time overhead. |
| D3 | Whole-build diff | **Yes.** Live: `base..HEAD` (committed only; the uncommitted diff is its own row) served by the monitor. Final: the archived `artifacts/resolve.diff`. |

## 3. Industry references

| Product | What we borrow |
|---|---|
| GitHub Actions run summary / artifacts list | Flat artifact table with size, producer job and a download link; artifacts survive the run. |
| GitLab merge request "Changes" + "Compare versions" | Version picker (`r1 … rN`) with "compare rA → rB" on one file. |
| Pipeline-graph UIs (Buildkite, Blue Ocean) | Badges on pipeline nodes linking to the node's outputs. |
| MLflow / W&B artifact lineage | Every artifact version records its producer run (here: agent + subtask + flow node). |
| diff2html (GitHub-style unified/side-by-side diff renderer, MIT) | The diff viewer itself (§7). |

## 4. Page layout

Mockup: the "Artifacts & iterations" mock (dark theme of the existing page). Summary:

```
Flow (existing)      [Plan (design) ▤5 ↻3] → [Implement ▤1] → [Build+ULT ↻6] → [Code review ▤5 ↻4] → …
                      ▤ n = artifacts produced at this node, ↻ n = rework count; click → the Artifacts row

Artifacts & iterations
 [artifacts 23] [commits 3 +1 uncommitted] [rework 20] [links: LIVE · host:port | FINAL]
 tabs: By stage | Commits | All files
 ┌ Artifact ───────────────┬ Produced by ──────────┬ Versions ─────┬ Updated ┬ Size ──┬ Links ──────────────────┐
 │ Plan / design   4 rounds · 1 initial + 3 rework (L2-RT ×1, TESTSET-WRONG ×1, re-plan ×1) · 44m              │
 │  plan.md                │ plan ×4               │ r1 r2 r3 [r4] │ 19:50   │ 41 KB  │ open download diff r3→r4│
 │  validation-testset.yaml│ plan ×3               │ r1 r2 [r3]    │ 19:49   │ 22 KB  │ open download diff      │
 │ Implement → Build+ULT   7 rounds · …                                                                        │
 │  commit 4ac457a7 WP1–4  │ implement ×4          │ —             │ 16:20   │ +1412 −88 │ show .patch          │
 │ …                                                                                                           │
 └─────────────────────────┴───────────────────────┴───────────────┴─────────┴────────┴─────────────────────────┘
```

- **By stage** (default): one group row per flow stage, with the round count and the rework causes; file rows under it.
- **Commits**: one row per commit `base..HEAD` (sha, subject, author agent, +/−, `show` / `.patch`), then the
  uncommitted working-tree diff and the current pin `S` when a code gate runs, then the whole-build diff row.
- **All files**: flat list, sortable by name / updated / versions.
- Clicking a version chip opens that version; clicking two chips (or "diff rA→rB") opens the diff viewer in a
  modal. The default diff is the last two versions.

## 5. Artifact catalogue and stage ownership

Task-dir files (`<task>` = the bound task dir). Owner stage = the flow node (`flow.json` id) credited when no
writer is known (§6); the actual producer of each version comes from §6.

| Artifact | Owner stage (`flow.json` id) | Versioned |
|---|---|---|
| `prd.md`, `scope/scope.json`, `scope/*.md`, `scope/machine-facts.json` | `scope` | yes |
| `host-ready.json`, `platforms-input.json`, `intake.json` | `precheck` | yes |
| `gguf-analysis.md` | `gguf` | yes |
| `plan.md`, `design-alignment.md`, `wp/WP*.md` | `plan` (`fix_plan` when written in a re-plan act) | yes |
| `validation-testset.yaml`, task-dir scenario drivers | `plan` | yes |
| `testset-redteam.md` | `plan_review` | yes |
| `check-findings.md`, `wp/FIX*.md` | `code_review` (`dbg_code_gate` / `result_review` by act) | yes |
| `debug-graph*.json` | `dbg_debug` | yes (reuses `graph-history`, §8) |
| `validation-status.json` | `smoke` / `full` / `tier2` by the run that wrote it | no (latest only) |
| `runs/*.log` | the validation node of the case's tier | no (each log is its own file) |
| `perf-targets*`, `platform-derived.json` | `perf_basis` (perf lane node, perf session only) | yes |
| `perf-hotspots-*.md` | `perf_profile` | yes |
| `perf-rounds*` | `perf_verify` | yes (a missing perf file is skipped; the kernel-tuning run dir, `report.html` included, lives outside the task dir and is not catalogued) |
| commits `base..HEAD` | `implement` (first WP commit), `dbg_promote_commit` (fix commits) | n/a (one row per commit) |
| uncommitted diff / pin `S` | `fix_implement` | live only |
| whole-build diff | — (summary row) | n/a |

Stage rework count (D1, as built): one round per distinct writer act of a file (versions written by the same act
share a round); rounds after the first are rework, credited to the owner stage unless the writer's node is in the
owner's `OWNER_NODES` set, then to that node; plus `commits − 1` for `implement` + `dbg_promote_commit`.
Compiled caches (`__pycache__/`, `*.pyc`) under `scenarios/` are not catalogued, and a Write/Edit whose tool result
is an error or a hook denial is not an edit. The stored history is bound to one task (`index.json` `task`): when
the bound task changes, the old task's stored files are dropped and the new task's files restart at r1.
Its causes come from the flow edges that entered the stage for each later version
(e.g. an `L2-RT` act, a `TESTSET-WRONG` return into `fix_plan`, a `FIX<n>` brief into `fix_implement`).
`Build+ULT` and the validation nodes produce no versioned file. Their rework is the existing flow act count − 1
(re-runs), shown in the same table column and marked "runs".
As-built note: the live link page (`live/index.html`, written by `stopMonitor`) points at the final page, which
loads vendored diff2html / jsdiff and wraps stored texts in script wrappers so it works from `file://` and under a strict CSP
without fetches.

## 6. Provenance: who wrote a version

For each captured version the collector records `{rev, sha256, size, captured_at, writer}`:

1. **Transcript match (preferred).** The latest `Write` / `Edit` / `MultiEdit` tool call on that path at or before
   `captured_at` (main or subagent transcripts, already parsed by `collect.py`). It gives the agent id, agent type,
   `SUBTASK:` id and the call time. The flow node is the act of that agent in `flow_state` (same attribution as the
   flow page).
2. **Tool match.** A Bash call that runs a known writer (`validation_status.py`, `scope_validate.py`, `machine_facts.py`,
   `host_ready.py`, `platform_measure.py`, `model_intake.py`) → that tool.
3. Otherwise `writer: unknown` and the owner stage from §5.

The writer is shown as a chip (`plan t5`, `check ×5`). Hovering a version chip lists agent, time and the number of
edit calls folded into that version.

**Accepted limit.** Versions are captured at poll time (`--interval`, 60 s). Two writes inside one poll make one
version. To narrow the gap, the collector also captures right after any agent that wrote a catalogued file
returns. Each version also carries its edit-call count from the transcripts, so a merged version stays visible.

## 7. Diff viewer

- **diff2html** (MIT) renders unified diffs GitHub-style (line-by-line and side-by-side, syntax highlight).
  **jsdiff** (BSD-3) computes the diff between two text versions in the browser.
- Both are vendored as minified files under `scripts/static/vendor/` (no CDN: the final page and the bench host
  may have no internet). They load lazily the first time a diff opens, so the page's first paint is unchanged.
- Commit and whole-build diffs are already unified patches → diff2html only. File-version diffs → jsdiff, then
  diff2html. JSON files are pretty-printed with sorted keys first, so diffs are stable.
- Files over 2 MB or binary: no inline diff, download links only.

## 8. Storage and serving

**Live store** (writable `monitor-out/`, the only writable mount):

```
monitor-out/files/
  index.json                      # artifacts catalogue: per file, its versions + writer (§6)
  task/<rel path>/r<N>            # version contents, deduplicated by sha256 (rN written only when the sha changed)
  commits/<sha>.patch             # `git format-patch -1 --stdout <sha>`, written once per commit
  worktree.diff                   # `git diff HEAD` (live, rewritten when it changes)
  build.diff                      # `git diff <base>..HEAD`; base = `resolve_state.json` `base_sha`
```

- Capture reuses the `write_graph_history` pattern (`server.py:89`). Stat (size, mtime_ns) first, hash only on
  change, write `tmp` + `os.replace`. `graph-history/` is folded into `files/` as `debug-graph*.json` versions.
- Git calls run with `GIT_OPTIONAL_LOCKS=0`, so nothing is written to the read-only workspace. Patch generation runs
  only when HEAD changes.
- New routes in `server.py`: `GET /files/index.json` and `GET /files/<path>` (path validated against `index.json`;
  no directory traversal). Everything else is unchanged.
- **Switch:** `--artifact-history on|off` (default `on`). `off` keeps the catalogue (latest version, provenance, rework
  counts) but stores no contents. The page then shows latest-only links and hides the diff buttons. A size cap
  `--artifact-history-max-mb` (default 200) stops new captures when reached. The page shows "history capped".

**Links.** All links in the section are **relative** (`files/...`):

- Live, they resolve on the monitor (`http://<host>:<port>/files/...`).
- Final, the external harness copies `monitor-out/files/` into the published final page's `files/`, so the same relative
  links resolve there.
- No link rewriting. The page is the same code in both modes.
- Optional extra links come from a caller hook, `extra_links(kind, task, rel)` (`artifacts.section`; `server.main(...,
  post_parse=fn)` sets `args.extra_links`): a latest-version row carries an `ext` link (`href_ext`), the final page
  link (`final_url`) and the whole-build row's `build_diff.href_ext`. Without the hook they are null. An external caller
  plugs in its archive links through it.

## 9. Snapshot schema addition

```
artifacts: {
  present, history: "on"|"off"|"capped", base_sha, head,
  files:   [{path, stage, versions: [{rev, sha256, size, captured_at, writer: {kind, agent_id, agent_type,
            subtask, node, edits}}], href_latest, href_ext}],
  commits: [{sha, subject, node, agent_type, added, deleted, href_patch}],
  worktree: {added, deleted, href} | null, pin: {sha, href} | null, build_diff: {added, deleted, href},
  stages:  [{node, rounds, rework, causes: [{label, count}], duration_s, files: [path], kind: "files"|"runs"}]
}
flow.nodes[].artifacts (int), flow.nodes[].rework (int)    # the two badges
```

`DEFAULTS['artifacts']` = `present: false` with empty lists, as for every other section.

## 10. Changes by repo

| Repo | File | Change |
|---|---|---|
| LAIATH | `scripts/collect.py` | `artifacts_section(ctx)`: catalogue, provenance, rework rollup; badge counts on flow nodes |
| LAIATH | `scripts/server.py` | `write_artifact_history` (generalises `write_graph_history`), `/files/` routes, CLI switches |
| LAIATH | `scripts/static/index.html` | section, tabs, flow badges, diff modal; lazy vendor load |
| LAIATH | `scripts/static/vendor/` | diff2html + jsdiff minified files and their licence files |
| LAIATH | `scripts/render_static.py` | embed `artifacts` (already in the snapshot); nothing else |
| LAIATH | `reference.md` | §2 data sources, §3 schema keys |

## 11. Tests

- Version capture: write a file 3× across polls → r1..r3, identical rewrite → no new version, off mode → no contents.
- Provenance: a fixture transcript with `Write` on `plan.md` by a `plan` spawn → writer chip `plan t<N>`, node `plan`;
  a write during a re-plan act → node `fix_plan`.
- Rework rollup: fixture with `plan.md` ×4, `check-findings.md` ×5, 3 commits → stage counts as §5.
- Routes: `/files/<path>` serves catalogued files only; `../` and unknown paths → 404.
- Final page: `render_static.py` output links are relative and resolve under a copied `final/files/`.
- Overhead: a poll with no file changes does no hashing and no git call (stat only).

## 12. Out of scope

- Editing or re-running anything from the page (the monitor stays read-only).
- History of files outside the task dir other than git commits (code history is the commits tab).
- Persisting history across builds.

## 13. Collapse and file views

Added after a usability review of the first version. Same page code live and final; the two libraries below
are vendored, so there is no CDN, no browser extension and no install step.

**Fold.** The section is `<section id="s-art"><details id="art-fold"><summary><h2>Artifacts &amp; iterations</h2></summary><div id="art"></div></details></section>`
with no `open` attribute, the same pattern as `scope-fold` / `mf-fold`. It is closed on load. `renderArtifacts` clears
only `#art`, never `#art-fold`, so the user's open or closed choice is kept across the poll re-renders; a reload starts
closed (nothing is stored: a sandboxed page has no storage). A flow-node badge click (`artGoto`) first sets
`art-fold` open, then does the existing tab switch, re-render, scroll and highlight; the section stays open afterwards.

**Libraries** (`scripts/static/vendor/`, licences and sha256 in `VENDOR.md`):

| view | library | vendor file |
|---|---|---|
| Markdown | marked 18.1.2 (MIT), then dompurify 3.4.17 (MPL-2.0 OR Apache-2.0, Apache-2.0 elected) | `marked.umd.js`, `purify.min.js` |
| JSON | json-formatter-js 2.5.23 (MIT) | `json-formatter.umd.js` |

**Lazy loading.** The three files load only from the single-version view of a matching file (`.md` loads purify then
marked; `.json` loads json-formatter only; a `.json` view never loads marked and vice versa). First paint loads nothing
new. A failed load resets the memoised promise so the next open retries.

**Markdown view.** `open` on exactly one `.md` version shows `rendered` (default) and `raw` buttons in the modal head.
The text goes through marked 18.1.2 (GFM, with a custom `html` renderer that escapes every raw-HTML token, block and
inline, to text), then dompurify 3.4.17 `sanitize` (html profile; strips anything left, including `javascript:` hrefs),
then is inserted into `div.art-md`. If `DOMPurify.isSupported` is false, or a library fails to load, the modal shows the
raw `<pre>` plus a "markdown view not available" note, never unsanitized HTML.

**JSON view.** `open` on exactly one `.json` version shows `tree` (default) and `raw`. The text is `JSON.parse`d and
rendered by json-formatter-js 2.5.23 as a collapsible tree open to depth 2, in file key order, dark theme. Invalid JSON
shows "invalid JSON: <message>" plus the raw `<pre>`; a load failure shows the raw `<pre>` plus "JSON view not
available". Toggling between the view and `raw` re-renders from the text already loaded for the modal and never fetches
again. Two selected versions keep the text diff (JSON pretty-printed with sorted keys, as in section 7); every other
file keeps the plain `<pre>`.

**Live vs final.** Live page: a `.md` / `.json` file row offers `open` (the modal), `raw` (new tab) and `download`; the
raw file stays reachable that way. Final page: `open` is the modal only (as for every file there), the raw text is the
modal's `raw` toggle, and no download link is added.

**Strict CSP.** The header an external controller may put on archived HTML is
`sandbox allow-scripts; default-src 'none'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'`.
Under it the vendor scripts load from `'self'`, json-formatter-js's injected inline `<style>` is allowed by
`'unsafe-inline'`, and there is no `connect-src` (so no fetch; the `.js` wrappers carry the file text). `eval` and
`new Function` would be blocked, so none of the three libraries may use them on these paths. No external change, plugin,
system property or admin step is needed. This is checked by a `securitypolicyviolation` listener in
`test_final_page_under_csp_chrome`, which serves the final page under that exact header in headless Chrome and
requires zero violations while both views render.
