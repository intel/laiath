---
description: "Run the LAIATH quality suite locally: select catalog cases, start the server per profile, run pytest workloads/tests_e2e, emit JUnit XML and a JSON summary."
---

# Run the LAIATH Quality Suite Locally

Run the quality tests of `workloads/tests_catalog.csv` on this machine against a real
`laiath-api` server, one server per CI profile, and collect JUnit XML plus a JSON
summary. Use it to check "no regression" before a PR or to compare a branch with an
earlier report directory.

**Slash command**: `/laiath:run-ci-local [--suite <word>] [--tier e2e|unit] [--profile <name>] [--model-dir <path>]`

Everything it uses is in this repo: `workloads/tests_catalog.csv`,
`workloads/ci-profiles/*.json` (+ `resolve_ci_profile.py`, `resolve_run_case.py`),
`workloads/tests_e2e/`, `tools/server/`.

Reports go to `.laiath/tmp/run/quality-reports/` (repo-relative scratch, gitignored).

---

## Prerequisites `[AI]`

1. Built binaries (`/laiath:build-laiath-api`): `laiath/target/release/laiath-api` and the engine library next to it.
2. Models staged by a person under `<model-dir>/<model_dir of the profile JSON>/` (the `gguf` and `mtp_gguf` names are in the profile). Print `MISSING` and stop when the directory is absent.
3. A Python with the pytest requirements; `NO_PROXY=127.0.0.1,localhost` exported so loopback probes stay direct.
4. oneAPI runtime on PATH (see `/laiath:start-laiath-api`).

## Step 1: Select `[AI]`

The catalog columns `tier` (`e2e` or `unit`), `suite` (`;`-separated words such as `Perf`, `CI`, `Pre-Checkin`, `Nightly`, `API`) and `quant` (the profile name of an e2e row) choose the cases:

```bash
python - <<'PY'
import csv, collections
rows = list(csv.DictReader(open("workloads/tests_catalog.csv", encoding="utf-8")))
by = collections.defaultdict(list)
for r in rows:
    if r["tier"] == "e2e": by[r["quant"]].append(r["id"])
for p, ids in sorted(by.items()): print(p or "(no profile)", len(ids))
PY
```

Filter by `--suite` (a word of the `suite` column), `--tier`, `--profile`. A row with an empty `quant` names no profile: run it against any profile that fits (`resolve_run_case.py <id> --profile <name>`). Unit rows (`rust/<crate>`) run as `cd laiath && cargo test -p <crate>` and need no server.

## Step 2: Per profile, resolve then run `[AI]`

```bash
mkdir -p .laiath/tmp/run/quality-reports
python workloads/ci-profiles/resolve_run_case.py <profile> --model-dir <model-dir> --json
```

The JSON gives `nodes[]` (the pytest selection), `server` (gguf, args, `per_wl_restart`) and `commands[]`. Then, one profile at a time:

1. Start the server with `commands[0]`; wait for `GET /ready` `{"ready":true}`; read the served id from `/v1/models` (`LAIATH_MODEL`).
2. Run pytest on the nodes with a per-profile report name:
   ```bash
   LAIATH_API=http://127.0.0.1:18090/v1 LAIATH_MODEL=<served id> \
   LAIATH_WL_REPORT_DIR=.laiath/tmp/run/quality-reports \
   python -m pytest <nodes> -q --junitxml=.laiath/tmp/run/quality-reports/<profile>.xml
   ```
3. Stop the server (`/laiath:stop-laiath-api`).

`per_wl_restart: true` (the perf profiles): start, run ONE node, stop, for each node, with indexed XML names.

## Step 3: JSON summary `[AI]`

After the last profile, write `.laiath/tmp/run/quality-reports/summary.json` from the JUnit files (one object per profile: `tests`, `failures`, `errors`, `skipped`, and the failing node names). Standard-library `xml.etree.ElementTree` is enough.

## Compare with an earlier report directory `[AI]`

Per-case perf JSON (`perf-sweep-*.json`: `decode_tps`, `ttft_ms`) from two directories can be diffed by case. Decode tps and TTFT vary with GPU clock and throttling: re-measure with a cooldown before blaming code.

**Regression rule:** pytest counts `XFAIL` as pass; a regression is a case that flipped PASS to FAIL or ERROR between the two JUnit sets.

## Core rules

- Always export `LAIATH_WL_REPORT_DIR`: without it the per-case JSON goes to an auto-pruned pytest tmp dir.
- One profile, one server, one port at a time.
- The model directory and the GGUFs are staged by a person; the skill never downloads them.

## References

- Single-case counterpart: `/laiath:run-case-local`.
- Build: `.claude/commands/laiath/build-laiath-api.md`; server lifecycle: `.claude/commands/laiath/start-laiath-api.md`.
- Profiles: `workloads/ci-profiles/*.json`; catalog: `workloads/tests_catalog.csv`; tests: `workloads/tests_e2e/`.
- `/laiath:validation-testset` (S-591): designs the per-task case list (smoke/full, provenance).
