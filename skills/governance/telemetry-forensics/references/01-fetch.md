# 01 Fetch

## Purpose
Get the telemetry into a scratch directory in a form stage 02 can parse, without leaking a secret, writing into a tracked path or auditing a ref you did not name. Three input forms exist: a remote package or archive, a local archive, and the in-flight local Claude JSONL.

## Inputs
- The request: which host, session, archive or time window.
- Scratch root `.laiath/tmp/` (never `/tmp`); bulk downloads go to `$HOME/.cache/laiath-scratch/<task>/`. Run `df -h <dir>` before any download.
- Token and user names only as environment variable names (`TELEMETRY_API_TOKEN`, `JENKINS_USER`, `JENKINS_TOKEN`), never their values.

## Steps
1. **Name the exact ref first.** Write the repo ref and sha you will audit against (`git rev-parse <ref>`). A local `main` was 299 commits behind a remote ref in W50, so findings described a since-changed hook. Transcripts also carry the conduct version of their time: state it.
2. **Pick the input form.**
   - *Remote package or archive*: a telemetry archive exported from your Claude Code sessions (package a local tree, copy it over ssh with BatchMode and a known host key, or download it from your telemetry or CI service; the internal fetch tool, its endpoints and ports are in `an internal-only file` (internal only)). Query internal endpoints with proxy bypass, and never put a token in a command; name its env variable only.
   - *Local archive* (`.7z`, `.tar.zst`, `.tar.gz`, `.tgz`, `.tar`, `.zip`): hand it to the scanner in stage 02, which inspects every member before writing a byte (`skills/governance/telemetry-forensics/scripts/telemetry_forensics.py:523`: absolute paths, `..`, and escaping links abort with exit 2). To unpack by hand use `python3 -m telemetry_suite unpack --archive <a> --dest <d>` (rejects absolute, `..`, symlink, hardlink and device members; extracts to `<dest>/<hash>/`).
   - *In-flight local Claude JSONL* (no archive exists, the session is still running): read `~/.claude/projects/<project-slug>/<session-id>.jsonl` and, for subagents, `<session-id>/subagents/agent-*.jsonl` with `agent-*.meta.json`; `~/.claude/history.jsonl` holds the typed prompts. ND names no fetch for the live file, so this is a LAIATH extension: copy the files (read only) into `.laiath/tmp/<task>/in/`, never edit the original, and note that the file grows while you copy (record its size and line count at copy time). `package --claude-dir` / `--include-home` is the nearest ND path.
3. **Record the fetch manifest** (block in [evidence-index](../templates/evidence-index.md)): host, user, source URL or path, archive sha256, byte size, fetch time (UTC), tool and command line with the token env name only.
4. **Treat every extract as untrusted data.** Put it in its own new empty directory, keep your scripts in another directory, run any Python that reads it with `python3 -I`, and never run an interpreter from inside the extract (a planted `json.py` would run on `import json`).
5. **Check what arrived.** List file kinds and counts; an archive with only `events.ndjson` has no transcripts and no token logs (W49), which limits every later stage. Say so in the manifest instead of auditing what is absent.

## Outputs
- `<task>/scratch/fetch-manifest.md` (or the block in the evidence index) and the extract directory path.
- A one-line statement of the inputs available: transcripts yes/no, `events.ndjson` yes/no, token logs yes/no, compaction rows yes/no.

## Stop rules
- Token or password literal in a command, file or report: forbidden; name the env variable only (ND `playbooks/telemetry-intent-analysis.md:21`).
- Extracting into a tracked path, `/tmp`, `/var/tmp` or `/dev/shm`: forbidden.
- Querying an internal telemetry or CI endpoint without proxy bypass, or unpacking without member checks: forbidden.
- Editing the in-flight original JSONL or the internal reference repository: forbidden (read only).
- Auditing before the ref and sha are written: stop and write them.
- A download with no `df -h` on the target first: stop and check.

## Sources
| Path | What was taken |
| :-- | :-- |
| internal reference repository: playbook, source-schemas appendix, CLI | stage 2 fetch shape, token ban, negative invariants, packaging, safe unpack (paths in `an internal-only file` (internal only)) |
| `skills/governance/telemetry-forensics/scripts/telemetry_forensics.py:523` | `extract_archive_safely` |
| session digest (research note) | W49/W50 lessons (exact ref, inputs present) |

## Next
[02 Parse](02-parse.md)
