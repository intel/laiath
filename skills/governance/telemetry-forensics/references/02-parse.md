# 02 Parse

## Purpose
Turn the fetched files into counted, verifiable material: scanner report, optional digest or SQLite dataset, and a counts table whose every number was recomputed from raw rows or is marked `UNVERIFIED:`.

## Inputs
- The extract or the in-flight copy from [01 Fetch](01-fetch.md) and its manifest.
- Scratch directories under `.laiath/tmp/<task>/`.

## Steps
1. **Run the scanner** (stdlib only; D1-D10 are defined in [SKILL.md](../SKILL.md); the command block lives there, section 1, copy it from there and nowhere else). Output: `forensics-report.json` and `forensics-summary.md`.
2. **Know what the scanner does not do**: no SQLite ingest, no lane sharding, no finding ledger, no fetch. Those are the optional dataset path (step 4) and stage 03.
3. **Parse hazards to apply to any parser you write**
   - Filter `record.type == "assistant"` for assistant claims; raw grep over debug logs also counts echoed request history (`api-request-blob`).
   - Thinking blocks are encrypted on recent Claude Code (`"thinking": ""`): an empty block is not evidence of silence.
   - Typed prompts include `queued_command` attachments; count them as ND `core/log_extract.py` does, and skip `isCompactSummary` and `isMeta` user rows when counting human prompts (`skills/governance/telemetry-forensics/scripts/telemetry_forensics.py:1261`).
   - **Compaction rows.** A compaction leaves a `system` row with `subtype == "compact_boundary"` and a `compactMetadata` object (trigger, preTokens, postTokens), then a `user` row with `isCompactSummary: true` that holds the summary text; the hook side shows a `SessionStart:compact` event. The scanner detects these at `skills/governance/telemetry-forensics/scripts/telemetry_forensics.py:985` (hook name or `compact_boundary`), `:999` (`SessionStart:compact`, `subagent: false`) and `:1170` (sidechain). Checked on a real transcript (this session's 8f3392ed row set): 21 `compact_boundary` rows and 28 rows carrying `isCompactSummary` were present, so text before a boundary is only a summary: read the raw rows, never the summary, for quotes.
   - Zero records of a kind means "not instrumented", not "absent" (W49: 0 prompt and 0 token events).
   - A join across sources with no shared key (proxy spans) is reported as a range, not a point value.
4. **Optional dataset path (ND).** `python3 -m telemetry_suite ingest --db <db> --source <dir>` builds a WAL SQLite; open it for reading only (`?mode=ro`, `query --view <view>` or one `--sql` SELECT; the `compactions` view answers the compaction question here). Write `dataset-manifest.json` 1.0.0 with `session_id`, `project`, `datasets[]` (`filename`, `hub_rel_path`, `sha256`, `size_bytes`, `previous_sha256`, `previous_size_bytes`, free-text `ws14_change`, `tables{}`, `rebuild_command`); a gate compares hash and size to the DB.
5. **Optional digest path (W50).** `python3 -I digest.py <extract_dir> <out_dir>` writes one JSONL row per raw event: `main-<sid8>.jsonl`, `sub-<sid8>-<agent>.jsonl` (`digest.py:6`), `agents.jsonl`, `manifest.json`; text is cut to 300 or 400 characters with secrets replaced by REDACTED, `i` is the 0-based raw line index. The lane charter writes the sub key as `sub-<parent8>-<agent>`: use the key the digest produced, not either text. Digest v1 left the text of 76+22 Stop-hook block rows empty (wrong attachment fields; v2 reads `content`, `blockingError`, `stderr`, `stdout`, `message` ...), so spot-check a few block rows of the digest against the raw lines before trusting it.
6. **Recount before any lane starts.** Compute baseline numbers from raw rows with a small `python3 -I` script: prompts, turns, tool errors. W50 baseline: 87 prompts, 533 turns, 115 tool errors, while a naive `is_error` grep gave 123 (blob records inflate it). Write the script path next to the number.
7. **Counts table.** One row per number: value, method (script path), raw source, `recomputed` or `UNVERIFIED:`.

## Outputs
- `forensics-report.json`, `forensics-summary.md`, optional `dataset-manifest.json`, optional digest directory.
- A counts table (template block in [evidence-index](../templates/evidence-index.md)).

## Stop rules
- Reporting a count you did not recompute without `UNVERIFIED:`: forbidden.
- Parsing raw `thinking` as evidence of silence: forbidden.
- Mutating the SQLite during `query` or `analyze`: forbidden (ND `playbooks/telemetry-intent-analysis.md:23`).
- Quoting a user from a compaction summary row: forbidden; quote the raw human row.
- Trusting a digest without checking its Stop-hook block text against raw rows: forbidden.

## Sources
| Path | What was taken |
| :-- | :-- |
| `skills/governance/telemetry-forensics/scripts/telemetry_forensics.py:985` | compaction detection, scanner |
| internal reference repository: SQLite appendix, digest script, dataset manifest | read-only SQLite, views, `compactions`, digest keys, cuts, redaction, manifest fields (paths in `an internal-only file` (internal only)) |
| session digest (research note) | baseline recount, lessons 2 and 3 |

## Next
[03 Audit](03-audit.md)
