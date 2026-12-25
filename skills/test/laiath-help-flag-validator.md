---
name: laiath-help-flag-validator
description: Use before running any multi-run benchmark sweep or CI workflow that invokes `laiath-api` or `laiath-bench` with flags. Captures the current `--help` output and validates candidate flag names. Prevents silent sweep failures from flag drift across LAIATH versions.
---

# LAIATH Help Flag Validator Skill

> **⚠️ ABI v0.7 cleanup (2026-05-30).** This skill's worked example
> uses `--kv-tier2-mb` / `--kv-tier3-gb` as the canonical "drifty
> flag" demo. Those flags were *removed* in v0.7 (the tier cache they
> controlled was removed entirely on UMA hardware). The same fate hit
> `--radix-cache` on 2026-06-01 — radix prefix cache is now always on
> (paged KV is the sole backend). Rewrite the worked example around
> an actually-existing flag (e.g. `--max-concurrent`,
> `--kv-cache-dtype`, or `--mtp-gguf`).

`--help` snapshot gate for multi-run sweeps. LAIATH's CLI surface evolves
across releases. A sweep that issues a since-renamed flag does not fail
loudly — the flag is ignored or `clap` exits, and the sweep silently
produces bogus numbers.

This SKILL captures a pinned `--help` snapshot, validates the candidate
flag set against the snapshot, and either greenlights the sweep or
surfaces the exact mismatch before any run starts.

---

## When to use

- Before any invocation of `cargo xtask benchmark`.
- Before any nightly sweep (Benchmarks repo).
- Before adding a new CI workflow that invokes `laiath-api` or
  `laiath-bench`.
- Before release qualification builds.
- At least every 24 hours while CLI flags are not frozen — snapshots
  older than 24h are stale if main received commits in the interim.

Do NOT skip because "the flags haven't changed recently". Flag drift is
precisely the failure mode this SKILL exists to catch.

---

## Capture procedure

Pin snapshots under `.benchmark-flags/`. Directory is canonical — create
if missing.

```bash
mkdir -p .benchmark-flags
TS="$(date -u +%Y%m%d)"
SHA="$(git -C laiath rev-parse --short=12 HEAD)"

laiath/target/release/laiath-api   --help \
  > .benchmark-flags/laiath-api.help.${TS}.${SHA}.txt
laiath/target/release/laiath-bench --help \
  > .benchmark-flags/laiath-bench.help.${TS}.${SHA}.txt

# Record the SHA256 of each snapshot; sweeps cite these in their reports
sha256sum .benchmark-flags/laiath-api.help.${TS}.${SHA}.txt \
          .benchmark-flags/laiath-bench.help.${TS}.${SHA}.txt \
  >> .benchmark-flags/snapshots.sha256
```

The filename carries the date AND the git SHA. A snapshot
`laiath-api.help.20260426.d0f10dff75db.txt` is traceable to the exact
binary that produced it.

Snapshots are not committed to the repo — they're artifacts per
workstation. `.benchmark-flags/snapshots.sha256` is committed; the
actual `.txt` files are `.gitignore`d.

---

## Validate procedure

Given a candidate flag list for a sweep, confirm each `--flag` appears in
the relevant snapshot.

```bash
# Example candidate for a decode-throughput sweep
CANDIDATE="--kv-tier2-mb 256 --max-concurrent 4 --think-budget low
           --model $LAIATH_GGUF --kv-tier3-gb 12"

SNAPSHOT=".benchmark-flags/laiath-api.help.${TS}.${SHA}.txt"

for flag in $(echo "$CANDIDATE" | grep -oE -- '--[a-zA-Z0-9-]+'); do
  if ! grep -q -- "$flag" "$SNAPSHOT"; then
    echo "FAIL: $flag not documented in $SNAPSHOT"
    exit 2
  fi
done
echo "PASS: all candidate flags validated against $SNAPSHOT"
```

---

## Fail conditions

1. **Missing flag** — the candidate sends `--kv-tier-2-mb` but the
   snapshot documents `--kv-tier2-mb`. clap emits "unexpected argument"
   and exits 2; a sweep that ignores the exit code proceeds with no
   tier-2 and measures cold-path numbers. Surface as
   `MISSING: --kv-tier-2-mb (did you mean --kv-tier2-mb?)`.
2. **Type mismatch** — `--max-concurrent` is documented as `u32` but the
   candidate passes `-4`. clap rejects; surface as
   `TYPE: --max-concurrent expects u32, got -4`.
3. **Deprecated flag** — snapshot shows
   `--legacy-kv-size (DEPRECATED: use --kv-tier2-mb)`. Surface the
   deprecation even if the flag still parses. Sweeps must migrate to the
   new spelling within one release.
4. **Hidden flag** — the candidate uses `--dev-unstable-foo` and the
   snapshot lists it under a "hidden/dev" section. Surface as
   `HIDDEN: --dev-unstable-foo (dev-only; do not use in release sweeps)`.
5. **Stale snapshot** — the pinned snapshot is older than 24h AND the
   git SHA in its filename is not the current working tree SHA. Refuse
   validation; require re-capture.

---

## Output

A pass/fail verdict with enumerated findings:

```
VALIDATION RESULT: FAIL (2 issues)

Snapshot: .benchmark-flags/laiath-api.help.20260426.d0f10dff75db.txt
  (captured 2026-04-26, SHA256: 3f4a...)

Candidate flags reviewed: 7
Issues:
  - MISSING: --kv-tier-2-mb (did you mean --kv-tier2-mb? snapshot line 47)
  - DEPRECATED: --legacy-kv-size (snapshot line 82: use --kv-tier2-mb)

Sweep MUST NOT proceed. Fix candidate and re-validate.
```

On PASS, log the snapshot SHA256 the sweep validated against; the sweep's
own report must quote this SHA256 so its numbers are reproducible.

---

## Integration

This SKILL is a **precondition** for:

- the benchmark skill in the separate Benchmarks repo (`$LAIATH_BENCH_DIR`)

Add to their prerequisites block:

> Before invoking the sweep, run `skills/test/laiath-help-flag-validator.md`
> against the candidate flag set. Do not proceed on FAIL.

Any CI workflow under `.claude/hooks/` that invokes `laiath-api` with
flags should wrap its invocation with a call to this validator.

---

## Version pinning

Every sweep report cites the snapshot it validated against:

```markdown
## Sweep reproducibility

- LAIATH binary: `d0f10dff75db`
- Help snapshot: `.benchmark-flags/laiath-api.help.20260426.d0f10dff75db.txt`
  (SHA256: `3f4a…e201`)
- Flag set validated: 7 flags, 0 issues
```

If the snapshot SHA256 in a report does not match any entry in
`.benchmark-flags/snapshots.sha256`, the report is not reproducible and
must be re-run.

---

## Output contract

- **Problem class**: flag-drift preflight
- **What was checked**: [snapshot path + SHA256, candidate flag count,
  snapshot age in hours, git SHA match]
- **Strongest signal**: [either "all N flags validated against snapshot
  <SHA256>", or the first failing flag quoted with its snapshot line
  number]
- **Current best hypothesis**: [1 sentence — e.g., "candidate is
  sweep-ready" / "3 flags need correction before sweep", with confidence]
- **Ruled out**: [flags that looked suspicious but matched the snapshot
  exactly (alias/subcommand quirks), with why]
- **Next step**: [one concrete action — e.g., "re-run sweep with
  --kv-tier2-mb", or "re-capture snapshot at current HEAD"], whose
- **Production risk**: None / Low / Medium / High, with one-sentence
  justification (FAIL before sweep = None; ignored FAIL that leaks into a
  published number = High)
