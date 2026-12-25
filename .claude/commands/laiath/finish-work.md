---
description: "Pre-commit verification checklist covering tests, code-spec sync, architecture-doc resync, and usage reporting."
---

# Finish Work - Pre-Commit Checklist

Before submitting or committing, use this checklist to ensure work completeness.

**Timing**: After code is written and tested, before commit

---

## Checklist

### 1. Code Quality

```bash
pnpm lint
pnpm type-check
pnpm test
```

- [ ] `pnpm lint` passes with 0 errors?
- [ ] `pnpm type-check` passes with no type errors?
- [ ] Tests pass?
- [ ] No `console.log` statements (use logger)?
- [ ] No non-null assertions (`x!`) or `any` types?

### 1.5. Test Coverage

- [ ] New pure function → unit test added?
- [ ] Bug fix → regression test added in `test/regression.test.ts`?
- [ ] Changed init/update behavior → integration test added/updated?
- [ ] No logic change (text/data only) → no test needed
- [ ] Engine/model/perf/bug-fix change → `validation-testset.yaml` full PASS at HEAD (S-591)?

### 2. Code-Spec Sync & 2.5 Hard Block (Infra/Cross-Layer)

If you fixed a bug or discovered non-obvious behavior, update the relevant code-spec doc. If touching infra or cross-layer contracts, verify before commit:

- [ ] Spec content is executable (real signatures/contracts), not principle-only text
- [ ] Includes file path + command/API name + payload field names
- [ ] Includes validation and error matrix, Good/Base/Bad cases, and required tests/assertions

### 3. API, 4. Database, 5. Cross-Layer & 6. Manual Testing

- **API changes**: input/output schemas, API docs, and client code updated.
- **Database changes**: migration, schema, queries, and seed data updated.
- **Cross-layer**: data flow, boundary error handling, types, and loading states verified.
- **Manual testing**: happy path, edge cases, error states, and reload behavior verified.

### 6.5. Environment-Neutral References Scan `[AI]`

Run `python3 .laiath/scripts/scan_refs.py --staged --surface precommit` and `python3 .laiath/scripts/scan_refs.py --diff <base> --surface prepush` (`<base>` is printed by `python3 .laiath/scripts/laiath_resolve.py show`). Fix each hit (resolver, role placeholder, `an internal-only file<path> (internal only)` pointer) or register a pattern with `scan_refs.py add` before reporting done. Rule: `.claude/rules/behavioral-guidelines.md` section 12.

### 7. `docs/architecture/authoritative-architecture.md` Architecture Sync (Auto-Scan) `[AI]`

> **Rule.** `docs/architecture/authoritative-architecture.md` must be re-synced in the **same commit** whenever the diff changes module catalogue, tier layering, or normative rules.

**Step 7.1 — Collect the diff:** `git diff --cached --name-status` / `git diff --name-status HEAD` / `git diff --name-status <base>...HEAD` (base from `.laiath/worktree.yaml`; commit on the task's feature branch from its worktree).

**Step 7.2 — Trigger matrix:**

| Trigger | Matches | Section to update |
|---------|---------|-------------------|
| New / deleted `laiath-*/` crate directory | `laiath/crates/laiath-*/` | §2 tier table, §3 catalogue |
| `Cargo.toml` dependency edge change | `laiath/crates/*/Cargo.toml` `[dependencies]` diff | §2.1 current state, possibly §8 gaps |
| New `.rs` module at `src/` or `src/<subdir>/` | `A laiath/crates/*/src/**/*.rs` | §3.x module catalogue |
| Deleted / renamed module | `D` or `R` status for files in §3 | §3.x + gap add/close |
| Signature/role change of a file in §3 | public surface diff | §3.x |
| New binary | `laiath/crates/*/src/bin/*.rs` added | §3.10 |
| New narrow-waist trait or enum | `KernelBackend`, `ModelLoader`, `AttentionDispatch`, `FfnDispatch`, etc. | §4 + §6 |
| Hot-path data flow change | `forward.rs`, `dense.rs`, `forward_dflash.rs`, `generate.rs`, `spec_decode/*` | §5 + possibly §6 |
| Closed / new gap | removes backing evidence or diverges from §6 | §8 (delete closed row or add `G-NEW-*` row) |

If none match, note `"no docs/architecture/authoritative-architecture.md resync needed"` in the report.

**Step 7.3 — Apply & Step 7.4 — Verify:** Read and edit the affected section (English only), bump `"Last reviewed:"` footer date (and §2.1 date if changed), and verify:

```bash
git diff --name-only HEAD | grep -q "authoritative-architecture.md" \
  && echo "[ok] authoritative-architecture.md updated" \
  || echo "[!] authoritative-architecture.md not updated — recheck §7.2 triggers"
test -f docs/architecture/authoritative-architecture.md
grep "Last reviewed:" docs/architecture/authoritative-architecture.md | head -n 1
```

### 7.5. Research Accuracy Audit & 8. Skill / Command Usage Report `[AI]`

- **§7.5 (when §7.2 fired):** Classify `authoritative-architecture.md` edits (`Additive` / `Incremental` / `Structural`), compare `Structural` edits against `prd.md` `### Architectural decisions`, and emit the `## Research Accuracy` block (non-blocking).
- **§8 (always):** Run the read-only `~/.claude/projects` transcript scanner to emit the session's `Skill(...)` and `/command` usage table (non-blocking).

Full procedures and copy-paste scripts for **§7.5** and **§8**: read `.claude/commands/laiath/references/finish-work-audits.md`.

### 9. Task learnings `[AI]` (advisory, no gate)

- If `<task>/learnings.md` exists, review it: promote each `open` entry to `CLAUDE.md`, `AGENTS.md` or `.claude/rules`, or mark it `closed`. Entry format is in the file header. No hook checks this step.

---

## Quick Check Flow

```bash
pnpm lint && pnpm type-check
git status && git diff --name-only
git diff --name-only HEAD | grep -E '^(laiath/crates/[^/]+/(src/|Cargo\.toml))' \
  && echo "[!] architecture-relevant diff — run §7 authoritative-architecture.md resync" \
  || echo "[ok] no architecture-relevant paths in diff"
```

---

## Common Oversights & Related Commands

- Common oversights: unsynced code-spec docs, abstract-only infra specs, missing migrations/tests, leftover `console.log`, unsynced `docs/architecture/authoritative-architecture.md`, unrecorded structural arch misses (§7.5).
- Related commands: `/laiath:finish-work` (pre-commit completeness), `/laiath:break-loop` (deep root-cause analysis after debugging).

> **Core Principle:** Complete work = Code + Docs + Tests + Verification + **`docs/architecture/authoritative-architecture.md` in sync with reality**.
