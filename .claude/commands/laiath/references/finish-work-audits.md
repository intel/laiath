# Finish Work — §7.5 Research Accuracy Audit & §8 Skill/Command Usage Report

Reference companion for `.claude/commands/laiath/finish-work.md`.

---

## §7.5. Research Accuracy Audit `[AI]`

> **Purpose.** Detect whether the Research phase (Step 5 + 5.5 architecture-conflict gate, folded into red-team's challenge memo) anticipated architectural impact. Diagnostic, **not blocking** — never prevents a commit, but any MISS MUST be reported to the user.

Runs **only when §7.2 triggers fired** (skip if no `docs/architecture/authoritative-architecture.md` resync was needed).

### Step 7.5.1 — Classify the architectural impact

Categorize each `docs/architecture/authoritative-architecture.md` edit from §7.3:

| Category | Definition | Example |
|----------|-----------|---------|
| **Additive** | New module, new binary, new gap entry — existing architecture unchanged. | New `spec_decode/dflash.rs` module, new `dflash_bench` binary |
| **Incremental** | Small extension to existing structures — updated line counts, refreshed gap descriptions, new cross-reference. | G-3 "forward.rs shrunk from 2865 → 1710 LOC" |
| **Structural** | Changed tier table, moved code between crates, added/removed a narrow-waist trait, closed or extended a §7 gap, altered a §6 invariant. | Added a new dependency edge core→engine, moved `arches.rs` from core to model crate, closed G-NEW-B |

If **all edits are Additive or Incremental** → emit `[§7.5] Arch impact: additive/incremental only — no Research accuracy issue.` and stop. If **any edit is Structural** → proceed to Step 7.5.2.

### Step 7.5.2 — Compare against Research predictions

Read `prd.md` (path from `task.py current`, the session pointer) for `### Architectural decisions`:

| Scenario | Meaning | Report |
|----------|---------|--------|
| **Section exists and covers the structural change** | Pipeline worked. | `[§7.5] Structural change was predicted by red-team's arch check (PRD row #N). Pipeline OK.` |
| **Section exists but misses this structural change** | Partial blind spot. | `[§7.5] ⚠ PARTIAL MISS — structural change "<summary>" was NOT in PRD Architectural decisions. red-team's arch check missed it; discovered during Implement.` |
| **Section does not exist** | Full blind spot. | `[§7.5] ⚠ FULL MISS — structural arch change but no "Architectural decisions" section in PRD. Research phase did not anticipate this.` |

### Step 7.5.3 — Root-cause annotation (on any MISS)

For each PARTIAL MISS or FULL MISS, annotate:
1. **When decided** (phase + approximate trigger).
2. **Why Research missed it**: `arch check not run` | `arch check ran but rubric gap` | `arch check ran, flagged it, but user deferred` | `code-level surprise`.
3. **Suggested pipeline fix**: add trigger row to §7.2, add conflict type to `.claude/agents/red-team.md`, add §7 gap entry to `docs/architecture/authoritative-architecture.md`, add search pattern to Research Agent, or `"No fix needed — one-off situation."`

### Step 7.5.4 — Emit report block

```markdown
## Research Accuracy

- `docs/architecture/authoritative-architecture.md` edits: <N> structural, <M> additive/incremental
- PRD Architectural decisions: <present/absent>
- Verdict: <PIPELINE OK / PARTIAL MISS (N items) / FULL MISS>

### MISS details (if any)

#### MISS #1: <one-line summary>
- Decided during: <phase + approximate trigger>
- Root cause: <one of the 4 categories above>
- Suggested fix: <one-liner>
```

---

## §8. Skill / Command Usage Report `[AI]`

> **Rule.** Scan the latest Claude Code transcript `.jsonl` under `~/.claude/projects/<project-slug>/` and emit a table of every `Skill` tool call and user-typed slash command observed (informational, non-blocking).

Run read-only:

```bash
python - <<'PY'
import json, os, re, collections, datetime
from pathlib import Path

projects_root = Path(os.path.expanduser("~/.claude/projects"))
if not projects_root.exists():
    print("(no ~/.claude/projects dir — Claude Code transcript not available)")
    raise SystemExit(0)

cwd = os.getcwd()
slug_core = cwd.replace(":", "").replace("\\", "-").replace("/", "-").lstrip("-")
proj_dir = None
for child in projects_root.iterdir():
    if child.is_dir() and slug_core and slug_core.lower() in child.name.lower():
        proj_dir = child
        break
if proj_dir is None:
    dirs = sorted((p for p in projects_root.iterdir() if p.is_dir()),
                  key=lambda p: p.stat().st_mtime)
    if not dirs:
        print("(no project subdirs under ~/.claude/projects)")
        raise SystemExit(0)
    proj_dir = dirs[-1]

jsonls = sorted(proj_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
if not jsonls:
    print(f"(no .jsonl transcripts in {proj_dir})")
    raise SystemExit(0)
session = jsonls[-1]

counts = collections.Counter()
first = {}
last = {}
cmd_re = re.compile(r"<command-name>([^<]+)</command-name>")

def bump(key, ts):
    counts[key] += 1
    first.setdefault(key, ts)
    last[key] = ts

def short_ts(ts):
    if not ts: return "?"
    try:
        dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%m-%d %H:%M")
    except Exception:
        return ts[:16]

with open(session, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        try:
            rec = json.loads(line)
        except Exception:
            continue
        ts = rec.get("timestamp")
        msg = rec.get("message", {}) or {}
        content = msg.get("content", [])

        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_use":
                    if item.get("name") == "Skill":
                        inp = item.get("input", {}) or {}
                        skill = inp.get("skill", "<unknown>")
                        bump(f"Skill({skill})", ts)

        text = ""
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("type") == "text":
                    text += c.get("text", "")
        for m in cmd_re.finditer(text):
            cmd = m.group(1).strip().lstrip("/")
            if cmd:
                bump(f"/{cmd}", ts)

print(f"Transcript: {session.name}")
if not counts:
    print("(no Skill tool calls or slash commands recorded in this session)")
    raise SystemExit(0)

print()
print("| Name                              | Count | First          | Last           |")
print("|-----------------------------------|-------|----------------|----------------|")
rows = [(key, n, short_ts(first.get(key)), short_ts(last.get(key))) for key, n in counts.items()]
rows.sort(key=lambda r: (not r[0].startswith("/"), -r[1], r[0]))
for name, n, fst, lst in rows:
    print(f"| {name:<33} | {n:>5} | {fst:<14} | {lst:<14} |")
PY
```

Counts `Skill(...)` tool calls and `<command-name>` slash commands only (excludes subagent `Task` and raw `Read`/`Bash`/`Edit` calls).
