---
description: "Regenerate the executive README News section (Highlights and More) from closed GitHub issues and merged PRs."
---

# News Generation — README News Section Refresh

Regenerate the `## 📢 News` section of the top-level `README.md` from closed GitHub issues/PRs into two tiers — visible **Highlights** and collapsed **More** — written as an executive product-news page, not a changelog.

---

## Usage

```
/laiath:news-generation [--highlights-since <YYYY-MM-DD>] [--repo <owner/repo>]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--highlights-since` | no | first day of current month minus 4 weeks (≈ trailing 6 weeks) | Closed items on/after this date are Highlights candidates; earlier items are More candidates |
| `--repo` | no | current repo (`gh repo view`) | `owner/repo` to pull closed issues/PRs from |

---

## Step 0: Audience and non-goal `[AI]`

Target reader: VP / senior engineering leadership. State **what new capability the project gained, why it matters, and how it advances long-term strategy** — never file/kernel names or code-level changelog lines.

---

## Step 1: Determine the two time windows `[AI]`

- **Highlights window**: `--highlights-since` through today (default trailing ~6 weeks).
- **More window**: closed strictly before `--highlights-since` back to the first closed issue/PR.
- Re-derive both lists from full evidence every run; use the previous `README.md` News section only for Step 5 continuity/dedupe sanity checks.

---

## Step 2: Pull closed-issue/PR evidence `[AI]`

```bash
gh issue list --state closed --limit 1000 --json number,title,closedAt \
  --jq '.[] | [.number, .closedAt, "ISSUE", .title] | @tsv' > closed_issues.tsv

gh pr list --state closed --limit 1000 --json number,title,closedAt,mergedAt \
  --jq '.[] | select(.mergedAt != null) | [.number, .closedAt, "PR", .title] | @tsv' > closed_prs.tsv

cat closed_issues.tsv closed_prs.tsv | sort -t$'\t' -k2 > closed_all.tsv
```

Exclude closed-without-merge PRs (`select(.mergedAt != null)`). Paginate or raise `--limit` if near 1000. Split `closed_all.tsv` on `--highlights-since`.

---

## Step 3: Score and filter candidates `[AI]`

- **Qualifying categories**: Agentic, Harness, Workloads/usage, Performance/efficiency, Architecture, User value.
- **Exclude**: typo/format fixes, dependency bumps, code movement, cleanup, refactors without capability gain, isolated bug fixes without a VP-visible capability angle.
- **VP filter**: keep only items demonstrating competitive advantage, velocity, platform maturity, AI-native engineering, customer readiness, performance leadership, ecosystem expansion, or scalability.
- **News Score (0–100)**: `+30` new capability · `+25` significant perf · `+20` agentic · `+20` harness · `+15` workload/hw enablement · `+15` arch milestone · `+10` DX · `+10` customer impact; `−30` bug-fix-only · `−25` refactor-only · `−20` cleanup-only · `−15` docs-only · `−15` dep update. Frame impact via `docs/LAIATH_manifesto.md` principles.
- **Thresholds**: Highlights ≥ 80; More = genuine historical milestone (low-score items are dropped, never demoted into More).

---

## Step 4: Cluster into capability arcs `[AI]`

Group same-theme issues/PRs into one capability-arc bullet (keep `#NNN` in scratch notes only; never render them). **Independently verify every named sub-component** (closing issue, runnable entry point, or result artifact) — drop scaffolding sub-claims from broad PR titles.

---

## Step 5: Cap section sizes and dedupe `[AI]`

- **Highlights**: 3–6 items normally (8 max). **More**: 5–10 items.
- Zero cross-section duplicates; drop aged Highlights superseded by later work; prune superseded More items; apply cold editorial gut-check (cut reframed bug-fixes first if borderline).

---

## Step 6: Bullet format contract `[AI]`

```
- **[YYYY/MM] [Category]** **<Achievement>** — <Impact>.
```

- Bold `[YYYY/MM]`, bold `[Category]` (`[Model]` | `[Feature]` | `[Harness]` | `[Benchboard]`), bold `<Achievement>`, plain `<Impact>` after ` — `.
- Single completion month tag (`[YYYY/MM]`, never a range), verified from the actual completing commit/PR diff (not incidental issue trailers). No `(#NNN)` numbers.
- Read `.claude/commands/laiath/references/news-generation-rubric.md` for category-tag rules, `measured`-data citation rules, rhetoric/competitor-naming bans, worked examples, and the **Step 8 verification checklist**.

---

## Step 7: Assemble into `README.md` `[AI]`

Replace `## 📢 News` up to the next `##` heading (no `### Highlights` / `### More` subheadings; sort newest → oldest; keep `</details>` flush-left after a blank line):

```markdown
## 📢 News

- <Highlights bullets, newest first>

<details>
<summary>More</summary>

- <More bullets, newest first>

</details>
```

Rebase/re-apply cleanly if other `README.md` sections changed concurrently, then run **Step 8** in `.claude/commands/laiath/references/news-generation-rubric.md`.
