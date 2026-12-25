# News Generation — Category Tags, Data-Citation Rules, Rhetoric & Verification Checklist

Reference companion for `.claude/commands/laiath/news-generation.md`.

---

## Step 6 Details: Category Tag, Data Citations, Rhetoric & Examples

### Category tag

Exactly one bold `[Category]` tag per bullet immediately after `[YYYY/MM]`:

| Tag | Use for |
|---|---|
| `[Model]` | New model or hardware enablement |
| `[Feature]` | New engine capability shipped (perf, agentic, KV-cache, architecture) |
| `[Harness]` | CI/eval/observability/dev-process/self-audit improvements |
| `[Benchboard]` | Benchmark dashboard, scoring, or cross-engine comparison infrastructure (user-facing `[Harness]` subtype) |

Pick the tag matching the bullet's *primary* achievement clause.

### Citing data in the impact clause

- Pull only from committed, dated `measured` evidence (`docs/models/*/roofline/*.md`, or `docs/features/*.md` with `confidence: measured` — never `projected` or `status: PLANNED`), or verified CI/PR dry-run comparisons on the PR/issue thread.
- Do not cite numbers when recent runs contradict them or internal telemetry counters disagree within the same record; keep the bullet qualitative instead.
- Never cite nightly build numbers/dates (`per run 279`) in rendered prose.
- **Match number scope to achievement scope**: for a feature bullet, cite the feature's ON-vs-OFF verified comparison, not a narrow micro-kernel sub-optimization from an incidental PR title.

### Rhetoric & worked examples

- Prefer capability verbs (*enabled, unlocked, accelerated, automated, simplified, strengthened, expanded, scaled, reduced, improved*); avoid implementation verbs (*implemented, added, modified, updated, fixed, refactored*).
- **Never name specific competitor products** (`sglang`, `vLLM`, etc.) — use generic framing (*"leading inference engines"*, *"external, apples-to-apples scoring"*).

Good:
```markdown
- **[2026/07] [Harness]** **Identical requests at temperature=0 now produce identical tokens** — closing the last reproducibility gap raises confidence for production agent tool-calling deployments.
- **[2026/04] [Model]** **Qwen3.6-35B-A3B enabled on the config-driven model framework** — decode reaches ~49 TPS at 1K context and up to 83.7% of the measured memory-bandwidth roofline at 8K with MTP (k=2), establishing the project's primary supported model.
```

Bad (implementation-flavored, issue numbers, missing category/impact):
```markdown
- **[2026/07]** Fixed non-determinism bug (#874, #875).
```

---

## Step 8: Verification Checklist `[AI]`

Before finishing, verify:
- [ ] `grep -n "<<<<<<<\|=======\|>>>>>>>" README.md` shows zero conflict markers.
- [ ] Every bullet matches `- **[YYYY/MM] [Category]** **<Achievement>** — <Impact>.` (bold date, bold category, bold achievement, plain impact).
- [ ] Category tags use `[Model]` / `[Feature]` / `[Harness]` / `[Benchboard]`.
- [ ] Zero `(#NNN)` issue/PR citations, zero nightly build numbers, and zero competitor product names in rendered bullets.
- [ ] Every cited metric traces to uncontradicted `measured` evidence whose scope matches the named achievement.
- [ ] Every month tag comes from the commit/PR that actually completed the capability (verified by diff/message, not incidental trailer).
- [ ] Every named sub-component in a clustered bullet is independently verified complete (not scaffolding).
- [ ] Highlights count is 3–8; More count is 5–10; sorted newest → oldest; zero cross-section duplicates; flush-left `</details>` preceded by a blank line; passes cold VP + editorial gut-check.
