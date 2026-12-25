---
type: reference
---

# Prompt: Documentation Change (`doc`)

**Use when:** Writing, auditing, or refactoring documentation under `docs/` or `README.md` with no engine code changes.  
**Pipeline:** Direct light (`implement` → `check` review → commit on `feat/<slug>`).  
**Hardware needed:** Any laptop (CPU-only; no GPU or Rust toolchain required).  
**Typical artifacts:** `.laiath/tasks/<task>/prd.md`, `check-findings.md`, clean commits on `feat/<slug>`.

---

## What the harness will run

```text
Your prompt
  │
  ├─▶ Main creates task (--type doc) + isolated worktree (feat/<slug>)
  ├─▶ implement (sonnet) ──▶ audits sources, edits docs & assets
  ├─▶ check (opus) ──▶ verifies factual accuracy, links, and self-contained refs
  ├─▶ [if doc is read by contract tests] runner runs doc/link/parity checks
  └─▶ Main commits on feat/<slug>
```

> **Note:** Build+ULT is skipped for pure documentation changes (`doc-only skip`), unless the edited doc is checked by repository tests (such as `test_doc_reachability.py`, `ref_lint.py`, or `_test_harness_docs_contract.py`), in which case those checks still run.

---

## Copy-and-fill template

```text
--- copy from here ---
Task type: doc

Goal: {{WHAT DOC TO CREATE, AUDIT, OR UPDATE}}
Target files: {{FILE PATHS, e.g. docs/features/radix-attention.md}}
Target audience: {{WHO READS THIS, e.g. new contributors with zero prior repo knowledge}}

Requirements:
1. {{FACTUAL AUDIT OR CONTENT REQUIREMENT}}
2. {{STRUCTURE, SAMPLES, OR VISUAL REQUIREMENT}}
3. Verify every CLI command, flag, and relative link against the repository.
4. Keep references self-contained (no task-local IDs) and register any new `docs/**/*.md` files in `docs/_doc-index.yaml`.

Out of scope:
{{FILES OR ENGINE CODE NOT TO TOUCH}}
--- copy to here ---
```

---

## Filled-in example

```text
Task type: doc

Goal: Audit and refine `docs/getting-started/try-the-engine.md` so a newcomer can build and send their first API request in under 20 minutes.
Target files: docs/getting-started/try-the-engine.md
Target audience: Developers familiar with Rust and HTTP APIs who have never seen LAIATH before.

Requirements:
1. Verify every CLI flag (`--gguf`, `--max-concurrent`, `--max-ctx`, `--mtp-gguf`) against `laiath/crates/laiath-api/src/bin/laiath-api.rs`.
2. Add copy-paste `curl` commands with real expected JSON output (including the `laiath_metrics` block) for both streaming and non-streaming requests.
3. Add a compact troubleshooting table covering `STATUS_DLL_NOT_FOUND`, missing `sycl-ls` GPU devices, and out-of-memory allocation errors.
4. Confirm all relative links resolve and `ref_lint.py` passes cleanly.

Out of scope:
Do not modify Rust code or `laiath/README.md`.
```

---

## Check it yourself when done

- Run the documentation reachability and self-contained-reference linters from the task worktree:
  ```bash
  .venv/bin/python -m pytest .laiath/scripts/tests/test_doc_reachability.py -q
  .venv/bin/python .laiath/scripts/ref_lint.py check
  .venv/bin/python .laiath/scripts/scan_refs.py --diff
  ```
- Review the final diff:
  ```bash
  git -C .laiath/tmp/worktrees/<slug> diff --stat
  ```

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
