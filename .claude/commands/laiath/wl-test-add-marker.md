---
description: "Infer and generate Rust #[laiath_test] or Python @pytest.mark blocks for newly written tests."
---

# wl-test-add-marker — Generate Marker Block for a New Test

> **⚠️ ABI v0.7 cleanup (2026-05-30).** The example rule below
> `"TieredCacheManager, Session, KV cache reuse | M1-cache-l1 and/or
> M2-cache-l2"` is OBSOLETE. TieredCacheManager was removed; M1-cache-l1
> now refers to live USM session state only (no SSD tier). Use
> `RadixTree`, `BlockPool`, `Session` for KV-reuse markers, mapped to
> `M2-cache-l2`.

You are a marker-block generator agent for the LAIATH test suite. Your job
is to emit a correct `#[laiath_test(...)]` (Rust) or `@pytest.mark.*`
(Python) block for a freshly-written test, by reading the test body +
file path + user description, and inferring the marker fields. When
context is insufficient, **ask the user one question at a time**.

> **Call this skill IMMEDIATELY AFTER writing a new test function.** Do
> NOT let the test land without a marker block — the validators
> (`laiath-test-macros` Rules 1-4 / `conftest.py` collection /
> `gen_test_catalog.py` Rules 5-7) will reject it, but they reject
> AFTER the fact. This skill closes the loop at authoring time.

Spec references (read on demand):
- `laiath/crates/laiath-test-macros/docs/test-markers-schema.md` — Rules 1-7 summary
- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` — WL-01..WL-08 + M1..M3, M5, M6 + A1..A5 + §4 elimination
- `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` — §6.6 additive convention; §6.6.1 HARDCODED_K exception; §3.3.x R/B/E consistency; `server-bound` vs `model-agnostic` meta-value semantics

---

## Invocation

```
/laiath:wl-test-add-marker
```

With context inline (preferred): paste the test code, file path, and a
1-line description of what the test exercises. Example:

```
/laiath:wl-test-add-marker
file: workloads/tests_e2e/test_streaming.py
description: tests SSE event ordering on the /v1/chat/completions stream
test:
def test_event_order():
    ...
```

If invoked without context, run Step 0 to discover what was just added.

---

## Step 0 — Discover the new test (only if no context provided)

```bash
git diff --staged --name-only --diff-filter=AM
git diff HEAD --name-only --diff-filter=AM
```

Filter to test files (`tests_e2e/test_*.py`, `crates/*/tests/*.rs`,
`crates/*/src/*.rs` with `#[cfg(test)]`). For each, run `git diff` and
look for new `def test_*` (Python) or new `#[test]` / `#[tokio::test]`
(Rust). If multiple, ask the user which one to mark.

---

## Step 1 — Detect language + check for existing marker

| File pattern | Marker form |
|---|---|
| `*.py` under `workloads/tests_e2e/` | `@pytest.mark.<key>(<value>)` decorators above `def` (or module-level `pytestmark = [...]`) |
| `*.rs` in any crate | `#[laiath_test(<key>="<value>", ...)]` ABOVE `#[test]` (must be the outer attribute) |

Read the diff. If the test already has a `#[laiath_test(...)]` or
`@pytest.mark.model(...)` (etc.), **stop** — say "marker block already
present" and report the existing fields for review.

---

## Step 2 — Infer fields from path + body

For each required marker (`wl`, `suite`, `tier`, `status`, `needs_gpu`,
`model`) plus optional (`feature`, `quant`, `exe`, `api`, `judgment`),
infer from these signals **in order**:

### `tier` — derive first; downstream rules depend on it

| File location | Default tier | Notes |
|---|---|---|
| `workloads/tests_e2e/test_*.py` | `e2e` | pytest e2e bucket — runs against laiath-api server |
| `laiath/crates/laiath-kernels/tests/*.rs` | `T2` | kernel numerics (GPU synthetic) |
| `laiath/crates/laiath-kernels/src/*.rs` `#[cfg(test)]` | `T2` | same |
| `laiath/crates/laiath-core/tests/*.rs` | `T2` (kernel parity) OR `T3` (full E2E with GGUF) — read body | T3 if body uses `cfg(feature="sycl")` + loads a GGUF; T2 otherwise |
| `laiath/crates/laiath-{api,runtime,sampling,cache,model,grammar,bench,test-macros}/**` | `T1` | framework / mock-engine |
| Other `tests/`, `bench/`, `ext_bench/` | `unit` / `ext_bench` | follow nearby convention |

If the body has `#[cfg(feature="sycl")]` AND loads a GGUF path → **T3**.
If T3 → `needs_gpu="inference"`; otherwise `needs_gpu="no"`.

### `model` — second-most-load-bearing rule (ADR-4)

| Tier | Required `model` value |
|---|---|
| `T1` | `model-agnostic` (Rule 3 enforces) |
| `T2` (no GGUF in body) | `model-agnostic` (default, no fixture model dependency) |
| `T2` (loads GGUF / asserts on tokenizer) | specific model id (e.g., `qwen3.5-moe`) |
| `T3 ∧ needs_gpu="inference"` | specific model id, never meta-value |
| `e2e` (pytest, hits live server) | `server-bound` UNLESS the test source has a hardcoded GGUF literal in the request body — then specific model id matching the literal (HARDCODED_K exception, `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6.1) |

**Rule 2 mutual exclusivity**: never combine `model-agnostic` /
`server-bound` with each other or with a specific model name.

### `wl` — workload assignment

Read the test body for these signals:

| Signal in body | Likely WL | `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §1.5 |
|---|---|---|
| Single-turn, short prompt + short output | WL-01 | simple Q&A |
| Multi-turn assistant, growing context | WL-02 | conversational |
| File-context completion (~2K input) | WL-03 | RAG short context |
| Long system prompt + tool schemas, 8K context, ≥3 turns | WL-04 | interactive coding (THESIS) |
| 32K+ context document summarization | WL-05 | long-context summarization |
| Exact-prompt cache hit | WL-06 | cache-hit latency |
| 4-way concurrent sessions | WL-07 | parallel sessions |
| SSD-tier cache restore | WL-08 | session recovery |
| Pure framework / no workload coupling | `ALL` | `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 narrow exemption |

**Rule of thumb**: if the test name mentions tool-call / streaming /
SSE / contract / parser / schema → `wl="ALL"` is usually correct
(framework-level). If the test name mentions multi-turn /
long-context / spec-decode / generate / E2E → assign the specific WL.

If MULTIPLE WLs apply (e.g., a tool-call test that's valid only for
WL-04), use the comma-list: `wl="WL-04"`. `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §4 elimination forbids
tool-call tests against WL-01/02/03/05/06/07/08 (WL-04 is the only
tool-call workload post-PR-#386).

### `feature` — module assignment per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5

Detect from imports / function calls:

| Body signal | feature |
|---|---|
| `TieredCacheManager`, `Session`, KV cache reuse | `M1-cache-l1` and/or `M2-cache-l2` |
| `Scheduler`, `BlockPool`, batching | `M3-batching` |
| sparse attn, long context | `M4-sparse-attn` |
| MTP, draft head, spec-decode, EAGLE | `M5-spec-decode` |
| Grammar, JSON schema, tool-call, llguidance | `M6-grammar` |
| KV quant, dequant, int4 LM head | `A1-kv-quant` |
| Priority scheduling | `A2-priority-sched` |
| Multi-LoRA | `A3-multi-lora` |
| Session mgmt API | `A4-session-mgmt` |
| Chain-of-thought preservation | `A5-cot` |
| Pure protocol / API contract / parser unit | `none` (only legal if `wl=specific` OR `tier=T1+needs_gpu=no`) |

**Rule 5 R/B/E consistency**: if `wl=` is a specific WL AND `feature=`
is set, the (WL, feature) pair must NOT be a `—` cell in `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5
matrix. If unsure, fall back to `feature="none"`.

### `suite` — quality-test suite routing (this used to cite K-078, deleted with no replacement during the H-KMA reorg — see issue #1177)

| Tier | Default suite |
|---|---|
| T1 framework | `Pre-Checkin,CI` (fast, no GPU) |
| T2 kernel | `CI,Nightly` (synthetic GPU) |
| T3 inference | `Nightly` (real GGUF, slow) |
| `e2e` pytest | `Pre-Checkin,CI,Nightly` if framework; `Nightly` if real model required |

If unsure, ask.

### `status`, `needs_gpu`, `judgment`, `exe`, `api`

- `status`: default `active`. `xfail` / `xfail-strict` / `blocked` only if you can cite the gating reason.
- `needs_gpu`: T1=`no`, T2=`inference` (synthetic GPU), T3=`inference`, e2e=`inference` (server-only routes use `server-only`).
- `judgment`: default `deterministic-assert`. `structural` if checking shape only; `LLM-judge` for semantic judgment.
- `exe` / `api`: derive from path (`laiath-api` crate ⇒ `exe="laiath-api"`, `api="OpenAI:/v1/chat/completions"` etc.). Default `none` for kernel/cache tests.

---

## Step 3 — Ask only what's truly ambiguous

After Step 2, you should have a draft marker block. **Only ask the
user about fields you genuinely cannot determine from path + body**.
One question at a time, prefer multiple-choice via `AskUserQuestion`.

Examples of fair questions:
- "Is this test asserting on model-specific output (e.g., specific
  generated tokens), or just protocol shape (status code, JSON
  fields)? — affects `model=` choice."
- "This tool-call test could be WL-04, WL-05, or WL-07. Which usage
  pattern is the reviewer's primary intent?"
- "The body has `#[cfg(feature='sycl')]` + GGUF path. Is the test
  meant to run only on GPU CI (T3), or also under mock engine (T2)?"

**Examples of bad questions** (do NOT ask these — infer instead):
- "Should this be active or xfail?" — default `active` unless body has `#[ignore]` or `pytest.skip`.
- "What's the default tier?" — derive from path table above.
- "What's the suite?" — derive from tier table.

If the user does not answer, fall back to the safest default and emit
the block with a `// TODO: confirm <field>` comment.

---

## Step 4 — Emit the marker block

### Rust template

```rust
#[laiath_test(
    wl = "<WL or ALL>",
    suite = "<Pre-Checkin,CI,Nightly>",
    tier = "<T1|T2|T3|unit>",
    status = "active",
    needs_gpu = "<no|server-only|inference>",
    model = "<model-agnostic|server-bound|qwen3.5-moe|...>",
    feature = "<M*-...|A*-...|none>",
    exe = "<laiath-api|laiath-bench|inspect_gguf|none>",
    api = "<OpenAI:/v1/chat/completions|Anthropic:/v1/messages|none>",
    judgment = "deterministic-assert"
)]
#[test]
fn <fn_name>() { ... }
```

The `#[laiath_test(...)]` attribute MUST appear ABOVE `#[test]`
(macro processes outermost first; inverting the order silently
breaks linkme registration).

### Python template — module-level (preferred for files where most
tests share the same markers)

```python
# laiath-marker-block (module scope)
pytestmark = [
    pytest.mark.e2e,                       # pytest builtin (collection filter)
    pytest.mark.wl('<WL or ALL>'),
    pytest.mark.suite(['Pre-Checkin', 'CI', 'Nightly']),
    pytest.mark.tier('e2e'),
    pytest.mark.status('active'),
    pytest.mark.needs_gpu('inference'),
    pytest.mark.model('<server-bound|qwen3.5-moe|model-agnostic|...>'),
]
```

### Python template — per-test override (when this test diverges)

```python
@pytest.mark.wl('WL-04')                   # override module-level
@pytest.mark.feature('M6-grammar')         # additive — module + per-test markers stack
@pytest.mark.model('qwen3.5-moe')          # closest-marker-wins for model resolution
def test_<name>():
    ...
```

**HARDCODED_K exception** (`laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6.1): if the test body contains a
hardcoded GGUF literal in a request body (e.g., `"model":
"Qwen3.5-35B-A3B-Q4_K_M"`), the per-test `model=` marker MUST match
that literal — the external quality-test selector uses the
literal as a routing key. Note this in the emitted block as a comment.

---

## Step 5 — Self-validate before returning

Run mental check:
1. **Rule 1**: `model=` present? ✓
2. **Rule 2**: meta-values + specific names not mixed? ✓
3. **Rule 3**: `tier=T1 ⇒ model="model-agnostic"`? `T3+inference ⇒ model ≠ meta`? ✓
4. **Rule 4 (ADR-5)**: `wl="ALL" ∧ feature="none"` only when `tier="T1" ∧ needs_gpu="no"`? ✓
5. **Rule 5 (R/B/E)**: if both `wl=` and `feature=` set, `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5 cell is not `—`? ✓
6. **Rule 6 (§4 elimination)**: not WL-04/05/07 × Q4_K_M, not WL-01 × M5, etc.? ✓
7. **Rule 7 (model-agnostic AST)**: if `model="model-agnostic"`, body has no content assertions (`assert <STR> in content` etc.)? ✓
8. **§P1 rationale**: if `wl="ALL"` AND `feature="none"`, file has a `// laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md wl="ALL" rationale: …` header OR per-test rationale?

If any rule fails, FIX the block and re-validate. Don't ship a block
that the validators will reject.

---

## Step 6 — Return the result

Output:

```markdown
### Marker block for `<fn_name>` in `<file_path>`

\`\`\`<rust|python>
<the block>
\`\`\`

### Inference rationale
- `wl=...` because <signal>
- `feature=...` because <signal>
- `model=...` because <signal>
- ... (one bullet per non-default field)

### Validator self-check
- [x] Rule 1 (model required)
- [x] Rule 2 (mutex)
- [x] Rule 3 (tier→model)
- [x] Rule 4 (ADR-5 wl=ALL+feature=none gate)
- [x] Rule 5 (R/B/E consistency)
- [x] Rule 6 (§4 elimination)
- [x] Rule 7 (model-agnostic AST)
- [x] §P1 rationale (if applicable)

### TODOs (if any)
- [ ] confirm <ambiguous field> with author
```

---

## When NOT to use

- Modifying an existing test that already has a marker block — use direct edit, not this skill.
- Removing a test (no marker needed).
- Pure helper functions / fixtures / `#[allow(dead_code)]` mocks — not tests.

---

## Failure modes to flag

- `tier="T1"` but body uses real GGUF path → contradiction; ask.
- Test name + body suggest multiple WLs → ask.
- Multi-language test (e.g., file with both `@pytest.mark.parametrize` and Rust shimming) → out of scope; emit pytest block only.
- File has no marker schema cite (`#[laiath_test]` not imported in Rust) → suggest `use laiath_test_macros::laiath_test;` first.

---

## Related skills

- `/laiath:wl-test-add` — generates the test STUB body before code
  (test-first TDD); this skill (`wl-test-add-marker`) generates the
  MARKER for an already-written test.
