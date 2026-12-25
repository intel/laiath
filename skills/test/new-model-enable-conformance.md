# New-Model-Enable Conformance Gate (S-586)

**TRIGGER**: enabling/registering a NEW model or arch in LAIATH — a new
`ModelArch` variant, a new GGUF that will be served, or a re-quant whose
`tokenizer.chat_template` string changed. This gate is **MANDATORY** and
**blocks serving** the model. Do not skip it because a model "looks like" a
previously-enabled family — a different GGUF export can carry a different
literal `tokenizer.chat_template`.

## Why this is mandatory now (not merely nice-to-have)

Issue #1402 made **minijinja the SOLE chat-template renderer** in LAIATH —
there is no HF/Python fallback path at serve time. The model's GGUF
`tokenizer.chat_template` is executed **verbatim** by minijinja. If minijinja
renders even slightly differently from the HF reference (whitespace from
`trim_blocks`/`lstrip_blocks`, `tojson` spacing/`ensure_ascii`, an uncovered
pycompat string method, an unregistered global like `strftime_now`, a
thinking-default mismatch), the served prompt silently mis-tokenizes — no
loud error, no crash, just a subtly wrong prompt and a quality regression
that looks like "the model is just worse." HF-conformance is therefore not
optional at model bring-up; it is the only thing standing between the
refactor's flexibility and a silent regression.

## Procedure — all three tiers must be GREEN before the model is served

### 1. Tier A — raw tokenizer encode conformance

```bash
python tools/tok-conformance/gen_goldens.py \
    --hf <hf-tokenizer-dir-or-hub-id> --model-key <key> --out <fixtures-dir>
```

Generates `encode_fixtures.json` / `special_tokens.json` / `meta.json` from
the HF tokenizer. Run/extend the Rust-side encode-conformance test suite
against these fixtures and confirm it matches: special tokens map to a
single id, the pretokenizer boundary behavior agrees (whitespace, punctuation,
contractions, unicode), and a vocab sample round-trips.

### 2. Renderer HF-golden — the load-bearing tier post-#1402

Because minijinja is now the sole renderer, this is the tier that directly
catches what the refactor made mandatory:

1. Extract the model's literal chat template from its GGUF:
   `laiath_model::gguf::GgufFile::get_str("tokenizer.chat_template")`
   (see `laiath/crates/laiath-model/src/jinja_render.rs:305`) — write it out
   to a `.jinja` file.
2. Generate the HF-render golden:
   ```bash
   python tools/tok-conformance/gen_render_goldens.py \
       --template <that.jinja> --corpus tools/tok-conformance/corpus.jsonl \
       --out <goldens.json>
   ```
   This replicates the exact sandboxed Jinja2 environment
   `apply_chat_template` builds internally (`ImmutableSandboxedEnvironment
   (trim_blocks=True, lstrip_blocks=True)` + `raise_exception` /
   `strftime_now` globals + a `tojson` filter bound to Python-default
   `json.dumps(..., ensure_ascii=False)`) — no `transformers` package or
   model download required.
3. Add or extend a `render_matches_hf_golden_<model>` Rust test (pattern:
   `render_matches_hf_golden_qwen38` in
   `laiath/crates/laiath-model/src/jinja_render.rs`) asserting minijinja's
   render output == the HF golden, **0 mismatches**. A non-zero mismatch here
   is a silent tokenization/quality bug that will reach production at serve
   time, not a test nitpick — treat it as a release blocker for the model.

### 3. Tier B — full-path prompt-id conformance

**Check the target arch's tool-calling capability before choosing the corpus
flag.** If the plan phase's "Capability Gaps" note (or a direct check of
`arches::supports_tools_for(arch)` in
`laiath/crates/laiath-engine-base/src/model/arches.rs`) says the arch does
NOT support tool-calling, use `--no-tools` — a `--tools` corpus against such
an arch will have every request rejected server-side
(`tools_unsupported_for_model`), producing a 0-requests-compared false
"VERDICT: ALL BIT-MATCH" instead of an actual conformance signal.

```bash
python tools/tok-conformance/corpus/make_corpus.py --out <corpus.jsonl> --tools  # or --no-tools, see above
tools/tok-conformance/run_conformance.sh \
    --gguf <path.gguf> --hf <hf-tokenizer-dir> --model-key <key>
python tools/tok-conformance/compare.py \
    --corpus <corpus.jsonl> --laiath-ids <dump_prompt_ids.jsonl> \
    --hf <hf-tokenizer-dir>
```

**Platform note.** `run_conformance.sh` is Windows-only: it defaults `LAIATH_WS` to a
`C:/` path, starts and kills `laiath-api.exe` (`taskkill`) and converts paths with `cygpath`.
Tier A, the renderer tier and `compare.py` are Python and run as written on Linux. Linux route
for Tier B (not checked on a box): start the Linux `laiath-api` yourself with
`LAIATH_DUMP_PROMPT_IDS` set to an absolute path, send the corpus requests to it as the script
header describes, stop the server, and run `compare.py` on the dump. Report a Linux box that
cannot do this as `ENV-MISSING tier-b`, never as a Tier B pass.

Verifies LAIATH's ACTUAL served prompt token ids — post-chat-template,
post-tool-JSON-rendering, post-encode, produced end-to-end by the running
engine via the `LAIATH_DUMP_PROMPT_IDS` hook
(`laiath/crates/laiath-engine/src/state.rs`) — match the HF reference
element-wise over a diverse corpus (system/user/multi-turn, tool_calls with
every arg type, thinking on/off). Zero unquarantined divergence; any accepted
divergence must be recorded in an `expected_divergences.json` with a written
reason, not silently ignored.

## Non-vacuous invariant tests (tokenizer / grammar)

An invariant test written without a failing-first run can pass vacuously: in
one observed run (telemetry gap G111) a `pad_equals_bos_never_allowed` test built
on a synthetic `0xFF`-prefixed vocab the real tokenizer never produces was
green in its first stage and hid a real bug (the grammar layer did not mask the
pad token, so pad == bos was allowed inside a JSON string). That is one model's
observation, not a rule about other models. Rules for any new
tokenizer/grammar invariant test:

1. **Show it fail first.** The test brief names a failing mutation or a
   positive control (an input the invariant must reject, built from the real
   tokenizer's output) as its own `## ULT` row, so the Build+ULT stage runs it
   (implement runs no test), and the test is seen to fail on that control
   before it is accepted as green; `check` reads that stage's log for the failing run.
2. **Use the real vocabulary.** Build the test vocab from the target
   tokenizer, not a hand-made one.
3. **Run it in the first stage.** The stage that first builds the test runs
   `cargo test -p <crate>` for it; a test no stage has executed is not
   evidence.

## What this gate catches (tied to the refactor's known gap classes)

- `trim_blocks`/`lstrip_blocks` whitespace drift between minijinja and Jinja2.
- `tojson` `ensure_ascii`/spacing differences (Python-default vs. a
  differently-configured serializer).
- An uncovered pycompat string method used by the template — must surface as
  a loud `Err` at render time, not a silent no-op or wrong output.
- An unregistered minijinja global the template calls (e.g. `strftime_now`)
  — must be registered with the correct deterministic/HF-matching semantics
  before serving, not discovered in production.
- Special-token BPE splits that differ between the model's tokenizer config
  and the HF reference.
- A thinking-default mismatch — the arch's template default must match what
  the model author intends (thinking on vs. off by default).

## Status of automation

Tier A and Tier B are currently **MANUAL** — neither is yet wired into a CI
stage. This skill is the process gate that stands in for that missing
automation; wiring Tier-B into the per-model CI API stage is a recommended
follow-up, not yet done. The renderer A0 Rust test (`render_matches_hf_golden_*`
in `jinja_render.rs`) IS already in `cargo test` (Pre-Checkin, CI) — so once a
model's golden test is added, it is enforced automatically on every future
change; only the initial bring-up gate above is manual.

## Related

- `tools/tok-conformance/README.md` — the harness's own bring-up-gate
  description (Tier A / Tier B).
- `laiath/crates/laiath-model/src/jinja_render.rs` — the minijinja renderer
  and its `render_matches_hf_golden_*` Rust tests.
- `laiath/crates/laiath-engine-base/src/model/arches.rs`,
  `laiath/crates/laiath-model/src/arches.rs` — where a new `ModelArch`
  variant is registered.
- `laiath/crates/laiath-engine/src/state.rs` — the `LAIATH_DUMP_PROMPT_IDS`
  hook Tier B depends on.
- `<task>/gguf-analysis.md` (plan agent Step 0) — records the GGUF tokenizer
  and chat-template facts; this gate's tiers verify them.
