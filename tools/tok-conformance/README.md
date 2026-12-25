# tok-conformance

Bring-up gate for verifying a new model's tokenizer/chat-template path
matches the HuggingFace reference before serving it.

Two tiers, both must be green:

- **Tier A** — raw tokenizer encode conformance (`gen_goldens.py`). Generates
  model-agnostic encode fixtures, special-token probes, and a vocab sample
  from the HF tokenizer, for a Rust-side conformance test suite to consume.
  No engine/server involved.

- **Tier B** — full-path conformance (`corpus/make_corpus.py` +
  `run_conformance.sh` + `compare.py`). Verifies LAIATH's ACTUAL prompt token
  ids — post-chat-template, post-tool-JSON-rendering, post-encode, as
  produced end-to-end by the running engine — match the HF reference
  element-wise, for a diverse synthetic request corpus (system/user/
  multi-turn messages, tool_calls with every arg type, thinking on/off).

## Running Tier B

```bash
# 1. Generate the synthetic request corpus (once per corpus revision).
python corpus/make_corpus.py --out corpus.jsonl --tools

# 2. Start the engine (LAIATH_DUMP_PROMPT_IDS set internally), POST every
#    corpus request sequentially, stop the engine.
./run_conformance.sh --gguf <path-to.gguf> --hf <hf-tokenizer-dir> \
    --model-key <key> [--port 18090]

# 3. Compare LAIATH's dumped prompt ids against the HF golden, element-wise.
python compare.py --corpus corpus.jsonl \
    --laiath-ids dump_prompt_ids.jsonl --hf <hf-tokenizer-dir>
```

`compare.py` exits non-zero on any unquarantined divergence. Known,
accepted divergences (e.g. a documented GGUF/HF quirk) can be recorded in an
`expected_divergences.json` and passed via `--expected-divergences`; format:

```json
{"divergences": [{"request_index": 3, "reason": "why this is expected"}]}
```

## The `LAIATH_DUMP_PROMPT_IDS` engine hook

Tier B depends on a permanent, opt-in engine feature
(`laiath/crates/laiath-engine/src/state.rs`): when the env var
`LAIATH_DUMP_PROMPT_IDS` is set to a file path, the engine appends one JSON
line per request — `{"i": <counter>, "n": <prompt_len>, "ids": [...]}` — to
that file. `i` is a process-wide monotonic counter (robust to
errored/retried requests); `run_conformance.sh` sets `--max-concurrent 1` so
dump-line order matches corpus-line order. Zero cost when the env var is
unset.

## Bring-up gate

For a new model, before serving it:

1. Tier A: `gen_goldens.py` fixtures green against the Rust-side conformance
   test suite.
2. Tier B: `run_conformance.sh` + `compare.py` green (all element-wise
   matches, or explicitly quarantined divergences only).

Both must pass before the model is considered conformant.
