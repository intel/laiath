---
type: reference
---
# tokenizer design record

## Requirement
T1: engine ids equal HF ids and `decode(encode(s)) == s` for non-special text (`laiath/crates/laiath-model/src/tokenizer.rs:430`).
T2: the special-token table (ids, types, bos/eos/pad/eot, add flags) of the GGUF equals HF.
T3: the pre-tokenizer family is in the engine's implemented set; an unknown family fails closed.

## Key technique
Probe strings are generated from the GGUF token table (axis A2: every control token alone, paired, embedded in text) and from the pre-tokenizer family class (axis A3: digit runs, contractions, CJK, whitespace runs, emoji, byte fallback).
Reference: HF ids made by one script (`tools/tok-conformance/gen_goldens.py`), committed as golden data per registry row.
Form: differential over a generated space, plus a table equality for T2.

## Trade-off
rejected: ids equality on a fixed corpus per model; it covers only the author's imagination. Generated probes are cheap and deterministic but model-independent, so Tier B stays the live confirmation.
rejected: generated-text equality; it depends on the model.
rejected: a spot check of eos only for T2; the whole table is compared.
Constants: none.

## Catches
T1 @ A2 special tokens: `registry_tokenizer_property`
T1 @ A3 pre-tokenizer: `registry_tokenizer_property`
T2 @ A2 special table: `registry_special_table_matches`
T3 @ A3 unknown family: `test_unknown_pre_family_fails_closed`

## Negative control
`mutate_a2_table` perturbs one table entry fed to the production compare fn; the compare must report a diff.
`mutate_a3_family` perturbs the family selection fed to the same fn; the compare must report a diff. Both run without a GGUF.

## Cases
ULT: `cd laiath && cargo test -p laiath-model --test gguf_guard -- --nocapture` in `laiath/crates/laiath-model/tests/gguf_guard.rs`
Guard tool: `python -m pytest tools/tok-conformance/tests/test_gguf_guard.py` in `tools/tok-conformance/tests/test_gguf_guard.py`
Rows bound to a real GGUF run only when `LAIATH_GUARD_<KEY>_GGUF` is set; otherwise `GUARD-SKIPPED` is printed.
Q: Tier B `conf-tier-b` (live confirmation).
