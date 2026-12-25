---
type: reference
---
# tool_call design record

## Requirement
P1: `parse(render_ref(tool_calls)) == tool_calls`, argument types preserved, for every engine tool-format parser and every schema type.
P2: streaming parse equals whole parse at every split. P3: the tool-call grammar language is a subset of what the parser accepts and constrains every schema type. P4: `supports_tools_for(arch)` equals "a parser exists and P1 passes", else `GUARD-NA reason=`. P5: constrained decoding never emits outside the grammar, terminal states included.
Engine decision under test: `laiath/crates/laiath-api/src/tool_parser/qwen_xml.rs:555` (type coercion), `laiath/crates/laiath-model/src/arches.rs:34`.

## Key technique
Axis A7 (bool,int,number,string,enum,null,array,object,nested,optional) x each parser enumerated from the parser registry, A9 splits. Values are generated per type and rendered by the Python Jinja2 reference (committed golden data), never by the engine. Recorded real model output is an extra golden input.

## Trade-off
rejected: hand-written fixtures per model; they cover only the author's imagination and drift per arch.
rejected: BFCL as the gate; it mixes model ability with engine faults and its runner is absent here, so it is an optional tier2 guard.
A model without tools is `GUARD-NA <key> tool_call reason=...`, never a silent skip.

## Catches
P1 @ A7 type coercion: `tool_roundtrip_schema_algebra`
P2 @ A9 split point: `tool_parse_split_invariant`
P3 @ A7 grammar vs parser: `grammar_subset_of_parser`
P4 @ registry arch: `supports_tools_matches_registry`
P5 @ A7 terminal state: `grammar_subset_of_parser` (mask error at terminal state also covered by laiath-grammar `session.rs:231-264`)

## Negative control
`mutate_a7_<type>` perturbs one schema type input to the parse fn (one per A7 type); the round trip must fail and print `MUTANT-CAUGHT`.

## Cases
ULT: `cd laiath && cargo test -p laiath-api --test tool_registry_test -- --nocapture` in `laiath/crates/laiath-api/tests/tool_registry_test.rs`
E2E: WL-04 `grammar-tool-calls` and the tool-call contract cases; catalog `l1-tool-call`; `bfcl` is optional tier2 only.
