---
type: reference
---
# chat_template design record

## Requirement
R1: `render_engine(msgs, vars) == render_ref(msgs, vars)` byte-equal for every template-variable cell and message shape (`laiath/crates/laiath-model/src/jinja_render.rs:537`).
R2: the GGUF template text equals the HF template text modulo declared line-ending normalisation.
Engine decision under test: minijinja is the sole renderer; the reference is a real Python Jinja2 render, not the engine itself.

## Key technique
Axis A1: template variables from the template AST x omitted/falsy/truthy x message shapes (system, user, assistant, tool, empty, non-ASCII, tool_calls), plus pairwise cells for variables sharing an `if`.
Axis A6: the template text of the GGUF against the HF dir (guard tool, no GPU).
Reference: render goldens from `tools/tok-conformance/gen_render_goldens.py`; every registry row is compared, so a new model is a registry row, not a new Rust function.

## Trade-off
rejected: a golden taken from the GGUF itself; it cannot catch GGUF-vs-HF drift (R2).
rejected: a hand-copied `render_matches_hf_golden_<model>` function per model; the generic registry loop replaces it, the two existing ones stay as pins.
Constants: none.

## Catches
R1 @ A1 grid: `render_grid_matches_reference`
R1 @ A1 registry rows: `registry_models_render_match`
R2 @ A6 template text: `test_mutate_each_axis_exit1`

## Negative control
`mutate_a1_<variable>` perturbs the engine-side render of one enumerated variable (drop a message, flip an output byte, rebind a variable); the byte compare must report a diff, one per variable and model row.

## Cases
ULT: `cd laiath && cargo test -p laiath-model --lib jinja_render -- --nocapture` in `laiath/crates/laiath-model/src/jinja_render.rs`
ULT: `cd laiath && cargo test -p laiath-model --test gguf_guard` in `laiath/crates/laiath-model/tests/gguf_guard.rs`
Guard tool: `python -m pytest tools/tok-conformance/tests/test_gguf_guard.py` in `tools/tok-conformance/tests/test_gguf_guard.py`
Catalog entry: `conf-renderer` (level 1). No e2e case of its own.
