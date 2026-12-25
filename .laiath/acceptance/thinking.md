---
type: reference
---
# thinking design record

## Requirement
TH1 / R1: the thinking default is a function of the rendered generation prompt, never of the arch string; an omitted `enable_thinking` key defers to the template default (`laiath/crates/laiath-api/src/protocol/thinking_policy.rs:27-55`). The reasoning split is a partition: reasoning + markers + content == raw output.
Unset or unrecognised env value resolves to None (defer to the template), see `thinking_policy.rs:35`.

## Key technique
Axis A1: the template-variable grid, enumerated from the template AST, includes the omitted cell for `enable_thinking`, so the "omit, template decides" decision is exercised without a GPU.
Reference: the Python Jinja2 render of the same cell (golden data made by `tools/tok-conformance/gen_render_goldens.py`), so no per-arch default table exists in the test.
Form: differential (byte equality over the grid) plus the policy unit tests.

## Trade-off
rejected: injecting `enable_thinking` from a per-arch table; it drifts from the template, qwen35 and gemma4 differ (`laiath/crates/laiath-model/src/arches.rs:120-137`), and one arch string serves several templates.
rejected: a corpus whose generator always writes the key; it hid the omitted cell.
Constants: none; expected defaults are derived from the reference render.

## Catches
TH1 @ A1 omitted cell: `render_grid_matches_reference`
R1 @ A1 grid: `render_grid_matches_reference`
TH1 @ A6 template text: omitted key defers to the template default, checked in the omitted cells of `render_grid_matches_reference`

## Negative control
`mutate_a1_<variable>` rebinds one enumerated variable (here `enable_thinking`) to another value on the engine side; the byte compare must report a diff (printed as MUTANT-CAUGHT).
The family `mutate_a1` also holds the generic message-drop and output-byte mutants, one per registry row.
Control test: `render_omit_key_defers_to_template_default` pins the omitted-key cell on its own, so the omit decision stays covered if the grid is edited.

## Cases
ULT: `cd laiath && cargo test -p laiath-model --lib jinja_render -- --nocapture` in `laiath/crates/laiath-model/src/jinja_render.rs`
Policy: `laiath/crates/laiath-api/src/protocol/thinking_policy.rs` tests `resolve_default_thinking_*`.
E2E: csv feature=thinking row (chat-template minijinja test).
Design guard: `.laiath/scripts/tests/_test_feature_design_records.py`
