# Tool-call history render: Python `str()` scalars (declared behaviour change)

Status: shipped with the decision model v1.1; default-on, no flag.

## What changes

When a chat request replays an earlier assistant turn that carried tool calls, the engine
flattens each call's arguments to text before the chat template re-renders the turn
(`laiath-engine/src/state.rs`, `render_tool_call_arguments_text`, `laiath-model/src/chat_template.rs`).

Before: every non-string scalar was written with JSON spelling (`true`, `false`, `null`).

After: the spelling follows the template. `jinja_render::template_tool_args_use_string` detects a
template whose argument branch is `args_value | string` (Python `str()`), and for those templates
scalars are written as the template itself would write them:

| argument value | before | after (`| string` templates) | `| tojson` templates (Qwen3.8) |
|---|---|---|---|
| `true` / `false` | `true` / `false` | `True` / `False` | `true` / `false` |
| `null` | `null` | `None` | `null` |
| `5`, `"x"` | `5`, `x` | `5`, `x` | `5`, `x` |
| list / object | `| tojson` text | `| tojson` text (unchanged) | unchanged |

`string_py` also gained the `None` case, so the structured render and the flattened text agree.

## Who is affected

Every model whose chat template uses `| string` for argument scalars (Qwen3.5 / Qwen3.6 family
including `Qwen35Moe`, decision models, MiniCPM-V-4.7), on any multi-turn request whose history has a
tool call with a boolean or null argument. The prompt token ids of such a request differ from
the previous release (`Qwen35Moe:ar`). Requests without a
tool-call history, and Qwen3.8 (`| tojson`), render exactly as before. Radix prefix entries that
were stored under the old spelling no longer match such a history; they are rebuilt, not corrupted.

## Why

The new spelling is what the Hugging Face reference render produces for these templates
(`laiath-model` golden tests `render_matches_hf_golden_*`). The old JSON spelling made the replayed
history differ from what the model saw when it generated the call.

## Checks

- Unit: `tool_args_text_scalars_use_python_str_when_template_does`,
  `tool_args_text_scalars_use_tojson_when_template_does`, `template_tool_args_use_string_detects_per_template`.
- Recommended before release: a BFCL `multi_turn` run at this commit against the previous commit; an
  accuracy drop is the trigger to revisit.
