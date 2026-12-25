# gemma4 thinking-on golden raw prompts (single source for V19 and the template tests)

Format: one `key: value` line per prompt; the value is the exact prompt with each newline written as the two characters `\n` (no other escape; the template has no backslash). Decode: replace `\n` by a newline. Readers: `scenarios/g4_tools.py` arm `rawthink` (V19), `tokenizer::tests::gemma4_think_fixture_matches_template` (WP-Vd), `tokenizer::tests::gemma4_think_prompt_tail_matches_open_in_prompt` shape 2 (WP10b U3).

Messages for `after_tool`: [user "What is the weather in Paris?", assistant tool_calls [id c1, get_weather {"city":"Paris"}], tool (tool_call_id c1) "20 C"], enable_thinking true, add_generation_prompt true, no tools declared. Messages for `plain`: [user "What is 17 + 26? Answer with the number only after thinking."].

The bytes below are the planned rendering of the real template (`laiath/crates/laiath-model/src/testdata/gemma4_26b_chat_template.jinja:184-190, :222-262, :380-388`). WP-Vd's test is authoritative: when the real render differs, the fixture line is corrected to the render (the messages above stay), never the test.

plain: <bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nWhat is 17 + 26? Answer with the number only after thinking.<turn|>\n<|turn>model\n
after_tool: <bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nWhat is the weather in Paris?<turn|>\n<|turn>model\n<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|><|tool_response>response:get_weather{value:<|"|>20 C<|"|>}<tool_response|><|channel>thought\n
