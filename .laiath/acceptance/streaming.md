# streaming design record

## Requirement
ST1: the OpenAI chat-completions SSE stream, assembled from its frames, equals the non-stream response for every outcome shape and every chunk split point (content, reasoning, tool call, finish_reason, usage).
ST2: the stream carries exactly one finish_reason, ends with exactly one `[DONE]`, and a usage chunk (empty choices) precedes it when `include_usage` is set.
Wire contract under test: `laiath/crates/laiath-api` `/v1/chat/completions` stream path.

## Key technique
Metamorphic differential over the HTTP router with a scripted mock engine (no GPU).
Axes: outcome shape (text, reasoning+text, tool call opened inside reasoning) x split point (every char boundary of a fixed multibyte text, so UTF-8 splits are covered), enumerated in `st1_cases`.
Reference: the non-stream response of the same scripted run; assembled stream must equal it field by field.

## Trade-off
rejected: a fixed golden SSE transcript; it pins chunking, which is allowed to vary, and cannot tell a lost frame from a re-split one.
rejected: live-model streaming only (Tier B); model output varies, so a frame bug and a text change are not separable.
Constants: none; the split texts are fixed fixtures in the test file.

## Catches
ST1 @ frame loss: `openai_stream_assembled_equals_nonstream_all_splits`
ST1 @ frame duplication: `openai_stream_assembled_equals_nonstream_all_splits`
ST1 @ frame order: `openai_stream_assembled_equals_nonstream_all_splits`
ST1 @ stream end: `openai_stream_terminates_done`

## Negative control
`mutate_frame_drop` removes one content frame, `mutate_frame_dup` repeats one, `mutate_frame_reorder` swaps two; the assembly of each corrupted list must differ from the non-stream result (printed as MUTANT-CAUGHT).

## Cases
ULT: `cargo test -p laiath-api --test mock_engine_test openai_stream` in `laiath/crates/laiath-api/tests/mock_engine_test.rs`
E2E: smoke streaming drivers; BFCL is an optional tier2 guard only.
