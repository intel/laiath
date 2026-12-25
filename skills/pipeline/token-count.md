# token-count — GGUF Tokenizer Token Counter

Standalone CLI tool that loads the tokenizer from a GGUF model file and counts
the exact number of tokens for given text. Uses the same BPE tokenizer
(vocab + merges) embedded in the GGUF that the inference server uses at runtime,
so the count is bit-exact with what the model sees.

## Prerequisites

- **Rust 1.85+** (edition 2024)
- A GGUF model file (e.g. `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`)
- No GPU, no oneAPI, no Python required

## Build

```bash
cd laiath
cargo build --bin token-count --release
```

Binary lands at `laiath/target/release/token-count.exe` (Windows) or
`laiath/target/release/token-count` (Linux).

## Usage

### Count tokens in a text string

```bash
token-count <gguf_path> --text "Hello world, how are you?"
```

Output: `7`

### Count tokens in a plain text file

```bash
token-count <gguf_path> --file document.txt
```

Output: `14523 tokens (89234 chars, 6.15 chars/tok)`

### Count tokens for a JSON field (e.g. prompt fixtures)

```bash
token-count <gguf_path> --file workloads/prompts/wl-08-parallel-sessions-32k.json --json-key shared_system_prompt
```

Output: `29611 tokens (81601 chars, 2.76 chars/tok)`

### Multiple operations in one call

```bash
token-count model.gguf \
  --file prompts/32k.json --json-key shared_system_prompt \
  --file prompts/64k.json --json-key long_document_64k \
  --text "Short test string"
```

## Examples with LAIATH workload fixtures

```bash
# WL-06/WL-12 32K system prompt (code, ~2.76 chars/tok)
token-count model.gguf --file workloads/prompts/wl-08-parallel-sessions-32k.json --json-key shared_system_prompt
# → 29611 tokens
```

## Notes

- The tokenizer is loaded directly from the GGUF file's metadata
  (`tokenizer.ggml.tokens` + `tokenizer.ggml.merges`). No separate
  tokenizer config files needed.
- This counts **raw text tokens only** (no chat template overhead). The
  Qwen ChatML template adds a fixed **17 tokens** of markup per request
  (`<|im_start|>system\n`, `<|im_end|>\n`, `<|im_start|>user\n`,
  `<|im_end|>\n`, `<|im_start|>assistant\n`). So to get the exact
  `prompt_tokens` the server will report:
  ```
  server prompt_tokens = tool(system_prompt) + tool(user_message) + 17
  ```
  Verified against live server:
  - tool: 29,611 + 45 = 29,656 → server: 29,673 (delta = 17 exact)
  - tool: 27,365 + 33 = 27,398 → server: 27,415 (delta = 17 exact)
- Token density varies by content type:
  - Code (Python/Rust): ~2.7 chars/token
  - English prose: ~5-6 chars/token
  - Mixed technical docs: ~3.5 chars/token
- The tool prints to stderr for diagnostic info (tokenizer load message)
  and to stdout for the token count. Pipe-friendly:
  `token-count model.gguf --text "hello" 2>/dev/null` → just the number.

## Source

The tool lived in the `laiath-bench` crate (`src/bin/token_count.rs`), which was removed from this repository, so it is no longer built here.
