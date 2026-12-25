# Fixture provenance

Pointed at by `laiath-model/src/arches.rs:148,168` (the `blessed_template_hashes`
doc comment). Records where each blessed chat-template fingerprint and each
Tier-A tokenizer conformance golden came from, so a future reader can
regenerate/re-verify without re-deriving the HF/GGUF source paths.

## MiniCPM-V-4.7-35B-A3B (S-586, task
`10-08-minicpm-v4_7-35b-a3b-text-enable`)

- **HF source dir** (chat template + tokenizer):
  `<local HF snapshot dir of MiniCPM-V-4.7-35B-A3B>`
  (`chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`).
  `tokenizer.json` sha256: `e4608c5d7b3f4f30ba83be16a82cdac856b2e7191d40f0a08cbacc76c2a926ee`.
- **GGUF source**: `$LAIATH_MODEL_DIR/MiniCPM-V-4.7/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf`
  (quant Q4_K_M; former name: `MiniCPM-V-4.7-35B-A3B-GGUF/MiniCPM-V-4.7-35B-A3B-Q4_K_M.gguf`).
- **Known diff**: MiniCPM reuses arch `qwen35moe` for dispatch (S-586); its
  chat template is its own distinct Jinja source (not a Qwen3.5/3.6 variant),
  so it gets its own blessed-hash entry in `QWEN35MOE_BLESSED`
  (`arches.rs:216-225`) rather than reusing a Qwen entry.

### Blessed chat-template fingerprint (WP1a)

- `arches.rs:216-225` — GGUF-embedded `tokenizer.chat_template`, 7250 bytes,
  sha256 `c4531cac...` (full value in the `arches.rs` comment). Computed via
  `cargo run --bin print_gguf_embedded_template_hash -- <MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf>`.
- HF-side copy used for the jinja render-conformance test (not a blessed-hash
  entry, since the render test checks rendered text, not a fingerprint):
  `laiath-model/src/testdata/minicpm_v47_chat_template.jinja` (identical
  copy of the HF dir's `chat_template.jinja`); render goldens in
  `tools/tok-conformance/render_goldens_minicpm_v47.json` (generated via
  `gen_render_goldens.py` against `corpus.jsonl`/`corpus_plain.jsonl`).

### Tier-A encode conformance goldens (WP1b)

- `laiath-model/tests/fixtures/encode_fixtures_minicpm_v47.json` (new,
  model-keyed — NOT a write to the shared `encode_fixtures.json`, which stays
  pinned to the Qwen3.5 regression fixture) — generated via:

  ```
  python tools/tok-conformance/gen_goldens.py \
    --hf "<local HF snapshot dir of MiniCPM-V-4.7-35B-A3B>" \
    --model-key minicpm-v47 --out <tmp-dir>
  ```

  then `<tmp-dir>/encode_fixtures.json` copied to the model-keyed name above
  (`gen_goldens.py` does not namespace its output by model key).
  transformers version: 5.5.0. `gen_goldens.py` emitted 430 raw fixtures (30
  universal edge cases + 200 special-token solo/embedded probes + 200
  deterministic vocab-sample round-trips); 100 CONTROL/USER_DEFINED specials
  detected on the HF side, 0 HF-side quarantined divergences.

  **4 of the 430 raw fixtures were manually quarantined** (removed from the
  committed `encode_fixtures_minicpm_v47.json`, which therefore ships 426
  entries; their ids+reason recorded in
  `laiath-model/tests/fixtures/expected_divergences_minicpm_v47.json`): all 4
  are deterministic vocab-sample round-trip probes (`decode(tid)` re-encoded)
  over Thai/Bengali multi-byte script text, where LAIATH's `encode()`
  produces a single merged token (matching the original `tid`) while the
  real HF tokenizer's `encode()` on the same decoded string splits it into
  2-4 pieces.

  Root-caused, not a LAIATH bug: a from-scratch Python BPE walker applied
  directly to the raw `tokenizer.ggml.merges` rank table extracted from the
  GGUF (bypassing all LAIATH Rust code) reproduces LAIATH's exact single-token
  answer for all 4 cases (verified via `gguf.gguf_reader.GGUFReader`,
  `tokenizer.ggml.merges` field, greedy lowest-rank-first merge over
  byte-level-BPE units). I.e. the GGUF `tokenizer.ggml.merges` list itself
  (as packaged by the Q4_K_M quantizer) does not encode the split that HF's
  `tokenizers`-backed from-vocab BPE trainer state reaches for these
  specific orphan vocab entries (reachable via `decode()` but not via greedy
  from-scratch `encode()`) -- a known GGUF-merges-list-vs-HF-tokenizers class
  of divergence, not a `bpe_merge` correctness bug (`bpe_merge_matches_reference`
  in `tokenizer.rs` independently proves LAIATH's fast and reference merge
  implementations agree with each other). No duplicate-pair collisions were
  found in the GGUF merges list (checked programmatically: 247587 entries, 0
  duplicates), ruling out a HashMap insert-order rank bug in
  `Tokenizer::from_gguf`.
- Cross-check against plan.md F16 (independent of this golden file):
  HF tokenizer reports `vocab_size=248044`, `len(tokenizer)=248144`,
  `bos=248045`, `eos=248046`, `pad=248044`, `unk=248077` — matches the
  GGUF-derived values plan.md F16 and V18 assert. (The HF special-token count
  of 100 is unrelated to, and does not need to match, the 33-special-token
  count asserted for the different Qwen3.6 checkpoint in
  `special_token_set_matches_gguf_token_type`.)

## Decision model v1.1 4B AutoThink (S-586, arch `qwen35`, text AR path)

- **HF source dir** (chat template + tokenizer): the BF16 oracle
  (HF BF16 oracle: upstream decision model repo, embargoed model doc under embargo/docs/models/)
  (`chat_template.jinja`, `tokenizer.json`, `config.json`; downloaded 2026-10-20).
- **GGUF source**: the Q8_0 GGUF (sha256
  `31e0d4e3ceb02cc5ea2db4168a97fe8cd94e70759595154d0a1ebe910ee78213`) and
  the Q4_K_M GGUF (sha256 `c224de4b8cd7296a3e21555c2ceceba933f190ad5d5a80eef6e59ca6f0f9e538`),
  from the upstream GGUF repo. Both embed the same tokenizer and chat template.
- **Chat-template fingerprint**: the GGUF-embedded `tokenizer.chat_template` is 7756 bytes (LF), byte-identical
  to the BF16 repo's `chat_template.jinja` and to the Qwen3.5 upstream `.jinja`. Its fingerprint
  `d2213e034059f156144575714730061017c99d5ae7deec462efbb8910ecd9b06` (read from the runtime log line
  `chat_template_hash=`) was appended to `QWEN35_BLESSED` in `laiath-model/src/arches.rs`.
- **Render goldens**: `tools/tok-conformance/render_goldens_decision_model_4b.json`, generated with
  `gen_render_goldens.py --template laiath-model/src/testdata/decision_model_4b_chat_template.jinja
  --corpus tools/tok-conformance/corpus.jsonl` (jinja2 3.1.6); 20/20 cases match minijinja
  (`render_matches_hf_golden_decision_4b`).
- **Tier-A encode fixtures**: `laiath-model/tests/fixtures/encode_fixtures_decision_model_4b.json` (model-keyed;
  the shared `encode_fixtures.json` stays pinned to the Qwen3.5 fixture) and the full `gen_goldens.py` output under
  `decision_model_4b/` here, generated via:

  ```
  python tools/tok-conformance/gen_goldens.py --hf <BF16 repo dir> \
    --model-key decision_model_4b --out <dir>
  ```

  transformers 5.20.2: 296 fixtures (30 universal edge cases + 66 special-token probes + 200 vocab-sample
  round-trips), 33 special tokens, 0 HF-side quarantined divergences. Before the pretokenizer fix (`\p{M}` in
  the word class, `laiath-model/src/tokenizer.rs`) 3 Thai round-trips failed; after it all 296 match, so no
  `expected_divergences` file is needed for this model.
- **Tier B**: `corpus/make_corpus.py --tools`, 20 requests, 20/20 prompt-id bit-identical vs HF
  `apply_chat_template(tokenize=True)` (Linux version of `run_conformance.sh`; the shipped script is Windows-only).

## Decision model v1.1 0.8B Instant (S-586, arch `qwen35`, text AR path)

- **HF source dir** (chat template + tokenizer): the BF16 oracle
  (HF BF16 oracle: upstream decision model repo, embargoed model doc under embargo/docs/models/)
  (`tokenizer_config.json` `chat_template`, `tokenizer.json`, `config.json`; downloaded 2026-10-20; the repo has no
  separate `chat_template.jinja`).
- **GGUF source**: the Q8_0 GGUF (sha256
  `40060f7f7abbe7a3a537921d892da4503f93b1d548e73eb83e5b67ce5ed91444`) and
  the Q4_K_M GGUF (sha256 `9a5d52f0d69e86994188aa5a58597e3d09ed602fef5c8a2d34a870b617541e94`),
  from the upstream GGUF repo. Both embed the same tokenizer and chat template.
- **Chat-template fingerprint**: the GGUF-embedded `tokenizer.chat_template` is 7755 bytes (LF), byte-identical to the
  BF16 repo's `tokenizer_config.json` template. It differs from the 4B's template only in the thinking default
  (non-thinking unless `enable_thinking is true`). Fingerprint
  `4e9f4f38c8c86b4babfdd24dd5bcb0417e6039f307e57ca1d4353816e59efaf2` (runtime log line `chat_template_hash=`),
  appended to `QWEN35_BLESSED` in `laiath-model/src/arches.rs`.
- **Render goldens**: `tools/tok-conformance/render_goldens_decision_model_08b.json`, generated with
  `gen_render_goldens.py --template laiath-model/src/testdata/decision_model_08b_chat_template.jinja
  --corpus tools/tok-conformance/corpus.jsonl` (jinja2 3.1.6); 20/20 cases match minijinja
  (`render_matches_hf_golden_decision_08b`).
- **Tier-A encode fixtures**: `laiath-model/tests/fixtures/encode_fixtures_decision_model_08b.json` and the full
  `gen_goldens.py` output under `decision_model_08b/` here, generated via:

  ```
  python tools/tok-conformance/gen_goldens.py --hf <BF16 repo dir> \
    --model-key decision_model_08b --out <dir>
  ```

  transformers 5.20.2: 296 fixtures, 33 special tokens, 0 quarantined divergences; all 296 match
  (`encode_conformance_decision_08b`, GGUF-gated by `LAIATH_TEST_GGUF_DECISION_08B`).
- **Tier B**: `corpus/make_corpus.py --tools`, 20 requests, 20/20 prompt-id bit-identical vs HF
  `apply_chat_template(tokenize=True)` (Linux version of `run_conformance.sh`).

