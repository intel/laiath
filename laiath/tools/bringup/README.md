# Bring-up reference data

Two HF/PyTorch reference captures live here, produced by two sibling scripts.
`.npy` outputs are gitignored (not committed) and must be regenerated locally.

- **`reference_data_qwen38_realdequant_fixed/`** — the canonical/authoritative
  reference. Produced by `capture_hf_reference_realdequant.py`, which reads
  real GGUF-quantized weight blocks (`gguf.GGUFReader`) and dequantizes them
  via `gguf.quants.dequantize` (the same values LAIATH's Q4_K_M engine
  actually runs) before running the HF forward pass. This is what
  `score_stages.py` gates against by default (`--reference-mode realdequant`).
  See ADR-007's "Phase 4 close-out" section (local decision record, not
  distributed with this PR) for why an unquantized-weight reference is not a
  valid gate for a quantized engine.

- **`reference_data_qwen38/`** — the original bf16-safetensors reference.
  Produced by `capture_hf_reference.py` from the unquantized HF weights. Kept
  only for the informational `--reference-mode bf16` quantization-budget
  comparison (i.e. how much error Q4_K_M quantization itself introduces vs.
  the original weights) — not a pass/fail correctness gate.

Paths used by these scripts this session (set the env vars below):

- HF safetensors dir: `$QWEN38_27B_HF_DIR`
- GGUF file: `$QWEN38_27B_GGUF` (`Qwen3.8-27B-Q4_K_M.gguf`)
