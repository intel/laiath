# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
MiniCPM4-8B offline inference on Intel XPU via vLLM.

Supports two attention backends:
  --sparse  : INFLLMV2_ESIMD_ATTN (sparse attention for long context)
  --dense   : ESIMD_ATTN          (dense attention only)

Test 1 (always): Short prompts — dense path (seq_len < 8192)
Test 2 (long context): Uses sparse or dense backend per --sparse/--dense flag.

Usage:
    conda activate vllm_xpu
    source ~/intel/oneapi/setvars.sh --force
    cd ~/vllm_env/vllm

    # Sparse (InfLLMv2):
    python test_minicpm4_8b_infllmv2_xpu.py --sparse

    # Dense only:
    python test_minicpm4_8b_infllmv2_xpu.py --dense

    # Default (no flag) = sparse
    python test_minicpm4_8b_infllmv2_xpu.py
"""

import argparse
from vllm import LLM, SamplingParams


MODEL_PATH = "~/vllm_env/models/MiniCPM4-8B"

# Short prompts: always dense (seq_len < 8192)
SHORT_PROMPTS = [
    "Shanghai is",
    "The capital of France is",
    "Explain quantum computing in one sentence:",
]

# Long prompt: ~15K tokens, triggers sparse when seq_len > 8192
LONG_CONTEXT = (
    "The following is a detailed report on global climate change. "
    "Rising temperatures affect ecosystems worldwide. "
    "Ocean levels continue to rise as polar ice melts. "
    "Scientists have observed significant changes in weather patterns. "
    "Renewable energy adoption is accelerating globally. "
    "Carbon emissions from fossil fuels remain a major concern. "
    "International cooperation is essential for addressing climate change. "
    "Many countries have committed to net-zero emissions targets. "
) * 200

LONG_PROMPTS = [
    LONG_CONTEXT + "\nQuestion: What is the main topic discussed above?\nAnswer:",
]


def run_short_prompts(llm, sampling_params):
    print(f"\n{'='*60}")
    print("Test 1: Short prompts (dense attention path)")
    print(f"{'='*60}")

    outputs = llm.generate(SHORT_PROMPTS, sampling_params)
    for output in outputs:
        print(f"Prompt:    {output.prompt[:80]}...")
        print(f"Generated: {output.outputs[0].text}")
        print("---")


def run_long_prompts(llm, sampling_params, mode):
    print(f"\n{'='*60}")
    print(f"Test 2: Long prompt ({mode} attention path)")
    print(f"{'='*60}")

    outputs = llm.generate(LONG_PROMPTS, sampling_params)
    for output in outputs:
        prompt_tokens = len(output.prompt_token_ids)
        gen_tokens = len(output.outputs[0].token_ids)
        print(f"Prompt tokens:    {prompt_tokens}")
        print(f"Generated tokens: {gen_tokens}")
        print(f"Prompt:    {output.prompt[:80]}...")
        print(f"Generated: {output.outputs[0].text}")
        print("---")


def main():
    parser = argparse.ArgumentParser(
        description="MiniCPM4-8B E2E test with sparse/dense attention")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sparse", action="store_true", default=True,
                       help="Use InfLLMv2 sparse attention (default)")
    group.add_argument("--dense", action="store_true",
                       help="Use dense ESIMD attention only")
    parser.add_argument("--max-tokens", type=int, default=200,
                        help="Max output tokens for long context (default: 200)")
    args = parser.parse_args()

    if args.dense:
        backend = "ESIMD_ATTN"
        mode = "dense"
    else:
        backend = "INFLLMV2_ESIMD_ATTN"
        mode = "sparse"

    print(f"MiniCPM4-8B with {backend} backend")
    print(f"Mode: {mode}, max_tokens(long): {args.max_tokens}")

    llm = LLM(
        model=MODEL_PATH,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=True,
        disable_log_stats=True,
        gpu_memory_utilization=0.90,
        max_model_len=32768,
        max_num_seqs=4,
        block_size=128,
        attention_backend=backend,
    )

    short_params = SamplingParams(temperature=0, max_tokens=50)
    long_params = SamplingParams(temperature=0, max_tokens=args.max_tokens)

    # Test 1: Short sequences (always dense, seq_len < 8192)
    run_short_prompts(llm, short_params)

    # Test 2: Long context (sparse or dense per flag)
    run_long_prompts(llm, long_params, mode)

    del llm
    print("\nAll tests completed.")


if __name__ == "__main__":
    main()
