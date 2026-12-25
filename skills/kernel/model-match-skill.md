# Skill: Model Debug — Capture All Intermediate Outputs

## Description
Generate a Python script that loads any HuggingFace model, runs a forward pass, captures all intermediate layer outputs (hidden states, attention projections, MoE router/experts, layer norms, etc.) via PyTorch forward hooks, and saves them to a `.pt` file for layer-by-layer debugging against a hand-written implementation.

## When to Use
- User wants to debug/verify a model layer by layer
- User wants to capture intermediate tensors from a HuggingFace model
- User wants to compare a reference model against a custom implementation

## Environment Prerequisites
- Set `HF_ENDPOINT=<hf-mirror-url>` for Hugging Face downloads (original site inaccessible)
- Proxy: `<proxy-url>`
- Default device: CPU, default dtype: bfloat16

## Script Template

When generating the debug script, follow this pattern. Adapt model_name, prompt, dtype, device as needed.

```python
import os
import sys
import torch
from collections import OrderedDict
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("HF_ENDPOINT", "<hf-mirror-url>")  # your mirror, if the original site is unreachable

# ============ CONFIG — adjust per model ============
model_name = "{{MODEL_NAME}}"        # e.g. "Qwen/Qwen3.5-35B-A3B"
prompt = "{{PROMPT}}"                 # e.g. "1+1"
dtype = torch.bfloat16               # or torch.float32
device = "cpu"                        # or "cuda"
save_path = "intermediates.pt"
max_new_tokens = 0                    # 0 = forward only, >0 = generate
# ====================================================

print(f"Loading tokenizer for {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

print(f"Loading model ({device}, {dtype})...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=dtype,
    trust_remote_code=True,
)
model = model.to(device)
model.eval()

# ---- Generic hook: attach to ALL leaf modules ----
intermediates = OrderedDict()

def make_hook(name):
    def hook_fn(module, input, output):
        # Save inputs
        if isinstance(input, tuple):
            for i, inp in enumerate(input):
                if isinstance(inp, torch.Tensor):
                    intermediates[f"{name}.input.{i}"] = inp.detach().cpu()
        elif isinstance(input, torch.Tensor):
            intermediates[f"{name}.input.0"] = input.detach().cpu()
        # Save outputs
        if isinstance(output, torch.Tensor):
            intermediates[f"{name}.output"] = output.detach().cpu()
        elif isinstance(output, tuple):
            for i, out in enumerate(output):
                if isinstance(out, torch.Tensor):
                    intermediates[f"{name}.output.{i}"] = out.detach().cpu()
        elif isinstance(output, dict):
            for k, v in output.items():
                if isinstance(v, torch.Tensor):
                    intermediates[f"{name}.output.{k}"] = v.detach().cpu()
    return hook_fn

hooks = []
for name, module in model.named_modules():
    # Skip the root module itself to avoid duplicate captures
    if name == "":
        continue
    hooks.append(module.register_forward_hook(make_hook(name)))

print(f"Registered {len(hooks)} hooks on all sub-modules\n")

# ---- Tokenize ----
if hasattr(tokenizer, "apply_chat_template"):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
else:
    text = prompt
inputs = tokenizer(text, return_tensors="pt").to(device)

print(f"Prompt: {prompt}")
print(f"Input ids: {inputs['input_ids'].tolist()}")
print("Running forward pass...\n")

# ---- Forward ----
with torch.no_grad():
    if max_new_tokens > 0:
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        print(f"Response: {response}\n")
    else:
        outputs = model(**inputs)

# ---- Cleanup hooks ----
for h in hooks:
    h.remove()

# ---- Print summary ----
print(f"Captured {len(intermediates)} tensors:\n")
print(f"{'Key':<70} {'Shape':<25} {'dtype':<15} {'Mean':>10} {'Std':>10}")
print("-" * 135)
for key, tensor in intermediates.items():
    t = tensor.float()
    shape_str = str(tuple(tensor.shape))
    print(f"{key:<70} {shape_str:<25} {str(tensor.dtype):<15} {t.mean().item():>10.4f} {t.std().item():>10.4f}")

# ---- Save ----
torch.save(intermediates, save_path)
print(f"\nSaved {len(intermediates)} tensors to {save_path}")
print(f"File size: {os.path.getsize(save_path) / 1024 / 1024:.1f} MB")
print(f"\nUsage:")
print(f"  data = torch.load('{save_path}')")
print(f"  print(list(data.keys()))          # see all captured keys")
print(f"  print(data['model.layers.0.input_layernorm.output'])  # example")
```

## Key Design Decisions

1. **Generic hook on ALL named_modules()**: No hardcoded module names. Works for any architecture (LLaMA, Qwen, Mistral, GPT-NeoX, etc.). Every sub-module (leaf and non-leaf) gets a hook, so both individual Linear/Norm layers and composite blocks (Attention, MLP, DecoderLayer) are captured.

2. **trust_remote_code=True**: Required for some newer models that define custom architectures not yet in transformers core.

3. **Handles multiple output formats**: tuple outputs (common in attention), dict outputs (some models return dicts), and plain tensor outputs.

4. **Chat template detection**: Uses `apply_chat_template` if available, falls back to raw prompt for base models without chat formatting.

5. **Configurable forward vs generate**: Set `max_new_tokens=0` for a single forward pass (debug), or `>0` to also generate text.

## How to Compare Against Custom Implementation

```python
ref = torch.load("intermediates.pt")
custom_output = my_model_layer_0(input_tensor)

# Exact match (same dtype)
assert torch.equal(ref["model.layers.0.self_attn.output"], custom_output)

# Approximate match (for float precision differences)
torch.testing.assert_close(
    ref["model.layers.0.self_attn.output"].float(),
    custom_output.float(),
    atol=1e-3, rtol=1e-3,
)
```

## Customization Notes

- To capture only specific layers, filter by name pattern in the hook registration loop:
  ```python
  if "layers.0." in name or "layers.1." in name:  # only first 2 layers
  ```
- To reduce memory, skip saving inputs:
  ```python
  # Remove the input-saving block from hook_fn
  ```
- To save as numpy instead of torch:
  ```python
  import numpy as np
  np_data = {k: v.float().numpy() for k, v in intermediates.items()}
  np.savez("intermediates.npz", **np_data)
  ```
