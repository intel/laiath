# vLLM V1 Attention Backend API

## Overview

vLLM V1 attention backends implement 4 required classes. All backends register via `vllm/v1/attention/backends/__init__.py` and are selected by `--attention-backend` CLI flag or `attention_backend` engine arg.

## Required Classes

### 1. AttentionBackend (class-level configuration)

```python
class MyAttentionBackend(AttentionBackend):
    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = False  # CRITICAL

    @staticmethod
    def get_kv_cache_shape(...) -> tuple:
        return (2, num_blocks, block_size, num_kv_heads, head_dim)

    @staticmethod
    def get_builder_cls() -> type:
        return MyMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type:
        return MyAttentionImpl
```

**CRITICAL PITFALL**: `forward_includes_kv_cache_update` defaults to `True` in the base class. If you set it to `True` (or forget to set it), the base class assumes your `forward()` handles KV cache writes internally. If your kernel does NOT write KV cache, it will never be populated, and all attention outputs will be garbage. **Always set to `False`** unless your kernel truly writes KV cache during forward.

### 2. AttentionMetadata (per-step data)

```python
@dataclass
class MyAttentionMetadata:
    num_actual_tokens: int        # Total tokens across all sequences
    max_query_len: int            # Max query length in this batch
    query_start_loc: torch.Tensor # [batch+1] cumulative query offsets
    max_seq_len: int              # Max total sequence length (query + history)
    seq_lens: torch.Tensor        # [batch] total sequence lengths
    block_table: torch.Tensor     # [batch, max_blocks] physical block IDs
    slot_mapping: torch.Tensor    # [num_actual_tokens] KV cache slot indices
```

Additional fields as needed by your backend (e.g., `is_decode: bool`).

### 3. MetadataBuilder

```python
class MyMetadataBuilder:
    def __init__(self, runner):
        self.runner = runner

    def build(self, num_reqs, num_tokens, ...) -> MyAttentionMetadata:
        # Extract from runner.input_batch, construct metadata
        return MyAttentionMetadata(...)
```

Called once per scheduler step. All layers in a forward pass share the same metadata instance.

### 4. AttentionImpl (per-layer computation)

```python
class MyAttentionImpl(AttentionImpl):
    def __init__(self, num_heads, head_dim, scale, num_kv_heads, ...):
        # Per-layer config (head counts may differ across layers)
        pass

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output):
        # query: [num_actual_tokens, num_heads * head_dim]
        # key:   [num_actual_tokens, num_kv_heads * head_dim]
        # value: [num_actual_tokens, num_kv_heads * head_dim]
        # kv_cache: [2, num_blocks, block_size, num_kv_heads, head_dim]
        # output: [num_actual_tokens, num_heads * head_dim] (pre-allocated)
        # Returns output tensor
```

## KV Cache Update Flow

When `forward_includes_kv_cache_update = False`:

```
Runner calls:
  1. metadata = builder.build(...)
  2. For each layer:
     a. base_class.do_kv_cache_update(key, value, kv_cache, attn_metadata)
     b. impl.forward(layer, query, key, value, kv_cache, attn_metadata, output)
```

`do_kv_cache_update()` uses `triton_reshape_and_cache_flash`:
```python
def do_kv_cache_update(self, key, value, kv_cache, attn_metadata):
    k_cache, v_cache = kv_cache.unbind(0)  # Split [2, ...] -> two [num_blocks, bs, nkvh, hd]
    triton_reshape_and_cache_flash(
        key, value, k_cache, v_cache,
        attn_metadata.slot_mapping,
        "auto"  # kv_cache_dtype
    )
```

## Multi-Layer Behavior

- Each transformer layer creates its own `AttentionImpl` instance (may have different head counts for MoE/hybrid)
- All layers in one forward pass share the **same** `AttentionMetadata` object
- KV cache is per-layer: `kv_cache` tensor passed to each layer is that layer's cache

## Output Buffer Protocol

When `accept_output_buffer = True`:
- Runner pre-allocates `output = torch.empty(num_tokens, num_heads * head_dim)`
- Passed to `forward()` -- kernel should write results in-place
- `forward()` must return `output`

When `accept_output_buffer = False`:
- `output` parameter is `None`
- `forward()` must allocate and return its own output tensor

## Registration

Add to `_BACKEND_REGISTRY` in `vllm/v1/attention/backends/__init__.py`:
```python
_BACKEND_REGISTRY = {
    ...
    "MY_BACKEND": ("vllm.v1.attention.backends.my_backend", "MyAttentionBackend"),
}
```
