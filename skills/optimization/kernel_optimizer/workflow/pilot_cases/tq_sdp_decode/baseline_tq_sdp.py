# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""TQ-SDP decode-attention reference implementation -- the Input Contract's
baseline.callable.

Plain PyTorch, matches flashinfer_bench's Definition.reference convention (a
top-level `run` function). Models a K3V4-quantized, FWHT-rotated, paged-KV-cache
MTP decode-attention kernel.

K3V4 quantization: K is 3-bit centroid-lookup quantized, preceded ONCE (at
compress/write time, not per-decode-token) by an 8-stage Fast Walsh-Hadamard
Transform (FWHT) rotation over 256 elements -- the reference never applies
FWHT to K at decode time; K's stored codes are already in FWHT-domain. V is
4-bit uniform-affine quantized (`val = idx*scale + zero`), no rotation.

Fused-math shortcut this kernel exploits: FWHT is self-inverse up to a global
1/N normalization, so `<q, IFWHT(c)> = <FWHT(q), c>`. This lets the kernel do
ONE FWHT on Q (folding in the attention scale and the 1/N normalization) and
then a direct dot product against the FWHT-domain centroid lookups -- no
per-KV-token FWHT, no per-token bf16 materialization of K. See the __main__
self-test below for a numerical check of this identity before trusting it.

This is a functional-correctness-only reference (random-data test, not a perf
match to LAIATH) -- free to be whatever internal shape is natural; nothing
about this file's own structure implies anything about how an optimized
kernel should be built.
"""
import torch


def fwht(x: torch.Tensor) -> torch.Tensor:
    """In-place-equivalent Fast Walsh-Hadamard Transform along the last axis.

    Genuine O(N log N) vectorized butterfly (8 stages for N=256) -- NOT a
    matmul against a materialized Hadamard matrix, so the real op-shape
    matches the additive roofline formula this contract expects
    (compute_attention_decode_hybrid_flops's fwht term in roofline_calc.py).
    """
    orig_shape = x.shape
    n = orig_shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, "fwht requires a power-of-2 last axis"
    x = x.reshape(-1, n)
    h = 1
    while h < n:
        x = x.view(-1, n // (2 * h), 2, h)
        a, b = x[:, :, 0, :], x[:, :, 1, :]
        x = torch.stack([a + b, a - b], dim=2).view(-1, n)
        h *= 2
    return x.view(orig_shape)


def unpack_kbits(packed: torch.Tensor, nbits: int, n_codes: int) -> torch.Tensor:
    """Generic bit-cursor unpacker for sub-byte-width codes.

    `packed`: [..., n_bytes] uint8, MSB-first bit order within each byte.
    Does NOT assume byte alignment -- codes are unpacked from a flat bit
    stream, so a 3-bit code that straddles a byte boundary is handled
    correctly (this matters for K's 3-bit codes; 256*3 = 768 bits = 96 bytes
    exactly, but individual codes still cross byte boundaries throughout).

    Returns int32 indices of shape [..., n_codes].
    """
    orig_shape = packed.shape[:-1]
    n_bytes = packed.shape[-1]
    shifts = torch.arange(7, -1, -1, dtype=torch.int32, device=packed.device)
    bits = (packed.unsqueeze(-1).to(torch.int32) >> shifts) & 1  # [..., n_bytes, 8]
    bits = bits.reshape(*orig_shape, n_bytes * 8)[..., : n_codes * nbits]
    bits = bits.reshape(*orig_shape, n_codes, nbits)
    weights = 1 << torch.arange(nbits - 1, -1, -1, dtype=torch.int32, device=packed.device)
    idx = (bits * weights).sum(dim=-1)
    return idx


def run(
    q: torch.Tensor,             # [B, Sq, Hq, D] bf16
    k_packed: torch.Tensor,      # [P, page_size, Hkv, ceil(256*3/8)] uint8 -- 3-bit codes, FWHT-domain
    v_packed: torch.Tensor,      # [P, page_size, Hkv, ceil(256*4/8)] uint8 -- 4-bit codes
    k_scale: torch.Tensor,       # [P, page_size, Hkv] fp16
    v_scale: torch.Tensor,       # [P, page_size, Hkv] fp16
    v_zero: torch.Tensor,        # [P, page_size, Hkv] fp16
    key_centroids: torch.Tensor, # [Hkv, 8] fp32 -- 3-bit centroid LUT, FWHT-domain
    block_table: torch.Tensor,   # [B, max_pages] int32 -- logical->physical page id
    seq_lens: torch.Tensor,      # [B] int32
    k_new: torch.Tensor,         # [B, Sq, Hkv, D] bf16 -- unquantized K for new tokens
    v_new: torch.Tensor,         # [B, Sq, Hkv, D] bf16
    page_size: int = 256,
    attn_scale: float = None,
) -> torch.Tensor:               # [B, Sq, Hq, D] bf16
    B, Sq, Hq, D = q.shape
    Hkv = k_packed.shape[2]
    assert Hq % Hkv == 0, "GQA requires n_q_heads to be a multiple of n_kv_heads"
    group = Hq // Hkv  # query heads sharing each KV head; q head h -> kv head h // group
    if attn_scale is None:
        attn_scale = 1.0 / (D ** 0.5)

    outputs = []
    for b in range(B):
        phys = block_table[b].long()                     # [max_pages]
        L = int(seq_lens[b].item())

        k_p = k_packed[phys].reshape(-1, Hkv, k_packed.shape[-1])[:L]   # [L, Hkv, n_bytes_k]
        v_p = v_packed[phys].reshape(-1, Hkv, v_packed.shape[-1])[:L]  # [L, Hkv, n_bytes_v]
        ks = k_scale[phys].reshape(-1, Hkv)[:L].float()                # [L, Hkv]
        vs = v_scale[phys].reshape(-1, Hkv)[:L].float()                # [L, Hkv]
        vz = v_zero[phys].reshape(-1, Hkv)[:L].float()                 # [L, Hkv]

        idx3 = unpack_kbits(k_p, nbits=3, n_codes=D).long()  # [L, Hkv, D]
        idx4 = unpack_kbits(v_p, nbits=4, n_codes=D).long()  # [L, Hkv, D]

        centroids_exp = key_centroids.unsqueeze(0).expand(L, Hkv, key_centroids.shape[-1])
        k_fwht = torch.gather(centroids_exp, dim=-1, index=idx3) * ks.unsqueeze(-1)  # [L, Hkv, D], stays in FWHT-domain
        v_cache = idx4.float() * vs.unsqueeze(-1) + vz.unsqueeze(-1)                 # [L, Hkv, D], plain affine

        # Materialize K/V across the GQA group (a real optimized kernel would
        # NOT do this -- see the input contract's hints -- but a plain
        # per-query-head attention is the clearest correct reference).
        k_fwht_full = k_fwht.repeat_interleave(group, dim=1)   # [L, Hq, D]
        v_cache_full = v_cache.repeat_interleave(group, dim=1) # [L, Hq, D]

        k_new_b = k_new[b].float()  # [Sq, Hkv, D]
        v_new_b = v_new[b].float()  # [Sq, Hkv, D]
        k_new_full = k_new_b.repeat_interleave(group, dim=1)   # [Sq, Hq, D]
        v_new_full = v_new_b.repeat_interleave(group, dim=1)   # [Sq, Hq, D]

        q_b = q[b].float()  # [Sq, Hq, D]
        # ONE FWHT on Q, folding in the attention scale and the 1/N inverse
        # normalization -- realizes <q, IFWHT(c)> = <FWHT(q), c> exactly (see
        # module docstring and the __main__ self-test).
        q_fwht = fwht(q_b) * (attn_scale / float(D))  # [Sq, Hq, D]
        q_scaled = q_b * attn_scale                   # [Sq, Hq, D], plain scale for the unquantized new-token scores

        scores_cache = torch.einsum('shd,lhd->shl', q_fwht, k_fwht_full)   # [Sq, Hq, L]
        scores_new = torch.einsum('shd,thd->sht', q_scaled, k_new_full)    # [Sq, Hq, Sq]

        causal_mask = torch.triu(torch.ones(Sq, Sq, dtype=torch.bool, device=q.device), diagonal=1)
        scores_new = scores_new.masked_fill(causal_mask.unsqueeze(1), float('-inf'))

        scores_all = torch.cat([scores_cache, scores_new], dim=-1)  # [Sq, Hq, L+Sq]
        weights = torch.softmax(scores_all, dim=-1)                 # fp32 accum
        w_cache, w_new = weights[..., :L], weights[..., L:]

        out_cache = torch.einsum('shl,lhd->shd', w_cache, v_cache_full)  # [Sq, Hq, D]
        out_new = torch.einsum('sht,thd->shd', w_new, v_new_full)        # [Sq, Hq, D]
        outputs.append((out_cache + out_new).to(torch.bfloat16))

    return torch.stack(outputs, dim=0)  # [B, Sq, Hq, D]


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1. FWHT is self-inverse up to a 1/N global normalization.
    x = torch.randn(4, 256)
    recovered = fwht(fwht(x))
    max_err = (recovered - 256.0 * x).abs().max().item()
    print(f"fwht(fwht(x)) ~= 256*x, max abs err = {max_err:.6e}")
    assert max_err < 1e-2, "FWHT self-inverse identity failed"

    # 2. Fused-dot identity: <q, ifwht(c)> ~= <fwht(q), c> / N (raw/unnormalized
    #    FWHT is self-adjoint but not self-inverse -- its proper inverse
    #    carries a 1/N factor, which run() applies once, on the Q side, via
    #    `attn_scale / float(D)`. This is exactly what makes the shortcut in
    #    run() correct: dot(fwht(q)/D, c) == dot(q, ifwht(c)) for any D, so
    #    applying the 1/D scale to q once before the dot product is
    #    equivalent to dequantizing c via ifwht first.
    N = 256
    q = torch.randn(N)
    c = torch.randn(N)

    def ifwht(v):
        return fwht(v) / N

    lhs = torch.dot(q, ifwht(c)).item()
    rhs = (torch.dot(fwht(q), c) / N).item()
    print(f"<q, ifwht(c)> = {lhs:.6f}, <fwht(q), c>/N = {rhs:.6f}, diff = {abs(lhs - rhs):.6e}")
    assert abs(lhs - rhs) < 1e-2, "fused-dot identity failed"

    # 3. Bit-packing round trip sanity (byte-alignment-agnostic 3-bit codes).
    idx = torch.randint(0, 8, (2, 3, 256))
    n_bytes = (256 * 3 + 7) // 8
    packed = torch.zeros(2, 3, n_bytes, dtype=torch.uint8)
    flat_bits = torch.zeros(2, 3, n_bytes * 8, dtype=torch.uint8)
    bit_weights = 1 << torch.arange(2, -1, -1)
    code_bits = ((idx.unsqueeze(-1) >> torch.arange(2, -1, -1)) & 1).reshape(2, 3, -1)
    flat_bits[..., : code_bits.shape[-1]] = code_bits.to(torch.uint8)
    byte_bits = flat_bits.view(2, 3, n_bytes, 8)
    byte_weights = 1 << torch.arange(7, -1, -1)
    packed = (byte_bits.to(torch.int32) * byte_weights).sum(-1).to(torch.uint8)
    unpacked = unpack_kbits(packed, nbits=3, n_codes=256)
    assert torch.equal(unpacked, idx), "3-bit pack/unpack round trip failed"
    print("3-bit pack/unpack round trip OK")

    print("All baseline_tq_sdp self-tests passed.")
