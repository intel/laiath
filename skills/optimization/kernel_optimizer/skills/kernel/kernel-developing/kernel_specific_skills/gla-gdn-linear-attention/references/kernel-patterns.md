# Kernel Patterns: GLA/GDN Linear Attention on BMG

## Algorithms

### GLA (Gated Linear Attention)
```
h_t = exp(g_t) * h_{t-1} + k_t (x) v_t          (state update: decay + rank-1)
out_t = h_t @ q_t * scale                         (readout: state-query dot)
```

### GDN (Gated Delta Network)
```
h_t *= exp(g_t)                                    (decay)
kv_mem_t = h_t @ k_t                               (memory readout — extra dot product vs GLA)
delta_t = (v_t - kv_mem_t) * beta_t                (correction signal)
h_t += k_t (x) delta_t                             (delta-rule update)
out_t = h_t @ q_t * scale                          (output readout)
```

### Key difference
GDN has an extra `reduce<float>(state * k, plus<>())` per V-row per timestep (kv_mem readout).
Both have [D,D] = [128,128] state matrix per head (FP16 storage, FP32 compute).

---

## Memory Layout
```
Q, K, V: [B, T, H, D]  stride: H*D per token
G, Beta: [B, T, H]     stride: H per token
State:   [B, H, D, D]  state[b, h, v, k] at offset b*H*D*D + h*D*D + v*D + k
Output:  [B, T, H, D]  same as Q/K/V
```

---

## Decode v1 kernel (per-row read/compute/write)
```cpp
#pragma unroll
for (int v = 0; v < V_PER_THREAD; v++) {
    const int vi = tid * V_PER_THREAD + v;
    simd<float, HEAD_DIM> s = lsc_block_load<half, HEAD_DIM,
        default_size, cached, cached>(state + vi * D);
    s = s * exp_g + k_t * v_t[v];
    out_t[v] = reduce<float>(s * q_scaled, plus<>());
    lsc_block_store<half, HEAD_DIM,
        default_size, streaming, write_back>(state + vi * D, simd<half, HEAD_DIM>(s));
}
```

## Decode v2 kernel (split phases + prefetch)
```cpp
// Phase 0: Prefetch all 4 state rows
lsc_prefetch<half, HEAD_DIM, default_size, cached, cached>(sp + (vi0+0)*D);
lsc_prefetch<half, HEAD_DIM, default_size, cached, cached>(sp + (vi0+1)*D);
lsc_prefetch<half, HEAD_DIM, default_size, cached, cached>(sp + (vi0+2)*D);
lsc_prefetch<half, HEAD_DIM, default_size, cached, cached>(sp + (vi0+3)*D);

// Load token data (while prefetch in flight)
q_t, k_t, v_t, g loaded with cached/cached hints...

// Phase 1: Read ALL 4 state rows (parallel loads)
simd<float, HD> s0 = lsc_block_load<half, HD, default_size, streaming, cached>(sp+(vi0+0)*D);
simd<float, HD> s1 = lsc_block_load<half, HD, default_size, streaming, cached>(sp+(vi0+1)*D);
simd<float, HD> s2 = lsc_block_load<half, HD, default_size, streaming, cached>(sp+(vi0+2)*D);
simd<float, HD> s3 = lsc_block_load<half, HD, default_size, streaming, cached>(sp+(vi0+3)*D);

// Phase 2: Compute ALL in GRF
s0 = s0 * exp_g + k_t * v_t[0]; s1 = s1 * exp_g + k_t * v_t[1];
s2 = s2 * exp_g + k_t * v_t[2]; s3 = s3 * exp_g + k_t * v_t[3];
out_t[0] = reduce<float>(s0 * q_scaled, plus<>());

// Phase 3: Write ALL state rows
lsc_block_store<half, HD, default_size, streaming, write_back>(sw+(vi0+0)*D, half(s0));
lsc_block_store<half, HD, default_size, streaming, write_back>(sw+(vi0+1)*D, half(s1));
```

## GDN decode v2 compute phase
```cpp
s0 *= exp_g; s1 *= exp_g; s2 *= exp_g; s3 *= exp_g;          // decay
float kv0 = reduce<float>(s0 * k_t, plus<>());                // kv_mem
float kv1 = reduce<float>(s1 * k_t, plus<>());
float kv2 = reduce<float>(s2 * k_t, plus<>());
float kv3 = reduce<float>(s3 * k_t, plus<>());
float d0 = (v_t[0]-kv0)*beta; float d1 = (v_t[1]-kv1)*beta;  // delta
float d2 = (v_t[2]-kv2)*beta; float d3 = (v_t[3]-kv3)*beta;
s0 += k_t*d0; s1 += k_t*d1; s2 += k_t*d2; s3 += k_t*d3;     // update
out_t[0] = reduce<float>(s0 * q_scaled, plus<>());            // output
```

---

## GLA Recurrent kernel structure (v3)
```cpp
simd<float, V_PER_THREAD * HEAD_DIM> cur_state;  // 2KB in GRF
for (v=0..3) cur_state.select<HD,1>(HD*v) = lsc_block_load<half,HD>(state+vi*D);

const half* t_q = query + base; const half* t_k = key + base; ...

for (int t = 0; t < T_pf; t++) {
    lsc_prefetch<half, V_PER_THREAD>(t_v + DIST*stride + tid*V);
    lsc_prefetch<half, HEAD_DIM>(t_q + DIST*stride);
    lsc_prefetch<half, HEAD_DIM>(t_k + DIST*stride);

    float exp_g = exp2(g_val * LOG2E);
    simd<float,HD> q_t = lsc_block_load<half,HD>(t_q);
    simd<float,HD> k_t = lsc_block_load<half,HD>(t_k);
    simd<float,V>  v_t = lsc_block_load<half,V>(t_v + tid*V);

    #pragma unroll
    for (v=0..3) {
        s = cur_state.select<HD,1>(HD*v);
        s = s * exp_g + k_t * v_t[v];
        cur_state.select<HD,1>(HD*v) = s;
        out[v] = reduce<float>(s * q_scaled, plus<>());
    }
    lsc_block_store<half,V>(t_out, half(out_t));
    t_q += stride; t_k += stride; t_v += stride; t_g += g_stride; t_out += stride;
}
```

## GDN Recurrent kernel structure
```cpp
simd<XVE_TYPE, v_head_dim_per_t * HEAD_DIM> cur_state_all;

for (int s = 0; s < seq_len; s++) {
    XVE_TYPE beta_cur = block_load<half, 1>(beta_ptr);
    XVE_TYPE g_cur = block_load<half, 1>(g_ptr);

    if (PRE_FETCH_DPT && s % PRE_FETCH_CNT == 0 && tid < PRE_FETCH_CNT)
        prefetch q, k, v at s+DPT+tid;

    simd<XVE_TYPE, HD> q_cur = block_load<half, HD>(q_ptr);
    simd<XVE_TYPE, HD> k_cur = block_load<half, HD>(k_ptr);
    simd<XVE_TYPE, V>  v_cur = block_load<half, V>(v_ptr + tid*V);

    if (PRE_FETCH_DPT) { if (s%8==7) fence<local_barrier>(); }
    else { barrier(); }

    g_cur = std::exp(g_cur);
    q_cur *= attn_scale;

    #pragma unroll
    for (int k = 0; k < V; k++) {
        cur_state_all.select<HD,1>(HD*k) *= g_cur;
        kv_mem[k] = reduce(cur_state_all.select<HD,1>(HD*k) * k_cur);
    }
    simd<XVE_TYPE, V> delta = (v_cur - kv_mem) * beta_cur;
    #pragma unroll
    for (int k = 0; k < V; k++) {
        cur_state_all.select<HD,1>(HD*k) += k_cur * delta[k];
        out[k] = reduce(cur_state_all.select<HD,1>(HD*k) * q_cur);
    }
    block_store<half, V>(out_ptr + tid*V, out);
}
```

---

## Chunked Decomposition

### Algorithm
For chunk [t0, t0+C):
```
Cross:   out_cross[j] = B[j+1] * h_{t0-1} @ q_j
Intra:   out_intra[j] = sum_{i<=j} decay(j,i) * (q_j . k_i) * v_i
Update:  h_{t0+C-1} = B[C]*h + V_weighted^T @ K
```

### SLM staging
```
SLM layout: OFF_K=0, OFF_V=C*HD*2, OFF_Q=C*HD*4
C=16: 12KB, C=32: 24KB, C=64: 48KB (all fit in 64KB SLM)
Cooperative preload: 32 threads x V=4 cols = 128 = full row per iteration
```

### DPAS for QK^T (slm_gather for VNNI)
```cpp
simd<uint32_t, 16> k_offsets;
for (i = 0..15) k_offsets[i] = OFF_K + i * HD * 2 + k_start * 2;
b_tile.bit_cast_view<uint32_t>() = slm_gather<uint32_t, 128, 8>(k_offsets);
qk_acc = dpas<8,8,float,float,half,half>(qk_acc, b_tile, a_tile);
```

### Cooperative QK^T DPAS (v4, C=64)
```
C=64: QK^T output [64,64] = 8 M-tiles × 4 N-tiles = 32 DPAS tiles
Map 1:1 to 32 threads: qk_m_tile = tid/4, qk_n_tile = tid%4
Each thread: 1 tile × 8 K-steps = 8 DPAS calls
```

### Score×V DPAS (v5, C=64)
```
Phase 4b: score[64,64] @ V[64,128] → out[64,128]
Thread: sv_n_tile = tid%8, sv_m_pair = tid/8
Each thread: 2 M-tiles × 1 N-tile × 4 K-steps = 8 DPAS calls
B-tile (V VNNI): interleave even/odd rows via select<16,2>
```

### Decay overflow fix
```
// WRONG: exp2(-log_pfx[i+1] * LOG2E) overflows when g accumulates to -320+
// CORRECT: decay(j,i) = exp2((log_pfx[j+1] - log_pfx[i+1]) * LOG2E)
```

---

## IGC CSE Bug Workaround
`lsc_load_2d` with shared `config_2d_mem_access` base: IGC CSE merges loads incorrectly.
Use `lsc_gather` or `slm_gather` — SOA layout naturally produces VNNI format:
```cpp
// slm_gather<uint32_t, 128, 8>(offsets_16)
// Returns SOA: result[k_pair*16+n] = uint32{elem[n, 2*kp], elem[n, 2*kp+1]}
// This IS VNNI format for DPAS B operand!
```
