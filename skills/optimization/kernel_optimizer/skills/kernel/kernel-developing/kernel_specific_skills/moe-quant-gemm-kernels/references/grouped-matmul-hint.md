# DNNL_ARG_HINT_MAX_GROUP_SIZE — deep dive

oneDNN 3.12 experimental grouped-matmul exposes one optional execution-time
hint. Documented as optional, but in practice **mandatory for competitive
performance**.

## What it is

A host-scalar s32 memory object passed as `DNNL_ARG_HINT_MAX_GROUP_SIZE` in
the execute args, communicating the upper bound on tokens-per-expert for the
current call.

```cpp
int32_t max_grp = max_tokens_per_expert_this_iter;  // computed from routing
auto hint_md  = memory::desc::host_scalar(memory::data_type::s32);
auto hint_mem = memory(hint_md, max_grp);   // value-constructor
args[DNNL_ARG_HINT_MAX_GROUP_SIZE] = hint_mem;
prim.execute(s, args);
```

## How to compute `max_grp`

It's the maximum value across all experts' per-iteration token counts, NOT
the expert count (`NUM_EXPERTS`). For our MoE layout:

```cpp
int32_t compute_max_group_size(const int32_t* expert_ends, int E) {
    int32_t mx = 0, prev = 0;
    for (int e = 0; e < E; e++) {
        int32_t cnt = expert_ends[e] - prev;
        prev = expert_ends[e];
        if (cnt > mx) mx = cnt;
    }
    return mx;
}
```

## Correctness constraint

From the oneDNN 3.12 docs:

> Providing a value smaller than the actual maximum variable dimension across
> groups for the current call will produce incorrect results. It is the
> caller's responsibility to ensure the hint is a valid upper bound.

So the hint must be `>=` the true max. A loose upper bound is legal but
suboptimal (looser → more conservative dispatch → slower).

A single conservative cap like `total_tokens / min_active_experts` would be
safe but wasteful. Compute the exact per-iteration max from routing data.

## Why the hint is NOT `NUM_EXPERTS`

`NUM_EXPERTS` (256 here) is the *group count*. The "variable dimension" is
tokens, so the hint is max tokens-per-expert. Representative values for our
random routing at E=256, topk=8:

| M (total tokens = M·topk) | avg tokens/expert | expected max tokens/expert |
|---:|---:|---:|
|   200 |     6 | ~14–18 |
|  1024 |    32 | ~50–60 |
|  8192 |   256 | ~330–360 |
| 65536 |  2048 | ~2380–2480 |

Passing 256 at M≥4096 would be incorrect — actual max exceeds 256 there.

## Performance impact

Measured on oneDNN 3.12 (local experimental build), BMG doubleGRF, 100 iter.
Selected rows from `references/full-perf-table.md`:

| Fmt | M | C no-hint (ms) | C with-hint (ms) | speedup |
|---|---|---:|---:|---:|
| int4_gs128 |  8192 | 16.29 |  7.86 | **2.07×** |
| int4_gs128 | 65536 | 120.21 | 80.26 | 1.50× |
| Q4_K       |  8192 | 26.66 | 15.27 | 1.75× |
| Q4_K       | 65536 | 172.16 | 99.90 | 1.72× |
| Q6_K       | 65536 | 212.78 | 98.23 | **2.17×** |
| Q8_0       |  1024 |  5.06 |  2.48 | 2.04× |
| Q8_0       |  8192 | 31.22 | 12.11 | **2.58×** |
| Q8_0       | 65536 | 201.05 | 96.70 | 2.08× |

Small-M (≤500) is barely affected because the primitive body is a tiny
fraction of iteration time at that scale — the hint helps the body, and the
body is small. Past M=2048 the speedup is consistently 1.5-2.6×.

## Why it works

Without the hint, the grouped primitive has to select a kernel variant that
is correct for ANY per-group size up to a worst-case fallback. With the
hint, it picks a variant tuned for the tight actual max.

This is a *device kernel dispatch* change — not a host-side overhead. The
speedup appears in `gu_us` and `dn_us` (the matmul execute times), not in
topK, scatter, convert, silu, or gather stages. Convert is identical with
and without the hint; GB/s-for-convert is unaffected.

## Diagnostic: how to confirm the hint is needed

If variant C is slower than variant A and you didn't pass the hint, always
try adding it before blaming anything else. Checklist:

1. Is your per-stage `conv_us` identical between A and C? → Convert is not the issue.
2. Is C's `gu_us`+`dn_us` much larger than A's per-expert sum? → Device kernel is the issue.
3. Is the gap bigger at larger M? → Not a fixed dispatch overhead; it's steady-state throughput.

All three → the hint is what you're missing.

## Lifetime caveat

The `memory` object you create with the host-scalar constructor carries the
value by copy (`memory(const desc& md, const T value)`). Passing a pointer
to a local int is wrong:

```cpp
// WRONG — will fail "could not create a memory object"
hint_mem = memory(hint_md, eng, &max_grp);   // uses pointer-ctor

// RIGHT — value-ctor
hint_mem = memory(hint_md, max_grp);
```
