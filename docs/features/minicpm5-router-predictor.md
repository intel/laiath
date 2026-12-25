---
feature_id: minicpm5-router-predictor
feature_name: MiniCPM5 Router Predictor
status: IN_PROGRESS
last_reviewed: 2026-11-30
type: feature_spec
---

# MiniCPM5 Router Predictor

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-01
    model: MiniCPM5-15B-A2.5B
    quant: Q3_K
    direction: neutral
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

The predictor is a side GGUF (`minicpm5_predictor`) that guesses, one block ahead, which 16 of the 160 experts the router of target block b will pick. This slice loads it, runs its forward and measures how often its top-16 set matches the real router top-16; it does not use the prediction to prefetch anything, so inference throughput and output are unchanged (`direction: neutral`). The measurement runs in a bench bin on AR decode with an opt-in capture of the f32 `ffn_norm` rows and router selections, which is off by default and enqueues read-only device copies only. The hit-rate number is not in this doc: it does not exist yet. Case V06 measures it, and the `HIT-MEAN` line of the bench bin is where it is read.

### 1.1 What the predictor GGUF is

Source: the predictor section of the MiniCPM5 GGUF analysis.

- File `predictor-1113opd-current_prev-bf16train-f32.gguf`, 13 KV: `predictor.input_mode=current_previous`, `layer_offset=1`, `n_embd=2048`, `n_expert=160`, `top_k=16`, `first_target_block=1`, `last_target_block=27`.
- 81 F32 tensors, 27 blocks x (`ffn_gate_inp_pred.weight` [2048,160], `ffn_gate_inp_pred_prev.weight` [2048,160], `exp_probs_b_pred.bias` [160]). Block 0 (dense) has none.
- It is a companion file of the MiniCPM5 target, not a `ModelArch`; nothing loads it unless a predictor path is given.

### 1.2 Contracts

- **C-DIMS**: the loader validates the file against the loaded target and refuses with `predictor mismatch: <key> file=<v> target=<v>` (a missing key reads `file=missing`) when: arch is not `minicpm5_predictor`; `input_mode` is not `current_previous`; `n_embd`, `n_expert` or `top_k` differ; `layer_offset` is not 1; `first_target_block` is not the target's first MoE block; `last_target_block` is not the target's block count minus 1.
- **C-SCORE**: `score_b(t) = sigmoid(W_pred_b @ ffn_norm[b-1](t) + W_prev_b @ ffn_norm[b](t-1)) + bias_b`, predicted set = top-16 of 160. f32 rule: weights stay F32 on device and the CPU reference; the logit is accumulated in f64 then cast to f32, and sigmoid plus bias are f32, because the bias is large (168-279) with a small per-block spread, so a lower precision would reorder the set. Ties break to the lower expert id; sets are compared as sets and a 16th/17th gap below `tie_eps` is counted `near_tie`, not a hard disagreement.
- **C-CAP**: capture of the router-input `ffn_norm` and router top-16 is opt-in and off by default (`router_capture::enabled()` is one relaxed atomic load, false unless the bench bin calls `enable`). The decode hook enqueues device-to-device copies only, with no sync and no write to any engine buffer, so greedy tokens with capture on equal tokens with capture off (case V05).
- **C-GUARD**: GPU runs of the bench must not share the GPU with a live server (see Usage).

## 2. Exposed Metrics

No metrics declared because this slice adds no observation API; the bench bin prints lines only.

## 3. Test Log Markers

The markers below are printed by the bench bin. `HIT-MEAN` is where the hit rate is read.

```yaml
markers:
  - name: hitrate_summary
    regex: "HIT-MEAN"
    emitted_by: laiath/target/release/examples/mc5_predictor_hitrate.exe --mode hitrate
    log_artifact: validation run log of case V06
  - name: gpu_guard_clear
    regex: "^GPU-GUARD clear waited_s=\\d+$"
```

The hit-rate validation case measures the hit rate (per block 1..27 and mean, chance 0.1, two same-run baselines, CPU f32 reference); a GPU canary case (load + one predict per block) and a capture on/off parity case exist as well. This doc states no measured hit-rate number.

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `minicpm5-moe` (target arch and its router; the real top-16 is read from its `moe_g_topk_idx`)
- Feature: `dspark-speculative-decoding` (capture is off on the DSpark route in this slice)

### 4.2 Impacts

```yaml
impacts:
  - feature_id: minicpm5-moe
    kind: no-impact-known
    reason: "decode.rs carries three statements guarded by `router_capture::enabled()`: the `note_streaming()` setter in the streaming branch and the two capture hooks around `ffn_forward` in the resident branch; with capture off the path is unchanged (V05 checks tokens equal with capture on and off)"
    coverage_added: null
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS
- Merge PR / commit: not recorded
- Covering tests: no covering test under `laiath/crates/**/tests/` yet because the unit tests have not been written; validation is by task-level cases.
- Known gaps: no measured hit rate is recorded in this document.

## 6. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Invariants are the contracts C-DIMS, C-SCORE and C-CAP; claims are added when the unit tests land."
```

## 7. Usage

The bench example `mc5_predictor_hitrate` (crate `laiath-engine-base`, `--features sycl`) has modes `probe`, `parity` and `hitrate`. The box may hold a live DSpark server (`laiath-api.exe`); make sure the GPU is idle before the hit-rate run. Hit-rate command:

```bash
(cd laiath && cargo build --release -p laiath-engine-base --example mc5_predictor_hitrate --features sycl) && laiath/target/release/examples/mc5_predictor_hitrate.exe --mode hitrate --gguf "$LAIATH_MODEL_DIR/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-16a3-1113opd-it164-q3gud.gguf" --predictor "$LAIATH_MODEL_DIR/MiniCPM5-15B-A2.5B-GGUF/predictor-1113opd-current_prev-bf16train-f32.gguf" --corpus workloads/modelenable/prompts/me_prompts.json --tokens-per-prompt 256 --min-scored 2048 --tie-eps 2e-4 --max-ctx 2048
```

## 8. Offload mode, prefetch and capture

Contracts: C-ARM, C-POOL, C-PF, C-COUNT, C-CAP, C-BENCH. **Measured numbers (hit rate, coverage, wasted prefetch, stall, tok/s, lookahead coverage) are pending: this doc states none; the validation run logs hold them.**

### 8.1 Knobs

| Env var | Default | Meaning |
|---|---|---|
| `LAIATH_MOE_SSD_ENABLE` | unset (off) | `1` turns MiniCPM5 routed-expert offload on |
| `LAIATH_MOE_SSD_STORE_DIR` | none, required when offload is on | directory of the per-block `l{L:03}.aos` store; unset with offload on is a load error |
| `LAIATH_MOE_SSD_POOL_FRACTION` | 0.6 | device slots per block = floor(fraction x 160); must give 16..=159 slots |
| `LAIATH_MC5_PREFETCH` | off | `1` enables the predictor prefetch hook; needs offload on, else load error |
| `LAIATH_MC5_PREDICTOR_GGUF` | none, required when prefetch is on | the predictor side GGUF; validated by `PredictorHost::load` |
| `LAIATH_ROUTE_CAPTURE_DUMP` | unset (no buffering, no file) | file that the DSpark-route capture appends records to |

### 8.2 Offload mode

- Store: one AoS file per MoE block, `l{L:03}.aos` (magic `LAIAOSQ3`), written by `expert_ssd_store.rs`; the whole payload is read once into the host pool `Mc5HostAos` (about 5.44 GiB).
- Pool: `Mc5AosSlotPool` (`expert_slot_pool.rs`) holds three device planes (gate, up, down) per block of `n_slots x 450560` B; the victim rule is the same slot_of / occupant / lru_tick / freq rule as `Gemma4SlotPool` (oldest LRU tick, or freq/age when LFRU is on); a victim is never in the current request set nor in flight.
- Arm: under offload `moe_forward_minicpm5` (`layers/moe_qwen.rs`) reads the block's top-k ids to host, splits rows into sub-chunks whose expert union fits the slots, calls `ensure_resident`, and runs the AoS kernels on remapped slot ids; the grouped DPAS arm is never taken and prefill uses the CHUNK arm. Routed experts are not uploaded at load.
- Load line: `[LAIATH] MC5-OFFLOAD-STATE slots=<n> host_bytes=<n> device_expert_bytes=<n> prefetch=<0|1>`.
- DSpark with offload on is served: verify rows go through the slot pool (see `docs/features/minicpm5-dspark-offload.md`). DSpark with the flag off is the unchanged base route.

### 8.3 Prefetch

`mc5_prefetch_on()` (`expert_prefetch.rs`) is the switch: `LAIATH_MC5_PREFETCH=1`, offload on and a valid predictor; off by default. The per-call context gate is `mc5_prefetch_ctx(on, ar_ok, m, verify, batched, prefill)`: true only for m = 1, not verify, not batched, not prefill, and `DecodeOpts.mc5_prefetch_ok` set (only the AR single-session callers set it). Prefetch runs only on the greedy single-session fast path (laiath-api `can_fast`, and the bench). Sampled, grammar, allowed-token, logits-dump and `decode_step` requests run offload with no prefetch (`issued=0`). The hook sits at the capture site of the MiniCPM5 decode layer loop (`forward/qwen/decode.rs`), scores block il+1 with the predictor over the `RowState` t-1 state and calls `prefetch(il+1, set)` on the slot pool.

### 8.4 Offload metrics

Bench line, one per arm: `MC5-OFFLOAD prefetch=<on|off> tier=host-dram slots=<n> tokens=<n> issued=<n> useful=<n> wasted=<n> wasted_bytes=<n> hit=<f> coverage=<f> stall_ms=<f> tok_s=<f>`. Definitions: hit = sum |R n ready at block start| / sum |R|; coverage = sum |R n P| / sum |R| (0 with prefetch off); wasted = issued - useful; `tier=host-dram` because the measured transfer is the H2D copy from the host pool. Values are reported, not gated. Results: pending.

The bench `examples/mc5_predictor_hitrate.rs` has modes `probe`, `parity`, `hitrate`, `gen`, `compare`, `offload` and `lookahead` (`gen` prints `OFFLOAD-STATE`, `TEXT-CHECK`, `PROMPT-LEN`; `compare` prints `COMPARE-SELFTEST`, `COMPARE`, `COMPARE-SUMMARY`).

### 8.5 DSpark-route capture and lookahead

`LAIATH_ROUTE_CAPTURE_DUMP=<file>` makes `router_capture.rs` append binary records (tag `0x4D435244`, position, 27 x 16 i32 top-k, 28 x 2048 f32 ffn_norm) for the rows DSpark accepts, plus sequence marker records (tag `0x4D435353`); hooks are in `verify.rs` and `spec_decode/dspark.rs`, and capture changes no logits. `Lookahead` (`router_predictor.rs`) reports token coverage for k = 1..7 and block coverage for k = 1..4, and `LOOKAHEAD-VERDICT kind=<token|block> k=<n> coverage=<f> supported=<0|1>` with supported = 1 iff coverage(k) >= coverage(1) - 0.10 (report only, never a gate). Results: pending.

## 9. Out of scope

- Any change to model output.
- Using the lookahead verdict to change the prefetch policy (performance stage).
