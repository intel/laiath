# Branch B — AR bad, diverges only late in a long sequence → suspect KV, not kernel math

- **Symptom**: The model runs correctly for many tokens, then suddenly diverges at position N
  (especially late in the sequence).
- **Decision**: Check **KV integrity** before assuming kernel math is wrong.
- **Why**: Kernel-math bugs affect **every token uniformly**; KV bugs manifest at **specific
  positions** and worsen as context grows. Late-only divergence ⇒ accumulated KV state.
- **Check in order**:
  1. **Radix reload misalignment** — on session restart from a snapshot, verify KV blocks
     reload at the correct position offset. An off-by-one in block index feeds KV from
     position X as if it were X±1.
  2. **Chunk prefill KV offset** — when prefill is chunked, verify each chunk writes KV at
     the correct starting position. An offset in chunk N shifts all subsequent decode attention.
  3. **KV comparison precision loss** — confirm both sides use the **same precision** when
     comparing against a reference. A precision mismatch in the *dump* does not mean the
     *runtime* KV is wrong; do not conflate dump precision with runtime correctness.

## Caveat vs Branch E

Do not confuse this with [Branch E](branch-e-step-function-decoupled-gate.md) (a step-function
divergence exactly at a boundary). The tell is the SHAPE of the divergence-vs-position curve:
a step at one exact position ⇒ Branch E; a gradual/compounding ramp ⇒ Branch B.
