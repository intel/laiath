# Branch A — AR good, MTP bad → look at VERIFY, not draft

- **Symptom**: AR output is correct, but MTP produces wrong output or a low accept rate.
- **Decision**: Investigate **verify** (single *and* batch verify) before touching the draft model.
- **Why**: MTP verify runs the **same main-model forward as AR** — if AR is correct,
  verify should be byte-identical for the same token positions. Divergence points to
  the verify path: KV re-use, block table, `seq_k`, the verify kernel. Draft runs only
  the small assistant model and is worth examining **only after** verify is confirmed correct.
- **Caveat**: If AR itself is **not** byte-identical to the golden reference, that is a
  *separate* problem — fix AR vs golden **first**, then re-evaluate MTP. Do not conflate the two.
