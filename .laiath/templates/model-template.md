---
type: template
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Model Documentation Template

> **Purpose**: LAIATH-side support contract for each supported model. Architecture details
> (layer count, attention class, vocab, etc.) live upstream on HuggingFace; this template
> captures only LAIATH's claims about its support.
>
> **How to use**: Copy to `docs/models/<slug>.md`; replace placeholder content. Do NOT
> duplicate upstream model-card content here; cite the HuggingFace URL instead.
>
> **Audited by**: Lens 2 (Models).

---

## Frontmatter

```yaml
model_id: <slug>
model_name: <Human-readable name>
hf_url: https://huggingface.co/<org>/<repo>
last_reviewed: <YYYY-MM-DD>
```

## 1. Identity

**Required**. The exact artifact LAIATH claims support for, pinned so reproducibility is
real.

- HuggingFace page: `<url>`
- Canonical artifact (pinned): `<filename>.gguf` or `model.safetensors`
- Artifact SHA-256: `<64-hex>` (compute with `sha256sum` or `certutil -hashfile`)
- Artifact byte size: `<bytes>`
- Artifact last verified: `<ISO8601>`

If the pinned hash changes upstream, this is a supply-chain event, not a doc update — open
an ADR.

## 2. Loader Path

**Required**. Exact path in `laiath-core/src/model/weights.rs` (or wherever) that handles
this model's checkpoint/quant combo.

- Loader function: `laiath/crates/laiath-core/src/model/weights.rs:<fn_name>`
- Forward-pass entry: `laiath/crates/laiath-core/src/model/forward.rs:<fn_name>`
- Any model-specific code paths: `<paths>`

## 3. Supported Quantization Formats

**Required**. Per-format list with code paths.

```yaml
formats:
  - format: Q4_K_M
    code_path: laiath/crates/laiath-core/src/model/weights.rs::load_q4km
    status: DONE | IN_PROGRESS | PLANNED | BLOCKED
  - format: Q5_K_M
    code_path: <path>
    status: <status>
```

## 4. Validated Workloads

**Required**. Pointers to workload doc status cells. No narrative; names and statuses only.

- `workloads/def/wl-01-simple-qa.md` — status per wl-status matrix
- `workloads/def/wl-04-coding-assistant.md` — status per wl-status matrix

A VALIDATED workload whose doc doesn't exist yet is a Lens 2 UNVERIFIABLE.

## 5. Features Exercised

**Required**. Which LAIATH features this model exercises (MoE routing, hybrid GDN/FA,
speculative decode, etc.). Bidirectional with feature docs' "Dependencies" sections.

- MoE expert routing (256 experts, top-8) — exercises `<feature_id>`
- Hybrid GDN + FA layers — exercises `<feature_id>`
- MTP head — exercises `<feature_id>`

## 6. Status

**Required**. Production / Testing / Planned with specific PR evidence.

- Status: Production | Testing | Planned
- Merge PR: `#<N>`
- First E2E pass run: `<log path>` on `<ISO8601>`

## 7. Known LAIATH-Specific Limitations

**Required** (may be empty). Issues that arise from LAIATH's implementation, not from the
model upstream.

- Bullet list. Empty list means no known limitations.

## 8. Correctness Contract

**RECOMMENDED** (issue #195, Batch 18). For models, the correctness contract captures
invariants specific to this model's forward/loader path — the places where "we support
this model" is a real commitment rather than a checkbox. Sections 1–7 record what's
supported; this section records what must still hold for the support to be correct.

```yaml
correctness_claims:
  - id: <kebab-case-slug-unique-within-doc>
    type: loader_invariant | forward_invariant | quant_invariant
    claim: "<one-sentence imperative the model support commits to>"
    correctness_axis: api_contract | state_transition | resource_lifecycle | test_coverage
    code_refs:
      - <repo-relative-path>   # loader or forward path that realizes the invariant
    expected_tests:
      - <repo-relative-test-path[::test_name]>
    failure_mode: "<what breaks if the invariant is violated>"
    owner_lens: models
```

Empty block is legal and common — most model docs' contract lives in sections 1–7.
Declare explicitly when empty:

```yaml
correctness_claims: []
# correctness_claims_examined: "Sections 1-7 fully specify the support contract; no additional invariants."
```
