# Branch M — Chat-template render mismatch (`'true'` vs HF `'True'`)

- **Symptom**: the model output is wrong or off-distribution for one model only, prompt tokens differ from the
  reference, and the engine kernels are fine. The rendered prompt contains a lowercase `true` / `false` where the
  HF (Python Jinja) render of the same template contains `True` / `False` (audit:
  `decision-tree-audit.md` section 5, decision model -2; no file:line in the audit).
- **Mechanism**: the template engine in the server and Python's Jinja print booleans differently
  (`true` JSON-style vs `True` Python-style), so a template that interpolates a boolean (a tool-call argument,
  `add_generation_prompt`, an `enable_thinking` flag) renders different text, hence different tokens.
- **Decision**: check the render against HF before touching numerics:
  1. Render the same messages + flags through HF `tokenizer.apply_chat_template(..., tokenize=False)` and through
     the server (the S-586 renderer golden is the reference; compare against that golden, do not hand-write one).
  2. Diff the two strings byte-for-byte; a `'true'` vs `'True'` difference is this branch, not a model defect.
  3. Compare the token ids too, because a pass regex calibrated on another tokenizer
     ([Branch 0](branch-0-signal-test-env.md) `criterion`) can look like a render bug.
- **Why**: a render difference changes the prompt for every request of that model, so it looks like a
  numerics or quality bug but no kernel diff will find it.
- **Caveat**: the render site in the repo is not established by the audit (candidates: the OpenAI handler and the
  engine state that owns the template); locate it from the actual diff, do not assume.
