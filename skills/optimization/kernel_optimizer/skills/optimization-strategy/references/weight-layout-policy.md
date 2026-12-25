# Weight-layout policy: optimize for the layout you are given

Policy rule. This comes from the project owner and is not an evidence-graded lesson.

- **Do not require a weight-layout change.** KO users hand KO a fixed data format: a GGUF block
  layout, quantized tensors from a loader, and so on. A variant that needs the weights repacked
  offline cannot be the recommended result. Repacking breaks the users' loaders and every other
  kernel that reads the same tensors.
- **Optimize within the given layout.** Report the best result that keeps the layout as THE result.
- **A layout that already exists may be exploited.** If the caller or model loader already
  provides the weights in an alternative layout (for example, scales pre-packed or a pre-shuffled
  copy), a kernel may read that layout and may be tuned for it.
- **Layout-changing experiments are allowed as observations.** You may measure them to see the
  headroom, but label them "needs a layout the caller does not provide". Never list them as the
  deliverable, and never put them in an integration plan as a requirement.

Example: in the Qwen4 MoE Q4_K gate_up case, the layout-free g_b7 reaches 86% at m = 16384 and is
the result. g_pb7 adds packed scale records and reaches 89%, but it is recorded only as an
observation (`../../kernel/kernel-developing/kernel_specific_skills/moe-kernels/moe-prefill-gguf-grouped/references/q4k-gateup-86pct.md`).
