# Branch C — AR bad, diverges uniformly (every position) → suspect kernel math / op-level logic

- **Symptom**: Divergence is present from early positions and is roughly uniform.
- **Decision**: Suspect the **kernel math / op-level logic** of the diverging layer.
- **Why**: Uniform divergence is the signature of a wrong operation, not accumulated state.
- **How to localize**: inject a reference hidden state at each **internal stage boundary**
  (Q/K/V proj → Q/K-norm → SDP → o_proj → MoE gate/up → GeGLU → down_proj → residual),
  not just at layer input/output — layer-boundary-only injection narrows to a layer but
  cannot identify the faulty operation inside it.
