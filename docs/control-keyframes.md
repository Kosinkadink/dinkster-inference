# Control residual keyframes

`ControlNet` and `T2IAdapter` accept a core-library schedule without custom
nodes. Configure it before the normal `pre_run` call:

```python
from dinkster_inference.controlnet import ControlKeyframe

control.set_keyframes([
    ControlKeyframe(0.0, strength=0.5),
    ControlKeyframe(0.5, strength=1.0, weights={"middle": (0.75,)}),
    ControlKeyframe(0.8, strength=0.0),
])
```

The existing percentage-to-timestep callback converts starts. A keyframe takes
effect at its exact start and remains active until the next start. Evaluation
is stateless: repeated and out-of-order timesteps select the same values.
Starts are sorted; equal starts apply in insertion order, with the last
strength winning. Before the first start, strength and weights are one.
`pre_run` resolves inheritance once. Selection reads one incoming timestep scalar
on the host and uses binary search, independent of schedule length for device
reads. Boundaries are rounded on CPU once per encountered sampling dtype and
run, matching tensor/scalar comparison at exact boundaries without retaining
device tensors. The existing active-range checks are unchanged.

Keyframe strength multiplies the ordinary apply strength, including its existing
`LINEAR_UP` progression. Weights name `input`, `middle`, or `output` residual
streams. Each supplied sequence must match the actual emitted list length,
including `None` slots, in the order returned by the control model. Index zero
means emitted slot zero, not the first consumed slot: `openaimodel` consumes
these lists from the end with `pop()`. No architecture-specific weight ordering
is inferred. Missing streams retain earlier weights unless
`inherit_missing=False`, which first resets all streams to unit weights.
Strength never inherits. Each slot is scaled independently, even when slots
share a tensor, before adding the previous control's residuals.

An empty schedule preserves the existing fixed-strength arithmetic. Copies keep
immutable configuration but require their own `pre_run`. Cleanup drops converted
timesteps, so a later run can use another sampling schedule.

## This is a residual scheduling slice, not full Advanced-ControlNet parity

- Effect masks and timestep masks are not implemented. They need resizing and
  broadcasting at each actual injection representation; a source or concat mask
  must not be treated as an effect mask.
- Latent keyframes and per-latent strengths are not implemented. Window alignment
  needs explicit global latent indexes, full latent length, and conditioning-batch
  layout from the context-window owner. Local batch position cannot identify a
  frame after reordering or overlapping windows. This schedule applies the same
  scalar weights to every sample and does not attempt that mapping.
- Guaranteed-step holds, interpolation, conditional/unconditional overrides,
  universal weight conversion, and attention-patch control families are not
  implemented. This slice follows the reference's zero-hold, stepwise selection
  semantics, not its default one-step guarantee.

`tests-unit/controlnet_keyframes_test.py` runs asymmetric CPU convolution
residuals through both public `get_control` paths. It checks exact starts and
range ends, inheritance/reset, different weights on aliased slots, stacked
controls, repeated and backwards calls, cleanup/reinitialization, and invalid
weight counts. Expected convolution values are calculated independently. These
are real tensor composition checks, not checkpoint generation or image-quality
validation. They require only ordinary installed library dependencies, with no
custom node, Rust runtime, or private allocator build.
