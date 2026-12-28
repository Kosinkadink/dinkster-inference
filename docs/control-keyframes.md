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

## Qwen DiffSynth conditioning controls

`load_controlnet` detects Qwen DiffSynth checkpoints from their block signature
and returns the conditioning control directly. In workflows, put the checkpoint
in the ordinary `controlnet` model folder and use Load ControlNet Model followed
by Apply ControlNet. No MODEL_PATCH conversion node is needed. Apply ControlNet's
optional advanced keyframes configure this shared schedule; leaving them empty
keeps fixed-strength behavior. Its separate `source_mask` input supplies the
checkpoint's extra channels and is not an effect mask. The old DiffSynth model
patch route rejects these checkpoints with a message naming the direct loader;
Qwen 2.1 Fun and Z-Image model-patch routes remain separate.

`controlnet_patches.QwenDiffSynthControl(model_patch, source_mask=None)` adapts a
Qwen blockwise DiffSynth checkpoint to the ordinary conditioning control chain.
Set its image hint and VAE with `set_cond_hint`, then use the same `pre_run`,
`get_control`, and cleanup lifecycle as other controls. Its `input` weights index
the checkpoint's control blocks in forward order; `middle` and `output` have no
slots. Fixed strength retains the original block formula and checkpoint keys.

The adapter returns preceding residual controls unchanged and appends its block
callback to this evaluation's transformer options. Each callback owns its encoded
hint and resolved strengths. It installs no model-global callback and retains no
encoded hint on the control or checkpoint. Two controls compose in conditioning
chain order, including when both schedules are active. Encoding runs per
evaluation; this trades repeated VAE work for explicit temporary-state ownership.

The optional source mask supplies additional checkpoint input channels. It does
not suppress residuals outside the mask. Omission supplies unit mask channels.
Effect masks and per-frame strengths remain unsupported.

Image hints are encoded at full resolution, selected by explicit global spatial
indexes from `context_window_mapping`, then cropped in `cond_areas` chunk order.
`cond_full_shape` describes the pre-region input. Reordered windows and equal-size
regions therefore retain their source coordinates. This consumer supports T=1
image latents only; it rejects guide suffixes, packed multimodal windows and
legacy window metadata without explicit mappings. The window producer must also
permit the adapter: consumer tests alone do not establish end-to-end window
integration. Multi-GPU cloning requires the patcher's ordinary cached factory;
the adapter does not provide a private clone fallback.

`tests-unit/qwen_diffsynth_control_test.py` executes tiny real Qwen forwards with
deterministic initialized control weights. It compares fixed strength and stacked
distinct schedules to direct block injection, checks concurrent branch isolation,
global spatial selection, chunk-ordered regions, unchanged tail tokens, and source
mask input channels. Its VAE is a deterministic tensor fixture, not a checkpoint
VAE. These CPU checks do not establish real-checkpoint image quality or GPU and
offloading behavior.

### Other control-style model patches need family-specific adapters

- Z-Image injects at noise-refiner and transformer blocks, carries recurrent
  control state, and builds Flux-normalized control/inpaint latent channels.
  Its mask changes checkpoint inputs. A conversion must retain those hooks and
  make the recurrent state local to each evaluation.
- Wan Uni3C advances a control hidden state across blocks and injects at an image
  token offset. Its rendered-video encoding depends on full temporal geometry.
  A conversion must use global frame mappings rather than resize each window as
  an independent video or repeat the first conditioning chunk into every branch.
- Anima LLLite changes self-attention Q/K/V, cross-attention Q and MLP inputs.
  Its mask also supplies checkpoint input channels. It needs execution-local
  attention and MLP callbacks, not a Qwen-style post-block residual adapter.

Those existing node routes are not migrated by this Qwen library slice.
