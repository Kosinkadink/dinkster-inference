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
reads. Boundaries are rounded on CPU at compilation for float16, bfloat16,
float32 and float64, matching tensor/scalar comparisons at exact boundaries.
The compiled schedules and dtype lookup are immutable and retain no tensors.
The existing active-range checks are unchanged.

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

## Shared numerical scheduling and effect coordinates

`strength_schedule.compile_schedule(starts, values, guarantees=..., dtype=...)`
accepts descending sigma starts and immutable `StrengthValue` records. Callers
own percentage conversion and layer-weight inheritance. `evaluate_schedule`
requires an explicit `policy`: `control` selects statelessly with unit values
before the first start; `hooks` starts at the first value and honors guarantees.
Hook callers provide the sampling job's `max_sigma` and carry the returned
immutable `ScheduleState` between steps. Repeated sigma does not consume a hold.
Starts before the job's maximum sigma have no guarantee, matching partial-start
hook sampling. Dispatch windows and replicas only after advancing job state;
never store that state on a replica. `HookKeyframeGroup` uses this evaluator with
job-owned state. It resolves partial-start guarantees in the sample-sigma dtype
before compiling eligibility in the current-sigma dtype, then passes an infinite
maximum because those guarantees are already resolved. Equal-strength keyframe
transitions do not invalidate hook patches. Hook strengths and LoRA multipliers
remain scalars; scheduled CLIP encoding still selects explicit keyframes.

For model-wide LoRA schedules, put an ordered `HookGroup` on the patcher with
`patcher.set_attachments("model_hooks", group)` before setting the guider's
conditionings. The guider combines model hooks first, then conditioning-local
hooks, on every role, including negative and caller-defined roles. Existing
hook-reference deduplication still applies. It copies metadata instead of
modifying caller conditionings; sampling clones mutable schedules per job.
Regional masks and the default-conditioning blend remain unchanged. Patcher
clones have separate attachment dictionaries; replace or remove an attachment
on the clone instead of mutating a shared source group.

Dynamic routing validates all roles and ControlNet hook chains before creating
a delegate. Unsupported scheduled bypass raises `ValueError` with the target
weight and capability reason, including convolution, DoRA and weight differences.
A hook that requires static patching cannot silently move other scheduled
adapters onto weight rewriting. Ordinary static patchers, including CPU
patchers, retain weight-patching support. Configuration-only custom hooks retain
their delegate path when the run has no scheduled weight hooks. This carrier is
a library contract; it does not wire a node or change CLIP's `forced_hooks`.

Plain linear LoRAs may target output rows with a `(weight_key, (0, start, length))`
target, including the Qwen Image fused gate/projection aliases. Ordinary bypass
loading and scheduled hooks share `weight_adapter.bypass.parse_bypass_target`.
Scheduled hooks add the adapter on the output's last axis without changing the
base output or other rows. Full and sliced rows stay in their `HookGroup` order,
including constant-strength rows. Non-output offsets, transforms, invalid slice
bounds and mismatched adapter dimensions fail before selecting a delegate.
Combined linear operations and sliced non-plain adapters remain unsupported by
the scheduled path; ordinary CPU weight patching remains available.

`control.set_frame_strengths(values)` supplies one multiplier per original
latent frame. `control.set_effect_mask(mask)` supplies an independent B1HW or
B1THW tensor in original latent coordinates; singleton axes broadcast. These
are core APIs, not additional node inputs. They do not reinterpret `source_mask`.
Frame lookup uses the temporal axis's original indices in
`context_window_mapping`, retaining duplicates, reordering and overlaps. With
no temporal mapping, BCTHW uses T and BCHW uses original batch frames. Spatial
axes are gathered from the same mapping, followed by `cond_areas` in conditioning
chunk order and CFG replication. Ambiguous legacy window metadata is rejected.

Effect inputs multiply only the current control's residual before the previous
control is added. Zero effect preserves previous controls and unit effect
reproduces the unmasked result. Ordinary residual streams resize spatial masks
to each residual resolution with bilinear/trilinear interpolation; temporal
residual compression remains unsupported and is rejected. Qwen and
Z-Image block controls average each padded 2x2 latent patch into its token effect.
Padding follows the checkpoint's patch convention, so unit masks remain unit.
Z-Image still rejects context windows and regions; effect support does not grant
spatial opt-in to any model. Guide suffixes and packed modalities remain rejected.

Interpolation, node-level frame/effect-mask wiring, conditional/unconditional
overrides, universal weight conversion and attention-patch control families are
not implemented. Hook consumer integration and job-state routing belong to the
hook and sampler owners; no spatial LoRA masking is introduced here.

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
Effect masks and per-frame strengths use the separate core APIs above.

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

## Z-Image inference adapter

`controlnet_patches.ZImageControl(model_patch)` wraps the existing
`ZImage_Control` checkpoint model in the same conditioning lifecycle. Set an
optional channel-first inpaint image with `set_inpaint_image`, an optional source
mask with `set_source_mask`, and a channel-first guide (or `None` for inpaint-only
checkpoints) with `set_cond_hint(..., vae=vae)`. Source masks retain Fun node
semantics: invert the incoming mask, neutralize removed inpaint pixels to 0.5,
then encode the inverted mask as a checkpoint channel. No mask supplies a zero
mask channel. No inpaint image supplies neutral pixels. This differs from Qwen's
direct source mask and unit default; neither convention is an effect mask.

The adapter preserves Flux normalization, refiner hooks, the existing 30-block
injection spacing and the checkpoint's broken-refiner path. Its `input` weights
index control layers in forward order; refiner residuals use scalar scheduled
strength. Each evaluation owns its encoded inputs and recurrent state. The first
refiner block resets that state on every forward. Odd spatial sizes use the same
patch padding as the base model. Single source images repeat across all samples
in each CFG chunk, without making callbacks or hints model-global.

`tests-unit/zimage_conditioning_control_test.py` compares real control-block
residuals at schedule boundaries for ordinary, controlled and broken refiners.
It also runs real small NextDiT forwards through `samplers.calc_cond_batch` with
distinct controls and a repeated-control branch, two samples per chunk, reused
options and a subsequent uncontrolled run. Direct forward expectations use the
same batch shapes to keep CPU kernel rounding separate from isolation behavior.

Z-Image checkpoints load through the ordinary ControlNet loader and Apply
ControlNet route, with optional inpaint input and optional guide input. The
existing MODEL_PATCH route and its identities are unchanged. Disk-backed Qwen
and Z-Image controls share the core cached-patcher reload and clone mechanism;
clones retain family-specific source settings and callers wire their chains.
Raw state-dict-only loads have no retained checkpoint path and cannot use that
factory. Context windows and regional conditioning remain unsupported for
Z-Image; it does not advertise spatial-mapping capability. Physical multi-device
placement, real-checkpoint Z-Image quality and managed-CUDA reload behavior are
not established by the CPU tests.

### Other control-style model patches need family-specific adapters

- Wan Uni3C advances a control hidden state across blocks and injects at an image
  token offset. Its rendered-video encoding depends on full temporal geometry.
  A conversion must use global frame mappings rather than resize each window as
  an independent video or repeat the first conditioning chunk into every branch.
- Anima LLLite changes self-attention Q/K/V, cross-attention Q and MLP inputs.
  Its mask also supplies checkpoint input channels. It needs execution-local
  attention and MLP callbacks, not a Qwen-style post-block residual adapter.

Those existing node routes are not migrated by these inference adapters.
