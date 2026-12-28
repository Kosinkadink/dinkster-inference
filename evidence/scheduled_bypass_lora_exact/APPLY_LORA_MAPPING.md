# Apply LoRA on the Python path: what the scheduled bypass candidate runs and what the backend lacks

The candidate (165990acda9c74d2cfc79ecc271c2e014531134d, draft pull request 472) already
runs both forms the Apply LoRA design needs, bit for bit against a reference without
hook code: LoRAs scheduled on the whole model, and regional LoRAs whose separate
predictions the sampler blends once per model evaluation. Neither form needs a hook
node in the graph. Seven backend contracts are missing before a node can rely on them.

The design is the [Shared strength schedules proposal](https://ampcode.com/artifacts/shared-strength-schedules-e11aa390-bd41-43e2-b2ee-096775bf0071?version=6)
of comfy-vibe-station issue 2720, as carried into section 5 of the Python inference
migration plan. This note maps it onto the library as it is, names each missing
contract with the code it touches, and lists the nodes the design overlaps. It proposes
no node change. Each statement says whether it was run or read; the runs are in
`README.md` beside this file (`run13` to `run15`, `regional_blend_rule.txt`).

## How each design element runs today

| Design element | Library today | Status |
| --- | --- | --- |
| Constant LoRA merged into the model | `sd.load_lora_for_models`: weight patches on a clone | unchanged, not measured here |
| LoRA scheduled on the whole model | one hook group on every conditioning; on the dynamic patcher the candidate runs it as forward adapters with no reload | run: equal to the reference for five schedules, `euler` and `res_multistep`, CFG 1 and 2 (`run1`, `run7`, `run9` to `run12`) |
| Ordered stack of LoRAs | hooks of one group apply in group order; each adds its path to the layer output | run: two LoRAs on every call equal the reference in both orders, also with one of them scheduled |
| Regional LoRA, separate predictions blended by mask | a masked conditioning with its own hook group (`hooks.set_conds_props`) beside the base prompt as default conditioning (`hooks.set_default_conds_and_combine`); `samplers._calc_cond_batch` runs one model call per hook group and blends by mask | run: equal to the reference for one region, a soft region with a schedule, and two regions |
| Global LoRA shared by all regional branches | the shared hooks first on every conditioning, the region's hooks added after | run: equal to the reference, also with the shared LoRA scheduled |
| Text encoder LoRA at encode time | `CLIP.encode_from_tokens_scheduled` with hooks on the text encoder patcher | read only |
| Strength curve | `HookKeyframe` points on denoise percent, converted to sigma, held | run for step curves; see the shared semantics below |

The sampler's blend is the rule the design proposes, checked on CPU with a model that
returns a constant per prompt (`regional_blend_rule.py`): where the masks sum to less
than one the default conditioning takes the remainder, where they sum to more the
weights are normalized, and two full regions contribute equally. The mask weights the
prediction only; the adapter gain stays a scalar per model call.

## Missing backend contracts

1. **A model cannot carry a schedule.** Hooks reach sampling only through
   `cond['hooks']` (`sampler_helpers.prepare_model_patcher`, `_calc_cond_batch`). A
   hook group set on the model patcher alone (`forced_hooks`) is ignored without an
   error: the run equals the run without a LoRA (run, `hook-on-model-only`). Needed:
   the MODEL carries an ordered list of LoRA bindings, and the guider puts them, as one
   hook group, on every conditioning before it decides between the dynamic patcher and
   the static delegate. One group object for all conditionings keeps them in one batch
   and keeps one device copy per LoRA. The place is `CFGGuider.inner_set_conds`, a
   generated file, so it is a fork difference owned with the routing decision.
2. **Regional masks have no coordinates on packed latents.** The sampler resolves a
   conditioning mask against the packed latent (`process_conds` passes
   `noise.shape[2:]`). With two streams, as H3 video plus audio, an image mask
   `[1, H, W]` and a latent mask `[T, H, W]` both raise `IndexError`; only a mask of one
   weight per packed element resolves (run on CPU, `regional_mask_shapes.py`). The GPU
   runs here build their masks in packed coordinates in the harness. With one video
   stream an image mask broadcasts over time and a `[T, H, W]` mask works, but a mask at
   source frame count has no mapping to latent frames. Needed: masks in original image
   and frame coordinates, mapped per stream by the model family, and a stated rule for
   streams the mask does not describe (here the audio followed the base prompt).
3. **The blend rule holds only when the base prompt is the default conditioning.**
   Combined as an ordinary conditioning, the base keeps weight one under the region: a
   region at 0.25 gets 0.2 of the result and a full region gets half (run on CPU).
   Without any base prompt the area outside the mask is a zero prediction. Needed: the
   regional form always emits the base as default, and existing conditioning graphs
   keep their meaning.
4. **Unsupported LoRA kinds fall back for the whole run.** The adapter path covers a
   plain LoRA on a linear layer (`hook_bypass.patch_reason`). Anything else, such as a
   convolution layer, DoRA or a weight difference, sends the whole guider to the static
   delegate, where every strength change rewrites weights (read). The design asks for
   an explicit report instead. This is the admission decision the patcher owner holds.
5. **The static bypass loader does not stack.** `sd.load_bypass_lora_for_models`
   stores its forward hooks under one injection key, so a second bypass LoRA replaces
   the first: applied twice it gives the latent of the second LoRA alone, bit for bit
   (run, `static-bypass-A-then-B`). A stack in bypass mode has to go through
   the same ordered binding list as scheduled rows, with a constant strength.
6. **A region has no cost contract.** Every distinct hook group is its own model call
   and calls with different groups are never batched: one region doubles the step time
   and two regions that leave the audio to the base prompt triple it (16.05 s and
   24.44 s against 7.66 s, `run14`). A region whose mask is zero, or whose LoRA is at
   strength zero on a step, still costs a full call (run). Device
   copies of the LoRA matrices are kept per hook object until the sampling run ends, so
   a LoRA used by several conditionings should be one hook, as the shared LoRA is here.
   Those copies are not part of the model's accounted memory.
7. **Schedule state is shared by reference on the candidate.** At 165990ac the keyframe
   cursor lives on the hook's keyframe group, which every clone of the hook shares. The
   patcher owner's cedff0ea8eee1adec29b8ff5692db2ac647b9c65 clones it per sampling job
   and evaluates through `strength_schedule.evaluate_schedule` (read, not run here).

Two properties a later contract has to keep:

- **Stack order reaches the result.** The same two LoRAs in the other order give
  another latent (relative difference 0.027 for the video in `run14`, 0.36 at CFG 2 in
  `run15`), although each order equals its own reference. A LoRA's path does not
  read the base output, so the two orders are the same sum added in another order; the
  compute precision rounds them differently and the model amplifies it (read from the
  code, not isolated by a run). Order is part
  of the saved graph, and another backend or a merged form will not match bit for bit.
- **The reference and the hook code share `adapter.h()` and the sampler's blend.** What
  the reference fixes independently is which LoRA acts on which conditioning at which
  model call at which strength.

Not run anywhere yet: context windows, multi-GPU clones, a model call that carries two
conditionings, a scheduled text encoder LoRA, a trained LoRA, convolution or DoRA
adapters, the composed head cedff0ea.

## Shared strength semantics with ControlNet

The ControlNet owner holds the shared evaluator (`strength_schedule.py`, frozen at
a21dd15a89b271ae62b287bb288148e7948523d3). The LoRA side has no evaluator of its own:
a LoRA takes one scalar per model call, hook strength times keyframe strength, and at
zero no adapter is on the layers. One curve gives the two effects different results in
four places today (the first three read, the fourth run):

| Case | LoRA (policy `hooks`) | ControlNet (policy `control`) |
| --- | --- | --- |
| Before the first point | the first value | 1 |
| Minimum uses | hook nodes give the first keyframe one guaranteed step | none |
| End of a range | a zero keyframe takes effect at its exact start, so the end is exclusive, unless an earlier keyframe's minimum uses postpone it | start and end are both inclusive |
| A model call above a sigma already passed | the cursor never moves back, so the later value stays | the value for that sigma |

The last row was found by the ControlNet owner and is reproduced in
`../hook_schedule_sampler_semantics` (`schedule_rewind_probe.py`): of 33 samplers driven,
6 return to a higher sigma, and in `heunpp2` the two readings of one curve differ at 6
of 21 model calls.

Agreed with the ControlNet owner as numerical constraints for a new, explicit curve
mode. No node design or wiring is approved by this, and imported hook nodes and the
existing start and end inputs keep their behavior:

- A curve is a pure function of the sigma of the model call: points on denoise
  percent compiled to sigma starts, start inclusive, held until the next start, no
  minimum uses. The sigma is the actual one of the call, not a step number. Of equal
  starts the last one in caller order applies.
- A new curve gets its first point extended back to percent 0. That removes the
  difference before the first point for calls inside the curve's range only. A call
  above the sigma of percent 0 still gets 1 from the `control` policy.
- **A new LoRA curve must be evaluated statelessly, with the `control` policy.** Feeding
  it through `HookKeyframesFromCurve` and `HookKeyframeGroup` keeps the cursor and
  differs wherever a sampler returns to a higher sigma. The candidates measured here
  schedule LoRAs through `HookKeyframeGroup`, so they implement the imported hook
  behavior, not this mode. The stateless LoRA path is not written.
- Gain is base strength times curve value, signed, at the actual sigma of every model
  call, sampler substeps included, with one percent to sigma conversion and one
  boundary dtype for both consumers. The evaluator accepts finite negative values; a
  node widget with minimum 0 is not a backend limit. ControlNet keeps its per-layer
  gain, base to the layer exponent times curve times layer weight.
- A LoRA takes one scalar: no per-frame adapter gain and no effect mask. Frame and
  region limits for a LoRA go through regional conditioning, which blends separate
  predictions. A control effect mask multiplies one control's residual. Checkpoint
  source masks are a third thing. The three share coordinates only through an explicit
  mapping, never by tensor shape.

Answers to the three questions:

- Apply ControlNet's backend can take the curve's step points for scalar strength,
  through a node adapter that turns points into control keyframe records. The curve
  cannot carry the per-stream weights its keyframe rows have, so it does not replace
  the rows.
- No linear interpolation exists or is planned in the evaluator. A ramp linear in
  denoise percent needs an extension that keeps percent coordinates; interpolating
  between sigma starts is not linear in percent.
- Control effect masks do not handle packed latents with several streams. They take
  masks in original latent coordinates for one modality and reject packed masks,
  several window mappings and temporal compression. Missing contract 2 above is
  therefore open on the control side as well, and the regional candidate's mask
  coordinates (`regional-conditioning-2374`) cover conditioning masks only.

## Node overlap

Nodes in dinkster-nodes main (7c89f12bafcaab4bf8bca2dd79755fd7e3c50b27) that the one
Apply LoRA operation and the shared strength input would cover. Nothing is changed.

| Today | Covered by |
| --- | --- |
| `LoraLoader`, `LoraLoaderModelOnly` (merge), `LoraLoaderBypass`, `LoraLoaderBypassModelOnly` (static bypass); all through `_apply_lora` | Apply LoRA with model, text encoder or both, mode merge or bypass |
| `dinkster.models.load_lora_model`, `dinkster.models.load_lora_text_encoder`: stacks of file, strength and enabled, merge only | the ordered Apply LoRA stack |
| `dinkster.models.create_hook_lora`, `create_hook_lora_model_only`, Create Hook Model as LoRA and its model-only form | Apply LoRA with a strength curve or a conditioning and mask |
| `dinkster.models.hook_keyframes_from_curve`, `set_hook_keyframes`, `create_hook_keyframe`, `create_hook_keyframes_interpolated`, `create_hook_keyframes_from_floats`, Combine Hooks | the shared strength input |
| Conditioning Branches Set Properties, Set Properties Combine, Set Default Combine (strength, area, mask, hooks, timesteps), Conditioning Pair Combine, `dinkster.models.set_clip_hooks`, `dinkster.models.conditioning_timesteps_range` | the regional form builds exactly these values; they stay for prompts and controls |
| `dinkster.conditioning.control_net_apply_advanced` on branch `feature/2374-qwen-conditioning-control`: a reorderable group of keyframe rows (start percent, strength, inherit, per-stream weights) | the shared strength input; today it is a second editor beside the curve widget of Hook Keyframes from Curve |

Two details the overlap hides:

- The loaders and the hook creators load the same LoRA file under three resident keys
  (`lora-weights`, `bypass-lora-weights`, `lora-hook-weights`), so one file used through
  two node kinds is loaded twice (read).
- `Hook Keyframes from Curve` offers step interpolation only, and the evaluator
  implements no interpolation. A linear ramp is a new contract, not a node option.
