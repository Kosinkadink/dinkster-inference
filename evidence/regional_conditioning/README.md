# Regional conditioning on packed and windowed latents (`run19` to `run21`)

Candidate efc3c862df28923ec0198ba6a90d90244f73d6db (branch `regional-conditioning-2374`)
lets a region be a mask in picture and source-frame coordinates, blends it over a base
prompt that is the default conditioning, and does not run evaluations that cannot
change the result. On MiniMax H3 every regional run with scheduled LoRA hooks equals,
bit for bit, the same run with every evaluation made and a reference without hook code,
at CFG 1 and 2. A region of zero weight costs nothing, and a region whose LoRA is at
zero for three of six steps costs 9 model calls instead of 12.

Its parent 9114db18492d31c7b1687ddcc622a7c173f302f1 merges the shared-evaluator hook
head cedff0ea8eee1adec29b8ff5692db2ac647b9c65 with the execution-local latent shapes of
72bab2ee94d7a50c4d2b977741deb3cd109c476e. The candidate adds
`dinkster_inference/regional_conditioning.py`, five lines in `samplers.py`, two in
`context_windows.py`, one method on `BaseModel` and `MiniMaxH3`, and
`tests-unit/regional_conditioning_test.py`. It changes no node and no interface a node
calls. The numbers in the headings below are those of the missing contracts in
`APPLY_LORA_MAPPING.md` on branch `scheduled-bypass-lora-2374-evidence`.

## What the candidate does

**Mask coordinates (2).** `resolve_masks` runs in `process_conds` before the sampler's
own mask handling. A mask is `[H, W]`, `[F, H, W]` or `[batch, F, H, W]`. It describes
the first stream of the latent; every other stream gets weight zero and so follows the
base prompt, which is how audio stays on the base for a visual mask. Height and width
are resized to the stream. A frame count equal to the latent's is taken as latent
frames. Any other frame count is taken as source frames, and each latent frame gets the
mean of the mask over the source frames it spans. The family states those spans in
`latent_frame_starts`: one frame, then the temporal ratio per latent by default, and
the repeating 1, 4, 4, 4, 4 of MiniMax H3. A mask that already holds one weight per
packed element is left alone. `window_masks` cuts the mask per stream for each context
window, by that stream's own window indices.

**Blend rule (3).** `regions_over_base` builds the conditioning: each region is a
conditioning with a mask and optional hooks, and the base is the default conditioning
that takes what the masks leave. Each conditioning is predicted separately and the
predictions are blended by mask once per model evaluation: where the masks sum to less
than one the base takes the rest, and where they sum to more the weights are
normalized. Nothing masks inside one model forward. `curve_keyframes` turns `(percent, multiplier)` points into hook
keyframes: multiplier 1 before the first point, each point held from its percent on
with the start included, no guaranteed step. Strength is the hook's base strength times
the multiplier. Existing keyframe groups, with their explicit holds, are untouched.

**Cost (6).** Two skips in `_calc_cond_batch`, both decided per model evaluation:

- `drop_unweighted` removes an evaluation whose weight is zero on every element of the
  latent or window it would run on.
- `share_evaluations` runs evaluations with equal model inputs once and gives each its
  own weighted share of the one prediction. Two evaluations are equal when they belong
  to the same conditioning list, cover the whole latent, carry equal conditioning and
  the same control, and their hooks act the same on this call, where a weight hook at
  strength zero counts as absent. A region at strength zero is therefore still blended
  with its weight, and other regions are unaffected; only its model call is saved.

`_calc_cond_batch_multigpu` is unchanged, so neither skip applies on that path.

## Passes

One harness, `hooks_exact_gpu.py --plan contracts`, on the RTX 3090
(GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under the exclusive claim, one pass after the
other with the host otherwise idle. MiniMax H3 (the int8 checkpoint, bfloat16 compute),
`euler`, six steps, synthetic LoRAs A and B on 250 linear layers, as in the earlier
passes.

| Pass | CFG | Size | Latent frames | Checks passed, failed |
| --- | --- | --- | --- | --- |
| `run19-contracts-small` | 1 | 320x512, 22 frames | 7 | 21, 0 |
| `run20-contracts` | 1 | 480x832, 56 frames | 17 | 21, 0 |
| `run21-contracts-guidance-small` | 2 | 320x512, 22 frames | 7 | 21, 0 |

Each case runs up to three ways:

- **candidate**: the library as it runs, regions with scheduled LoRA hooks;
- **every evaluation**: the same conditionings with both skips turned off in the harness;
- **reference**: the same masked conditionings without hooks and without skips, the
  LoRAs put on per model call with the library's static bypass forward hooks. Where the
  candidate is given a picture or source-frame mask, the reference is given the packed
  weights, built in the harness without the candidate's mapping.

| Case | What it is |
| --- | --- |
| `zero-A` | region of weight zero with LoRA A |
| `quarter-A-off-on` | region of weight 0.25 on the base prompt, LoRA A off for three steps, then on |
| `shared-A-left-B-off-on` | LoRA A on every conditioning, left-half region adds LoRA B off for three steps, then on |
| `picture-left-A` | left half as a `[1, H, W]` mask at picture size |
| `frames-A` | the first seven source frames as an `[F, h, w]` mask: latent frames 0 and 1 whole, frame 2 at one half |
| `overlap-A-B` | two picture masks that overlap: 0.5 everywhere with A, and 0.75 left, 0.25 right with B |
| `windows-frames-A` | `frames-A` through two context windows per evaluation (length 4 of 7 or 9 of 17, overlap 1); the region lies in the first |

## Results

Model calls and sampling seconds of the whole run (`contracts_table.txt`). In every row
the candidate's final latent is bit-identical to each run it is compared with, and so
are the input and output of every model call both runs make, paired by conditioning
and sigma.

`run20-contracts`, CFG 1, 480x832, 56 frames. Without a LoRA: 6 calls, 47.1 s.

| Case | Candidate | Every evaluation | Reference |
| --- | --- | --- | --- |
| `zero-A` | 6 calls, 47.4 s | 12 calls, 97.8 s | not run; equals the run without a LoRA |
| `quarter-A-off-on` | 9 calls, 72.5 s | 12 calls, 95.5 s | 12 calls, 94.4 s |
| `shared-A-left-B-off-on` | 9 calls, 79.2 s | 12 calls, 104.3 s | 12 calls, 103.0 s |
| `picture-left-A` | 12 calls, 97.9 s | not run | 12 calls, 96.5 s |
| `frames-A` | 12 calls, 97.9 s | not run | 12 calls, 96.6 s |
| `overlap-A-B` | 18 calls, 148.4 s | not run | 18 calls, 147.1 s |
| `windows-frames-A` | 18 calls, 75.0 s | 24 calls, 103.4 s | 24 calls, 102.2 s |

`run21-contracts-guidance-small`, CFG 2, 320x512, 22 frames. Without a LoRA: 12 calls,
46.7 s.

| Case | Candidate | Every evaluation | Reference |
| --- | --- | --- | --- |
| `zero-A` | 12 calls, 46.9 s | 18 calls, 72.5 s | not run; equals the run without a LoRA |
| `quarter-A-off-on` | 15 calls, 59.6 s | 18 calls, 70.9 s | 18 calls, 69.8 s |
| `shared-A-left-B-off-on` | 15 calls, 66.9 s | 18 calls, 79.6 s | 18 calls, 78.4 s |
| `picture-left-A` | 18 calls, 72.7 s | not run | 18 calls, 71.2 s |
| `frames-A` | 18 calls, 72.5 s | not run | 18 calls, 71.2 s |
| `overlap-A-B` | 24 calls, 98.2 s | not run | 24 calls, 96.9 s |
| `windows-frames-A` | 30 calls, 110.5 s | 36 calls, 135.0 s | 36 calls, 133.7 s |

`run19-contracts-small` (CFG 1, small) has the call counts of `run20` and the same
equalities.

- A region of zero weight makes the calls of a plain prompt and gives the latent of the
  run without a LoRA.
- A region whose own LoRA is at zero equals the base it was made from, with or without
  a LoRA shared by all conditionings, and its three steps cost one call each instead of
  two. The result still equals the reference that evaluates it on every step.
- The picture mask gives the latent of the packed left mask of the earlier passes
  (`9992e71e1aef` at the small size, the `hook-left-A` latent of `run13`).
- With context windows the region is evaluated in the window it lies in and skipped in
  the other, on every step.
- A hooked run that makes the calls of its reference takes 1.1 to 1.5 s longer, all of
  it in the first step, where the adapter matrices are copied to the device. Each of
  steps 2 to 6 is within 0.06 s of the reference. One sample per run.
- No load, unload or repatch of the model between model calls in any hooked run; no
  forward hook, hook patch or adapter copy is left on the model after a pass; the run
  without a LoRA repeats bit for bit at the end of each pass.

`summary_*.txt` holds every check, comparison and run of a pass, `facts_*.txt` the
groups of equal latents and the step times.

## Unit tests and the CI list

`tests-unit/regional_conditioning_test.py` runs on CPU with a counting model: 11 cases
over four tests, each with expected values worked out by hand and the exact model
calls. They cover fractional masks that overlap (weights above full coverage are
normalized, below it the base takes the rest), a zero mask beside a live region, a
LoRA region on the base prompt at strength zero and once its LoRA is on, a region with
its own prompt at strength zero (still evaluated), a source-frame mask on a two-stream
packed latent with the H3 frame spans, audio left to the base, a per-element packed
mask passed through unchanged, a region across a window edge through
`IndexListContextHandler` on plain and packed latents, and the curve rule. Ten
single-line mutations of the module each failed at least one of them (run in the lane,
not kept).

The pytest list of the CI workflow, with the GPU hidden, on this Windows host
(`cpu_test_lists.txt`, `cpu_test_lists_regional.ps1`):

| Checkout | Passed | Failed | Errors | Skipped |
| --- | --- | --- | --- | --- |
| candidate efc3c862 | 1009 | 16 | 22 | 19 |
| parent 9114db18 | 998 | 16 | 22 | 19 |

The 38 failing test IDs are the same on both: `upstream_sync_test.py` (22 errors),
`release_test.py` (11), `rewrite_upstream_imports_test.py` (4) and
`mediapipe_import_test.py` (1). The 11 more passes are the new cases. `ruff`,
`check_library_files.py` and `check_dependencies.py` pass on the candidate.

## Zero strength where hooks rewrite weights

The GPU passes apply hooks as forward adapters. When routing sends a conditioning to
the weight-patching patcher instead, the sharing rule still treats a weight hook at
strength zero as absent, so that path must leave the weights unchanged at zero
(`static_zero_strength.py`, CPU, output in `static_zero_strength.txt`):

- Float weights (float32, bfloat16, float16; hook modes MaxSpeed and MinVram): at
  strength zero every weight and the output are bit-identical to the unhooked model,
  also after the hook was on at strength one. Six of six cases.
- Quantized layers (fp8 e4m3fn, int8 tensorwise with and without ConvRot): the
  weight-patching patcher cannot apply a weight hook at any strength. It raises a bare
  `AssertionError` in `ops.py` `set_weight` (`assert inplace_update is False`, the same
  line as ComfyUI d51e0b5). So there is no quantized run on that path for sharing to
  change, and a fallback to it for a quantized checkpoint ends in that assertion.

## Limits

- Sharing is run only with two evaluations per shared prediction. A third changes the
  order in which the sampler adds weighted predictions for an element, which can change
  the last bit of a sum; no run here has three.
- `_calc_cond_batch_multigpu` has neither skip and was not run.
- A mask describes the first stream only. A family whose picture stream is not the
  first, or a mask for audio, has no form here.
- A mask whose frame count equals the latent's is taken as latent frames even when the
  source has as many frames.
- With context windows, a window that adds frames to the latent (a causal anchor is
  handled; other added frames are not) raises a `ValueError` naming the shapes.
- Synthetic LoRAs, one model family and checkpoint, Windows, one GPU, `euler`, CFG 2 at
  the small size only. No `res_multistep`, no trained LoRA, no two conditionings in one
  model call, no ControlNet on a region.
- `hooks_exact_gpu.py` is the harness as it stands after these passes: the `order` plan
  gained a layer trace afterwards, the `contracts` plan is as it ran.
