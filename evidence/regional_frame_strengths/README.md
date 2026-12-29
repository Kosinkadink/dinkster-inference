# Per-frame region weights through regional blending (`run37` to `run41`)

A frame weight here is a region's share of the blend in that frame. It is not a LoRA
strength: a LoRA takes one scalar per model call, and no head has a native per-frame
LoRA strength.

Candidate 1d9a5a9b2d87aa99357bdd4e55242c933d54290a (branch `regional-conditioning-2374`,
two commits on efc3c862df28923ec0198ba6a90d90244f73d6db) lets a region carry one weight
per frame. On MiniMax H3 every video latent frame gets the weight meant for it, whole
and through overlapping and strided context windows, to within 2e-7 of the intended
weight, and audio stays on the base prompt bit for bit. With the region's LoRA
scheduled off then on, the run equals a reference without hook code bit for bit.
Frame weights whose count names no frame of the latent raise before the model runs.

Per-frame control here is the existing blend of separately predicted conditionings: a
region is a conditioning with a weight per latent element, and the base prompt takes
what the weights leave. The candidate has no mask inside one model forward:
`hook_bypass.py` and `weight_adapter/` hold no mask, and a hook adapter takes none.

## What the commits add

- `regions_over_base` accepts `frame_strengths` on a region, alone or with a `mask`
  (one picture, or one picture per frame strength); the two multiply. The sequence is
  accepted as `ControlBase.set_frame_strengths` accepts one: nonempty and finite.
- A frame's weight is the share of the region's prediction in that frame, so it must
  lie between 0 and 1. A stronger LoRA is a higher hook strength, not a higher weight.
- Frame strengths, and a mask of several pictures, are weights for single frames. Their
  count must be the latent's frames or the source's frames. Source-frame weights give
  each latent frame the mean over the source frames the family says it spans
  (`latent_frame_starts`: 1, 4, 4, 4, 4 repeating on MiniMax H3). Any other count
  raises a `ValueError` naming both counts when sampling starts. efc3c862 spread such a
  mask over the latent's span, and let a batch of pictures take the first masks of a
  longer list; both are refused now.
- Scheduled strength is unchanged: a region's LoRA is a hook group whose keyframes
  `HookKeyframeGroup.prepare_current_keyframe` evaluates through
  `strength_schedule.evaluate_schedule(policy='hooks')`. `strength_schedule.py`,
  `hooks.py` and `controlnet.py` are not touched.

## Frame identity (`--plan frames`, `run40` small, `run39` full)

One sampling step, so the result is linear in the blended prediction. With `b` the
result of the plain prompt and `l` the result with the LoRA on the whole prompt, a
region on the same prompt that gives the LoRA weight `w` on a frame must end at
`b + w (l - b)` there. The harness reads `w` back per video latent frame by least
squares and compares it with the intended weight, which it works out from the frame
spans itself. The residual is what one weight per frame does not explain, relative to
the LoRA's effect on that frame.

Four regions, each with the LoRA at strength 1: a ramp per latent frame; a ramp per
source frame; the same on the left half of the picture; and a mask of one picture per
source frame with the left half at that frame's weight. Each runs whole, through
overlapping windows (`standard_static`, length (T + 1) / 2, overlap half of that) and
with a strided window added (`standard_uniform`, stride 2).

| Pass | Latent / source frames | Windows (video latent indices; frame put before) |
| --- | --- | --- |
| `run40` small 320x512 | 7 / 22 | 0-3; 2-5 (1); 3-6 (2); strided 0, 2, 4, 6 |
| `run39` full 480x832 | 17 / 56 | 0-8; 5-13 (4); 8-16 (7); strided 0, 2, ..., 16 |

A frame is held by up to 3 windows in the overlapping layout and up to 4 with the
strided window (`windows_holding_each_frame` in `results.json`).

| Pass | Layout | Largest weight error | Largest residual | Audio equals base | Right half equals base |
| --- | --- | --- | --- | --- | --- |
| `run40` | whole | 1.2e-7 | 7.0e-7 | yes | yes |
| `run40` | overlapping | 5.0e-8 | 1.2e-6 | yes | yes |
| `run40` | strided | 5.8e-8 | 1.6e-6 | yes | yes |
| `run39` | whole | 1.9e-7 | 1.1e-6 | yes | yes |
| `run39` | overlapping | 1.6e-7 | 1.3e-6 | yes | yes |
| `run39` | strided | 1.0e-7 | 1.6e-6 | yes | yes |

Each row is the largest over the four regions; "equals" is bit for bit. The LoRA moves
every frame by 5 to 20 percent of the base result, so a weight on the wrong frame would
show: neighbouring intended weights differ by 0.05 to 0.19. Frame strengths with a
picture mask and the equivalent mask of pictures give the same latent
(`source-strengths-left` and `source-mask-left` have equal digests in every layout).
A sequence one short of the source count, as strengths and as pictures, is refused with
no model call. Both passes: 18 checks, 0 failed (`facts_*.txt`, `summary_*.txt`). The four passes ran on 1d9a5a9b with a clean checkout (`library-head.txt`, `library-status.txt`).

## Scheduled strength with frame weights (`--plan frame-schedule`, `run38` full, `run41` small)

Six `euler` steps. A region on the base prompt declares one weight per source frame (a
ramp in sixteenths) and carries a LoRA whose schedule is off for three steps and on for
three. `hook-*` is the candidate as it runs, `hook-*-every-call` the same with no
evaluation skipped, and `reference-*` a run without hook code in which static bypass
forward hooks are set to the intended strength before every model call. In the run
without windows the reference does not declare frame strengths: the harness builds the
weight of every latent element itself from the frame spans. A weight per packed element
has no frames a window could cut, so the windowed reference declares the same frame
strengths and is independent in the LoRA and the schedule only.

| Pass | Layout | Hook equals reference | Hook equals every-call run | Model calls hook / reference |
| --- | --- | --- | --- | --- |
| `run38` full, 17 latent frames | whole | bit for bit | bit for bit | 9 / 12 |
| `run38` full | windows 0-8, 5-13, 8-16 | bit for bit | bit for bit | 27 / 36 |
| `run41` small, 7 latent frames | whole | bit for bit | bit for bit | 9 / 12 |
| `run41` small | windows 0-3, 2-5, 3-6 | bit for bit | bit for bit | 27 / 36 |

The three steps at strength zero evaluate the prompt once per window instead of twice,
which is the difference in calls. No load, unload or adapter copy is left after a run,
and the plain prompt repeats bit for bit at the end of each pass.

### What the full-size reference found

On 6638f178 the first full-size case differed from its reference by 3.9e-9 relative in
the video latent (`run37-frame-schedule-6638f178-stopped`; stopped after that case). A
frame strength without a picture was resized from one element to the latent's height
and width as a picture is, and bilinear resizing of one element is off by one last
place on 0.6 to 2.3 percent of the elements (measured on CPU at the two latent sizes
and frame counts used here). It does not keep a weight of exactly 1 either, which then
leaves a remainder for the base and costs its model call. 1d9a5a9b expands such a
weight instead; `run38` is the same case on it. A CPU test holds this: full frame
strengths at a size where resizing is inexact must give the LoRA's prediction on every
element and make one model call.

## Unit tests and the CI list

`tests-unit/regional_conditioning_test.py` runs on CPU with a counting model whose LoRA
adds 100 per unit of strength, so a frame shows its weight. 33 new cases:

- 18 on frame identity: six frames with distinct weights, as a video latent, as the
  packed two-stream H3 latent with source-frame weights, and as a batch of pictures;
  whole, through `[[0, 1, 2, 3], [2, 3, 4, 5]]` and through `[[0, 2, 4], [1, 3, 5]]`;
  with and without a picture mask. The LoRA is scheduled to half strength at the
  evaluated sigma, so the case also passes through the shared schedule evaluator.
- 13 refusals, each with no model call: a count that is neither the latent's nor the
  source's (video, packed, batch; as strengths and as a mask of pictures), one strength
  for many frames, strengths for a picture stream without frames, a mask of three
  pictures with six strengths, a value above 1, a NaN, an empty sequence, and a region
  with neither mask nor strengths.
- 2 on exact weights: full frame strengths on a video latent and on a batch of
  pictures, at a size where resizing a mask is inexact, give the LoRA's prediction on
  every element and make one model call.

Nine single-line mutations of the module each failed at least one case (run in the
lane, not kept): a window taking its first frames instead of its own, source weights
spread evenly, the per-frame flag ignored, the batch count unchecked, the source count
unchecked, a mask ignored beside strengths, a mask of several pictures not treated as
per frame, and frame weights resized instead of expanded on a video latent and on a
batch.

The pytest list of the CI workflow with the GPU hidden, on this Windows host
(`cpu_test_lists.txt`; the efc3c862 row is from `evidence/regional_conditioning`):

| Checkout | Passed | Failed | Errors | Skipped |
| --- | --- | --- | --- | --- |
| candidate 1d9a5a9b | 1042 | 16 | 22 | 19 |
| candidate efc3c862 | 1009 | 16 | 22 | 19 |
| parent 9114db18 | 998 | 16 | 22 | 19 |

The 38 failing test IDs are the same on candidate and parent. `ruff`,
`check_library_files.py` and `check_dependencies.py` pass on the candidate, and the
hosted package build of 1d9a5a9b passed.

## Against the control frame-strength contract

Same: what a strength sequence must be, and that an index is an original latent frame
gathered through a window by the window's original indices, repeats and order kept.

Different:

1. A region also accepts one weight per source frame. `control_effect` accepts the
   latent count only.
2. A region's values lie in 0 to 1. A control multiplier is any finite value.
3. A region reads a window's frames from `IndexListContextWindow` itself. A control
   reads `transformer_options['context_window_mapping']`, which nothing on this base
   writes, so on this base a control with frame strengths raises under context windows
   while a region keeps its frames.

## Layouts that are refused or not covered

Refused with a `ValueError`, never applied to every frame alike:

- frame weights whose count is neither the latent's frames nor the source's frames;
- one frame strength for a latent of several frames;
- frame weights for a picture stream without a frame dimension inside a packed latent;
- a batch of pictures (no frame dimension) with a different number of frame weights;
- a mask of N pictures beside M frame strengths, N not 1 or M;
- values outside 0 to 1, non-finite values, an empty sequence;
- a context window that adds frames to the latent other than the causal anchor, such
  as guide frames (read in `drop_unweighted`; not run in these passes).

Not covered:

- A count equal to the latent's frames is taken as latent frames even when the source
  has as many frames; the caller cannot state which it means.
- Frame weights describe the first stream. Audio follows the base prompt; a weight per
  audio frame has no form here.
- Spatial context windows are not on this base, so nothing cuts a region for them.
- Sequential window steps (`sequential_steps` above 0) cut region masks through the
  same `get_resized_cond`; read, not run.
- `_calc_cond_batch_multigpu` was not run.
- Frame identity is measured at one step with CFG 1, where the result is linear in the
  blend. Synthetic LoRA, one model family and checkpoint, Windows, one GPU, `euler`.

## Files

`run*/` hold `chain.txt`, `run.txt`, `results.json`, GPU state before and after, and
the library head and status of each pass. `hooks_exact_gpu.py` is the harness
(`--plan frames --steps 1`, `--plan frame-schedule`), `hooks_exact_chain.ps1` the
launcher that holds the GPU claim, `hooks_frames_facts.py` and `hooks_exact_summary.py`
the summaries.
