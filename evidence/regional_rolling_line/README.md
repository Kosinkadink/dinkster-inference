# Regional conditioning on the composed rolling line

The regional delta 9114db18..1d9a5a9b of `regional-conditioning-2374`, brought onto
c6d0642dd6f3d779bf69f75fe1cd2e081d99dc7e as a new branch, with CPU checks through the
ordinary sampling call. No GPU was used. Nothing is merged.

## The branch

`regional-conditioning-rolling-2374` at 43528b53a7743b05eade67c64b07f053658352a4, three
commits on c6d0642dd6f3d779bf69f75fe1cd2e081d99dc7e:

| Commit | Content of |
| --- | --- |
| dc9fa59d1654e06d5f47b0d80318992e5b6b47e5 | efc3c862: masks on latent streams, evaluations that change nothing are not run |
| f456d7bc3059035773717a25580f4ce86f765d5b | 6638f178: per-frame region weights, refusal of frame counts that name no frame |
| 43528b53a7743b05eade67c64b07f053658352a4 | 1d9a5a9b: a frame strength reaches every element of its frame exactly |

`dinkster_inference/regional_conditioning.py` and `tests-unit/regional_conditioning_test.py`
are byte for byte those of 1d9a5a9b. One conflict, in `tools/library_files.txt`, where both
sides add list entries; the regional entries were kept beside the line's own.

The other branches are untouched.

## No latent-boundary prerequisite is missing

On 9114db18 the delta sat on the change that passes packed latent shapes with each sampling
call instead of storing them on the model (442bd07f, 72bab2ee). The rolling line does not
have that change, and the delta does not need it: the line's `process_conds` already
receives `latent_shapes` from the sampling call, and that argument is all the regional code
reads. Nothing of 442bd07f or 72bab2ee was brought along, so the line's sampler keeps its
own handling of packed latents.

## What the delta touches outside its own two files

| File | Change |
| --- | --- |
| `samplers.py` | 9 lines added, 1 changed: masks are resolved before the sampler's own mask handling; evaluations without weight are dropped; evaluations with equal model inputs run once and their prediction is shared; `CondBatch` gains a `shared` field that defaults to nothing |
| `context_windows.py` | 2 lines added: a region's stream masks are cut to each window |
| `model_base.py` | 8 lines added: `latent_frame_starts` on the base model and on MiniMax H3 |
| `ci.yml`, `tools/fork_differences.txt`, `tools/library_files.txt` | the test file, two fork notes, two list entries |

No line of the line's sampler, control or adapter code is removed.

## The line's own tests are unchanged

`cpu_test_lists.txt`, Windows CPU, base against candidate:

- The pytest list of `ci.yml`: 1382 passed on the base, 1426 on the candidate; the 44 more
  are the regional tests. The same 44 IDs fail or error on both (21 failed, 23 errors),
  none on one side only.
- One file at a time, identical on both: `sampler_batch_inputs_test.py` 25,
  `hook_bypass_test.py` 89, `bypass_loader_test.py` 12, `hook_schedule_test.py` 6,
  `configuration_hooks_test.py` 22, `controlnet_keyframes_test.py` 15,
  `strength_schedule_test.py` 2, `qwen_diffsynth_control_test.py` 9,
  `zimage_conditioning_control_test.py` 18 passed.
- `tools/check_library_files.py`, `tools/check_dependencies.py` and ruff pass.

## Regions through the ordinary sampling call

`regional_ordinary_cpu.py` builds conditioning with `regions_over_base` and samples with
`CFGGuider.sample` and the euler sampler, 8 steps at CFG 2, on a video latent of 6 frames
(21 source frames). It runs every case on the patcher a CPU caller is given, where hooks
patch weights, and on the dynamic patcher built directly, where hooks run as bypass
adapters. The reference is float64 weight math with blend weights worked out from each
case's description. `summary.txt` has every row.

**46 of 46 checks pass, 23 on each patcher.** Largest difference from the reference
9.7e-07; the regions change the output by 1.8 to 3.1.

| Group | Cases | What is checked beyond the reference |
| --- | --- | --- |
| Regional strengths | two masked regions with a LoRA each, one at region strength 0.6; fractional masks that overlap above full coverage, one region with its own prompt; one weight per latent frame; one weight per source frame with a mask; a LoRA whose strength curve is off, then on | evaluations of the positive conditioning per step are the expected count: 3, 3, 2, 3, and 1 while the curve is off, 2 once it is on |
| Window slices | three of the strength cases and the two-stack case through overlapping windows `[0-3], [2-5]` and strided windows `[0,2,4], [1,3,5]` | every model call has a window's frames (plus the frame before it for a window that does not start the latent); all 8 runs per patcher are bit-identical to the sampling of the whole latent |
| No-op | a region whose LoRA is at strength 0; a region whose frame weights are all 0; a region at region strength 0 | bit-identical to sampling without regions, and no model evaluation beyond the base's |
| Repeated adapters and order | stacks A,B and B,A in two regions, and exchanged; one LoRA twice in a stack; one hook group on two regions | on the dynamic patcher every model call runs its adapters with the declared multipliers in the declared order, the same on every layer; one hook group on two regions is one evaluation |
| Repeated sampling | the two-stack case sampled twice from one guider and conditioning | the second sampling is bit-identical to the first and makes the same model calls |

After every sampling the model's weights are those it started with, no layer keeps a
replaced forward, and on the dynamic patcher no layer has adapters selected.

Exchanging the two regions' stack orders changes the output by 9.5e-07 (ordinary patcher)
and 7.2e-07 (dynamic patcher): not bit-identical, as expected of adapters applied one after
another in declared order.

### The checks fail when the behavior is broken

Each mutation replaces one function for the whole run:

| Mutation | Checks that fail, on each patcher |
| --- | --- |
| evaluations without weight are run | the two no-op cases with zero weight |
| no evaluation serves another | the off-then-on curve, the zero-strength LoRA, one hook group on two regions |
| a region keeps the whole latent's mask inside a window | the first windowed sampling raises |
| frame weights are applied from the last frame | both frame-weight cases and their four windowed runs |
| stacks are declared in the other order (dynamic patcher only) | one LoRA twice in a stack, one hook group on two regions |

The ordinary patcher merges a stack into the weights, where only its sum shows, so the last
mutation is run where adapters run one after another.

## Not in the requested range

The range ends at 1d9a5a9b. Five later commits of `regional-conditioning-2374` are not on
this branch:

| Commit | What it does |
| --- | --- |
| 2a7afec9 | a strength curve holds its first value before its first point (here the multiplier is 1 there) |
| 22be070d, 55aa0368, 127df228 | a region's frames are told as source or latent frames; the frame space is kept as internal metadata |
| d27ec49b | fractional shares survive a binary or integer mask |

The last one fixes a defect this branch has: frame strengths `[0.25, 0.5, 1.0]` combined
with a boolean mask give weights `[1, 1, 1]`, and with an integer mask `[0, 0, 1]`. With a
float mask they are kept.

The five apply on top of 43528b53 without conflict (checked on a local detached copy, not
pushed): the regional module is then that of `regional-conditioning-integration-2374`
9290fca0de850a804b107bbbea90c8d6245f4c54, the regional tests give 61 passed, and
`regional_ordinary_cpu.py` passes.

c6d0642d is an ancestor of 253d619c, 134 commits behind it.
`regional-conditioning-integration-2374` already carries this delta and the five later
commits on 253d619c.

## Not covered

- GPU, a real model, more than one device.
- A packed two-stream latent through the ordinary call. The regional tests cover packed
  streams through `process_conds` and `calc_cond_batch`.
- CFG 1, where the negative is not evaluated.

## Files

- `regional_ordinary_cpu.py`: the harness. `results.json`, `summary.txt`: its run with
  `--mutations` on 43528b53.
- `cpu_test_lists_rolling.ps1`, `cpu_test_lists.txt`: the test lists on base and candidate.
