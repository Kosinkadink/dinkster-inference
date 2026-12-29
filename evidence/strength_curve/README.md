# A strength curve read at the sigma of every model call

For the new Apply LoRA: a scalar strength curve that is a function of the sigma of the model
call alone, read with the shared evaluator's `control` policy. CPU only. Nothing is merged.

## The branch

`apply-lora-strength-curve-2374` at a9c597dc518d076a12f8798ae94b0acd690c2329, two commits on
`regional-conditioning-rolling-2374` 43528b53a7743b05eade67c64b07f053658352a4. Together they
add `dinkster_inference/strength_curve.py` and `tests-unit/strength_curve_test.py` and list
both in `tools/library_files.txt` and the test in `ci.yml`. Nothing else differs from
43528b53: no line of `hooks.py`, `strength_schedule.py`, `hook_bypass.py`,
`regional_conditioning.py`, the patchers, the sampler or ControlNet.

The first commit, 2257949b0818c9114c84c2450d82a88b0e611427, had the curve in the regional
module. That module is loaded while the hooks module is still loading, and a class that
subclasses `HookKeyframeGroup` there made `import dinkster_inference.hooks` fail whenever it
was the first import. The test list did not show it, because other modules are imported
first there; the hook test files run one at a time did. The second commit moves the curve to
a module nothing loads on the way to the hooks module. **Compose a9c597dc, not 2257949b.**

On `regional-conditioning-integration-2374` 9290fca0de850a804b107bbbea90c8d6245f4c54 and
`regional-conditioning-2374` 127df228c96334c8fbf75b36ca84a072f5d77cef the two commits apply
with conflicts in the lists only (`tools/library_files.txt`, and `ci.yml` on 127df228).
Not tested there.

## What it is

`strength_curve.StrengthCurve(points)` takes `(percent, multiplier)` points and is put
on hooks where a `HookKeyframeGroup` goes (`HookGroup.set_keyframes_on_hooks`).

- A hook's strength at a model call is its signed base strength times the curve's multiplier
  at that call's sigma, whatever calls came before.
- Each point holds from its percent on, the start included. The first point holds from
  percent 0. Of points at one percent the last given applies. Nothing is interpolated.
- No step is guaranteed and no position is kept between calls. A sampler that returns to a
  higher sigma gets that sigma's multiplier again.
- Above the sigma of percent 0 the multiplier is 1, which is what the `control` policy gives
  a control read from the same points.
- One scalar per hook. No per-stream rows, no per-frame gain, no mask.

It is a subclass of `HookKeyframeGroup` that overrides how the current value is selected, so
everything that handles a hook's keyframes (job-local clones, percent to sigma conversion,
reset, the patchers) handles it unchanged. `HookKeyframeGroup` itself, its cursor and its
guaranteed steps are not touched.

### Why the curve reports changes itself

`evaluate_schedule(..., policy='control')` always returns `changed=False`. A patcher puts a
hook's strength on the model again only when told the strength changed: the ordinary patcher
drops its cached patched weights, the dynamic patcher re-applies its bypass adapters. So the
curve compares the multiplier it selects with the one in effect and reports the difference,
also when the sigma went up. The dynamic patcher's converted adapter matrices do not depend
on strength and are reused.

## Results

`strength_curve_cpu.py` puts one LoRA hook on both conditionings and samples with
`CFGGuider.sample`, on the patcher a CPU caller is given (hooks patch weights) and on the
dynamic patcher built directly (hooks run as bypass adapters). Expected multipliers are
worked out in the harness from the points alone. The reference is the library's sampler
function driven by float64 weight math with the LoRA merged at base times multiplier at
every call. `summary.txt` has every row.

**18 of 18 checks pass, 9 on each patcher.** Largest difference from the reference 2.8e-06.

| Case | Model calls | What it shows |
| --- | --- | --- |
| The 10, 4, 9 case: points at sigma 1.0, 0.8, 0.5 with multipliers 2, 3, 7, base 0.1, euler calls at 1.0, 0.4, 0.9 | 3, one above an earlier sigma | adapter multipliers 0.2, 0.7, 0.2. The same points as imported keyframes give 0.2, 0.7, 0.7. The two references differ by 3.5 |
| Repeated sigma: euler calls at 1.0, 0.6, 0.6, 0.3 | 4, one repeating the sigma before | multipliers 0.8, 0.28, 0.28, -0.48; both readings agree |
| Real heunpp2, 8 steps, a point in the middle of every step interval | 21, six above an earlier sigma, one repeat | the multiplier is base times the curve at the call's sigma at all 21 calls; the two readings differ at 6 calls and their references by 0.057 |
| Signed base: the same with base -0.8 | 21 | multipliers -0.8, -0.28, -0.72, -0.28, -0.72, 0.32, ...; references of the two readings differ by 0.085 |
| First point after percent 0: points at 31% and 69%, heunpp2 | 21 | the first point's multiplier from the first call on |
| Old hook control: the first four cases with the same points as imported keyframes | as above | multipliers are those of a cursor that never moves back (the curve's value at the lowest sigma so far), and the output matches the reference of that reading |

On the dynamic patcher, in every case:

- the adapters' multiplier read at each model call equals the expected one, including the
  calls above an earlier sigma;
- the LoRA's six matrices are converted 6 times in the whole sampling, once each, however
  often the strength changes;
- the dynamic patcher is kept, the weights are unchanged afterwards and no adapters stay
  selected.

On the ordinary patcher the multiplier is not observable; the output matches the reference
of the curve reading, which differs from the other reading's by the amounts above.

### Old hook behavior is unchanged

- The 8 old-behavior outputs (4 cases, 2 patchers) are bit-identical between this branch and
  its base 43528b53, where the harness runs with `--outputs-only`.
- The pytest list of `ci.yml` on Windows CPU (`cpu_test_lists.txt`): 1426 passed on the base,
  1428 on this branch, the same 44 IDs failing or erroring on both.
- Each in a process of its own, with the counts they have on the base:
  `sampler_batch_inputs_test.py` 25, `hook_bypass_test.py` 89, `bypass_loader_test.py` 12,
  `hook_schedule_test.py` 6, `configuration_hooks_test.py` 22,
  `controlnet_keyframes_test.py` 15, `strength_schedule_test.py` 2,
  `regional_conditioning_test.py` 44.
- `import dinkster_inference.hooks`, `strength_curve`, `regional_conditioning`, `samplers`
  and `model_base` each work as the first import of a process.
- The regional harness of `../regional_rolling_line` with `StrengthCurve` in place of
  `curve_keyframes`: 46 of 46 checks pass.

### The checks fail when the behavior is broken

| Mutation | Curve checks that fail, on each patcher |
| --- | --- |
| the multiplier is selected but no change is told, as the control policy reports | 5 of 5 |
| the curve keeps the cursor of imported keyframes | 4 of 5 (all but the repeated-sigma case, where the readings agree) |
| the first point is not held from percent 0 | 1 of 5, its own case |

### Committed tests

Two tests in `tests-unit/strength_curve_test.py`, which imports the curve's module first:

- the 10, 4, 9 shape with a repeated sigma on a hook with base -0.5: strengths and reported
  changes of the curve, the strengths of imported keyframes on the same points, the first
  point held from percent 0, the last of two points at one percent, and refusal of a point
  that is not finite;
- a bypass adapter on the dynamic patcher follows the curve down, back up and through a
  repeated sigma against weight math, on the two matrices converted at the first call.

Each fails under the mutations that concern it: no change told (both), first point not
extended (the first), cursor kept (both), a clone that returns imported keyframes (both).

## For the composer

- `regional_conditioning.curve_keyframes` still builds imported keyframes from points. It is
  the old reading of a curve and is left as it was; the new Apply LoRA should use
  `strength_curve.StrengthCurve`.
- Above the sigma of percent 0 the multiplier is 1, not the first point's. This is the
  agreed constraint shared with controls. A sampling whose first sigma is above the model's
  sigma of percent 0 would see it.
- CLIP strength is not part of this change. The curve keeps `keyframes`, which is what the
  scheduled text encoding reads, but that path was not run.
- A region's blend share and a hook's curve are separate: when a curve reaches 0 on a region
  that uses the base prompt, the region shares the base's evaluation, as with imported
  keyframes.

## Not covered

GPU, a real model, more than one device, context windows together with a curve, model-carried
hooks (the hook sits on the conditionings here), CFG 1.

## Files

- `strength_curve_cpu.py`: the harness. It uses the fixtures of
  `../regional_rolling_line/regional_ordinary_cpu.py`, a copy of which is beside it.
- `results.json`, `summary.txt`: the run with `--mutations` on a9c597dc.
- `old_behavior_base_summary.txt`: the `--outputs-only` run on 43528b53.
- `cpu_test_lists.txt`: the test lists.
