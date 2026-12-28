# Scheduled bypass LoRA hooks when both conditionings share one model call

When the sampler puts the positive and the negative conditioning in one model call of
batch size two, a scheduled LoRA weight hook on the dynamic patcher gives the result of
plain merged weights at the scheduled strength for both conditionings. When the two
conditionings carry different schedules the sampler gives each its own call, each call
runs at its own strength, and nothing carries over from one call to the next.

The earlier passes on MiniMax H3 could not show the first case. H3 never shares a model
call between conditionings, so this check uses a small model that does, on CPU, through
the sampler's own batching, keyframe preparation and hook application.

## One hook group means one strength per call

`samplers._calc_cond_batch` collects the conditionings of a step in a dictionary keyed
by their `HookGroup` object, and `HookGroup` defines no equality, so the key is the
object itself. It concatenates only conditionings of one key, and applies that group's
hooks once before the model call. The adapters sit on the layers, not on batch
elements. Two consequences follow, and the cases below confirm both:

- Both conditionings share a model call only when they carry the same group object
  (and their conditioning tensors concatenate and the memory fit test passes). They
  then run the same LoRAs at the same strengths by construction.
- Conditionings with different schedules carry different groups, so they never share
  a call. A clone of a group is another object and also gets its own call.

A model call with both conditionings at different strengths of one LoRA therefore
cannot occur. Different schedules inside one shared call exist only as several LoRAs
in the one group, each with its own schedule (case `shared-group-two-loras`).

## Cases

Eight steps, CFG 2, a three-layer model (two parallel linear layers, tanh, a linear
output layer) built from `ops.manual_cast.Linear`, LoRAs on all three weights at model
strength 0.8, on `ModelPatcherDynamic`. Schedule S1 is 1.0, then 0.35 from 30 percent,
then -0.6 from 70 percent. Schedule S2 is 0.0, then 0.9 from 45 percent, then 0.25 from
80 percent.

| Case | Positive | Negative | Model calls | Batch |
| --- | --- | --- | --- | --- |
| `shared-group` | group G: LoRA A on S1 | the same object G | 8 | 2 |
| `shared-group-two-loras` | group G: LoRA A on S1, LoRA B on S2 | the same object G | 8 | 2 |
| `cloned-group-same-schedule` | group G: LoRA A on S1 | `G.clone()` | 16 | 1 |
| `separate-hooks-two-schedules` | LoRA A on S1 | a second hook: LoRA A on S2 | 16 | 1 |
| `cloned-hook-two-schedules` | LoRA A on S1 | clone of that hook with S2 keyframes set | 16 | 1 |
| `positive-only` | LoRA A on S1 | no hooks | 16 | 1 |

The reference does not use hooks, keyframes or the patcher. For every step and each
conditioning it adds `0.8 * strength * alpha / rank * up @ down` to a copy of the
weights, with the strength read from the schedule table by step number, evaluates the
copy at batch size one, and combines the two predictions with CFG 2.

Each case passes when all of these hold:

- the number of model calls, their batch sizes and the conditionings in each call are
  as in the table;
- the adapter multipliers on the layers at the moment of each call are the scheduled
  ones, and a strength of zero leaves no adapter on the layer;
- every step's prediction and the final latent are within 1e-4 of the reference in
  float32 and within 1e-11 in float64;
- afterwards the weights are bit-identical to before, no layer keeps a replaced
  forward, and the patcher holds no hooks or adapter copies.

## Result

All six cases pass in float32 and float64 on each of these library heads, with the same
numbers on all three:

- d972afb08e7e8f24868823bd7ae66a5e4396e8ef (`integrate-configuration-bypass-2374`), folder `d972afb0`
- 165990acda9c74d2cfc79ecc271c2e014531134d (`scheduled-bypass-lora-2374`), folder `165990ac`
- 1d9a5a9b2d87aa99357bdd4e55242c933d54290a (`regional-conditioning-2374`), folder `1d9a5a9b`

| Case | Largest difference, float32 | Largest difference, float64 | Largest change the LoRAs make |
| --- | --- | --- | --- |
| `shared-group` | 2.1e-06 | 3.6e-15 | 3.6 |
| `shared-group-two-loras` | 2.1e-06 | 3.6e-15 | 4.3 |
| `cloned-group-same-schedule` | 1.4e-06 | 2.7e-15 | 3.6 |
| `separate-hooks-two-schedules` | 1.9e-06 | 3.1e-15 | 6.3 |
| `cloned-hook-two-schedules` | 1.9e-06 | 3.1e-15 | 6.3 |
| `positive-only` | 1.9e-06 | 3.1e-15 | 6.3 |

The remaining difference is rounding: the adapter adds the LoRA path to the layer
output, the reference adds the LoRA to the weight. The shared call and the two
separate calls of `cloned-group-same-schedule` differ from each other by 9.5e-07 in
float32 and 2.7e-15 in float64.

## The check can fail

- With keyframe preparation replaced by a function that does nothing, every case
  fails, by 1.5 to 3.3.
- With hook application changed so that adapters already on the layers stay when
  another group is applied, the two cases with different schedules fail by 3.4. The
  other four pass, as they must: their second group has the same strengths or none.
- A reference that gives the LoRA to the positive conditioning only differs from the
  shared call by 3.4, so the comparison tells whether the negative half of the batch
  ran with the LoRA.
- Schedule S2 on the negative conditioning moves the final latent by 0.74 against no
  LoRA on the negative, so the late steps of the two-schedule cases are compared on a
  difference far above the tolerance.

## MiniMax H3 does not share a model call

`MiniMaxH3Payload.can_concat` in `dinkster_inference/model_base.py` returns False for
every pair ("H3 packs one sample per forward, including when CFG branches share their
references"), and the sampler concatenates conditionings only when every model
conditioning agrees. H3 at CFG 2 therefore makes one model call per conditioning
whatever the free memory is, and every earlier H3 pass in the sibling folders ran that
way. `h3_forced_fit_run.log` is a run on d972afb08e7e8f24868823bd7ae66a5e4396e8ef with
`ModelPatcherDynamic.get_free_memory` replaced by a function returning infinity, so
the fit test passes: six steps at CFG 2 still made 12 model calls. The run was stopped
after that count and has no other result.

## Main

`main_65e50087.txt` is the same script on 65e50087914ed42fbd3d9325120263908c3180fe.
There the guider moves a model with hooked conditionings off the dynamic patcher
before sampling. The script's patcher has no static twin to move to, so the first case
stops with the error in that file and no case runs on the dynamic patcher. The two later commits on main up to
ad6198e05b738521590d0d5fa0652df49988d2a4 do not touch `model_patcher.py`,
`samplers.py`, `sampler_helpers.py` or `hooks.py`.

## Running it

```
set CUDA_VISIBLE_DEVICES=-1
set DINKSTER_ACCELERATOR=cpu
set PYTHONPATH=<library checkout>
python hooks_batched_cpu.py <output folder>
```

The script refuses to run when a CUDA device is visible. It writes `results.json`
(per-step differences, call counts, mutation results) and `summary.txt`, and exits
with 1 when any case or control fails. torch 2.16.0+cu132, Windows, zero CUDA devices.

## A transition between equal strengths rebuilds nothing

Case `shared-group-equal-strength-transition` schedules one LoRA with keyframes of
strength 1.0, 1.0 and -0.6 (starts at 0, 30 and 70 percent). The script counts how often
`HookKeyframeGroup.prepare_current_keyframe` reports a change during the sampling, which is
what makes the patcher drop and rebuild a hook group's weights. `shared-group`, with
strengths 1.0, 0.35 and -0.6, is the comparison: two changes.

| library | evaluator `changed` rule | result against reference | changes reported |
| --- | --- | --- | --- |
| 1d9a5a9b2d87aa99357bdd4e55242c933d54290a (`equal_strength_1d9a5a9b`) | a21dd15a89b271ae62b287bb288148e7948523d3: only when the strength changes | 2.1e-06 float32, 3.6e-15 float64 | 1 |
| d972afb0 (`equal_strength_d972afb0`) | ComfyUI's, which 569619a13ffd88157d123ad2fd81119be9bcff03 mirrors | the same | 2 |

Both give the same latents. The second one rebuilds the weights once more at the transition
that changes nothing, and the script reports that case as failed there on the count alone.
The other six cases are unchanged by this addition and pass on both.
