# Hook schedule semantics on the regional candidate: state advances, only a strength change invalidates

Both heads of the regional candidate keep the shared evaluator's hook semantics as they
are at 571e5e2c8adbd194e428d2408618d695d4ec6e6a (`feature/2374-shared-strength-schedule`).
Nothing was reverted and nothing was changed for this check.

- `regional-conditioning-2374` at 127df228c96334c8fbf75b36ca84a072f5d77cef (draft pull request 488)
- `regional-conditioning-integration-2374` at 9290fca0de850a804b107bbbea90c8d6245f4c54

## What is the same file

| File | 571e5e2c | cedff0ea | 127df228 | 9290fca0 |
| --- | --- | --- | --- | --- |
| `dinkster_inference/strength_schedule.py` | reference | identical | identical | identical |
| `dinkster_inference/hooks.py` | ComfyUI's keyframe loop | evaluates through `evaluate_schedule(policy='hooks')` | identical to cedff0ea | identical to cedff0ea |

a21dd15a89b271ae62b287bb288148e7948523d3 ("Invalidate hook schedules only for scalar
changes") is an ancestor of cedff0ea8eee1adec29b8ff5692db2ac647b9c65 and of both heads.
The regional commits touch neither file.

## Keyframe and hold state advance (`hook_group_state_advance_cpu.py`)

`HookKeyframeGroup` of each head against the unmodified loop of 571e5e2c's `hooks.py`,
which keeps its own cursor and counts the uses of the current keyframe. Both get the sigma
of every model call of six samplers, two resumed samplings, a rising sequence and a
back-and-forth one, for ten keyframe schedules: 100 cases, 730 model calls. CPU, Windows,
no CUDA device visible.

| | 127df228 | 9290fca0 |
| --- | --- | --- |
| Calls where the selected keyframe or its strength differs from the unmodified loop | 0 | 0 |
| Changes reported without a strength change | 0 | 0 |
| Strength changes not reported | 0 | 0 |
| Keyframe advances with no change reported | 43 | 43 |
| Changes reported, candidate / unmodified loop | 144 / 171 | 144 / 171 |
| Of the 27 disagreements, with a strength change | 0 | 0 |

So the cursor and the held uses move exactly as the unmodified loop's do, also across a
transition between equal strengths, and a change is reported exactly when the effective
strength differs from the previous call's. The 27 calls where the unmodified loop reports a
change and the candidate does not are transitions between equal strengths.

Three schedules carry the point:

| Schedule | Keyframe advances | Of them without a reported change | Changes reported, candidate / unmodified loop |
| --- | --- | --- | --- |
| `equal_strengths` (1.0, 1.0, 0.5, 0.5) | 27 | 17 | 10 / 19 |
| `equal_strength_hold_postpones_a_change` (1.0; 1.0 held for three uses; 0.5) | 18 | 8 | 10 / 18 |
| `equal_strengths_only` (0.7, 0.7 held twice, 0.7) | 18 | 18 | 0 / 10 |

In the second the keyframe of equal strength has to be entered and held for three uses
before the change to 0.5 may start; the selection matches the unmodified loop at every call,
which it could not if entering it without a reported change left the hold uncounted.

Control: `--mutate` rolls the candidate's schedule state back after every call that reported
no change. 287 calls then select another keyframe than the unmodified loop on each head
(`state_advance_*_mutated.json`).

## What invalidates scalar hook weights (`hooks_batched_cpu.py`)

The patcher rebuilds a hook group's weights when `prepare_current_keyframe` reports a
change. The consumer check runs scheduled LoRA hooks through the sampler's own batching,
keyframe preparation and hook application on a small model and counts those reports.

| Case | 127df228 | 9290fca0 |
| --- | --- | --- |
| `shared-group` (two strength changes) | 2 reported, 2 expected | 2, 2 |
| `shared-group-equal-strength-transition` (1.0, 1.0, -0.6) | 1 reported, 1 expected | 1, 1 |
| All seven cases against merged-weight math, float32 and float64 | PASS | PASS |

d972afb08e7e8f24868823bd7ae66a5e4396e8ef, before the evaluator was used for hook
keyframes, reported 2 for the equal-strength case
(`scheduled-bypass-lora-2374-evidence`, `evidence/scheduled_bypass_lora_batched`).

The script was adapted to read the applied adapters on both layouts of `HookAdapters`
(a list on older heads, a per-module selection on the integration head) and to find the
allocator package under either name. Its checks are unchanged.

## Per-frame region weights are not a LoRA strength

The schedule above is the only strength a LoRA has: one scalar per model call, hook
strength times keyframe strength. A region's `frame_strengths`, and a mask of several
pictures, are a different thing: the share of the region's separately predicted result in
each frame, between 0 and 1, applied by the sampler's blend after the model calls. They
never reach an adapter and never enter `strength_schedule.py` or `hooks.py`. There is no
native per-frame LoRA strength on any head measured here. `evidence/regional_frame_strengths`
measures the blend shares.

## Commands

```
git show 571e5e2c8adbd194e428d2408618d695d4ec6e6a:dinkster_inference/hooks.py > reference_hooks_571e5e2c.py
CUDA_VISIBLE_DEVICES=-1 DINKSTER_ACCELERATOR=cpu PYTHONPATH=<checkout> python hook_group_state_advance_cpu.py reference_hooks_571e5e2c.py [--mutate]
CUDA_VISIBLE_DEVICES=-1 DINKSTER_ACCELERATOR=cpu PYTHONPATH=<checkout> python hooks_batched_cpu.py <output folder>
```

Both ran on Windows with torch 2.16.0+cu132 and no CUDA device visible: 127df228 with
`comfy-aimdo` 0.6.2, 9290fca0 with `dinkster-aimdo` 0.6.2.post2.

## Not covered

- No GPU and no real model. GPU runs of scheduled regional LoRAs are in
  `evidence/regional_conditioning` and `evidence/regional_frame_strengths`, on earlier
  heads of the regional branch.
- The stateless curve mode agreed with the ControlNet owner (policy `control` for a new
  LoRA curve) is not written on any branch; this folder is about imported hook keyframes.
