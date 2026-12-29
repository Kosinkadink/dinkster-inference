# A strength curve keeps its first multiplier above the sigma of position 0

A sampler that starts or returns above the sigma of position 0 no longer turns on a LoRA
whose curve starts at zero. CPU only, on Windows. Nothing is merged or published.

## The change

dinkster-inference `apply-lora-strength-curve-hold-2374` at
f6b6145d4788453caa45bcd85ae05bb955085880, one commit on
eee7510a82694374e79f53dbbd682ca06d97e7f6, which keeps that head's fixture fix. Two files:
`dinkster_inference/strength_curve.py` and `tests-unit/strength_curve_test.py`.

| Model call | Before | f6b6145d |
| --- | --- | --- |
| above the sigma of position 0 | multiplier 1, whatever the points say | the multiplier of position 0: the last point given at the first position |
| a curve without points | 1 | 1 |
| at or below the sigma of position 0 | the multiplier of the call's sigma | unchanged |
| a return to a higher sigma at or below that of position 0 | that sigma's multiplier again | unchanged |

The shared evaluator selects no point above the first start, and a control read from the
same points is still 1 there. `StrengthCurve` alone now falls back to its first point.
`strength_schedule.py`, `hooks.py`, `regional_conditioning.py` and the controls are not
touched. Imported hook keyframes keep their cursor.

The curve still writes its first point at position 0 on its keyframes:
`HookGroup.get_hooks_for_clip_schedule` reads the positions of keyframes directly.

## The reproduced sequence: `node_endpoint/`

The real Apply LoRA node (dinkster-nodes 3f3ad42218a4803d1b70c12f0ff1699af4027849), one row
at 0.8, euler called at sigma 1.25, 1.0, 0.6, 1.1, 0.3 with position 0 at sigma 1.0.
Strengths are solved from the layer weights of every model call on the ordinary patcher and
read from the adapters on the dynamic patcher.

| Curve | b197e754 | f6b6145d |
| --- | --- | --- |
| delayed zero `(0.3, 0), (0.55, 1)` | 0.8, 0, 0, 0.8, 0.8 | 0, 0, 0, 0, 0.8 |
| signed row at -0.8, delayed non-unit `(0.3, 0.5), (0.8, 2)` | -0.8, -0.4, -0.4, -0.8, -0.4 | -0.4 at every call |
| no points | 0.8 at every call | 0.8 at every call |
| zero first point `(0, 0), (0.5, 0.7)` (`node_cases/`) | 0.8, 0, 0, 0.8, 0.56 | 0, 0, 0, 0, 0.56 |

Solved strengths are within 6.7e-08 of expected. With the hold the node and the keyframe
loop of c2a2d4a696608cfb47c51af80da7f0d4fef86738 give the same bits on all four sequences
(`compare_endpoint_cursor.txt`, `compare_cases_cursor.txt`).

## In-range cases are unchanged

`apply_lora_curve_nodes.py` ran both case lists with the node at 3f3ad422 on f6b6145d and on
b197e75401dcf49abf0c87e274ea32c37f3e41e9, the parent of eee7510a, which differs from it in
one text encoder file and in tests. 28 of 28 and 24 of 24 checks pass on each library, each
against its own reading.

- Outputs of the two libraries, case by case (`compare_cases_baseline.txt`,
  `compare_endpoint_baseline.txt`): bit-identical in all 46 runs without a call above
  position 0 at a multiplier other than 1, different in the 6 with one. The 46 include every
  euler, heunpp2 and ancestral case, the all-zero row the node drops, and the empty curve
  above position 0.
- `curve_endpoint_holds_cpu.py` on f6b6145d (`endpoint_holds/`): 22 of 22, model rows and
  regions with delayed and empty curves through `CFGGuider.sample`, as on b197e754.

## Library: `strength_curve/`

`strength_curve_cpu.py --hold-above-start` on f6b6145d, both patchers: 52 of 52 checks.
Curve cases above position 0, multipliers at sigma 1.25, 1.0, 0.6, 1.1, 0.3:

| Points | Multipliers |
| --- | --- |
| zero first point `(0, 0), (0.5, 0.7)` | 0, 0, 0, 0, 0.7 |
| all zero | 0 at every call |
| delayed zero `(0.3, 0), (0.55, 1)` | 0, 0, 0, 0, 1 |
| signed base -0.8, delayed non-unit `(0.3, 0.5), (0.65, 2)` | 0.5, 0.5, 0.5, 0.5, 2 |
| two points at the first position `(0.25, 3), (0.25, 0.5), (0.65, 1.5)` | 0.5, 0.5, 0.5, 0.5, 1.5 |
| no points | 1 at every call |

Four mutations of the curve are each detected on both patchers. The one that restores
multiplier 1 above position 0 fails exactly the five cases above that have points.

## Tests

- `tests-unit/strength_curve_test.py`: 2 passed on f6b6145d. On eee7510a with the new
  assertions both tests fail.
- With the hook and schedule tests (`hook_schedule_test.py`, `strength_schedule_test.py`,
  `hook_bypass_test.py`, `controlnet_keyframes_test.py`): 132 passed.
- `check_library_files.py`, `check_dependencies.py` and `ruff check` pass. The hosted
  package build of f6b6145d is green.

`curve_hold_above_start.ps1` is the runner. The scripts import `regional_ordinary_cpu.py`,
kept in `../strength_curve_apply_lora/inference`.

## Not covered

- No GPU run and no real model.
- The whole library test list was not rerun: `strength_curve.py` is imported by its own
  test only, and by the Apply LoRA node.
- The node rejects two points at one position, so that case is measured in the library only.
- The CLIP schedule path of a curve was not sampled; the keyframes it reads are unchanged.
