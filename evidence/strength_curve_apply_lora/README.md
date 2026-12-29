# Apply LoRA model schedules read as a strength curve

The strength curve composed on the integration line, and the Apply LoRA node reading its
model schedule through it. CPU only, on Windows. Nothing is merged or published.

## Matched heads

- dinkster-inference `apply-lora-strength-curve-integration-2374` at
  a9abec2b9450f1286b3d573f35ed46782020cd55: two commits on
  7c55e36b1edd7a23e8250287fd014b3f06ed2171.
  - 541a49dd821e2a1ba3a8c1517f86a87ee1cc9e89 is the difference between
    43528b53a7743b05eade67c64b07f053658352a4 and a9c597dc518d076a12f8798ae94b0acd690c2329
    as one commit. `dinkster_inference/strength_curve.py` and
    `tests-unit/strength_curve_test.py` are byte-identical to a9c597dc (`git diff` of the
    two paths hashes to fed9532d1015dc5877fa584097192347db4d0b80 on both sides). The two
    list files conflicted with the line's own additions and were resolved by keeping both.
    The module never existed inside `regional_conditioning.py` on this branch.
  - a9abec2b adds assertions to the test file only: zero first point, zero schedule, and
    sigmas above that of position 0.
  - No line of `hooks.py`, `strength_schedule.py`, `hook_bypass.py`, `model_patcher.py` or
    `regional_conditioning.py` differs from 7c55e36b.
- dinkster-nodes `apply-lora-strength-curve-2374` at
  91c8c98f32becb8622c203ffd4e4003a698b4c04: one commit on
  c2a2d4a696608cfb47c51af80da7f0d4fef86738. In `ApplyLora.execute` the loop that added one
  `HookKeyframe` per point is replaced by `StrengthCurve(points)`; one row is added to the
  expectations of `test_ordered_predictions`. Nothing else changes. The models pack stays
  at 0.0.43, the version c2a2d4a6 already carries.
- dinkster-nodes `apply-lora-curve-support-2374` at
  3f3ad42218a4803d1b70c12f0ff1699af4027849: one commit on 91c8c98f, described under
  "A library without the curve".

## What the curve gives

For a row with signed model strength `s` and step points `(position, multiplier)`:

| Model call | Strength |
| --- | --- |
| at or below the sigma of position 0 | `s` times the multiplier of the last point whose start sigma is at or above the call's sigma |
| before the first point's position | `s` times the first point's multiplier: the first point holds from position 0, its start included |
| above the sigma of position 0 | `s`: multiplier 1, as a control read from the same points |
| a return to a higher sigma | that sigma's multiplier again; no cursor, no guaranteed step |

Imported hook keyframes are untouched: they keep their cursor and guaranteed steps.

This is the curve at a9abec2b. f6b6145d4788453caa45bcd85ae05bb955085880 changes the row
above the sigma of position 0 to the first point's multiplier; see
`../strength_curve_hold_above_start`.

## The three cases asked for

- **Zero first point.** The LoRA is off from position 0, start included, until the next
  point, and off again when a sampler returns above that point.
- **All-zero schedule.** In the library the hook is off at every sigma from that of
  position 0 down, and its matrices are never converted. In the node such a row is dropped
  before any file is read, as at c2a2d4a6, so the LoRA never reaches the model at any sigma.
- **Above the sigma of position 0.** The multiplier is 1 whatever the points say. A curve
  whose first point is zero therefore runs the LoRA at its full signed strength on such a
  call, where the keyframe loop held the first point and kept it off. Position 0 is sigma
  1.0 in the two flow sampling classes and 999999999.9 in the others, so only a flow model
  called above sigma 1.0 can get there. No file under `packages/` at c2a2d4a6 mentions
  churn; a sigma list that starts above 1.0 is the route the harness uses.

## Library evidence: `inference/`

`strength_curve_cpu.py` (it imports `regional_ordinary_cpu.py`) samples with
`CFGGuider.sample` on a9abec2b, on the ordinary patcher and on the dynamic patcher, against
float64 weight math with the LoRA merged at the expected strength at every call.

- 40 of 40 checks pass (`summary.txt`, `results.json`): 10 cases, curve and imported
  keyframes, both patchers. Largest difference from the reference 2.7e-06.
- Cases added for this composition: zero first point (9 of 21 `heunpp2` calls off under the
  curve, 8 under the cursor), all-zero schedule (21 of 21 off, 0 matrix conversions on the
  dynamic patcher), sigmas 1.25 and 1.1 above position 0 with a zero first point
  (multipliers 1, 0, 0, 1, 0.7) and with an all-zero schedule (1, 0, 0, 1, 0), and
  multipliers outside 0 to 1 (1.6, -1.3, 2.5).
- Three mutations of the curve are each detected on both patchers (9, 8 and 1 of 10 curve
  checks fail).
- Imported keyframes: the 20 old-behavior outputs of 7c55e36b and a9abec2b are
  bit-identical (`old_behavior_base_compare.txt`).

Two mutations of the module were also run against the unit test by hand and both fail it:
holding the first point above the sigma of position 0, and starting the first point just
after position 0.

## Node to sampler evidence: `nodes/`

`apply_lora_curve_nodes.py` writes LoRA files, calls `ApplyLora.execute` on a small flow
model and samples the MODEL output with `CFGGuider.sample` and real samplers. It measures
what reaches the model at every call: on the ordinary patcher the layer weights, solved for
the strength of each LoRA; on the dynamic patcher the multipliers of the adapters that run.
`apply_lora_curve_nodes.ps1` is the runner.

Installed wheels, no `PYTHONPATH`, for the candidate run:

- `dinkster_inference-0.1.2-py3-none-any.whl`, built from a9abec2b with
  `python -m build --wheel`, sha256
  3577fe84592d3233fba8ec9e246c443c72787f187b8d1b24e8b72a5685389a45;
- `dinkster_models-0.0.43-py3-none-any.whl`, built from 91c8c98f with
  `uv build --package dinkster-models --wheel`, sha256
  35abecdd7a5f1f963349509ca39a9ae499d7288f0fbc26f6d96efdb34c5cd681;
- into the environment `uv sync --locked --all-packages` makes of the nodes checkout, with
  `dinkster-aimdo` 0.6.2.post2 and `comfy-kitchen` 0.2.45 as the library pins them;
  torch 2.15.0+cpu.

The base run is the same environment with the models pack of c2a2d4a6 first on
`PYTHONPATH`, so both nodes run on the one library wheel.

Results:

- Candidate: 28 of 28 checks show the curve reading at every model call
  (`candidate_summary.txt`). Solved strengths within 6.1e-08 of expected, outputs within
  1.7e-06 of the float64 reference.
- Base: 28 of 28 show the cursor reading (`base_summary.txt`).
- Old node against new (`compare_with_cursor.txt`): outputs are bit-identical in the 14
  runs where the two readings agree at every call and differ in the 14 where they do not.

| Case (each on both patchers) | Calls | Above an earlier sigma | Readings differ | Old and new outputs |
| --- | --- | --- | --- | --- |
| `euler`, a point in every step interval | 8 | 0 | 0 | bit-identical |
| `heunpp2`, a point in every step interval | 21 | 6 | 6 | differ, 0.016 |
| `heunpp2`, signed strength -0.8 | 21 | 6 | 6 | differ, 0.025 |
| `heunpp2`, first point after position 0 | 21 | 6 | 1 | differ, 0.071 |
| `heunpp2`, zero first point | 21 | 6 | 3 | differ, 0.076 |
| `heunpp2`, all-zero schedule (row dropped) | 21 | 6 | 0 | bit-identical |
| `heunpp2`, empty schedule (strength kept) | 21 | 6 | 0 | bit-identical |
| `heunpp2`, scheduled A then constant B | 21 | 6 | 6 | differ, 0.017 |
| `heunpp2`, constant B then scheduled A | 21 | 6 | 6 | differ, 0.017 |
| `dpmpp_2s_ancestral`, 64 points | 15 | 0 | 0 | bit-identical |
| `dpm_2_ancestral`, 64 points | 15 | 0 | 0 | bit-identical |
| `exp_heun_2_x0`, 64 points | 15 | 1 | 0 | bit-identical |
| `euler` at 1.25, 1.0, 0.6, 1.1, 0.3, zero first point | 5 | 1 | 2 | differ, 1.8 |
| `euler` at 1.25, 1.0, 0.6, 1.1, 0.3, all-zero schedule | 5 | 1 | 0 | bit-identical |

The rewind that matters is `heunpp2`: it evaluates the step after next and returns, 6 of
its 21 calls. On these sigmas the two ancestral samplers never return, and the one return of
`exp_heun_2_x0` crosses none of 64 points.

In the dynamic runs the harness switches off one library choice, the one that gives a CPU
caller the ordinary patcher whenever a dynamic patcher is constructed or cloned. Every
dynamic check also asserts that sampling ran on `ModelPatcherDynamic`.

## Tests: `tests/`

- Node tests, `apply_lora_curve_node_tests.ps1`: the models pack tests and the root hook and
  LoRA tests, 190 passed on 91c8c98f and 190 passed on c2a2d4a6, both on the a9abec2b wheel.
  These run with the pack installed in place: the runtime tests refuse a pack module loaded
  from outside its pack root, so two of them fail against the pack's wheel.
- The row added to `test_ordered_predictions` fails on the old node for order AB
  (1 failed, 3 passed) and passes on the new one.
- Library CI test list, `cpu_test_lists_curve_int.ps1`, on this Windows host: 7c55e36b
  1460 passed, a9abec2b 1462 passed, with the same 44 failing or erroring IDs on both
  (`library_list_failing_ids_both.txt`).
- `ruff check`, `ruff format --check` and `pyright` pass on the nodes head;
  `check_library_files.py`, `check_dependencies.py` and `ruff check` pass on the library head.

## A library without the curve: `missing_support/`

dinkster-nodes `apply-lora-curve-support-2374` at
3f3ad42218a4803d1b70c12f0ff1699af4027849, one commit on 91c8c98f, changes
`ApplyLora.execute` and adds one test:

- A row needs the curve when its model strength is not zero and any multiplier of its
  schedule is not 1. Such a row imports `dinkster_inference.strength_curve` before its file
  is resolved. When the module is missing it raises `RuntimeError`: "Apply LoRA model
  schedules require dinkster-inference with strength_curve support. Update
  dinkster-inference, or set every multiplier of the model schedule to 1." Any other import
  failure is raised as it is.
- A row whose schedule is empty or all ones keeps the hook's own empty keyframe group, which
  has strength 1 at every sigma, and never imports the curve.
- The check is made row by row, in order. A row of ones ahead of a scheduled row has its
  file read before the scheduled row is refused.

`apply_lora_curve_support.py` runs nine row lists through `ApplyLora.execute` with real
adapter files and a one-weight model, then predicts at sigmas 12, 10, 6, 5, 6, 2 through
`CFGGuider.sample` (position 0 is sigma 10). Four processes (`apply_lora_curve_support.ps1`):
the node at 3f3ad422 and at 91c8c98f, each on the a9abec2b wheel and on the source of
7c55e36b1edd7a23e8250287fd014b3f06ed2171, which has `model_hooks` support and no
`strength_curve` module. dinkster_inference is a namespace package, so the script replaces
the installed library whole and asserts every loaded library module comes from one root.

| Rows | 91c8c98f, no curve module | 3f3ad422, no curve module | 3f3ad422 against 91c8c98f, with the module |
| --- | --- | --- | --- |
| empty schedule | `ModuleNotFoundError` after 1 file | runs, equal to the curve library | bit-identical |
| all ones | `ModuleNotFoundError` after 1 file | runs, equal | bit-identical |
| one point of 1 at position 0.25 | `ModuleNotFoundError` after 1 file | runs, equal | bit-identical |
| two rows of ones | `ModuleNotFoundError` after 1 file | runs, equal | bit-identical |
| scheduled | `ModuleNotFoundError` after 1 file | update error, 0 files read | bit-identical |
| ones, then scheduled | `ModuleNotFoundError` after 1 file | update error, 1 file read (the row of ones) | bit-identical |
| scheduled, then ones | `ModuleNotFoundError` after 1 file | update error, 0 files read | bit-identical |
| scheduled, model strength 0 | row skipped, model returned | same | bit-identical |
| all-zero schedule | row dropped, model returned | same | bit-identical |

28 of 28 checks pass (`summary.txt`; reports in the four `.json` files). The scheduled cases
show the schedule at work on the library with the module: scales 0.5, 0, 0, 1, 0, 1 for
ones then scheduled, with multiplier 1 at sigma 12 and the multiplier of sigma 6 again on
the return.

The added test `test_model_schedule_without_strength_curve` hides the module and has no
adapter file: a scheduled row must raise the update error, and a row of ones must go on to
resolve its file. On 91c8c98f it fails (the scheduled row reaches the file first). Node
tests: 191 passed on 3f3ad422, 190 on c2a2d4a6 (`node_tests.txt`). `ruff check` and
`ruff format --check` pass on the checkout, `pyright` on the two changed files.

## Not covered

- No GPU run. The dynamic patcher is exercised on CPU only, with the switch named above.
- The pack declares no library floor. The floor waits for the first stable
  dinkster-inference release verified to contain `strength_curve`.
- A library older than `model_hooks` support was not run with the successor node; its check
  is unchanged and still comes before any file is read.
- The nodes lock pins dinkster-inference 0.1.19.dev6412 from PyPI. That pairing was not
  run. c2a2d4a6 has no hosted check runs.
