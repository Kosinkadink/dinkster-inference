# Strength curve endpoint holds on the integration line

A strength curve whose first point comes after position 0, zero or not, and a curve without
points, through the two callers of a curve: an Apply LoRA model row and a region of
regional conditioning. CPU only, on Windows. Nothing is merged or published, and no code
changed for this check.

## The rule checked

- A curve with points: the first multiplier holds back to position 0, every point holds from
  its position on, and the last holds through the end.
- A curve without points: multiplier 1.
- A curve that starts at zero never runs its LoRA at full strength before its first point.
- Model rows travel as the `model_hooks` attachment that `CFGGuider` puts in front of each
  conditioning's own hooks, and a region's own hooks stay behind them.

## Heads

Library: dinkster-inference `integrate/ordinary-qwen-sampling-lora-2374` at
b197e75401dcf49abf0c87e274ea32c37f3e41e9, a descendant of
e9103b277f23a8cc755e36b9b4a70ad0a6057f81. It contains
9290fca0de850a804b107bbbea90c8d6245f4c54 (the regional delta on the integration line) and
a9abec2b9450f1286b3d573f35ed46782020cd55 (the strength curve).

| Head | `model_hooks` carrier in `CFGGuider` | `curve_keyframes` holds the first multiplier back to 0 |
| --- | --- | --- |
| 1d9a5a9b2d87aa99357bdd4e55242c933d54290a, standalone regional, superseded | no | no, gives 1 |
| 127df228c96334c8fbf75b36ca84a072f5d77cef, standalone regional, draft PR 488 | no | yes |
| 43528b53a7743b05eade67c64b07f053658352a4, rolling regional, superseded | yes | no, gives 1 |
| 9290fca0de850a804b107bbbea90c8d6245f4c54 | yes | yes |
| b197e75401dcf49abf0c87e274ea32c37f3e41e9 | yes | yes |

Apply LoRA model rows therefore pair with 9290fca0 or a descendant. The two superseded heads
are the only ones that give 1 before a delayed first point.

Nodes: dinkster-nodes `apply-lora-curve-support-2374` at
3f3ad42218a4803d1b70c12f0ff1699af4027849, its base
91c8c98f32becb8622c203ffd4e4003a698b4c04, and
c2a2d4a696608cfb47c51af80da7f0d4fef86738, whose keyframe loop is the reading Apply LoRA had
before the curve.

## Library: `library/`

`curve_endpoint_holds_cpu.py` (it imports `regional_ordinary_cpu.py`, kept in
`../strength_curve_apply_lora/inference`) samples a small video latent with
`CFGGuider.sample` and euler, 8 steps, on the ordinary patcher and on the dynamic patcher.
A model row is a hook with `StrengthCurve(points)` in the `model_hooks` attachment. A region
is `regions_over_base` with the region's own hook, whose keyframes are
`curve_keyframes(points)`. The reference is float64 weight math with every LoRA merged at
its strength times the multiplier of the rule above at every step, model rows on every
prediction, a region's own LoRAs on the region's prediction.

Curves: delayed zero `(0.3, 0), (0.55, 1)`, multipliers per step 0 0 0 0 0 1 1 1; delayed
non-unit `(0.3, 0.5), (0.8, 2)`, multipliers 0.5 seven times, then 2; and no points.

- 22 of 22 checks pass (`summary.txt`, `results.json`): 11 cases on each patcher. Largest
  difference from the reference 9.0e-07. With 1 before the first point instead, the
  reference would differ by 0.44 to 1.40 in the delayed cases.
- Each curve alone as a region and as a model row: the delayed curve is bit-identical to the
  same curve with its first point written at position 0, and the curve without points is
  bit-identical to no schedule.
- Composition, five cases: a model row with one curve and a region with another, in both
  assignments, with an empty curve on either side, and two regions of one LoRA under a
  model row. On the dynamic patcher the adapters of every model call are the model row's
  first and the region's own after it, at the expected multipliers, at every step.
- Three mutations are each detected on both patchers, on exactly the cases they touch:
  `curve_keyframes` giving 1 before a delayed first point (6 of 11 fail), a `StrengthCurve`
  whose first point is not held (6 of 11), and a model row stack that is never attached
  (8 of 11).

## The Apply LoRA node: `node_candidate/`, `node_91c8c98f/`, `node_c2a2d4a6/`

`apply_lora_curve_nodes.py --endpoint-holds` writes LoRA files, calls `ApplyLora.execute` and
samples the MODEL output with `CFGGuider.sample`, euler and heunpp2. On the ordinary patcher
the layer weights of every model call are solved for the strength of each LoRA; on the
dynamic patcher the adapter multipliers are read. The library is the b197e754 source, which
replaces the installed library whole. `curve_endpoint_holds.ps1` is the runner.

- 20 of 20 checks pass on each of the three node heads: 10 cases on each patcher. Solved
  strengths are within 6.7e-08 of expected on 3f3ad422.
- Strengths of a row at 0.8, per euler call:

| Curve | Calls at sigma 1, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125 |
| --- | --- |
| delayed zero | 0, 0, 0, 0, 0, 0.8, 0.8, 0.8 |
| delayed non-unit | 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 1.6 |
| no points, and the node's default of ones | 0.8 at every call |

- Two rows keep their own curves: delayed zero A with delayed non-unit B, and empty A with
  delayed zero B.
- 3f3ad422 against c2a2d4a6 (`compare_cursor_candidate.txt`): bit-identical in the 14 runs
  where the two readings agree at every call, different in the 6 where they do not.

## Where the two callers still differ

Both are measured, on b197e754 (`strength_curve/summary.txt` from `strength_curve_cpu.py`,
40 of 40, and the node runs above). Neither comes from the first point's hold.
f6b6145d4788453caa45bcd85ae05bb955085880 removes the first difference: a model row then
keeps the first point's multiplier above the sigma of position 0 as a region does; see
`../strength_curve_hold_above_start`.

| Model call | Model row (`StrengthCurve`) | Region (`curve_keyframes`, a cursor) |
| --- | --- | --- |
| above the sigma of position 0 | multiplier 1, whatever the points say | the first point's multiplier |
| a return to a higher sigma | that sigma's multiplier again | the multiplier already reached |

- Above the sigma of position 0 a model row whose curve starts at zero runs at full
  strength. With the delayed zero curve and calls at sigma 1.25, 1.0, 0.6, 1.1, 0.3 the node
  gives 0.8, 0, 0, 0.8, 0.8; the keyframe loop of c2a2d4a6 gives 0 at 1.25 and at 1.1
  (2 calls differ, outputs differ by 1.76). Position 0 is sigma 1.0 for flow models, so only
  a sigma list that starts above 1.0 or a sampler that goes above it gets there. This is the
  multiplier 1 above position 0 that the curve shares with a control.
- heunpp2 returns to a higher sigma in 6 of its 21 calls. One of them crosses a point of the
  delayed curves, where the model row takes the earlier multiplier again and a cursor does
  not.

## Not covered

- No GPU run and no real model. The dynamic patcher is exercised on CPU only, built
  directly, with its host buffer mocked.
- Regions were sampled with euler only, where a cursor and a curve agree at every call.
- No node builds regions; the regional caller here is `regions_over_base` itself.
- Masks and frame weights other than one left-half mask and one half-weight right mask are
  covered by `../regional_integration`, not here.
