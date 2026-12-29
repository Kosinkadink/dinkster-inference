# The regional delta alone on integration head 253d619c, with endpoint hold

Branch `regional-conditioning-integration-2374` at
b780260d7ca97e8985bebffd28f830c5dc91cb08 is
253d619c50ac14501a8d5e5080f51b68cadc8381 plus five commits and nothing else: the four
regional commits of `regional-conditioning-2374` (now at
2a7afec9064f00a8dcf5987938b49b1f2473fcae) and the test of model-carried hooks beside a
region. It does not carry efb92717, 72bab2ee or any merge: the head's own model-carried
hook code, routing, guards, controls and context windows are as 253d619c has them.
7149dd08 (`regional-conditioning-model-hooks-2374`) is superseded and was not merged.

CPU only, Windows, device hidden. Not run on a GPU at this head.

The branch has moved on since: it is at 9290fca0de850a804b107bbbea90c8d6245f4c54 (the
frame space tag, the mask types and a merge of 68b6e490 came after). Which backend gaps
are still open on cedff0ea and which are fixed only on this integration line is in
`evidence/scheduled_bypass_lora_exact/APPLY_LORA_MAPPING.md` on
`scheduled-bypass-lora-2374-evidence`, section "Where each gap stands". The hook schedule
semantics of both regional heads are in `../regional_schedule_semantics`.

## What the delta touches

| File | Change against 253d619c |
| --- | --- |
| `dinkster_inference/regional_conditioning.py` | new, 332 lines |
| `dinkster_inference/samplers.py` | 11 lines: the import; `resolve_masks` in `process_conds`; in `_cond_batches`, `drop_unweighted` before the default conditioning is finalized and `share_evaluations` after it; a defaulted `shared` field on `CondBatch`; in `_eval_cond_batches`, the shared predictions are expanded after the model call |
| `dinkster_inference/context_windows.py` | 2 lines: the import and `window_masks` in `get_resized_cond` |
| `dinkster_inference/model_base.py` | 8 lines: `latent_frame_starts` on `BaseModel` and `MiniMaxH3` |
| `tests-unit/regional_conditioning_test.py` | new, 47 cases |
| `.github/workflows/ci.yml`, `tools/library_files.txt`, `tools/fork_differences.txt` | the test in the CI list, the two new files, three comment lines |

How it was adapted. On efb92717 the batches were built and evaluated in one function,
so the object that says which evaluations share a prediction was a local. 253d619c
builds batches in the generator `_cond_batches` and evaluates them in
`_eval_cond_batches`, also for caller-prepared batches
(`prepare_cond_batch_inputs`, `calc_cond_batch_prepared`). The object now travels on the
batch: `CondBatch.shared` is `None` unless some evaluation was left out, so a call
without regions builds and evaluates exactly the batches of 253d619c. Both consumers of
`_cond_batches` evaluate through `_eval_cond_batches`, so prepared batches expand the
same way. `_calc_cond_batch_multigpu` builds its own batches and has neither skip, as
before. The execution-local latent shapes of 72bab2ee are not needed: `process_conds`
of 253d619c already receives `latent_shapes`.

Three single-line mutations of the adapted hunks each fail the test file: not expanding
shared predictions (2 cases fail), not passing `shared` on the batch (2), not dropping
unweighted evaluations (3). Run in the lane, not kept.

## Endpoint hold

`curve_keyframes(points)` now holds the first point's multiplier from percent 0 until
that point. It is 1 only for a curve without points. A curve that starts off needs a
point of zero at percent 0. Keyframe groups built elsewhere are untouched.

| Curve | Before the first point | From 0.5 | From 0.75 |
| --- | --- | --- | --- |
| `[(0.5, 0.25)]` | 0.25 (was 1.0) | 0.25 | 0.25 |
| `[(0.5, 0.25), (0.75, 2.0)]` | 0.25 (was 1.0) | 0.25 | 2.0 |
| `[(0.0, 0.0), (0.5, 0.25)]` | 0.0 | 0.25 | 0.25 |
| `[]` | 1.0 | 1.0 | 1.0 |

Through the sampler: a region whose LoRA has the curve `[(0.5, 0.25)]` gives the base
prompt plus 0.25 of the LoRA on its half at the first step, where it gave the full LoRA
before (`test_regions_blend_over_the_base_and_skip_calls_that_change_nothing`, the
`BASE + 25.0` case; the curve rows are
`test_curve_holds_from_each_point_and_before_the_first_with_no_guaranteed_step`).
Without the change to `curve_keyframes` both tests fail.

Model-carried hooks beside a region, through `CFGGuider.inner_set_conds` of 253d619c:
the model's LoRA reaches the base and the region, the region's own adds to it, and a
region whose own LoRA is at zero shares the base's model call
(`test_hooks_carried_by_the_model_act_on_the_base_and_on_every_region`).

## The CI pytest list on this host

`cpu_test_lists_integration.ps1`, output in `integration_cpu_test_lists.txt`, which
names every failing test of the three checkouts.

| Checkout | Passed | Failed | Errors | Skipped |
| --- | --- | --- | --- | --- |
| candidate b780260d | 1469 | 21 | 23 | 19 |
| base 253d619c | 1422 | 21 | 23 | 19 |
| earlier regional candidate 1d9a5a9b | 1042 | 16 | 22 | 19 |

The 44 failing test IDs of candidate and base are the same set. The 47 more passes are
the regional cases. `ruff`, `check_library_files.py` and `check_dependencies.py` pass on
the candidate.

All 38 IDs that failed on the earlier heads also fail on 253d619c. They are this host's,
not the change's:

| Tests | Count | What fails |
| --- | --- | --- |
| `comfy_test/upstream_sync_test.py` | 22 errors | the fixture's `git hash-object -t commit -w --stdin` exits 128 |
| `release_test.py` | 11 | workflow steps run through `bash -eu -c` and a temporary repository path that is not found |
| `comfy_test/rewrite_upstream_imports_test.py` | 4 | three run the installed wheel, which this checkout-on-`PYTHONPATH` run does not have; one writes non-ASCII text through the host's cp1252 codec |
| `comfy_test/mediapipe_import_test.py` | 1 | its subprocess import exits 1 |

Six more fail on 253d619c that the earlier heads did not have, the same on base and
candidate:

- `tests-unit/memory_reservations_test.py` is not collected: it imports
  `pin_claims_beside_finalizer_cuda`, which imports the Unix-only `resource` module.
  None of that file's tests ran here on either checkout; the list was run with
  `--continue-on-collection-errors`.
- `graph_lifetime_test.py::test_torch_capture_excludes_pressure_trim_without_an_allocation_graph_guard`,
  4 cases (`assert [] == [75]`).
- `rewrite_upstream_imports_test.py::test_installed_alias_shares_modules_and_state[False-comfy]`.

## Environment

253d619c requires `dinkster-aimdo==0.6.2.post2`, which is on neither PyPI nor the
releases of Kosinkadink/dinkster-aimdo (both end at 0.5.5.post2). The lane environment
uses the `wheels-windows-amd64` artifact of Build Wheels run 52283370956 on
`dev/combined-candidate-post2-2374` at b8f4512518295596aeba98b7c2c312e53f925716
(`dinkster_aimdo-0.6.2.post2-cp312-abi3-win_amd64.whl`, sha256
f77c56b7a3e0a30919449992dbce7c75165ddd58b1031384c6cdbb01de3d5799), with torch
2.16.0+cu132 and comfy-kitchen 0.2.45. The hosted CI workflow installs the built wheel
with pip, so it needs that version published or supplied; it was not run for this
branch.
