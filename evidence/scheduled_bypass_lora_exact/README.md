# Scheduled LoRA hooks against an exact multi-call reference: MiniMax H3

A LoRA hook whose strength changes during sampling, run in one sampling call on the
dynamic (AIMDO) patcher, is compared with a reference that does not use hooks: the same
steps as one sampling call per strength, each on a model with the static bypass LoRA at
that strength (no LoRA at zero), with the sampler state handed from call to call bit
for bit. For `euler` such a chain of calls equals a single call exactly, so the two are
expected to be equal bit for bit.

**Result: they are.** Five schedules, each bit-identical to its reference in the final
latent and in the input and output of every model call. The no-hook and constant-hook
controls hold. No hooked run loads, unloads or repatches the model between model calls.
The same holds at CFG 2 with a negative conditioning, with the hook on both
conditionings and on the positive one only.

## Revisions

- Candidate: 165990acda9c74d2cfc79ecc271c2e014531134d, branch
  `scheduled-bypass-lora-2374`: the prototype commit
  70ef8a1d15fc69bc3dd0099a8ef4459c34ef972e merged with origin/main. The merge touches
  none of the prototype's files.
- Reference revision: origin/main 65e50087914ed42fbd3d9325120263908c3180fe, the main
  the candidate contains.

Everything that needs no hook runs on both (`run1-candidate`, `run1-reference`). All
eleven such runs give the same latent and the same input and output digest for every
model call on both revisions, so the reference the hooks are measured against is main's.

## Setup

- SidePC, Windows 11, RTX 3090 24 GB (GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under
  the exclusive GPU claim, one process at a time. Python 3.12.14, torch 2.16.0+cu132,
  comfy-kitchen 0.2.45, comfy-aimdo 0.6.2. comfy-aimdo is initialized as in the earlier
  evidence (`../scheduled_bypass_lora`).
- Checkpoint `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, 480x832, 56 frames,
  seed 2374, `euler`, `simple`, 6 steps (sigmas 1.0, 0.98368, 0.96006, 0.92308, 0.85751,
  0.70638, 0.0), CFG 1.0, the encoded reference clip with CodecOPSD pruning at 0.7.
- The same synthetic seeded LoRA as before: rank 16 on each of the 250 linear layers of
  the 50 transformer blocks (579.7 MiB in float32).
- A hook keyframe is placed at a start percent whose sigma lies midway between two step
  sigmas, so the strength changes at a known step. The reference is built from the
  intended strength per step, not from what the hook code reports.
- The exact handoff lives in the harness only: the second and later calls of a chain
  take the sampler state the previous call ended with instead of rebuilding it from the
  returned latent. Nothing in the library or in the public latent is changed.
- `hooks_exact_gpu.py <candidate|reference> --out <dir>` runs everything,
  `hooks_exact_chain.ps1` holds the claim, `hooks_exact_summary.py` prints the tables in
  `summary_*.txt`. `run.log` and `chain.log` are stored as `run.txt` and `chain.txt`.
  `run1` ran before the `--plan` option and the `torch_allocated_at_start_mib` field
  were added to the script; nothing else in it changed.

## Controls (`run1-candidate`)

| Control | Result |
| --- | --- |
| No hook: two calls with the exact handoff against one call | bit-identical |
| Static bypass 1.0: two calls with the exact handoff against one call | bit-identical |
| Hook constant 1.0 against static bypass 1.0 | bit-identical |
| Hook constant 0.5 against static bypass 0.5 | bit-identical |
| Hook constant 0.0 against no hook | bit-identical |
| No hook again after every other run against the first no-hook run | bit-identical |

## Changed schedules (`run1-candidate`)

| Schedule | Hook strength at steps 1 to 6 | Reference calls | Hook against reference |
| --- | --- | --- | --- |
| on-off | 1, 1, 1, 0, 0, 0 | static 1.0 (3 steps), no LoRA (3) | bit-identical |
| three-strengths | 1, 1, 0.5, 0.5, 0, 0 | static 1.0 (2), static 0.5 (2), no LoRA (2) | bit-identical |
| off-on | 0, 0, 0, 1, 1, 1 | no LoRA (3), static 1.0 (3) | bit-identical |
| first-step-only | 1, 0, 0, 0, 0, 0 | static 1.0 (1), no LoRA (5) | bit-identical |
| on-off-on | 1, 1, 0, 0, 1, 1 | static 1.0 (2), no LoRA (2), static 1.0 (2) | bit-identical |

Each schedule's latent also differs from the constant 1.0, 0.5 and no-hook latents.

## Block coverage

Recorded at every model call of every hooked run:

- The strength on the model equals the intended strength at every step of every
  schedule.
- On a step with a strength above zero, the adapter path of all 250 LoRA layers ran, in
  all 50 blocks, and the layers that ran are exactly the LoRA's layers. Each ran once or
  twice per model call, as the model calls them.
- On a step at zero strength no adapter is on the model and none ran.
- Every hooked run samples on the `ModelPatcherDynamic` that was loaded, on the loaded
  model object.

## Reloads

Calls to `load`, `partially_load`, `partially_unload`, `patch_model`, `unpatch_model`,
`detach`, `get_non_dynamic_delegate`, `load_models_gpu`, `free_memory` and
`unload_all_models` are counted and placed before the first model call, between model
calls or after the last.

| Run | Loads and unloads between model calls | Hook switches between model calls |
| --- | --- | --- |
| no hook, static bypass, hook at constant strength | 0 | 0 |
| hook on-off, off-on, first-step-only (one change) | 0 | 2 |
| hook three-strengths, on-off-on (two changes) | 0 | 4 |
| reference chains | one `load_models_gpu` with its `load`, `patch_model`, `unpatch_model` and `detach` per extra call | not applicable |

A strength change costs two `patch_hooks` calls: one removes the adapters of the old
strength, one applies the group at the new strength. Before the first model call every
run, hooked or not, makes the same single `load_models_gpu`, `load`, `partially_load`
and `patch_model`. The non-dynamic delegate is never built.

The size the dynamic patcher reports as loaded stays constant through a run, except
that it drops once when adapters first come onto the model (`run2-candidate-memory`,
where no other adapter copies are on the device):

| Run | Loaded after each step, MiB |
| --- | --- |
| no hook | 20001 at every step |
| hook 1.0 | 19969 at every step |
| hook off-on | 20001, 20001, 20001, 19713, 19713, 19713 |
| hook on-off-on | 19905 at every step |
| static bypass 1.0 | 19681 at every step |

It does not come back within the run after the hook turns off, and the unhooked steps
after it take the same time as in a run without hooks (7.67 s).

## Time

Seconds per step, `run1-candidate`:

| Run | Steps 1 to 6 |
| --- | --- |
| no hook, last run | 7.85, 7.66, 7.67, 7.67, 7.67, 7.67 |
| static bypass 1.0 | 8.63, 8.39, 8.39, 8.39, 8.39, 8.39 |
| hook 1.0 | 9.82, 8.39, 8.40, 8.41, 8.40, 8.40 |
| hook 0.0 | 8.89, 7.66, 7.67, 7.67, 7.67, 7.66 |
| hook on-off | 9.81, 8.39, 8.40, 7.67, 7.66, 7.66 |
| hook off-on | 8.86, 7.67, 7.67, 8.57, 8.41, 8.41 |
| hook on-off-on | 9.81, 8.40, 7.66, 7.66, 8.40, 8.40 |

A hooked step costs what a static bypass step costs (8.40 s against 7.67 s unhooked).
The step where adapters first run mid-run takes 0.1 to 0.15 s longer, once. Turning the
hook off or back on costs nothing measurable. A hooked run spends about 1.0 to 1.2 s
once before its first step, also at zero strength. One sample per run, so these are not
medians.

## Peak memory (`run2-candidate-memory`)

This pass runs the hooked runs before any static bypass model exists, so no other
adapter copies sit on the device. torch holds 0 to 1 MiB at the start of every run.

| Run | Peak device memory in use, MiB | torch peak allocated, MiB | Adapter copies on device, MiB |
| --- | --- | --- | --- |
| no hook, first run | 23125 | 1199 | 0 |
| hook 1.0 | 24264 | 2516 | 290 |
| hook off-on | 24264 | 2516 | 290 |
| hook on-off-on | 24223 | 2516 | 290 |
| no hook, after the hooked runs | 24188 | 1199 | 0 |
| static bypass 1.0 | 24212 | 2515 | not tracked |

A hooked run peaks 1317 MiB of torch allocations above an unhooked one, the same as the
static bypass LoRA (1316 MiB), and returns to the unhooked peak afterwards. Device
memory in use is polled every 50 ms and covers the whole card of 24576 MiB; the dynamic
patcher fills what is free, so it says little beyond staying inside the card.

In `run1-candidate` the torch peaks of later runs are higher (up to 3096 MiB) because
the two static bypass models built earlier in that process keep their adapter copies on
the device, 290 MiB each. `run3-candidate-res-multistep` records it: torch holds 1 MiB
at the start of the first static bypass run, 291 MiB once that model exists and 581 MiB
once the second does, and every later peak is higher by that amount.

## res_multistep (`run3-candidate-res-multistep`)

`res_multistep` keeps the previous step's output, so a restarted call is a different
computation and is not used as a reference here. This pass runs the same six steps in
single calls only (`--no-chains`):

| Check | Result |
| --- | --- |
| Hook constant 1.0 against static bypass 1.0 | bit-identical |
| Hook constant 0.5 against static bypass 0.5 | bit-identical |
| Hook constant 0.0 against no hook | bit-identical |
| No hook again at the end against the first no-hook run | bit-identical |
| Strength on the model at every step, all five schedules | as intended |
| All 250 LoRA layers ran on hooked steps and none on unhooked steps, all five schedules | yes |
| Each schedule's latent differs from the constant 1.0, 0.5 and no-hook latents | yes |
| Loads and unloads between model calls, every hooked run | 0 |

Step times and the loaded size behave as with `euler`. What this pass does not show is
that a scheduled `res_multistep` latent is the right one: nothing independent computes
it.

## Guidance above 1 (`run7-candidate-guidance`, `run6-candidate-guidance-small`)

CFG 2.0 with a negative conditioning: the positive payload with a zeroed text
embedding (`--plan guidance`). `run7` uses the setup above; `run6` is the same plan at
320x512 and 22 frames (`--size small`). On this card every step makes two model calls, positive then negative, with or
without hooks, so a run has 12 model calls. Both passes give the same verdicts.

Hook on both conditionings (one hook group set on both):

| Check | Result |
| --- | --- |
| Static bypass 1.0 differs from no LoRA | yes |
| Hook constant 1.0 against static bypass 1.0 | bit-identical, final latent and every model call |
| Hook on-off against the exact chain: static 1.0 (3 steps), no LoRA (3) | bit-identical, final latent and every model call |
| Strength on the model at each of the 12 calls of on-off | 1 for the first six, none for the last six |
| No hook again at the end against the first no-hook run | bit-identical |

Hook on the positive conditioning only. No hook-free reference exists for a whole run,
because a static LoRA changes both conditionings, so single model calls are compared.
The runs it is compared with carry a zero-strength hook on the positive conditioning,
which adds nothing and keeps the calls the same shape:

| Check | Result |
| --- | --- |
| All 250 LoRA layers run on every positive call and none on any negative call | yes |
| Output of the first positive call equals the static bypass 1.0 run's | bit-identical |
| Output of the first negative call equals the no-LoRA run's and differs from the static run's | yes |
| The latent differs from the hook-on-both latent | yes |
| Off-on schedule: outputs of both calls of the three unhooked steps equal the no-LoRA run's | bit-identical |
| Off-on schedule, first hooked step: inputs of both calls equal the exact chain's | bit-identical |
| Off-on schedule, first hooked step: positive call equals the chain's static 1.0 call | bit-identical |
| Off-on schedule, first hooked step: negative call equals the no-LoRA call and differs from the chain's static call | yes |

After the first hooked step of a positive-only run nothing independent computes the
later calls: their inputs depend on a mix no static model produces.

Every hooked run samples on the loaded `ModelPatcherDynamic` with no load or unload
between model calls, and no adapter copies remain on the device at the end. A hook on
one conditioning switches the adapters at every model call (11 `patch_hooks` between
the 12 calls); so do the zero-strength comparison runs.

Seconds per step in `run7` (two model calls each; the library's CPU test lists ran on
the machine at the same time, on the CPU only):

| Run | Steps 1 to 6 |
| --- | --- |
| no hook, last run | 15.56, 15.30, 15.30, 15.32, 15.31, 15.32 |
| static bypass 1.0 | 17.06, 16.75, 16.75, 16.77, 16.77, 16.77 |
| hook 1.0 on both | 18.35, 16.78, 16.77, 16.77, 16.76, 16.77 |
| hook on-off on both | 18.37, 16.75, 16.75, 15.30, 15.29, 15.30 |
| hook 1.0 on the positive only | 17.58, 16.06, 16.06, 16.06, 16.04, 16.04 |
| hook off-on on the positive only | 16.86, 15.31, 15.30, 16.16, 16.04, 16.07 |

Per model call that is 7.65 s unhooked and 8.39 s hooked, against 7.67 s and 8.40 s at
CFG 1. Switching adapters at every call adds nothing measurable (16.05 s for one hooked
and one unhooked call against 7.65 + 8.39).

torch peaks at 2841 MiB in a hooked run against 2549 MiB for the static bypass run and
1233 MiB unhooked, with 291 MiB held from the start by the static bypass model built
before it. Peak device memory in use is 24202 to 24289 MiB in every run after the first.

Not covered: one model call that carries both conditionings. The library ran them as
separate calls in every run here, hooked or not.

Two earlier attempts at this pass (`run4`, `run5`) are not included. Each stalled, the
second inside a single GPU kernel launch of its third run, because a pytest run of mine
was using the same GPU: an empty `CUDA_VISIBLE_DEVICES` does not hide the device from
torch 2.16.0+cu132 on this host. With nothing else on the GPU that third run takes 52 s
(`run6`).

## Checks on the candidate (`unit-tests/`)

Windows without a CUDA device (`CUDA_VISIBLE_DEVICES=-1`, `cpu_test_lists.ps1`), the
checkout on `PYTHONPATH` instead of an installed wheel.

- `tests-unit/hook_bypass_test.py`: 2 passed. `ruff check` and
  `tools/check_library_files.py` pass.
- The pytest list of the CI workflow: 908 passed, 19 skipped, 16 failed, 22 errors on
  the candidate; 906 passed, 19 skipped, 16 failed, 22 errors on origin/main 65e50087.
  The 38 failing and erroring test IDs are the same on both (`ci_list_candidate.txt`,
  `ci_list_main.txt`, the summary section of each run); the two extra passes are the
  hook tests.
- Not run: hosted CI. A branch push runs no tests in this repository and no pull request
  is open.

## Limits

- `euler` only for the exact reference. A sampler that keeps history between steps has
  no exact multi-call reference; see `RES_MULTISTEP_HISTORY.md` on branch
  `sampling-split-reference-2374-evidence`.
- Not run here: both conditionings in one model call, more than one hook group, a real
  trained LoRA, masks, context windows, multi-GPU clones, a BF16 checkpoint, Linux,
  other GPUs, decoded output quality.
- The limits of the earlier evidence still hold: layers that run while conditioning is
  prepared are outside any hook, and the adapter matrices are ordinary device tensors
  held on the model object for one sampling run.
