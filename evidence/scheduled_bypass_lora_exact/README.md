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

A second reference never restarts the sampler: one sampling call in which the library's
static bypass LoRA is put on the layers per model call, at the strength that call is to
have. Against it the hooks are bit-identical too, for `res_multistep` with its history
kept, for two LoRAs that take turns, and at CFG 2 for a LoRA on the positive
conditioning only and for different LoRAs on the two conditionings (eleven evaluations,
four passes, final latent and every model call).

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
  `summary_*.txt`, `hooks_eval_facts.py` those in `facts_*.txt`. `run.log` and
  `chain.log` are stored as `run.txt` and `chain.txt`.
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

Step times and the loaded size behave as with `euler`. This pass does not show that a
scheduled `res_multistep` latent is the right one; the uninterrupted reference below
does (`run9`, `run11`).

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

After the first hooked step of a positive-only run no static model computes the later
calls: their inputs depend on a mix none produces. The uninterrupted reference below
covers the whole run (`run10`, `run11`).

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

## Uninterrupted reference with strengths fixed per model call (`run9` to `run12`)

The chains above restart sampling where the strength changes. That is exact only for a
sampler without history, and a static LoRA model changes every conditioning alike, so
neither `res_multistep` nor a hook on one conditioning had a reference for a whole run.
This reference (`--plan evaluations`) is one for both. It is one sampling call on the
loaded model with no hook group on any conditioning. Around each model call the harness
puts the library's static bypass forward hooks (`weight_adapter.BypassForwardHook`, the
objects `load_bypass_lora_for_models` installs) on the 250 layers at the strength that
call is to have, and takes them off after the call. A LoRA at zero is not put on. The
strengths come from a table per conditioning and step, looked up from the call's
conditioning and its position in the run, never from what the hook code reports. The
sampler is not restarted, so `res_multistep` keeps its history.

B is a second synthetic LoRA with the shape of A and other values (seed 2375). A is
the LoRA of the sections above. The hooked runs build one hook group per conditioning,
with one hook per LoRA whose keyframes carry its strengths.

| Pass | Sampler | CFG | Size | Model calls per run |
| --- | --- | --- | --- | --- |
| `run9-candidate-evaluations-res-multistep` | `res_multistep` | 1 | 480x832, 56 frames | 6 |
| `run10-candidate-evaluations-guidance` | `euler` | 2 | 480x832, 56 frames | 12 |
| `run11-candidate-evaluations-res-multistep-guidance-small` | `res_multistep` | 2 | 320x512, 22 frames | 12 |
| `run12-candidate-evaluations-euler` | `euler` | 1 | 480x832, 56 frames | 6 |

At CFG 2 the negative conditioning is the positive payload with a zeroed text embedding
and every step makes two model calls, positive then negative, in every run.

### The reference where it can be checked

| Check | run9 | run10 | run11 | run12 |
| --- | --- | --- | --- | --- |
| Nothing put on, against the no-LoRA run | bit-identical | bit-identical | bit-identical | bit-identical |
| A at 1 on every call, against `load_bypass_lora_for_models` at 1 | bit-identical | bit-identical | bit-identical | bit-identical |
| B at 1 differs from A at 1 and from no LoRA | yes | yes | yes | yes |
| A on-off, against the restarted exact chain | not run: history | bit-identical | not run: history | bit-identical |

So for `euler` the uninterrupted reference and the restarted chain of the sections
above are the same reference, at CFG 1 and at CFG 2.

### Hooks against the reference

"Equal" means the final latent and the input and output of every model call are
bit-identical to the reference's, and the LoRA and strength the hook code has on the
model at every call are those of the table. Strengths are 1 unless given.

| Evaluation | Positive conditioning, steps 1 to 6 | Negative conditioning | run9 | run10 | run11 | run12 |
| --- | --- | --- | --- | --- | --- | --- |
| on-off | A, A, A, none, none, none | same | equal | equal | equal | equal |
| three-strengths | A, A, A 0.5, A 0.5, none, none | same | equal | equal | equal | equal |
| off-on | none, none, none, A, A, A | same | equal | equal | equal | equal |
| first-step-only | A, none, none, none, none, none | same | equal | equal | equal | equal |
| on-off-on | A, A, none, none, A, A | same | equal | equal | equal | equal |
| A-then-B | A, A, A, B, B, B | same | equal | equal | equal | equal |
| A-B-alternating | A, B, A, B, A, B | same | equal | equal | equal | equal |
| positive-only-A | A at every step | none | CFG 1 | equal | equal | CFG 1 |
| positive-only-A-off-on | none, none, none, A, A, A | none | CFG 1 | equal | equal | CFG 1 |
| positive-A-negative-B | A at every step | B at every step | CFG 1 | equal | equal | CFG 1 |
| crossed-alternating | A, B, A, B, A, B | B, A, B, A, B, A | CFG 1 | equal | equal | CFG 1 |

"Same" in the negative column applies at CFG 2; at CFG 1 there is no negative
conditioning. The last four rows are the leakage checks. In their references the
negative calls run on layers that carry no LoRA, or only B, or the other LoRA of the
step, so a LoRA that reached the other conditioning, or stayed on past its step, would
change a model call's output and the latent. Every evaluation in a pass has its own
final latent: the 29 runs of `run10` give 14 distinct latents, one per row above plus
no LoRA, A at 1 and B at 1 (`facts_run10.txt`).

In every hooked run of the four passes:

- no load, unload or repatch of the model happens between model calls;
- on a call with a LoRA all 250 layers run its adapter path, and on a call without one
  none does;
- the run samples on the loaded `ModelPatcherDynamic`, on the loaded model object;
- at the end of the pass no adapter copies are on the device, no hook patches are on
  the patcher, no layer has a forward other than its own, and the no-LoRA run repeats
  bit for bit.

### Time and memory

Seconds per step and torch peak allocations. Every run after the first starts with
291 MiB held by the static bypass model built for the reference check.

`run9` (`res_multistep`, CFG 1, one model call per step):

| Run | Steps 1 to 6 | Hook switches between model calls | Adapter copies on device, MiB | torch peak, MiB |
| --- | --- | --- | --- | --- |
| no LoRA, last run | 7.85, 7.66, 7.67, 7.67, 7.67, 7.66 | 0 | 0 | 1491 |
| reference A at 1 | 8.64, 8.40, 8.40, 8.41, 8.40, 8.40 | 0 | 0 | 2808 |
| hook on-off | 9.87, 8.40, 8.40, 7.67, 7.67, 7.67 | 2 | 290 | 2809 |
| reference A-B-alternating | 8.67, 8.46, 8.40, 8.40, 8.40, 8.41 | 0 | 0 | 3098 |
| hook A-B-alternating | 9.87, 8.46, 8.40, 8.40, 8.40, 8.41 | 10 | 580 | 3099 |

`run10` (`euler`, CFG 2, two model calls per step):

| Run | Steps 1 to 6 | Hook switches between model calls | Adapter copies on device, MiB | torch peak, MiB |
| --- | --- | --- | --- | --- |
| no LoRA, last run | 15.63, 15.31, 15.31, 15.32, 15.32, 15.32 | 0 | 0 | 1522 |
| reference A at 1 | 17.14, 16.82, 16.82, 16.82, 16.81, 16.81 | 0 | 0 | 2840 |
| hook on-off | 18.44, 16.77, 16.81, 15.33, 15.34, 15.34 | 12 | 580 | 3131 |
| hook positive-only-A | 17.51, 16.05, 16.05, 16.06, 16.05, 16.06 | 11 | 290 | 2838 |
| hook positive-A-negative-B | 18.35, 16.80, 16.79, 16.80, 16.79, 16.79 | 11 | 580 | 3131 |
| reference crossed-alternating | 17.22, 16.80, 16.80, 16.79, 16.80, 16.80 | 0 | 0 | 3131 |
| hook crossed-alternating | 18.64, 17.19, 17.07, 17.07, 17.09, 17.07 | 16 | 1159 | 3712 |
| hook A-B-alternating | 18.61, 17.19, 17.09, 17.08, 17.08, 17.07 | 16 | 1159 | 3712 |

- Switching the LoRA at every model call costs nothing measurable while the adapter
  copies fit: 8.40 s per step with ten switches against 8.40 s for one LoRA held.
- The hook code keeps device copies of a hook's matrices from its first use to the end
  of the sampling run, 290 MiB per hook here. The harness gives each conditioning its
  own hook group, so at CFG 2 a LoRA on both conditionings is two hooks (580 MiB) and
  two LoRAs on both are four (1159 MiB). The reference holds one copy per LoRA and
  peaks 581 MiB lower in torch allocations in the two evaluations with four hooks.
- With four hooks' copies on the device the dynamic patcher reports 18497 to 18529 MiB
  loaded instead of 19425 MiB, and a step takes 17.07 s against 16.80 s for the
  reference (1.6 percent). With one or two hooks the step times equal the reference's.
- One sample per run, so these are not medians.

### Limits of this reference

- The reference and the hook code both compute a LoRA's contribution with the
  adapter's `h()`. What the reference fixes independently is which LoRA acts at which
  model call at which strength, on a sampler that is never restarted.
- A and B are synthetic. No trained LoRA for this model was found on SidePC (lane
  models, the workspace and Documents ComfyUI `loras` folders, the Dinkster application
  data).
- No model call carries both conditionings: the library ran them as separate calls in
  every run. The reference stops with an error if a call ever carries conditionings
  that need different strengths; it did not happen.
- `run11` is at the small size. An earlier small `euler` pass (`run8`, not included)
  gave the same verdicts but failed its own cleanup check, which counted any layer whose
  forward had been reassigned. The library's static bypass restores a layer by assigning
  its own forward back, so the check now accepts exactly that.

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
- Hosted CI on draft pull request 472 of Kosinkadink/dinkster-inference at the
  candidate: `package-and-test` and `build` pass.

## Limits

- The restarted chain is a reference for `euler` only. A sampler that keeps history
  between steps has no exact multi-call reference; see `RES_MULTISTEP_HISTORY.md` on
  branch `sampling-split-reference-2374-evidence`. The uninterrupted reference covers
  `res_multistep`; other samplers were not run.
- Not run here: both conditionings in one model call, two LoRAs on the model in the
  same call, a real trained LoRA, masks, context windows, multi-GPU clones, a BF16
  checkpoint, Linux, other GPUs, decoded output quality.
- The limits of the earlier evidence still hold: layers that run while conditioning is
  prepared are outside any hook, and the adapter matrices are ordinary device tensors
  held on the model object for one sampling run.
