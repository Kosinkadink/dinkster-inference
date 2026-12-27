# Scheduled model LoRA hooks on the dynamic patcher: MiniMax H3 evidence

A LoRA attached to a conditioning as a weight hook, with keyframes that change its
strength over the steps, sampled on the dynamic (AIMDO) patcher of one MiniMax H3
checkpoint. `proto` is this branch's library commit
70ef8a1d15fc69bc3dd0099a8ef4459c34ef972e; `main` is origin/main at
cae03eb35b9883203d2eb18d3b0fc9f3a13530e8.

## Setup

- SidePC, Windows 11, RTX 3090 24 GB (GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under
  the exclusive GPU claim, one process at a time. Python 3.12, torch 2.16.0+cu132,
  comfy-kitchen 0.2.45, comfy-aimdo 0.6.2.
- comfy-aimdo is initialized the way ComfyUI's entry point does it: `control.init()`
  before torch, `control.init_device(0)`, `CoreModelPatcher = ModelPatcherDynamic`,
  `aimdo_enabled = True`. No headroom or other setting is changed.
- Checkpoint `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (mixed precision,
  INT8), loaded with `sd.load_diffusion_model`. 480x832, 56 frames, seed 2374,
  `res_multistep`, `simple`, 8 steps, the encoded reference clip with CodecOPSD pruning
  at 0.7 (15067 rows).
- The LoRA is synthetic and seeded: rank 16 on each of the 250 linear layers under
  `blocks.` (579.7 MiB in float32), `up` with standard deviation 0.004, `down` with
  `1 / sqrt(in_features)`, alpha 16. A second LoRA covers the 8 linear layers of
  `token_refiner`.
- `hooks_gpu.py <proto|main> --out <dir>` runs everything; `hooks_gpu_chain.ps1` holds
  the claim and puts the checkout under test first on `PYTHONPATH`.
  It writes `run.log` and `chain.log`; they are stored here as `run.txt` and
  `chain.txt`.
  `hooks_gpu_claimed.ps1` and `hooks_gpu_modules.py` are the per-layer diagnostic used
  while developing; their output is not part of this evidence.
- `run2-proto` ran from the working tree before the commit existed, so its
  `library-head.txt` names the base and `library-status.txt` lists the changed files.
  The library files were last written before the run started (14:31:37 against a start
  at 14:32:23 local time) and were committed unchanged at 14:45:51 as 70ef8a1d, after
  the run ended at 14:44:57.

## What origin/main does (`run2-main`, `run3-main`)

| Case | Result |
| --- | --- |
| Apply a weight hook group on the dynamic patcher directly | `RuntimeError: Hooks not implemented in ModelPatcherDynamic. Please remove --fast arguments form ComfyUI startup` |
| Hooked conditioning, first thing sampled (`run3-main`) | The guider builds a second, non-dynamic copy of the model. Sampling stops at the first model call with `AssertionError` in `MixedPrecisionOps.Linear.set_weight`: weight hooks write with `inplace_update=True`, which a mixed precision linear refuses. |
| Hooked conditioning after the dynamic patcher has sampled (`run2-main`) | The second copy loads partially (8127.80 MB loaded, 11868.35 MB offloaded, 152 `Pin error.` warnings) and conditioning preparation ends with `CUDA error: out of memory`. |
| Unhooked run and static bypass LoRA at 1.0 | Same latents as on `proto`, bit for bit (SHA-256 cafcf7da4671..., 8fe09efd97a1...). |

No hooked run completes on origin/main with this checkpoint in either order, so there
is no weight-patched latent to compare the adapter path against. The comparison below
is against the existing static bypass LoRA (`sd.load_bypass_lora_for_models`), which
runs the same low-rank path from a separate implementation, and
`tests-unit/hook_bypass_test.py` compares against patched weights on float layers.

## What the branch does (`run2-proto`)

Every hooked run samples on the `ModelPatcherDynamic` that was loaded, on the loaded
model object. All checks in `run2-proto/results.json` hold:

| Question | Check | Result |
| --- | --- | --- |
| On | Hook at constant 1.0 equals static bypass at 1.0 | bit-identical (8fe09efd97a1...) |
| Changed strength | Hook at constant 0.5 equals static bypass at 0.5 | bit-identical (87a8cce0cdf3...) |
| Off | Hook at constant 0.0 equals the unhooked run | bit-identical (cafcf7da4671...) |
| Schedule | Keyframes 1.0 at 0%, 0.5 at 35%, 0.0 at 70%: multiplier on the model at each step | 1, 1, 1, 0.5, 0.5, 0.5, none, none; equals the strengths derived from `percent_to_sigma` and the step sigmas |
| Schedule | Scheduled latent differs from the constant 1.0, 0.5 and 0.0 latents | yes |
| Coverage | Each of the 250 hooked layers ran in every model call | yes |
| Isolation | CFG 2.0, hook on the positive conditioning only: adapters on the model per call | 250 for the positive call, 0 for the negative call |
| Isolation | Positive call output equals the static bypass model's positive call | bit-identical |
| Isolation | Negative call output equals the unhooked model's negative call | bit-identical |
| No lasting change | Unhooked run after all hooked runs equals the first unhooked run | bit-identical |
| No lasting change | Adapter forwards, forced-forward flags, device copies, hook patches left | none |
| Unsupported | The same LoRA with a `dora_scale` on one layer | guider takes the non-dynamic `ModelPatcher`, as on main |

The isolation runs put a zero-strength hook on the positive conditioning of the two
reference runs, so every run calls the model once per conditioning and the outputs of
single calls compare exactly.

### Time and memory, 8 steps

| Run | Seconds per later step (median) | First step, s | Peak device memory, MiB | VBAR loaded at end, MiB | torch peak allocated, MiB | Adapter copies on device, MiB |
| --- | --- | --- | --- | --- | --- | --- |
| unhooked | 7.58 | 9.00 | 23165 | 20001 | 1200 | 0 |
| static bypass 1.0 | 8.36 | 8.59 | 24217 | 19681 | 2518 | not tracked |
| hook 1.0 | 8.37 | 9.85 | 24270 | 19585 | 2809 | 290 |
| hook 0.0 | 7.65 | 8.85 | 23485 | 20001 | 1491 | 0 |
| hook scheduled | 8.38 | 9.81 | 24197 | 19201 | 3098 | 290 |
| unhooked, after hooks | 7.65 | 8.00 | 23822 | 20001 | 1787 | 0 |

One process, runs in sequence, one sample each, so these are not medians over cold
pairs. A hooked step costs the same as a static bypass step (about 10% over unhooked
for a LoRA on every block linear). A hooked run adds about 1.3 s once, before the first
step. Deciding whether the hooks can run as adapters takes 0.02 s.

## Unit tests (`unit-tests/`)

CPU, Windows, the checkout on `PYTHONPATH` instead of an installed wheel.

- `tests-unit/hook_bypass_test.py`: 2 passed. It compares the adapter path against
  patched weights on float layers and checks that unsupported hooks keep the
  non-dynamic patcher.
- The pytest list from the repository's CI workflow on the branch
  (`full_ci_list_branch.txt`): 922 passed, 3 skipped, 22 failed, 22 errors.
- The five files that hold those 44 results, run on origin/main cae03eb3 and on the
  branch (`failing_files_origin_main.txt`, `failing_files_branch.txt`): the same 44
  test IDs fail or error on both, and 69 pass on both. The errors on origin/main are
  `bash` and Python subprocess failures in the release and import-rewrite tests, a
  `None.strip` in the upstream-sync Git fixture, a cp1252 encoding error, and
  `'cuBLASModule' object has no attribute 'allow_fp16_accumulation'` in the SeedVR2
  tests.
- Not run: the hosted Linux CI. A branch push runs no workflow in this repository and
  no pull request is open.

## Limits

- Layers that run while conditioning is prepared are outside any hook. H3's
  `token_refiner` runs there: a hook LoRA on those 8 layers leaves the latent
  bit-identical to the unhooked one, while the static bypass LoRA on the same layers
  changes it. Weight-patching hooks have the same reach, since they are applied per
  model call.
- A hooked layer is called through its module forward while the hook is applied, so a
  fused caller such as `linear_input_act` takes its unfused path for that layer.
- The adapter matrices are ordinary device tensors for the length of one sampling run;
  they are not part of the VBAR and are not pinned. They are held on the model object
  between `patch_hooks` and `clean_hooks`, which is longer than one call; where they
  should live is an open question for the memory owner.
- Not run: multi-GPU clones, context windows, a real trained LoRA, a BF16 checkpoint,
  convolution layers, text encoder hooks, Linux, other GPUs, decoded output quality.
