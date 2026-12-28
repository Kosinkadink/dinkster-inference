# Seeded step noise for the churn samplers and Sampler LCM Upscale

The library no longer recognizes the initial noise by drawing it again: the caller's
generator is carried to the steps. `../step_noise_carried` has that behavior and its
measurements. This file describes 798570b9 with pack 0222d3ba and earlier.

`euler`, `heun`, `dpm_2` and `heunpp2` with `s_churn` above 0, and the sampling pack's
Sampler LCM Upscale, add noise during the steps with a bare `torch.randn_like`. On main
that draw followed the seed only because `prepare_noise` seeded torch's global streams.
Branch `execution-context-2374` stops seeding them, so these five paths would depend on
whatever the process drew before.

The fixes give each sampling call one generator of its own, on the latent's device:

- dinkster-inference `churn-noise-seed-2374` at 29953f90a70843058c41560a2cb09806cfa167af,
  on `execution-context-2374` at 5de3ffc50a5b25f1a7965fbbe1775c3ea2383822:
  `step_noise_sampler` in `dinkster_inference/k_diffusion/sampling.py`, used by the four
  samplers.
- dinkster-nodes `lcm-upscale-seed-2374` at 4ceb063d31425885716550ad3b7db071b644412c,
  on main 3be6c067: the same logic inside the sampling pack, which needs no new library
  function and so also works with the released library.

Everything below was measured on 070c6daddefccef1f086676b7b3a8445dd6542bc and
d9e4798c929787eb9c11409985720921c294794e. The heads differ from them by docstring
text only.

## Result

28 cases: five sampler settings on the library side (the four samplers with
`s_churn=3`, and `euler` with churn only at sigma 1.5 and below) and Sampler LCM
Upscale at scale 1.0 and 2.0, each with ordinary noise and with noise taken by batch
index `[0, 1]`, `[3, 5]` and `[5]`.

| Checkouts | CUDA, serial values against main | CPU, serial values against main | Independent of other draws and of parallel calls |
| --- | --- | --- | --- |
| main 65e50087 with pack 3be6c067 | reference | reference | no: changes with draws after noise preparation, and in parallel threads |
| `execution-context-2374` 5de3ffc5 without the fix | all 28 differ | all 28 differ | no: also changes with the prior state |
| fixed: 070c6dad with pack d9e4798c | all 28 equal | 14 equal, 14 differ | yes, all 28 on both devices |
| main 65e50087 with fixed pack d9e4798c | LCM Upscale: all 8 equal | LCM Upscale: 4 equal, 4 differ | LCM Upscale yes; the churn samplers as on main |

The 14 CPU cases that differ are the ones with noise taken by batch index `[3, 5]` and
`[5]`, in every sampler (relative difference 0.46 to 1.4, as large as a different
seed). Ordinary noise and index `[0, 1]` keep their values. Tables per checkout are in
`cpu_summary.txt` and `cuda_summary.txt`.

"Independent" means all of: a repeated call is equal, another seed changes the result,
the state of the global streams before noise preparation does not matter, unrelated
global draws before and after noise preparation do not matter, and two calls in
parallel threads each return their serial value.

## Why the CPU cases with later batch indices change

On CUDA the global stream that the churn draw used on main started at the seed, since
the initial noise is always drawn on the CPU. A private CUDA generator seeded with the
seed reproduces it in every case.

On the CPU the global stream had already produced the initial noise. The fix draws one
tensor of the initial noise's shape from its generator and, when that equals the noise
the sampler was given, continues from there. That holds for ordinary noise. For noise
taken by batch index, `prepare_noise` draws one sample per index up to the largest
index and keeps the requested ones, so the stream stands after `max(index) + 1`
single-sample draws (`position_main_65e50087.txt`: replaying that many draws reproduces
main's next draw in all six indexed cases). The sampler does not receive the indices, so it
cannot tell where the stream stood; the fix then uses a stream with its own seed
offset. Index `[0, 1]` keeps its values in these cases only because two single-sample
draws of 256 elements equal one draw of 512; with 84 elements per sample they do not.

Two simpler variants were rejected because they are wrong, and the new tests fail for
both: a CPU stream that starts at the seed would add the initial noise again as the
first churn draw, and always skipping one draw would do the same for a sample taken at
batch index k at draw k - 1.

## The CPU difference is accepted

The changed CPU values stay. Keeping them would take either the batch indices passed
through four sampling signatures or a search for the stream position, and neither is
done.

What changes and what does not, step by step (`steps_cpu_main_against_fixed.txt`, from
`step_noise_steps.py`: digests of the initial noise and of the latent at every step,
main 65e50087 against the fix, no CUDA device visible to the interpreter):

- The initial noise is equal in all 29 cases. The fix does not draw it.
- Ordinary noise, and noise taken by batch index `[0, 1]` at this size: every step and
  the result are equal.
- Noise taken by batch index `[3, 5]` or `[5]`, and a latent of two tensors: every draw
  during the steps differs, from the first one on. The steps before the first draw are
  equal: with churn at every step the first step already differs, with churn only at
  sigma 1.5 and below the first four of eight steps are equal, and Sampler LCM Upscale,
  which adds noise after each step but the last, has an equal first step.
- Sampler LCM Upscale raises on a latent of two tensors on main and with the fix alike.

A latent of several tensors takes the offset stream because its initial noise reaches
the sampler packed into one tensor, which is not one draw from the seed. On CUDA no
value changes.

## Latents kept in float16 or bfloat16

`prepare_noise` draws the initial noise in float32 and stores it in the latent's dtype,
and sampling makes it float32 again. On 29953f90 with pack 4ceb063d the step noise
sampler compared the initial noise with a fresh float32 draw. A latent kept in float16
or bfloat16 no longer equals that draw, so on CPU every such run took the offset stream
and differed from main from the first step-noise draw on: 18 of 18 cases, six samplers
on three latents (`dtype_cpu_main_against_fixed_before.txt`).

On 798570b9 with pack 0222d3ba the first draw is compared in each precision a latent
can have kept it in: float32, float16 and bfloat16. All 18 cases then equal main at
every step (`dtype_cpu_main_against_fixed_precision.txt`), and the 30 earlier cases
have the digests they had before the change. The accepted difference above is
unchanged. CUDA is unaffected: the comparison exists on CPU only and the change is
inside it.

`step_noise_steps.py` gained the three latents (ordinary noise in bfloat16 and float16,
index `[0, 1]` in bfloat16) and hashes raw bytes so bfloat16 can be recorded; float32
digests are the same as before. The JSON files are `dtype_cpu_main.json` (main
65e50087, pack 3be6c067), `dtype_cpu_fixed_before.json` and
`dtype_cpu_fixed_precision.json`. No CUDA device was visible
(`CUDA_VISIBLE_DEVICES=-1`, `DINKSTER_ACCELERATOR=cpu`, zero devices in the
interpreter).

Tests: `tests-unit/step_noise_test.py` now runs the serial-value test for the three
precisions (4 passed); with the earlier comparison restored the float16 and bfloat16
cases fail. The LCM Upscale test in dinkster-nodes does the same (9 passed in its file;
the two half-precision cases fail on the earlier comparison). Hosted checks are green
on 798570b9 and 0222d3ba.

## Without churn

`no_churn_outputs.py` runs the four samplers at `s_churn=0`, with and without a seed,
on main 65e50087, the base 5de3ffc5 and the fix 070c6dad (`no_churn_cpu_*.txt`). All
eight outputs are the same on the three checkouts. `euler`, `heun` and `dpm_2` draw
nothing without churn. `heunpp2` draws once per step whether or not it uses the draw,
as upstream does: on main and on the base that advances the global stream even at
`s_churn=0`, and with the fix the draw is private and the global stream is untouched.
The fix replaces that draw one for one, so `heunpp2` draws as often per step as on
main.

## Image noise node

The ported Image Add Noise node (`ImageAddNoise` in the image pack) seeded the global
stream with `torch.manual_seed(seed)` and drew from it. dinkster-nodes
`image-noise-seed-2374` gives it a CPU generator of its own. The values are the same:
a private generator and the seeded global stream agree for seeds 0, 123, 739, 2^32,
2^63 - 1, 2^63 and 2^64 - 1 at two shapes, and the new test's value assertion passes on
main's source while its global stream assertion fails there.

## Method

`step_noise_outputs.py` samples 8 steps on a small model (denoised = input / 2,
`ModelSamplingDiscrete` with EPS) through `prepare_noise` and `CFGGuider.sample` as
the nodes do, with a 2x4x8x8 latent (1x4x8x8 for index `[5]`). Per case it records the
serial output, a repeat, another seed, another prior global seed, unrelated global
draws before and after noise preparation, and two calls in parallel threads whose
model calls interleave. `step_noise_compare.py` compares the serial outputs of a
checkout pair value by value and prints the tables. `step_noise_claimed.ps1` runs the
four checkout pairs one process at a time and holds the GPU claim for CUDA.
`step_noise_position.py` prints where main's CPU stream stands after `prepare_noise`.

SidePC, Windows 11, Python 3.12.14, torch 2.16.0+cu132. CUDA: RTX 3090
(GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under the exclusive claim. CPU: no CUDA
device visible (`CUDA_VISIBLE_DEVICES=-1`). `*.log` files are stored as `*.txt`.

## Checks

- dinkster-inference 070c6dad, and again on 29953f90: `tests-unit/step_noise_test.py` 2 passed, `ruff check`,
  `tools/check_library_files.py` and `tools/check_dependencies.py` pass. The pytest
  list of the CI workflow on Windows without a CUDA device, checkout on `PYTHONPATH`:
  911 passed, 19 skipped, 16 failed, 22 errors; on the base 5de3ffc5: 909 passed, 19
  skipped, 16 failed, 22 errors. The 38 failing and erroring test IDs are the same on
  both (`ci_list_fixed.txt`, `ci_list_base.txt`); the two extra passes are the new
  tests.
- dinkster-nodes d9e4798c: `ruff check`, `ruff format --check`, `pyright` 0 errors,
  sampling package tests 34 passed. On 4ceb063d: `ruff check`, `ruff format --check`
  and the 34 package tests again. Root tests without a CUDA device: 1587 passed, 3
  skipped, 1 failed: `tests/test_library_publication.py::test_preflight_accepts_versions_published_by_the_bound_owner`
  lost its connection to the test's local HTTP server (WinError 10053). That file
  passes when run again (14 passed), and an earlier full run passed all 1588.
- `cpu_test_lists.ps1` runs the library lists. An empty `CUDA_VISIBLE_DEVICES` does not
  hide the device from torch 2.16.0+cu132 on this host; `-1` does.
- Hosted: draft pull requests carry the hosted checks: dinkster-inference 483 (on
  `execution-context-2374`) and dinkster-nodes 612 (on main).

## Limits

- A small synthetic model; no real checkpoint.
- Not run: MPS, XPU and other devices, masks, a latent of several tensors on CUDA.
- The sampling pack version 0.0.35 is also the version draft dinkster-nodes pull
  request 608 uses, for different contents. The two merge cleanly because the version
  lines are identical, so whichever lands second must take the next number first.
  Pull request 612 says so.
