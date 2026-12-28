# Step noise that continues the generator of the initial noise

`euler`, `heun`, `dpm_2` and `heunpp2` with `s_churn` above 0, and the sampling pack's
Sampler LCM Upscale, draw noise during the steps. dinkster-inference
`churn-noise-seed-2374` at b10950582dd0e1d6739c360270bc2792d9b8f5aa (draft pull request
483, on `execution-context-2374`) draws it from one generator per sampling call:

- The caller that prepares the initial noise passes its CPU generator to
  `prepare_noise(..., generator=...)` and to sampling as `noise_generator`. The guider
  holds it for the call, `KSAMPLER.sample` puts it on the per-call model wrapper, and
  `step_noise_sampler` continues it for CPU draws.
- Without that generator a CPU call draws from a generator seeded with the seed plus 2.
- A non-CPU call draws from a generator on its device seeded with the seed.

Nothing is drawn again and compared, and no position in a stream is inferred.

## Result

Serial values against main 65e50087914ed42fbd3d9325120263908c3180fe with sampling pack
3be6c0673d7eaaf11ab2e32b77b9511475af7772, 28 cases: five library sampler settings and
Sampler LCM Upscale at scale 1.0 and 2.0, each with ordinary noise and with noise taken
by batch index `[0, 1]`, `[3, 5]` and `[5]`. The library is b1095058 and the pack is
`lcm-upscale-seed-2374` at 0222d3bae23b20020fb348ff81becf4ac4d3e3f1 in every row but
main's.

| Call | CPU | CUDA | Independent of other draws and of parallel calls |
| --- | --- | --- | --- |
| main | reference | reference | no: changes with draws after noise preparation, and in parallel threads |
| generator not carried | 4 equal, 24 differ | all 28 equal | yes, all 28 on both devices |
| generator carried | 24 equal, 4 differ | all 28 equal | yes, all 28 on both devices |
| generator carried, LCM Upscale on `step_noise_sampler` | all 28 equal | all 28 equal | yes, all 28 on both devices |

- Generator carried: the 20 library cases equal main on CPU, including batch index
  `[3, 5]` and `[5]`. The 4 that differ are Sampler LCM Upscale with index `[3, 5]` and
  `[5]`: the pack at 0222d3ba still uses its own helper, which recognizes ordinary
  noise by drawing it again and does not read the carried generator.
- Last row: the script replaces the pack's helper with the library's
  `step_noise_sampler` (`--shared-lcm-helper`), which is what the pack does once it can
  depend on a library that has it. No pack code was changed for this row.
- Generator not carried is what the sampling nodes do today. On CPU all 20 library
  cases then differ from main (relative difference 0.46 to 1.3); the 4 equal cases are
  Sampler LCM Upscale with ordinary noise and index `[0, 1]`, through the pack's own
  helper.

"Independent" means all of: a repeated call is equal, another seed changes the result,
the state of the global streams before noise preparation does not matter, unrelated
global draws before and after noise preparation do not matter, and two calls in
parallel threads whose model calls interleave each return their serial value.

Tables per call are in `cpu_summary.txt` and `cuda_summary.txt`.

## Every step, other latents

`step_noise_steps.py` records a digest of the initial noise and of the latent at every
step on CPU, for six sampler settings on eight latents: the four above, a latent of two
tensors, ordinary noise on a bfloat16 and on a float16 latent, and index `[0, 1]` on a
bfloat16 latent.

- Generator carried, LCM Upscale on `step_noise_sampler`
  (`steps_cpu_main_against_fixed_carried_shared_lcm.txt`): the initial noise, all 8
  steps and the result equal main in 47 of 48 cases. The remaining case, Sampler LCM
  Upscale on a latent of two tensors, raises the same `ValueError` on main.
- Generator carried, pack helper as pushed (`steps_cpu_main_against_fixed_carried.txt`):
  the same, except Sampler LCM Upscale with index `[3, 5]` and `[5]`, which differ from
  the first draw on.
- Generator not carried (`steps_cpu_main_against_fixed_uncarried.txt`): the initial
  noise is equal in every case; the library samplers differ from their first draw on,
  so with churn only at sigma 1.5 and below the first 4 of 8 steps are equal.

## Without churn

`../step_noise/no_churn_outputs.py` runs the four samplers at `s_churn=0`, with and
without a seed, on main 65e50087, on 5de3ffc5 and on b1095058, on CPU and on CUDA
(`no_churn_*.txt`). The eight outputs are the same on the three checkouts on each
device. On CPU `heunpp2` advances the global stream on main and on 5de3ffc5, because it
draws once per step whether or not it uses the draw; on b1095058 that draw is private
and the global stream is untouched.

## What the nodes still need

The carried generator reaches the samplers only when the caller passes it. In
dinkster-nodes that is not written, because it needs a released library with these
arguments:

- K Sampler and K Sampler Advanced (`standard_sampling.py`) and Sampler Custom
  (`custom_sampling.py`) prepare the noise and call sampling in one function: create the
  generator there and pass it to both calls.
- Sampler Custom Advanced takes the noise from a NOISE value through
  `generate_noise(latent)`, which returns a tensor only, and calls `sample` on a GUIDER
  value. Carrying the generator there needs a way for the NOISE value to hand it over.
  Until then its CPU step noise comes from the seed plus 2.
- Sampler LCM Upscale (draft pull request 612) replaces its own helper with
  `step_noise_sampler`.

## Method

`step_noise_outputs.py` samples 8 steps on a small model (denoised = input / 2,
`ModelSamplingDiscrete` with EPS) through `prepare_noise` and `CFGGuider.sample`, with a
2x4x8x8 latent (1x4x8x8 for index `[5]`). `--carry-generator` makes the call the way a
caller with the generator does. Per case it records the serial output, a repeat, another
seed, another prior global seed, unrelated global draws before and after noise
preparation, and two calls in parallel threads. `../step_noise/step_noise_compare.py`
compares the serial outputs with main's value by value. `step_noise_carried.ps1` runs
everything one process at a time (`chain.txt`) and holds the GPU claim for CUDA.

SidePC, Windows 11, Python 3.12.14, torch 2.16.0+cu132. CUDA: RTX 3090
(GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under the exclusive claim. CPU: no CUDA
device visible (`CUDA_VISIBLE_DEVICES=-1`, `DINKSTER_ACCELERATOR=cpu`).

b1095058 is based on `execution-context-2374` at
5de3ffc50a5b25f1a7965fbbe1775c3ea2383822. That branch is now at
852cfe19528f972a9c3c3c375ec7c3b0422267fe; the two merge without conflict, and the base
changed only `model_management.py` and `multigpu.py` in between.
`tests-unit/step_noise_test.py` on b1095058: 5 passed.

## Limits

- A small synthetic model; no real checkpoint.
- The calls are made by the script, not by the sampling nodes.
- Not run: MPS, XPU and other devices, masks, a latent of several tensors on CUDA.
