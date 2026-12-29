# The noise stream as an argument of the sampling call, made by the sampling nodes

dinkster-inference `churn-noise-seed-2374` at a6ac42a70b19672e1f90b188c3ec23fe8f8c18ba
(draft pull request 483) with dinkster-nodes `step-noise-generator-2374` at
3692484215aa0d5b49b6e38fe64db77cdcfce8ae.

CPU only. The CUDA path of `step_noise_sampler` is the code measured on CUDA at b1095058
(`../step_noise_carried`) and was not run again.

## What changed since `../step_noise_carried`

- Library: the generator of the initial noise was held on the guider for the length of
  a sampling call. It is now an argument: `CFGGuider.sample(..., noise_generator=...)`
  passes it to `outer_sample` and `inner_sample`, `inner_sample` puts it in the
  `extra_args` of a `KSAMPLER`, and `KSAMPLER.sample` takes it out again and sets it on
  the per-call `KSamplerX0Inpaint` beside `noise`. It is passed only when the caller
  gave one, so wrappers and guiders written without the argument are called as before,
  and a sampler that is not a `KSAMPLER`, which passes `extra_args` to the model, is not
  given it. Nothing is drawn again, no tensor carries it and nothing shared between
  calls holds it.
- Nodes: K Sampler, K Sampler Advanced and Sampler Custom create the generator, draw
  the initial noise from it with `prepare_noise(..., generator=...)` and pass it to
  sampling (`noise_with_stream` in the sampling pack). Sampler LCM Upscale draws through
  the library's `step_noise_sampler`; its own copy, which recognized the initial noise
  by drawing it again, is removed. No node input, output or default changes.

## Through the nodes: `nodes_summary.txt`

`step_noise_nodes.py` calls the node classes on a small model (denoised = input / 2), 8
steps, against main (dinkster-inference 65e50087914ed42fbd3d9325120263908c3180fe,
sampling pack 3be6c0673d7eaaf11ab2e32b77b9511475af7772).

| Node | Cases | Serial values | Independence |
| --- | --- | --- | --- |
| Sampler Custom, four churn samplers, late churn, LCM Upscale 1.0 and 2.0, with ordinary noise and batch index `[0, 1]`, `[3, 5]`, `[5]` | 28 | all equal main | all hold |
| Sampler Custom, `euler` with churn and LCM Upscale, latent kept in float16 and bfloat16, ordinary and `[3, 5]` | 8 | all equal main | all hold |
| K Sampler, `euler`, `euler_ancestral`, `heunpp2`, `dpmpp_sde`, ordinary and `[3, 5]` | 8 | all equal main | all hold |
| Sampler Custom Advanced with Random Noise, `euler` with churn and LCM Upscale 1.0, ordinary and `[3, 5]` | 4 | all differ from main | all hold |

"Independence" is all of: a repeated call is equal, another seed changes the result, the
global stream's state before the node does not matter, unrelated global draws before the
node and inside every model call do not matter, the node leaves the global stream as it
found it, and two node calls in parallel threads whose model calls interleave each
return their serial value. On main the 40 step-noise cases change with global draws
inside model calls and in parallel threads, and all 48 advance the global stream.

The 4 that differ are the fallback: Sampler Custom Advanced takes its noise from a NOISE
value through `generate_noise(latent)`, which returns a tensor, and so has no stream to
hand on. Its step noise comes from a private CPU generator seeded with the seed plus 2:
repeatable and independent, with other values than main. The initial noise is the same.

## Library calls: `cpu_summary.txt`, `steps_cpu_main_against_*.txt`

The matrix of `../step_noise_carried` on the new head, calls made by the script:

- Generator handed on: all 28 cases equal main and hold independence. Per step, on eight
  latents including a latent of two tensors and bfloat16 and float16 latents, the initial
  noise, all 8 steps and the result equal main in 47 of 48 cases; the remaining one,
  LCM Upscale on a latent of two tensors, raises the same `ValueError` on main.
- Generator not handed on: the initial noise equals main and every case differs from its
  first step draw on (28 of 28, where b1095058 with the pack's own helper had 24),
  because LCM Upscale no longer recognizes its noise by drawing it again.
- Without churn (`no_churn_cpu_a6ac42a7.txt`): the outputs are those of main and of
  5de3ffc5, and the global stream is untouched.

## Tests: `test_lists.txt`

- Library `tests-unit/step_noise_test.py`: 6 passed. Three mutations each fail a test:
  handing the generator to every sampler, leaving it in `extra_args`, and not passing it
  from `sample` on.
- Library CI pytest list on this Windows host: 915 passed, and the same 38 failing IDs as
  the base `execution-context-2374` at 5de3ffc5.
- Nodes, with the library above first on `PYTHONPATH`: `tests/first_party_runtime` and
  the sampling pack's tests, 184 passed. `ruff check`, `ruff format --check` and
  `pyright` on the sampling pack pass.
- Nodes with the locked library 0.1.19.dev6412: 12 of those fail, because that library
  has neither `step_noise_sampler` nor the generator arguments. The nodes branch needs a
  library that contains pull request 483, and its hosted checks fail until the lock has
  one.

## Limits

- A small synthetic model; no real checkpoint. CPU only.
- Main is 65e50087 for the library and 3be6c067 for the nodes, not the newest commit of
  either default branch.
- Sampler Custom Advanced keeps the fallback stream. Handing a stream on there needs a
  way for a NOISE value to give it, which is an interface other packs implement.
- A guider or an outer-sample wrapper that calls on without the keyword arguments it
  received drops the generator, and the call then takes the fallback stream.
- Not run: masks, MPS, XPU and other devices.
