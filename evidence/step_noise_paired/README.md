# Step noise through the sampling nodes, paired with an installed library wheel

dinkster-inference PR 483 (`churn-noise-seed-2374`, a6ac42a70b19672e1f90b188c3ec23fe8f8c18ba)
gives samplers that draw noise during their steps one stream per sampling call, and takes the
stream of the initial noise from the caller as the sampling argument `noise_generator`.
dinkster-nodes draft PR 621 (`step-noise-generator-2374`,
b719d23b0ed9642ce865d4a98038bf55f7670fc3) is the caller side. This folder records the two
together, on CPU on Windows, with the library installed as a wheel and not taken from a
checkout.

## What is paired

| Caller | How the stream reaches sampling |
| --- | --- |
| K Sampler, K Sampler (Advanced) with noise | the node draws the initial noise from a private CPU generator and passes that generator on |
| Sampler Custom with `add_noise` | same |
| Sampler Custom Advanced with Random Noise | the node asks the Random Noise source for its noise together with the generator it came from, and passes it to the guider |
| Sampler LCM Upscale | draws its added noise through the library's `step_noise_sampler`, which the four churn samplers use too |

Without initial noise (K Sampler (Advanced) with `add_noise` disabled, Disable Noise, a noise
source of another pack, a guider whose `sample` does not take the argument) nothing is handed
on and the library uses the seed's fallback stream. Main had no defined value there: it drew
from whatever state torch's global stream was in.

## Installed wheel

- Built from a6ac42a70b19672e1f90b188c3ec23fe8f8c18ba with `python -m build --wheel`:
  `dinkster_inference-0.1.2-py3-none-any.whl`, sha256
  c42d9f8ad5e1365abc1322061ef66c5f04c0933c8d40ea9577c15823e24be286. Not published anywhere.
- Installed with `uv pip install --no-deps --force-reinstall` into the environment of the
  dinkster-nodes checkout at b719d23b, in place of the locked 0.1.19.dev6412. The candidate
  runs set no `PYTHONPATH`; `nodes_candidate.json` records the installed version, the wheel
  and its hash as python reports them.
- Main for the comparison: dinkster-inference 65e50087914ed42fbd3d9325120263908c3180fe and
  dinkster-nodes 3be6c0673d7eaaf11ab2e32b77b9511475af7772, first on `PYTHONPATH`. Current
  mains (fc85b262266f3ee95d6ef6309ab4977530e9ef5d and 4336a52f64d309431438fad5e835de59408a8eb1)
  do not differ from those in `samplers.py`, `sample.py`, `k_diffusion/`, `model_sampling.py`
  or the sampling pack.

## Result

`step_noise_nodes_wheel.ps1` runs `step_noise_nodes.py` for main, then for the candidate, one
process at a time, and compares the saved outputs value by value (`nodes_summary.txt`).

**88 of 88 cases equal main**, for the seed and for a second seed:

| Node | Samplers | Initial noise | Cases |
| --- | --- | --- | --- |
| Sampler Custom | euler, heun, dpm_2, heunpp2 with `s_churn` 3; euler with churn below sigma 1.5; LCM Upscale at scale 1 and 2 | ordinary; indexed `[0, 1]`, `[3, 5]`, `[5]` | 28 |
| Sampler Custom | euler with `s_churn` 3, LCM Upscale | ordinary and `[3, 5]`, latent kept in float16 and bfloat16 | 8 |
| K Sampler | euler, euler_ancestral, heunpp2, dpmpp_sde | ordinary and `[3, 5]` | 8 |
| K Sampler (Advanced) | euler_ancestral, dpmpp_sde | ordinary and `[3, 5]` | 4 |
| Sampler Custom Advanced with Random Noise | the seven of the first row | the four of the first row | 28 |
| Sampler Custom Advanced with Random Noise | euler with `s_churn` 3, LCM Upscale | ordinary and `[3, 5]`, float16 and bfloat16 | 8 |
| Sampler Custom Advanced, two samplings from one Random Noise value and one guider | euler with `s_churn` 3, LCM Upscale | ordinary and `[3, 5]` | 4 |

Every candidate case also repeats, changes with the seed, does not depend on the state or on
draws of torch's global stream before the node or inside model calls, leaves the global stream
where it was, and gives the serial values when two node calls run in parallel threads with
interleaved model calls. On main 76 of the 88 depend on global draws inside model calls and on
parallel calls, and none leaves the global stream alone.

K Sampler and K Sampler (Advanced) reach the churn samplers only with `s_churn` 0, where no
step noise is drawn; their rows show the handoff changes nothing for samplers that have a
noise sampler of their own.

## Does Sampler Custom Advanced reuse a consumed generator

No. Random Noise holds a seed and nothing else. Each sampling asks it for noise, and that
request creates the generator, draws the initial noise from it and returns it to that one
sampling. The four "two samplings from one Random Noise value" rows run the node twice with
the same noise value and the same guider object: the second sampling equals the first, and
both equal main, where the second request seeded the global stream again.

Inside one sampling call the stream is continued from draw to draw, including by a wrapper
that runs the inner sampling more than once. Main's global stream continued the same way.

## Tests against the installed wheel

In the dinkster-nodes checkout at b719d23b, no `PYTHONPATH`, CUDA hidden:
`tests/first_party_runtime`, `packages/dinkster-nodes-sampling/tests` and
`tests/test_native_minimax_sampling.py` give 201 passed.

`test_noise_added_between_steps_continues_the_stream_of_the_initial_noise` covers Sampler
Custom, Sampler Custom Advanced twice from one noise value, and Sampler Custom Advanced with a
guider whose `sample` has no stream argument (it must not raise, and takes the fallback
stream), each with ordinary and indexed noise. With the Sampler Custom Advanced change
removed the two Sampler Custom Advanced cases fail; with the guider check removed the two
old-guider cases fail.

Hosted CI installs the locked library 0.1.19.dev6412, which has neither `sampling_seed` nor
`step_noise_sampler`. On b719d23b 19 tests fail there, 18 root tests and the Random Noise test
of the sampling pack, and every reported cause is one of those two missing names (the four
ordinary-host cases report a wrapped node error). They pass once a library with PR 483 is the
locked one. Format, lint and types pass.

## Not covered

- CUDA. Step noise on a non-CPU device starts a stream of that device at the seed with or
  without the handoff; `evidence/step_noise_argument` has the library-level CUDA runs.
- Rust runtime workers and native sampling.
- A real model. The model is a small fixture that returns half its input.

## Files

- `step_noise_nodes.py`, `step_noise_nodes_wheel.ps1`: the harness and its runner.
- `nodes_main.json`, `nodes_candidate.json`: per-case flags and output digests.
- `nodes_summary.txt`: the comparison. `nodes_chain.txt`: exit codes of the three steps.
