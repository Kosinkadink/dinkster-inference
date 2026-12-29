# Step noise through the sampling nodes, paired with an installed library wheel

dinkster-inference PR 483 (`churn-noise-seed-2374`, a6ac42a70b19672e1f90b188c3ec23fe8f8c18ba)
gives samplers that draw noise during their steps one stream per sampling call, and takes the
stream of the initial noise from the caller as the sampling argument `noise_generator`.
dinkster-nodes draft PR 621 (`step-noise-generator-2374`,
f982d0bad5365bd2b2d37f676c55aad2db494c6f) is the caller side. This folder records the two
together, on CPU on Windows, with the library installed as a wheel and not taken from a
checkout.

## What is paired

| Caller | How the stream reaches sampling |
| --- | --- |
| K Sampler, K Sampler (Advanced) with noise | the node draws the initial noise from a private CPU generator and passes that generator on |
| Sampler Custom with `add_noise` | same |
| Sampler Custom Advanced with Random Noise | the node asks the noise source for `generate_noise_with_generator`, an optional method that returns the noise and the CPU generator it was drawn from, advanced past it, and passes that generator to the guider |
| Sampler LCM Upscale | draws its added noise through the library's `step_noise_sampler`, which the four churn samplers use too |

Random Noise defines the method; `generate_noise` still returns the tensor alone and is what
Add Noise and every other caller use. A noise source that defines `generate_noise` alone
(Disable Noise, VOID Warped Noise Source, a source of another pack) is called as before, and
no generator is made for it. There, and for K Sampler (Advanced) with `add_noise` disabled or
a guider whose `sample` does not take the argument, nothing is handed on and the library uses
the seed's fallback stream.

Random Noise holds a seed and no generator. The method makes a generator on every call, so
nothing is kept on a noise value that several samplers share, and no noise is drawn twice.

## Installed wheel

- Built from a6ac42a70b19672e1f90b188c3ec23fe8f8c18ba with `python -m build --wheel`:
  `dinkster_inference-0.1.2-py3-none-any.whl`, sha256
  c42d9f8ad5e1365abc1322061ef66c5f04c0933c8d40ea9577c15823e24be286. Not published anywhere.
- Installed with `uv pip install --no-deps --force-reinstall` into the environment of the
  dinkster-nodes checkout at f982d0ba, in place of the locked 0.1.19.dev6412. The candidate
  runs set no `PYTHONPATH`; `nodes_candidate.json` records the installed version, the wheel
  and its hash as python reports them.
- Main for the comparison: dinkster-inference 65e50087914ed42fbd3d9325120263908c3180fe and
  dinkster-nodes 3be6c0673d7eaaf11ab2e32b77b9511475af7772, first on `PYTHONPATH`. Current
  mains (fc85b262266f3ee95d6ef6309ab4977530e9ef5d and 4336a52f64d309431438fad5e835de59408a8eb1)
  do not differ from those in `samplers.py`, `sample.py`, `k_diffusion/`, `model_sampling.py`,
  the sampling pack or the VOID noise source.

## Result

`step_noise_nodes_wheel.ps1` runs `step_noise_nodes.py` for main, then for the candidate, one
process at a time, and compares the saved outputs value by value (`nodes_summary.txt`).

104 cases. **The 88 cases of the table equal main**, for the seed and for a second seed; the
16 others are in the two sections after it:

| Node | Samplers | Initial noise | Cases |
| --- | --- | --- | --- |
| Sampler Custom | euler, heun, dpm_2, heunpp2 with `s_churn` 3; euler with churn below sigma 1.5; LCM Upscale at scale 1 and 2 | ordinary; indexed `[0, 1]`, `[3, 5]`, `[5]` | 28 |
| Sampler Custom | euler with `s_churn` 3, LCM Upscale | ordinary and `[3, 5]`, latent kept in float16 and bfloat16 | 8 |
| K Sampler | euler, euler_ancestral, heunpp2, dpmpp_sde | ordinary and `[3, 5]` | 8 |
| K Sampler (Advanced) | euler_ancestral, dpmpp_sde | ordinary and `[3, 5]` | 4 |
| Sampler Custom Advanced with Random Noise | the seven of the first row | the four of the first row | 28 |
| Sampler Custom Advanced with Random Noise | euler with `s_churn` 3, LCM Upscale | ordinary and `[3, 5]`, float16 and bfloat16 | 8 |
| Sampler Custom Advanced, two samplings from one Random Noise value and one guider | euler with `s_churn` 3, LCM Upscale | ordinary and `[3, 5]` | 4 |

Every one of the 104 candidate cases also repeats, does not depend on the state or on draws
of torch's global stream before the node or inside model calls, leaves the global stream
where it was, and gives the serial values when two node calls run in parallel threads with
interleaved model calls. 100 change with the seed; the 4 Disable Noise cases have nothing
that depends on it. On main 76 of the 88 depend on global draws inside model calls and on
parallel calls, and none leaves the global stream alone.

For every Sampler Custom Advanced case the guider records whether a generator arrived with
the sampling call: yes in the 44 Random Noise cases of the candidate, no in its 12 cases
with another source, and no everywhere on main.

## One Random Noise value in two interleaved samplings

4 cases (euler with `s_churn` 3 and LCM Upscale, ordinary and `[3, 5]`). One Random Noise
value feeds two Sampler Custom Advanced calls in parallel threads, each on a model and guider
of its own, and their model calls alternate. On the candidate both samplings equal one
sampling alone, in every variation above. On main they do not: the two samplings draw step
noise from the one global stream in whatever order their steps run, and the case neither
repeats nor equals one sampling alone. These 4 are reported as differing from main for that
reason.

## Noise sources that give noise alone

12 cases: Sampler Custom Advanced with Disable Noise, VOID Warped Noise Source and a class of
another pack that returns Random Noise's tensor and carries its seed, each with euler at
`s_churn` 3 and LCM Upscale, ordinary and `[3, 5]`.

| Source | Candidate | Main |
| --- | --- | --- |
| Disable Noise (seed 0) | no generator handed on; repeats; independent of the global stream; the output does not change with the case seed, as nothing in the call depends on it | step noise came from the global stream wherever it stood: the output changed with the prior global state and with global draws before the node |
| VOID Warped Noise Source (seed 0, noise from the case seed) | no generator handed on; repeats; independent of the global stream | as Disable Noise |
| class of another pack (case seed) | no generator handed on; repeats; independent of the global stream | repeated, because main's draw of the initial noise seeded the global stream and step noise continued it |

All 12 differ from main in value. For the first two main had no value of its own. For the
third the difference is the one PR 483 states for a call without a generator: the library no
longer seeds or reads the global stream, the place the initial noise left its stream at is
not known, and step noise comes from the seed's fallback stream. A source of another pack
gets main's values back by defining `generate_noise_with_generator`.

K Sampler and K Sampler (Advanced) reach the churn samplers only with `s_churn` 0, where no
step noise is drawn; their rows show the handoff changes nothing for samplers that have a
noise sampler of their own.

## Does Sampler Custom Advanced reuse a consumed generator

No. Random Noise holds a seed and nothing else. Each sampling asks it for noise, and that
request creates the generator, draws the initial noise from it and returns it to that one
sampling. The four "two samplings from one Random Noise value" rows run the node twice with
the same noise value and the same guider object: the second sampling equals the first, and
both equal main, where the second request seeded the global stream again. The interleaved
rows above show the same for two samplings that run at once.

Inside one sampling call the stream is continued from draw to draw, including by a wrapper
that runs the inner sampling more than once. Main's global stream continued the same way.

## Tests against the installed wheel

In the dinkster-nodes checkout at f982d0ba, no `PYTHONPATH`, CUDA hidden:
`tests/first_party_runtime`, `packages/dinkster-nodes-sampling/tests` and
`tests/test_native_minimax_sampling.py` give 203 passed.

`test_noise_added_between_steps_continues_the_stream_of_the_initial_noise` covers Sampler
Custom, Sampler Custom Advanced twice from one noise value, Sampler Custom Advanced with a
guider whose `sample` has no generator argument (it must not raise, and takes the fallback
stream), and Sampler Custom Advanced with a noise source that defines `generate_noise` alone
(fallback stream), each with ordinary and indexed noise. With the method lookup made to find
nothing the two Sampler Custom Advanced cases fail; with a generator made for a source that
offers none the two cases of that source fail, and the two old-guider cases with them.

Hosted CI installs the locked library 0.1.19.dev6412, which has neither `sampling_seed` nor
`step_noise_sampler`. On f982d0ba 21 tests fail there, 20 root tests and the Random Noise test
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
