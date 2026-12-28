# Full sampling against split and resumed sampling: MiniMax H3

Sampling N steps in one call, against the same steps as two calls where the first stops
with leftover noise and the second resumes from its output with no noise added.
Library: dinkster-inference origin/main 65e50087914ed42fbd3d9325120263908c3180fe,
unchanged.

## Result

- Split and resumed sampling is the same computation as full sampling. With the sampler
  state handed over bit for bit, the split run equals the full run bit for bit: every
  model input, every model output and the final latent, for a split after step 1 and
  after step 2 (`run4-exact`).
- The ordinary handoff is not bit exact. A sampling call returns its state divided out
  of the noise scale and passed through the latent format; the next call scales it
  back. In float32 that round trip moves 57026 to 85182 of the state's 642432 elements
  by one step (relative difference 1.9e-8 to 2.8e-8, largest 2.4e-7).
- The model turns any such difference into a difference of a few percent. Moving every
  element of a model input by one float32 step (relative 8.8e-8) changes the model's
  output by 7.4%, 4.3%, 2.1% and 1.8% at sigma 1.0, 0.973, 0.923 and 0.8
  (`run3-perturb`). The split run's difference from the full run at sigma 0.923 is 2.1%
  to 2.2%: the same size.
- So the difference between a two-call run and a one-call run is rounding at the
  handoff, amplified by the model. It is not the schedule, the noise, the conditioning,
  placement, or the fused linear call.

## Setup

- SidePC, Windows 11, RTX 3090 24 GB (GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under
  the exclusive GPU claim, one process at a time. Python 3.12, torch 2.16.0+cu132,
  comfy-kitchen 0.2.45, comfy-aimdo 0.6.2.
- `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (mixed precision, INT8, computed
  in bfloat16), 480x832, 56 frames, seed 2374, CFG 1, the encoded reference clip with
  CodecOPSD pruning at 0.7. 4 steps, `simple` schedule: sigmas 1.0, 0.973, 0.923, 0.8,
  0.0. Sampler `euler` unless a run says otherwise.
- `split_gpu.py --out <dir> --runs <labels>` runs the cases; `split_gpu_chain.ps1` holds
  the claim. `summarize.py` prints `summary.txt` from the `results.json` files. The
  script's `run.log` and `chain.log` are stored as `run.txt` and `chain.txt`.
- The script grew between runs; this version reproduces all of them. Every run wraps
  `apply_model` and records each call's sigma, input and output.

Run labels: `full-a`, `full-b` one call; `splitN` two calls through `CFGGuider.sample`
with the caller slicing the sigmas after step N, as Sampler Custom Advanced does;
`ksplitN` the same through `sample.sample` with `start_step` and `last_step`, as
K Sampler (Advanced) does; `osplitN` a split whose model calls are handed the whole
schedule as `sample_sigmas`; `xsplitN` a split whose second call starts from the first
call's state itself; `repeat` evaluates every model call twice; `perturb` evaluates
every model call again with its input moved by one float32 step.

## What was ruled out

| Question | Run | Result |
| --- | --- | --- |
| Is one call reproducible? | `run1-main` `full-b` | bit-identical to `full-a` |
| Does a model call depend on earlier calls in the same sampling call? | `run1-main` `repeat` | no: the second evaluation of each call is bit-identical to its first |
| Do the two ways of slicing the schedule differ? | `run1-main` `split2`, `ksplit2` | no: same digest (b3fea4e12421) |
| Does the sliced `sample_sigmas` matter? | `run2-main` `osplit2` | no: same digest as `split2` |
| Does placement matter? | `run2-legacy` | no: `ModelPatcher` without comfy-aimdo gives the same digests as `ModelPatcherDynamic`, full (c0ffc20eb0d3) and split (b3fea4e12421) |
| Does the fused linear call matter? | `run2-forward` | no: with every layer on its module forward the split differs from the full run by the same 2.1% |
| Do the references matter? | `run2-norefs` | no: without the reference clip the first resumed call differs by 6.5% |

## Where the difference appears

Relative L2 difference of each model call against `full-a` (input, then output):

| Run | sigma 1.0 | sigma 0.973 | sigma 0.923 | sigma 0.8 | Final latent, video / audio |
| --- | --- | --- | --- | --- | --- |
| `split1` | 0, 0 | 1.9e-8, 2.0e-8 | 2.1e-8, 2.1% | 0.34%, 2.0% | 1.9% / 3.8% |
| `split2` | 0, 0 | 0, 0 | 2.8e-8, 2.2% | 0.36%, 2.0% | 2.0% / 3.1% |
| `xsplit1` | 0, 0 | 0, 0 | 0, 0 | 0, 0 | identical |
| `xsplit2` | 0, 0 | 0, 0 | 0, 0 | 0, 0 | identical |

In `split1` the first call after the handoff (sigma 0.973) receives the rounded state
and returns the same velocity as the full run; the next call does not. A changed input
does not always change the output, and when it does the change is of the size above.
Moving one element of an input by one step left the output bit-identical in three
calls of four and changed it by 7.8e-11 in the fourth (`run3-perturb`).

## Limits

- A sampler that carries history across steps cannot be resumed into the same
  computation. `res_multistep` with the exact handoff matches the full run up to the
  first resumed step and differs from the second (5.8% input, 8.1% video and 37% audio
  in the final latent, `run5-multistep`). An exact two-call reference exists only for
  samplers that take one step from one state, such as `euler`.
- Not run: masks, a denoise below 1, CFG above 1, stochastic samplers, a BF16
  checkpoint, Linux, other GPUs. Whether the few percent response belongs to bfloat16
  arithmetic or to the INT8 weights was not separated.
- Reading the code, not run: with a noise mask, a resumed call holds preserved regions
  at the handed-over noisy latent, where a full call re-noises the clean latent at each
  step, so the two are different computations there.

## K Sampler nodes before and after the schedule change (`nodes_before_after.*`)

`nodes_before_after.py` runs K Sampler and K Sampler (Advanced) from dinkster-nodes
origin/main 3be6c0673d7eaaf11ab2e32b77b9511475af7772 and from the branch
`sampling-split-reference-2374` on the CPU fixture model: 6 samplers, 5 schedulers,
plain, masked with batch indices, empty and two-stream latents, denoise 1.0, 0.6 and
0.0, with and without negative conditioning, and for the advanced node every
combination of add noise, start 0, 1, 3, 10, end 0, 2, 4, 10000 and leftover noise.
8640 cases, none raises. 8616 give the same latent, entries and model inputs. The 24
that differ are K Sampler without negative conditioning on `ddim_uniform` at 4 steps,
where the scheduler returns 5 intervals: main ran 4 of them, the branch runs 5, as
K Sampler with negative conditioning did on main.
