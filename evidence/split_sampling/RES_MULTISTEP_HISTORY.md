# res_multistep needs its history to be resumed

`res_multistep` cannot be stopped after some steps and resumed by a second sampling
call into the same computation, even when the latent state is handed over bit for bit.
A restarted `res_multistep` run is therefore no reference for anything that should
equal a single call, such as a hook whose strength changes during sampling.

## What it carries between steps

`res_multistep` in `k_diffusion/sampling.py` (dinkster-inference origin/main
65e50087914ed42fbd3d9325120263908c3180fe) is a second order multistep method. Besides
the latent `x`, each step after the first uses:

- `old_denoised`: the model's denoised output of the previous step;
- `old_sigma_down`: the sigma the previous step stepped to;
- `sigmas[i - 1]`: the previous step's sigma, read from the schedule of the call.

A step with no `old_denoised` is an Euler step. A sampling call starts with
`old_denoised = None`, so the first step of every call is an Euler step, also when the
call resumes a run whose previous step exists.

## Measured (`run5-multistep`)

MiniMax H3, 4 steps, `simple`, sigmas 1.0, 0.973, 0.923, 0.8, 0.0, one call against two
calls split after step 2 with the exact state handoff (`xsplit2` in `split_gpu.py`):

| Model call | Sigma | Input against the single call | Output against the single call |
| --- | --- | --- | --- |
| 1 | 1.0 | identical | identical |
| 2 | 0.973 | identical | identical |
| 3 | 0.923 | identical | identical |
| 4 | 0.8 | 5.8% | 10.7% |

Final latent: 8.1% (video) and 37% (audio) relative difference. Call 3 is the first of
the resumed call: it receives the exact state and returns the same output, and then
takes an Euler step where the single call takes its multistep step. With `euler` the
same two calls equal the single call bit for bit (`run4-exact`).

## What an exact resume would need

The previous step's denoised output and the two previous sigmas would have to travel
with the latent from one call to the next, and the sampler would have to accept them.
Nothing in the public latent carries them, and that is left unchanged.

## Other samplers

Read in the code, not run: these samplers also start a call with empty history that
later steps read, so the same holds for them.

- `lms` (`ds`)
- `dpmpp_2m`, `dpmpp_2m_sde` (`old_denoised`), `dpmpp_2m_cfg_pp` (`old_uncond_denoised`)
- `ipndm`, `ipndm_v`, `deis` (`buffer_model`)
- `gradient_estimation` (`old_d`)
- `er_sde` (`old_denoised`, `old_denoised_d`)
- `sa_solver` (`pred_list`)

The list comes from a search for history variables set to `None` or `[]` before the
step loop; a sampler that keeps history under another name is not on it.
