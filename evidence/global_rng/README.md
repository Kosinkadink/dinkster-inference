# Sampling paths that draw from torch's global random stream

`prepare_noise` on origin/main 65e50087914ed42fbd3d9325120263908c3180fe calls
`torch.manual_seed(seed)`, which also seeds the global stream of every device. Branch
`execution-context-2374` at c2373d6f1134afe57022cccd0a3d285f922a278a draws the noise from
its own generator instead. A sampling path that draws from the global stream without a
generator was a function of the seed before and is a function of whatever the process
drew earlier after.

## Result

With the seed passed to the sampler, as K Sampler, K Sampler (Advanced), Sampler Custom
and Sampler Custom Advanced pass it:

- All 46 sampler names of the library at their default options are unaffected: same
  result on both checkouts whatever the global stream held.
- Affected: `euler`, `heun`, `dpm_2` and `heunpp2` when `s_churn` is above 0, and the
  sampling pack's Sampler LCM Upscale node. On main their result changes when the global
  stream is reseeded between noise preparation and sampling; on the branch it depends on
  the state of the global stream before noise preparation.

With no seed passed (`seed=None`, the default of `sample.sample`, `sample_custom` and
`CFGGuider.sample`), 23 more sampler names fall back to the global stream: every sampler
that takes a noise sampler. `ddim` and the `random` inpaint option raise a `TypeError`
without a seed on both checkouts.

The initial noise is the same on both checkouts and does not depend on the prior state.

## Method

`global_rng_samplers.py` samples 6 steps on a small model (denoised = input / 2,
`ModelSamplingDiscrete` with EPS, `normal` schedule) through `prepare_noise` and
`CFGGuider.sample`. For every case it compares four runs:

- plain and repeated, with the global stream seeded with 1 before noise preparation;
- disturbed: `torch.manual_seed(999)` between noise preparation and sampling;
- another prior state: the global stream seeded with 2 before noise preparation.

Cases: every name in `samplers.SAMPLER_NAMES`, the four churn samplers with
`s_churn=3`, `euler` with a mask, `euler` with the `random` inpaint option, and Sampler
LCM Upscale from dinkster-nodes (`advanced_samplers.py` as on origin/main
3be6c0673d7eaaf11ab2e32b77b9511475af7772). Each with the seed passed and with
`seed=None`. `summary.txt` groups the results of each checkout and device. The
`library_head` of the main runs reads 492e9d1f2eca76f08f860c677e1e5bb28a89305d, an
evidence commit on 65e50087 that leaves the library unchanged.

## Read in the code, not run

- `sample_ar_video` (Sampler AR Video node) calls `torch.manual_seed(seed + ...)` before
  each of its noise draws. It does not depend on `prepare_noise`, but it reseeds the
  global stream of the whole process on every step.
- The `random` inpaint option of `KSAMPLER.sample` and the unCLIP noise augmentation
  (`q_sample` with a seed) seed the global stream the same way.
- `BatchedBrownianTree` without a seed takes one from `torch.randint` on the global
  stream.
- Outside sampling: the LTX video VAE's `decode` with timestep conditioning, and the
  Stable Audio 3 VAE when its noise options are on, draw with `torch.randn_like` and
  no generator. In a process where a sampler ran first they followed
  `prepare_noise`'s seeding.
- In dinkster-nodes at 3be6c0673d7eaaf11ab2e32b77b9511475af7772, outside the sampling
  pack: the SVD image-to-video conditioning node adds `torch.randn_like` noise when its
  augmentation level is above 0, and VOID Warped Noise draws all of its noise from the
  global stream (`_void_noise_warp.py`); neither has a seed input. The ported image
  noise node seeds the global stream with `torch.manual_seed(seed)`.

## CPU and CUDA

The CPU runs use torch 2.15.0+cpu with dinkster-nodes installed. The CUDA runs
(`global_rng_claimed.ps1`, RTX 3090, torch 2.16.0+cu132) place the model and the latent
on the GPU, where `randn_like` draws from the device's global stream. Their environment
has no dinkster-nodes, so they leave out Sampler LCM Upscale: 106 cases instead of 108.
Every case shared by both devices falls in the same class on both.

## Not run

Sampler LCM Upscale on CUDA. A real model: the small model stands in for the denoiser,
which is enough to show which paths draw from the global stream and not how far the
pictures move.
