# Private generators for random operations that have no seed

Five operations drew noise from torch's process-wide random stream and have no seed input.
Each now creates a generator of its own with fresh entropy (`secrets.randbits(64)`) on the
device it draws on. The noise no longer depends on what ran earlier in the process, and the
draws no longer move the stream for whatever runs next.

| Operation | Repository and commit | Draws that share one generator |
| --- | --- | --- |
| SVD img2vid Conditioning, augmentation noise | dinkster-nodes ec066913eb75f186bc8d17955bc420bca79e04e7 | the one draw of a run |
| VOID Warped Noise | dinkster-nodes 767e6ab048a8834898a1d9a9d68d99992eeab836 | the starting field and every re-gaussianizing fill of one run |
| LTX video VAE, noise mixed into a timestep-conditioned decode | dinkster-inference 9f1ee1cd930059349ba7ee307949a83623a12a57 | the one draw of a decode call |
| LTX video VAE, spatial noise injected by decoder blocks | dinkster-inference 9f1ee1cd930059349ba7ee307949a83623a12a57 | one field per draw, shared by every sample, channel and frame as before |
| Stable Audio 3 bottleneck decode | dinkster-inference 9f1ee1cd930059349ba7ee307949a83623a12a57 | the regularizing noise and the added noise channels of one decode |

## What was checked

On CPU, the tests added with each commit call the operation twice after seeding the global
stream and assert that the stream state is unchanged, that the two results differ, and that
the noise has the strength the operation asks for. Each test fails on the unchanged source at
the stream assertion.

On CUDA (RTX 3090 `GPU-720010eb`, torch 2.16.0+cu132, under the SidePC GPU claim) the scripts
here repeat that with the CPU and the CUDA global streams both compared before and after:

| File | Result |
| --- | --- |
| `cuda_svd_ec066913eb75f186bc8d17955bc420bca79e04e7.txt` | streams unchanged, runs differ, noise std 0.248 and 0.248 for level 0.25 |
| `cuda_void_767e6ab048a8834898a1d9a9d68d99992eeab836.txt` | streams unchanged, runs differ, output std 1.005 and 1.000, later frames differ from the first |
| `cuda_vae_9f1ee1cd930059349ba7ee307949a83623a12a57.txt` | float32, float16 and bfloat16: streams unchanged, runs differ, the injected field is one field for all frames |

The CUDA scripts use small stand-ins (a fixed flow for RAFT, an identity decoder for the LTX
decode) and tensors of a few thousand values. They show that a device generator works for
these draws and dtypes; they are not decodes of real checkpoints.

## What this does not do

- A decode of the same latent gives different pixels or audio on each run, by a small amount
  (LTX mixes 2.5% noise by default; Stable Audio regularizing noise is a thousandth of the
  latent's spread). On main a decode repeats only by accident: `prepare_noise` seeds the
  global stream with the sampling seed, so sampling followed by a decode in the same run
  draws the same decode noise each time, and a decode on its own does not. Once
  `prepare_noise` stops seeding the global stream (dinkster-inference PR 464) that accident
  is gone with or without this change. ComfyUI's newer LTX decoder
  (`na_diffusion_decoder.py`) takes the other route, a generator with the fixed seed 0, so
  its decodes repeat exactly.
- Tiled or chunked decodes still draw independently per call, as before.

## Files

- `private_generator_cuda.py`: SVD and VOID checks, run from a dinkster-nodes worktree.
- `private_generator_vae_cuda.py`: LTX and Stable Audio checks, run from a dinkster-inference worktree.
- `private_generator_claimed.ps1`: takes the GPU claim, verifies the GPU UUID, runs one check.
