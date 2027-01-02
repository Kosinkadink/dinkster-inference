# Dinkster inference for Python

Dinkster develops and releases this PyTorch library for loading checkpoints,
encoding prompts and media, sampling and decoding. It manages model weights
across host memory and one or more GPUs. You supply local files and call it
from Python. The editor, server, workflow queue and nodes live elsewhere.

To run a workflow, start with [Dinkster](https://github.com/Kosinkadink/Dinkster).
Its installer selects compatible packages for your device. Use the manifest
attached to [your release](https://github.com/Kosinkadink/Dinkster/releases)
to identify them. A standalone wheel or a source checkout can have different
dependencies. Leave the managed environment's pins in place.

## Use the library without the editor

The `comfy` import name aliases `dinkster_inference` modules without duplicating
model-management state.
A module this library does not provide still resolves from a ComfyUI checkout's
`comfy/` directory on `sys.path`; library modules always take precedence.

For a standalone program, activate a fresh Python 3.12 virtual environment
outside the checkout. Choose one installation below.

### NVIDIA CUDA

On Linux or Windows with a CUDA 13.0-compatible driver, install the CUDA
builds of PyTorch and torchvision first:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install dinkster-inference==0.1.22
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

### Apple Silicon (MPS)

Use native arm64 Python on macOS. The macOS PyTorch wheels include Metal
Performance Shaders (MPS). Check availability before loading weights:

```bash
python -m pip install torch torchvision dinkster-inference==0.1.22
python -c "import torch; assert torch.backends.mps.is_available()"
```

### Decode a latent on the GPU

Replace the path with a local Stable Diffusion 1.5 checkpoint containing its
VAE. This runs the decoder on a zero latent, not a text-to-image pipeline.

```python
import torch
from dinkster_inference import sd

with torch.inference_mode():
    _, _, vae, _ = sd.load_checkpoint_guess_config(
        "/path/to/v1-5-pruned-emaonly.safetensors", output_model=False, output_clip=False
    )
    assert vae.device.type in {"cuda", "mps"}
    latent = torch.zeros((1, 4, 64, 64), device=vae.device)
    image = vae.decode(latent)
    assert image.shape == (1, 512, 512, 3) and torch.isfinite(image).all()
    print(vae.device, image.shape)
```

Expect `cuda:0` or `mps` and a 512 by 512 RGB image tensor. Keep the
`torch.inference_mode()` block for inference: otherwise PyTorch can retain
activations for a backward pass. For complete workflows, see the
[Dinkster node packs](https://github.com/Kosinkadink/dinkster-nodes).

### Replace legacy sampling orchestration

`samplers.KSampler`, `sample.sample`, `sample.prepare_sampling` and
`sample.cleanup_additional_models` are removed without compatibility shims.
This applies to both `dinkster_inference.*` and `comfy.*` imports. Replace
the first two with an explicit sampler and sigma schedule, then call
`sample.sample_custom` (or use `samplers.CFGGuider` directly):

```python
from dinkster_inference import sample, samplers
# Alternatively: from comfy import sample, samplers

sigmas = samplers.calculate_sigmas(
    model.get_model_object("model_sampling"), "normal", steps
).to(model.load_device)
result = sample.sample_custom(
    model, noise, cfg, samplers.sampler_object("euler"), sigmas,
    positive, negative, latent_image, noise_mask=noise_mask,
    seed=seed, noise_generator=noise_generator,
)
```

The caller supplies the prepared noise, conditioning and latent, and retains
control of callbacks and progress through `sample_custom`'s optional arguments.
Use `samplers.SAMPLER_NAMES` and `samplers.SCHEDULER_NAMES` instead of the
removed class's menu attributes. The preparation and cleanup stubs did no
resource work: delete those calls and their unused return-value unpacking;
they need no replacement. Keep any real caller-owned cleanup.

Partial denoise and start/end windows now belong in the caller's schedule
preparation, before `sample_custom`; they are not arguments to that function.
To preserve partial denoise with `0 < denoise <= 0.9999`, build
`int(steps / denoise)` steps and retain the final `steps + 1` sigmas; values
above that threshold use the ordinary full schedule. For
`dpm_2`, `dpm_2_ancestral`, `uni_pc` and `uni_pc_bh2`, request one extra
scheduler step and remove the penultimate sigma before taking that tail.
For a window, truncate to `end_step + 1` entries, clone before setting its
last sigma to zero when forcing completion, then slice from `start_step`.
Preserve the last sigma when retaining leftover noise. Treat zero denoise
or a window with no transitions as a caller-side no-op that returns the
input latent. Keep the original seed and initial noise generator across
this preparation; do not reseed while building or slicing sigmas.

## What Dinkster builds here

Dinkster runs one workflow at a time per engine queue by default. A single
workflow can use several GPUs. If an operator raises the job limit,
`memory_reservations` lets model loading account for memory reserved by
other jobs. Each execution owns its graphs, prefetch and pinned buffers.

- [Text encoders](https://github.com/Kosinkadink/dinkster-inference/blob/main/docs/clip-execution.md) can use different device preferences per clone.
- The [VAE tiler](https://github.com/Kosinkadink/dinkster-inference/blob/main/docs/vae_tile_execution.md) can distribute tiles to decoder replicas placed by the caller.
- [ControlNet and T2I-Adapter](https://github.com/Kosinkadink/dinkster-inference/blob/main/docs/control-keyframes.md) accept keyframe schedules directly.
- `gguf` and `gguf_ops` load packed quantized weights. `sampling_seed` provides request-local noise streams.

The source tree also contains experimental [CUDA diffusion block replay](https://github.com/Kosinkadink/dinkster-inference/blob/main/docs/diffusion-block-replay.md)
and [Qwen generation placement](https://github.com/Kosinkadink/dinkster-inference/blob/main/docs/qwen-generation-placement.md).
The released wheel and editor may not expose these controls.

## Contribute

Report bugs and propose features in the [Dinkster issue tracker](https://github.com/Kosinkadink/Dinkster/issues).
Send code directly to [dinkster-inference](https://github.com/Kosinkadink/dinkster-inference/pulls),
including fixes that also apply to ComfyUI.

First-party tests run only on standard GIL CPython 3.14, not the free-threaded
build. `.python-version` selects that development default for tools such as uv
and pyenv. Create a test environment with `uv venv --python 3.14 --seed` and activate
it before running the commands below. This testing policy does not raise the
package's declared Python minimum.

Runtime dependencies are declared only in `pyproject.toml`. Install the library
with `python -m pip install .`, then install test tools
with `python -m pip install -r tests-unit/requirements.txt ruff build PyYAML`.
Run the repository checks with:

```bash
python tools/check_library_files.py
python tools/check_dependencies.py
python -m ruff check dinkster_inference comfy node_helpers.py tools
python -m pytest -q tests-unit
python -m build
```

## ComfyUI compatibility

Dinkster merges selected model-library changes from ComfyUI to support existing
checkpoints and `comfy.*` imports. The [sync ledger](https://github.com/Kosinkadink/dinkster-inference/blob/main/docs/ledger.md)
records the source commit and paths. See the [engineering rules](https://github.com/Kosinkadink/dinkster-inference/blob/main/AGENTS.md)
and [quantization format](https://github.com/Kosinkadink/dinkster-inference/blob/main/docs/quantization.md).

`tools/regenerate_upstream_library.py --baseline /path/to/recorded-upstream
--upstream /path/to/new-upstream --destination .` transforms both revisions and
merges their difference into this tree, keeping fork changes.
`tools/check_upstream_parity.py` takes the same arguments and verifies that the
difference is present. With `--differences --upstream /path/to/recorded-upstream`
it lists every file that differs from upstream; CI runs that check with
`--declared tools/fork_differences.txt` and rejects a changed upstream file
that is not declared there.

`tools/library_files.txt` lists every tracked file. The scheduled sync adds and
removes the entries of files that upstream added or removed and names them in
its pull request. Any other new file needs an entry in the pull request that
adds it. Packaging includes only Python modules and runtime JSON, tokenizer
model and text resources.

`tools/compare_workflows.py` compares the installed wheel against a clean
ComfyUI checkout at the ledger's commit, in separate processes with the same
interpreter, models, seed and deterministic settings. `--help` lists its
inputs. It downloads nothing; a missing model file, a worker error or a
non-finite value is a failure, and the exit status is zero only when every
selected case is identical. `comparison.json` in the output directory records
input hashes, package provenance and per-case differences.

## Releases

Stable releases ship on [PyPI](https://pypi.org/project/dinkster-inference/)
as wheels and source distributions. `main` can be ahead of PyPI. Passing CI
alone does not publish a release. The release workflow builds and attests
development wheels without uploading them to PyPI.

Release tags set the built version without changing the source commit.
Distributions contain `dinkster_inference/_release.json` with the version,
inference source commit and upstream commit. Annotated tags record the same
identity. To inspect an installed release:

```python
from importlib.resources import files
print(files("dinkster_inference").joinpath("_release.json").read_text())
```

## Acknowledgements

This library started from the `comfy` package of [ComfyUI](https://github.com/Comfy-Org/ComfyUI).
comfyanonymous created ComfyUI and wrote much of its model loading, sampling
and patching code. Rattus contributed memory management and dynamic offloading,
and kijai contributed model support. Other contributors include Chenlei Hu,
chaObserv, BlenderNeko, Simon Lui, Kohaku-Blueleaf and blepping. Run
`git shortlog -sn HEAD -- comfy dinkster_inference` for the history.

Source licensing is GPL-3.0; see [LICENSE](LICENSE).
