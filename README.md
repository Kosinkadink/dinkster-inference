# Dinkster inference for Python

To run a workflow, start with [Dinkster](https://github.com/Kosinkadink/Dinkster).
Its installer selects a compatible version of this Python/PyTorch library and
the device dependencies. Leave those pins in place when updating Dinkster.

## Use the library without the editor

Dinkster's inference library provides model loading, sampling, conditioning,
text/image/audio encoders, device management and inference runtime resources.
The `comfy` import name aliases `dinkster_inference` modules without duplicating
model-management state. The distribution does not include an application.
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

Expect `cuda:0` or `mps` and a 512 by 512 RGB image tensor. The following
experiments describe the source tree; a released wheel or the editor may not
expose these controls. CUDA graph replay is NVIDIA-specific.

## Experimental diffusion block replay

MiniMax H3 audio-video and Flux.1 can replay resident blocks through the shared
`model_prefetch` runner. Enable the existing `diffusion_graphs` performance feature
and `cudaMallocAsync`, then set
`model.model_options["transformer_options"]["diffusion_graph_group_size"]` on the
`ModelPatcherDynamic` before loading it. Absence retains the original loading
layout even when the performance feature is enabled. An explicit `0` opts into
the graph-unit layout but runs eagerly, `1` captures eligible individual blocks,
and larger positive integers bound the number of consecutive resident blocks in
one graph. Nonresident blocks retain ordinary prefetch and eager execution.
Compare eager and replay with the same explicit layout as well as untouched
default loading when measuring performance.

Clones share existing storage. Loading an incompatible clone does not tear that
storage down to change its layout; replay is suppressed until the requested and
loaded layouts agree. A per-forward option cannot turn stale block spans into
an eligible layout. Configure a fresh load for the layout an experiment needs.

Replay uses the existing model block bodies and allocation recorder. Hooks,
replacement patches, controls, window mappings, tiling and initialized distributed
execution keep eager Python execution. Training and gradient-enabled calls do not
capture. Flux2 and H3 Image retain their existing loading layouts.

Direct `prefetch_queue_pop` calls without `graph_key` run their core eagerly,
even with `enable_graph=True`. A replay caller supplies an immutable key covering
input storage addresses, devices, dtypes, shapes, strides and captured Python
state. The grouped runner supplies input keys through `graph_inputs`; a matching
key does not bypass weight, placement or runtime-hook eligibility checks.

Cancellation is checked before each submitted group and before capture or replay,
and after the final group before returning. A submitted CUDA graph runs to
completion; Python cancellation cannot interrupt its interior. Callers retain
responsibility for the existing prefetch cleanup on cancellation and other errors.

If a completion wait fails, graph and prefetch cleanup attempts explicit CUDA
device synchronization before releasing storage, then raises the original wait
error. If completion still cannot be proven, the process retains the affected
resources and rejects reuse of those devices, including orphan-cast cleanup.
Restart the process after an unproven completion failure.

## Development and upstream sync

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

The library is generated from ComfyUI; [AGENTS.md](AGENTS.md) has the rules for
changing it and [docs/quantization.md](docs/quantization.md) specifies the
quantized checkpoint format. The [sync ledger](docs/ledger.md) records the
upstream commit and what the transform keeps.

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

## Experimental Qwen generation placement

`CLIP.generate(..., weight_split={"devices": ["cuda:0", "cuda:1"],
"counts": [12, 24]})` admits dense Qwen3 layer ranges through
`place_qwen_ranges` before whole-model loading. Counts must cover every layer;
CUDA device indices refer to the calling process. Shared admission accounts
for weights, prompt/output KV and the existing workspace floor. Callers do
not supply a separate memory budget. The scope owns loading, generation,
token callbacks and cleanup, including callback failure.

This explicit path requires an unpatched, non-dynamic dense text Qwen3 CLIP.
It returns generated token IDs and, when supplied, atomically replaces a
single-sequence ModelState with a real CPU-backed KV snapshot on success.
The ordinary helper copies incoming state before generation. Range state can
continue through new text, save_async and ModelState.open; failures leave the
input snapshot intact. Pending tokens are embedded once and placement
capacity includes retained KV, pending/new token rows and requested output.
It does not enable replay, streaming or reclaim, or fall back to one device
when admission fails. Omitting `weight_split` consumes the clone-local
`with_execution_preferences` request. Only `layer_ranges` selects sequential
placement, with explicit devices/counts; `pp` and `tp` are not remapped.
Require and Exactly refuse unsupported requests before whole-model loading;
Prefer explains unsupported-method or patcher fallback. Automatic preserves
ordinary loading. Existing shared node controls do not declare `layer_ranges`
or supply explicit device/range lists.

The ordinary AIMDO-enabled CUDA loader selects a dynamic patcher. This
prototype still refuses it: range placement has no supported transfer of its
VBAR-backed weight slots and clone lifetimes to static shard patchers. CPU
correctness does not qualify that default CUDA path. Default dense
SDClipModel generation does not forward managed state; range continuation
uses its call-local model_state path without changing default or multimodal
forwards.

## Releases

Consumers pin exact versions and PyPI wheel hashes. After a landed upstream
sync passes main CI, automation publishes an immutable `vX.Y.Z.devN` release.
`X.Y.Z` is the next patch after the latest stable inference release; `N` is the
source commit count. Tags are kept even when a package is removed from PyPI,
so a version is never reused. An hourly check detects newly contained upstream stable
tags and publishes separate stable inference patch releases. Superseded CI
completions do not publish; the next successful current-main check recovers
unpublished syncs in source order.

Release tags set the built version without changing the source commit.
Distributions contain `dinkster_inference/_release.json` with the version,
inference source commit and upstream commit. Annotated tags record the same
identity. Development/prerelease publication is wheel-only; stable releases
also include source distributions. Failed publication never moves a tag.

Trusted PyPI publication uses repository `Kosinkadink/dinkster-inference`,
workflow `release.yml`, environment `pypi`; no PyPI token is stored. Branches
and pull requests build without publishing. Source licensing is GPL-3.0; see [LICENSE](LICENSE).
