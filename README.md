# dinkster-inference

Dinkster's inference library provides model loading, sampling, conditioning,
text/image/audio encoders, device management and inference runtime resources.
The `comfy` import name aliases `dinkster_inference` modules without duplicating
model-management state. The distribution does not include an application.
A module this library does not provide still resolves from a ComfyUI checkout's
`comfy/` directory on `sys.path`; library modules always take precedence.

```bash
python -m pip install .
```

CPU callers select CPU execution before importing model management or loaders:

```python
import dinkster_inference.cli_args as cli_args
cli_args.args.cpu = True
import comfy.sd
import dinkster_inference.sd
assert comfy.sd is dinkster_inference.sd
```

## Python spatial windows

Set a spatial context handler on the model options passed to ordinary sampling:

```python
from dinkster_inference.spatial_windows import SpatialContextHandler

model_options = dict(model_options)
model_options["context_handler"] = SpatialContextHandler(
    tile_h=128, tile_w=128, overlap_h=16, overlap_w=16,
    fuse_method="pyramid",
)
```

Sizes are latent units on the last two axes of BCHW or BCTHW inputs. Zero
disables tiling on an axis. Edge tiles shift back to retain their size;
`wrap_h` and `wrap_w` instead continue across the seam. Flat and separable
pyramid weights normalize overlapping predictions, with FP32 accumulation for
low-precision inputs. When the caller supplies `multigpu_thread_pool` and
`multigpu_clones`, complete window evaluations use those existing workers,
with at most one submitted window per device. Each job selects its device's
model and removes the nested CFG pool-dispatch keys. Results are assembled in
submission order and pending jobs are drained after an error. No pool,
scheduler or allocator is created by the handler.

Worker jobs copy window-local conditioning payloads, including non-frame text,
lists and nested tensor constants, onto the assigned device before ordinary
CFG concatenation. Nested option containers and tensors, including
`sample_sigmas`, have call-local storage. Device-keyed KV caches and opaque
mutable `.to()` objects require adapters and fail explicitly on this path.
Temporal worker controls must declare `load_device`; every source chain node
must already have its corresponding device instance linked in the selected
chain. Missing, truncated or cross-device chains fail without rewiring shared
controls. Serial temporal calls retain the existing control behavior.

Pass an existing `IndexListContextHandler` as `temporal_handler` to compose
temporal windows with spatial tiles. The temporal loop assembles each spatially
fused window using its existing temporal fuse method; only spatial jobs enter
the worker pool. Intermediate spatial predictions stay FP32 on the accumulator
device until temporal fusion finishes. Without spatial composition, temporal
windows use the same bounded worker dispatch. Standalone temporal sequential sampling is unchanged;
sequential warmup with spatial composition still requires a sampling adapter
and fails explicitly.

`CONDNoiseShape` model conditioning, masks and nonwrapped regional areas follow
the same spatial coordinates. Text conditioning remains unchanged. ControlNet,
packed multimodal latents and wrapped regional areas require spatial adapters
and fail explicitly.

### Per-call window mapping

`transformer_options['context_window_mapping']` is a tuple of frozen
`WindowMapping` objects, one per modality. Each has `full_shape` (the original
latent shape) and `axes`, a tuple of frozen `WindowAxisMapping` objects. An axis
has `axis` (`temporal`, `height` or `width`), `dim` (the original tensor axis),
`indices` (ordered global latent indexes, preserving duplicates) and
`full_length`. A temporal axis with `dim=0` windows batch-axis frames; `dim=2`
windows BCTHW frames within each batch. Causal anchors, retained-row
substitutions and selected guide suffix rows are included in input order.
Temporal axes also expose `input_frame_roles`, aligned with `indices`, using
`frame`, `anchor` and `guide`. A retained row replacing an anchor has role
`frame`. Guide indexes address the original suffix after the video frames.
Spatial axes leave roles empty; BCHW rank alone does not imply frame semantics.
Composition adds spatial axes to that same mapping. Unlisted axes retain their
original order. Existing `context_window` remains available; composition keeps
the temporal object there and exposes the spatial object as
`spatial_context_window`.

The sampler supplies `cond_or_uncond` and `uuids` in actual concatenated chunk
order, and passes the chunk count as `batched_number` to controls. Repeat a
batch-axis frame mapping per chunk; map other axes independently within each
chunk. Window mapping describes coordinates before regional conditioning crops.
At control calls, `cond_areas` is an immutable tuple in actual chunk order;
each entry is `None` for an uncropped input or a clipped size-then-offset tuple
in local window coordinates. `cond_full_shape` gives the uncropped local extent
`tuple(x_in.shape[2:])`, including temporal axes where present. A control maps
each local crop through the corresponding window indexes to obtain global
coordinates. Without a window, these extents and areas describe the original
latent directly. No current-window state is stored on controls. Spatial
ControlNet still requires its conditioning adapter.

### Host fusion has a measurable cost

`intermediate_device()` defaults to CPU. Spatial fusion retains one full FP32
accumulator per conditioning branch and one FP32 H-by-W count plane. Each
worker result transfers each tile prediction to that device in model-output
dtype before FP32 promotion. Final normalization is in place, avoiding the
extra full FP32 `full / counts` allocation; final results cast on the
accumulator device before moving to the input device.

For a BF16 `[1, 4, 1024, 1024]` latent with two branches, 128-by-128 tiles and
16-unit overlap produce 81 windows. Full FP32 accumulators consume 32 MiB and
counts consume 4 MiB. If outputs are BF16 on GPU, tile D2H payload totals
20.25 MiB and final BF16 H2D payload totals 16 MiB. Allocating normalization
would create a 16 MiB FP32 temporary per branch, or 32 MiB of total allocations;
in-place normalization avoids those allocations. These are tensor payload counts, not
measured transfer traffic or total peak memory: input/conditioning movement,
model activations, tile gather/weighting buffers, output staging and allocator
overhead also contribute. Per-job conditioning and option copies add their
tensor payload sizes on each worker. Submitted results are bounded by the worker count,
not the number of windows.

For BF16 `[1, 4, 17, 1024, 1024]` inputs, temporal length 8, overlap 2 and no
causal anchor produce three 8-frame temporal windows. With the same spatial
tiles and two branches, tile D2H payload totals 486 MiB and final BF16 H2D
payload totals 272 MiB. Intermediate FP32 predictions stay on the accumulator
device; returning them to the input GPU before temporal assembly would add
768 MiB H2D and 768 MiB D2H. Temporal accumulators consume 544 MiB; an active
spatial assembly adds 256 MiB of accumulators and a 4 MiB count plane, before tile buffers and
output staging. GPU peak and throughput must be measured before claiming
memory savings or a performance improvement.

## Development and upstream sync

Runtime dependencies are declared only in `pyproject.toml`. Install test tools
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
