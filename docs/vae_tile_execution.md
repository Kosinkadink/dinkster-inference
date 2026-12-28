# Shared VAE tile execution

The shared tiler can execute tiles on caller-owned decoder replicas without
changing tile positions, feathering or accumulation order. This is a CPU-tested
scheduling primitive, not an automatic multi-device VAE placement policy.

`utils.tiled_scale_multidim` and `utils.tiled_scale` accept optional
`tile_workers`, an insertion-ordered device-to-callable mapping with the same
tile-input/decoded-output contract as `function`, and `tile_pool`, the existing
`MultiGPUThreadPool` that owns those devices. Supply both or neither. Without
them, the existing function executes serially on the calling thread. A single
tile executes on the first mapped pool worker.

`window_dispatch.ordered_device_jobs` assigns work round-robin
and admits at most one tile/result per worker. Results enter the existing
assembly loop in input order, even if later tiles finish first. Failure and
iterator closure drain submitted callbacks before returning.
No replicas or tensors survive the call through a scheduler-owned cache.

## The caller owns placement and reservations

Each callback must own an independent decoder replica. Do not share a mutable
patcher/model across callbacks or move the same model between devices. Before
dispatch, admit all replicas and their bounded working sets through the shared
reservation API. Each callback attaches to that job, enters its device and
PyTorch execution context, loads through the normal model-loading path and
returns its tile on the assembly device. Device copies must finish, or remain
covered by the reservation's stream lifetime, before that reservation ends.
The callback owns its PyTorch execution context. The composed pool adapter
joins the caller's memory job at submission and leaves on the worker thread
after the callback, including failure. The scheduler does not acquire an
independent memory allowance or create another executor.

The caller must include decoder scratch, the queued tile result per worker,
the consumed tile being assembled and the assembly buffers in its reservation.
Consumed results retained by a caller are outside the scheduler's queue bound.
Tile inputs may be views of an existing
latent and must not be credited as newly allocated memory. Stochastic decoder
callbacks need an explicit per-execution RNG contract; this change does not
provide one or combine the separate VAE RNG branch.

`sd.VAE.decode_tiled(..., tile_pool=pool)` consumes independent prepared patchers
under the existing `multigpu` additional-model key. The pool must include the
primary decoder device. The call joins the current memory job, or opens a
call-scoped job, and atomically places every device's existing decode estimate
and every replica's complete weights before loading or dispatching. Ordinary
image/video tiling then uses the shared callbacks. The image path reserves the
largest of its three tile shapes. Decode never creates replicas.

Prepare replicas outside decode with the shared loader-backed path, after the
execution owner selects the devices and before it submits decode work:

```python
from copy import copy
from dinkster_inference.multigpu import create_multigpu_deepclones, MultiGPUThreadPool

# The source loader must register patcher.cached_patcher_init. Core disk-backed
# VAE loaders register sd.load_vae_patcher or the checkpoint VAE reload factory.
prepared = copy(vae)
prepared.patcher = create_multigpu_deepclones(vae.patcher, max_gpus=2)
devices = [prepared.patcher.load_device]
devices.extend(p.load_device for p in prepared.patcher.get_additional_models_with_key("multigpu"))
pool = MultiGPUThreadPool(devices)
try:
    pixels = prepared.decode_tiled(samples, tile_pool=pool)
finally:
    pool.shutdown()
```

The shared preparation helper selects available devices relative to the source
patcher's load device, reloads independent models through `deepclone_multigpu`
and attaches them to a cloned patcher. It does not need a denoiser `BaseModel`.
The execution owner must not run preparation concurrently with use of the
source: reloading can unload the source and its clones. This is separate from
decode's atomic memory admission. Preparation propagates temporary `model_in_use`
refusals when another job has placed or loaded the source; retry after that job
ends. The wrapper copy does not reassign the shared model's current patcher.
Any caller that changes shared patcher or module state must perform its hold
check, change and placement inside one `memory_reservations.serialized`
function. A missing reload factory raises rather than
deep-copying a loaded model. Device selection and pool lifetime remain owned by
the caller; this example adds no automatic VAE routing policy.

MiniMax also accepts `sd.VAE.decode(..., tile_pool=pool)`. Its row batches become
ordered jobs without changing batch shapes, temporal rolling, trimming or
neighbor-dependent blending. `decode_tile_batch` exposes the raw spatial
decoder operation before temporal assembly and pixel finalization. The existing
serial memory-based batch choice remains the control. Noncausal or disabled
spatial tiling rejects replica dispatch. Other model-owned tilers and generic
audio tiling are not supported by this caller integration.

Caller dispatch requires an execution-owned PyTorch worker context. This
consumer starts from combined producer `6f9db9ec`, which captures the execution
wrapper before copying context variables and joining the caller's memory job.
The execution host must install its worker-capture hook before submitting work.
No local inference-mode or freeze policy is added to library code. Pool,
reservation and execution-context implementations remain unchanged from that
producer; the ordered dispatcher is reused from `d1ecd3ae`.

## Independent image batch preferences

`VAE.with_execution_preferences(max_gpus=None, strategy="auto")` returns a
branch-local clone. Automatic clears a prior split preference and preserves
ordinary execution. `batch` distributes checked independent image encode or
decode calls; `chunks` requests temporal chunk execution. Prefix a method with
`require:` to refuse unsupported execution, or `exact:N:require:` to require N
devices. An explicit limit must be between 2 and 8 and match an exact count.
These preferences need no native runtime. Explicit device placement remains
the Select VAE Device caller's existing patcher-routing path.

The inference-only `spatial` method uses the same count/policy prefixes and
owns a call-scoped `tile_pool` over independent replicas. Ordinary `decode`
uses it only for decoders exposing `decode_tile_batch`; it does not turn a
generic untiled decode into `decode_tiled`. Explicit `decode_tiled` can use
the shared spatial tiler. Generic video tiles must span the whole temporal
axis; distributing temporal tiles is not this method. Model-owned MiniMax
rolling stays serial around its spatial decoder callbacks. Encode refuses
spatial replica execution. The recovered selector has no spatial control;
this library capability does not reinterpret its Batch items or Video chunks.

Ordinary encode/decode and their tiled entry points consume the preference.
Batch execution requires a 4-D image batch, checked picture independence,
enough device work and independent reloadable weights (or prepared replicas).
The call claims all selected models and working memory before loading, uses
the existing ordered worker dispatcher, and drains and shuts down its pool on
success or failure. Default callers retain their existing behavior. Prefer
logs why a request cannot run before using ordinary execution. Require fails
instead, and a required ordinary batch cannot switch to tiled recovery on OOM.
Admission and dispatched-worker failures always propagate.

Checked encoders expose `encode_image_batch_size` so the ordinary node helper
can materialize bounded groups rather than hiding every batch behind one-image
calls. Each worker still runs the canonical one-image kernel. The helper opts
into merging a short final group into its predecessor, bounded by twice the
selected device count minus one. No duplicate rows execute or consume RNG, and
a sole image cannot satisfy Require parallel work. Default fixed-part callers
retain padding. The complete edited-image sequence is not materialized just
to select a split.

There is no independent temporal chunk adapter on this Python VAE entry.
Require chunks refuses; Prefer chunks explains the fallback. Spatial tiling
does not satisfy chunks. The existing explicit `tile_pool` decode API remains
available separately, and a batch preference cannot replace a caller's tile
pool. Encode has no equivalent spatial replica-pool adapter. Video rolling
state, overlap blending and stochastic decode need their own verified adapter
before they can claim temporal chunk support.

CPU checks use real loader-backed TAESD models with synthetic weights, two CPU
worker identities and an execution-host capture hook. They check ordered
ordinary encode/decode results, unchanged sibling/default branches, required
count and method refusal, explained fallback, OOM propagation, reservation
release and subsequent reuse. CPU worker identities do not represent physical
GPUs and establish no GPU speed, transfer or memory-headroom claim.

## Temporal rolling and spatial tiling are separate measurements

`tools/measure_minimax_vae_context.py --output <path>` measures a real small
stock MiniMax `ViT3DDecoder` with deterministic synthetic weights on CPU. It
uses four modes: rolling/tiled, rolling/full-spatial,
whole-temporal/tiled and whole-temporal/full-spatial. No trained checkpoint,
GPU, quantized backend or quality threshold is represented by these numbers.
Run with `PYTHONPATH=.` and `CUDA_VISIBLE_DEVICES=''` from the checkout.

The whole-temporal diagnostic decodes every padded temporal token together once
per spatial tile, then applies the stock frame trim, overlap blend and output
ordering to those pixels. It never executes a temporal window through the
transformer. This aligns the frame plan: for T17 the raw decoder produces 68
frames, while the stock assembled result has 56. This is not established quality
ground truth. Comparing those arrays without
alignment would conflate frame selection with temporal context. The retained
measurement is `docs/vae_context_cpu.json`.

| Latent T | Temporal-only max, full-spatial | Spatial-only max, rolling |
| --- | ---: | ---: |
| 2 | 0 | 0.0059718 |
| 7 | 0 | 0.0072630 |
| 8 | 0.0028475 | 0.0075566 |
| 12 | 0.0029299 | 0.0082515 |
| 17 | 0.0036004 | 0.0076028 |

T2 and T7 use one temporal window and match the aligned whole-temporal
reference exactly. Longer inputs differ with spatial tiling off, independently
of spatial seam errors. The JSON also reports per-frame maxima, temporal
boundaries, spatial overlap bands and outer boundaries. Single cold CPU timings
are diagnostic only, not a performance comparison.

## Validation boundary

Real two-layer CPU ViT decoder replicas produce bit-identical results to serial
shared tiling on uneven spatial/temporal edges and multiple input samples.
A pointwise convolution decoder additionally matches full decode across all
seams and outer boundaries. Attention-based tiled output is deliberately not
asserted equal to full decode. Iterator tests cover bounded dispatch, ordering,
closure and error propagation.

Reduced-model caller checks exercise real two-layer MiniMax decoders at latent
T1, T2, T7 and T8, multiple samples, single-tile and four-tile row batches,
uneven boundaries and a short final batch. Both public entry points match
serial rolling output exactly. A pointwise image decoder checks full output,
worker failure/reuse and atomic refusal when another job occupies only the
second device. These are CPU controls with synthetic weights, not trained
checkpoint measurements.

A disk-backed TAESD check constructs a real `sd.VAE`, registers the core
`load_vae_patcher` factory, and prepares replicas with
`create_multigpu_deepclones` before decode. It verifies independent patchers,
models and weight storage, unchanged source weights and additional-models,
bit-identical serial/replicated tiled pixels at uneven boundaries, and refusal
without a reload factory. This check runs with ordinary trainable parameters
and ordinary tensors; it does not establish inference-mode propagation.

The execution-host CPU check uses the real capture hook from engine
`aa6ec119` with unfrozen, loader-prepared convolution replicas and
inference-created inputs. Replicated pixels match serial exactly and full
decode within 2.4e-7; cancellation, reservation release and pool reuse pass.
Subsequent ordinary-tensor backward and no-grad/grad mode restoration pass.
Backward on the loaded decoder itself remains blocked: loading under inference
mode materializes its parameters as inference tensors. This is a separate
loader lifetime limitation, not a claim of training-safe decoder reuse.

Physical checks remain: two real devices with independent loaded replicas;
reservation admission and release on success, failure and cancellation;
asymmetric memory headroom; transfer bytes and peak memory; and trained
checkpoint measurements separating temporal context from spatial tiling.
The per-frame projection experiment is rejected and is not part of this branch.
