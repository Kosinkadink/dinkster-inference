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
largest of its three tile shapes. This does not create replicas or call
`create_multigpu_deepclones`, whose BaseModel assumptions need separate review.

MiniMax also accepts `sd.VAE.decode(..., tile_pool=pool)`. Its row batches become
ordered jobs without changing batch shapes, temporal rolling, trimming or
neighbor-dependent blending. `decode_tile_batch` exposes the raw spatial
decoder operation before temporal assembly and pixel finalization. The existing
serial memory-based batch choice remains the control. Noncausal or disabled
spatial tiling rejects replica dispatch. Other model-owned tilers and generic
audio tiling are not supported by this caller integration.

Caller dispatch requires an execution-owned PyTorch worker context. The pool
copies context variables but does not inherit PyTorch's thread-local inference
mode. A decoder with trainable parameters can fail when an inference tensor
reaches a worker with autograd enabled. Reduced-model caller checks explicitly
freeze their parameters; this is not evidence that ordinary loaded checkpoints
are safe. Execution-owned worker context, replica clone isolation and the final
combined reservation producer pin remain coordinated prerequisites. No local
inference-mode or freeze policy is added to library code.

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

Physical checks remain: two real devices with independent loaded replicas;
reservation admission and release on success, failure and cancellation;
asymmetric memory headroom; transfer bytes and peak memory; and trained
checkpoint measurements separating temporal context from spatial tiling.
The per-frame projection experiment is rejected and is not part of this branch.
