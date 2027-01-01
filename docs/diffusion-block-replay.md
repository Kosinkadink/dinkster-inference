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
