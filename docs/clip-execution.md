# Ordinary Python CLIP execution contract

`CLIP.with_execution_preferences(max_gpus=..., strategy=...)` returns a clone
with immutable, wrapper-local preferences. Ordinary `encode`,
`encode_from_tokens` and `encode_from_tokens_scheduled` consume them. The
choices do not configure MODEL or VAE, and need no Rust
dependency. Automatic encoding keeps its existing device selection.

This placement composition also consumes the request in `CLIP.generate`
before whole-model loading. Sequential generation uses `layer_ranges` with
explicit devices and layer counts, not `pp` or `tp`. Unsupported Prefer
requests explain fallback; Require and Exactly refuse. An explicit internal
`weight_split` overrides clone intent. Generation uses eager range placement.
Generation delegates eligible dynamic patchers to the shared placement scope's
private-slot/backing handoff. Ordinary encoding retains its static float32
eligibility limit. Neither caller disables dynamic loading to bypass a guard.

The shared node request format is `method`, `require:method`,
`exact:N:method`, or `exact:N:require:method`. Prefer explains an unsupported
method and falls back to ordinary encoding. Require and Exactly refuse before
changing encoder options or loading weights. Scheduled encoding reports one
fallback reason even when it delegates to unscheduled encoding. A clone or a
later call cannot consume or change its sibling's preference.

Explicit device routing runs the model owned by the selected patcher, including
when retargeting recreated its weights. It does not keep encoding through a
stale `cond_stage_model` reference.

## Ordinary encoding runs sequential resident ranges

`layer_ranges` supports plain SD1 CLIP and plain float32 dense Qwen3_06B/4B/8B
transformers in `SDClipModel` within a plain `SD1ClipModel`. Each device owns
a sequential contiguous range of whole blocks. SD1 ranges use `plan_spans`
and ModelPatcher; Qwen encoding reuses `place_qwen_ranges` rather than a second
placement or loading implementation. Token weighting, masks, negative layer
indices, selected Qwen layer lists and all-layer output retain ordinary loop
semantics, including final normalization and pooled/projected outputs.

Explicit range callers may carry `devices` and `counts` in the immutable
request. Without counts, equal weight shares use the existing span planner;
without devices, the explicit method uses the visible accelerator list with
the patcher's load device first when present. `max_gpus` bounds that list.
Automatic encoding does not select this method or enumerate new devices.

Qwen encoding passes its `source_patcher` to the shared placement scope. That
scope validates and excludes the source modules before unloading all of its
device clones, then owns placement cleanup. A conflicting layer owner refuses
encoding without first changing the source's loaded residency. The encoding
caller adds no separate source claim or unload. Dynamic backing lifetime and
managed generation snapshots stay in the same shared placement implementation.

Ordinary encoding still refuses dynamic Qwen patchers, low-precision/quantized
Qwen encoding, custom or multimodal wrappers, hooks, LoRA and custom patcher
extensions. It requires nonempty text-only Qwen token sections and resident
weights. The existing Qwen KV/workspace reservation is conservative for these
cache-free calls, not a measured encoding-memory budget. CPU correctness tests
do not qualify large-model CUDA loading, GPU execution or performance.

`pp` refuses absent concurrent pipeline scheduling. `tp` refuses absent tensor
sharding and collectives. Neither is remapped to `layer_ranges`.

## Tensor parallel needs rank-local execution

`tp` requires rank-local checkpoint loading and patch/hook routing, Q/K/V and
MLP input-projection output-feature sharding, attention/MLP output-projection
input-feature sharding and reductions of their partial outputs. Attention
heads need valid partitions and divisibility checks, including grouped-query
attention where applicable. Bias must be applied once after reduction;
residuals and layer norms must retain full hidden-state semantics.

Collectives, stream ordering, failure propagation and memory ownership need
checked integration. Embeddings and vocabulary/text projections can be
replicated or sharded, but need explicit owners and matching gather/reduction
rules. Token weighting, masks, positional inputs, intermediate-layer selection,
normalization and pooled/projected outputs must stay unchanged for each
supported encoder family. Whole-block placement supplies none of these
tensor-parallel guarantees.
