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
The ordinary AIMDO-enabled CUDA loader selects a dynamic patcher, which
still needs a supported VBAR slot/backing handoff before range placement can
accept it. The caller does not disable dynamic loading to bypass that guard.

The shared node request format is `method`, `require:method`,
`exact:N:method`, or `exact:N:require:method`. Prefer explains an unsupported
method and falls back to ordinary encoding. Require and Exactly refuse before
changing encoder options or loading weights. Scheduled encoding reports one
fallback reason even when it delegates to unscheduled encoding. A clone or a
later call cannot consume or change its sibling's preference.

Explicit device routing runs the model owned by the selected patcher, including
when retargeting recreated its weights. It does not keep encoding through a
stale `cond_stage_model` reference.

## Parallel execution is a separate composition

This main-based contract does not claim pipeline or tensor-parallel execution.
`pp` requires the separately composed placement adapter. The SD1 CLIP pipeline
prototype uses the existing span planner, ModelPatcher and execution ownership
on its placement dependency branch. Its CPU correctness checks do not qualify
GPU execution or performance. It is not an automatic Qwen encoding adapter:
Qwen generation has a different intermediate-output and KV contract.

Explicit range callers may carry `devices` and `counts` in the immutable
request, but those arguments do not make an absent adapter supported. No
rolling placement tree is imported by this contract.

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
