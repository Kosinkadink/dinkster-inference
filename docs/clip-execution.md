# Ordinary Python CLIP execution

`CLIP.with_execution_preferences(max_gpus=..., strategy=...)` returns a clone
with independent ordinary-encoding preferences. It does not select a Rust
backend, change MODEL/VAE execution, or configure `CLIP.generate`.

`encode`, `encode_from_tokens` and `encode_from_tokens_scheduled` consume the
choice. Explicit device routing uses the model owned by the selected patcher,
including when retargeting recreated its weights. `auto` retains ordinary
device selection; it never selects a parallel method.

## Pipeline runs resident SD1 CLIP text ranges

`pp` supports a plain SD1 CLIP text encoder with one `CLIPEncoder` loop. Each
device owns a contiguous range of whole blocks. The existing `plan_spans`
planner makes the cut, and ModelPatcher loads and unloads the weight groups.
The original CLIP loop runs each range. Hidden activations cross range
boundaries; masks travel to each owner. Selected intermediate layers, including
negative indices and all-layer output, return to the embedding/final-norm
device. Pooling and text projection use the ordinary encoder code.

Explicit `pp` without a device list uses the existing visible accelerator
list, starting with the patcher's load device when present. `max_gpus` limits
that list. Equal weight shares use the existing span planner; the default
`auto` path does not enumerate or select new devices. Callers that already
know their placement can supply `devices` and positive `counts` explicitly:

```python
selected = clip.with_execution_preferences(
    strategy="require:pp",
    devices=("cuda:0", "cuda:1"),
    counts=(4, 8),
)
conditioning = selected.encode_from_tokens(tokens, return_dict=True)
```

Ranges require an unloaded CPU source and fully resident weight groups. They
do not implement range streaming, quantized range qualification, patched LoRA
weights, object patches other than the compute dtype, or scheduled hooks.
T5, decoder-only Qwen/Llama, dual encoders and multimodal encoding do not have
checked adapters here. The Qwen generation range adapter is separate and
cannot substitute for ordinary encoding's intermediate-layer contract.

The placement holds an exclusive source claim before unloading or creating
views. Views have private option state and share checkpoint weights only
within that execution. All group patchers detach on exit, including an
encoding failure. A generic per-device minimum workspace reservation is not a
measured activation budget or a promise that a GPU workload fits.

## Prefer explains fallback and Require refuses

The shared node request format is `method`, `require:method`,
`exact:N:method`, or `exact:N:require:method`. A preferred unsupported method
logs the reason and keeps ordinary encoding. Require raises `PlacementRefused`.
Exactly also refuses an unavailable count; it cannot silently become a
single-device call. A forward error after encoding starts propagates and is
never retried as a fallback. Admission failures also propagate.

## Tensor parallel needs a separate execution adapter

`tp` is unsupported. Whole-block placement does not implement tensor parallel.
A correct adapter must provide:

- Rank-local checkpoint loading and patch/hook routing. Q/K/V and MLP input
  projections partition output features; attention output and MLP output
  projections partition input features and reduce their partial results.
- Head-aware partitioning and divisibility checks, including grouped-query
  attention for decoder families. Bias is applied exactly once after a
  reduction, and residuals and layer norms retain full hidden-state semantics.
- Device/rank collectives, stream ordering, failure propagation and ownership
  through the existing memory system. No such collective path is added here.
- Explicit replicated or sharded embeddings and vocabulary/text projections,
  with matching gather/reduction rules. Sharding the vocabulary is optional;
  correct replicated ownership is still required.
- Unchanged token weighting, masks, positional inputs, selected intermediate
  layers, normalization and pooled/projected output. Each encoder family
  needs checked handling; a Qwen generation contract is insufficient.

CPU tests check actual ordinary CLIP encoding against the unsplit result on
asymmetric ranges, plus clone isolation, explicit retargeting and cleanup.
Indexed CPU ranks are correctness checks on one CPU, not separate physical
devices. They establish neither CUDA correctness nor throughput, transfer
cost, activation budgets or multi-GPU performance.
