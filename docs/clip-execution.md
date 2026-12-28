# Ordinary Python CLIP execution

`CLIP.with_execution_preferences(max_gpus=..., strategy=...)` returns a clone
with independent ordinary-encoding preferences. It does not select a Rust
backend, change MODEL/VAE execution, or configure `CLIP.generate`.

`encode`, `encode_from_tokens` and `encode_from_tokens_scheduled` consume the
choice. Explicit device routing uses the model owned by the selected patcher,
including when retargeting recreated its weights. `auto` retains ordinary
device selection; it never selects a parallel method.

## Sequential placement runs resident SD1 CLIP text ranges

`layer_ranges` supports a plain SD1 CLIP text encoder with one `CLIPEncoder` loop. Each
device owns a contiguous range of whole blocks. The existing `plan_spans`
planner makes the cut, and ModelPatcher loads and unloads the weight groups.
The original CLIP loop runs each range. Hidden activations cross range
boundaries; masks travel to each owner. Selected intermediate layers, including
negative indices and all-layer output, return to the embedding/final-norm
device. Pooling and text projection use the ordinary encoder code.

The ranges execute sequentially. There is no concurrent microbatch pipeline
scheduling, so `pp` is unsupported and is never remapped to `layer_ranges`.

Explicit `layer_ranges` without a device list uses the existing visible accelerator
list, starting with the patcher's load device when present. `max_gpus` limits
that list. Equal weight shares use the existing span planner; the default
`auto` path does not enumerate or select new devices. Callers that already
know their placement can supply `devices` and positive `counts` explicitly:

```python
selected = clip.with_execution_preferences(
    strategy="require:layer_ranges",
    devices=("cuda:0", "cuda:1"),
    counts=(4, 8),
)
conditioning = selected.encode_from_tokens(tokens, return_dict=True)
```

Ranges require an unloaded CPU source and fully resident weight groups. They
do not implement range streaming, quantized range qualification, patched LoRA
weights, object patches other than the compute dtype, or scheduled hooks.
T5, other Llama families, dual encoders and multimodal encoding do not have
checked adapters here.

The placement holds an exclusive source claim before unloading or creating
views. Views have private option state and share checkpoint weights only
within that execution. All group patchers detach on exit, including an
encoding failure. A generic per-device minimum workspace reservation is not a
measured activation budget or a promise that a GPU workload fits.

## Dense Qwen3 uses the existing range owner

Plain `SDClipModel`, directly or inside plain `SD1ClipModel`, supports dense
`Qwen3_06B`, `Qwen3_4B` and `Qwen3_8B` transformers for float32 ordinary encoding.
It reuses `place_qwen_ranges` for planning, admission, loading and cleanup.
The original wrapper keeps token weighting and padding/attention masks. Global
negative layer indices, selected layer lists and all-layer output preserve the
original loop's pre-block/post-block tap and final-normalization semantics.
The final norm and outputs reside with the embedding owner. Replay is disabled;
the existing generation planner's KV/workspace reservation is conservative for
these cache-free encoding calls, not a measured encoding-memory budget.

Requests need nonempty text-only token sections. Custom wrappers, including
Anima's composite wrapper, multimodal embeddings, low-precision/quantized
encoding and dynamic patchers are unsupported. Dynamic loading still needs a
checked backing-store/slot lifetime handoff; this consumer does not disable it
to make placement run. CPU fixture results do not qualify ordinary large-model
CUDA loading, GPU execution or performance.

## Prefer explains fallback and Require refuses

The shared node request format is `method`, `require:method`,
`exact:N:method`, or `exact:N:require:method`. A preferred unsupported method
logs the reason and keeps ordinary encoding. Require raises `PlacementRefused`.
Preferences preserve intent as an immutable tuple of method, required, exact
count, maximum count, optional devices and optional counts. Capability checks
run only at encoding, so creating a Qwen request does not require an SD1 loop.
Shared node declarations are separate; they must expose the sequential method
explicitly before it can be selected there.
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
