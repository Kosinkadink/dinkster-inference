# Qwen3-32B replay comparison preparation

This is code-only preparation, not a 32B replay result or permission to run one.
Reuse `tools/qwen_replay_probe.py` from split replay base
`e7bbfd89a4e68efc592375830a0903d76b40d2bb`; no alternate model, planner,
allocator or generation loop is introduced.

## Existing coverage and missing evidence

The split owner's official 8B checks already compare fixed-KV eager and reusable
replay within each placement, including transfer exclusion from capture,
callbacks, transitions, failures, graph release and per-device peak memory.
The previous 32B resident range evidence predates split replay. Neither those
results nor the official 0.6B single-owner result establishes 32B replay fidelity.

The prepared diagnostic path adds `--repeats 4 --diagnostics`. Within each mode's
placement scope it runs original, reversed, one-token and restored original
prompts. Restored eager outputs must match the original eager outputs. Replay
requests must match their same-prompt eager tokens, full per-step logit hashes,
final consumed K/V prefix hashes in every layer, and host/device counters.
Uninitialized KV tails are never hashed. Hashes are exact comparisons; a
mismatch fails rather than silently relaxing fidelity. They locate differing
steps/layers without retaining full logit or KV tensor files. For interrupted
failure modes only completed steps are compared; final KV hashes are absent.
Token mismatch reports its zero-based output index, expected/actual arrays,
placement and peak memory in the CLI error JSON. Existing native graph count,
transition, callback-failure and detach checks remain in the shared harness.

## Four cells, two invocations

After separate hardware authorization, use the existing official Qwen3-32B
checkpoint revision `9216db5781bf21249d130ec9da846c4624c16137` and the exact
512 prompt IDs from the approved control. Verify the local checkpoint receipt
and interpreter package locks before GPU use. Do not rewrite or download it.

The single-owner invocation compares single eager with single replay. The split
invocation compares split eager with replay on that identical cut and owner
mapping. Each invocation includes the shared failure/transition modes.
The following arguments are preparation examples, not executed commands or
physical GPU permission; process-local device mapping comes from the claim.

```bash
python -m tools.qwen_replay_probe --checkpoint /local/Qwen3-32B \
  --prompt-ids /local/approved-512-prompt.json --devices cuda:0 \
  --outputs 128 --repeats 4 --diagnostics --max-weight-gib 62 \
  --output /local/evidence/qwen32-single-diagnostic.json
python -m tools.qwen_replay_probe --checkpoint /local/Qwen3-32B \
  --prompt-ids /local/approved-512-prompt.json --devices cuda:0 cuda:1 \
  --counts 32 32 --embedding-device cuda:0 --head-device cuda:1 \
  --outputs 128 --repeats 4 --diagnostics --max-weight-gib 62 \
  --allocator-cap-gib 48 --planner-room-gib 46 \
  --compare-eager-report /local/evidence/qwen32-single-diagnostic.json \
  --output /local/evidence/qwen32-split-diagnostic.json
```

The split flags reproduce the retained Python control's allocation scopes:
48 GiB per-device Torch allocator cap and 46 GiB per-device planner room.
An explicit 32+32 cut alone does not apply either limit. The probe CLI
records these limits and restores previous allocator fractions on exit.
They do not reserve physical memory, constrain non-Torch allocations, or match
the native control's physical free-room reservation. Single-owner runs omit
both flags to retain the full 96 GiB card. Devices must be distinct, explicitly
indexed CUDA names before any allocator fraction changes; an unindexed `cuda`
cannot alias `cuda:0` during restoration. These optional limits apply identically
with and without hashing. Source preparation is not hardware validation or
timing authorization.

Both use BF16 weights/execution/KV, batch one, fixed KV, greedy generation,
seed 2374, stop tokens disabled, and capacity 640. Keep each cell's token array
and report the first single-versus-split eager divergence separately from
same-placement eager/replay correctness. Heterogeneous 8B BF16 eager placements
already diverged at output 52; cross-placement equality is not a replay gate.
`--compare-eager-report` records the first zero-based eager token divergence
for each corresponding request without making that difference a replay failure.
It checks prompt, output count and sampling mode agreement; the commissioning
owner must independently establish identical checkpoint identity and CK dispatch.
Adding `--sample` is a separate seeded sampling check, not the greedy control.

Diagnostic CPU hashing and counter synchronization invalidate timing. Do not
publish its request durations as performance. Any later timing set must omit
`--diagnostics`, retain the same placement/input/CK dispatch and separate setup,
first output, warm steps and per-request recapture from loading. Hardware
execution, timing authorization and actual graph-memory peaks remain blockers.

The separate non-hashing invocations retain the same limits and owner mapping:

```bash
python -m tools.qwen_replay_probe --checkpoint /local/Qwen3-32B \
  --prompt-ids /local/approved-512-prompt.json --devices cuda:0 \
  --outputs 128 --repeats 4 --max-weight-gib 62 \
  --output /local/evidence/qwen32-single-timing.json
python -m tools.qwen_replay_probe --checkpoint /local/Qwen3-32B \
  --prompt-ids /local/approved-512-prompt.json --devices cuda:0 cuda:1 \
  --counts 32 32 --embedding-device cuda:0 --head-device cuda:1 \
  --outputs 128 --repeats 4 --max-weight-gib 62 \
  --allocator-cap-gib 48 --planner-room-gib 46 \
  --compare-eager-report /local/evidence/qwen32-single-timing.json \
  --output /local/evidence/qwen32-split-timing.json
```

These commands still cycle original, reversed, one-token and restored prompts;
they are not six identical 512-token requests or a replacement for the retained
warm medians. Per-request times include capture setup, and callbacks synchronize
devices in both modes. Fault-injection modes remain correctness evidence, not
performance samples. No command here authorizes execution.

## Additional disk is compact evidence, not another checkpoint

Expected new preparation disk is source/docs plus Git objects only, under a few
MiB; no environment, weights, installation or tensor snapshots are needed.
Future diagnostics produce compact JSON with hashes/counters/tokens: budget
less than 10 MiB for both four-request placement comparisons and logs, provided
logs are bounded. No full logits/KV dump is planned. A single final active KV
prefix is about 160 MiB across all layers at capacity 640; hashing copies one
layer tensor at a time to CPU, not the whole checkpoint or a persisted snapshot.

The existing BF16 weight floor is 61.024 GiB plus 160 MiB KV at capacity 640,
excluding activations, CK workspace, graph pools, allocator reserve and transfers.
A single 96-GiB owner and a pair with enough per-owner room are candidate gates,
not measured replay fits. Initial host loading still materializes the complete
checkpoint and loading temporaries. No additional 32B checkpoint copy is needed;
if its verified local files are unavailable, execution is blocked rather than
implicitly approving a roughly 61-GiB download or new environment.
