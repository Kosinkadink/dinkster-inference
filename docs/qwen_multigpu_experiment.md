# Qwen resident range validation

The shared Qwen adapter runs the actual Qwen3-8B and Qwen3-32B Python forward
across two GPUs with exact single-device tokens, after a CUDA device-context
fix. This proves capacity scaling, not a speedup: 32B takes 5.682 seconds on
one 96 GB card and 5.718 seconds with two 48 GiB allocator caps.

This is isolated #2374 evidence. No model forward was rewritten in Rust, no
default changed, and no live installation was used. The earlier resident
graph, streamed-weight and phase-aware hybrid experiments remain separate in
[the decode report](qwen_decode_experiment.md),
[the transfer report](qwen_decode_transfers.md) and
[the hybrid report](qwen_hybrid_experiment.md).

## The tested adapter includes one required device-context fix

The requested base is `078496538eccd8650ec695bcfb9b58dd97e49c77`. Its actual 8B
single-range forward on logical cuda:1 fails in Kitchen RoPE's DLPack export:
the tensor belongs to cuda:1 while the current device is cuda:0. There are no
successful GPU timings for unmodified 07849653 in this report.

The tested revision is `3f5edc2bfa122e3482797f86a850cbacb543d6d9`, on
`python-qwen-device-2374`, based exactly on that base. Its only change runs
each range and final head norm inside the owner's CUDA device context. CPU
ranges keep a null context. Six existing CPU range contracts pass unchanged.
The same failing actual 8B case passes after this fix, including split output
and KV checks. The full 8B and 32B rows below use this guarded revision.

The shared `QwenRanges` adapter, planner and ModelPatcher load contiguous
resident ranges and unload them to CPU on scope exit. Shallow views call the
existing `Llama2_.forward`; checkpoint keys and the original model wrapper
remain intact. These tests do not use the standalone split implementation.

## Two-card residency preserves outputs without accelerating batch-one decode

Both models use their actual BF16 checkpoint weights, BF16 KV capacity 1024,
the supplied matched 512-token prompt and 128 greedy outputs with no early
stop. Each row has six complete requests; medians omit the first. First-token
time includes embeddings, prefill and the first sampled token. Decode time
covers the remaining 127 callbacks. Timings include KV ownership checks and
callback recording, but exclude loading and untimed CPU logit copies.

| Model and placement | Warm request ms | First token ms | Decode ms | Placement load ms |
| --- | ---: | ---: | ---: | ---: |
| 8B single, physical GPU2 | 2920.569 | 26.704 | 2893.818 | 1787.702 |
| 8B split, physical GPU1+2 | 3012.302 | 27.116 | 2985.372 | 2774.813 |
| 32B single, physical GPU2 | 5681.824 | 103.355 | 5577.848 | 4045.897 |
| 32B split, physical GPU1+2 | 5717.952 | 101.098 | 5616.741 | 9881.859 |

The 8B split has layers 0-17 on GPU1 and 18-35 on GPU2. The 32B split has
layers 0-31 on GPU1 and 32-63 on GPU2. Embeddings live on the first device;
final norm and head live on the last. Batch-one layer ranges execute in
sequence, so this is not tensor parallelism. Split request times are 3.14%
and 0.64% slower than their respective single-device controls.

For each model, all six 128-token arrays match the single-device reference.
The third-step logit comparison has maximum absolute error 0. Shortened,
changed-last-token and restored prompts each preserve all eight checked
tokens. Every streaming callback equals the generated prefix. KV pointers
stay stable within each request, all layer positions agree, and each cache
has the checkpoint dtype and resides beside its owning layer.

The adapter records 5,234,688 bytes of inter-range hidden movement for 8B and
6,543,360 bytes for 32B per 512+128 request. It reports no such movement for
single-device execution. These are adapter copy counters, not a profiler
claim about all driver traffic. Weights remain resident during generation.

## The asymmetric 12+24 validation preserves the resident result

The separately requested 8B packet uses layers 0-11 on GPU1 and 12-35 on
GPU2, with embeddings on GPU1 and final norm/head on GPU2. It uses the same
guarded adapter pin, actual checkpoint, 512-token prompt, BF16 KV capacity
1024 and six 128-output requests. This is resident range evidence, separate
from every CPU-prefix hybrid experiment. Neither timed path uses profiling
or graph replay; both have 48 GiB allocator caps per visible card.

| Placement | First token ms | Remaining 127-token decode ms | Total ms |
| --- | ---: | ---: | ---: |
| Single GPU2 | 26.732 | 2875.838 | 2902.676 |
| Split GPU1+2, 12+24 | 27.019 | 2957.826 | 2984.893 |

All twelve full-request token arrays match; the untimed third-step logit
max-abs error is 0. Shortened, changed-last-token and restored prompts each
match for eight outputs. All callback prefixes, stable KV pointers and
layer-local cache positions pass. Each of the 128 forwards calls each range
once and the split counts 5,234,688 hidden-transfer bytes per full request.

| Owner | Parameter bytes | Live KV bytes | Peak allocated bytes | Sampled device MiB |
| --- | ---: | ---: | ---: | ---: |
| Split GPU1 | 5,875,374,080 | 50,331,648 | 5,999,247,872 | 6513 |
| Split GPU2 | 10,506,096,640 | 100,663,296 | 10,680,307,712 | 10977 |

Placement loads took 1758.023 ms single and 2467.413 ms split, excluded from
the table. During the split phase GPU1/GPU2 reached 64/47 C; GPU1 initially
registered 76 C while idle during the single-GPU2 phase after the preceding
claim. No hardware thermal-slowdown flag was active. Claims were released.
Reproduce with the same probe plus `--counts 12 24`; the complete record is
`qwen8-shared-12-24` in the results JSON. This does not extend the hardware
verdict to newer planner heads, automatic policies or shares policies.

## Actual allocations stay below the 48 GiB caps

Logical cuda:0 maps to physical GPU1; logical cuda:1 maps to physical GPU2.
All split runs use an actual Torch per-process allocator cap of
51,539,607,552 bytes on each card, with 46 GiB supplied as planner room after
a 2 GiB workspace reserve. The 8B single control also uses a 48 GiB cap. The
32B single control uses the physical 96 GB card without a 48 GiB cap.

| Model and owner | Parameter bytes | Live KV bytes | Peak Torch allocated bytes | Sampled device MiB |
| --- | ---: | ---: | ---: | ---: |
| 8B single GPU2 | 16,381,470,720 | 150,994,944 | 16,607,068,672 | 16,631 |
| 8B split GPU1 | 8,190,731,264 | 75,497,472 | 8,339,773,952 | 8,745 |
| 8B split GPU2 | 8,190,739,456 | 75,497,472 | 8,339,781,632 | 8,745 |
| 32B single GPU2 | 65,524,246,528 | 268,435,456 | 65,897,183,744 | 63,643 |
| 32B split GPU1 | 32,762,118,144 | 134,217,728 | 33,001,607,680 | 32,279 |
| 32B split GPU2 | 32,762,128,384 | 134,217,728 | 32,999,520,256 | 32,279 |

Torch peaks include prefill temporaries and the separate short/logit checks.
The one-second nvidia-smi samples include context and allocator overhead and
are filtered by placement phase; they are not instantaneous peak guarantees.
The JSON also retains live allocation while KV exists and peak reserved
bytes. Maximum observed GPU temperature is 59 C, with hardware thermal
slowdown inactive in every recorded sample. GPU0 was excluded from claims
and monitoring. All claims were released after completion.

The 32B planner correctly refuses a single 48 GiB placement before loading:
the planned resident range needs another 14,253,074,432 bytes. This is a safe
refusal check on the actual checkpoint inventory, not an intentional OOM or
a streamed-performance result. The adapter explicitly refuses unsupported
weight streaming instead of silently changing placement or precision.

## Standalone graph controls do not establish shared graph support

Before the shared-adapter packet, the existing standalone range probe ran
32B with FP16 KV. Its warm single-device eager and position-specific graph
times were 5898.628 and 5608.085 ms. All 128 single-device eager/graph tokens
and the changed-input check match. The split graph smoke checked only eight
outputs, taking 409.932 ms versus the single smoke's 409.138 ms. It does not
establish full split graph performance or fidelity.

That standalone capture initially failed because Torch's process-global
default graph stream retained the first device. Explicit per-segment streams
fixed the same case. Raw failure and passing records are retained.

The shared adapter has no graph replay and rejects an already graphed model.
It is resident-only. The earlier 8B work separately proved that streaming
token callbacks coexist with position-specific graph replay, and that AIMDO
weight streaming can coexist with block graphs. Neither proves shared
multi-GPU graph replay or shared multi-GPU weight streaming. No 32B llama.cpp
or Rust comparison was measured in this packet.

## The checkpoint and reproduction inputs are retained

The official `Qwen/Qwen3-32B` revision is
`9216db5781bf21249d130ec9da846c4624c16137`. One resumable data-only download
was made into the assigned lane, with no remote model code. Its 26 files total
65,540,296,908 bytes; all 17 shard SHA-256 values and small-file Git-blob
hashes match official metadata, and all 707 BF16 tensor headers agree with
the complete index. The retained receipt lists every checked digest.

`tools/qwen_multigpu_probe.py` pins the tested adapter revision and checks its
source diff before import. Supply that checkout with `--adapter-root`, the
local checkpoint with `--model-dir`, and the supplied matched harness folder
with `--controls`. Run with `--runs 6 --tokens 128 --output RESULT.json` under
the normal exclusive GPU1+2 claim. The tool loads the shared checkpoint
loader and adapter from the pinned checkout, while the original control
directory and model files remain read-only. The retained wrapper records
thermals and preserves claim-provided device visibility.

[The complete JSON](qwen_multigpu_results.json) contains all timing arrays,
tokens, callback times, placement/copy counters, per-card KV and allocator
records, phase-filtered thermal summaries, checkpoint receipt and separately
labeled standalone controls. The raw evidence bundle also includes scripts,
package inventory, logs and the unmodified-adapter failure. One attempted
rerun used a wrong checkpoint path and failed before model execution; that
log is retained and contributes no timings.

The lane-local raw bundle is `qwen-python-multigpu-evidence.tar.gz` (45 files,
about 140 KiB), with SHA-256
`da973135583a4e33dc62b0703876ba2486f47c8fc255f4e66e665d4b8e38aa6b`.
It contains no checkpoint weights or binaries.

The device guard passes Ruff, classification/dependency checks, six CPU
contracts, a local wheel build and its exact-head hosted build. The evidence
harness passes Ruff and the 37 retained packaging checks. These are
reviewable feature branches, not merged or deployed changes.
