# Python Qwen hybrid placement

The actual Python Qwen3 8B forward reaches 5.881 seconds warm for the supplied 512-prompt plus 128-greedy workload at a sampled 13,017 MiB device peak. The matched llama.cpp control takes 4.841 seconds at 13,001 MiB. Python remains 21.5% slower; this experiment does not establish parity or cross-backend token equivalence.

The isolated probe keeps BF16 embedding/layers 0-7 on CPU and layers 8-35/head on GPU, uses FP16 KV capacity 1024 and 32 CPU threads, and reuses `Qwen3_8B`, `Llama2_.forward` and the existing generation/streaming loop. It uses public PyTorch allocations and CUDA graphs, with no Rust model forward, private allocator, library/default change or model-file mutation. Full records, token arrays and callback times are in [the measured results](qwen_hybrid_results.json).

## Phase-aware prefill closes most of the hybrid gap

| Actual path | Warm total, s | First token, s | Decode after first token, s | Setup, s | Sampled device peak, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python CPU prefill, eager suffix | 9.033 | 1.853 | 7.205 | 2.557 | 12,457 |
| Python CPU prefill, graph suffix | 7.465 | 1.826 | 5.632 | 2.486 | 12,901 |
| Python GPU prefill, eager suffix | 7.474 | 0.256 | 7.216 | 2.491 | 12,593 |
| Python GPU prefill, graph suffix | 5.881 | 0.256 | 5.623 | 2.460 | 13,017 |
| llama.cpp, 28 GPU body layers plus head | 4.841 | 0.256 | 4.585 | 3.646 | 13,001 |

Each row uses six timed runs; warm numbers are medians of the last five. Total, first-token and decode medians are computed separately. Setup excludes imports, includes checkpoint loading/placement and excludes graph capture. These are matched layer, checkpoint, thread, KV and workload assignments with measured footprints, without dummy allocation padding.

Source inspection and an actual Nsight trace show that llama.cpp's CPU-held layers execute prefill matmuls on GPU. `ggml-backend.cpp` enables `op_offload`; CUDA's `GGML_OP_OFFLOAD_MIN_BATCH` defaults to 32. The trace contains all 56 CPU-layer matrices, totaling 3,087,007,744 HtoD bytes, before 262.479 ms. Later transfers are at most 16,384 bytes. Treating CPU weight storage as CPU prefill computation misattributes the gap.

The Python phase-aware option executes the existing prefix forward on GPU during multi-token prefill, stages each projection through one 96 MiB BF16 buffer, and restores the prefix KV to CPU before decode. It then executes eight CPU layers and the existing GPU suffix per token. Warm GPU-prefill prefix time is about 233 ms; CPU-prefix decode takes 4.465 seconds of the 5.623-second decode interval. This remaining CPU work and GPU suffix overhead still exceed llama's complete decode time.

## Transfers fall from repeated weights to one prefill pass

The profiled phase-aware graph request contains exactly 3,092,377,600 HtoD bytes and 16,778,240 DtoH bytes. HtoD comprises 3,087,142,912 prefix weight/norm bytes plus 5,234,688 activation bytes. DtoH comprises 16,777,216 prefix-KV bytes plus 1,024 sampled-token bytes. The measured CUDA memcpy totals equal the probe's byte counters. There are no repeated decode weight transfers.

The llama trace records 3,134,504,428 HtoD bytes and 127,992,320 DtoH bytes over its complete generation. Its phase placement matches this Python experiment, while its scratch/copy implementation differs. In the earlier CPU-prefill Python trace, no weights or KV cross the boundary, but CPU GEMMs make prefill much slower.

Python stores 12,049,668,096 GPU parameter bytes and 4,331,802,624 CPU parameter bytes. The phase-aware graph run ends with 12,269,883,392 allocated CUDA bytes and peaks at 12,440,305,664 reserved bytes. Its steady host RSS is 6.832 GB versus eager's 5.962 GB; peak loading RSS is 32,896,768 KiB because loading briefly holds both checkpoint and model tensors. llama's maximum host RSS is 16,455,868 KiB. These host maxima have different loaders and are not steady-weight comparisons.

## Graph replay preserves this placement's tokens and streaming

All twelve phase-aware full-128 eager/graph runs produce the same token array, with exact callback prefixes. Shorter 256-token input, a changed final prompt token and the original input after that change also match eager, capture and replay for eight generated tokens. The changed outputs differ, so this checks stale graph inputs. Disabling suffix graphs uses the same existing eager forward and passes these comparisons.

The phase-aware sequence first differs from the original resident Python sequence at output 20. The CPU-prefill split path instead matches all 128 original Python tokens. BF16 block activations, FP16 attention/KV and CPU/GPU arithmetic do not establish bitwise equivalence across placements. The phase-aware speed claim applies to its verified eager-equivalent sequence, not to identical resident or llama tokens.

Graphs retain fixed KV/input addresses and capture one suffix graph per decode position. The first full request takes 11.813 seconds, including 5.818 seconds of capture; later requests replay 127 graphs. Cache capacity changes rebuild the session; changed prompt content is written into the persistent caches. Cancellation is not separately tested here. Streaming callbacks run outside replay after each sampled token, so streaming and graph replay coexist.

## A narrow native CPU matvec did not help

Initial three-run diagnostics measured 11.411 seconds with ordinary BF16 CPU execution, 8.824 seconds with temporary FP32 prefill GEMMs, and 34.029 seconds when all CPU parameters/activations were FP32. The latter doubles CPU parameter storage and makes decode slower. The initial synchronized BF16 trace attributes 8.354 seconds of inclusive `aten::mm` time and only about 22 ms to the activation boundary.

An isolated AVX2 BF16 matvec keeps the model forward in Python. With temporary FP32 prefill it measures 8.869 seconds, so it does not beat PyTorch's 8.824 seconds. All 56 actual CPU projections pass finite/error checks against FP32 accumulation rounded to BF16; over 99.85% of elements match exactly, with maximum normalized absolute error 0.00603. Nevertheless, the full native sequence differs from that diagnostic's PyTorch sequence at output 79. Unsupported shapes/layouts use the original linear. This is a negative kernel experiment, not a recommended shared kernel or evidence that native work is unnecessary.

## Resident graphs and weight streaming remain separate results

The [resident experiment](qwen_decode_experiment.md) measured 1.435 seconds with exact original Python tokens versus Python 2.921 seconds and retained Rust/llama 1.317/1.316 seconds. Those gains require resident weights. Graphs also coexist with actual AIMDO weight streaming, but a 12 GiB-budget run remained 23.65 seconds because transfers dominated. The [transfer experiment](qwen_decode_transfers.md) reduced constrained Python generation to 16.399 seconds by avoiding repeated embedding/head transfers. The hybrid result here replaces the repeated prefix weight transfers with CPU decode and phase-aware prefill; it is a distinct opt-in experiment.

## Reproduce within an isolated GPU claim

Use the supplied matched controls and checkpoint, read-only. `tools/qwen_hybrid_probe.py --controls CONTROL_ROOT --output RESULT.json --runs 6 --tokens 128 --split-suffix --suffix-graphs --gpu-prefill-prefix --cache-capacity 1024` runs the final path. Omit `--suffix-graphs` for eager; omit `--gpu-prefill-prefix` and add `--prefill-fp32-linear` for the CPU-prefill comparison. `--validate-extra` checks changed inputs and eager fallback; `--trace` records a separate untimed request. The lane's reproduction wrappers retain environment, dependency inventory, native build command, raw traces and thermal logs.

Only exclusively claimed GPU2 was used. The timed table's maximum sampled temperature was 54 C and no thermal-slowdown flag was active. GPU claims have been released. The next engineering decision is whether a 21.5% remaining hybrid gap warrants CPU/GPU kernel work; this prototype does not change production behavior.
