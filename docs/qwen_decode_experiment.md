# Python Qwen decode experiment

The actual Python Qwen3 8B model reaches 1435 ms for the matched 512-token prompt and 128 greedy outputs, with exact Python-control tokens and live token callbacks. This is 2.04x faster than the rerun resident Python baseline and 9.0% slower than the retained Rust and llama.cpp controls. It uses no Rust model forward and changes no library defaults.

This is an isolated #2374 unit 5 experiment on inference base `cae03eb35b9883203d2eb18d3b0fc9f3a13530e8`. The probe and [full timing/token records](qwen_decode_results.json) are research tooling, not a generation API or a production integration. GPU 2 was claimed exclusively through `tools/gpu-claim`, after the paired H3 worker's bounded verification. Models and control installations were read-only; no GPU 0, cloud, live instance, or default changes were used.

## Resident graph replay halves the Python time

All times below include prefill and the requested output count. The retained controls are from the supplied `qwen3-comparison-evidence.tar.gz`; Python rows were rerun on the same RTX PRO 6000 Blackwell using Torch 2.15.0+cu132, CK 0.2.45 and AIMDO 0.6.2. The tokenizer-generated prompt is copied exactly from the control record. The probe preallocates its prompt tensor outside timing. Model loading is excluded, as in the controls.

| Path | Warm 512+128, ms | Exact retained Python tokens | Additional graph setup |
| --- | ---: | --- | ---: |
| Retained Rust managed BF16 | 1317.391 | No, differs at token 20 | Control's retained setup |
| Retained llama.cpp BF16, FP16 KV | 1316.323 | No, differs at token 20 | Control's retained setup |
| Resident Python, unchanged generation | 2920.868 | Yes | None |
| Original sliced KV, 127 position-specific graphs, streaming callbacks | 1435.202 | Yes | 8883 ms per session |
| Fixed KV, one whole-decode graph | 1423.542 | No, differs at token 102 | 1112 ms per session |
| Original sliced KV graphs, all-PyTorch rotary math | 1518.494 | No, differs at token 20 | 8975 ms per session |
| Fixed KV graph, all-PyTorch rotary and masked SDPA | 1679.546 | No, differs at token 20 | 1162 ms per session |

The position-specific session keeps the original Python model, sliced-cache geometry and SDPA calls. Its 127 graphs share a memory pool and retain the normal model path for unsupported prompt lengths or output counts. The six-run row uses the median of the last five runs; its measured range was 1434.969-1437.148 ms. A separate final three-run check of the tracked probe measured 1432.881 ms and matched every token again. Other three-run rows use the last two runs; all raw samples remain in the records.

The exact-token session amortizes its 8.9-second setup after about six generations relative to the resident baseline. It is not a first-request latency win. This session is batch-one, resident-only, greedy, has no stop tokens, and covers a 512-token prompt with at most 128 outputs. It does not implement conversation-state persistence, sampling, patch invalidation or offload hooks. Weights must remain unchanged while the explicit session exists; no session cache is stored on the model.

## Dispatch, rather than rebuilding KV, explains the main gain

`Qwen3_8BConfig` defaults to `fixed_kv=False`. `Llama2_.init_kv_cache` already allocates enough tuple-cache capacity for the prompt plus outputs. `Attention.forward` writes each new K/V into that storage and slices the visible prefix. There is no full-prefix concatenation on this measured path. The 640-slot BF16 KV storage is 94,371,840 bytes across 36 layers.

`BaseGenerate.generate` still constructs RoPE and dispatches the Python block loop each token, then reads one token with `.item()`. The baseline trace records 32,384 linear calls, 85,158 CUDA launches and 128 token synchronizations. Kernel durations sum to 1440 ms in the instrumented run; the instrumented CPU token-read span sums to 91.8 ms. Those trace costs are diagnostic, not an alternative benchmark timer. The non-instrumented baseline is 2921 ms. A CUDA-event check on the exact-token graph path measures 25.5 ms prefill and 1406.4 ms for the remaining 127 decode steps.

Token streaming does not prevent graph replay. The single-graph path measures 1423.5 ms without per-token host delivery and 1425.3 ms with the real `stream_generated_tokens` callback. The exact-token position graph row also uses that callback, with callback IDs equal to returned IDs. Removing token synchronization alone is not the measured twofold improvement.

No new native kernel was needed for the exact-token result. It uses PyTorch SDPA and the same existing CK rotary operation as the Python baseline. Replacing that rotary operation with CK's eager PyTorch implementation gives 1518.5 ms, about 83 ms slower. The fixed-capacity PyTorch SDPA alternative reaches 1679.5 ms. Specialized decode attention is therefore not required to reach the 1435 ms result on this case; these experiments do not establish that a new native kernel is necessary to close the remaining 9% gap.

## Placement can stream weights and replay graphs together

The inner `Llama2_` exposes `get_dynamic_vram__units`, but the outer `Qwen3_8B` handed to `ModelPatcherDynamic` does not. Merely enabling the inner graph/prefetch flags captured zero blocks and measured 4793 ms. The prototype forwards the existing unit-discovery method to the outer wrapper before patcher loading; it does not change a library class or default.

```{ .diff file="tools/qwen_decode_probe.py" }
// @annotation The patcher must discover the existing inner units to allocate 36 graphable blocks.
+        model.get_dynamic_vram__units = model.model.get_dynamic_vram__units
// @endannotation
```

| Placement path | Warm 512+128, ms | Captures / replays per generation | Exact eager same-backend tokens |
| --- | ---: | --- | --- |
| Original AIMDO, enough memory | 6245.502 | 0 / 0 | Yes |
| AIMDO, all weights resident, forwarded units | 1551.508 | 36 / 4536 | Yes |
| AIMDO, 12 GiB simple-budget target, graphs disabled | 27228.740 | 0 / 0 | Yes |
| AIMDO, 12 GiB simple-budget target, graphs enabled | 23649.690 | 26 / 3276 | Yes |

All these rows deliver one callback per token. The graph-disabled and graph-enabled constrained rows return identical 128-token sequences. They use fixed attention and therefore differ from the retained Python sequence at token 102. The existing residency-signature checks and eager fallback remain in charge; the prototype does not replay a whole-model graph over changing placement.

At the 12 GiB target, the trace records 649,319,137,280 bytes of HtoD transfers across 8836 copy events, with 23.24 seconds of summed copy duration. Final VBAR residency is 10,099,884,032 bytes versus approximately 16.4 GB for all weights. This confirms real streaming, not a nominal low budget with a resident model. Graphs improve the constrained wall time by 13.1%, but cannot remove its PCIe traffic. The target is an AIMDO budget, not a hard process-memory cap: sampled device usage reaches 13,095 MiB. The 1.4-1.6 second results are resident-only.

## Token and fallback checks constrain what can be promoted

The position-specific path matches all retained Python tokens across repeated requests. Its changed-prompt and seven-output cases match eager results, as do a 256-token prompt fallback and a 129-output fallback. Callback IDs match in every case. Disabling fixed-KV availability explicitly selects normal generation and reproduces all 128 baseline tokens at 2920.5 ms. The all-PyTorch variants also match their own eager reference on these checks.

The fixed-KV graph matches eager fixed-KV exactly, rather than introducing a replay error. Teacher forcing the first 101 baseline outputs shows the original logits tied at 30.375 for tokens 13028 and 16916. The fixed path produces 30.125 and 30.25 respectively; its maximum logit difference is 0.25. Greedy tie breaking then changes the continuation. The all-PyTorch rotary variant changes numerical rounding earlier. The retained Rust and llama.cpp sequences already differ from Python at token 20, so cross-engine token identity was not a property of the supplied controls.

The exact-token graph session's peak PyTorch allocation is 16,556,742,144 bytes, versus 16,556,741,120 for the baseline. Its sampled device-memory peak is 17,443 MiB, including graph executables and driver allocations not counted by PyTorch. The single fixed graph samples about 16,843 MiB. The maximum GPU temperature across all probes is 48 C, with no hardware thermal-slowdown sample; memory temperature is unavailable on this card. GPU claims and monitoring subprocesses were released.

## Reproduction uses the supplied environment, without installing into it

The supplied archive has SHA256 `a5a8ee41d3e021f1f390f9c97d72d82499bd2ce9f83479877e5de3739b2fc25c`. Its original `compare.py`, `compare.cpp` and `bench.sh` were inspected before adaptation. The CK CUDA binary SHA256 is `ae3f267f9e62a561ac12c2e2c789195d23358d253dfd3749e1315ceddbd408b7`. The environment is the benchmark's disposable venv and source trees, not an installed first-party release-pack environment. Package inventory and raw traces remain in the assigned lane.

The convenience `controls/py` symlink resolves to system Python; invoke the venv's original path as `bench.sh` does. From the isolated inference checkout, this is the exact-token probe command:

```bash
controls=/mnt/data2/agent-lanes/work-2374-llm-current-dec27
root=/mnt/data2/agent-lanes/work-2374-qwen-python-20261227T2354
source "$controls/lane-env.sh" "$root"
export PYTHONPATH="$controls/deps:$root/inference" DINKSTER_ACCELERATOR=cuda
/home/kosin/comfy-vibe-station/tools/gpu-claim run \
  --thread T-01a2b9ed-5c12-7075-bd80-3cc8516997d2 \
  --purpose '2374 Python Qwen exact-token decode' --gpu 2 -- \
  /mnt/data2/agent-lanes/memory-system-minimax-h3-2374-20261212/venv/bin/python \
  tools/qwen_decode_probe.py position-graphs --controls "$controls" \
  --output "$root/evidence/reproduced.json" --stream --validate-extra
```

`aimdo-block --budget-gib 12 --trace --runs 3` exercises actual streaming; adding `--disable-graphs` selects the matched eager fallback. `graph --force-fallback --runs 3` checks unavailable fixed-KV support. The full raw bundle is retained under the assigned lane as `qwen-python-evidence.tar.gz`; the committed JSON retains every timed output sequence and compact trace summaries. The baseline trace's Python process completed and saved its output, but its shell wrapper exited 2 after the run because the wrapper was edited while Bash was reading it; the final tracked-probe verification used a stable wrapper and exited 0.

Keep the experiment isolated. A production follow-up would need an explicit session lifetime and invalidation contract, broader prompt/output geometries, stopping and sampling semantics, and a decision about numerical equivalence. No production integration, default change, merge or deployment is part of this result.
