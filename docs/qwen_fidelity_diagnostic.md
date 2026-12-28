# Qwen placement fidelity diagnostic

The actual Python Qwen3-8B diagnostic isolates CPU/GPU decode arithmetic as
the source of the tested placement divergence. Staged prefill, KV transfer
and graph replay match their same-placement controls exactly. GPU0 remains
reserved; this diagnostic reports no performance.

## Transfer and replay preserve the tested computation

One authorized GPU2 run completed original, changed-last-token, short 256-token
and restored-original cases, each with 128 forced output steps. All prefill
KV transfers were exact. Resident GPU prefill followed by CPU-prefix decode
and staged GPU prefill followed by that same decode produced identical full
logits at every step. Staged eager, fresh graph capture and replay also
produced identical full logits and compared KV prefixes. Restoring the
original input reproduced every original logit on all six paths.

Resident GPU decode and CPU-prefix decode first differ numerically at step 1.
Their first argmax difference occurs at step 19 for original/restored, 74 for
changed and 22 for short input. At original step 19, the resident candidates
11 and 1576 both score 34.0; CPU-prefix decode scores them 33.75 and 34.0.
The 0.25 margin equals one BF16 ULP at that magnitude. This is a real greedy
output change at a rounding-sensitive boundary, despite exact transfer/replay.
The CPU FP32-linear prefill control additionally differs from staged prefill
starting at step zero. No cross-placement token-equivalence claim follows.

The FP16-KV/explicit-SDPA diagnostic resident path does not reproduce the
older saved resident history. Forced history still makes the paired paths
comparable; it does not make this resident path a replacement for that
different retained control. Maximum sampled GPU temperature was 42 C with
no hardware thermal slowdown.

## Retained timing inputs contain real tokens

CPU re-encoding of the supplied `compare.py` exactly reproduces retained
Torch, AIMDO, llama.cpp and managed prompts. The script truncates a tokenized
body and appends a 36-token suffix, producing 512 real IDs. It adds no pad
tokens. The tokenizer has padding and truncation disabled. Across 89 scanned
result/evidence JSONs, 141 prompt arrays match these 512 IDs, six contain
their first 256 IDs, and six change one token; none contains pad ID 151643.
IDs 151644 and 151645 are intentional chat markers, not padding.

These callers directly embed IDs and call BaseGenerate. They bypass the
SDClipModel padding bug. The shared placement adapter forwards any supplied
attention mask and positions to each range. This audit does not prove ordinary
chat-template or padded-caller correctness.

## Equal physical free room preserves the measured gap

After the diagnostic, one matched capped timing set per backend left at most
13 GiB physically free after CUDA initialization. Both held the same untouched
87,414,079,488-byte CUDA reservation during their measurements; actual remaining
free memory before model load was 13,957,136,384 bytes. This is physical allocation
pressure, not a Torch allocator setting or a simulated smaller GPU. The model
forward and input remain real. The reservation contributes no kernel traffic.

| Actual Qwen3-8B path | Warm total ms | First-token ms | Remaining decode ms |
| --- | ---: | ---: | ---: |
| Python staged prefill, CPU-prefix decode, suffix replay | 5893.406 | 254.443 | 5642.389 |
| Default llama.cpp, 29 offload entries | 4944.751 | 251.351 | 4696.373 |

Both use the original 512-token prompt, 128 greedy outputs, FP16 KV capacity
1024, CPU layers 0-7, GPU layers 8-35/head, and 32 CPU threads. llama.cpp keeps
its default operation offload and attention kernels. Six requests are measured
per path, first omitted from warm medians. The Python first request captures
127 suffix graphs; the next five replay them, with exact streaming callbacks.
Every output array equals its respective retained uncapped backend result.
The two backends first differ at token index 22; this is not bit-exact backend
equivalence. Full token arrays and rows are in `qwen_capped_results.json`.

Raw sampled peaks include the reservation: 96,383 MiB Python and 96,367 MiB
llama.cpp. Subtracting the known reservation estimates workload-plus-context
peaks of 13,018 / 13,002 MiB. The reservation is disclosed rather than counted
as model residency. Maximum temperatures were 43 / 45 C with no thermal
slowdown. These capped results retain Python's roughly 19% time gap to native;
they do not reproduce the resident-only 1.435-second graph result.

## Evidence contract

`tools/qwen_hybrid_probe.py --fidelity` forces the saved resident Python
128-token history on every path. Each next input comes from that history,
never from the path's sampled candidate. It compares:

- Resident GPU forward.
- Resident GPU prefill followed by CPU-prefix decode.
- CPU FP32-linear prefill with GPU-suffix graphs, the earlier control.
- Staged GPU-prefill with eager CPU-prefix/GPU-suffix decode.
- The same staged path with fresh position-specific graph captures.
- The same staged path replaying those captures.

Original, changed-last-token, short 256-token, and restored original prompts
test reuse. Each path starts with cache indices at zero. Fresh capture paths
clear the graph session; replay must capture zero graphs and replay 127.

For every forced step, JSON records exact-logit equality, maximum absolute
logit delta, top-two token IDs/scores, their margins, and the left top-one BF16
ULP. It identifies the first unequal logits and first unequal argmax separately.
Full vocabulary logit vectors at those divergences are saved as CPU tensors in
one `*-divergence-logits.pt` file per prompt case.

Every GPU-to-host prefill KV transfer records before/after equality and maximum
absolute error for both K and V. Transfer mismatch is retained as evidence,
not discarded by an early assertion. Cross-path KV comparisons include every
layer at steps 0, 19-22, 127 and immediately before/at/after each discovered
first divergence. Tuple KV writes only at its current index in the retained
forward, so final immutable prefixes provide these comparisons without keeping
all intermediate caches. Position here is prompt length plus output step:
output step zero follows the prompt prefill.

Only original/restored resident candidates are checked against the saved
history. Changed/short prompts force that continuation to compare paths,
but their candidate outputs are not expected to match the original history.
A mismatch for original/restored means the diagnostic resident control differs
from the retained control; it does not establish a placement bug.
The attention helper and FP16 KV used by
the earlier phase-aware experiment are preserved. This is not the separate
shared-adapter BF16-KV experiment. Copies and synchronization invalidate timing;
the result explicitly records `performance_measured=false`.

## Reproduction command

First revalidate the interpreter's first-party package digests against its
committed locks and retain its inventory, as required by the worker policy.
The existing lane wrapper
sets isolated paths, runs the probe, and samples GPU2 temperature, power,
memory, clocks, and thermal slowdown once a second. It neither selects nor
claims a device itself; the outer claim supplies visibility.

```bash
/home/kosin/comfy-vibe-station/tools/gpu-claim run \
  --thread T-01a2b9ed-5c12-7075-bd80-3cc8516997d2 \
  --purpose "2374 Qwen forced-history fidelity only" --gpu 2 -- \
  bash /mnt/data2/agent-lanes/work-2374-qwen-python-20261227T2354/run-hybrid.sh \
  hybrid-fidelity --cpu-layers 8 --split-suffix --suffix-graphs \
  --gpu-prefill-prefix --cache-capacity 1024 --tokens 128 --runs 2 --fidelity
```

`--runs 2` satisfies the shared parser; the fidelity branch returns before
the timed generation loop and does not use that run count. Outputs
are under the assigned lane's `evidence/`: `hybrid-fidelity.json`, four full
divergence-logit tensor files, the log, and thermal CSV.

CPU-only AST, Ruff and CLI checks pass, as does the CUDA diagnostic above.
No model-library file or default changes are included.

## A non-Ripper host is not confirmed ready

Read-only inspection on 2026-12-28 found Plus2 reachable with a 16,303 MiB
RTX 5070 Ti, 3,253 MiB already occupied, 54.3 GB host memory available and
57.6 GB disk available. The active GPU claim belongs to another worker's
competing-job experiment. Nothing was claimed, stopped or displaced.

The inspected lane/model/cache locations did not contain a matching official
Qwen3-8B BF16 LLM checkpoint. The Qwen control lane contains Qwen Image FP8
and ControlNet weights, not this LLM. The other large `te.safetensors` is a
visual model with I8 embeddings and width 5120, not this BF16 4096-wide model.
These assets cannot establish an independent same-model result.

The diagnostic's fully resident control alone has 16,381,470,720 weight bytes,
before KV, attention workspace and CUDA context. A 16 GB card is therefore
capacity-tight even when idle; available capacity is insufficient during the
observed work. The 12 GB Plus1L cannot hold that resident control. Its SSH
inspection failed host-key verification, so current assets, free memory and
claims there are unknown; the known key was not changed or bypassed.

Neither host is presently established as a no-weight-movement, no-displacement
check. A CPU-only or differently quantized run would test a different path and
must not be presented as the missing CUDA graph/transfer fidelity proof.
