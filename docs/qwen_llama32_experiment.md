# Matched Qwen3-32B llama.cpp comparison

The resident shared Python adapter preserves all 128 llama.cpp tokens in this
workload. Pinned llama.cpp is about 7% faster in both single and split layouts.
This is resident inference, not streaming or graph replay in the Python adapter.

| Backend and layout | Warm total ms | First-token ms | Remaining decode ms |
| --- | ---: | ---: | ---: |
| Shared Python, one 96 GB GPU | 5681.824 | 103.355 | 5577.977 |
| llama.cpp, one 96 GB GPU | 5278.470 | 108.687 | 5169.362 |
| Shared Python, 32+32 layers, two 48 GiB Torch allocator caps | 5717.952 | 101.098 | 5616.882 |
| llama.cpp, 32+32 layers, two 48 GiB physical free-room limits | 5290.567 | 107.384 | 5183.247 |

Each native row uses six measured 512-real-token/128-greedy-output requests,
resetting KV metadata and sampler per request. Warm numbers are medians of
the last five. First-token includes prefill, first sampling and synchronization;
remaining decode covers the other 127 steps. Phase medians are computed
separately. All six output arrays per layout are identical, and both layouts
match all 128 retained shared-Python tokens. Existing Python rows were reused,
not rerun. The native library's sampler debug logging remains enabled in
these measurements; they are not the older quiet 8B controls.

## The checkpoint and actual placement are verified

Official Qwen/Qwen3-32B revision
`9216db5781bf21249d130ec9da846c4624c16137` was converted locally with pinned
llama.cpp `c4b6890f8ae6051f1e6be32637de1319fc58fb61`, `--outtype bf16`.
The 65,531,575,360-byte GGUF contains 450 BF16 matrices and 257 F32 norms.
`tools/qwen_gguf_bf16_verify.py` checks all 707 tensors, names, shapes and
values against the safetensors: matrices are bit-exact; F32 norms equal
exact promotion of their original BF16 values. No quantization or source
model mutation was performed.

`tools/qwen_llama32_control.cpp` retains the supplied greedy generation loop,
with explicit devices, BF16 K/V, context 1024, batch/ubatch 512, 32 CPU threads
and flash attention enabled. Its output includes actual tensor buffer types
and byte counts. Single uses CUDA0 for every tensor. Split uses CUDA0 for
embedding and layers 0-31, CUDA1 for layers 32-63, final norm and output head.
The public embedding buffer override removes llama.cpp's default CPU embedding
placement. The 32:33 split accounts for its 64 body layers plus output head;
an equal split would assign 33/31 body layers instead.

Split weight payload is 32,762,789,888 / 32,762,810,368 bytes. Its small excess
over Python's BF16 payload is the promoted norms. KV is BF16 with 128 MiB per
card, versus 256 MiB on the single card. Startup confirms flash attention is
enabled; BF16 cache storage alone does not prove BF16 attention arithmetic.

One separate untimed Nsight request verifies actual dispatch: 64 prefill
`flash_attn_ext_f16` launches have F16/F16 template types; 64 initial decode
`flash_attn_ext_vec` launches have BF16/BF16 template types. Later CUDA graph
replays appear as graph events rather than individual kernel events with this
capture setting, so these launch counts are not total request operation counts.
The profiled request matches all 128 unprofiled tokens. This confirms the
attention compute mismatch despite equal BF16 KV storage; no timing from the
profile enters the table. Full native rows, tensor receipts and kernel names
are in `qwen_llama32_results.json`; retained Python rows are in
`qwen_multigpu_results.json`.

## The two limits constrain different allocation scopes

Python's retained split has a 48 GiB per-process Torch allocator cap and a
46 GiB placement-planner room. That does not constrain llama.cpp allocations.
The native split therefore holds an untouched CUDA allocation on each claimed
96 GB card, leaving at most 48 GiB physically free before model loading.
`cudaMemGetInfo` records 51,538,100,224 bytes free on each card after reservation.
The reservation remains live through measurement; unified-memory mode is
forbidden. This constrains physical allocation room, not a llama allocator.
It does not emulate the bandwidth, topology or hardware of real 48 GB cards.

The 49,833,115,648-byte reservation per card is not model memory and is not
used by kernels. Raw sampled peaks, including that reservation, are
79,863 / 80,277 MiB. Subtracting the known reservation gives estimated
workload-plus-context peaks of 32,338 / 32,752 MiB. This subtraction is an
accounting estimate; the raw telemetry is retained. Single peaks at 64,157 MiB.
Maximum temperatures were 60 C single and 66 C split, with no hardware thermal
slowdown. Claims were exclusive; GPU0 and the live installation were untouched.

The timing comparison remains qualified by the different cap scopes and
native debug logging. It establishes a same-checkpoint, same-input,
same-placement resident result, not an identical software execution path.

## Reproduction uses isolated controls

Build `tools/qwen_llama32_control.cpp` as a shared library against the pinned
llama headers and `libllama`/`libggml-base`. The companion
`tools/qwen_llama32_probe.py` accepts the GGUF, library, original control root
and output path. Use `--split --room-gib 48` for the split condition. The lane's
`run-llama32.sh` supplies these paths and thermal sampling. Every GPU invocation
must use an exclusive claim on GPU2 or the GPU1+2 pair; no GPU0 use is allowed.
